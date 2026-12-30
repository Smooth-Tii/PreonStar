/* TCP transport for stage-to-stage RPC.  See p36_rpc.h. */
#include "p36_rpc.h"
#include "exp/pool/pool_awake.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#define TICK_MS 50
#define MAX_IOV 12

unsigned long p36_rpc_sendmsg_calls = 0;

/* Idle wait for the first byte of a message. -1 = not configured (old
 * behaviour: one deadline covers the whole call). 0 = forever. >0 = ms. */
static int g_idle_ms = -1;

void p36_rpc_set_idle_timeout_ms(int ms) {
    __atomic_store_n(&g_idle_ms, ms > 0 ? ms : 0, __ATOMIC_RELAXED);
}

const char *p36_rpc_strerror(int c) {
    switch (c) {
    case P36_RPC_OK: return "ok";
    case P36_RPC_E_IO: return "socket I/O error";
    case P36_RPC_E_BAD_MAGIC: return "bad frame magic";
    case P36_RPC_E_TOO_BIG: return "frame larger than 64 MiB";
    case P36_RPC_E_CLOSED: return "peer closed between frames";
    case P36_RPC_E_TRUNCATED: return "peer closed in the middle of a frame";
    case P36_RPC_E_TIMEOUT: return "deadline exceeded";
    case P36_RPC_E_CANCELLED: return "cancelled";
    case P36_RPC_E_CAPACITY: return "payload exceeds caller buffer";
    case P36_RPC_E_BAD_ARG: return "bad argument";
    case P36_RPC_E_HELLO_SIZE: return "bad HELLO size";
    case P36_RPC_E_VERSION: return "protocol version mismatch";
    case P36_RPC_E_FINGERPRINT: return "model fingerprint mismatch";
    case P36_RPC_E_DIMS: return "model dimension mismatch";
    case P36_RPC_E_RANGE: return "layer ranges not contiguous";
    case P36_RPC_E_STREAM_BROKEN: return "send failed after a partial write, close the connection";
    case P36_RPC_E_AUTH: return "authentication configuration differs or the shared secret did not match";
    default: return "unknown error";
    }
}

static int64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static int64_t deadline_of(const p36_rpc_opts *o) {
    int ms = (o && o->deadline_ms > 0) ? o->deadline_ms : P36_RPC_DEFAULT_DEADLINE_MS;
    return now_ms() + ms;
}

/* Wait until fd is ready for events. 0 = ready. */
static int wait_fd(int fd, short events, int64_t deadline, const p36_rpc_opts *o) {
    for (;;) {
        if (o && o->cancel && o->cancel(o->cancel_ud)) return P36_RPC_E_CANCELLED;
        int64_t left = deadline - now_ms();
        if (left <= 0) return P36_RPC_E_TIMEOUT;
        struct pollfd p = { fd, events, 0 };
        P36X(if (pool_poll_awake(&p, 1, left > TICK_MS ? TICK_MS : (int)left) > 0) return 0;)
        int r = poll(&p, 1, left > TICK_MS ? TICK_MS : (int)left);
        if (r < 0) {
            if (errno == EINTR) continue;
            return P36_RPC_E_IO;
        }
        if (r > 0) return 0; /* POLLERR/HUP surface on the following recv/send */
    }
}

/* ---- send ---- */
/* Sends all iovecs.  The first attempt is ONE sendmsg for everything.  The fd
 * may be blocking: MSG_DONTWAIT makes every attempt non-blocking, and
 * poll(POLLOUT) against the deadline and the cancel callback finishes a
 * partial write.  Once any byte is written, a timeout, cancel or I/O error
 * leaves the stream mid-frame: that returns P36_RPC_E_STREAM_BROKEN. */
static int send_iov(int fd, struct iovec *iov, int n, int64_t deadline, const p36_rpc_opts *o) {
    int started = 0;
    int rc = 0;
    while (n > 0) {
        struct msghdr m;
        memset(&m, 0, sizeof(m));
        m.msg_iov = iov;
        m.msg_iovlen = (size_t)n;
        __atomic_fetch_add(&p36_rpc_sendmsg_calls, 1ul, __ATOMIC_RELAXED);
        ssize_t w = sendmsg(fd, &m, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (w < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                rc = wait_fd(fd, POLLOUT, deadline, o);
                if (rc) break;
                continue;
            }
            rc = P36_RPC_E_IO;
            break;
        }
        if (w > 0) started = 1;
        size_t left = (size_t)w;
        while (n > 0 && left >= iov->iov_len) {
            left -= iov->iov_len;
            iov++; n--;
        }
        if (n > 0 && left) {
            iov->iov_base = (char *)iov->iov_base + left;
            iov->iov_len -= left;
        }
    }
    if (rc && started) return P36_RPC_E_STREAM_BROKEN;
    return rc;
}

static void put_frame_hdr(uint8_t h[P36_RPC_FRAME_BYTES], uint32_t type, size_t len) {
    uint32_t w[3] = { htonl(P36_RPC_MAGIC), htonl(type), htonl((uint32_t)len) };
    memcpy(h, w, sizeof(w));
}

int p36_rpc_send(int fd, uint32_t type, const void *payload, size_t len, const p36_rpc_opts *o) {
    if (len > P36_RPC_MAX_PAYLOAD) return P36_RPC_E_TOO_BIG;
    if (len && !payload) return P36_RPC_E_BAD_ARG;
    uint8_t h[P36_RPC_FRAME_BYTES];
    put_frame_hdr(h, type, len);
    struct iovec iov[2];
    iov[0].iov_base = h; iov[0].iov_len = sizeof(h);
    int n = 1;
    if (len) { iov[1].iov_base = (void *)payload; iov[1].iov_len = len; n = 2; }
    return send_iov(fd, iov, n, deadline_of(o), o);
}

/* ---- receive ---- */
/* *total counts bytes already received in this frame, to tell clean close from truncation. */
static int recv_full(int fd, void *buf, size_t n, size_t *total, int64_t deadline, const p36_rpc_opts *o) {
    uint8_t *p = (uint8_t *)buf;
    while (n > 0) {
        int rc = wait_fd(fd, POLLIN, deadline, o);
        if (rc) return rc;
        ssize_t r = recv(fd, p, n, MSG_DONTWAIT);
        if (r < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            return P36_RPC_E_IO;
        }
        if (r == 0) return *total == 0 ? P36_RPC_E_CLOSED : P36_RPC_E_TRUNCATED;
        p += r; n -= (size_t)r; *total += (size_t)r;
    }
    return 0;
}

int p36_rpc_recv(int fd, uint32_t *type, void *buf, size_t cap, size_t *len, const p36_rpc_opts *o) {
    int64_t dl = deadline_of(o);
    uint8_t h[P36_RPC_FRAME_BYTES];
    size_t total = 0;
    int idle = __atomic_load_n(&g_idle_ms, __ATOMIC_RELAXED);
    if (idle >= 0) {
        /* Separate waits: idle for the first byte (0 = forever, cancel still
         * polled), then a fresh bounded deadline for the rest of the message. */
        int64_t idl = idle > 0 ? now_ms() + idle : INT64_MAX;
        int wr = wait_fd(fd, POLLIN, idl, o);
        if (wr) return wr;
        dl = deadline_of(o);
    }
    int rc = recv_full(fd, h, sizeof(h), &total, dl, o);
    if (rc) return rc;
    uint32_t w[3];
    memcpy(w, h, sizeof(w));
    if (ntohl(w[0]) != P36_RPC_MAGIC) return P36_RPC_E_BAD_MAGIC;
    uint32_t t = ntohl(w[1]), plen = ntohl(w[2]);
    if (plen > P36_RPC_MAX_PAYLOAD) return P36_RPC_E_TOO_BIG;
    if (type) *type = t;
    if (len) *len = plen;
    if (plen > cap || (plen && !buf)) {
        uint8_t scratch[4096];
        size_t left = plen;
        while (left) {
            size_t k = left < sizeof(scratch) ? left : sizeof(scratch);
            rc = recv_full(fd, scratch, k, &total, dl, o);
            if (rc) return rc;
            left -= k;
        }
        return P36_RPC_E_CAPACITY;
    }
    return recv_full(fd, buf, plen, &total, dl, o);
}

/* ---- sockets ---- */
int p36_rpc_tune_socket(int fd) {
    int one = 1;
    if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) < 0) return P36_RPC_E_IO;
    if (setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one)) < 0) return P36_RPC_E_IO;
    /* A worker waits for the next frame with no idle limit, so a dead peer (power cut, reboot, cable) must be found by the
     * kernel: probe after 10 s of silence, every 5 s, give up after 3 misses = 25 s. The Linux default is 2 h 11 min
     *. A busy but live peer still answers probes in the kernel, so a long forward is not cut off. */
#ifdef TCP_KEEPIDLE
    {
        int idle = 10, intvl = 5, cnt = 3;
        if (setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof(idle)) < 0) return P36_RPC_E_IO;
        if (setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof(intvl)) < 0) return P36_RPC_E_IO;
        if (setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof(cnt)) < 0) return P36_RPC_E_IO;
    }
#endif
    int fl = fcntl(fd, F_GETFD);
    if (fl < 0 || fcntl(fd, F_SETFD, fl | FD_CLOEXEC) < 0) return P36_RPC_E_IO;
    return 0;
}

static int make_addr(const char *ip, int port, struct sockaddr_in *a) {
    memset(a, 0, sizeof(*a));
    a->sin_family = AF_INET;
    a->sin_port = htons((uint16_t)port);
    if (!ip || inet_pton(AF_INET, ip, &a->sin_addr) != 1) return P36_RPC_E_BAD_ARG;
    return 0;
}

int p36_rpc_listen(const char *ip, int port, int backlog, int *bound_port) {
    struct sockaddr_in a;
    int rc = make_addr(ip, port, &a);
    if (rc) return rc;
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return P36_RPC_E_IO;
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (bind(fd, (struct sockaddr *)&a, sizeof(a)) < 0 || listen(fd, backlog > 0 ? backlog : 8) < 0) {
        int e = errno; close(fd); errno = e;
        return P36_RPC_E_IO;
    }
    if (bound_port) {
        socklen_t sl = sizeof(a);
        if (getsockname(fd, (struct sockaddr *)&a, &sl) < 0) { close(fd); return P36_RPC_E_IO; }
        *bound_port = ntohs(a.sin_port);
    }
    return fd;
}

int p36_rpc_accept(int listen_fd, int timeout_ms) {
    if (timeout_ms >= 0) {
        p36_rpc_opts o = { timeout_ms > 0 ? timeout_ms : 1, NULL, NULL };
        int rc = wait_fd(listen_fd, POLLIN, deadline_of(&o), NULL);
        if (rc) return rc;
    }
    int fd;
    do { fd = accept4(listen_fd, NULL, NULL, SOCK_CLOEXEC); } while (fd < 0 && errno == EINTR);
    if (fd < 0) return P36_RPC_E_IO;
    if (p36_rpc_tune_socket(fd)) { close(fd); return P36_RPC_E_IO; }
    return fd;
}

int p36_rpc_connect(const char *ip, int port, int timeout_ms) {
    struct sockaddr_in a;
    int rc = make_addr(ip, port, &a);
    if (rc) return rc;
    int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return P36_RPC_E_IO;
    int fl = fcntl(fd, F_GETFL);
    fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    int64_t dl = now_ms() + (timeout_ms > 0 ? timeout_ms : 10000);
    int r = connect(fd, (struct sockaddr *)&a, sizeof(a));
    if (r < 0 && errno != EINPROGRESS && errno != EINTR) { close(fd); return P36_RPC_E_IO; }
    if (r < 0) {
        rc = wait_fd(fd, POLLOUT, dl, NULL);
        if (rc) { close(fd); return rc; }
        int err = 0;
        socklen_t sl = sizeof(err);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &sl) < 0 || err) {
            errno = err ? err : errno; close(fd);
            return P36_RPC_E_IO;
        }
    }
    fcntl(fd, F_SETFL, fl);
    if (p36_rpc_tune_socket(fd)) { close(fd); return P36_RPC_E_IO; }
    return fd;
}

/* ---- HELLO ---- */
static const size_t hello_off[P36_RPC_HELLO_WORDS] = {
    offsetof(p36_rpc_hello, version), offsetof(p36_rpc_hello, n_logical_layer),
    offsetof(p36_rpc_hello, n_embd), offsetof(p36_rpc_hello, n_vocab),
    offsetof(p36_rpc_hello, loop_start), offsetof(p36_rpc_hello, loop_end),
    offsetof(p36_rpc_hello, loop_count), offsetof(p36_rpc_hello, il_start),
    offsetof(p36_rpc_hello, il_end), offsetof(p36_rpc_hello, ctx_size),
    offsetof(p36_rpc_hello, prefill_cap), offsetof(p36_rpc_hello, fingerprint_hi),
    offsetof(p36_rpc_hello, fingerprint_lo), offsetof(p36_rpc_hello, flags),
    offsetof(p36_rpc_hello, il2_start), offsetof(p36_rpc_hello, il2_end),
    offsetof(p36_rpc_hello, stage_id), offsetof(p36_rpc_hello, n_stages)
};

void p36_rpc_hello_encode(const p36_rpc_hello *h, uint8_t out[P36_RPC_HELLO_BYTES]) {
    for (uint32_t i = 0; i < P36_RPC_HELLO_WORDS; i++) {
        uint32_t v;
        memcpy(&v, (const uint8_t *)h + hello_off[i], 4);
        v = htonl(v);
        memcpy(out + 4u * i, &v, 4);
    }
}

int p36_rpc_hello_decode(const uint8_t *in, size_t len, p36_rpc_hello *h) {
    if (!in || !h || len != P36_RPC_HELLO_BYTES) return P36_RPC_E_HELLO_SIZE;
    for (uint32_t i = 0; i < P36_RPC_HELLO_WORDS; i++) {
        uint32_t v;
        memcpy(&v, in + 4u * i, 4);
        v = ntohl(v);
        memcpy((uint8_t *)h + hello_off[i], &v, 4);
    }
    return 0;
}

int p36_rpc_hello_validate(const p36_rpc_hello *a, const p36_rpc_hello *b) {
    if (a->version != b->version) return P36_RPC_E_VERSION;
    if (a->fingerprint_hi != b->fingerprint_hi || a->fingerprint_lo != b->fingerprint_lo)
        return P36_RPC_E_FINGERPRINT;
    if (a->n_logical_layer != b->n_logical_layer || a->n_embd != b->n_embd ||
        a->n_vocab != b->n_vocab || a->loop_start != b->loop_start ||
        a->loop_end != b->loop_end || a->loop_count != b->loop_count)
        return P36_RPC_E_DIMS;
    if ((a->flags ^ b->flags) & P36_RPC_HF_AUTH) return P36_RPC_E_AUTH;   /* one side wants a secret, the other has none: refuse, never downgrade */
    if (a->n_stages != b->n_stages) return P36_RPC_E_DIMS;
    /* both sides must agree on the wire dtype and on the topology (ring or single cut) */
    if ((a->flags ^ b->flags) & (P36_RPC_HF_FP16_WIRE | P36_RPC_HF_RING | P36_RPC_HF_HEAD_LOCAL)) return P36_RPC_E_DIMS;
    if (a->n_stages != 0u && (a->stage_id >= a->n_stages || b->stage_id >= a->n_stages ||
                              a->stage_id == b->stage_id))
        return P36_RPC_E_RANGE;
    uint32_t rs[4], re[4], na = 0, nb = 0, n = 0;
    const p36_rpc_hello *side[2] = { a, b };
    for (int k = 0; k < 2; k++) {
        const p36_rpc_hello *h = side[k];
        if (h->il_start >= h->il_end || h->il_end > h->n_logical_layer) return P36_RPC_E_RANGE;
        rs[n] = h->il_start; re[n] = h->il_end; n++;
        if (h->il2_start != 0u || h->il2_end != 0u) {
            if (h->il2_start >= h->il2_end || h->il2_end > h->n_logical_layer) return P36_RPC_E_RANGE;
            rs[n] = h->il2_start; re[n] = h->il2_end; n++;
        }
        if (k == 0) na = n; else nb = n - na;
    }
    (void)nb;
    uint32_t total = 0;
    for (uint32_t i = 0; i < n; i++) {
        total += re[i] - rs[i];
        for (uint32_t j = i + 1; j < n; j++)
            if (rs[i] < re[j] && rs[j] < re[i]) return P36_RPC_E_RANGE;   /* overlap, also inside one side */
    }
    int touch = 0;
    for (uint32_t i = 0; i < na; i++)
        for (uint32_t j = na; j < n; j++)
            if (re[i] == rs[j] || re[j] == rs[i]) touch = 1;
    if (!touch && total != a->n_logical_layer) return P36_RPC_E_RANGE;
    if (a->n_stages == 2u && total != a->n_logical_layer) return P36_RPC_E_RANGE;   /* a pair must cover the model */
    return 0;
}

int p36_rpc_send_hello(int fd, const p36_rpc_hello *h, const p36_rpc_opts *o) {
    uint8_t b[P36_RPC_HELLO_BYTES];
    p36_rpc_hello_encode(h, b);
    return p36_rpc_send(fd, P36_RPC_MSG_HELLO, b, sizeof(b), o);
}

int p36_rpc_recv_hello(int fd, p36_rpc_hello *h, const p36_rpc_opts *o) {
    uint8_t b[P36_RPC_HELLO_BYTES + 8];
    uint32_t type = 0;
    size_t len = 0;
    int rc = p36_rpc_recv(fd, &type, b, sizeof(b), &len, o);
    if (rc == P36_RPC_E_CAPACITY) return P36_RPC_E_HELLO_SIZE;
    if (rc) return rc;
    if (type != P36_RPC_MSG_HELLO) return P36_RPC_E_BAD_ARG;
    return p36_rpc_hello_decode(b, len, h);
}

/* ---- boundary ---- */
int p36_rpc_send_boundary(int fd, uint32_t type, const p36_rpc_boundary_hdr *hdr_in,
                          const p36_rpc_row_desc *rows, const float *cur,
                          const float *blocks_normed, uint32_t state_stride,
                          uint32_t dim, const p36_rpc_opts *o) {
    if (!hdr_in || !rows || !cur) return P36_RPC_E_BAD_ARG;
    if (dim == 0u || p36_rpc_boundary_hdr_check(hdr_in) != 0) return P36_RPC_E_BAD_ARG;
    size_t vrows = p36_rpc_boundary_vec_rows(hdr_in);
    if (hdr_in->n_blocks > 0u && (!blocks_normed || (size_t)state_stride < vrows * dim))
        return P36_RPC_E_BAD_ARG;
    size_t total = p36_rpc_boundary_bytes_v2(hdr_in, dim);
    if (total > P36_RPC_MAX_PAYLOAD) return P36_RPC_E_TOO_BIG; /* refused, never truncated */

    uint8_t fh[P36_RPC_FRAME_BYTES];
    put_frame_hdr(fh, type, total);
    struct iovec iov[MAX_IOV];
    int n = 0;
    iov[n].iov_base = fh; iov[n].iov_len = sizeof(fh); n++;

    if (hdr_in->dtype == P36_RPC_DTYPE_FP16) {
        void *tmp = malloc(total);
        if (!tmp) return P36_RPC_E_IO;
        size_t got = 0;
        if (p36_rpc_boundary_pack(tmp, total, &got, hdr_in, rows, cur, blocks_normed,
                                  state_stride, dim) != 0 || got != total) {
            free(tmp);
            return P36_RPC_E_BAD_ARG;
        }
        iov[n].iov_base = tmp; iov[n].iov_len = total; n++;
        int rc = send_iov(fd, iov, n, deadline_of(o), o);
        free(tmp);
        return rc;
    }

    p36_rpc_boundary_hdr hdr = *hdr_in;
    hdr.magic = P36_RPC_MAGIC;
    hdr.reserved = 0u;
    size_t row_bytes = vrows * dim * sizeof(float);
    iov[n].iov_base = &hdr; iov[n].iov_len = sizeof(hdr); n++;
    iov[n].iov_base = (void *)rows; iov[n].iov_len = (size_t)hdr.n_rows * sizeof(p36_rpc_row_desc); n++;
    iov[n].iov_base = (void *)cur; iov[n].iov_len = row_bytes; n++;
    for (uint32_t b = 0; b < hdr.n_blocks; b++) {
        iov[n].iov_base = (void *)(blocks_normed + (size_t)b * state_stride);
        iov[n].iov_len = row_bytes; n++;
    }
    return send_iov(fd, iov, n, deadline_of(o), o);
}

int p36_rpc_recv_boundary(int fd, uint32_t *type, void *buf, size_t cap, size_t *len,
                          const p36_rpc_opts *o) {
    return p36_rpc_recv(fd, type, buf, cap, len, o);
}

/* ---- optional shared-secret authentication ---- */
#include <stdio.h>
#include <sys/stat.h>

typedef struct { uint32_t h[8]; uint64_t len; uint8_t buf[64]; size_t n; } sha256_ctx;
static const uint32_t K256[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2 };
#define ROR32(x, n) (((x) >> (n)) | ((x) << (32 - (n))))

static void sha256_block(sha256_ctx *c, const uint8_t *p) {
    uint32_t w[64], a, b, cc, d, e, f, g, h;
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)p[4 * i] << 24) | ((uint32_t)p[4 * i + 1] << 16) | ((uint32_t)p[4 * i + 2] << 8) | (uint32_t)p[4 * i + 3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ROR32(w[i - 15], 7) ^ ROR32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = ROR32(w[i - 2], 17) ^ ROR32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    a = c->h[0]; b = c->h[1]; cc = c->h[2]; d = c->h[3]; e = c->h[4]; f = c->h[5]; g = c->h[6]; h = c->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = ROR32(e, 6) ^ ROR32(e, 11) ^ ROR32(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h + S1 + ch + K256[i] + w[i];
        uint32_t S0 = ROR32(a, 2) ^ ROR32(a, 13) ^ ROR32(a, 22);
        uint32_t mj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t t2 = S0 + mj;
        h = g; g = f; f = e; e = d + t1; d = cc; cc = b; b = a; a = t1 + t2;
    }
    c->h[0] += a; c->h[1] += b; c->h[2] += cc; c->h[3] += d; c->h[4] += e; c->h[5] += f; c->h[6] += g; c->h[7] += h;
}
static void sha256_init(sha256_ctx *c) {
    static const uint32_t iv[8] = { 0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19 };
    memcpy(c->h, iv, sizeof(iv)); c->len = 0; c->n = 0;
}
static void sha256_update(sha256_ctx *c, const uint8_t *d, size_t n) {
    c->len += n;
    while (n) {
        size_t k = 64 - c->n; if (k > n) k = n;
        memcpy(c->buf + c->n, d, k); c->n += k; d += k; n -= k;
        if (c->n == 64) { sha256_block(c, c->buf); c->n = 0; }
    }
}
static void sha256_final(sha256_ctx *c, uint8_t out[32]) {
    uint64_t bits = c->len * 8u;
    uint8_t pad = 0x80;
    sha256_update(c, &pad, 1);
    pad = 0;
    while (c->n != 56) sha256_update(c, &pad, 1);
    uint8_t lb[8];
    for (int i = 0; i < 8; i++) lb[i] = (uint8_t)(bits >> (56 - 8 * i));
    sha256_update(c, lb, 8);
    for (int i = 0; i < 8; i++) { out[4 * i] = (uint8_t)(c->h[i] >> 24); out[4 * i + 1] = (uint8_t)(c->h[i] >> 16);
                                  out[4 * i + 2] = (uint8_t)(c->h[i] >> 8); out[4 * i + 3] = (uint8_t)c->h[i]; }
}
void p36_rpc_sha256(const uint8_t *data, size_t len, uint8_t out[32]) {
    sha256_ctx c; sha256_init(&c); sha256_update(&c, data, len); sha256_final(&c, out);
}
static void wipe(void *p, size_t n) {
    volatile uint8_t *v = (volatile uint8_t *)p;
    while (n--) *v++ = 0;
}
void p36_rpc_hmac_sha256(const uint8_t *key, size_t klen, const uint8_t *data, size_t len, uint8_t out[32]) {
    uint8_t k[64] = {0}, ipad[64], opad[64], inner[32];
    if (klen > 64) p36_rpc_sha256(key, klen, k); else if (klen) memcpy(k, key, klen);
    for (int i = 0; i < 64; i++) { ipad[i] = k[i] ^ 0x36; opad[i] = k[i] ^ 0x5c; }
    sha256_ctx c;
    sha256_init(&c); sha256_update(&c, ipad, 64); sha256_update(&c, data, len); sha256_final(&c, inner);
    sha256_init(&c); sha256_update(&c, opad, 64); sha256_update(&c, inner, 32); sha256_final(&c, out);
    wipe(k, sizeof(k)); wipe(ipad, sizeof(ipad)); wipe(opad, sizeof(opad)); wipe(inner, sizeof(inner)); wipe(&c, sizeof(c));
}

int p36_rpc_load_secret(const char *path, uint8_t *out, size_t cap) {
    struct stat st;
    if (!path || !out || cap < 8) return P36_RPC_E_BAD_ARG;
    FILE *f = fopen(path, "rb");
    if (!f) return P36_RPC_E_IO;
    if (fstat(fileno(f), &st) != 0 || (st.st_mode & 077) != 0) { fclose(f); return P36_RPC_E_AUTH; }   /* readable by others: refuse */
    size_t n = fread(out, 1, cap, f);
    if (n == cap) {   /* a first line longer than the buffer would be cut silently: refuse */
        int ch = fgetc(f);
        if (ch != EOF && ch != '\n' && ch != '\r') { fclose(f); return P36_RPC_E_AUTH; }
    }
    fclose(f);
    size_t i = 0;
    while (i < n && out[i] != '\n' && out[i] != '\r') i++;
    n = i;
    while (n > 0 && (out[n - 1] == ' ' || out[n - 1] == '\t')) n--;
    return n == 0 ? P36_RPC_E_AUTH : (int)n;
}

static int auth_random(uint8_t *out, size_t n) {
    FILE *f = fopen("/dev/urandom", "rb");
    if (!f) return P36_RPC_E_IO;
    size_t got = fread(out, 1, n, f);
    fclose(f);
    return got == n ? 0 : P36_RPC_E_IO;
}
static int auth_ct_equal(const uint8_t *a, const uint8_t *b, size_t n) {
    uint8_t d = 0;
    for (size_t i = 0; i < n; i++) d |= (uint8_t)(a[i] ^ b[i]);
    return d == 0;
}
/* MAC = HMAC(secret, "p36rpc-auth-v1" role nonce_a nonce_c hello_a hello_c); role is 'C' (connector proves) or 'A' (acceptor proves). */
static void auth_mac(const uint8_t *secret, size_t slen, char role, const uint8_t na[16], const uint8_t nc[16],
                     const p36_rpc_hello *hello_a, const p36_rpc_hello *hello_c, uint8_t out[32]) {
    uint8_t m[14 + 1 + 16 + 16 + 2 * P36_RPC_HELLO_BYTES];
    size_t o = 0;
    memcpy(m + o, "p36rpc-auth-v1", 14); o += 14;
    m[o++] = (uint8_t)role;
    memcpy(m + o, na, 16); o += 16;
    memcpy(m + o, nc, 16); o += 16;
    p36_rpc_hello_encode(hello_a, m + o); o += P36_RPC_HELLO_BYTES;
    p36_rpc_hello_encode(hello_c, m + o); o += P36_RPC_HELLO_BYTES;
    p36_rpc_hmac_sha256(secret, slen, m, o, out);
}
static int auth_recv(int fd, uint8_t *buf, size_t want, const p36_rpc_opts *o) {
    uint32_t type = 0; size_t len = 0;
    int rc = p36_rpc_recv(fd, &type, buf, want, &len, o);
    if (rc != 0) return rc;
    return (type == P36_RPC_MSG_AUTH && len == want) ? 0 : P36_RPC_E_AUTH;
}

int p36_rpc_auth_accept(int fd, const uint8_t *secret, size_t slen, const p36_rpc_hello *local, const p36_rpc_hello *peer,
                        const p36_rpc_opts *o) {
    uint8_t na[16], resp[48], mac_c[32], want[32], mac_a[32];
    if (!secret || slen == 0) return P36_RPC_E_BAD_ARG;
    int rc = auth_random(na, sizeof(na));
    if (rc == 0) rc = p36_rpc_send(fd, P36_RPC_MSG_AUTH, na, sizeof(na), o);
    if (rc == 0) rc = auth_recv(fd, resp, sizeof(resp), o);                 /* nonce_c (16) then MAC_c (32) */
    if (rc != 0) return rc;
    auth_mac(secret, slen, 'C', na, resp, local, peer, want);
    memcpy(mac_c, resp + 16, 32);
    if (!auth_ct_equal(mac_c, want, 32)) return P36_RPC_E_AUTH;
    auth_mac(secret, slen, 'A', na, resp, local, peer, mac_a);
    return p36_rpc_send(fd, P36_RPC_MSG_AUTH, mac_a, sizeof(mac_a), o);
}

int p36_rpc_auth_connect(int fd, const uint8_t *secret, size_t slen, const p36_rpc_hello *local, const p36_rpc_hello *peer,
                         const p36_rpc_opts *o) {
    uint8_t na[16], resp[48], mac_a[32], want[32];
    if (!secret || slen == 0) return P36_RPC_E_BAD_ARG;
    int rc = auth_recv(fd, na, sizeof(na), o);
    if (rc == 0) rc = auth_random(resp, 16);                                 /* nonce_c */
    if (rc != 0) return rc;
    auth_mac(secret, slen, 'C', na, resp, peer, local, resp + 16);          /* hello_a = peer (acceptor), hello_c = local */
    rc = p36_rpc_send(fd, P36_RPC_MSG_AUTH, resp, sizeof(resp), o);
    if (rc == 0) rc = auth_recv(fd, mac_a, sizeof(mac_a), o);
    if (rc != 0) return rc;
    auth_mac(secret, slen, 'A', na, resp, peer, local, want);
    return auth_ct_equal(mac_a, want, 32) ? 0 : P36_RPC_E_AUTH;
}

/* ---- model file fingerprint ---- */
#include <sys/stat.h>
/* A reader that hashes every byte it consumes (64-bit FNV-1a). */
typedef struct {
    FILE *f;
    uint64_t h, pos, size;
    bool bad;
} fp_reader;

static void fp_mix(uint64_t *h, const void *p, size_t n) {
    const unsigned char *b = p;
    for (size_t i = 0; i < n; i++) { *h ^= b[i]; *h *= 1099511628211ull; }
}

static void fp_read(fp_reader *r, void *dst, uint64_t n) {
    unsigned char tmp[65536];
    while (!r->bad && n > 0) {
        if (n > r->size - r->pos) { r->bad = true; return; }     /* runs past the end of the file */
        size_t want = n < sizeof(tmp) ? (size_t)n : sizeof(tmp);
        unsigned char *out = dst ? (unsigned char *)dst : tmp;
        size_t got = fread(out, 1, want, r->f);
        if (got != want) { r->bad = true; return; }
        fp_mix(&r->h, out, got);
        r->pos += got;
        n -= got;
        if (dst) dst = out + got;
    }
}

static uint64_t fp_u64(fp_reader *r) { uint64_t v = 0; fp_read(r, &v, 8); return v; }   /* GGUF is little endian */
static uint32_t fp_u32(fp_reader *r) { uint32_t v = 0; fp_read(r, &v, 4); return v; }

/* Size in bytes of one scalar GGUF metadata value type; 0 for string, array and unknown types. */
static uint64_t fp_gguf_scalar_size(uint32_t t) {
    switch (t) {
    case 0: case 1: case 7: return 1;          /* u8 i8 bool */
    case 2: case 3: return 2;                  /* u16 i16 */
    case 4: case 5: case 6: return 4;          /* u32 i32 f32 */
    case 10: case 11: case 12: return 8;       /* u64 i64 f64 */
    default: return 0;
    }
}

static void fp_gguf_value(fp_reader *r, uint32_t type) {
    if (type == 8) { fp_read(r, NULL, fp_u64(r)); return; }       /* string: u64 length + bytes */
    if (type == 9) {                                               /* array: u32 element type, u64 count */
        uint32_t et = fp_u32(r);
        uint64_t n = fp_u64(r);
        if (et == 9) { r->bad = true; return; }                    /* nested arrays: not used by GGUF writers */
        if (et == 8) { for (uint64_t i = 0; i < n && !r->bad; i++) fp_read(r, NULL, fp_u64(r)); return; }
        uint64_t es = fp_gguf_scalar_size(et);
        if (es == 0 || n > (r->size - r->pos) / es) { r->bad = true; return; }
        fp_read(r, NULL, n * es);
        return;
    }
    uint64_t s = fp_gguf_scalar_size(type);
    if (s == 0) { r->bad = true; return; }
    fp_read(r, NULL, s);
}

/* Identity of a GGUF model: 64-bit FNV-1a over the file size, the whole header (metadata) and tensor-info block, and
 * the last 1 MiB of tensor data. The header names every tensor with its type, shape and offset, so two different
 * models (or quants) cannot collide unless both their metadata and their layout agree. The cost is a few MiB of reads
 * whatever the model size. Returns 0 when the path is not a readable GGUF v2/v3 file (a directory included); the
 * callers treat 0 as fatal. */
uint64_t p36_rpc_model_fingerprint(const char *path) {
    struct stat st;
    if (!path || stat(path, &st) != 0 || !S_ISREG(st.st_mode)) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fp_reader r = { .f = f, .h = 1469598103934665603ull, .pos = 0, .size = (uint64_t)st.st_size, .bad = false };
    const uint64_t sz = r.size;
    fp_mix(&r.h, &sz, sizeof(sz));
    char magic[4] = {0};
    fp_read(&r, magic, 4);
    const uint32_t version = fp_u32(&r);
    if (r.bad || memcmp(magic, "GGUF", 4) != 0 || (version != 2 && version != 3)) { fclose(f); return 0; }
    const uint64_t n_tensors = fp_u64(&r), n_kv = fp_u64(&r);
    for (uint64_t i = 0; i < n_kv && !r.bad; i++) {
        fp_read(&r, NULL, fp_u64(&r));                             /* key */
        fp_gguf_value(&r, fp_u32(&r));
    }
    for (uint64_t i = 0; i < n_tensors && !r.bad; i++) {
        fp_read(&r, NULL, fp_u64(&r));                             /* name */
        const uint32_t n_dims = fp_u32(&r);
        if (n_dims > 8) { r.bad = true; break; }
        fp_read(&r, NULL, 8ull * n_dims + 4 + 8);                  /* dims, type, offset */
    }
    const uint64_t tail = 1ull << 20;
    if (!r.bad && sz - r.pos > tail) {
        if (fseeko(f, (off_t)(sz - tail), SEEK_SET) != 0) r.bad = true;
        else { r.pos = sz - tail; fp_read(&r, NULL, tail); }
    }
    fclose(f);
    if (r.bad) return 0;
    return r.h ? r.h : 1;                                          /* 0 is reserved for "cannot fingerprint" */
}
#ifdef P36X_ON
#include "exp/pool/pool_awake.inc"
#endif
