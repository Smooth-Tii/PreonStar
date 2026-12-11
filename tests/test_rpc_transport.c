/* Loopback tests for the p36 RPC transport.  No GPU, no external hosts. */
#include "../p36_rpc.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static int failures;
#define CHECK(name, cond) do { \
    if (cond) printf("PASS %s\n", name); \
    else { printf("FAIL %s (line %d)\n", name, __LINE__); failures++; } } while (0)

static void make_pair(int *c, int *s) {
    int port = 0;
    int lfd = p36_rpc_listen("127.0.0.1", 0, 4, &port);
    *c = p36_rpc_connect("127.0.0.1", port, 2000);
    *s = p36_rpc_accept(lfd, 2000);
    close(lfd);
}

static void fill(uint8_t *p, size_t n, uint32_t seed) {
    uint32_t x = seed * 2654435761u + 1u;
    for (size_t i = 0; i < n; i++) { x = x * 1664525u + 1013904223u; p[i] = (uint8_t)(x >> 24); }
}

/* ---- HELLO ---- */
static p36_rpc_hello base_hello(void) {
    p36_rpc_hello h;
    memset(&h, 0, sizeof(h));
    h.version = P36_RPC_VERSION; h.n_logical_layer = 40; h.n_embd = 2304; h.n_vocab = 152064;
    h.loop_start = 6; h.loop_end = 30; h.loop_count = 3;
    h.il_start = 0; h.il_end = 20; h.ctx_size = 8192; h.prefill_cap = 4096;
    h.fingerprint_hi = 0xdeadbeef; h.fingerprint_lo = 0x01020304;
    h.flags = P36_RPC_HF_BATCH_MAX4;
    return h;
}
static p36_rpc_hello peer_hello(void) {
    p36_rpc_hello h = base_hello();
    h.il_start = 20; h.il_end = 40;
    return h;
}

static void test_hello(void) {
    int c, s;
    make_pair(&c, &s);
    p36_rpc_hello a = base_hello(), got;
    memset(&got, 0, sizeof(got));
    int r1 = p36_rpc_send_hello(c, &a, NULL);
    int r2 = p36_rpc_recv_hello(s, &got, NULL);
    CHECK("hello wire round trip", r1 == 0 && r2 == 0 && memcmp(&a, &got, sizeof(a)) == 0);
    p36_rpc_hello b = peer_hello();
    CHECK("hello accepted", p36_rpc_hello_validate(&got, &b) == 0);
    p36_rpc_hello b2 = b; b2.il_start = 0; b2.il_end = 0; /* reverse order also fine */
    p36_rpc_hello lo = base_hello(), hi = peer_hello();
    CHECK("hello accepted reverse order", p36_rpc_hello_validate(&hi, &lo) == 0 && b2.il_end == 0);

    p36_rpc_hello x = peer_hello(); x.version = P36_RPC_VERSION + 1u;
    CHECK("hello reject version", p36_rpc_hello_validate(&a, &x) == P36_RPC_E_VERSION);
    x = peer_hello(); x.fingerprint_lo ^= 1;
    CHECK("hello reject fingerprint lo", p36_rpc_hello_validate(&a, &x) == P36_RPC_E_FINGERPRINT);
    x = peer_hello(); x.fingerprint_hi ^= 1;
    CHECK("hello reject fingerprint hi", p36_rpc_hello_validate(&a, &x) == P36_RPC_E_FINGERPRINT);
    x = peer_hello(); x.n_embd = 4096;
    CHECK("hello reject dims n_embd", p36_rpc_hello_validate(&a, &x) == P36_RPC_E_DIMS);
    x = peer_hello(); x.loop_count = 2;
    CHECK("hello reject dims loop_count", p36_rpc_hello_validate(&a, &x) == P36_RPC_E_DIMS);
    x = peer_hello(); x.il_start = 21;
    CHECK("hello reject range gap", p36_rpc_hello_validate(&a, &x) == P36_RPC_E_RANGE);
    x = peer_hello(); x.il_start = 10;
    CHECK("hello reject range overlap", p36_rpc_hello_validate(&a, &x) == P36_RPC_E_RANGE);
    x = peer_hello(); x.il_end = 45;
    CHECK("hello reject range past n_logical_layer", p36_rpc_hello_validate(&a, &x) == P36_RPC_E_RANGE);

    /* v2: ring layout. n_logical 40: coordinator owns [0,6) and [34,40), worker owns [6,34). */
    {
        p36_rpc_hello co = base_hello(), wk = base_hello();
        co.il_start = 0; co.il_end = 6; co.il2_start = 34; co.il2_end = 40; co.stage_id = 0; co.n_stages = 2;
        wk.il_start = 6; wk.il_end = 34; wk.stage_id = 1; wk.n_stages = 2;
        CHECK("hello ring accepted", p36_rpc_hello_validate(&co, &wk) == 0);
        CHECK("hello ring accepted reverse", p36_rpc_hello_validate(&wk, &co) == 0);
        p36_rpc_hello rt; uint8_t wire[P36_RPC_HELLO_BYTES];
        p36_rpc_hello_encode(&co, wire);
        CHECK("hello v2 encode/decode round trip",
              p36_rpc_hello_decode(wire, sizeof(wire), &rt) == 0 && memcmp(&rt, &co, sizeof(co)) == 0);
        p36_rpc_hello bad = wk; bad.il_start = 7;
        CHECK("hello ring reject hole in the middle", p36_rpc_hello_validate(&co, &bad) == P36_RPC_E_RANGE);
        bad = wk; bad.il_start = 5;
        CHECK("hello ring reject overlap with first range", p36_rpc_hello_validate(&co, &bad) == P36_RPC_E_RANGE);
        bad = wk; bad.il_end = 36;
        CHECK("hello ring reject overlap with second range", p36_rpc_hello_validate(&co, &bad) == P36_RPC_E_RANGE);
        bad = co; bad.il2_start = 3;
        CHECK("hello reject second range overlapping own first range", p36_rpc_hello_validate(&bad, &wk) == P36_RPC_E_RANGE);
        bad = co; bad.il2_start = 40; bad.il2_end = 41;
        CHECK("hello reject second range past n_logical_layer", p36_rpc_hello_validate(&bad, &wk) == P36_RPC_E_RANGE);
        bad = co; bad.il2_start = 39; bad.il2_end = 38;
        CHECK("hello reject second range reversed", p36_rpc_hello_validate(&bad, &wk) == P36_RPC_E_RANGE);
        bad = wk; bad.n_stages = 3;
        CHECK("hello reject n_stages mismatch", p36_rpc_hello_validate(&co, &bad) == P36_RPC_E_DIMS);
        bad = wk; bad.stage_id = 0;
        CHECK("hello reject equal stage_id", p36_rpc_hello_validate(&co, &bad) == P36_RPC_E_RANGE);
        bad = wk; bad.stage_id = 2;
        CHECK("hello reject stage_id out of range", p36_rpc_hello_validate(&co, &bad) == P36_RPC_E_RANGE);
        /* two-stage pair that touches but leaves layers uncovered */
        p36_rpc_hello h1 = base_hello(), h2 = base_hello();
        h1.il_start = 0; h1.il_end = 6; h1.il2_start = 34; h1.il2_end = 38; h1.n_stages = 2; h1.stage_id = 0;
        h2.il_start = 6; h2.il_end = 34; h2.n_stages = 2; h2.stage_id = 1;
        CHECK("hello pair reject uncovered tail", p36_rpc_hello_validate(&h1, &h2) == P36_RPC_E_RANGE);
        /* wire dtype must agree */
        p36_rpc_hello f1 = peer_hello(); f1.flags |= P36_RPC_HF_FP16_WIRE;
        CHECK("hello reject FP16 wire flag mismatch", p36_rpc_hello_validate(&a, &f1) == P36_RPC_E_DIMS);
        p36_rpc_hello f2 = peer_hello(); f2.flags = P36_RPC_HF_BATCH_MAX4 | P36_RPC_HF_FP16_WIRE;
        p36_rpc_hello f3 = base_hello(); f3.flags = P36_RPC_HF_BATCH_MAX4 | P36_RPC_HF_FP16_WIRE;
        CHECK("hello accept when both sides use FP16 wire", p36_rpc_hello_validate(&f3, &f2) == 0);
        /* a ring peer must not connect to a single-cut peer, in either direction */
        p36_rpc_hello rg = base_hello(), sc = peer_hello();
        rg.il_start = 0; rg.il_end = 6; rg.il2_start = 34; rg.il2_end = 40; rg.n_stages = 2; rg.stage_id = 0; rg.flags |= P36_RPC_HF_RING;
        sc.il_start = 6; sc.il_end = 34; sc.n_stages = 2; sc.stage_id = 1;   /* same ranges, RING flag missing */
        CHECK("hello reject ring vs single-cut peer", p36_rpc_hello_validate(&rg, &sc) == P36_RPC_E_DIMS &&
                                                       p36_rpc_hello_validate(&sc, &rg) == P36_RPC_E_DIMS);
        sc.flags |= P36_RPC_HF_RING;
        CHECK("hello accept ring vs ring peer", p36_rpc_hello_validate(&rg, &sc) == 0);
        /* dead-peer detection is tuned: 10 s idle, 5 s interval, 3 probes */
        int ka = 0, idle = 0, intvl = 0, cnt = 0; socklen_t sl = sizeof(int);
        getsockopt(c, SOL_SOCKET, SO_KEEPALIVE, &ka, &sl);
        sl = sizeof(int); getsockopt(c, IPPROTO_TCP, TCP_KEEPIDLE, &idle, &sl);
        sl = sizeof(int); getsockopt(c, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, &sl);
        sl = sizeof(int); getsockopt(c, IPPROTO_TCP, TCP_KEEPCNT, &cnt, &sl);
        CHECK("socket keepalive tuned 10/5/3 (dead peer found in 25 s, not 2 h 11 min)",
              ka == 1 && idle == 10 && intvl == 5 && cnt == 3);
        /* middle link of a 3-stage chain: touches one neighbour, does not cover the model */
        p36_rpc_hello m1 = base_hello(), m2 = base_hello();
        m1.il_start = 0; m1.il_end = 10; m1.n_stages = 3; m1.stage_id = 0;
        m2.il_start = 10; m2.il_end = 25; m2.n_stages = 3; m2.stage_id = 1;
        CHECK("hello chain link accepted (partial cover)", p36_rpc_hello_validate(&m1, &m2) == 0);
    }
    close(c); close(s);
}

/* ---- WORK / RESULT round trip ---- */
typedef struct { int fd; size_t n; int n_msgs; } echo_arg;

static void *echo_thread(void *p) {
    echo_arg *a = (echo_arg *)p;
    uint8_t *buf = malloc(a->n);
    for (int i = 0; i < a->n_msgs; i++) {
        uint32_t t; size_t len;
        if (p36_rpc_recv(a->fd, &t, buf, a->n, &len, NULL) != 0 || t != P36_RPC_MSG_WORK) break;
        if (p36_rpc_send(a->fd, P36_RPC_MSG_RESULT, buf, len, NULL) != 0) break;
    }
    free(buf);
    return NULL;
}

static void test_roundtrip(size_t n) {
    char name[96];
    int c, s;
    make_pair(&c, &s);
    echo_arg a = { s, n, 1 };
    pthread_t th;
    pthread_create(&th, NULL, echo_thread, &a);
    uint8_t *tx = malloc(n), *rx = malloc(n);
    fill(tx, n, (uint32_t)n);
    uint32_t t = 0; size_t len = 0;
    int r1 = p36_rpc_send(c, P36_RPC_MSG_WORK, tx, n, NULL);
    int r2 = p36_rpc_recv(c, &t, rx, n, &len, NULL);
    pthread_join(th, NULL);
    snprintf(name, sizeof(name), "WORK->RESULT round trip %zu B bit-exact", n);
    CHECK(name, r1 == 0 && r2 == 0 && t == P36_RPC_MSG_RESULT && len == n && memcmp(tx, rx, n) == 0);
    free(tx); free(rx); close(c); close(s);
}

/* ---- partial reads ---- */
typedef struct { int fd; uint8_t *data; size_t n; } drip_arg;
static void *drip_thread(void *p) {
    drip_arg *a = (drip_arg *)p;
    for (size_t i = 0; i < a->n; i++) {
        if (write(a->fd, a->data + i, 1) != 1) break;
        if (i % 16 == 15) usleep(300);
    }
    return NULL;
}

static void put_hdr(uint8_t h[12], uint32_t magic, uint32_t type, uint32_t len) {
    uint32_t w[3] = { htonl(magic), htonl(type), htonl(len) };
    memcpy(h, w, 12);
}

static void test_partial(void) {
    int c, s;
    make_pair(&c, &s);
    uint8_t msg[12 + 200];
    put_hdr(msg, P36_RPC_MAGIC, P36_RPC_MSG_WORK, 200);
    fill(msg + 12, 200, 7);
    drip_arg a = { c, msg, sizeof(msg) };
    pthread_t th;
    pthread_create(&th, NULL, drip_thread, &a);
    uint8_t rx[256]; uint32_t t = 0; size_t len = 0;
    int r = p36_rpc_recv(s, &t, rx, sizeof(rx), &len, NULL);
    pthread_join(th, NULL);
    CHECK("one-byte-at-a-time frame decodes", r == 0 && t == P36_RPC_MSG_WORK && len == 200 &&
          memcmp(rx, msg + 12, 200) == 0);
    close(c); close(s);
}

static void test_framing_errors(void) {
    int c, s;
    uint8_t h[12], rx[64]; uint32_t t; size_t len;
    make_pair(&c, &s);
    put_hdr(h, P36_RPC_MAGIC, P36_RPC_MSG_WORK, P36_RPC_MAX_PAYLOAD + 1u);
    if (write(c, h, 12) != 12) {}
    CHECK("oversized frame length rejected", p36_rpc_recv(s, &t, rx, sizeof(rx), &len, NULL) == P36_RPC_E_TOO_BIG);
    close(c); close(s);

    make_pair(&c, &s);
    put_hdr(h, 0x12345678u, P36_RPC_MSG_WORK, 4);
    if (write(c, h, 12) != 12) {}
    CHECK("bad magic rejected", p36_rpc_recv(s, &t, rx, sizeof(rx), &len, NULL) == P36_RPC_E_BAD_MAGIC);
    close(c); close(s);

    make_pair(&c, &s);
    CHECK("send over max payload rejected", p36_rpc_send(c, P36_RPC_MSG_WORK, rx, P36_RPC_MAX_PAYLOAD + 1u, NULL) == P36_RPC_E_TOO_BIG);
    close(c); close(s);

    make_pair(&c, &s);
    put_hdr(h, P36_RPC_MAGIC, P36_RPC_MSG_WORK, 1000);
    if (write(c, h, 12) != 12) {}
    uint8_t part[500]; memset(part, 0xab, sizeof(part));
    if (write(c, part, sizeof(part)) != (ssize_t)sizeof(part)) {}
    close(c);
    uint8_t *big = malloc(1000);
    CHECK("peer close mid-payload gives TRUNCATED", p36_rpc_recv(s, &t, big, 1000, &len, NULL) == P36_RPC_E_TRUNCATED);
    free(big); close(s);

    make_pair(&c, &s);
    close(c);
    CHECK("peer close between frames gives CLOSED", p36_rpc_recv(s, &t, rx, sizeof(rx), &len, NULL) == P36_RPC_E_CLOSED);
    close(s);

    make_pair(&c, &s);
    uint8_t pl[100]; memset(pl, 1, sizeof(pl));
    int r1 = p36_rpc_send(c, P36_RPC_MSG_WORK, pl, sizeof(pl), NULL);
    int r2 = p36_rpc_send(c, P36_RPC_MSG_FREE, NULL, 0, NULL);
    int r3 = p36_rpc_recv(s, &t, rx, 64, &len, NULL);
    int r4 = p36_rpc_recv(s, &t, rx, 64, &len, NULL);
    CHECK("capacity error drains payload, stream stays in sync",
          r1 == 0 && r2 == 0 && r3 == P36_RPC_E_CAPACITY && r4 == 0 && t == P36_RPC_MSG_FREE && len == 0);
    close(c); close(s);

    make_pair(&c, &s);
    p36_rpc_opts o = { 300, NULL, NULL };
    CHECK("deadline times out", p36_rpc_recv(s, &t, rx, sizeof(rx), &len, &o) == P36_RPC_E_TIMEOUT);
    close(c); close(s);
}

static int cancel_after_ticks(void *ud) { int *n = (int *)ud; return ++*n > 3; }

static void test_cancel(void) {
    int c, s, ticks = 0;
    uint8_t rx[16]; uint32_t t; size_t len;
    make_pair(&c, &s);
    p36_rpc_opts o = { 30000, cancel_after_ticks, &ticks };
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int r = p36_rpc_recv(s, &t, rx, sizeof(rx), &len, &o);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    CHECK("cancel callback aborts blocking receive", r == P36_RPC_E_CANCELLED && ms < 2000.0);
    close(c); close(s);
}

/* ---- boundary + single sendmsg ---- */
typedef struct { int fd; uint8_t *buf; size_t cap, len; uint32_t type; int rc; } rx_arg;
static void *rx_thread(void *p) {
    rx_arg *a = (rx_arg *)p;
    a->rc = p36_rpc_recv_boundary(a->fd, &a->type, a->buf, a->cap, &a->len, NULL);
    return NULL;
}

static void test_boundary(uint8_t dtype, uint32_t n_rows, uint32_t n_blocks, const char *label) {
    enum { D = 2304, STRIDE_ROWS = 8 };
    int c, s;
    make_pair(&c, &s);
    uint32_t stride = STRIDE_ROWS * D;
    float *cur = malloc(sizeof(float) * n_rows * D);
    float *blk = malloc(sizeof(float) * 4 * stride);
    fill((uint8_t *)cur, sizeof(float) * n_rows * D, 11);
    fill((uint8_t *)blk, sizeof(float) * 4 * stride, 13);
    p36_rpc_boundary_hdr h;
    memset(&h, 0, sizeof(h));
    h.il = 6; h.pass = -1; h.n_rows = (uint8_t)n_rows; h.n_blocks = (uint8_t)n_blocks;
    h.prelude_n_blocks = (uint8_t)n_blocks; h.dtype = dtype; h.flags = P36_RPC_F_ROWS; h.seq_id = 42;
    h.n_tok = (uint16_t)n_rows;
    p36_rpc_row_desc rows[4];
    for (uint32_t i = 0; i < n_rows; i++) { rows[i].slot_id = i; rows[i].pos = 100 + i; }
    size_t need = p36_rpc_boundary_bytes(n_rows, n_blocks, D, dtype);
    rx_arg a = { s, malloc(need), need, 0, 0, 0 };
    pthread_t th;
    pthread_create(&th, NULL, rx_thread, &a);
    unsigned long before = __atomic_load_n(&p36_rpc_sendmsg_calls, __ATOMIC_RELAXED);
    int rc = p36_rpc_send_boundary(c, P36_RPC_MSG_WORK, &h, rows, cur, blk, stride, D, NULL);
    unsigned long used = __atomic_load_n(&p36_rpc_sendmsg_calls, __ATOMIC_RELAXED) - before;
    pthread_join(th, NULL);

    char name[128];
    snprintf(name, sizeof(name), "boundary %s sent with exactly one sendmsg (%lu, %zu B)", label, used, need);
    CHECK(name, rc == 0 && used == 1 && a.rc == 0 && a.len == need && a.type == P36_RPC_MSG_WORK);

    p36_rpc_boundary_hdr oh; p36_rpc_row_desc orows[4];
    float *ocur = malloc(sizeof(float) * n_rows * D);
    float *oblk = calloc(4u * stride, sizeof(float));
    int ur = p36_rpc_boundary_unpack(a.buf, a.len, &oh, orows, ocur, oblk, stride, D);
    int same = ur == 0 && oh.seq_id == 42 && oh.n_rows == n_rows && oh.n_blocks == n_blocks &&
               memcmp(rows, orows, n_rows * sizeof(rows[0])) == 0;
    if (dtype == P36_RPC_DTYPE_FP32 && same) {
        same = memcmp(cur, ocur, sizeof(float) * n_rows * D) == 0;
        for (uint32_t b = 0; b < n_blocks && same; b++)
            same = memcmp(blk + (size_t)b * stride, oblk + (size_t)b * stride, sizeof(float) * n_rows * D) == 0;
    }
    snprintf(name, sizeof(name), "boundary %s decodes%s", label, dtype == P36_RPC_DTYPE_FP32 ? " bit-exact" : "");
    CHECK(name, same);

    /* capacity check on the receive side */
    free(a.buf); free(ocur); free(oblk); free(cur); free(blk);
    close(c); close(s);
}

static void test_single_sendmsg_plain(void) {
    int c, s;
    make_pair(&c, &s);
    size_t n = 153600;
    uint8_t *tx = malloc(n), *rx = malloc(n);
    fill(tx, n, 5);
    rx_arg a = { s, rx, n, 0, 0, 0 };
    pthread_t th;
    pthread_create(&th, NULL, rx_thread, &a);
    unsigned long before = __atomic_load_n(&p36_rpc_sendmsg_calls, __ATOMIC_RELAXED);
    int rc = p36_rpc_send(c, P36_RPC_MSG_WORK, tx, n, NULL);
    unsigned long used = __atomic_load_n(&p36_rpc_sendmsg_calls, __ATOMIC_RELAXED) - before;
    pthread_join(th, NULL);
    CHECK("153600 B frame sent with exactly one sendmsg", rc == 0 && used == 1 && a.rc == 0 && a.len == n && memcmp(tx, rx, n) == 0);
    free(tx); free(rx); close(c); close(s);
}

/* ---- prefill chunk through the transport ---- */
static p36_rpc_boundary_hdr prefill_hdr(uint32_t n_tok, uint32_t n_blocks) {
    p36_rpc_boundary_hdr h;
    memset(&h, 0, sizeof(h));
    h.il = 6; h.pass = -1; h.n_rows = 1; h.n_blocks = (uint8_t)n_blocks;
    h.prelude_n_blocks = (uint8_t)n_blocks; h.dtype = P36_RPC_DTYPE_FP32;
    h.flags = P36_RPC_F_PREFILL | P36_RPC_F_ROWS; h.seq_id = 7; h.n_tok = (uint16_t)n_tok;
    return h;
}

static void test_prefill_big(void) {
    enum { D = 2304, NTOK = 1024 };
    int c, s;
    make_pair(&c, &s);
    size_t vec = (size_t)NTOK * D;
    uint32_t stride = (uint32_t)vec;
    float *cur = malloc(sizeof(float) * vec);
    float *blk = malloc(sizeof(float) * 4 * vec);
    fill((uint8_t *)cur, sizeof(float) * vec, 21);
    fill((uint8_t *)blk, sizeof(float) * 4 * vec, 23);
    p36_rpc_boundary_hdr h = prefill_hdr(NTOK, 4);
    p36_rpc_row_desc row = { 3, 2048 };
    size_t need = p36_rpc_boundary_bytes_v2(&h, D);
    rx_arg a = { s, malloc(need), need, 0, 0, 0 };
    pthread_t th;
    pthread_create(&th, NULL, rx_thread, &a);
    int rc = p36_rpc_send_boundary(c, P36_RPC_MSG_WORK, &h, &row, cur, blk, stride, D, NULL);
    pthread_join(th, NULL);
    char name[160];
    snprintf(name, sizeof(name), "prefill 1024 tok x 4 blocks (%zu B) arrives as one message", need);
    CHECK(name, rc == 0 && a.rc == 0 && a.len == need && a.type == P36_RPC_MSG_WORK &&
                need > 40u * 1024u * 1024u && need < P36_RPC_MAX_PAYLOAD);

    p36_rpc_boundary_hdr oh; p36_rpc_row_desc orow;
    float *ocur = malloc(sizeof(float) * vec);
    float *oblk = malloc(sizeof(float) * 4 * vec);
    int ur = p36_rpc_boundary_unpack(a.buf, a.len, &oh, &orow, ocur, oblk, stride, D);
    int same = ur == 0 && oh.n_tok == NTOK && oh.n_rows == 1 && (oh.flags & P36_RPC_F_PREFILL) &&
               orow.slot_id == 3 && orow.pos == 2048 &&
               memcmp(cur, ocur, sizeof(float) * vec) == 0 &&
               memcmp(blk, oblk, sizeof(float) * 4 * vec) == 0;
    CHECK("prefill 1024 tok x 4 blocks decodes bit-exact", same);
    free(a.buf); free(ocur); free(oblk); free(cur); free(blk);
    close(c); close(s);
}

static void test_over_frame_cap(void) {
    enum { D = 2304, NTOK = 1536 };
    int c, s;
    make_pair(&c, &s);
    size_t vec = (size_t)NTOK * D;
    float *cur = calloc(vec, sizeof(float));
    float *blk = calloc(4 * vec, sizeof(float));
    p36_rpc_boundary_hdr h = prefill_hdr(NTOK, 4);
    p36_rpc_row_desc row = { 0, 0 };
    size_t need = p36_rpc_boundary_bytes_v2(&h, D);
    unsigned long before = __atomic_load_n(&p36_rpc_sendmsg_calls, __ATOMIC_RELAXED);
    int rc = p36_rpc_send_boundary(c, P36_RPC_MSG_WORK, &h, &row, cur, blk, (uint32_t)vec, D, NULL);
    unsigned long used = __atomic_load_n(&p36_rpc_sendmsg_calls, __ATOMIC_RELAXED) - before;
    char name[160];
    snprintf(name, sizeof(name), "message of %zu B above 64 MiB cap refused with TOO_BIG, nothing sent", need);
    CHECK(name, need > P36_RPC_MAX_PAYLOAD && rc == P36_RPC_E_TOO_BIG && used == 0);
    /* a normal message still works on the same socket afterwards */
    h = prefill_hdr(1, 0);
    uint8_t buf[256]; rx_arg a = { s, buf, sizeof(buf), 0, 0, 0 };
    pthread_t th;
    pthread_create(&th, NULL, rx_thread, &a);
    rc = p36_rpc_send_boundary(c, P36_RPC_MSG_WORK, &h, &row, cur, NULL, 0, 8, NULL);
    pthread_join(th, NULL);
    CHECK("stream still in sync after refused oversize message", rc == 0 && a.rc == 0 &&
          a.len == p36_rpc_boundary_bytes_v2(&h, 8));
    free(cur); free(blk); close(c); close(s);
}

/* ---- send deadline and cancel (peer never reads) ---- */
static double since_ms(const struct timespec *t0) {
    struct timespec t1;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (t1.tv_sec - t0->tv_sec) * 1e3 + (t1.tv_nsec - t0->tv_nsec) / 1e6;
}

static void test_send_deadline(void) {
    int c, s;
    make_pair(&c, &s);
    size_t n = 16u * 1024u * 1024u;
    uint8_t *tx = calloc(1, n);
    p36_rpc_opts o = { 1000, NULL, NULL };
    struct timespec t0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int rc = p36_rpc_send(c, P36_RPC_MSG_WORK, tx, n, &o);
    double ms = since_ms(&t0);
    char name[128];
    /* Bytes were already written, so the timeout is reported as STREAM_BROKEN. */
    snprintf(name, sizeof(name), "16 MiB send, peer not reading, 1000 ms deadline: rc %d after %.0f ms", rc, ms);
    CHECK(name, rc == P36_RPC_E_STREAM_BROKEN && ms < 1500.0 && ms >= 900.0);
    free(tx); close(c); close(s);
}

static void test_send_deadline_nothing_written(void) {
    int c, s;
    make_pair(&c, &s);
    /* Fill both socket buffers with raw bytes until the kernel refuses. */
    uint8_t junk[65536];
    memset(junk, 0, sizeof(junk));
    for (;;) {
        ssize_t w = send(c, junk, sizeof(junk), MSG_DONTWAIT | MSG_NOSIGNAL);
        if (w <= 0) break;
    }
    uint8_t pl[64] = {0};
    p36_rpc_opts o = { 300, NULL, NULL };
    struct timespec t0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int rc = p36_rpc_send(c, P36_RPC_MSG_WORK, pl, sizeof(pl), &o);
    double ms = since_ms(&t0);
    CHECK("send with a full buffer and nothing written gives plain TIMEOUT within 1.5x",
          rc == P36_RPC_E_TIMEOUT && ms < 450.0);
    close(c); close(s);
}

static int cancel_always(void *ud) { (void)ud; return 1; }
static int cancel_after_100ms(void *ud) {
    struct timespec *t0 = (struct timespec *)ud;
    return since_ms(t0) > 100.0;
}

static void test_send_cancel(void) {
    int c, s;
    make_pair(&c, &s);
    size_t n = 16u * 1024u * 1024u;
    uint8_t *tx = calloc(1, n);
    struct timespec t0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    p36_rpc_opts o = { 30000, cancel_after_100ms, &t0 };
    int rc = p36_rpc_send(c, P36_RPC_MSG_WORK, tx, n, &o);
    double ms = since_ms(&t0);
    char name[128];
    snprintf(name, sizeof(name), "cancel aborts a blocked 16 MiB send: rc %d after %.0f ms", rc, ms);
    CHECK(name, rc == P36_RPC_E_STREAM_BROKEN && ms < 1000.0);

    /* cancel that fires at once, nothing can be written to a full buffer */
    uint8_t junk[65536];
    memset(junk, 0, sizeof(junk));
    for (;;) {
        ssize_t w = send(c, junk, sizeof(junk), MSG_DONTWAIT | MSG_NOSIGNAL);
        if (w <= 0) break;
    }
    p36_rpc_opts o2 = { 30000, cancel_always, NULL };
    clock_gettime(CLOCK_MONOTONIC, &t0);
    rc = p36_rpc_send(c, P36_RPC_MSG_WORK, tx, 64, &o2);
    ms = since_ms(&t0);
    CHECK("cancel with nothing written gives plain CANCELLED", rc == P36_RPC_E_CANCELLED && ms < 1000.0);
    free(tx); close(c); close(s);
}

/* ---- idle timeout vs mid-message deadline ---- */
typedef struct { int fd; int pause_ms; } pause_arg;
static void *pause_sender(void *p) {
    pause_arg *a = (pause_arg *)p;
    uint8_t pl[32]; memset(pl, 9, sizeof(pl));
    p36_rpc_send(a->fd, P36_RPC_MSG_WORK, pl, sizeof(pl), NULL);
    usleep((useconds_t)a->pause_ms * 1000);
    p36_rpc_send(a->fd, P36_RPC_MSG_WORK, pl, sizeof(pl), NULL);
    return NULL;
}

static void test_idle(void) {
    int c, s;
    uint8_t rx[64]; uint32_t t; size_t len;
    struct timespec t0;

    /* bounded idle timeout cuts off a silent peer */
    p36_rpc_set_idle_timeout_ms(300);
    make_pair(&c, &s);
    p36_rpc_opts o = { 5000, NULL, NULL };
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int rc = p36_rpc_recv(s, &t, rx, sizeof(rx), &len, &o);
    double ms = since_ms(&t0);
    CHECK("idle timeout 300 ms cuts off a silent peer (deadline 5 s)", rc == P36_RPC_E_TIMEOUT && ms < 600.0);
    close(c); close(s);

    /* idle disabled: a 2 s pause between messages is survived, deadline 1 s */
    p36_rpc_set_idle_timeout_ms(0);
    make_pair(&c, &s);
    pause_arg pa = { c, 2000 };
    pthread_t th;
    pthread_create(&th, NULL, pause_sender, &pa);
    p36_rpc_opts o1 = { 1000, NULL, NULL };
    int r1 = p36_rpc_recv(s, &t, rx, sizeof(rx), &len, &o1);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    int r2 = p36_rpc_recv(s, &t, rx, sizeof(rx), &len, &o1);
    ms = since_ms(&t0);
    pthread_join(th, NULL);
    CHECK("idle disabled survives a 2 s pause between messages", r1 == 0 && r2 == 0 && ms > 1500.0);
    close(c); close(s);

    /* idle disabled: header then silence is cut off by the 1 s mid-message deadline */
    make_pair(&c, &s);
    uint8_t h[12];
    put_hdr(h, P36_RPC_MAGIC, P36_RPC_MSG_WORK, 100);
    if (write(c, h, 12) != 12) {}
    clock_gettime(CLOCK_MONOTONIC, &t0);
    rc = p36_rpc_recv(s, &t, rx, sizeof(rx), &len, &o1);
    ms = since_ms(&t0);
    CHECK("header then stall is cut off by the 1 s mid-message deadline",
          rc == P36_RPC_E_TIMEOUT && ms >= 900.0 && ms < 1500.0);
    close(c); close(s);

    /* idle disabled: cancel still aborts the idle wait */
    make_pair(&c, &s);
    int ticks = 0;
    p36_rpc_opts oc = { 1000, cancel_after_ticks, &ticks };
    rc = p36_rpc_recv(s, &t, rx, sizeof(rx), &len, &oc);
    CHECK("idle wait forever still honours cancel", rc == P36_RPC_E_CANCELLED);
    close(c); close(s);

    /* peer close during idle wait is CLOSED, not a hang */
    make_pair(&c, &s);
    close(c);
    rc = p36_rpc_recv(s, &t, rx, sizeof(rx), &len, &o1);
    CHECK("idle wait forever sees peer close as CLOSED", rc == P36_RPC_E_CLOSED);
    close(s);
}

/* ---- latency (info only) ---- */
static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void info_latency(void) {
    enum { N = 1000, SZ = 18432 };
    int c, s;
    make_pair(&c, &s);
    echo_arg a = { s, SZ, N };
    pthread_t th;
    pthread_create(&th, NULL, echo_thread, &a);
    uint8_t *tx = malloc(SZ), *rx = malloc(SZ);
    fill(tx, SZ, 3);
    double *lat = malloc(sizeof(double) * N);
    for (int i = 0; i < N; i++) {
        struct timespec t0, t1; uint32_t t; size_t len;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        if (p36_rpc_send(c, P36_RPC_MSG_WORK, tx, SZ, NULL) != 0 ||
            p36_rpc_recv(c, &t, rx, SZ, &len, NULL) != 0) { lat[i] = -1; break; }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        lat[i] = (t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3;
    }
    pthread_join(th, NULL);
    qsort(lat, N, sizeof(double), cmp_d);
    printf("INFO 1000 x 18432 B loopback round trips: p50 %.1f us, p99 %.1f us (min %.1f, max %.1f)\n",
           lat[N / 2], lat[(N * 99) / 100], lat[0], lat[N - 1]);
    free(lat); free(tx); free(rx); close(c); close(s);
}

/* ---- optional shared-secret authentication ---- */
static void to_hex(const uint8_t *b, size_t n, char *out) {
    for (size_t i = 0; i < n; i++) sprintf(out + 2 * i, "%02x", b[i]);
}
typedef struct { int fd; const uint8_t *secret; size_t slen; const p36_rpc_hello *local, *peer; int rc; } auth_arg;
static void *auth_accept_thread(void *p) {
    auth_arg *a = (auth_arg *)p;
    p36_rpc_opts o = { .deadline_ms = 3000 };
    a->rc = p36_rpc_auth_accept(a->fd, a->secret, a->slen, a->local, a->peer, &o);
    if (a->rc != 0) shutdown(a->fd, SHUT_RDWR);   /* a failed acceptor closes, like p36-stage does by exiting */
    return NULL;
}
static int run_auth(const char *sec_a, const char *sec_c) {
    int c, s;
    make_pair(&c, &s);
    p36_rpc_hello ha = base_hello(), hc = peer_hello();
    ha.flags |= P36_RPC_HF_AUTH; hc.flags |= P36_RPC_HF_AUTH;
    auth_arg a = { s, (const uint8_t *)sec_a, strlen(sec_a), &ha, &hc, 99 };
    pthread_t th;
    pthread_create(&th, NULL, auth_accept_thread, &a);
    p36_rpc_opts o = { .deadline_ms = 3000 };
    int rc_c = p36_rpc_auth_connect(c, (const uint8_t *)sec_c, strlen(sec_c), &hc, &ha, &o);
    pthread_join(th, NULL);
    close(c); close(s);
    return (a.rc == 0 && rc_c == 0) ? 0 : (a.rc != 0 ? a.rc : rc_c);
}
static void test_auth(void) {
    uint8_t d[32]; char hx[65];
    p36_rpc_sha256((const uint8_t *)"abc", 3, d); to_hex(d, 32, hx);
    CHECK("sha256 abc", !strcmp(hx, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    p36_rpc_sha256((const uint8_t *)"", 0, d); to_hex(d, 32, hx);
    CHECK("sha256 empty", !strcmp(hx, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
    const char *two = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    p36_rpc_sha256((const uint8_t *)two, strlen(two), d); to_hex(d, 32, hx);
    CHECK("sha256 two blocks", !strcmp(hx, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"));
    uint8_t k1[20]; memset(k1, 0x0b, sizeof(k1));
    p36_rpc_hmac_sha256(k1, sizeof(k1), (const uint8_t *)"Hi There", 8, d); to_hex(d, 32, hx);
    CHECK("hmac-sha256 RFC 4231 case 1", !strcmp(hx, "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"));
    const char *q = "what do ya want for nothing?";
    p36_rpc_hmac_sha256((const uint8_t *)"Jefe", 4, (const uint8_t *)q, strlen(q), d); to_hex(d, 32, hx);
    CHECK("hmac-sha256 RFC 4231 case 2", !strcmp(hx, "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"));
    uint8_t k6[131]; memset(k6, 0xaa, sizeof(k6));
    const char *big = "Test Using Larger Than Block-Size Key - Hash Key First";
    p36_rpc_hmac_sha256(k6, sizeof(k6), (const uint8_t *)big, strlen(big), d); to_hex(d, 32, hx);
    CHECK("hmac-sha256 RFC 4231 case 6 (key longer than a block)", !strcmp(hx, "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"));

    CHECK("auth: same secret on both sides succeeds", run_auth("correct horse battery", "correct horse battery") == 0);
    CHECK("auth: wrong secret on the connector is refused", run_auth("correct horse battery", "correct horse batterY") != 0);
    CHECK("auth: wrong secret on the acceptor is refused", run_auth("another secret", "correct horse battery") != 0);
    p36_rpc_hello w = base_hello(), x = peer_hello();
    w.flags |= P36_RPC_HF_AUTH;
    CHECK("hello: one side with a secret and one without is refused (no downgrade)",
          p36_rpc_hello_validate(&w, &x) == P36_RPC_E_AUTH && p36_rpc_hello_validate(&x, &w) == P36_RPC_E_AUTH);
    x.flags |= P36_RPC_HF_AUTH;
    CHECK("hello: both sides with a secret is accepted", p36_rpc_hello_validate(&w, &x) == 0);

    const char *tmp = getenv("TMPDIR");
    if (!tmp || !*tmp) tmp = "/tmp";
    char path[512], p2[512], missing[512];
    snprintf(path, sizeof(path), "%.400s/p36_auth_test_XXXXXX", tmp);
    snprintf(p2, sizeof(p2), "%.400s/p36_auth_long_XXXXXX", tmp);
    snprintf(missing, sizeof(missing), "%.400s/p36_no_such_secret_file", tmp);
    int fd = mkstemp(path);
    uint8_t sec[64];
    CHECK("secret file: temporary file created (set TMPDIR to a writable directory)", fd >= 0);
    if (fd >= 0) {
        CHECK("secret file: written", write(fd, "my secret  \nsecond line ignored\n", 32) == 32);
        close(fd);
        chmod(path, 0600);
        CHECK("secret file: first line, trailing blanks removed", p36_rpc_load_secret(path, sec, sizeof(sec)) == 9 && !memcmp(sec, "my secret", 9));
        chmod(path, 0644);
        CHECK("secret file: readable by others is refused", p36_rpc_load_secret(path, sec, sizeof(sec)) == P36_RPC_E_AUTH);
        chmod(path, 0600);
        CHECK("secret file: truncate to empty", truncate(path, 0) == 0);
        CHECK("secret file: empty is refused", p36_rpc_load_secret(path, sec, sizeof(sec)) == P36_RPC_E_AUTH);
        unlink(path);
    }
    {   /* a secret longer than the buffer is refused, not cut */
        int f2 = mkstemp(p2);
        CHECK("secret file: second temporary file created", f2 >= 0);
        if (f2 >= 0) {
            char longs[100]; memset(longs, 'x', sizeof(longs));
            CHECK("secret file: long secret written", write(f2, longs, sizeof(longs)) == (ssize_t)sizeof(longs));
            close(f2); chmod(p2, 0600);
            CHECK("secret file: longer than the buffer is refused", p36_rpc_load_secret(p2, sec, 64) == P36_RPC_E_AUTH);
            CHECK("secret file: exactly buffer sized is accepted", (truncate(p2, 64) == 0) && p36_rpc_load_secret(p2, sec, 64) == 64);
            unlink(p2);
        }
    }
    CHECK("secret file: missing file is an error", p36_rpc_load_secret(missing, sec, sizeof(sec)) < 0);
}

/* ---- model fingerprint ---- */
typedef struct { unsigned char *p; size_t n, cap; } gbuf;
static void gb_put(gbuf *b, const void *src, size_t n) {
    if (b->n + n > b->cap) { b->cap = (b->n + n) * 2; b->p = realloc(b->p, b->cap); }
    if (src) memcpy(b->p + b->n, src, n); else memset(b->p + b->n, 0, n);
    b->n += n;
}
static void gb_u32(gbuf *b, uint32_t v) { gb_put(b, &v, 4); }
static void gb_u64(gbuf *b, uint64_t v) { gb_put(b, &v, 8); }
static void gb_str(gbuf *b, const char *s) { gb_u64(b, strlen(s)); gb_put(b, s, strlen(s)); }

/* A GGUF v3 file: a string, a u32 and a string array of n_vocab entries (the tokenizer list is what makes real headers
 * many MiB), two tensors, then data_bytes of tensor data. */
static gbuf make_gguf(const char *name, uint32_t tensor_type, uint32_t n_vocab, uint64_t data_bytes) {
    gbuf b = {0};
    gb_put(&b, "GGUF", 4); gb_u32(&b, 3);
    gb_u64(&b, 2); gb_u64(&b, 3);
    gb_str(&b, "general.name"); gb_u32(&b, 8); gb_str(&b, name);
    gb_str(&b, "test.block_count"); gb_u32(&b, 4); gb_u32(&b, 46);
    gb_str(&b, "tokenizer.ggml.tokens"); gb_u32(&b, 9); gb_u32(&b, 8); gb_u64(&b, n_vocab);
    for (uint32_t i = 0; i < n_vocab; i++) { char t[32]; snprintf(t, sizeof(t), "tok%08u", i); gb_str(&b, t); }
    gb_str(&b, "a.weight"); gb_u32(&b, 2); gb_u64(&b, 64); gb_u64(&b, 64); gb_u32(&b, tensor_type); gb_u64(&b, 0);
    gb_str(&b, "b.weight"); gb_u32(&b, 1); gb_u64(&b, 64); gb_u32(&b, 0); gb_u64(&b, 16384);
    while (b.n % 32) gb_put(&b, NULL, 1);
    size_t d0 = b.n;
    gb_put(&b, NULL, (size_t)data_bytes);
    for (uint64_t i = 0; i < data_bytes; i++) b.p[d0 + i] = (unsigned char)(i * 131u + 7u);
    return b;
}

static bool write_file(const char *path, const void *p, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) return false;
    bool ok = fwrite(p, 1, n, f) == n;
    return fclose(f) == 0 && ok;
}

static uint64_t fp_of(const char *path, const gbuf *b) {
    if (!write_file(path, b->p, b->n)) return 0;
    return p36_rpc_model_fingerprint(path);
}

static void test_model_fingerprint(void) {
    const char *tmp = getenv("TMPDIR");
    if (!tmp || !*tmp) tmp = "/tmp";
    char dir[512], path[600];
    snprintf(dir, sizeof(dir), "%.400s/p36_fp_test_XXXXXX", tmp);
    CHECK("fingerprint: temporary directory created (set TMPDIR to a writable directory)", mkdtemp(dir) != NULL);
    snprintf(path, sizeof(path), "%s/m.gguf", dir);

    /* ~5.5 MiB header (past the 4 MiB the old fingerprint read), 2 MiB of data */
    const uint32_t nv = 360000;
    const uint64_t data = 2ull << 20;
    gbuf base = make_gguf("modelA", 1, nv, data);
    const uint64_t fa = fp_of(path, &base), fa2 = p36_rpc_model_fingerprint(path);
    CHECK("fingerprint: GGUF file is fingerprinted", fa != 0);
    CHECK("fingerprint: stable for the same file", fa == fa2);

    gbuf g = make_gguf("modelB", 1, nv, data);
    CHECK("fingerprint: a metadata value of the same length changes it", fp_of(path, &g) != fa);
    free(g.p);

    g = make_gguf("modelA", 8, nv, data);
    CHECK("fingerprint: a tensor type in the tensor-info block changes it", fp_of(path, &g) != fa);
    free(g.p);

    g = make_gguf("modelA", 1, nv, data);
    char want[32];
    snprintf(want, sizeof(want), "tok%08u", nv - 1);   /* the last tokenizer entry */
    size_t last_tok = 0;
    for (size_t i = g.n - (size_t)data; i-- > 0;)
        if (!memcmp(g.p + i, want, strlen(want))) { last_tok = i + strlen(want) - 1; break; }
    CHECK("fingerprint: test header reaches past 4 MiB", last_tok > (4u << 20));
    g.p[last_tok] ^= 1;
    CHECK("fingerprint: a header byte past 4 MiB changes it", fp_of(path, &g) != fa);
    free(g.p);

    g = make_gguf("modelA", 1, nv, data);
    g.p[g.n - 1] ^= 0xFF;
    CHECK("fingerprint: the last tensor-data byte changes it", fp_of(path, &g) != fa);
    free(g.p);

    g = make_gguf("modelA", 1, nv, data);
    g.p[g.n - (size_t)data + 4096] ^= 0xFF;
    CHECK("fingerprint: tensor data outside the last 1 MiB is not read (cost stays a few MiB)", fp_of(path, &g) == fa);
    free(g.p);

    g = make_gguf("modelA", 1, nv, data);
    gb_put(&g, "x", 1);
    CHECK("fingerprint: the file size changes it", fp_of(path, &g) != fa);
    free(g.p);

    CHECK("fingerprint: header cut short is refused", write_file(path, base.p, 100000) && p36_rpc_model_fingerprint(path) == 0);
    gbuf bad = make_gguf("modelA", 1, 4, 1024);
    memcpy(bad.p, "GGUX", 4);
    CHECK("fingerprint: wrong magic is refused", fp_of(path, &bad) == 0);
    memcpy(bad.p, "GGUF", 4);
    bad.p[4] = 1;
    CHECK("fingerprint: GGUF v1 is refused", fp_of(path, &bad) == 0);
    free(bad.p);
    CHECK("fingerprint: a directory is refused (its st_size is no model identity)", p36_rpc_model_fingerprint(dir) == 0);
    unlink(path);
    CHECK("fingerprint: a missing file is refused", p36_rpc_model_fingerprint(path) == 0);
    CHECK("fingerprint: NULL is refused", p36_rpc_model_fingerprint(NULL) == 0);
    rmdir(dir);
    free(base.p);
}

int main(void) {
    test_model_fingerprint();
    test_auth();
    test_hello();
    test_roundtrip(18432);
    test_roundtrip(36864);
    test_roundtrip(153600);
    test_partial();
    test_framing_errors();
    test_cancel();
    test_single_sendmsg_plain();
    test_boundary(P36_RPC_DTYPE_FP32, 1, 1, "FP32 1 row 1 block");
    test_boundary(P36_RPC_DTYPE_FP32, 4, 4, "FP32 4 rows 4 blocks");
    test_boundary(P36_RPC_DTYPE_FP16, 2, 3, "FP16 2 rows 3 blocks");
    test_prefill_big();
    test_over_frame_cap();
    test_send_deadline();
    test_send_deadline_nothing_written();
    test_send_cancel();
    test_idle(); /* sets the process-wide idle timeout, keep after the others */
    info_latency();
    printf("%s (%d failure%s)\n", failures ? "RESULT FAIL" : "RESULT OK", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
