/* Checkpoint replication, see p36_ckpt_rep.h. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "p36_ckpt_rep.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "p36_ckpt.h"
#include "p36_rpc.h"

#define REP_BEGIN 30u
#define REP_DATA 31u
#define REP_END 32u
#define REP_COMMIT 33u
#define REP_CHUNK (8u * 1024u * 1024u)

typedef struct { uint32_t slot, il_start, il_end, pad; uint64_t len; uint32_t crc, pad2; char name[64]; } rep_begin_t;
typedef struct { uint32_t slot, il_start, il_end, manifest_len; } rep_commit_t;
typedef struct { uint32_t slot, il_start, il_end; char name[64]; uint64_t len; uint32_t crc; } rep_sent_t;
typedef struct { uint32_t slot, il_start, il_end; } rep_key_t;

struct p36_ckpt_rep {
    char root[512], host[64];
    int port;
    uint8_t secret[256];
    size_t slen;
    bool sender, stop;
    pthread_t th;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    /* sender */
    int fd;
    rep_key_t pend[32];
    int n_pend;
    rep_sent_t *sent;
    int n_sent, cap_sent;
    int acked;
    /* receiver */
    int lfd;
    uint64_t cap_bytes;
};

static bool rep_name_ok(const char *n) {   /* kv.<digits>-<digits> or tail.<digits>, nothing else: no path can escape the slot directory */
    if (!strncmp(n, "kv.", 3)) { for (const char *c = n + 3; *c; c++) if (!((*c >= '0' && *c <= '9') || *c == '-')) return false; return n[3] != 0; }
    if (!strncmp(n, "tail.", 5)) { for (const char *c = n + 5; *c; c++) if (!(*c >= '0' && *c <= '9')) return false; return n[5] != 0; }
    return false;
}

static void make_hello(p36_rpc_hello *h, bool auth) {
    memset(h, 0, sizeof(*h));
    h->version = P36_RPC_VERSION;
    h->flags = auth ? P36_RPC_HF_AUTH : 0u;
}

/* ---------------- sender ---------------- */
static bool sent_has(p36_ckpt_rep *r, const rep_key_t *k, const char *name, uint64_t len, uint32_t crc) {
    for (int i = 0; i < r->n_sent; i++) {
        const rep_sent_t *s = &r->sent[i];
        if (s->slot == k->slot && s->il_start == k->il_start && s->il_end == k->il_end && s->len == len && s->crc == crc && !strcmp(s->name, name)) return true;
    }
    return false;
}
static void sent_add(p36_ckpt_rep *r, const rep_key_t *k, const char *name, uint64_t len, uint32_t crc) {
    if (sent_has(r, k, name, len, crc)) return;
    if (r->n_sent == r->cap_sent) { r->cap_sent = r->cap_sent ? r->cap_sent * 2 : 64; r->sent = realloc(r->sent, (size_t)r->cap_sent * sizeof(*r->sent)); }
    rep_sent_t *s = &r->sent[r->n_sent++];
    s->slot = k->slot; s->il_start = k->il_start; s->il_end = k->il_end; s->len = len; s->crc = crc;
    snprintf(s->name, sizeof(s->name), "%s", name);
}

static void sender_disconnect(p36_ckpt_rep *r) {
    if (r->fd >= 0) { close(r->fd); r->fd = -1; }
    r->n_sent = 0;   /* a new connection may lead to an empty spare: resend everything */
}

static int sender_connect(p36_ckpt_rep *r) {
    if (r->fd >= 0) return 0;
    int fd = p36_rpc_connect(r->host, r->port, 3000);
    if (fd < 0) return -1;
    p36_rpc_hello local, peer;
    make_hello(&local, r->slen > 0);
    memset(&peer, 0, sizeof(peer));
    p36_rpc_opts ho = { .deadline_ms = 10000 };
    int rc = p36_rpc_send_hello(fd, &local, &ho);
    if (rc == 0) rc = p36_rpc_recv_hello(fd, &peer, &ho);
    if (rc == 0 && ((local.flags ^ peer.flags) & P36_RPC_HF_AUTH)) rc = P36_RPC_E_AUTH;
    if (rc == 0 && r->slen) rc = p36_rpc_auth_connect(fd, r->secret, r->slen, &local, &peer, &ho);
    if (rc != 0) { close(fd); return -1; }
    r->fd = fd;
    return 0;
}

static int send_file(p36_ckpt_rep *r, const rep_key_t *k, const char *dir, const p36_ckpt_kvfile *f) {
    char path[1100];
    int pn = snprintf(path, sizeof(path), "%s/%s", dir, f->name);
    if (pn < 0 || (size_t)pn >= sizeof(path)) return -1;   /* never open a truncated path */
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    rep_begin_t b;
    memset(&b, 0, sizeof(b));
    b.slot = k->slot; b.il_start = k->il_start; b.il_end = k->il_end; b.len = f->len; b.crc = f->crc;
    snprintf(b.name, sizeof(b.name), "%s", f->name);
    p36_rpc_opts so = { .deadline_ms = 120000 };
    int rc = p36_rpc_send(r->fd, REP_BEGIN, &b, sizeof(b), &so);
    uint8_t *buf = malloc(REP_CHUNK);
    uint64_t left = f->len;
    while (rc == 0 && left > 0 && buf) {
        size_t n = left < REP_CHUNK ? (size_t)left : REP_CHUNK;
        if (fread(buf, 1, n, fp) != n) { rc = -1; break; }
        rc = p36_rpc_send(r->fd, REP_DATA, buf, n, &so);
        left -= n;
    }
    free(buf);
    fclose(fp);
    if (rc == 0) rc = p36_rpc_send(r->fd, REP_END, "", 0, &so);
    return rc;
}

static bool read_manifest(const char *dir, char **txt, size_t *len) {
    char p[1100];
    int pn = snprintf(p, sizeof(p), "%s/manifest", dir);
    if (pn < 0 || (size_t)pn >= sizeof(p)) return false;
    FILE *f = fopen(p, "rb");
    if (!f) return false;
    char *t = malloc(1u << 20);
    size_t n = t ? fread(t, 1, (1u << 20) - 1u, f) : 0;
    fclose(f);
    if (!t || n == 0) { free(t); return false; }
    *txt = t; *len = n;
    return true;
}

static void replicate_one(p36_ckpt_rep *r, const rep_key_t *k) {
    char err[160] = {0};
    p36_ckpt_info info;
    char dir[1100];
    snprintf(dir, sizeof(dir), "%s/slot%u_%u_%u", r->root, k->slot, k->il_start, k->il_end);
    char *m1 = NULL;
    size_t m1n = 0;
    if (!read_manifest(dir, &m1, &m1n)) return;
    if (p36_ckpt_load(r->root, k->slot, k->il_start, k->il_end, false, &info, err, sizeof(err)) != 0) { free(m1); return; }
    if (sender_connect(r) != 0) { p36_ckpt_info_free(&info); free(m1); return; }
    int rc = 0;
    for (uint32_t i = 0; i <= info.n_kv && rc == 0; i++) {
        p36_ckpt_kvfile tf;
        const p36_ckpt_kvfile *f;
        if (i < info.n_kv) f = &info.kv[i];
        else { memset(&tf, 0, sizeof(tf)); snprintf(tf.name, sizeof(tf.name), "%s", info.tail_name); tf.len = info.tail_len; tf.crc = info.tail_crc; f = &tf; }
        if (sent_has(r, k, f->name, f->len, f->crc)) continue;
        rc = send_file(r, k, dir, f);
    }
    char *m2 = NULL;
    size_t m2n = 0;
    if (rc == 0 && (!read_manifest(dir, &m2, &m2n) || m2n != m1n || memcmp(m1, m2, m1n) != 0)) rc = 1;   /* a newer commit happened meanwhile: its own notification replicates it */
    if (rc == 0) {
        size_t tot = sizeof(rep_commit_t) + m1n;
        uint8_t *msg = malloc(tot);
        rep_commit_t c = { k->slot, k->il_start, k->il_end, (uint32_t)m1n };
        memcpy(msg, &c, sizeof(c));
        memcpy(msg + sizeof(c), m1, m1n);
        p36_rpc_opts so = { .deadline_ms = 120000 };
        rc = p36_rpc_send(r->fd, REP_COMMIT, msg, tot, &so);
        free(msg);
        if (rc == 0) {
            uint32_t t = 0; int32_t ack = -1; size_t al = 0;
            rc = p36_rpc_recv(r->fd, &t, &ack, sizeof(ack), &al, &so);
            if (rc == 0 && (t != P36_RPC_MSG_RESULT || al != sizeof(ack) || ack != 0)) rc = 1;
        }
        if (rc == 0) {
            for (uint32_t i = 0; i <= info.n_kv; i++) {
                const char *nm = i < info.n_kv ? info.kv[i].name : info.tail_name;
                uint64_t len = i < info.n_kv ? info.kv[i].len : info.tail_len;
                uint32_t crc = i < info.n_kv ? info.kv[i].crc : info.tail_crc;
                sent_add(r, k, nm, len, crc);
            }
            pthread_mutex_lock(&r->mu); r->acked++; pthread_cond_broadcast(&r->cv); pthread_mutex_unlock(&r->mu);
        }
    }
    free(m1); free(m2);
    p36_ckpt_info_free(&info);
    if (rc < 0) sender_disconnect(r);   /* transport or file error: reconnect and resend on the next commit */
}

static void *sender_main(void *arg) {
    p36_ckpt_rep *r = arg;
    pthread_mutex_lock(&r->mu);
    for (;;) {
        while (r->n_pend == 0 && !r->stop) pthread_cond_wait(&r->cv, &r->mu);
        if (r->stop) break;
        rep_key_t k = r->pend[0];
        memmove(&r->pend[0], &r->pend[1], (size_t)(r->n_pend - 1) * sizeof(rep_key_t));
        r->n_pend--;
        pthread_mutex_unlock(&r->mu);
        replicate_one(r, &k);
        pthread_mutex_lock(&r->mu);
    }
    pthread_mutex_unlock(&r->mu);
    return NULL;
}

p36_ckpt_rep *p36_ckpt_rep_sender_open(const char *root, const char *host, int port, const uint8_t *secret, size_t secret_len) {
    p36_ckpt_rep *r = calloc(1, sizeof(*r));
    if (!r) return NULL;
    snprintf(r->root, sizeof(r->root), "%s", root);
    snprintf(r->host, sizeof(r->host), "%s", host);
    r->port = port; r->fd = -1; r->sender = true;
    if (secret && secret_len && secret_len <= sizeof(r->secret)) { memcpy(r->secret, secret, secret_len); r->slen = secret_len; }
    pthread_mutex_init(&r->mu, NULL);
    pthread_cond_init(&r->cv, NULL);
    if (pthread_create(&r->th, NULL, sender_main, r) != 0) { free(r); return NULL; }
    return r;
}

void p36_ckpt_rep_notify(p36_ckpt_rep *r, uint32_t slot, uint32_t il_start, uint32_t il_end) {
    if (!r) return;
    pthread_mutex_lock(&r->mu);
    bool dup = false;
    for (int i = 0; i < r->n_pend; i++) if (r->pend[i].slot == slot && r->pend[i].il_start == il_start && r->pend[i].il_end == il_end) dup = true;
    if (!dup && r->n_pend < 32) { r->pend[r->n_pend].slot = slot; r->pend[r->n_pend].il_start = il_start; r->pend[r->n_pend].il_end = il_end; r->n_pend++; }
    pthread_cond_broadcast(&r->cv);
    pthread_mutex_unlock(&r->mu);
}

int p36_ckpt_rep_acked(p36_ckpt_rep *r) {
    pthread_mutex_lock(&r->mu);
    int a = r->acked;
    pthread_mutex_unlock(&r->mu);
    return a;
}

void p36_ckpt_rep_sender_close(p36_ckpt_rep *r) {
    if (!r) return;
    pthread_mutex_lock(&r->mu);
    r->stop = true;
    pthread_cond_broadcast(&r->cv);
    pthread_mutex_unlock(&r->mu);
    pthread_join(r->th, NULL);
    if (r->fd >= 0) close(r->fd);
    free(r->sent);
    free(r);
}

/* ---------------- receiver ---------------- */
typedef struct {
    FILE *fp;
    char tmp[1200], fin[1200], name[64];
    uint64_t len, got;
    uint32_t crc, want_crc, slot, a, b;
    bool open;
} rx_file_t;

static void rx_abort(rx_file_t *x) {
    if (x->open) { fclose(x->fp); unlink(x->tmp); x->open = false; }
}

static int rx_commit(p36_ckpt_rep *r, const uint8_t *msg, size_t len, rx_file_t *files, int nfiles) {
    rep_commit_t c;
    if (len < sizeof(c)) return -1;
    memcpy(&c, msg, sizeof(c));
    if (len != sizeof(c) + c.manifest_len || c.manifest_len == 0) return -1;
    char dir[1100], tmp[1200], fin[1200];
    snprintf(dir, sizeof(dir), "%s/slot%u_%u_%u", r->root, c.slot, c.il_start, c.il_end);
    snprintf(tmp, sizeof(tmp), "%s/manifest.rep.tmp", dir);
    snprintf(fin, sizeof(fin), "%s/manifest", dir);
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return -1;
    ssize_t w = write(fd, msg + sizeof(c), c.manifest_len);
    int ok = w == (ssize_t)c.manifest_len && fsync(fd) == 0;
    close(fd);
    if (!ok || rename(tmp, fin) != 0) return -1;
    {
        int dfd = open(dir, O_RDONLY | O_DIRECTORY);
        if (dfd >= 0) { fsync(dfd); close(dfd); }
    }
    p36_ckpt_info info;
    char err[160] = {0};
    if (p36_ckpt_load(r->root, c.slot, c.il_start, c.il_end, false, &info, err, sizeof(err)) != 0) { unlink(fin); return -1; }
    /* the files received in this round must carry the CRC the manifest lists */
    for (int i = 0; i < nfiles; i++) {
        if (files[i].slot != c.slot) continue;
        bool found = false;
        for (uint32_t j = 0; j <= info.n_kv; j++) {
            const char *nm = j < info.n_kv ? info.kv[j].name : info.tail_name;
            uint32_t crc = j < info.n_kv ? info.kv[j].crc : info.tail_crc;
            if (!strcmp(nm, files[i].name)) { found = true; if (crc != files[i].crc) { p36_ckpt_info_free(&info); unlink(fin); return -1; } }
        }
        (void)found;
    }
    p36_ckpt_info_free(&info);
    p36_ckpt_prune(r->root, c.slot, c.il_start, c.il_end);
    if (r->cap_bytes) (void)p36_ckpt_evict_stale(r->root, 1u << (c.slot < 32u ? c.slot : 0u), r->cap_bytes);
    return 0;
}

static void rx_serve(p36_ckpt_rep *r, int fd) {
    p36_rpc_hello local, peer;
    make_hello(&local, r->slen > 0);
    memset(&peer, 0, sizeof(peer));
    p36_rpc_opts ho = { .deadline_ms = 10000 };
    int rc = p36_rpc_recv_hello(fd, &peer, &ho);
    if (rc == 0) rc = p36_rpc_send_hello(fd, &local, &ho);
    if (rc == 0 && ((local.flags ^ peer.flags) & P36_RPC_HF_AUTH)) rc = P36_RPC_E_AUTH;
    if (rc == 0 && r->slen) rc = p36_rpc_auth_accept(fd, r->secret, r->slen, &local, &peer, &ho);
    if (rc != 0) return;
    uint8_t *buf = malloc(REP_CHUNK + 4096);
    rx_file_t cur, done[64];
    int ndone = 0;
    memset(&cur, 0, sizeof(cur));
    while (buf) {
        uint32_t t = 0;
        size_t n = 0;
        p36_rpc_opts so = { .deadline_ms = 300000 };
        if (p36_rpc_recv(fd, &t, buf, REP_CHUNK + 4096, &n, &so) != 0) break;
        if (t == REP_BEGIN) {
            rx_abort(&cur);
            rep_begin_t b;
            if (n != sizeof(b)) break;
            memcpy(&b, buf, sizeof(b));
            b.name[sizeof(b.name) - 1] = 0;
            if (!rep_name_ok(b.name)) break;
            char dir[1100];
            snprintf(dir, sizeof(dir), "%s/slot%u_%u_%u", r->root, b.slot, b.il_start, b.il_end);
            mkdir(r->root, 0755);
            mkdir(dir, 0755);
            memset(&cur, 0, sizeof(cur));
            snprintf(cur.tmp, sizeof(cur.tmp), "%s/%s.rep.tmp", dir, b.name);
            snprintf(cur.fin, sizeof(cur.fin), "%s/%s", dir, b.name);
            snprintf(cur.name, sizeof(cur.name), "%s", b.name);
            cur.fp = fopen(cur.tmp, "wb");
            if (!cur.fp) break;
            cur.open = true; cur.len = b.len; cur.want_crc = b.crc; cur.slot = b.slot; cur.a = b.il_start; cur.b = b.il_end;
        } else if (t == REP_DATA) {
            if (!cur.open || cur.got + n > cur.len || fwrite(buf, 1, n, cur.fp) != n) break;
            cur.crc = p36_crc32(cur.crc, buf, n);
            cur.got += n;
        } else if (t == REP_END) {
            if (!cur.open || cur.got != cur.len || cur.crc != cur.want_crc || fflush(cur.fp) != 0 || fsync(fileno(cur.fp)) != 0) break;
            fclose(cur.fp);
            cur.open = false;
            if (rename(cur.tmp, cur.fin) != 0) break;
            if (ndone < 64) done[ndone++] = cur;
        } else if (t == REP_COMMIT) {
            int32_t ack = rx_commit(r, buf, n, done, ndone) == 0 ? 0 : -1;
            ndone = 0;
            p36_rpc_opts ao = { .deadline_ms = 10000 };
            if (p36_rpc_send(fd, P36_RPC_MSG_RESULT, &ack, sizeof(ack), &ao) != 0) break;
        } else break;
    }
    rx_abort(&cur);
    free(buf);
}

static void *receiver_main(void *arg) {
    p36_ckpt_rep *r = arg;
    while (!r->stop) {
        int fd = p36_rpc_accept(r->lfd, 500);
        if (fd < 0) continue;   /* timeout or error: look at stop and try again */
        rx_serve(r, fd);
        close(fd);
    }
    return NULL;
}

p36_ckpt_rep *p36_ckpt_rep_receiver_open(const char *root, const char *ip, int port, const uint8_t *secret, size_t secret_len, uint64_t cap_bytes) {
    p36_ckpt_rep *r = calloc(1, sizeof(*r));
    if (!r) return NULL;
    snprintf(r->root, sizeof(r->root), "%s", root);
    r->fd = -1; r->cap_bytes = cap_bytes;
    if (secret && secret_len && secret_len <= sizeof(r->secret)) { memcpy(r->secret, secret, secret_len); r->slen = secret_len; }
    r->lfd = p36_rpc_listen(ip, port, 4, NULL);
    if (r->lfd < 0) { free(r); return NULL; }
    pthread_mutex_init(&r->mu, NULL);
    pthread_cond_init(&r->cv, NULL);
    if (pthread_create(&r->th, NULL, receiver_main, r) != 0) { close(r->lfd); free(r); return NULL; }
    return r;
}

void p36_ckpt_rep_receiver_close(p36_ckpt_rep *r) {
    if (!r) return;
    r->stop = true;
    pthread_join(r->th, NULL);
    close(r->lfd);
    free(r);
}
