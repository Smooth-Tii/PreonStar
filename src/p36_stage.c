#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "p36.h"
#include "p36_cli_args.h"
#include "p36_ckpt.h"
#include "p36_ckpt_rep.h"
#include "p36_gpu.h"
#include "p36_rpc.h"

static uint32_t g_n_logical = 48u, g_n_embd = 2304u, g_loop_start = 6u, g_loop_end = 18u, g_loop_count = 3u;
#define STAGE_N_LOGICAL   g_n_logical
#define STAGE_BND_CAP     (48u * 1024u * 1024u)
#define STAGE_DIM         g_n_embd
#define STAGE_MSG_CREATE  6u
#define STAGE_MSG_PREFILL 7u
#define STAGE_MSG_WORK2   9u   /* decode rows addressed by slot (the server pool), see work2_prefix_t */
#define STAGE_MSG_CKPT    10u  /* take a checkpoint of a slot now: ckpt_req_t, reply int32 0 queued, 1 skipped, -1 refused, -2 disabled */
#define STAGE_MSG_RESTORE 11u  /* rebuild a slot from its checkpoint: restore_req_t + rows tokens, reply int32 0 ok, -1 not possible, -2 disabled */
typedef struct { uint32_t slot, rows; uint64_t hash; } ckpt_req_t;
typedef struct { uint32_t slot, ctx, rows, pad; uint64_t hash; } restore_req_t;
static const char *g_ckpt_dir;       /* --ckpt-dir: where this worker keeps its slice checkpoints, NULL = checkpoints off */
static const char *g_rep_to, *g_rep_listen;   /* --ckpt-replicate-to HOST:PORT (primary), --ckpt-replica-listen IP:PORT (warm spare) */
static p36_ckpt_rep *g_rep_tx, *g_rep_rx;
static void rep_commit_cb(void *u, uint32_t slot, uint32_t a, uint32_t b) { p36_ckpt_rep_notify((p36_ckpt_rep *)u, slot, a, b); }
static uint64_t g_ckpt_cap_bytes;    /* --ckpt-max-gb, 0 = no cap (soft cap: one checkpoint may overshoot it) */
#define STAGE_MAX_SLOTS   8u

typedef struct {
    uint32_t slot;
    uint32_t ctx;
    uint32_t n_tok;
} create_hdr_t;

typedef struct {
    uint32_t slot;
    uint32_t n_tok;
    uint32_t want_logits;
    uint32_t bnd_bytes;
} prefill_hdr_t;

typedef struct {
    int32_t  tokens[4];
    uint32_t want_logits;
    uint32_t n_rows;
} work_prefix_t;

typedef struct {
    int32_t  tokens[4];
    uint32_t slots[4];
    uint32_t n_rows;
} work2_prefix_t;

typedef struct {
    int32_t argmax;
    int32_t top2;
} row_top2_t;

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static void top2_from_logits(const float *lg, int n_vocab, row_top2_t *out) {
    int b1 = 0, b2 = (n_vocab > 1) ? 1 : 0;
    float v1 = lg[0], v2 = (n_vocab > 1) ? lg[1] : lg[0];
    if (v2 > v1) { int ti = b1; b1 = b2; b2 = ti; float tv = v1; v1 = v2; v2 = tv; }
    for (int i = 2; i < n_vocab; i++) {
        float v = lg[i];
        if (v > v1) { b2 = b1; v2 = v1; b1 = i; v1 = v; }
        else if (v > v2) { b2 = i; v2 = v; }
    }
    out->argmax = b1;
    out->top2 = b2;
}

static const char *g_model_path;
static uint8_t g_secret[256];        /* shared secret from --auth-secret-file, empty = no authentication */
static size_t g_secret_len;
static uint64_t g_model_fp;   /* computed once in main, which refuses to start when it is 0 */

static uint64_t model_fingerprint(const char *path) {
    uint64_t fp = p36_rpc_model_fingerprint(path);
    if (!fp) fprintf(stderr, "fingerprint: cannot read the model file\n");
    return fp;
}

static p36_rpc_hello make_hello(p36_engine *e, uint32_t il_start, uint32_t il_end, uint32_t ctx) {
    p36_rpc_hello h = {0};
    h.version = P36_RPC_VERSION;
    h.n_logical_layer = g_n_logical;
    h.n_embd = g_n_embd;
    h.n_vocab = (uint32_t)p36_engine_vocab_size(e);
    h.loop_start = g_loop_start;
    h.loop_end = g_loop_end;
    h.loop_count = g_loop_count;
    h.il_start = il_start;
    h.il_end = il_end;
    h.ctx_size = ctx;
    h.prefill_cap = p36_engine_prefill_chunk(e);
    {
        const uint64_t fp = g_model_fp;
        h.fingerprint_lo = (uint32_t)(fp & 0xFFFFFFFFu);
        h.fingerprint_hi = (uint32_t)(fp >> 32);
    }
    h.flags = P36_RPC_HF_BATCH_MAX4;
    if (g_secret_len) h.flags |= P36_RPC_HF_AUTH;   /* this side wants the handshake: the peer must want it too */
    return h;
}

/* ---- failure reporting: exit codes, step deadline, alert hook ---- */
static int g_exit_code = 1;          /* 1 other failure, 2 the peer reported an error, 3 transport failure */
static char g_last_err[256];
static p36_rpc_opts g_step_opts;     /* deadline for decode steps, set in main */
static int g_fault_after = -1;       /* test only: P36_STAGE_FAULT_AFTER=N, the worker reports an error at its (N+1)th WORK frame */
static int g_work_count;

static void note_transport(const char *what, int rc) {
    g_exit_code = 3;
    snprintf(g_last_err, sizeof(g_last_err), "%s: %s", what, p36_rpc_strerror(rc));
    fprintf(stderr, "%s\n", g_last_err);
}

static int rpc_send(int fd, uint32_t type, const void *payload, size_t len, const p36_rpc_opts *o) {
    int rc = p36_rpc_send(fd, type, payload, len, o);
    if (rc != 0) note_transport("send failed", rc);
    return rc;
}

/* ERROR frame: int32 code, then text. Short deadline, failures ignored: the process is about to exit anyway. */
static void send_error(int fd, int32_t code, const char *text) {
    uint8_t b[260];
    size_t n = text ? strlen(text) : 0;
    if (n > sizeof(b) - 4u) n = sizeof(b) - 4u;
    memcpy(b, &code, sizeof(code));
    if (n) memcpy(b + 4, text, n);
    p36_rpc_opts o = { .deadline_ms = 1000, .cancel = NULL, .cancel_ud = NULL };
    (void)p36_rpc_send(fd, P36_RPC_MSG_ERROR, b, 4u + n, &o);
}

static void worker_err(int fd, const char *what, const char *err) {
    snprintf(g_last_err, sizeof(g_last_err), "%s: %s", what, err);
    fprintf(stderr, "worker: %s\n", g_last_err);
    send_error(fd, -5, g_last_err);
}

/* Coordinator receive: an ERROR frame from the worker is reported with its text and ends the call with exit code 2. */
static int coord_recv(int fd, uint32_t *type, void *buf, size_t cap, size_t *len, const p36_rpc_opts *o) {
    int rc = p36_rpc_recv(fd, type, buf, cap, len, o);
    if (rc == 0 && *type == P36_RPC_MSG_ERROR) {
        int32_t code = 0;
        if (*len >= sizeof(code)) memcpy(&code, buf, sizeof(code));
        snprintf(g_last_err, sizeof(g_last_err), "worker reported error %d: %.*s", (int)code,
                 (int)(*len > 4u ? (*len > 200u ? 200u : *len - 4u) : 0u), (const char *)buf + 4);
        fprintf(stderr, "coord: %s\n", g_last_err);
        g_exit_code = 2;
        return P36_RPC_E_IO;
    }
    if (rc != 0) note_transport("coord: receive failed", rc);
    return rc;
}

static void run_alert_hook(const char *role, int rc) {
    const char *cmd = getenv("P36_POOL_ALERT_CMD");
    if (rc == 0 || !cmd || !cmd[0]) return;   /* rc 4 and 5 are pool events (degraded, recovered) */
    char msg[512];
    if (rc == 4 || rc == 5)   /* pool events, the process keeps running */
        snprintf(msg, sizeof(msg), "p36-stage %s: %s: %s", role, rc == 4 ? "pool DEGRADED, recovering" : "pool RECOVERED",
                 g_last_err[0] ? g_last_err : "no detail recorded");
    else
        snprintf(msg, sizeof(msg), "p36-stage %s exited with code %d (%s): %s", role, rc,
                 rc == 2 ? "the peer reported an error" : rc == 3 ? "transport failure" : "failure",
                 g_last_err[0] ? g_last_err : "no detail recorded");
    setenv("P36_POOL_ALERT_MSG", msg, 1);
    setenv("P36_POOL_ALERT_ROLE", role, 1);
    (void)system(cmd);
}

/* Head-local mode: res_buf holds the worker's boundary at layer 48. Run the final mix, the LM head and the softcap here and
 * rewrite res_buf in the reply layout of the normal mode (row count, top2 per row, logits with --logits), so the code that parses
 * the reply stays the same. The head does not touch KV, positions or the checkpoint of the session. */
static int hl_finish(p36_engine *e, p36_session **sessions, uint32_t n_rows, const int *tokens, bool prefill, uint32_t n_tok,
                     uint8_t *res_buf, size_t *rlen, float *lg, int n_vocab, bool check_logits, char *err, size_t errlen) {
    int rc;
    if (prefill)
        rc = p36_inkling2_stage_prefill_f(e, sessions[0], tokens, n_tok, STAGE_N_LOGICAL, STAGE_N_LOGICAL, res_buf, *rlen,
                                          NULL, 0, NULL, lg, err, errlen, P36_STAGE_HEAD_ONLY);
    else
        rc = p36_inkling2_stage_run_f(e, sessions, n_rows, tokens, STAGE_N_LOGICAL, STAGE_N_LOGICAL, res_buf, *rlen,
                                      NULL, 0, NULL, lg, err, errlen,
                                      P36_STAGE_HEAD_ONLY | (check_logits ? 0u : P36_STAGE_TOP2));
    if (rc != 0) return rc;
    const uint32_t rows = prefill ? 1u : n_rows;
    memcpy(res_buf, &rows, sizeof(rows));
    row_top2_t *tops = (row_top2_t *)(res_buf + sizeof(rows));
    for (uint32_t r = 0; r < rows; r++) {
        if (!prefill && !check_logits) { const int32_t *ids = (const int32_t *)lg; tops[r].argmax = ids[2u * r]; tops[r].top2 = ids[2u * r + 1u]; }
        else top2_from_logits(lg + (size_t)r * (size_t)n_vocab, n_vocab, &tops[r]);
    }
    size_t sz = sizeof(rows) + (size_t)rows * sizeof(row_top2_t);
    if (check_logits) {
        memcpy(res_buf + sz, lg, (size_t)rows * (size_t)n_vocab * sizeof(float));
        sz += (size_t)rows * (size_t)n_vocab * sizeof(float);
    }
    *rlen = sz;
    return 0;
}

/* Reply queue of the ring worker: a thread sends finished boundaries in order while the next chunk computes. Two output buffers, a buffer is reused only after its send is done. */
typedef struct {
    int fd;
    uint8_t *buf[2];
    size_t len[2];
    bool full[2];
    int head, tail, count;
    int err;
    bool stop;
    pthread_mutex_t mu;
    pthread_cond_t cv;
} wsend_t;

static void *wsend_main(void *arg) {
    wsend_t *q = (wsend_t *)arg;
    for (;;) {
        pthread_mutex_lock(&q->mu);
        while (q->count == 0 && !q->stop) pthread_cond_wait(&q->cv, &q->mu);
        if (q->count == 0 && q->stop) { pthread_mutex_unlock(&q->mu); break; }
        const int k = q->tail;
        uint8_t *b = q->buf[k];
        const size_t l = q->len[k];
        pthread_mutex_unlock(&q->mu);
        int rc = p36_rpc_send(q->fd, P36_RPC_MSG_RESULT, b, l, NULL);
        pthread_mutex_lock(&q->mu);
        if (rc != 0) { q->err = rc; q->stop = true; }
        q->full[k] = false;
        q->tail = (q->tail + 1) & 1;
        q->count--;
        pthread_cond_broadcast(&q->cv);
        pthread_mutex_unlock(&q->mu);
        if (rc != 0) break;
    }
    return NULL;
}
static void wsend_wait_free(wsend_t *q, int k) {   /* buffer k may be written again */
    pthread_mutex_lock(&q->mu);
    while (q->full[k] && q->err == 0) pthread_cond_wait(&q->cv, &q->mu);
    pthread_mutex_unlock(&q->mu);
}
static int wsend_push(wsend_t *q, int k, size_t len) {
    pthread_mutex_lock(&q->mu);
    if (q->err != 0) { int e0 = q->err; pthread_mutex_unlock(&q->mu); return e0; }
    q->len[k] = len; q->full[k] = true;
    q->head = (q->head + 1) & 1;
    q->count++;
    pthread_cond_broadcast(&q->cv);
    pthread_mutex_unlock(&q->mu);
    return 0;
}
static int wsend_drain(wsend_t *q) {   /* wait until everything queued is on the wire */
    pthread_mutex_lock(&q->mu);
    while (q->count > 0 && q->err == 0) pthread_cond_wait(&q->cv, &q->mu);
    int e0 = q->err;
    pthread_mutex_unlock(&q->mu);
    return e0;
}

/* Read-ahead of the worker: a thread pulls the next messages off the socket into memory (3 buffers) while the main thread computes, so a 19 MB chunk is already here when the previous one is done.
 * Messages stay in order; the main thread releases a buffer at the top of its next iteration. */
typedef struct {
    uint8_t *buf[3];
    size_t cap;
    uint32_t type[3];
    size_t len[3];
    int rc[3];
    int head, tail, count;
    bool stop;
    int fd;
    pthread_mutex_t mu;
    pthread_cond_t cv;
} wrecv_t;

static void *wrecv_main(void *arg) {
    wrecv_t *q = (wrecv_t *)arg;
    for (;;) {
        pthread_mutex_lock(&q->mu);
        while (q->count == 3 && !q->stop) pthread_cond_wait(&q->cv, &q->mu);
        if (q->stop) { pthread_mutex_unlock(&q->mu); break; }
        const int k = q->head;
        pthread_mutex_unlock(&q->mu);
        uint32_t t = 0;
        size_t n = 0;
        int rc = p36_rpc_recv(q->fd, &t, q->buf[k], q->cap, &n, NULL);
        pthread_mutex_lock(&q->mu);
        q->type[k] = t; q->len[k] = n; q->rc[k] = rc;
        q->head = (k + 1) % 3;
        q->count++;
        pthread_cond_broadcast(&q->cv);
        pthread_mutex_unlock(&q->mu);
        if (rc != 0) break;   /* the main thread sees the error as the last message */
    }
    return NULL;
}

/* Disk budget of the checkpoint directory: drop stale stores of slots this process does not have open, then report whether the directory is still at or over the cap. */
static bool ckpt_over_budget(p36_ckpt_store *const *cst, uint32_t slot) {
    if (!g_ckpt_cap_bytes) return false;
    uint32_t live = 1u << slot;
    for (uint32_t q = 0; q < STAGE_MAX_SLOTS; q++) if (cst[q]) live |= 1u << q;
    return p36_ckpt_evict_stale(g_ckpt_dir, live, g_ckpt_cap_bytes) >= g_ckpt_cap_bytes;
}

static int run_worker(p36_engine *e, const char *ip, int port, uint32_t cut, uint32_t cut_end, bool stage_weights, bool hl) {
    const bool ring = cut_end < STAGE_N_LOGICAL;   /* the master runs [cut_end,n) and the head: every reply carries the boundary at cut_end */
    p36_rpc_set_idle_timeout_ms(0);   /* a worker waits for the next message as long as the coordinator is busy (review M2) */
    int lfd = p36_rpc_listen(ip, port, 4, NULL);
    if (lfd < 0) {
        fprintf(stderr, "worker: listen %s:%d failed: %s\n", ip, port, p36_rpc_strerror(lfd));
        return 1;
    }
    fprintf(stderr, "p36-stage worker: listening on %s:%d (stage [%u,%u))\n", ip, port, cut, cut_end);
    p36_rpc_hello local = make_hello(e, cut, cut_end, 8192u);
    if (hl) local.flags |= P36_RPC_HF_HEAD_LOCAL;
    if (ring) local.flags |= P36_RPC_HF_RING;
    p36_rpc_hello peer = {0};
    int fd = -1, rc = 0;
    for (;;) {   /* a connection that fails the handshake (wrong peer, wrong secret, silent client) is dropped, the worker keeps listening */
        p36_rpc_set_idle_timeout_ms(10000);
        fd = p36_rpc_accept(lfd, -1);
        if (fd < 0) {
            fprintf(stderr, "worker: accept failed: %s\n", p36_rpc_strerror(fd));
            return 1;
        }
        p36_rpc_opts ho = { .deadline_ms = 10000 };
        rc = p36_rpc_send_hello(fd, &local, &ho);
        if (rc == 0) rc = p36_rpc_recv_hello(fd, &peer, &ho);
        if (rc == 0) rc = p36_rpc_hello_validate(&local, &peer);
        if (rc == 0 && g_secret_len) rc = p36_rpc_auth_accept(fd, g_secret, g_secret_len, &local, &peer, &ho);
        if (rc == 0) break;
        fprintf(stderr, "worker: handshake failed, connection dropped: %s\n", p36_rpc_strerror(rc));
        close(fd);
    }
    p36_rpc_set_idle_timeout_ms(0);   /* from here a worker waits for the next message as long as the coordinator is busy (review M2) */

    p36_session *sess[STAGE_MAX_SLOTS] = {0};
    p36_ckpt_store *cst[STAGE_MAX_SLOTS] = {0};
    const int n_vocab = p36_engine_vocab_size(e);
    size_t buf_cap = STAGE_BND_CAP + 64u * 1024u;
    uint8_t *buf = NULL;   /* points into the read-ahead ring below, set per message */
    wrecv_t wr;
    memset(&wr, 0, sizeof(wr));
    wr.fd = fd; wr.cap = buf_cap;
    for (int bi = 0; bi < 3; bi++) wr.buf[bi] = malloc(buf_cap);
    pthread_mutex_init(&wr.mu, NULL); pthread_cond_init(&wr.cv, NULL);
    pthread_t wr_th;
    int wr_cur = -1;
    size_t res_cap = hl ? STAGE_BND_CAP + 64u * 1024u : 64u + 4u * (size_t)n_vocab * sizeof(float);   /* head local: res_buf carries the layer-48 boundary */
    uint8_t *res_buf = malloc(res_cap), *res_buf2 = ring ? malloc(res_cap) : NULL;
    float *logits_buf = malloc(4u * (size_t)n_vocab * sizeof(float));
    if (!wr.buf[0] || !wr.buf[1] || !wr.buf[2] || !res_buf || !logits_buf || (ring && !res_buf2)) return 1;
    if (pthread_create(&wr_th, NULL, wrecv_main, &wr) != 0) return 1;
    if (ring && !hl) { fprintf(stderr, "worker: --cut-end below the last layer needs --head-local\n"); return 1; }
    wsend_t wq;
    memset(&wq, 0, sizeof(wq));
    wq.fd = fd; wq.buf[0] = res_buf; wq.buf[1] = res_buf2;
    pthread_mutex_init(&wq.mu, NULL); pthread_cond_init(&wq.cv, NULL);
    pthread_t wth;
    const bool have_wth = ring && pthread_create(&wth, NULL, wsend_main, &wq) == 0;
    if (ring && !have_wth) return 1;
    int next_out = 0;

    char err[256] = {0};
    double pf_worker_ms = 0.0;
    bool got_free = false;   /* a clean run ends with FREE; a close before it is an aborted run */
    const bool wprof = getenv("P36_STAGE_PROF") != NULL;
    double w_idle = 0.0, w_t = 0.0; int w_n = 0;
    for (;;) {
        uint32_t mtype = 0;
        size_t mlen = 0;
        if (wprof) w_t = now_ms();
        if (wr_cur >= 0) {   /* the previous message is handled: give its buffer back to the reader */
            pthread_mutex_lock(&wr.mu);
            wr.tail = (wr.tail + 1) % 3; wr.count--;
            pthread_cond_broadcast(&wr.cv);
            pthread_mutex_unlock(&wr.mu);
            wr_cur = -1;
        }
        pthread_mutex_lock(&wr.mu);
        while (wr.count == 0) pthread_cond_wait(&wr.cv, &wr.mu);
        const int wk = wr.tail;
        mtype = wr.type[wk]; mlen = wr.len[wk]; rc = wr.rc[wk];
        pthread_mutex_unlock(&wr.mu);
        buf = wr.buf[wk];
        if (rc == 0) wr_cur = wk;
        if (wprof && rc == 0 && mtype == STAGE_MSG_PREFILL) { w_idle += now_ms() - w_t; if (++w_n == 8) { fprintf(stderr, "worker prof: 8 prefill messages, waiting in recv %.0f ms (the worker is idle then)\n", w_idle); w_idle = 0.0; w_n = 0; } }
        if (rc == P36_RPC_E_CLOSED) {
            if (!got_free) {
                note_transport("worker: coordinator closed the connection without FREE (aborted run)", P36_RPC_E_CLOSED);
                return 1;
            }
            break;
        }
        if (rc != 0) {
            note_transport("worker: recv failed", rc);
            return 1;
        }
        if (have_wth && mtype != STAGE_MSG_PREFILL && wsend_drain(&wq) != 0) return 1;   /* replies stay in order */
        if (mtype == STAGE_MSG_CREATE) {
            if (mlen < sizeof(create_hdr_t)) return 1;
            create_hdr_t ch;
            memcpy(&ch, buf, sizeof(ch));
            if (ch.slot >= STAGE_MAX_SLOTS || mlen != sizeof(ch) + (size_t)ch.n_tok * sizeof(int32_t)) return 1;
            if (sess[ch.slot]) { p36_session_free(sess[ch.slot]); sess[ch.slot] = NULL; }
            int32_t ack = 0;
            if ((stage_weights || hl) && ch.n_tok > 0u) {   /* a full-model sync would pull every layer into this restricted engine */
                fprintf(stderr, "worker: CREATE with %u tokens refused: --stage-weights needs pipelined prefill (n_tok 0)\n", ch.n_tok);
                int32_t nack = -1;
                if (rpc_send(fd, P36_RPC_MSG_RESULT, &nack, sizeof(nack), NULL) != 0) return 1;
                continue;
            }
            if (p36_session_create(&sess[ch.slot], e, (int)ch.ctx) != 0) ack = -1;
            else if (ch.n_tok > 0u) {
                p36_tokens pt = {0};
                const int32_t *toks = (const int32_t *)(buf + sizeof(ch));
                for (uint32_t i = 0; i < ch.n_tok; i++) p36_tokens_push(&pt, toks[i]);
                if (p36_session_sync(sess[ch.slot], &pt, err, sizeof(err)) != 0) {
                    fprintf(stderr, "worker: sync slot %u failed: %s\n", ch.slot, err);
                    ack = -1;
                    p36_session_free(sess[ch.slot]);   /* do not keep a half built session */
                    sess[ch.slot] = NULL;
                }
                p36_tokens_free(&pt);
            }
            if (rpc_send(fd, P36_RPC_MSG_RESULT, &ack, sizeof(ack), NULL) != 0) return 1;
        } else if (mtype == STAGE_MSG_PREFILL) {
            if (mlen < sizeof(prefill_hdr_t)) return 1;
            prefill_hdr_t ph;
            memcpy(&ph, buf, sizeof(ph));
            size_t tok_bytes = (size_t)ph.n_tok * sizeof(int32_t);
            if (ph.slot >= STAGE_MAX_SLOTS || !sess[ph.slot] || mlen != sizeof(ph) + tok_bytes + ph.bnd_bytes) return 1;
            const int32_t *toks = (const int32_t *)(buf + sizeof(ph));
            const void *bnd = buf + sizeof(ph) + tok_bytes;
            if (ring) {   /* every chunk returns its boundary at cut_end, sent by the reply thread while the next chunk computes */
                uint8_t *ob = next_out ? res_buf2 : res_buf;
                size_t obn = 0;
                wsend_wait_free(&wq, next_out);
                int r_rc = p36_inkling2_stage_prefill_f(e, sess[ph.slot], toks, ph.n_tok, cut, cut_end, bnd, ph.bnd_bytes, ob, res_cap, &obn, NULL, err, sizeof(err), 0u);
                if (r_rc != 0) { worker_err(fd, "stage_prefill (ring) failed", err); return 1; }
                if (wsend_push(&wq, next_out, obn) != 0) return 1;
                next_out ^= 1;
                if (ph.want_logits) p36_inkling2_stage_release_prefill(sess[ph.slot]);
                continue;
            }
            if (hl && ph.want_logits) {   /* last chunk of the row: send the boundary at layer 48, the head runs on the coordinator */
                size_t ob = 0;
                int h_rc = p36_inkling2_stage_prefill_f(e, sess[ph.slot], toks, ph.n_tok, cut, STAGE_N_LOGICAL, bnd, ph.bnd_bytes,
                                                        res_buf, res_cap, &ob, NULL, err, sizeof(err), P36_STAGE_NO_HEAD);
                if (h_rc != 0) { worker_err(fd, "stage_prefill (no head) failed", err); return 1; }
                if (rpc_send(fd, P36_RPC_MSG_RESULT, res_buf, ob, NULL) != 0) return 1;
                p36_inkling2_stage_release_prefill(sess[ph.slot]);
                continue;
            }
            double tb0 = now_ms();
            int s_rc = p36_inkling2_stage_prefill(e, sess[ph.slot], toks, ph.n_tok,
                                                  cut, STAGE_N_LOGICAL,
                                                  bnd, ph.bnd_bytes, NULL, 0, NULL,
                                                  ph.want_logits ? logits_buf : NULL, err, sizeof(err));
            pf_worker_ms += now_ms() - tb0;
            if (s_rc != 0) {
                worker_err(fd, "stage_prefill failed", err);
                return 1;
            }
            if (ph.want_logits) {
                uint32_t n_rows_out = 1u;
                memcpy(res_buf, &n_rows_out, sizeof(n_rows_out));
                row_top2_t top;
                top2_from_logits(logits_buf, n_vocab, &top);
                memcpy(res_buf + sizeof(n_rows_out), &top, sizeof(top));
                size_t out_sz = sizeof(n_rows_out) + sizeof(top);
                size_t lbytes = (size_t)n_vocab * sizeof(float);
                memcpy(res_buf + out_sz, logits_buf, lbytes);
                out_sz += lbytes;
                memcpy(res_buf + out_sz, &pf_worker_ms, sizeof(pf_worker_ms));
                out_sz += sizeof(pf_worker_ms);
                pf_worker_ms = 0.0;
                if (rpc_send(fd, P36_RPC_MSG_RESULT, res_buf, out_sz, NULL) != 0) return 1;
            } else {
                int32_t ack = 0;
                if (rpc_send(fd, P36_RPC_MSG_RESULT, &ack, sizeof(ack), NULL) != 0) return 1;
            }
        } else if (mtype == P36_RPC_MSG_WORK) {
            if (mlen < sizeof(work_prefix_t)) return 1;
            work_prefix_t wp;
            memcpy(&wp, buf, sizeof(wp));
            if (wp.n_rows == 0u || wp.n_rows > 4u) return 1;
            if (g_fault_after >= 0 && g_work_count++ >= g_fault_after) {
                worker_err(fd, "injected test fault", "P36_STAGE_FAULT_AFTER");
                return 1;
            }
            p36_session *rs[4];
            for (uint32_t r = 0; r < wp.n_rows; r++) {
                if (!sess[r]) return 1;
                rs[r] = sess[r];
            }
            const void *bnd = buf + sizeof(wp);
            size_t bnd_len = mlen - sizeof(wp);
            if (hl) {   /* send the boundary at layer 48, the head runs on the coordinator */
                size_t ob = 0;
                int h_rc = p36_inkling2_stage_run_f(e, rs, wp.n_rows, wp.tokens, cut, STAGE_N_LOGICAL, bnd, bnd_len,
                                                    res_buf, res_cap, &ob, NULL, err, sizeof(err), P36_STAGE_NO_HEAD);
                if (h_rc != 0) { worker_err(fd, "stage_run (no head) failed", err); return 1; }
                if (rpc_send(fd, P36_RPC_MSG_RESULT, res_buf, ob, NULL) != 0) return 1;
                continue;
            }
            int s_rc = p36_inkling2_stage_run_f(e, rs, wp.n_rows, wp.tokens, cut, STAGE_N_LOGICAL,
                                                bnd, bnd_len, NULL, 0, NULL, logits_buf, err, sizeof(err),
                                                wp.want_logits ? 0u : P36_STAGE_TOP2);   /* no --logits: argmax and top2 on the GPU */
            if (s_rc != 0) {
                worker_err(fd, "stage_run failed", err);
                return 1;
            }
            uint32_t n_rows_out = wp.n_rows;
            memcpy(res_buf, &n_rows_out, sizeof(n_rows_out));
            row_top2_t *tops = (row_top2_t *)(res_buf + sizeof(n_rows_out));
            for (uint32_t r = 0; r < wp.n_rows; r++) {
                if (!wp.want_logits) { const int32_t *ids = (const int32_t *)logits_buf; tops[r].argmax = ids[2u * r]; tops[r].top2 = ids[2u * r + 1u]; }
                else top2_from_logits(logits_buf + (size_t)r * (size_t)n_vocab, n_vocab, &tops[r]);
            }
            size_t out_sz = sizeof(n_rows_out) + (size_t)wp.n_rows * sizeof(row_top2_t);
            if (wp.want_logits) {
                size_t lbytes = (size_t)wp.n_rows * (size_t)n_vocab * sizeof(float);
                memcpy(res_buf + out_sz, logits_buf, lbytes);
                out_sz += lbytes;
            }
            if (rpc_send(fd, P36_RPC_MSG_RESULT, res_buf, out_sz, NULL) != 0) return 1;
        } else if (mtype == STAGE_MSG_WORK2) {   /* slot-addressed decode, head-local only: reply with the boundary at layer 48 */
            if (!hl || mlen < sizeof(work2_prefix_t)) return 1;
            work2_prefix_t w2;
            memcpy(&w2, buf, sizeof(w2));
            if (w2.n_rows == 0u || w2.n_rows > 4u) return 1;
            p36_session *rs[4];
            for (uint32_t r = 0; r < w2.n_rows; r++) {
                if (w2.slots[r] >= STAGE_MAX_SLOTS || !sess[w2.slots[r]]) { worker_err(fd, "WORK2 for a slot that does not exist", "slot"); return 1; }
                rs[r] = sess[w2.slots[r]];
            }
            size_t ob = 0;
            int h_rc = p36_inkling2_stage_run_f(e, rs, w2.n_rows, w2.tokens, cut, cut_end, buf + sizeof(w2), mlen - sizeof(w2),
                                                res_buf, res_cap, &ob, NULL, err, sizeof(err), ring ? 0u : P36_STAGE_NO_HEAD);
            if (h_rc != 0) { worker_err(fd, "stage_run (no head) failed", err); return 1; }
            if (rpc_send(fd, P36_RPC_MSG_RESULT, res_buf, ob, NULL) != 0) return 1;
        } else if (mtype == STAGE_MSG_CKPT) {
            ckpt_req_t cr;
            if (mlen != sizeof(cr)) return 1;
            memcpy(&cr, buf, sizeof(cr));
            int32_t st = -2;
            if (g_ckpt_dir && cr.slot < STAGE_MAX_SLOTS) {
                p36_session *cs = sess[cr.slot];
                const p36_tokens *ct = cs ? p36_session_tokens(cs) : NULL;
                if (!cs || !ct || (uint32_t)p36_session_pos(cs) != cr.rows || (uint32_t)ct->len != cr.rows || p36_ckpt_hash_tokens(ct->v, cr.rows) != cr.hash) st = -1;
                else if (ckpt_over_budget(cst, cr.slot)) st = 1;   /* over the disk budget, nothing stale left to drop */
                else if (cst[cr.slot] && p36_ckpt_failed(cst[cr.slot])) st = 1;   /* the disk refused the last commit */
                else {
                    if (!cst[cr.slot]) {
                        cst[cr.slot] = p36_ckpt_open(g_ckpt_dir, cr.slot, cut, cut_end, err, sizeof(err));
                        if (cst[cr.slot] && g_rep_to) {
                            if (!g_rep_tx) {
                                char hb[96]; snprintf(hb, sizeof(hb), "%s", g_rep_to);
                                char *colon = strrchr(hb, ':');
                                if (colon) { *colon = 0; g_rep_tx = p36_ckpt_rep_sender_open(g_ckpt_dir, hb, atoi(colon + 1), g_secret_len ? g_secret : NULL, g_secret_len); }
                                if (!g_rep_tx) fprintf(stderr, "worker: checkpoint replication to %s not started\n", g_rep_to);
                            }
                            if (g_rep_tx) p36_ckpt_set_commit_cb(cst[cr.slot], rep_commit_cb, g_rep_tx);
                        }
                    }
                    if (!cst[cr.slot]) { fprintf(stderr, "worker: checkpoint store for slot %u: %s\n", cr.slot, err); st = -1; }
                    else {
                        const double c0 = now_ms();
                        st = p36_inkling2_ckpt_take(cs, cst[cr.slot], cut, cut_end, err, sizeof(err));
                        if (st < 0) { fprintf(stderr, "worker: checkpoint of slot %u failed: %s\n", cr.slot, err); st = -1; }
                        else if (st == 0) fprintf(stderr, "worker: checkpoint slot %u at %u tokens queued, %.0f ms readback\n", cr.slot, cr.rows, now_ms() - c0);
                    }
                }
            }
            if (rpc_send(fd, P36_RPC_MSG_RESULT, &st, sizeof(st), NULL) != 0) return 1;
        } else if (mtype == STAGE_MSG_RESTORE) {
            restore_req_t rr;
            if (mlen < sizeof(rr)) return 1;
            memcpy(&rr, buf, sizeof(rr));
            if (rr.slot >= STAGE_MAX_SLOTS || mlen != sizeof(rr) + (size_t)rr.rows * sizeof(int32_t)) return 1;
            int32_t ack = -2;
            if (g_ckpt_dir) {
                ack = -1;
                if (sess[rr.slot]) { p36_session_free(sess[rr.slot]); sess[rr.slot] = NULL; }
                if (cst[rr.slot]) { p36_ckpt_close(cst[rr.slot]); cst[rr.slot] = NULL; }   /* reopened on the next checkpoint, it then loads the committed state */
                const int32_t *rt = (const int32_t *)(buf + sizeof(rr));
                if (p36_ckpt_hash_tokens(rt, rr.rows) == rr.hash && p36_session_create(&sess[rr.slot], e, (int)rr.ctx) == 0) {
                    uint32_t got = 0;
                    const double r0 = now_ms();
                    if (p36_inkling2_ckpt_restore(sess[rr.slot], g_ckpt_dir, rr.slot, cut, cut_end, rt, rr.rows, rr.rows, true, &got, err, sizeof(err)) == 0) {
                        ack = 0;
                        fprintf(stderr, "worker: slot %u restored from its checkpoint at %u tokens in %.0f ms\n", rr.slot, got, now_ms() - r0);
                    } else {
                        fprintf(stderr, "worker: restore of slot %u not possible: %s\n", rr.slot, err);
                        p36_session_free(sess[rr.slot]);
                        sess[rr.slot] = NULL;
                    }
                }
            }
            if (rpc_send(fd, P36_RPC_MSG_RESULT, &ack, sizeof(ack), NULL) != 0) return 1;
        } else if (mtype == P36_RPC_MSG_FREE) {
            got_free = true;
            break;
        } else {
            fprintf(stderr, "worker: unexpected msg type %u\n", mtype);
            return 1;
        }
    }

    if (have_wth) {
        (void)wsend_drain(&wq);
        pthread_mutex_lock(&wq.mu); wq.stop = true; pthread_cond_broadcast(&wq.cv); pthread_mutex_unlock(&wq.mu);
        pthread_join(wth, NULL);
    }
    for (uint32_t i = 0; i < STAGE_MAX_SLOTS; i++) if (cst[i]) p36_ckpt_close(cst[i]);   /* lets the writer finish */
    for (uint32_t i = 0; i < STAGE_MAX_SLOTS; i++) if (sess[i]) p36_session_free(sess[i]);
    free(buf); free(res_buf); free(res_buf2); free(logits_buf);
    return 0;
}

static int run_coordinator(p36_engine *e, const char *ip, int port, uint32_t cut,
                           const char *corpus_path, uint32_t n_rows, int steps, int depth,
                           int ctx, bool check_logits, bool pipelined_prefill, int pf_chunk, bool hl) {
    FILE *fp = fopen(corpus_path, "rb");
    if (!fp) { fprintf(stderr, "coord: cannot open %s\n", corpus_path); return 1; }
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    rewind(fp);
    char *txt = malloc((size_t)fsz + 1u);
    if (!txt || fread(txt, 1, (size_t)fsz, fp) != (size_t)fsz) return 1;
    txt[fsz] = '\0';
    fclose(fp);
    p36_tokens corpus = {0};
    p36_tokenize_text(e, txt, &corpus);
    free(txt);
    if (corpus.len < (int)n_rows * depth + 16) {
        fprintf(stderr, "coord: corpus too short (%d)\n", corpus.len);
        return 1;
    }

    int fd = p36_rpc_connect(ip, port, 30000);
    if (fd < 0) {
        g_exit_code = 3; fprintf(stderr, "coord: connect %s:%d failed: %s\n", ip, port, p36_rpc_strerror(fd));
        return 1;
    }
    p36_rpc_hello local = make_hello(e, 0u, cut, (uint32_t)ctx);
    if (hl) local.flags |= P36_RPC_HF_HEAD_LOCAL;
    p36_rpc_hello peer = {0};
    int rc = p36_rpc_send_hello(fd, &local, NULL);
    if (rc == 0) rc = p36_rpc_recv_hello(fd, &peer, NULL);
    if (rc == 0) rc = p36_rpc_hello_validate(&local, &peer);
    if (rc == 0 && g_secret_len) rc = p36_rpc_auth_connect(fd, g_secret, g_secret_len, &local, &peer, NULL);
    if (rc != 0) {
        fprintf(stderr, "coord: hello failed: %s\n", p36_rpc_strerror(rc));
        return 1;
    }

    const int n_vocab = p36_engine_vocab_size(e);
    p36_session *sess[4] = {0}, *ref_sess[4] = {0};
    int32_t cur_tok[4] = {0};
    char err[256] = {0};
    size_t msg_cap = sizeof(prefill_hdr_t) + (size_t)depth * sizeof(int32_t) + STAGE_BND_CAP;
    uint8_t *msg_buf = malloc(msg_cap);
    size_t res_cap = hl ? STAGE_BND_CAP + 64u * 1024u : 64u + 4u * (size_t)n_vocab * sizeof(float);   /* head local: the reply is a boundary */
    uint8_t *res_buf = malloc(res_cap);
    float *hl_lg = hl ? malloc(4u * (size_t)n_vocab * sizeof(float)) : NULL;
    if (hl && !hl_lg) return 1;
    double *step_ms = malloc((size_t)(steps > 0 ? steps : 1) * sizeof(double));
    if (!msg_buf || !res_buf || !step_ms) return 1;

    if (pipelined_prefill) {   /* one boundary must fit the buffers: (1 + n_blocks) vectors of FP32 per token (review M1) */
        const uint32_t nb = (cut == 6u) ? 1u : (cut == 42u ? 3u : 4u);
        const int max_chunk = (int)((STAGE_BND_CAP - 64u) / ((size_t)(1u + nb) * STAGE_DIM * 4u));
        if (pf_chunk > max_chunk) {
            fprintf(stderr, "coord: --prefill-chunk %d does not fit one boundary at cut %u, using %d\n", pf_chunk, cut, max_chunk);
            pf_chunk = max_chunk;
        }
    }
    double pf_ms = 0.0, stage_a_ms = 0.0, stage_b_ms = 0.0;
    int pf_bitwise_ok = 1;
    for (uint32_t r = 0; r < n_rows; r++) {
        p36_tokens pt = {0};
        for (int i = 0; i < depth; i++) p36_tokens_push(&pt, corpus.v[(int)r * depth + i]);

        if (!pipelined_prefill) {
            if (p36_session_create(&sess[r], e, ctx) != 0 ||
                p36_session_sync(sess[r], &pt, err, sizeof(err)) != 0) {
                fprintf(stderr, "coord: local sync %u failed: %s\n", r, err);
                return 1;
            }
            cur_tok[r] = p36_session_argmax(sess[r]);
            if (check_logits) {
                if (p36_session_create(&ref_sess[r], e, ctx) != 0 ||
                    p36_session_sync(ref_sess[r], &pt, err, sizeof(err)) != 0) return 1;
            }
            create_hdr_t ch = { .slot = r, .ctx = (uint32_t)ctx, .n_tok = (uint32_t)depth };
            memcpy(msg_buf, &ch, sizeof(ch));
            memcpy(msg_buf + sizeof(ch), pt.v, (size_t)depth * sizeof(int32_t));
            if (rpc_send(fd, STAGE_MSG_CREATE, msg_buf, sizeof(ch) + (size_t)depth * sizeof(int32_t), NULL) != 0) return 1;
            uint32_t rtype = 0; size_t rlen = 0; int32_t ack = -1;
            if (coord_recv(fd, &rtype, &ack, sizeof(ack), &rlen, NULL) != 0 || rtype != P36_RPC_MSG_RESULT ||
                rlen != sizeof(ack) || ack != 0) {
                fprintf(stderr, "coord: worker create slot %u failed\n", r);
                return 1;
            }
        } else {
            if (p36_session_create(&sess[r], e, ctx) != 0) return 1;
            create_hdr_t ch = { .slot = r, .ctx = (uint32_t)ctx, .n_tok = 0u };
            if (rpc_send(fd, STAGE_MSG_CREATE, &ch, sizeof(ch), NULL) != 0) return 1;
            uint32_t rtype = 0; size_t rlen = 0; int32_t ack = -1;
            if (coord_recv(fd, &rtype, &ack, sizeof(ack), &rlen, NULL) != 0 || rtype != P36_RPC_MSG_RESULT ||
                rlen != sizeof(ack) || ack != 0) return 1;

            double pf0 = now_ms();
            int in_flight = 0;
            const int max_in_flight = 2;
            for (int off = 0; off < depth; off += pf_chunk) {
                int c_len = depth - off;
                if (c_len > pf_chunk) c_len = pf_chunk;
                bool is_last = (off + c_len == depth);
                while (in_flight >= max_in_flight) {
                    int32_t pack = -1;
                    if (coord_recv(fd, &rtype, &pack, sizeof(pack), &rlen, NULL) != 0 || rtype != P36_RPC_MSG_RESULT ||
                        rlen != sizeof(pack) || pack != 0) return 1;
                    in_flight--;
                }
                prefill_hdr_t ph = { .slot = r, .n_tok = (uint32_t)c_len, .want_logits = is_last ? 1u : 0u, .bnd_bytes = 0u };
                size_t tok_bytes = (size_t)c_len * sizeof(int32_t);
                size_t bnd_bytes = 0;
                double ta0 = now_ms();
                if (p36_inkling2_stage_prefill(e, sess[r], pt.v + off, (uint32_t)c_len, 0u, cut,
                                                 NULL, 0, msg_buf + sizeof(ph) + tok_bytes, STAGE_BND_CAP, &bnd_bytes,
                                                 NULL, err, sizeof(err)) != 0) {
                    fprintf(stderr, "coord: stage_prefill(0,%u) failed: %s\n", cut, err);
                    return 1;
                }
                stage_a_ms += now_ms() - ta0;
                ph.bnd_bytes = (uint32_t)bnd_bytes;
                memcpy(msg_buf, &ph, sizeof(ph));
                memcpy(msg_buf + sizeof(ph), pt.v + off, tok_bytes);
                if (rpc_send(fd, STAGE_MSG_PREFILL, msg_buf, sizeof(ph) + tok_bytes + bnd_bytes, NULL) != 0) return 1;
                if (!is_last) {
                    in_flight++;
                } else {
                    while (in_flight > 0) {
                        int32_t pack = -1;
                        if (coord_recv(fd, &rtype, &pack, sizeof(pack), &rlen, NULL) != 0 || rtype != P36_RPC_MSG_RESULT ||
                            rlen != sizeof(pack) || pack != 0) return 1;
                        in_flight--;
                    }
                    if (coord_recv(fd, &rtype, res_buf, res_cap, &rlen, NULL) != 0 || rtype != P36_RPC_MSG_RESULT) return 1;
                    if (hl && hl_finish(e, &sess[r], 1u, pt.v + off, true, (uint32_t)c_len, res_buf, &rlen, hl_lg, n_vocab,
                                        check_logits, err, sizeof(err)) != 0) {
                        fprintf(stderr, "coord: head (prefill) failed: %s\n", err);
                        return 1;
                    }
                    /* the reply must hold the row count, one top2 and, with --logits, the logits */
                    if (rlen < sizeof(uint32_t) + sizeof(row_top2_t) + (check_logits ? (size_t)n_vocab * sizeof(float) : 0u)) {
                        fprintf(stderr, "coord: short prefill result (%zu bytes)\n", rlen);
                        return 1;
                    }
                    row_top2_t top;
                    memcpy(&top, res_buf + sizeof(uint32_t), sizeof(top));
                    cur_tok[r] = top.argmax;
                    size_t lg_off = sizeof(uint32_t) + sizeof(row_top2_t);
                    size_t sb_off = lg_off + (size_t)n_vocab * sizeof(float);
                    if (rlen >= sb_off + sizeof(double)) {
                        double sb = 0.0;
                        memcpy(&sb, res_buf + sb_off, sizeof(sb));
                        stage_b_ms += sb;
                    }
                    if (check_logits) {
                        const float *wire_lg = (const float *)(res_buf + lg_off);
                        if (p36_session_create(&ref_sess[r], e, ctx) != 0 ||
                            p36_session_sync(ref_sess[r], &pt, err, sizeof(err)) != 0) return 1;
                        int nv = 0;
                        const float *ref_lg = p36_session_logits(ref_sess[r], &nv);
                        if (memcmp(wire_lg, ref_lg, (size_t)n_vocab * sizeof(float)) != 0) {
                            fprintf(stderr, "FAIL prefill bitwise slot=%u depth=%d\n", r, depth);
                            pf_bitwise_ok = 0;
                        }
                    }
                }
            }
            pf_ms += now_ms() - pf0;
        }
        p36_tokens_free(&pt);
    }

    if (pipelined_prefill) {
        double pf_tps = ((double)n_rows * (double)depth) / (pf_ms / 1000.0);
        printf("PREFILL cut=%u rows=%u depth=%d chunk=%d logits=%d bitwise=%s wall_ms=%.1f stage_a_ms=%.1f stage_b_ms=%.1f prefill_tps=%.2f\n",
               cut, n_rows, depth, pf_chunk, check_logits ? 1 : 0,
               check_logits ? (pf_bitwise_ok ? "EQUAL" : "DIFF") : "n/a",
               pf_ms, stage_a_ms, stage_b_ms, pf_tps);
    }

    int bitwise_ok = 1;
    uint64_t tok_hash = 1469598103934665603ull;
    double t_all0 = now_ms();
    double ph_a = 0.0, ph_w = 0.0, ph_h = 0.0;   /* phase totals over all steps */
    for (int st = 0; st < steps; st++) {
        double ts0 = now_ms();
        work_prefix_t wp = {0};
        for (uint32_t r = 0; r < n_rows; r++) {
            wp.tokens[r] = cur_tok[r];
            tok_hash = (tok_hash ^ (uint64_t)(uint32_t)cur_tok[r]) * 1099511628211ull;   /* FNV-1a over the token fed at every step */
        }
        wp.want_logits = check_logits ? 1u : 0u;
        wp.n_rows = n_rows;
        size_t bnd_bytes = 0;
        const double tq0 = now_ms();
        if (p36_inkling2_stage_run(e, sess, n_rows, wp.tokens, 0u, cut,
                                   NULL, 0, msg_buf + sizeof(wp), STAGE_BND_CAP, &bnd_bytes,
                                   NULL, err, sizeof(err)) != 0) {
            fprintf(stderr, "coord: stage_run(0,%u) failed step %d: %s\n", cut, st, err);
            return 1;
        }
        ph_a += now_ms() - tq0;
        memcpy(msg_buf, &wp, sizeof(wp));
        if (rpc_send(fd, P36_RPC_MSG_WORK, msg_buf, sizeof(wp) + bnd_bytes, &g_step_opts) != 0) return 1;

        uint32_t rtype = 0; size_t rlen = 0;
        const double tr0 = now_ms();
        if (coord_recv(fd, &rtype, res_buf, res_cap, &rlen, &g_step_opts) != 0 || rtype != P36_RPC_MSG_RESULT) {
            fprintf(stderr, "coord: recv result failed step %d\n", st);
            return 1;
        }
        ph_w += now_ms() - tr0;
        const double th0 = now_ms();
        if (hl && hl_finish(e, sess, n_rows, wp.tokens, false, 0u, res_buf, &rlen, hl_lg, n_vocab, check_logits, err, sizeof(err)) != 0) {
            fprintf(stderr, "coord: head failed step %d: %s\n", st, err);
            return 1;
        }
        ph_h += now_ms() - th0;
        if (rlen < sizeof(uint32_t) + (size_t)n_rows * sizeof(row_top2_t) +
                   (check_logits ? (size_t)n_rows * (size_t)n_vocab * sizeof(float) : 0u)) {
            fprintf(stderr, "coord: short result step %d (%zu bytes)\n", st, rlen);
            return 1;
        }
        uint32_t n_rows_out = 0;
        memcpy(&n_rows_out, res_buf, sizeof(n_rows_out));
        if (n_rows_out != n_rows) return 1;
        const row_top2_t *tops = (const row_top2_t *)(res_buf + sizeof(n_rows_out));

        if (check_logits) {
            const float *wire_lg = (const float *)(res_buf + sizeof(n_rows_out) + (size_t)n_rows * sizeof(row_top2_t));
            if (n_rows == 1u) {
                if (p36_session_eval(ref_sess[0], wp.tokens[0], err, sizeof(err)) != 0) return 1;
                int nv = 0;
                const float *ref_lg = p36_session_logits(ref_sess[0], &nv);
                if (memcmp(wire_lg, ref_lg, (size_t)n_vocab * sizeof(float)) != 0) {
                    fprintf(stderr, "FAIL bitwise step=%d rows=1\n", st);
                    bitwise_ok = 0;
                }
            } else {
                p36_decode_item items[4] = {{0}};
                for (uint32_t r = 0; r < n_rows; r++) {
                    items[r].session = ref_sess[r];
                    items[r].token = wp.tokens[r];
                }
                if (p36_sessions_eval_batch(items, (int)n_rows, err, sizeof(err)) != 0) return 1;
                for (uint32_t r = 0; r < n_rows; r++) {
                    int nv = 0;
                    const float *ref_lg = p36_session_logits(ref_sess[r], &nv);
                    if (memcmp(wire_lg + (size_t)r * (size_t)n_vocab, ref_lg, (size_t)n_vocab * sizeof(float)) != 0) {
                        fprintf(stderr, "FAIL bitwise step=%d row=%u\n", st, r);
                        bitwise_ok = 0;
                    }
                }
            }
        }
        for (uint32_t r = 0; r < n_rows; r++) cur_tok[r] = tops[r].argmax;
        step_ms[st] = now_ms() - ts0;
    }
    double wall_ms = now_ms() - t_all0;
    uint32_t free_sig = 0;
    rpc_send(fd, P36_RPC_MSG_FREE, &free_sig, sizeof(free_sig), NULL);
    printf("TOKENS steps=%d rows=%u fnv=%016llx\n", steps, n_rows, (unsigned long long)tok_hash);   /* equality witness across restricted and unrestricted runs */

    if (steps > 0) {
        qsort(step_ms, (size_t)steps, sizeof(double), cmp_double);
        double p50 = step_ms[steps / 2];
        double p99 = step_ms[(int)((double)(steps - 1) * 0.99)];
        double mx = step_ms[steps - 1];
        double agg_tps = ((double)n_rows * (double)steps) / (wall_ms / 1000.0);
        printf("DECODE cut=%u rows=%u steps=%d depth=%d logits=%d bitwise=%s wall_ms=%.1f agg_tps=%.2f step_p50=%.2fms p99=%.2fms max=%.2fms phase_a=%.2fms phase_wait=%.2fms phase_head=%.2fms\n",
               cut, n_rows, steps, depth, check_logits ? 1 : 0,
               check_logits ? (bitwise_ok ? "EQUAL" : "DIFF") : "n/a",
               wall_ms, agg_tps, p50, p99, mx, ph_a / steps, ph_w / steps, ph_h / steps);
    }

    for (uint32_t r = 0; r < n_rows; r++) {
        if (sess[r]) p36_session_free(sess[r]);
        if (ref_sess[r]) p36_session_free(ref_sess[r]);
    }
    free(msg_buf); free(res_buf); free(step_ms);
    p36_tokens_free(&corpus);
    return (check_logits && (!bitwise_ok || !pf_bitwise_ok)) ? 1 : 0;
}

/* ---- two-cut ring: coordinator runs [0,6) and [42,48) plus the head, the worker runs the loop core [6,42) ---- */
#define RING_CUT_A 6u
#define RING_CUT_B 42u
#define RFAIL() do { fprintf(stderr, "ring: failed at p36_stage.c line %d\n", __LINE__); return 1; } while (0)

static int run_worker_ring(p36_engine *e, const char *ip, int port) {
    p36_rpc_set_idle_timeout_ms(0);
    int lfd = p36_rpc_listen(ip, port, 4, NULL);
    if (lfd < 0) { fprintf(stderr, "worker: listen %s:%d failed: %s\n", ip, port, p36_rpc_strerror(lfd)); RFAIL(); }
    fprintf(stderr, "p36-stage ring worker: listening on %s:%d (stage [%u,%u))\n", ip, port, RING_CUT_A, RING_CUT_B);
    int fd = p36_rpc_accept(lfd, -1);
    if (fd < 0) { fprintf(stderr, "worker: accept failed: %s\n", p36_rpc_strerror(fd)); RFAIL(); }

    p36_rpc_hello local = make_hello(e, RING_CUT_A, RING_CUT_B, 8192u);
    local.flags |= P36_RPC_HF_RING; local.stage_id = 1u; local.n_stages = 2u;
    p36_rpc_hello peer = {0};
    int rc = p36_rpc_send_hello(fd, &local, NULL);
    if (rc == 0) rc = p36_rpc_recv_hello(fd, &peer, NULL);
    if (rc == 0) rc = p36_rpc_hello_validate(&local, &peer);
    if (rc == 0 && g_secret_len) rc = p36_rpc_auth_accept(fd, g_secret, g_secret_len, &local, &peer, NULL);
    if (rc != 0) { fprintf(stderr, "worker: hello failed: %s\n", p36_rpc_strerror(rc)); RFAIL(); }

    p36_session *sess[4] = {0};
    const size_t buf_cap = STAGE_BND_CAP + 64u * 1024u;
    uint8_t *buf = malloc(buf_cap), *out = malloc(buf_cap), *out2 = malloc(buf_cap);
    if (!buf || !out || !out2) RFAIL();
    const bool sync_reply = getenv("P36_RING_SYNC_REPLY") != NULL;
    wsend_t wq;
    memset(&wq, 0, sizeof(wq));
    wq.fd = fd; wq.buf[0] = out; wq.buf[1] = out2;
    pthread_mutex_init(&wq.mu, NULL); pthread_cond_init(&wq.cv, NULL);
    pthread_t wth;
    const bool have_wth = !sync_reply && pthread_create(&wth, NULL, wsend_main, &wq) == 0;
    int next_out = 0;
    char err[256] = {0};
    bool got_free = false;
    for (;;) {
        uint32_t mtype = 0;
        size_t mlen = 0;
        rc = p36_rpc_recv(fd, &mtype, buf, buf_cap, &mlen, NULL);
        if (rc == P36_RPC_E_CLOSED) {
            if (!got_free) { note_transport("worker: coordinator closed the connection without FREE (aborted run)", P36_RPC_E_CLOSED); RFAIL(); }
            break;
        }
        if (rc != 0) { note_transport("worker: recv failed", rc); RFAIL(); }
        size_t out_bytes = 0;
        if (mtype == STAGE_MSG_CREATE) {
            if (mlen != sizeof(create_hdr_t)) RFAIL();
            create_hdr_t ch;
            memcpy(&ch, buf, sizeof(ch));
            if (have_wth && wsend_drain(&wq) != 0) RFAIL();
            int32_t ack = 0;
            if (ch.slot >= 4u || ch.n_tok != 0u) ack = -1;   /* the ring syncs only through pipelined prefill */
            else {
                if (sess[ch.slot]) { p36_session_free(sess[ch.slot]); sess[ch.slot] = NULL; }
                if (p36_session_create(&sess[ch.slot], e, (int)ch.ctx) != 0) ack = -1;
            }
            if (rpc_send(fd, P36_RPC_MSG_RESULT, &ack, sizeof(ack), NULL) != 0) RFAIL();
        } else if (mtype == STAGE_MSG_PREFILL) {
            if (mlen < sizeof(prefill_hdr_t)) RFAIL();
            prefill_hdr_t ph;
            memcpy(&ph, buf, sizeof(ph));
            const size_t tok_bytes = (size_t)ph.n_tok * sizeof(int32_t);
            if (ph.slot >= 4u || !sess[ph.slot] || mlen != sizeof(ph) + tok_bytes + ph.bnd_bytes) RFAIL();
            uint8_t *ob = have_wth ? (next_out ? out2 : out) : out;
            if (have_wth) wsend_wait_free(&wq, next_out);
            int s_rc = p36_inkling2_stage_prefill(e, sess[ph.slot], (const int *)(buf + sizeof(ph)), ph.n_tok,
                                                  RING_CUT_A, RING_CUT_B, buf + sizeof(ph) + tok_bytes, ph.bnd_bytes,
                                                  ob, buf_cap, &out_bytes, NULL, err, sizeof(err));
            if (s_rc != 0) { worker_err(fd, "stage_prefill failed", err); RFAIL(); }
            if (have_wth) { if (wsend_push(&wq, next_out, out_bytes) != 0) RFAIL(); next_out ^= 1; }
            else if (rpc_send(fd, P36_RPC_MSG_RESULT, out, out_bytes, NULL) != 0) RFAIL();
            if (ph.want_logits) p36_inkling2_stage_release_prefill(sess[ph.slot]);   /* last chunk of the row: free its slab now */
        } else if (mtype == P36_RPC_MSG_WORK) {
            if (mlen < sizeof(work_prefix_t)) RFAIL();
            work_prefix_t wp;
            memcpy(&wp, buf, sizeof(wp));
            if (wp.n_rows == 0u || wp.n_rows > 4u) RFAIL();
            p36_session *rs[4];
            for (uint32_t r = 0; r < wp.n_rows; r++) { if (!sess[r]) RFAIL(); rs[r] = sess[r]; }
            if (have_wth && wsend_drain(&wq) != 0) RFAIL();
            int s_rc = p36_inkling2_stage_run(e, rs, wp.n_rows, wp.tokens, RING_CUT_A, RING_CUT_B,
                                              buf + sizeof(wp), mlen - sizeof(wp), out, buf_cap, &out_bytes,
                                              NULL, err, sizeof(err));
            if (s_rc != 0) { worker_err(fd, "stage_run failed", err); RFAIL(); }
            if (rpc_send(fd, P36_RPC_MSG_RESULT, out, out_bytes, NULL) != 0) RFAIL();
        } else if (mtype == P36_RPC_MSG_FREE) {
            got_free = true;
            break;
        } else {
            fprintf(stderr, "worker: unexpected msg type %u\n", mtype);
            RFAIL();
        }
    }
    if (have_wth) {
        (void)wsend_drain(&wq);
        pthread_mutex_lock(&wq.mu); wq.stop = true; pthread_cond_broadcast(&wq.cv); pthread_mutex_unlock(&wq.mu);
        pthread_join(wth, NULL);
    }
    for (uint32_t i = 0; i < 4u; i++) if (sess[i]) p36_session_free(sess[i]);
    free(buf); free(out); free(out2);
    return 0;
}

/* Head forward [0,6) of one prefill chunk of session sa, packed as a PREFILL message in msg_buf. */
static int ring_prep_chunk(p36_engine *e, p36_session *sa, uint32_t slot, const int *toks, int c_len, bool last,
                           uint8_t *msg_buf, size_t *msg_len, double *local_ms, char *err, size_t errlen) {
    /* want_logits marks the last chunk of the row: the worker frees its prefill slab after it */
    prefill_hdr_t ph = { .slot = slot, .n_tok = (uint32_t)c_len, .want_logits = last ? 1u : 0u, .bnd_bytes = 0u };
    const size_t tok_bytes = (size_t)c_len * sizeof(int32_t);
    size_t bnd_bytes = 0;
    double t0 = now_ms();
    if (p36_inkling2_stage_prefill(e, sa, toks, (uint32_t)c_len, 0u, RING_CUT_A, NULL, 0,
                                   msg_buf + sizeof(ph) + tok_bytes, STAGE_BND_CAP, &bnd_bytes, NULL, err, errlen) != 0) {
        fprintf(stderr, "coord: head stage_prefill(0,%u) failed: %s\n", RING_CUT_A, err);
        return 1;
    }
    *local_ms += now_ms() - t0;
    ph.bnd_bytes = (uint32_t)bnd_bytes;
    memcpy(msg_buf, &ph, sizeof(ph));
    memcpy(msg_buf + sizeof(ph), toks, tok_bytes);
    *msg_len = sizeof(ph) + tok_bytes + bnd_bytes;
    return 0;
}

typedef struct {
    int fd;
    uint8_t *buf[2];
    size_t len[2];
    int head, tail, count;
    int send_err;
    bool stop;
    pthread_mutex_t mu;
    pthread_cond_t cv_prod;
    pthread_cond_t cv_cons;
} ring_sender_ctx_t;

static void *ring_sender_main(void *arg) {
    ring_sender_ctx_t *ctx = (ring_sender_ctx_t *)arg;
    for (;;) {
        pthread_mutex_lock(&ctx->mu);
        while (ctx->count == 0 && !ctx->stop) {
            pthread_cond_wait(&ctx->cv_cons, &ctx->mu);
        }
        if (ctx->count == 0 && ctx->stop) {
            pthread_mutex_unlock(&ctx->mu);
            break;
        }
        uint8_t *b = ctx->buf[ctx->tail];
        size_t l = ctx->len[ctx->tail];
        pthread_mutex_unlock(&ctx->mu);

        int rc = p36_rpc_send(ctx->fd, STAGE_MSG_PREFILL, b, l, NULL);

        pthread_mutex_lock(&ctx->mu);
        if (rc != 0) {
            ctx->send_err = rc;
            ctx->stop = true;
        }
        ctx->tail = (ctx->tail + 1) & 1;
        ctx->count--;
        pthread_cond_signal(&ctx->cv_prod);
        pthread_mutex_unlock(&ctx->mu);
        if (rc != 0) break;
    }
    return NULL;
}

static int run_coordinator_ring(p36_engine *e, const char *ip, int port, const char *corpus_path, uint32_t n_rows,
                                int steps, int depth, int ctx, bool check_logits, int pf_chunk) {
    FILE *fp = fopen(corpus_path, "rb");
    if (!fp) { fprintf(stderr, "coord: cannot open %s\n", corpus_path); RFAIL(); }
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    rewind(fp);
    char *txt = malloc((size_t)fsz + 1u);
    if (!txt || fread(txt, 1, (size_t)fsz, fp) != (size_t)fsz) RFAIL();
    txt[fsz] = '\0';
    fclose(fp);
    p36_tokens corpus = {0};
    p36_tokenize_text(e, txt, &corpus);
    free(txt);
    if (corpus.len < (int)n_rows * depth + 16) { fprintf(stderr, "coord: corpus too short (%d)\n", corpus.len); RFAIL(); }

    int fd = p36_rpc_connect(ip, port, 30000);
    if (fd < 0) { g_exit_code = 3; fprintf(stderr, "coord: connect %s:%d failed: %s\n", ip, port, p36_rpc_strerror(fd)); RFAIL(); }
    p36_rpc_hello local = make_hello(e, 0u, RING_CUT_A, (uint32_t)ctx);
    local.il2_start = RING_CUT_B; local.il2_end = STAGE_N_LOGICAL;
    local.flags |= P36_RPC_HF_RING; local.stage_id = 0u; local.n_stages = 2u;
    p36_rpc_hello peer = {0};
    int rc = p36_rpc_send_hello(fd, &local, NULL);
    if (rc == 0) rc = p36_rpc_recv_hello(fd, &peer, NULL);
    if (rc == 0) rc = p36_rpc_hello_validate(&local, &peer);
    if (rc == 0 && g_secret_len) rc = p36_rpc_auth_connect(fd, g_secret, g_secret_len, &local, &peer, NULL);
    if (rc != 0) { fprintf(stderr, "coord: hello failed: %s\n", p36_rpc_strerror(rc)); RFAIL(); }

    const int n_vocab = p36_engine_vocab_size(e);
    p36_session *sa[4] = {0}, *sb[4] = {0}, *ref_sess[4] = {0};   /* head [0,6), tail [42,48), reference (full model) */
    int32_t cur_tok[4] = {0};
    char err[256] = {0};
    const size_t msg_cap = sizeof(prefill_hdr_t) + (size_t)depth * sizeof(int32_t) + STAGE_BND_CAP;
    const size_t res_cap = STAGE_BND_CAP + 64u * 1024u;
    uint8_t *msg_buf = malloc(msg_cap), *res_buf = malloc(res_cap);
    float *lg = malloc(4u * (size_t)n_vocab * sizeof(float));
    double *step_ms = malloc((size_t)(steps > 0 ? steps : 1) * sizeof(double));
    if (!msg_buf || !res_buf || !lg || !step_ms) RFAIL();
    {   /* one boundary must fit the buffers: the larger one is at layer 42, 1 + 3 vectors of FP32 per token */
        const int max_chunk = (int)((STAGE_BND_CAP - 64u) / ((size_t)4u * STAGE_DIM * 4u));
        if (pf_chunk > max_chunk) {
            fprintf(stderr, "coord: --prefill-chunk %d does not fit one boundary at layer 42, using %d\n", pf_chunk, max_chunk);
            pf_chunk = max_chunk;
        }
    }

    double pf_ms = 0.0, local_ms = 0.0, wait_ms = 0.0;
    int pf_bitwise_ok = 1;
    uint8_t *tx_buf0 = malloc(msg_cap), *tx_buf1 = malloc(msg_cap);
    if (!tx_buf0 || !tx_buf1) { free(tx_buf0); free(tx_buf1); RFAIL(); }
    ring_sender_ctx_t sctx = {
        .fd = fd, .buf = { tx_buf0, tx_buf1 }, .len = { 0, 0 },
        .head = 0, .tail = 0, .count = 0, .send_err = 0, .stop = false,
        .mu = PTHREAD_MUTEX_INITIALIZER, .cv_prod = PTHREAD_COND_INITIALIZER, .cv_cons = PTHREAD_COND_INITIALIZER
    };
    pthread_t tx_thr;
    if (pthread_create(&tx_thr, NULL, ring_sender_main, &sctx) != 0) {
        free(tx_buf0); free(tx_buf1); RFAIL();
    }
#define RING_STOP_SENDER() do { \
    pthread_mutex_lock(&sctx.mu); sctx.stop = true; pthread_cond_broadcast(&sctx.cv_cons); pthread_mutex_unlock(&sctx.mu); \
    pthread_join(tx_thr, NULL); \
    pthread_mutex_destroy(&sctx.mu); pthread_cond_destroy(&sctx.cv_prod); pthread_cond_destroy(&sctx.cv_cons); \
    free(tx_buf0); free(tx_buf1); \
} while (0)

    for (uint32_t r = 0; r < n_rows; r++) {
        p36_tokens pt = {0};
        for (int i = 0; i < depth; i++) p36_tokens_push(&pt, corpus.v[(int)r * depth + i]);
        if (p36_session_create(&sa[r], e, ctx) != 0 || p36_session_create(&sb[r], e, ctx) != 0) { RING_STOP_SENDER(); RFAIL(); }
        create_hdr_t ch = { .slot = r, .ctx = (uint32_t)ctx, .n_tok = 0u };
        if (rpc_send(fd, STAGE_MSG_CREATE, &ch, sizeof(ch), NULL) != 0) { RING_STOP_SENDER(); RFAIL(); }
        uint32_t rtype = 0; size_t rlen = 0; int32_t ack = -1;
        if (coord_recv(fd, &rtype, &ack, sizeof(ack), &rlen, NULL) != 0 || rtype != P36_RPC_MSG_RESULT ||
            rlen != sizeof(ack) || ack != 0) { fprintf(stderr, "coord: worker create slot %u failed\n", r); RING_STOP_SENDER(); RFAIL(); }

        /* Dedicated sender thread keeps up to 2 chunks in flight without send-send deadlock:
         * main thread runs tail(k-1), head(k+1), and p36_rpc_recv(res_buf) while sender thread
         * concurrently runs p36_rpc_send(STAGE_MSG_PREFILL) on full-duplex TCP. */
        double pf0 = now_ms();
        int off = 0, in_flight = 0;
        int q_off[2] = {0, 0}, q_len[2] = {0, 0}, q_head = 0, q_tail = 0;
        int t_off = 0, t_len = 0;
        bool pend_tail = false;
        for (;;) {
            if (off < depth && in_flight < 2) {
                pthread_mutex_lock(&sctx.mu);
                while (sctx.count == 2 && !sctx.send_err) pthread_cond_wait(&sctx.cv_prod, &sctx.mu);
                int serr = sctx.send_err;
                int slot_idx = sctx.head;
                pthread_mutex_unlock(&sctx.mu);
                if (serr != 0) { note_transport("coord: sender thread failed", serr); RING_STOP_SENDER(); RFAIL(); }

                int p_off = off, p_len = depth - off;
                if (p_len > pf_chunk) p_len = pf_chunk;
                size_t mlen = 0;
                if (ring_prep_chunk(e, sa[r], r, pt.v + p_off, p_len, p_off + p_len == depth, sctx.buf[slot_idx], &mlen, &local_ms, err, sizeof(err))) {
                    RING_STOP_SENDER(); RFAIL();
                }
                q_off[q_head] = p_off; q_len[q_head] = p_len; q_head = (q_head + 1) & 1;

                pthread_mutex_lock(&sctx.mu);
                sctx.len[slot_idx] = mlen;
                sctx.head = (sctx.head + 1) & 1;
                sctx.count++;
                pthread_cond_signal(&sctx.cv_cons);
                pthread_mutex_unlock(&sctx.mu);

                off += p_len; in_flight++;
            }
            if (pend_tail) {
                const bool t_last = (t_off + t_len == depth);
                double t0 = now_ms();
                if (p36_inkling2_stage_prefill(e, sb[r], pt.v + t_off, (uint32_t)t_len, RING_CUT_B, STAGE_N_LOGICAL,
                                               res_buf, rlen, NULL, 0, NULL, t_last ? lg : NULL, err, sizeof(err)) != 0) {
                    fprintf(stderr, "coord: tail stage_prefill(%u,%u) failed: %s\n", RING_CUT_B, STAGE_N_LOGICAL, err);
                    RING_STOP_SENDER(); RFAIL();
                }
                local_ms += now_ms() - t0;
                pend_tail = false;
                if (t_last) {
                    row_top2_t top;
                    top2_from_logits(lg, n_vocab, &top);
                    cur_tok[r] = top.argmax;
                    if (check_logits) {
                        if (p36_session_create(&ref_sess[r], e, ctx) != 0 ||
                            p36_session_sync(ref_sess[r], &pt, err, sizeof(err)) != 0) { RING_STOP_SENDER(); RFAIL(); }
                        int nv = 0;
                        const float *ref_lg = p36_session_logits(ref_sess[r], &nv);
                        if (memcmp(lg, ref_lg, (size_t)n_vocab * sizeof(float)) != 0) {
                            fprintf(stderr, "FAIL prefill bitwise slot=%u depth=%d\n", r, depth);
                            pf_bitwise_ok = 0;
                        }
                        p36_inkling2_stage_release_prefill(ref_sess[r]);
                    }
                }
            }
            if (off < depth && in_flight < 2) {
                pthread_mutex_lock(&sctx.mu);
                while (sctx.count == 2 && !sctx.send_err) pthread_cond_wait(&sctx.cv_prod, &sctx.mu);
                int serr = sctx.send_err;
                int slot_idx = sctx.head;
                pthread_mutex_unlock(&sctx.mu);
                if (serr != 0) { note_transport("coord: sender thread failed", serr); RING_STOP_SENDER(); RFAIL(); }

                int p_off = off, p_len = depth - off;
                if (p_len > pf_chunk) p_len = pf_chunk;
                size_t mlen = 0;
                if (ring_prep_chunk(e, sa[r], r, pt.v + p_off, p_len, p_off + p_len == depth, sctx.buf[slot_idx], &mlen, &local_ms, err, sizeof(err))) {
                    RING_STOP_SENDER(); RFAIL();
                }
                q_off[q_head] = p_off; q_len[q_head] = p_len; q_head = (q_head + 1) & 1;

                pthread_mutex_lock(&sctx.mu);
                sctx.len[slot_idx] = mlen;
                sctx.head = (sctx.head + 1) & 1;
                sctx.count++;
                pthread_cond_signal(&sctx.cv_cons);
                pthread_mutex_unlock(&sctx.mu);

                off += p_len; in_flight++;
            }
            if (in_flight > 0) {
                double w0 = now_ms();
                if (coord_recv(fd, &rtype, res_buf, res_cap, &rlen, NULL) != 0 || rtype != P36_RPC_MSG_RESULT) {
                    fprintf(stderr, "coord: recv prefill reply failed\n");
                    RING_STOP_SENDER(); RFAIL();
                }
                wait_ms += now_ms() - w0;
                t_off = q_off[q_tail]; t_len = q_len[q_tail]; q_tail = (q_tail + 1) & 1;
                in_flight--; pend_tail = true;
            }
            if (off >= depth && in_flight == 0 && !pend_tail) break;
        }
        pf_ms += now_ms() - pf0;
        p36_inkling2_stage_release_prefill(sa[r]);   /* this row's prefill is over: its slabs must not add up over 4 rows */
        p36_inkling2_stage_release_prefill(sb[r]);
        p36_tokens_free(&pt);
    }
    RING_STOP_SENDER();
#undef RING_STOP_SENDER
    printf("PREFILL ring cut=%u,%u rows=%u depth=%d chunk=%d logits=%d bitwise=%s wall_ms=%.1f local_ms=%.1f wait_ms=%.1f prefill_tps=%.2f\n",
           RING_CUT_A, RING_CUT_B, n_rows, depth, pf_chunk, check_logits ? 1 : 0,
           check_logits ? (pf_bitwise_ok ? "EQUAL" : "DIFF") : "n/a", pf_ms, local_ms, wait_ms,
           ((double)n_rows * (double)depth) / (pf_ms / 1000.0));

    int bitwise_ok = 1;
    uint64_t tok_hash = 1469598103934665603ull;
    double t_all0 = now_ms();
    for (int st = 0; st < steps; st++) {
        double ts0 = now_ms();
        work_prefix_t wp = {0};
        for (uint32_t r = 0; r < n_rows; r++) {
            wp.tokens[r] = cur_tok[r];
            tok_hash = (tok_hash ^ (uint64_t)(uint32_t)cur_tok[r]) * 1099511628211ull;
        }
        wp.want_logits = 0u;
        wp.n_rows = n_rows;
        size_t bnd_bytes = 0;
        if (p36_inkling2_stage_run(e, sa, n_rows, wp.tokens, 0u, RING_CUT_A, NULL, 0, msg_buf + sizeof(wp), STAGE_BND_CAP,
                                   &bnd_bytes, NULL, err, sizeof(err)) != 0) {
            fprintf(stderr, "coord: head stage_run failed step %d: %s\n", st, err);
            RFAIL();
        }
        memcpy(msg_buf, &wp, sizeof(wp));
        if (rpc_send(fd, P36_RPC_MSG_WORK, msg_buf, sizeof(wp) + bnd_bytes, &g_step_opts) != 0) RFAIL();
        uint32_t rtype = 0; size_t rlen = 0;
        double w0 = now_ms();
        if (coord_recv(fd, &rtype, res_buf, res_cap, &rlen, &g_step_opts) != 0 || rtype != P36_RPC_MSG_RESULT) {
            fprintf(stderr, "coord: recv result failed step %d\n", st);
            RFAIL();
        }
        wait_ms += now_ms() - w0;
        if (p36_inkling2_stage_run_f(e, sb, n_rows, wp.tokens, RING_CUT_B, STAGE_N_LOGICAL, res_buf, rlen, NULL, 0, NULL,
                                     lg, err, sizeof(err), check_logits ? 0u : P36_STAGE_TOP2) != 0) {   /* no --logits: argmax on the GPU */
            fprintf(stderr, "coord: tail stage_run failed step %d: %s\n", st, err);
            RFAIL();
        }
        if (check_logits) {
            if (n_rows == 1u) {
                if (p36_session_eval(ref_sess[0], wp.tokens[0], err, sizeof(err)) != 0) RFAIL();
                int nv = 0;
                const float *ref_lg = p36_session_logits(ref_sess[0], &nv);
                if (memcmp(lg, ref_lg, (size_t)n_vocab * sizeof(float)) != 0) { fprintf(stderr, "FAIL bitwise step=%d rows=1\n", st); bitwise_ok = 0; }
            } else {
                p36_decode_item items[4] = {{0}};
                for (uint32_t r = 0; r < n_rows; r++) { items[r].session = ref_sess[r]; items[r].token = wp.tokens[r]; }
                if (p36_sessions_eval_batch(items, (int)n_rows, err, sizeof(err)) != 0) RFAIL();
                for (uint32_t r = 0; r < n_rows; r++) {
                    int nv = 0;
                    const float *ref_lg = p36_session_logits(ref_sess[r], &nv);
                    if (memcmp(lg + (size_t)r * (size_t)n_vocab, ref_lg, (size_t)n_vocab * sizeof(float)) != 0) {
                        fprintf(stderr, "FAIL bitwise step=%d row=%u\n", st, r);
                        bitwise_ok = 0;
                    }
                }
            }
        }
        for (uint32_t r = 0; r < n_rows; r++) {
            if (!check_logits) { cur_tok[r] = ((const int32_t *)lg)[2u * r]; continue; }
            row_top2_t top;
            top2_from_logits(lg + (size_t)r * (size_t)n_vocab, n_vocab, &top);
            cur_tok[r] = top.argmax;
        }
        step_ms[st] = now_ms() - ts0;
    }
    double wall_ms = now_ms() - t_all0;
    uint32_t free_sig = 0;
    rpc_send(fd, P36_RPC_MSG_FREE, &free_sig, sizeof(free_sig), NULL);
    printf("TOKENS steps=%d rows=%u fnv=%016llx\n", steps, n_rows, (unsigned long long)tok_hash);
    if (steps > 0) {
        qsort(step_ms, (size_t)steps, sizeof(double), cmp_double);
        printf("DECODE ring cut=%u,%u rows=%u steps=%d depth=%d logits=%d bitwise=%s wall_ms=%.1f agg_tps=%.2f step_p50=%.2fms p99=%.2fms max=%.2fms\n",
               RING_CUT_A, RING_CUT_B, n_rows, steps, depth, check_logits ? 1 : 0,
               check_logits ? (bitwise_ok ? "EQUAL" : "DIFF") : "n/a", wall_ms,
               ((double)n_rows * (double)steps) / (wall_ms / 1000.0), step_ms[steps / 2],
               step_ms[(int)((double)(steps - 1) * 0.99)], step_ms[steps - 1]);
    }
    for (uint32_t r = 0; r < n_rows; r++) {
        if (sa[r]) p36_session_free(sa[r]);
        if (sb[r]) p36_session_free(sb[r]);
        if (ref_sess[r]) p36_session_free(ref_sess[r]);
    }
    free(msg_buf); free(res_buf); free(lg); free(step_ms);
    p36_tokens_free(&corpus);
    return (check_logits && (!bitwise_ok || !pf_bitwise_ok)) ? 1 : 0;
}

/* ---- pool coordinator with recovery (--pool) ---- */
typedef struct {
    p36_engine *e;
    const char *ip[2]; int port[2];           /* [0] primary, [1] spare (ip NULL = none) */
    uint32_t cut, n_rows; int ctx, pf_chunk; bool hl;
    int n_vocab; int fd; int target;          /* target: index of the worker we are attached to */
    p36_session *sess[4];
    int *hist[4]; int hist_len[4];            /* prompt plus every token fed so far, per row */
    int32_t cur_tok[4];
    uint8_t *msg_buf, *res_buf; size_t res_cap; float *hl_lg;
    double attach_deadline_ms;                 /* absolute time (now_ms) by which the current attach must be done */
} pool_t;

static void pool_close(pool_t *P) {
    if (P->fd >= 0) { close(P->fd); P->fd = -1; }
    for (uint32_t r = 0; r < P->n_rows; r++) if (P->sess[r]) { p36_session_free(P->sess[r]); P->sess[r] = NULL; }
}

/* Chunked pipelined prefill of the whole history of row r through both stages; sets cur_tok[r]. Returns 0 or a negative RPC code, 1 = local failure. */
/* Options for one RPC call during an attach: the time left until the attach deadline, at least 200 ms, at most the default. */
static const p36_rpc_opts *pool_o(pool_t *P, p36_rpc_opts *o) {
    double left = P->attach_deadline_ms - now_ms();
    if (left < 200.0) left = 200.0;
    if (left > (double)P36_RPC_DEFAULT_DEADLINE_MS) left = (double)P36_RPC_DEFAULT_DEADLINE_MS;
    o->deadline_ms = (int)left; o->cancel = NULL; o->cancel_ud = NULL;
    return o;
}

static int pool_prefill_row(pool_t *P, uint32_t r) {
    p36_rpc_opts po;
    char err[256] = {0};
    const int total = P->hist_len[r];
    create_hdr_t ch = { .slot = r, .ctx = (uint32_t)P->ctx, .n_tok = 0u };
    uint32_t rtype = 0; size_t rlen = 0; int32_t ack = -1;
    if (p36_session_create(&P->sess[r], P->e, P->ctx) != 0) return 1;
    int rc = rpc_send(P->fd, STAGE_MSG_CREATE, &ch, sizeof(ch), pool_o(P, &po));
    if (rc != 0) return rc;
    rc = coord_recv(P->fd, &rtype, &ack, sizeof(ack), &rlen, pool_o(P, &po));
    if (rc != 0) return rc;
    if (rtype != P36_RPC_MSG_RESULT || rlen != sizeof(ack) || ack != 0) return 1;
    int in_flight = 0;
    for (int off = 0; off < total; off += P->pf_chunk) {
        int c_len = total - off; if (c_len > P->pf_chunk) c_len = P->pf_chunk;
        const bool is_last = (off + c_len == total);
        while (in_flight >= 2) {
            int32_t pack = -1;
            rc = coord_recv(P->fd, &rtype, &pack, sizeof(pack), &rlen, pool_o(P, &po));
            if (rc != 0) return rc;
            if (rtype != P36_RPC_MSG_RESULT || rlen != sizeof(pack) || pack != 0) return 1;
            in_flight--;
        }
        prefill_hdr_t ph = { .slot = r, .n_tok = (uint32_t)c_len, .want_logits = is_last ? 1u : 0u, .bnd_bytes = 0u };
        const size_t tok_bytes = (size_t)c_len * sizeof(int32_t);
        size_t bnd_bytes = 0;
        if (p36_inkling2_stage_prefill(P->e, P->sess[r], P->hist[r] + off, (uint32_t)c_len, 0u, P->cut, NULL, 0,
                                       P->msg_buf + sizeof(ph) + tok_bytes, STAGE_BND_CAP, &bnd_bytes, NULL, err, sizeof(err)) != 0) {
            fprintf(stderr, "pool: head stage_prefill failed: %s\n", err);
            return 1;
        }
        ph.bnd_bytes = (uint32_t)bnd_bytes;
        memcpy(P->msg_buf, &ph, sizeof(ph));
        memcpy(P->msg_buf + sizeof(ph), P->hist[r] + off, tok_bytes);
        rc = rpc_send(P->fd, STAGE_MSG_PREFILL, P->msg_buf, sizeof(ph) + tok_bytes + bnd_bytes, pool_o(P, &po));
        if (rc != 0) return rc;
        if (!is_last) { in_flight++; continue; }
        while (in_flight > 0) {
            int32_t pack = -1;
            rc = coord_recv(P->fd, &rtype, &pack, sizeof(pack), &rlen, pool_o(P, &po));
            if (rc != 0) return rc;
            if (rtype != P36_RPC_MSG_RESULT || rlen != sizeof(pack) || pack != 0) return 1;
            in_flight--;
        }
        rc = coord_recv(P->fd, &rtype, P->res_buf, P->res_cap, &rlen, pool_o(P, &po));
        if (rc != 0) return rc;
        if (rtype != P36_RPC_MSG_RESULT) return 1;
        if (P->hl && hl_finish(P->e, &P->sess[r], 1u, P->hist[r] + off, true, (uint32_t)c_len, P->res_buf, &rlen, P->hl_lg,
                               P->n_vocab, false, err, sizeof(err)) != 0) {
            fprintf(stderr, "pool: head (prefill) failed: %s\n", err);
            return 1;
        }
        if (rlen < sizeof(uint32_t) + sizeof(row_top2_t)) return 1;
        row_top2_t top;
        memcpy(&top, P->res_buf + sizeof(uint32_t), sizeof(top));
        P->cur_tok[r] = top.argmax;
        p36_inkling2_stage_release_prefill(P->sess[r]);
    }
    return 0;
}

/* One attach attempt to worker target: connect, HELLO (and auth), prefill every row. 0 ok, >0 local failure, <0 RPC code. */
static int pool_attach_once(pool_t *P, int target) {
    int fd = p36_rpc_connect(P->ip[target], P->port[target], 2000);
    if (fd < 0) return fd;
    P->fd = fd;
    p36_rpc_hello local = make_hello(P->e, 0u, P->cut, (uint32_t)P->ctx);
    if (P->hl) local.flags |= P36_RPC_HF_HEAD_LOCAL;
    p36_rpc_hello peer = {0};
    p36_rpc_opts ho = { .deadline_ms = 10000 };
    int rc = p36_rpc_send_hello(fd, &local, &ho);
    if (rc == 0) rc = p36_rpc_recv_hello(fd, &peer, &ho);
    if (rc == 0) rc = p36_rpc_hello_validate(&local, &peer);
    if (rc == 0 && g_secret_len) {
        rc = p36_rpc_auth_connect(fd, g_secret, g_secret_len, &local, &peer, &ho);
        if (rc != 0) rc = P36_RPC_E_AUTH;   /* the worker closes on a wrong secret: a configuration error, do not retry */
    }
    if (rc != 0) return rc;
    P->target = target;
    for (uint32_t r = 0; r < P->n_rows; r++) {
        rc = pool_prefill_row(P, r);
        if (rc != 0) return rc;
    }
    return 0;
}

/* Attach with retries until the deadline. The primary is tried until grace_ms have passed since the failure, then the spare (its start
 * command runs once). Configuration errors (version, fingerprint, dims, range, auth) are not retried. Returns 0 or the last code. */
static int pool_attach(pool_t *P, double deadline_ms, double grace_ms, bool *spare_started) {
    const double t0 = now_ms();
    P->attach_deadline_ms = deadline_ms;
    int rc = 1, flip = 0;
    while (now_ms() < deadline_ms) {
        int target = 0;
        if (P->ip[1] && now_ms() - t0 >= grace_ms) {
            target = (flip++ & 1) ? 0 : 1;   /* after the grace period try the spare and the primary in turn */
            if (!*spare_started) {
                *spare_started = true;
                const char *cmd = getenv("P36_POOL_SPARE_START_CMD");
                if (cmd && cmd[0]) { fprintf(stderr, "pool: starting the spare with P36_POOL_SPARE_START_CMD\n"); (void)system(cmd); }
            }
        }
        rc = pool_attach_once(P, target);
        if (rc == 0) return 0;
        pool_close(P);
        if ((rc <= P36_RPC_E_VERSION && rc >= P36_RPC_E_RANGE) || rc == P36_RPC_E_AUTH) { fprintf(stderr, "pool: attach refused: %s\n", p36_rpc_strerror(rc)); return rc; }
        if (rc > 0) return rc;   /* local failure, retrying will not help */
        struct timespec ts = { 1, 0 };
        nanosleep(&ts, NULL);    /* worker still starting: wait a second, try again */
    }
    return rc < 0 ? rc : P36_RPC_E_TIMEOUT;
}

static int run_coordinator_pool(p36_engine *e, const char *ip, int port, const char *spare_ip, int spare_port, uint32_t cut,
                                const char *corpus_path, uint32_t n_rows, int steps, int depth, int ctx, int pf_chunk, bool hl,
                                int budget_s, int grace_s) {
    FILE *fp = fopen(corpus_path, "rb");
    if (!fp) { fprintf(stderr, "pool: cannot open %s\n", corpus_path); return 1; }
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    rewind(fp);
    char *txt = malloc((size_t)fsz + 1u);
    if (!txt || fread(txt, 1, (size_t)fsz, fp) != (size_t)fsz) return 1;
    txt[fsz] = '\0';
    fclose(fp);
    p36_tokens corpus = {0};
    p36_tokenize_text(e, txt, &corpus);
    free(txt);
    if (corpus.len < (int)n_rows * depth + 16) { fprintf(stderr, "pool: corpus too short (%d)\n", corpus.len); return 1; }
    if (ctx < depth + steps + 1) { fprintf(stderr, "pool: --ctx %d is too small for depth %d plus %d steps\n", ctx, depth, steps); return 1; }

    pool_t P;
    memset(&P, 0, sizeof(P));
    P.e = e; P.ip[0] = ip; P.port[0] = port; P.ip[1] = spare_ip; P.port[1] = spare_port;
    P.cut = cut; P.n_rows = n_rows; P.ctx = ctx; P.pf_chunk = pf_chunk; P.hl = hl; P.fd = -1;
    P.n_vocab = p36_engine_vocab_size(e);
    {
        const uint32_t nb = (cut == 6u) ? 1u : 3u;
        const int max_chunk = (int)((STAGE_BND_CAP - 64u) / ((size_t)(1u + nb) * STAGE_DIM * 4u));
        if (P.pf_chunk > max_chunk) P.pf_chunk = max_chunk;
    }
    P.msg_buf = malloc(sizeof(prefill_hdr_t) + (size_t)(depth + steps + 16) * sizeof(int32_t) + STAGE_BND_CAP);
    P.res_cap = STAGE_BND_CAP + 64u * 1024u;
    P.res_buf = malloc(P.res_cap);
    P.hl_lg = malloc(4u * (size_t)P.n_vocab * sizeof(float));
    double *step_ms = malloc((size_t)(steps > 0 ? steps : 1) * sizeof(double));
    if (!P.msg_buf || !P.res_buf || !P.hl_lg || !step_ms) return 1;
    for (uint32_t r = 0; r < n_rows; r++) {
        P.hist[r] = malloc((size_t)(depth + steps + 16) * sizeof(int));
        if (!P.hist[r]) return 1;
        for (int i = 0; i < depth; i++) P.hist[r][i] = corpus.v[(int)r * depth + i];
        P.hist_len[r] = depth;
    }
    const double budget_ms = (double)budget_s * 1000.0, grace_ms = (double)grace_s * 1000.0;
    int events = 0, done = 0;
    double pause_total = 0.0, pause_max = 0.0;
    int n_spare_attach = 0;
    bool spare_started = false;
    char err[256] = {0};

    /* initial attach: same budget, so a worker that is still loading is waited for */
    double t_att = now_ms();
    int rc = pool_attach(&P, t_att + budget_ms, grace_ms, &spare_started);
    const bool cfg_err = (rc <= P36_RPC_E_VERSION && rc >= P36_RPC_E_RANGE) || rc == P36_RPC_E_AUTH;
    if (rc != 0) { g_exit_code = (rc < 0 && !cfg_err) ? 3 : 1; snprintf(g_last_err, sizeof(g_last_err), "pool: initial attach failed: %s", rc < 0 ? p36_rpc_strerror(rc) : "local failure"); fprintf(stderr, "%s\n", g_last_err); return 1; }
    if (P.target == 1) n_spare_attach++;
    printf("POOL attached to %s:%d after %.0f ms, %u rows, history %d tokens\n", P.ip[P.target], P.port[P.target], now_ms() - t_att, n_rows, depth);

    uint64_t tok_hash = 1469598103934665603ull;
    double t_all0 = now_ms();
    while (done < steps) {
        const double ts0 = now_ms();
        work_prefix_t wp = {0};
        for (uint32_t r = 0; r < n_rows; r++) wp.tokens[r] = P.cur_tok[r];
        wp.want_logits = 0u;
        wp.n_rows = n_rows;
        size_t bnd_bytes = 0;
        int src = 0;
        if (p36_inkling2_stage_run(e, P.sess, n_rows, wp.tokens, 0u, cut, NULL, 0, P.msg_buf + sizeof(wp), STAGE_BND_CAP, &bnd_bytes,
                                   NULL, err, sizeof(err)) != 0) { fprintf(stderr, "pool: stage_run(0,%u) failed: %s\n", cut, err); src = 1; }
        uint32_t rtype = 0; size_t rlen = 0;
        if (src == 0) {
            memcpy(P.msg_buf, &wp, sizeof(wp));
            src = rpc_send(P.fd, P36_RPC_MSG_WORK, P.msg_buf, sizeof(wp) + bnd_bytes, &g_step_opts);
        }
        if (src == 0) src = coord_recv(P.fd, &rtype, P.res_buf, P.res_cap, &rlen, &g_step_opts);
        if (src == 0 && rtype != P36_RPC_MSG_RESULT) src = 1;
        if (src == 0 && P.hl && hl_finish(e, P.sess, n_rows, wp.tokens, false, 0u, P.res_buf, &rlen, P.hl_lg, P.n_vocab, false, err, sizeof(err)) != 0) src = 1;
        if (src == 0 && rlen < sizeof(uint32_t) + (size_t)n_rows * sizeof(row_top2_t)) src = 1;
        if (src == 0) {
            const row_top2_t *tops = (const row_top2_t *)(P.res_buf + sizeof(uint32_t));
            for (uint32_t r = 0; r < n_rows; r++) {
                tok_hash = (tok_hash ^ (uint64_t)(uint32_t)wp.tokens[r]) * 1099511628211ull;
                P.hist[r][P.hist_len[r]++] = wp.tokens[r];     /* the token fed is now part of the history */
                P.cur_tok[r] = tops[r].argmax;
            }
            step_ms[done++] = now_ms() - ts0;
            continue;
        }
        /* step failed: recoverable only if the worker side failed (transport or reported error) and recovery is on */
        if (src > 0 || budget_s <= 0 || (g_exit_code != 2 && g_exit_code != 3)) { if (src > 0) g_exit_code = 1; return 1; }
        events++;
        const double t_fail = now_ms();
        {
            /* the cause is cut to 160 bytes so that the whole message fits g_last_err */
            char why[161];
            const char *cause = g_last_err[0] ? g_last_err : "worker lost";
            const size_t n = strnlen(cause, sizeof(why) - 1u);
            memcpy(why, cause, n);
            why[n] = '\0';
            snprintf(g_last_err, sizeof(g_last_err), "step %d failed (%.160s), recovering within %d s", done, why, budget_s);
        }
        fprintf(stderr, "pool: DEGRADED: %s\n", g_last_err);
        run_alert_hook("coordinator", 4);
        pool_close(&P);
        g_exit_code = 1;
        rc = pool_attach(&P, t_fail + budget_ms, grace_ms, &spare_started);
        if (rc != 0) {
            g_exit_code = 3;
            snprintf(g_last_err, sizeof(g_last_err), "pool: not recovered within %d s: %s", budget_s, rc < 0 ? p36_rpc_strerror(rc) : "local failure");
            fprintf(stderr, "%s\n", g_last_err);
            return 1;
        }
        if (P.target == 1) n_spare_attach++;
        const double pause = now_ms() - t_fail;
        pause_total += pause; if (pause > pause_max) pause_max = pause;
        snprintf(g_last_err, sizeof(g_last_err), "attached to %s:%d after %.0f ms, history %d tokens", P.ip[P.target], P.port[P.target], pause, P.hist_len[0]);
        fprintf(stderr, "pool: RECOVERED: %s\n", g_last_err);
        run_alert_hook("coordinator", 5);
        g_last_err[0] = '\0';
    }
    const double wall_ms = now_ms() - t_all0;
    uint32_t free_sig = 0;
    p36_rpc_send(P.fd, P36_RPC_MSG_FREE, &free_sig, sizeof(free_sig), NULL);
    printf("TOKENS steps=%d rows=%u fnv=%016llx\n", steps, n_rows, (unsigned long long)tok_hash);
    printf("RECOVERY events=%d pause_ms_total=%.0f pause_ms_max=%.0f attached_to_spare=%d budget_s=%d\n", events, pause_total, pause_max, n_spare_attach, budget_s);
    if (steps > 0) {
        qsort(step_ms, (size_t)steps, sizeof(double), cmp_double);
        printf("DECODE pool rows=%u steps=%d depth=%d wall_ms=%.1f agg_tps=%.2f step_p50=%.2fms p99=%.2fms max=%.2fms\n", n_rows, steps, depth, wall_ms,
               ((double)n_rows * (double)steps) / (wall_ms / 1000.0), step_ms[steps / 2], step_ms[(int)((double)(steps - 1) * 0.99)], step_ms[steps - 1]);
    }
    pool_close(&P);
    return 0;
}

#include "p36_stage_qwen4.inc"   /* --qwen4: Qwen4 BCQ stages */
#include "p36_stage_mg.inc"      /* --muse-glimmer: Muse-Glimmer BCQ stages */

int main(int argc, char **argv) {
    p36_cli_version(argc, argv, "p36-stage");
    setvbuf(stdout, NULL, _IOLBF, 0);   /* progress lines (POOL attached, TOKENS) must show up in a redirected log while the run is going */
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--qwen4")) return q4_main(argc, argv);
        if (!strcmp(argv[i], "--muse-glimmer")) return mg_stage_main(argc, argv);
    }
    const char *role = NULL, *host = "127.0.0.1", *model = NULL, *corpus = NULL;
    const char *auth_file = NULL, *spare_host = NULL;
    int spare_port = 0, budget_s = 120, grace_s = 10;
    bool pool = false;
    int port = 9911, cut = 6, cut_end = 48, rows = 1, steps = 32, depth = 1024, ctx = 8192, pf_chunk = 512, step_deadline_ms = 10000;
    bool check_logits = false, pipelined_prefill = false, stage_weights = false, ring = false, head_local = false;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--role") && i + 1 < argc) role = argv[++i];
        else if ((!strcmp(argv[i], "--listen") || !strcmp(argv[i], "--connect")) && i + 2 < argc) {
            host = argv[++i]; port = atoi(argv[++i]);
        }
        else if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--corpus") && i + 1 < argc) corpus = argv[++i];
        else if (!strcmp(argv[i], "--cut") && i + 1 < argc) cut = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cut-end") && i + 1 < argc) cut_end = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--rows") && i + 1 < argc) rows = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--depth") && i + 1 < argc) depth = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prefill-chunk") && i + 1 < argc) pf_chunk = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--logits")) check_logits = true;
        else if (!strcmp(argv[i], "--pipelined-prefill")) pipelined_prefill = true;
        else if (!strcmp(argv[i], "--stage-weights")) stage_weights = true;
        else if (!strcmp(argv[i], "--step-deadline-ms") && i + 1 < argc) step_deadline_ms = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--auth-secret-file") && i + 1 < argc) auth_file = argv[++i];
        else if (!strcmp(argv[i], "--ckpt-dir") && i + 1 < argc) g_ckpt_dir = argv[++i];
        else if (!strcmp(argv[i], "--ckpt-replicate-to") && i + 1 < argc) g_rep_to = argv[++i];
        else if (!strcmp(argv[i], "--ckpt-replica-listen") && i + 1 < argc) g_rep_listen = argv[++i];
        else if (!strcmp(argv[i], "--ckpt-max-gb") && i + 1 < argc) g_ckpt_cap_bytes = (uint64_t)(atof(argv[++i]) * 1073741824.0);
        else if (!strcmp(argv[i], "--pool")) pool = true;
        else if (!strcmp(argv[i], "--spare") && i + 2 < argc) { spare_host = argv[++i]; spare_port = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--recover-budget-s") && i + 1 < argc) budget_s = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--primary-grace-s") && i + 1 < argc) grace_s = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ring")) ring = true;
        else if (!strcmp(argv[i], "--head-local")) head_local = true;
    }
    if (head_local && (ring || (!strcmp(role ? role : "", "coordinator") && !pipelined_prefill))) {
        fprintf(stderr, "--head-local needs --pipelined-prefill on the coordinator and cannot be combined with --ring\n");
        return 1;
    }
    if (stage_weights && (check_logits || (!strcmp(role ? role : "", "coordinator") && !pipelined_prefill && !ring))) {
        fprintf(stderr, "--stage-weights needs --pipelined-prefill on the coordinator and cannot be combined with --logits (the reference sync runs the whole model)\n");
        return 1;
    }
    if (!role || !model) {
        fprintf(stderr,
                "Usage: p36-stage --role worker|coordinator --listen|--connect IP PORT -m MODEL [options]\n"
                "  layout:      --cut 6|42  --cut-end 42 (worker runs [cut,cut_end))  --head-local  --stage-weights  --ring\n"
                "  security:    --auth-secret-file F\n"
                "  checkpoints: --ckpt-dir DIR  --ckpt-max-gb G  --ckpt-replicate-to HOST:PORT  --ckpt-replica-listen IP:PORT\n"
                "  coordinator: --corpus FILE  --rows 1..4  --steps N  --depth N  --ctx N  --prefill-chunk N  --logits\n"
                "               --pipelined-prefill  --step-deadline-ms N\n"
                "               --pool  --spare HOST PORT  --recover-budget-s N  --primary-grace-s N\n"
                "See docs/distributed-inference.md.\n");
        return 1;
    }
    /* argument checks: the coordinator keeps 4-element stack arrays, a zero chunk loops forever, depth 0 divides by 0 */
    if (rows < 1 || rows > 4) { fprintf(stderr, "--rows must be 1..4 (got %d)\n", rows); return 1; }
    if (auth_file) {
        int n = p36_rpc_load_secret(auth_file, g_secret, sizeof(g_secret));
        if (n < 0) {
            fprintf(stderr, "--auth-secret-file %s: %s (the file must exist, be non-empty and not readable by group or others)\n", auth_file, p36_rpc_strerror(n));
            return 1;
        }
        g_secret_len = (size_t)n;
    }
    if (role && !strcmp(role, "worker") && !g_secret_len && !strcmp(host, "0.0.0.0"))
        fprintf(stderr, "p36-stage: WARNING the worker listens on all interfaces without --auth-secret-file, anyone who can reach the port can drive it\n");
    if (pool && (ring || check_logits || strcmp(role ? role : "", "coordinator"))) {
        fprintf(stderr, "--pool is for the coordinator role, single cut or --head-local, without --ring and without --logits\n");
        return 1;
    }
    if (pool) pipelined_prefill = true;
    if (budget_s < 0 || grace_s < 0 || (spare_host && (spare_port < 1 || spare_port > 65535))) { fprintf(stderr, "bad --recover-budget-s, --primary-grace-s or --spare\n"); return 1; }
    if (step_deadline_ms < 100) { fprintf(stderr, "--step-deadline-ms must be >= 100\n"); return 1; }
    g_step_opts.deadline_ms = step_deadline_ms;
    if (getenv("P36_STAGE_FAULT_AFTER")) g_fault_after = atoi(getenv("P36_STAGE_FAULT_AFTER"));
    if (!ring && cut != 6 && cut != 42) { fprintf(stderr, "--cut must be 6 or 42 (got %d)\n", cut); return 1; }
    if (cut_end != (int)STAGE_N_LOGICAL && (cut_end != 42 || cut != 6 || ring || strcmp(role, "worker"))) { fprintf(stderr, "--cut-end is 48 (default) or 42 with --cut 6, worker role, no --ring (got %d)\n", cut_end); return 1; }
    if (steps < 0 || depth < 1 || ctx < 1 || pf_chunk < 1 || port < 1 || port > 65535) {
        fprintf(stderr, "bad argument: need --steps >= 0, --depth >= 1, --ctx >= 1, --prefill-chunk >= 1, port 1..65535\n");
        return 1;
    }
    g_model_path = model;
    g_model_fp = model_fingerprint(model);
    if (g_model_fp == 0) { fprintf(stderr, "cannot fingerprint the model file %s, refusing to start (the handshake would compare 0 with 0)\n", model); return 1; }
    p36_engine_options opt = {0};
    opt.model_path = model;
    opt.backend = P36_BACKEND_VULKAN;
    opt.warm_weights = false;
    if (stage_weights) {   /* upload only this stage's layers, up front (review M4) */
        opt.warm_weights = true;
        const bool is_worker = !strcmp(role, "worker");
        if (ring) {   /* the worker runs the loop core, the coordinator the prelude and the postlude (head included) */
            if (is_worker) { opt.stage_il_start = 6u; opt.stage_il_end = 42u; }
            else { opt.stage_il_start = 0u; opt.stage_il_end = 6u; opt.stage_il2_start = 42u; opt.stage_il2_end = STAGE_N_LOGICAL; }
        } else if (is_worker) {
            opt.stage_il_start = (uint32_t)cut;
            opt.stage_il_end = (uint32_t)cut_end;
            opt.stage_drop_head = head_local && cut_end == (int)STAGE_N_LOGICAL;   /* the head runs on the coordinator */
        } else {
            opt.stage_il_start = 0u;
            opt.stage_il_end = (uint32_t)cut;
            opt.stage_keep_head = head_local;
        }
    }
    p36_engine *e = NULL;
    if (p36_engine_open(&e, &opt) != 0 || !e) {
        fprintf(stderr, "p36_engine_open failed\n");
        return 1;
    }
    if (g_rep_listen && g_ckpt_dir && !strcmp(role, "worker")) {   /* warm spare: receive the primary's checkpoints for as long as this process lives */
        char hb[96]; snprintf(hb, sizeof(hb), "%s", g_rep_listen);
        char *colon = strrchr(hb, ':');
        if (colon) { *colon = 0; g_rep_rx = p36_ckpt_rep_receiver_open(g_ckpt_dir, hb, atoi(colon + 1), g_secret_len ? g_secret : NULL, g_secret_len, g_ckpt_cap_bytes); }
        fprintf(stderr, g_rep_rx ? "p36-stage worker: receiving checkpoint replicas on %s into %s\n" : "worker: cannot listen for checkpoint replicas on %s\n", g_rep_listen, g_ckpt_dir);
    }
    if (p36_engine_inkling_dims(e, &g_n_logical, &g_n_embd, &g_loop_start, &g_loop_end, &g_loop_count) != 0) {
        fprintf(stderr, "p36-stage supports Inkling-2 models only\n");
        return 1;
    }
    int rc = 1;
    if (pool && corpus) rc = run_coordinator_pool(e, host, port, spare_host, spare_port, (uint32_t)cut, corpus, (uint32_t)rows, steps, depth, ctx, pf_chunk, head_local, budget_s, grace_s);
    else if (ring && !strcmp(role, "worker")) rc = run_worker_ring(e, host, port);
    else if (ring && !strcmp(role, "coordinator") && corpus)
        rc = run_coordinator_ring(e, host, port, corpus, (uint32_t)rows, steps, depth, ctx, check_logits, pf_chunk);
    else if (!strcmp(role, "worker")) rc = run_worker(e, host, port, (uint32_t)cut, (uint32_t)cut_end, stage_weights, head_local);
    else if (!strcmp(role, "coordinator") && corpus)
        rc = run_coordinator(e, host, port, (uint32_t)cut, corpus, (uint32_t)rows, steps, depth, ctx, check_logits, pipelined_prefill, pf_chunk, head_local);
    if (g_rep_tx) p36_ckpt_rep_sender_close(g_rep_tx);
    if (g_rep_rx) p36_ckpt_rep_receiver_close(g_rep_rx);
    p36_engine_close(e);
    if (rc != 0 && g_exit_code > 1) rc = g_exit_code;
    run_alert_hook(role, rc);
    return rc;
}
