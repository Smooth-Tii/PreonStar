/* The coordinator of the experimental pool. This board runs the first layers and the output head, one or more p36-qstage workers run
 * the layers in between. It knows only the calls of src/exp/p36x.h and the wire protocol, so tests/exp/test_pool_chain.c runs it with
 * a stand-in for the engine. src/exp/pool/pool_client.inc connects it to the sessions of src/p36.c.
 *
 *   tokens -> layers here -> worker 1 -> (this board) -> worker 2 -> (this board) -> ... -> head
 *
 * The caller computes, sends decode steps, and reads the replies of the last worker. The send thread sends prefill steps, so the next
 * one is computed meanwhile. Between two workers there is a relay thread, which passes the replies of one on to the next. Without it
 * all boards could block in a send at once.
 *
 * Steps that are not answered yet are in a ring. Replies carry the header of their step, so they may come in any order. op_mu: one
 * call at a time. mu: the ring and the flags, never held during a socket call or a forward. Order: op_mu, then mu.
 *
 * A closed connection, an ERR frame or a reply that is too late breaks the pool: every call fails at once. The next prompt that
 * starts at position 0 connects again. */
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "exp/p36x.h"
#include "p36_rpc.h"
#include "pool_awake.h"
#include "p36_qstage_proto_v3.h"

#define CHAIN_WORKERS 64                    /* more than any model here has layers */
#define CHAIN_RING 64u                      /* a power of two. Window + 1 prefill steps, and what finished behind the oldest of them */
#define CHAIN_WINDOW 3                      /* prefill steps under way besides the one computed here. Chosen with two workers, more boards may want more */
#define CHAIN_WINDOW_MAX 8
#define CHAIN_SHORT 16u                     /* steps of up to 16 rows are sent by the caller */
#define CHAIN_DECODE_MS 10000               /* how long a reply may take */
#define CHAIN_PREFILL_MS 60000
#define CHAIN_CONTROL_MS 30000
#define CHAIN_DONE 255u                     /* chain_ent.at */
#ifndef POLLRDHUP
#define POLLRDHUP 0x2000                    /* Linux, hidden by -std=c99 */
#endif

/* addr: "HOST:PORT,HOST:PORT", cuts: "12,30", the first layer of each worker */
typedef struct { const char *addr, *cuts, *model; uint32_t rows; int wait_s; } chain_opts;

typedef enum { CHAIN_ACK, CHAIN_ROW, CHAIN_STEP } chain_want;   /* go on at once, wait for the last row, a decode step for chain_next */

typedef struct {
    bool used, step;                        /* step: a decode step is under way or not taken yet */
    uint32_t ctx, len;                      /* tokens the workers hold */
    uint64_t arrived;                       /* order of the finished decode steps, 0 = still under way */
    double sent;
    float *row;                             /* the last row behind all layers, for the head. Then one row for each mark */
    uint32_t row_end;                       /* it belongs to the session with this many tokens, 0 = none */
    uint32_t mark_pos[QS3_SNAP_SLOTS];      /* snapshots on all boards, 0 = none */
    int turn;                               /* where the last question begins, p36_pool_turn */
    bool mark_row[QS3_SNAP_SLOTS];          /* the row was kept too, so the head can run there */
    p36_session *owner;
} chain_slot;

typedef struct { uint32_t slot, pos0, n_tok, at; bool step, need_row; int32_t toks[QS3_MAX_CHUNK]; } chain_ent;   /* at: which worker has it */

typedef struct chain chain;
typedef struct { chain *c; int k; uint8_t *buf; pthread_t thread; bool on; } chain_hop;     /* from worker k to worker k + 1 */

struct chain {
    p36_engine *e;
    int nw, fd[CHAIN_WORKERS], port[CHAIN_WORKERS], wake;
    char host[CHAIN_WORKERS][96];
    uint32_t cut[CHAIN_WORKERS + 1];        /* first layer of each worker, then the number of layers */
    uint32_t width, rows, window;
    uint64_t model;
    size_t cap;                             /* bytes of a frame buffer */
    uint8_t *out, *spare, *in;              /* computed here, being sent, from the last worker */
    chain_hop hop[CHAIN_WORKERS];

    pthread_mutex_t op_mu, mu;
    pthread_cond_t cv;
    pthread_t sender;
    bool sender_on;
    int broken, stop;                       /* atomic: the socket calls ask for them */
    size_t send_len;                        /* of the frame in spare, 0 = it is sent */
    bool warm;                              /* a decode step came back. The first one also compiles shaders on every board */
    double tried;                           /* the last attempt to connect again */
    uint64_t arrivals;
    uint32_t n_steps;                       /* decode steps not taken yet. Written with op_mu and mu, as slot.used */
    uint64_t prefill_tokens, prefill_steps, decode_steps, bytes_out, bytes_in, reconnects;   /* mu */
    chain_slot slot[QS3_MAX_SLOTS];
    uint32_t head, tail;
    chain_ent ring[CHAIN_RING];
};

static double chain_now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6; }
static bool chain_broken(chain *c) { return __atomic_load_n(&c->broken, __ATOMIC_ACQUIRE) != 0; }
static int chain_give_up(void *c) { return chain_broken(c) || __atomic_load_n(&((chain *)c)->stop, __ATOMIC_ACQUIRE) != 0; }

/* End the wait of chain_next, from any thread. */
static void chain_wake(chain *c) { const uint64_t one = 1; if (write(c->wake, &one, sizeof(one)) < 0) { /* it is awake already */ } }

static void chain_break(chain *c, int worker, const char *what, int32_t code) {
    pthread_mutex_lock(&c->mu);
    if (!c->broken && !c->stop) fprintf(stderr, "p36 pool: worker %s:%d: %s (%d). Running requests fail, the next prompt connects again\n",
                                        c->host[worker], c->port[worker], what, code);
    __atomic_store_n(&c->broken, 1, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&c->cv);
    pthread_mutex_unlock(&c->mu);
    chain_wake(c);                          /* it waits for the last worker, and another one may be the dead one */
}

/* ---- frames ---- */

static bool chain_send(chain *c, int k, uint32_t type, const void *buf, size_t len, int ms) {
    const p36_rpc_opts o = { .deadline_ms = ms, .cancel = chain_give_up, .cancel_ud = c };
    const int r = p36_rpc_send(c->fd[k], type, buf, len, &o);
    if (r != 0) chain_break(c, k, p36_rpc_strerror(r), r);
    return r == 0;
}

/* ms: until the first byte, and again for the rest. An ERR frame or another type than wanted breaks the pool. */
static bool chain_recv(chain *c, int k, uint32_t want, void *buf, size_t cap, size_t *len, int ms) {
    const p36_rpc_opts o = { .deadline_ms = ms, .cancel = chain_give_up, .cancel_ud = c };
    const double end = chain_now() + ms;
    for (;;) {
        if (chain_give_up(c)) return false;
        const double left = end - chain_now();
        struct pollfd p = { c->fd[k], POLLIN, 0 };
        const int r = left > 0.0 ? pool_poll(&p, 1, left > 50.0 ? 50 : (int)left + 1) : 0;
        if (r > 0) break;
        if (left <= 0.0) { chain_break(c, k, "no reply", ms); return false; }
    }
    uint32_t type = 0;
    const int r = p36_rpc_recv(c->fd[k], &type, buf, cap, len, &o);
    if (r != 0) { chain_break(c, k, p36_rpc_strerror(r), r); return false; }
    if (type == want) return true;
    int32_t code = 0;
    if (type == QS3_ERR && *len >= sizeof(code)) memcpy(&code, buf, sizeof(code));
    chain_break(c, k, type == QS3_ERR ? "it refused a frame" : "unexpected frame", type == QS3_ERR ? code : (int32_t)type);
    return false;
}

/* the ring entry of a reply. mu held */
static chain_ent *chain_find(chain *c, uint32_t at, const qs3_step *h) {
    for (uint32_t i = c->head; i != c->tail; i++) {
        chain_ent *x = &c->ring[i % CHAIN_RING];
        if (x->at == at && x->slot == h->slot && x->pos0 == h->pos0 && x->n_tok == h->n_tok) return x;
    }
    return NULL;
}
/* open steps at a worker, or at all of them. ms: how long the slowest of them may take. mu held */
static uint32_t chain_open_at(chain *c, int worker, int *ms) {
    uint32_t n = 0;
    *ms = c->warm ? CHAIN_DECODE_MS : CHAIN_PREFILL_MS;
    for (uint32_t i = c->head; i != c->tail; i++) {
        const chain_ent *x = &c->ring[i % CHAIN_RING];
        if (x->at == CHAIN_DONE || (worker >= 0 && x->at != (uint32_t)worker)) continue;
        if (!x->step) *ms = CHAIN_PREFILL_MS;
        n++;
    }
    return n;
}

/* The rows of a step are needed behind worker k: by the next worker, or by the head. */
static uint32_t chain_rows_flag(const chain *c, int k, bool need_row) { return k + 1 < c->nw || need_row ? QS3_F_NEED_HIDDEN : 0u; }

/* The rows of worker k go to worker k + 1. They arrive in the buffer behind a gap for the tokens, so nothing is copied. */
static void *chain_relay(void *arg) {
    chain *const c = ((chain_hop *)arg)->c;
    const int k = ((chain_hop *)arg)->k;
    uint8_t *const reply = ((chain_hop *)arg)->buf + (size_t)c->rows * sizeof(int32_t);
    for (;;) {
        int ms = 0;
        pthread_mutex_lock(&c->mu);
        while (!c->stop && (c->broken || chain_open_at(c, k, &ms) == 0u)) pthread_cond_wait(&c->cv, &c->mu);
        const bool stop = c->stop != 0;
        pthread_mutex_unlock(&c->mu);
        if (stop) return NULL;

        size_t len = 0;
        qs3_step h;
        if (!chain_recv(c, k, QS3_RESULT_T, reply, c->cap - (size_t)c->rows * sizeof(int32_t), &len, ms)) continue;
        memset(&h, 0, sizeof(h));
        if (len >= sizeof(h)) memcpy(&h, reply, sizeof(h));
        const size_t tb = (size_t)h.n_tok * sizeof(int32_t), rows = (size_t)h.n_tok * c->width * sizeof(float);
        if (len < sizeof(h) || h.n_tok > c->rows || len != sizeof(h) + rows) { chain_break(c, k, "reply of a wrong size", (int32_t)len); continue; }
        uint8_t *const frame = reply - tb;
        pthread_mutex_lock(&c->mu);
        chain_ent *x = chain_find(c, (uint32_t)k, &h);
        if (x) {
            h.flags = (h.flags & ~QS3_F_NEED_HIDDEN) | chain_rows_flag(c, k + 1, x->need_row);
            memcpy(frame, &h, sizeof(h));
            memcpy(frame + sizeof(h), x->toks, tb);
            x->at = (uint32_t)k + 1u;       /* before the send: the answer may be faster than this thread */
            if (k + 2 < c->nw) pthread_cond_broadcast(&c->cv);   /* the next relay thread waits for it */
        }
        pthread_mutex_unlock(&c->mu);
        if (!x) chain_break(c, k, "reply without a step", (int32_t)h.pos0);
        else (void)chain_send(c, k + 1, QS3_STEP, frame, sizeof(h) + tb + rows, CHAIN_PREFILL_MS);
    }
}

static void *chain_sender(void *arg) {
    chain *c = (chain *)arg;
    pthread_mutex_lock(&c->mu);
    while (!c->stop) {
        const size_t len = c->send_len;
        if (len == 0u) { pthread_cond_wait(&c->cv, &c->mu); continue; }
        pthread_mutex_unlock(&c->mu);
        (void)chain_send(c, 0, QS3_STEP, c->spare, len, CHAIN_PREFILL_MS);
        pthread_mutex_lock(&c->mu);
        c->send_len = 0u;
        pthread_cond_broadcast(&c->cv);
    }
    pthread_mutex_unlock(&c->mu);
    return NULL;
}

/* ---- the caller's side, op_mu held ---- */

/* The frame in out goes to worker 1, behind every frame before it. */
static bool chain_push(chain *c, size_t len, bool by_thread) {
    pthread_mutex_lock(&c->mu);
    while (c->send_len != 0u) pthread_cond_wait(&c->cv, &c->mu);   /* a broken pool ends the send */
    if (by_thread) {
        uint8_t *const b = c->out; c->out = c->spare; c->spare = b;
        c->send_len = len;
        pthread_cond_broadcast(&c->cv);
    }
    pthread_mutex_unlock(&c->mu);
    return by_thread ? !chain_broken(c) : chain_send(c, 0, QS3_STEP, c->out, len, CHAIN_PREFILL_MS);
}

/* Take one reply of the last worker. wait: until there is one. 1 = taken, 0 = nothing there, -1 = broken. */
static int chain_pump(chain *c, bool wait) {
    const int last = c->nw - 1;
    int ms = 0;
    if (chain_broken(c)) return -1;
    pthread_mutex_lock(&c->mu);
    const uint32_t open = chain_open_at(c, -1, &ms);
    pthread_mutex_unlock(&c->mu);
    if (open == 0u) return 0;
    struct pollfd p = { c->fd[last], POLLIN, 0 };
    if (!wait && poll(&p, 1, 0) != 1) return 0;
    size_t len = 0;
    qs3_step h;
    if (!chain_recv(c, last, QS3_RESULT_T, c->in, c->cap, &len, ms)) return -1;
    memset(&h, 0, sizeof(h));
    if (len >= sizeof(h)) memcpy(&h, c->in, sizeof(h));
    const size_t row = (size_t)c->width * sizeof(float);
    pthread_mutex_lock(&c->mu);
    chain_ent *x = len >= sizeof(h) ? chain_find(c, (uint32_t)last, &h) : NULL;
    const bool ok = x && len == sizeof(h) + (x->need_row ? (size_t)x->n_tok * row : sizeof(int32_t));
    if (ok) {
        chain_slot *q = &c->slot[x->slot];
        if (x->need_row) { memcpy(q->row, c->in + len - row, row); q->row_end = x->pos0 + x->n_tok; }
        if (x->step) { q->arrived = ++c->arrivals; c->warm = true; }
        x->at = CHAIN_DONE;
        c->bytes_in += len;
        while (c->head != c->tail && c->ring[c->head % CHAIN_RING].at == CHAIN_DONE) c->head++;
    }
    pthread_mutex_unlock(&c->mu);
    if (!ok) { chain_break(c, last, "reply without a step, or of a wrong size", (int32_t)len); return -1; }
    return 1;
}

static void chain_set_steps(chain *c, uint32_t n) { pthread_mutex_lock(&c->mu); c->n_steps = n; pthread_mutex_unlock(&c->mu); }
static void chain_set_used(chain *c, chain_slot *q, bool used) { pthread_mutex_lock(&c->mu); q->used = used; pthread_mutex_unlock(&c->mu); }

/* Prefill steps that are under way. */
static uint32_t chain_prefill_open(chain *c) {
    uint32_t n = 0;
    pthread_mutex_lock(&c->mu);
    for (uint32_t i = c->head; i != c->tail; i++) { const chain_ent *x = &c->ring[i % CHAIN_RING]; if (x->at != CHAIN_DONE && !x->step) n++; }
    pthread_mutex_unlock(&c->mu);
    return n;
}

/* Take replies until nothing is under way. Then the caller may use every connection in both directions. */
static bool chain_rest(chain *c) {
    while (c->head != c->tail) if (chain_pump(c, true) < 0) return false;
    pthread_mutex_lock(&c->mu);
    while (c->send_len != 0u) pthread_cond_wait(&c->cv, &c->mu);
    pthread_mutex_unlock(&c->mu);
    return !chain_broken(c);
}

/* One control frame to every worker, the pool is at rest. 0 = all agreed, 1 = one refused (res), -1 = broken. */
static int chain_control(chain *c, uint32_t type, const void *req, size_t req_len, int32_t res[CHAIN_WORKERS]) {
    int rc = 0;
    for (int k = 0; k < c->nw; k++) if (!chain_send(c, k, type, req, req_len, CHAIN_CONTROL_MS)) return -1;
    for (int k = 0; k < c->nw; k++) {
        size_t len = 0;
        if (!chain_recv(c, k, QS3_RESULT, &res[k], sizeof(res[k]), &len, CHAIN_CONTROL_MS)) return -1;
        if (len != sizeof(res[k])) { chain_break(c, k, "answer of a wrong size", (int32_t)len); return -1; }
        if (res[k] != 0) rc = 1;
    }
    return rc;
}

static void chain_forget(chain_slot *q) {   /* the chat starts over */
    q->len = q->row_end = 0u;
    memset(q->mark_pos, 0, sizeof(q->mark_pos));
}

static bool chain_create(chain *c, uint32_t i) {
    const qs3_create req = { i, c->slot[i].ctx };
    int32_t res[CHAIN_WORKERS] = { 0 };
    const int rc = chain_control(c, QS3_CREATE, &req, sizeof(req), res);
    if (rc <= 0) return rc == 0;
    for (int k = 0; k < c->nw; k++)
        if (res[k]) fprintf(stderr, "p36 pool: worker %s:%d has no memory for another session of %u tokens (%d)\n", c->host[k], c->port[k], req.ctx, res[k]);
    (void)chain_control(c, QS3_FREE, &i, sizeof(i), res);   /* where it worked */
    return false;
}

/* ---- connection ---- */

/* wait_s: how long to try while the worker is not there. A worker that does not fit is refused at once. */
static bool chain_dial(chain *c, int k, int wait_s) {
    const double end = chain_now() + 1e3 * wait_s;
    int fd;
    for (bool said = false; (fd = p36_rpc_connect(c->host[k], c->port[k], 5000)) < 0; said = true) {
        if (chain_now() >= end) { fprintf(stderr, "p36 pool: cannot reach worker %s:%d: %s\n", c->host[k], c->port[k], p36_rpc_strerror(fd)); return false; }
        if (!said) fprintf(stderr, "p36 pool: waiting for worker %s:%d, up to %d s\n", c->host[k], c->port[k], wait_s);
        struct timespec nap = { 1, 0 };
        nanosleep(&nap, NULL);
    }
    int room = 4 << 20;                     /* the replies of 8 decode steps */
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &room, sizeof(room));
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &room, sizeof(room));
    const p36_rpc_opts limit = { .deadline_ms = 10000 };
    const qs3_hello mine = qs3_make_hello(c->model, c->cut[c->nw], c->width, 0u, c->cut[k], 0u);
    qs3_hello his;
    memset(&his, 0, sizeof(his));
    uint32_t type = 0; size_t len = 0;
    struct pollfd p = { fd, POLLIN, 0 };
    const bool answer = p36_rpc_send(fd, QS3_HELLO, &mine, sizeof(mine), &limit) == 0 && poll(&p, 1, 10000) == 1 &&
                        p36_rpc_recv(fd, &type, &his, sizeof(his), &len, &limit) == 0 && type == QS3_HELLO && len == sizeof(his);
    if (answer && qs3_hello_check(&mine, &his) == 0 && his.il_end == c->cut[k + 1]) { c->fd[k] = fd; return true; }
    if (answer) fprintf(stderr, "p36 pool: worker %s:%d runs layers [%u,%u), needed are [%u,%u) of the same model file\n",
                        c->host[k], c->port[k], his.il_start, his.il_end, c->cut[k], c->cut[k + 1]);
    else fprintf(stderr, "p36 pool: worker %s:%d refused us, its messages say why. It must run --cut %u --end %u with the same model file\n",
                 c->host[k], c->port[k], c->cut[k], c->cut[k + 1]);
    close(fd);
    return false;
}

static void chain_disconnect(chain *c) {
    pthread_mutex_lock(&c->mu);
    __atomic_store_n(&c->stop, 1, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&c->cv);
    pthread_mutex_unlock(&c->mu);
    for (int k = 0; k < c->nw; k++) { if (c->hop[k].on) pthread_join(c->hop[k].thread, NULL); c->hop[k].on = false; }
    if (c->sender_on) pthread_join(c->sender, NULL);
    c->sender_on = false;
    for (int k = 0; k < c->nw; k++) { if (c->fd[k] >= 0) close(c->fd[k]); c->fd[k] = -1; }
}

/* Connect to all workers. Nothing is under way and no thread runs. */
static bool chain_connect(chain *c, int wait_s) {
    pthread_mutex_lock(&c->mu);
    c->head = c->tail = 0u; c->send_len = 0u; c->n_steps = 0u;
    pthread_mutex_unlock(&c->mu);
    for (int k = 0; k < c->nw; k++) if (!chain_dial(c, k, wait_s)) { chain_disconnect(c); return false; }
    __atomic_store_n(&c->stop, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&c->broken, 0, __ATOMIC_RELEASE);
    c->sender_on = pthread_create(&c->sender, NULL, chain_sender, c) == 0;
    bool ok = c->sender_on;
    for (int k = 0; ok && k + 1 < c->nw; k++) ok = c->hop[k].on = pthread_create(&c->hop[k].thread, NULL, chain_relay, &c->hop[k]) == 0;
    if (ok) return true;
    fprintf(stderr, "p36 pool: cannot start a thread\n");
    chain_disconnect(c);
    __atomic_store_n(&c->broken, 1, __ATOMIC_RELEASE);
    return false;
}

/* A broken pool, and a chat that starts at position 0: one attempt, at most every 5 seconds. */
static bool chain_again(chain *c) {
    const double t = chain_now();
    if (c->n_steps != 0u || (c->tried > 0.0 && t - c->tried < 5000.0)) return false;
    c->tried = t;
    fprintf(stderr, "p36 pool: connecting again\n");
    chain_disconnect(c);
    if (!chain_connect(c, 0)) return false;
    for (uint32_t i = 0; i < QS3_MAX_SLOTS; i++) {
        if (!c->slot[i].used) continue;
        chain_forget(&c->slot[i]);
        if (!chain_create(c, i)) { chain_break(c, 0, "a session is lost", (int32_t)i); return false; }
    }
    c->tried = 0.0;
    pthread_mutex_lock(&c->mu);
    c->reconnects++;
    pthread_mutex_unlock(&c->mu);
    fprintf(stderr, "p36 pool: connected\n");
    return true;
}

static void chain_close(chain *c) {
    if (!c) return;
    chain_disconnect(c);
    for (uint32_t i = 0; i < QS3_MAX_SLOTS; i++) free(c->slot[i].row);
    if (c->wake >= 0) close(c->wake);
    for (int k = 0; k < c->nw; k++) free(c->hop[k].buf);
    free(c->out); free(c->spare); free(c->in);
    pthread_mutex_destroy(&c->op_mu); pthread_mutex_destroy(&c->mu); pthread_cond_destroy(&c->cv);
    free(c);
}

/* The workers of the options: as many addresses as cuts. */
static bool chain_parse(chain *c, const chain_opts *o) {
    for (const char *a = o->addr, *u = o->cuts; ; a++, u++) {
        const int k = c->nw, n = (int)strcspn(a, ",");
        if (k == CHAIN_WORKERS) { fprintf(stderr, "p36 pool: at most %d workers\n", CHAIN_WORKERS); return false; }
        c->nw++;
        c->fd[k] = -1; c->hop[k].c = c; c->hop[k].k = k;
        char *colon = NULL, *end = NULL;
        if (n < (int)sizeof(c->host[k])) { memcpy(c->host[k], a, (size_t)n); colon = strrchr(c->host[k], ':'); }
        if (colon) { c->port[k] = atoi(colon + 1); *colon = 0; }
        if (!colon || !c->host[k][0] || c->port[k] <= 0) { fprintf(stderr, "p36 pool: '%.*s' is not HOST:PORT\n", n, a); return false; }
        c->cut[k] = *u >= '0' && *u <= '9' ? (uint32_t)strtoul(u, &end, 10) : 0u;
        a += n;
        if (!end || *end != *a) { fprintf(stderr, "p36 pool: %s for %s: each worker needs one cut, its first layer\n", o->cuts, o->addr); return false; }
        if (!*a) return true;
        u = end;
    }
}

static chain *chain_open(p36_engine *e, const chain_opts *o) {
    chain *c = (chain *)calloc(1, sizeof(*c));
    if (!c) return NULL;
    c->e = e; c->wake = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    pthread_mutex_init(&c->op_mu, NULL); pthread_mutex_init(&c->mu, NULL); pthread_cond_init(&c->cv, NULL);
    c->width = (uint32_t)p36_engine_stage_width(e);
    c->rows = o->rows;
    const char *w = getenv("P36_QPOOL3_WINDOW");
    const int window = w && w[0] ? atoi(w) : CHAIN_WINDOW;
    c->window = (uint32_t)(window < 0 ? 0 : window > CHAIN_WINDOW_MAX ? CHAIN_WINDOW_MAX : window);
    bool ok = c->wake >= 0 && c->width > 0u && c->width <= QS3_EMBD_MAX && c->rows > 0u && c->rows <= QS3_MAX_CHUNK;
    if (!ok) fprintf(stderr, "p36 pool: this model does not run over the pool\n");
    ok = ok && chain_parse(c, o);
    c->cut[c->nw] = (uint32_t)p36_engine_n_layer(e);
    for (int k = 0; ok && k < c->nw; k++) if (c->cut[k] == 0u || c->cut[k] >= c->cut[k + 1]) {
        fprintf(stderr, "p36 pool: the cuts must rise from 1 to below %u\n", c->cut[c->nw]);
        ok = false;
    }
    if (ok) {
        c->model = p36_rpc_model_fingerprint(o->model);
        c->cap = sizeof(qs3_step) + (size_t)c->rows * sizeof(float) * (c->width + 1u);
        c->out = (uint8_t *)malloc(c->cap); c->spare = (uint8_t *)malloc(c->cap);
        c->in = (uint8_t *)malloc(c->cap);
        ok = c->out && c->spare && c->in;
        for (int k = 0; k + 1 < c->nw; k++) ok = (c->hop[k].buf = (uint8_t *)malloc(c->cap)) && ok;
        ok = ok && chain_connect(c, o->wait_s);
    }
    if (!ok) { chain_close(c); return NULL; }
    fprintf(stderr, "p36 pool: layers [0,%u) and the head here", c->cut[0]);
    for (int k = 0; k < c->nw; k++) fprintf(stderr, ", [%u,%u) on %s:%d", c->cut[k], c->cut[k + 1], c->host[k], c->port[k]);
    fprintf(stderr, ", prefill window %u\n", c->window);
    return c;
}

/* ---- calls ---- */

/* A slot on every worker for one session. NULL = no room. */
static chain_slot *chain_add(chain *c, p36_session *owner, uint32_t ctx) {
    chain_slot *q = NULL;
    pthread_mutex_lock(&c->op_mu);
    uint32_t i = 0;
    while (i < QS3_MAX_SLOTS && c->slot[i].used) i++;
    if (i == QS3_MAX_SLOTS) fprintf(stderr, "p36 pool: at most %u sessions\n", QS3_MAX_SLOTS);
    else if ((!chain_broken(c) || chain_again(c)) && chain_rest(c)) {
        q = &c->slot[i];
        chain_forget(q);
        q->step = false; q->ctx = ctx; q->owner = owner;
        if (!q->row) q->row = (float *)malloc((size_t)(1u + QS3_SNAP_SLOTS) * c->width * sizeof(float));
        if (q->row && chain_create(c, i)) chain_set_used(c, q, true); else q = NULL;
    }
    pthread_mutex_unlock(&c->op_mu);
    return q;
}

static void chain_remove(chain *c, chain_slot *q) {
    pthread_mutex_lock(&c->op_mu);
    const uint32_t i = (uint32_t)(q - c->slot);
    int32_t res[CHAIN_WORKERS];
    if (!chain_broken(c) && chain_rest(c)) (void)chain_control(c, QS3_FREE, &i, sizeof(i), res);
    if (q->step) { q->step = false; chain_set_steps(c, c->n_steps - 1u); }
    chain_set_used(c, q, false);
    q->owner = NULL;
    pthread_mutex_unlock(&c->op_mu);
}

/* n rows from pos0 on: the layers of this board, then the send. CHAIN_ROW: q->row is the last row when it returns. */
static bool chain_forward(chain *c, chain_slot *q, p36_session *s, const int *tokens, uint32_t n, uint32_t pos0, chain_want want) {
    bool ok = false;
    pthread_mutex_lock(&c->op_mu);
    if (chain_broken(c) && (pos0 != 0u || !chain_again(c))) goto out;
    if (!q->used || q->step || n == 0u || n > c->rows || (pos0 != 0u && pos0 != q->len)) {
        fprintf(stderr, "p36 pool: %u rows at position %u do not follow the %u tokens of the workers\n", n, pos0, q->len);
        goto out;
    }
    if (pos0 == 0u) chain_forget(q);
    if (want != CHAIN_STEP) while (chain_prefill_open(c) > c->window) if (chain_pump(c, true) < 0) goto out;
    while (c->tail - c->head >= CHAIN_RING) if (chain_pump(c, true) < 0) goto out;

    const uint32_t i = (uint32_t)(q - c->slot);
    const qs3_step h = { i, pos0, n, chain_rows_flag(c, 0, want != CHAIN_ACK) | (want == CHAIN_STEP ? QS3_F_PRIO : 0u) };
    const size_t tb = (size_t)n * sizeof(int32_t);
    if (p36_qwen_stage_forward(s, tokens, n, pos0, 0u, c->cut[0], NULL, (float *)(void *)(c->out + sizeof(h) + tb), false) != 0) goto out;
    memcpy(c->out, &h, sizeof(h));
    memcpy(c->out + sizeof(h), tokens, tb);
    pthread_mutex_lock(&c->mu);
    const uint32_t at = c->tail;
    chain_ent *x = &c->ring[at % CHAIN_RING];
    x->slot = i; x->pos0 = pos0; x->n_tok = n; x->at = 0u; x->step = want == CHAIN_STEP; x->need_row = want != CHAIN_ACK;
    memcpy(x->toks, tokens, tb);
    c->tail++;
    if (want == CHAIN_STEP) c->decode_steps++; else { c->prefill_steps++; c->prefill_tokens += n; }
    c->bytes_out += sizeof(h) + tb + (size_t)n * c->width * sizeof(float);
    pthread_cond_broadcast(&c->cv);
    pthread_mutex_unlock(&c->mu);
    q->len = pos0 + n;
    q->row_end = 0u;
    if (!chain_push(c, sizeof(h) + tb + (size_t)n * c->width * sizeof(float), n > CHAIN_SHORT)) goto out;
    /* only now: the caller does not wait for a step that was not sent, and a step under way holds up chain_again */
    if (want == CHAIN_STEP) { q->step = true; q->arrived = 0u; q->sent = chain_now(); chain_set_steps(c, c->n_steps + 1u); }
    while (want == CHAIN_ROW && q->row_end != q->len) if (chain_pump(c, true) < 0) goto out;
    ok = true;
out:
    pthread_mutex_unlock(&c->op_mu);
    return ok;
}

/* The next finished decode step. 1 = *out has its row, 0 = none within ms, or chain_wake, -1 = broken, all steps are lost. */
static int chain_next(chain *c, int ms, chain_slot **out) {
    *out = NULL;
    for (bool waited = false; ; waited = true) {
        pthread_mutex_lock(&c->op_mu);
        while (chain_pump(c, false) > 0) { }
        double oldest = 0.0;
        for (uint32_t i = 0; i < QS3_MAX_SLOTS; i++) {
            chain_slot *q = &c->slot[i];
            if (!q->used || !q->step) continue;
            if (q->arrived && (!*out || q->arrived < (*out)->arrived)) *out = q;
            if (!q->arrived && (oldest == 0.0 || q->sent < oldest)) oldest = q->sent;
        }
        if (!*out && oldest > 0.0 && chain_now() - oldest > (c->warm ? CHAIN_DECODE_MS : CHAIN_PREFILL_MS)) chain_break(c, c->nw - 1, "no reply to a decode step", 0);
        const bool lost = !*out && chain_broken(c);
        if (*out) { (*out)->step = false; chain_set_steps(c, c->n_steps - 1u); }
        else if (lost) { for (uint32_t i = 0; i < QS3_MAX_SLOTS; i++) c->slot[i].step = false; chain_set_steps(c, 0u); }
        const uint32_t open = c->n_steps;
        struct pollfd p[2] = { { c->fd[c->nw - 1], POLLIN, 0 }, { c->wake, POLLIN, 0 } };
        pthread_mutex_unlock(&c->op_mu);
        if (*out || lost) return lost ? -1 : 1;
        if (waited || open == 0u || ms <= 0) return 0;
        if (pool_poll(p, 2, ms) > 0 && p[1].revents) {
            uint64_t n;
            if (read(c->wake, &n, sizeof(n)) < 0) { /* taken already */ }
            if (!p[0].revents && !chain_broken(c)) return 0;    /* the caller has something new to send */
        }
    }
}

/* Take the replies that are there. Prefill steps still under way, or -1 = broken. */
static int chain_settle(chain *c) {
    pthread_mutex_lock(&c->op_mu);
    while (chain_pump(c, false) > 0) { }
    const int n = chain_broken(c) ? -1 : (int)chain_prefill_open(c);
    pthread_mutex_unlock(&c->op_mu);
    return n;
}

/* Is a worker gone? It may have died while nothing was under way. This only looks, the next prompt connects again. */
static bool chain_down(chain *c) {
    if (chain_broken(c)) return true;
    if (pthread_mutex_trylock(&c->op_mu) != 0) return false;   /* a call runs, it will see it */
    bool gone = false;
    for (int k = 0; k < c->nw; k++) { struct pollfd p = { c->fd[k], POLLRDHUP, 0 }; gone = gone || c->fd[k] < 0 || poll(&p, 1, 0) > 0; }
    pthread_mutex_unlock(&c->op_mu);
    return gone;
}

/* For /health, /qpool and /props, from any thread. The struct of main has room for two workers, p36_pool_worker has all. */
static void chain_status(chain *c, p36_pool_status *o) {
    memset(o, 0, sizeof(*o));
    o->nw = c->nw; o->n_layers = c->cut[c->nw];
    for (int k = 0; k < c->nw && k < 2; k++) { o->cuts[k] = c->cut[k]; snprintf(o->addr[k], sizeof(o->addr[k]), "%s:%d", c->host[k], c->port[k]); }
    o->broken = chain_down(c);
    o->batch_max = 1u;
    pthread_mutex_lock(&c->mu);
    o->inflight_ring = c->tail - c->head; o->inflight_cont = c->n_steps;
    for (uint32_t i = 0; i < QS3_MAX_SLOTS; i++) o->active_slots += c->slot[i].used;
    o->reconnects = c->reconnects; o->n_single = o->decode_steps = c->decode_steps;
    o->prefill_chunks = c->prefill_steps; o->prefill_tokens = c->prefill_tokens;
    o->bytes_tx = c->bytes_out; o->bytes_rx = c->bytes_in;
    pthread_mutex_unlock(&c->mu);
}

/* Keep the state of all boards at the end of the session. */
static bool chain_mark(chain *c, chain_slot *q, p36_session *s, uint32_t id) {
    bool ok = false;
    pthread_mutex_lock(&c->op_mu);
    if (!q->used || q->step || q->len == 0u || !chain_rest(c)) goto out;
    q->mark_pos[id] = 0u;
    const qs3_snap_req r = { (uint32_t)(q - c->slot), id, q->len };
    int32_t res[CHAIN_WORKERS];
    if (p36_session_snapshot_stage(s, 0u, c->cut[0], id, (int)q->len) != 0 || chain_control(c, QS3_SNAPSHOT, &r, sizeof(r), res) != 0) goto out;
    q->mark_pos[id] = q->len;
    q->mark_row[id] = q->row_end == q->len;
    if (q->mark_row[id]) memcpy(q->row + (size_t)(1u + id) * c->width, q->row, (size_t)c->width * sizeof(float));
    ok = true;
out:
    pthread_mutex_unlock(&c->op_mu);
    return ok;
}

/* Back to a mark, on all boards. 1 = done, 0 = nothing changed, -1 = the boards may differ, the chat must start over. */
static int chain_back(chain *c, chain_slot *q, p36_session *s, uint32_t id) {
    int rc = 0;
    pthread_mutex_lock(&c->op_mu);
    const uint32_t pos = q->mark_pos[id];
    if (!q->used || q->step || pos == 0u || pos > q->len || !chain_rest(c)) goto out;
    q->mark_pos[id] = 0u;
    if (p36_session_rollback_stage(s, 0u, c->cut[0], id, (int)pos) != 0) goto out;
    const qs3_snap_req r = { (uint32_t)(q - c->slot), id, pos };
    int32_t res[CHAIN_WORKERS];
    rc = -1;
    if (chain_control(c, QS3_ROLLBACK, &r, sizeof(r), res) != 0) goto out;
    rc = 1;
    q->mark_pos[id] = pos;
    q->len = pos;
    q->row_end = q->mark_row[id] ? pos : 0u;
    if (q->mark_row[id]) memcpy(q->row, q->row + (size_t)(1u + id) * c->width, (size_t)c->width * sizeof(float));
    for (uint32_t k = 0; k < QS3_SNAP_SLOTS; k++) if (q->mark_pos[k] > pos) q->mark_pos[k] = 0u;   /* their rows are written over now */
out:
    pthread_mutex_unlock(&c->op_mu);
    return rc;
}
