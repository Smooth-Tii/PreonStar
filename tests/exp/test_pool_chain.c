/* The coordinator (src/exp/pool/pool_chain.inc) with real p36-qstage programs over TCP on this host, one to four workers. The model is
 * the stand-in of src/exp/pool/qstage_stand_in.h: no GPU and no weights. Every row for the head is compared with the test's own.
 *
 * usage: test_pool_chain ./p36-qstage */
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>

#include "../../src/exp/pool/pool_chain.inc"
#include "../../src/exp/pool/qstage_stand_in.h"

#define W STAND_IN_WIDTH
#define ROWS 32u
#define CTX 512u
#define WORKERS 4

static int fails;
#define CHECK(c, msg) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, msg); fails++; } } while (0)

static char model[] = "/tmp/p36-chain-test-XXXXXX";
static const char *program;
static struct { pid_t pid; int log, port; } wk[WORKERS];

static void stop(int k) { if (wk[k].pid > 0) { kill(wk[k].pid, SIGKILL); waitpid(wk[k].pid, NULL, 0); close(wk[k].log); wk[k].pid = 0; } }
static void stop_all(void) { for (int k = 0; k < WORKERS; k++) stop(k); }
static void die(const char *what) { fprintf(stderr, "test_pool_chain: %s\n", what); stop_all(); unlink(model); exit(1); }

/* port 0: any free one */
static void start(int k, uint32_t cut, uint32_t end, int port) {
    char a[16], b[16], at[40];
    int p[2];
    snprintf(a, sizeof(a), "%u", cut); snprintf(b, sizeof(b), "%u", end); snprintf(at, sizeof(at), "127.0.0.1:%d", port);
    if (pipe(p) != 0) die("pipe");
    if ((wk[k].pid = fork()) == 0) {
        dup2(p[1], 2); close(p[0]); close(p[1]);
        execl(program, program, "worker", "--model", model, "--cut", a, "--end", b, "--listen", at, "--ctx", "64", (char *)NULL);
        _exit(127);
    }
    close(p[1]);
    wk[k].log = p[0];
    char line[256]; size_t n = 0;
    while (n + 1u < sizeof(line) && read(p[0], line + n, 1) == 1 && line[n] != '\n') n++;
    line[n] = 0;
    const char *c = strstr(line, "127.0.0.1:");
    if (!c || (wk[k].port = atoi(c + 10)) <= 0) { fprintf(stderr, "the worker said: %s\n", line); die("the worker did not start"); }
}

/* ---- a chat, and what its last row must be ---- */

typedef struct { chain *c; chain_slot *q; p36_session *s; uint32_t pos; uint64_t state[WORKERS + 1]; float row[W]; int toks[CTX]; } chat;

static void compute(chat *t, int token) {
    float in[W] = { 0 };
    for (int k = 0; k <= t->c->nw; k++) {
        if (t->pos == 0u) t->state[k] = stand_in_start(k ? t->c->cut[k - 1] : 0u);
        t->state[k] = stand_in_row(t->state[k], token, t->pos, in, t->row);
        memcpy(in, t->row, sizeof(in));
    }
    t->toks[t->pos++] = token;
}
static bool right(const chat *t) { return t->q->row_end == t->pos && !memcmp(t->q->row, t->row, sizeof(t->row)); }

static void open_chat(chat *t, chain *c) {
    memset(t, 0, sizeof(*t));
    t->c = c;
    if (p36_session_create(&t->s, c->e, (int)CTX) != 0 || !(t->q = chain_add(c, t->s, CTX))) die("no session");
}
static void close_chat(chat *t) { chain_remove(t->c, t->q); p36_session_free(t->s); }
static void restart(chat *t) {              /* what p36_session_invalidate does to the engine's part */
    p36_session_free(t->s);
    if (p36_session_create(&t->s, t->c->e, (int)CTX) != 0) die("no session");
    t->q->owner = t->s;
    t->pos = 0u;
}
static int token_of(uint32_t seed, uint32_t pos) { return (int)((seed * 131u + pos * 7u) % 5000u); }

/* n tokens more, in steps of up to ROWS. more: nobody needs the last row */
static bool feed(chat *t, uint32_t n, uint32_t seed, bool more) {
    int toks[ROWS];
    for (uint32_t k; n > 0u; n -= k) {
        const uint32_t pos0 = t->pos;
        k = n < ROWS ? n : ROWS;
        for (uint32_t i = 0; i < k; i++) { toks[i] = token_of(seed, pos0 + i); compute(t, toks[i]); }
        if (!chain_forward(t->c, t->q, t->s, toks, k, pos0, more || n > k ? CHAIN_ACK : CHAIN_ROW)) return false;
    }
    return more || right(t);
}
static bool post(chat *t, int token) {
    const uint32_t pos0 = t->pos;
    compute(t, token);
    return chain_forward(t->c, t->q, t->s, &token, 1u, pos0, CHAIN_STEP);
}
static chain_slot *take(chain *c) {
    chain_slot *q = NULL;
    int r = 0;
    for (int i = 0; i < 2000 && (r = chain_next(c, 10, &q)) == 0; i++) { }
    return r == 1 ? q : NULL;
}

/* ---- tests ---- */

static chain *connect_to(p36_engine *e, int nw, const char *cuts, int wait_s) {
    char at[WORKERS * 24] = "";
    for (int k = 0; k < nw; k++) snprintf(at + strlen(at), sizeof(at) - strlen(at), "%s127.0.0.1:%d", k ? "," : "", wk[k].port);
    const chain_opts o = { at, cuts, model, ROWS, wait_s };
    return chain_open(e, &o);
}

static void test_text(chain *c) {
    static chat a, b;
    open_chat(&a, c); open_chat(&b, c);
    CHECK(feed(&a, 200u, 1u, false), "a prompt of 7 steps");
    CHECK(feed(&b, 1u, 2u, false), "a prompt of one token");
    CHECK(feed(&a, 40u, 3u, true) && feed(&a, 3u, 3u, false), "a prompt in slices");
    for (int i = 0; i < 40; i++) {          /* two users: the next token of each as soon as the last one is there */
        CHECK(post(&a, token_of(4u, (uint32_t)i)) && post(&b, token_of(5u, (uint32_t)i)), "two decode steps");
        chain_slot *const x = take(c), *const y = take(c);
        CHECK(x && y && x != y, "both come back");
        CHECK(right(&a) && right(&b), "with the right rows");
    }
    chain_slot *none = NULL;
    CHECK(chain_next(c, 0, &none) == 0 && !none, "nothing else is there");
    int tok = 1;
    CHECK(!chain_forward(c, a.q, a.s, &tok, 1u, a.pos + 5u, CHAIN_ROW), "a gap in the positions is refused");
    CHECK(feed(&a, 5u, 6u, false), "and the chat goes on");
    close_chat(&a); close_chat(&b);
}

/* A decode step while the prompt of another chat runs. The first prompt step takes 300 ms on every board. */
static void test_mixed(chain *c) {
    static chat a, b;
    open_chat(&a, c); open_chat(&b, c);
    CHECK(feed(&b, 10u, 1u, false), "chat B has a prompt");
    int toks[ROWS];
    for (uint32_t i = 0; i < ROWS; i++) { toks[i] = i ? token_of(2u, i) : STAND_IN_SLOW; compute(&a, toks[i]); }
    CHECK(chain_forward(c, a.q, a.s, toks, ROWS, 0u, CHAIN_ACK), "the slow step");
    for (int i = 0; i < 12; i++) {
        CHECK(feed(&a, ROWS, 2u, true), "the next step of the prompt");
        CHECK(post(&b, token_of(3u, (uint32_t)i)) && take(c) == b.q && right(&b), "a decode step in between");
    }
    CHECK(chain_settle(c) >= 0, "settle");
    CHECK(feed(&a, 2u, 2u, false), "the end of the prompt");
    CHECK(chain_settle(c) == 0, "nothing is under way");
    close_chat(&a); close_chat(&b);
}

/* The connection is gone when a decode step is sent and nothing else is under way. Nobody waits for that step. */
static void test_lost_at_send(chain *c) {
    static chat a;
    open_chat(&a, c);
    CHECK(feed(&a, 40u, 1u, false), "a chat");
    shutdown(c->fd[0], SHUT_RDWR);
    CHECK(!post(&a, 5), "the step cannot be sent");
    c->tried = 0.0;
    restart(&a);
    CHECK(feed(&a, 40u, 2u, false), "the next prompt connects again");
    CHECK(post(&a, 6) && take(c) == a.q && right(&a), "and a decode step runs");
    close_chat(&a);
}

/* somebody polls /health all the time */
static struct { chain *c; int stop; } health;
static void *poll_health(void *arg) {
    (void)arg;
    while (!__atomic_load_n(&health.stop, __ATOMIC_ACQUIRE)) {
        p36_pool_status o;
        chain_status(health.c, &o);
        if (o.nw != health.c->nw || o.active_slots > QS3_MAX_SLOTS || o.inflight_cont > QS3_MAX_SLOTS) { fprintf(stderr, "FAIL: a wrong status\n"); return &health; }
        nanosleep(&(struct timespec){ .tv_nsec = 200000L }, NULL);
    }
    return NULL;
}

static void test_marks(chain *c) {
    static chat t, old, end;
    open_chat(&t, c);
    CHECK(!chain_mark(c, t.q, t.s, 0u), "no mark on an empty chat");
    CHECK(feed(&t, 50u, 1u, true) && chain_mark(c, t.q, t.s, 0u), "a mark behind a slice");
    old = t;
    CHECK(feed(&t, 30u, 2u, false) && chain_mark(c, t.q, t.s, 1u), "another one");
    end = t;
    CHECK(feed(&t, 20u, 3u, false), "more text");
    CHECK(chain_back(c, t.q, t.s, 1u) == 1 && t.q->len == 80u, "back to the second mark");
    CHECK(t.q->row_end == 80u && !memcmp(t.q->row, end.row, sizeof(end.row)), "with its row: the same prompt again needs no step");
    t = end;
    CHECK(post(&t, 7) && take(c) == t.q && right(&t), "and an answer goes on from there");
    CHECK(chain_back(c, t.q, t.s, 0u) == 1 && t.q->len == 50u && t.q->row_end == 0u, "back to the first mark, which has no row");
    CHECK(chain_back(c, t.q, t.s, 1u) == 0, "the second one is gone, its rows are written over");
    t = old;
    CHECK(feed(&t, 60u, 4u, false), "another text from there");
    close_chat(&t);
}

static void test_no_memory(chain *c) {
    p36_session *s = NULL;
    if (p36_session_create(&s, c->e, 16) != 0) die("no session");
    CHECK(!chain_add(c, s, STAND_IN_CTX + 1u), "a session the workers cannot make");
    p36_session_free(s);
    static chat t[QS3_MAX_SLOTS];
    for (uint32_t i = 0; i < QS3_MAX_SLOTS; i++) open_chat(&t[i], c);
    CHECK(!chain_add(c, t[0].s, CTX), "a ninth session");
    CHECK(feed(&t[7], 40u, 1u, false), "the last one works");
    for (uint32_t i = 0; i < QS3_MAX_SLOTS; i++) close_chat(&t[i]);
}

static void *wake_later(void *c) { nanosleep(&(struct timespec){ .tv_nsec = 50000000L }, NULL); chain_wake((chain *)c); return NULL; }

/* Worker k dies: idle, with a decode step under way, and again with a prompt under way. Then it is back. */
static void test_lost(chain *c, int k, uint32_t cut, uint32_t end) {
    static chat a, b;
    chain_slot *q = NULL;
    open_chat(&a, c); open_chat(&b, c);
    CHECK(feed(&a, 40u, 1u, false) && feed(&b, 40u, 2u, false) && !chain_down(c), "two chats");
    int slow = STAND_IN_SLOW;
    pthread_t th;
    CHECK(post(&a, slow), "a slow decode step");
    if (pthread_create(&th, NULL, wake_later, c) != 0) die("no thread");
    CHECK(chain_next(c, 5000, &q) == 0, "the wait ends when there is something to send");
    pthread_join(th, NULL);
    stop(k);
    int r = 0;
    const double died = chain_now();
    for (int i = 0; i < 3 && r == 0; i++) r = chain_next(c, 10000, &q);
    CHECK(r == -1 && chain_down(c), "the step is lost");
    CHECK(chain_now() - died < 5000.0, "and the one who waits hears of it at once, whichever worker it was");
    CHECK(!post(&b, 5), "the other chat fails too");
    start(k, cut, end, wk[k].port);
    restart(&a); restart(&b);
    CHECK(feed(&a, 70u, 3u, false), "a new prompt connects again");
    CHECK(feed(&b, 70u, 4u, false) && !chain_down(c), "the other chat has its session again");
    CHECK(c->reconnects > 0u, "counted");
    stop(k);
    bool down = false;                      /* the thread that asks for the status may hold the lock: ask again */
    for (int i = 0; i < 1000 && !(down = chain_down(c)); i++) nanosleep(&(struct timespec){ .tv_nsec = 1000000L }, NULL);
    CHECK(down, "a dead worker is seen while nothing runs");
    restart(&a);
    bool ok = true;
    for (int i = 0; i < 50 && ok; i++) { if (a.pos + ROWS > CTX) restart(&a); ok = feed(&a, ROWS, 5u, true); }
    CHECK(!ok, "a prompt fails");
    start(k, cut, end, wk[k].port);
    c->tried = 0.0;                         /* do not wait 5 seconds in a test */
    restart(&a);
    CHECK(feed(&a, 70u, 6u, false), "and works again");
    close_chat(&a); close_chat(&b);
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: test_pool_chain PROGRAM\n"); return 2; }
    program = argv[1];
    signal(SIGPIPE, SIG_IGN);
    const int fd = mkstemp(model);
    if (fd < 0 || write(fd, stand_in_file, STAND_IN_FILE_BYTES) != (ssize_t)STAND_IN_FILE_BYTES) die("no temporary file");
    close(fd);
    p36_engine_options opt; memset(&opt, 0, sizeof(opt));
    opt.model_path = model;
    p36_engine *e = NULL;
    if (p36_engine_open(&e, &opt) != 0) die("no engine");
    static const struct { const char *cuts, *other, *zero, *high, *less; uint32_t at[WORKERS + 1]; } set[WORKERS] = {
        { "2", "3", "0", "8", "2,", { 2, 8 } },
        { "2,5", "3,5", "0,5", "2,8", "2", { 2, 5, 8 } },
        { "2,4,5", "2,4,6", "2,2,5", "2,5,4", "2,4", { 2, 4, 5, 8 } },
        { "2,3,5,7", "2,3,6,7", "0,3,5,7", "2,3,5,9", "2,3,5,7,7", { 2, 3, 5, 7, 8 } },
    };
    for (int nw = 1; nw <= WORKERS; nw++) {
        const uint32_t *const at = set[nw - 1].at;
        const char *const cuts = set[nw - 1].cuts;
        for (int k = 0; k < nw; k++) start(k, at[k], at[k + 1], 0);
        CHECK(!connect_to(e, nw, set[nw - 1].other, 0), "another cut than the worker has");
        CHECK(!connect_to(e, nw, set[nw - 1].zero, 0) && !connect_to(e, nw, set[nw - 1].high, 0), "cuts that are not possible");
        CHECK(!connect_to(e, nw, set[nw - 1].less, 0), "not one cut for each worker");
        for (int window = 0; window <= 3; window += 3) {
            setenv("P36_QPOOL3_WINDOW", window ? "3" : "0", 1);
            chain *c = connect_to(e, nw, cuts, 5);
            if (!c) die("no pool");
            pthread_t th;
            void *bad = NULL;
            health.c = c; health.stop = 0;
            if (pthread_create(&th, NULL, poll_health, NULL) != 0) die("no thread");
            test_text(c);
            test_mixed(c);
            test_marks(c);
            test_no_memory(c);
            if (window) for (int k = 0; k < nw; k++) test_lost(c, k, at[k], at[k + 1]);
            test_lost_at_send(c);
            __atomic_store_n(&health.stop, 1, __ATOMIC_RELEASE);
            pthread_join(th, &bad);
            CHECK(!bad, "the status is right at any time");
            chain_close(c);
        }
        stop_all();
    }
    CHECK(!connect_to(e, 1, "2", 0), "no worker is there");
    p36_engine_close(e);
    unlink(model);
    if (fails) { fprintf(stderr, "test_pool_chain: %d failures\n", fails); return 1; }
    printf("test_pool_chain: ok\n");
    return 0;
}
