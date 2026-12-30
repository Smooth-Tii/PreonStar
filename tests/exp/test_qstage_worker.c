/* The real p36-qstage program over TCP on this host, as one and as two workers. The model is the stand-in of
 * src/exp/pool/qstage_stand_in.h: no GPU and no weights. This test is the coordinator. It computes the same rows itself and
 * compares every value that comes back.
 *
 * usage: test_qstage_worker ./p36-qstage */
#include <arpa/inet.h>
#include <errno.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "../../src/exp/pool/p36_qstage_proto_v3.h"
#include "../../src/exp/pool/qstage_stand_in.h"

#define W STAND_IN_WIDTH
#define ROWS_MAX 32u
#define NEED QS3_F_NEED_HIDDEN

static int fails;
#define CHECK(c, msg) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, msg); fails++; } } while (0)

static char model[] = "/tmp/p36-qstage-test-XXXXXX";
static uint64_t model_fp;
static const char *program;

/* ---- processes ---- */

typedef struct { pid_t pid; int log, port; uint32_t cut, end; } worker;
static worker workers[2];

static void stop_all(void) {
    for (size_t i = 0; i < 2; i++) if (workers[i].pid > 0) { kill(workers[i].pid, SIGKILL); waitpid(workers[i].pid, NULL, 0); }
    unlink(model);
}
static void die(const char *what) { fprintf(stderr, "test_qstage_worker: %s\n", what); stop_all(); exit(1); }

/* start the program with its messages in a pipe */
static pid_t launch(const char *file, const char *cut, const char *end, int *log) {
    int p[2];
    if (pipe(p) != 0) die("pipe");
    const pid_t pid = fork();
    if (pid < 0) die("fork");
    if (pid == 0) {
        dup2(p[1], 2); close(p[0]); close(p[1]);
        execl(program, program, "worker", "--model", file, "--cut", cut, "--end", end, "--listen", "127.0.0.1:0", "--ctx", "512", (char *)NULL);
        _exit(127);
    }
    close(p[1]);
    *log = p[0];
    return pid;
}

static void start(worker *w, const char *cut, const char *end) {
    w->pid = launch(model, cut, end, &w->log);
    w->cut = (uint32_t)atoi(cut); w->end = (uint32_t)atoi(end);
    char line[256]; size_t n = 0;
    while (n + 1u < sizeof(line) && read(w->log, line + n, 1) == 1 && line[n] != '\n') n++;
    line[n] = 0;
    const char *at = strstr(line, "127.0.0.1:");
    if (!at || (w->port = atoi(at + 10)) <= 0) { fprintf(stderr, "the worker said: %s\n", line); die("the worker did not start"); }
}

static int exit_code(const char *file, const char *cut, const char *end) {
    int log, st = 0;
    const pid_t pid = launch(file, cut, end, &log);
    waitpid(pid, &st, 0);
    close(log);
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

/* ---- the coordinator ---- */

static const p36_rpc_opts limit = { .deadline_ms = 20000 };

static bool hello(int fd, qs3_hello mine, qs3_hello *theirs) {
    uint32_t type = 0; size_t len = 0;
    return p36_rpc_send(fd, QS3_HELLO, &mine, sizeof(mine), &limit) == 0 &&
           p36_rpc_recv(fd, &type, theirs, sizeof(*theirs), &len, &limit) == 0 && type == QS3_HELLO && len == sizeof(*theirs);
}
static qs3_hello our_hello(const worker *w) { return qs3_make_hello(model_fp, STAND_IN_LAYERS, W, 0u, w->cut, 512u); }

static int dial(const worker *w) {
    const int fd = p36_rpc_connect("127.0.0.1", w->port, 5000);
    if (fd < 0) die("cannot connect");
    return fd;
}
static int join(const worker *w) {
    const int fd = dial(w);
    const qs3_hello mine = our_hello(w); qs3_hello theirs;
    if (!hello(fd, mine, &theirs) || qs3_hello_check(&mine, &theirs) != 0) die("handshake failed");
    return fd;
}

/* answer to a control frame, or the code of an ERR frame + 1000 */
static int32_t answer(int fd) {
    uint32_t type = 0; size_t len = 0; int32_t code = 0;
    if (p36_rpc_recv(fd, &type, &code, sizeof(code), &len, &limit) != 0 || len != sizeof(code)) return 9999;
    return type == QS3_ERR ? code + 1000 : type == QS3_RESULT ? code : 9998;
}
static int32_t ask(int fd, uint32_t type, const void *req, size_t len) {
    return p36_rpc_send(fd, type, req, len, &limit) == 0 ? answer(fd) : 9997;
}
static int32_t create(int fd, uint32_t slot, uint32_t ctx) { const qs3_create c = { slot, ctx }; return ask(fd, QS3_CREATE, &c, sizeof(c)); }
static int32_t snap(int fd, uint32_t type, uint32_t slot, uint32_t id, uint32_t pos) { const qs3_snap_req r = { slot, id, pos }; return ask(fd, type, &r, sizeof(r)); }
static int32_t rewind_to(int fd, uint32_t slot, uint32_t keep, uint32_t pos, uint32_t n) { const qs3_spec_ctl c = { slot, keep, pos, n }; return ask(fd, QS3_SPEC_REWIND, &c, sizeof(c)); }

/* our own copy of what a worker must hold for one slot */
typedef struct { uint64_t state[513]; } mirror;

static void send_step(int fd, qs3_step h, const int32_t *toks, const float *in) {
    static uint8_t b[sizeof(qs3_step) + ROWS_MAX * (4u + 4u * W)];
    const size_t tb = (size_t)h.n_tok * 4u, values = (size_t)h.n_tok * W;
    memcpy(b, &h, sizeof(h));
    memcpy(b + sizeof(h), toks, tb);
    if (h.flags & QS3_F_HIDDEN_F16) qs3_pack_f16(b + sizeof(h) + tb, in, values);
    else memcpy(b + sizeof(h) + tb, in, values * 4u);
    if (p36_rpc_send(fd, QS3_STEP, b, sizeof(h) + tb + values * qs3_hid_elem(h.flags), &limit) != 0) die("cannot send a STEP");
}

/* the reply of a STEP. Rows go to out (f32). False = not the reply of h */
static bool take_step(int fd, qs3_step h, bool tagged, float *out) {
    static uint8_t b[sizeof(qs3_step) + ROWS_MAX * 4u * W];
    uint32_t type = 0; size_t len = 0;
    const size_t head = tagged ? sizeof(h) : 0u, values = (size_t)h.n_tok * W;
    const size_t body = (h.flags & NEED) ? values * qs3_hid_elem(h.flags) : 4u;
    if (p36_rpc_recv(fd, &type, b, sizeof(b), &len, &limit) != 0) return false;
    if (type != (tagged ? QS3_RESULT_T : QS3_RESULT) || len != head + body || memcmp(b, &h, head) != 0) return false;
    if (!(h.flags & NEED)) { int32_t ack; memcpy(&ack, b + head, 4); return ack == 0; }
    if (h.flags & QS3_F_HIDDEN_F16) qs3_unpack_f16(out, b + head, values);
    else memcpy(out, b + head, body);
    return true;
}

static void compute(mirror *m, uint32_t first_layer, qs3_step h, const int32_t *toks, const float *in, float *out) {
    if (h.pos0 == 0u) m->state[0] = stand_in_start(first_layer);
    for (uint32_t i = 0; i < h.n_tok; i++) m->state[h.pos0 + i + 1u] = stand_in_row(m->state[h.pos0 + i], toks[i], h.pos0 + i, in + i * W, out + i * W);
}

static void fill(qs3_step h, uint32_t seed, int32_t *toks, float *in) {
    for (uint32_t i = 0; i < h.n_tok; i++) toks[i] = (int32_t)((seed * 131u + h.pos0 + i) % 5000u);
    for (uint32_t i = 0; i < h.n_tok * W; i++) in[i] = (float)((seed * 7u + h.pos0 * W + i) % 1000u) / 8.0f;   /* exact in fp16 */
}

/* one STEP, and the rows must be ours */
static bool step(int fd, const worker *w, mirror *m, qs3_step h, uint32_t seed, bool tagged) {
    int32_t toks[ROWS_MAX]; float in[ROWS_MAX * W], got[ROWS_MAX * W], want[ROWS_MAX * W];
    fill(h, seed, toks, in);
    compute(m, w->cut, h, toks, in, want);
    send_step(fd, h, toks, in);
    return take_step(fd, h, tagged, got) && (!(h.flags & NEED) || !memcmp(got, want, (size_t)h.n_tok * W * 4u));
}

/* ---- tests ---- */

static void test_start(void) {
    char other[] = "/tmp/p36-qstage-other-XXXXXX";
    const int fd = mkstemp(other);
    if (fd < 0 || write(fd, "GGUF", 4) != 4) die("no temporary file");
    close(fd);
    CHECK(exit_code(other, "2", "5") == 1, "a file that is not the stand-in is refused");
    CHECK(exit_code("/nonexistent", "2", "5") == 1, "a missing file is refused");
    CHECK(exit_code(model, "2", "9") == 2, "more layers than the model has");
    CHECK(exit_code(model, "5", "5") == 2, "an empty range");
    CHECK(exit_code(model, "x", "5") == 2, "a cut that is no number");
    unlink(other);
}

static void test_handshake(const worker *w) {
    qs3_hello bad[5], theirs;
    for (int i = 0; i < 5; i++) bad[i] = our_hello(w);
    bad[0].version = 3u; bad[1].fp_lo ^= 1u; bad[2].il_end--; bad[3].magic++; bad[4].n_embd *= 2u;
    for (int i = 0; i < 5; i++) {
        const int fd = dial(w);
        CHECK(!hello(fd, bad[i], &theirs), "a coordinator that does not fit is refused");
        close(fd);
    }
    const int fd = dial(w);
    CHECK(ask(fd, QS3_CREATE, bad, sizeof(qs3_create)) == 9999, "no frame before the HELLO");
    close(fd);
}

static void test_session(const worker *w) {
    static mirror m;
    const int fd = join(w);
    CHECK(create(fd, 0u, 0u) == 0, "create");
    CHECK(create(fd, QS3_MAX_SLOTS, 0u) == QS3_E_SLOT, "no such slot");
    CHECK(create(fd, 1u, STAND_IN_CTX + 1u) == QS3_E_SESSION, "a session that cannot be made");
    CHECK(step(fd, w, &m, (qs3_step){ 0u, 0u, 32u, 0u }, 1u, true), "prefill, acknowledged");
    CHECK(step(fd, w, &m, (qs3_step){ 0u, 32u, 9u, NEED }, 1u, true), "last chunk with rows");
    CHECK(step(fd, w, &m, (qs3_step){ 0u, 41u, 1u, NEED | QS3_F_PRIO }, 1u, true), "decode");
    CHECK(step(fd, w, &m, (qs3_step){ 0u, 42u, 3u, NEED | QS3_F_HIDDEN_F16 }, 1u, true), "fp16 rows");

    int32_t toks[ROWS_MAX]; float in[ROWS_MAX * W];
    qs3_step h = { 0u, 50u, 1u, NEED };
    fill(h, 1u, toks, in);
    send_step(fd, h, toks, in); CHECK(answer(fd) == QS3_E_POS + 1000, "a gap in the positions");
    h.slot = 5u; send_step(fd, h, toks, in); CHECK(answer(fd) == QS3_E_FRAME + 1000, "a slot without a session");
    h.slot = 0u; h.pos0 = 45u; h.flags = 64u; send_step(fd, h, toks, in); CHECK(answer(fd) == QS3_E_FRAME + 1000, "a reserved flag");
    CHECK(ask(fd, 41u, &h, sizeof(h)) == QS3_E_FRAME + 1000, "a reserved frame type");
    CHECK(ask(fd, QS3_CREATE, &h, 4u) == QS3_E_FRAME + 1000, "a control frame of the wrong size");
    CHECK(step(fd, w, &m, (qs3_step){ 0u, 45u, 1u, NEED }, 1u, true), "the session goes on after refused frames");

    CHECK(step(fd, w, &m, (qs3_step){ 0u, 0u, 4u, NEED }, 2u, true), "position 0 starts a new chat");
    uint32_t slot = 0u;
    CHECK(create(fd, 1u, 16u) == 0 && step(fd, w, &m, (qs3_step){ 1u, 0u, 16u, NEED }, 3u, true), "a small session, full");
    h = (qs3_step){ 1u, 16u, 1u, NEED }; send_step(fd, h, toks, in); CHECK(answer(fd) == QS3_E_FRAME + 1000, "a row behind the context");
    CHECK(ask(fd, QS3_FREE, &slot, sizeof(slot)) == 0, "free");
    h = (qs3_step){ 0u, 4u, 1u, NEED }; send_step(fd, h, toks, in); CHECK(answer(fd) == QS3_E_FRAME + 1000, "a step after free");
    close(fd);

    const int again = join(w);          /* a new connection finds empty slots */
    h = (qs3_step){ 1u, 0u, 1u, NEED }; send_step(again, h, toks, in); CHECK(answer(again) == QS3_E_FRAME + 1000, "old sessions are gone");
    close(again);
}

static void test_going_back(const worker *w) {
    static mirror m;
    const int fd = join(w);
    CHECK(create(fd, 2u, 0u) == 0 && step(fd, w, &m, (qs3_step){ 2u, 0u, 20u, 0u }, 4u, true), "a prompt");
    CHECK(snap(fd, QS3_SNAPSHOT, 2u, 1u, 19u) == QS3_E_SLOT, "a snapshot at another position");
    CHECK(snap(fd, QS3_SNAPSHOT, 2u, 1u, 20u) == 0, "snapshot");
    CHECK(step(fd, w, &m, (qs3_step){ 2u, 20u, 5u, NEED }, 5u, true), "one continuation");
    CHECK(snap(fd, QS3_ROLLBACK, 2u, 0u, 20u) == QS3_E_SLOT, "an empty snapshot");
    CHECK(snap(fd, QS3_ROLLBACK, 2u, 1u, 20u) == 0, "rollback");
    CHECK(step(fd, w, &m, (qs3_step){ 2u, 20u, 4u, NEED }, 6u, true), "another continuation");

    const uint32_t draft = NEED | QS3_F_SPEC_SNAP | QS3_F_PRIO;
    CHECK(step(fd, w, &m, (qs3_step){ 2u, 24u, 4u, draft }, 7u, true), "4 draft rows");
    CHECK(step(fd, w, &m, (qs3_step){ 2u, 26u, 4u, draft }, 8u, true), "2 of them were right");
    CHECK(rewind_to(fd, 2u, 1u, 24u, 4u) == QS3_E_REWIND, "rewind of an older step");
    CHECK(rewind_to(fd, 2u, 1u, 26u, 4u) == 0, "rewind to 1 row");
    CHECK(rewind_to(fd, 2u, 1u, 26u, 4u) == QS3_E_REWIND, "only once");
    CHECK(step(fd, w, &m, (qs3_step){ 2u, 27u, 1u, NEED }, 9u, true), "and on");

    /* a snapshot at the end of draft rows, then the rows go: nothing is there to go back to */
    CHECK(step(fd, w, &m, (qs3_step){ 2u, 28u, 4u, draft }, 7u, true) && snap(fd, QS3_SNAPSHOT, 2u, 0u, 32u) == 0, "snapshot after draft rows");
    CHECK(rewind_to(fd, 2u, 1u, 28u, 4u) == 0 && snap(fd, QS3_ROLLBACK, 2u, 0u, 32u) == QS3_E_SLOT, "no rollback to a later position");
    CHECK(snap(fd, QS3_ROLLBACK, 2u, 0u, 0x80000000u) == QS3_E_SLOT, "nor to one behind the context");
    CHECK(step(fd, w, &m, (qs3_step){ 2u, 29u, 1u, NEED }, 9u, true), "the session is where it was");
    close(fd);
}

/* A queued frame is answered although the next one has arrived only in part. */
static void test_half_header(const worker *w) {
    static mirror a, b;
    const int fd = join(w);
    CHECK(create(fd, 0u, 0u) == 0 && create(fd, 1u, 0u) == 0, "two chats");
    const qs3_step h[2] = { { 0u, 0u, 2u, NEED }, { 1u, 0u, 2u, NEED } };
    int32_t toks[2][2]; float in[2][2 * W], want[2][2 * W], got[2 * W];
    for (int i = 0; i < 2; i++) {
        fill(h[i], 30u + (uint32_t)i, toks[i], in[i]);
        if (i == 0) toks[0][0] = STAND_IN_SLOW;
        compute(i ? &b : &a, w->cut, h[i], toks[i], in[i], want[i]);
        send_step(fd, h[i], toks[i], in[i]);
    }
    const uint32_t hdr[4] = { htonl(P36_RPC_MAGIC), htonl(QS3_FREE), htonl(4u), 0u };   /* free slot 0, whole frame */
    CHECK(write(fd, hdr, 5) == 5, "5 bytes of a frame");
    for (int i = 0; i < 2; i++) CHECK(take_step(fd, h[i], true, got) && !memcmp(got, want[i], sizeof(got)), "answered while half a header waits");
    CHECK(write(fd, (const char *)hdr + 5, sizeof(hdr) - 5) == (ssize_t)sizeof(hdr) - 5 && answer(fd) == 0, "then the rest of it");
    close(fd);
}

/* The coordinator goes away in the middle of a frame header: the worker takes the next one at once. */
static void test_cut_header(const worker *w) {
    int fd = join(w);
    const uint32_t hdr[3] = { htonl(P36_RPC_MAGIC), htonl(QS3_FREE), htonl(4u) };
    CHECK(create(fd, 0u, 0u) == 0 && write(fd, hdr, 5) == 5, "5 bytes of a frame");
    close(fd);
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    fd = join(w);
    clock_gettime(CLOCK_MONOTONIC, &b);
    CHECK(b.tv_sec - a.tv_sec < 5, "the worker is there again");
    CHECK(create(fd, 0u, 0u) == 0, "and works");
    close(fd);
}

/* While a long step runs, a prefill chunk and a decode step of another chat arrive: the decode step goes first. In version 1
 * the order is strict. */
static void test_order(const worker *w, uint32_t version) {
    static mirror a, b;
    const bool v2 = version == 2u;
    const int fd = dial(w);
    qs3_hello mine = our_hello(w), theirs;
    mine.version = version;
    CHECK(hello(fd, mine, &theirs) && theirs.version == version, "the worker speaks the version of the coordinator");
    CHECK(create(fd, 0u, 0u) == 0 && create(fd, 1u, 0u) == 0, "two chats");
    CHECK(step(fd, w, &b, (qs3_step){ 1u, 0u, 3u, 0u }, 10u, v2), "chat B has a prompt");
    const qs3_step h[3] = { { 0u, 0u, 32u, NEED }, { 0u, 32u, 32u, NEED }, { 1u, 3u, 1u, NEED | QS3_F_PRIO } };
    static int32_t toks[3][ROWS_MAX]; static float in[3][ROWS_MAX * W], want[3][ROWS_MAX * W], got[ROWS_MAX * W];
    for (int i = 0; i < 3; i++) {
        fill(h[i], 11u + (uint32_t)i, toks[i], in[i]);
        if (i == 0) toks[0][0] = STAND_IN_SLOW;
        compute(i == 2 ? &b : &a, w->cut, h[i], toks[i], in[i], want[i]);
        send_step(fd, h[i], toks[i], in[i]);
    }
    for (int i = 0; i < 3; i++) {
        int k = i;
        if (v2 && i < 2) {   /* the decode step may even be there before the long step starts, so ask the reply which one it is */
            struct { uint32_t frame[3]; qs3_step h; } head;
            CHECK(recv(fd, &head, sizeof(head), MSG_PEEK | MSG_WAITALL) == (ssize_t)sizeof(head), "a reply");
            k = head.h.slot == 1u ? 2 : 0;
        } else if (v2) k = 1;
        CHECK(take_step(fd, h[k], v2, got) && !memcmp(got, want[k], (size_t)h[k].n_tok * W * 4u), v2 ? "decode overtakes prefill" : "version 1 keeps the order");
    }
    close(fd);
}

/* Three stages: we are layers [0,2), the workers [2,5) and [5,8). What the last one says must not depend on the chunk size. */
static void test_chain(void) {
    static float first[ROWS_MAX * W], last[ROWS_MAX * W];
    const uint32_t chunk[3] = { 32u, 7u, 1u };
    int fd[2] = { join(&workers[0]), join(&workers[1]) };
    CHECK(create(fd[0], 0u, 0u) == 0 && create(fd[1], 0u, 0u) == 0, "a chat on both workers");
    for (int c = 0; c < 3; c++) {
        static mirror m[2];
        for (uint32_t pos = 0; pos < 64u; ) {
            const qs3_step h = { 0u, pos, 64u - pos < chunk[c] ? 64u - pos : chunk[c], NEED };
            int32_t toks[ROWS_MAX]; float in[ROWS_MAX * W], mid[ROWS_MAX * W], out[ROWS_MAX * W], want[ROWS_MAX * W];
            fill(h, 20u, toks, in);
            send_step(fd[0], h, toks, in);
            CHECK(take_step(fd[0], h, true, mid), "worker 1");
            send_step(fd[1], h, toks, mid);
            CHECK(take_step(fd[1], h, true, out), "worker 2");
            compute(&m[0], workers[0].cut, h, toks, in, want);
            CHECK(!memcmp(mid, want, (size_t)h.n_tok * W * 4u), "rows of worker 1");
            compute(&m[1], workers[1].cut, h, toks, mid, want);
            CHECK(!memcmp(out, want, (size_t)h.n_tok * W * 4u), "rows of worker 2");
            pos += h.n_tok;
            memcpy(last, out + (h.n_tok - 1u) * W, W * 4u);
        }
        if (c == 0) memcpy(first, last, W * 4u);
        CHECK(!memcmp(first, last, W * 4u), "the last row does not depend on the chunk size");
    }
    close(fd[0]); close(fd[1]);
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: test_qstage_worker PROGRAM\n"); return 2; }
    program = argv[1];
    const int fd = mkstemp(model);
    if (fd < 0 || write(fd, stand_in_file, STAND_IN_FILE_BYTES) != (ssize_t)STAND_IN_FILE_BYTES) die("no temporary file");
    close(fd);
    model_fp = p36_rpc_model_fingerprint(model);
    CHECK(model_fp != 0u, "the stand-in file has a fingerprint");
    test_start();
    start(&workers[0], "2", "5");
    start(&workers[1], "5", "8");
    test_handshake(&workers[0]);
    test_session(&workers[0]);
    test_going_back(&workers[0]);
    test_half_header(&workers[0]);
    test_cut_header(&workers[0]);
    test_order(&workers[0], 2u);
    test_order(&workers[0], 1u);
    test_chain();
    for (int i = 0; i < 2; i++) CHECK(waitpid(workers[i].pid, NULL, WNOHANG) == 0, "the worker still runs");
    stop_all();
    if (fails) { fprintf(stderr, "test_qstage_worker: %d failures\n", fails); return 1; }
    printf("test_qstage_worker: ok\n");
    return 0;
}
