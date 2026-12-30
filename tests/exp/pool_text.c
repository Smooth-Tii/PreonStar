/* A small coordinator for Qwen3.8-Flash-Next: greedy text of three prompts, as token numbers on stdout.
 *
 *   pool_text MODEL                                      all layers on this board: only a file cut by scripts/exp/qfn_cut.py fits
 *   pool_text MODEL --worker IP:PORT:CUT [--worker ...]  layers [0,CUT) and the head here, the rest on p36-qstage workers
 *   --ple-file F  the n-gram table, if it is not in MODEL
 *   --n N      tokens per prompt. Default: 64
 *   --ctx N    tokens per session, as on the workers. Default: 4096
 *   --drafts K every third step carries two wrong draft rows, which are dropped again. K is 1 or 2: which wrong rows.
 *              Both must print the same text
 *   --score IDS OUT   no text: how probable the model finds a given one. IDS: token numbers, OUT: a line for each scored token with its
 *              position, number and log-probability, and the 20 best tokens with theirs. --windows W (8) pieces of 2048 tokens, each a new
 *              chat, the second half of each counts. --slice R (512) tokens per step. The perplexity goes to stdout
 *
 * Without --drafts the text must not depend on the cuts. A snapshot is taken in the middle of each text, and the second half is computed
 * twice from it. tests/exp/pool_one_board.sh runs all of it on one board. */
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "p36.h"
#include "p36x.h"
#include "p36_rpc.h"
#include "p36_qstage_proto_v3.h"

#define MAX_WORKERS 4
#define PROMPTS 3
#define ROWS 512u                           /* rows per prefill step */

typedef struct { char ip[64]; int port, fd; uint32_t cut, end; } worker;
static worker wk[MAX_WORKERS];
static int n_wk;
static p36_engine *e;
static p36_session *s;
static uint32_t width, n_layer, here;       /* layers [0,here) run in this process */
static uint8_t *frame;                      /* qs3_step, tokens, rows */
static float *rows, *logits;

static void die(const char *what) { fprintf(stderr, "pool_text: %s\n", what); exit(1); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

static void ask(const worker *w, uint32_t type, const void *req, size_t len, const char *what) {
    uint32_t got = 0; size_t n = 0; int32_t code = -99;
    if (p36_rpc_send(w->fd, type, req, len, NULL) != 0 || p36_rpc_recv(w->fd, &got, &code, sizeof(code), &n, NULL) != 0 || got != QS3_RESULT || code != 0) {
        fprintf(stderr, "worker %s:%d: frame %u, code %d\n", w->ip, w->port, got, code);
        die(what);
    }
}
static void snapshot(uint32_t type, uint32_t pos) {
    const qs3_snap_req r = { 0u, 0u, pos };
    if ((type == QS3_SNAPSHOT ? p36_session_snapshot_stage : p36_session_rollback_stage)(s, 0u, here, 0u, (int)pos) != 0) die("snapshot here");
    for (int i = 0; i < n_wk; i++) ask(&wk[i], type, &r, sizeof(r), "snapshot on a worker");
}
static void keep_rows(uint32_t keep, uint32_t pos, uint32_t n) {
    const qs3_spec_ctl c = { 0u, keep, pos, n };
    if (p36_session_spec_rollback(s, keep) != 0) die("draft rows here");
    for (int i = 0; i < n_wk; i++) ask(&wk[i], QS3_SPEC_REWIND, &c, sizeof(c), "draft rows on a worker");
}

/* n rows through all boards. The next token after row `want`, or -1 without the head. */
static int step(const int *toks, uint32_t n, uint32_t pos, bool draft, int want) {
    const size_t bytes = (size_t)n * width * sizeof(float);
    if (draft && p36_session_spec_snapshot(s, n) != 0) die("draft rows here");
    if (p36_qwen_stage_forward(s, toks, n, pos, 0u, here, NULL, rows, false) != 0) die("our layers");
    if (draft) p36_session_spec_capture_end(s);
    for (int i = 0; i < n_wk; i++) {
        const qs3_step h = { 0u, pos, n, QS3_F_NEED_HIDDEN | (draft ? QS3_F_SPEC_SNAP : 0u) };
        const size_t head = sizeof(h) + (size_t)n * 4u;
        uint32_t type = 0; size_t len = 0;
        memcpy(frame, &h, sizeof(h));
        memcpy(frame + sizeof(h), toks, (size_t)n * 4u);
        memcpy(frame + head, rows, bytes);
        if (p36_rpc_send(wk[i].fd, QS3_STEP, frame, head + bytes, NULL) != 0 ||
            p36_rpc_recv(wk[i].fd, &type, frame, sizeof(h) + bytes, &len, NULL) != 0) die("the connection to a worker");
        if (type != QS3_RESULT_T || len != sizeof(h) + bytes) die("a worker refused a step");
        memcpy(rows, frame + sizeof(h), bytes);
    }
    if (want < 0) return -1;
    if (p36_qwen_head_forward(s, rows + (size_t)want * width, 1u, logits) != 0) die("the head");
    int best = 0;
    for (int i = 1; i < p36_engine_vocab_size(e); i++) if (logits[i] > logits[best]) best = i;
    return best;
}

/* tokens t[0..n), t[0] is known. pos: where t[0] goes */
static void decode_pool(int *t, int n, uint32_t pos, int drafts) {
    for (int i = 0; i + 1 < n; i++, pos++) {
        if (drafts && i % 3 == 2) {
            const int w = drafts == 1 ? t[0] : t[i], bad[3] = { t[i], w, w };
            t[i + 1] = step(bad, 3u, pos, true, 0);
            keep_rows(1u, pos, 3u);
        } else t[i + 1] = step(&t[i], 1u, pos, false, 0);
    }
}

static void run_pool(const p36_tokens *p, int *t, int n, int drafts) {
    const qs3_create c = { 0u, 0u };
    for (int i = 0; i < n_wk; i++) ask(&wk[i], QS3_CREATE, &c, sizeof(c), "a session on a worker");
    const double t0 = now();
    for (uint32_t at = 0, k, all = (uint32_t)p->len; at < all; at += k) {
        k = all - at < ROWS ? all - at : ROWS;
        t[0] = step(p->v + at, k, at, false, at + k == all ? (int)k - 1 : -1);
    }
    const double t1 = now();
    const int half = n / 2;
    decode_pool(t, half + 1, (uint32_t)p->len, drafts);
    const double t2 = now();
    snapshot(QS3_SNAPSHOT, (uint32_t)(p->len + half));
    int *first = malloc((size_t)n * sizeof(int));
    if (!first) die("out of memory");
    decode_pool(t + half, n - half, (uint32_t)(p->len + half), drafts);
    memcpy(first, t, (size_t)n * sizeof(int));
    snapshot(QS3_ROLLBACK, (uint32_t)(p->len + half));
    decode_pool(t + half, n - half, (uint32_t)(p->len + half), drafts);
    if (memcmp(first, t, (size_t)n * sizeof(int))) die("another text after the way back to the snapshot");
    free(first);
    fprintf(stderr, "pool: prompt %d tokens %.1f t/s, decode %.1f t/s\n", p->len, p->len / (t1 - t0), half / (t2 - t1));
}

static void make_prompt(int which, p36_tokens *out) {
    static const char *const q[PROMPTS] = { "Write a Python function that merges two sorted lists.", "Explain how a B-tree index speeds up a range query.",
                                            "\nWhat is the code word? Answer with it, then explain what the text above is about." };
    char *text = calloc(1, 65536);
    if (!text) die("out of memory");
    if (which == 2)                          /* several prefill steps, and more than 2048 tokens: from there the attention chooses its groups */
        for (int i = 0; i < 110; i++) {
            char *at = text + strlen(text);
            if (i == 23) sprintf(at, "The code word is PLOVER-58. ");
            else sprintf(at, "Shelf %d holds bolts, nuts and washers of one size, sorted by length and by thread. ", i);
        }
    strcat(text, q[which]);
    p36_encode_chat_prompt(e, NULL, text, P36_THINK_NONE, out);
    free(text);
}

/* one line of the file: position, token, its log-probability, then the 20 best */
static double score_row(FILE *out, uint32_t pos, int token) {
    enum { BEST = 20 };
    const int n = p36_engine_vocab_size(e);
    int best[BEST] = { 0 }, have = 0;
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        int at = have < BEST ? have++ : BEST;
        for (; at > 0 && logits[i] > logits[best[at - 1]]; at--) if (at < BEST) best[at] = best[at - 1];
        if (at < BEST) best[at] = i;
    }
    for (int i = 0; i < n; i++) sum += exp((double)logits[i] - logits[best[0]]);
    const double all = log(sum) + logits[best[0]];
    fprintf(out, "%u %d %.6f", pos, token, logits[token] - all);
    for (int i = 0; i < BEST; i++) fprintf(out, " %d %.6f", best[i], logits[best[i]] - all);
    fprintf(out, "\n");
    return all - logits[token];
}

static void score(const char *ids, const char *to, uint32_t windows, uint32_t slice, int ctx) {
    enum { LEN = 2048, FIRST = LEN / 2 };
    FILE *in = fopen(ids, "r"), *out = fopen(to, "w");
    int *t = malloc(((size_t)windows * LEN) * sizeof(int));
    if (!in || !out || !t) die("cannot open the files of --score");
    for (size_t i = 0; i < (size_t)windows * LEN; i++) if (fscanf(in, "%d", &t[i]) != 1) die("not enough token numbers");
    double all = 0.0;
    for (uint32_t w = 0; w < windows; w++) {
        const qs3_create c = { 0u, 0u };
        const int *v = t + (size_t)w * LEN;
        double sum = 0.0;
        if (p36_session_create(&s, e, ctx) != 0) die("no session");
        for (int i = 0; i < n_wk; i++) ask(&wk[i], QS3_CREATE, &c, sizeof(c), "a session on a worker");
        fprintf(out, "# window %u offset %u\n", w, w * LEN);
        for (uint32_t at = 0, k; at < LEN; at += k) {
            k = LEN - at < slice ? LEN - at : slice;
            (void)step(v + at, k, at, false, -1);
            for (uint32_t r = at < FIRST ? FIRST - at : 0u; r < k && at + r + 1u < LEN; r++) {
                if (p36_qwen_head_forward(s, rows + (size_t)r * width, 1u, logits) != 0) die("the head");
                sum += score_row(out, at + r, v[at + r + 1u]);
            }
        }
        printf("window %u: %u tokens, perplexity %.4f\n", w, LEN - 1u - FIRST, exp(sum / (LEN - 1 - FIRST)));
        fflush(stdout);
        all += sum;
        p36_session_free(s);
    }
    printf("all: %u tokens, perplexity %.4f\n", windows * (LEN - 1u - FIRST), exp(all / ((double)windows * (LEN - 1 - FIRST))));
    if (fclose(out) != 0) die("cannot write the file of --score");
    fclose(in);
    free(t);
}

int main(int argc, char **argv) {
    int n = 64, ctx = 4096, windows = 8, slice = ROWS;
    const char *ids = NULL, *to = NULL;
    int drafts = 0;
    for (int i = 2; i < argc; i++) {
        const char *v = i + 1 < argc ? argv[i + 1] : "";
        if (!strcmp(argv[i], "--n")) n = atoi(v);
        else if (!strcmp(argv[i], "--ple-file")) p36_engine_ple_file(v);
        else if (!strcmp(argv[i], "--drafts") && (!strcmp(v, "1") || !strcmp(v, "2"))) drafts = atoi(v);
        else if (!strcmp(argv[i], "--ctx")) ctx = atoi(v);
        else if (!strcmp(argv[i], "--windows")) windows = atoi(v);
        else if (!strcmp(argv[i], "--slice")) slice = atoi(v);
        else if (!strcmp(argv[i], "--score") && i + 2 < argc) { ids = v; to = argv[++i + 1]; }
        else if (!strcmp(argv[i], "--worker") && n_wk < MAX_WORKERS && sscanf(v, "%63[^:]:%d:%u", wk[n_wk].ip, &wk[n_wk].port, &wk[n_wk].cut) == 3) n_wk++;
        else die("unknown option");
        i++;
    }
    if (argc < 2 || n < 8 || ctx < 4096 || windows < 1 || slice < 1 || slice > (int)ROWS) { fprintf(stderr, "usage: pool_text MODEL [--worker IP:PORT:CUT]... [--ple-file F] [--n N] [--ctx N] [--drafts 1|2]\n       pool_text MODEL ... --score IDS OUT [--windows W] [--slice R]\n"); return 2; }
    p36_engine_options opt; memset(&opt, 0, sizeof(opt));
    opt.model_path = argv[1];
    opt.backend = P36_BACKEND_VULKAN;
    opt.context_size = ctx;
    opt.warm_weights = true;
    opt.stage_il_end = n_wk ? wk[0].cut : UINT32_MAX;
    opt.stage_keep_head = true;
    if (p36_engine_open(&e, &opt) != 0) die("the model does not open");
    width = (uint32_t)p36_engine_stage_width(e); n_layer = (uint32_t)p36_engine_n_layer(e);
    if (width == 0u) die("the pool runs Qwen3.8-Flash-Next only");
    here = n_wk ? wk[0].cut : n_layer;
    frame = malloc(sizeof(qs3_step) + (size_t)ROWS * 4u * (width + 1u));
    rows = malloc((size_t)ROWS * 4u * (width + 1u));
    logits = malloc((size_t)p36_engine_vocab_size(e) * sizeof(float));
    int *t = malloc((size_t)n * sizeof(int));
    if (!frame || !rows || !logits || !t) die("out of memory");
    for (int i = 0; i < n_wk; i++) {
        wk[i].end = i + 1 < n_wk ? wk[i + 1].cut : n_layer;
        const qs3_hello mine = qs3_make_hello(p36_rpc_model_fingerprint(argv[1]), n_layer, width, 0u, wk[i].cut, (uint32_t)ctx);
        qs3_hello his; memset(&his, 0, sizeof(his));
        uint32_t type = 0; size_t len = 0;
        if ((wk[i].fd = p36_rpc_connect(wk[i].ip, wk[i].port, 10000)) < 0) die("cannot reach a worker");
        if (p36_rpc_send(wk[i].fd, QS3_HELLO, &mine, sizeof(mine), NULL) != 0 || p36_rpc_recv(wk[i].fd, &type, &his, sizeof(his), &len, NULL) != 0 ||
            type != QS3_HELLO || len != sizeof(his) || qs3_hello_check(&mine, &his) != 0 || his.il_end != wk[i].end) die("a worker does not fit");
    }
    if (ids) score(ids, to, (uint32_t)windows, (uint32_t)slice, ctx);
    for (int which = 0; which < PROMPTS && !ids; which++) {
        p36_tokens p; memset(&p, 0, sizeof(p));
        make_prompt(which, &p);
        if (p36_session_create(&s, e, ctx) != 0) die("no session");
        run_pool(&p, t, n, drafts);
        printf("prompt %d:", which);
        for (int i = 0; i < n; i++) printf(" %d", t[i]);
        printf("\n"); fflush(stdout);
        fprintf(stderr, "text %d: ", which);
        for (int i = 0; i < n; i++) { size_t len = 0; char *c = p36_token_text(e, t[i], &len); if (c) fwrite(c, 1, len, stderr); free(c); }
        fprintf(stderr, "\n");
        p36_session_free(s);
        p36_tokens_free(&p);
    }
    for (int i = 0; i < n_wk; i++) close(wk[i].fd);
    free(frame); free(rows); free(logits); free(t);
    p36_engine_close(e);
    return 0;
}
