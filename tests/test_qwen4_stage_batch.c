/* Bitwise gate for the pool batch stage driver, in one process, no sockets.
 *
 *   P36_TEST_MODEL=<qwen4 BCQ dir> ./tests/test_qwen4_stage_batch [--cut 21] [--np 2,3,4] [--steps 24]
 *
 * Two stage engines in this process: A = layers [0, cut), B = [cut, 40) + head (as S1 and the worker of the pool).
 * Env: P36_TEST_CORPUS (default tests/long_context_story_prompt.txt), P36_TEST_KV ("q8_0,q8_0" default),
 * P36_TEST_PREFILL_CHUNK (engine prefill chunk, default engine).
 *
 * Reference ("alone through the pool"): each of 4 prompts (256, 640, 1100, 2030 tokens) prefilled through A then B with
 * p36_qwen4_stage_prefill_f in engine-chunk pieces, then `steps` greedy decode tokens, one session per
 * p36_qwen4_stage_run_f call on both stages (the single-session path), logits read to the host (logits_out).
 * Batched arm, for each np: fresh sessions, the same prefill (memcmp of the prefill logits), then the reference tokens
 * (teacher forcing) through ONE p36_qwen4_stage_run_f call per stage with n rows: A's n-row boundary goes into B, B
 * keeps the logits on the GPU (P36_STAGE_LOGITS_DEV, as the worker) and each row is read with p36_session_logits.
 * Rounds leave sessions out on a fixed pattern and reverse the row order on odd rounds, so batch size (1..np),
 * composition and row order change. Every row is memcmp'd against the reference row of the same session and step.
 * The batched-forward counters (p36_qwen4_stage_batch_stats) must show the rows driver ran (else the test only
 * compared the serial fallback with itself, which would be a DISCONNECTED DIAL): RESULT FAIL then. */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../p36.h"

#define N_PROMPT 4
#define CTX 4096
#define MAX_STEPS 256
#define NB 8192u   /* P36_QWEN4_BOUNDARY_DIM */

static const int g_len[N_PROMPT] = { 256, 640, 1100, 2030 };
static const int g_off[N_PROMPT] = { 0, 300, 1000, 2200 };

static int g_fail;
#define CHECK(cond, ...) do { if (!(cond)) { g_fail++; printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); } } while (0)

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int argmax_row(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}

static char *read_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long n = ftell(fp);
    rewind(fp);
    char *t = malloc((size_t)n + 1);
    if (!t || fread(t, 1, (size_t)n, fp) != (size_t)n) { fclose(fp); free(t); return NULL; }
    t[n] = 0;
    fclose(fp);
    return t;
}

static bool same_row(const char *what, const float *ref, const float *got, int nv, double *maxd_out) {
    if (memcmp(ref, got, (size_t)nv * sizeof(float)) == 0) return true;
    int first = -1;
    double maxd = 0.0;
    for (int i = 0; i < nv; i++) {
        uint32_t a, b;
        memcpy(&a, &ref[i], 4);
        memcpy(&b, &got[i], 4);
        if (a != b && first < 0) first = i;
        double d = fabs((double)ref[i] - (double)got[i]);
        if (d > maxd || isnan(d)) maxd = d;
    }
    if (maxd > *maxd_out) *maxd_out = maxd;
    printf("    %s: first mismatch at %d (ref %.9g got %.9g), max abs diff %.6g, argmax ref %d got %d\n",
           what, first, (double)ref[first], (double)got[first], maxd, argmax_row(ref, nv), argmax_row(got, nv));
    return false;
}

static bool include_row(int round, int i) {
    if (round % 3 == 1 && i == 0) return false;
    if (round % 5 == 2 && i == 2) return false;
    if (round % 7 == 3 && i == 1) return false;
    return true;
}

typedef struct {
    p36_tokens prompt;
    float *pre;     /* nv */
    float *dec;     /* steps * nv */
    int tok[MAX_STEPS];
} ref_t;

static p36_engine *g_e[2];
static uint32_t g_cut;
static uint8_t *g_bnd;
static size_t g_cap;
static float *g_lg;   /* N_PROMPT * nv */

static p36_engine *open_stage(const char *model, const char *kv, uint32_t lo, uint32_t hi) {
    p36_engine_options opt = {0};
    opt.model_path = model;
    opt.backend = P36_BACKEND_VULKAN;
    opt.context_size = CTX;
    opt.session_count = N_PROMPT + 1;
    const char *ch = getenv("P36_TEST_PREFILL_CHUNK");
    opt.prefill_chunk = ch ? (uint32_t)atoi(ch) : 0u;
    opt.mtp_draft_tokens = 0;   /* as the pool worker --no-mtp */
    char kbuf[16] = {0}, vbuf[16] = {0};
    const char *comma = strchr(kv, ',');
    if (!comma || (size_t)(comma - kv) >= sizeof(kbuf) || strlen(comma + 1) >= sizeof(vbuf)) return NULL;
    memcpy(kbuf, kv, (size_t)(comma - kv));
    strcpy(vbuf, comma + 1);
    if (!p36_parse_kv_cache_type(kbuf, &opt.cache_type_k) || !p36_parse_kv_cache_type(vbuf, &opt.cache_type_v)) return NULL;
    opt.stage_il_start = lo;
    opt.stage_il_end = hi;
    p36_engine *e = NULL;
    if (p36_engine_open(&e, &opt) != 0 || !e) { fprintf(stderr, "engine open failed [%u,%u)\n", lo, hi); return NULL; }
    return e;
}

/* Prefill one session pair through both stages in engine-chunk pieces; the last chunk's logits into out (host). */
static int prefill_pair(p36_session *a, p36_session *b, const p36_tokens *p, float *out) {
    char err[256] = {0};
    const uint32_t cap = p36_engine_prefill_chunk(g_e[0]);
    for (int at = 0; at < p->len;) {
        const uint32_t n = (uint32_t)(p->len - at) < cap ? (uint32_t)(p->len - at) : cap;
        const bool lastc = at + (int)n == p->len;
        size_t ob = 0;
        int rc = p36_qwen4_stage_prefill_f(g_e[0], a, p->v + at, n, 0u, g_cut, NULL, 0, g_bnd, g_cap, &ob, NULL, err, sizeof(err), 0u);
        if (rc == 0) rc = p36_qwen4_stage_prefill_f(g_e[1], b, p->v + at, n, g_cut, 40u, g_bnd, ob, NULL, 0, NULL,
                                                    lastc ? out : NULL, err, sizeof(err), 0u);
        if (rc != 0) { fprintf(stderr, "prefill at %d: rc %d %s\n", at, rc, err); return 1; }
        at += (int)n;
    }
    return 0;
}

/* One decode step of n session pairs (rows) through both stages. dev: B keeps the logits on the GPU (worker mode), the
 * rows are read with p36_session_logits into rows[k]; else B reads them into g_lg (host, single-session mode). */
static int step_rows(p36_session **sa, p36_session **sb, const int *tok, uint32_t n, bool dev, const float **rows, int nv) {
    char err[256] = {0};
    size_t ob = 0;
    int rc = p36_qwen4_stage_run_f(g_e[0], sa, n, tok, 0u, g_cut, NULL, 0, g_bnd, g_cap, &ob, NULL, err, sizeof(err), 0u);
    if (rc == 0) rc = p36_qwen4_stage_run_f(g_e[1], sb, n, tok, g_cut, 40u, g_bnd, ob, NULL, 0, NULL,
                                            dev ? NULL : g_lg, err, sizeof(err), dev ? P36_STAGE_LOGITS_DEV : 0u);
    if (rc != 0) { fprintf(stderr, "step of %u rows: rc %d %s\n", n, rc, err); return 1; }
    for (uint32_t k = 0; k < n; k++) {
        if (dev) {
            int v = 0;
            rows[k] = p36_session_logits(sb[k], &v);
            if (!rows[k] || v != nv) { fprintf(stderr, "row %u: no logits\n", k); return 1; }
        } else rows[k] = g_lg + (size_t)k * nv;
    }
    return 0;
}

int main(int argc, char **argv) {
    const char *model = getenv("P36_TEST_MODEL");
    const char *corpus = getenv("P36_TEST_CORPUS");
    const char *kv = getenv("P36_TEST_KV");
    const char *np_list = "2,3,4";
    int steps = 24;
    g_cut = 21u;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--np") && i + 1 < argc) np_list = argv[++i];
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--cut") && i + 1 < argc) g_cut = (uint32_t)atoi(argv[++i]);
        else { fprintf(stderr, "usage: %s [--cut C] [--np 2,3,4] [--steps N]\n", argv[0]); return 2; }
    }
    if (!model) { printf("test_qwen4_stage_batch: skipped (set P36_TEST_MODEL)\n"); return 0; }
    if (steps < 1 || steps > MAX_STEPS || g_cut < 2u || g_cut > 38u) { fprintf(stderr, "bad --steps or --cut\n"); return 2; }
    if (!corpus) corpus = "tests/long_context_story_prompt.txt";
    if (!kv) kv = "q8_0,q8_0";
    g_e[0] = open_stage(model, kv, 0u, g_cut);
    g_e[1] = g_e[0] ? open_stage(model, kv, g_cut, 40u) : NULL;
    if (!g_e[1]) return 1;
    const uint32_t cap = p36_engine_prefill_chunk(g_e[0]);
    g_cap = 64u + 4u * 8u + (size_t)(cap > 4u ? cap : 4u) * NB * sizeof(float);
    g_bnd = malloc(g_cap);
    const int nv = p36_engine_vocab_size(g_e[1]);
    g_lg = malloc((size_t)N_PROMPT * nv * sizeof(float));
    if (!g_bnd || !g_lg) return 1;
    printf("model %s, cut %u, KV %s, ctx %d, prefill chunk %u, steps %d, np %s\n", model, g_cut, kv, CTX, cap, steps, np_list);

    char *text = read_file(corpus);
    if (!text) { fprintf(stderr, "cannot read %s\n", corpus); return 1; }
    p36_tokens all = {0};
    p36_tokenize_text(g_e[0], text, &all);
    free(text);
    if (all.len < g_off[N_PROMPT - 1] + g_len[N_PROMPT - 1]) { fprintf(stderr, "corpus too short (%d tokens)\n", all.len); return 1; }

    ref_t ref[N_PROMPT];
    double t_alone = 0.0;
    int n_alone = 0;
    for (int i = 0; i < N_PROMPT; i++) {
        ref[i].prompt.v = all.v + g_off[i];
        ref[i].prompt.len = g_len[i];
        ref[i].prompt.cap = g_len[i];
        ref[i].pre = malloc((size_t)nv * sizeof(float));
        ref[i].dec = malloc((size_t)steps * nv * sizeof(float));
        p36_session *a = NULL, *b = NULL;
        if (p36_session_create(&a, g_e[0], CTX) != 0 || p36_session_create(&b, g_e[1], CTX) != 0) { fprintf(stderr, "session create\n"); return 1; }
        if (prefill_pair(a, b, &ref[i].prompt, ref[i].pre) != 0) return 1;
        const float *last = ref[i].pre;
        for (int t = 0; t < steps; t++) {
            ref[i].tok[t] = argmax_row(last, nv);
            const float *row[1];
            const double t0 = now_s();
            if (step_rows(&a, &b, &ref[i].tok[t], 1u, false, row, nv) != 0) return 1;
            t_alone += now_s() - t0;
            n_alone++;
            memcpy(ref[i].dec + (size_t)t * nv, row[0], (size_t)nv * sizeof(float));
            last = ref[i].dec + (size_t)t * nv;
        }
        printf("  reference %d: prompt %d tokens, first decode token %d\n", i, g_len[i], ref[i].tok[0]);
        p36_session_free(b);
        p36_session_free(a);
    }
    const double alone_tps = n_alone / t_alone;
    printf("ALONE decode %.2f t/s through both stages in one process (%d tokens, incl. host logits readback)\n", alone_tps, n_alone);

    uint64_t f0[P36_QWEN4_BATCH_HIST] = {0}, s0 = 0;
    p36_qwen4_stage_batch_stats(f0, P36_QWEN4_BATCH_HIST, &s0);
    for (const char *p = np_list; *p;) {
        const int np = atoi(p);
        while (*p && *p != ',') p++;
        if (*p == ',') p++;
        if (np < 1 || np > N_PROMPT) { fprintf(stderr, "np %d out of range\n", np); return 2; }
        p36_session *sa[N_PROMPT] = {0}, *sb[N_PROMPT] = {0};
        int done[N_PROMPT] = {0}, fails = 0, rows_cmp = 0, argmax_diff = 0;
        double maxd = 0.0;
        for (int i = 0; i < np; i++) {
            if (p36_session_create(&sa[i], g_e[0], CTX) != 0 || p36_session_create(&sb[i], g_e[1], CTX) != 0) {
                fprintf(stderr, "np=%d session create\n", np);
                return 1;
            }
            if (prefill_pair(sa[i], sb[i], &ref[i].prompt, g_lg) != 0) return 1;
            char what[64];
            snprintf(what, sizeof(what), "np=%d s%d prefill", np, i);
            if (!same_row(what, ref[i].pre, g_lg, nv, &maxd)) fails++;
        }
        double t_full = 0.0;
        int n_full = 0;
        for (int round = 0;; round++) {
            p36_session *ra[N_PROMPT], *rb[N_PROMPT];
            int tk[N_PROMPT], idx[N_PROMPT], n = 0;
            bool any_left = false;
            for (int i = 0; i < np; i++) any_left = any_left || done[i] < steps;
            if (!any_left) break;
            for (int i = 0; i < np; i++) {
                if (done[i] >= steps) continue;
                if (!include_row(round, i) && round < 4 * steps) continue;
                idx[n] = i; ra[n] = sa[i]; rb[n] = sb[i]; tk[n] = ref[i].tok[done[i]]; n++;
            }
            if (n == 0) continue;
            if (round & 1) {
                for (int x = 0, y = n - 1; x < y; x++, y--) {
                    p36_session *q = ra[x]; ra[x] = ra[y]; ra[y] = q;
                    q = rb[x]; rb[x] = rb[y]; rb[y] = q;
                    int z = tk[x]; tk[x] = tk[y]; tk[y] = z;
                    z = idx[x]; idx[x] = idx[y]; idx[y] = z;
                }
            }
            const float *rows[N_PROMPT];
            const double t0 = now_s();
            if (step_rows(ra, rb, tk, (uint32_t)n, true, rows, nv) != 0) { fprintf(stderr, "np=%d round %d\n", np, round); return 1; }
            if (n == np) { t_full += now_s() - t0; n_full += n; }
            for (int k = 0; k < n; k++) {
                const int i = idx[k];
                char what[96];
                snprintf(what, sizeof(what), "np=%d s%d step %d (batch %d, row %d)", np, i, done[i], n, k);
                rows_cmp++;
                const float *want = ref[i].dec + (size_t)done[i] * nv;
                if (!same_row(what, want, rows[k], nv, &maxd)) {
                    fails++;
                    if (argmax_row(want, nv) != argmax_row(rows[k], nv)) argmax_diff++;
                }
                done[i]++;
            }
        }
        const double tps = n_full ? n_full / t_full : 0.0;
        printf("%s np=%d: %d logits rows compared, %d not byte-identical (max abs diff %.6g, argmax differs in %d)\n",
               fails ? "FAIL" : "PASS", np, rows_cmp + np, fails, maxd, argmax_diff);
        printf("BATCH np=%d aggregate decode %.2f t/s over full-participation rounds (%d tokens), %.2fx alone (one process, "
               "stages serial: no pipeline overlap)\n", np, tps, n_full, alone_tps > 0 ? tps / alone_tps : 0.0);
        CHECK(fails == 0, "np=%d: %d rows differ", np, fails);
        for (int i = 0; i < np; i++) { p36_session_free(sb[i]); p36_session_free(sa[i]); }
    }
    uint64_t f1[P36_QWEN4_BATCH_HIST] = {0}, s1 = 0;
    p36_qwen4_stage_batch_stats(f1, P36_QWEN4_BATCH_HIST, &s1);
    printf("STATS batched stage forwards rows2=%llu rows3=%llu rows4=%llu, serial fallbacks %llu\n",
           (unsigned long long)(f1[2] - f0[2]), (unsigned long long)(f1[3] - f0[3]), (unsigned long long)(f1[4] - f0[4]),
           (unsigned long long)(s1 - s0));
    CHECK(f1[2] + f1[3] + f1[4] > f0[2] + f0[3] + f0[4], "the rows driver never ran (only the serial fallback was compared)");
    CHECK(s1 == s0, "%llu multi-row calls fell back to the serial path", (unsigned long long)(s1 - s0));
    for (int i = 0; i < N_PROMPT; i++) { free(ref[i].pre); free(ref[i].dec); }
    p36_tokens_free(&all);
    p36_engine_close(g_e[1]);
    p36_engine_close(g_e[0]);
    free(g_bnd); free(g_lg);
    printf(g_fail ? "RESULT FAIL (%d)\n" : "RESULT OK (%d failures)\n", g_fail);
    return g_fail ? 1 : 0;
}
