/* Bitwise gate for the Qwen4 batched decode.
 *
 *   P36_TEST_MODEL=<qwen4 dir> ./tests/test_qwen4_batched_decode [--np 2,3,4] [--steps 32]
 *
 * Env: P36_TEST_CORPUS (text, default tests/long_context_story_prompt.txt), P36_TEST_KV ("q8_0,q8_0" default;
 * any pair of f16/q8_0/q4_0), P36_TEST_PREFILL_CHUNK (engine prefill chunk, default engine).
 *
 * Reference: each of 4 prompts (256, 640, 1100 and 2030 tokens, different corpus offsets) prefilled and
 * decoded ALONE through p36_session_eval (his single-session path), greedy, `steps` tokens; every logits
 * row kept.  The 2030-token prompt crosses position 2048 during decode, so the QSA sparse select runs.
 * Batched arm, for each np: np fresh sessions, the same prefill (memcmp of the prefill logits), then the
 * reference tokens fed through p36_sessions_eval_batch (teacher forcing, so a mismatch cannot cascade into
 * different positions).  Rounds leave some sessions out on a fixed pattern, so batch composition, batch
 * size (1..np) and row order all change.  Every logits row is compared with memcmp against the reference
 * row of the same session and step; the first mismatch, max abs diff and argmax agreement are printed.
 * Timing: aggregate decode t/s of the full-participation rounds vs the alone decode (host wall clock, one
 * run, includes the per-row logits readback).
 * Run with P36_VK_SESSION_BATCH_LOG=1 to see "native=1" lines (the gate greps them).
 */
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

typedef struct {
    p36_tokens prompt;
    float *pre;     /* nv */
    float *dec;     /* steps * nv */
    int tok[MAX_STEPS];
} ref_t;

/* memcmp, then the first mismatch and max abs diff */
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

int main(int argc, char **argv) {
    const char *model = getenv("P36_TEST_MODEL");
    const char *corpus = getenv("P36_TEST_CORPUS");
    const char *kv = getenv("P36_TEST_KV");
    const char *np_list = "2,3,4";
    int steps = 32;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--np") && i + 1 < argc) np_list = argv[++i];
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
        else { fprintf(stderr, "usage: %s [--np 2,3,4] [--steps N]\n", argv[0]); return 2; }
    }
    if (!model) { fprintf(stderr, "set P36_TEST_MODEL\n"); return 2; }
    if (steps < 1 || steps > MAX_STEPS) { fprintf(stderr, "--steps 1..%d\n", MAX_STEPS); return 2; }
    if (!corpus) corpus = "tests/long_context_story_prompt.txt";
    if (!kv) kv = "q8_0,q8_0";

    p36_engine_options opt = {0};
    opt.model_path = model;
    opt.backend = P36_BACKEND_VULKAN;
    opt.context_size = CTX;
    opt.session_count = N_PROMPT;
    const char *ch = getenv("P36_TEST_PREFILL_CHUNK");
    opt.prefill_chunk = ch ? (uint32_t)atoi(ch) : 0u;
    opt.mtp_draft_tokens = 1;   /* as p36-server --batched-session: no MTP */
    {
        char kbuf[16] = {0}, vbuf[16] = {0};
        const char *comma = strchr(kv, ',');
        if (!comma || (size_t)(comma - kv) >= sizeof(kbuf) || strlen(comma + 1) >= sizeof(vbuf)) {
            fprintf(stderr, "P36_TEST_KV must be K,V\n");
            return 2;
        }
        memcpy(kbuf, kv, (size_t)(comma - kv));
        strcpy(vbuf, comma + 1);
        if (!p36_parse_kv_cache_type(kbuf, &opt.cache_type_k) || !p36_parse_kv_cache_type(vbuf, &opt.cache_type_v)) {
            fprintf(stderr, "bad KV types %s\n", kv);
            return 2;
        }
    }
    p36_engine *e = NULL;
    if (p36_engine_open(&e, &opt) != 0 || !e) { fprintf(stderr, "engine open failed\n"); return 1; }
    printf("model %s, KV %s, ctx %d, prefill chunk %u, steps %d, np %s\n",
           model, kv, CTX, p36_engine_prefill_chunk(e), steps, np_list);

    char *text = read_file(corpus);
    if (!text) { fprintf(stderr, "cannot read %s\n", corpus); return 1; }
    p36_tokens all = {0};
    p36_tokenize_text(e, text, &all);
    free(text);
    if (all.len < g_off[N_PROMPT - 1] + g_len[N_PROMPT - 1]) {
        fprintf(stderr, "corpus has %d tokens, need %d\n", all.len, g_off[N_PROMPT - 1] + g_len[N_PROMPT - 1]);
        return 1;
    }

    int nv = 0;
    char err[256] = {0};
    ref_t ref[N_PROMPT];
    double t_alone = 0.0;
    int n_alone = 0;
    for (int i = 0; i < N_PROMPT; i++) {
        ref[i].prompt.v = all.v + g_off[i];
        ref[i].prompt.len = g_len[i];
        ref[i].prompt.cap = g_len[i];
        p36_session *s = NULL;
        if (p36_session_create(&s, e, CTX) != 0 || p36_session_sync(s, &ref[i].prompt, err, sizeof(err)) != 0) {
            fprintf(stderr, "reference %d prefill failed: %s\n", i, err);
            return 1;
        }
        const float *lg = p36_session_logits(s, &nv);
        if (!lg) { fprintf(stderr, "no logits\n"); return 1; }
        ref[i].pre = malloc((size_t)nv * sizeof(float));
        ref[i].dec = malloc((size_t)steps * nv * sizeof(float));
        memcpy(ref[i].pre, lg, (size_t)nv * sizeof(float));
        const float *last = ref[i].pre;
        for (int t = 0; t < steps; t++) {
            ref[i].tok[t] = argmax_row(last, nv);
            double t0 = now_s();
            if (p36_session_eval(s, ref[i].tok[t], err, sizeof(err)) != 0) {
                fprintf(stderr, "reference %d decode %d: %s\n", i, t, err);
                return 1;
            }
            lg = p36_session_logits(s, &nv);
            t_alone += now_s() - t0;
            n_alone++;
            memcpy(ref[i].dec + (size_t)t * nv, lg, (size_t)nv * sizeof(float));
            last = ref[i].dec + (size_t)t * nv;
        }
        printf("  reference %d: prompt %d tokens at offset %d, first decode token %d\n",
               i, g_len[i], g_off[i], ref[i].tok[0]);
        p36_session_free(s);
    }
    const double alone_tps = n_alone / t_alone;
    printf("ALONE decode %.2f t/s (%d tokens, host wall clock incl. logits readback)\n", alone_tps, n_alone);

    for (const char *p = np_list; *p; ) {
        int np = atoi(p);
        while (*p && *p != ',') p++;
        if (*p == ',') p++;
        if (np < 1 || np > N_PROMPT) { fprintf(stderr, "np %d out of range\n", np); return 2; }
        p36_session *s[N_PROMPT] = {0};
        int done[N_PROMPT] = {0};
        int fails = 0, argmax_diff = 0, rows_cmp = 0;
        double maxd = 0.0;
        for (int i = 0; i < np; i++) {
            if (p36_session_create(&s[i], e, CTX) != 0 || p36_session_sync(s[i], &ref[i].prompt, err, sizeof(err)) != 0) {
                fprintf(stderr, "np=%d session %d prefill failed: %s\n", np, i, err);
                return 1;
            }
            char what[64];
            snprintf(what, sizeof(what), "np=%d s%d prefill", np, i);
            if (!same_row(what, ref[i].pre, p36_session_logits(s[i], &nv), nv, &maxd)) fails++;
        }
        double t_full = 0.0;
        int n_full = 0;
        for (int round = 0; ; round++) {
            p36_decode_item items[N_PROMPT];
            int idx[N_PROMPT];
            int n = 0;
            for (int i = 0; i < np; i++) {
                if (done[i] >= steps) continue;
                if (!include_row(round, i) && round < 4 * steps) continue;
                idx[n] = i;
                items[n].session = s[i];
                items[n].token = ref[i].tok[done[i]];
                n++;
            }
            bool any_left = false;
            for (int i = 0; i < np; i++) any_left = any_left || done[i] < steps;
            if (!any_left) break;
            if (n == 0) continue;
            /* reverse the row order on odd rounds: row index must not matter */
            if (round & 1) {
                for (int a = 0, b = n - 1; a < b; a++, b--) {
                    p36_decode_item ti = items[a]; items[a] = items[b]; items[b] = ti;
                    int tx = idx[a]; idx[a] = idx[b]; idx[b] = tx;
                }
            }
            double t0 = now_s();
            if (p36_sessions_eval_batch(items, n, err, sizeof(err)) != 0) {
                fprintf(stderr, "np=%d round %d batch of %d failed: %s\n", np, round, n, err);
                return 1;
            }
            const float *rows[N_PROMPT];
            for (int k = 0; k < n; k++) rows[k] = p36_session_logits(s[idx[k]], &nv);
            if (n == np) { t_full += now_s() - t0; n_full += n; }
            for (int k = 0; k < n; k++) {
                const int i = idx[k];
                const float *want = ref[i].dec + (size_t)done[i] * nv;
                char what[96];
                snprintf(what, sizeof(what), "np=%d s%d step %d (batch %d, row %d)", np, i, done[i], n, k);
                rows_cmp++;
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
        printf("BATCH np=%d aggregate decode %.2f t/s over full-participation rounds (%d tokens), %.2fx alone\n",
               np, tps, n_full, alone_tps > 0 ? tps / alone_tps : 0.0);
        CHECK(fails == 0, "np=%d: %d rows differ", np, fails);
        for (int i = 0; i < np; i++) p36_session_free(s[i]);
    }
    for (int i = 0; i < N_PROMPT; i++) { free(ref[i].pre); free(ref[i].dec); }
    p36_tokens_free(&all);
    p36_engine_close(e);
    printf(g_fail ? "RESULT FAIL (%d)\n" : "RESULT OK (%d failures)\n", g_fail);
    return g_fail ? 1 : 0;
}
