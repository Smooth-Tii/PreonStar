/* Our layers against the original program, on real weights. Needs a GPU and the small file of scripts/exp/qfn_cut.py.
 *
 *   qfn_layers CUT.gguf FILE.ref...      the .ref files come from tests/exp/qfn_reference.cpp, made by the original on the CPU
 *
 * For each layer: the 4 streams behind it, for the last rows of the prompt and for the single steps. Then the logits. Printed is the
 * error against the size of the numbers (root of the mean square of both), the worst row counts. Exit 0: all below the limit. */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "p36.h"
#include "p36x.h"

/* Rounding only: fp16 inputs of the K-quant products, and K and V in Q8_0, which the original rotates in front of that. Measured: 0.0004,
 * and 0.003 behind the layer with attention. */
#define LIMIT_ROWS 0.006
#define LIMIT_LOGITS 0.015

typedef struct { int32_t magic, n, single, kept, layers, width, vocab; } ref_head;

static void die(const char *what) { fprintf(stderr, "qfn_layers: %s\n", what); exit(2); }
static double error_of(const float *a, const float *want, size_t n) {
    double d = 0.0, w = 0.0;
    for (size_t i = 0; i < n; i++) { const double e = (double)a[i] - (double)want[i]; d += e * e; w += (double)want[i] * (double)want[i]; }
    return isfinite(d) && w > 0.0 ? sqrt(d / w) : INFINITY;
}
static int best_of(const float *v, int n) { int b = 0; for (int i = 1; i < n; i++) if (v[i] > v[b]) b = i; return b; }

/* The prompt in one call, then the single steps, through layers [0,k). rows: all of them. */
static void run(p36_engine *e, p36_session **s, const ref_head *h, const int *tok, uint32_t k, float *rows) {
    if (p36_session_create(s, e, 4096) != 0) die("no session");
    for (int at = 0, n = h->n; at < h->n + h->single; at += n, n = 1)
        if (p36_qwen_stage_forward(*s, tok + at, (uint32_t)n, (uint32_t)at, 0u, k, NULL, rows + (size_t)at * (size_t)h->width, false) != 0) die("the layers failed");
}

static bool compare(p36_engine *e, const char *path) {
    ref_head h;
    FILE *f = fopen(path, "rb");
    if (!f || fread(&h, sizeof(h), 1, f) != 1 || h.magic != 0x524e4651 || h.width != p36_engine_stage_width(e) || h.layers != p36_engine_n_layer(e) ||
        h.vocab != p36_engine_vocab_size(e) || h.n < 8 || h.kept <= h.single || h.n + h.single > 4096) die("the .ref file does not fit");
    const size_t all = (size_t)(h.n + h.single), width = (size_t)h.width, vocab = (size_t)h.vocab, one = (size_t)h.layers * width + vocab;
    int *tok = malloc(all * sizeof(int));
    float *want = malloc((size_t)h.kept * one * sizeof(float)), *rows = malloc(all * width * sizeof(float)), *logits = malloc(vocab * sizeof(float));
    if (!tok || !want || !rows || !logits) die("out of memory");
    if (fread(tok, sizeof(int), all, f) != all || fread(want, sizeof(float), (size_t)h.kept * one, f) != (size_t)h.kept * one) die("the .ref file is too short");
    fclose(f);
    printf("%s: %d tokens and %d single steps\n", path, h.n, h.single);
    bool ok = true;
    p36_session *s = NULL;
    const size_t first = all - (size_t)h.kept;
    for (int k = 1; k <= h.layers; k++) {
        double prompt = 0.0, single = 0.0;
        if (s) p36_session_free(s);
        run(e, &s, &h, tok, (uint32_t)k, rows);
        for (int r = 0; r < h.kept; r++) {
            const double d = error_of(rows + (first + (size_t)r) * width, want + (size_t)r * one + (size_t)(k - 1) * width, width);
            double *const m = r < h.kept - h.single ? &prompt : &single;
            if (d > *m) *m = d;
        }
        const bool good = prompt < LIMIT_ROWS && single < LIMIT_ROWS;
        printf("  behind layer %d: prompt %.6f, single %.6f%s\n", k - 1, prompt, single, good ? "" : "   TOO LARGE");
        ok = ok && good;
    }
    double worst = 0.0;
    int same = 0;
    for (int r = 0; r < h.kept; r++) {
        const float *w = want + (size_t)r * one + (size_t)h.layers * width;
        if (p36_qwen_head_forward(s, rows + (first + (size_t)r) * width, 1u, logits) != 0) die("the head failed");
        const double d = error_of(logits, w, vocab);
        if (d > worst) worst = d;
        same += best_of(logits, h.vocab) == best_of(w, h.vocab);
    }
    printf("  logits: %.6f, the same best token in %d of %d rows%s\n", worst, same, h.kept, worst < LIMIT_LOGITS ? "" : "   TOO LARGE");
    p36_session_free(s);
    free(tok); free(want); free(rows); free(logits);
    return ok && worst < LIMIT_LOGITS;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: qfn_layers CUT.gguf FILE.ref...\n"); return 2; }
    p36_engine_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.model_path = argv[1];
    opt.backend = P36_BACKEND_VULKAN;
    opt.context_size = 4096;
    opt.stage_il_end = UINT32_MAX;
    opt.stage_keep_head = true;
    p36_engine *e = NULL;
    if (p36_engine_open(&e, &opt) != 0) return 2;
    bool ok = true;
    for (int i = 2; i < argc; i++) ok = compare(e, argv[i]) && ok;
    p36_engine_close(e);
    printf(ok ? "qfn_layers: OK\n" : "qfn_layers: FAILED\n");
    return ok ? 0 : 1;
}
