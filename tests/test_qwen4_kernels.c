/* Qwen4 (qwen4exp) kernel tests: every GPU kernel in src/vulkan/vk_15_qwen4.inc
 * and the sigmoid build of the recurrent norm gate, checked against a CPU
 * reference written straight from the model math (double accumulation).
 * The PLE conv is also checked for chunking: one batch, token by token, and
 * 64 + 6 must all match the sequential reference, carried state included. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "../p36.h"
#include "../p36_gpu.h"
#include "../p36_cli_args.h"

#define EMBD 2048u
#define HC 4u
#define HCD (HC * EMBD)
#define HIST 9u
#define DIL 3u
#define EPS 1e-6f

static uint32_t rng = 0x9e3779b9u;
static float frand(float scale) {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return ((float)(rng & 0xFFFFu) / 32768.0f - 1.0f) * scale;
}
static float *rand_vec(size_t n, float scale, float bias) {
    float *v = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) v[i] = bias + frand(scale);
    return v;
}
static double sigm(double v) { return 1.0 / (1.0 + exp(-v)); }
static float bf16_round(float f, uint16_t *out) {
    uint32_t u; memcpy(&u, &f, 4);
    uint16_t h = (uint16_t)(u >> 16);   /* truncation is fine: the test uses h on both sides */
    *out = h; u = (uint32_t)h << 16; memcpy(&f, &u, 4); return f;
}

static p36_gpu_tensor *up(const float *v, size_t n) {
    p36_gpu_tensor *t = p36_gpu_tensor_alloc(n * sizeof(float));
    if (!t || !p36_gpu_tensor_write(t, 0, v, n * sizeof(float))) { fprintf(stderr, "upload failed\n"); exit(1); }
    return t;
}
static float *down(const p36_gpu_tensor *t, size_t n) {
    float *v = malloc(n * sizeof(float));
    p36_gpu_synchronize();
    if (!p36_gpu_tensor_read(t, 0, v, n * sizeof(float))) { fprintf(stderr, "readback failed\n"); exit(1); }
    return v;
}
static int check(const char *name, const float *got, const double *ref, size_t n, double tol) {
    double max_err = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < n; i++) {
        double e = fabs((double)got[i] - ref[i]);
        if (!(e <= max_err)) max_err = e;   /* catches NaN */
        if (fabs(ref[i]) > max_ref) max_ref = fabs(ref[i]);
    }
    double rel = max_err / (max_ref + 1e-12);
    int ok = rel <= tol;
    printf("%-34s n=%-8zu max_abs=%.3e rel=%.3e %s\n", name, n, max_err, rel, ok ? "OK" : "FAIL");
    return ok;
}

/* ---- CPU references ---- */
static void ref_hc_norm(double *y, const float *x, const float *g, uint32_t n_tok) {
    for (uint32_t t = 0; t < n_tok; t++)
        for (uint32_t s = 0; s < HC; s++) {
            const float *xs = x + ((size_t)t * HC + s) * EMBD;
            double ss = 0; for (uint32_t i = 0; i < EMBD; i++) ss += (double)xs[i] * xs[i];
            double r = 1.0 / sqrt(ss / EMBD + EPS);
            for (uint32_t i = 0; i < EMBD; i++) y[((size_t)t * HC + s) * EMBD + i] = xs[i] * r * g[s * EMBD + i];
        }
}

static int test_hc(uint32_t n_tok, const float *gamma) {
    int ok = 1;
    size_t nw = (size_t)n_tok * HCD;
    float *x = rand_vec(nw, 2.0f, 0.0f), *gate = rand_vec(nw, 3.0f, 0.0f);
    float *li = rand_vec((size_t)n_tok * 260u, 4.0f, 0.0f), *b = rand_vec((size_t)n_tok * EMBD, 1.0f, 0.0f);
    double *ref = malloc(nw * sizeof(double));
    char nm[64];

    p36_gpu_tensor *gx = up(x, nw), *gxn = p36_gpu_tensor_alloc(nw * 4);
    ok &= p36_gpu_qwen4_hc_norm_tensor(gxn, gx, gamma, HCD * sizeof(float), 0, n_tok, EPS);
    float *got = down(gxn, nw);
    ref_hc_norm(ref, x, gamma, n_tok);
    snprintf(nm, sizeof nm, "hc_norm n_tok=%u", n_tok);
    ok &= check(nm, got, ref, nw, 1e-5);

    /* lo/inject from a 260-wide and a 256-wide (head mixer) input */
    for (uint32_t ld = 256u; ld <= 260u; ld += 4u) {
        p36_gpu_tensor *gli = up(li, (size_t)n_tok * ld), *glo = p36_gpu_tensor_alloc((size_t)n_tok * 256u * 4u);
        p36_gpu_tensor *ginj = p36_gpu_tensor_alloc((size_t)n_tok * 4u * 4u);
        ok &= p36_gpu_qwen4_hc_lo_tensor(glo, ld == 260u ? ginj : NULL, gli, ld, n_tok);
        float *glov = down(glo, (size_t)n_tok * 256u);
        double *rl = malloc((size_t)n_tok * 256u * sizeof(double));
        for (uint32_t t = 0; t < n_tok; t++)
            for (uint32_t j = 0; j < 256u; j++) { double a = li[t * ld + j] * 0.25; rl[t * 256u + j] = a * sigm(a); }
        snprintf(nm, sizeof nm, "hc_lo ld=%u n_tok=%u", ld, n_tok);
        ok &= check(nm, glov, rl, (size_t)n_tok * 256u, 1e-5);
        if (ld == 260u) {
            float *gi = down(ginj, (size_t)n_tok * 4u);
            double ri[4 * 64];
            for (uint32_t t = 0; t < n_tok; t++) for (uint32_t s = 0; s < 4u; s++) ri[t * 4 + s] = li[t * ld + 256u + s] * 0.25;
            snprintf(nm, sizeof nm, "hc_inject n_tok=%u", n_tok);
            ok &= check(nm, gi, ri, (size_t)n_tok * 4u, 1e-6);
            free(gi);
        }
        free(glov); free(rl);
        p36_gpu_tensor_free(gli); p36_gpu_tensor_free(glo); p36_gpu_tensor_free(ginj);
    }

    /* gated mean of the streams */
    p36_gpu_tensor *gg = up(gate, nw), *gm = p36_gpu_tensor_alloc((size_t)n_tok * EMBD * 4u);
    ok &= p36_gpu_qwen4_hc_mean_tensor(gm, gxn, gg, n_tok);
    float *gmv = down(gm, (size_t)n_tok * EMBD);
    double *rm = malloc((size_t)n_tok * EMBD * sizeof(double));
    for (uint32_t t = 0; t < n_tok; t++)
        for (uint32_t i = 0; i < EMBD; i++) {
            double a = 0;
            for (uint32_t s = 0; s < HC; s++) a += (double)got[((size_t)t * HC + s) * EMBD + i] * sigm(gate[((size_t)t * HC + s) * EMBD + i]);
            rm[(size_t)t * EMBD + i] = 0.25 * a;
        }
    snprintf(nm, sizeof nm, "hc_mean n_tok=%u", n_tok);
    ok &= check(nm, gmv, rm, (size_t)n_tok * EMBD, 1e-5);

    /* combine onto x, then init (inject NULL) */
    float inj[4 * 64];
    for (uint32_t i = 0; i < n_tok * 4u; i++) inj[i] = frand(3.0f);
    p36_gpu_tensor *gb = up(b, (size_t)n_tok * EMBD), *gi = up(inj, (size_t)n_tok * 4u);
    ok &= p36_gpu_qwen4_hc_combine_tensor(gx, gb, gi, n_tok);
    float *gc = down(gx, nw);
    for (uint32_t t = 0; t < n_tok; t++)
        for (uint32_t s = 0; s < HC; s++)
            for (uint32_t i = 0; i < EMBD; i++) {
                size_t k = ((size_t)t * HC + s) * EMBD + i;
                ref[k] = (double)x[k] + (double)b[(size_t)t * EMBD + i] * 2.0 * sigm(inj[t * 4 + s]);
            }
    snprintf(nm, sizeof nm, "hc_combine n_tok=%u", n_tok);
    ok &= check(nm, gc, ref, nw, 1e-5);
    ok &= p36_gpu_qwen4_hc_combine_tensor(gx, gb, NULL, n_tok);
    float *gin = down(gx, nw);
    for (uint32_t t = 0; t < n_tok; t++)
        for (uint32_t s = 0; s < HC; s++)
            for (uint32_t i = 0; i < EMBD; i++) ref[((size_t)t * HC + s) * EMBD + i] = b[(size_t)t * EMBD + i];
    snprintf(nm, sizeof nm, "hc_init n_tok=%u", n_tok);
    ok &= check(nm, gin, ref, nw, 0.0);

    free(x); free(gate); free(li); free(b); free(ref); free(got); free(gmv); free(rm); free(gc); free(gin);
    p36_gpu_tensor_free(gx); p36_gpu_tensor_free(gxn); p36_gpu_tensor_free(gg); p36_gpu_tensor_free(gm);
    p36_gpu_tensor_free(gb); p36_gpu_tensor_free(gi);
    return ok;
}

/* ---- PLE ---- */
typedef struct {
    float *nk, *nq, *nc;          /* [8192] each */
    float w[HCD * 4];             /* bf16-rounded conv weights, [c][k] */
    uint16_t wbf[HCD * 4];
    unsigned char *map;           /* nk | nq | nc | wbf */
    uint64_t map_size, off_nk, off_nq, off_nc, off_w;
} ple_weights;

/* Sequential CPU reference over n tokens, x updated in place, hist[9][8192] carried. */
static void ref_ple(double *x, const float *key, const float *value, const ple_weights *pw,
                    double *hist, uint32_t n) {
    double *cn = malloc(HCD * sizeof(double)), *gated = malloc(HCD * sizeof(double));
    for (uint32_t t = 0; t < n; t++) {
        for (uint32_t s = 0; s < HC; s++) {
            const float *k = key + (size_t)t * HCD + s * EMBD;
            double *xs = x + (size_t)t * HCD + s * EMBD;
            double sk = 0, sq = 0, d = 0, sg = 0;
            for (uint32_t i = 0; i < EMBD; i++) { sk += (double)k[i] * k[i]; sq += xs[i] * xs[i]; }
            double rk = 1.0 / sqrt(sk / EMBD + EPS), rq = 1.0 / sqrt(sq / EMBD + EPS);
            for (uint32_t i = 0; i < EMBD; i++) d += (k[i] * rk * pw->nk[s * EMBD + i]) * (xs[i] * rq * pw->nq[s * EMBD + i]);
            d /= sqrt((double)EMBD);
            double mag = sqrt(fmax(fabs(d), 1e-6));
            double sgn = d > 0 ? 1.0 : (d < 0 ? -1.0 : 0.0);   /* ggml_sgn(0) == 0 */
            double g = sigm(sgn * mag);
            for (uint32_t i = 0; i < EMBD; i++) { gated[s * EMBD + i] = value[(size_t)t * EMBD + i] * g; sg += gated[s * EMBD + i] * gated[s * EMBD + i]; }
            double rg = 1.0 / sqrt(sg / EMBD + EPS);
            for (uint32_t i = 0; i < EMBD; i++) cn[s * EMBD + i] = gated[s * EMBD + i] * rg * pw->nc[s * EMBD + i];
        }
        /* window rows: hist[0..8] are t-9..t-1, cn is t */
        for (uint32_t c = 0; c < HCD; c++) {
            double acc = 0;
            for (uint32_t k = 0; k < 4u; k++) {
                uint32_t back = (3u - k) * DIL;
                double v = back == 0 ? cn[c] : hist[(size_t)(HIST - back) * HCD + c];
                acc += pw->w[c * 4 + k] * v;
            }
            x[(size_t)t * HCD + c] += gated[c] + acc * sigm(acc);
        }
        memmove(hist, hist + HCD, (size_t)(HIST - 1) * HCD * sizeof(double));
        memcpy(hist + (size_t)(HIST - 1) * HCD, cn, HCD * sizeof(double));
    }
    free(cn); free(gated);
}

static int test_ple(const ple_weights *pw) {
    const uint32_t N = 70;
    int ok = 1;
    float *x0 = rand_vec((size_t)N * HCD, 2.0f, 0.0f), *key = rand_vec((size_t)N * HCD, 2.0f, 0.0f);
    float *value = rand_vec((size_t)N * EMBD, 1.0f, 0.0f);
    /* reference */
    double *rx = malloc((size_t)N * HCD * sizeof(double)), *rh = calloc((size_t)HIST * HCD, sizeof(double));
    for (size_t i = 0; i < (size_t)N * HCD; i++) rx[i] = x0[i];
    ref_ple(rx, key, value, pw, rh, N);

    const uint32_t chunks[3][3] = { { 70, 0, 0 }, { 1, 0, 0 }, { 64, 6, 0 } };
    const char *names[3] = { "ple one batch of 70", "ple 70 x 1 token", "ple chunked 64 + 6" };
    for (int mode = 0; mode < 3; mode++) {
        p36_gpu_tensor *gx = up(x0, (size_t)N * HCD), *gk = up(key, (size_t)N * HCD), *gv = up(value, (size_t)N * EMBD);
        p36_gpu_tensor *gated = p36_gpu_tensor_alloc((size_t)N * HCD * 4u);
        p36_gpu_tensor *seq = p36_gpu_tensor_alloc((size_t)(HIST + N) * HCD * 4u);
        p36_gpu_tensor *state = p36_gpu_tensor_alloc((size_t)HIST * HCD * 4u);   /* zero-initialised */
        uint32_t t = 0;
        while (t < N) {
            uint32_t n = mode == 1 ? 1u : (t == 0 ? chunks[mode][0] : chunks[mode][1]);
            if (n == 0 || t + n > N) n = N - t;
            p36_gpu_tensor *vx = p36_gpu_tensor_view(gx, (uint64_t)t * HCD * 4u, (uint64_t)n * HCD * 4u);
            p36_gpu_tensor *vk = p36_gpu_tensor_view(gk, (uint64_t)t * HCD * 4u, (uint64_t)n * HCD * 4u);
            p36_gpu_tensor *vv = p36_gpu_tensor_view(gv, (uint64_t)t * EMBD * 4u, (uint64_t)n * EMBD * 4u);
            ok &= p36_gpu_qwen4_ple_tensor(vx, vk, vv, gated, seq, state, pw->map, pw->map_size,
                                           pw->off_nk, pw->off_nq, pw->off_nc, pw->off_w, n, EPS);
            p36_gpu_tensor_free(vx); p36_gpu_tensor_free(vk); p36_gpu_tensor_free(vv);
            t += n;
        }
        float *gotx = down(gx, (size_t)N * HCD), *goth = down(state, (size_t)HIST * HCD);
        ok &= check(names[mode], gotx, rx, (size_t)N * HCD, 1e-4);
        char nm[64]; snprintf(nm, sizeof nm, "  carried conv state");
        ok &= check(nm, goth, rh, (size_t)HIST * HCD, 1e-4);
        free(gotx); free(goth);
        p36_gpu_tensor_free(gx); p36_gpu_tensor_free(gk); p36_gpu_tensor_free(gv);
        p36_gpu_tensor_free(gated); p36_gpu_tensor_free(seq); p36_gpu_tensor_free(state);
    }
    free(x0); free(key); free(value); free(rx); free(rh);
    return ok;
}

static int test_gates(void) {
    int ok = 1;
    const uint32_t rows = 64;   /* rows of 128 (one GDN v-head each), even for the q8_k path */
    const size_t n = (size_t)rows * 128u;
    float *st = rand_vec(n, 2.0f, 0.0f), *z = rand_vec(n, 4.0f, 0.0f), *w = rand_vec(128, 0.5f, 1.0f);
    double *ref = malloc(n * sizeof(double));
    for (uint32_t r = 0; r < rows; r++) {
        double ss = 0; for (uint32_t i = 0; i < 128u; i++) ss += (double)st[r * 128 + i] * st[r * 128 + i];
        double sc = 1.0 / sqrt(ss / 128.0 + EPS);
        for (uint32_t i = 0; i < 128u; i++) ref[r * 128 + i] = st[r * 128 + i] * sc * w[i] * sigm(z[r * 128 + i]);
    }
    p36_gpu_set_recurrent_gate_sigmoid(1);
    p36_gpu_tensor *gs = up(st, n), *gz = up(z, n);
    int ran = p36_gpu_recurrent_norm_gate_tensor(gs, gz, w, 128 * sizeof(float), 0, 128, rows, EPS);
    if (ran) { float *g = down(gs, n); ok &= check("recurrent_norm_gate sigmoid", g, ref, n, 1e-5); free(g); }
    else printf("recurrent_norm_gate sigmoid             skipped (fused path disabled in this build)\n");
    p36_gpu_tensor *gs2 = up(st, n);
    p36_gpu_tensor *q8 = p36_gpu_tensor_alloc((size_t)rows / 2u * 292u + 4096u);
    ran = p36_gpu_recurrent_norm_gate_q8_k_tensor(gs2, q8, gz, w, 128 * sizeof(float), 0, rows, EPS);
    if (ran) { float *g = down(gs2, n); ok &= check("recurrent_norm_gate_q8_k sigmoid", g, ref, n, 1e-5); free(g); }
    else printf("recurrent_norm_gate_q8_k sigmoid         skipped (disabled by env/quality)\n");
    p36_gpu_set_recurrent_gate_sigmoid(0);
    /* the default build must still be SiLU */
    p36_gpu_tensor *gs3 = up(st, n);
    if (p36_gpu_recurrent_norm_gate_tensor(gs3, gz, w, 128 * sizeof(float), 0, 128, rows, EPS)) {
        for (size_t i = 0; i < n; i++) ref[i] = ref[i] / sigm(z[i]) * z[i] * sigm(z[i]);
        float *g = down(gs3, n); ok &= check("recurrent_norm_gate default=silu", g, ref, n, 1e-5); free(g);
    }
    /* unfused fallback */
    p36_gpu_tensor *gy = p36_gpu_tensor_alloc(n * 4u);
    ok &= p36_gpu_qwen4_sigmoid_mul_tensor(gy, gs2 /* any x */, gz, (uint32_t)n);
    float *xv = down(gs2, n), *yv = down(gy, n);
    for (size_t i = 0; i < n; i++) ref[i] = (double)xv[i] * sigm(z[i]);
    ok &= check("sigmoid_mul", yv, ref, n, 1e-6);
    free(xv); free(yv); free(st); free(z); free(w); free(ref);
    p36_gpu_tensor_free(gs); p36_gpu_tensor_free(gz); p36_gpu_tensor_free(gs2); p36_gpu_tensor_free(gs3);
    p36_gpu_tensor_free(q8); p36_gpu_tensor_free(gy);
    return ok;
}

/* QSA indexer: pooled keys (mean of 4 rows -> RMSNorm -> RoPE at the block's first row ->
 * Q8) and indexer Q (RMSNorm -> RoPE at the token).  RoPE is llama.cpp's interleaved
 * M-RoPE (ggml imrope, sections 11/11/10 over t/h/w, n_rot 64 of 128, theta 1e7); a text
 * row has t = h = w.  pos0 = 4k + 2, so block k's first two rows come from the last chunk. */
static void ref_norm_rope(double *y, const float *x, const float *w, const uint32_t p[3]) {
    double ss = 0;
    for (int d = 0; d < 128; d++) ss += (double)x[d] * x[d];
    const double inv = 1.0 / sqrt(ss / 128.0 + EPS);
    for (int d = 0; d < 128; d++) y[d] = x[d] * inv * w[d];
    for (int i = 0; i < 32; i++) {
        const int s = i % 32;
        const uint32_t pos = (s % 3 == 1 && s < 33) ? p[1] : (s % 3 == 2 && s < 30) ? p[2] : p[0];
        const double th = pos * pow(1e7, -2.0 * i / 64.0);
        const double x0 = y[i], x1 = y[i + 32];
        y[i] = x0 * cos(th) - x1 * sin(th);
        y[i + 32] = x0 * sin(th) + x1 * cos(th);
    }
}

static int test_qsa_qrope(int mode) {
    const uint32_t pos0 = 5002, N = 13, b0 = pos0 / 4, b_end = (pos0 + N) / 4;
    static const char *names[3] = { "qsa_pool_qrope text", "qsa_pool_qrope shifted text", "qsa_pool_qrope image rows" };
    float *q = rand_vec((size_t)N * 512, 2.0f, 0.0f), *k = rand_vec((size_t)N * 128, 2.0f, 0.0f);
    float *tail = rand_vec(4 * 128, 2.0f, 0.0f);
    /* one map for every mode: the GPU caches model weights by host address */
    static float map[256];
    float *qn = map, *kn = map + 128;
    if (mode == 0) for (int d = 0; d < 128; d++) { qn[d] = 1.0f + frand(0.5f); kn[d] = 1.0f + frand(0.5f); }
    /* positions of rows 4 * b0 .. pos0 + N - 1 */
    uint32_t rp[16][3], mpos[13 * 3];
    for (uint32_t r = 4 * b0; r < pos0 + N; r++) {
        uint32_t *o = rp[r - 4 * b0];
        if (mode == 0) o[0] = o[1] = o[2] = r;
        else if (r < pos0) { o[0] = 3000 + r % 7; o[1] = 3010 + r % 5; o[2] = 3020 + r % 3; }   /* image rows of the last chunk */
        else if (mode == 1) o[0] = o[1] = o[2] = r - 1700;
        else { const uint32_t i = r - pos0 + 40; o[0] = 3100; o[1] = 3100 + i / 9; o[2] = 3100 + i % 9; }
        if (r >= pos0) memcpy(mpos + 3 * (r - pos0), o, sizeof(uint32_t) * 3);
    }
    p36_qsa_rope rope = { .rope_pos0 = pos0 - 1700, .mpos = mode == 2 ? mpos : NULL };
    for (uint32_t r = 4 * b0; r < pos0; r++) memcpy(rope.pre + 3 * (r - 4 * b0), rp[r - 4 * b0], sizeof(uint32_t) * 3);

    p36_gpu_tensor *gq = up(q, (size_t)N * 512), *gk = up(k, (size_t)N * 128);
    float *tail_slots = calloc(4 * 128, sizeof(float));
    for (uint32_t r = 4 * b0; r < pos0; r++) memcpy(tail_slots + (r & 3) * 128, tail + (r & 3) * 128, 128 * sizeof(float));
    p36_gpu_tensor *gt = up(tail_slots, 4 * 128);
    p36_gpu_tensor *kq8 = p36_gpu_tensor_alloc((size_t)b_end * 128), *ksc = p36_gpu_tensor_alloc((size_t)b_end * 4);
    p36_gpu_tensor *qo = p36_gpu_tensor_alloc((size_t)N * 512 * 4);
    int ok = p36_gpu_qsa_pool_qrope_tensor(qo, gt, kq8, ksc, gq, gk, map, 2 * 128 * sizeof(float), 0, 128 * sizeof(float),
                                           pos0, N, 512, 128, 0, 1, EPS, mode ? &rope : NULL);
    if (!ok) { printf("%-34s dispatch failed FAIL\n", names[mode]); return 0; }

    double *rq = malloc((size_t)N * 512 * sizeof(double));
    for (uint32_t t = 0; t < N; t++)
        for (int h = 0; h < 4; h++) ref_norm_rope(rq + ((size_t)t * 4 + h) * 128, q + (size_t)t * 512 + h * 128, qn, rp[pos0 + t - 4 * b0]);
    float *gotq = down(qo, (size_t)N * 512);
    ok &= check(names[mode], gotq, rq, (size_t)N * 512, 1e-3);   /* fp32 theta at row ~5000 */

    const uint32_t nb = b_end - b0;
    double *rk = malloc((size_t)nb * 128 * sizeof(double));
    for (uint32_t b = b0; b < b_end; b++) {
        float mean[128];
        for (int d = 0; d < 128; d++) {
            double s = 0;
            for (uint32_t r = 4 * b; r < 4 * b + 4; r++) s += r < pos0 ? tail[(r & 3) * 128 + d] : k[(size_t)(r - pos0) * 128 + d];
            mean[d] = (float)(s * 0.25);
        }
        ref_norm_rope(rk + (size_t)(b - b0) * 128, mean, kn, rp[4 * b - 4 * b0]);
    }
    int8_t *q8 = malloc((size_t)b_end * 128); float *sc = malloc((size_t)b_end * 4), *gotk = malloc((size_t)nb * 128 * 4);
    p36_gpu_synchronize();
    p36_gpu_tensor_read(kq8, 0, q8, (size_t)b_end * 128); p36_gpu_tensor_read(ksc, 0, sc, (size_t)b_end * 4);
    for (uint32_t b = b0; b < b_end; b++)
        for (int d = 0; d < 128; d++) gotk[(b - b0) * 128 + d] = q8[(size_t)b * 128 + d] * sc[b];
    char nm[64]; snprintf(nm, sizeof nm, "  pooled keys (Q8)");
    ok &= check(nm, gotk, rk, (size_t)nb * 128, 1e-2);
    free(q); free(k); free(tail); free(tail_slots); free(rq); free(rk); free(gotq); free(q8); free(sc); free(gotk);
    p36_gpu_tensor_free(gq); p36_gpu_tensor_free(gk); p36_gpu_tensor_free(gt);
    p36_gpu_tensor_free(kq8); p36_gpu_tensor_free(ksc); p36_gpu_tensor_free(qo);
    return ok;
}

int main(int argc, char **argv) {
    int cli_rc = p36_cli_require_no_arguments(argc, argv, "test_qwen4_kernels");
    if (cli_rc) return cli_rc;
    if (!p36_gpu_init()) { fprintf(stderr, "p36_gpu_init failed\n"); return 1; }
    int ok = 1;
    float *gamma = rand_vec(HCD, 0.5f, 1.0f);
    const uint32_t sizes[3] = { 1, 3, 64 };
    for (int i = 0; i < 3; i++) ok &= test_hc(sizes[i], gamma);

    ple_weights *pw = calloc(1, sizeof(*pw));
    pw->map_size = (uint64_t)HCD * 4u * 3u + sizeof(pw->wbf);
    pw->map = malloc(pw->map_size);
    pw->off_nk = 0; pw->off_nq = HCD * 4u; pw->off_nc = 2u * HCD * 4u; pw->off_w = 3u * HCD * 4u;
    pw->nk = (float *)(pw->map + pw->off_nk); pw->nq = (float *)(pw->map + pw->off_nq); pw->nc = (float *)(pw->map + pw->off_nc);
    for (uint32_t i = 0; i < HCD; i++) { pw->nk[i] = 1.0f + frand(0.5f); pw->nq[i] = 1.0f + frand(0.5f); pw->nc[i] = 1.0f + frand(0.5f); }
    for (uint32_t i = 0; i < HCD * 4u; i++) pw->w[i] = bf16_round(frand(0.7f), &pw->wbf[i]);
    memcpy(pw->map + pw->off_w, pw->wbf, sizeof(pw->wbf));
    ok &= test_ple(pw);
    ok &= test_gates();
    for (int mode = 0; mode < 3; mode++) ok &= test_qsa_qrope(mode);

    printf(ok ? "ALL QWEN4 KERNEL TESTS PASSED\n" : "QWEN4 KERNEL TESTS FAILED\n");
    free(gamma); free(pw->map); free(pw);
    return ok ? 0 : 1;
}
