/* Routed-expert (MoE) quant-type test and microbenchmark.
 *
 * For every (gate/up type, down type) pair the engine accepts, this builds
 * random expert banks with valid scales, runs the routed FFN through the same
 * host entry points the forward pass uses (p36_gpu_moe_ffn_f32_tensor first,
 * p36_gpu_moe_ffn_q8_tensor when the fused f32 route declines), and compares
 * the result against an independent CPU reference:
 *   x -> q8_K (host p36_quant_q8_k) -> dequant
 *   W -> p36_quant_dequantize -> f32
 *   gate/up dots in double, SwiGLU, mid -> q8_K -> down dot in double,
 *   per-expert .scale and router weights applied.
 * The GPU q8 route does the same integer math in a different float order, so
 * the error budget is float reassociation plus rare 1-step q8_K flips of the
 * SwiGLU output; it is stated as max |got-want| / max |want| per case.
 *
 * Usage:
 *   test_moe_quant_types            correctness suite (exit 1 on failure)
 *   test_moe_quant_types --bench    throughput at Qwen3.5/3.6-35B-A3B shape
 *   test_moe_quant_types --bench-quick   fewer configs, for smoke runs
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "../p36.h"
#include "../p36_gpu.h"
#include "../p36_quant.h"

enum {
    QK = 256,
    T_Q8_0 = 8,
    T_Q2_K = 10, T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14,
    T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ3_XXS = 18, T_IQ1_S = 19, T_IQ4_NL = 20,
    T_IQ3_S = 21, T_IQ2_S = 22, T_IQ4_XS = 23, T_IQ1_M = 29,
};

typedef struct {
    float d;
    int8_t qs[QK];
    int16_t bsums[QK / 16];
} q8k_block;

/* p36_vk_block_q8_K: d, dmin, qs[256], bsums[16] = 74 words. */
#define GPU_Q8K_BYTES 296u

static uint32_t block_bytes(uint32_t t) {
    switch (t) {
    case T_Q8_0: return 272; /* 8 x 34 B per 256 values */
    case T_Q2_K: return 84;
    case T_Q3_K: return 110;
    case T_Q4_K: return 144;
    case T_Q5_K: return 176;
    case T_Q6_K: return 210;
    case T_IQ2_XXS: return 66;
    case T_IQ2_XS: return 74;
    case T_IQ3_XXS: return 98;
    case T_IQ1_S: return 50;
    case T_IQ4_NL: return 144;
    case T_IQ3_S: return 110;
    case T_IQ2_S: return 82;
    case T_IQ4_XS: return 136;
    case T_IQ1_M: return 56;
    default: return 0;
    }
}

static const char *type_name(uint32_t t) {
    switch (t) {
    case T_Q8_0: return "Q8_0";
    case T_Q2_K: return "Q2_K";
    case T_Q3_K: return "Q3_K";
    case T_Q4_K: return "Q4_K";
    case T_Q5_K: return "Q5_K";
    case T_Q6_K: return "Q6_K";
    case T_IQ2_XXS: return "IQ2_XXS";
    case T_IQ2_XS: return "IQ2_XS";
    case T_IQ3_XXS: return "IQ3_XXS";
    case T_IQ1_S: return "IQ1_S";
    case T_IQ4_NL: return "IQ4_NL";
    case T_IQ3_S: return "IQ3_S";
    case T_IQ2_S: return "IQ2_S";
    case T_IQ4_XS: return "IQ4_XS";
    case T_IQ1_M: return "IQ1_M";
    default: return "?";
    }
}

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (uint32_t)(rng_state >> 16);
}
static float rndf(void) { return (float)(rnd() & 0xffffffu) / 16777216.0f; }

static void put_f16(uint8_t *p, float v) {
    uint16_t h = p36_quant_f32_to_f16(v);
    memcpy(p, &h, 2);
}

/* mode 0: random scales; 1: scale fields all-ones (max); 2: all-zero (min). */
static void fill_block(uint32_t t, uint8_t *b, int mode, float dscale) {
    uint32_t n = block_bytes(t);
    for (uint32_t i = 0; i < n; i++) b[i] = (uint8_t)rnd();
    float d = dscale * (0.5f + rndf());
    float dmin = dscale * 0.3f * (0.5f + rndf());
    switch (t) {
    case T_Q4_K:
    case T_Q5_K:
        put_f16(b + 0, d);
        put_f16(b + 2, dmin);
        if (mode) memset(b + 4, mode == 1 ? 0xff : 0x00, 12);
        break;
    case T_Q6_K:
        put_f16(b + 208, d);
        if (mode) memset(b + 192, mode == 1 ? 0x7f : 0x80, 16); /* int8 +127 / -128 */
        break;
    case T_Q2_K:
        put_f16(b + 80, d);
        put_f16(b + 82, dmin);
        if (mode) memset(b, mode == 1 ? 0xff : 0x00, 16);
        break;
    case T_Q3_K:
        put_f16(b + 108, d);
        if (mode) memset(b + 96, mode == 1 ? 0xff : 0x00, 12);
        break;
    case T_Q8_0:
        for (uint32_t ib = 0; ib < 8u; ib++) put_f16(b + 34u * ib, dscale * (0.5f + rndf()));
        break;
    case T_IQ4_NL:
        for (uint32_t ib = 0; ib < 8u; ib++) put_f16(b + 18u * ib, dscale * (0.5f + rndf()));
        break;
    case T_IQ4_XS:
        put_f16(b + 0, d);
        if (mode) memset(b + 2, mode == 1 ? 0xff : 0x00, 6); /* scales_h + scales_l */
        break;
    case T_IQ1_S:
    case T_IQ1_M:
        /* d lives in the qh/scales words for IQ1_M; keep random but bounded below. */
        if (t == T_IQ1_S) put_f16(b + 0, d);
        break;
    default:
        put_f16(b + 0, d);
        break;
    }
}

/* Per-type d so that a dot over in_dim inputs stays O(1). */
static float type_dscale(uint32_t t, uint32_t in_dim) {
    float base = 1.0f / sqrtf((float)in_dim);
    switch (t) {
    /* q in [-32,31], random int8 scale |sc| ~ 64.  (The first cut used
     * base / 32, which drove Q6_K/Q6_K outputs to ~8e4 and overflowed the
     * f16 GEMM staging; real models stay orders of magnitude below.) */
    case T_Q6_K: return base / 32.0f / 64.0f;
    case T_Q5_K: return base / 31.0f / 16.0f;  /* q in [0,31], scale 6-bit */
    case T_Q4_K: return base / 15.0f / 16.0f;
    case T_Q3_K: return base / 4.0f / 16.0f;
    case T_Q2_K: return base / 3.0f / 8.0f;
    case T_IQ4_XS: return base / 64.0f / 16.0f;
    case T_IQ4_NL: return base / 64.0f;
    case T_Q8_0: return base / 64.0f;
    default: return base / 8.0f;
    }
}

static float swiglu(float g, float u) { return g / (1.0f + expf(-g)) * u; }

static void q8k_dequant(const q8k_block *q, float *out) {
    for (uint32_t i = 0; i < QK; i++) out[i] = q->d * (float)q->qs[i];
}

typedef struct {
    uint32_t gu_type, down_type;
    uint32_t in_dim, mid_dim, out_dim;
    uint32_t n_expert, n_used, n_tok;
    bool scales;
    int scale_mode;
    bool streaming;
} moe_case;

typedef struct {
    uint8_t *model;
    uint64_t model_alloc;
    uint64_t gate_off, up_off, down_off, gsc_off, usc_off, dsc_off;
    uint64_t gate_stride, down_stride;
} moe_model;

static bool build_model(const moe_case *c, moe_model *m) {
    uint32_t gbb = block_bytes(c->gu_type), dbb = block_bytes(c->down_type);
    uint64_t gate_row = (uint64_t)gbb * (c->in_dim / QK);
    uint64_t down_row = (uint64_t)dbb * (c->mid_dim / QK);
    memset(m, 0, sizeof(*m));
    m->gate_stride = gate_row * c->mid_dim;
    m->down_stride = down_row * c->out_dim;
    m->gate_off = 0;
    m->up_off = m->gate_off + m->gate_stride * c->n_expert;
    m->down_off = m->up_off + m->gate_stride * c->n_expert;
    m->gsc_off = m->down_off + m->down_stride * c->n_expert;
    m->usc_off = m->gsc_off + (uint64_t)c->n_expert * 4u;
    m->dsc_off = m->usc_off + (uint64_t)c->n_expert * 4u;
    uint64_t bytes = m->dsc_off + (uint64_t)c->n_expert * 4u;
    m->model_alloc = (bytes + 4095u) & ~(uint64_t)4095u;
    void *p = NULL;
    if (posix_memalign(&p, 4096, m->model_alloc) != 0) return false;
    m->model = p;
    memset(m->model, 0, m->model_alloc);
    float gds = type_dscale(c->gu_type, c->in_dim);
    float dds = type_dscale(c->down_type, c->mid_dim);
    uint64_t nblk_g = m->gate_stride / gbb * c->n_expert;
    for (uint64_t i = 0; i < nblk_g; i++) {
        int mode = c->scale_mode ? (int)(1u + (i & 1u)) : 0;
        fill_block(c->gu_type, m->model + m->gate_off + i * gbb, mode, gds);
        fill_block(c->gu_type, m->model + m->up_off + i * gbb, mode, gds);
    }
    uint64_t nblk_d = m->down_stride / dbb * c->n_expert;
    for (uint64_t i = 0; i < nblk_d; i++) {
        int mode = c->scale_mode ? (int)(1u + (i & 1u)) : 0;
        fill_block(c->down_type, m->model + m->down_off + i * dbb, mode, dds);
    }
    for (uint32_t e = 0; e < c->n_expert; e++) {
        ((float *)(m->model + m->gsc_off))[e] = 1.0f + 0.10f * (float)(e % 5u);
        ((float *)(m->model + m->usc_off))[e] = 1.0f - 0.05f * (float)(e % 7u);
        ((float *)(m->model + m->dsc_off))[e] = 1.0f + 0.07f * (float)(e % 3u);
    }
    return true;
}

static void make_routes(const moe_case *c, uint32_t *sel, float *wts) {
    for (uint32_t t = 0; t < c->n_tok; t++) {
        float sum = 0.0f;
        for (uint32_t u = 0; u < c->n_used; u++) {
            uint32_t e;
            bool dup;
            do {
                e = rnd() % c->n_expert;
                dup = false;
                for (uint32_t v = 0; v < u; v++) dup = dup || sel[t * c->n_used + v] == e;
            } while (dup);
            sel[t * c->n_used + u] = e;
            wts[t * c->n_used + u] = 0.1f + rndf();
            sum += wts[t * c->n_used + u];
        }
        for (uint32_t u = 0; u < c->n_used; u++) wts[t * c->n_used + u] /= sum;
    }
}

/* CPU reference, dequantizing each expert matrix once. */
static bool cpu_reference(const moe_case *c, const moe_model *m, const float *x,
                          const uint32_t *sel, const float *wts, float *want, bool quant_act) {
    uint64_t gate_row = m->gate_stride / c->mid_dim;
    uint64_t down_row = m->down_stride / c->out_dim;
    float *gw = malloc((size_t)c->mid_dim * c->in_dim * sizeof(float));
    float *uw = malloc((size_t)c->mid_dim * c->in_dim * sizeof(float));
    float *dw = malloc((size_t)c->out_dim * c->mid_dim * sizeof(float));
    float *xd = malloc((size_t)c->n_tok * c->in_dim * sizeof(float));
    float *mid = malloc((size_t)c->mid_dim * sizeof(float));
    float *midd = malloc((size_t)c->mid_dim * sizeof(float));
    q8k_block *q = malloc((size_t)(c->in_dim > c->mid_dim ? c->in_dim : c->mid_dim) / QK * sizeof(q8k_block));
    bool *done = calloc(c->n_expert, sizeof(bool));
    bool ok = gw && uw && dw && xd && mid && midd && q && done;
    if (ok) {
        for (uint32_t t = 0; t < c->n_tok; t++) {
            if (!quant_act) {
                memcpy(xd + (uint64_t)t * c->in_dim, x + (uint64_t)t * c->in_dim, (size_t)c->in_dim * sizeof(float));
                continue;
            }
            p36_quant_q8_k(x + (uint64_t)t * c->in_dim, q, c->in_dim);
            for (uint32_t b = 0; b < c->in_dim / QK; b++)
                q8k_dequant(&q[b], xd + (uint64_t)t * c->in_dim + b * QK);
        }
        memset(want, 0, (size_t)c->n_tok * c->out_dim * sizeof(float));
    }
    /* Expert-major so each bank is dequantized once. */
    for (uint32_t e = 0; ok && e < c->n_expert; e++) {
        bool used = false;
        for (uint64_t s = 0; s < (uint64_t)c->n_tok * c->n_used; s++) used = used || sel[s] == e;
        if (!used) continue;
        for (uint32_t r = 0; ok && r < c->mid_dim; r++) {
            ok = p36_quant_dequantize(c->gu_type, m->model + m->gate_off + e * m->gate_stride + r * gate_row,
                                      gw + (uint64_t)r * c->in_dim, c->in_dim) &&
                 p36_quant_dequantize(c->gu_type, m->model + m->up_off + e * m->gate_stride + r * gate_row,
                                      uw + (uint64_t)r * c->in_dim, c->in_dim);
        }
        for (uint32_t r = 0; ok && r < c->out_dim; r++) {
            ok = p36_quant_dequantize(c->down_type, m->model + m->down_off + e * m->down_stride + r * down_row,
                                      dw + (uint64_t)r * c->mid_dim, c->mid_dim);
        }
        float gsc = c->scales ? ((const float *)(m->model + m->gsc_off))[e] : 1.0f;
        float usc = c->scales ? ((const float *)(m->model + m->usc_off))[e] : 1.0f;
        float dsc = c->scales ? ((const float *)(m->model + m->dsc_off))[e] : 1.0f;
        for (uint32_t t = 0; ok && t < c->n_tok; t++) {
            for (uint32_t u = 0; u < c->n_used; u++) {
                if (sel[t * c->n_used + u] != e) continue;
                const float *xt = xd + (uint64_t)t * c->in_dim;
                for (uint32_t r = 0; r < c->mid_dim; r++) {
                    double g = 0.0, v = 0.0;
                    const float *gr = gw + (uint64_t)r * c->in_dim;
                    const float *ur = uw + (uint64_t)r * c->in_dim;
                    for (uint32_t i = 0; i < c->in_dim; i++) {
                        g += (double)gr[i] * xt[i];
                        v += (double)ur[i] * xt[i];
                    }
                    mid[r] = swiglu((float)g * gsc, (float)v * usc);
                }
                if (quant_act) {
                    p36_quant_q8_k(mid, q, c->mid_dim);
                    for (uint32_t b = 0; b < c->mid_dim / QK; b++) q8k_dequant(&q[b], midd + b * QK);
                } else {
                    memcpy(midd, mid, (size_t)c->mid_dim * sizeof(float));
                }
                for (uint32_t r = 0; r < c->out_dim; r++) {
                    double acc = 0.0;
                    const float *dr = dw + (uint64_t)r * c->mid_dim;
                    for (uint32_t i = 0; i < c->mid_dim; i++) acc += (double)dr[i] * midd[i];
                    want[(uint64_t)t * c->out_dim + r] += (float)acc * dsc * wts[t * c->n_used + u];
                }
            }
        }
    }
    free(gw); free(uw); free(dw); free(xd); free(mid); free(midd); free(q); free(done);
    return ok;
}

typedef struct {
    int route;          /* 1 = fused f32 route served, 2 = generic q8 route, 0 = failed */
    double ms;
} run_result;

static run_result gpu_run(const moe_case *c, const moe_model *m,
                          p36_gpu_tensor *x_t, p36_gpu_tensor *qx_t,
                          p36_gpu_tensor *sel_t, p36_gpu_tensor *wts_t,
                          p36_gpu_tensor *out_t, bool force_q8) {
    run_result r = { 0, 0.0 };
    p36_gpu_moe_weight g = { m->gate_off, c->gu_type, m->gsc_off, c->scales };
    p36_gpu_moe_weight u = { m->up_off, c->gu_type, m->usc_off, c->scales };
    p36_gpu_moe_weight d = { m->down_off, c->down_type, m->dsc_off, c->scales };
    if (!force_q8 &&
        p36_gpu_moe_ffn_f32_tensor(out_t, m->model, m->model_alloc, &g, &u, &d, sel_t, wts_t, 0,
                                   c->n_used, x_t, c->n_tok, c->in_dim, c->mid_dim, c->out_dim,
                                   c->n_expert)) {
        r.route = 1;
        return r;
    }
    if (!p36_gpu_quantize_q8_k_tensor(qx_t, x_t, c->in_dim, c->n_tok)) return r;
    if (p36_gpu_moe_ffn_q8_tensor(out_t, m->model, m->model_alloc, &g, &u, &d, sel_t, wts_t, 0,
                                  c->n_used, qx_t, c->n_tok, c->in_dim, c->mid_dim, c->out_dim,
                                  c->n_expert))
        r.route = 2;
    return r;
}

static int failures = 0;

/* variant: 0 default (fast gate/up kernel), 1 P36_VK_MOE_FAST=0, 2 --quality (exact). */
static void run_case(const moe_case *c, int variant) {
    moe_model m;
    if (!build_model(c, &m)) { printf("FAIL alloc\n"); failures++; return; }
    uint64_t n_slot = (uint64_t)c->n_tok * c->n_used;
    float *x = malloc((size_t)c->n_tok * c->in_dim * sizeof(float));
    float *want = malloc((size_t)c->n_tok * c->out_dim * sizeof(float));
    float *got = malloc((size_t)c->n_tok * c->out_dim * sizeof(float));
    uint32_t *sel = malloc(n_slot * sizeof(uint32_t));
    float *wts = malloc(n_slot * sizeof(float));
    for (uint64_t i = 0; i < (uint64_t)c->n_tok * c->in_dim; i++) x[i] = 2.0f * rndf() - 1.0f;
    make_routes(c, sel, wts);
    float *want_f = malloc((size_t)c->n_tok * c->out_dim * sizeof(float));
    bool ref_ok = cpu_reference(c, &m, x, sel, wts, want, true) &&
                  cpu_reference(c, &m, x, sel, wts, want_f, false);

    p36_gpu_tensor *x_t = p36_gpu_tensor_alloc((uint64_t)c->n_tok * c->in_dim * 4u);
    p36_gpu_tensor *qx_t = p36_gpu_tensor_alloc((uint64_t)c->n_tok * (c->in_dim / QK) * GPU_Q8K_BYTES);
    p36_gpu_tensor *sel_t = p36_gpu_tensor_alloc(n_slot * 4u);
    p36_gpu_tensor *wts_t = p36_gpu_tensor_alloc(n_slot * 4u);
    p36_gpu_tensor *out_t = p36_gpu_tensor_alloc((uint64_t)c->n_tok * c->out_dim * 4u);
    p36_gpu_set_model_map(m.model, m.model_alloc);
    p36_gpu_set_ssd_streaming(c->streaming);
    p36_gpu_set_streaming_expert_cache_budget(c->streaming ? c->n_expert : 0);
    p36_gpu_set_streaming_expert_cache_expert_bytes(c->streaming ? 2u * m.gate_stride + m.down_stride : 0);
    if (variant == 1) setenv("P36_VK_MOE_FAST", "0", 1);
    if (variant == 2) p36_gpu_set_quality(true);
    /* 3: GEMM from 8 tokens up, so 33..64-token batches hit the 16-slot
     * (t16) GEMM builds; 4: P36_VK_MOE_KQ_GEMM=0 (q8 prefill route). */
    if (variant == 3) setenv("P36_VK_MOE_GEMM_MIN", "8", 1);
    if (variant == 4) setenv("P36_VK_MOE_KQ_GEMM", "0", 1);
    p36_gpu_tensor_write(x_t, 0, x, (uint64_t)c->n_tok * c->in_dim * 4u);
    p36_gpu_tensor_write(sel_t, 0, sel, n_slot * 4u);
    p36_gpu_tensor_write(wts_t, 0, wts, n_slot * 4u);
    memset(got, 0, (size_t)c->n_tok * c->out_dim * sizeof(float));
    p36_gpu_tensor_write(out_t, 0, got, (uint64_t)c->n_tok * c->out_dim * 4u);
    run_result rr = gpu_run(c, &m, x_t, qx_t, sel_t, wts_t, out_t, false);
    p36_gpu_tensor_read(out_t, 0, got, (uint64_t)c->n_tok * c->out_dim * 4u);
    unsetenv("P36_VK_MOE_FAST");
    unsetenv("P36_VK_MOE_GEMM_MIN");
    unsetenv("P36_VK_MOE_KQ_GEMM");
    p36_gpu_set_quality(false);
    p36_gpu_set_ssd_streaming(false);
    p36_gpu_set_streaming_expert_cache_budget(0);
    p36_gpu_set_streaming_expert_cache_expert_bytes(0);

    /* The fused f32 route skips both q8_K stagings; compare it against
     * the unquantized-activation reference. */
    if (rr.route == 1) memcpy(want, want_f, (size_t)c->n_tok * c->out_dim * sizeof(float));
    double max_want = 0.0, max_err = 0.0;
    bool finite = true;
    for (uint64_t i = 0; i < (uint64_t)c->n_tok * c->out_dim; i++) {
        if (!isfinite(got[i])) finite = false;
        double a = fabs((double)want[i]);
        if (a > max_want) max_want = a;
        double e = fabs((double)got[i] - (double)want[i]);
        if (e > max_err) max_err = e;
    }
    double rel = max_want > 0.0 ? max_err / max_want : max_err;
    /* Tolerance: float reassociation is ~1e-6; a single q8_K flip of the
     * SwiGLU output moves an output by d_q8 * |w| summed over few lanes,
     * bounded far below 1e-2 of the output range.  Bugs (layout, nibble
     * order, scale bits) give O(1). */
    /* q8 route: q8_K flips of the SwiGLU output measured up to ~6e-3.
     * f32 GEMM route: f16 staging of weights, activations and partial
     * sums.  Both well below the O(1) of a layout bug. */
    const double tol = 1.0e-2;
    bool pass = ref_ok && rr.route != 0 && finite && rel < tol && max_want > 0.0;
    if (!pass) failures++;
    static const char *vname[5] = { "fast", "nofast", "exact", "gemm8", "noKQgemm" };
    printf("%s gu=%-7s down=%-7s in=%u mid=%u out=%u exp=%u used=%u tok=%u sc=%d smode=%d %s %-6s route=%s max_err=%.3e max|want|=%.3e rel=%.3e\n",
           pass ? "PASS" : "FAIL", type_name(c->gu_type), type_name(c->down_type),
           c->in_dim, c->mid_dim, c->out_dim, c->n_expert, c->n_used, c->n_tok,
           c->scales ? 1 : 0, c->scale_mode, c->streaming ? "stream" : "resident", vname[variant],
           rr.route == 1 ? "f32" : rr.route == 2 ? "q8" : "NONE", max_err, max_want, rel);
    fflush(stdout);
    p36_gpu_tensor_free(x_t); p36_gpu_tensor_free(qx_t); p36_gpu_tensor_free(sel_t);
    p36_gpu_tensor_free(wts_t); p36_gpu_tensor_free(out_t);
    free(x); free(want); free(want_f); free(got); free(sel); free(wts);
    free(m.model);
}

static void suite(void) {
    /* Priority 1 pairs: IQ4_XS first, then Q5_K and Q6_K gate/up, plus
     * the existing Q4_K / IQ3_XXS pairs as regression anchors. */
    static const uint32_t pairs[][2] = {
        { T_IQ4_XS, T_IQ4_XS },
        { T_IQ3_XXS, T_IQ4_XS },
        { T_IQ4_XS, T_Q4_K },
        { T_IQ4_XS, T_Q5_K },
        { T_IQ4_XS, T_Q6_K },
        { T_IQ4_XS, T_IQ3_XXS },
        { T_Q5_K, T_Q5_K },
        { T_Q5_K, T_Q6_K },
        { T_Q5_K, T_Q4_K },
        { T_Q6_K, T_Q6_K },
        { T_Q6_K, T_Q5_K },
        { T_Q4_K, T_Q4_K },
        { T_Q4_K, T_Q6_K },
        { T_Q4_K, T_Q5_K },
        { T_IQ3_XXS, T_IQ3_XXS },
        { T_IQ3_S, T_IQ3_S },
        { T_IQ3_S, T_IQ4_XS },
        { T_IQ3_S, T_Q4_K },
        { T_IQ3_XXS, T_IQ3_S },
        { T_Q8_0, T_Q8_0 },
        { T_Q4_K, T_Q8_0 },
        /* priority 2 */
        { T_Q2_K, T_Q3_K },
        { T_Q2_K, T_Q4_K },
        { T_IQ4_NL, T_IQ4_NL },
        { T_IQ2_XS, T_IQ2_XS },
        { T_IQ2_XS, T_Q4_K },
        { T_IQ1_S, T_IQ1_S },
    };
    const uint32_t n_pairs = sizeof(pairs) / sizeof(pairs[0]);
    for (uint32_t p = 0; p < n_pairs; p++) {
        moe_case c = { pairs[p][0], pairs[p][1], 512, 256, 131, 6, 3, 1, true, 0, false };
        /* decode sizes, every kernel variant */
        for (uint32_t nt = 1; nt <= 4; nt++) {
            c.n_tok = nt;
            for (int v = 0; v < 3; v++) run_case(&c, v);
        }
        /* prefill sizes, ragged expert tiles, odd row count */
        c.n_expert = 16; c.n_used = 4;
        uint32_t toks[] = { 32, 256, 1024 };
        for (uint32_t i = 0; i < 3; i++) { c.n_tok = toks[i]; run_case(&c, 0); }
        c.n_tok = 256; run_case(&c, 2);
        c.n_tok = 128; run_case(&c, 0); run_case(&c, 4);
        c.n_tok = 33; run_case(&c, 3);
        c.n_tok = 64; run_case(&c, 3);
        /* no .scale tensors, extreme scale bits */
        c.n_tok = 33; c.scales = false; run_case(&c, 0);
        c.scales = true; c.scale_mode = 1; run_case(&c, 0); run_case(&c, 2);
        c.scale_mode = 0;
        /* SSD-streaming cache path */
        c.streaming = true; c.n_tok = 1; run_case(&c, 0);
        c.n_tok = 64; run_case(&c, 0);
        c.streaming = false;
        /* real model shape, decode + small prefill, 256 experts top-8 */
        moe_case r = { pairs[p][0], pairs[p][1], 2048, 512, 2048, 256, 8, 1, true, 0, false };
        run_case(&r, 0);
        r.n_tok = 16; run_case(&r, 0);
    }
}

/* ------------------------------------------------------------------ bench */

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static void bench_one(uint32_t gu, uint32_t down, uint32_t n_tok, bool force_q8, int iters) {
    moe_case c = { gu, down, 2048, 512, 2048, 256, 8, n_tok, true, 0, false };
    moe_model m;
    if (!build_model(&c, &m)) { printf("bench alloc failed\n"); return; }
    uint64_t n_slot = (uint64_t)n_tok * c.n_used;
    float *x = malloc((size_t)n_tok * c.in_dim * 4u);
    uint32_t *sel = malloc(n_slot * 4u);
    float *wts = malloc(n_slot * 4u);
    for (uint64_t i = 0; i < (uint64_t)n_tok * c.in_dim; i++) x[i] = 2.0f * rndf() - 1.0f;
    make_routes(&c, sel, wts);
    bool seen[256] = { 0 };
    uint32_t unique = 0;
    for (uint64_t s = 0; s < n_slot; s++) if (!seen[sel[s]]) { seen[sel[s]] = true; unique++; }
    p36_gpu_tensor *x_t = p36_gpu_tensor_alloc((uint64_t)n_tok * c.in_dim * 4u);
    p36_gpu_tensor *qx_t = p36_gpu_tensor_alloc((uint64_t)n_tok * (c.in_dim / QK) * GPU_Q8K_BYTES);
    p36_gpu_tensor *sel_t = p36_gpu_tensor_alloc(n_slot * 4u);
    p36_gpu_tensor *wts_t = p36_gpu_tensor_alloc(n_slot * 4u);
    p36_gpu_tensor *out_t = p36_gpu_tensor_alloc((uint64_t)n_tok * c.out_dim * 4u);
    p36_gpu_set_model_map(m.model, m.model_alloc);
    p36_gpu_tensor_write(x_t, 0, x, (uint64_t)n_tok * c.in_dim * 4u);
    p36_gpu_tensor_write(sel_t, 0, sel, n_slot * 4u);
    p36_gpu_tensor_write(wts_t, 0, wts, n_slot * 4u);
    float probe;
    int route = 0;
    for (int i = 0; i < 3; i++) route = gpu_run(&c, &m, x_t, qx_t, sel_t, wts_t, out_t, force_q8).route;
    p36_gpu_tensor_read(out_t, 0, &probe, 4);
    double runs[5];
    for (int r = 0; r < 5; r++) {
        double t0 = now_ms();
        for (int i = 0; i < iters; i++) gpu_run(&c, &m, x_t, qx_t, sel_t, wts_t, out_t, force_q8);
        p36_gpu_tensor_read(out_t, 0, &probe, 4);
        runs[r] = (now_ms() - t0) / iters;
    }
    double sorted[5];
    memcpy(sorted, runs, sizeof(sorted));
    qsort(sorted, 5, sizeof(double), cmp_d);
    double bytes = (double)unique * (2.0 * (double)m.gate_stride + (double)m.down_stride);
    printf("BENCH gu=%-7s down=%-7s tok=%-4u route=%s%s unique_experts=%u weight_MB=%.1f ms/call min=%.3f med=%.3f max=%.3f  GB/s(med)=%.1f  tok/s(med)=%.0f\n",
           type_name(gu), type_name(down), n_tok, route == 1 ? "f32" : route == 2 ? "q8" : "NONE",
           force_q8 ? "(forced)" : "", unique, bytes / 1e6, sorted[0], sorted[2], sorted[4],
           bytes / (sorted[2] * 1e-3) / 1e9, (double)n_tok / (sorted[2] * 1e-3));
    fflush(stdout);
    p36_gpu_tensor_free(x_t); p36_gpu_tensor_free(qx_t); p36_gpu_tensor_free(sel_t);
    p36_gpu_tensor_free(wts_t); p36_gpu_tensor_free(out_t);
    free(x); free(sel); free(wts); free(m.model);
}

static void bench(bool quick) {
    static const uint32_t pairs[][2] = {
        { T_Q4_K, T_Q4_K },
        { T_IQ4_XS, T_IQ4_XS },
        { T_IQ3_XXS, T_IQ4_XS },
        { T_IQ3_XXS, T_IQ3_XXS },
        { T_Q5_K, T_Q5_K },
        { T_Q5_K, T_Q6_K },
        { T_Q6_K, T_Q6_K },
        { T_Q4_K, T_Q6_K },
        { T_IQ3_S, T_IQ3_S },
        { T_Q8_0, T_Q8_0 },
        { T_IQ3_XXS, T_IQ3_S },
        { T_IQ3_S, T_IQ4_XS },
        { T_Q2_K, T_Q3_K },
        { T_IQ4_NL, T_IQ4_NL },
        { T_IQ2_XS, T_IQ2_XS },
        { T_IQ1_S, T_IQ1_S },
    };
    uint32_t n_pairs = quick ? 2u : (uint32_t)(sizeof(pairs) / sizeof(pairs[0]));
    uint32_t toks[] = { 1, 256, 1024 };
    for (uint32_t ti = 0; ti < 3; ti++) {
        int iters = toks[ti] == 1 ? 50 : 5;
        for (uint32_t p = 0; p < n_pairs; p++) {
            bench_one(pairs[p][0], pairs[p][1], toks[ti], false, iters);
            /* Same-route sibling anchor: the q8 route for pairs that also
             * have a fused f32 route. */
            if ((pairs[p][0] == T_Q4_K && pairs[p][1] == T_Q4_K) ||
                (pairs[p][0] == T_IQ3_XXS && pairs[p][1] == T_IQ3_XXS))
                bench_one(pairs[p][0], pairs[p][1], toks[ti], true, iters);
        }
    }
}

/* Decode only, all pairs round-robin per round so clock drift hits every
 * pair alike (BC-250 numbers drift run to run). */
static void bench_decode(void) {
    static const uint32_t pairs[][2] = {
        { T_Q4_K, T_Q4_K }, { T_Q5_K, T_Q5_K }, { T_Q5_K, T_Q6_K }, { T_Q6_K, T_Q6_K },
        { T_IQ4_XS, T_IQ4_XS }, { T_Q4_K, T_Q6_K }, { T_IQ3_XXS, T_IQ3_XXS },
        { T_IQ3_XXS, T_IQ3_S }, { T_IQ4_XS, T_Q4_K }, { T_IQ3_S, T_IQ4_XS },
        { T_Q2_K, T_Q4_K }, { T_IQ4_NL, T_IQ4_NL }, { T_IQ2_XS, T_IQ2_XS }, { T_IQ1_S, T_IQ1_S },
    };
    for (int r = 0; r < 5; r++) {
        printf("round %d\n", r);
        for (uint32_t p = 0; p < sizeof(pairs) / sizeof(pairs[0]); p++)
            bench_one(pairs[p][0], pairs[p][1], 1, false, 200);
    }
}

/* ------------------------------------------------------------------ dense */

enum { T_F32 = 0, T_F16 = 1, T_BF16 = 30 };

/* Dense matmul through the engine's per-type entry points (the switch in
 * p36_gpu_tensor_matmul_scaled), against p36_quant_dequantize + double dots
 * on f32 activations.  Covers the dense roles of the Qwen4 / Ornith files
 * (attention, ssm, shared expert, lm head: Q4_K..Q8_0, IQ4_NL, IQ4_XS;
 * hyper-connection / indexer tensors: F16, BF16). */
static void dense_one(uint32_t type, uint32_t in_dim, uint32_t out_dim, uint32_t n_tok) {
    uint64_t row_bytes;
    if (type == T_F16 || type == T_BF16) row_bytes = (uint64_t)in_dim * 2u;
    else if (type == T_Q8_0) row_bytes = (uint64_t)in_dim / 32u * 34u;
    else row_bytes = (uint64_t)in_dim / QK * block_bytes(type);
    uint64_t bytes = row_bytes * out_dim;
    uint64_t alloc = (bytes + 4095u) & ~(uint64_t)4095u;
    void *mp = NULL;
    if (posix_memalign(&mp, 4096, alloc) != 0) { failures++; return; }
    uint8_t *w = mp;
    memset(w, 0, alloc);
    float ds = type_dscale(type == T_IQ4_NL ? T_IQ4_NL : type, in_dim);
    for (uint64_t r = 0; r < out_dim; r++) {
        uint8_t *row = w + r * row_bytes;
        if (type == T_F16 || type == T_BF16) {
            for (uint32_t i = 0; i < in_dim; i++) {
                float v = (2.0f * rndf() - 1.0f) / sqrtf((float)in_dim) * 2.0f;
                uint16_t h;
                if (type == T_F16) h = p36_quant_f32_to_f16(v);
                else { uint32_t u; memcpy(&u, &v, 4); h = (uint16_t)(u >> 16); }
                memcpy(row + 2u * i, &h, 2);
            }
        } else if (type == T_IQ4_NL) {
            for (uint32_t b = 0; b < in_dim / 32u; b++) {
                for (uint32_t i = 0; i < 18u; i++) row[18u * b + i] = (uint8_t)rnd();
                put_f16(row + 18u * b, ds * (0.5f + rndf()));
            }
        } else {
            for (uint32_t b = 0; b < in_dim / QK; b++) fill_block(type, row + b * block_bytes(type), 0, ds);
        }
    }
    float *x = malloc((size_t)n_tok * in_dim * 4u);
    float *want = calloc((size_t)n_tok * out_dim, 4u);
    float *got = malloc((size_t)n_tok * out_dim * 4u);
    float *wr = malloc((size_t)in_dim * 4u);
    for (uint64_t i = 0; i < (uint64_t)n_tok * in_dim; i++) x[i] = 2.0f * rndf() - 1.0f;
    bool ref_ok = true;
    for (uint32_t r = 0; r < out_dim && ref_ok; r++) {
        ref_ok = p36_quant_dequantize(type, w + r * row_bytes, wr, in_dim);
        for (uint32_t t = 0; t < n_tok; t++) {
            double acc = 0.0;
            for (uint32_t i = 0; i < in_dim; i++) acc += (double)wr[i] * x[(uint64_t)t * in_dim + i];
            want[(uint64_t)t * out_dim + r] = (float)acc;
        }
    }
    p36_gpu_tensor *x_t = p36_gpu_tensor_alloc((uint64_t)n_tok * in_dim * 4u);
    p36_gpu_tensor *o_t = p36_gpu_tensor_alloc((uint64_t)n_tok * out_dim * 4u);
    p36_gpu_set_model_map(w, alloc);
    p36_gpu_tensor_write(x_t, 0, x, (uint64_t)n_tok * in_dim * 4u);
    int ok = 0;
    switch (type) {
    case T_F16: ok = p36_gpu_matmul_f16_tensor(o_t, w, alloc, 0, in_dim, out_dim, x_t, n_tok); break;
    case T_BF16: ok = p36_gpu_matmul_bf16_scaled_tensor(o_t, w, alloc, 0, in_dim, out_dim, x_t, n_tok, 1.0f); break;
    case T_Q8_0: ok = p36_gpu_matmul_q8_0_scaled_tensor(o_t, w, alloc, 0, in_dim, out_dim, x_t, n_tok, 1.0f); break;
    case T_Q4_K: case T_Q5_K: case T_Q6_K:
        ok = p36_gpu_matmul_k_quant_scaled_tensor(o_t, w, alloc, 0, type, in_dim, out_dim, x_t, n_tok, 1.0f); break;
    default:
        ok = p36_gpu_matmul_iq_quant_scaled_tensor(o_t, w, alloc, 0, type, in_dim, out_dim, x_t, n_tok, 1.0f); break;
    }
    p36_gpu_tensor_read(o_t, 0, got, (uint64_t)n_tok * out_dim * 4u);
    double mw = 0.0, me = 0.0;
    for (uint64_t i = 0; i < (uint64_t)n_tok * out_dim; i++) {
        mw = fmax(mw, fabs((double)want[i]));
        me = fmax(me, fabs((double)got[i] - (double)want[i]));
        if (!isfinite(got[i])) me = INFINITY;
    }
    double rel = mw > 0.0 ? me / mw : me;
    bool pass = ok && ref_ok && rel < 2.0e-2;
    if (!pass) failures++;
    printf("%s dense type=%-6s in=%u out=%u tok=%u ok=%d max_err=%.3e max|want|=%.3e rel=%.3e\n",
           pass ? "PASS" : "FAIL", type == T_F16 ? "F16" : type == T_BF16 ? "BF16" : type_name(type),
           in_dim, out_dim, n_tok, ok, me, mw, rel);
    fflush(stdout);
    p36_gpu_tensor_free(x_t); p36_gpu_tensor_free(o_t);
    free(x); free(want); free(got); free(wr); free(mp);
}

/* GPU embedding-row lookup (embed_row.comp) for Q8_0, Q4_K and IQ4_NL tables
 * against p36_quant_dequantize.  The device table is cached by offset, so
 * the three tables live at distinct offsets of one model buffer. */
static void embed_suite(void) {
    const uint32_t n_embd = 2048, rows = 64;
    const uint32_t types[3] = { T_Q8_0, T_Q4_K, T_IQ4_NL };
    uint64_t rb[3], off[3], total = 0;
    for (int k = 0; k < 3; k++) {
        rb[k] = types[k] == T_Q8_0 ? n_embd / 32u * 34u : types[k] == T_IQ4_NL ? n_embd / 32u * 18u
                                                                                : n_embd / QK * 144u;
        off[k] = total;
        total += (rb[k] * rows + 4095u) & ~(uint64_t)4095u;
    }
    void *mp = NULL;
    if (posix_memalign(&mp, 4096, total) != 0) { failures++; return; }
    uint8_t *m = mp;
    for (uint64_t i = 0; i < total; i++) m[i] = (uint8_t)rnd();
    for (int k = 0; k < 3; k++) {
        for (uint32_t r = 0; r < rows; r++) {
            uint8_t *row = m + off[k] + r * rb[k];
            if (types[k] == T_Q4_K) {
                for (uint32_t b = 0; b < n_embd / QK; b++) fill_block(T_Q4_K, row + 144u * b, 0, 0.01f);
            } else {
                uint32_t bs = types[k] == T_Q8_0 ? 34u : 18u;
                for (uint32_t b = 0; b < n_embd / 32u; b++) put_f16(row + bs * b, 0.01f * (0.5f + rndf()));
            }
        }
    }
    p36_gpu_set_model_map(m, total);
    p36_gpu_tensor *o_t = p36_gpu_tensor_alloc((uint64_t)n_embd * 4u);
    float *got = malloc((size_t)n_embd * 4u), *want = malloc((size_t)n_embd * 4u);
    for (int k = 0; k < 3; k++) {
        double me = 0.0, mw = 0.0;
        int ok = 1;
        const uint32_t test_rows[4] = { 0, 1, 37, rows - 1 };
        for (int t = 0; t < 4; t++) {
            ok = ok && p36_gpu_embed_row_tensor(o_t, m, total, off[k], rb[k] * rows, n_embd, types[k], NULL, test_rows[t]);
            ok = ok && p36_gpu_tensor_read(o_t, 0, got, (uint64_t)n_embd * 4u);
            ok = ok && p36_quant_dequantize(types[k], m + off[k] + test_rows[t] * rb[k], want, n_embd);
            for (uint32_t i = 0; ok && i < n_embd; i++) {
                mw = fmax(mw, fabs((double)want[i]));
                me = fmax(me, fabs((double)got[i] - (double)want[i]));
            }
        }
        double rel = mw > 0.0 ? me / mw : me;
        bool pass = ok && rel < 1.0e-5;
        if (!pass) failures++;
        printf("%s embed_row type=%-6s rows=0,1,37,63 ok=%d max_err=%.3e max|want|=%.3e rel=%.3e\n",
               pass ? "PASS" : "FAIL", type_name(types[k]), ok, me, mw, rel);
    }
    free(got); free(want); p36_gpu_tensor_free(o_t); free(mp);
}

static void dense_suite(void) {
    embed_suite();
    const uint32_t types[] = { T_F16, T_BF16, T_Q8_0, T_Q4_K, T_Q5_K, T_Q6_K, T_IQ4_NL, T_IQ4_XS };
    const uint32_t toks[] = { 1, 2, 64, 256 };
    for (uint32_t i = 0; i < sizeof(types) / sizeof(types[0]); i++) {
        for (uint32_t t = 0; t < 4; t++) dense_one(types[i], 2048, 512, toks[t]);
        dense_one(types[i], 512, 131, 3);
    }
}

int main(int argc, char **argv) {
    bool do_bench = argc > 1 && strncmp(argv[1], "--bench", 7) == 0;
    bool quick = argc > 1 && strcmp(argv[1], "--bench-quick") == 0;
    bool dense = argc > 1 && strcmp(argv[1], "--dense") == 0;
    if (argc > 1 && !do_bench && !dense) {
        fprintf(stderr, "usage: %s [--bench|--bench-quick|--dense]\n", argv[0]);
        return 2;
    }
    if (!p36_gpu_init()) {
        fprintf(stderr, "p36_gpu_init failed\n");
        return 1;
    }
    if (argc > 1 && strcmp(argv[1], "--bench-decode") == 0) bench_decode();
    else if (do_bench) bench(quick);
    else if (dense) dense_suite();
    else suite();
    p36_gpu_cleanup();
    if (!do_bench) printf("summary: %d failure(s)\n", failures);
    return failures ? 1 : 0;
}
