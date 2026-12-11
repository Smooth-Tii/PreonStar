/* Card #274: CPU test for the tiled vision attention (vulkan/vision_attention_tiled.comp). No GPU.
 *
 * 1. Unit tests of the host helpers in p36_vis_attn_tiled.h (push strides, chunk sizing, env parsing).
 * 2. A C emulation of the shader's tiling math (32-query x 32-key tiles, pre-scaled Q, online softmax with the NEG
 *    sentinel for out-of-range keys, P*V accumulate, chunked dispatch by row0, optional f16 rounding of K/V in LDS)
 *    against a double-precision reference softmax attention, in both QKV layouts the shader supports.
 *
 * Gates: f32 K/V relL2 <= 1e-5, f16 K/V relL2 <= 2e-3 (one attention layer, random data; f16 measures ~3e-4). Every output row is written
 * exactly once across chunks (outputs start as NaN). Chunked and unchunked emulation are bit-identical. */
#include "p36_vis_attn_tiled.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BQ 32u
#define BK 32u
#define NEGV (-3.402823466e38f)

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { g_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

/* round to nearest IEEE half (round half to even), returned as float */
static float round_f16(float x) {
    if (!isfinite(x) || x == 0.0f) return x;
    float ax = fabsf(x);
    if (ax >= 65520.0f) return copysignf(INFINITY, x);
    if (ax < 6.103515625e-05f) return copysignf(rintf(ax * 16777216.0f) / 16777216.0f, x);   /* subnormal, quantum 2^-24 */
    int e;
    float m = frexpf(ax, &e);                     /* ax = m * 2^e, m in [0.5, 1) */
    float r = ldexpf(rintf(ldexpf(m, 11)), e - 11); /* 11 significant bits */
    return copysignf(r, x);
}

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static float frand(void) {   /* uniform (0, 1) */
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return ((float)(g_rng >> 40) + 0.5f) / 16777216.0f;
}
static float grand(void) { return sqrtf(-2.0f * logf(frand())) * cosf(6.28318530718f * frand()); }

static size_t qkv_floats(const p36_vis_attn_push *p, uint32_t hd) {
    /* largest index + 1 for part 2, last head, last row, last dim */
    return (size_t)2u * p->part_stride + (size_t)(p->n_heads - 1u) * p->head_stride +
           (size_t)(p->rows - 1u) * p->row_stride + hd;
}
static float at(const float *qkv, const p36_vis_attn_push *p, uint32_t part, uint32_t h, uint32_t r, uint32_t d) {
    return qkv[(size_t)part * p->part_stride + (size_t)h * p->head_stride + (size_t)r * p->row_stride + d];
}

static void ref_attention(const float *qkv, const p36_vis_attn_push *p, uint32_t hd, double *out) {
    const double scale = 1.0 / sqrt((double)hd);
    double *s = malloc(sizeof(double) * p->rows);
    for (uint32_t h = 0; h < p->n_heads; h++)
        for (uint32_t qr = 0; qr < p->rows; qr++) {
            double mx = -INFINITY;
            for (uint32_t kr = 0; kr < p->rows; kr++) {
                double a = 0.0;
                for (uint32_t d = 0; d < hd; d++) a += (double)at(qkv, p, 0, h, qr, d) * at(qkv, p, 1, h, kr, d);
                s[kr] = a * scale;
                if (s[kr] > mx) mx = s[kr];
            }
            double den = 0.0;
            for (uint32_t kr = 0; kr < p->rows; kr++) { s[kr] = exp(s[kr] - mx); den += s[kr]; }
            for (uint32_t d = 0; d < hd; d++) {
                double o = 0.0;
                for (uint32_t kr = 0; kr < p->rows; kr++) o += s[kr] * at(qkv, p, 2, h, kr, d);
                out[(size_t)qr * p->out_row_stride + h * hd + d] = o / den;
            }
        }
    free(s);
}

/* One workgroup of the shader: query tile starting at q0, one head. Same order of operations per row. */
static void emu_workgroup(const float *qkv, const p36_vis_attn_push *p, uint32_t hd, int kv_f16, uint32_t q0, uint32_t h,
                          float *out) {
    float sQ[BQ][128], sK[BK][128], sV[BK][128], sS[BQ][BK];
    for (uint32_t r = 0; r < BQ; r++)
        for (uint32_t d = 0; d < hd; d++)
            sQ[r][d] = q0 + r < p->rows ? at(qkv, p, 0, h, q0 + r, d) * p->scale : 0.0f;
    float acc[BQ][128], m_run[BQ], l_run[BQ];
    for (uint32_t r = 0; r < BQ; r++) { m_run[r] = NEGV; l_run[r] = 0.0f; for (uint32_t d = 0; d < hd; d++) acc[r][d] = 0.0f; }
    for (uint32_t kb = 0; kb < p->rows; kb += BK) {
        for (uint32_t r = 0; r < BK; r++)
            for (uint32_t d = 0; d < hd; d++) {
                int ok = kb + r < p->rows;
                float k = ok ? at(qkv, p, 1, h, kb + r, d) : 0.0f, v = ok ? at(qkv, p, 2, h, kb + r, d) : 0.0f;
                sK[r][d] = kv_f16 ? round_f16(k) : k;
                sV[r][d] = kv_f16 ? round_f16(v) : v;
            }
        for (uint32_t r = 0; r < BQ; r++)
            for (uint32_t c = 0; c < BK; c++) {
                float s = 0.0f;
                for (uint32_t d4 = 0; d4 < hd / 4u; d4++) {   /* the shader adds one dot(vec4) per step */
                    float dd = sQ[r][4 * d4] * sK[c][4 * d4] + sQ[r][4 * d4 + 1] * sK[c][4 * d4 + 1] +
                               sQ[r][4 * d4 + 2] * sK[c][4 * d4 + 2] + sQ[r][4 * d4 + 3] * sK[c][4 * d4 + 3];
                    s += dd;
                }
                sS[r][c] = kb + c < p->rows ? s : NEGV;
            }
        for (uint32_t r = 0; r < BQ; r++) {
            float part_max[4], part_sum[4];
            for (uint32_t q = 0; q < 4; q++) {
                part_max[q] = NEGV;
                for (uint32_t i = 0; i < 8; i++) part_max[q] = fmaxf(part_max[q], sS[r][q * 8 + i]);
            }
            float m_tile = fmaxf(fmaxf(part_max[0], part_max[1]), fmaxf(part_max[2], part_max[3]));
            float m_new = fmaxf(m_run[r], m_tile);
            float alpha = expf(m_run[r] - m_new);
            for (uint32_t q = 0; q < 4; q++) {
                part_sum[q] = 0.0f;
                for (uint32_t i = 0; i < 8; i++) { float e = expf(sS[r][q * 8 + i] - m_new); sS[r][q * 8 + i] = e; part_sum[q] += e; }
            }
            l_run[r] = l_run[r] * alpha + (part_sum[0] + part_sum[1]) + (part_sum[2] + part_sum[3]);
            m_run[r] = m_new;
            for (uint32_t d = 0; d < hd; d++) {
                float a = acc[r][d] * alpha;
                for (uint32_t c = 0; c < BK; c++) a += sS[r][c] * sV[c][d];
                acc[r][d] = a;
            }
        }
    }
    for (uint32_t r = 0; r < BQ; r++) {
        uint32_t row = q0 + r;
        if (row >= p->rows) continue;
        float inv = 1.0f / l_run[r];
        for (uint32_t d = 0; d < hd; d++) {
            float *o = &out[(size_t)row * p->out_row_stride + h * hd + d];
            if (!isnan(*o)) g_fail++, printf("FAIL row %u head %u written twice\n", row, h);
            *o = acc[r][d] * inv;
        }
    }
}

/* The host dispatch loop of vk_07 (chunks of query rows, workgroups of 32 rows each) driving the emulated shader. */
static void emu_dispatch(const float *qkv, p36_vis_attn_push p, uint32_t hd, int kv_f16, uint64_t budget, float *out) {
    const uint32_t chunk = p36_vis_attn_chunk_rows(p.rows, budget);
    for (uint32_t r0 = 0; r0 < p.rows; r0 += chunk) {
        const uint32_t n = p.rows - r0 < chunk ? p.rows - r0 : chunk;
        p.row0 = r0;
        for (uint32_t gx = 0; gx < (n + BQ - 1u) / BQ; gx++)
            for (uint32_t h = 0; h < p.n_heads; h++) emu_workgroup(qkv, &p, hd, kv_f16, p.row0 + gx * BQ, h, out);
    }
}

static void run_case(const char *name, uint32_t rows, uint32_t n_heads, uint32_t hd, int head_major, float amp,
                     uint64_t budget) {
    const float scale = 1.0f / sqrtf((float)hd);
    p36_vis_attn_push p = head_major ? p36_vis_attn_push_headmajor(rows, n_heads, hd, scale)
                                     : p36_vis_attn_push_rowmajor(rows, n_heads, hd, scale);
    CHECK(p36_vis_attn_push_valid(&p, hd), "%s: push invalid", name);
    const size_t nq = qkv_floats(&p, hd), no = (size_t)rows * p.out_row_stride;
    float *qkv = malloc(nq * sizeof(float));
    for (size_t i = 0; i < nq; i++) qkv[i] = amp * grand();
    double *ref = malloc(no * sizeof(double));
    float *o32 = malloc(no * sizeof(float)), *o16 = malloc(no * sizeof(float)), *o32u = malloc(no * sizeof(float));
    for (size_t i = 0; i < no; i++) { o32[i] = NAN; o16[i] = NAN; o32u[i] = NAN; }
    ref_attention(qkv, &p, hd, ref);
    emu_dispatch(qkv, p, hd, 0, budget, o32);
    emu_dispatch(qkv, p, hd, 1, budget, o16);
    emu_dispatch(qkv, p, hd, 0, (uint64_t)1 << 62, o32u);   /* one submit */
    double e32 = 0, e16 = 0, n2 = 0, m32 = 0, m16 = 0;
    size_t nan = 0;
    for (size_t i = 0; i < no; i++) {
        if (isnan(o32[i]) || isnan(o16[i])) { nan++; continue; }
        double d32 = o32[i] - ref[i], d16 = o16[i] - ref[i];
        e32 += d32 * d32; e16 += d16 * d16; n2 += ref[i] * ref[i];
        if (fabs(d32) > m32) m32 = fabs(d32);
        if (fabs(d16) > m16) m16 = fabs(d16);
    }
    const double r32 = sqrt(e32 / n2), r16 = sqrt(e16 / n2);
    const int same = memcmp(o32, o32u, no * sizeof(float)) == 0;
    const uint32_t chunk = p36_vis_attn_chunk_rows(rows, budget);
    printf("%-28s rows %5u heads %2u hd %u %s amp %.1f chunk %5u | f32 relL2 %.2e maxabs %.2e | f16 relL2 %.2e maxabs %.2e | chunked==whole %s\n",
           name, rows, n_heads, hd, head_major ? "head-major" : "row-major ", amp, chunk, r32, m32, r16, m16, same ? "yes" : "NO");
    CHECK(nan == 0, "%s: %zu output values never written", name, nan);
    CHECK(r32 <= 1e-5, "%s: f32 relL2 %.3e > 1e-5", name, r32);
    CHECK(r16 <= 2e-3, "%s: f16 relL2 %.3e > 2e-3", name, r16);   /* f16 is opt-in; this only bounds the emulation */
    CHECK(same, "%s: chunked dispatch differs from a single submit", name);
    free(qkv); free(ref); free(o32); free(o16); free(o32u);
}

static void test_helpers(void) {
    p36_vis_attn_push a = p36_vis_attn_push_rowmajor(16112u, 16u, 72u, 0.5f);
    CHECK(a.row_stride == 3456u && a.part_stride == 1152u && a.head_stride == 72u && a.out_row_stride == 1152u && a.row0 == 0u,
          "rowmajor strides %u %u %u %u", a.row_stride, a.part_stride, a.head_stride, a.out_row_stride);
    CHECK(sizeof(p36_vis_attn_push) == 32u, "push size %zu (shader block is 32 bytes)", sizeof(p36_vis_attn_push));
    p36_vis_attn_push b = p36_vis_attn_push_headmajor(100u, 16u, 64u, 0.125f);
    CHECK(b.row_stride == 64u && b.head_stride == 6400u && b.part_stride == 102400u && b.out_row_stride == 1024u, "headmajor strides");
    CHECK(p36_vis_attn_push_valid(&a, 72u) && !p36_vis_attn_push_valid(&a, 70u), "valid()");
    p36_vis_attn_push z = a; z.rows = 0u;
    CHECK(!p36_vis_attn_push_valid(&z, 72u), "valid() accepts rows 0");

    uint32_t c = p36_vis_attn_chunk_rows(16112u, 0);
    CHECK(c == 2080u, "chunk(16112) = %u, want 2080", c);
    CHECK(p36_vis_attn_chunk_rows(4096u, 0) == 4096u, "chunk(4096) not whole");
    CHECK(p36_vis_attn_chunk_rows(5792u, 0) == 5792u, "chunk(5792) not whole (5792^2 < 32M)");
    c = p36_vis_attn_chunk_rows(34320u, 0);   /* 8580 tokens x 4 */
    CHECK(c % 32u == 0u && c >= 32u && (uint64_t)c * 34320u <= P36_VIS_ATTN_CHUNK_PAIRS_DEFAULT, "chunk(34320) = %u", c);
    CHECK(p36_vis_attn_chunk_rows(100000u, 1000u) == 32u, "chunk floor is one tile");
    CHECK(p36_vis_attn_chunk_rows(40u, 1000u) == 32u, "chunk(40, 1000) = %u", p36_vis_attn_chunk_rows(40u, 1000u));
    CHECK(p36_vis_attn_chunk_rows(1u, 0) == 1u, "chunk(1)");
    for (uint32_t r = 1; r < 70000u; r += 997u) {
        uint32_t ch = p36_vis_attn_chunk_rows(r, 0);
        CHECK(ch >= 1u && ch <= r && (ch == r || ch % 32u == 0u), "chunk(%u) = %u", r, ch);
    }

    CHECK(p36_vis_attn_env_flag(NULL, 1) == 1 && p36_vis_attn_env_flag("", 1) == 1, "flag default on");
    CHECK(p36_vis_attn_env_flag(NULL, 0) == 0, "flag default off");
    CHECK(p36_vis_attn_env_flag("0", 1) == 0 && p36_vis_attn_env_flag("1", 0) == 1, "flag 0/1");
    CHECK(p36_vis_attn_env_budget(NULL) == 0u && p36_vis_attn_env_budget("12x") == 0u && p36_vis_attn_env_budget("4096") == 4096u,
          "budget parse");

    CHECK(round_f16(1.0f) == 1.0f && round_f16(65504.0f) == 65504.0f && isinf(round_f16(70000.0f)), "round_f16 range");
    CHECK(round_f16(1.0f + 1.0f / 4096.0f) == 1.0f && round_f16(1.0f + 3.0f / 2048.0f) == 1.0f + 2.0f / 1024.0f, "round_f16 rne");
}

int main(void) {
    test_helpers();
    run_case("single row", 1u, 2u, 72u, 0, 1.0f, 0);
    run_case("partial tile", 31u, 3u, 72u, 0, 1.0f, 0);
    run_case("tile + 1", 33u, 2u, 72u, 1, 1.0f, 0);
    run_case("16 heads", 100u, 16u, 72u, 0, 1.0f, 0);
    run_case("chunked 64", 257u, 4u, 72u, 0, 1.0f, 257u * 64u);
    run_case("chunked 32, head-major", 200u, 2u, 72u, 1, 1.0f, 200u * 10u);
    run_case("peaky softmax", 300u, 2u, 72u, 0, 4.0f, 300u * 96u);
    run_case("hd64 head-major", 130u, 2u, 64u, 1, 1.0f, 0);
    run_case("hd64 row-major chunked", 160u, 3u, 64u, 0, 2.0f, 160u * 32u);
    run_case("1000 rows", 1000u, 2u, 72u, 0, 1.0f, 1000u * 256u);
    if (g_fail) { printf("test_vis_attn_tiled: %d FAILED\n", g_fail); return 1; }
    printf("test_vis_attn_tiled: ok\n");
    return 0;
}
