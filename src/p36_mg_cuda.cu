/* Portable CUDA backend for Muse-Glimmer-1.5-30B BCQ stages (p36-stage --muse-glimmer --cuda).
 * Supports any NVIDIA CUDA GPU (SM 7.5+):
 *  - Decode (M=1): native vectorized BCQ GEMV (pv3, nf4b, q6r, q8r) + fused FP32 RMSNorm +
 *    GQA-16 shared-KV Split-K FlashAttention.
 *  - Prefill (M>=16): coalesced strip-dequant to FP16 + cuBLAS FP16 Tensor Core GEMM (FP32 acc).
 *  - Works for coordinator [0, cut), middle stages [lo, hi), and tail [cut, 52) w/ bucketed lm_head.
 */
#include "p36_mg_cuda.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define MG_CUDA_MAX_LAYERS 64
#define MG_CUDA_MAX_DENSE  512
#define MG_CUDA_STRIP_N    2048u

#define CUDA_CHK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "p36-cuda: %s failed: %s\n", #call, cudaGetErrorString(_e)); \
        return -1; \
    } \
} while (0)

struct CudaDense {
    void     *d_buf;
    uint64_t  bytes;
    uint32_t  codec_id;
    uint32_t  N, K;
    uint32_t  hi_off_w, sc_off_w, lpr, signs_off;
    int       rotate;
    uint32_t *d_perm;
    uint32_t  ldy;
    int32_t   cold_id;
};

struct p36_mg_cuda_ctx {
    int device_id;
    cudaStream_t stream;
    cublasHandle_t cublas;

    uint32_t stage_lo, stage_hi, n_layer;
    uint32_t H, I, Q, KV, n_q, n_kv, head_dim, n_vocab, swa_win;
    uint32_t max_ctx, max_chunk;
    float rms_eps, post_norm_eps, qk_scale, rope_theta, out_mult, softcap;

    uint32_t *d_cb;
    uint32_t *d_signs;
    float *d_out_norm;
    float *d_layer_norms[MG_CUDA_MAX_LAYERS][4];
    int32_t layer_proj[MG_CUDA_MAX_LAYERS][8];
    int32_t lm_hot_id;
    int32_t lm_cold_id;
    uint32_t *d_hb_perm_hot;
    uint32_t *d_hb_perm_cold;

    CudaDense dense[MG_CUDA_MAX_DENSE];
    uint32_t n_dense;

    half *d_kv_k[MG_CUDA_MAX_LAYERS];
    half *d_kv_v[MG_CUDA_MAX_LAYERS];

    float *d_h, *d_norm, *d_q, *d_k, *d_v, *d_attn_gate, *d_attn_out, *d_proj_out;
    float *d_mlp_gate, *d_mlp_up, *d_mlp_mid;
    half  *d_x16;
    half  *d_w16;
    float *d_attn_part;
    float *d_logits;
    int32_t *d_top1;
    float *h_stage; /* pinned host [max_chunk * H] */

    /* WHT-32 activation cache */
    const float *x16_src;
    uint32_t x16_M, x16_K, x16_rot, x16_soff;
};

/* ---------------- Device helpers ---------------- */

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float read_scale_f16_cu(const uint32_t * __restrict__ w1,
                                                   uint32_t sc_off_w, uint32_t row,
                                                   uint32_t g, uint32_t ng) {
    const uint32_t si = row * ng + g;
    const uint32_t word = __ldg(w1 + sc_off_w + (si >> 1u));
    const uint16_t h16 = (uint16_t)((si & 1u) ? (word >> 16u) : (word & 0xffffu));
    return __half2float(__ushort_as_half(h16));
}

__device__ __forceinline__ half2 unpack_h2(uint32_t u) {
    return *reinterpret_cast<const half2 *>(&u);
}

/* ---------------- Norms & elementwise ---------------- */

static __global__ void k_rms_norm(const float4 * __restrict__ x4,
                           const float4 * __restrict__ w4,
                           float4 * __restrict__ y4,
                           uint32_t n, uint32_t has_weight, float eps) {
    const uint32_t row = blockIdx.x;
    const uint32_t lid = threadIdx.x;
    const uint32_t n4  = n >> 2u;
    const uint32_t base = row * n4;

    __shared__ float sh_s[8];
    const uint32_t wid = lid >> 5u;
    const uint32_t lane = lid & 31u;

    if (n4 <= 1792u) {
        float4 r[7];
        float ss = 0.0f;
        #pragma unroll
        for (uint32_t k = 0; k < 7; k++) {
            const uint32_t i = lid + k * 256u;
            if (i < n4) {
                const float4 v = x4[base + i];
                r[k] = v;
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
        float ws = warp_sum(ss);
        if (lane == 0u) sh_s[wid] = ws;
        __syncthreads();
        const float tot = (sh_s[0] + sh_s[1]) + (sh_s[2] + sh_s[3])
                        + (sh_s[4] + sh_s[5]) + (sh_s[6] + sh_s[7]);
        const float sc = rsqrtf(tot / (float)n + eps);
        if (has_weight) {
            #pragma unroll
            for (uint32_t k = 0; k < 7; k++) {
                const uint32_t i = lid + k * 256u;
                if (i < n4) {
                    const float4 w = w4[i];
                    y4[base + i] = make_float4((r[k].x * sc) * w.x, (r[k].y * sc) * w.y,
                                               (r[k].z * sc) * w.z, (r[k].w * sc) * w.w);
                }
            }
        } else {
            #pragma unroll
            for (uint32_t k = 0; k < 7; k++) {
                const uint32_t i = lid + k * 256u;
                if (i < n4) {
                    y4[base + i] = make_float4(r[k].x * sc, r[k].y * sc, r[k].z * sc, r[k].w * sc);
                }
            }
        }
        return;
    }

    float ss = 0.0f;
    for (uint32_t i = lid; i < n4; i += 256u) {
        const float4 v = x4[base + i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    float ws = warp_sum(ss);
    if (lane == 0u) sh_s[wid] = ws;
    __syncthreads();
    const float tot = (sh_s[0] + sh_s[1]) + (sh_s[2] + sh_s[3])
                    + (sh_s[4] + sh_s[5]) + (sh_s[6] + sh_s[7]);
    const float sc = rsqrtf(tot / (float)n + eps);
    for (uint32_t i = lid; i < n4; i += 256u) {
        const float4 v = x4[base + i];
        if (has_weight) {
            const float4 w = w4[i];
            y4[base + i] = make_float4((v.x * sc) * w.x, (v.y * sc) * w.y,
                                       (v.z * sc) * w.z, (v.w * sc) * w.w);
        } else {
            y4[base + i] = make_float4(v.x * sc, v.y * sc, v.z * sc, v.w * sc);
        }
    }
}

static __global__ void k_post_add_pre_norm(const float4 * __restrict__ p4,
                                    const float4 * __restrict__ wp4,
                                    float4 * __restrict__ h4,
                                    const float4 * __restrict__ wpre4,
                                    float4 * __restrict__ out4,
                                    uint32_t n, uint32_t has_pre, uint32_t p_slices,
                                    float post_eps, float pre_eps) {
    const uint32_t row = blockIdx.x;
    const uint32_t lid = threadIdx.x;
    const uint32_t n4  = n >> 2u;
    const uint32_t base = row * n4;

    __shared__ float sh_s[8];
    const uint32_t wid = lid >> 5u;
    const uint32_t lane = lid & 31u;

    float4 r[7];
    float ss1 = 0.0f;
    #pragma unroll
    for (uint32_t k = 0; k < 7; k++) {
        const uint32_t i = lid + k * 256u;
        if (i < n4) {
            float4 v = p4[base + i];
            if (p_slices > 1u) {
                for (uint32_t sl = 1u; sl < p_slices; sl++) {
                    const float4 vs = p4[sl * n4 + i];
                    v.x += vs.x; v.y += vs.y; v.z += vs.z; v.w += vs.w;
                }
            }
            r[k] = v;
            ss1 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    float ws1 = warp_sum(ss1);
    if (lane == 0u) sh_s[wid] = ws1;
    __syncthreads();
    const float tot1 = (sh_s[0] + sh_s[1]) + (sh_s[2] + sh_s[3])
                     + (sh_s[4] + sh_s[5]) + (sh_s[6] + sh_s[7]);
    const float sc1 = rsqrtf(tot1 / (float)n + post_eps);

    float ss2 = 0.0f;
    #pragma unroll
    for (uint32_t k = 0; k < 7; k++) {
        const uint32_t i = lid + k * 256u;
        if (i < n4) {
            const float4 wp = wp4[i];
            const float4 ho = h4[base + i];
            const float4 hv = make_float4(ho.x + (r[k].x * sc1) * wp.x,
                                          ho.y + (r[k].y * sc1) * wp.y,
                                          ho.z + (r[k].z * sc1) * wp.z,
                                          ho.w + (r[k].w * sc1) * wp.w);
            h4[base + i] = hv;
            r[k] = hv;
            ss2 += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
        }
    }
    if (has_pre) {
        float ws2 = warp_sum(ss2);
        __syncthreads();
        if (lane == 0u) sh_s[wid] = ws2;
        __syncthreads();
        const float tot2 = (sh_s[0] + sh_s[1]) + (sh_s[2] + sh_s[3])
                         + (sh_s[4] + sh_s[5]) + (sh_s[6] + sh_s[7]);
        const float sc2 = rsqrtf(tot2 / (float)n + pre_eps);
        #pragma unroll
        for (uint32_t k = 0; k < 7; k++) {
            const uint32_t i = lid + k * 256u;
            if (i < n4) {
                const float4 wpr = wpre4[i];
                out4[base + i] = make_float4((r[k].x * sc2) * wpr.x, (r[k].y * sc2) * wpr.y,
                                             (r[k].z * sc2) * wpr.z, (r[k].w * sc2) * wpr.w);
            }
        }
    }
}

static __global__ void k_wht32_f32_to_f16(const float * __restrict__ x_in,
                                   const uint32_t * __restrict__ signs,
                                   half2 * __restrict__ x_out,
                                   uint32_t M, uint32_t K, uint32_t do_rot, uint32_t signs_off) {
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t blk_global = tid >> 5u;
    const uint32_t n_blk = K >> 5u;
    const uint32_t row = blk_global / n_blk;
    const uint32_t blk = blk_global % n_blk;
    if (row >= M) return;

    float v = x_in[row * K + (blk << 5u) + lane];
    if (do_rot) {
        const uint32_t sw = signs[signs_off + blk];
        v *= (((sw >> lane) & 1u) != 0u) ? 1.0f : -1.0f;
        #pragma unroll
        for (uint32_t bit = 1u; bit < 32u; bit <<= 1u) {
            float o = __shfl_xor_sync(0xffffffffu, v, bit);
            v = ((lane & bit) == 0u) ? (v + o) : (o - v);
        }
        v *= 0.1767766952966369f;
    }
    float v_odd = __shfl_xor_sync(0xffffffffu, v, 1);
    if ((lane & 1u) == 0u) {
        x_out[row * (K >> 1u) + (blk << 4u) + (lane >> 1u)] = __floats2half2_rn(v, v_odd);
    }
}

static __global__ void k_sigmoid_mul(float * __restrict__ out,
                              const float * __restrict__ a,
                              const float * __restrict__ g, uint32_t n) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) {
        const float gv = g[i];
        out[i] = a[i] * (1.0f / (1.0f + expf(-gv)));
    }
}

static __global__ void k_swiglu(float * __restrict__ out,
                         const float * __restrict__ gate,
                         const float * __restrict__ up, uint32_t n) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) {
        const float gv = gate[i];
        out[i] = (gv / (1.0f + expf(-gv))) * up[i];
    }
}

static __global__ void k_logit_post(float * __restrict__ logits, uint32_t n, float mult, float softcap) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) {
        float x = logits[i] * mult;
        if (softcap > 0.0f) x = softcap * tanhf(x / softcap);
        logits[i] = x;
    }
}

static __global__ void k_argmax(const float * __restrict__ logits, uint32_t n, int32_t * __restrict__ out_id) {
    __shared__ float sh_v[8];
    __shared__ int32_t sh_i[8];
    const uint32_t lid = threadIdx.x;
    const uint32_t wid = lid >> 5u;
    const uint32_t lane = lid & 31u;
    float bv = -3.402823466e+38f;
    int32_t bi = 0;
    for (uint32_t i = lid; i < n; i += 256u) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = (int32_t)i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) { sh_v[wid] = bv; sh_i[wid] = bi; }
    __syncthreads();
    if (lid == 0u) {
        float mv = sh_v[0]; int32_t mi = sh_i[0];
        for (int w = 1; w < 8; w++) {
            if (sh_v[w] > mv || (sh_v[w] == mv && sh_i[w] < mi)) { mv = sh_v[w]; mi = sh_i[w]; }
        }
        *out_id = mi;
    }
}

/* ---------------- QK-Norm + RoPE + KV store & GQA-16 FlashAttention ---------------- */

static __global__ void k_qk_norm_rope_kv(float * __restrict__ q,
                                  const float * __restrict__ k_in,
                                  const float * __restrict__ v_in,
                                  half * __restrict__ k_cache,
                                  half * __restrict__ v_cache,
                                  uint32_t pos0, uint32_t n_tok, uint32_t n_q, uint32_t n_kv,
                                  uint32_t win, float eps, float qk_scale, float rope_theta) {
    const uint32_t hd = threadIdx.x; /* 0..127 */
    const uint32_t h  = blockIdx.x;  /* 0..n_q+n_kv-1 */
    const uint32_t t  = blockIdx.y;
    if (t >= n_tok) return;

    __shared__ float sh_sq[4];
    __shared__ float sh_x[128];

    const bool is_q = (h < n_q);
    const uint32_t kvh = h - n_q;
    const uint32_t idx = is_q ? ((t * n_q + h) * 128u + hd)
                              : ((t * n_kv + kvh) * 128u + hd);

    const float x = is_q ? q[idx] : k_in[idx];
    const float wsum = warp_sum(x * x);
    if ((hd & 31u) == 0u) sh_sq[hd >> 5u] = wsum;
    __syncthreads();
    const float tot = (sh_sq[0] + sh_sq[1]) + (sh_sq[2] + sh_sq[3]);
    const float inv = rsqrtf(tot * (1.0f / 128.0f) + eps);
    float xn = x * inv;
    if (is_q) xn *= qk_scale;

    float out_val = xn;
    if (rope_theta > 0.0f) {
        sh_x[hd] = xn;
        __syncthreads();
        const uint32_t half_d = hd & 63u;
        const float pos = (float)(pos0 + t);
        const float inv_freq = 1.0f / powf(rope_theta, (float)(half_d * 2u) / 128.0f);
        const float ang = pos * inv_freq;
        float s, c;
        sincosf(ang, &s, &c);
        const float x1 = sh_x[half_d];
        const float x2 = sh_x[half_d + 64u];
        out_val = (hd < 64u) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);
    }

    if (is_q) {
        q[idx] = out_val;
    } else {
        const uint32_t pos = pos0 + t;
        const uint32_t slot = (win > 0u) ? (pos % (win * 2u)) : pos;
        const uint32_t cidx = (slot * n_kv + kvh) * 128u + hd;
        k_cache[cidx] = __float2half_rn(out_val);
        v_cache[cidx] = __float2half_rn(v_in[idx]);
    }
}

template<bool SPLIT_K>
static __global__ void k_mg_attn(const float4 * __restrict__ q4,
                          const uint2 * __restrict__ kc4,
                          const uint2 * __restrict__ vc4,
                          float4 * __restrict__ out4,
                          uint32_t pos0, uint32_t n_tok, uint32_t n_q, uint32_t n_kv,
                          uint32_t win, float scale, uint32_t span_keys, uint32_t n_spans) {
    const uint32_t kvh = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    if (tok >= n_tok || kvh >= n_kv) return;

    const uint32_t lid  = threadIdx.x;
    const uint32_t wid  = lid >> 5u;
    const uint32_t lane = lid & 31u;
    const uint32_t gqa  = n_q / n_kv;
    const uint32_t qh0  = kvh * gqa + wid;
    const uint32_t qh1  = qh0 + 8u;
    const bool has_q0   = (wid < gqa);
    const bool has_q1   = (wid + 8u < gqa);

    const uint32_t pos = pos0 + tok;
    const bool is_swa = (win > 0u);
    const uint32_t win_mask = win * 2u - 1u; /* P36_MG_SWA_RING */
    const uint32_t k_start_all = (is_swa && pos >= win) ? (pos - win + 1u) : 0u;
    const uint32_t k_end_all   = pos;
    const float NEG_BIG = -3.402823466e+38f;

    uint32_t k_lo, k_hi;
    const uint32_t span = SPLIT_K ? blockIdx.z : 0u;
    if (SPLIT_K) {
        k_lo = k_start_all + span * span_keys;
        if (k_lo > k_end_all) {
            if (has_q0) {
                const uint32_t p0 = ((tok * n_q + qh0) * n_spans + span) * 33u;
                out4[p0 + lane] = make_float4(0, 0, 0, 0);
                if (lane == 0u) out4[p0 + 32u] = make_float4(NEG_BIG, 0.0f, 0.0f, 0.0f);
            }
            if (has_q1) {
                const uint32_t p1 = ((tok * n_q + qh1) * n_spans + span) * 33u;
                out4[p1 + lane] = make_float4(0, 0, 0, 0);
                if (lane == 0u) out4[p1 + 32u] = make_float4(NEG_BIG, 0.0f, 0.0f, 0.0f);
            }
            return;
        }
        k_hi = min(k_end_all, k_lo + span_keys - 1u);
    } else {
        k_lo = k_start_all;
        k_hi = k_end_all;
    }

    const float sc = scale * 1.4426950408889634f;
    const uint32_t q_base0 = (tok * n_q + qh0) * 32u;
    const uint32_t q_base1 = (tok * n_q + qh1) * 32u;
    float4 qv0 = has_q0 ? q4[q_base0 + lane] : make_float4(0, 0, 0, 0);
    float4 qv1 = has_q1 ? q4[q_base1 + lane] : make_float4(0, 0, 0, 0);
    qv0.x *= sc; qv0.y *= sc; qv0.z *= sc; qv0.w *= sc;
    qv1.x *= sc; qv1.y *= sc; qv1.z *= sc; qv1.w *= sc;

    float m0 = NEG_BIG, l0 = 0.0f;
    float4 acc0 = make_float4(0, 0, 0, 0);
    float m1 = NEG_BIG, l1 = 0.0f;
    float4 acc1 = make_float4(0, 0, 0, 0);

    __shared__ uint2 sh_k[16][32];
    __shared__ uint2 sh_v[16][32];
    const uint32_t st_k = lid >> 5u;
    const uint32_t st_d = lid & 31u;
    const uint32_t kv_stride = n_kv * 32u;
    const uint32_t kv_base_d = kvh * 32u + st_d;

    for (uint32_t kb = k_lo; kb <= k_hi; kb += 16u) {
        const uint32_t cnt = min(16u, k_hi - kb + 1u);
        if (st_k < cnt) {
            const uint32_t k0 = kb + st_k;
            const uint32_t slot0 = is_swa ? (k0 & win_mask) : k0;
            const uint32_t idx0 = slot0 * kv_stride + kv_base_d;
            sh_k[st_k][st_d] = kc4[idx0];
            sh_v[st_k][st_d] = vc4[idx0];
        }
        const uint32_t st_k1 = st_k + 8u;
        if (st_k1 < cnt) {
            const uint32_t k1 = kb + st_k1;
            const uint32_t slot1 = is_swa ? (k1 & win_mask) : k1;
            const uint32_t idx1 = slot1 * kv_stride + kv_base_d;
            sh_k[st_k1][st_d] = kc4[idx1];
            sh_v[st_k1][st_d] = vc4[idx1];
        }
        __syncthreads();

        for (uint32_t i = 0u; i < cnt; i++) {
            const uint2 ku = sh_k[i][lane];
            const uint2 vu = sh_v[i][lane];
            const float2 k01 = __half22float2(unpack_h2(ku.x));
            const float2 k23 = __half22float2(unpack_h2(ku.y));
            const float2 v01 = __half22float2(unpack_h2(vu.x));
            const float2 v23 = __half22float2(unpack_h2(vu.y));

            if (has_q0) {
                const float s0 = warp_sum(qv0.x * k01.x + qv0.y * k01.y + qv0.z * k23.x + qv0.w * k23.y);
                const float m0_new = fmaxf(m0, s0);
                const float a0 = (m0 > -1.0e37f) ? exp2f(m0 - m0_new) : 0.0f;
                const float p0 = exp2f(s0 - m0_new);
                acc0.x = acc0.x * a0 + v01.x * p0;
                acc0.y = acc0.y * a0 + v01.y * p0;
                acc0.z = acc0.z * a0 + v23.x * p0;
                acc0.w = acc0.w * a0 + v23.y * p0;
                l0 = l0 * a0 + p0;
                m0 = m0_new;
            }
            if (has_q1) {
                const float s1 = warp_sum(qv1.x * k01.x + qv1.y * k01.y + qv1.z * k23.x + qv1.w * k23.y);
                const float m1_new = fmaxf(m1, s1);
                const float a1 = (m1 > -1.0e37f) ? exp2f(m1 - m1_new) : 0.0f;
                const float p1 = exp2f(s1 - m1_new);
                acc1.x = acc1.x * a1 + v01.x * p1;
                acc1.y = acc1.y * a1 + v01.y * p1;
                acc1.z = acc1.z * a1 + v23.x * p1;
                acc1.w = acc1.w * a1 + v23.y * p1;
                l1 = l1 * a1 + p1;
                m1 = m1_new;
            }
        }
        __syncthreads();
    }

    if (SPLIT_K) {
        if (has_q0) {
            const uint32_t p0 = ((tok * n_q + qh0) * n_spans + span) * 33u;
            out4[p0 + lane] = acc0;
            if (lane == 0u) out4[p0 + 32u] = make_float4(m0, l0, 0.0f, 0.0f);
        }
        if (has_q1) {
            const uint32_t p1 = ((tok * n_q + qh1) * n_spans + span) * 33u;
            out4[p1 + lane] = acc1;
            if (lane == 0u) out4[p1 + 32u] = make_float4(m1, l1, 0.0f, 0.0f);
        }
    } else {
        if (has_q0) {
            const float inv = l0 > 0.0f ? (1.0f / l0) : 0.0f;
            out4[q_base0 + lane] = make_float4(acc0.x * inv, acc0.y * inv, acc0.z * inv, acc0.w * inv);
        }
        if (has_q1) {
            const float inv = l1 > 0.0f ? (1.0f / l1) : 0.0f;
            out4[q_base1 + lane] = make_float4(acc1.x * inv, acc1.y * inv, acc1.z * inv, acc1.w * inv);
        }
    }
}

static __global__ void k_mg_attn_combine(const float4 * __restrict__ part4,
                                  float4 * __restrict__ out4,
                                  uint32_t n_q, uint32_t n_tok, uint32_t n_spans) {
    const uint32_t qh = blockIdx.x;
    const uint32_t tok = blockIdx.y;
    if (qh >= n_q || tok >= n_tok) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t base = (tok * n_q + qh) * n_spans * 33u;

    float m_all = -3.402823466e+38f;
    for (uint32_t s = 0u; s < n_spans; s++) {
        const float4 ml = part4[base + s * 33u + 32u];
        if (ml.y > 0.0f) m_all = fmaxf(m_all, ml.x);
    }
    float l_all = 0.0f;
    float4 acc_all = make_float4(0, 0, 0, 0);
    for (uint32_t s = 0u; s < n_spans; s++) {
        const uint32_t ps = base + s * 33u;
        const float4 ml = part4[ps + 32u];
        if (ml.y > 0.0f) {
            const float e = exp2f(ml.x - m_all);
            const float4 pv = part4[ps + lane];
            l_all += ml.y * e;
            acc_all.x += pv.x * e; acc_all.y += pv.y * e;
            acc_all.z += pv.z * e; acc_all.w += pv.w * e;
        }
    }
    const float inv = l_all > 0.0f ? (1.0f / l_all) : 0.0f;
    out4[(tok * n_q + qh) * 32u + lane] = make_float4(acc_all.x * inv, acc_all.y * inv, acc_all.z * inv, acc_all.w * inv);
}

/* ---------------- BCQ Decode GEMV Kernels (M=1..15) ---------------- */

template<uint32_t LPR>
static __global__ void k_gemv_pv3(const uint4 * __restrict__ w4,
                           const uint32_t * __restrict__ w1,
                           const uint4 * __restrict__ x4,
                           const uint32_t * __restrict__ cb,
                           float * __restrict__ y,
                           uint32_t N, uint32_t K, uint32_t M,
                           uint32_t hi_off_w, uint32_t sc_off_w) {
    __shared__ uint32_t sh_cb[64];
    const uint32_t lid = threadIdx.x;
    if (lid < 64u) sh_cb[lid] = cb[128u + lid];
    __syncthreads();

    const uint32_t m = blockIdx.y;
    const uint32_t warps_per_blk = blockDim.x >> 5u;
    const uint32_t row = blockIdx.x * warps_per_blk + (lid >> 5u);
    if (m >= M || row >= N) return;

    const uint32_t lane = lid & 31u;
    constexpr uint32_t S = 32u / LPR;
    const uint32_t j = lane & (LPR - 1u);
    const uint32_t s = lane / LPR;

    const uint32_t nl = K >> 6u;
    const uint32_t ng = K >> 7u;
    const uint32_t k8 = K >> 3u;
    const uint32_t T = nl / LPR;
    const uint32_t row_w4 = row * nl;
    const uint32_t row_hi = hi_off_w + row * nl;
    const uint32_t row_h2 = row_hi + N * nl;
    const uint32_t xb8 = m * k8;

    float acc = 0.0f;
    for (uint32_t t = s; t < T; t += S) {
        const uint32_t li = t * LPR + j;
        const uint4 w = __ldg(w4 + row_w4 + li);
        const uint32_t hv  = __ldg(w1 + row_hi + li);
        const uint32_t hv2 = __ldg(w1 + row_h2 + li);
        const float sc = read_scale_f16_cu(w1, sc_off_w, row, li >> 1u, ng);

        half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
        half2 a2 = __float2half2_rn(0.0f), a3 = __float2half2_rn(0.0f);
        const uint32_t warr[4] = { w.x, w.y, w.z, w.w };
        const uint32_t xbase = xb8 + t * (8u * LPR) + j;
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; q++) {
            const uint32_t wq = warr[q];
            const uint32_t h1q = hv >> (q << 3u);
            const uint32_t h2q = hv2 >> (q << 3u);
            #pragma unroll
            for (uint32_t h = 0u; h < 2u; h++) {
                const uint4 xv = __ldg(x4 + xbase + ((q << 1u) + h) * LPR);
                const uint32_t wh = h ? (wq >> 16u) : wq;
                const uint32_t h1 = h ? (h1q >> 4u) : h1q;
                const uint32_t h2 = h ? (h2q >> 4u) : h2q;
                a0 = __hfma2(unpack_h2(sh_cb[( wh        & 15u) | ((h1 << 4u) & 16u) | ((h2 << 5u) & 32u)]), unpack_h2(xv.x), a0);
                a1 = __hfma2(unpack_h2(sh_cb[((wh >> 4u) & 15u) | ((h1 << 3u) & 16u) | ((h2 << 4u) & 32u)]), unpack_h2(xv.y), a1);
                a2 = __hfma2(unpack_h2(sh_cb[((wh >> 8u) & 15u) | ((h1 << 2u) & 16u) | ((h2 << 3u) & 32u)]), unpack_h2(xv.z), a2);
                a3 = __hfma2(unpack_h2(sh_cb[((wh >>12u) & 15u) | ((h1 << 1u) & 16u) | ((h2 << 2u) & 32u)]), unpack_h2(xv.w), a3);
            }
        }
        const float2 f0 = __half22float2(a0), f1 = __half22float2(a1);
        const float2 f2 = __half22float2(a2), f3 = __half22float2(a3);
        acc += sc * ((f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y));
    }
    acc = warp_sum(acc);
    if (lane == 0u) y[m * N + row] = acc;
}

/* 2-row-per-warp pv3 (LPR=8, M>=1) sharing x4 loads + optional contiguous split-K (KS>=1) */
template<uint32_t KS>
static __global__ void k_gemv_pv3_lpr8_2row(const uint4 * __restrict__ w4,
                                     const uint32_t * __restrict__ w1,
                                     const uint4 * __restrict__ x4,
                                     const uint32_t * __restrict__ cb,
                                     float * __restrict__ y,
                                     uint32_t N, uint32_t K, uint32_t M,
                                     uint32_t hi_off_w, uint32_t sc_off_w) {
    __shared__ uint32_t sh_cb[64];
    const uint32_t lid = threadIdx.x;
    if (lid < 64u) sh_cb[lid] = cb[128u + lid];
    __syncthreads();

    const uint32_t warps_per_blk = blockDim.x >> 5u;
    const uint32_t row0 = (blockIdx.x * warps_per_blk + (lid >> 5u)) << 1u;
    const uint32_t m = (KS > 1u) ? 0u : blockIdx.y;
    if (m >= M || row0 >= N) return;
    const uint32_t row1 = row0 + 1u;

    const uint32_t lane = lid & 31u;
    const uint32_t j = lane & 7u;
    const uint32_t s = lane >> 3u;
    const uint32_t nl = K >> 6u;
    const uint32_t ng = K >> 7u;
    const uint32_t k8 = K >> 3u;
    const uint32_t T = nl >> 3u;
    const uint32_t Nnl = N * nl;
    const uint32_t xb8 = m * k8;

    uint32_t t_lo = 0u, t_hi = T;
    const uint32_t kblk = (KS > 1u) ? blockIdx.y : 0u;
    if (KS > 1u) {
        const uint32_t t_per = (T + KS - 1u) / KS;
        t_lo = kblk * t_per;
        t_hi = min(T, t_lo + t_per);
    }

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t t = t_lo + s; t < t_hi; t += 4u) {
        const uint32_t li = (t << 3u) + j;
        const uint4 wA = __ldg(w4 + row0 * nl + li);
        const uint32_t hvA  = __ldg(w1 + hi_off_w + row0 * nl + li);
        const uint32_t hv2A = __ldg(w1 + hi_off_w + Nnl + row0 * nl + li);
        const float scA = read_scale_f16_cu(w1, sc_off_w, row0, li >> 1u, ng);
        const uint4 wB = __ldg(w4 + row1 * nl + li);
        const uint32_t hvB  = __ldg(w1 + hi_off_w + row1 * nl + li);
        const uint32_t hv2B = __ldg(w1 + hi_off_w + Nnl + row1 * nl + li);
        const float scB = read_scale_f16_cu(w1, sc_off_w, row1, li >> 1u, ng);

        half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
        half2 a2 = __float2half2_rn(0.0f), a3 = __float2half2_rn(0.0f);
        half2 b0 = __float2half2_rn(0.0f), b1 = __float2half2_rn(0.0f);
        half2 b2 = __float2half2_rn(0.0f), b3 = __float2half2_rn(0.0f);
        const uint32_t waA[4] = { wA.x, wA.y, wA.z, wA.w };
        const uint32_t waB[4] = { wB.x, wB.y, wB.z, wB.w };
        const uint32_t xbase = xb8 + (t << 6u) + j;
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; q++) {
            const uint32_t wqA = waA[q], h1qA = hvA >> (q << 3u), h2qA = hv2A >> (q << 3u);
            const uint32_t wqB = waB[q], h1qB = hvB >> (q << 3u), h2qB = hv2B >> (q << 3u);
            #pragma unroll
            for (uint32_t h = 0u; h < 2u; h++) {
                const uint4 xv = __ldg(x4 + xbase + (((q << 1u) + h) << 3u));
                const half2 x0 = unpack_h2(xv.x), x1 = unpack_h2(xv.y);
                const half2 x2 = unpack_h2(xv.z), x3 = unpack_h2(xv.w);
                {
                    const uint32_t wh = h ? (wqA >> 16u) : wqA;
                    const uint32_t h1 = h ? (h1qA >> 4u) : h1qA;
                    const uint32_t h2 = h ? (h2qA >> 4u) : h2qA;
                    a0 = __hfma2(unpack_h2(sh_cb[( wh        & 15u) | ((h1 << 4u) & 16u) | ((h2 << 5u) & 32u)]), x0, a0);
                    a1 = __hfma2(unpack_h2(sh_cb[((wh >> 4u) & 15u) | ((h1 << 3u) & 16u) | ((h2 << 4u) & 32u)]), x1, a1);
                    a2 = __hfma2(unpack_h2(sh_cb[((wh >> 8u) & 15u) | ((h1 << 2u) & 16u) | ((h2 << 3u) & 32u)]), x2, a2);
                    a3 = __hfma2(unpack_h2(sh_cb[((wh >>12u) & 15u) | ((h1 << 1u) & 16u) | ((h2 << 2u) & 32u)]), x3, a3);
                }
                {
                    const uint32_t wh = h ? (wqB >> 16u) : wqB;
                    const uint32_t h1 = h ? (h1qB >> 4u) : h1qB;
                    const uint32_t h2 = h ? (h2qB >> 4u) : h2qB;
                    b0 = __hfma2(unpack_h2(sh_cb[( wh        & 15u) | ((h1 << 4u) & 16u) | ((h2 << 5u) & 32u)]), x0, b0);
                    b1 = __hfma2(unpack_h2(sh_cb[((wh >> 4u) & 15u) | ((h1 << 3u) & 16u) | ((h2 << 4u) & 32u)]), x1, b1);
                    b2 = __hfma2(unpack_h2(sh_cb[((wh >> 8u) & 15u) | ((h1 << 2u) & 16u) | ((h2 << 3u) & 32u)]), x2, b2);
                    b3 = __hfma2(unpack_h2(sh_cb[((wh >>12u) & 15u) | ((h1 << 1u) & 16u) | ((h2 << 2u) & 32u)]), x3, b3);
                }
            }
        }
        const float2 f0 = __half22float2(a0), f1 = __half22float2(a1);
        const float2 f2 = __half22float2(a2), f3 = __half22float2(a3);
        acc0 += scA * ((f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y));
        const float2 g0 = __half22float2(b0), g1 = __half22float2(b1);
        const float2 g2 = __half22float2(b2), g3 = __half22float2(b3);
        acc1 += scB * ((g0.x + g0.y) + (g1.x + g1.y) + (g2.x + g2.y) + (g3.x + g3.y));
    }
    acc0 = warp_sum(acc0);
    acc1 = warp_sum(acc1);
    if (lane == 0u) {
        const uint32_t out_off = (KS > 1u) ? (kblk * N) : (m * N);
        y[out_off + row0] = acc0;
        y[out_off + row1] = acc1;
    }
}

/* Fused pv3 gate + up + SwiGLU for M=1 decode (shares x4 loads, skips gate/up intermediates) */
static __global__ void k_gemv_pv3_fused_gate_up_swiglu(const uint4 * __restrict__ wg4, const uint32_t * __restrict__ wg1,
                                                const uint4 * __restrict__ wu4, const uint32_t * __restrict__ wu1,
                                                const uint4 * __restrict__ x4, const uint32_t * __restrict__ cb,
                                                float * __restrict__ y, uint32_t N, uint32_t K,
                                                uint32_t hi_off_w, uint32_t sc_off_w) {
    __shared__ uint32_t sh_cb[64];
    const uint32_t lid = threadIdx.x;
    if (lid < 64u) sh_cb[lid] = cb[128u + lid];
    __syncthreads();

    const uint32_t row = (blockIdx.x << 3u) + (lid >> 5u);
    if (row >= N) return;
    const uint32_t lane = lid & 31u;
    const uint32_t j = lane & 7u;
    const uint32_t s = lane >> 3u;
    const uint32_t nl = K >> 6u;
    const uint32_t ng = K >> 7u;
    const uint32_t T = nl >> 3u;
    const uint32_t Nnl = N * nl;

    float accG = 0.0f, accU = 0.0f;
    for (uint32_t t = s; t < T; t += 4u) {
        const uint32_t li = (t << 3u) + j;
        const uint4 wA = __ldg(wg4 + row * nl + li);
        const uint32_t hvA  = __ldg(wg1 + hi_off_w + row * nl + li);
        const uint32_t hv2A = __ldg(wg1 + hi_off_w + Nnl + row * nl + li);
        const float scA = read_scale_f16_cu(wg1, sc_off_w, row, li >> 1u, ng);
        const uint4 wB = __ldg(wu4 + row * nl + li);
        const uint32_t hvB  = __ldg(wu1 + hi_off_w + row * nl + li);
        const uint32_t hv2B = __ldg(wu1 + hi_off_w + Nnl + row * nl + li);
        const float scB = read_scale_f16_cu(wu1, sc_off_w, row, li >> 1u, ng);

        half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
        half2 a2 = __float2half2_rn(0.0f), a3 = __float2half2_rn(0.0f);
        half2 b0 = __float2half2_rn(0.0f), b1 = __float2half2_rn(0.0f);
        half2 b2 = __float2half2_rn(0.0f), b3 = __float2half2_rn(0.0f);
        const uint32_t waA[4] = { wA.x, wA.y, wA.z, wA.w };
        const uint32_t waB[4] = { wB.x, wB.y, wB.z, wB.w };
        const uint32_t xbase = (t << 6u) + j;
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; q++) {
            const uint32_t wqA = waA[q], h1qA = hvA >> (q << 3u), h2qA = hv2A >> (q << 3u);
            const uint32_t wqB = waB[q], h1qB = hvB >> (q << 3u), h2qB = hv2B >> (q << 3u);
            #pragma unroll
            for (uint32_t h = 0u; h < 2u; h++) {
                const uint4 xv = __ldg(x4 + xbase + (((q << 1u) + h) << 3u));
                const half2 x0 = unpack_h2(xv.x), x1 = unpack_h2(xv.y);
                const half2 x2 = unpack_h2(xv.z), x3 = unpack_h2(xv.w);
                {
                    const uint32_t wh = h ? (wqA >> 16u) : wqA;
                    const uint32_t h1 = h ? (h1qA >> 4u) : h1qA;
                    const uint32_t h2 = h ? (h2qA >> 4u) : h2qA;
                    a0 = __hfma2(unpack_h2(sh_cb[( wh        & 15u) | ((h1 << 4u) & 16u) | ((h2 << 5u) & 32u)]), x0, a0);
                    a1 = __hfma2(unpack_h2(sh_cb[((wh >> 4u) & 15u) | ((h1 << 3u) & 16u) | ((h2 << 4u) & 32u)]), x1, a1);
                    a2 = __hfma2(unpack_h2(sh_cb[((wh >> 8u) & 15u) | ((h1 << 2u) & 16u) | ((h2 << 3u) & 32u)]), x2, a2);
                    a3 = __hfma2(unpack_h2(sh_cb[((wh >>12u) & 15u) | ((h1 << 1u) & 16u) | ((h2 << 2u) & 32u)]), x3, a3);
                }
                {
                    const uint32_t wh = h ? (wqB >> 16u) : wqB;
                    const uint32_t h1 = h ? (h1qB >> 4u) : h1qB;
                    const uint32_t h2 = h ? (h2qB >> 4u) : h2qB;
                    b0 = __hfma2(unpack_h2(sh_cb[( wh        & 15u) | ((h1 << 4u) & 16u) | ((h2 << 5u) & 32u)]), x0, b0);
                    b1 = __hfma2(unpack_h2(sh_cb[((wh >> 4u) & 15u) | ((h1 << 3u) & 16u) | ((h2 << 4u) & 32u)]), x1, b1);
                    b2 = __hfma2(unpack_h2(sh_cb[((wh >> 8u) & 15u) | ((h1 << 2u) & 16u) | ((h2 << 3u) & 32u)]), x2, b2);
                    b3 = __hfma2(unpack_h2(sh_cb[((wh >>12u) & 15u) | ((h1 << 1u) & 16u) | ((h2 << 2u) & 32u)]), x3, b3);
                }
            }
        }
        const float2 f0 = __half22float2(a0), f1 = __half22float2(a1);
        const float2 f2 = __half22float2(a2), f3 = __half22float2(a3);
        accG += scA * ((f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y));
        const float2 g0 = __half22float2(b0), g1 = __half22float2(b1);
        const float2 g2 = __half22float2(b2), g3 = __half22float2(b3);
        accU += scB * ((g0.x + g0.y) + (g1.x + g1.y) + (g2.x + g2.y) + (g3.x + g3.y));
    }
    accG = warp_sum(accG);
    accU = warp_sum(accU);
    if (lane == 0u) y[row] = (accG / (1.0f + expf(-accG))) * accU;
}

template<bool OUT_PERM, uint32_t LPR>
static __global__ void k_gemv_nf4b(const uint4 * __restrict__ w4,
                            const uint32_t * __restrict__ w1,
                            const uint4 * __restrict__ x4,
                            const uint32_t * __restrict__ cb,
                            const uint32_t * __restrict__ perm,
                            float * __restrict__ y,
                            uint32_t N, uint32_t K, uint32_t M,
                            uint32_t sc_off_w, uint32_t ldy) {
    const uint32_t lid = threadIdx.x;
    const uint32_t lane = lid & 31u;
    const uint32_t cbreg = cb[lane & 15u];

    const uint32_t m = blockIdx.y;
    const uint32_t gtid = blockIdx.x * 256u + lid;
    const uint32_t row = gtid / LPR;
    const uint32_t j = gtid & (LPR - 1u);
    if (m >= M || row >= N) return;

    const uint32_t nl = K >> 5u;
    const uint32_t ng = K >> 7u;
    const uint32_t k8 = K >> 3u;
    const uint32_t T = nl / LPR;
    const uint32_t row_w4 = row * nl;
    const uint32_t xb8 = m * k8;

    float acc = 0.0f;
    #pragma unroll 2
    for (uint32_t t = 0u; t < T; t++) {
        const uint32_t li = t * LPR + j;
        const uint4 w = __ldg(w4 + row_w4 + li);
        const float sc = read_scale_f16_cu(w1, sc_off_w, row, li >> 2u, ng);
        half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
        half2 a2 = __float2half2_rn(0.0f), a3 = __float2half2_rn(0.0f);
        const uint32_t warr[4] = { w.x, w.y, w.z, w.w };
        const uint32_t xbase = xb8 + t * (4u * LPR) + j;
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; q++) {
            const uint32_t wq = warr[q];
            const uint4 xv = __ldg(x4 + xbase + q * LPR);
            auto shf = [&](uint32_t sh) -> half {
                uint32_t u = __shfl_sync(0xffffffffu, cbreg, (wq >> sh) & 15u);
                return __ushort_as_half((uint16_t)(u & 0xffffu));
            };
            const half2 w0  = __halves2half2(shf(0u),  shf(16u));
            const half2 w1h = __halves2half2(shf(4u),  shf(20u));
            const half2 w2  = __halves2half2(shf(8u),  shf(24u));
            const half2 w3  = __halves2half2(shf(12u), shf(28u));
            a0 = __hfma2(w0,  unpack_h2(xv.x), a0);
            a1 = __hfma2(w1h, unpack_h2(xv.y), a1);
            a2 = __hfma2(w2,  unpack_h2(xv.z), a2);
            a3 = __hfma2(w3,  unpack_h2(xv.w), a3);
        }
        const float2 f0 = __half22float2(a0), f1 = __half22float2(a1);
        const float2 f2 = __half22float2(a2), f3 = __half22float2(a3);
        acc += sc * ((f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y));
    }
    #pragma unroll
    for (uint32_t off = LPR >> 1u; off > 0u; off >>= 1u) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    if (j == 0u) {
        if (OUT_PERM) y[m * ldy + perm[row]] = acc;
        else y[m * N + row] = acc;
    }
}

template<uint32_t LPR>
static __global__ void k_gemv_q6r(const uint4 * __restrict__ w4,
                           const uint2 * __restrict__ w2,
                           const uint32_t * __restrict__ w1,
                           const uint4 * __restrict__ x4,
                           float * __restrict__ y,
                           uint32_t N, uint32_t K, uint32_t M,
                           uint32_t hi_off_w, uint32_t sc_off_w) {
    const uint32_t lid = threadIdx.x;
    const uint32_t lane = lid & 31u;
    const uint32_t m = blockIdx.y;
    const uint32_t row = (blockIdx.x << 3u) + (lid >> 5u);
    if (m >= M || row >= N) return;

    constexpr uint32_t S = 32u / LPR;
    const uint32_t j = lane & (LPR - 1u);
    const uint32_t s = lane / LPR;

    const uint32_t nl = K >> 5u;
    const uint32_t ng = K >> 7u;
    const uint32_t k8 = K >> 3u;
    const uint32_t T = nl / LPR;
    const uint32_t row_w4 = row * nl;
    const uint32_t row_hi2 = (hi_off_w >> 1u) + row * nl;
    const uint32_t xb8 = m * k8;
    const half2 bias = __float2half2_rn(-1056.0f);

    float acc = 0.0f;
    for (uint32_t t = s; t < T; t += S) {
        const uint32_t li = t * LPR + j;
        const uint4 w = __ldg(w4 + row_w4 + li);
        const uint2 hv = __ldg(w2 + row_hi2 + li);
        const float sc = read_scale_f16_cu(w1, sc_off_w, row, li >> 2u, ng);
        half2 a0 = __float2half2_rn(0.0f), a1 = __float2half2_rn(0.0f);
        half2 a2 = __float2half2_rn(0.0f), a3 = __float2half2_rn(0.0f);
        const uint32_t warr[4] = { w.x, w.y, w.z, w.w };
        const uint32_t xbase = xb8 + t * (4u * LPR) + j;
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; q++) {
            const uint4 xv = __ldg(x4 + xbase + q * LPR);
            const uint32_t wq = warr[q];
            const uint32_t hw = (q < 2u) ? hv.x : hv.y;
            const uint32_t h  = (q & 1u) ? (hw >> 8u) : hw;
            const half2 w0 = __hadd2(unpack_h2(( wq         & 0x000F000Fu) | ((h << 4u) & 0x00300030u) | 0x64006400u), bias);
            const half2 w1h = __hadd2(unpack_h2(((wq >>  4u) & 0x000F000Fu) | ((h << 2u) & 0x00300030u) | 0x64006400u), bias);
            const half2 w2h = __hadd2(unpack_h2(((wq >>  8u) & 0x000F000Fu) | ( h        & 0x00300030u) | 0x64006400u), bias);
            const half2 w3 = __hadd2(unpack_h2(((wq >> 12u) & 0x000F000Fu) | ((h >> 2u) & 0x00300030u) | 0x64006400u), bias);
            a0 = __hfma2(w0,  unpack_h2(xv.x), a0);
            a1 = __hfma2(w1h, unpack_h2(xv.y), a1);
            a2 = __hfma2(w2h, unpack_h2(xv.z), a2);
            a3 = __hfma2(w3,  unpack_h2(xv.w), a3);
        }
        const float2 f0 = __half22float2(a0), f1 = __half22float2(a1);
        const float2 f2 = __half22float2(a2), f3 = __half22float2(a3);
        acc += sc * ((f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y));
    }
    acc = warp_sum(acc);
    if (lane == 0u) y[m * N + row] = acc;
}

template<bool OUT_PERM>
static __global__ void k_gemv_q8r_f32(const uint4 * __restrict__ w4,
                               const uint32_t * __restrict__ w1,
                               const float4 * __restrict__ x4,
                               const uint32_t * __restrict__ perm,
                               float * __restrict__ y,
                               uint32_t N, uint32_t K, uint32_t M,
                               uint32_t sc_off_w, uint32_t ldy) {
    const uint32_t m = blockIdx.y;
    const uint32_t gtid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = gtid >> 5u;
    const uint32_t j = gtid & 31u;
    if (m >= M || row >= N) return;

    const uint32_t nl = K >> 4u;
    const uint32_t ng = K >> 7u;
    const uint32_t k4 = K >> 2u;
    const uint32_t row_w4 = row * nl;
    const uint32_t xb4 = m * k4;

    float acc = 0.0f;
    for (uint32_t li = j; li < nl; li += 32u) {
        const uint4 w = __ldg(w4 + row_w4 + li);
        const float sc = read_scale_f16_cu(w1, sc_off_w, row, li >> 3u, ng);
        const uint32_t warr[4] = { w.x, w.y, w.z, w.w };
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; q++) {
            const float4 xv = __ldg(x4 + xb4 + li * 4u + q);
            const int32_t wi = (int32_t)warr[q];
            sum += (float)(int8_t)(wi & 0xff) * xv.x
                 + (float)(int8_t)((wi >> 8) & 0xff) * xv.y
                 + (float)(int8_t)((wi >> 16) & 0xff) * xv.z
                 + (float)(int8_t)((wi >> 24) & 0xff) * xv.w;
        }
        acc += sc * sum;
    }
    acc = warp_sum(acc);
    if (j == 0u) {
        if (OUT_PERM) y[m * ldy + perm[row]] = acc;
        else y[m * N + row] = acc;
    }
}

/* ---------------- Strip Dequantize to FP16 for cuBLAS Tensor Core Prefill ---------------- */

static __global__ void k_dequant_pv3_to_f16(const uint4 * __restrict__ w4,
                                     const uint32_t * __restrict__ w1,
                                     const uint32_t * __restrict__ cb,
                                     uint4 * __restrict__ out4,
                                     uint32_t row0, uint32_t strip_N, uint32_t N_tot,
                                     uint32_t K, uint32_t hi_off_w, uint32_t sc_off_w, uint32_t lpr) {
    __shared__ uint32_t sh_cb[64][32];
    const uint32_t lid = threadIdx.x;
    const uint32_t lane = lid & 31u;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; k++) {
        const uint32_t idx = (k << 3u) | (lid >> 5u);
        sh_cb[idx][lane] = cb[128u + idx];
    }
    __syncthreads();

    const uint32_t nl = K >> 6u;
    const uint32_t ng = K >> 7u;
    const uint32_t k8 = K >> 3u;
    const uint32_t tid = blockIdx.x * 256u + lid;
    const uint32_t r_loc = tid / nl;
    const uint32_t li = tid % nl;
    if (r_loc >= strip_N) return;

    const uint32_t row = row0 + r_loc;
    const uint32_t t = li / lpr;
    const uint32_t j = li & (lpr - 1u);
    const uint4 w = __ldg(w4 + row * nl + li);
    const uint32_t hv  = __ldg(w1 + hi_off_w + row * nl + li);
    const uint32_t hv2 = __ldg(w1 + hi_off_w + N_tot * nl + row * nl + li);
    const half2 sc2 = __float2half2_rn(read_scale_f16_cu(w1, sc_off_w, row, li >> 1u, ng));
    const uint32_t warr[4] = { w.x, w.y, w.z, w.w };

    #pragma unroll
    for (uint32_t q = 0u; q < 4u; q++) {
        const uint32_t wq = warr[q];
        #pragma unroll
        for (uint32_t h = 0u; h < 2u; h++) {
            const uint32_t pp0 = h << 2u;
            const uint32_t b0  = (q << 3u) + pp0;
            half2 p0 = __hmul2(unpack_h2(sh_cb[((wq >> (4u*(pp0+0u))) & 15u) | (((hv>>(b0+0u))&1u)<<4u) | (((hv2>>(b0+0u))&1u)<<5u)][lane]), sc2);
            half2 p1 = __hmul2(unpack_h2(sh_cb[((wq >> (4u*(pp0+1u))) & 15u) | (((hv>>(b0+1u))&1u)<<4u) | (((hv2>>(b0+1u))&1u)<<5u)][lane]), sc2);
            half2 p2 = __hmul2(unpack_h2(sh_cb[((wq >> (4u*(pp0+2u))) & 15u) | (((hv>>(b0+2u))&1u)<<4u) | (((hv2>>(b0+2u))&1u)<<5u)][lane]), sc2);
            half2 p3 = __hmul2(unpack_h2(sh_cb[((wq >> (4u*(pp0+3u))) & 15u) | (((hv>>(b0+3u))&1u)<<4u) | (((hv2>>(b0+3u))&1u)<<5u)][lane]), sc2);
            uint4 pack;
            pack.x = *reinterpret_cast<uint32_t *>(&p0);
            pack.y = *reinterpret_cast<uint32_t *>(&p1);
            pack.z = *reinterpret_cast<uint32_t *>(&p2);
            pack.w = *reinterpret_cast<uint32_t *>(&p3);
            out4[r_loc * k8 + (t * 8u + (q << 1u) + h) * lpr + j] = pack;
        }
    }
}

static __global__ void k_dequant_nf4b_to_f16(const uint4 * __restrict__ w4,
                                      const uint32_t * __restrict__ w1,
                                      const uint32_t * __restrict__ cb,
                                      uint4 * __restrict__ out4,
                                      uint32_t row0, uint32_t strip_N,
                                      uint32_t K, uint32_t sc_off_w, uint32_t lpr) {
    const uint32_t cbreg = cb[threadIdx.x & 15u];
    const uint32_t nl = K >> 5u;
    const uint32_t ng = K >> 7u;
    const uint32_t k8 = K >> 3u;
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r_loc = tid / nl;
    const uint32_t li = tid % nl;
    if (r_loc >= strip_N) return;

    const uint32_t row = row0 + r_loc;
    const uint32_t t = li / lpr;
    const uint32_t j = li % lpr;
    const uint4 w = __ldg(w4 + row * nl + li);
    const half2 sc2 = __float2half2_rn(read_scale_f16_cu(w1, sc_off_w, row, li >> 2u, ng));
    const uint32_t warr[4] = { w.x, w.y, w.z, w.w };

    #pragma unroll
    for (uint32_t q = 0u; q < 4u; q++) {
        const uint32_t wq = warr[q];
        auto shf = [&](uint32_t sh) -> half {
            uint32_t u = __shfl_sync(0xffffffffu, cbreg, (wq >> sh) & 15u);
            return __ushort_as_half((uint16_t)(u & 0xffffu));
        };
        half2 p0 = __hmul2(__halves2half2(shf(0u),  shf(16u)), sc2);
        half2 p1 = __hmul2(__halves2half2(shf(4u),  shf(20u)), sc2);
        half2 p2 = __hmul2(__halves2half2(shf(8u),  shf(24u)), sc2);
        half2 p3 = __hmul2(__halves2half2(shf(12u), shf(28u)), sc2);
        uint4 pack;
        pack.x = *reinterpret_cast<uint32_t *>(&p0);
        pack.y = *reinterpret_cast<uint32_t *>(&p1);
        pack.z = *reinterpret_cast<uint32_t *>(&p2);
        pack.w = *reinterpret_cast<uint32_t *>(&p3);
        out4[r_loc * k8 + (t * 4u + q) * lpr + j] = pack;
    }
}

static __global__ void k_dequant_q6r_to_f16(const uint4 * __restrict__ w4,
                                     const uint2 * __restrict__ w2,
                                     const uint32_t * __restrict__ w1,
                                     uint4 * __restrict__ out4,
                                     uint32_t row0, uint32_t strip_N,
                                     uint32_t K, uint32_t hi_off_w, uint32_t sc_off_w, uint32_t lpr) {
    const uint32_t nl = K >> 5u;
    const uint32_t ng = K >> 7u;
    const uint32_t k8 = K >> 3u;
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r_loc = tid / nl;
    const uint32_t li = tid % nl;
    if (r_loc >= strip_N) return;

    const uint32_t row = row0 + r_loc;
    const uint32_t t = li / lpr;
    const uint32_t j = li % lpr;
    const uint4 w = __ldg(w4 + row * nl + li);
    const uint2 hv = __ldg(w2 + (hi_off_w >> 1u) + row * nl + li);
    const half2 sc2 = __float2half2_rn(read_scale_f16_cu(w1, sc_off_w, row, li >> 2u, ng));
    const half2 bias = __float2half2_rn(-1056.0f);
    const uint32_t warr[4] = { w.x, w.y, w.z, w.w };

    #pragma unroll
    for (uint32_t q = 0u; q < 4u; q++) {
        const uint32_t wq = warr[q];
        const uint32_t hw = (q < 2u) ? hv.x : hv.y;
        const uint32_t h  = (q & 1u) ? (hw >> 8u) : hw;
        half2 p0 = __hmul2(__hadd2(unpack_h2(( wq         & 0x000F000Fu) | ((h << 4u) & 0x00300030u) | 0x64006400u), bias), sc2);
        half2 p1 = __hmul2(__hadd2(unpack_h2(((wq >>  4u) & 0x000F000Fu) | ((h << 2u) & 0x00300030u) | 0x64006400u), bias), sc2);
        half2 p2 = __hmul2(__hadd2(unpack_h2(((wq >>  8u) & 0x000F000Fu) | ( h        & 0x00300030u) | 0x64006400u), bias), sc2);
        half2 p3 = __hmul2(__hadd2(unpack_h2(((wq >> 12u) & 0x000F000Fu) | ((h >> 2u) & 0x00300030u) | 0x64006400u), bias), sc2);
        uint4 pack;
        pack.x = *reinterpret_cast<uint32_t *>(&p0);
        pack.y = *reinterpret_cast<uint32_t *>(&p1);
        pack.z = *reinterpret_cast<uint32_t *>(&p2);
        pack.w = *reinterpret_cast<uint32_t *>(&p3);
        out4[r_loc * k8 + (t * 4u + q) * lpr + j] = pack;
    }
}

static __global__ void k_dequant_q8r_to_f16(const uint4 * __restrict__ w4,
                                     const uint32_t * __restrict__ w1,
                                     uint4 * __restrict__ out4,
                                     uint32_t row0, uint32_t strip_N,
                                     uint32_t K, uint32_t sc_off_w) {
    const uint32_t nl = K >> 4u;
    const uint32_t ng = K >> 7u;
    const uint32_t k8 = K >> 3u;
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r_loc = tid / nl;
    const uint32_t li = tid % nl;
    if (r_loc >= strip_N) return;

    const uint32_t row = row0 + r_loc;
    const uint4 w = __ldg(w4 + row * nl + li);
    const float sc = read_scale_f16_cu(w1, sc_off_w, row, li >> 3u, ng);
    const uint32_t warr[4] = { w.x, w.y, w.z, w.w };

    uint4 pack[2];
    #pragma unroll
    for (uint32_t p = 0u; p < 2u; p++) {
        int32_t a = (int32_t)warr[p * 2u + 0u];
        int32_t b = (int32_t)warr[p * 2u + 1u];
        half2 h0 = __floats2half2_rn((float)(int8_t)(a & 0xff) * sc, (float)(int8_t)((a >> 8) & 0xff) * sc);
        half2 h1 = __floats2half2_rn((float)(int8_t)((a >> 16) & 0xff) * sc, (float)(int8_t)((a >> 24) & 0xff) * sc);
        half2 h2 = __floats2half2_rn((float)(int8_t)(b & 0xff) * sc, (float)(int8_t)((b >> 8) & 0xff) * sc);
        half2 h3 = __floats2half2_rn((float)(int8_t)((b >> 16) & 0xff) * sc, (float)(int8_t)((b >> 24) & 0xff) * sc);
        pack[p].x = *reinterpret_cast<uint32_t *>(&h0);
        pack[p].y = *reinterpret_cast<uint32_t *>(&h1);
        pack[p].z = *reinterpret_cast<uint32_t *>(&h2);
        pack[p].w = *reinterpret_cast<uint32_t *>(&h3);
    }
    out4[r_loc * k8 + li * 2u + 0u] = pack[0];
    out4[r_loc * k8 + li * 2u + 1u] = pack[1];
}

/* ---------------- Host dispatch helpers ---------------- */

static void cuda_prep_x16(p36_mg_cuda_ctx *c, const float *d_x, uint32_t M, uint32_t K,
                          uint32_t do_rot, uint32_t signs_off) {
    if (c->x16_src == d_x && c->x16_M == M && c->x16_K == K &&
        c->x16_rot == do_rot && (!do_rot || c->x16_soff == signs_off)) {
        return;
    }
    const uint32_t n_threads = M * K;
    k_wht32_f32_to_f16<<<(n_threads + 255u) >> 8u, 256u, 0, c->stream>>>(
        d_x, c->d_signs, (half2 *)c->d_x16, M, K, do_rot, signs_off);
    c->x16_src = d_x; c->x16_M = M; c->x16_K = K; c->x16_rot = do_rot; c->x16_soff = signs_off;
}

static int cuda_run_dense(p36_mg_cuda_ctx *c, float *d_out, const float *d_x,
                          int32_t dense_id, uint32_t M) {
    if (dense_id < 0 || (uint32_t)dense_id >= c->n_dense) return -1;
    const CudaDense *d = &c->dense[dense_id];
    const bool has_perm = (d->d_perm != NULL);

    /* Fast path: unrotated q8r at small M reads f32 directly (no wht32) */
    if (d->codec_id == 8u && !d->rotate && M < 16u) {
        const uint32_t blk = (d->N <= 512u) ? 64u : 256u;
        const uint32_t rows_per_blk = blk >> 5u;
        dim3 grid((d->N + rows_per_blk - 1u) / rows_per_blk, M, 1u);
        if (has_perm) {
            k_gemv_q8r_f32<true><<<grid, blk, 0, c->stream>>>(
                (const uint4 *)d->d_buf, (const uint32_t *)d->d_buf,
                (const float4 *)d_x, d->d_perm, d_out, d->N, d->K, M, d->sc_off_w, d->ldy);
        } else {
            k_gemv_q8r_f32<false><<<grid, blk, 0, c->stream>>>(
                (const uint4 *)d->d_buf, (const uint32_t *)d->d_buf,
                (const float4 *)d_x, NULL, d_out, d->N, d->K, M, d->sc_off_w, d->N);
        }
        return 0;
    }

    cuda_prep_x16(c, d_x, M, d->K, (uint32_t)(d->rotate ? 1 : 0), d->signs_off);

    /* Prefill (M >= 16, non-perm): strip dequant to FP16 + cuBLAS FP16 Tensor Core GEMM */
    if (M >= 16u && !has_perm) {
        const float one = 1.0f, zero = 0.0f;
        for (uint32_t n0 = 0u; n0 < d->N; n0 += MG_CUDA_STRIP_N) {
            const uint32_t sn = (d->N - n0 < MG_CUDA_STRIP_N) ? (d->N - n0) : MG_CUDA_STRIP_N;
            if (d->codec_id == 4u) {
                const uint32_t tot = sn * (d->K >> 6u);
                k_dequant_pv3_to_f16<<<(tot + 255u) >> 8u, 256u, 0, c->stream>>>(
                    (const uint4 *)d->d_buf, (const uint32_t *)d->d_buf, c->d_cb,
                    (uint4 *)c->d_w16, n0, sn, d->N, d->K, d->hi_off_w, d->sc_off_w, d->lpr);
            } else if (d->codec_id == 6u) {
                const uint32_t tot = sn * (d->K >> 5u);
                k_dequant_nf4b_to_f16<<<(tot + 255u) >> 8u, 256u, 0, c->stream>>>(
                    (const uint4 *)d->d_buf, (const uint32_t *)d->d_buf, c->d_cb,
                    (uint4 *)c->d_w16, n0, sn, d->K, d->sc_off_w, d->lpr);
            } else if (d->codec_id == 7u) {
                const uint32_t tot = sn * (d->K >> 5u);
                k_dequant_q6r_to_f16<<<(tot + 255u) >> 8u, 256u, 0, c->stream>>>(
                    (const uint4 *)d->d_buf, (const uint2 *)d->d_buf, (const uint32_t *)d->d_buf,
                    (uint4 *)c->d_w16, n0, sn, d->K, d->hi_off_w, d->sc_off_w, d->lpr);
            } else if (d->codec_id == 8u) {
                const uint32_t tot = sn * (d->K >> 4u);
                k_dequant_q8r_to_f16<<<(tot + 255u) >> 8u, 256u, 0, c->stream>>>(
                    (const uint4 *)d->d_buf, (const uint32_t *)d->d_buf,
                    (uint4 *)c->d_w16, n0, sn, d->K, d->sc_off_w);
            } else {
                return -1;
            }
            cublasStatus_t st = cublasGemmEx(
                c->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                (int)sn, (int)M, (int)d->K,
                &one,
                c->d_w16, CUDA_R_16F, (int)d->K,
                c->d_x16, CUDA_R_16F, (int)d->K,
                &zero,
                d_out + n0, CUDA_R_32F, (int)d->N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (st != CUBLAS_STATUS_SUCCESS) {
                fprintf(stderr, "p36-cuda: cublasGemmEx failed (%d)\n", (int)st);
                return -1;
            }
        }
        return 0;
    }

    /* Decode / small M: native templated GEMV */
    const uint32_t lpr = d->lpr ? d->lpr : 32u;
    if (d->codec_id == 4u) {
        if (lpr == 8u && (d->N & 1u) == 0u) {
            dim3 grid((d->N + 7u) >> 3u, M, 1u);
            k_gemv_pv3_lpr8_2row<1u><<<grid, 128u, 0, c->stream>>>((const uint4 *)d->d_buf, (const uint32_t *)d->d_buf, (const uint4 *)c->d_x16, c->d_cb, d_out, d->N, d->K, M, d->hi_off_w, d->sc_off_w);
        } else {
            dim3 grid((d->N + 7u) >> 3u, M, 1u);
            if (lpr == 8u)       k_gemv_pv3<8u><<<grid, 256u, 0, c->stream>>>((const uint4 *)d->d_buf, (const uint32_t *)d->d_buf, (const uint4 *)c->d_x16, c->d_cb, d_out, d->N, d->K, M, d->hi_off_w, d->sc_off_w);
            else if (lpr == 16u) k_gemv_pv3<16u><<<grid, 256u, 0, c->stream>>>((const uint4 *)d->d_buf, (const uint32_t *)d->d_buf, (const uint4 *)c->d_x16, c->d_cb, d_out, d->N, d->K, M, d->hi_off_w, d->sc_off_w);
            else                 k_gemv_pv3<32u><<<grid, 256u, 0, c->stream>>>((const uint4 *)d->d_buf, (const uint32_t *)d->d_buf, (const uint4 *)c->d_x16, c->d_cb, d_out, d->N, d->K, M, d->hi_off_w, d->sc_off_w);
        }
    } else if (d->codec_id == 6u) {
        const uint32_t rows_per_blk = 256u / lpr;
        dim3 grid((d->N + rows_per_blk - 1u) / rows_per_blk, M, 1u);
        if (has_perm) {
            if (lpr == 16u) k_gemv_nf4b<true, 16u><<<grid, 256u, 0, c->stream>>>((const uint4 *)d->d_buf, (const uint32_t *)d->d_buf, (const uint4 *)c->d_x16, c->d_cb, d->d_perm, d_out, d->N, d->K, M, d->sc_off_w, d->ldy);
            else if (lpr == 8u) k_gemv_nf4b<true, 8u><<<grid, 256u, 0, c->stream>>>((const uint4 *)d->d_buf, (const uint32_t *)d->d_buf, (const uint4 *)c->d_x16, c->d_cb, d->d_perm, d_out, d->N, d->K, M, d->sc_off_w, d->ldy);
            else k_gemv_nf4b<true, 32u><<<grid, 256u, 0, c->stream>>>((const uint4 *)d->d_buf, (const uint32_t *)d->d_buf, (const uint4 *)c->d_x16, c->d_cb, d->d_perm, d_out, d->N, d->K, M, d->sc_off_w, d->ldy);
        } else {
            if (lpr == 16u) k_gemv_nf4b<false, 16u><<<grid, 256u, 0, c->stream>>>((const uint4 *)d->d_buf, (const uint32_t *)d->d_buf, (const uint4 *)c->d_x16, c->d_cb, NULL, d_out, d->N, d->K, M, d->sc_off_w, d->N);
            else if (lpr == 8u) k_gemv_nf4b<false, 8u><<<grid, 256u, 0, c->stream>>>((const uint4 *)d->d_buf, (const uint32_t *)d->d_buf, (const uint4 *)c->d_x16, c->d_cb, NULL, d_out, d->N, d->K, M, d->sc_off_w, d->N);
            else k_gemv_nf4b<false, 32u><<<grid, 256u, 0, c->stream>>>((const uint4 *)d->d_buf, (const uint32_t *)d->d_buf, (const uint4 *)c->d_x16, c->d_cb, NULL, d_out, d->N, d->K, M, d->sc_off_w, d->N);
        }
    } else if (d->codec_id == 7u) {
        dim3 grid((d->N + 7u) >> 3u, M, 1u);
        if (lpr == 32u)      k_gemv_q6r<32u><<<grid, 256u, 0, c->stream>>>((const uint4 *)d->d_buf, (const uint2 *)d->d_buf, (const uint32_t *)d->d_buf, (const uint4 *)c->d_x16, d_out, d->N, d->K, M, d->hi_off_w, d->sc_off_w);
        else if (lpr == 16u) k_gemv_q6r<16u><<<grid, 256u, 0, c->stream>>>((const uint4 *)d->d_buf, (const uint2 *)d->d_buf, (const uint32_t *)d->d_buf, (const uint4 *)c->d_x16, d_out, d->N, d->K, M, d->hi_off_w, d->sc_off_w);
        else                 k_gemv_q6r<8u><<<grid, 256u, 0, c->stream>>>((const uint4 *)d->d_buf, (const uint2 *)d->d_buf, (const uint32_t *)d->d_buf, (const uint4 *)c->d_x16, d_out, d->N, d->K, M, d->hi_off_w, d->sc_off_w);
    } else {
        return -1;
    }
    return 0;
}

/* ---------------- C API ---------------- */

extern "C" {

p36_mg_cuda_ctx *p36_mg_cuda_create(int device_id, uint32_t stage_lo, uint32_t stage_hi,
                                    uint32_t max_ctx, uint32_t max_chunk,
                                    uint32_t n_layer, uint32_t H, uint32_t I,
                                    uint32_t n_q, uint32_t n_kv, uint32_t head_dim,
                                    uint32_t n_vocab, uint32_t swa_win,
                                    float rms_eps, float post_norm_eps, float qk_scale,
                                    float rope_theta, float out_mult, float softcap) {
    if (cudaSetDevice(device_id) != cudaSuccess) {
        fprintf(stderr, "p36-cuda: cudaSetDevice(%d) failed\n", device_id);
        return NULL;
    }
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device_id);
    fprintf(stderr, "p36: CUDA backend device %d: %s (SM %d.%d, %.2f GiB VRAM, %d SMs)\n",
            device_id, prop.name, prop.major, prop.minor,
            (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), prop.multiProcessorCount);

    p36_mg_cuda_ctx *c = (p36_mg_cuda_ctx *)calloc(1, sizeof(*c));
    if (!c) return NULL;
    c->device_id = device_id;
    c->stage_lo = stage_lo;
    c->stage_hi = stage_hi;
    c->n_layer = n_layer;
    c->H = H; c->I = I;
    c->n_q = n_q; c->n_kv = n_kv; c->head_dim = head_dim;
    c->Q = n_q * head_dim;
    c->KV = n_kv * head_dim;
    c->n_vocab = n_vocab;
    c->swa_win = swa_win;
    c->max_ctx = max_ctx;
    c->max_chunk = (max_chunk > 0 && max_chunk <= 512u) ? max_chunk : 256u;
    c->rms_eps = rms_eps;
    c->post_norm_eps = post_norm_eps;
    c->qk_scale = qk_scale;
    c->rope_theta = rope_theta;
    c->out_mult = out_mult;
    c->softcap = softcap;
    c->lm_hot_id = -1;
    c->lm_cold_id = -1;
    for (int i = 0; i < MG_CUDA_MAX_LAYERS; i++)
        for (int j = 0; j < 8; j++) c->layer_proj[i][j] = -1;

    if (cudaStreamCreate(&c->stream) != cudaSuccess ||
        cublasCreate(&c->cublas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(c->cublas, c->stream) != CUBLAS_STATUS_SUCCESS) {
        p36_mg_cuda_destroy(c);
        return NULL;
    }
    cublasSetMathMode(c->cublas, CUBLAS_DEFAULT_MATH);

    const uint64_t mc = c->max_chunk;
    bool ok = true;
    ok &= (cudaMalloc(&c->d_h,         mc * H * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_norm,      mc * H * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_q,         mc * c->Q * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_k,         mc * c->KV * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_v,         mc * c->KV * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_attn_gate, mc * c->Q * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_attn_out,  mc * c->Q * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_proj_out,  mc * H * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_mlp_gate,  mc * I * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_mlp_up,    mc * I * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_mlp_mid,   mc * I * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_x16,       mc * (I > H ? I : H) * sizeof(half)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_w16,       (uint64_t)MG_CUDA_STRIP_N * (I > H ? I : H) * sizeof(half)) == cudaSuccess);
    ok &= (cudaMalloc(&c->d_attn_part, (uint64_t)n_q * 64u * 33u * 4u * sizeof(float)) == cudaSuccess);
    ok &= (cudaMallocHost(&c->h_stage, mc * H * sizeof(float)) == cudaSuccess);
    if (stage_hi == n_layer) {
        ok &= (cudaMalloc(&c->d_logits, (uint64_t)n_vocab * sizeof(float)) == cudaSuccess);
        ok &= (cudaMalloc(&c->d_top1, sizeof(int32_t)) == cudaSuccess);
    }
    for (uint32_t il = stage_lo; il < stage_hi && ok; il++) {
        const bool is_swa = ((il % 4u) != 3u);
        const uint32_t cap = is_swa ? swa_win * 2u : max_ctx; /* P36_MG_SWA_RING */
        const uint64_t kb = (uint64_t)cap * c->KV * sizeof(half);
        ok &= (cudaMalloc(&c->d_kv_k[il], kb) == cudaSuccess);
        ok &= (cudaMalloc(&c->d_kv_v[il], kb) == cudaSuccess);
    }
    if (!ok) {
        fprintf(stderr, "p36-cuda: VRAM allocation failed\n");
        p36_mg_cuda_destroy(c);
        return NULL;
    }
    return c;
}

void p36_mg_cuda_destroy(p36_mg_cuda_ctx *c) {
    if (!c) return;
    cudaSetDevice(c->device_id);
    if (c->stream) cudaStreamSynchronize(c->stream);
    for (uint32_t i = 0; i < c->n_dense; i++) cudaFree(c->dense[i].d_buf);
    for (uint32_t il = 0; il < MG_CUDA_MAX_LAYERS; il++) {
        for (int k = 0; k < 4; k++) cudaFree(c->d_layer_norms[il][k]);
        cudaFree(c->d_kv_k[il]);
        cudaFree(c->d_kv_v[il]);
    }
    cudaFree(c->d_cb);
    cudaFree(c->d_signs);
    cudaFree(c->d_out_norm);
    cudaFree(c->d_hb_perm_hot);
    cudaFree(c->d_hb_perm_cold);
    cudaFree(c->d_h); cudaFree(c->d_norm); cudaFree(c->d_q); cudaFree(c->d_k); cudaFree(c->d_v);
    cudaFree(c->d_attn_gate); cudaFree(c->d_attn_out); cudaFree(c->d_proj_out);
    cudaFree(c->d_mlp_gate); cudaFree(c->d_mlp_up); cudaFree(c->d_mlp_mid);
    cudaFree(c->d_x16); cudaFree(c->d_w16); cudaFree(c->d_attn_part);
    cudaFree(c->d_logits); cudaFree(c->d_top1);
    if (c->h_stage) cudaFreeHost(c->h_stage);
    if (c->cublas) cublasDestroy(c->cublas);
    if (c->stream) cudaStreamDestroy(c->stream);
    free(c);
}

int p36_mg_cuda_set_codebooks(p36_mg_cuda_ctx *c, const uint32_t *cb_words_256) {
    if (!c || !cb_words_256) return -1;
    cudaSetDevice(c->device_id);
    CUDA_CHK(cudaMalloc(&c->d_cb, 256u * sizeof(uint32_t)));
    CUDA_CHK(cudaMemcpy(c->d_cb, cb_words_256, 256u * sizeof(uint32_t), cudaMemcpyHostToDevice));
    return 0;
}

int p36_mg_cuda_set_signs(p36_mg_cuda_ctx *c, const uint32_t *signs, uint32_t n_words) {
    if (!c || !signs || !n_words) return 0;
    cudaSetDevice(c->device_id);
    CUDA_CHK(cudaMalloc(&c->d_signs, (uint64_t)n_words * sizeof(uint32_t)));
    CUDA_CHK(cudaMemcpy(c->d_signs, signs, (uint64_t)n_words * sizeof(uint32_t), cudaMemcpyHostToDevice));
    return 0;
}

int p36_mg_cuda_set_output_norm(p36_mg_cuda_ctx *c, const float *w, uint32_t H) {
    if (!c || !w) return -1;
    cudaSetDevice(c->device_id);
    CUDA_CHK(cudaMalloc(&c->d_out_norm, (uint64_t)H * sizeof(float)));
    CUDA_CHK(cudaMemcpy(c->d_out_norm, w, (uint64_t)H * sizeof(float), cudaMemcpyHostToDevice));
    return 0;
}

int p36_mg_cuda_set_layer_norms(p36_mg_cuda_ctx *c, uint32_t il,
                                const float *in_norm, const float *post_attn,
                                const float *pre_ffn, const float *post_ffn) {
    if (!c || il >= MG_CUDA_MAX_LAYERS) return -1;
    cudaSetDevice(c->device_id);
    const float *src[4] = { in_norm, post_attn, pre_ffn, post_ffn };
    for (int k = 0; k < 4; k++) {
        CUDA_CHK(cudaMalloc(&c->d_layer_norms[il][k], (uint64_t)c->H * sizeof(float)));
        CUDA_CHK(cudaMemcpy(c->d_layer_norms[il][k], src[k], (uint64_t)c->H * sizeof(float), cudaMemcpyHostToDevice));
    }
    return 0;
}

int32_t p36_mg_cuda_register_dense(p36_mg_cuda_ctx *c, const void *data, uint64_t bytes,
                                   uint32_t codec_id, uint32_t N, uint32_t K,
                                   uint32_t hi_off_w, uint32_t sc_off_w,
                                   uint32_t lpr, uint32_t signs_off, int rotate) {
    if (!c || !data || !bytes || c->n_dense >= MG_CUDA_MAX_DENSE) return -1;
    cudaSetDevice(c->device_id);
    void *dbuf = NULL;
    if (cudaMalloc(&dbuf, (size_t)bytes) != cudaSuccess) return -1;
    if (cudaMemcpy(dbuf, data, (size_t)bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dbuf);
        return -1;
    }
    int32_t id = (int32_t)c->n_dense++;
    c->dense[id] = CudaDense{
        dbuf, bytes, codec_id, N, K, hi_off_w, sc_off_w, lpr, signs_off, rotate, NULL, N, -1
    };
    return id;
}

int p36_mg_cuda_bind_layer_proj(p36_mg_cuda_ctx *c, uint32_t il, int slot, int32_t dense_id) {
    if (!c || il >= MG_CUDA_MAX_LAYERS || slot < 0 || slot >= 8) return -1;
    c->layer_proj[il][slot] = dense_id;
    return 0;
}

int p36_mg_cuda_bind_lm_head(p36_mg_cuda_ctx *c, int32_t hot_id, int32_t cold_id,
                             const uint32_t *perm, uint32_t V) {
    if (!c || hot_id < 0 || (uint32_t)hot_id >= c->n_dense) return -1;
    c->lm_hot_id = hot_id;
    c->lm_cold_id = cold_id;
    if (cold_id >= 0 && perm) {
        cudaSetDevice(c->device_id);
        const uint32_t n_hot = c->dense[hot_id].N;
        const uint32_t n_cold = c->dense[cold_id].N;
        CUDA_CHK(cudaMalloc(&c->d_hb_perm_hot, (uint64_t)n_hot * sizeof(uint32_t)));
        CUDA_CHK(cudaMalloc(&c->d_hb_perm_cold, (uint64_t)n_cold * sizeof(uint32_t)));
        CUDA_CHK(cudaMemcpy(c->d_hb_perm_hot, perm, (uint64_t)n_hot * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHK(cudaMemcpy(c->d_hb_perm_cold, perm + n_hot, (uint64_t)n_cold * sizeof(uint32_t), cudaMemcpyHostToDevice));
        c->dense[hot_id].d_perm = c->d_hb_perm_hot;
        c->dense[hot_id].ldy = V;
        c->dense[hot_id].cold_id = cold_id;
        c->dense[cold_id].d_perm = c->d_hb_perm_cold;
        c->dense[cold_id].ldy = V;
    }
    return 0;
}

void p36_mg_cuda_reset_kv(p36_mg_cuda_ctx *c) {
    if (!c) return;
    c->x16_src = NULL;
}

int p36_mg_cuda_forward(p36_mg_cuda_ctx *c,
                        const uint16_t *emb_table_bf16, const int *tokens,
                        uint32_t n_tok, uint32_t pos0,
                        const float *h_in, float *h_out,
                        int compute_logits, int32_t *top1_id_out, float *logits_out,
                        char *err, size_t errlen) {
    if (!c || n_tok == 0u || n_tok > c->max_chunk) {
        if (err && errlen) snprintf(err, errlen, "cuda bad n_tok=%u (cap=%u)", n_tok, c ? c->max_chunk : 0u);
        return -1;
    }
    if (pos0 + n_tok > c->max_ctx) {
        if (err && errlen) snprintf(err, errlen, "cuda ctx overflow %u > %u", pos0 + n_tok, c->max_ctx);
        return -1;
    }
    cudaSetDevice(c->device_id);
    c->x16_src = NULL;

    const uint32_t H = c->H, Q = c->Q, I = c->I;
    const size_t hbytes = (size_t)n_tok * H * sizeof(float);

    if (c->stage_lo == 0u) {
        if (!emb_table_bf16 || !tokens) {
            if (err && errlen) snprintf(err, errlen, "cuda missing tokens/embed");
            return -1;
        }
        for (uint32_t t = 0; t < n_tok; t++) {
            uint32_t tid = (uint32_t)tokens[t];
            if (tid >= c->n_vocab) tid = 0u;
            const uint16_t *src = emb_table_bf16 + (uint64_t)tid * H;
            float *dst = c->h_stage + (uint64_t)t * H;
            for (uint32_t i = 0; i < H; i++) {
                uint32_t u = (uint32_t)src[i] << 16;
                float fv;
                memcpy(&fv, &u, sizeof(fv));
                dst[i] = fv;
            }
        }
        CUDA_CHK(cudaMemcpyAsync(c->d_norm, c->h_stage, hbytes, cudaMemcpyHostToDevice, c->stream));
        k_rms_norm<<<n_tok, 256u, 0, c->stream>>>((const float4 *)c->d_norm, NULL, (float4 *)c->d_h, H, 0u, c->rms_eps);
    } else {
        if (!h_in) {
            if (err && errlen) snprintf(err, errlen, "cuda missing h_in");
            return -1;
        }
        memcpy(c->h_stage, h_in, hbytes);
        CUDA_CHK(cudaMemcpyAsync(c->d_h, c->h_stage, hbytes, cudaMemcpyHostToDevice, c->stream));
    }

    const float attn_scale = 1.0f / sqrtf((float)c->head_dim);
    if (c->stage_lo < c->stage_hi) {
        k_rms_norm<<<n_tok, 256u, 0, c->stream>>>(
            (const float4 *)c->d_h, (const float4 *)c->d_layer_norms[c->stage_lo][0],
            (float4 *)c->d_norm, H, 1u, c->rms_eps);
    }
    const bool want_out_norm = (c->stage_hi == c->n_layer && compute_logits);

    for (uint32_t il = c->stage_lo; il < c->stage_hi; il++) {
        const bool is_swa = ((il % 4u) != 3u);
        const uint32_t win = is_swa ? c->swa_win : 0u;
        const float rtheta = is_swa ? c->rope_theta : 0.0f;

        c->x16_src = NULL;
        if (cuda_run_dense(c, c->d_q,         c->d_norm, c->layer_proj[il][P36_MG_PROJ_Q],     n_tok) != 0 ||
            cuda_run_dense(c, c->d_k,         c->d_norm, c->layer_proj[il][P36_MG_PROJ_K],     n_tok) != 0 ||
            cuda_run_dense(c, c->d_v,         c->d_norm, c->layer_proj[il][P36_MG_PROJ_V],     n_tok) != 0 ||
            cuda_run_dense(c, c->d_attn_gate, c->d_norm, c->layer_proj[il][P36_MG_PROJ_AGATE], n_tok) != 0) {
            if (err && errlen) snprintf(err, errlen, "cuda layer %u qkv/gate failed", il);
            return -1;
        }
        k_qk_norm_rope_kv<<<dim3(c->n_q + c->n_kv, n_tok, 1u), 128u, 0, c->stream>>>(
            c->d_q, c->d_k, c->d_v, c->d_kv_k[il], c->d_kv_v[il],
            pos0, n_tok, c->n_q, c->n_kv, win, c->rms_eps, c->qk_scale, rtheta);

        const uint32_t max_pos = pos0 + n_tok - 1u;
        const uint32_t n_keys = (win > 0u && max_pos >= win) ? win : (max_pos + 1u);
        if (n_tok == 1u && n_keys >= 128u) {
            uint32_t span_keys = (n_keys <= 1024u) ? 64u : ((n_keys <= 4096u) ? 128u : 256u);
            uint32_t n_spans = (n_keys + span_keys - 1u) / span_keys;
            if (n_spans > 64u) { n_spans = 64u; span_keys = (n_keys + n_spans - 1u) / n_spans; }
            k_mg_attn<true><<<dim3(c->n_kv, n_tok, n_spans), 256u, 0, c->stream>>>(
                (const float4 *)c->d_q, (const uint2 *)c->d_kv_k[il], (const uint2 *)c->d_kv_v[il],
                (float4 *)c->d_attn_part, pos0, n_tok, c->n_q, c->n_kv, win, attn_scale, span_keys, n_spans);
            k_mg_attn_combine<<<dim3(c->n_q, n_tok, 1u), 32u, 0, c->stream>>>(
                (const float4 *)c->d_attn_part, (float4 *)c->d_attn_out, c->n_q, n_tok, n_spans);
        } else {
            k_mg_attn<false><<<dim3(c->n_kv, n_tok, 1u), 256u, 0, c->stream>>>(
                (const float4 *)c->d_q, (const uint2 *)c->d_kv_k[il], (const uint2 *)c->d_kv_v[il],
                (float4 *)c->d_attn_out, pos0, n_tok, c->n_q, c->n_kv, win, attn_scale, 0u, 1u);
        }

        k_sigmoid_mul<<<(n_tok * Q + 255u) >> 8u, 256u, 0, c->stream>>>(c->d_attn_out, c->d_attn_out, c->d_attn_gate, n_tok * Q);
        c->x16_src = NULL;
        if (cuda_run_dense(c, c->d_proj_out, c->d_attn_out, c->layer_proj[il][P36_MG_PROJ_O], n_tok) != 0) {
            if (err && errlen) snprintf(err, errlen, "cuda layer %u attn_o failed", il);
            return -1;
        }
        k_post_add_pre_norm<<<n_tok, 256u, 0, c->stream>>>(
            (const float4 *)c->d_proj_out, (const float4 *)c->d_layer_norms[il][1],
            (float4 *)c->d_h, (const float4 *)c->d_layer_norms[il][2],
            (float4 *)c->d_norm, H, 1u, 1u, c->post_norm_eps, c->rms_eps);

        c->x16_src = NULL;
        {
            const int32_t gid = c->layer_proj[il][P36_MG_PROJ_MGATE];
            const int32_t uid = c->layer_proj[il][P36_MG_PROJ_MUP];
            const CudaDense *dg = (gid >= 0) ? &c->dense[gid] : NULL;
            const CudaDense *du = (uid >= 0) ? &c->dense[uid] : NULL;
            if (n_tok == 1u && dg && du && dg->codec_id == 4u && du->codec_id == 4u &&
                dg->lpr == 8u && du->lpr == 8u && dg->N == du->N && dg->K == du->K &&
                dg->rotate == du->rotate && dg->signs_off == du->signs_off &&
                dg->hi_off_w == du->hi_off_w && dg->sc_off_w == du->sc_off_w) {
                cuda_prep_x16(c, c->d_norm, 1u, dg->K, (uint32_t)(dg->rotate ? 1 : 0), dg->signs_off);
                k_gemv_pv3_fused_gate_up_swiglu<<<(dg->N + 7u) >> 3u, 256u, 0, c->stream>>>(
                    (const uint4 *)dg->d_buf, (const uint32_t *)dg->d_buf,
                    (const uint4 *)du->d_buf, (const uint32_t *)du->d_buf,
                    (const uint4 *)c->d_x16, c->d_cb, c->d_mlp_mid,
                    dg->N, dg->K, dg->hi_off_w, dg->sc_off_w);
            } else {
                if (cuda_run_dense(c, c->d_mlp_gate, c->d_norm, gid, n_tok) != 0 ||
                    cuda_run_dense(c, c->d_mlp_up,   c->d_norm, uid, n_tok) != 0) {
                    if (err && errlen) snprintf(err, errlen, "cuda layer %u mlp gate/up failed", il);
                    return -1;
                }
                k_swiglu<<<(n_tok * I + 255u) >> 8u, 256u, 0, c->stream>>>(c->d_mlp_mid, c->d_mlp_gate, c->d_mlp_up, n_tok * I);
            }
        }
        c->x16_src = NULL;
        uint32_t md_slices = 1u;
        {
            const int32_t mdid = c->layer_proj[il][P36_MG_PROJ_MDOWN];
            const CudaDense *dm = (mdid >= 0) ? &c->dense[mdid] : NULL;
            if (n_tok == 1u && dm && dm->codec_id == 4u && dm->lpr == 8u &&
                (dm->N & 1u) == 0u && dm->K >= 16384u && c->max_chunk >= 3u) {
                cuda_prep_x16(c, c->d_mlp_mid, 1u, dm->K, (uint32_t)(dm->rotate ? 1 : 0), dm->signs_off);
                dim3 g3((dm->N + 7u) >> 3u, 3u, 1u);
                k_gemv_pv3_lpr8_2row<3u><<<g3, 128u, 0, c->stream>>>(
                    (const uint4 *)dm->d_buf, (const uint32_t *)dm->d_buf,
                    (const uint4 *)c->d_x16, c->d_cb, c->d_proj_out,
                    dm->N, dm->K, 1u, dm->hi_off_w, dm->sc_off_w);
                md_slices = 3u;
            } else if (cuda_run_dense(c, c->d_proj_out, c->d_mlp_mid, mdid, n_tok) != 0) {
                if (err && errlen) snprintf(err, errlen, "cuda layer %u mlp_down failed", il);
                return -1;
            }
        }
        const uint32_t has_next = (il + 1u < c->stage_hi) ? 1u : (want_out_norm ? 1u : 0u);
        const float *w_next = (il + 1u < c->stage_hi)
            ? c->d_layer_norms[il + 1u][0]
            : (want_out_norm ? c->d_out_norm : c->d_layer_norms[il][3]);
        k_post_add_pre_norm<<<n_tok, 256u, 0, c->stream>>>(
            (const float4 *)c->d_proj_out, (const float4 *)c->d_layer_norms[il][3],
            (float4 *)c->d_h, (const float4 *)w_next,
            (float4 *)c->d_norm, H, has_next, md_slices, c->post_norm_eps, c->rms_eps);
    }

    if (c->stage_hi < c->n_layer) {
        if (!h_out) return -1;
        CUDA_CHK(cudaMemcpyAsync(c->h_stage, c->d_h, hbytes, cudaMemcpyDeviceToHost, c->stream));
        CUDA_CHK(cudaStreamSynchronize(c->stream));
        memcpy(h_out, c->h_stage, hbytes);
        return 0;
    }

    if (compute_logits) {
        const float *last_norm = c->d_norm + (uint64_t)(n_tok - 1u) * H;
        c->x16_src = NULL;
        if (cuda_run_dense(c, c->d_logits, last_norm, c->lm_hot_id, 1u) != 0) return -1;
        if (c->lm_cold_id >= 0) {
            c->x16_src = NULL;
            if (cuda_run_dense(c, c->d_logits, last_norm, c->lm_cold_id, 1u) != 0) return -1;
        }
        k_logit_post<<<(c->n_vocab + 255u) >> 8u, 256u, 0, c->stream>>>(c->d_logits, c->n_vocab, c->out_mult, c->softcap);
        if (top1_id_out) {
            k_argmax<<<1u, 256u, 0, c->stream>>>(c->d_logits, c->n_vocab, c->d_top1);
            CUDA_CHK(cudaMemcpyAsync(top1_id_out, c->d_top1, sizeof(int32_t), cudaMemcpyDeviceToHost, c->stream));
        }
        if (logits_out) {
            CUDA_CHK(cudaMemcpyAsync(logits_out, c->d_logits, (uint64_t)c->n_vocab * sizeof(float), cudaMemcpyDeviceToHost, c->stream));
        }
        CUDA_CHK(cudaStreamSynchronize(c->stream));
    } else {
        CUDA_CHK(cudaStreamSynchronize(c->stream));
    }
    return 0;
}

} /* extern "C" */
