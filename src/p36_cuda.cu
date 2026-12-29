/* Standalone native CUDA backend for Qwen4 BCQ (see src/p36_cuda.h).
 * Portable across NVIDIA GPUs: uses Ampere+ Tensor Cores (mma.sync + ldmatrix) when SM >= 8.0,
 * cuBLAS Tensor Cores for large dense prefill GEMMs, and native CUDA kernels for all decode,
 * HC, PLE, GDN, QSA, and attention ops with zero Vulkan initialization or switching overhead. */
#include "p36_cuda.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

#define STRIP_N 2048u /* rows dequantized to FP16 per dense prefill GEMM strip */
#define MOE_TILE 32u
#define MOE_BK   32u
#define MOE_STR  40u  /* +8 halfs padding -> 80 B stride -> zero ldmatrix bank conflicts */

#define CHK(call) do { \
    cudaError_t e_ = (call); \
    if (e_ != cudaSuccess) { \
        fprintf(stderr, "p36-cuda: %s: %s\n", #call, cudaGetErrorString(e_)); \
        return 0; \
    } \
} while (0)

#define CU_GRAPH_CACHE_CAP 16

typedef struct {
    p36_cu_graph_key key;
    cudaGraphExec_t exec;
    uint64_t lru;
    int used;
} cu_graph_entry;

static struct {
    int ready;
    int dev;
    int sm_major;
    int sm_minor;
    cudaStream_t stream;
    cublasHandle_t blas;
    half *x16, *w16;
    uint64_t x16_n, w16_n;
    uint8_t *moe;
    uint64_t moe_bytes;
    float *attn_part;
    uint64_t attn_part_bytes;
    void *top2_part;
    uint64_t top2_part_bytes;
    void *h2d_stage[2];
    uint64_t h2d_stage_bytes[2];
    cudaEvent_t h2d_ev[2];
    uint32_t h2d_slot;
    cudaEvent_t fence[P36_CU_FENCES];
    uint32_t *mpos_dev;
    uint64_t mpos_bytes;
    p36_cu_step_args *d_step;
    p36_cu_step_args *h_step;
    int graphs_en;
    int capturing;
    uint64_t graph_clock;
    cu_graph_entry graphs[CU_GRAPH_CACHE_CAP];
} g;

/* P36_CUDA_PROF=1: GPU time per op family, printed on close. Synchronizes per op when enabled. */
enum {
    P_DENSE_DEC, P_DENSE_PF, P_HC_FUSED, P_MOE_DEC, P_MOE_PF,
    P_GDN, P_ATTN, P_QSA, P_Q4_MISC, P_MEM, P_VIS_ATTN, P_VIS_OP, P_N
};
static struct { int on; double t0, ms[P_N]; uint64_t n[P_N]; } prof = { -1, 0.0, {}, {} };

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

static inline void prof_begin(void) {
    if (prof.on < 0) {
        const char *e = getenv("P36_CUDA_PROF");
        prof.on = (e && e[0] && e[0] != '0') ? 1 : 0;
    }
    if (prof.on) {
        cudaStreamSynchronize(g.stream);
        prof.t0 = now_ms();
    }
}

static inline void prof_end(int kind) {
    if (!prof.on) return;
    cudaStreamSynchronize(g.stream);
    const double t = now_ms();
    prof.ms[kind] += t - prof.t0;
    prof.n[kind]++;
}

static thread_local int tl_dev = -1;

static inline int ensure_dev(void) {
    if (tl_dev != g.dev) {
        CHK(cudaSetDevice(g.dev));
        tl_dev = g.dev;
    }
    return 1;
}

#define SET_DEV() do { if (!ensure_dev()) return 0; } while (0)

static inline int ensure_half(half **p, uint64_t *cap, uint64_t need) {
    if (*cap >= need) return 1;
    if (g.capturing) return 0;
    if (*p) CHK(cudaStreamSynchronize(g.stream)); /* cudaFree only "may" synchronize */
    cudaFree(*p);
    *p = NULL; *cap = 0;
    CHK(cudaMalloc(p, need * sizeof(half)));
    *cap = need;
    return 1;
}

static inline int ensure_bytes(void **p, uint64_t *cap, uint64_t need) {
    if (*cap >= need) return 1;
    if (g.capturing) return 0;
    if (*p) CHK(cudaStreamSynchronize(g.stream));
    cudaFree(*p);
    *p = NULL; *cap = 0;
    CHK(cudaMalloc(p, need));
    *cap = need;
    return 1;
}

/* =========================================================================
 * Device Math Helpers
 * ========================================================================= */
__device__ __forceinline__ float sigmoid_f(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}

__device__ __forceinline__ float softplus_f(float x) {
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
}

__device__ __forceinline__ float warp_sum_f(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ double warp_sum_d(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max_f(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ uint32_t warp_sum_u(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ uint32_t warp_incl_scan_u(uint32_t v, uint32_t lane) {
    #pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1u) {
        uint32_t n = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += n;
    }
    return v;
}

__device__ __forceinline__ float read_scale_f16_cu(const uint32_t * __restrict__ w1,
                                                   uint32_t sc_off_w, uint32_t row,
                                                   uint32_t g_, uint32_t ng) {
    const uint32_t si = row * ng + g_;
    const uint32_t word = __ldg(w1 + sc_off_w + (si >> 1u));
    const uint16_t h16 = (uint16_t)((si & 1u) ? (word >> 16u) : (word & 0xffffu));
    return __half2float(__ushort_as_half(h16));
}

__device__ __forceinline__ half2 unpack_h2(uint32_t u) {
    return *reinterpret_cast<const half2 *>(&u);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16u;
    return __uint_as_float(u);
}

__device__ __forceinline__ int nearest_int_cu(float f) {
    return __float2int_rn(f);
}

__device__ __forceinline__ uint32_t f16_rte_cu(float f) {
    return (uint32_t)__half_as_ushort(__float2half_rn(f));
}

/* =========================================================================
 * 1. Utility, Generic Matmul, Norm, Activation, Router, Top2 Kernels
 * ========================================================================= */
__global__ void k_fill_u32(uint32_t *dst, uint64_t n, uint32_t val) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = val;
}

__global__ void k_add_f32(float * __restrict__ out, const float * __restrict__ a,
                          const float * __restrict__ b, uint32_t n) {
    uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void k_swiglu_f32(float * __restrict__ out, const float * __restrict__ gate,
                             const float * __restrict__ up, uint32_t n, float clamp_v, float weight) {
    uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    float gv = gate[i], uv = up[i];
    if (clamp_v > 1.0e-6f) {
        gv = fminf(gv, clamp_v);
        uv = fminf(fmaxf(uv, -clamp_v), clamp_v);
    }
    out[i] = (gv * sigmoid_f(gv)) * uv * weight;
}

__global__ void k_rms_norm_rows(float * __restrict__ out, const float * __restrict__ x,
                                const float * __restrict__ w, uint32_t n, uint32_t rows, float eps) {
    uint32_t row = blockIdx.x;
    if (row >= rows) return;
    uint32_t lid = threadIdx.x;
    const float *xr = x + (uint64_t)row * n;
    float *yr = out + (uint64_t)row * n;
    double ss = 0.0;
    for (uint32_t i = lid; i < n; i += 256u) {
        double v = (double)xr[i];
        ss += v * v;
    }
    ss = warp_sum_d(ss);
    __shared__ double sh[8];
    if ((lid & 31u) == 0u) sh[lid >> 5u] = ss;
    __syncthreads();
    double tot = 0.0;
    if (lid < 8u) tot = sh[lid];
    for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffu, tot, off);
    if (lid == 0u) sh[0] = tot;
    __syncthreads();
    float sc = rsqrtf((float)(sh[0] / (double)n) + eps);
    for (uint32_t i = lid; i < n; i += 256u) {
        float v = xr[i] * sc;
        yr[i] = w ? (v * w[i]) : v;
    }
}

__global__ void k_f32_to_f16(const float * __restrict__ src, half * __restrict__ dst, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * 256u + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

__global__ void k_bf16_to_f16(const uint16_t * __restrict__ src, half * __restrict__ dst, uint64_t n) {
    uint64_t i = (uint64_t)blockIdx.x * 256u + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(bf16_to_f32(src[i]));
}

__global__ void k_matmul_f16_gemv(float * __restrict__ out, const half * __restrict__ w,
                                  const float * __restrict__ x, uint32_t M, uint32_t N, uint32_t K, float scale) {
    uint32_t m = blockIdx.y;
    uint32_t row = blockIdx.x * 8u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    if (m >= M || row >= N) return;
    const half *wr = w + (uint64_t)row * K;
    const float *xm = x + (uint64_t)m * K;
    float acc = 0.0f;
    if ((K & 7u) == 0u) {
        const uint4 *w4 = reinterpret_cast<const uint4 *>(wr);
        const float4 *x4 = reinterpret_cast<const float4 *>(xm);
        uint32_t k8 = K >> 3u;
        for (uint32_t i = lane; i < k8; i += 32u) {
            uint4 wv = __ldg(w4 + i);
            float4 xa = x4[i * 2u + 0u];
            float4 xb = x4[i * 2u + 1u];
            half2 h0 = unpack_h2(wv.x), h1 = unpack_h2(wv.y), h2 = unpack_h2(wv.z), h3 = unpack_h2(wv.w);
            acc = fmaf(__half2float(h0.x), xa.x, acc);
            acc = fmaf(__half2float(h0.y), xa.y, acc);
            acc = fmaf(__half2float(h1.x), xa.z, acc);
            acc = fmaf(__half2float(h1.y), xa.w, acc);
            acc = fmaf(__half2float(h2.x), xb.x, acc);
            acc = fmaf(__half2float(h2.y), xb.y, acc);
            acc = fmaf(__half2float(h3.x), xb.z, acc);
            acc = fmaf(__half2float(h3.y), xb.w, acc);
        }
    } else {
        for (uint32_t i = lane; i < K; i += 32u) acc = fmaf(__half2float(__ldg(wr + i)), xm[i], acc);
    }
    acc = warp_sum_f(acc);
    if (lane == 0u) out[(uint64_t)m * N + row] = acc * scale;
}

__global__ void k_matmul_f32_gemv(float * __restrict__ out, const float * __restrict__ w,
                                  const float * __restrict__ x, uint32_t M, uint32_t N, uint32_t K, float scale) {
    uint32_t m = blockIdx.y;
    uint32_t row = blockIdx.x * 8u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    if (m >= M || row >= N) return;
    const float *wr = w + (uint64_t)row * K;
    const float *xm = x + (uint64_t)m * K;
    float acc = 0.0f;
    for (uint32_t i = lane; i < K; i += 32u) acc = fmaf(__ldg(wr + i), xm[i], acc);
    acc = warp_sum_f(acc);
    if (lane == 0u) out[(uint64_t)m * N + row] = acc * scale;
}

__global__ void k_matmul_bf16_gemv(float * __restrict__ out, const uint16_t * __restrict__ w,
                                   const float * __restrict__ x, uint32_t M, uint32_t N, uint32_t K, float scale) {
    uint32_t m = blockIdx.y;
    uint32_t row = blockIdx.x * 8u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    if (m >= M || row >= N) return;
    const uint16_t *wr = w + (uint64_t)row * K;
    const float *xm = x + (uint64_t)m * K;
    float acc = 0.0f;
    for (uint32_t i = lane; i < K; i += 32u) acc = fmaf(bf16_to_f32(__ldg(wr + i)), xm[i], acc);
    acc = warp_sum_f(acc);
    if (lane == 0u) out[(uint64_t)m * N + row] = acc * scale;
}

__global__ void k_router_topk(uint32_t * __restrict__ selected, float * __restrict__ wout,
                              const float * __restrict__ logits, uint32_t n_expert,
                              uint32_t n_used, uint32_t n_tok, float route_scale) {
    uint32_t tok = blockIdx.x;
    uint32_t lid = threadIdx.x;
    if (tok >= n_tok) return;
    uint32_t base = tok * n_expert;
    const float neg_inf = -INFINITY;
    float v0 = (lid        < n_expert) ? logits[base + lid]        : neg_inf;
    float v1 = (lid + 64u  < n_expert) ? logits[base + lid + 64u]  : neg_inf;
    float v2 = (lid + 128u < n_expert) ? logits[base + lid + 128u] : neg_inf;
    float v3 = (lid + 192u < n_expert) ? logits[base + lid + 192u] : neg_inf;

    __shared__ float subv[2];
    __shared__ uint32_t subi[2];
    __shared__ uint32_t sh_win;
    __shared__ float sh_winv;
    __shared__ float sh_exp[8];

    uint32_t my_win = 0u;
    float my_winv = 0.0f, maxv = 0.0f;
    uint32_t wid = lid >> 5u, lane = lid & 31u;

    for (uint32_t k = 0u; k < n_used; k++) {
        float lm = v0; uint32_t li = lid;
        if (v1 > lm) { lm = v1; li = lid + 64u; }
        if (v2 > lm) { lm = v2; li = lid + 128u; }
        if (v3 > lm) { lm = v3; li = lid + 192u; }
        float wm = warp_max_f(lm);
        uint32_t cand = (lm == wm) ? li : 0xffffffffu;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            cand = min(cand, __shfl_xor_sync(0xffffffffu, cand, off));
        if (lane == 0u) { subv[wid] = wm; subi[wid] = cand; }
        __syncthreads();
        if (lid == 0u) {
            if (subv[1] > subv[0] || (subv[1] == subv[0] && subi[1] < subi[0])) {
                sh_winv = subv[1]; sh_win = subi[1];
            } else {
                sh_winv = subv[0]; sh_win = subi[0];
            }
        }
        __syncthreads();
        uint32_t bi = sh_win;
        float m = sh_winv;
        if (k == 0u) maxv = m;
        if (lid == k) { my_win = bi; my_winv = m; }
        if ((bi & 63u) == lid) {
            uint32_t slot = bi >> 6u;
            if (slot == 0u) v0 = neg_inf;
            else if (slot == 1u) v1 = neg_inf;
            else if (slot == 2u) v2 = neg_inf;
            else v3 = neg_inf;
        }
    }
    if (lid < n_used) sh_exp[lid] = expf(my_winv - maxv);
    __syncthreads();
    double sum = 0.0;
    for (uint32_t i = 0u; i < n_used; i++) sum += (double)sh_exp[i];
    if (sum < 6.103515625e-5) sum = 6.103515625e-5;
    if (lid < n_used) {
        selected[tok * n_used + lid] = my_win;
        wout[tok * n_used + lid] = (float)((double)sh_exp[lid] / sum) * route_scale;
    }
}

struct Top2Pair { float v0, v1; int32_t i0, i1; };

__device__ __forceinline__ void top2_insert(float &v0, int32_t &i0, float &v1, int32_t &i1, float v, int32_t i) {
    if (i < 0 || i == i0 || i == i1) return;
    if (i0 < 0 || v > v0 || (v == v0 && i < i0)) {
        v1 = v0; i1 = i0; v0 = v; i0 = i;
    } else if (i1 < 0 || v > v1 || (v == v1 && i < i1)) {
        v1 = v; i1 = i;
    }
}

__global__ void k_top2_rows(const float * __restrict__ x, Top2Pair * __restrict__ part,
                            int32_t * __restrict__ out_ids, uint32_t count, uint32_t groups, uint32_t pass) {
    uint32_t lid = threadIdx.x;
    uint32_t row = blockIdx.y;
    float v0 = -INFINITY, v1 = -INFINITY;
    int32_t i0 = -1, i1 = -1;
    if (pass == 0u) {
        const float *xr = x + (uint64_t)row * count;
        uint32_t step = groups * 256u;
        for (uint32_t i = blockIdx.x * 256u + lid; i < count; i += step)
            top2_insert(v0, i0, v1, i1, xr[i], (int32_t)i);
    } else if (lid < groups) {
        Top2Pair p = part[(uint64_t)row * groups + lid];
        top2_insert(v0, i0, v1, i1, p.v0, p.i0);
        top2_insert(v0, i0, v1, i1, p.v1, p.i1);
    }
    __shared__ float sv0[256], sv1[256];
    __shared__ int32_t si0[256], si1[256];
    sv0[lid] = v0; sv1[lid] = v1; si0[lid] = i0; si1[lid] = i1;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            top2_insert(sv0[lid], si0[lid], sv1[lid], si1[lid], sv0[lid + s], si0[lid + s]);
            top2_insert(sv0[lid], si0[lid], sv1[lid], si1[lid], sv1[lid + s], si1[lid + s]);
        }
        __syncthreads();
    }
    if (lid != 0u) return;
    if (pass == 0u) {
        part[(uint64_t)row * groups + blockIdx.x] = { sv0[0], sv1[0], si0[0], si1[0] };
    } else {
        out_ids[(uint64_t)row * 2u + 0u] = si0[0];
        out_ids[(uint64_t)row * 2u + 1u] = si1[0];
    }
}

/* =========================================================================
 * 2. Qwen4 HC, PLE, and MTP Kernels
 * ========================================================================= */
__global__ void k_q4_hc_norm(float4 * __restrict__ y4, const float4 * __restrict__ x4,
                             const float4 * __restrict__ g4, uint32_t n_tok, float eps) {
    uint32_t s = blockIdx.x, t = blockIdx.y, lid = threadIdx.x;
    if (t >= n_tok) return;
    uint32_t base4 = (t * 4u + s) * 512u;
    uint32_t g_base4 = s * 512u;
    float4 v0 = x4[base4 + lid];
    float4 v1 = x4[base4 + lid + 256u];
    float acc = v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w
              + v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
    acc = warp_sum_f(acc);
    __shared__ float sh[8];
    if ((lid & 31u) == 0u) sh[lid >> 5u] = acc;
    __syncthreads();
    float tot = sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5] + sh[6] + sh[7];
    float r = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    float4 gv0 = g4[g_base4 + lid], gv1 = g4[g_base4 + lid + 256u];
    y4[base4 + lid]        = make_float4(v0.x*r*gv0.x, v0.y*r*gv0.y, v0.z*r*gv0.z, v0.w*r*gv0.w);
    y4[base4 + lid + 256u] = make_float4(v1.x*r*gv1.x, v1.y*r*gv1.y, v1.z*r*gv1.z, v1.w*r*gv1.w);
}

__global__ void k_q4_hc_combine_norm(float4 * __restrict__ y4, float4 * __restrict__ x4,
                                     const float4 * __restrict__ b4, const float * __restrict__ inject,
                                     const float4 * __restrict__ g4, uint32_t n_tok, float eps) {
    uint32_t s = blockIdx.x, t = blockIdx.y, lid = threadIdx.x;
    if (t >= n_tok) return;
    uint32_t base4 = (t * 4u + s) * 512u;
    uint32_t b_base4 = t * 512u;
    uint32_t g_base4 = s * 512u;
    float w = 2.0f * sigmoid_f(inject[t * 4u + s]);
    float4 xv0 = x4[base4 + lid], xv1 = x4[base4 + lid + 256u];
    float4 bv0 = b4[b_base4 + lid], bv1 = b4[b_base4 + lid + 256u];
    float4 v0 = make_float4(xv0.x + bv0.x * w, xv0.y + bv0.y * w, xv0.z + bv0.z * w, xv0.w + bv0.w * w);
    float4 v1 = make_float4(xv1.x + bv1.x * w, xv1.y + bv1.y * w, xv1.z + bv1.z * w, xv1.w + bv1.w * w);
    x4[base4 + lid] = v0;
    x4[base4 + lid + 256u] = v1;
    float acc = v0.x*v0.x + v0.y*v0.y + v0.z*v0.z + v0.w*v0.w
              + v1.x*v1.x + v1.y*v1.y + v1.z*v1.z + v1.w*v1.w;
    acc = warp_sum_f(acc);
    __shared__ float sh[8];
    if ((lid & 31u) == 0u) sh[lid >> 5u] = acc;
    __syncthreads();
    float tot = sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5] + sh[6] + sh[7];
    float r = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    float4 gv0 = g4[g_base4 + lid], gv1 = g4[g_base4 + lid + 256u];
    y4[base4 + lid]        = make_float4(v0.x*r*gv0.x, v0.y*r*gv0.y, v0.z*r*gv0.z, v0.w*r*gv0.w);
    y4[base4 + lid + 256u] = make_float4(v1.x*r*gv1.x, v1.y*r*gv1.y, v1.z*r*gv1.z, v1.w*r*gv1.w);
}

__global__ void k_q4_hc_combine(float * __restrict__ x, const float * __restrict__ b,
                                const float * __restrict__ inject, uint32_t n_tok, uint32_t mode) {
    uint32_t i = blockIdx.x * 256u + threadIdx.x;
    uint32_t t = blockIdx.y, s = blockIdx.z;
    if (t >= n_tok || i >= 2048u) return;
    uint32_t xi = (t * 4u + s) * 2048u + i;
    float bv = b[t * 2048u + i];
    if (mode == 1u) x[xi] = bv;
    else x[xi] += bv * (2.0f * sigmoid_f(inject[t * 4u + s]));
}

__global__ void k_q4_hc_lo(float * __restrict__ lo, float * __restrict__ inject,
                           const float * __restrict__ li, uint32_t ld, uint32_t n_tok) {
    uint32_t t = blockIdx.x, j = threadIdx.x;
    if (t >= n_tok) return;
    float a = li[t * ld + j] * 0.25f;
    lo[t * 256u + j] = a * sigmoid_f(a);
    if (ld > 256u && j < 4u && inject) inject[t * 4u + j] = li[t * ld + 256u + j] * 0.25f;
}

__global__ void k_q4_hc_mean(float * __restrict__ y, const float * __restrict__ xn,
                             const float * __restrict__ gate, uint32_t n_tok) {
    uint32_t i = blockIdx.x * 256u + threadIdx.x;
    uint32_t t = blockIdx.y;
    if (t >= n_tok || i >= 2048u) return;
    uint32_t base = t * 8192u + i;
    float acc = 0.0f;
    #pragma unroll
    for (uint32_t s = 0u; s < 4u; s++) acc += xn[base + s * 2048u] * sigmoid_f(gate[base + s * 2048u]);
    y[t * 2048u + i] = acc * 0.25f;
}

__global__ void k_q4_sigmoid_mul(float * __restrict__ y, const float * __restrict__ x,
                                 const float * __restrict__ g_, uint32_t n) {
    uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) y[i] = x[i] * sigmoid_f(g_[i]);
}

__global__ void k_q4_ple_gate(const float * __restrict__ key, const float * __restrict__ value,
                              const float * __restrict__ x, const float * __restrict__ norm_key,
                              const float * __restrict__ norm_query, const float * __restrict__ norm_conv,
                              float * __restrict__ gated, float * __restrict__ seq,
                              uint32_t n_tok, uint32_t hist, float eps) {
    uint32_t t = blockIdx.x, lid = threadIdx.x;
    if (t >= n_tok) return;
    __shared__ float sh[8];
    auto wg_sum = [&](float v) -> float {
        v = warp_sum_f(v);
        if ((lid & 31u) == 0u) sh[lid >> 5u] = v;
        __syncthreads();
        float r = sh[0] + sh[1] + sh[2] + sh[3] + sh[4] + sh[5] + sh[6] + sh[7];
        __syncthreads();
        return r;
    };
    float val[8];
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; k++) val[k] = value[t * 2048u + lid + k * 256u];

    for (uint32_t s = 0u; s < 4u; s++) {
        uint32_t base = t * 8192u + s * 2048u;
        float kv[8], qv[8];
        float sk = 0.0f, sq = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; k++) {
            kv[k] = key[base + lid + k * 256u];
            qv[k] = x[base + lid + k * 256u];
            sk += kv[k] * kv[k];
            sq += qv[k] * qv[k];
        }
        float rk = rsqrtf(wg_sum(sk) * (1.0f / 2048.0f) + eps);
        float rq = rsqrtf(wg_sum(sq) * (1.0f / 2048.0f) + eps);
        float dp = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; k++) {
            uint32_t i = s * 2048u + lid + k * 256u;
            dp += ((kv[k] * rk) * norm_key[i]) * ((qv[k] * rq) * norm_query[i]);
        }
        float d = wg_sum(dp) * (1.0f / sqrtf(2048.0f));
        float mag = sqrtf(fmaxf(fabsf(d), 1e-6f));
        float sgn = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
        float gv_sc = sigmoid_f(sgn * mag);
        float gv[8], sg = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; k++) {
            gv[k] = val[k] * gv_sc;
            sg += gv[k] * gv[k];
        }
        float rg = rsqrtf(wg_sum(sg) * (1.0f / 2048.0f) + eps);
        uint32_t seq_base = (hist + t) * 8192u + s * 2048u;
        #pragma unroll
        for (uint32_t k = 0u; k < 8u; k++) {
            uint32_t i = lid + k * 256u;
            gated[base + i] = gv[k];
            seq[seq_base + i] = (gv[k] * rg) * norm_conv[s * 2048u + i];
        }
    }
}

__global__ void k_q4_ple_conv(const float * __restrict__ seq, const uint16_t * __restrict__ w_bf16,
                              const float * __restrict__ gated, float * __restrict__ x,
                              uint32_t n_tok, uint32_t hist, uint32_t dil) {
    uint32_t c = blockIdx.x * 256u + threadIdx.x;
    uint32_t t = blockIdx.y;
    if (c >= 8192u || t >= n_tok) return;
    float acc = 0.0f;
    #pragma unroll
    for (uint32_t k = 0u; k < 4u; k++) {
        uint32_t row = hist + t - (3u - k) * dil;
        float term = seq[row * 8192u + c] * bf16_to_f32(w_bf16[c * 4u + k]);
        acc = (k == 0u) ? term : (acc + term);
    }
    uint32_t xi = t * 8192u + c;
    x[xi] = x[xi] + (gated[xi] + acc * sigmoid_f(acc));
}

__global__ void k_q4_mtp_add(float * __restrict__ res_hc, const float * __restrict__ e_proj,
                             uint32_t n_tok, uint32_t D) {
    uint32_t d = blockIdx.x * 256u + threadIdx.x;
    uint32_t t = blockIdx.y, s = blockIdx.z;
    if (d < D && t < n_tok && s < 4u) res_hc[(t * 4u + s) * D + d] += e_proj[t * D + d];
}

/* =========================================================================
 * 3. GDN Linear Attention Kernels
 * ========================================================================= */
__global__ void k_recur_conv_silu(float * __restrict__ cachev, const float * __restrict__ cur,
                                  const float * __restrict__ ker, float * __restrict__ outv,
                                  uint32_t conv_dim, uint32_t n_taps, uint32_t n_tok) {
    uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= conv_dim) return;
    uint32_t hist = n_taps - 1u;
    float k[4];
    #pragma unroll
    for (uint32_t t = 0u; t < 4u; t++) k[t] = (t < n_taps) ? ker[c * n_taps + t] : 0.0f;
    uint32_t tok0 = 0u, tok1 = n_tok;
    if (gridDim.y > 1u) {
        tok0 = blockIdx.y * 32u;
        tok1 = min(tok0 + 32u, n_tok);
        if (tok0 >= n_tok) return;
    }
    float h[3];
    if (tok0 == 0u) {
        for (uint32_t t = 0u; t < hist; t++) h[t] = cachev[t * conv_dim + c];
    } else {
        for (uint32_t t = 0u; t < hist; t++) h[t] = cur[(tok0 - hist + t) * conv_dim + c];
    }
    for (uint32_t tok = tok0; tok < tok1; tok++) {
        float acc = 0.0f;
        for (uint32_t t = 0u; t < hist; t++) acc += h[t] * k[t];
        float x = cur[tok * conv_dim + c];
        acc += x * k[hist];
        for (uint32_t t = 0u; t + 1u < hist; t++) h[t] = h[t + 1u];
        h[hist - 1u] = x;
        outv[tok * conv_dim + c] = acc * sigmoid_f(acc);
    }
    if (gridDim.y == 1u) {
        for (uint32_t t = 0u; t < hist; t++) cachev[t * conv_dim + c] = h[t];
    }
}

__global__ void k_delta_gates(float * __restrict__ gb, const float * __restrict__ alpha,
                              const float * __restrict__ beta, const float * __restrict__ dt,
                              const float * __restrict__ av, uint32_t n_heads, uint32_t n_tok) {
    uint32_t h = blockIdx.x * 64u + threadIdx.x;
    uint32_t tok = blockIdx.y;
    if (h >= n_heads || tok >= n_tok) return;
    float a = alpha[tok * n_heads + h];
    float b = beta[tok * n_heads + h];
    gb[tok * (n_heads * 2u) + h] = expf(softplus_f(a + dt[h]) * av[h]);
    gb[tok * (n_heads * 2u) + n_heads + h] = sigmoid_f(b);
}

__global__ void k_delta_qkv_l2(float * __restrict__ qout, float * __restrict__ kout,
                               float * __restrict__ vout, const float * __restrict__ conv,
                               uint32_t n_heads, uint32_t n_groups, uint32_t state_dim,
                               uint32_t conv_stride, uint32_t n_tok, float eps, int interleaved) {
    uint32_t lid = threadIdx.x;
    uint32_t h = blockIdx.x, tok = blockIdx.y;
    if (h >= n_heads || tok >= n_tok) return;
    uint32_t grp = interleaved ? (h / (n_heads / n_groups)) : (h % n_groups);
    uint32_t conv_base = tok * conv_stride;
    uint32_t q_base = (tok * n_heads + h) * state_dim;

    __shared__ float sh_q[128], sh_k[128];
    __shared__ double sh_sq[2], sh_sk[2];

    double sq_q = 0.0, sq_k = 0.0;
    for (uint32_t i = lid; i < state_dim; i += 64u) {
        float qv = conv[conv_base + grp * state_dim + i];
        float kv = conv[conv_base + (n_groups + grp) * state_dim + i];
        sh_q[i] = qv; sh_k[i] = kv;
        sq_q += (double)qv * (double)qv;
        sq_k += (double)kv * (double)kv;
        vout[q_base + i] = conv[conv_base + 2u * n_groups * state_dim + h * state_dim + i];
    }
    sq_q = warp_sum_d(sq_q);
    sq_k = warp_sum_d(sq_k);
    if ((lid & 31u) == 0u) { sh_sq[lid >> 5u] = sq_q; sh_sk[lid >> 5u] = sq_k; }
    __syncthreads();
    float sc_q = 1.0f / fmaxf(sqrtf((float)(sh_sq[0] + sh_sq[1])), eps);
    float sc_k = 1.0f / fmaxf(sqrtf((float)(sh_sk[0] + sh_sk[1])), eps);
    for (uint32_t i = lid; i < state_dim; i += 64u) {
        qout[q_base + i] = sh_q[i] * sc_q;
        kout[q_base + i] = sh_k[i] * sc_k;
    }
}

/* Barrier-free GDN decode recurrence: 16 columns/block x 16 lanes/col = 256 threads (256 blocks for 32 heads). */
template <bool F16_STATE>
__global__ void k_delta_net_decode_reg(void * __restrict__ s_void,
                                       const float * __restrict__ q, const float * __restrict__ k,
                                       const float * __restrict__ v, const float * __restrict__ gb,
                                       float * __restrict__ y, uint32_t n_heads, uint32_t n_tok) {
    const uint32_t N = 128u, LANES = 16u, COLS = 16u, ROWS = 8u;
    uint32_t h = blockIdx.x;
    uint32_t lid = threadIdx.x;
    uint32_t lane = lid & 15u;
    uint32_t j = blockIdx.y * COLS + (lid >> 4u);
    if (h >= n_heads) return;

    uint32_t mat = h * N * N;
    half *sh_ptr = reinterpret_cast<half *>(s_void);
    float *sf_ptr = reinterpret_cast<float *>(s_void);

    float st[ROWS];
    #pragma unroll
    for (uint32_t r = 0u; r < ROWS; r++) {
        uint32_t idx = mat + (r * LANES + lane) * N + j;
        st[r] = F16_STATE ? __half2float(sh_ptr[idx]) : sf_ptr[idx];
    }

    const float norm = 0.08838834764831845f; /* 1/sqrt(128) */
    for (uint32_t tok = 0u; tok < n_tok; tok++) {
        uint32_t vec = (tok * n_heads + h) * N;
        float decay = gb[tok * 2u * n_heads + h];
        float beta  = gb[tok * 2u * n_heads + n_heads + h];
        float qr[ROWS], kr[ROWS];
        float sk = 0.0f;
        #pragma unroll
        for (uint32_t r = 0u; r < ROWS; r++) {
            uint32_t i = r * LANES + lane;
            kr[r] = k[vec + i];
            qr[r] = q[vec + i];
            st[r] *= decay;
            sk = fmaf(st[r], kr[r], sk);
        }
        sk += __shfl_xor_sync(0xffffffffu, sk, 8);
        sk += __shfl_xor_sync(0xffffffffu, sk, 4);
        sk += __shfl_xor_sync(0xffffffffu, sk, 2);
        sk += __shfl_xor_sync(0xffffffffu, sk, 1);
        float d = (v[vec + j] - sk) * beta;
        float outj = 0.0f;
        #pragma unroll
        for (uint32_t r = 0u; r < ROWS; r++) {
            st[r] = fmaf(kr[r], d, st[r]);
            outj = fmaf(st[r], qr[r], outj);
        }
        outj += __shfl_xor_sync(0xffffffffu, outj, 8);
        outj += __shfl_xor_sync(0xffffffffu, outj, 4);
        outj += __shfl_xor_sync(0xffffffffu, outj, 2);
        outj += __shfl_xor_sync(0xffffffffu, outj, 1);
        if (lane == 0u) y[vec + j] = outj * norm;
    }

    #pragma unroll
    for (uint32_t r = 0u; r < ROWS; r++) {
        uint32_t idx = mat + (r * LANES + lane) * N + j;
        if (F16_STATE) sh_ptr[idx] = __float2half_rn(st[r]);
        else sf_ptr[idx] = st[r];
    }
}

/* Chunked shared-memory GDN prefill: stages BT=8 tokens of q, k, v, gb into smem once per block
 * (16x less global traffic for q/k, 256 blocks across heads x cols, only 8 state floats/thread). */
template <bool F16_STATE>
__global__ void __launch_bounds__(256, 4)
k_delta_net_prefill_smem(void * __restrict__ s_void,
                         const float * __restrict__ q, const float * __restrict__ k,
                         const float * __restrict__ v, const float * __restrict__ gb,
                         float * __restrict__ y, uint32_t n_heads, uint32_t n_tok) {
    const uint32_t N = 128u, LANES = 16u, COLS = 16u, ROWS = 8u, BT = 8u;
    uint32_t h = blockIdx.x;
    uint32_t lid = threadIdx.x;
    uint32_t lane = lid & 15u;
    uint32_t col_loc = lid >> 4u;
    uint32_t col0 = blockIdx.y * COLS;
    uint32_t j = col0 + col_loc;
    if (h >= n_heads) return;

    __shared__ float sh_q[BT][N];
    __shared__ float sh_k[BT][N];
    __shared__ float sh_v[BT][COLS];
    __shared__ float sh_dec[BT], sh_bet[BT];

    uint32_t mat = h * N * N;
    half *sh_ptr = reinterpret_cast<half *>(s_void);
    float *sf_ptr = reinterpret_cast<float *>(s_void);

    float st[ROWS];
    #pragma unroll
    for (uint32_t r = 0u; r < ROWS; r++) {
        uint32_t idx = mat + (r * LANES + lane) * N + j;
        st[r] = F16_STATE ? __half2float(sh_ptr[idx]) : sf_ptr[idx];
    }

    const float norm = 0.08838834764831845f; /* 1/sqrt(128) */
    for (uint32_t t0 = 0u; t0 < n_tok; t0 += BT) {
        uint32_t bt = min(BT, n_tok - t0);
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; p++) {
            uint32_t idx = p * 256u + lid;
            uint32_t dt = idx >> 7u;
            uint32_t d  = idx & 127u;
            if (dt < bt) {
                uint32_t vec = ((t0 + dt) * n_heads + h) * N;
                sh_q[dt][d] = __ldg(q + vec + d);
                sh_k[dt][d] = __ldg(k + vec + d);
            }
        }
        if (lid < bt * COLS) {
            uint32_t dt = lid >> 4u, c = lid & 15u;
            sh_v[dt][c] = __ldg(v + ((t0 + dt) * n_heads + h) * N + col0 + c);
        }
        if (lid < bt) {
            uint32_t gbase = (t0 + lid) * 2u * n_heads;
            sh_dec[lid] = __ldg(gb + gbase + h);
            sh_bet[lid] = __ldg(gb + gbase + n_heads + h);
        }
        __syncthreads();

        for (uint32_t dt = 0u; dt < bt; dt++) {
            float decay = sh_dec[dt];
            float beta  = sh_bet[dt];
            float sk = 0.0f;
            #pragma unroll
            for (uint32_t r = 0u; r < ROWS; r++) {
                uint32_t i = r * LANES + lane;
                float kv = sh_k[dt][i];
                st[r] *= decay;
                sk = fmaf(st[r], kv, sk);
            }
            sk += __shfl_xor_sync(0xffffffffu, sk, 8);
            sk += __shfl_xor_sync(0xffffffffu, sk, 4);
            sk += __shfl_xor_sync(0xffffffffu, sk, 2);
            sk += __shfl_xor_sync(0xffffffffu, sk, 1);
            float d = (sh_v[dt][col_loc] - sk) * beta;
            float outj = 0.0f;
            #pragma unroll
            for (uint32_t r = 0u; r < ROWS; r++) {
                uint32_t i = r * LANES + lane;
                st[r] = fmaf(sh_k[dt][i], d, st[r]);
                outj = fmaf(st[r], sh_q[dt][i], outj);
            }
            outj += __shfl_xor_sync(0xffffffffu, outj, 8);
            outj += __shfl_xor_sync(0xffffffffu, outj, 4);
            outj += __shfl_xor_sync(0xffffffffu, outj, 2);
            outj += __shfl_xor_sync(0xffffffffu, outj, 1);
            if (lane == 0u) y[((t0 + dt) * n_heads + h) * N + j] = outj * norm;
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t r = 0u; r < ROWS; r++) {
        uint32_t idx = mat + (r * LANES + lane) * N + j;
        if (F16_STATE) sh_ptr[idx] = __float2half_rn(st[r]);
        else sf_ptr[idx] = st[r];
    }
}

__global__ void k_recur_norm_gate(float * __restrict__ state, const float * __restrict__ gatev,
                                  const float * __restrict__ weight, uint32_t width,
                                  uint32_t rows, float eps, int use_sigmoid) {
    uint32_t row = blockIdx.x, lid = threadIdx.x;
    if (row >= rows) return;
    uint32_t base = row * width;
    double ss = 0.0;
    for (uint32_t i = lid; i < width; i += 64u) {
        double v = (double)state[base + i];
        ss += v * v;
    }
    ss = warp_sum_d(ss);
    __shared__ double sh[2];
    if ((lid & 31u) == 0u) sh[lid >> 5u] = ss;
    __syncthreads();
    float scale = rsqrtf((float)((sh[0] + sh[1]) / (double)width) + eps);
    for (uint32_t i = lid; i < width; i += 64u) {
        uint32_t off = base + i;
        float u = (state[off] * scale) * weight[i];
        float gv = gatev[off];
        float gf = use_sigmoid ? sigmoid_f(gv) : (gv * sigmoid_f(gv));
        state[off] = gf * u;
    }
}

/* =========================================================================
 * 4. Full Attention, RoPE, KV Quant, and QSA Sparse Attention Kernels
 * ========================================================================= */
__global__ void k_copy_rows_f32(float * __restrict__ dst, const float * __restrict__ src,
                                uint32_t src_stride, uint32_t dst_stride, uint32_t src_offset,
                                uint32_t n, uint32_t rows) {
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t row = blockIdx.y;
    if (col < n && row < rows) {
        dst[(uint64_t)row * dst_stride + col] = src[(uint64_t)row * src_stride + src_offset + col];
    }
}

__global__ void k_rope_qwen_1d(float *x, uint32_t n_head, uint32_t head_dim, uint32_t pos0, uint32_t n_tok,
                               const p36_cu_step_args * __restrict__ step) {
    if (step) pos0 = step->rope_pos0;
    uint32_t lid = threadIdx.x, head = blockIdx.x, tok = blockIdx.y;
    if (lid >= 32u || head >= n_head || tok >= n_tok) return;
    uint64_t base = ((uint64_t)tok * n_head + head) * head_dim;
    float theta = (float)(pos0 + tok) * powf(10000000.0f, -2.0f * (float)lid / 64.0f);
    float c = cosf(theta), s = sinf(theta);
    float x0 = x[base + lid], x1 = x[base + lid + 32u];
    x[base + lid] = x0 * c - x1 * s;
    x[base + lid + 32u] = x0 * s + x1 * c;
}

__global__ void k_rope_qwen_mrope(float *x, const uint32_t * __restrict__ mpos,
                                  uint32_t n_head, uint32_t head_dim, uint32_t n_tok) {
    uint32_t lid = threadIdx.x, head = blockIdx.x, tok = blockIdx.y;
    if (lid >= 32u || head >= n_head || tok >= n_tok) return;
    uint64_t base = ((uint64_t)tok * n_head + head) * head_dim;
    uint32_t m3 = lid % 3u;
    uint32_t pos = (m3 == 1u) ? mpos[tok * 3u + 1u]
                 : ((m3 == 2u && lid < 30u) ? mpos[tok * 3u + 2u] : mpos[tok * 3u]);
    float theta = (float)pos * powf(10000000.0f, -2.0f * (float)lid / 64.0f);
    float c = cosf(theta), s = sinf(theta);
    float x0 = x[base + lid], x1 = x[base + lid + 32u];
    x[base + lid] = x0 * c - x1 * s;
    x[base + lid + 32u] = x0 * s + x1 * c;
}

__global__ void k_rms_norm_mrope_qwen(float *y, const float *x,
                                      const float * __restrict__ w,
                                      const uint32_t * __restrict__ mpos,
                                      uint32_t src_stride, uint32_t n_head,
                                      uint32_t n_tok, float eps) {
    uint32_t lid = threadIdx.x, head = blockIdx.x, tok = blockIdx.y;
    if (tok >= n_tok) return;
    uint32_t row = tok * n_head + head;
    float iv = x[(uint64_t)row * src_stride + lid];
    double ss = warp_sum_d((double)iv * (double)iv);
    __shared__ double sh_sum[8];
    __shared__ float sh_x[256];
    if ((lid & 31u) == 0u) sh_sum[lid >> 5u] = ss;
    __syncthreads();
    double tot = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3]
               + sh_sum[4] + sh_sum[5] + sh_sum[6] + sh_sum[7];
    float sc = rsqrtf((float)(tot / 256.0) + eps);
    sh_x[lid] = (iv * sc) * w[lid];
    __syncthreads();
    uint64_t dst = (uint64_t)row * 256u;
    if (lid < 32u) {
        uint32_t m3 = lid % 3u;
        uint32_t pos = (m3 == 1u) ? mpos[tok * 3u + 1u]
                     : ((m3 == 2u && lid < 30u) ? mpos[tok * 3u + 2u] : mpos[tok * 3u]);
        float theta = (float)pos * powf(10000000.0f, -2.0f * (float)lid / 64.0f);
        float c = cosf(theta), s = sinf(theta);
        float x0 = sh_x[lid], x1 = sh_x[lid + 32u];
        y[dst + lid] = x0 * c - x1 * s;
        y[dst + lid + 32u] = x0 * s + x1 * c;
    } else if (lid >= 64u) {
        y[dst + lid] = sh_x[lid];
    }
}

__global__ void k_rms_norm_rope_qwen(float * __restrict__ y, const float * __restrict__ x,
                                     const float * __restrict__ w, uint32_t src_stride,
                                     uint32_t n_head, uint32_t pos0, uint32_t n_tok, float eps,
                                     const p36_cu_step_args * __restrict__ step) {
    if (step) pos0 = step->rope_pos0;
    uint32_t lid = threadIdx.x, head = blockIdx.x, tok = blockIdx.y;
    if (tok >= n_tok) return;
    uint32_t row = tok * n_head + head;
    float iv = x[row * src_stride + lid];
    double ss = warp_sum_d((double)iv * (double)iv);
    __shared__ double sh_sum[8];
    __shared__ float sh_x[256];
    if ((lid & 31u) == 0u) sh_sum[lid >> 5u] = ss;
    __syncthreads();
    double tot = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3]
               + sh_sum[4] + sh_sum[5] + sh_sum[6] + sh_sum[7];
    float sc = rsqrtf((float)(tot / 256.0) + eps);
    sh_x[lid] = (iv * sc) * w[lid];
    __syncthreads();
    uint32_t dst = row * 256u;
    if (lid < 32u) {
        float theta = (float)(pos0 + tok) * powf(10000000.0f, -2.0f * (float)lid / 64.0f);
        float c = cosf(theta), s = sinf(theta);
        float x0 = sh_x[lid], x1 = sh_x[lid + 32u];
        y[dst + lid] = x0 * c - x1 * s;
        y[dst + lid + 32u] = x0 * s + x1 * c;
    } else if (lid >= 64u) {
        y[dst + lid] = sh_x[lid];
    }
}

__global__ void k_rms_norm_rope_kv_f16(half * __restrict__ kc, half * __restrict__ vc,
                                       const float * __restrict__ k, const float * __restrict__ v,
                                       const float * __restrict__ w, uint32_t src_stride,
                                       uint32_t n_head, uint32_t pos0, uint32_t rope_pos0,
                                       uint32_t n_tok, float eps,
                                       const p36_cu_step_args * __restrict__ step) {
    if (step) { pos0 = step->pos0; rope_pos0 = step->rope_pos0; }
    uint32_t lid = threadIdx.x, head = blockIdx.x, tok = blockIdx.y;
    if (tok >= n_tok) return;
    uint32_t row = tok * n_head + head;
    uint32_t pos = pos0 + tok;
    float iv = k[row * src_stride + lid];
    double ss = warp_sum_d((double)iv * (double)iv);
    __shared__ double sh_sum[8];
    __shared__ float sh_k[256];
    if ((lid & 31u) == 0u) sh_sum[lid >> 5u] = ss;
    __syncthreads();
    double tot = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3]
               + sh_sum[4] + sh_sum[5] + sh_sum[6] + sh_sum[7];
    float sc = rsqrtf((float)(tot / 256.0) + eps);
    sh_k[lid] = (iv * sc) * w[lid];
    __syncthreads();
    if (lid < 32u) {
        float theta = (float)(rope_pos0 + tok) * powf(10000000.0f, -2.0f * (float)lid / 64.0f);
        float c = cosf(theta), s = sinf(theta);
        float x0 = sh_k[lid], x1 = sh_k[lid + 32u];
        sh_k[lid] = x0 * c - x1 * s;
        sh_k[lid + 32u] = x0 * s + x1 * c;
    }
    __syncthreads();
    uint32_t dst = (pos * n_head + head) * 256u + lid;
    kc[dst] = __float2half_rn(sh_k[lid]);
    vc[dst] = __float2half_rn(v[row * 256u + lid]);
}

__global__ void k_rms_norm_rope_kv_quant(uint32_t * __restrict__ kc, uint32_t * __restrict__ vc,
                                         const float * __restrict__ k, const float * __restrict__ v,
                                         const float * __restrict__ w, uint32_t src_stride,
                                         uint32_t n_head, uint32_t pos0, uint32_t rope_pos0,
                                         uint32_t n_tok, float eps, uint32_t k_row_bytes, uint32_t v_row_bytes,
                                         const p36_cu_step_args * __restrict__ step) {
    if (step) { pos0 = step->pos0; rope_pos0 = step->rope_pos0; }
    uint32_t lid = threadIdx.x, head = blockIdx.x, tok = blockIdx.y;
    if (tok >= n_tok) return;
    uint32_t row = tok * n_head + head;
    uint32_t pos = pos0 + tok;

    __shared__ double sh_sum[8];
    __shared__ float sh_kv[256];
    __shared__ uint32_t sh_scale[8];
    __shared__ int sh_q[256];

    float iv = k[row * src_stride + lid];
    double ss = warp_sum_d((double)iv * (double)iv);
    if ((lid & 31u) == 0u) sh_sum[lid >> 5u] = ss;
    __syncthreads();
    double tot = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3]
               + sh_sum[4] + sh_sum[5] + sh_sum[6] + sh_sum[7];
    float nscale = rsqrtf((float)(tot / 256.0) + eps);
    sh_kv[lid] = (iv * nscale) * w[lid];
    __syncthreads();

    if (lid < 32u) {
        float theta = (float)(rope_pos0 + tok) * powf(10000000.0f, -2.0f * (float)lid / 64.0f);
        float c = cosf(theta), s = sinf(theta);
        float x0 = sh_kv[lid], x1 = sh_kv[lid + 32u];
        sh_kv[lid] = x0 * c - x1 * s;
        sh_kv[lid + 32u] = x0 * s + x1 * c;
    }
    __syncthreads();

    /* K -> Q8_0 (272 B = 68 uints per head) */
    {
        uint32_t blk = lid >> 5u, lane = lid & 31u;
        float kval = sh_kv[lid];
        float amax = warp_max_f(fabsf(kval));
        float d = (float)((double)amax / 127.0);
        float id = (d != 0.0f) ? (float)(1.0 / (double)d) : 0.0f;
        int q = (id != 0.0f) ? nearest_int_cu(kval * id) : 0;
        sh_q[lid] = min(max(q, -128), 127);
        if (lane == 0u) sh_scale[blk] = f16_rte_cu(d);
        __syncthreads();
        uint32_t base_u = (pos * k_row_bytes + head * 272u) >> 2u;
        if (lid < 68u) {
            uint32_t res = 0u;
            #pragma unroll
            for (uint32_t bi = 0u; bi < 4u; bi++) {
                uint32_t bp = lid * 4u + bi;
                uint32_t b = bp / 34u, off = bp - b * 34u;
                uint32_t bv = (off < 2u) ? ((sh_scale[b] >> (off * 8u)) & 0xffu)
                                         : ((uint32_t)sh_q[b * 32u + off - 2u] & 0xffu);
                res |= bv << (bi * 8u);
            }
            kc[base_u + lid] = res;
        }
    }
    __syncthreads();

    /* V -> Q8_0 or Q4_0 */
    if (v_row_bytes == n_head * 272u) {
        uint32_t blk = lid >> 5u, lane = lid & 31u;
        float vval = v[row * 256u + lid];
        float amax = warp_max_f(fabsf(vval));
        float d = (float)((double)amax / 127.0);
        float id = (d != 0.0f) ? (float)(1.0 / (double)d) : 0.0f;
        int q = (id != 0.0f) ? nearest_int_cu(vval * id) : 0;
        sh_q[lid] = min(max(q, -128), 127);
        if (lane == 0u) sh_scale[blk] = f16_rte_cu(d);
        __syncthreads();
        uint32_t base_u = (pos * v_row_bytes + head * 272u) >> 2u;
        if (lid < 68u) {
            uint32_t res = 0u;
            #pragma unroll
            for (uint32_t bi = 0u; bi < 4u; bi++) {
                uint32_t bp = lid * 4u + bi;
                uint32_t b = bp / 34u, off = bp - b * 34u;
                uint32_t bv = (off < 2u) ? ((sh_scale[b] >> (off * 8u)) & 0xffu)
                                         : ((uint32_t)sh_q[b * 32u + off - 2u] & 0xffu);
                res |= bv << (bi * 8u);
            }
            vc[base_u + lid] = res;
        }
    } else {
        uint32_t blk = lid >> 5u, lane = lid & 31u;
        float vval = v[row * 256u + lid];
        sh_kv[lid] = vval;
        float cur_v = vval;
        uint32_t cur_idx = lane;
        #pragma unroll
        for (uint32_t s = 16u; s > 0u; s >>= 1u) {
            float ov = __shfl_down_sync(0xffffffffu, cur_v, s);
            uint32_t oi = __shfl_down_sync(0xffffffffu, cur_idx, s);
            if (lane < s && (fabsf(ov) > fabsf(cur_v) || (fabsf(ov) == fabsf(cur_v) && oi < cur_idx))) {
                cur_v = ov; cur_idx = oi;
            }
        }
        float extreme = __shfl_sync(0xffffffffu, cur_v, 0);
        float d = extreme / -8.0f;
        float id = (d != 0.0f) ? (float)(1.0 / (double)d) : 0.0f;
        int q0 = min(max((int)(vval * id + 8.5f), 0), 15);
        int q = q0 - 8;
        double num = warp_sum_d((double)vval * (double)q);
        uint32_t den = warp_sum_u((uint32_t)(q * q));
        if (den != 0u) {
            float fit = (float)(num / (double)den);
            d = d + (fit - d) * 0.25f;
        }
        if (extreme == 0.0f) d = __uint_as_float(0x80000000u);
        id = (d != 0.0f) ? (float)(1.0 / (double)d) : 0.0f;
        sh_q[lid] = min(max((int)(vval * id + 8.5f), 0), 15);
        if (lane == 0u) sh_scale[blk] = f16_rte_cu(d);
        __syncthreads();
        uint32_t base_u = (pos * v_row_bytes + head * 144u) >> 2u;
        if (lid < 36u) {
            uint32_t res = 0u;
            #pragma unroll
            for (uint32_t bi = 0u; bi < 4u; bi++) {
                uint32_t bp = lid * 4u + bi;
                uint32_t b = bp / 18u, off = bp - b * 18u;
                uint32_t bv;
                if (off < 2u) bv = (sh_scale[b] >> (off * 8u)) & 0xffu;
                else {
                    uint32_t pi = off - 2u;
                    bv = ((uint32_t)sh_q[b * 32u + pi] & 0xfu)
                       | (((uint32_t)sh_q[b * 32u + pi + 16u] & 0xfu) << 4u);
                }
                res |= bv << (bi * 8u);
            }
            vc[base_u + lid] = res;
        }
    }
}

__global__ void k_kv_store_f16(half * __restrict__ kc, half * __restrict__ vc,
                               const float * __restrict__ k, const float * __restrict__ v,
                               uint32_t k_row, uint32_t v_row, uint32_t pos0, uint32_t n_tok,
                               const p36_cu_step_args * __restrict__ step) {
    if (step) pos0 = step->pos0;
    uint32_t tok = blockIdx.y;
    uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (tok >= n_tok) return;
    uint32_t pos = pos0 + tok;
    if (i < k_row) kc[(uint64_t)pos * k_row + i] = __float2half_rn(k[(uint64_t)tok * k_row + i]);
    if (i < v_row) vc[(uint64_t)pos * v_row + i] = __float2half_rn(v[(uint64_t)tok * v_row + i]);
}

__global__ void k_kv_store_quant(uint8_t * __restrict__ cache, const float * __restrict__ src,
                                 uint32_t row_elems, uint32_t cache_row_bytes,
                                 uint32_t pos0, uint32_t n_tok, uint32_t qtype,
                                 const p36_cu_step_args * __restrict__ step) {
    if (step) pos0 = step->pos0;
    uint32_t tok = blockIdx.y;
    uint32_t blk = blockIdx.x;
    uint32_t lane = threadIdx.x; /* 0..31 */
    if (tok >= n_tok || blk >= (row_elems >> 5u)) return;
    float val = src[(uint64_t)tok * row_elems + blk * 32u + lane];
    uint32_t blk_bytes = (qtype == 1u) ? 34u : 18u;
    uint8_t *dst = cache + (uint64_t)(pos0 + tok) * cache_row_bytes + blk * blk_bytes;
    if (qtype == 1u) {
        float amax = warp_max_f(fabsf(val));
        float d = (float)((double)amax / 127.0);
        float id = (d != 0.0f) ? (float)(1.0 / (double)d) : 0.0f;
        int q = min(max((id != 0.0f) ? nearest_int_cu(val * id) : 0, -128), 127);
        if (lane == 0u) {
            uint32_t su = f16_rte_cu(d);
            dst[0] = (uint8_t)(su & 0xffu);
            dst[1] = (uint8_t)((su >> 8u) & 0xffu);
        }
        dst[2u + lane] = (uint8_t)(q & 0xff);
    } else {
        float cur_v = val; uint32_t cur_idx = lane;
        #pragma unroll
        for (uint32_t s = 16u; s > 0u; s >>= 1u) {
            float ov = __shfl_down_sync(0xffffffffu, cur_v, s);
            uint32_t oi = __shfl_down_sync(0xffffffffu, cur_idx, s);
            if (lane < s && (fabsf(ov) > fabsf(cur_v) || (fabsf(ov) == fabsf(cur_v) && oi < cur_idx))) {
                cur_v = ov; cur_idx = oi;
            }
        }
        float extreme = __shfl_sync(0xffffffffu, cur_v, 0);
        float d = extreme / -8.0f;
        float id = (d != 0.0f) ? (float)(1.0 / (double)d) : 0.0f;
        int q = min(max((int)(val * id + 8.5f), 0), 15) - 8;
        double num = warp_sum_d((double)val * (double)q);
        uint32_t den = warp_sum_u((uint32_t)(q * q));
        if (den != 0u) d = d + ((float)(num / (double)den) - d) * 0.25f;
        if (extreme == 0.0f) d = __uint_as_float(0x80000000u);
        id = (d != 0.0f) ? (float)(1.0 / (double)d) : 0.0f;
        uint32_t qi = (uint32_t)min(max((int)(val * id + 8.5f), 0), 15);
        uint32_t qi_hi = __shfl_down_sync(0xffffffffu, qi, 16);
        if (lane == 0u) {
            uint32_t su = f16_rte_cu(d);
            dst[0] = (uint8_t)(su & 0xffu);
            dst[1] = (uint8_t)((su >> 8u) & 0xffu);
        }
        if (lane < 16u) dst[2u + lane] = (uint8_t)((qi & 0xfu) | ((qi_hi & 0xfu) << 4u));
    }
}

struct QsaPoolPre { uint32_t pre[9]; };

__global__ void k_qsa_pool_qrope(float * __restrict__ q_out, float * __restrict__ kraw_tail,
                                 uint32_t * __restrict__ kpool_q8, float * __restrict__ kpool_sc,
                                 const float * __restrict__ q_in, const float * __restrict__ k_in,
                                 const float * __restrict__ q_norm, const float * __restrict__ k_norm,
                                 const uint32_t * __restrict__ mpos,
                                 uint32_t pos0, uint32_t n_tok, uint32_t q_stride, uint32_t k_stride,
                                 uint32_t k_off, uint32_t do_q, float eps, uint32_t mode,
                                 uint32_t rope_pos0, QsaPoolPre pre_s,
                                 uint32_t n_pool_wgs_launch,
                                 const p36_cu_step_args * __restrict__ step) {
    if (step) { pos0 = step->pos0; rope_pos0 = step->rope_pos0; }
    uint32_t d = threadIdx.x, wg = blockIdx.x;
    uint32_t pos_end = pos0 + n_tok;
    uint32_t b0 = pos0 >> 2u, b_end = pos_end >> 2u;
    uint32_t n_new = b_end - b0;
    uint32_t n_pool_wgs = n_pool_wgs_launch;

    __shared__ float sh_v[128], sh_red[4];
    __shared__ uint8_t sh_q8[128];

    auto row_pos = [&](uint32_t p) -> uint3 {
        if (p < pos0 && !step) {   /* graph replay: pre_s is stale, the block is text (p36_qwen4_block_is_text) */
            uint32_t i = 3u * (p - ((pos0 >> 2u) << 2u));
            return make_uint3(pre_s.pre[i], pre_s.pre[i + 1u], pre_s.pre[i + 2u]);
        }
        if (mode == 2u && mpos) {
            uint32_t i = 3u * (p - pos0);
            return make_uint3(mpos[i], mpos[i + 1u], mpos[i + 2u]);
        }
        uint32_t rp = rope_pos0 + (p - pos0);
        return make_uint3(rp, rp, rp);
    };

    auto apply_rms_rope = [&](float v, float w_val, uint3 pos3) {
        float ss = warp_sum_f(v * v);
        if ((d & 31u) == 0u) sh_red[d >> 5u] = ss;
        __syncthreads();
        float inv = rsqrtf((sh_red[0] + sh_red[1] + sh_red[2] + sh_red[3]) * (1.0f / 128.0f) + eps);
        sh_v[d] = v * inv * w_val;
        __syncthreads();
        if (d < 32u) {
            uint32_t m3 = d % 3u;
            uint32_t pos = (m3 == 1u) ? pos3.y : ((m3 == 2u && d < 30u) ? pos3.z : pos3.x);
            float theta = (float)pos * powf(10000000.0f, -2.0f * (float)d / 64.0f);
            float c = cosf(theta), s = sinf(theta);
            float x0 = sh_v[d], x1 = sh_v[d + 32u];
            sh_v[d] = x0 * c - x1 * s;
            sh_v[d + 32u] = x0 * s + x1 * c;
        }
        __syncthreads();
    };

    if (wg < n_pool_wgs) {
        if (wg < n_new) {
            uint32_t b = b0 + wg, p_base = b << 2u;
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; i++) {
                uint32_t p = p_base + i;
                sum += (p < pos0) ? kraw_tail[i * 128u + d] : k_in[(p - pos0) * k_stride + k_off + d];
            }
            apply_rms_rope(sum * 0.25f, k_norm[d], mode ? row_pos(p_base) : make_uint3(p_base, p_base, p_base));
            float am = warp_max_f(fabsf(sh_v[d]));
            if ((d & 31u) == 0u) sh_red[d >> 5u] = am;
            __syncthreads();
            float amax = fmaxf(fmaxf(sh_red[0], sh_red[1]), fmaxf(sh_red[2], sh_red[3]));
            float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
            float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int qi = min(max(__float2int_rn(sh_v[d] * inv_sc), -127), 127);
            sh_q8[d] = (uint8_t)(qi & 0xff);
            __syncthreads();
            if (d < 32u) {
                uint32_t b4 = d << 2u;
                kpool_q8[b * 32u + d] = (uint32_t)sh_q8[b4] | ((uint32_t)sh_q8[b4 + 1u] << 8u)
                                      | ((uint32_t)sh_q8[b4 + 2u] << 16u) | ((uint32_t)sh_q8[b4 + 3u] << 24u);
            }
            if (d == 0u) kpool_sc[b] = sc;
        }
        if (wg == 0u) {
            uint32_t tail_start = max(pos0, b_end << 2u);
            for (uint32_t p = tail_start; p < pos_end; p++)
                kraw_tail[(p & 3u) * 128u + d] = k_in[(p - pos0) * k_stride + k_off + d];
        }
        return;
    }
    if (!do_q) return;
    uint32_t qi = wg - n_pool_wgs, tok = qi >> 2u, head = qi & 3u;
    if (tok >= n_tok) return;
    float qv = q_in[tok * q_stride + head * 128u + d];
    apply_rms_rope(qv, q_norm[d], mode ? row_pos(pos0 + tok) : make_uint3(pos0 + tok, pos0 + tok, pos0 + tok));
    q_out[(tok * 4u + head) * 128u + d] = sh_v[d];
}

template <uint32_t BM>
__global__ void k_qsa_score(const float4 * __restrict__ q4, const uint32_t * __restrict__ kpool_q8,
                            const float * __restrict__ kpool_sc, float * __restrict__ scores,
                            uint32_t pos0, uint32_t t0, uint32_t batch_m, uint32_t n_blocks, uint32_t score_stride,
                            const p36_cu_step_args * __restrict__ step) {
    if (step) { pos0 = step->pos0; n_blocks = (pos0 + t0 + batch_m) >> 2u; }
    uint32_t lane = threadIdx.x & 31u;
    uint32_t b = blockIdx.x * 4u + (threadIdx.x >> 5u);
    uint32_t tm0 = blockIdx.y * BM;
    if (b >= n_blocks || tm0 >= batch_m) return;

    float sc = kpool_sc[b];
    uint32_t kw = kpool_q8[b * 32u + lane];
    float k0 = (float)(int8_t)(kw & 0xffu) * sc;
    float k1 = (float)(int8_t)((kw >> 8u) & 0xffu) * sc;
    float k2 = (float)(int8_t)((kw >> 16u) & 0xffu) * sc;
    float k3 = (float)(int8_t)((kw >> 24u) & 0xffu) * sc;
    const float inv_sqrt_d = 0.08838834764831845f;

    #pragma unroll
    for (uint32_t tm = 0u; tm < BM; tm++) {
        uint32_t rel_t = tm0 + tm;
        if (rel_t < batch_m) {
            uint32_t t = t0 + rel_t;
            uint32_t n_full_t = (pos0 + t + 1u) >> 2u;
            if (b < n_full_t) {
                uint32_t qb = t * 128u + lane;
                float4 a0 = q4[qb], a1 = q4[qb + 32u], a2 = q4[qb + 64u], a3 = q4[qb + 96u];
                float d0 = warp_sum_f(k0*a0.x + k1*a0.y + k2*a0.z + k3*a0.w);
                float d1 = warp_sum_f(k0*a1.x + k1*a1.y + k2*a1.z + k3*a1.w);
                float d2 = warp_sum_f(k0*a2.x + k1*a2.y + k2*a2.z + k3*a2.w);
                float d3 = warp_sum_f(k0*a3.x + k1*a3.y + k2*a3.z + k3*a3.w);
                if (lane == 0u) {
                    scores[rel_t * score_stride + b] =
                        (fmaxf(0.0f, d0) + fmaxf(0.0f, d1) + fmaxf(0.0f, d2) + fmaxf(0.0f, d3)) * inv_sqrt_d;
                }
            } else if (lane == 0u) {
                scores[rel_t * score_stride + b] = -1e30f;
            }
        }
    }
}

__global__ void k_qsa_topk(const float * __restrict__ scores, uint32_t * __restrict__ sel_blk,
                           uint32_t pos0, uint32_t t0, uint32_t batch_m, uint32_t score_stride,
                           const p36_cu_step_args * __restrict__ step) {
    if (step) pos0 = step->pos0;
    uint32_t lid = threadIdx.x, rel_t = blockIdx.x;
    if (rel_t >= batch_m) return;
    uint32_t t = t0 + rel_t;
    uint32_t n_full = (pos0 + t + 1u) >> 2u;
    uint32_t dst_base = t * 512u;
    if (n_full <= 512u) {
        for (uint32_t b = lid; b < n_full; b += 256u) sel_blk[dst_base + b] = b;
        return;
    }

    __shared__ uint32_t sh_hist[256];
    __shared__ uint32_t sh_sg[2][8];
    __shared__ uint32_t sh_chosen, sh_rem, sh_cnt;

    uint32_t row = rel_t * score_stride;
    uint32_t sg_id = lid >> 5u, sg_lane = lid & 31u;
    uint32_t prefix = 0u, rem = 512u, final_mask = ~0u, final_cnt = 0u;

    for (uint32_t pass = 0u; pass < 4u; pass++) {
        uint32_t shift = (3u - pass) * 8u;
        uint32_t mask = (pass == 0u) ? 0u : (~0u << (shift + 8u));
        sh_hist[lid] = 0u;
        __syncthreads();

        uint32_t n_b0 = 0u;
        if (pass == 0u) {
            for (uint32_t b = lid; b < n_full; b += 256u) {
                uint32_t u = __float_as_uint(fmaxf(0.0f, scores[row + b]));
                uint32_t bucket = u >> 24u;
                if (bucket == 0u) n_b0++;
                else atomicAdd(&sh_hist[bucket], 1u);
            }
        } else {
            for (uint32_t b = lid; b < n_full; b += 256u) {
                uint32_t u = __float_as_uint(fmaxf(0.0f, scores[row + b]));
                if ((u & mask) == prefix) {
                    uint32_t bucket = (u >> shift) & 255u;
                    if (bucket == 0u) n_b0++;
                    else atomicAdd(&sh_hist[bucket], 1u);
                }
            }
        }
        uint32_t sg_b0 = warp_sum_u(n_b0);
        if (sg_lane == 0u && sg_b0 != 0u) atomicAdd(&sh_hist[0], sg_b0);
        __syncthreads();

        uint32_t ridx = 255u - lid;
        uint32_t val = sh_hist[ridx];
        uint32_t sg_incl = warp_incl_scan_u(val, sg_lane);
        uint32_t pp = pass & 1u;
        if (sg_lane == 31u) sh_sg[pp][sg_id] = sg_incl;
        __syncthreads();

        uint32_t sg_off = 0u;
        for (uint32_t s = 0u; s < sg_id; s++) sg_off += sh_sg[pp][s];
        uint32_t incl = sg_incl + sg_off, excl = incl - val;
        if (excl < rem && incl >= rem) { sh_chosen = ridx; sh_rem = rem - excl; sh_cnt = val; }
        __syncthreads();

        prefix |= (sh_chosen << shift);
        rem = sh_rem; final_cnt = sh_cnt;
        if (final_cnt == 1u) { final_mask = ~0u << shift; break; }
    }

    uint32_t total_gt = 512u - rem, out_gt = 0u, tile_i = 0u;
    for (uint32_t base = 0u; base < n_full && (out_gt < total_gt || final_cnt == 1u); base += 256u) {
        uint32_t b = base + lid, is_gt = 0u;
        if (b < n_full) {
            uint32_t u = __float_as_uint(fmaxf(0.0f, scores[row + b])) & final_mask;
            if (u > prefix) is_gt = 1u;
            else if (final_cnt == 1u && u == prefix) sel_blk[dst_base + 511u] = b;
        }
        uint32_t sg_incl = warp_incl_scan_u(is_gt, sg_lane);
        uint32_t pp = tile_i & 1u;
        if (sg_lane == 31u) sh_sg[pp][sg_id] = sg_incl;
        __syncthreads();
        uint32_t sg_off = 0u, tile_gt = 0u;
        for (uint32_t s = 0u; s < 8u; s++) { uint32_t c = sh_sg[pp][s]; if (s < sg_id) sg_off += c; tile_gt += c; }
        if (is_gt) sel_blk[dst_base + out_gt + sg_off + sg_incl - 1u] = b;
        out_gt += tile_gt; tile_i++;
    }
    if (final_cnt != 1u) {
        __syncthreads();
        uint32_t out_eq = 0u, rtile = 0u;
        uint32_t last_base = ((n_full - 1u) >> 8u) << 8u;
        for (int base = (int)last_base; base >= 0 && out_eq < rem; base -= 256) {
            uint32_t b = (uint32_t)base + lid, is_eq = 0u;
            if (b < n_full) {
                uint32_t u = __float_as_uint(fmaxf(0.0f, scores[row + b])) & final_mask;
                is_eq = (u == prefix) ? 1u : 0u;
            }
            uint32_t sg_incl = warp_incl_scan_u(is_eq, sg_lane);
            uint32_t sg_tot = warp_sum_u(is_eq);
            uint32_t pp = rtile & 1u;
            if (sg_lane == 31u) sh_sg[pp][sg_id] = sg_tot;
            __syncthreads();
            uint32_t sg_off = 0u, tile_eq = 0u;
            for (uint32_t s = 0u; s < 8u; s++) { uint32_t c = sh_sg[pp][s]; if (s > sg_id) sg_off += c; tile_eq += c; }
            if (is_eq) {
                uint32_t rank = out_eq + sg_off + (sg_tot - sg_incl);
                if (rank < rem) sel_blk[dst_base + total_gt + rank] = b;
            }
            out_eq += tile_eq; rtile++;
        }
    }
}

__device__ __forceinline__ uint4 load16_even(const uint32_t * __restrict__ buf, uint64_t byte_off) {
    uint64_t w = byte_off >> 2u;
    uint32_t a = __ldg(buf + w), b = __ldg(buf + w + 1u), c = __ldg(buf + w + 2u), d = __ldg(buf + w + 3u);
    if ((byte_off & 2u) == 0u) return make_uint4(a, b, c, d);
    uint32_t e = __ldg(buf + w + 4u);
    return make_uint4((a >> 16u) | (b << 16u), (b >> 16u) | (c << 16u),
                      (c >> 16u) | (d << 16u), (d >> 16u) | (e << 16u));
}

__device__ __forceinline__ float load_f16_byte(const uint32_t * __restrict__ buf, uint64_t byte_off) {
    uint32_t w = __ldg(buf + (byte_off >> 2u));
    uint16_t h = (uint16_t)((byte_off & 2u) ? (w >> 16u) : (w & 0xffffu));
    return __half2float(__ushort_as_half(h));
}

/* Unified GQA-8 FlashAttention kernel (head_dim=256, n_head=8*n_head_kv):
 * Handles BOTH QSA sparse (SPARSE=true) and dense causal/bidir (SPARSE=false),
 * BOTH prefill single-pass (SPLIT_K=false) and split-K decode/verify (SPLIT_K=true),
 * and F16 / Q8_0 / Q4_0 KV caches. 8 warps = 8 Q heads per KV head, 16-key half2 tile in smem. */
template <bool SPARSE, bool SPLIT_K, bool PAGED>
__global__ void __launch_bounds__(256, 3)
k_attn_gqa8(float * __restrict__ y, const float * __restrict__ q,
            const float * __restrict__ qg, const uint32_t * __restrict__ kc,
            const uint32_t * __restrict__ vc, const uint32_t * __restrict__ sel_blk,
            const float * __restrict__ sinks,
            uint32_t pos0, uint32_t n_tok, uint32_t n_head, uint32_t n_head_kv,
            uint32_t qg_stride, uint32_t n_spans, uint32_t span_keys,
            uint32_t k_type, uint32_t v_type, uint32_t k_row_bytes, uint32_t v_row_bytes,
            int bidir, const p36_cu_step_args * __restrict__ step) {
    if (step) {
        pos0 = step->pos0;
        if (!SPARSE && SPLIT_K) span_keys = step->dense_span_keys;
    }
    const uint32_t BK = 16u, HD = 256u;
    const float NEG_BIG = -3.402823466e38f;

    uint32_t lid = threadIdx.x;
    uint32_t qh = lid >> 5u, lane = lid & 31u;
    uint32_t kvh = blockIdx.x, tok = blockIdx.y;
    uint32_t h = kvh * 8u + qh;

    uint32_t p = pos0 + tok;
    uint32_t n_full_blk = (p + 1u) >> 2u;
    uint32_t n_sel_blk = min(n_full_blk, 512u);
    uint32_t blk_toks = n_sel_blk << 2u;
    uint32_t n_keys = SPARSE ? (blk_toks + ((p + 1u) & 3u)) : (bidir ? (pos0 + n_tok) : (p + 1u));

    uint32_t d0 = lane * 4u, d1 = 128u + d0;
    uint32_t k_start = 0u, k_end = n_keys;
    uint32_t span = 0u;
    if (SPLIT_K) {
        span = blockIdx.z;
        k_start = span * span_keys;
        k_end = min(n_keys, k_start + span_keys);
        if (k_start >= k_end) {
            uint32_t pstride = HD + 2u;
            uint64_t pbase = ((uint64_t)(tok * n_head + h) * n_spans + span) * pstride;
            y[pbase+d0]=0.f; y[pbase+d0+1]=0.f; y[pbase+d0+2]=0.f; y[pbase+d0+3]=0.f;
            y[pbase+d1]=0.f; y[pbase+d1+1]=0.f; y[pbase+d1+2]=0.f; y[pbase+d1+3]=0.f;
            if (lane == 0u) { y[pbase + HD] = NEG_BIG; y[pbase + HD + 1u] = 0.0f; }
            return;
        }
    } else if (k_end == 0u) return;

    __shared__ half2 sh_k[BK * 128u]; /* 16 * 256 halfs = 8 KiB */
    __shared__ half2 sh_v[BK * 128u]; /* 16 * 256 halfs = 8 KiB */

    uint64_t q_base = (uint64_t)(tok * n_head + h) * 256u;
    float4 q0 = *reinterpret_cast<const float4 *>(q + q_base + d0);
    float4 q1 = *reinterpret_cast<const float4 *>(q + q_base + d1);
    q0.x *= 0.0625f; q0.y *= 0.0625f; q0.z *= 0.0625f; q0.w *= 0.0625f;
    q1.x *= 0.0625f; q1.y *= 0.0625f; q1.z *= 0.0625f; q1.w *= 0.0625f;
    half2 qh0 = __floats2half2_rn(q0.x, q0.y), qh1 = __floats2half2_rn(q0.z, q0.w);
    half2 qh2 = __floats2half2_rn(q1.x, q1.y), qh3 = __floats2half2_rn(q1.z, q1.w);

    float4 acc0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 acc1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float m = NEG_BIG, l = 0.0f;

    uint32_t st_key = lid >> 4u, st_seg = lid & 15u;
    uint32_t st_blk = st_seg >> 1u, st_half = st_seg & 1u;
    uint32_t sidx = st_key * 128u + st_seg * 8u;
    uint64_t sel_base = (uint64_t)tok * (PAGED ? 513u : 512u);

    auto stage_one = [&](const uint32_t *buf, half2 *sh, uint32_t type, uint32_t row_bytes, uint32_t key) {
        if (type == 1u) {
            uint64_t kb = (uint64_t)key * row_bytes + kvh * 272u + st_blk * 34u;
            float kd = load_f16_byte(buf, kb);
            uint4 kw = load16_even(buf, kb + 2u + st_half * 16u);
            uint32_t wa[4] = { kw.x, kw.y, kw.z, kw.w };
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; c++) {
                uint32_t u = wa[c];
                sh[sidx + 2u * c + 0u] = __floats2half2_rn((float)(int8_t)(u & 0xffu) * kd, (float)(int8_t)((u >> 8u) & 0xffu) * kd);
                sh[sidx + 2u * c + 1u] = __floats2half2_rn((float)(int8_t)((u >> 16u) & 0xffu) * kd, (float)(int8_t)((u >> 24u) & 0xffu) * kd);
            }
        } else if (type == 0u) {
            uint64_t kw0 = ((uint64_t)key * row_bytes) / 4u + kvh * 128u + st_seg * 8u;
            #pragma unroll
            for (uint32_t c = 0u; c < 8u; c++) sh[sidx + c] = unpack_h2(__ldg(buf + kw0 + c));
        } else {
            uint64_t kb = (uint64_t)key * row_bytes + kvh * 144u + st_blk * 18u;
            float kd = load_f16_byte(buf, kb);
            uint4 kw = load16_even(buf, kb + 2u);
            uint32_t wa[4] = { kw.x, kw.y, kw.z, kw.w };
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; c++) {
                uint32_t u = st_half ? ((wa[c] >> 4u) & 0x0f0f0f0fu) : (wa[c] & 0x0f0f0f0fu);
                sh[sidx + 2u * c + 0u] = __floats2half2_rn(((float)(u & 0xfu) - 8.0f) * kd, ((float)((u >> 8u) & 0xfu) - 8.0f) * kd);
                sh[sidx + 2u * c + 1u] = __floats2half2_rn(((float)((u >> 16u) & 0xfu) - 8.0f) * kd, ((float)((u >> 24u) & 0xfu) - 8.0f) * kd);
            }
        }
    };

    for (uint32_t k_off = k_start; k_off < k_end; k_off += BK) {
        uint32_t tile_keys = min(BK, k_end - k_off);
        if (st_key < tile_keys) {
            uint32_t k_idx = k_off + st_key;
            uint32_t key = k_idx;
            if (SPARSE) {
                if (PAGED) {
                    key = (k_idx < blk_toks) ? ((sel_blk[sel_base + (k_idx >> 2u)] << 2u) + (k_idx & 3u))
                                             : ((sel_blk[sel_base + 512u] << 2u) + (k_idx - blk_toks));
                } else {
                    key = (k_idx < blk_toks) ? ((sel_blk[sel_base + (k_idx >> 2u)] << 2u) + (k_idx & 3u))
                                             : ((n_full_blk << 2u) + (k_idx - blk_toks));
                }
            }
            stage_one(kc, sh_k, k_type, k_row_bytes, key);
            stage_one(vc, sh_v, v_type, v_row_bytes, key);
        } else {
            #pragma unroll
            for (uint32_t c = 0u; c < 8u; c++) {
                sh_k[sidx + c] = unpack_h2(0u);
                sh_v[sidx + c] = unpack_h2(0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t sub = 0u; sub < BK; sub += 8u) {
            if (sub >= tile_keys) break;
            float s[8];
            #pragma unroll
            for (uint32_t kk = 0u; kk < 8u; kk++) {
                uint32_t kr = (sub + kk) * 128u + lane * 2u;
                uint2 k0 = *reinterpret_cast<const uint2 *>(&sh_k[kr]);
                uint2 k1 = *reinterpret_cast<const uint2 *>(&sh_k[kr + 64u]);
                half2 hacc = __hmul2(qh0, unpack_h2(k0.x));
                hacc = __hfma2(qh1, unpack_h2(k0.y), hacc);
                hacc = __hfma2(qh2, unpack_h2(k1.x), hacc);
                hacc = __hfma2(qh3, unpack_h2(k1.y), hacc);
                float2 hf = __half22float2(hacc);
                float sc = warp_sum_f(hf.x + hf.y);
                s[kk] = (sub + kk < tile_keys) ? sc : NEG_BIG;
            }
            float tmax = fmaxf(fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3])),
                               fmaxf(fmaxf(s[4], s[5]), fmaxf(s[6], s[7])));
            float nm = fmaxf(m, tmax);
            float rs = expf(m - nm);
            m = nm;
            float ps = 0.0f;
            #pragma unroll
            for (uint32_t kk = 0u; kk < 8u; kk++) { s[kk] = expf(s[kk] - nm); ps += s[kk]; }
            l = l * rs + ps;
            acc0.x *= rs; acc0.y *= rs; acc0.z *= rs; acc0.w *= rs;
            acc1.x *= rs; acc1.y *= rs; acc1.z *= rs; acc1.w *= rs;

            #pragma unroll
            for (uint32_t kk = 0u; kk < 8u; kk++) {
                uint32_t vr = (sub + kk) * 128u + lane * 2u;
                float wv = s[kk];
                uint2 v0 = *reinterpret_cast<const uint2 *>(&sh_v[vr]);
                uint2 v1 = *reinterpret_cast<const uint2 *>(&sh_v[vr + 64u]);
                float2 v0a = __half22float2(unpack_h2(v0.x)), v0b = __half22float2(unpack_h2(v0.y));
                float2 v1a = __half22float2(unpack_h2(v1.x)), v1b = __half22float2(unpack_h2(v1.y));
                acc0.x = fmaf(wv, v0a.x, acc0.x); acc0.y = fmaf(wv, v0a.y, acc0.y);
                acc0.z = fmaf(wv, v0b.x, acc0.z); acc0.w = fmaf(wv, v0b.y, acc0.w);
                acc1.x = fmaf(wv, v1a.x, acc1.x); acc1.y = fmaf(wv, v1a.y, acc1.y);
                acc1.z = fmaf(wv, v1b.x, acc1.z); acc1.w = fmaf(wv, v1b.y, acc1.w);
            }
        }
        __syncthreads();
    }

    if (SPLIT_K) {
        uint32_t pstride = HD + 2u;
        uint64_t pbase = ((uint64_t)(tok * n_head + h) * n_spans + span) * pstride;
        y[pbase+d0]=acc0.x; y[pbase+d0+1]=acc0.y; y[pbase+d0+2]=acc0.z; y[pbase+d0+3]=acc0.w;
        y[pbase+d1]=acc1.x; y[pbase+d1+1]=acc1.y; y[pbase+d1+2]=acc1.z; y[pbase+d1+3]=acc1.w;
        if (lane == 0u) { y[pbase + HD] = m; y[pbase + HD + 1u] = l; }
    } else {
        if (sinks) l += expf(sinks[h] - m);
        float inv = (l > 0.0f) ? (1.0f / l) : 1.0f;
        uint64_t g_base = (uint64_t)tok * qg_stride + h * 512u + 256u;
        uint64_t y_base = (uint64_t)(tok * n_head + h) * 256u;
        float4 g0 = *reinterpret_cast<const float4 *>(qg + g_base + d0);
        float4 g1 = *reinterpret_cast<const float4 *>(qg + g_base + d1);
        *reinterpret_cast<float4 *>(y + y_base + d0) = make_float4(
            acc0.x * inv * sigmoid_f(g0.x), acc0.y * inv * sigmoid_f(g0.y),
            acc0.z * inv * sigmoid_f(g0.z), acc0.w * inv * sigmoid_f(g0.w));
        *reinterpret_cast<float4 *>(y + y_base + d1) = make_float4(
            acc1.x * inv * sigmoid_f(g1.x), acc1.y * inv * sigmoid_f(g1.y),
            acc1.z * inv * sigmoid_f(g1.z), acc1.w * inv * sigmoid_f(g1.w));
    }
}

__global__ void k_attn_combine(const float * __restrict__ part, const float * __restrict__ qg,
                               const float * __restrict__ sinks, float * __restrict__ y,
                               uint32_t pos0, uint32_t n_head, uint32_t head_dim, uint32_t n_spans,
                               uint32_t qg_stride, uint32_t has_sinks, uint32_t span_keys,
                               const p36_cu_step_args * __restrict__ step) {
    if (step) {
        pos0 = step->pos0;
        if (has_sinks == 0xFFFFFFFEu) has_sinks = step->qsa_n_sel_tok << 1u;
        else span_keys = step->dense_span_keys;
    }
    uint32_t j = threadIdx.x, h = blockIdx.x, tok = blockIdx.y;
    if (j >= head_dim) return;
    uint32_t bidir_n_kv = has_sinks >> 1u;
    uint32_t n_kv = bidir_n_kv ? bidir_n_kv : (pos0 + tok + 1u);
    uint32_t spans = (n_kv + span_keys - 1u) / span_keys;
    uint32_t pstride = head_dim + 2u;
    uint64_t pbase = (uint64_t)(tok * n_head + h) * n_spans * pstride;

    float acc = part[pbase + j];
    float m = part[pbase + head_dim];
    float l = part[pbase + head_dim + 1u];
    for (uint32_t s = 1u; s < spans; s++) {
        uint64_t sb = pbase + s * pstride;
        float ms = part[sb + head_dim], ls = part[sb + head_dim + 1u];
        float nm = fmaxf(m, ms);
        float r = expf(m - nm), rs = expf(ms - nm);
        l = l * r + ls * rs;
        acc = acc * r + part[sb + j] * rs;
        m = nm;
    }
    if ((has_sinks & 1u) && sinks) l += expf(sinks[h] - m);
    float inv = (l > 0.0f) ? (1.0f / l) : 1.0f;
    float gv = qg[(uint64_t)tok * qg_stride + h * (head_dim * 2u) + head_dim + j];
    y[(uint64_t)(tok * n_head + h) * head_dim + j] = (acc * inv) * sigmoid_f(gv);
}

/* =========================================================================
 * 5. BCQ Dense Kernels (Decode GEMVs, Fused HC, and Prefill Dequant+TC)
 * ========================================================================= */
__global__ void k_wht32_f32_to_f16(const float * __restrict__ x_in,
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

    float v = x_in[(uint64_t)row * K + (blk << 5u) + lane];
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
        x_out[(uint64_t)row * (K >> 1u) + (blk << 4u) + (lane >> 1u)] = __floats2half2_rn(v, v_odd);
    }
}

/* Q8R 1-row-per-CTA GEMV (128 threads/row): high occupancy for narrow N <= 512, K >= 1024. */
template <uint32_t BM>
__global__ void k_dense_q8r_1row(const uint4 * __restrict__ w4, const uint32_t * __restrict__ w1,
                                 const float4 * __restrict__ x4, float * __restrict__ out,
                                 uint32_t N, uint32_t K, uint32_t M, uint32_t sc_off_w) {
    uint32_t row = blockIdx.x;
    uint32_t m0 = blockIdx.y * BM;
    uint32_t lid = threadIdx.x;
    if (row >= N || m0 >= M) return;
    uint32_t nl = K >> 4u, ng = K >> 7u, k4 = K >> 2u;
    float acc[BM];
    #pragma unroll
    for (uint32_t t = 0u; t < BM; t++) acc[t] = 0.0f;

    for (uint32_t li = lid; li < nl; li += 128u) {
        uint4 w = __ldg(w4 + (uint64_t)row * nl + li);
        float sc = read_scale_f16_cu(w1, sc_off_w, row, li >> 3u, ng);
        uint32_t wa[4] = { w.x, w.y, w.z, w.w };
        #pragma unroll
        for (uint32_t t = 0u; t < BM; t++) {
            uint32_t m = min(m0 + t, M - 1u);
            float d = 0.0f;
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; p++) {
                float4 xv = x4[(uint64_t)m * k4 + li * 4u + p];
                uint32_t u = wa[p];
                d = fmaf((float)(int8_t)(u & 0xffu), xv.x, d);
                d = fmaf((float)(int8_t)((u >> 8u) & 0xffu), xv.y, d);
                d = fmaf((float)(int8_t)((u >> 16u) & 0xffu), xv.z, d);
                d = fmaf((float)(int8_t)((u >> 24u) & 0xffu), xv.w, d);
            }
            acc[t] = fmaf(sc, d, acc[t]);
        }
    }
    __shared__ float sh[BM][4];
    uint32_t wid = lid >> 5u, lane = lid & 31u;
    #pragma unroll
    for (uint32_t t = 0u; t < BM; t++) {
        float s = warp_sum_f(acc[t]);
        if (lane == 0u) sh[t][wid] = s;
    }
    __syncthreads();
    if (lid == 0u) {
        #pragma unroll
        for (uint32_t t = 0u; t < BM; t++) {
            if (m0 + t < M) out[(uint64_t)(m0 + t) * N + row] = sh[t][0] + sh[t][1] + sh[t][2] + sh[t][3];
        }
    }
}

/* General Q8R GEMV (4 rows/CTA, 32 threads/row, 2x unrolled prefetch + __ldg -> ~99% peak DRAM BW). */
template <uint32_t BM>
__global__ void k_dense_q8r_gemv(const uint4 * __restrict__ w4, const uint32_t * __restrict__ w1,
                                 const float4 * __restrict__ x4, float * __restrict__ out,
                                 const uint32_t * __restrict__ perm, const uint32_t * __restrict__ act,
                                 uint32_t N, uint32_t K, uint32_t M, uint32_t sc_off_w, uint32_t ldy) {
    uint32_t idx = blockIdx.x * 4u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m0 = blockIdx.y * BM;
    if (idx >= N || m0 >= M) return;
    uint32_t row = act ? act[idx] : idx;
    uint32_t dst_col = perm ? perm[row] : row;
    uint32_t nl = K >> 4u, ng = K >> 7u, k4 = K >> 2u;
    const uint4 *wr = w4 + (uint64_t)row * nl;

    float acc[BM];
    #pragma unroll
    for (uint32_t t = 0u; t < BM; t++) acc[t] = 0.0f;

    auto accum_w = [&](uint4 w, float sc, uint32_t li) {
        const uint32_t wa[4] = { w.x, w.y, w.z, w.w };
        #pragma unroll
        for (uint32_t t = 0u; t < BM; t++) {
            uint32_t m = min(m0 + t, M - 1u);
            float d = 0.0f;
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; p++) {
                float4 xv = __ldg(x4 + (uint64_t)m * k4 + li * 4u + p);
                char4 c = *reinterpret_cast<const char4 *>(&wa[p]);
                d = fmaf((float)c.x, xv.x, d);
                d = fmaf((float)c.y, xv.y, d);
                d = fmaf((float)c.z, xv.z, d);
                d = fmaf((float)c.w, xv.w, d);
            }
            acc[t] = fmaf(sc, d, acc[t]);
        }
    };

    for (uint32_t li = lane; li < nl; li += 64u) {
        uint4 w0 = __ldg(wr + li);
        float sc0 = read_scale_f16_cu(w1, sc_off_w, row, li >> 3u, ng);
        uint32_t li1 = li + 32u;
        uint4 w1v = (li1 < nl) ? __ldg(wr + li1) : make_uint4(0u, 0u, 0u, 0u);
        float sc1 = (li1 < nl) ? read_scale_f16_cu(w1, sc_off_w, row, li1 >> 3u, ng) : 0.0f;
        accum_w(w0, sc0, li);
        if (li1 < nl) accum_w(w1v, sc1, li1);
    }
    #pragma unroll
    for (uint32_t t = 0u; t < BM; t++) {
        float s = warp_sum_f(acc[t]);
        if (lane == 0u && m0 + t < M) out[(uint64_t)(m0 + t) * ldy + dst_col] = s;
    }
}

/* Fused Qwen4 HC down_proj [260, 8192] Q8R + 0.25*SiLU(lo) + 0.25*inj (128 threads/row, 2x prefetch). */
template <uint32_t BM>
__global__ void k_bcq_hc_down_lo(const uint4 * __restrict__ w4, const uint32_t * __restrict__ w1,
                                 const float4 * __restrict__ xn4, float * __restrict__ lo,
                                 float * __restrict__ inj, uint32_t M, uint32_t sc_off_w) {
    uint32_t row = blockIdx.x;
    uint32_t m0 = blockIdx.y * BM;
    uint32_t lid = threadIdx.x;
    if (row >= 260u || m0 >= M) return;
    const uint32_t nl = 512u, ng = 64u, k4 = 2048u;
    const uint4 *wr = w4 + (uint64_t)row * nl;
    float acc[BM];
    #pragma unroll
    for (uint32_t t = 0u; t < BM; t++) acc[t] = 0.0f;

    auto accum_w = [&](uint4 w, float sc, uint32_t li) {
        const uint32_t wa[4] = { w.x, w.y, w.z, w.w };
        #pragma unroll
        for (uint32_t t = 0u; t < BM; t++) {
            uint32_t m = min(m0 + t, M - 1u);
            float d = 0.0f;
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; p++) {
                float4 xv = __ldg(xn4 + (uint64_t)m * k4 + li * 4u + p);
                char4 c = *reinterpret_cast<const char4 *>(&wa[p]);
                d = fmaf((float)c.x, xv.x, d);
                d = fmaf((float)c.y, xv.y, d);
                d = fmaf((float)c.z, xv.z, d);
                d = fmaf((float)c.w, xv.w, d);
            }
            acc[t] = fmaf(sc, d, acc[t]);
        }
    };

    #pragma unroll
    for (uint32_t s = 0u; s < 4u; s += 2u) {
        uint32_t li0 = s * 128u + lid, li1 = (s + 1u) * 128u + lid;
        uint4 w0 = __ldg(wr + li0), w1v = __ldg(wr + li1);
        float sc0 = read_scale_f16_cu(w1, sc_off_w, row, li0 >> 3u, ng);
        float sc1 = read_scale_f16_cu(w1, sc_off_w, row, li1 >> 3u, ng);
        accum_w(w0, sc0, li0);
        accum_w(w1v, sc1, li1);
    }
    __shared__ float sh[BM][4];
    uint32_t wid = lid >> 5u, lane = lid & 31u;
    #pragma unroll
    for (uint32_t t = 0u; t < BM; t++) {
        float s = warp_sum_f(acc[t]);
        if (lane == 0u) sh[t][wid] = s;
    }
    __syncthreads();
    if (lid == 0u) {
        #pragma unroll
        for (uint32_t t = 0u; t < BM; t++) {
            uint32_t m = m0 + t;
            if (m < M) {
                float v = (sh[t][0] + sh[t][1] + sh[t][2] + sh[t][3]) * 0.25f;
                if (row < 256u) lo[(uint64_t)m * 256u + row] = v * sigmoid_f(v);
                else inj[(uint64_t)m * 4u + (row - 256u)] = v;
            }
        }
    }
}

/* Fused Qwen4 HC up_proj [8192, 256] Q8R + hc_mean (16 lanes/channel, 8 channels/CTA = 128 threads, 256 CTAs). */
template <uint32_t BM>
__global__ void k_bcq_hc_up_mean(const uint4 * __restrict__ w4, const uint32_t * __restrict__ w1,
                                 const float4 * __restrict__ lo4, const float * __restrict__ xn,
                                 float * __restrict__ y, uint32_t M, uint32_t sc_off_w) {
    uint32_t m0 = blockIdx.y * BM;
    if (m0 >= M) return;
    uint32_t gtid = blockIdx.x * 128u + threadIdx.x;
    uint32_t i = gtid >> 4u, j = gtid & 15u;
    if (i >= 2048u) return;
    uint32_t grp = j >> 3u;

    float4 lx[BM][4];
    float mean_acc[BM];
    #pragma unroll
    for (uint32_t t = 0u; t < BM; t++) {
        uint32_t m = min(m0 + t, M - 1u);
        uint32_t lb = m * 64u + (j << 2u);
        lx[t][0] = __ldg(lo4 + lb);      lx[t][1] = __ldg(lo4 + lb + 1u);
        lx[t][2] = __ldg(lo4 + lb + 2u); lx[t][3] = __ldg(lo4 + lb + 3u);
        mean_acc[t] = 0.0f;
    }

    #pragma unroll
    for (uint32_t s = 0u; s < 4u; s++) {
        uint32_t row = s * 2048u + i;
        uint4 w = __ldg(w4 + row * 16u + j);
        float sc = read_scale_f16_cu(w1, sc_off_w, row, grp, 2u);
        const uint32_t wa[4] = { w.x, w.y, w.z, w.w };
        #pragma unroll
        for (uint32_t t = 0u; t < BM; t++) {
            float d = 0.0f;
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; p++) {
                char4 c = *reinterpret_cast<const char4 *>(&wa[p]);
                float4 xv = lx[t][p];
                d = fmaf((float)c.x, xv.x, d);
                d = fmaf((float)c.y, xv.y, d);
                d = fmaf((float)c.z, xv.z, d);
                d = fmaf((float)c.w, xv.w, d);
            }
            float a = sc * d;
            a += __shfl_xor_sync(0xffffffffu, a, 8);
            a += __shfl_xor_sync(0xffffffffu, a, 4);
            a += __shfl_xor_sync(0xffffffffu, a, 2);
            a += __shfl_xor_sync(0xffffffffu, a, 1);
            if (j == 0u && m0 + t < M) {
                mean_acc[t] += __ldg(xn + (uint64_t)(m0 + t) * 8192u + s * 2048u + i) * sigmoid_f(a);
            }
        }
    }
    if (j == 0u) {
        #pragma unroll
        for (uint32_t t = 0u; t < BM; t++) {
            if (m0 + t < M) y[(uint64_t)(m0 + t) * 2048u + i] = mean_acc[t] * 0.25f;
        }
    }
}

/* Q6R GEMV (4 rows/CTA = 128 threads, 2x unrolled prefetch + __ldg): supports F16 WHT and direct F32 inputs. */
template <uint32_t BM, bool F16_X>
__global__ void k_dense_q6r_gemv(const uint4 * __restrict__ w4, const uint2 * __restrict__ w2,
                                 const uint32_t * __restrict__ w1, const void * __restrict__ x_void,
                                 float * __restrict__ out, uint32_t N, uint32_t K, uint32_t M,
                                 uint32_t hi_off_w, uint32_t sc_off_w, uint32_t lpr) {
    uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5u);
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m0 = blockIdx.y * BM;
    if (row >= N || m0 >= M) return;
    uint32_t nl = K >> 5u, ng = K >> 7u, k8 = K >> 3u;
    const uint4 *x4_h = reinterpret_cast<const uint4 *>(x_void);
    const float4 *x4_f = reinterpret_cast<const float4 *>(x_void);
    const half2 bias = __float2half2_rn(-1056.0f);

    float acc[BM];
    #pragma unroll
    for (uint32_t t = 0u; t < BM; t++) acc[t] = 0.0f;

    auto accum_q6 = [&](uint4 w, uint2 hv, float sc, uint32_t li) {
        uint32_t tblk = li / lpr, j = li % lpr;
        const uint32_t wa[4] = { w.x, w.y, w.z, w.w };
        #pragma unroll
        for (uint32_t t = 0u; t < BM; t++) {
            uint32_t m = min(m0 + t, M - 1u);
            float d = 0.0f;
            #pragma unroll
            for (uint32_t q = 0u; q < 4u; q++) {
                uint32_t wq = wa[q];
                uint32_t hw = (q < 2u) ? hv.x : hv.y;
                uint32_t h = (q & 1u) ? (hw >> 8u) : hw;
                half2 p0 = __hadd2(unpack_h2(( wq         & 0x000F000Fu) | ((h << 4u) & 0x00300030u) | 0x64006400u), bias);
                half2 p1 = __hadd2(unpack_h2(((wq >>  4u) & 0x000F000Fu) | ((h << 2u) & 0x00300030u) | 0x64006400u), bias);
                half2 p2 = __hadd2(unpack_h2(((wq >>  8u) & 0x000F000Fu) | ( h        & 0x00300030u) | 0x64006400u), bias);
                half2 p3 = __hadd2(unpack_h2(((wq >> 12u) & 0x000F000Fu) | ((h >> 2u) & 0x00300030u) | 0x64006400u), bias);
                uint32_t xidx = (tblk * 4u + q) * lpr + j;
                if (F16_X) {
                    uint4 xv = __ldg(x4_h + (uint64_t)m * k8 + xidx);
                    half2 a0 = __hmul2(p0, unpack_h2(xv.x));
                    half2 a1 = __hmul2(p1, unpack_h2(xv.y));
                    half2 a2 = __hmul2(p2, unpack_h2(xv.z));
                    half2 a3 = __hmul2(p3, unpack_h2(xv.w));
                    a0 = __hadd2(a0, a1); a2 = __hadd2(a2, a3); a0 = __hadd2(a0, a2);
                    d += __half2float(a0.x) + __half2float(a0.y);
                } else {
                    float4 xa = __ldg(x4_f + (uint64_t)m * (k8 << 1u) + xidx * 2u + 0u);
                    float4 xb = __ldg(x4_f + (uint64_t)m * (k8 << 1u) + xidx * 2u + 1u);
                    float2 f0 = __half22float2(p0), f1 = __half22float2(p1), f2 = __half22float2(p2), f3 = __half22float2(p3);
                    d = fmaf(f0.x, xa.x, d); d = fmaf(f0.y, xa.y, d);
                    d = fmaf(f1.x, xa.z, d); d = fmaf(f1.y, xa.w, d);
                    d = fmaf(f2.x, xb.x, d); d = fmaf(f2.y, xb.y, d);
                    d = fmaf(f3.x, xb.z, d); d = fmaf(f3.y, xb.w, d);
                }
            }
            acc[t] = fmaf(sc, d, acc[t]);
        }
    };

    const uint4 *wr = w4 + (uint64_t)row * nl;
    const uint2 *hr = w2 + (hi_off_w >> 1u) + (uint64_t)row * nl;
    for (uint32_t li = lane; li < nl; li += 64u) {
        uint4 w0 = __ldg(wr + li);
        uint2 h0 = __ldg(hr + li);
        float sc0 = read_scale_f16_cu(w1, sc_off_w, row, li >> 2u, ng);
        uint32_t li1 = li + 32u;
        uint4 w1v = (li1 < nl) ? __ldg(wr + li1) : make_uint4(0u, 0u, 0u, 0u);
        uint2 h1v = (li1 < nl) ? __ldg(hr + li1) : make_uint2(0u, 0u);
        float sc1 = (li1 < nl) ? read_scale_f16_cu(w1, sc_off_w, row, li1 >> 2u, ng) : 0.0f;
        accum_q6(w0, h0, sc0, li);
        if (li1 < nl) accum_q6(w1v, h1v, sc1, li1);
    }
    #pragma unroll
    for (uint32_t t = 0u; t < BM; t++) {
        float s = warp_sum_f(acc[t]);
        if (lane == 0u && m0 + t < M) out[(uint64_t)(m0 + t) * N + row] = s;
    }
}

/* NF4B GEMV (supports perm scatter for bucketed lm_head cold rows). */
template <uint32_t BM>
__global__ void k_dense_nf4b_gemv(const uint4 * __restrict__ w4, const uint32_t * __restrict__ w1,
                                  const uint32_t * __restrict__ cb, const uint4 * __restrict__ x4,
                                  float * __restrict__ out, const uint32_t * __restrict__ perm,
                                  uint32_t N, uint32_t K, uint32_t M, uint32_t sc_off_w, uint32_t lpr, uint32_t ldy) {
    uint32_t lane = threadIdx.x & 31u;
    uint32_t cbreg = cb[lane & 15u];
    uint32_t row = blockIdx.x * 8u + (threadIdx.x >> 5u);
    uint32_t m0 = blockIdx.y * BM;
    if (m0 >= M) return;
    bool ok_row = row < N;
    uint32_t r_safe = ok_row ? row : 0u;
    uint32_t nl = K >> 5u, ng = K >> 7u, k8 = K >> 3u;

    float acc[BM];
    #pragma unroll
    for (uint32_t t = 0u; t < BM; t++) acc[t] = 0.0f;

    for (uint32_t li = lane; li < nl; li += 32u) {
        uint32_t tblk = li / lpr, j = li % lpr;
        uint4 w = __ldg(w4 + (uint64_t)r_safe * nl + li);
        float sc = read_scale_f16_cu(w1, sc_off_w, r_safe, li >> 2u, ng);
        uint32_t wa[4] = { w.x, w.y, w.z, w.w };
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; q++) {
            uint32_t wq = wa[q];
            auto shf = [&](uint32_t sh) -> half {
                return __ushort_as_half((uint16_t)(__shfl_sync(0xffffffffu, cbreg, (wq >> sh) & 15u) & 0xffffu));
            };
            half2 p0 = __halves2half2(shf(0u), shf(16u));
            half2 p1 = __halves2half2(shf(4u), shf(20u));
            half2 p2 = __halves2half2(shf(8u), shf(24u));
            half2 p3 = __halves2half2(shf(12u), shf(28u));
            uint32_t xidx = (tblk * 4u + q) * lpr + j;
            #pragma unroll
            for (uint32_t t = 0u; t < BM; t++) {
                uint32_t m = min(m0 + t, M - 1u);
                uint4 xv = x4[(uint64_t)m * k8 + xidx];
                half2 a0 = __hmul2(p0, unpack_h2(xv.x));
                half2 a1 = __hmul2(p1, unpack_h2(xv.y));
                half2 a2 = __hmul2(p2, unpack_h2(xv.z));
                half2 a3 = __hmul2(p3, unpack_h2(xv.w));
                a0 = __hadd2(a0, a1); a2 = __hadd2(a2, a3); a0 = __hadd2(a0, a2);
                acc[t] = fmaf(sc, __half2float(a0.x) + __half2float(a0.y), acc[t]);
            }
        }
    }
    uint32_t dst_col = (ok_row && perm) ? perm[row] : row;
    #pragma unroll
    for (uint32_t t = 0u; t < BM; t++) {
        float s = warp_sum_f(acc[t]);
        if (lane == 0u && ok_row && m0 + t < M) out[(uint64_t)(m0 + t) * ldy + dst_col] = s;
    }
}

/* Prefill dense dequant kernels (fed into cuBLAS Tensor Core GEMM). */
__global__ void k_dequant_nf4b_to_f16(const uint4 * __restrict__ w4, const uint32_t * __restrict__ w1,
                                      const uint32_t * __restrict__ cb, uint4 * __restrict__ out4,
                                      uint32_t row0, uint32_t strip_N, uint32_t K, uint32_t sc_off_w, uint32_t lpr) {
    const uint32_t cbreg = cb[threadIdx.x & 15u];
    const uint32_t nl = K >> 5u, ng = K >> 7u, k8 = K >> 3u;
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r_loc = tid / nl, li = tid % nl;
    if (r_loc >= strip_N) return;
    const uint32_t row = row0 + r_loc, t = li / lpr, j = li % lpr;
    const uint4 w = __ldg(w4 + (uint64_t)row * nl + li);
    const half2 sc2 = __float2half2_rn(read_scale_f16_cu(w1, sc_off_w, row, li >> 2u, ng));
    const uint32_t warr[4] = { w.x, w.y, w.z, w.w };
    #pragma unroll
    for (uint32_t q = 0u; q < 4u; q++) {
        const uint32_t wq = warr[q];
        auto shf = [&](uint32_t sh) -> half {
            return __ushort_as_half((uint16_t)(__shfl_sync(0xffffffffu, cbreg, (wq >> sh) & 15u) & 0xffffu));
        };
        half2 p0 = __hmul2(__halves2half2(shf(0u),  shf(16u)), sc2);
        half2 p1 = __hmul2(__halves2half2(shf(4u),  shf(20u)), sc2);
        half2 p2 = __hmul2(__halves2half2(shf(8u),  shf(24u)), sc2);
        half2 p3 = __hmul2(__halves2half2(shf(12u), shf(28u)), sc2);
        out4[(uint64_t)r_loc * k8 + (t * 4u + q) * lpr + j] = make_uint4(
            *reinterpret_cast<uint32_t *>(&p0), *reinterpret_cast<uint32_t *>(&p1),
            *reinterpret_cast<uint32_t *>(&p2), *reinterpret_cast<uint32_t *>(&p3));
    }
}

__global__ void k_dequant_q6r_to_f16(const uint4 * __restrict__ w4, const uint2 * __restrict__ w2,
                                     const uint32_t * __restrict__ w1, uint4 * __restrict__ out4,
                                     uint32_t row0, uint32_t strip_N, uint32_t K,
                                     uint32_t hi_off_w, uint32_t sc_off_w, uint32_t lpr) {
    const uint32_t nl = K >> 5u, ng = K >> 7u, k8 = K >> 3u;
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r_loc = tid / nl, li = tid % nl;
    if (r_loc >= strip_N) return;
    const uint32_t row = row0 + r_loc, t = li / lpr, j = li % lpr;
    const uint4 w = __ldg(w4 + (uint64_t)row * nl + li);
    const uint2 hv = __ldg(w2 + (hi_off_w >> 1u) + (uint64_t)row * nl + li);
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
        out4[(uint64_t)r_loc * k8 + (t * 4u + q) * lpr + j] = make_uint4(
            *reinterpret_cast<uint32_t *>(&p0), *reinterpret_cast<uint32_t *>(&p1),
            *reinterpret_cast<uint32_t *>(&p2), *reinterpret_cast<uint32_t *>(&p3));
    }
}

__global__ void k_dequant_q8r_to_f16(const uint4 * __restrict__ w4, const uint32_t * __restrict__ w1,
                                     uint4 * __restrict__ out4, uint32_t row0, uint32_t strip_N,
                                     uint32_t K, uint32_t sc_off_w) {
    const uint32_t nl = K >> 4u, ng = K >> 7u, k8 = K >> 3u;
    const uint32_t tid = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r_loc = tid / nl, li = tid % nl;
    if (r_loc >= strip_N) return;
    const uint32_t row = row0 + r_loc;
    const uint4 w = __ldg(w4 + (uint64_t)row * nl + li);
    const float sc = read_scale_f16_cu(w1, sc_off_w, row, li >> 3u, ng);
    const uint32_t warr[4] = { w.x, w.y, w.z, w.w };
    #pragma unroll
    for (uint32_t p = 0u; p < 2u; p++) {
        int32_t a = (int32_t)warr[p * 2u + 0u], b = (int32_t)warr[p * 2u + 1u];
        half2 h0 = __floats2half2_rn((float)(int8_t)(a & 0xff) * sc, (float)(int8_t)((a >> 8) & 0xff) * sc);
        half2 h1 = __floats2half2_rn((float)(int8_t)((a >> 16) & 0xff) * sc, (float)(int8_t)((a >> 24) & 0xff) * sc);
        half2 h2 = __floats2half2_rn((float)(int8_t)(b & 0xff) * sc, (float)(int8_t)((b >> 8) & 0xff) * sc);
        half2 h3 = __floats2half2_rn((float)(int8_t)((b >> 16) & 0xff) * sc, (float)(int8_t)((b >> 24) & 0xff) * sc);
        out4[(uint64_t)r_loc * k8 + li * 2u + p] = make_uint4(
            *reinterpret_cast<uint32_t *>(&h0), *reinterpret_cast<uint32_t *>(&h1),
            *reinterpret_cast<uint32_t *>(&h2), *reinterpret_cast<uint32_t *>(&h3));
    }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ void ldmatrix_x4(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *smem_ptr) {
    const uint32_t addr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *smem_ptr) {
    const uint32_t addr = (uint32_t)__cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_f32(float &d0, float &d1, float &d2, float &d3,
                                                 uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                 uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

/* Portable dense prefill: dequantize strip to FP16 + cuBLAS Tensor Cores (fast across Turing/Ampere/Ada/Hopper/Blackwell). */

/* =========================================================================
 * 6. BCQ MoE Kernels (Decode GEMV + Ampere+ Tensor Core Prefill)
 * ========================================================================= */
__device__ __forceinline__ float moe_scale_val(const uint32_t * __restrict__ w1, uint32_t base_sc,
                                               uint32_t row, uint32_t g_, uint32_t ng, uint32_t rows, bool u8) {
    if (!u8) return read_scale_f16_cu(w1, base_sc, row, g_, ng);
    const uint32_t qb = (base_sc << 2u) + row * ng + g_;
    const uint32_t sb = (base_sc << 2u) + rows * ng + row * 2u;
    const uint32_t q = (__ldg(w1 + (qb >> 2u)) >> ((qb & 3u) << 3u)) & 0xffu;
    const uint32_t h = __ldg(w1 + (sb >> 2u));
    return (float)q * __half2float(__ushort_as_half((uint16_t)((row & 1u) ? (h >> 16u) : h)));
}

__device__ __forceinline__ float moe_dot_pv_smem(uint4 w, const uint4 xv[8], uint32_t hv, uint32_t hv2,
                                                 const uint32_t *sh_pv3) {
    half2 a0 = unpack_h2(0u), a1 = unpack_h2(0u), a2 = unpack_h2(0u), a3 = unpack_h2(0u);
    uint32_t wa[4] = { w.x, w.y, w.z, w.w };
    #pragma unroll
    for (uint32_t q = 0u; q < 4u; q++) {
        uint32_t wq = wa[q];
        #pragma unroll
        for (uint32_t h = 0u; h < 2u; h++) {
            uint4 x = xv[(q << 1u) + h];
            uint32_t p0 = (h << 2u), b0 = (q << 3u) + p0;
            uint32_t i0 = ((wq >> (4u*(p0+0u))) & 15u) | (((hv >> (b0+0u)) & 1u) << 4u) | (((hv2 >> (b0+0u)) & 1u) << 5u);
            uint32_t i1 = ((wq >> (4u*(p0+1u))) & 15u) | (((hv >> (b0+1u)) & 1u) << 4u) | (((hv2 >> (b0+1u)) & 1u) << 5u);
            uint32_t i2 = ((wq >> (4u*(p0+2u))) & 15u) | (((hv >> (b0+2u)) & 1u) << 4u) | (((hv2 >> (b0+2u)) & 1u) << 5u);
            uint32_t i3 = ((wq >> (4u*(p0+3u))) & 15u) | (((hv >> (b0+3u)) & 1u) << 4u) | (((hv2 >> (b0+3u)) & 1u) << 5u);
            a0 = __hfma2(unpack_h2(sh_pv3[i0]), unpack_h2(x.x), a0);
            a1 = __hfma2(unpack_h2(sh_pv3[i1]), unpack_h2(x.y), a1);
            a2 = __hfma2(unpack_h2(sh_pv3[i2]), unpack_h2(x.z), a2);
            a3 = __hfma2(unpack_h2(sh_pv3[i3]), unpack_h2(x.w), a3);
        }
    }
    return (__half2float(a0.x) + __half2float(a0.y)) + (__half2float(a1.x) + __half2float(a1.y))
         + (__half2float(a2.x) + __half2float(a2.y)) + (__half2float(a3.x) + __half2float(a3.y));
}

__device__ __forceinline__ float moe_dot_pv_reg(uint4 w, const uint4 xv[8], uint32_t hv, uint32_t cbreg, bool has_hi) {
    half2 a0 = unpack_h2(0u), a1 = unpack_h2(0u), a2 = unpack_h2(0u), a3 = unpack_h2(0u);
    uint32_t wa[4] = { w.x, w.y, w.z, w.w };
    #pragma unroll
    for (uint32_t q = 0u; q < 4u; q++) {
        uint32_t wq = wa[q];
        #pragma unroll
        for (uint32_t h = 0u; h < 2u; h++) {
            uint4 x = xv[(q << 1u) + h];
            uint32_t p0 = (h << 2u), b0 = (q << 3u) + p0;
            uint32_t i0 = ((wq >> (4u*(p0+0u))) & 15u) | (has_hi ? (((hv >> (b0+0u)) & 1u) << 4u) : 0u);
            uint32_t i1 = ((wq >> (4u*(p0+1u))) & 15u) | (has_hi ? (((hv >> (b0+1u)) & 1u) << 4u) : 0u);
            uint32_t i2 = ((wq >> (4u*(p0+2u))) & 15u) | (has_hi ? (((hv >> (b0+2u)) & 1u) << 4u) : 0u);
            uint32_t i3 = ((wq >> (4u*(p0+3u))) & 15u) | (has_hi ? (((hv >> (b0+3u)) & 1u) << 4u) : 0u);
            a0 = __hfma2(unpack_h2(__shfl_sync(0xffffffffu, cbreg, i0)), unpack_h2(x.x), a0);
            a1 = __hfma2(unpack_h2(__shfl_sync(0xffffffffu, cbreg, i1)), unpack_h2(x.y), a1);
            a2 = __hfma2(unpack_h2(__shfl_sync(0xffffffffu, cbreg, i2)), unpack_h2(x.z), a2);
            a3 = __hfma2(unpack_h2(__shfl_sync(0xffffffffu, cbreg, i3)), unpack_h2(x.w), a3);
        }
    }
    return (__half2float(a0.x) + __half2float(a0.y)) + (__half2float(a1.x) + __half2float(a1.y))
         + (__half2float(a2.x) + __half2float(a2.y)) + (__half2float(a3.x) + __half2float(a3.y));
}

__device__ __forceinline__ float moe_dot_nf4_reg(uint4 w, const uint4 xv[4], uint32_t cbreg) {
    half2 a0 = unpack_h2(0u), a1 = unpack_h2(0u), a2 = unpack_h2(0u), a3 = unpack_h2(0u);
    uint32_t wa[4] = { w.x, w.y, w.z, w.w };
    #pragma unroll
    for (uint32_t q = 0u; q < 4u; q++) {
        uint32_t wq = wa[q];
        auto hpair = [&](uint32_t s) -> half2 {
            uint32_t lo = __shfl_sync(0xffffffffu, cbreg, (wq >> (4u * s)) & 15u);
            uint32_t hi = __shfl_sync(0xffffffffu, cbreg, (wq >> (16u + 4u * s)) & 15u);
            return unpack_h2((lo & 0xffffu) | (hi << 16u));
        };
        a0 = __hfma2(hpair(0u), unpack_h2(xv[q].x), a0);
        a1 = __hfma2(hpair(1u), unpack_h2(xv[q].y), a1);
        a2 = __hfma2(hpair(2u), unpack_h2(xv[q].z), a2);
        a3 = __hfma2(hpair(3u), unpack_h2(xv[q].w), a3);
    }
    return (__half2float(a0.x) + __half2float(a0.y)) + (__half2float(a1.x) + __half2float(a1.y))
         + (__half2float(a2.x) + __half2float(a2.y)) + (__half2float(a3.x) + __half2float(a3.y));
}

/* Native CUDA MoE gate_up decode kernel (also portable fallback on SM < 8.0). */
__global__ void k_moe_gu_dec(const uint4 * __restrict__ w4, const uint32_t * __restrict__ et,
                             const uint32_t * __restrict__ topk_ids, const uint4 * __restrict__ x4,
                             float * __restrict__ act, const uint32_t * __restrict__ cb,
                             uint32_t M, uint32_t K, uint32_t I, uint32_t top_k) {
    uint32_t m = blockIdx.z, slot = blockIdx.y, lid = threadIdx.x;
    uint32_t r = blockIdx.x * 8u + (lid >> 5u), j = lid & 31u;
    if (m >= M || slot >= top_k) return;

    uint32_t exp_id = topk_ids[m * top_k + slot];
    const uint32_t *e = et + exp_id * 8u;
    uint32_t cid_raw = e[0];
    bool u8sc = (cid_raw & 0x100u) != 0u;
    uint32_t cid = cid_raw & 0xffu;
    bool is_pv3 = (cid == 4u);
    __shared__ uint32_t sh_pv3[64];
    if (is_pv3) {
        if (lid < 64u) sh_pv3[lid] = cb[128u + lid];
        __syncthreads();
    }
    if (r >= I) return;

    const uint32_t *w1 = reinterpret_cast<const uint32_t *>(w4);
    uint32_t srows = 2u * I, base_w = e[1], hi_w = e[2], sc_w = e[3], base_sc = base_w + sc_w;
    uint32_t ng = K >> 7u;
    uint64_t xb8 = (uint64_t)m * (K >> 3u);
    uint32_t r_up = r + I;
    float ag = 0.0f, au = 0.0f;

    if (cid >= 2u && cid <= 4u) {
        bool has_hi = (cid >= 3u);
        uint32_t cbreg = has_hi ? cb[64u + j] : cb[32u + (j & 15u)];
        uint32_t nl = K >> 6u, hi2 = 2u * I * nl, T = nl >> 5u, bw4 = base_w >> 2u;
        for (uint32_t t = 0u; t < T; t++) {
            uint32_t li = (t << 5u) + j;
            uint4 xv[8];
            #pragma unroll
            for (uint32_t ii = 0u; ii < 8u; ii++) xv[ii] = x4[xb8 + ((t << 3u) + ii) * 32u + j];
            uint4 wg = __ldg(w4 + bw4 + r * nl + li);
            uint4 wu = __ldg(w4 + bw4 + r_up * nl + li);
            uint32_t hvg = has_hi ? __ldg(w1 + base_w + hi_w + r * nl + li) : 0u;
            uint32_t hvu = has_hi ? __ldg(w1 + base_w + hi_w + r_up * nl + li) : 0u;
            float sg = moe_scale_val(w1, base_sc, r, li >> 1u, ng, srows, u8sc);
            float su = moe_scale_val(w1, base_sc, r_up, li >> 1u, ng, srows, u8sc);
            if (is_pv3) {
                uint32_t hvg2 = __ldg(w1 + base_w + hi_w + hi2 + r * nl + li);
                uint32_t hvu2 = __ldg(w1 + base_w + hi_w + hi2 + r_up * nl + li);
                ag += sg * moe_dot_pv_smem(wg, xv, hvg, hvg2, sh_pv3);
                au += su * moe_dot_pv_smem(wu, xv, hvu, hvu2, sh_pv3);
            } else {
                ag += sg * moe_dot_pv_reg(wg, xv, hvg, cbreg, has_hi);
                au += su * moe_dot_pv_reg(wu, xv, hvu, cbreg, has_hi);
            }
        }
    } else {
        uint32_t cbreg = cb[j & 15u];
        uint32_t nl = K >> 5u, T = nl >> 5u, bw4 = base_w >> 2u;
        for (uint32_t t = 0u; t < T; t++) {
            uint32_t li = (t << 5u) + j;
            uint4 xv[4];
            #pragma unroll
            for (uint32_t ii = 0u; ii < 4u; ii++) xv[ii] = x4[xb8 + ((t << 2u) + ii) * 32u + j];
            uint4 wg = __ldg(w4 + bw4 + r * nl + li);
            uint4 wu = __ldg(w4 + bw4 + r_up * nl + li);
            float sg = moe_scale_val(w1, base_sc, r, li >> 2u, ng, srows, u8sc);
            float su = moe_scale_val(w1, base_sc, r_up, li >> 2u, ng, srows, u8sc);
            ag += sg * moe_dot_nf4_reg(wg, xv, cbreg);
            au += su * moe_dot_nf4_reg(wu, xv, cbreg);
        }
    }
    ag = warp_sum_f(ag);
    au = warp_sum_f(au);
    if (j == 0u) act[((uint64_t)m * top_k + slot) * I + r] = (ag * sigmoid_f(ag)) * au;
}

/* Native CUDA MoE down_proj slot-split decode kernel (32 rows/CTA, 8 lanes/row). */
__global__ void k_moe_dn_slot_dec(const uint4 * __restrict__ w4, const uint32_t * __restrict__ et,
                                  const uint32_t * __restrict__ topk_ids, const float * __restrict__ topk_wts,
                                  const uint4 * __restrict__ a4, float * __restrict__ dtmp,
                                  const uint32_t * __restrict__ cb, uint32_t M, uint32_t N, uint32_t K, uint32_t top_k) {
    uint32_t m = blockIdx.y, slot = blockIdx.z, lid = threadIdx.x;
    uint32_t row = blockIdx.x * 32u + (lid >> 3u);
    uint32_t j = lid & 7u, lane = lid & 31u;
    if (m >= M || slot >= top_k) return;

    uint32_t exp_id = topk_ids[m * top_k + slot];
    float wt = topk_wts[m * top_k + slot];
    const uint32_t *e = et + exp_id * 8u + 4u;
    uint32_t cid_raw = e[0];
    bool u8sc = (cid_raw & 0x100u) != 0u;
    uint32_t cid = cid_raw & 0xffu;
    bool is_pv3 = (cid == 4u);
    __shared__ uint32_t sh_pv3[64];
    if (is_pv3) {
        if (lid < 64u) sh_pv3[lid] = cb[128u + lid];
        __syncthreads();
    }

    const uint32_t *w1 = reinterpret_cast<const uint32_t *>(w4);
    bool row_ok = row < N;
    uint32_t r_safe = row_ok ? row : 0u;
    uint32_t ng = K >> 7u, k8 = K >> 3u;
    uint32_t base_w = e[1], hi_w = e[2], sc_w = e[3], base_sc = base_w + sc_w, bw4 = base_w >> 2u;
    uint64_t ab8 = ((uint64_t)m * top_k + slot) * k8;

    float acc = 0.0f;
    if (cid >= 2u && cid <= 4u) {
        bool has_hi = (cid >= 3u);
        uint32_t nl = K >> 6u; /* 8 for K=512 */
        uint4 w = __ldg(w4 + bw4 + r_safe * nl + j);
        uint32_t hv = has_hi ? __ldg(w1 + base_w + hi_w + r_safe * nl + j) : 0u;
        float sc = moe_scale_val(w1, base_sc, r_safe, j >> 1u, ng, N, u8sc);
        uint4 xv[8];
        #pragma unroll
        for (uint32_t ii = 0u; ii < 8u; ii++) xv[ii] = a4[ab8 + ii * 8u + j];
        if (is_pv3) {
            uint32_t hv2 = __ldg(w1 + base_w + hi_w + N * nl + r_safe * nl + j);
            acc = sc * moe_dot_pv_smem(w, xv, hv, hv2, sh_pv3);
        } else {
            uint32_t cbreg = has_hi ? cb[64u + lane] : cb[32u + (lane & 15u)];
            acc = sc * moe_dot_pv_reg(w, xv, hv, cbreg, has_hi);
        }
    } else {
        uint32_t cb_nf4 = cb[lane & 15u];
        uint32_t nl = K >> 5u; /* 16 for K=512 */
        #pragma unroll
        for (uint32_t h = 0u; h < 2u; h++) {
            uint32_t li = j + (h << 3u);
            uint4 w = __ldg(w4 + bw4 + r_safe * nl + li);
            float sc = moe_scale_val(w1, base_sc, r_safe, li >> 2u, ng, N, u8sc);
            uint4 xv[4];
            #pragma unroll
            for (uint32_t ii = 0u; ii < 4u; ii++) xv[ii] = a4[ab8 + ii * 16u + li];
            acc += sc * moe_dot_nf4_reg(w, xv, cb_nf4);
        }
    }
    acc *= wt;
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (j == 0u && row_ok) dtmp[((uint64_t)m * top_k + slot) * N + row] = acc;
}

__global__ void k_moe_tiles(const uint32_t * __restrict__ ids, uint32_t * __restrict__ pairs,
                            uint4 * __restrict__ tiles, uint32_t * __restrict__ n_tiles, uint32_t M, uint32_t top_k) {
    __shared__ uint32_t cnt[256], off[256], toff[256];
    const uint32_t e = threadIdx.x, n = M * top_k;
    cnt[e] = 0u;
    __syncthreads();
    for (uint32_t i = e; i < n; i += 256u) atomicAdd(&cnt[ids[i]], 1u);
    __syncthreads();
    const uint32_t mine = cnt[e], nt = (mine + MOE_TILE - 1u) / MOE_TILE;
    off[e] = mine; toff[e] = nt;
    __syncthreads();
    for (uint32_t d = 1u; d < 256u; d <<= 1u) {
        const uint32_t a = e >= d ? off[e - d] : 0u, b = e >= d ? toff[e - d] : 0u;
        __syncthreads();
        off[e] += a; toff[e] += b;
        __syncthreads();
    }
    const uint32_t p0 = off[e] - mine, t0 = toff[e] - nt;
    if (e == 255u) *n_tiles = toff[255];
    __syncthreads();
    off[e] = p0;
    __syncthreads();
    for (uint32_t i = e; i < n; i += 256u) pairs[atomicAdd(&off[ids[i]], 1u)] = i;
    for (uint32_t t = 0u; t < nt; t++) {
        const uint32_t rem = mine - t * MOE_TILE;
        tiles[t0 + t] = make_uint4(e, p0 + t * MOE_TILE, rem < MOE_TILE ? rem : MOE_TILE, 0u);
    }
}

__device__ __forceinline__ uint4 dequant8_pv(uint32_t w16, uint32_t h1, uint32_t h2, uint32_t hb,
                                             uint32_t cb0, uint32_t cb1, half2 sc, bool has_hi, bool is_pv3) {
    auto dec = [&](uint32_t s) -> uint32_t {
        uint32_t c = (w16 >> (4u * s)) & 15u;
        if (has_hi) c |= ((h1 >> (hb + s)) & 1u) << 4u;
        uint32_t e = __shfl_sync(0xffffffffu, cb0, c);
        if (is_pv3) {
            const uint32_t e2 = __shfl_sync(0xffffffffu, cb1, c);
            if ((h2 >> (hb + s)) & 1u) e = e2;
        }
        half2 v = __hmul2(unpack_h2(e), sc);
        return *reinterpret_cast<uint32_t *>(&v);
    };
    return make_uint4(dec(0u), dec(1u), dec(2u), dec(3u));
}

__device__ __forceinline__ uint4 dequant8_nf4(uint32_t wq, uint32_t cb0, half2 sc) {
    auto dec = [&](uint32_t s) -> uint32_t {
        const uint32_t lo = __shfl_sync(0xffffffffu, cb0, (wq >> (4u * s)) & 15u);
        const uint32_t up = __shfl_sync(0xffffffffu, cb0, (wq >> (16u + 4u * s)) & 15u);
        half2 v = __hmul2(unpack_h2((lo & 0xffffu) | (up << 16u)), sc);
        return *reinterpret_cast<uint32_t *>(&v);
    };
    return make_uint4(dec(0u), dec(1u), dec(2u), dec(3u));
}

template <bool DOWN>
__global__ void __launch_bounds__(256, 3)
k_moe_tc(const uint4 * __restrict__ blob, const uint32_t * __restrict__ et, const uint32_t * __restrict__ cbw,
         const uint32_t * __restrict__ pairs, const uint4 * __restrict__ tiles, const uint32_t * __restrict__ n_tiles,
         const half * __restrict__ x16, const float * __restrict__ wts, float * __restrict__ act,
         uint32_t rows, uint32_t K, uint32_t top_k) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    const uint32_t t = blockIdx.y;
    if (t >= *n_tiles) return;

    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;
    const uint4 tm = tiles[t];
    const uint32_t exp_id = tm.x, p0 = tm.y, cnt = tm.z;
    const bool hi16 = cnt > 16u;
    const uint32_t half_rows = rows >> 1u;
    const uint32_t row0 = blockIdx.x * (DOWN ? 128u : 64u);
    if (row0 >= (DOWN ? rows : half_rows)) return;

    union {
        struct { half A[128u * MOE_STR]; half B[MOE_TILE * MOE_STR]; } mm;
        float ep[64u * MOE_TILE];
    } __shared__ sm;
    __shared__ uint32_t sh_pair[MOE_TILE], sh_xrow[MOE_TILE];

    if (tid < MOE_TILE) {
        const uint32_t p = tid < cnt ? pairs[p0 + tid] : 0u;
        sh_pair[tid] = p;
        sh_xrow[tid] = DOWN ? p : (p / top_k);
    }
    __syncthreads();

    const uint32_t *e = et + exp_id * 8u + (DOWN ? 4u : 0u);
    const uint32_t cid = e[0] & 0xffu;
    const bool u8 = (e[0] & 0x100u) != 0u;
    const uint32_t base_w = e[1], hi_w = e[2], sc_w = e[3], base_sc = base_w + sc_w;
    const uint32_t *w1 = (const uint32_t *)blob;
    const bool nf4 = (cid == 6u), has_hi = (cid == 3u || cid == 4u), is_pv3 = (cid == 4u);
    const uint32_t ng = K >> 7u;

    const uint32_t cb0 = cbw[is_pv3 ? (128u + lane) : (cid == 3u ? (64u + lane) : (cid == 2u ? (32u + (lane & 15u)) : (lane & 15u)))];
    const uint32_t cb1 = is_pv3 ? cbw[160u + lane] : 0u;

    const uint32_t r_lo = tid >> 2u, lane_li = tid & 3u;
    const uint32_t row_a = row0 + r_lo;
    const uint32_t row_b = DOWN ? (row0 + 64u + r_lo) : (row_a + half_rows);
    const bool ok_a = row_a < (DOWN ? rows : half_rows), ok_b = row_b < rows;
    const uint32_t ra_s = ok_a ? row_a : 0u, rb_s = ok_b ? row_b : 0u;

    const uint32_t b_tok = tid >> 2u, b_vec = tid & 3u;
    const bool b_valid = (b_tok < cnt) && (tid < 128u);
    const uint32_t b_xrow = b_valid ? sh_xrow[b_tok] : 0u;

    float acc[4][4] = {};
    const uint32_t wa_row = warp * 16u + (lane & 15u), wa_col = (lane >> 4u) * 8u;
    const uint32_t wb_n0  = ((lane >> 4u) * 8u) + (lane & 7u), wb_col = ((lane >> 3u) & 1u) * 8u;

    auto step_mma = [&]() {
        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ks++) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            ldmatrix_x4(a0, a1, a2, a3, &sm.mm.A[wa_row * MOE_STR + ks * 16u + wa_col]);
            ldmatrix_x4(b0, b1, b2, b3, &sm.mm.B[wb_n0 * MOE_STR + ks * 16u + wb_col]);
            mma_m16n8k16_f32(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_f32(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b2, b3);
            if (hi16) {
                ldmatrix_x4(b0, b1, b2, b3, &sm.mm.B[(wb_n0 + 16u) * MOE_STR + ks * 16u + wb_col]);
                mma_m16n8k16_f32(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_f32(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b2, b3);
            }
        }
    };

    if (!nf4) {
        const uint32_t nl = K >> 6u, lpr = nl < 32u ? nl : 32u, n_tg = nl >> 2u, hi2 = rows * nl;
        const uint32_t *hi_base = w1 + base_w + hi_w;
        for (uint32_t tg = 0u; tg < n_tg; tg++) {
            const uint32_t li = (tg << 2u) + lane_li;
            const uint32_t at_a = ra_s * nl + li, at_b = rb_s * nl + li;
            const uint4 wa = __ldg(blob + (base_w >> 2u) + at_a), wb = __ldg(blob + (base_w >> 2u) + at_b);
            const uint32_t h1a = has_hi ? __ldg(hi_base + at_a) : 0u, h1b = has_hi ? __ldg(hi_base + at_b) : 0u;
            const uint32_t h2a = is_pv3 ? __ldg(hi_base + hi2 + at_a) : 0u, h2b = is_pv3 ? __ldg(hi_base + hi2 + at_b) : 0u;
            const half2 sca = ok_a ? __float2half2_rn(moe_scale_val(w1, base_sc, ra_s, li >> 1u, ng, rows, u8)) : unpack_h2(0u);
            const half2 scb = ok_b ? __float2half2_rn(moe_scale_val(w1, base_sc, rb_s, li >> 1u, ng, rows, u8)) : unpack_h2(0u);
            for (uint32_t q = 0u; q < 8u; q++) {
                const uint32_t qw = q >> 1u;
                const uint32_t w0a = (qw < 2u) ? ((qw == 0u) ? wa.x : wa.y) : ((qw == 2u) ? wa.z : wa.w);
                const uint32_t w0b = (qw < 2u) ? ((qw == 0u) ? wb.x : wb.y) : ((qw == 2u) ? wb.z : wb.w);
                const uint32_t wsa = (q & 1u) ? (w0a >> 16u) : w0a, wsb = (q & 1u) ? (w0b >> 16u) : w0b;
                const uint32_t hb = q << 2u;
                *reinterpret_cast<uint4 *>(&sm.mm.A[r_lo * MOE_STR + lane_li * 8u]) = dequant8_pv(wsa, h1a, h2a, hb, cb0, cb1, sca, has_hi, is_pv3);
                *reinterpret_cast<uint4 *>(&sm.mm.A[(r_lo + 64u) * MOE_STR + lane_li * 8u]) = dequant8_pv(wsb, h1b, h2b, hb, cb0, cb1, scb, has_hi, is_pv3);
                if (tid < (hi16 ? 128u : 64u)) {
                    const uint32_t k_base = q * lpr * 8u + tg * 32u;
                    *reinterpret_cast<uint4 *>(&sm.mm.B[b_tok * MOE_STR + b_vec * 8u]) = b_valid
                        ? __ldg(reinterpret_cast<const uint4 *>(&x16[(uint64_t)b_xrow * K + k_base + b_vec * 8u]))
                        : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads(); step_mma(); __syncthreads();
            }
        }
    } else {
        const uint32_t nl = K >> 5u, lpr = nl < 32u ? nl : 32u, n_tg = nl >> 2u;
        for (uint32_t tg = 0u; tg < n_tg; tg++) {
            const uint32_t li = (tg << 2u) + lane_li;
            const uint32_t at_a = ra_s * nl + li, at_b = rb_s * nl + li;
            const uint4 wa = __ldg(blob + (base_w >> 2u) + at_a), wb = __ldg(blob + (base_w >> 2u) + at_b);
            const half2 sca = ok_a ? __float2half2_rn(moe_scale_val(w1, base_sc, ra_s, li >> 2u, ng, rows, u8)) : unpack_h2(0u);
            const half2 scb = ok_b ? __float2half2_rn(moe_scale_val(w1, base_sc, rb_s, li >> 2u, ng, rows, u8)) : unpack_h2(0u);
            const uint32_t t_blk = (tg << 2u) / lpr, j_base = (tg << 2u) % lpr;
            for (uint32_t q = 0u; q < 4u; q++) {
                const uint32_t wqa = (q < 2u) ? ((q == 0u) ? wa.x : wa.y) : ((q == 2u) ? wa.z : wa.w);
                const uint32_t wqb = (q < 2u) ? ((q == 0u) ? wb.x : wb.y) : ((q == 2u) ? wb.z : wb.w);
                *reinterpret_cast<uint4 *>(&sm.mm.A[r_lo * MOE_STR + lane_li * 8u]) = dequant8_nf4(wqa, cb0, sca);
                *reinterpret_cast<uint4 *>(&sm.mm.A[(r_lo + 64u) * MOE_STR + lane_li * 8u]) = dequant8_nf4(wqb, cb0, scb);
                if (tid < (hi16 ? 128u : 64u)) {
                    const uint32_t k_base = (t_blk * 4u + q) * lpr * 8u + j_base * 8u;
                    *reinterpret_cast<uint4 *>(&sm.mm.B[b_tok * MOE_STR + b_vec * 8u]) = b_valid
                        ? __ldg(reinterpret_cast<const uint4 *>(&x16[(uint64_t)b_xrow * K + k_base + b_vec * 8u]))
                        : make_uint4(0u, 0u, 0u, 0u);
                }
                __syncthreads(); step_mma(); __syncthreads();
            }
        }
    }

    const uint32_t grp = lane >> 2u, c_in = (lane & 3u) * 2u, n_tiles_col = hi16 ? 4u : 2u;
    if (!DOWN) {
        if (warp >= 4u) {
            const uint32_t rbase = (warp - 4u) * 16u + grp;
            for (uint32_t nt = 0u; nt < n_tiles_col; nt++) {
                const uint32_t c0 = nt * 8u + c_in;
                sm.ep[rbase * MOE_TILE + c0] = acc[nt][0]; sm.ep[rbase * MOE_TILE + c0 + 1u] = acc[nt][1];
                sm.ep[(rbase + 8u) * MOE_TILE + c0] = acc[nt][2]; sm.ep[(rbase + 8u) * MOE_TILE + c0 + 1u] = acc[nt][3];
            }
        }
        __syncthreads();
        if (warp < 4u) {
            const uint32_t rloc = warp * 16u + grp, r0 = row0 + rloc, r1 = r0 + 8u;
            for (uint32_t nt = 0u; nt < n_tiles_col; nt++) {
                const uint32_t c0 = nt * 8u + c_in, c1 = c0 + 1u;
                if (c0 < cnt) {
                    const uint32_t p = sh_pair[c0];
                    if (r0 < half_rows) { float ga = acc[nt][0]; act[(uint64_t)p * half_rows + r0] = ga * sigmoid_f(ga) * sm.ep[rloc * MOE_TILE + c0]; }
                    if (r1 < half_rows) { float ga = acc[nt][2]; act[(uint64_t)p * half_rows + r1] = ga * sigmoid_f(ga) * sm.ep[(rloc + 8u) * MOE_TILE + c0]; }
                }
                if (c1 < cnt) {
                    const uint32_t p = sh_pair[c1];
                    if (r0 < half_rows) { float ga = acc[nt][1]; act[(uint64_t)p * half_rows + r0] = ga * sigmoid_f(ga) * sm.ep[rloc * MOE_TILE + c1]; }
                    if (r1 < half_rows) { float ga = acc[nt][3]; act[(uint64_t)p * half_rows + r1] = ga * sigmoid_f(ga) * sm.ep[(rloc + 8u) * MOE_TILE + c1]; }
                }
            }
        }
    } else {
        const uint32_t r0 = row0 + warp * 16u + grp, r1 = r0 + 8u;
        for (uint32_t nt = 0u; nt < n_tiles_col; nt++) {
            const uint32_t c0 = nt * 8u + c_in, c1 = c0 + 1u;
            if (c0 < cnt) {
                const uint32_t p = sh_pair[c0]; const float w = wts[p];
                if (r0 < rows) act[(uint64_t)p * rows + r0] = acc[nt][0] * w;
                if (r1 < rows) act[(uint64_t)p * rows + r1] = acc[nt][2] * w;
            }
            if (c1 < cnt) {
                const uint32_t p = sh_pair[c1]; const float w = wts[p];
                if (r0 < rows) act[(uint64_t)p * rows + r0] = acc[nt][1] * w;
                if (r1 < rows) act[(uint64_t)p * rows + r1] = acc[nt][3] * w;
            }
        }
    }
#endif
}

__global__ void k_moe_reduce(const float * __restrict__ d, const float * __restrict__ sh, const float * __restrict__ sc,
                             float * __restrict__ out, uint32_t N, uint32_t top_k) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x, m = blockIdx.y;
    if (c >= N) return;
    float s = 0.0f;
    for (uint32_t k = 0u; k < top_k; k++) s += d[((uint64_t)m * top_k + k) * N + c];
    if (sh) s += sh[(uint64_t)m * N + c] * sigmoid_f(sc[m]);
    out[(uint64_t)m * N + c] = s;
}

/* =========================================================================
 * 6b. Vision Tower (Qwen-VL ViT): op numbers and math of vulkan/vision_ops.comp
 * ========================================================================= */
__device__ __forceinline__ float block_reduce_256(float v, float *sh, bool take_max) {
    v = take_max ? warp_max_f(v) : warp_sum_f(v);
    if ((threadIdx.x & 31u) == 0u) sh[threadIdx.x >> 5u] = v;
    __syncthreads();
    float t = sh[0];
    for (uint32_t i = 1u; i < 8u; i++) t = take_max ? fmaxf(t, sh[i]) : t + sh[i];
    __syncthreads();
    return t;
}

__global__ void k_vis_layer_norm(float *out, const float *x, const float *w, const float *b,
                                 uint32_t n, float eps) {
    __shared__ float sh[8];
    const float *xr = x + (uint64_t)blockIdx.x * n;
    float *yr = out + (uint64_t)blockIdx.x * n;
    float acc = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += 256u) acc += xr[i];
    const float mean = block_reduce_256(acc, sh, false) / (float)n;
    acc = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += 256u) acc += (xr[i] - mean) * (xr[i] - mean);
    const float inv = rsqrtf(block_reduce_256(acc, sh, false) / (float)n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += 256u) yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
}

__global__ void k_vis_softmax_rows(float *s, uint32_t n) {
    __shared__ float sh[8];
    float *sr = s + (uint64_t)blockIdx.x * n;
    float acc = -INFINITY;
    for (uint32_t i = threadIdx.x; i < n; i += 256u) acc = fmaxf(acc, sr[i]);
    const float mx = block_reduce_256(acc, sh, true);
    acc = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += 256u) { sr[i] = expf(sr[i] - mx); acc += sr[i]; }
    const float inv = 1.0f / block_reduce_256(acc, sh, false);
    for (uint32_t i = threadIdx.x; i < n; i += 256u) sr[i] *= inv;
}

/* qkv f32 [rows, 3, 16, 72] -> f16 [3, 16, rows, 72], so one head is contiguous. */
__global__ void k_vis_pack_qkv(const float *qkv, half *out, uint32_t rows) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= rows * 3456u) return;
    const uint32_t r = i / 3456u, col = i % 3456u;
    out[((uint64_t)(col / 72u) * rows + r) * 72u + col % 72u] = __float2half_rn(qkv[i]);
}

#define VIS_BQ  128u /* query rows per block: 16 per warp */
#define VIS_BK  64u  /* key rows per step */
#define VIS_STR 80u  /* head_dim 72 + 8 zeros = 5 x k16 */

/* Tensor Core flash attention, head_dim 72: scores and the running softmax stay in registers. */
__global__ void __launch_bounds__(256, 2)
k_vis_attn_tc(const half * __restrict__ qkv, float * __restrict__ out, uint32_t rows, float scale) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u, head = blockIdx.y;
    const uint32_t q0 = blockIdx.x * VIS_BQ;
    /* Q tile first, then K rows [0, 64) and V rows [64, 128) of each step */
    __shared__ __align__(16) half sm[VIS_BQ * VIS_STR];
    uint4 *sm4 = reinterpret_cast<uint4 *>(sm);
    const uint4 *src = reinterpret_cast<const uint4 *>(qkv);
    const uint64_t kb = (uint64_t)(16u + head) * rows, vb = (uint64_t)(32u + head) * rows;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    for (uint32_t i = tid; i < VIS_BQ * 10u; i += 256u) {
        const uint32_t row = q0 + i / 10u, c = i % 10u;
        sm4[i] = (c < 9u && row < rows) ? __ldg(src + ((uint64_t)head * rows + row) * 9u + c) : z4;
    }
    __syncthreads();
    uint32_t qf[5][4];
    #pragma unroll
    for (uint32_t ks = 0u; ks < 5u; ks++)
        ldmatrix_x4(qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3],
                    &sm[(warp * 16u + (lane & 15u)) * VIS_STR + ks * 16u + (lane >> 4u) * 8u]);
    __syncthreads();

    /* Each lane holds columns 2 * (lane & 3) + {0, 1} of rows lane / 4 ([0], [1]) and lane / 4 + 8 ([2], [3]). */
    float o[9][4] = {}, m0 = -1.0e30f, m1 = -1.0e30f, l0 = 0.0f, l1 = 0.0f;
    const uint32_t kn = (lane >> 4u) * 8u + (lane & 7u), kc = ((lane >> 3u) & 1u) * 8u;
    const uint32_t c_in = (lane & 3u) * 2u;

    for (uint32_t k0 = 0u; k0 < rows; k0 += VIS_BK) {
        for (uint32_t i = tid; i < VIS_BK * 10u; i += 256u) {
            const uint32_t row = k0 + i / 10u, c = i % 10u;
            const bool ok = c < 9u && row < rows;
            sm4[i] = ok ? __ldg(src + (kb + row) * 9u + c) : z4;
            sm4[VIS_BK * 10u + i] = ok ? __ldg(src + (vb + row) * 9u + c) : z4;
        }
        __syncthreads();

        float s[8][4] = {};
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; nt++) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 5u; ks++) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &sm[(nt * 16u + kn) * VIS_STR + ks * 16u + kc]);
                mma_m16n8k16_f32(s[2u * nt][0], s[2u * nt][1], s[2u * nt][2], s[2u * nt][3],
                                 qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b0, b1);
                mma_m16n8k16_f32(s[2u * nt + 1u][0], s[2u * nt + 1u][1], s[2u * nt + 1u][2], s[2u * nt + 1u][3],
                                 qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b2, b3);
            }
        }

        float n0 = m0, n1 = m1;
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; t++) {
            const uint32_t key = k0 + t * 8u + c_in;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; j++) s[t][j] = key + (j & 1u) < rows ? s[t][j] * scale : -1.0e30f;
            n0 = fmaxf(n0, fmaxf(s[t][0], s[t][1]));
            n1 = fmaxf(n1, fmaxf(s[t][2], s[t][3]));
        }
        #pragma unroll
        for (uint32_t x = 1u; x < 4u; x <<= 1u) {
            n0 = fmaxf(n0, __shfl_xor_sync(0xffffffffu, n0, x));
            n1 = fmaxf(n1, __shfl_xor_sync(0xffffffffu, n1, x));
        }
        const float f0 = expf(m0 - n0), f1 = expf(m1 - n1);
        m0 = n0; m1 = n1;
        #pragma unroll
        for (uint32_t t = 0u; t < 9u; t++) { o[t][0] *= f0; o[t][1] *= f0; o[t][2] *= f1; o[t][3] *= f1; }

        uint32_t p[8][2];
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; t++) {
            const float e0 = expf(s[t][0] - n0), e1 = expf(s[t][1] - n0);
            const float e2 = expf(s[t][2] - n1), e3 = expf(s[t][3] - n1);
            a0 += e0 + e1; a1 += e2 + e3;
            const half2 h0 = __floats2half2_rn(e0, e1), h1 = __floats2half2_rn(e2, e3);
            p[t][0] = *reinterpret_cast<const uint32_t *>(&h0);
            p[t][1] = *reinterpret_cast<const uint32_t *>(&h1);
        }
        #pragma unroll
        for (uint32_t x = 1u; x < 4u; x <<= 1u) {
            a0 += __shfl_xor_sync(0xffffffffu, a0, x);
            a1 += __shfl_xor_sync(0xffffffffu, a1, x);
        }
        l0 = l0 * f0 + a0; l1 = l1 * f1 + a1;

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ks++) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < 5u; nt++) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4_trans(b0, b1, b2, b3,
                                  &sm[(VIS_BK + ks * 16u + (lane & 15u)) * VIS_STR + nt * 16u + (lane >> 4u) * 8u]);
                mma_m16n8k16_f32(o[2u * nt][0], o[2u * nt][1], o[2u * nt][2], o[2u * nt][3],
                                 p[2u * ks][0], p[2u * ks][1], p[2u * ks + 1u][0], p[2u * ks + 1u][1], b0, b1);
                if (nt < 4u)
                    mma_m16n8k16_f32(o[2u * nt + 1u][0], o[2u * nt + 1u][1], o[2u * nt + 1u][2], o[2u * nt + 1u][3],
                                     p[2u * ks][0], p[2u * ks][1], p[2u * ks + 1u][0], p[2u * ks + 1u][1], b2, b3);
            }
        }
        __syncthreads();
    }

    const uint32_t r0 = q0 + warp * 16u + (lane >> 2u), r1 = r0 + 8u;
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;
    for (uint32_t t = 0u; t < 9u; t++) {
        const uint32_t col = head * 72u + t * 8u + c_in;
        if (r0 < rows) { out[(uint64_t)r0 * 1152u + col] = o[t][0] * i0; out[(uint64_t)r0 * 1152u + col + 1u] = o[t][1] * i0; }
        if (r1 < rows) { out[(uint64_t)r1 * 1152u + col] = o[t][2] * i1; out[(uint64_t)r1 * 1152u + col + 1u] = o[t][3] * i1; }
    }
#endif
}

/* Rows are in 2x2 merge order: row r -> patch (gy, gx). */
__device__ __forceinline__ void vis_patch_yx(uint32_t r, uint32_t grid_w, uint32_t *gy, uint32_t *gx) {
    const uint32_t group = r >> 2u, within = r & 3u, half_grid = grid_w >> 1u;
    *gy = (group / half_grid) * 2u + (within >> 1u);
    *gx = (group % half_grid) * 2u + (within & 1u);
}

__global__ void k_vis_op(uint32_t op, float *a, const float *b, const float *c, const float *d,
                         uint32_t rows, uint32_t width, uint32_t p0, uint32_t p1, uint32_t n) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    if (op == 3u || op == 10u) { /* GELU (erf / tanh) + optional bias */
        const float v = a[i] + (p0 ? c[i % width] : 0.0f);
        a[i] = 0.5f * v * (1.0f + (op == 3u ? erff(v * 0.7071067811865475f)
                                            : tanhf(0.7978845608028654f * v * (1.0f + 0.044715f * v * v))));
    } else if (op == 7u) { /* bias / residual add */
        a[i] = b[i] + ((p0 & 2u) ? c[i % width] : 0.0f) + ((p0 & 1u) ? d[i] : 0.0f);
    } else if (op == 6u) { /* qkv bias + split-half M-RoPE on q and k, head_dim 72, in place */
        const uint32_t col = i % (width * 3u), in_head = col % width % 72u;
        if (col >= 2u * width) { a[i] = b[i] + c[col]; return; }
        if (in_head >= 36u) return; /* the lower-half thread writes both */
        uint32_t gy, gx;
        vis_patch_yx(i / (width * 3u), p1, &gy, &gx);
        const float angle = (float)(in_head < 18u ? gy : gx) * powf(10000.0f, -(float)(in_head % 18u) / 18.0f);
        const float cs = cosf(angle), sn = sinf(angle);
        const float v0 = b[i] + c[col], v1 = b[i + 36u] + c[col + 36u];
        a[i] = v0 * cs - v1 * sn;
        a[i + 36u] = v1 * cs + v0 * sn;
    } else { /* op 9: align-corners bilinear position table [p0, p0, width] + patch bias */
        const uint32_t col = i % width, gh = rows / p1;
        uint32_t gy, gx;
        vis_patch_yx(i / width, p1, &gy, &gx);
        const float sy = gh <= 1u ? 0.0f : (float)gy * (float)(p0 - 1u) / (float)(gh - 1u);
        const float sx = p1 <= 1u ? 0.0f : (float)gx * (float)(p0 - 1u) / (float)(p1 - 1u);
        const uint32_t y0 = min((uint32_t)sy, p0 - 1u), x0 = min((uint32_t)sx, p0 - 1u);
        const uint32_t y1 = min(y0 + 1u, p0 - 1u), x1 = min(x0 + 1u, p0 - 1u);
        const float fy = sy - (float)y0, fx = sx - (float)x0;
        const float p00 = c[(y0 * p0 + x0) * width + col], p01 = c[(y0 * p0 + x1) * width + col];
        const float p10 = c[(y1 * p0 + x0) * width + col], p11 = c[(y1 * p0 + x1) * width + col];
        const float top = p00 + (p01 - p00) * fx, bot = p10 + (p11 - p10) * fx;
        a[i] = b[i] + top + (bot - top) * fy + d[col];
    }
}

/* GGUF Q8_0: 34-byte blocks {f16 scale, 32 x int8}. */
__global__ void k_dequant_q8_0_to_f16(const uint8_t *w, half *dst, uint32_t n) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    const uint8_t *blk = w + (uint64_t)(i >> 5u) * 34u;
    dst[i] = __float2half_rn(__half2float(*(const half *)blk) * (float)(int8_t)blk[2u + (i & 31u)]);
}

/* =========================================================================
 * 7. C API Entry Points
 * ========================================================================= */
extern "C" int p36_cu_init(void) {
    if (g.ready) return 1;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) {
        fprintf(stderr, "p36-cuda: no CUDA device found\n");
        return 0;
    }
    int dev = 0;
    const char *env_dev = getenv("P36_CUDA_DEVICE");
    if (env_dev && env_dev[0]) {
        dev = atoi(env_dev);
        if (dev < 0 || dev >= n) {
            fprintf(stderr, "p36-cuda: P36_CUDA_DEVICE=%d out of range [0..%d)\n", dev, n);
            return 0;
        }
    }
    CHK(cudaSetDevice(dev));
    tl_dev = dev;
    cudaDeviceProp prop = {};
    CHK(cudaGetDeviceProperties(&prop, dev));
    g.dev = dev;
    g.sm_major = prop.major;
    g.sm_minor = prop.minor;
    CHK(cudaStreamCreateWithFlags(&g.stream, cudaStreamNonBlocking));
    CHK(cudaEventCreateWithFlags(&g.h2d_ev[0], cudaEventDisableTiming));
    CHK(cudaEventCreateWithFlags(&g.h2d_ev[1], cudaEventDisableTiming));
    for (int i = 0; i < P36_CU_FENCES; i++) CHK(cudaEventCreateWithFlags(&g.fence[i], cudaEventDisableTiming));
    if (cublasCreate(&g.blas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(g.blas, g.stream) != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "p36-cuda: cublasCreate failed\n");
        return 0;
    }
    CHK(cudaMalloc(&g.d_step, sizeof(p36_cu_step_args)));
    CHK(cudaHostAlloc(&g.h_step, sizeof(p36_cu_step_args), cudaHostAllocDefault));
    {
        const char *ge = getenv("P36_CUDA_GRAPHS");
        g.graphs_en = !(ge && ge[0] == '0') ? 1 : 0;
    }
    g.ready = 1;
    fprintf(stderr, "p36: standalone CUDA backend: %s (SM %d.%d, %d SMs, %.2f GiB VRAM, MoE-TC: %s, Graphs: %s)\n",
            prop.name, prop.major, prop.minor, prop.multiProcessorCount,
            (double)prop.totalGlobalMem / 1073741824.0,
            prop.major >= 8 ? "Ampere+ mma.sync" : "portable fallback",
            g.graphs_en ? "on" : "off");
    return 1;
}

static void cu_graph_clear_all(void) {
    for (int i = 0; i < CU_GRAPH_CACHE_CAP; i++) {
        if (g.graphs[i].used && g.graphs[i].exec) {
            cudaGraphExecDestroy(g.graphs[i].exec);
        }
        g.graphs[i].used = 0;
        g.graphs[i].exec = NULL;
    }
}

extern "C" void p36_cu_close(void) {
    if (!g.ready) return;
    cudaSetDevice(g.dev);
    if (g.stream) cudaStreamSynchronize(g.stream);
    cu_graph_clear_all();
    static const char *const names[P_N] = {
        "dense_dec", "dense_pf", "hc_fused", "moe_dec", "moe_pf",
        "gdn", "attn", "qsa", "q4_misc", "mem", "vis_attn", "vis_op"
    };
    if (prof.on > 0) {
        double tot = 0.0;
        for (int i = 0; i < P_N; i++) tot += prof.ms[i];
        fprintf(stderr, "p36-cuda: profile total=%.2f ms\n", tot);
        for (int i = 0; i < P_N; i++) {
            if (prof.n[i])
                fprintf(stderr, "p36-cuda:   %-10s calls=%6llu  %8.2f ms (%4.1f%%)\n",
                        names[i], (unsigned long long)prof.n[i], prof.ms[i],
                        tot > 0.0 ? 100.0 * prof.ms[i] / tot : 0.0);
        }
    }
    cudaFree(g.x16); cudaFree(g.w16); cudaFree(g.moe);
    cudaFree(g.attn_part); cudaFree(g.top2_part);
    if (g.mpos_dev) cudaFree(g.mpos_dev);
    if (g.d_step) cudaFree(g.d_step);
    if (g.h_step) cudaFreeHost(g.h_step);
    for (int i = 0; i < 2; i++) {
        if (g.h2d_stage[i]) cudaFreeHost(g.h2d_stage[i]);
        if (g.h2d_ev[i]) cudaEventDestroy(g.h2d_ev[i]);
    }
    for (int i = 0; i < P36_CU_FENCES; i++) if (g.fence[i]) cudaEventDestroy(g.fence[i]);
    if (g.blas) cublasDestroy(g.blas);
    if (g.stream) cudaStreamDestroy(g.stream);
    memset(&g, 0, sizeof(g));
    tl_dev = -1;
}

extern "C" int p36_cu_sync(void) {
    if (!g.ready) return 0;
    SET_DEV();
    CHK(cudaStreamSynchronize(g.stream));
    return 1;
}

extern "C" int p36_cu_fence_record(uint32_t i) {
    SET_DEV();
    CHK(cudaEventRecord(g.fence[i], g.stream));
    return 1;
}

extern "C" int p36_cu_fence_wait(uint32_t i) {
    SET_DEV();
    CHK(cudaEventSynchronize(g.fence[i]));
    return 1;
}

extern "C" int p36_cu_memory_info(uint64_t *free_bytes, uint64_t *total_bytes) {
    if (!g.ready) return 0;
    SET_DEV();
    size_t f = 0, t = 0;
    CHK(cudaMemGetInfo(&f, &t));
    if (free_bytes) *free_bytes = (uint64_t)f;
    if (total_bytes) *total_bytes = (uint64_t)t;
    return 1;
}

extern "C" void *p36_cu_alloc_vram(uint64_t bytes, int zero) {
    if (!g.ready) return NULL;
    if (cudaSetDevice(g.dev) != cudaSuccess) return NULL;
    void *ptr = NULL;
    if (cudaMalloc(&ptr, bytes ? bytes : 4u) != cudaSuccess) return NULL;
    if (zero && bytes) {
        if (cudaMemsetAsync(ptr, 0, bytes, g.stream) != cudaSuccess) { cudaFree(ptr); return NULL; }
    }
    return ptr;
}

extern "C" int p36_cu_alloc_mapped(uint64_t bytes, int zero, void **host_ptr, void **dev_ptr) {
    if (!g.ready) return 0;
    SET_DEV();
    void *hp = NULL, *dp = NULL;
    CHK(cudaHostAlloc(&hp, bytes ? bytes : 4u, cudaHostAllocMapped));
    if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess) { cudaFreeHost(hp); return 0; }
    if (zero && bytes) memset(hp, 0, (size_t)bytes);
    *host_ptr = hp;
    *dev_ptr = dp;
    return 1;
}

extern "C" void p36_cu_free_vram(void *dev_ptr) {
    if (!dev_ptr || !g.ready) return;
    cudaSetDevice(g.dev);
    cudaStreamSynchronize(g.stream);
    cu_graph_clear_all();
    cudaFree(dev_ptr);
}

extern "C" void p36_cu_free_mapped(void *host_ptr) {
    if (!host_ptr || !g.ready) return;
    cudaSetDevice(g.dev);
    cudaStreamSynchronize(g.stream);
    cu_graph_clear_all();
    cudaFreeHost(host_ptr);
}

extern "C" int p36_cu_memcpy_h2d(void *dst_dev, const void *src_host, uint64_t bytes) {
    if (!bytes) return 1;
    SET_DEV();
    prof_begin();
    if (bytes <= (16ull << 20)) {
        const uint32_t s = g.h2d_slot & 1u;
        CHK(cudaEventSynchronize(g.h2d_ev[s]));
        if (g.h2d_stage_bytes[s] < bytes) {
            if (g.h2d_stage[s]) cudaFreeHost(g.h2d_stage[s]);
            uint64_t cap = bytes < (1ull << 20) ? (1ull << 20) : bytes;
            if (cudaHostAlloc(&g.h2d_stage[s], cap, cudaHostAllocDefault) == cudaSuccess) {
                g.h2d_stage_bytes[s] = cap;
            } else {
                g.h2d_stage[s] = NULL; g.h2d_stage_bytes[s] = 0;
            }
        }
        if (g.h2d_stage[s] && g.h2d_stage_bytes[s] >= bytes) {
            memcpy(g.h2d_stage[s], src_host, (size_t)bytes);
            CHK(cudaMemcpyAsync(dst_dev, g.h2d_stage[s], bytes, cudaMemcpyHostToDevice, g.stream));
            CHK(cudaEventRecord(g.h2d_ev[s], g.stream));
            g.h2d_slot ^= 1u;
            prof_end(P_MEM);
            return 1;
        }
    }
    /* On g.stream: cudaMemcpy from pageable memory can return before its DMA ends, and a non-blocking stream does not wait for it. */
    CHK(cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice, g.stream));
    CHK(cudaStreamSynchronize(g.stream));
    prof_end(P_MEM);
    return 1;
}

extern "C" int p36_cu_memcpy_d2h(void *dst_host, const void *src_dev, uint64_t bytes) {
    if (!bytes) return 1;
    SET_DEV();
    prof_begin();
    CHK(cudaMemcpyAsync(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost, g.stream));
    CHK(cudaStreamSynchronize(g.stream));
    prof_end(P_MEM);
    return 1;
}

extern "C" int p36_cu_memcpy_d2d(void *dst_dev, const void *src_dev, uint64_t bytes) {
    if (!bytes) return 1;
    SET_DEV();
    prof_begin();
    CHK(cudaMemcpyAsync(dst_dev, src_dev, bytes, cudaMemcpyDeviceToDevice, g.stream));
    prof_end(P_MEM);
    return 1;
}

extern "C" int p36_cu_memset_u32(void *dst_dev, uint64_t bytes, uint32_t value) {
    if (!bytes) return 1;
    SET_DEV();
    prof_begin();
    if (value == 0u) {
        CHK(cudaMemsetAsync(dst_dev, 0, bytes, g.stream));
    } else {
        uint64_t n = bytes >> 2u;
        k_fill_u32<<<(uint32_t)((n + 255u) / 256u), 256u, 0, g.stream>>>((uint32_t *)dst_dev, n, value);
        CHK(cudaGetLastError());
    }
    prof_end(P_MEM);
    return 1;
}

/* ---- BCQ Dense ---- */
extern "C" int p36_cu_bcq_dense(const p36_cu_dense_args *a) {
    SET_DEV();
    const uint32_t M = a->M, N = a->N, K = a->K;
    const uint32_t ldy = a->ldy ? a->ldy : N;
    const bool use_tc = (M >= 16u && !a->perm && !a->act && (a->codec == 6u || a->codec == 7u || a->codec == 8u || a->codec == 16u));

    if (use_tc) {
        prof_begin();
        if (!ensure_half(&g.x16, &g.x16_n, (uint64_t)M * K)) return 0;
        if (!a->x_cached) {
            if (!a->rotate) {
                uint64_t n = (uint64_t)M * K;
                k_f32_to_f16<<<(uint32_t)((n + 255u) / 256u), 256u, 0, g.stream>>>(a->x, g.x16, n);
            } else {
                const uint32_t nblk = M * (K >> 5u);
                k_wht32_f32_to_f16<<<(nblk + 7u) / 8u, 256u, 0, g.stream>>>(
                    a->x, (const uint32_t *)a->signs, (half2 *)g.x16, M, K, a->rotate, a->signs_off);
            }
            CHK(cudaGetLastError());
        }
        const float one = 1.0f, zero = 0.0f;
        if (a->codec == 16u) {
            if (cublasGemmEx(g.blas, CUBLAS_OP_T, CUBLAS_OP_N, (int)N, (int)M, (int)K, &one,
                             a->w, CUDA_R_16F, (int)K, g.x16, CUDA_R_16F, (int)K, &zero,
                             a->out, CUDA_R_32F, (int)N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
                return 0;
            prof_end(P_DENSE_PF);
            return 1;
        }
        /* Dequantize strip to FP16 + cuBLAS Tensor Cores (uses arch-tuned cuBLAS GEMM on all NVIDIA GPUs). */
        const uint32_t max_strip = K <= 2048u ? 4096u : STRIP_N;
        const uint32_t strip = N < max_strip ? N : max_strip;
        if (!ensure_half(&g.w16, &g.w16_n, (uint64_t)strip * K)) return 0;
        for (uint32_t r0 = 0u; r0 < N; r0 += strip) {
            const uint32_t sn = (N - r0) < strip ? (N - r0) : strip;
            const uint32_t jobs = sn * (a->codec == 8u ? (K >> 4u) : (K >> 5u));
            const uint32_t grid = (jobs + 255u) / 256u;
            if (a->codec == 8u)
                k_dequant_q8r_to_f16<<<grid, 256u, 0, g.stream>>>((const uint4 *)a->w, (const uint32_t *)a->w, (uint4 *)g.w16, r0, sn, K, a->sc_off_w);
            else if (a->codec == 7u)
                k_dequant_q6r_to_f16<<<grid, 256u, 0, g.stream>>>((const uint4 *)a->w, (const uint2 *)a->w, (const uint32_t *)a->w, (uint4 *)g.w16, r0, sn, K, a->hi_off_w, a->sc_off_w, a->lpr);
            else
                k_dequant_nf4b_to_f16<<<grid, 256u, 0, g.stream>>>((const uint4 *)a->w, (const uint32_t *)a->w, (const uint32_t *)a->cb, (uint4 *)g.w16, r0, sn, K, a->sc_off_w, a->lpr);
            CHK(cudaGetLastError());
            if (cublasGemmEx(g.blas, CUBLAS_OP_T, CUBLAS_OP_N, (int)sn, (int)M, (int)K, &one,
                             g.w16, CUDA_R_16F, (int)K, g.x16, CUDA_R_16F, (int)K, &zero,
                             a->out + r0, CUDA_R_32F, (int)N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
                return 0;
        }
        prof_end(P_DENSE_PF);
        return 1;
    }

    prof_begin();
    if (a->codec == 16u) {
        dim3 grid((N + 7u) >> 3u, M);
        k_matmul_f16_gemv<<<grid, 256u, 0, g.stream>>>(a->out, (const half *)a->w, a->x, M, N, K, 1.0f);
        CHK(cudaGetLastError());
        prof_end(P_DENSE_DEC);
        return 1;
    }

    if (a->codec == 8u && !a->rotate) {
        uint32_t eff_N = a->act ? a->n_act : N;
        if (!a->perm && !a->act && N <= 512u && K >= 1024u) {
            if (M == 1u)
                k_dense_q8r_1row<1><<<dim3(N, 1u), 128u, 0, g.stream>>>((const uint4 *)a->w, (const uint32_t *)a->w, (const float4 *)a->x, a->out, N, K, M, a->sc_off_w);
            else if (M == 2u)
                k_dense_q8r_1row<2><<<dim3(N, 1u), 128u, 0, g.stream>>>((const uint4 *)a->w, (const uint32_t *)a->w, (const float4 *)a->x, a->out, N, K, M, a->sc_off_w);
            else
                k_dense_q8r_1row<4><<<dim3(N, (M + 3u) >> 2u), 128u, 0, g.stream>>>((const uint4 *)a->w, (const uint32_t *)a->w, (const float4 *)a->x, a->out, N, K, M, a->sc_off_w);
        } else {
            uint32_t gx = (eff_N + 3u) >> 2u;
            if (M == 1u)
                k_dense_q8r_gemv<1><<<dim3(gx, 1u), 128u, 0, g.stream>>>((const uint4 *)a->w, (const uint32_t *)a->w, (const float4 *)a->x, a->out, a->perm, a->act, eff_N, K, M, a->sc_off_w, ldy);
            else if (M == 2u)
                k_dense_q8r_gemv<2><<<dim3(gx, 1u), 128u, 0, g.stream>>>((const uint4 *)a->w, (const uint32_t *)a->w, (const float4 *)a->x, a->out, a->perm, a->act, eff_N, K, M, a->sc_off_w, ldy);
            else
                k_dense_q8r_gemv<4><<<dim3(gx, (M + 3u) >> 2u), 128u, 0, g.stream>>>((const uint4 *)a->w, (const uint32_t *)a->w, (const float4 *)a->x, a->out, a->perm, a->act, eff_N, K, M, a->sc_off_w, ldy);
        }
        CHK(cudaGetLastError());
        prof_end(P_DENSE_DEC);
        return 1;
    }

    if (a->codec == 7u && !a->rotate && M <= 4u && !a->perm) {
        uint32_t gx = (N + 3u) >> 2u;
        if (M == 1u)
            k_dense_q6r_gemv<1, false><<<dim3(gx, 1u), 128u, 0, g.stream>>>((const uint4 *)a->w, (const uint2 *)a->w, (const uint32_t *)a->w, a->x, a->out, N, K, M, a->hi_off_w, a->sc_off_w, a->lpr);
        else if (M == 2u)
            k_dense_q6r_gemv<2, false><<<dim3(gx, 1u), 128u, 0, g.stream>>>((const uint4 *)a->w, (const uint2 *)a->w, (const uint32_t *)a->w, a->x, a->out, N, K, M, a->hi_off_w, a->sc_off_w, a->lpr);
        else
            k_dense_q6r_gemv<4, false><<<dim3(gx, (M + 3u) >> 2u), 128u, 0, g.stream>>>((const uint4 *)a->w, (const uint2 *)a->w, (const uint32_t *)a->w, a->x, a->out, N, K, M, a->hi_off_w, a->sc_off_w, a->lpr);
        CHK(cudaGetLastError());
        prof_end(P_DENSE_DEC);
        return 1;
    }

    /* Rotated Q6R / Q8R or NF4B decode/perm path: prepare WHT32 FP16 activation */
    if (!ensure_half(&g.x16, &g.x16_n, (uint64_t)M * K)) return 0;
    if (!a->x_cached) {
        const uint32_t nblk = M * (K >> 5u);
        k_wht32_f32_to_f16<<<(nblk + 7u) / 8u, 256u, 0, g.stream>>>(
            a->x, (const uint32_t *)a->signs, (half2 *)g.x16, M, K, a->rotate, a->signs_off);
        CHK(cudaGetLastError());
    }
    if (a->codec == 7u) {
        uint32_t gx = (N + 3u) >> 2u;
        if (M == 1u)
            k_dense_q6r_gemv<1, true><<<dim3(gx, 1u), 128u, 0, g.stream>>>((const uint4 *)a->w, (const uint2 *)a->w, (const uint32_t *)a->w, g.x16, a->out, N, K, M, a->hi_off_w, a->sc_off_w, a->lpr);
        else if (M == 2u)
            k_dense_q6r_gemv<2, true><<<dim3(gx, 1u), 128u, 0, g.stream>>>((const uint4 *)a->w, (const uint2 *)a->w, (const uint32_t *)a->w, g.x16, a->out, N, K, M, a->hi_off_w, a->sc_off_w, a->lpr);
        else
            k_dense_q6r_gemv<4, true><<<dim3(gx, (M + 3u) >> 2u), 128u, 0, g.stream>>>((const uint4 *)a->w, (const uint2 *)a->w, (const uint32_t *)a->w, g.x16, a->out, N, K, M, a->hi_off_w, a->sc_off_w, a->lpr);
    } else if (a->codec == 6u) {
        uint32_t gx = (N + 7u) >> 3u;
        if (M == 1u)
            k_dense_nf4b_gemv<1><<<dim3(gx, 1u), 256u, 0, g.stream>>>((const uint4 *)a->w, (const uint32_t *)a->w, (const uint32_t *)a->cb, (const uint4 *)g.x16, a->out, a->perm, N, K, M, a->sc_off_w, a->lpr, ldy);
        else if (M == 2u)
            k_dense_nf4b_gemv<2><<<dim3(gx, 1u), 256u, 0, g.stream>>>((const uint4 *)a->w, (const uint32_t *)a->w, (const uint32_t *)a->cb, (const uint4 *)g.x16, a->out, a->perm, N, K, M, a->sc_off_w, a->lpr, ldy);
        else
            k_dense_nf4b_gemv<4><<<dim3(gx, (M + 3u) >> 2u), 256u, 0, g.stream>>>((const uint4 *)a->w, (const uint32_t *)a->w, (const uint32_t *)a->cb, (const uint4 *)g.x16, a->out, a->perm, N, K, M, a->sc_off_w, a->lpr, ldy);
    } else {
        /* Fallback for rotated Q8R small M: dequant + cuBLAS */
        const float one = 1.0f, zero = 0.0f;
        const uint32_t strip = N < STRIP_N ? N : STRIP_N;
        if (!ensure_half(&g.w16, &g.w16_n, (uint64_t)strip * K)) return 0;
        for (uint32_t r0 = 0u; r0 < N; r0 += strip) {
            uint32_t sn = (N - r0) < strip ? (N - r0) : strip;
            k_dequant_q8r_to_f16<<<(sn * (K >> 4u) + 255u) / 256u, 256u, 0, g.stream>>>((const uint4 *)a->w, (const uint32_t *)a->w, (uint4 *)g.w16, r0, sn, K, a->sc_off_w);
            if (cublasGemmEx(g.blas, CUBLAS_OP_T, CUBLAS_OP_N, (int)sn, (int)M, (int)K, &one,
                             g.w16, CUDA_R_16F, (int)K, g.x16, CUDA_R_16F, (int)K, &zero,
                             a->out + r0, CUDA_R_32F, (int)N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
                return 0;
        }
    }
    CHK(cudaGetLastError());
    prof_end(P_DENSE_DEC);
    return 1;
}

extern "C" int p36_cu_bcq_hc_down_lo(const void *w, const float *xn, float *lo, float *inj,
                                     uint32_t M, uint32_t sc_off_w) {
    SET_DEV();
    prof_begin();
    if (M == 1u)
        k_bcq_hc_down_lo<1><<<dim3(260u, 1u), 128u, 0, g.stream>>>((const uint4 *)w, (const uint32_t *)w, (const float4 *)xn, lo, inj, M, sc_off_w);
    else if (M == 2u)
        k_bcq_hc_down_lo<2><<<dim3(260u, 1u), 128u, 0, g.stream>>>((const uint4 *)w, (const uint32_t *)w, (const float4 *)xn, lo, inj, M, sc_off_w);
    else
        k_bcq_hc_down_lo<4><<<dim3(260u, (M + 3u) >> 2u), 128u, 0, g.stream>>>((const uint4 *)w, (const uint32_t *)w, (const float4 *)xn, lo, inj, M, sc_off_w);
    CHK(cudaGetLastError());
    prof_end(P_HC_FUSED);
    return 1;
}

extern "C" int p36_cu_bcq_hc_up_mean(const void *w, const float *lo, const float *xn, float *out,
                                     uint32_t M, uint32_t sc_off_w) {
    SET_DEV();
    prof_begin();
    if (M == 1u)
        k_bcq_hc_up_mean<1><<<dim3(256u, 1u), 128u, 0, g.stream>>>((const uint4 *)w, (const uint32_t *)w, (const float4 *)lo, xn, out, M, sc_off_w);
    else if (M == 2u)
        k_bcq_hc_up_mean<2><<<dim3(256u, 1u), 128u, 0, g.stream>>>((const uint4 *)w, (const uint32_t *)w, (const float4 *)lo, xn, out, M, sc_off_w);
    else
        k_bcq_hc_up_mean<4><<<dim3(256u, (M + 3u) >> 2u), 128u, 0, g.stream>>>((const uint4 *)w, (const uint32_t *)w, (const float4 *)lo, xn, out, M, sc_off_w);
    CHK(cudaGetLastError());
    prof_end(P_HC_FUSED);
    return 1;
}

/* ---- BCQ MoE ---- */
extern "C" int p36_cu_bcq_moe(const p36_cu_moe_args *a) {
    SET_DEV();
    const uint32_t M = a->M, K = a->K, I = a->I, top_k = a->top_k;
    const uint32_t pairs = M * top_k;
    const bool use_tc = (M >= 16u && g.sm_major >= 8 && (I & 127u) == 0u && (K & 127u) == 0u);

    if (!ensure_half(&g.x16, &g.x16_n, (uint64_t)M * K)) return 0;

    if (use_tc) {
        prof_begin();
        const uint32_t max_tiles = (pairs + MOE_TILE - 1u) / MOE_TILE + 256u;
        const uint64_t mid16_b = (uint64_t)pairs * I * sizeof(half);
        const uint64_t act_b = (uint64_t)pairs * (K > I ? K : I) * sizeof(float);
        const uint64_t pairs_b = (uint64_t)pairs * sizeof(uint32_t);
        const uint64_t tiles_b = (uint64_t)max_tiles * sizeof(uint4);
        auto align256 = [](uint64_t x) -> uint64_t { return (x + 255ull) & ~255ull; };
        uint64_t o_act = align256(mid16_b);
        uint64_t o_pairs = o_act + align256(act_b);
        uint64_t o_tiles = o_pairs + align256(pairs_b);
        uint64_t o_nt = o_tiles + align256(tiles_b);
        uint64_t need = o_nt + 256ull;
        if (!ensure_bytes((void **)&g.moe, &g.moe_bytes, need)) return 0;

        half *mid16 = (half *)(g.moe);
        float *act = (float *)(g.moe + o_act);
        uint32_t *d_pairs = (uint32_t *)(g.moe + o_pairs);
        uint4 *d_tiles = (uint4 *)(g.moe + o_tiles);
        uint32_t *d_nt = (uint32_t *)(g.moe + o_nt);

        k_wht32_f32_to_f16<<<(M * (K >> 5u) + 7u) / 8u, 256u, 0, g.stream>>>(
            a->x, (const uint32_t *)a->signs, (half2 *)g.x16, M, K, a->gu_rot, a->gu_signs_off);
        k_moe_tiles<<<1u, 256u, 0, g.stream>>>(a->ids, d_pairs, d_tiles, d_nt, M, top_k);
        k_moe_tc<false><<<dim3((I + 63u) / 64u, max_tiles), 256u, 0, g.stream>>>(
            (const uint4 *)a->blob, (const uint32_t *)a->et, (const uint32_t *)a->cb_gu,
            d_pairs, d_tiles, d_nt, g.x16, NULL, act, 2u * I, K, top_k);
        k_wht32_f32_to_f16<<<(pairs * (I >> 5u) + 7u) / 8u, 256u, 0, g.stream>>>(
            act, (const uint32_t *)a->signs, (half2 *)mid16, pairs, I, a->dn_rot, a->dn_signs_off);
        k_moe_tc<true><<<dim3((K + 127u) / 128u, max_tiles), 256u, 0, g.stream>>>(
            (const uint4 *)a->blob, (const uint32_t *)a->et, (const uint32_t *)a->cb_dn,
            d_pairs, d_tiles, d_nt, mid16, a->wts, act, K, I, top_k);
        k_moe_reduce<<<dim3((K + 255u) / 256u, M), 256u, 0, g.stream>>>(
            act, a->shared_out, a->shared_scalar, a->out, K, top_k);
        CHK(cudaGetLastError());
        prof_end(P_MOE_PF);
        return 1;
    }

    prof_begin();
    const uint64_t mid_b = (uint64_t)pairs * I * sizeof(float);
    const uint64_t mid16_b = (uint64_t)pairs * I * sizeof(half);
    const uint64_t dtmp_b = (uint64_t)pairs * K * sizeof(float);
    auto align256 = [](uint64_t x) -> uint64_t { return (x + 255ull) & ~255ull; };
    uint64_t o_mid16 = align256(mid_b);
    uint64_t o_dtmp = o_mid16 + align256(mid16_b);
    if (!ensure_bytes((void **)&g.moe, &g.moe_bytes, o_dtmp + align256(dtmp_b))) return 0;

    float *mid = (float *)(g.moe);
    half *mid16 = (half *)(g.moe + o_mid16);
    float *dtmp = (float *)(g.moe + o_dtmp);

    k_wht32_f32_to_f16<<<(M * (K >> 5u) + 7u) / 8u, 256u, 0, g.stream>>>(
        a->x, (const uint32_t *)a->signs, (half2 *)g.x16, M, K, a->gu_rot, a->gu_signs_off);
    k_moe_gu_dec<<<dim3((I + 7u) >> 3u, top_k, M), 256u, 0, g.stream>>>(
        (const uint4 *)a->blob, (const uint32_t *)a->et, a->ids, (const uint4 *)g.x16,
        mid, (const uint32_t *)a->cb_gu, M, K, I, top_k);
    k_wht32_f32_to_f16<<<(pairs * (I >> 5u) + 7u) / 8u, 256u, 0, g.stream>>>(
        mid, (const uint32_t *)a->signs, (half2 *)mid16, pairs, I, a->dn_rot, a->dn_signs_off);
    k_moe_dn_slot_dec<<<dim3((K + 31u) >> 5u, M, top_k), 256u, 0, g.stream>>>(
        (const uint4 *)a->blob, (const uint32_t *)a->et, a->ids, a->wts, (const uint4 *)mid16,
        dtmp, (const uint32_t *)a->cb_dn, M, K, I, top_k);
    k_moe_reduce<<<dim3((K + 255u) / 256u, M), 256u, 0, g.stream>>>(
        dtmp, a->shared_out, a->shared_scalar, a->out, K, top_k);
    CHK(cudaGetLastError());
    prof_end(P_MOE_DEC);
    return 1;
}

/* ---- Generic Matmul / Norm / Activation / Router / Top2 ---- */
extern "C" int p36_cu_matmul_f16(float *out, const void *w_f16, const float *x,
                                 uint32_t M, uint32_t N, uint32_t K, float scale) {
    SET_DEV();
    prof_begin();
    if (M >= 16u) {
        if (!ensure_half(&g.x16, &g.x16_n, (uint64_t)M * K)) return 0;
        uint64_t nx = (uint64_t)M * K;
        k_f32_to_f16<<<(uint32_t)((nx + 255u) / 256u), 256u, 0, g.stream>>>(x, g.x16, nx);
        const float alpha = scale, zero = 0.0f;
        if (cublasGemmEx(g.blas, CUBLAS_OP_T, CUBLAS_OP_N, (int)N, (int)M, (int)K, &alpha,
                         w_f16, CUDA_R_16F, (int)K, g.x16, CUDA_R_16F, (int)K, &zero,
                         out, CUDA_R_32F, (int)N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
            return 0;
    } else {
        k_matmul_f16_gemv<<<dim3((N + 7u) >> 3u, M), 256u, 0, g.stream>>>(out, (const half *)w_f16, x, M, N, K, scale);
        CHK(cudaGetLastError());
    }
    prof_end(M >= 16u ? P_DENSE_PF : P_DENSE_DEC);
    return 1;
}

/* Vision weights can be in mapped host memory: stage them as FP16 in VRAM once, then multiply. */
extern "C" int p36_cu_vision_matmul(float *out, const void *w, const float *x,
                                    uint32_t M, uint32_t N, uint32_t K, int q8_0) {
    SET_DEV();
    const uint64_t n = (uint64_t)N * K;
    if (!ensure_half(&g.w16, &g.w16_n, n)) return 0;
    if (q8_0) k_dequant_q8_0_to_f16<<<(uint32_t)((n + 255u) / 256u), 256u, 0, g.stream>>>((const uint8_t *)w, g.w16, (uint32_t)n);
    else CHK(cudaMemcpyAsync(g.w16, w, n * sizeof(half), cudaMemcpyDefault, g.stream));
    CHK(cudaGetLastError());
    return p36_cu_matmul_f16(out, g.w16, x, M, N, K, 1.0f);
}

extern "C" int p36_cu_vision_op(uint32_t op, float *a, const float *b, const float *c, const float *d,
                                uint32_t rows, uint32_t width, uint32_t p0, uint32_t p1, float eps) {
    SET_DEV();
    const uint32_t n = rows * width * (op == 6u ? 3u : 1u);
    prof_begin();
    if (op == 0u) k_vis_layer_norm<<<rows, 256u, 0, g.stream>>>(a, b, c, d, width, eps);
    else if (op == 3u || op == 6u || op == 7u || op == 9u || op == 10u)
        k_vis_op<<<(n + 255u) / 256u, 256u, 0, g.stream>>>(op, a, b, c, d, rows, width, p0, p1, n);
    else return 0; /* the Inkling-2 ops (1, 2, 4, 5, 8) have no CUDA version */
    CHK(cudaGetLastError());
    prof_end(P_VIS_OP);
    return 1;
}

/* Full bidirectional ViT attention, qkv [rows, 3, n_heads, head_dim]. Tensor Core kernel for the 16 x 72 heads of
 * Qwen-VL; else cuBLAS, with query rows in strips so the score matrix stays at strip x rows. */
extern "C" int p36_cu_vision_attention(float *out, const float *qkv, uint32_t rows,
                                       uint32_t n_heads, uint32_t head_dim) {
    SET_DEV();
    prof_begin();
    if (g.sm_major >= 8 && n_heads == 16u && head_dim == 72u) {
        const uint64_t n = (uint64_t)rows * 3456u;
        if (!ensure_half(&g.x16, &g.x16_n, n)) return 0;
        k_vis_pack_qkv<<<(uint32_t)((n + 255u) / 256u), 256u, 0, g.stream>>>(qkv, g.x16, rows);
        k_vis_attn_tc<<<dim3((rows + VIS_BQ - 1u) / VIS_BQ, 16u), 256u, 0, g.stream>>>(g.x16, out, rows, 1.0f / sqrtf(72.0f));
        CHK(cudaGetLastError());
        prof_end(P_VIS_ATTN);
        return 1;
    }
    const uint32_t embd = n_heads * head_dim, stride = 3u * embd, strip = rows < 512u ? rows : 512u;
    if (!ensure_bytes((void **)&g.attn_part, &g.attn_part_bytes, (uint64_t)strip * rows * sizeof(float))) return 0;
    const float scale = 1.0f / sqrtf((float)head_dim), one = 1.0f, zero = 0.0f;
    for (uint32_t r0 = 0u; r0 < rows; r0 += strip) {
        const uint32_t n = rows - r0 < strip ? rows - r0 : strip;
        for (uint32_t h = 0u; h < n_heads; h++) {
            const float *q = qkv + (uint64_t)r0 * stride + h * head_dim;
            const float *k = qkv + embd + h * head_dim, *v = k + embd;
            if (cublasSgemm(g.blas, CUBLAS_OP_T, CUBLAS_OP_N, (int)rows, (int)n, (int)head_dim, &scale,
                            k, (int)stride, q, (int)stride, &zero, g.attn_part, (int)rows) != CUBLAS_STATUS_SUCCESS)
                return 0;
            k_vis_softmax_rows<<<n, 256u, 0, g.stream>>>(g.attn_part, rows);
            CHK(cudaGetLastError());
            if (cublasSgemm(g.blas, CUBLAS_OP_N, CUBLAS_OP_N, (int)head_dim, (int)n, (int)rows, &one,
                            v, (int)stride, g.attn_part, (int)rows, &zero,
                            out + (uint64_t)r0 * embd + h * head_dim, (int)embd) != CUBLAS_STATUS_SUCCESS)
                return 0;
        }
    }
    prof_end(P_VIS_ATTN);
    return 1;
}

/* Free the scratch that a vision encode grew (one row per patch). The LLM allocates it again at its own size. */
extern "C" void p36_cu_trim_scratch(void) {
    if (!g.ready) return;
    p36_cu_free_vram(g.x16);       g.x16 = NULL;       g.x16_n = 0;
    p36_cu_free_vram(g.w16);       g.w16 = NULL;       g.w16_n = 0;
    p36_cu_free_vram(g.attn_part); g.attn_part = NULL; g.attn_part_bytes = 0;
}

extern "C" int p36_cu_matmul_f32(float *out, const float *w_f32, const float *x,
                                 uint32_t M, uint32_t N, uint32_t K, float scale) {
    SET_DEV();
    prof_begin();
    if (M >= 16u) {
        const float alpha = scale, zero = 0.0f;
        if (cublasSgemm(g.blas, CUBLAS_OP_T, CUBLAS_OP_N, (int)N, (int)M, (int)K, &alpha,
                        w_f32, (int)K, x, (int)K, &zero, out, (int)N) != CUBLAS_STATUS_SUCCESS)
            return 0;
    } else {
        k_matmul_f32_gemv<<<dim3((N + 7u) >> 3u, M), 256u, 0, g.stream>>>(out, w_f32, x, M, N, K, scale);
        CHK(cudaGetLastError());
    }
    prof_end(M >= 16u ? P_DENSE_PF : P_DENSE_DEC);
    return 1;
}

extern "C" int p36_cu_matmul_bf16(float *out, const void *w_bf16, const float *x,
                                  uint32_t M, uint32_t N, uint32_t K, float scale) {
    SET_DEV();
    prof_begin();
    if (M >= 16u) {
        if (!ensure_half(&g.x16, &g.x16_n, (uint64_t)M * K)) return 0;
        if (!ensure_half(&g.w16, &g.w16_n, (uint64_t)N * K)) return 0;
        uint64_t nx = (uint64_t)M * K, nw = (uint64_t)N * K;
        k_f32_to_f16<<<(uint32_t)((nx + 255u) / 256u), 256u, 0, g.stream>>>(x, g.x16, nx);
        k_bf16_to_f16<<<(uint32_t)((nw + 255u) / 256u), 256u, 0, g.stream>>>((const uint16_t *)w_bf16, g.w16, nw);
        const float alpha = scale, zero = 0.0f;
        if (cublasGemmEx(g.blas, CUBLAS_OP_T, CUBLAS_OP_N, (int)N, (int)M, (int)K, &alpha,
                         g.w16, CUDA_R_16F, (int)K, g.x16, CUDA_R_16F, (int)K, &zero,
                         out, CUDA_R_32F, (int)N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
            return 0;
    } else {
        k_matmul_bf16_gemv<<<dim3((N + 7u) >> 3u, M), 256u, 0, g.stream>>>(out, (const uint16_t *)w_bf16, x, M, N, K, scale);
        CHK(cudaGetLastError());
    }
    prof_end(M >= 16u ? P_DENSE_PF : P_DENSE_DEC);
    return 1;
}

extern "C" int p36_cu_rms_norm(float *out, const float *x, const float *w, uint32_t n, uint32_t rows, float eps) {
    SET_DEV();
    prof_begin();
    k_rms_norm_rows<<<rows, 256u, 0, g.stream>>>(out, x, w, n, rows, eps);
    CHK(cudaGetLastError());
    prof_end(P_Q4_MISC);
    return 1;
}

extern "C" int p36_cu_swiglu(float *out, const float *gate, const float *up, uint32_t n, float clamp, float weight) {
    SET_DEV();
    prof_begin();
    k_swiglu_f32<<<(n + 255u) / 256u, 256u, 0, g.stream>>>(out, gate, up, n, clamp, weight);
    CHK(cudaGetLastError());
    prof_end(P_Q4_MISC);
    return 1;
}

extern "C" int p36_cu_add(float *out, const float *a, const float *b, uint32_t n) {
    SET_DEV();
    prof_begin();
    k_add_f32<<<(n + 255u) / 256u, 256u, 0, g.stream>>>(out, a, b, n);
    CHK(cudaGetLastError());
    prof_end(P_Q4_MISC);
    return 1;
}

extern "C" int p36_cu_router_topk(uint32_t *selected, float *weights, const float *logits,
                                  uint32_t n_expert, uint32_t n_used, uint32_t n_tok, float route_scale) {
    SET_DEV();
    prof_begin();
    k_router_topk<<<n_tok, 64u, 0, g.stream>>>(selected, weights, logits, n_expert, n_used, n_tok, route_scale);
    CHK(cudaGetLastError());
    prof_end(P_Q4_MISC);
    return 1;
}

extern "C" int p36_cu_top2(int32_t *out_ids, const float *logits, uint32_t rows, uint32_t count) {
    SET_DEV();
    prof_begin();
    uint32_t groups = (count < 32768u) ? ((count + 255u) / 256u) : 128u;
    uint64_t need = (uint64_t)rows * groups * sizeof(Top2Pair);
    if (!ensure_bytes(&g.top2_part, &g.top2_part_bytes, need)) return 0;
    k_top2_rows<<<dim3(groups, rows), 256u, 0, g.stream>>>(logits, (Top2Pair *)g.top2_part, out_ids, count, groups, 0u);
    k_top2_rows<<<dim3(1u, rows), 256u, 0, g.stream>>>(logits, (Top2Pair *)g.top2_part, out_ids, count, groups, 1u);
    CHK(cudaGetLastError());
    prof_end(P_Q4_MISC);
    return 1;
}

/* ---- Qwen4 HC, PLE, MTP ---- */
extern "C" int p36_cu_q4_hc_norm(float *out, const float *x, const float *g_, uint32_t n_tok, float eps) {
    SET_DEV();
    prof_begin();
    k_q4_hc_norm<<<dim3(4u, n_tok), 256u, 0, g.stream>>>((float4 *)out, (const float4 *)x, (const float4 *)g_, n_tok, eps);
    CHK(cudaGetLastError());
    prof_end(P_Q4_MISC);
    return 1;
}

extern "C" int p36_cu_q4_hc_lo(float *lo, float *inject, const float *li, uint32_t ld, uint32_t n_tok) {
    SET_DEV();
    prof_begin();
    k_q4_hc_lo<<<n_tok, 256u, 0, g.stream>>>(lo, inject, li, ld, n_tok);
    CHK(cudaGetLastError());
    prof_end(P_Q4_MISC);
    return 1;
}

extern "C" int p36_cu_q4_hc_mean(float *out, const float *xn, const float *gate, uint32_t n_tok) {
    SET_DEV();
    prof_begin();
    k_q4_hc_mean<<<dim3(8u, n_tok), 256u, 0, g.stream>>>(out, xn, gate, n_tok);
    CHK(cudaGetLastError());
    prof_end(P_Q4_MISC);
    return 1;
}

extern "C" int p36_cu_q4_hc_combine(float *x, const float *b, const float *inject, uint32_t n_tok, uint32_t mode) {
    SET_DEV();
    prof_begin();
    k_q4_hc_combine<<<dim3(8u, n_tok, 4u), 256u, 0, g.stream>>>(x, b, inject, n_tok, mode);
    CHK(cudaGetLastError());
    prof_end(P_Q4_MISC);
    return 1;
}

extern "C" int p36_cu_q4_hc_combine_norm(float *out, float *x, const float *b, const float *inject,
                                         const float *g_, uint32_t n_tok, float eps) {
    SET_DEV();
    prof_begin();
    k_q4_hc_combine_norm<<<dim3(4u, n_tok), 256u, 0, g.stream>>>(
        (float4 *)out, (float4 *)x, (const float4 *)b, inject, (const float4 *)g_, n_tok, eps);
    CHK(cudaGetLastError());
    prof_end(P_Q4_MISC);
    return 1;
}

extern "C" int p36_cu_q4_sigmoid_mul(float *y, const float *x, const float *g_, uint32_t n) {
    SET_DEV();
    prof_begin();
    k_q4_sigmoid_mul<<<(n + 255u) / 256u, 256u, 0, g.stream>>>(y, x, g_, n);
    CHK(cudaGetLastError());
    prof_end(P_Q4_MISC);
    return 1;
}

extern "C" int p36_cu_q4_ple_gate(const float *key, const float *value, const float *x,
                                  const float *nk, const float *nq, const float *nc,
                                  float *gated, float *seq, uint32_t n_tok, uint32_t hist, float eps) {
    SET_DEV();
    prof_begin();
    k_q4_ple_gate<<<n_tok, 256u, 0, g.stream>>>(key, value, x, nk, nq, nc, gated, seq, n_tok, hist, eps);
    CHK(cudaGetLastError());
    prof_end(P_Q4_MISC);
    return 1;
}

extern "C" int p36_cu_q4_ple_conv(const float *seq, const void *w_bf16, const float *gated, float *x,
                                  uint32_t n_tok, uint32_t hist, uint32_t dil) {
    SET_DEV();
    prof_begin();
    k_q4_ple_conv<<<dim3(32u, n_tok), 256u, 0, g.stream>>>(seq, (const uint16_t *)w_bf16, gated, x, n_tok, hist, dil);
    CHK(cudaGetLastError());
    prof_end(P_Q4_MISC);
    return 1;
}

extern "C" int p36_cu_q4_mtp_add(float *res_hc, const float *e_proj, uint32_t n_tok, uint32_t D) {
    SET_DEV();
    prof_begin();
    k_q4_mtp_add<<<dim3((D + 255u) / 256u, n_tok, 4u), 256u, 0, g.stream>>>(res_hc, e_proj, n_tok, D);
    CHK(cudaGetLastError());
    prof_end(P_Q4_MISC);
    return 1;
}

/* ---- GDN Linear Attention ---- */
extern "C" int p36_cu_recur_conv_silu(float *cache, const float *cur, const float *ker, float *out,
                                      uint32_t conv_dim, uint32_t n_taps, uint32_t n_tok) {
    SET_DEV();
    prof_begin();
    uint32_t gy = (n_tok >= 32u && n_tok >= n_taps && n_taps > 1u) ? (n_tok + 31u) / 32u : 1u;
    k_recur_conv_silu<<<dim3((conv_dim + 255u) / 256u, gy), 256u, 0, g.stream>>>(
        cache, cur, ker, out, conv_dim, n_taps, n_tok);
    CHK(cudaGetLastError());
    if (gy > 1u) {
        uint32_t hist = n_taps - 1u;
        CHK(cudaMemcpyAsync(cache, cur + (uint64_t)(n_tok - hist) * conv_dim,
                            (uint64_t)hist * conv_dim * sizeof(float), cudaMemcpyDeviceToDevice, g.stream));
    }
    prof_end(P_GDN);
    return 1;
}

extern "C" int p36_cu_delta_gates(float *gb, const float *alpha, const float *beta,
                                  const float *dt, const float *a, uint32_t n_heads, uint32_t n_tok) {
    SET_DEV();
    prof_begin();
    k_delta_gates<<<dim3((n_heads + 63u) / 64u, n_tok), 64u, 0, g.stream>>>(gb, alpha, beta, dt, a, n_heads, n_tok);
    CHK(cudaGetLastError());
    prof_end(P_GDN);
    return 1;
}

extern "C" int p36_cu_delta_qkv_l2(float *q, float *k, float *v, const float *conv,
                                   uint32_t n_heads, uint32_t n_groups, uint32_t state_dim,
                                   uint32_t conv_stride, uint32_t n_tok, float eps, int group_interleaved) {
    SET_DEV();
    prof_begin();
    k_delta_qkv_l2<<<dim3(n_heads, n_tok), 64u, 0, g.stream>>>(
        q, k, v, conv, n_heads, n_groups, state_dim, conv_stride, n_tok, eps, group_interleaved);
    CHK(cudaGetLastError());
    prof_end(P_GDN);
    return 1;
}

extern "C" int p36_cu_delta_net_decode(void *state, const float *q, const float *k, const float *v,
                                       const float *gb, float *out, uint32_t n_heads, uint32_t state_dim,
                                       uint32_t n_tok, int state_f16) {
    if (state_dim != 128u) return 0;
    SET_DEV();
    prof_begin();
    dim3 grid(n_heads, 8u); /* 128 / 16 = 8 blocks of 16 cols */
    if (n_tok >= 8u) {
        if (state_f16)
            k_delta_net_prefill_smem<true><<<grid, 256u, 0, g.stream>>>(state, q, k, v, gb, out, n_heads, n_tok);
        else
            k_delta_net_prefill_smem<false><<<grid, 256u, 0, g.stream>>>(state, q, k, v, gb, out, n_heads, n_tok);
    } else {
        if (state_f16)
            k_delta_net_decode_reg<true><<<grid, 256u, 0, g.stream>>>(state, q, k, v, gb, out, n_heads, n_tok);
        else
            k_delta_net_decode_reg<false><<<grid, 256u, 0, g.stream>>>(state, q, k, v, gb, out, n_heads, n_tok);
    }
    CHK(cudaGetLastError());
    prof_end(P_GDN);
    return 1;
}

extern "C" int p36_cu_recur_norm_gate(float *state, const float *gate, const float *weight,
                                      uint32_t width, uint32_t rows, float eps, int use_sigmoid) {
    SET_DEV();
    prof_begin();
    k_recur_norm_gate<<<rows, 64u, 0, g.stream>>>(state, gate, weight, width, rows, eps, use_sigmoid);
    CHK(cudaGetLastError());
    prof_end(P_GDN);
    return 1;
}

/* ---- Full Attention & QSA Sparse Attention ---- */
static const uint32_t *cu_upload_mpos(const uint32_t *host_mpos, uint32_t n_tok) {
    if (!host_mpos || !n_tok) return NULL;
    const uint64_t bytes = (uint64_t)n_tok * 3u * sizeof(uint32_t);
    if (g.mpos_bytes < bytes) {
        if (g.mpos_dev) {
            cudaStreamSynchronize(g.stream);
            cudaFree(g.mpos_dev);
            g.mpos_dev = NULL;
            g.mpos_bytes = 0;
        }
        uint64_t cap = bytes < (64u * 1024u) ? (64u * 1024u) : bytes;
        if (cudaMalloc(&g.mpos_dev, cap) != cudaSuccess) return NULL;
        g.mpos_bytes = cap;
    }
    if (!p36_cu_memcpy_h2d(g.mpos_dev, host_mpos, bytes)) return NULL;
    return g.mpos_dev;
}

extern "C" int p36_cu_copy_rows_f32(float *dst, const float *src, uint32_t src_stride,
                                    uint32_t dst_stride, uint32_t src_offset, uint32_t n, uint32_t rows) {
    SET_DEV();
    prof_begin();
    k_copy_rows_f32<<<dim3((n + 255u) / 256u, rows), 256u, 0, g.stream>>>(
        dst, src, src_stride, dst_stride, src_offset, n, rows);
    CHK(cudaGetLastError());
    prof_end(P_ATTN);
    return 1;
}

extern "C" int p36_cu_rope_qwen(float *x, uint32_t n_head, uint32_t head_dim, uint32_t pos0, uint32_t n_tok) {
    SET_DEV();
    prof_begin();
    k_rope_qwen_1d<<<dim3(n_head, n_tok), 32u, 0, g.stream>>>(
        x, n_head, head_dim, pos0, n_tok, g.capturing ? g.d_step : NULL);
    CHK(cudaGetLastError());
    prof_end(P_ATTN);
    return 1;
}

extern "C" int p36_cu_rope_qwen_mrope(float *x, uint32_t n_head, uint32_t head_dim,
                                      const uint32_t *host_mpos, uint32_t n_tok) {
    SET_DEV();
    const uint32_t *mpos_d = cu_upload_mpos(host_mpos, n_tok);
    if (!mpos_d) return 0;
    prof_begin();
    k_rope_qwen_mrope<<<dim3(n_head, n_tok), 32u, 0, g.stream>>>(x, mpos_d, n_head, head_dim, n_tok);
    CHK(cudaGetLastError());
    prof_end(P_ATTN);
    return 1;
}

extern "C" int p36_cu_rms_norm_mrope_qwen(float *dst, const float *src, const float *w,
                                          uint32_t src_stride, uint32_t n_head,
                                          const uint32_t *host_mpos, uint32_t n_tok, float eps) {
    SET_DEV();
    const uint32_t *mpos_d = cu_upload_mpos(host_mpos, n_tok);
    if (!mpos_d) return 0;
    prof_begin();
    k_rms_norm_mrope_qwen<<<dim3(n_head, n_tok), 256u, 0, g.stream>>>(
        dst, src, w, mpos_d, src_stride, n_head, n_tok, eps);
    CHK(cudaGetLastError());
    prof_end(P_ATTN);
    return 1;
}

extern "C" int p36_cu_rms_norm_rope_qwen(float *dst, const float *src, const float *w,
                                         uint32_t src_stride, uint32_t n_head, uint32_t pos0,
                                         uint32_t n_tok, float eps) {
    SET_DEV();
    prof_begin();
    k_rms_norm_rope_qwen<<<dim3(n_head, n_tok), 256u, 0, g.stream>>>(
        dst, src, w, src_stride, n_head, pos0, n_tok, eps, g.capturing ? g.d_step : NULL);
    CHK(cudaGetLastError());
    prof_end(P_ATTN);
    return 1;
}

extern "C" int p36_cu_rms_norm_rope_kv_f16(void *kc, void *vc, const float *k, const float *v, const float *w,
                                           uint32_t src_stride, uint32_t n_head, uint32_t pos0,
                                           uint32_t rope_pos0, uint32_t n_tok, float eps) {
    SET_DEV();
    prof_begin();
    k_rms_norm_rope_kv_f16<<<dim3(n_head, n_tok), 256u, 0, g.stream>>>(
        (half *)kc, (half *)vc, k, v, w, src_stride, n_head, pos0, rope_pos0, n_tok, eps,
        g.capturing ? g.d_step : NULL);
    CHK(cudaGetLastError());
    prof_end(P_ATTN);
    return 1;
}

extern "C" int p36_cu_rms_norm_rope_kv_quant(void *kc, void *vc, const float *k, const float *v, const float *w,
                                             uint32_t src_stride, uint32_t n_head, uint32_t pos0,
                                             uint32_t rope_pos0, uint32_t n_tok, float eps,
                                             uint32_t k_row_bytes, uint32_t v_row_bytes) {
    SET_DEV();
    prof_begin();
    k_rms_norm_rope_kv_quant<<<dim3(n_head, n_tok), 256u, 0, g.stream>>>(
        (uint32_t *)kc, (uint32_t *)vc, k, v, w, src_stride, n_head, pos0, rope_pos0, n_tok, eps,
        k_row_bytes, v_row_bytes, g.capturing ? g.d_step : NULL);
    CHK(cudaGetLastError());
    prof_end(P_ATTN);
    return 1;
}

extern "C" int p36_cu_kv_store_f16(void *kc, void *vc, const float *k, const float *v,
                                   uint32_t k_row, uint32_t v_row, uint32_t pos0, uint32_t n_tok) {
    SET_DEV();
    prof_begin();
    uint32_t mrow = k_row > v_row ? k_row : v_row;
    k_kv_store_f16<<<dim3((mrow + 255u) / 256u, n_tok), 256u, 0, g.stream>>>(
        (half *)kc, (half *)vc, k, v, k_row, v_row, pos0, n_tok, g.capturing ? g.d_step : NULL);
    CHK(cudaGetLastError());
    prof_end(P_ATTN);
    return 1;
}

extern "C" int p36_cu_kv_store_quant(void *cache, const float *src, uint32_t row_elems,
                                     uint32_t cache_row_bytes, uint32_t pos0, uint32_t n_tok, uint32_t qtype) {
    SET_DEV();
    prof_begin();
    k_kv_store_quant<<<dim3(row_elems >> 5u, n_tok), 32u, 0, g.stream>>>(
        (uint8_t *)cache, src, row_elems, cache_row_bytes, pos0, n_tok, qtype, g.capturing ? g.d_step : NULL);
    CHK(cudaGetLastError());
    prof_end(P_ATTN);
    return 1;
}

extern "C" int p36_cu_qsa_pool_qrope(float *q_out, float *kraw_tail, uint32_t *kpool_q8, float *kpool_sc,
                                     const float *q_in, const float *k_in,
                                     const float *q_norm, const float *k_norm, const uint32_t *mpos,
                                     uint32_t pos0, uint32_t n_tok, uint32_t q_stride, uint32_t k_stride,
                                     uint32_t k_off, uint32_t do_q, float eps, uint32_t mode,
                                     uint32_t rope_pos0, const uint32_t pre[9]) {
    SET_DEV();
    const uint32_t *mpos_d = NULL;
    if (mode == 2u && mpos) {
        mpos_d = cu_upload_mpos(mpos, n_tok);
        if (!mpos_d) return 0;
    }
    prof_begin();
    uint32_t b0 = pos0 >> 2u, b_end = (pos0 + n_tok) >> 2u, n_new = b_end - b0;
    uint32_t n_pool_wgs = g.capturing ? ((n_tok + 3u) >> 2u) : (n_new > 0u ? n_new : 1u);
    if (n_pool_wgs == 0u) n_pool_wgs = 1u;
    uint32_t n_q_wgs = do_q ? (n_tok * 4u) : 0u;
    QsaPoolPre pre_s = {};
    if (pre) memcpy(pre_s.pre, pre, sizeof(pre_s.pre));
    k_qsa_pool_qrope<<<n_pool_wgs + n_q_wgs, 128u, 0, g.stream>>>(
        q_out, kraw_tail, kpool_q8, kpool_sc, q_in, k_in, q_norm, k_norm, mpos_d,
        pos0, n_tok, q_stride, k_stride, k_off, do_q, eps, mode, rope_pos0, pre_s,
        n_pool_wgs, g.capturing ? g.d_step : NULL);
    CHK(cudaGetLastError());
    prof_end(P_QSA);
    return 1;
}

extern "C" int p36_cu_qsa_select_blocks(float *scores_buf, uint32_t *sel_blk, const float *idx_q,
                                        const uint32_t *kpool_q8, const float *kpool_sc,
                                        uint32_t pos0, uint32_t n_tok, uint32_t max_blocks) {
    SET_DEV();
    prof_begin();
    const uint32_t batch_cap = 64u;
    const p36_cu_step_args *st = g.capturing ? g.d_step : NULL;
    for (uint32_t t0 = 0u; t0 < n_tok; t0 += batch_cap) {
        uint32_t bm_tot = (n_tok - t0 < batch_cap) ? (n_tok - t0) : batch_cap;
        uint32_t n_blk = (pos0 + t0 + bm_tot) >> 2u;
        if (n_blk > 512u) {
            uint32_t n_blk_grid = st ? ((n_blk + 255u) & ~255u) : n_blk;
            if (bm_tot >= 4u) {
                k_qsa_score<8><<<dim3((n_blk_grid + 3u) >> 2u, (bm_tot + 7u) >> 3u), 128u, 0, g.stream>>>(
                    (const float4 *)idx_q, kpool_q8, kpool_sc, scores_buf, pos0, t0, bm_tot, n_blk, max_blocks, st);
            } else {
                k_qsa_score<1><<<dim3((n_blk_grid + 3u) >> 2u, bm_tot), 128u, 0, g.stream>>>(
                    (const float4 *)idx_q, kpool_q8, kpool_sc, scores_buf, pos0, t0, bm_tot, n_blk, max_blocks, st);
            }
            CHK(cudaGetLastError());
        }
        k_qsa_topk<<<bm_tot, 256u, 0, g.stream>>>(scores_buf, sel_blk, pos0, t0, bm_tot, max_blocks, st);
        CHK(cudaGetLastError());
    }
    prof_end(P_QSA);
    return 1;
}

extern "C" int p36_cu_qsa_attn(float *attn_out, const float *attn_q, const float *attn_qg,
                               const void *k_cache, const void *v_cache, const uint32_t *sel_blk,
                               uint32_t pos0, uint32_t n_tok, uint32_t n_head, uint32_t n_head_kv,
                               uint32_t head_dim, uint32_t k_type, uint32_t v_type,
                               uint32_t k_row_bytes, uint32_t v_row_bytes, uint32_t split_k, int paged) {
    if (head_dim != 256u || n_head != n_head_kv * 8u) return 0;
    SET_DEV();
    prof_begin();
    const p36_cu_step_args *st = g.capturing ? g.d_step : NULL;
    const uint32_t qg_stride = n_head * head_dim * 2u;
    const uint32_t split_tok_cap = 16u;
    if (n_tok == 1u || (split_k && n_tok <= split_tok_cap)) {
        const uint32_t n_spans = 16u;
        const uint32_t span_keys = (((2051u + n_spans - 1u) / n_spans) + 3u) & ~3u;
        const uint64_t need = (uint64_t)split_tok_cap * n_head * n_spans * (head_dim + 2u) * sizeof(float);
        if (!ensure_bytes((void **)&g.attn_part, &g.attn_part_bytes, need)) return 0;
        if (paged)
            k_attn_gqa8<true, true, true><<<dim3(n_head_kv, n_tok, n_spans), 256u, 0, g.stream>>>(
                g.attn_part, attn_q, attn_qg, (const uint32_t *)k_cache, (const uint32_t *)v_cache,
                sel_blk, NULL, pos0, n_tok, n_head, n_head_kv, qg_stride, n_spans, span_keys,
                k_type, v_type, k_row_bytes, v_row_bytes, 0, st);
        else
            k_attn_gqa8<true, true, false><<<dim3(n_head_kv, n_tok, n_spans), 256u, 0, g.stream>>>(
                g.attn_part, attn_q, attn_qg, (const uint32_t *)k_cache, (const uint32_t *)v_cache,
                sel_blk, NULL, pos0, n_tok, n_head, n_head_kv, qg_stride, n_spans, span_keys,
                k_type, v_type, k_row_bytes, v_row_bytes, 0, st);
        uint32_t p_last = pos0 + n_tok - 1u;
        uint32_t n_full = (p_last + 1u) >> 2u;
        uint32_t n_sel = n_full < 512u ? n_full : 512u;
        uint32_t n_sel_tok = (n_sel << 2u) + ((p_last + 1u) & 3u);
        k_attn_combine<<<dim3(n_head, n_tok), 256u, 0, g.stream>>>(
            g.attn_part, attn_qg, NULL, attn_out, pos0, n_head, head_dim, n_spans,
            qg_stride, st ? 0xFFFFFFFEu : (n_sel_tok << 1u), span_keys, st);
    } else {
        if (paged)
            k_attn_gqa8<true, false, true><<<dim3(n_head_kv, n_tok), 256u, 0, g.stream>>>(
                attn_out, attn_q, attn_qg, (const uint32_t *)k_cache, (const uint32_t *)v_cache,
                sel_blk, NULL, pos0, n_tok, n_head, n_head_kv, qg_stride, 1u, 0u,
                k_type, v_type, k_row_bytes, v_row_bytes, 0, st);
        else
            k_attn_gqa8<true, false, false><<<dim3(n_head_kv, n_tok), 256u, 0, g.stream>>>(
                attn_out, attn_q, attn_qg, (const uint32_t *)k_cache, (const uint32_t *)v_cache,
                sel_blk, NULL, pos0, n_tok, n_head, n_head_kv, qg_stride, 1u, 0u,
                k_type, v_type, k_row_bytes, v_row_bytes, 0, st);
    }
    CHK(cudaGetLastError());
    prof_end(P_QSA);
    return 1;
}

extern "C" int p36_cu_attn_dense(float *attn_out, const float *attn_q, const float *attn_qg,
                                 const void *k_cache, const void *v_cache, const float *sinks,
                                 uint32_t pos0, uint32_t n_tok, uint32_t n_head, uint32_t n_head_kv,
                                 uint32_t head_dim, uint32_t k_type, uint32_t v_type,
                                 uint32_t k_row_bytes, uint32_t v_row_bytes, int bidir) {
    if (head_dim != 256u || n_head != n_head_kv * 8u) return 0;
    SET_DEV();
    prof_begin();
    const p36_cu_step_args *st = g.capturing ? g.d_step : NULL;
    const uint32_t qg_stride = n_head * head_dim * 2u;
    const uint32_t kv_max = pos0 + n_tok;
    if (n_tok <= 16u && kv_max >= 64u) {
        const uint32_t n_spans = (kv_max >= 512u) ? 16u : 8u;
        const uint32_t span_keys = (((kv_max + n_spans - 1u) / n_spans) + 3u) & ~3u;
        const uint64_t need = (uint64_t)n_tok * n_head * n_spans * (head_dim + 2u) * sizeof(float);
        if (!ensure_bytes((void **)&g.attn_part, &g.attn_part_bytes, need)) return 0;
        k_attn_gqa8<false, true, false><<<dim3(n_head_kv, n_tok, n_spans), 256u, 0, g.stream>>>(
            g.attn_part, attn_q, attn_qg, (const uint32_t *)k_cache, (const uint32_t *)v_cache,
            NULL, sinks, pos0, n_tok, n_head, n_head_kv, qg_stride, n_spans, span_keys,
            k_type, v_type, k_row_bytes, v_row_bytes, bidir, st);
        uint32_t has_sinks = (sinks ? 1u : 0u) | (bidir ? (kv_max << 1u) : 0u);
        k_attn_combine<<<dim3(n_head, n_tok), 256u, 0, g.stream>>>(
            g.attn_part, attn_qg, sinks, attn_out, pos0, n_head, head_dim, n_spans,
            qg_stride, has_sinks, span_keys, st);
    } else {
        k_attn_gqa8<false, false, false><<<dim3(n_head_kv, n_tok), 256u, 0, g.stream>>>(
            attn_out, attn_q, attn_qg, (const uint32_t *)k_cache, (const uint32_t *)v_cache,
            NULL, sinks, pos0, n_tok, n_head, n_head_kv, qg_stride, 1u, 0u,
            k_type, v_type, k_row_bytes, v_row_bytes, bidir, st);
    }
    CHK(cudaGetLastError());
    prof_end(P_ATTN);
    return 1;
}

extern "C" int p36_cu_graphs_enabled(void) {
    if (!g.ready || !g.graphs_en) return 0;
    if (prof.on < 0) {
        const char *e = getenv("P36_CUDA_PROF");
        prof.on = (e && e[0] && e[0] != '0') ? 1 : 0;
    }
    return prof.on == 0 ? 1 : 0;
}

extern "C" void p36_cu_graph_invalidate(void) {
    if (!g.ready) return;
    cudaSetDevice(g.dev);
    cudaStreamSynchronize(g.stream);
    cu_graph_clear_all();
}

extern "C" int p36_cu_graph_try_launch(const p36_cu_graph_key *key, const p36_cu_step_args *step) {
    if (!p36_cu_graphs_enabled() || !key || !step || g.capturing) return 0;
    SET_DEV();
    for (int i = 0; i < CU_GRAPH_CACHE_CAP; i++) {
        if (g.graphs[i].used && g.graphs[i].key.key_hi == key->key_hi &&
            g.graphs[i].key.key_lo == key->key_lo) {
            memcpy(g.h_step, step, sizeof(*step));
            CHK(cudaMemcpyAsync(g.d_step, g.h_step, sizeof(*step), cudaMemcpyHostToDevice, g.stream));
            CHK(cudaGraphLaunch(g.graphs[i].exec, g.stream));
            g.graphs[i].lru = ++g.graph_clock;
            return 1;
        }
    }
    return 0;
}

extern "C" int p36_cu_graph_begin_capture(const p36_cu_step_args *step, uint32_t n_tok) {
    if (!p36_cu_graphs_enabled() || !step || g.capturing || n_tok == 0u || n_tok > 15u) return 0;
    SET_DEV();
    /* Pre-allocate scratch buffers so no cudaMalloc/cudaFree ever triggers inside stream capture. */
    if (!ensure_half(&g.x16, &g.x16_n, 16ull * 16384ull)) return 0;
    if (!ensure_bytes((void **)&g.moe, &g.moe_bytes, 4ull << 20)) return 0;
    if (!ensure_bytes((void **)&g.attn_part, &g.attn_part_bytes, 16ull * 16ull * 16ull * 258ull * sizeof(float))) return 0;
    memcpy(g.h_step, step, sizeof(*step));
    CHK(cudaMemcpyAsync(g.d_step, g.h_step, sizeof(*step), cudaMemcpyHostToDevice, g.stream));
    cudaError_t err = cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeThreadLocal);
    if (err != cudaSuccess) {
        fprintf(stderr, "p36-cuda: cudaStreamBeginCapture failed: %s\n", cudaGetErrorString(err));
        return 0;
    }
    g.capturing = 1;
    return 1;
}

extern "C" int p36_cu_graph_end_capture(const p36_cu_graph_key *key, int abort_capture) {
    if (!g.capturing) return 0;
    SET_DEV();
    g.capturing = 0;
    cudaGraph_t graph = NULL;
    cudaError_t err = cudaStreamEndCapture(g.stream, &graph);
    if (err != cudaSuccess || !graph || abort_capture || !key) {
        if (graph) cudaGraphDestroy(graph);
        return 0;
    }
    cudaGraphExec_t exec = NULL;
    err = cudaGraphInstantiate(&exec, graph, NULL, NULL, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess || !exec) {
        fprintf(stderr, "p36-cuda: cudaGraphInstantiate failed: %s\n", cudaGetErrorString(err));
        return 0;
    }
    /* Evict LRU slot if full */
    int dst = -1;
    for (int i = 0; i < CU_GRAPH_CACHE_CAP; i++) {
        if (!g.graphs[i].used) { dst = i; break; }
    }
    if (dst < 0) {
        dst = 0;
        for (int i = 1; i < CU_GRAPH_CACHE_CAP; i++) {
            if (g.graphs[i].lru < g.graphs[dst].lru) dst = i;
        }
        if (g.graphs[dst].exec) cudaGraphExecDestroy(g.graphs[dst].exec);
    }
    g.graphs[dst].key = *key;
    g.graphs[dst].exec = exec;
    g.graphs[dst].lru = ++g.graph_clock;
    g.graphs[dst].used = 1;
    /* Execute the newly captured graph for this step */
    CHK(cudaGraphLaunch(exec, g.stream));
    return 1;
}
