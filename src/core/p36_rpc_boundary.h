#ifndef P36_RPC_BOUNDARY_H
#define P36_RPC_BOUNDARY_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#if defined(__F16C__) && defined(__AVX2__)
#include <immintrin.h>
#endif

#define P36_RPC_MAGIC        0x50333652u /* "P36R" */
#define P36_RPC_VERSION      2u
#define P36_RPC_MAX_ROWS     4u
#define P36_RPC_MAX_BLOCKS   4u
#define P36_RPC_MAX_TOK      4096u /* max tokens in one prefill chunk */

#define P36_RPC_DTYPE_FP32   0u
#define P36_RPC_DTYPE_FP16   1u /* optional wire compression, NOT bitwise */

#define P36_RPC_F_RESET      (1u << 0)
#define P36_RPC_F_LOGITS     (1u << 1)
#define P36_RPC_F_ROWS       (1u << 2)
#define P36_RPC_F_MICRO_HALF (1u << 3)
#define P36_RPC_F_PREFILL    (1u << 4) /* one session, n_tok tokens, n_rows == 1 */
#define P36_RPC_F_VERIFY     (1u << 5) /* Qwen4: the PREFILL rows are a speculative verify (snapshot, split-K QSA, all-row logits) */
#define P36_RPC_F_CLOVER     (1u << 6) /* Qwen4: clover preview mode (bidirectional block attention) */

typedef struct {
    uint32_t magic;            /* P36_RPC_MAGIC */
    uint16_t il;               /* target logical layer at cut (e.g. 6 or 6 + n_core*loop_count) */
    int16_t  pass;             /* -1 outside loop core */
    uint8_t  n_rows;           /* decode: 1..4 sessions; prefill: exactly 1 */
    uint8_t  n_blocks;         /* 0..4 active vectors in blocks_normed */
    uint8_t  prelude_n_blocks; /* saved prelude block count */
    uint8_t  dtype;            /* P36_RPC_DTYPE_FP32 or P36_RPC_DTYPE_FP16 */
    uint32_t flags;            /* P36_RPC_F_* */
    uint32_t seq_id;           /* step / micro-batch correlation id */
    uint16_t n_tok;            /* decode: == n_rows; prefill: 1..P36_RPC_MAX_TOK */
    uint16_t reserved;         /* zero on send, ignored on receive */
} p36_rpc_boundary_hdr;

typedef struct {
    uint32_t slot_id;          /* global session slot index */
    uint32_t pos;              /* token position for this row */
} p36_rpc_row_desc;

static inline uint16_t p36_rpc_f32_to_f16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    } else if (exp >= 31) {
        if (((u >> 23) & 0xFFu) != 0xFFu) return (uint16_t)(sign | 0x7C00u);   /* finite overflow encodes as Inf, not NaN */
        return (uint16_t)(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    uint32_t rounded = mant + 0x1000u;
    if (rounded & 0x800000u) { rounded = 0; exp++; }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (rounded >> 13));
}

static inline float p36_rpc_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* Fast buffer FP16 <-> FP32 conversion (AVX2+F16C when available, scalar fallback).
 * p36_rpc_f32_to_f16_clamped_buf clamps finite values to [-65504, +65504] before FP16 conversion so
 * large activations never overflow to +/-Inf and poison downstream RMSNorm. Safe for in-place use
 * when dst_u16 == (uint8_t *)src (ascending order: write offset 2*i <= read offset 4*i). */
static inline void p36_rpc_f32_to_f16_clamped_buf(uint8_t *dst_u16, const float *src, size_t n) {
    size_t i = 0;
#if defined(__F16C__) && defined(__AVX2__)
    const __m256 vlo = _mm256_set1_ps(-65504.0f);
    const __m256 vhi = _mm256_set1_ps(65504.0f);
    for (; i + 8u <= n; i += 8u) {
        __m256 v = _mm256_loadu_ps(src + i);
        /* Put v as 2nd operand so NaN propagates instead of being masked, while finite out-of-range clamps. */
        v = _mm256_max_ps(vlo, v);
        v = _mm256_min_ps(vhi, v);
        __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128((__m128i *)(void *)(dst_u16 + i * 2u), h);
    }
#endif
    uint8_t *dp = dst_u16 + i * 2u;
    for (; i < n; i++, dp += 2u) {
        float x = src[i];
        if (x > 65504.0f) x = 65504.0f;
        else if (x < -65504.0f) x = -65504.0f;
        uint16_t h = p36_rpc_f32_to_f16(x);
        memcpy(dp, &h, 2u);
    }
}

static inline void p36_rpc_f16_to_f32_buf(float *dst, const uint8_t *src_u16, size_t n) {
    size_t i = 0;
#if defined(__F16C__) && defined(__AVX2__)
    for (; i + 8u <= n; i += 8u) {
        __m128i h = _mm_loadu_si128((const __m128i *)(const void *)(src_u16 + i * 2u));
        __m256 v = _mm256_cvtph_ps(h);
        _mm256_storeu_ps(dst + i, v);
    }
#endif
    const uint8_t *sp = src_u16 + i * 2u;
    for (; i < n; i++, sp += 2u) {
        uint16_t h;
        memcpy(&h, sp, 2u);
        dst[i] = p36_rpc_f16_to_f32(h);
    }
}

/* Rows per activation vector: n_tok for a prefill chunk, n_rows for a decode step. */
static inline uint32_t p36_rpc_boundary_vec_rows(const p36_rpc_boundary_hdr *h) {
    return (h->flags & P36_RPC_F_PREFILL) ? (uint32_t)h->n_tok : (uint32_t)h->n_rows;
}

/* Header-only validation. Returns 0 if valid, -1 otherwise (magic is not checked here). */
static inline int p36_rpc_boundary_hdr_check(const p36_rpc_boundary_hdr *h) {
    if (!h) return -1;
    if (h->n_blocks > P36_RPC_MAX_BLOCKS) return -1;
    if (h->dtype != P36_RPC_DTYPE_FP32 && h->dtype != P36_RPC_DTYPE_FP16) return -1;
    if (h->n_tok == 0u || h->n_tok > P36_RPC_MAX_TOK) return -1;
    if (h->flags & P36_RPC_F_PREFILL) {
        if (h->n_rows != 1u) return -1;
    } else {
        if (h->n_rows == 0u || h->n_rows > P36_RPC_MAX_ROWS) return -1;
        if ((uint32_t)h->n_tok != (uint32_t)h->n_rows) return -1;
    }
    return 0;
}

/* Wire size of a message described by h (header, row table, 1 + n_blocks vectors). */
static inline size_t p36_rpc_boundary_bytes_v2(const p36_rpc_boundary_hdr *h, uint32_t dim) {
    size_t elem = (h->dtype == P36_RPC_DTYPE_FP16) ? sizeof(uint16_t) : sizeof(float);
    size_t vecs = (size_t)(1u + h->n_blocks);
    return sizeof(p36_rpc_boundary_hdr)
         + (size_t)h->n_rows * sizeof(p36_rpc_row_desc)
         + vecs * (size_t)p36_rpc_boundary_vec_rows(h) * (size_t)dim * elem;
}

/* Decode-message size (n_tok == n_rows, no PREFILL flag). */
static inline size_t p36_rpc_boundary_bytes(uint32_t n_rows, uint32_t n_blocks,
                                            uint32_t dim, uint8_t dtype) {
    size_t elem = (dtype == P36_RPC_DTYPE_FP16) ? sizeof(uint16_t) : sizeof(float);
    size_t vecs = (size_t)(1u + n_blocks);
    return sizeof(p36_rpc_boundary_hdr)
         + (size_t)n_rows * sizeof(p36_rpc_row_desc)
         + vecs * (size_t)n_rows * (size_t)dim * elem;
}

/* Pack cur [vec_rows, dim] and strided blocks_normed [n_blocks, state_stride]
 * (block b starts at blocks_normed + b * state_stride; state_stride >= vec_rows * dim)
 * into one contiguous wire buffer. Row table holds n_rows descriptors. The caller
 * sets hdr_in->n_tok (== n_rows for decode). Returns 0 on success, -1 on bad args. */
static inline int p36_rpc_boundary_pack(
        void *dst, size_t dst_cap, size_t *out_bytes,
        const p36_rpc_boundary_hdr *hdr_in,
        const p36_rpc_row_desc *rows,
        const float *cur,
        const float *blocks_normed,
        uint32_t state_stride,
        uint32_t dim) {
    if (!dst || !hdr_in || !rows || !cur || dim == 0u) return -1;
    if (p36_rpc_boundary_hdr_check(hdr_in) != 0) return -1;
    size_t vrows = p36_rpc_boundary_vec_rows(hdr_in);
    if (hdr_in->n_blocks > 0u && (!blocks_normed || (size_t)state_stride < vrows * dim)) return -1;

    size_t need = p36_rpc_boundary_bytes_v2(hdr_in, dim);
    if (dst_cap < need) return -1;

    p36_rpc_boundary_hdr hdr = *hdr_in;
    hdr.magic = P36_RPC_MAGIC;
    hdr.reserved = 0u;

    uint8_t *p = (uint8_t *)dst;
    memcpy(p, &hdr, sizeof(hdr));
    p += sizeof(hdr);

    size_t rbytes = (size_t)hdr.n_rows * sizeof(p36_rpc_row_desc);
    memcpy(p, rows, rbytes);
    p += rbytes;

    size_t row_elems = vrows * dim;
    if (hdr.dtype == P36_RPC_DTYPE_FP32) {
        memcpy(p, cur, row_elems * sizeof(float));
        p += row_elems * sizeof(float);
        for (uint32_t b = 0u; b < hdr.n_blocks; b++) {
            const float *src_b = blocks_normed + (size_t)b * state_stride;
            memcpy(p, src_b, row_elems * sizeof(float));
            p += row_elems * sizeof(float);
        }
    } else {
        uint16_t *h = (uint16_t *)p;
        for (size_t i = 0; i < row_elems; i++) *h++ = p36_rpc_f32_to_f16(cur[i]);
        for (uint32_t b = 0u; b < hdr.n_blocks; b++) {
            const float *src_b = blocks_normed + (size_t)b * state_stride;
            for (size_t i = 0; i < row_elems; i++) *h++ = p36_rpc_f32_to_f16(src_b[i]);
        }
    }
    if (out_bytes) *out_bytes = need;
    return 0;
}

/* Same as p36_rpc_boundary_pack, but clamps finite FP32 values to [-65504, +65504] and uses F16C SIMD when FP16. */
static inline int p36_rpc_boundary_pack_clamped(
        void *dst, size_t dst_cap, size_t *out_bytes,
        const p36_rpc_boundary_hdr *hdr_in,
        const p36_rpc_row_desc *rows,
        const float *cur,
        const float *blocks_normed,
        uint32_t state_stride,
        uint32_t dim) {
    if (!dst || !hdr_in || !rows || !cur || dim == 0u) return -1;
    if (p36_rpc_boundary_hdr_check(hdr_in) != 0) return -1;
    size_t vrows = p36_rpc_boundary_vec_rows(hdr_in);
    if (hdr_in->n_blocks > 0u && (!blocks_normed || (size_t)state_stride < vrows * dim)) return -1;

    size_t need = p36_rpc_boundary_bytes_v2(hdr_in, dim);
    if (dst_cap < need) return -1;

    p36_rpc_boundary_hdr hdr = *hdr_in;
    hdr.magic = P36_RPC_MAGIC;
    hdr.reserved = 0u;

    uint8_t *p = (uint8_t *)dst;
    memcpy(p, &hdr, sizeof(hdr));
    p += sizeof(hdr);

    size_t rbytes = (size_t)hdr.n_rows * sizeof(p36_rpc_row_desc);
    memcpy(p, rows, rbytes);
    p += rbytes;

    size_t row_elems = vrows * dim;
    if (hdr.dtype == P36_RPC_DTYPE_FP32) {
        memcpy(p, cur, row_elems * sizeof(float));
        p += row_elems * sizeof(float);
        for (uint32_t b = 0u; b < hdr.n_blocks; b++) {
            const float *src_b = blocks_normed + (size_t)b * state_stride;
            memcpy(p, src_b, row_elems * sizeof(float));
            p += row_elems * sizeof(float);
        }
    } else {
        p36_rpc_f32_to_f16_clamped_buf(p, cur, row_elems);
        p += row_elems * sizeof(uint16_t);
        for (uint32_t b = 0u; b < hdr.n_blocks; b++) {
            const float *src_b = blocks_normed + (size_t)b * state_stride;
            p36_rpc_f32_to_f16_clamped_buf(p, src_b, row_elems);
            p += row_elems * sizeof(uint16_t);
        }
    }
    if (out_bytes) *out_bytes = need;
    return 0;
}

/* Unpack wire buffer into hdr_out, rows_out [n_rows], cur [vec_rows, dim], and strided
 * blocks_normed [n_blocks, state_stride]. Returns 0 on success, -1 on invalid frame. */
static inline int p36_rpc_boundary_unpack(
        const void *src, size_t src_bytes,
        p36_rpc_boundary_hdr *hdr_out,
        p36_rpc_row_desc *rows_out,
        float *cur_out,
        float *blocks_normed_out,
        uint32_t state_stride,
        uint32_t dim) {
    if (!src || src_bytes < sizeof(p36_rpc_boundary_hdr) || !hdr_out || !rows_out || !cur_out || dim == 0u) return -1;
    p36_rpc_boundary_hdr hdr;
    memcpy(&hdr, src, sizeof(hdr));
    if (hdr.magic != P36_RPC_MAGIC) return -1;
    if (p36_rpc_boundary_hdr_check(&hdr) != 0) return -1;
    size_t vrows = p36_rpc_boundary_vec_rows(&hdr);
    if (hdr.n_blocks > 0u && (!blocks_normed_out || (size_t)state_stride < vrows * dim)) return -1;

    size_t need = p36_rpc_boundary_bytes_v2(&hdr, dim);
    if (src_bytes != need) return -1;

    const uint8_t *p = (const uint8_t *)src + sizeof(hdr);
    size_t rbytes = (size_t)hdr.n_rows * sizeof(p36_rpc_row_desc);
    memcpy(rows_out, p, rbytes);
    p += rbytes;

    size_t row_elems = vrows * dim;
    if (hdr.dtype == P36_RPC_DTYPE_FP32) {
        memcpy(cur_out, p, row_elems * sizeof(float));
        p += row_elems * sizeof(float);
        for (uint32_t b = 0u; b < hdr.n_blocks; b++) {
            float *dst_b = blocks_normed_out + (size_t)b * state_stride;
            memcpy(dst_b, p, row_elems * sizeof(float));
            p += row_elems * sizeof(float);
        }
    } else {
        p36_rpc_f16_to_f32_buf(cur_out, p, row_elems);
        p += row_elems * sizeof(uint16_t);
        for (uint32_t b = 0u; b < hdr.n_blocks; b++) {
            float *dst_b = blocks_normed_out + (size_t)b * state_stride;
            p36_rpc_f16_to_f32_buf(dst_b, p, row_elems);
            p += row_elems * sizeof(uint16_t);
        }
    }
    *hdr_out = hdr;
    return 0;
}

/* Bounds-checked unpack for UNTRUSTED input (anything that came off the network). The caller states how much
 * room it has, and nothing is written unless the header's payload fits: rows_cap descriptors, cur_cap_floats
 * floats for `cur`, blocks_cap_floats floats for the strided blocks. Use this, not p36_rpc_boundary_unpack,
 * wherever the header is not trusted. Returns 0 or -1. */
static inline int p36_rpc_boundary_unpack_cap(
        const void *src, size_t src_bytes,
        p36_rpc_boundary_hdr *hdr_out,
        p36_rpc_row_desc *rows_out, uint32_t rows_cap,
        float *cur_out, size_t cur_cap_floats,
        float *blocks_normed_out, size_t blocks_cap_floats,
        uint32_t state_stride, uint32_t dim) {
    if (!src || src_bytes < sizeof(p36_rpc_boundary_hdr) || !hdr_out || !rows_out || !cur_out || dim == 0u) return -1;
    p36_rpc_boundary_hdr h;
    memcpy(&h, src, sizeof(h));
    if (h.magic != P36_RPC_MAGIC || p36_rpc_boundary_hdr_check(&h) != 0) return -1;
    if (h.n_rows > rows_cap) return -1;
    const size_t vrows = (size_t)p36_rpc_boundary_vec_rows(&h);
    const size_t vec_floats = vrows * (size_t)dim;
    if (vec_floats / (size_t)dim != vrows || vec_floats > cur_cap_floats) return -1;
    if (h.n_blocks > 0u) {
        if (!blocks_normed_out || (size_t)state_stride < vec_floats) return -1;
        if ((size_t)(h.n_blocks - 1u) * (size_t)state_stride + vec_floats > blocks_cap_floats) return -1;
    }
    return p36_rpc_boundary_unpack(src, src_bytes, hdr_out, rows_out, cur_out, blocks_normed_out, state_stride, dim);
}

#endif
