#ifndef P36_VIS_ATTN_TILED_H
#define P36_VIS_ATTN_TILED_H
/* Card #274: host-side helpers for vulkan/vision_attention_tiled.comp. Pure functions (no Vulkan, no engine), unit test
 * tests/test_vis_attn_tiled.c (make check).
 *
 * The shader addresses element (part p in {Q,K,V}, head h, row r, dim d) as
 *     qkv[p * part_stride + h * head_stride + r * row_stride + d]
 * and writes out[r * out_row_stride + h * head_dim + d]. All values are in floats and must be multiples of 4. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define P36_VIS_ATTN_TILE_Q 32u                      /* query rows per workgroup (BQ in the shader) */
#define P36_VIS_ATTN_CHUNK_PAIRS_DEFAULT (32u << 20) /* query rows x key rows per queue submit, all heads */

typedef struct {
    uint32_t rows;
    uint32_t n_heads;
    float scale;
    uint32_t row0;
    uint32_t row_stride;
    uint32_t part_stride;
    uint32_t head_stride;
    uint32_t out_row_stride;
} p36_vis_attn_push;   /* 32 bytes, matches the shader push block */

/* Row-major interleaved [rows, 3, n_heads, head_dim]: what the Qwen3-VL/Qwen4 path and the generic GPU path produce. */
static inline p36_vis_attn_push p36_vis_attn_push_rowmajor(uint32_t rows, uint32_t n_heads, uint32_t head_dim, float scale) {
    const uint32_t embd = n_heads * head_dim;
    p36_vis_attn_push p = { rows, n_heads, scale, 0u, 3u * embd, embd, head_dim, embd };
    return p;
}

/* Head-major [3, n_heads, rows, head_dim]: what vision_ops op 5 produces for the Inkling hd64 path. */
static inline p36_vis_attn_push p36_vis_attn_push_headmajor(uint32_t rows, uint32_t n_heads, uint32_t head_dim, float scale) {
    p36_vis_attn_push p = { rows, n_heads, scale, 0u, head_dim, n_heads * rows * head_dim, rows * head_dim, n_heads * head_dim };
    return p;
}

/* 1 when every stride and head_dim is a multiple of 4 (the shader reads vec4). */
static inline int p36_vis_attn_push_valid(const p36_vis_attn_push *p, uint32_t head_dim) {
    return p->rows > 0u && p->n_heads > 0u && head_dim > 0u && (head_dim & 3u) == 0u && (p->row_stride & 3u) == 0u &&
           (p->part_stride & 3u) == 0u && (p->head_stride & 3u) == 0u && (p->out_row_stride & 3u) == 0u;
}

/* Query rows per submit. The whole job in one submit when rows^2 <= budget, otherwise a multiple of the 32-row tile so
 * chunks never overlap a workgroup, and at least one tile. budget 0 = default. */
static inline uint32_t p36_vis_attn_chunk_rows(uint32_t rows, uint64_t budget_pairs) {
    if (!budget_pairs) budget_pairs = P36_VIS_ATTN_CHUNK_PAIRS_DEFAULT;
    if (rows == 0u || (uint64_t)rows * rows <= budget_pairs) return rows;
    uint64_t c = budget_pairs / rows;
    c -= c % P36_VIS_ATTN_TILE_Q;
    if (c < P36_VIS_ATTN_TILE_Q) c = P36_VIS_ATTN_TILE_Q;
    return c >= rows ? rows : (uint32_t)c;
}

/* Env switch: unset or empty = default_on, "0" = off, anything else = on. */
static inline int p36_vis_attn_env_flag(const char *v, int default_on) {
    if (!v || !v[0]) return default_on;
    return strcmp(v, "0") != 0;
}

static inline uint64_t p36_vis_attn_env_budget(const char *v) {
    if (!v || !v[0]) return 0u;
    char *end = NULL;
    unsigned long long x = strtoull(v, &end, 10);
    return (end && *end == '\0') ? (uint64_t)x : 0u;
}
#endif
