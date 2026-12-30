/* The parts of a QFN layer on Vulkan (Qwen3.8-Flash-Next): four-stream mixer, n-gram block, delta net, sparse attention, experts, head.
 * src/exp/qfn/qfn_kernels_vk.inc. Only with make P36_EXPERIMENTAL_POOL=1.
 *
 * Every call returns 1, or 0 with a message on stderr. A size, a type or a GPU that the kernels do not fit is refused before anything
 * is written: there is no slow path. A call that fails later (out of memory, lost device) can leave states and caches half written,
 * start the session again then.
 *
 * All calls record work and return. The GPU runs it in the order of the calls. Buffers are f32 rows, one row per token, if nothing
 * else is said. A buffer may be larger than needed. "in place" is said where it is allowed, otherwise outputs and inputs must not
 * overlap. The calls share one scratch buffer, 0.18 MB per token of the longest step, 93 MB for 512. The attention has the scores on top
 * (p36x_qfn_attention), and the experts 0.14 MB per token.
 * Steps of 1 to 512 tokens. One caller at a time, as for all of p36_gpu.h. */
#ifndef P36_QFN_KERNELS_H
#define P36_QFN_KERNELS_H

#include <stdbool.h>
#include <stdint.h>

#include "p36_gpu.h"
#include "exp/qfn/p36_qfn_experts.h"

enum {
    P36X_EMBD = 2560, P36X_STREAMS = 4, P36X_RES = P36X_STREAMS * P36X_EMBD,      /* residual: 4 streams of 2560, stream by stream */
    P36X_LOW = 320, P36X_SHARED = 640,
    P36X_CONV = 10240, P36X_INNER = 6144, P36X_DELTA_HEADS = 48,
    P36X_HEADS = 24, P36X_KV_ROW = 512, P36X_KV_ROW_Q8 = 544,                    /* 2 heads of 256 for K and for V, as Q8_0 */
    P36X_NGRAM_BACK = 9,                                                         /* rows the conv of the n-gram block looks back */
    P36X_MAX_STEP = 512
};

/* A matrix in the mapped file. out rows of in weights each. The kernels keep a copy on the GPU, found again by the pointer. */
typedef struct {
    const uint8_t *data;
    uint32_t type, in, out;         /* type: ggml number, as in the file */
} p36x_weight;

/* The same rows twice: the products with K-quant weights read fp16 rows and sum in f32, all other kernels read f32.
 * f32: rows x width x 4 bytes. f16: half of it. */
typedef struct {
    p36_gpu_tensor *f32, *f16;
} p36x_vec;

/* Checks the GPU and makes the kernels ready. The other calls do it on their own, but a loader wants to know before it reads weights. */
int p36x_qfn_ready(void);

/* out[t] = w * x[t]. Q5_K, Q6_K, Q8_0, BF16, F32. x.f16 is needed for the K-quants only, x.f32 for the others only. */
int p36x_qfn_matmul(p36_gpu_tensor *out, const p36x_weight *w, const p36x_vec *x, uint32_t n_tok);

/* ---- four streams ---- */

/* The mixer in front of a block. norm: F32, 4 x 2560. down: Q6_K 10240 -> 320. inject: Q6_K 10240 -> 4. up: Q8_0 320 -> 10240. */
typedef struct {
    const float *norm;
    p36x_weight down, inject, up;
} p36x_mixer;

/* residual += block * gate(inject), and then the input of the next block from the residual:
 *   x = norm(residual), cur = mean over the streams of x * sigmoid(up(silu(down(x) / 4))), inject = inject(x) / 4
 * cur: n_tok x 2560, both copies are written. inject: n_tok x 4.
 * residual: n_tok x 10240, in place. block, block_inject: output of the block before and the inject that belongs to it, both NULL when
 * the residual is complete (first layer, start of a stage, behind p36x_qfn_add and p36x_qfn_ngram). block_inject may be the buffer inject. */
int p36x_qfn_mix(const p36x_vec *cur, p36_gpu_tensor *inject, p36_gpu_tensor *residual, const p36_gpu_tensor *block,
                 const p36_gpu_tensor *block_inject, const p36x_mixer *w, uint32_t n_tok);

/* Only the first half: residual += block * gate(inject). For the end of a stage, and in front of p36x_qfn_ngram. */
int p36x_qfn_add(p36_gpu_tensor *residual, const p36_gpu_tensor *block, const p36_gpu_tensor *block_inject, uint32_t n_tok);

/* The logits of the last of n_tok tokens. logits: w->output.out floats. residual, block, block_inject: as for p36x_qfn_mix, all n_tok
 * rows. Only the last row is read, and only its residual is completed: the residual is of no use after this call.
 * down, up: IQ4_NL. output: Q6_K 2560 -> vocabulary. */
typedef struct {
    const float *norm;
    p36x_weight down, up, output;
} p36x_head;
int p36x_qfn_head(p36_gpu_tensor *logits, p36_gpu_tensor *residual, const p36_gpu_tensor *block, const p36_gpu_tensor *block_inject,
                  const p36x_head *w, uint32_t n_tok);

/* The n-gram block in front of a layer. residual: complete, in place. rows: n_tok x 2560, the 16 rows of the table one behind the other.
 * back: P36X_NGRAM_BACK x 10240 floats per session, the oldest first, zero at the start of a text, in place.
 * key: Q6_K 2560 -> 10240. value: Q6_K 2560 -> 2560. norm_*: F32, 10240. conv: F16, 4 per channel. */
typedef struct {
    p36x_weight key, value;
    const float *norm_key, *norm_query, *norm_conv;
    const uint16_t *conv;
} p36x_ngram;
int p36x_qfn_ngram(p36_gpu_tensor *residual, p36_gpu_tensor *back, const p36_gpu_tensor *rows, const p36x_ngram *w, uint32_t n_tok);

/* ---- delta net ---- */

/* qkv: Q5_K 2560 -> 10240. gate: 2560 -> 6144. alpha, beta: 2560 -> 48. out: 6144 -> 2560, all Q5_K.
 * conv: F32, 10240 x 4. a, dt: F32, 48. norm: F32, 128. */
typedef struct {
    p36x_weight qkv, gate, alpha, beta, out;
    const float *conv, *a, *dt, *norm;
} p36x_delta;

/* out: n_tok x 2560. state: 48 x 128 x 128 f32. back: 3 x 10240 f32. Both per session and layer, zero at the start of a text, in place. */
enum { P36X_DELTA_STATE_BYTES = 48 * 128 * 128 * 4, P36X_DELTA_BACK_BYTES = 3 * P36X_CONV * 4 };
int p36x_qfn_delta(p36_gpu_tensor *out, p36_gpu_tensor *state, p36_gpu_tensor *back, const p36x_vec *cur, const p36x_delta *w, uint32_t n_tok);

/* ---- sparse attention ---- */

/* q: Q5_K 2560 -> 12288, query and gate of a head side by side. k, v: 2560 -> 512. out: 6144 -> 2560. Norms: F32, 256.
 * index_q: BF16 2560 -> 512. index_k: BF16 2560 -> 128. Norms: F32, 128. */
typedef struct {
    p36x_weight q, k, v, out, index_q, index_k;
    const float *norm_q, *norm_k, *norm_index_q, *norm_index_k;
} p36x_attention;

/* Per session and layer, for rows tokens, rows a multiple of 4. k, v: Q8_0 rows. index_raw: one row per token. index: one f32 row of 128
 * per 4 tokens. The rows behind the end of the text may hold anything, so a session goes back to an earlier position p by calling with
 * pos0 = p again: the index row of an open group of 4 is made again from index_raw. */
typedef struct {
    p36_gpu_tensor *k, *v, *index_raw, *index;
    uint32_t rows;
} p36x_attention_cache;
enum { P36X_INDEX_RAW_ROW = 144, P36X_INDEX_ROW = 512, P36X_TOP_K = 2048 };
int  p36x_qfn_cache_alloc(p36x_attention_cache *c, uint32_t rows);
void p36x_qfn_cache_free(p36x_attention_cache *c);

/* out: n_tok x 2560. The tokens are at pos0 .. pos0 + n_tok - 1, which must fit the cache. Up to P36X_TOP_K tokens every token reads all
 * tokens in front of it. Behind that it reads the 512 groups of 4 with the best scores, and the open group.
 * Scratch: n_tok x (pos0 + n_tok) / 4 floats for the scores, 67 MB for a step of 512 at 128K. */
int p36x_qfn_attention(p36_gpu_tensor *out, const p36x_attention_cache *c, const p36x_vec *cur, const p36x_attention *w, uint32_t pos0, uint32_t n_tok);

/* ---- experts ---- */

/* router: BF16 2560 -> number of experts. gate, up: Q5_K 2560 -> 640. down: Q8_0 640 -> 2560. scale: F32 2560 -> 1.
 * experts, rotation: p36_qfn_experts.h. */
typedef struct {
    p36x_weight router, gate, up, down, scale;
    const p36x_experts *experts;
    p36x_rotation rotation;
} p36x_ffn;

/* out = the 10 experts with the best router values, weighted with the softmax over the 10, + shared expert * sigmoid(scale). n_tok x 2560. */
int p36x_qfn_ffn(p36_gpu_tensor *out, const p36x_vec *cur, const p36x_ffn *w, uint32_t n_tok);

#endif
