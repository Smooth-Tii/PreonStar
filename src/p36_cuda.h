/* Standalone native CUDA backend for Qwen4 BCQ (build with WITH_CUDA=1; select with --cuda or P36_CUDA_BACKEND=1).
 * Owns its own CUDA stream, cuBLAS handle, VRAM/mapped-pinned allocations, and native CUDA kernels for both decode
 * and Tensor Core prefill. Zero Vulkan init, zero Vulkan<->CUDA semaphore switches.
 * Every call returns 1 on success and 0 on failure. One caller at a time (protected by p36_vk_mu). */
#ifndef P36_CUDA_H
#define P36_CUDA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Lifecycle & memory */
int  p36_cu_init(void);
void p36_cu_close(void);
int  p36_cu_sync(void);
#define P36_CU_FENCES 16
int  p36_cu_fence_record(uint32_t i);
int  p36_cu_fence_wait(uint32_t i);
int  p36_cu_memory_info(uint64_t *free_bytes, uint64_t *total_bytes);
void *p36_cu_alloc_vram(uint64_t bytes, int zero);
int  p36_cu_alloc_mapped(uint64_t bytes, int zero, void **host_ptr, void **dev_ptr);
void p36_cu_free_vram(void *dev_ptr);
void p36_cu_free_mapped(void *host_ptr);
int  p36_cu_memcpy_h2d(void *dst_dev, const void *src_host, uint64_t bytes);
int  p36_cu_memcpy_d2h(void *dst_host, const void *src_dev, uint64_t bytes);
int  p36_cu_memcpy_d2d(void *dst_dev, const void *src_dev, uint64_t bytes);
int  p36_cu_memset_u32(void *dst_dev, uint64_t bytes, uint32_t value);

/* BCQ dense & MoE */
typedef struct {
    const void *w;             /* BCQ dense blob (codes, hi, scales) or raw f16 */
    const void *cb, *signs;    /* codebooks (nf4 first), WHT sign words */
    const uint32_t *perm;      /* optional row->vocab scatter permutation [N] */
    const uint32_t *act;       /* optional active row indices [n_act] (perm_act_m1) */
    const float *x;            /* [M][K] */
    float *out;                /* [M][perm ? ldy : N] */
    uint32_t codec, N, K, M, hi_off_w, sc_off_w, lpr, rotate, signs_off, ldy, n_act;
    int x_cached;              /* previous call prepared same x, M, K, rotate, signs_off */
} p36_cu_dense_args;
int p36_cu_bcq_dense(const p36_cu_dense_args *a);

int p36_cu_bcq_hc_down_lo(const void *w, const float *xn, float *lo, float *inj,
                          uint32_t M, uint32_t sc_off_w);
int p36_cu_bcq_hc_up_mean(const void *w, const float *lo, const float *xn, float *out,
                          uint32_t M, uint32_t sc_off_w);

typedef struct {
    const void *blob, *et;
    const void *cb_gu, *cb_dn, *signs;
    const float *x;
    const uint32_t *ids;
    const float *wts;
    const float *shared_out, *shared_scalar;
    float *out;
    uint32_t M, K, I, top_k, gu_rot, gu_signs_off, dn_rot, dn_signs_off;
} p36_cu_moe_args;
int p36_cu_bcq_moe(const p36_cu_moe_args *a);

/* Generic matmul / norm / activation / routing */
int p36_cu_matmul_f16(float *out, const void *w_f16, const float *x,
                      uint32_t M, uint32_t N, uint32_t K, float scale);
int p36_cu_matmul_f32(float *out, const float *w_f32, const float *x,
                      uint32_t M, uint32_t N, uint32_t K, float scale);
int p36_cu_matmul_bf16(float *out, const void *w_bf16, const float *x,
                       uint32_t M, uint32_t N, uint32_t K, float scale);
/* Vision tower: weights F16 or GGUF Q8_0, VRAM or mapped host memory */
int p36_cu_vision_matmul(float *out, const void *w, const float *x,
                         uint32_t M, uint32_t N, uint32_t K, int q8_0);
int p36_cu_vision_op(uint32_t op, float *a, const float *b, const float *c, const float *d,
                     uint32_t rows, uint32_t width, uint32_t p0, uint32_t p1, float eps);
int p36_cu_vision_attention(float *out, const float *qkv, uint32_t rows,
                            uint32_t n_heads, uint32_t head_dim);
void p36_cu_trim_scratch(void);
int p36_cu_rms_norm(float *out, const float *x, const float *w,
                    uint32_t n, uint32_t rows, float eps);
int p36_cu_swiglu(float *out, const float *gate, const float *up,
                  uint32_t n, float clamp, float weight);
int p36_cu_add(float *out, const float *a, const float *b, uint32_t n);
int p36_cu_router_topk(uint32_t *selected, float *weights, const float *logits,
                       uint32_t n_expert, uint32_t n_used, uint32_t n_tok, float route_scale);
int p36_cu_top2(int32_t *out_ids, const float *logits, uint32_t rows, uint32_t count);

/* Qwen4 HC, PLE, MTP */
int p36_cu_q4_hc_norm(float *out, const float *x, const float *g, uint32_t n_tok, float eps);
int p36_cu_q4_hc_lo(float *lo, float *inject, const float *li, uint32_t ld, uint32_t n_tok);
int p36_cu_q4_hc_mean(float *out, const float *xn, const float *gate, uint32_t n_tok);
int p36_cu_q4_hc_combine(float *x, const float *b, const float *inject, uint32_t n_tok, uint32_t mode);
int p36_cu_q4_hc_combine_norm(float *out, float *x, const float *b, const float *inject,
                              const float *g, uint32_t n_tok, float eps);
int p36_cu_q4_sigmoid_mul(float *y, const float *x, const float *g, uint32_t n);
int p36_cu_q4_ple_gate(const float *key, const float *value, const float *x,
                       const float *nk, const float *nq, const float *nc,
                       float *gated, float *seq, uint32_t n_tok, uint32_t hist, float eps);
int p36_cu_q4_ple_conv(const float *seq, const void *w_bf16, const float *gated, float *x,
                       uint32_t n_tok, uint32_t hist, uint32_t dil);
int p36_cu_q4_mtp_add(float *res_hc, const float *e_proj, uint32_t n_tok, uint32_t D);

/* GDN linear attention */
int p36_cu_recur_conv_silu(float *cache, const float *cur, const float *ker, float *out,
                           uint32_t conv_dim, uint32_t n_taps, uint32_t n_tok);
int p36_cu_delta_gates(float *gb, const float *alpha, const float *beta,
                       const float *dt, const float *a, uint32_t n_heads, uint32_t n_tok);
int p36_cu_delta_qkv_l2(float *q, float *k, float *v, const float *conv,
                        uint32_t n_heads, uint32_t n_groups, uint32_t state_dim,
                        uint32_t conv_stride, uint32_t n_tok, float eps, int group_interleaved);
int p36_cu_delta_net_decode(void *state, const float *q, const float *k, const float *v,
                            const float *gb, float *out, uint32_t n_heads, uint32_t state_dim,
                            uint32_t n_tok, int state_f16);
int p36_cu_recur_norm_gate(float *state, const float *gate, const float *weight,
                           uint32_t width, uint32_t rows, float eps, int use_sigmoid);

/* Full attention & QSA sparse attention */
int p36_cu_copy_rows_f32(float *dst, const float *src, uint32_t src_stride,
                         uint32_t dst_stride, uint32_t src_offset, uint32_t n, uint32_t rows);
int p36_cu_rope_qwen(float *x, uint32_t n_head, uint32_t head_dim, uint32_t pos0, uint32_t n_tok);
int p36_cu_rope_qwen_mrope(float *x, uint32_t n_head, uint32_t head_dim,
                           const uint32_t *host_mpos, uint32_t n_tok);
int p36_cu_rms_norm_rope_qwen(float *dst, const float *src, const float *w,
                              uint32_t src_stride, uint32_t n_head, uint32_t pos0,
                              uint32_t n_tok, float eps);
int p36_cu_rms_norm_mrope_qwen(float *dst, const float *src, const float *w,
                               uint32_t src_stride, uint32_t n_head,
                               const uint32_t *host_mpos, uint32_t n_tok, float eps);
int p36_cu_rms_norm_rope_kv_f16(void *kc, void *vc, const float *k, const float *v, const float *w,
                                uint32_t src_stride, uint32_t n_head, uint32_t pos0,
                                uint32_t rope_pos0, uint32_t n_tok, float eps);
int p36_cu_rms_norm_rope_kv_quant(void *kc, void *vc, const float *k, const float *v, const float *w,
                                  uint32_t src_stride, uint32_t n_head, uint32_t pos0,
                                  uint32_t rope_pos0, uint32_t n_tok, float eps,
                                  uint32_t k_row_bytes, uint32_t v_row_bytes);
int p36_cu_kv_store_f16(void *kc, void *vc, const float *k, const float *v,
                        uint32_t k_row, uint32_t v_row, uint32_t pos0, uint32_t n_tok);
int p36_cu_kv_store_quant(void *cache, const float *src, uint32_t row_elems,
                          uint32_t cache_row_bytes, uint32_t pos0, uint32_t n_tok, uint32_t qtype);
int p36_cu_qsa_pool_qrope(float *q_out, float *kraw_tail, uint32_t *kpool_q8, float *kpool_sc,
                          const float *q_in, const float *k_in,
                          const float *q_norm, const float *k_norm, const uint32_t *mpos,
                          uint32_t pos0, uint32_t n_tok, uint32_t q_stride, uint32_t k_stride,
                          uint32_t k_off, uint32_t do_q, float eps, uint32_t mode,
                          uint32_t rope_pos0, const uint32_t pre[9]);
int p36_cu_qsa_select_blocks(float *scores_buf, uint32_t *sel_blk, const float *idx_q,
                             const uint32_t *kpool_q8, const float *kpool_sc,
                             uint32_t pos0, uint32_t n_tok, uint32_t max_blocks);
int p36_cu_qsa_attn(float *attn_out, const float *attn_q, const float *attn_qg,
                    const void *k_cache, const void *v_cache, const uint32_t *sel_blk,
                    uint32_t pos0, uint32_t n_tok, uint32_t n_head, uint32_t n_head_kv,
                    uint32_t head_dim, uint32_t k_type, uint32_t v_type,
                    uint32_t k_row_bytes, uint32_t v_row_bytes, uint32_t split_k, int paged);
int p36_cu_attn_dense(float *attn_out, const float *attn_q, const float *attn_qg,
                      const void *k_cache, const void *v_cache, const float *sinks,
                      uint32_t pos0, uint32_t n_tok, uint32_t n_head, uint32_t n_head_kv,
                      uint32_t head_dim, uint32_t k_type, uint32_t v_type,
                      uint32_t k_row_bytes, uint32_t v_row_bytes, int bidir);

/* CUDA Graph capture & zero-patching replay for decode / MTP-verify (P36_CUDA_GRAPHS=0 disables). */
typedef struct {
    uint64_t key_hi;
    uint64_t key_lo;
} p36_cu_graph_key;

typedef struct {
    uint32_t pos0;
    uint32_t rope_pos0;
    uint32_t kv_max;          /* pos0 + n_tok */
    uint32_t qsa_n_sel_tok;   /* ((min((pos0+n_tok)>>2, 512)) << 2) + ((pos0+n_tok) & 3) */
    uint32_t dense_span_keys; /* (((kv_max + n_spans - 1) / n_spans) + 3) & ~3 */
    uint32_t pad[3];
} p36_cu_step_args;

int  p36_cu_graphs_enabled(void);
void p36_cu_graph_invalidate(void);
int  p36_cu_graph_try_launch(const p36_cu_graph_key *key, const p36_cu_step_args *step);
int  p36_cu_graph_begin_capture(const p36_cu_step_args *step, uint32_t n_tok);
int  p36_cu_graph_end_capture(const p36_cu_graph_key *key, int abort_capture);

#ifdef __cplusplus
}
#endif
#endif
