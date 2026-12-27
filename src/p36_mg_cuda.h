#ifndef P36_MG_CUDA_H
#define P36_MG_CUDA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct p36_mg_cuda_ctx p36_mg_cuda_ctx;

enum {
    P36_MG_PROJ_Q = 0,
    P36_MG_PROJ_K = 1,
    P36_MG_PROJ_V = 2,
    P36_MG_PROJ_AGATE = 3,
    P36_MG_PROJ_O = 4,
    P36_MG_PROJ_MGATE = 5,
    P36_MG_PROJ_MUP = 6,
    P36_MG_PROJ_MDOWN = 7,
};

p36_mg_cuda_ctx *p36_mg_cuda_create(int device_id, uint32_t stage_lo, uint32_t stage_hi,
                                    uint32_t max_ctx, uint32_t max_chunk,
                                    uint32_t n_layer, uint32_t H, uint32_t I,
                                    uint32_t n_q, uint32_t n_kv, uint32_t head_dim,
                                    uint32_t n_vocab, uint32_t swa_win,
                                    float rms_eps, float post_norm_eps, float qk_scale,
                                    float rope_theta, float out_mult, float softcap);
void p36_mg_cuda_destroy(p36_mg_cuda_ctx *ctx);

int p36_mg_cuda_set_codebooks(p36_mg_cuda_ctx *ctx, const uint32_t *cb_words_256);
int p36_mg_cuda_set_signs(p36_mg_cuda_ctx *ctx, const uint32_t *signs, uint32_t n_words);
int p36_mg_cuda_set_output_norm(p36_mg_cuda_ctx *ctx, const float *w, uint32_t H);
int p36_mg_cuda_set_layer_norms(p36_mg_cuda_ctx *ctx, uint32_t il,
                                const float *in_norm, const float *post_attn,
                                const float *pre_ffn, const float *post_ffn);
int32_t p36_mg_cuda_register_dense(p36_mg_cuda_ctx *ctx, const void *data, uint64_t bytes,
                                   uint32_t codec_id, uint32_t N, uint32_t K,
                                   uint32_t hi_off_w, uint32_t sc_off_w,
                                   uint32_t lpr, uint32_t signs_off, int rotate);
int p36_mg_cuda_bind_layer_proj(p36_mg_cuda_ctx *ctx, uint32_t il, int slot, int32_t dense_id);
int p36_mg_cuda_bind_lm_head(p36_mg_cuda_ctx *ctx, int32_t hot_id, int32_t cold_id,
                             const uint32_t *perm, uint32_t V);
void p36_mg_cuda_reset_kv(p36_mg_cuda_ctx *ctx);
int p36_mg_cuda_forward(p36_mg_cuda_ctx *ctx,
                        const uint16_t *emb_table_bf16, const int *tokens,
                        uint32_t n_tok, uint32_t pos0,
                        const float *h_in, float *h_out,
                        int compute_logits, int32_t *top1_id_out, float *logits_out,
                        char *err, size_t errlen);

#ifdef __cplusplus
}
#endif

#endif /* P36_MG_CUDA_H */
