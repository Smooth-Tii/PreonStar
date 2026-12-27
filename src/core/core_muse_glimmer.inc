/* Muse-Glimmer-1.5-30B BCQ runtime (52-layer dense SwiGLU + 3x SWA-2048 RoPE / 1x global NoPE +
 * gated attention + weightless QK-RMSNorm + 4 pre-added CenteredRMSNorms + logit mult/softcap).
 * Supports single-node (1x BC-250) and stage-sliced [stage_lo, stage_hi) distributed execution. */

#ifdef P36_HAVE_CUDA
#include "p36_mg_cuda.h"
#endif

#define P36_MG_MAX_LAYERS 64u
/* Rows of the sliding-window KV ring. A prefill chunk stores all of its rows before the attention reads, so a ring of
 * exactly `win` rows lets the first rows of a chunk read future tokens once the ring is full. The second window also
 * keeps the rows that p36_session_truncate needs. */
#define P36_MG_SWA_RING(win) ((win) * 2u)
static uint32_t g_p36_mg_stage_lo = 0u;
static uint32_t g_p36_mg_stage_hi = 0u;

typedef struct {
    const p36_tensor *in_norm;
    const p36_tensor *post_attn_norm;
    const p36_tensor *pre_ffn_norm;
    const p36_tensor *post_ffn_norm;
    const p36_tensor *attn_q;
    const p36_tensor *attn_k;
    const p36_tensor *attn_v;
    const p36_tensor *attn_gate;
    const p36_tensor *attn_o;
    const p36_tensor *mlp_gate;
    const p36_tensor *mlp_up;
    const p36_tensor *mlp_down;
    bool is_swa;
    float rope_theta;
} p36_mg_layer_weights;

typedef struct {
    uint32_t n_layer;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_head_dim;
    uint32_t n_vocab;
    uint32_t swa_win;
    uint32_t stage_lo;
    uint32_t stage_hi;
    float rms_eps;
    float post_norm_eps;
    float qk_scale;
    float rope_theta;
    float output_multiplier;
    float softcap;
    p36_tensor *token_embd;
    p36_tensor *output_norm;
    p36_tensor *output;
    void *cuda_ctx;
    p36_mg_layer_weights layer[P36_MG_MAX_LAYERS];
} p36_mg_weights;

static uint64_t p36_mg_kv_row_bytes(void) {
    return (uint64_t)P36_N_HEAD_KV * P36_N_HEAD_DIM * sizeof(uint16_t);
}

/* KV rows of layer il in a session payload of `rows` tokens. */
static uint32_t p36_mg_payload_rows(uint32_t il, uint32_t rows) {
    const uint32_t ring = P36_MG_SWA_RING(2048u);
    return (il % 4u) != 3u && rows > ring ? ring : rows;
}

#ifndef P36_NO_GPU
typedef struct {
    uint32_t cap;
    p36_gpu_tensor *embed_stage; /* host-visible [cap, H] when cap > 1 */
    p36_gpu_tensor *h;           /* [cap, H] */
    p36_gpu_tensor *norm;        /* [cap, H] */
    p36_gpu_tensor *q;           /* [cap, Q] */
    p36_gpu_tensor *k;           /* [cap, KV] */
    p36_gpu_tensor *v;           /* [cap, KV] */
    p36_gpu_tensor *attn_gate;   /* [cap, Q] */
    p36_gpu_tensor *attn_out;    /* [cap, Q] */
    p36_gpu_tensor *proj_out;    /* [cap, H] */
    p36_gpu_tensor *mlp_gate;    /* [cap, I] */
    p36_gpu_tensor *mlp_up;      /* [cap, I] */
    p36_gpu_tensor *mlp_mid;     /* [cap, I] */
} p36_mg_scratch;

typedef struct {
    uint32_t n_layer;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_head_dim;
    uint32_t n_vocab;
    uint32_t swa_win;
    uint32_t prefill_cap;
    uint32_t full_kv_cap;
    uint32_t full_kv_init_cap;
    uint32_t full_kv_limit;
    bool is_swa[P36_MG_MAX_LAYERS];
    p36_gpu_tensor *kv_k[P36_MG_MAX_LAYERS];
    p36_gpu_tensor *kv_v[P36_MG_MAX_LAYERS];
    p36_mg_scratch decode;
    p36_mg_scratch prefill;
} p36_mg_runtime;

static void p36_mg_scratch_free(p36_mg_scratch *sc) {
    if (!sc) return;
    p36_gpu_tensor_free(sc->embed_stage);
    p36_gpu_tensor_free(sc->h);
    p36_gpu_tensor_free(sc->norm);
    p36_gpu_tensor_free(sc->q);
    p36_gpu_tensor_free(sc->k);
    p36_gpu_tensor_free(sc->v);
    p36_gpu_tensor_free(sc->attn_gate);
    p36_gpu_tensor_free(sc->attn_out);
    p36_gpu_tensor_free(sc->proj_out);
    p36_gpu_tensor_free(sc->mlp_gate);
    p36_gpu_tensor_free(sc->mlp_up);
    p36_gpu_tensor_free(sc->mlp_mid);
    memset(sc, 0, sizeof(*sc));
}

static bool p36_mg_scratch_init(p36_mg_scratch *sc, uint32_t cap,
                                uint32_t H, uint32_t Q, uint32_t KV, uint32_t I, bool with_stage) {
    memset(sc, 0, sizeof(*sc));
    sc->cap = cap;
    if (with_stage) sc->embed_stage = p36_gpu_tensor_alloc((uint64_t)cap * H * sizeof(float));
    sc->h         = p36_gpu_tensor_alloc_scratch((uint64_t)cap * H  * sizeof(float));
    sc->norm      = p36_gpu_tensor_alloc_scratch((uint64_t)cap * H  * sizeof(float));
    sc->q         = p36_gpu_tensor_alloc_scratch((uint64_t)cap * Q  * sizeof(float));
    sc->k         = p36_gpu_tensor_alloc_scratch((uint64_t)cap * KV * sizeof(float));
    sc->v         = p36_gpu_tensor_alloc_scratch((uint64_t)cap * KV * sizeof(float));
    sc->attn_gate = p36_gpu_tensor_alloc_scratch((uint64_t)cap * Q  * sizeof(float));
    sc->attn_out  = p36_gpu_tensor_alloc_scratch((uint64_t)cap * Q  * sizeof(float));
    sc->proj_out  = p36_gpu_tensor_alloc_scratch((uint64_t)cap * H  * sizeof(float));
    sc->mlp_gate  = p36_gpu_tensor_alloc_scratch((uint64_t)cap * I  * sizeof(float));
    sc->mlp_up    = p36_gpu_tensor_alloc_scratch((uint64_t)cap * I  * sizeof(float));
    sc->mlp_mid   = p36_gpu_tensor_alloc_scratch((uint64_t)cap * I  * sizeof(float));
    if ((with_stage && !sc->embed_stage) || !sc->h || !sc->norm || !sc->q || !sc->k || !sc->v ||
        !sc->attn_gate || !sc->attn_out || !sc->proj_out || !sc->mlp_gate || !sc->mlp_up || !sc->mlp_mid) {
        p36_mg_scratch_free(sc);
        return false;
    }
    return true;
}

static bool p36_mg_vulkan_runtime_reset(p36_vulkan_runtime *rt) {
    p36_mg_runtime *mg = (p36_mg_runtime *)rt->mg;
    if (!mg) return false;
    rt->inp_q8_valid = false;
    if (mg->prefill.cap != 0u) {
        p36_gpu_synchronize();
        p36_mg_scratch_free(&mg->prefill);
        p36_gpu_trim_scratch();
    }
    if (mg->full_kv_cap > mg->full_kv_init_cap) {
        const uint64_t row_bytes = (uint64_t)mg->n_head_kv * mg->n_head_dim * sizeof(uint16_t);
        const uint64_t kv_bytes = (uint64_t)mg->full_kv_init_cap * row_bytes;
        p36_gpu_synchronize();
        for (uint32_t il = 0; il < mg->n_layer; il++) {
            if (mg->is_swa[il] || !mg->kv_k[il]) continue;
            p36_gpu_tensor_free(mg->kv_k[il]);
            p36_gpu_tensor_free(mg->kv_v[il]);
            mg->kv_k[il] = p36_gpu_tensor_alloc_scratch(kv_bytes);
            mg->kv_v[il] = p36_gpu_tensor_alloc_scratch(kv_bytes);
            if (!mg->kv_k[il] || !mg->kv_v[il]) return false;
        }
        mg->full_kv_cap = mg->full_kv_init_cap;
    }
    return true;
}

static void p36_mg_vulkan_runtime_free(p36_vulkan_runtime *rt) {
    p36_mg_runtime *mg = (p36_mg_runtime *)rt->mg;
    if (mg) {
        for (uint32_t il = 0; il < mg->n_layer; il++) {
            p36_gpu_tensor_free(mg->kv_k[il]);
            p36_gpu_tensor_free(mg->kv_v[il]);
        }
        p36_mg_scratch_free(&mg->decode);
        p36_mg_scratch_free(&mg->prefill);
        free(mg);
        rt->mg = NULL;
    }
    p36_gpu_tensor_free(rt->hidden);
    p36_gpu_tensor_free(rt->embed_stage[0]);
    p36_gpu_tensor_free(rt->embed_stage[1]);
    p36_gpu_tensor_free(rt->norm);
    p36_gpu_tensor_free(rt->last_h);
    p36_gpu_tensor_free(rt->logits);
    p36_gpu_tensor_free(rt->top2[0]);
    p36_gpu_tensor_free(rt->top2[1]);
    p36_gpu_tensor_free(rt->topk8);
    p36_gpu_tensor_free(rt->topk64);
    p36_gpu_tensor_free(rt->minp_pack);
    free(rt);
}

static bool p36_mg_vulkan_runtime_reserve_kv(p36_vulkan_runtime *rt, uint32_t need,
                                             uint32_t limit, uint32_t rows) {
    p36_mg_runtime *mg = (p36_mg_runtime *)rt->mg;
    if (!mg) return false;
    if (need <= mg->full_kv_cap) return true;
    if (need > limit) return false;
    uint32_t new_cap = mg->full_kv_cap ? mg->full_kv_cap : 2048u;
    while (new_cap < need && new_cap < limit) {
        if (new_cap > limit / 2u) { new_cap = limit; break; }
        new_cap <<= 1u;
    }
    if (new_cap > limit) new_cap = limit;
    const uint64_t row_bytes = (uint64_t)mg->n_head_kv * mg->n_head_dim * sizeof(uint16_t);
    const uint64_t new_bytes = (uint64_t)new_cap * row_bytes;
    const uint64_t copy_bytes = (uint64_t)rows * row_bytes;
    p36_gpu_synchronize();
    p36_gpu_trim_scratch();
    for (uint32_t il = 0; il < mg->n_layer; il++) {
        if (mg->is_swa[il] || !mg->kv_k[il]) continue;
        p36_gpu_tensor *nk = p36_gpu_tensor_alloc_scratch(new_bytes);
        p36_gpu_tensor *nv = p36_gpu_tensor_alloc_scratch(new_bytes);
        if (!nk || !nv) {
            p36_gpu_tensor_free(nk);
            p36_gpu_tensor_free(nv);
            return false;
        }
        if (copy_bytes > 0u) {
            if (!p36_gpu_tensor_copy(nk, 0, mg->kv_k[il], 0, copy_bytes) ||
                !p36_gpu_tensor_copy(nv, 0, mg->kv_v[il], 0, copy_bytes)) {
                p36_gpu_tensor_free(nk);
                p36_gpu_tensor_free(nv);
                return false;
            }
            p36_gpu_synchronize();
        }
        p36_gpu_tensor_free(mg->kv_k[il]);
        p36_gpu_tensor_free(mg->kv_v[il]);
        mg->kv_k[il] = nk;
        mg->kv_v[il] = nv;
    }
    mg->full_kv_cap = new_cap;
    return true;
}

static p36_vulkan_runtime *p36_mg_vulkan_runtime_create(int ctx_size, uint32_t prefill_cap) {
    p36_vulkan_runtime *rt = xcalloc(1, sizeof(*rt));
    p36_mg_runtime *mg = xcalloc(1, sizeof(*mg));
    rt->mg = mg;
    if (prefill_cap == 0u || prefill_cap > 256u) prefill_cap = 256u;
    rt->prefill_cap = prefill_cap;

    const uint32_t L  = P36_N_LAYER;
    const uint32_t H  = P36_N_EMBD;
    const uint32_t Q  = P36_N_HEAD * P36_N_HEAD_DIM;
    const uint32_t KV = P36_N_HEAD_KV * P36_N_HEAD_DIM;
    const uint32_t I  = P36_N_FF_EXP;
    const uint32_t V  = P36_N_VOCAB;

    mg->n_layer = L;
    mg->n_embd = H;
    mg->n_ff = I;
    mg->n_head = P36_N_HEAD;
    mg->n_head_kv = P36_N_HEAD_KV;
    mg->n_head_dim = P36_N_HEAD_DIM;
    mg->n_vocab = V;
    mg->swa_win = 2048u;
    mg->prefill_cap = prefill_cap;
    mg->full_kv_limit = (uint32_t)ctx_size;
    mg->full_kv_init_cap = (uint32_t)ctx_size < 4096u ? (uint32_t)ctx_size : 4096u;
    mg->full_kv_cap = mg->full_kv_init_cap;

    rt->embed_stage[0] = p36_gpu_tensor_alloc((uint64_t)H * sizeof(float));
    rt->embed_stage[1] = p36_gpu_tensor_alloc((uint64_t)H * sizeof(float));
    rt->last_h         = p36_gpu_tensor_alloc_scratch((uint64_t)H * sizeof(float));
    rt->logits         = p36_gpu_tensor_alloc((uint64_t)V * sizeof(float));
    rt->top2[0]        = p36_gpu_tensor_alloc(2u * sizeof(uint32_t));
    rt->top2[1]        = p36_gpu_tensor_alloc(2u * sizeof(uint32_t));
    rt->topk8          = p36_gpu_tensor_alloc(16u * sizeof(float));
    rt->topk64         = p36_gpu_tensor_alloc(128u * sizeof(float));
    rt->minp_pack      = p36_gpu_tensor_alloc(((uint64_t)V * 2u + 4u) * sizeof(uint32_t));
    if (!rt->embed_stage[0] || !rt->embed_stage[1] || !rt->last_h ||
        !rt->logits || !rt->top2[0] || !rt->top2[1] || !rt->topk8 || !rt->minp_pack) {
        goto fail;
    }

    if (!p36_mg_scratch_init(&mg->decode, 1u, H, Q, KV, I, false)) goto fail;

    const uint32_t st_lo = g_p36_mg_stage_lo;
    const uint32_t st_hi = (g_p36_mg_stage_hi > st_lo && g_p36_mg_stage_hi <= L) ? g_p36_mg_stage_hi : L;
    const uint64_t row_bytes = (uint64_t)KV * sizeof(uint16_t);
    for (uint32_t il = st_lo; il < st_hi; il++) {
        mg->is_swa[il] = ((il % 4u) != 3u);
        uint32_t cap = mg->is_swa[il] ? P36_MG_SWA_RING(mg->swa_win) : mg->full_kv_init_cap;
        uint64_t kb = (uint64_t)cap * row_bytes;
        mg->kv_k[il] = p36_gpu_tensor_alloc_scratch(kb);
        mg->kv_v[il] = p36_gpu_tensor_alloc_scratch(kb);
        if (!mg->kv_k[il] || !mg->kv_v[il]) goto fail;
    }
    return rt;
fail:
    p36_mg_vulkan_runtime_free(rt);
    return NULL;
}

static bool p36_mg_embed_to_gpu(const p36_model *m, const p36_mg_weights *w,
                                const int *tokens, const float *embeddings,
                                uint32_t n_tok, p36_gpu_tensor *stage,
                                p36_gpu_tensor *tmp, p36_gpu_tensor *h_dst) {
    const uint32_t H = w->n_embd;
    const uint64_t bytes = (uint64_t)n_tok * H * sizeof(float);
    if (embeddings) {
        if (!p36_gpu_tensor_write(stage, 0, embeddings, bytes)) return false;
    } else {
        float *dst = (float *)p36_gpu_tensor_contents_named(stage, "submit_wait_mg_embed");
        if (!dst) return false;
        const uint16_t *emb_base = (const uint16_t *)(m->bcq_head_map + w->token_embd->abs_offset);
        for (uint32_t t = 0; t < n_tok; t++) {
            uint32_t tid = (uint32_t)tokens[t];
            if (tid >= w->n_vocab) tid = 0u;
            const uint16_t *src = emb_base + (uint64_t)tid * H;
            float *out = dst + (uint64_t)t * H;
            for (uint32_t i = 0; i < H; i++) {
                uint32_t u = (uint32_t)src[i] << 16;
                float fv;
                memcpy(&fv, &u, sizeof(fv));
                out[i] = fv;
            }
        }
    }
    if (!p36_gpu_copy_f32_tensor(tmp, stage, n_tok * H)) return false;
    return p36_gpu_bcq_rms_norm_rows_tensor(h_dst, tmp, NULL, 0, 0, 0u, H, n_tok, w->rms_eps) != 0;
}

static bool p36_forward_tokens_mg_vulkan(p36_session *s,
                                         const int *tokens,
                                         const float *embeddings,
                                         uint32_t n_tok,
                                         uint32_t pos0,
                                         p36_gpu_tensor *logits_out,
                                         bool logits_all_rows) {
    p36_engine *e = s->engine;
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    p36_mg_runtime *mg = (p36_mg_runtime *)rt->mg;
    const p36_mg_weights *w = (const p36_mg_weights *)e->mg_weights;
    const p36_model *m = &e->model;

    if (!mg || !w || n_tok == 0u || n_tok > mg->prefill_cap) {
        fprintf(stderr, "p36: muse_glimmer fwd bad args n_tok=%u cap=%u\n", n_tok, mg ? mg->prefill_cap : 0u);
        return false;
    }
    if (pos0 + n_tok > mg->full_kv_cap) {
        if (!p36_mg_vulkan_runtime_reserve_kv(rt, pos0 + n_tok, mg->full_kv_limit, pos0)) {
            fprintf(stderr, "p36: muse_glimmer failed to grow KV cache to %u\n", pos0 + n_tok);
            return false;
        }
    }

    const uint32_t H  = w->n_embd;
    const uint32_t Q  = w->n_head * w->n_head_dim;
    const uint32_t KV = w->n_head_kv * w->n_head_dim;
    const uint32_t I  = w->n_ff;
    const float attn_scale = 1.0f / sqrtf((float)w->n_head_dim);

    p36_mg_scratch *sc;
    p36_gpu_tensor *stage;
    if (n_tok == 1u) {
        if (mg->prefill.cap != 0u) {
            p36_gpu_synchronize();
            p36_mg_scratch_free(&mg->prefill);
            p36_gpu_trim_scratch();
        }
        sc = &mg->decode;
        stage = rt->embed_stage[rt->embed_flip & 1u];
        rt->embed_flip ^= 1u;
    } else {
        uint32_t want_cap = 32u;
        while (want_cap < n_tok && want_cap < mg->prefill_cap) want_cap <<= 1u;
        if (want_cap > mg->prefill_cap) want_cap = mg->prefill_cap;
        if (mg->prefill.cap < want_cap) {
            if (mg->prefill.cap != 0u) {
                p36_gpu_synchronize();
                p36_mg_scratch_free(&mg->prefill);
                p36_gpu_trim_scratch();
            }
            if (!p36_mg_scratch_init(&mg->prefill, want_cap, H, Q, KV, I, true)) {
                fprintf(stderr, "p36: muse_glimmer prefill scratch alloc failed (cap=%u)\n", want_cap);
                return false;
            }
        }
        sc = &mg->prefill;
        stage = sc->embed_stage;
    }

#define MG_CHK(expr, tag) do { if (!(expr)) { fprintf(stderr, "p36: muse_glimmer FAIL %s (il=%u n_tok=%u pos0=%u)\n", (tag), il_dbg, n_tok, pos0); return false; } } while (0)
    uint32_t il_dbg = 999u;
    MG_CHK(p36_mg_embed_to_gpu(m, w, tokens, embeddings, n_tok, stage, sc->norm, sc->h), "embed");

    if (w->stage_lo < w->stage_hi) {
        il_dbg = w->stage_lo;
        MG_CHK(p36_gpu_bcq_rms_norm_rows_tensor(sc->norm, sc->h, m->map, m->size,
                                                w->layer[w->stage_lo].in_norm->abs_offset, 1u,
                                                H, n_tok, w->rms_eps), "in_norm0");
    }
    const bool want_out_norm = (w->stage_hi == w->n_layer && logits_out != NULL);
    for (uint32_t il = w->stage_lo; il < w->stage_hi; il++) {
        il_dbg = il;
        const p36_mg_layer_weights *l = &w->layer[il];
        const uint32_t win = l->is_swa ? w->swa_win : 0u;
        /* Attention block (sc->norm already holds in_norm(sc->h)) */
        MG_CHK(p36_gpu_bcq_dense_tensor(sc->q,         sc->norm, l->attn_q->bcq_id,    n_tok), "attn_q");
        MG_CHK(p36_gpu_bcq_dense_tensor(sc->k,         sc->norm, l->attn_k->bcq_id,    n_tok), "attn_k");
        MG_CHK(p36_gpu_bcq_dense_tensor(sc->v,         sc->norm, l->attn_v->bcq_id,    n_tok), "attn_v");
        MG_CHK(p36_gpu_bcq_dense_tensor(sc->attn_gate, sc->norm, l->attn_gate->bcq_id, n_tok), "attn_gate");
        MG_CHK(p36_gpu_mg_qk_norm_rope_kv_tensor(sc->q, sc->k, sc->v, mg->kv_k[il], mg->kv_v[il],
                                                 pos0, n_tok, w->n_head, w->n_head_kv, win,
                                                 w->rms_eps, w->qk_scale, l->rope_theta), "qk_norm_rope_kv");
        MG_CHK(p36_gpu_mg_attn_tensor(sc->attn_out, sc->q, mg->kv_k[il], mg->kv_v[il],
                                      pos0, n_tok, w->n_head, w->n_head_kv, win, attn_scale), "mg_attn");
        MG_CHK(p36_gpu_qwen4_sigmoid_mul_tensor(sc->attn_out, sc->attn_out, sc->attn_gate, n_tok * Q), "sigmoid_mul");
        MG_CHK(p36_gpu_bcq_dense_tensor(sc->proj_out, sc->attn_out, l->attn_o->bcq_id, n_tok), "attn_o");
        MG_CHK(p36_gpu_mg_post_add_pre_norm_tensor(sc->h, sc->norm, sc->proj_out,
                                                   m->map, m->size,
                                                   l->post_attn_norm->abs_offset,
                                                   l->pre_ffn_norm->abs_offset, 1u,
                                                   H, n_tok, w->post_norm_eps, w->rms_eps), "post_attn_add_pre_ffn");

        /* MLP block (SwiGLU, sc->norm already holds pre_ffn_norm(sc->h)) */
        MG_CHK(p36_gpu_bcq_dense_tensor(sc->mlp_gate, sc->norm, l->mlp_gate->bcq_id, n_tok), "mlp_gate");
        MG_CHK(p36_gpu_bcq_dense_tensor(sc->mlp_up,   sc->norm, l->mlp_up->bcq_id,   n_tok), "mlp_up");
        MG_CHK(p36_gpu_swiglu_tensor(sc->mlp_mid, sc->mlp_gate, sc->mlp_up, n_tok * I, 0.0f, 1.0f), "swiglu");
        MG_CHK(p36_gpu_bcq_dense_tensor(sc->proj_out, sc->mlp_mid, l->mlp_down->bcq_id, n_tok), "mlp_down");
        const uint32_t has_next = (il + 1u < w->stage_hi) ? 1u : (want_out_norm ? 1u : 0u);
        const uint64_t next_off = (il + 1u < w->stage_hi)
            ? w->layer[il + 1u].in_norm->abs_offset
            : (want_out_norm ? w->output_norm->abs_offset : 0u);
        MG_CHK(p36_gpu_mg_post_add_pre_norm_tensor(sc->h, sc->norm, sc->proj_out,
                                                   m->map, m->size,
                                                   l->post_ffn_norm->abs_offset,
                                                   next_off, has_next,
                                                   H, n_tok, w->post_norm_eps, w->rms_eps), "post_ffn_add_next");
    }

    il_dbg = 1000u;
    if (w->stage_hi == w->n_layer && logits_out) {
        if (w->stage_lo == w->stage_hi) {
            MG_CHK(p36_gpu_bcq_rms_norm_rows_tensor(sc->norm, sc->h, m->map, m->size, w->output_norm->abs_offset, 1u, H, n_tok, w->rms_eps), "out_norm");
        }
        p36_gpu_tensor *last = NULL;
        const p36_gpu_tensor *out_in = sc->norm;
        uint32_t rows = n_tok;
        if (!logits_all_rows && n_tok > 1u) {
            last = p36_gpu_tensor_view(sc->norm, (uint64_t)(n_tok - 1u) * H * sizeof(float), (uint64_t)H * sizeof(float));
            MG_CHK(last != NULL, "last_view");
            out_in = last;
            rows = 1u;
        }
        bool ok = p36_gpu_bcq_dense_tensor(logits_out, out_in, w->output->bcq_id, rows) != 0;
        p36_gpu_tensor_free(last);
        MG_CHK(ok, "lm_head");
        MG_CHK(p36_gpu_mg_logit_post_tensor(logits_out, rows * w->n_vocab, w->output_multiplier, w->softcap), "logit_post");
    }
#undef MG_CHK
    return true;
}
#endif

int p36_mg_stage_dims(const p36_engine *e, uint32_t *n_layer, uint32_t *n_embd,
                      uint32_t *n_vocab, uint32_t *stage_lo, uint32_t *stage_hi) {
    if (!e || e->variant != P36_VARIANT_MUSE_GLIMMER || !e->mg_weights) return -1;
    const p36_mg_weights *w = (const p36_mg_weights *)e->mg_weights;
    if (n_layer)  *n_layer  = w->n_layer;
    if (n_embd)   *n_embd   = w->n_embd;
    if (n_vocab)  *n_vocab  = w->n_vocab;
    if (stage_lo) *stage_lo = w->stage_lo;
    if (stage_hi) *stage_hi = w->stage_hi;
    return 0;
}

int p36_mg_stage_forward(p36_engine *e, p36_session *s,
                         const int *tokens, uint32_t n_tok, uint32_t pos0,
                         const float *h_in, float *h_out,
                         bool compute_logits, int32_t *top1_id_out,
                         float *logits_out, char *err, size_t errlen) {
    if (!e || !s || e->variant != P36_VARIANT_MUSE_GLIMMER || !e->mg_weights) {
        if (err && errlen) snprintf(err, errlen, "bad muse_glimmer stage handle");
        return -1;
    }
#ifdef P36_HAVE_CUDA
    if (e->backend == P36_BACKEND_CUDA) {
        const p36_mg_weights *w = (const p36_mg_weights *)e->mg_weights;
        if (!w->cuda_ctx) {
            if (err && errlen) snprintf(err, errlen, "cuda_ctx not initialized");
            return -1;
        }
        const uint16_t *emb = (w->stage_lo == 0u && e->model.bcq_head_map && w->token_embd)
            ? (const uint16_t *)(e->model.bcq_head_map + w->token_embd->abs_offset)
            : NULL;
        return p36_mg_cuda_forward((p36_mg_cuda_ctx *)w->cuda_ctx, emb, tokens,
                                   n_tok, pos0, h_in, h_out, compute_logits ? 1 : 0,
                                   top1_id_out, logits_out, err, errlen);
    }
#endif
    if (!s->runtime) {
        if (err && errlen) snprintf(err, errlen, "bad muse_glimmer runtime");
        return -1;
    }
#ifdef P36_NO_GPU
    (void)tokens; (void)n_tok; (void)pos0; (void)h_in; (void)h_out;
    (void)compute_logits; (void)top1_id_out; (void)logits_out;
    if (err && errlen) snprintf(err, errlen, "vulkan backend required");
    return -1;
#else
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    p36_mg_runtime *mg = (p36_mg_runtime *)rt->mg;
    const p36_mg_weights *w = (const p36_mg_weights *)e->mg_weights;
    const p36_model *m = &e->model;

    if (!mg || n_tok == 0u || n_tok > mg->prefill_cap) {
        if (err && errlen) snprintf(err, errlen, "bad n_tok=%u (cap=%u)", n_tok, mg ? mg->prefill_cap : 0u);
        return -1;
    }
    if (pos0 + n_tok > mg->full_kv_cap) {
        if (!p36_mg_vulkan_runtime_reserve_kv(rt, pos0 + n_tok, mg->full_kv_limit, pos0)) {
            if (err && errlen) snprintf(err, errlen, "KV grow failed at %u", pos0 + n_tok);
            return -1;
        }
    }

    const uint32_t H  = w->n_embd;
    const uint32_t Q  = w->n_head * w->n_head_dim;
    const uint32_t KV = w->n_head_kv * w->n_head_dim;
    const uint32_t I  = w->n_ff;
    const float attn_scale = 1.0f / sqrtf((float)w->n_head_dim);

    p36_mg_scratch *sc;
    p36_gpu_tensor *stage;
    if (n_tok == 1u) {
        if (mg->prefill.cap != 0u) {
            p36_gpu_synchronize();
            p36_mg_scratch_free(&mg->prefill);
            p36_gpu_trim_scratch();
        }
        sc = &mg->decode;
        stage = rt->embed_stage[rt->embed_flip & 1u];
        rt->embed_flip ^= 1u;
    } else {
        uint32_t want_cap = 32u;
        while (want_cap < n_tok && want_cap < mg->prefill_cap) want_cap <<= 1u;
        if (want_cap > mg->prefill_cap) want_cap = mg->prefill_cap;
        if (mg->prefill.cap < want_cap) {
            if (mg->prefill.cap != 0u) {
                p36_gpu_synchronize();
                p36_mg_scratch_free(&mg->prefill);
                p36_gpu_trim_scratch();
            }
            if (!p36_mg_scratch_init(&mg->prefill, want_cap, H, Q, KV, I, true)) {
                if (err && errlen) snprintf(err, errlen, "prefill scratch alloc failed");
                return -1;
            }
        }
        sc = &mg->prefill;
        stage = sc->embed_stage;
    }

    const uint64_t hbytes = (uint64_t)n_tok * H * sizeof(float);
    if (w->stage_lo == 0u) {
        if (!tokens || !p36_mg_embed_to_gpu(m, w, tokens, NULL, n_tok, stage, sc->norm, sc->h)) {
            if (err && errlen) snprintf(err, errlen, "stage0 embed failed");
            return -1;
        }
    } else {
        if (!h_in || !p36_gpu_tensor_write(stage, 0, h_in, hbytes) ||
            !p36_gpu_copy_f32_tensor(sc->h, stage, n_tok * H)) {
            if (err && errlen) snprintf(err, errlen, "stage%u h_in upload failed", w->stage_lo);
            return -1;
        }
    }

    if (w->stage_lo < w->stage_hi) {
        if (!p36_gpu_bcq_rms_norm_rows_tensor(sc->norm, sc->h, m->map, m->size,
                                              w->layer[w->stage_lo].in_norm->abs_offset, 1u,
                                              H, n_tok, w->rms_eps)) {
            if (err && errlen) snprintf(err, errlen, "layer %u in_norm0 failed", w->stage_lo);
            return -1;
        }
    }
    const bool want_out_norm = (w->stage_hi == w->n_layer && compute_logits);
    for (uint32_t il = w->stage_lo; il < w->stage_hi; il++) {
        const p36_mg_layer_weights *l = &w->layer[il];
        const uint32_t win = l->is_swa ? w->swa_win : 0u;
#define MGS_CHK(expr, tag) do { if (!(expr)) { if (err && errlen) snprintf(err, errlen, "layer %u %s failed", il, (tag)); return -1; } } while (0)
        MGS_CHK(p36_gpu_bcq_dense_tensor(sc->q,         sc->norm, l->attn_q->bcq_id,    n_tok), "attn_q");
        MGS_CHK(p36_gpu_bcq_dense_tensor(sc->k,         sc->norm, l->attn_k->bcq_id,    n_tok), "attn_k");
        MGS_CHK(p36_gpu_bcq_dense_tensor(sc->v,         sc->norm, l->attn_v->bcq_id,    n_tok), "attn_v");
        MGS_CHK(p36_gpu_bcq_dense_tensor(sc->attn_gate, sc->norm, l->attn_gate->bcq_id, n_tok), "attn_gate");
        MGS_CHK(p36_gpu_mg_qk_norm_rope_kv_tensor(sc->q, sc->k, sc->v, mg->kv_k[il], mg->kv_v[il],
                                                  pos0, n_tok, w->n_head, w->n_head_kv, win,
                                                  w->rms_eps, w->qk_scale, l->rope_theta), "qk_norm_rope_kv");
        MGS_CHK(p36_gpu_mg_attn_tensor(sc->attn_out, sc->q, mg->kv_k[il], mg->kv_v[il],
                                       pos0, n_tok, w->n_head, w->n_head_kv, win, attn_scale), "mg_attn");
        MGS_CHK(p36_gpu_qwen4_sigmoid_mul_tensor(sc->attn_out, sc->attn_out, sc->attn_gate, n_tok * Q), "sigmoid_mul");
        MGS_CHK(p36_gpu_bcq_dense_tensor(sc->proj_out, sc->attn_out, l->attn_o->bcq_id, n_tok), "attn_o");
        MGS_CHK(p36_gpu_mg_post_add_pre_norm_tensor(sc->h, sc->norm, sc->proj_out,
                                                    m->map, m->size,
                                                    l->post_attn_norm->abs_offset,
                                                    l->pre_ffn_norm->abs_offset, 1u,
                                                    H, n_tok, w->post_norm_eps, w->rms_eps), "post_attn_add_pre_ffn");
        MGS_CHK(p36_gpu_bcq_dense_tensor(sc->mlp_gate, sc->norm, l->mlp_gate->bcq_id, n_tok), "mlp_gate");
        MGS_CHK(p36_gpu_bcq_dense_tensor(sc->mlp_up,   sc->norm, l->mlp_up->bcq_id,   n_tok), "mlp_up");
        MGS_CHK(p36_gpu_swiglu_tensor(sc->mlp_mid, sc->mlp_gate, sc->mlp_up, n_tok * I, 0.0f, 1.0f), "swiglu");
        MGS_CHK(p36_gpu_bcq_dense_tensor(sc->proj_out, sc->mlp_mid, l->mlp_down->bcq_id, n_tok), "mlp_down");
        const uint32_t has_next = (il + 1u < w->stage_hi) ? 1u : (want_out_norm ? 1u : 0u);
        const uint64_t next_off = (il + 1u < w->stage_hi)
            ? w->layer[il + 1u].in_norm->abs_offset
            : (want_out_norm ? w->output_norm->abs_offset : 0u);
        MGS_CHK(p36_gpu_mg_post_add_pre_norm_tensor(sc->h, sc->norm, sc->proj_out,
                                                    m->map, m->size,
                                                    l->post_ffn_norm->abs_offset,
                                                    next_off, has_next,
                                                    H, n_tok, w->post_norm_eps, w->rms_eps), "post_ffn_add_next");
#undef MGS_CHK
    }

    if (w->stage_hi < w->n_layer) {
        if (!h_out || !p36_gpu_copy_f32_tensor(stage, sc->h, n_tok * H) ||
            !p36_gpu_tensor_read(stage, 0, h_out, hbytes)) {
            if (err && errlen) snprintf(err, errlen, "stage h_out read failed");
            return -1;
        }
        return 0;
    }

    if (compute_logits) {
        if (w->stage_lo == w->stage_hi) {
            if (!p36_gpu_bcq_rms_norm_rows_tensor(sc->norm, sc->h, m->map, m->size, w->output_norm->abs_offset, 1u, H, n_tok, w->rms_eps)) {
                if (err && errlen) snprintf(err, errlen, "output_norm failed");
                return -1;
            }
        }
        p36_gpu_tensor *last = NULL;
        const p36_gpu_tensor *out_in = sc->norm;
        if (n_tok > 1u) {
            last = p36_gpu_tensor_view(sc->norm, (uint64_t)(n_tok - 1u) * H * sizeof(float), (uint64_t)H * sizeof(float));
            if (!last) { if (err && errlen) snprintf(err, errlen, "last view failed"); return -1; }
            out_in = last;
        }
        bool ok = p36_gpu_bcq_dense_tensor(rt->logits, out_in, w->output->bcq_id, 1u) != 0 &&
                  p36_gpu_mg_logit_post_tensor(rt->logits, w->n_vocab, w->output_multiplier, w->softcap) != 0;
        p36_gpu_tensor_free(last);
        if (!ok) { if (err && errlen) snprintf(err, errlen, "lm_head failed"); return -1; }

        if (top1_id_out) {
            p36_gpu_tensor *top2 = rt->top2[rt->top2_flip & 1u];
            rt->top2_flip ^= 1u;
            int32_t ids[2] = { -1, -1 };
            if (!p36_gpu_top2_tensor(top2, rt->logits, w->n_vocab) ||
                !p36_gpu_tensor_read(top2, 0, ids, sizeof(ids))) {
                if (err && errlen) snprintf(err, errlen, "top2 read failed");
                return -1;
            }
            *top1_id_out = ids[0];
        }
        if (logits_out) {
            if (!p36_gpu_tensor_read(rt->logits, 0, logits_out, (uint64_t)w->n_vocab * sizeof(float))) {
                if (err && errlen) snprintf(err, errlen, "logits read failed");
                return -1;
            }
        }
    }
    return 0;
#endif
}
