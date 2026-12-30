static void p36_cpu_runtime_free(p36_cpu_runtime *rt) {
    if (!rt) return;
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        free(rt->full[il].k);
        free(rt->full[il].v);
        free(rt->recurrent[il].conv);
        free(rt->recurrent[il].state);
    }
    free(rt->hidden);
    free(rt->next_hidden);
    free(rt->work0);
    free(rt->work1);
    free(rt->work2);
    free(rt->work3);
    free(rt->work4);
    free(rt->work5);
    free(rt->scores);
    free(rt->batch_hidden);
    free(rt->batch_next_hidden);
    free(rt->batch_norm);
    free(rt->batch_qg);
    free(rt->batch_q);
    free(rt->batch_k);
    free(rt->batch_v);
    free(rt->batch_attn_out);
    free(rt->batch_recur_qkv);
    free(rt->batch_recur_z);
    free(rt->batch_recur_alpha);
    free(rt->batch_recur_beta);
    free(rt->batch_recur_proj);
    free(rt->batch_ffn_gate_logits);
    free(rt->batch_ffn_shared_gate);
    free(rt->batch_ffn_shared_up);
    free(rt->batch_ffn_shared_mid);
    free(rt->batch_ffn_shared_out);
    free(rt->batch_ffn_scalar);
    free(rt->batch_xq);
    free(rt->batch_had);
    free(rt);
}

/* Layer range of a Qwen4 BCQ pipeline stage: [stage_il_start, stage_il_end) when the engine was opened with a
 * range, else [0, P36_N_LAYER).  The first stage owns the embedding and the PLE layer only if it starts at 0;
 * the last stage (hi == P36_N_LAYER) owns the output mixer, the LM head, FlashHead and MTP. */
static void p36_qwen4_engine_range(const p36_engine *e, uint32_t *lo, uint32_t *hi) {
    uint32_t a = 0, b = P36_N_LAYER;
    if (e && e->variant == P36_VARIANT_QWEN4EXP && e->stage_il_end > e->stage_il_start &&
        e->stage_il_end <= P36_N_LAYER) {
        a = e->stage_il_start;
        b = e->stage_il_end;
    }
    if (lo) *lo = a;
    if (hi) *hi = b;
}

static bool p36_qwen4_range_has(uint32_t lo, uint32_t hi, uint32_t il) {
    return il >= lo && il < hi;
}

#ifndef P36_NO_GPU
static bool p36_gpu_tensor_zero(p36_gpu_tensor *tensor) {
    if (!tensor) return false;
    return p36_gpu_tensor_fill_zero(tensor, 0, p36_gpu_tensor_bytes(tensor)) != 0;
}

static bool p36_gpu_tensor_all_finite(const p36_gpu_tensor *tensor, uint32_t n) {
    float *p = p36_gpu_tensor_contents_named((p36_gpu_tensor *)tensor, "submit_wait_all_finite");
    return p && p36_all_finite(p, n);
}

static bool p36_gpu_tensor_scale_host(p36_gpu_tensor *tensor, uint32_t n, float scale) {
    float *p = p36_gpu_tensor_contents_named(tensor, "submit_wait_scale_host");
    if (!p) return false;
    p36_scale_inplace(p, n, scale);
    return true;
}

static bool p36_gpu_embed_tokens(const p36_model *m, const p36_tensor *t,
                                 const int *tokens, uint32_t n_tok, p36_gpu_tensor *dst) {
    /* Decode takes the row straight off the device copy of the table: no
     * host dequant, and no host write into a staging buffer the GPU is
     * about to read.  Prefill batches and the hadamard-inverse variant
     * keep the host path. */
    if (!t->hadamard_inverse &&
        (t->type == P36_TENSOR_Q8_0 || t->type == P36_TENSOR_Q4_K ||
         t->type == P36_TENSOR_IQ4_NL)) {
        p36_gpu_embed_table_prepare(m->map, m->size, t->abs_offset, t->bytes);
    }
    if (n_tok == 1 && !t->hadamard_inverse &&
        tokens[0] >= 0 && tokens[0] < (int)P36_N_VOCAB &&
        p36_gpu_embed_row_tensor(dst, m->map, m->size, t->abs_offset, t->bytes,
                                 P36_N_EMBD, (uint32_t)t->type, NULL,
                                 (uint32_t)tokens[0])) {
        return true;
    }
    float *p = p36_gpu_tensor_contents_named(dst, "submit_wait_embed_tokens");
    if (p) {
        for (uint32_t i = 0; i < n_tok; i++) {
            if (tokens[i] < 0 || tokens[i] >= (int)P36_N_VOCAB) return false;
            float *row = p + (uint64_t)i * P36_N_EMBD;
            if (!p36_tensor_row_to_float(m, t, (uint64_t)tokens[i], row, P36_N_EMBD)) {
                return false;
            }
            if (t->hadamard_inverse) p36_hadamard_inverse_host(row, P36_N_EMBD);
        }
        return true;
    }
    const size_t nb = (size_t)n_tok * P36_N_EMBD * sizeof(float);
    float *tmp = (float *)malloc(nb);
    if (!tmp) return false;
    bool ok = true;
    for (uint32_t i = 0; i < n_tok; i++) {
        if (tokens[i] < 0 || tokens[i] >= (int)P36_N_VOCAB) { ok = false; break; }
        float *row = tmp + (uint64_t)i * P36_N_EMBD;
        if (!p36_tensor_row_to_float(m, t, (uint64_t)tokens[i], row, P36_N_EMBD)) {
            ok = false;
            break;
        }
        if (t->hadamard_inverse) p36_hadamard_inverse_host(row, P36_N_EMBD);
    }
    ok = ok && p36_gpu_tensor_write(dst, 0, tmp, nb) != 0;
    free(tmp);
    return ok;
}

/* Build the n_tok conv windows in token order while sliding the persistent
 * conv history, exactly n_tok runs of p36_recurrent_conv_step(). */
static P36_MAYBE_UNUSED bool p36_gpu_recurrent_conv_step(p36_gpu_tensor *cache_conv,
                                        const p36_gpu_tensor *cur,
                                        p36_gpu_tensor *window,
                                        uint32_t n_tok) {
    const uint32_t hist = P36_N_SSM_CONV - 1u;
    const size_t row_bytes = (size_t)P36_N_SSM_CONV_DIM * sizeof(float);
    float *cachep = p36_gpu_tensor_contents_named(cache_conv, "submit_wait_conv_cache");
    float *windowp = p36_gpu_tensor_contents_named(window, "submit_wait_conv_window");
    float *curp = p36_gpu_tensor_contents_named((p36_gpu_tensor *)cur, "submit_wait_conv_cur");
    if (!cachep || !windowp || !curp) return false;
    for (uint32_t t = 0; t < n_tok; t++) {
        float *wt = windowp + (uint64_t)t * P36_N_SSM_CONV * P36_N_SSM_CONV_DIM;
        const float *ct = curp + (uint64_t)t * P36_N_SSM_CONV_DIM;
        for (uint32_t i = 0; i < hist; i++) {
            memcpy(wt + (uint64_t)i * P36_N_SSM_CONV_DIM,
                   cachep + (uint64_t)i * P36_N_SSM_CONV_DIM,
                   row_bytes);
        }
        memcpy(wt + (uint64_t)hist * P36_N_SSM_CONV_DIM, ct, row_bytes);
        if (hist > 1u) {
            memmove(cachep,
                    cachep + P36_N_SSM_CONV_DIM,
                    (size_t)(hist - 1u) * row_bytes);
        }
        memcpy(cachep + (uint64_t)(hist - 1u) * P36_N_SSM_CONV_DIM, ct, row_bytes);
    }
    return true;
}

static P36_MAYBE_UNUSED bool p36_gpu_extract_full_attn_q(p36_gpu_tensor *dst, const p36_gpu_tensor *qg, uint32_t n_tok) {
    const float *src = p36_gpu_tensor_contents_named((p36_gpu_tensor *)qg, "submit_wait_extract_q_src");
    float *out = p36_gpu_tensor_contents_named(dst, "submit_wait_extract_q_dst");
    if (!src || !out) return false;
    for (uint32_t t = 0; t < n_tok; t++) {
        for (uint32_t h = 0; h < P36_N_HEAD; h++) {
            memcpy(out + ((uint64_t)t * P36_N_HEAD + h) * P36_N_HEAD_DIM,
                   src + (uint64_t)t * P36_N_HEAD * P36_N_HEAD_DIM * 2u + (uint64_t)h * P36_N_HEAD_DIM * 2u,
                   (size_t)P36_N_HEAD_DIM * sizeof(float));
        }
    }
    return true;
}

static P36_MAYBE_UNUSED bool p36_gpu_extract_recurrent_v(p36_gpu_tensor *dst, const p36_gpu_tensor *conv, uint32_t n_tok) {
    const float *src = p36_gpu_tensor_contents_named((p36_gpu_tensor *)conv, "submit_wait_extract_v_src");
    float *out = p36_gpu_tensor_contents_named(dst, "submit_wait_extract_v_dst");
    if (!src || !out) return false;
    for (uint32_t t = 0; t < n_tok; t++) {
        memcpy(out + (uint64_t)t * P36_N_SSM_INNER,
               src + (uint64_t)t * P36_N_SSM_CONV_DIM + (uint64_t)P36_N_SSM_QK * 2u,
               (size_t)P36_N_SSM_INNER * sizeof(float));
    }
    return true;
}

static bool p36_gpu_tensor_matmul_scaled(const p36_model *m,
                                         const p36_tensor *t,
                                         const p36_gpu_tensor *x,
                                         p36_gpu_tensor *out,
                                         uint32_t in_dim,
                                         uint32_t out_dim,
                                         uint32_t n_tok,
                                         float scale) {
    bool ok = false;
    if (!m || !t || !x || !out || n_tok == 0) return false;
    if (t->ndim == 1) {
        if (out_dim != 1 || t->dim[0] != in_dim) return false;
    } else if (t->ndim == 2) {
        if (t->dim[0] != in_dim || t->dim[1] != out_dim) return false;
    } else {
        return false;
    }
    switch (t->type) {
    case P36_TENSOR_F32:
        ok = p36_gpu_matmul_f32_scaled_tensor(out, m->map, m->size, t->abs_offset,
                                              in_dim, out_dim, x, n_tok, scale) != 0;
        break;
    case P36_TENSOR_F16:
        ok = p36_gpu_matmul_f16_tensor(out, m->map, m->size, t->abs_offset,
                                       in_dim, out_dim, x, n_tok) != 0;
        if (ok && scale != 1.0f) ok = p36_gpu_tensor_scale_host(out, n_tok * out_dim, scale);
        break;
    case P36_TENSOR_BF16:
        ok = p36_gpu_matmul_bf16_scaled_tensor(out, m->map, m->size, t->abs_offset,
                                               in_dim, out_dim, x, n_tok, scale) != 0;
        break;
    case P36_TENSOR_Q8_0:
        ok = p36_gpu_matmul_q8_0_scaled_tensor(out, m->map, m->size, t->abs_offset,
                                               in_dim, out_dim, x, n_tok, scale) != 0;
        break;
    case P36_TENSOR_Q2_K:
    case P36_TENSOR_Q3_K:
    case P36_TENSOR_Q4_K:
    case P36_TENSOR_Q5_K:
    case P36_TENSOR_Q6_K:
        ok = p36_gpu_matmul_k_quant_scaled_tensor(out, m->map, m->size, t->abs_offset,
                                                  t->type, in_dim, out_dim, x, n_tok, scale) != 0;
        break;
    case P36_TENSOR_IQ3_XXS:
    case P36_TENSOR_IQ3_S:
    case P36_TENSOR_IQ2_XXS:
    case P36_TENSOR_IQ2_XS:
    case P36_TENSOR_IQ2_S:
    case P36_TENSOR_IQ1_S:
    case P36_TENSOR_IQ4_NL:
    case P36_TENSOR_IQ4_XS:
    case P36_TENSOR_IQ1_M:
        ok = p36_gpu_matmul_iq_quant_scaled_tensor(out, m->map, m->size, t->abs_offset,
                                                   t->type, in_dim, out_dim, x, n_tok, scale) != 0;
        break;
    case P36_TENSOR_BCQ_NF4B:
    case P36_TENSOR_BCQ_Q6R:
    case P36_TENSOR_BCQ_Q8R:
    case P36_TENSOR_BCQ_F16:
        ok = p36_gpu_bcq_dense_tensor(out, x, t->bcq_id, n_tok) != 0;
        if (ok && scale != 1.0f) ok = p36_gpu_tensor_scale_host(out, n_tok * out_dim, scale);
        break;
    default:
        return false;
    }
    return ok;
}

static bool p36_gpu_tensor_matmul_q8_scaled(const p36_model *m,
                                            const p36_tensor *t,
                                            const p36_gpu_tensor *xq,
                                            p36_gpu_tensor *out,
                                            uint32_t in_dim,
                                            uint32_t out_dim,
                                            uint32_t n_tok,
                                            float scale) {
    if (!m || !t || !xq || !out || n_tok == 0) return false;
    if (t->ndim == 1) {
        if (out_dim != 1 || t->dim[0] != in_dim) return false;
    } else if (t->ndim == 2) {
        if (t->dim[0] != in_dim || t->dim[1] != out_dim) return false;
    } else {
        return false;
    }
    switch (t->type) {
    case P36_TENSOR_Q2_K:
    case P36_TENSOR_Q3_K:
    case P36_TENSOR_Q4_K:
    case P36_TENSOR_Q5_K:
    case P36_TENSOR_Q6_K:
        return p36_gpu_matmul_k_quant_q8_scaled_tensor(out, m->map, m->size, t->abs_offset,
                                                        t->type, in_dim, out_dim, xq, n_tok, scale) != 0;
    case P36_TENSOR_Q2_0:
    case P36_TENSOR_PQ2_0:
    case P36_TENSOR_PTQ1_0:
    case P36_TENSOR_IQ3_XXS:
    case P36_TENSOR_IQ3_S:
    case P36_TENSOR_IQ2_XXS:
    case P36_TENSOR_IQ2_XS:
    case P36_TENSOR_IQ2_S:
    case P36_TENSOR_IQ1_S:
    case P36_TENSOR_IQ4_NL:
    case P36_TENSOR_IQ4_XS:
    case P36_TENSOR_IQ1_M:
        return p36_gpu_matmul_iq_quant_q8_scaled_tensor(out, m->map, m->size, t->abs_offset,
                                                        t->type, in_dim, out_dim, xq, n_tok, scale) != 0;
    default:
        return false;
    }
}

static bool p36_gpu_tensor_matmul_q8_or_float_scaled(const p36_model *m,
                                                     const p36_tensor *t,
                                                     const p36_gpu_tensor *x,
                                                     const p36_gpu_tensor *xq,
                                                     p36_gpu_tensor *out,
                                                     uint32_t in_dim,
                                                     uint32_t out_dim,
                                                     uint32_t n_tok,
                                                     float scale) {
    if (!t) return false;
    if (t->type == P36_TENSOR_F32 || t->type == P36_TENSOR_F16 ||
        t->type == P36_TENSOR_BF16 || t->type == P36_TENSOR_Q8_0 ||
        p36_tensor_is_bcq(t)) {
        return p36_gpu_tensor_matmul_scaled(m, t, x, out, in_dim, out_dim, n_tok, scale);
    }
#ifndef P36_NO_GPU
    /* f16-activation K-quant paths (P36_VK_KQ_F16ACT prefill, P36_VK_DECODE_F16ACT
     * decode, both default off) read the f32 x, not the shared Q8_K input xq.
     * Never for a Hadamard-rotated weight: its callers pass the unrotated x with
     * the rotated xq (had_q8), so the f16 path would multiply the rotated weight
     * by the unrotated activation. */
    if (x && !p36_hadamard_rotate_enabled(t)) {
        const bool kquant = t->type == P36_TENSOR_Q2_K || t->type == P36_TENSOR_Q3_K ||
                            t->type == P36_TENSOR_Q4_K || t->type == P36_TENSOR_Q5_K ||
                            t->type == P36_TENSOR_Q6_K;
        if (p36_gpu_kq_f16act_applies(t->type, in_dim, out_dim, n_tok) ||
            (kquant && n_tok == 1u && p36_gpu_decode_f16act_enabled()))
            return p36_gpu_tensor_matmul_scaled(m, t, x, out, in_dim, out_dim, n_tok, scale);
    }
#endif
    return p36_gpu_tensor_matmul_q8_scaled(m, t, xq, out, in_dim, out_dim, n_tok, scale);
}

static bool p36_gpu_tensor_matmul_dense_q8_scaled(const p36_model *m,
                                                   const p36_tensor *t,
                                                   const p36_gpu_tensor *x,
                                                   const p36_gpu_tensor *xq,
                                                   p36_gpu_tensor *out,
                                                   uint32_t in_dim,
                                                   uint32_t out_dim,
                                                   uint32_t n_tok,
                                                   float scale) {
    if (!P36_MODEL_DENSE)
        return p36_gpu_tensor_matmul_scaled(m, t, x, out,
                                            in_dim, out_dim, n_tok, scale);
    return p36_gpu_tensor_matmul_q8_or_float_scaled(m, t, x, xq, out,
                                                     in_dim, out_dim, n_tok, scale);
}

static bool p36_inkling2_vulkan_runtime_reset(p36_vulkan_runtime *rt);
static void p36_inkling2_vulkan_runtime_free(p36_vulkan_runtime *rt);
static p36_vulkan_runtime *p36_inkling2_vulkan_runtime_create(int ctx_size, uint32_t prefill_cap);
static bool p36_inkling2_vulkan_runtime_reserve_kv(p36_vulkan_runtime *rt, uint32_t need, uint32_t limit, uint32_t rows);
static bool p36_mg_vulkan_runtime_reset(p36_vulkan_runtime *rt);
static void p36_mg_vulkan_runtime_free(p36_vulkan_runtime *rt);
static p36_vulkan_runtime *p36_mg_vulkan_runtime_create(int ctx_size, uint32_t prefill_cap);
static bool p36_mg_vulkan_runtime_reserve_kv(p36_vulkan_runtime *rt, uint32_t need, uint32_t limit, uint32_t rows);

static bool p36_vulkan_runtime_reset(p36_vulkan_runtime *rt) {
    uint64_t state_dim = (uint64_t)P36_N_SSM_STATE * P36_N_SSM_STATE * P36_N_SSM_DT_RANK;
    uint64_t state_bytes;
    if (!rt) return false;
    if (rt->ink) return p36_inkling2_vulkan_runtime_reset(rt);
    if (rt->mg) return p36_mg_vulkan_runtime_reset(rt);
    P36X(if (rt->x) return p36x_qfn_runtime_reset(rt);)
    rt->inp_q8_valid = false;
    rt->q4_snap_gen++;   /* a reset invalidates every stage snapshot slot */
    state_bytes = state_dim * (rt->recur_state_f16 ? sizeof(uint16_t) : sizeof(float));
    if (!p36_gpu_tensor_zero(rt->hidden) || !p36_gpu_tensor_zero(rt->next_hidden)) return false;
    if (rt->last_h && !p36_gpu_tensor_zero(rt->last_h)) return false;
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        if (rt->recurrent[il].conv && !p36_gpu_tensor_zero(rt->recurrent[il].conv)) return false;
        if (rt->recurrent[il].state && !p36_gpu_tensor_zero(rt->recurrent[il].state)) return false;
        if (rt->recurrent[il].state && p36_gpu_tensor_bytes(rt->recurrent[il].state) != state_bytes) return false;
    }
    if (rt->q4_ple_state && !p36_gpu_tensor_zero(rt->q4_ple_state)) return false;
    if (rt->q4_last_h && !p36_gpu_tensor_zero(rt->q4_last_h)) return false;
    for (uint32_t il = 0; il <= P36_N_LAYER; il++) {
        if (rt->qsa_kraw_tail[il] && !p36_gpu_tensor_zero(rt->qsa_kraw_tail[il])) return false;
    }
    rt->q4_mtp_fh_valid = false;
    rt->q4_mtp_fh_topk_valid = false;
    rt->q4_mtp_fh_want_topk = false;
    if (rt->mflashkv) p36_mflashkv_reset(rt->mflashkv);
    return true;
}

static void p36_vulkan_runtime_free(p36_vulkan_runtime *rt) {
    if (!rt) return;
    if (rt->ink) {
        p36_inkling2_vulkan_runtime_free(rt);
        return;
    }
    if (rt->mg) {
        p36_mg_vulkan_runtime_free(rt);
        return;
    }
    P36X(if (rt->x) { p36x_qfn_runtime_free(rt); return; })
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        p36_gpu_tensor_free(rt->full[il].k);
        p36_gpu_tensor_free(rt->full[il].v);
        p36_gpu_tensor_free(rt->recurrent[il].conv);
        p36_gpu_tensor_free(rt->recurrent[il].state);
        p36_gpu_tensor_free(rt->spec_recurrent[il].conv);
        p36_gpu_tensor_free(rt->spec_recurrent[il].state);
        p36_gpu_tensor_free(rt->spec_recur_qkv[il]);
        p36_gpu_tensor_free(rt->spec_recur_gb[il]);
    }
    p36_gpu_tensor_free(rt->hidden);
    p36_gpu_tensor_free(rt->next_hidden);
    p36_gpu_tensor_free(rt->embed_stage[0]);
    p36_gpu_tensor_free(rt->embed_stage[1]);
    p36_gpu_tensor_free(rt->norm);
    p36_gpu_tensor_free(rt->last_h);
    p36_gpu_tensor_free(rt->last_h_raw);
    p36_gpu_tensor_free(rt->inp_q8);
    p36_gpu_tensor_free(rt->had_q8);
    p36_gpu_tensor_free(rt->had_signs);
    p36_gpu_tensor_free(rt->q4_gate);
    p36_gpu_tensor_free(rt->q4_v);
    p36_gpu_tensor_free(rt->attn_qg);
    p36_gpu_tensor_free(rt->attn_q);
    p36_gpu_tensor_free(rt->attn_k);
    p36_gpu_tensor_free(rt->attn_v);
    p36_gpu_tensor_free(rt->attn_out);
    p36_gpu_tensor_free(rt->recur_qkv);
    p36_gpu_tensor_free(rt->recur_window);
    p36_gpu_tensor_free(rt->recur_conv);
    p36_gpu_tensor_free(rt->recur_z);
    p36_gpu_tensor_free(rt->recur_alpha);
    p36_gpu_tensor_free(rt->recur_beta);
    p36_gpu_tensor_free(rt->recur_gb);
    p36_gpu_tensor_free(rt->recur_q);
    p36_gpu_tensor_free(rt->recur_k);
    p36_gpu_tensor_free(rt->recur_v);
    p36_gpu_tensor_free(rt->recur_proj);
    p36_gpu_tensor_free(rt->ffn_gate_logits);
    p36_gpu_tensor_free(rt->ffn_selected);
    p36_gpu_tensor_free(rt->ffn_weights);
    p36_gpu_tensor_free(rt->ffn_shared_gate);
    p36_gpu_tensor_free(rt->ffn_shared_up);
    p36_gpu_tensor_free(rt->ffn_shared_mid);
    p36_gpu_tensor_free(rt->ffn_shared_out);
    p36_gpu_tensor_free(rt->ffn_scalar);
    p36_gpu_tensor_free(rt->logits);
    p36_gpu_tensor_free(rt->top2[0]);
    p36_gpu_tensor_free(rt->top2[1]);
    p36_gpu_tensor_free(rt->topk8);
    p36_gpu_tensor_free(rt->topk64);
    p36_gpu_tensor_free(rt->minp_pack);
    p36_gpu_tensor_free(rt->scores);
    p36_gpu_tensor_free(rt->mtp_full.k);
    p36_gpu_tensor_free(rt->mtp_full.v);
    p36_gpu_tensor_free(rt->spec_logits);
    p36_gpu_tensor_free(rt->spec_tops);
    p36_gpu_tensor_free(rt->spec_pack);
    p36_gpu_tensor_free(rt->mtp_tok_embd);
    p36_gpu_tensor_free(rt->mtp_e_norm);
    p36_gpu_tensor_free(rt->mtp_h_norm);
    p36_gpu_tensor_free(rt->mtp_concat);
    p36_gpu_tensor_free(rt->mtp_cur);
    p36_gpu_tensor_free(rt->mtp_next);
    p36_gpu_tensor_free(rt->mtp_head);
    p36_gpu_tensor_free(rt->mtp_logits);
    p36_gpu_tensor *q4[] = {rt->q4_x, rt->q4_xn, rt->q4_li, rt->q4_lo, rt->q4_inj,
                            rt->q4_seq, rt->q4_ple_state, rt->q4_e_stage[0], rt->q4_e_stage[1],
                            rt->qsa_qk, rt->qsa_k, rt->qsa_q, rt->qsa_scores, rt->qsa_sel_blk,
                            rt->q4_last_h, rt->q4_ple_spec_state, rt->q4_ple_spec_seq,
                            rt->q4_mtp_cur, rt->q4_mtp_x, rt->q4_mtp_h_in, rt->q4_mtp_e_proj,
                            rt->q4_mtp_h_norm, rt->q4_mtp_tok_embd, rt->q4_mtp_e_norm};
    for (size_t i = 0; i < sizeof(q4) / sizeof(q4[0]); i++) p36_gpu_tensor_free(q4[i]);
    for (uint32_t i = 0; i < P36_Q4_SNAP_SLOTS; i++) p36_gpu_tensor_free(rt->q4_snap[i].buf);   /* stage snapshot slots */
    for (uint32_t il = 0; il <= P36_N_LAYER; il++) {
        p36_gpu_tensor_free(rt->qsa_kpool_q8[il]);
        p36_gpu_tensor_free(rt->qsa_kpool_sc[il]);
        p36_gpu_tensor_free(rt->qsa_kraw_tail[il]);
        p36_gpu_tensor_free(rt->qsa_spec_kraw_tail[il]);
        p36_gpu_tensor_free(rt->qsa_spec_qk_rows[il]);
    }
    free(rt->q4_mtp_vocab_cats);
    if (rt->mflashkv) {
        const char *st_env = getenv("P36_NVME_KV_STATS");
        if (st_env && st_env[0] && st_env[0] != '0') {
            p36_mflashkv_print_stats(rt->mflashkv, stderr);
        }
        p36_mflashkv_destroy(rt->mflashkv);
        rt->mflashkv = NULL;
    }
    p36_gpu_tensor_free(rt->mflashkv_k_pool);
    p36_gpu_tensor_free(rt->mflashkv_v_pool);
    p36_gpu_tensor_free(rt->mflashkv_k_stage);
    p36_gpu_tensor_free(rt->mflashkv_v_stage);
    p36_gpu_tensor_free(rt->mflashkv_slot_blk);
    free(rt);
}

/* GDN recurrent-state precision: f16 by default for every variant. P36_VK_RECURRENT_STATE_F16=0 keeps the
 * state in f32 (the llama.cpp type_s), =1 forces f16. quality, ssd streaming and P36_VK_STRICT_PARITY always
 * select f32. The default is a function of the variant so that one line decides it per model (Qwen4 is the
 * candidate for f32: an f16 state is rounded once per forward call, so the output depends on the prefill chunk). */
static bool p36_recur_state_f16_default(p36_variant variant) {
    switch (variant) {
    case P36_VARIANT_QWEN4EXP: return true;
    default: return true;
    }
}

static bool p36_recur_state_f16_select(p36_variant variant, bool quality, bool ssd_streaming,
                                       bool strict_parity, const char *env) {
    if (quality || ssd_streaming || strict_parity) return false;
    if (env && env[0]) return env[0] != '0';
    return p36_recur_state_f16_default(variant);
}

/* ---- SealKV cache header: the CPTC L=10 codebook and the per-layer RHT signs.
 * The codebook is rebuilt from its construction (sealkv/codebook.py build_codebook: a 10-bit
 * state hashes to one of 127 bins, each bin is a Gaussian conditional mean rounded to an
 * 8-bit E2M5 value); tests/sealkv checks it against the reference SHA-256.  Every entry is
 * exact in f16.  The signs are balanced (64 of each), Fisher-Yates over splitmix64, seeded per
 * (layer, kv head, segment): tests/sealkv/sealkv_ref.py signs_for() is the same function. */
static double p36_sealkv_icdf(double x) {
    double lo = -32.0, hi = 32.0;
    while (lo < hi) {
        const double m = (lo + hi) * 0.5;
        if (m == lo || m == hi) break;
        const double mv = 0.5 * erfc(-m * sqrt(0.5));
        if (mv == x) return m;
        if (mv < x) lo = m; else hi = m;
    }
    return lo;
}

static double p36_sealkv_pdf(double x) {
    return 0.39894228040143267793994605993438 * exp(-0.5 * x * x);
}

static void p36_sealkv_codebook(uint16_t cb[1024]) {
    double grid[256], lo[127], hi[127];
    uint32_t cnt[127] = {0}, h[1024], table[64];
    for (uint32_t w = 0; w < 1024u; w++) {
        h[w] = (((w * 0x39C0u) & 0xFFFFu) >> 10) + (((w * 0x4E00u) & 0xFFFFu) >> 10);
        cnt[h[w]]++;
    }
    uint32_t below = 0;
    for (uint32_t i = 0; i < 127u; i++) {
        lo[i] = below / 1024.0;
        below += cnt[i];
        hi[i] = below / 1024.0;
    }
    for (uint32_t i = 0; i < 63u; i++) {
        const uint32_t j = 126u - i;
        const double nl = (lo[i] + 1.0 - hi[j]) * 0.5, nh = (hi[i] + 1.0 - lo[j]) * 0.5;
        lo[i] = nl; hi[i] = nh;
        lo[j] = 1.0 - nh; hi[j] = 1.0 - nl;
    }
    for (int i = 0; i < 256; i++) grid[i] = 0.0;
    for (int i = 32; i < 127; i++) grid[i] = ldexp((double)(32 + (i & 31)), ((i >> 5) & 3) - 1 - 5);
    for (int i = 0; i < 32; i++) grid[i] = ldexp(grid[32] * i, -5);
    for (int i = 0; i < 128; i++) grid[128 + i] = -grid[i];
    for (uint32_t i = 0; i < 64u; i++) {
        const double v = (p36_sealkv_pdf(p36_sealkv_icdf(lo[i])) -
                          p36_sealkv_pdf(p36_sealkv_icdf(hi[i]))) / (hi[i] - lo[i]) * 2.0;
        uint32_t best = 0;
        for (uint32_t k = 1; k < 256u; k++) {
            if (k == 127u || k == 255u) continue;           /* NaN entries of the grid */
            if (fabs(grid[k] - v) < fabs(grid[best] - v)) best = k;
        }
        table[i] = best;
    }
    for (uint32_t w = 0; w < 1024u; w++) {
        const double v = h[w] < 64u ? grid[table[h[w]]] : -grid[table[126u - h[w]]];
        cb[w] = p36_f32_to_f16((float)v);
    }
}

static uint64_t p36_sealkv_splitmix(uint64_t *x) {
    uint64_t z = (*x += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static bool p36_sealkv_write_header(p36_gpu_tensor *t, uint32_t il) {
    uint32_t hdr[P36_SEALKV_HDR_WORDS];
    uint16_t cb[1024];
    memset(hdr, 0, sizeof(hdr));
    p36_sealkv_codebook(cb);
    for (uint32_t i = 0; i < 512u; i++) hdr[i] = (uint32_t)cb[2u * i] | ((uint32_t)cb[2u * i + 1u] << 16);
    for (uint32_t g = 0; g < 4u; g++) {
        uint64_t st = 0x5EA1C0DEull ^ ((uint64_t)il << 16) ^ ((uint64_t)(g >> 1) << 8) ^ (g & 1u);
        int8_t s[128];
        for (int i = 0; i < 128; i++) s[i] = i < 64 ? 1 : -1;
        for (int i = 127; i > 0; i--) {
            const int j = (int)(p36_sealkv_splitmix(&st) % (uint64_t)(i + 1));
            const int8_t x = s[i]; s[i] = s[j]; s[j] = x;
        }
        for (int d = 0; d < 128; d++)
            if (s[d] < 0) hdr[512u + g * 4u + (uint32_t)d / 32u] |= 1u << (d % 32);
    }
    return p36_gpu_tensor_write(t, 0, hdr, sizeof(hdr)) != 0;
}

static p36_vulkan_runtime *p36_vulkan_runtime_create(int ctx_size,
                                                     uint32_t prefill_cap,
                                                     bool enable_mtp,
                                                     bool enable_spec,
                                                     bool quality,
                                                     bool ssd_streaming,
                                                     p36_kv_cache_type cache_type_k,
                                                     p36_kv_cache_type cache_type_v,
                                                     uint32_t layer_lo,
                                                     uint32_t layer_hi,
                                                     uint64_t nvme_kv_ram_mib,
                                                     const char *nvme_kv_path) {
    p36_vulkan_runtime *rt;
    uint64_t state_dim;
    uint64_t hist_rows;
    uint32_t kv_cap;
    if (ctx_size <= 0 || !p36_gpu_init()) return NULL;
    if (g_p36_shape.variant == P36_VARIANT_INKLING2_LOOP) {
        return p36_inkling2_vulkan_runtime_create(ctx_size, prefill_cap);
    }
    if (g_p36_shape.variant == P36_VARIANT_MUSE_GLIMMER) {
        return p36_mg_vulkan_runtime_create(ctx_size, prefill_cap);
    }
    P36X(if (p36x_qfn_on()) return p36x_qfn_runtime_create(ctx_size, layer_lo, layer_hi);)
    if (layer_hi > P36_N_LAYER || layer_lo >= layer_hi) {
        layer_lo = 0;
        layer_hi = P36_N_LAYER;
    }
    /* A stage that stops before the last layer has no head and no MTP layer. */
    const bool last_stage = layer_hi == P36_N_LAYER;
    const bool owns_ple = p36_qwen4_range_has(layer_lo, layer_hi, P36_Q4_PLE_LAYER);
    if (!last_stage) enable_mtp = false;
    /* Every stage of a pipeline needs the verify snapshot and replay buffers: the partial accept of
     * a verify (p36_qwen4_stage_commit) runs on each stage, MTP head or not. */
    if (layer_lo != 0u || !last_stage) enable_spec = true;
    const bool sealkv = p36_kv_is_sealkv(cache_type_k) || p36_kv_is_sealkv(cache_type_v);
    const bool nvme_kv_active = (nvme_kv_ram_mib > 0u);
    if (nvme_kv_active) {
        const char *qd = getenv("P36_QSA_DISABLE");
        const char *why = NULL;
        if (sealkv) why = "cannot be combined with SealKV KV caches";
        else if (g_p36_shape.variant != P36_VARIANT_QWEN4EXP) why = "only Qwen4 (qwen4exp) models";
        else if (quality) why = "not with --quality (needs the QSA attention kernels)";
        else if (ssd_streaming) why = "not with SSD streaming";
        else if (layer_lo != 0u || layer_hi != P36_N_LAYER) why = "not with pipeline stage layer slicing";
        else if (P36_N_HEAD_DIM != 256u || P36_N_VALUE_DIM != 256u || P36_N_HEAD != P36_N_HEAD_KV * 8u)
            why = "needs head_dim 256 and GQA-8";
        else if (qd && qd[0] == '1') why = "needs QSA (unset P36_QSA_DISABLE)";
        else if ((cache_type_k != P36_KV_CACHE_F16 && cache_type_k != P36_KV_CACHE_Q8_0 && cache_type_k != P36_KV_CACHE_Q4_0) ||
                 (cache_type_v != P36_KV_CACHE_F16 && cache_type_v != P36_KV_CACHE_Q8_0 && cache_type_v != P36_KV_CACHE_Q4_0))
            why = "supports only f16, q8_0, and q4_0 KV cache types";
        if (why) {
            fprintf(stderr, "p36: --nvme-kv-ram-mib %s\n", why);
            return NULL;
        }
    }
    if (sealkv) {
        const char *qd = getenv("P36_QSA_DISABLE");
        const char *why = NULL;
        if (!p36_kv_is_sealkv(cache_type_k) || !p36_kv_is_sealkv(cache_type_v))
            why = "K and V must both be sealkv4 or sealkv2";
        else if (g_p36_shape.variant != P36_VARIANT_QWEN4EXP) why = "only Qwen4 (qwen4exp) models";
        else if (quality) why = "not with --quality (needs the QSA attention kernels)";
        else if (ssd_streaming) why = "not with SSD streaming";
        else if (P36_N_HEAD_DIM != 256u || P36_N_VALUE_DIM != 256u || P36_N_HEAD != P36_N_HEAD_KV * 8u)
            why = "needs head_dim 256 and GQA-8";
        else if (qd && qd[0] == '1') why = "needs QSA (unset P36_QSA_DISABLE)";
        if (why) {
            fprintf(stderr, "p36: SealKV KV cache: %s\n", why);
            return NULL;
        }
    }
    /* SealKV covers the trunk full-attention layers only; the MTP layer keeps q8_0/q4_0. */
    const p36_kv_cache_type mtp_type_k = sealkv ? P36_KV_CACHE_Q8_0 : cache_type_k;
    const p36_kv_cache_type mtp_type_v = sealkv ? P36_KV_CACHE_Q4_0 : cache_type_v;
    uint32_t k_row_bytes = p36_kv_cache_row_bytes(cache_type_k, P36_N_HEAD_KV * P36_N_HEAD_DIM);
    uint32_t v_row_bytes = p36_kv_cache_row_bytes(cache_type_v, P36_N_HEAD_KV * P36_N_VALUE_DIM);
    const uint32_t mtp_k_row_bytes = p36_kv_cache_row_bytes(mtp_type_k, P36_N_HEAD_KV * P36_N_HEAD_DIM);
    const uint32_t mtp_v_row_bytes = p36_kv_cache_row_bytes(mtp_type_v, P36_N_HEAD_KV * P36_N_VALUE_DIM);
    if (!k_row_bytes || !v_row_bytes) return NULL;
    rt = xcalloc(1, sizeof(*rt));
    kv_cap = p36_kv_initial_cap(ctx_size);
    if (prefill_cap < 1) prefill_cap = 1;
    rt->prefill_cap = prefill_cap;
    rt->mtp_enabled = enable_mtp;
    rt->layer_lo = layer_lo;
    rt->layer_hi = layer_hi;
    /* Verify scratch is shared: prompt lookup speculates without an MTP head. */
    const bool spec_scratch = enable_mtp || enable_spec;
    {
        const char *env = getenv("P36_VK_RECURRENT_CONV_DECODE");
        rt->recur_conv_fused = !quality && !ssd_streaming &&
                               (!env || !env[0] || env[0] != '0');
    }
    {
        const char *env = getenv("P36_VK_RECURRENT_STATE_F16");
        rt->recur_state_f16 = p36_recur_state_f16_select(g_p36_shape.variant, quality, ssd_streaming,
                                                         getenv("P36_VK_STRICT_PARITY") != NULL, env);
        static int g_gdn_state_logged = -1;
        const int mode_key = (rt->recur_state_f16 ? 1 : 0) | ((env && env[0]) ? 2 : 0);
        if (__atomic_exchange_n(&g_gdn_state_logged, mode_key, __ATOMIC_RELAXED) != mode_key) {
            fprintf(stderr, "p36: GDN recurrent state %s (%s)\n", rt->recur_state_f16 ? "f16" : "f32",
                    (env && env[0]) ? "env" : "default");
        }
    }
    state_dim = (uint64_t)P36_N_SSM_STATE * P36_N_SSM_STATE * P36_N_SSM_DT_RANK;
    hist_rows = P36_N_SSM_CONV - 1u;
    /* Activation scratch carries prefill_cap token rows for batched prefill;
     * single-token decode just uses row 0. */
#define P36_GPU_ALLOC_F32(field, n) do { \
        rt->field = p36_gpu_tensor_alloc((uint64_t)(n) * prefill_cap * sizeof(float)); \
        if (!rt->field) goto fail; \
    } while (0)
#define P36_GPU_ALLOC_SCRATCH_F32(field, n) do { \
        rt->field = quality ? \
            p36_gpu_tensor_alloc((uint64_t)(n) * prefill_cap * sizeof(float)) : \
            p36_gpu_tensor_alloc_scratch((uint64_t)(n) * prefill_cap * sizeof(float)); \
        if (!rt->field) goto fail; \
    } while (0)
#define P36_GPU_ALLOC_U32(field, n) do { \
        rt->field = p36_gpu_tensor_alloc((uint64_t)(n) * prefill_cap * sizeof(uint32_t)); \
        if (!rt->field) goto fail; \
    } while (0)
#define P36_GPU_ALLOC_MTP_F32(field, n) do { \
        rt->field = p36_gpu_tensor_alloc((uint64_t)(n) * sizeof(float)); \
        if (!rt->field) goto fail; \
    } while (0)
    P36_GPU_ALLOC_F32(hidden, P36_N_EMBD);
    P36_GPU_ALLOC_F32(next_hidden, P36_N_EMBD);
    P36_GPU_ALLOC_F32(embed_stage[0], P36_N_EMBD);
    P36_GPU_ALLOC_F32(embed_stage[1], P36_N_EMBD);
    P36_GPU_ALLOC_SCRATCH_F32(norm, P36_N_EMBD);
    rt->last_h = p36_gpu_tensor_alloc((uint64_t)P36_N_EMBD * sizeof(float));
    if (!rt->last_h) goto fail;
    rt->last_h_raw = p36_gpu_tensor_alloc((uint64_t)P36_N_EMBD * sizeof(float));
    if (!rt->last_h_raw) goto fail;
    uint32_t q8_width = P36_MODEL_DENSE && P36_N_FF_SHARED > P36_N_EMBD ?
        P36_N_FF_SHARED : P36_N_EMBD;
    rt->inp_q8 = quality ?
        p36_gpu_tensor_alloc((uint64_t)((q8_width + P36_QK_K - 1u) / P36_QK_K) * P36_VK_Q8_K_BYTES * prefill_cap) :
        p36_gpu_tensor_alloc_scratch((uint64_t)((q8_width + P36_QK_K - 1u) / P36_QK_K) * P36_VK_Q8_K_BYTES * prefill_cap);
    if (!rt->inp_q8) goto fail;
    P36_GPU_ALLOC_SCRATCH_F32(attn_qg, P36_N_HEAD * P36_N_HEAD_DIM * 2u);
    P36_GPU_ALLOC_SCRATCH_F32(attn_q, P36_N_HEAD * P36_N_HEAD_DIM);
    P36_GPU_ALLOC_SCRATCH_F32(attn_k, P36_N_HEAD_KV * P36_N_HEAD_DIM);
    P36_GPU_ALLOC_SCRATCH_F32(attn_v, P36_N_HEAD_KV * P36_N_VALUE_DIM);
    P36_GPU_ALLOC_SCRATCH_F32(attn_out, P36_N_SSM_INNER);
    if (g_p36_hadamard.enabled) {
        uint32_t had_width = P36_N_EMBD;
        uint64_t signs_total = 0;
        if (P36_N_FF_SHARED > had_width) had_width = P36_N_FF_SHARED;
        if (P36_N_SSM_INNER > had_width) had_width = P36_N_SSM_INNER;
        if (P36_N_SSM_CONV_DIM > had_width) had_width = P36_N_SSM_CONV_DIM;
        {
            uint64_t q8_bytes = (uint64_t)((had_width + P36_QK_K - 1u) / P36_QK_K) *
                                P36_VK_Q8_K_BYTES * prefill_cap;
            rt->had_q8 = quality ? p36_gpu_tensor_alloc(q8_bytes)
                                 : p36_gpu_tensor_alloc_scratch(q8_bytes);
            if (!rt->had_q8) goto fail;
        }
        for (uint32_t i = 0; i < g_p36_hadamard.n_widths; i++) {
            signs_total += g_p36_hadamard.widths[i];
        }
        rt->had_signs = p36_gpu_tensor_alloc(signs_total * sizeof(float));
        if (!rt->had_signs) goto fail;
        {
            float *sp = (float *)p36_gpu_tensor_contents(rt->had_signs);
            uint64_t off = 0;
            if (!sp) goto fail;
            for (uint32_t i = 0; i < g_p36_hadamard.n_widths; i++) {
                memcpy(sp + off, g_p36_hadamard.signs[i],
                       (size_t)g_p36_hadamard.widths[i] * sizeof(float));
                off += g_p36_hadamard.widths[i];
            }
        }
    }
    /* A layer is attention or recurrent, never both. These equal-sized
     * views remove 64 MiB of mutually exclusive 1024-row scratch. */
    rt->recur_qkv = p36_gpu_tensor_view(rt->attn_qg, 0,
        (uint64_t)P36_N_SSM_CONV_DIM * prefill_cap * sizeof(float));
    if (!rt->recur_qkv) goto fail;
    if (!rt->recur_conv_fused)
        P36_GPU_ALLOC_F32(recur_window, (uint64_t)P36_N_SSM_CONV * P36_N_SSM_CONV_DIM);
    /* PLE consumes the sequence and saves its history (and verify rows)
     * before the layer mixer. Recurrent convolution can then overwrite it.
     * Stages without PLE still need their own convolution scratch. */
    if (g_p36_shape.variant == P36_VARIANT_QWEN4EXP && owns_ple) {
        const uint64_t row = (uint64_t)P36_Q4_HC * P36_N_EMBD * sizeof(float);
        rt->q4_seq = p36_gpu_tensor_alloc((9u + prefill_cap) * row);
        if (!rt->q4_seq) goto fail;
        rt->recur_conv = p36_gpu_tensor_view(rt->q4_seq, 0,
            (uint64_t)P36_N_SSM_CONV_DIM * prefill_cap * sizeof(float));
        if (!rt->recur_conv) goto fail;
    } else if (!P36_MODEL_DENSE) {
        P36_GPU_ALLOC_F32(recur_conv, P36_N_SSM_CONV_DIM);
    }
    rt->recur_z = p36_gpu_tensor_view(rt->attn_q, 0,
        (uint64_t)P36_N_SSM_INNER * prefill_cap * sizeof(float));
    if (!rt->recur_z) goto fail;
    if (!P36_MODEL_DENSE) {
        P36_GPU_ALLOC_F32(recur_alpha, P36_N_SSM_DT_RANK);
        P36_GPU_ALLOC_F32(recur_beta, P36_N_SSM_DT_RANK);
        P36_GPU_ALLOC_F32(recur_gb, P36_N_SSM_DT_RANK * 2u);
    }
    /* The CPU delta-QK fallback needs mapped outputs. */
    const char *gpu_recur = getenv("P36_VK_GPU_RECURRENT");
    const bool hc_qk = g_p36_shape.variant == P36_VARIANT_QWEN4EXP &&
                       !quality && (!gpu_recur || gpu_recur[0] != '0');
    if (P36_MODEL_DENSE) {
        rt->recur_q = p36_gpu_tensor_view(rt->attn_qg, 0,
            (uint64_t)P36_N_SSM_INNER * prefill_cap * sizeof(float));
        rt->recur_k = p36_gpu_tensor_view(rt->attn_qg,
            (uint64_t)P36_N_SSM_INNER * prefill_cap * sizeof(float),
            (uint64_t)P36_N_SSM_INNER * prefill_cap * sizeof(float));
        if (!rt->recur_q || !rt->recur_k) goto fail;
    } else if (!hc_qk) {
        P36_GPU_ALLOC_F32(recur_q, P36_N_SSM_INNER);
        P36_GPU_ALLOC_F32(recur_k, P36_N_SSM_INNER);
    }
    if (!P36_MODEL_DENSE)
        P36_GPU_ALLOC_F32(recur_v, P36_N_SSM_INNER);
    rt->recur_proj = p36_gpu_tensor_view(rt->attn_out, 0,
        (uint64_t)P36_N_SSM_INNER * prefill_cap * sizeof(float));
    if (!rt->recur_proj) goto fail;
    if (P36_MODEL_DENSE) {
        P36_GPU_ALLOC_SCRATCH_F32(ffn_shared_gate, P36_N_FF_SHARED);
        P36_GPU_ALLOC_SCRATCH_F32(ffn_shared_up, P36_N_FF_SHARED);
        {
            uint64_t offset = 0;
#define P36_GPU_ALIAS_DENSE_RECUR(field, n) do { \
            uint64_t alias_bytes = (uint64_t)(n) * prefill_cap * sizeof(float); \
            rt->field = p36_gpu_tensor_view(rt->ffn_shared_gate, offset, alias_bytes); \
            if (!rt->field) goto fail; \
            offset += alias_bytes; \
        } while (0)
            P36_GPU_ALIAS_DENSE_RECUR(recur_conv, P36_N_SSM_CONV_DIM);
            P36_GPU_ALIAS_DENSE_RECUR(recur_v, P36_N_SSM_INNER);
#undef P36_GPU_ALIAS_DENSE_RECUR
        }
        /* Own buffers, not aliases of the scratch root: beta, alpha and the
         * gates are independent writes, and on one root the hazard tracker
         * sees a write-after-write and drains the queue between them. */
        P36_GPU_ALLOC_F32(recur_alpha, P36_N_SSM_DT_RANK);
        P36_GPU_ALLOC_F32(recur_beta, P36_N_SSM_DT_RANK);
        P36_GPU_ALLOC_F32(recur_gb, P36_N_SSM_DT_RANK * 2u);
        rt->ffn_shared_mid = p36_gpu_tensor_view(
            rt->ffn_shared_gate, 0,
            (uint64_t)P36_N_FF_SHARED * prefill_cap * sizeof(float));
        if (!rt->ffn_shared_mid) goto fail;
    } else {
        P36_GPU_ALLOC_F32(ffn_gate_logits, P36_N_EXPERT);
        P36_GPU_ALLOC_U32(ffn_selected, P36_N_EXPERT_USED);
        P36_GPU_ALLOC_F32(ffn_weights, P36_N_EXPERT_USED);
        P36_GPU_ALLOC_SCRATCH_F32(ffn_shared_gate, P36_N_FF_SHARED);
        P36_GPU_ALLOC_SCRATCH_F32(ffn_shared_up, P36_N_FF_SHARED);
        P36_GPU_ALLOC_SCRATCH_F32(ffn_shared_mid, P36_N_FF_SHARED);
        P36_GPU_ALLOC_SCRATCH_F32(ffn_shared_out, P36_N_EMBD);
        P36_GPU_ALLOC_SCRATCH_F32(ffn_scalar, 1);
    }
    if (g_p36_shape.variant == P36_VARIANT_QWEN4EXP) {
        const uint32_t hc_dim = P36_Q4_HC * P36_N_EMBD;
        P36_GPU_ALLOC_F32(q4_x, hc_dim);
        P36_GPU_ALLOC_SCRATCH_F32(q4_xn, hc_dim);
        /* In both the single and batched paths PLE and HC finish before
         * attention/GDN starts. The next HC mix reads next_hidden, never
         * QG/QKV or V. Keep the original roots for range hazard tracking. */
        rt->q4_gate = p36_gpu_tensor_view(rt->attn_qg, 0,
            (uint64_t)hc_dim * prefill_cap * sizeof(float));
        rt->q4_v = p36_gpu_tensor_view(rt->recur_v, 0,
            (uint64_t)P36_N_EMBD * prefill_cap * sizeof(float));
        if (!rt->q4_gate || !rt->q4_v) goto fail;
        P36_GPU_ALLOC_F32(q4_li, P36_Q4_HC_LOW_RANK + P36_Q4_HC);
        P36_GPU_ALLOC_F32(q4_lo, P36_Q4_HC_LOW_RANK);
        P36_GPU_ALLOC_F32(q4_inj, P36_Q4_HC);
        P36_GPU_ALLOC_F32(q4_e_stage[0], P36_Q4_PLE_HEADS * P36_Q4_PLE_DIM);
        P36_GPU_ALLOC_F32(q4_e_stage[1], P36_Q4_PLE_HEADS * P36_Q4_PLE_DIM);
        if (hc_qk) {
            /* Both the PLE gate and HC reduction have finished with xn.
             * GDN writes disjoint Q and K, then consumes both in delta_net
             * before the next HC normalization writes xn again. */
            const uint64_t bytes = (uint64_t)P36_N_SSM_INNER * prefill_cap * sizeof(float);
            rt->recur_q = p36_gpu_tensor_view(rt->q4_xn, 0, bytes);
            rt->recur_k = p36_gpu_tensor_view(rt->q4_xn, bytes, bytes);
            if (!rt->recur_q || !rt->recur_k) goto fail;
        }
        /* conv history (9 rows, (kernel-1) * dilation 3) + this chunk.  PLE state only on the
         * stage that owns the PLE layer. */
        if (owns_ple) {
            rt->q4_ple_state = p36_gpu_tensor_alloc((uint64_t)9u * hc_dim * sizeof(float));
            if (!rt->q4_ple_state || !p36_gpu_tensor_zero(rt->q4_ple_state)) goto fail;
        }
        rt->q4_last_h = p36_gpu_tensor_alloc_readback((uint64_t)hc_dim * sizeof(float));
        if (!rt->q4_last_h || !p36_gpu_tensor_zero(rt->q4_last_h)) goto fail;
        if (spec_scratch && owns_ple) {
            rt->q4_ple_spec_state = p36_gpu_tensor_alloc((uint64_t)9u * hc_dim * sizeof(float));
            rt->q4_ple_spec_seq   = p36_gpu_tensor_alloc((uint64_t)(9u + P36_MTP_MAX_DRAFT) * hc_dim * sizeof(float));
            if (!rt->q4_ple_spec_state || !rt->q4_ple_spec_seq) goto fail;
        }
        if (enable_mtp) {
            const uint32_t mcap = prefill_cap < 64u ? prefill_cap : 64u;
            rt->q4_mtp_cur      = p36_gpu_tensor_alloc((uint64_t)hc_dim * sizeof(float));
            rt->q4_mtp_x        = p36_gpu_tensor_alloc((uint64_t)mcap * hc_dim * sizeof(float));
            rt->q4_mtp_h_in     = p36_gpu_tensor_alloc((uint64_t)mcap * hc_dim * sizeof(float));
            rt->q4_mtp_h_norm   = p36_gpu_tensor_alloc((uint64_t)mcap * hc_dim * sizeof(float));
            rt->q4_mtp_e_proj   = p36_gpu_tensor_alloc((uint64_t)mcap * P36_N_EMBD * sizeof(float));
            rt->q4_mtp_tok_embd = p36_gpu_tensor_alloc((uint64_t)mcap * P36_N_EMBD * sizeof(float));
            rt->q4_mtp_e_norm   = p36_gpu_tensor_alloc((uint64_t)mcap * P36_N_EMBD * sizeof(float));
            if (!rt->q4_mtp_cur || !rt->q4_mtp_x || !rt->q4_mtp_h_in || !rt->q4_mtp_h_norm ||
                !rt->q4_mtp_e_proj || !rt->q4_mtp_tok_embd || !rt->q4_mtp_e_norm) goto fail;
        }

        const char *qsa_dis = getenv("P36_QSA_DISABLE");
        /* SealKV and MFlashKV always run the QSA kernels (they select every block below 2048 keys). */
        if ((ctx_size > 2048 || sealkv || nvme_kv_active) && (!qsa_dis || qsa_dis[0] != '1')) {
            const uint32_t max_blk = ((uint32_t)ctx_size + 3u) >> 2u;
            const uint32_t sc_rows = prefill_cap < 64u ? prefill_cap : 64u;
            rt->qsa_max_blocks = max_blk;
            rt->qsa_qk      = p36_gpu_tensor_alloc((uint64_t)prefill_cap * 640u * sizeof(float));
            rt->qsa_k       = p36_gpu_tensor_alloc((uint64_t)prefill_cap * 128u * sizeof(float));
            rt->qsa_q       = p36_gpu_tensor_alloc((uint64_t)prefill_cap * 512u * sizeof(float));
            rt->qsa_scores  = p36_gpu_tensor_alloc((uint64_t)sc_rows * max_blk * sizeof(float));
            rt->qsa_sel_blk = p36_gpu_tensor_alloc((uint64_t)prefill_cap * 512u * sizeof(uint32_t));
            if (!rt->qsa_qk || !rt->qsa_k || !rt->qsa_q || !rt->qsa_scores || !rt->qsa_sel_blk) goto fail;
            for (uint32_t il = 0; il <= P36_N_LAYER; il++) {
                if (il < P36_N_LAYER && !p36_layer_is_full_attention(il)) continue;
                if (il < P36_N_LAYER && !p36_qwen4_range_has(layer_lo, layer_hi, il)) continue;
                if (il == P36_N_LAYER && !enable_mtp) continue;
                rt->qsa_kpool_q8[il]  = p36_gpu_tensor_alloc((uint64_t)max_blk * 128u);
                rt->qsa_kpool_sc[il]  = p36_gpu_tensor_alloc((uint64_t)max_blk * sizeof(float));
                rt->qsa_kraw_tail[il] = p36_gpu_tensor_alloc(4u * 128u * sizeof(float));
                if (!rt->qsa_kpool_q8[il] || !rt->qsa_kpool_sc[il] || !rt->qsa_kraw_tail[il] ||
                    !p36_gpu_tensor_zero(rt->qsa_kraw_tail[il])) goto fail;
                if (spec_scratch) {
                    rt->qsa_spec_kraw_tail[il] = p36_gpu_tensor_alloc(4u * 128u * sizeof(float));
                    if (il < P36_N_LAYER) {
                        rt->qsa_spec_qk_rows[il] = p36_gpu_tensor_alloc((uint64_t)P36_MTP_MAX_DRAFT * 640u * sizeof(float));
                        if (!rt->qsa_spec_qk_rows[il]) goto fail;
                    }
                    if (!rt->qsa_spec_kraw_tail[il]) goto fail;
                }
            }
        }
    }
    /* The fused attention path never touches the scores scratch; skipping it
     * saves ctx_size * n_head * prefill_cap floats (128 MiB at ctx 32k). */
    if (!p36_gpu_attn_fused_enabled())
        P36_GPU_ALLOC_SCRATCH_F32(scores, (uint64_t)ctx_size * P36_N_HEAD);
    rt->logits = p36_gpu_tensor_alloc_readback((uint64_t)P36_N_VOCAB * sizeof(float));
    rt->top2[0] = p36_gpu_tensor_alloc_readback(2u * sizeof(int32_t));
    rt->top2[1] = p36_gpu_tensor_alloc_readback(2u * sizeof(int32_t));
    rt->topk8 = p36_gpu_tensor_alloc_readback(8u * (sizeof(int32_t) + sizeof(float)));
    rt->topk64 = p36_gpu_tensor_alloc_readback(64u * (sizeof(int32_t) + sizeof(float)));
    rt->minp_pack = p36_gpu_tensor_alloc_readback(P36_GPU_MINP_BYTES(P36_N_VOCAB));
    if (!rt->logits || !rt->top2[0] || !rt->top2[1] || !rt->topk8 || !rt->minp_pack) goto fail;
    uint32_t n_mflash_layers = 0u;
    const bool mtp_paged = nvme_kv_active && enable_mtp &&
                           mtp_k_row_bytes == k_row_bytes &&
                           mtp_v_row_bytes == v_row_bytes;
    uint32_t mflash_pool_slots = 0u;
    if (nvme_kv_active) {
        for (uint32_t il = layer_lo; il < layer_hi; il++) {
            if (p36_layer_is_full_attention(il)) n_mflash_layers++;
        }
        if (mtp_paged) n_mflash_layers++;
        if (n_mflash_layers == 0u || n_mflash_layers > P36_MFKV_MAX_LAYERS) {
            fprintf(stderr, "p36: --nvme-kv-ram-mib unsupported full-attention layer count %u\n", n_mflash_layers);
            goto fail;
        }
        const uint32_t max_blk = ((uint32_t)ctx_size + 3u) >> 2u;
        const uint32_t req_mib = nvme_kv_ram_mib > UINT32_MAX ? UINT32_MAX : (uint32_t)nvme_kv_ram_mib;
        mflash_pool_slots = p36_mflashkv_slots_for_mib(req_mib, k_row_bytes, v_row_bytes, n_mflash_layers);
        p36_mflashkv_config mcfg = {
            .n_layers = n_mflash_layers,
            .max_blocks_per_layer = max_blk,
            .k_row_bytes = k_row_bytes,
            .v_row_bytes = v_row_bytes,
            .pool_slots = mflash_pool_slots,
            .backing_path = nvme_kv_path,
            .use_o_direct = true,
        };
        rt->mflashkv = p36_mflashkv_create(&mcfg);
        if (!rt->mflashkv) {
            fprintf(stderr, "p36: --nvme-kv-ram-mib failed to initialize MFlashKV paged NVMe KV engine\n");
            goto fail;
        }
        rt->mflashkv_n_layers = n_mflash_layers;
        rt->mflashkv_k_pool = p36_gpu_tensor_alloc_readback((uint64_t)mflash_pool_slots * 4u * k_row_bytes);
        rt->mflashkv_v_pool = p36_gpu_tensor_alloc_readback((uint64_t)mflash_pool_slots * 4u * v_row_bytes);
        rt->mflashkv_k_stage = p36_gpu_tensor_alloc_readback((uint64_t)prefill_cap * k_row_bytes);
        rt->mflashkv_v_stage = p36_gpu_tensor_alloc_readback((uint64_t)prefill_cap * v_row_bytes);
        rt->mflashkv_slot_blk = p36_gpu_tensor_alloc_readback((uint64_t)prefill_cap * P36_MFKV_SLOT_STRIDE * sizeof(uint32_t));
        if (!rt->mflashkv_k_pool || !rt->mflashkv_v_pool ||
            !rt->mflashkv_k_stage || !rt->mflashkv_v_stage ||
            !rt->mflashkv_slot_blk) {
            goto fail;
        }
    }
    if (enable_mtp) {
        rt->mtp_full.type_k = mtp_type_k;
        rt->mtp_full.type_v = mtp_type_v;
        rt->mtp_full.k_row_bytes = mtp_k_row_bytes;
        rt->mtp_full.v_row_bytes = mtp_v_row_bytes;
        if (mtp_paged) {
            rt->mtp_full.cap = (uint32_t)ctx_size;
            rt->mtp_full.paged = true;
            rt->mtp_full.k = NULL;
            rt->mtp_full.v = NULL;
        } else {
            rt->mtp_full.cap = kv_cap;
            rt->mtp_full.k = p36_gpu_tensor_alloc_uninitialized((uint64_t)kv_cap * mtp_k_row_bytes);
            rt->mtp_full.v = p36_gpu_tensor_alloc_uninitialized((uint64_t)kv_cap * mtp_v_row_bytes);
            if (!rt->mtp_full.k || !rt->mtp_full.v) goto fail;
        }
        P36_GPU_ALLOC_MTP_F32(mtp_tok_embd, P36_N_EMBD);
        P36_GPU_ALLOC_MTP_F32(mtp_e_norm, P36_N_EMBD);
        P36_GPU_ALLOC_MTP_F32(mtp_h_norm, P36_N_EMBD);
        P36_GPU_ALLOC_MTP_F32(mtp_concat, P36_N_EMBD * 2u);
        P36_GPU_ALLOC_MTP_F32(mtp_cur, P36_N_EMBD);
        P36_GPU_ALLOC_MTP_F32(mtp_next, P36_N_EMBD);
        P36_GPU_ALLOC_MTP_F32(mtp_head, P36_N_EMBD);
        rt->mtp_logits = p36_gpu_tensor_alloc_readback((uint64_t)P36_N_VOCAB * sizeof(float));
        if (!rt->mtp_logits) goto fail;
    }
    if (spec_scratch && last_stage) {
        rt->spec_logits = p36_gpu_tensor_alloc_readback((uint64_t)P36_MTP_MAX_DRAFT * P36_N_VOCAB * sizeof(float));
        rt->spec_tops = p36_gpu_tensor_alloc_readback((uint64_t)P36_MTP_MAX_DRAFT * 2u * sizeof(int32_t));
        rt->spec_pack = p36_gpu_tensor_alloc_readback(P36_GPU_SPEC_PACK_BYTES(P36_MTP_MAX_DRAFT));
        if (!rt->spec_logits || !rt->spec_tops || !rt->spec_pack) goto fail;
    }
    uint32_t compact_idx = 0u;
    for (uint32_t il = layer_lo; il < layer_hi; il++) {
        if (p36_layer_is_full_attention(il)) {
            rt->full[il].type_k = cache_type_k;
            rt->full[il].type_v = cache_type_v;
            rt->full[il].k_row_bytes = k_row_bytes;
            rt->full[il].v_row_bytes = v_row_bytes;
            if (nvme_kv_active) {
                rt->full[il].cap = (uint32_t)ctx_size;
                rt->full[il].paged = true;
                rt->full[il].mflash_layer = compact_idx++;
                rt->full[il].k = NULL;
                rt->full[il].v = NULL;
            } else if (sealkv) {
                const uint32_t ring = p36_sealkv_ring(prefill_cap);
                rt->full[il].cap = kv_cap;
                rt->full[il].ring = ring;
                rt->full[il].k = p36_gpu_tensor_alloc_uninitialized(p36_sealkv_bytes(cache_type_k, ring, kv_cap));
                rt->full[il].v = p36_gpu_tensor_alloc_uninitialized(p36_sealkv_bytes(cache_type_v, ring, kv_cap));
                if (!rt->full[il].k || !rt->full[il].v ||
                    !p36_sealkv_write_header(rt->full[il].k, il) ||
                    !p36_sealkv_write_header(rt->full[il].v, il)) goto fail;
            } else {
                rt->full[il].cap = kv_cap;
                rt->full[il].k = p36_gpu_tensor_alloc_uninitialized((uint64_t)kv_cap * k_row_bytes);
                rt->full[il].v = p36_gpu_tensor_alloc_uninitialized((uint64_t)kv_cap * v_row_bytes);
            }
            if (!nvme_kv_active && (!rt->full[il].k || !rt->full[il].v)) goto fail;
        } else {
            rt->recurrent[il].conv = p36_gpu_tensor_alloc(hist_rows * P36_N_SSM_CONV_DIM * sizeof(float));
            rt->recurrent[il].state = p36_gpu_tensor_alloc(
                state_dim * (rt->recur_state_f16 ? sizeof(uint16_t) : sizeof(float)));
            if (!rt->recurrent[il].conv || !rt->recurrent[il].state) goto fail;
            if (spec_scratch) {
                rt->spec_recurrent[il].conv = p36_gpu_tensor_alloc(hist_rows * P36_N_SSM_CONV_DIM * sizeof(float));
                rt->spec_recurrent[il].state = p36_gpu_tensor_alloc(
                    state_dim * (rt->recur_state_f16 ? sizeof(uint16_t) : sizeof(float)));
                rt->spec_recur_qkv[il] = p36_gpu_tensor_alloc(
                    (uint64_t)P36_MTP_MAX_DRAFT * P36_N_SSM_CONV_DIM * sizeof(float));
                rt->spec_recur_gb[il] = p36_gpu_tensor_alloc(
                    (uint64_t)P36_MTP_MAX_DRAFT * P36_N_SSM_DT_RANK * 2u * sizeof(float));
                if (!rt->spec_recurrent[il].conv || !rt->spec_recurrent[il].state ||
                    !rt->spec_recur_qkv[il] || !rt->spec_recur_gb[il]) goto fail;
            }
        }
    }
    if (mtp_paged) {
        rt->mtp_full.mflash_layer = compact_idx++;
    }
    if (!p36_vulkan_runtime_reset(rt)) goto fail;
    if (nvme_kv_active) {
        p36_mflashkv_stats mst;
        p36_mflashkv_get_stats(rt->mflashkv, &mst);
        const double pool_mib = ((double)mflash_pool_slots * 4.0 *
                                 ((double)k_row_bytes + (double)v_row_bytes)) / (1024.0 * 1024.0);
        fprintf(stderr,
                "p36: MFlashKV paged NVMe KV enabled: %u slots (%.1f MiB RAM pool, %u layers, ctx %d, page %u B, io_uring=%d o_direct=%d)\n",
                mflash_pool_slots, pool_mib, n_mflash_layers, ctx_size,
                p36_mflashkv_page_bytes(rt->mflashkv),
                mst.using_io_uring ? 1 : 0, mst.using_o_direct ? 1 : 0);
    }
#undef P36_GPU_ALLOC_F32
#undef P36_GPU_ALLOC_SCRATCH_F32
#undef P36_GPU_ALLOC_U32
#undef P36_GPU_ALLOC_MTP_F32
    return rt;
fail:
#undef P36_GPU_ALLOC_F32
#undef P36_GPU_ALLOC_SCRATCH_F32
#undef P36_GPU_ALLOC_U32
#undef P36_GPU_ALLOC_MTP_F32
    p36_vulkan_runtime_free(rt);
    return NULL;
}

static bool p36_vulkan_cache_resize(p36_vulkan_full_attn_cache *c,
                                     uint32_t cap, uint32_t rows) {
    p36_gpu_tensor *k, *v;
    if (!c || !cap || cap == c->cap || rows > c->cap || rows > cap) return false;
    p36_gpu_trim_scratch();
    const bool sk = p36_kv_is_sealkv(c->type_k);
    /* SealKV: header + high-precision rows + the blocks of the first `rows` positions, a prefix */
    const uint64_t kb = sk ? p36_sealkv_bytes(c->type_k, c->ring, cap) : (uint64_t)cap * c->k_row_bytes;
    const uint64_t vb = sk ? p36_sealkv_bytes(c->type_v, c->ring, cap) : (uint64_t)cap * c->v_row_bytes;
    const uint64_t kc = sk ? p36_sealkv_bytes(c->type_k, c->ring, rows) : (uint64_t)rows * c->k_row_bytes;
    const uint64_t vc = sk ? p36_sealkv_bytes(c->type_v, c->ring, rows) : (uint64_t)rows * c->v_row_bytes;
    k = p36_gpu_tensor_alloc_uninitialized(kb);
    v = p36_gpu_tensor_alloc_uninitialized(vb);
    if (!k || !v) goto fail;
    if ((rows || sk) &&
        (!p36_gpu_tensor_copy(k, 0, c->k, 0, kc) ||
         !p36_gpu_tensor_copy(v, 0, c->v, 0, vc))) goto fail;
    if (!p36_gpu_synchronize()) goto fail;
    p36_gpu_tensor_free(c->k);
    p36_gpu_tensor_free(c->v);
    c->k = k;
    c->v = v;
    c->cap = cap;
    return true;
fail:
    p36_gpu_tensor_free(k);
    p36_gpu_tensor_free(v);
    return false;
}

static bool p36_vulkan_runtime_reserve_kv(p36_vulkan_runtime *rt,
                                          uint32_t need, uint32_t limit,
                                          uint32_t rows) {
    if (!rt || need > limit || rows > need) return false;
    P36X(if (rt->x) return p36x_qfn_runtime_reserve(rt, need, limit, rows);)
    for (uint32_t il = rt->layer_lo; il < rt->layer_hi; il++) {
        p36_vulkan_full_attn_cache *c;
        uint32_t cap;
        if (!p36_layer_is_full_attention(il)) continue;
        c = &rt->full[il];
        if (c->paged || need <= c->cap) continue;
        cap = p36_kv_next_cap(c->cap, need, limit);
        if (!cap) return false;
        /* Tight heap: retry with the exact need instead of the 1.25x step. */
        if (!p36_vulkan_cache_resize(c, cap, rows) &&
            (need == cap || !p36_vulkan_cache_resize(c, need, rows))) return false;
    }
    if (rt->mtp_enabled && !rt->mtp_full.paged && need > rt->mtp_full.cap) {
        uint32_t cap = p36_kv_next_cap(rt->mtp_full.cap, need, limit);
        if (!cap || !p36_vulkan_cache_resize(&rt->mtp_full, cap, rows)) return false;
    }
    return true;
}
#endif

static bool p36_embed_token(const p36_engine *e, int token, float *out) {
    if (!e || !out || token < 0 || token >= (int)P36_N_VOCAB) return false;
    if (!p36_tensor_row_to_float(&e->model, e->weights.token_embd, (uint64_t)token, out, P36_N_EMBD)) {
        return false;
    }
    if (e->weights.token_embd->hadamard_inverse) p36_hadamard_inverse_host(out, P36_N_EMBD);
    return true;
}

/* Multi-section M-RoPE rotation, shared by the CPU reference and the Vulkan
 * scheduler (p36_vulkan_rope_heads): both engines must go through this one
 * compiled body, because a second copy of the rotation fuses differently
 * under -ffast-math and drifts by ulps. */
