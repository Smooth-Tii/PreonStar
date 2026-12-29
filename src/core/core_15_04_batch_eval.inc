/* batched session evaluation (Qwen3.6 rows driver and the Qwen4 batch rows driver).
 * Split out of core_15_forward_tokens_cpu.inc (textual include, order matters: see MAP.md). */
#ifndef P36_NO_GPU
static bool p36_sessions_eval_batch_vulkan(p36_decode_item *items, int count) {
    p36_session *first = items[0].session;
    p36_engine *e = first->engine;
    p36_vulkan_runtime *rt = first->runtime;
    uint32_t rows = (uint32_t)count;
    int tokens[8];

    /* qwen35 layout only: a model without per-layer attn_norm (Qwen4) must never get here. */
    if (!e->weights.layer[0].attn_norm || !e->weights.output_norm) return false;
    for (int i = 0; i < count; i++) tokens[i] = items[i].token;
    p36_gpu_stream_expert_cache_note_tokens(rows);
    if (!p36_gpu_embed_tokens(&e->model, e->weights.token_embd,
                              tokens, rows, rt->embed_stage[0]) ||
        !p36_gpu_copy_f32_tensor(rt->hidden, rt->embed_stage[0],
                                 rows * P36_N_EMBD) ||
        !p36_gpu_rms_norm_weight_rows_tensor(
                rt->norm, rt->hidden, e->model.map, e->model.size,
                e->weights.layer[0].attn_norm->abs_offset,
                P36_N_EMBD, rows, P36_RMS_EPS)) {
        return false;
    }
    rt->inp_q8_valid = false;   /* layer 0's norm leaves no q8; see the single-session path */

    p36_gpu_set_micro_batch(true);
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        const p36_layer_weights *l = &e->weights.layer[il];
        bool ok = l->kind == P36_LAYER_FULL_ATTN
            ? p36_sessions_full_attn_vulkan(items, count, l, il,
                                            rt->norm, rt->next_hidden)
            : p36_sessions_recurrent_vulkan(items, count, l, il,
                                             rt->norm, rt->next_hidden);
        if (ok && e->directional_steering_attn_scale != 0.0f) {
            ok = p36_gpu_directional_steering_project_tensor(
                    rt->next_hidden, e->directional_steering_gpu, il,
                    P36_N_EMBD, rows,
                    e->directional_steering_attn_scale) != 0;
        }
        if (ok) {
            const p36_gpu_tensor *norm_rot_q8 = NULL;
            uint32_t rot_off = 0;
            bool want_rot = P36_MODEL_DENSE && rt->had_signs && rt->had_q8 &&
                            p36_vk_use_fused_had() &&
                            (p36_hadamard_rotate_enabled(l->ffn_gate_shexp) ||
                             p36_hadamard_rotate_enabled(l->ffn_up_shexp)) &&
                            p36_hadamard_sign_offset(P36_N_EMBD, &rot_off);
            bool fused_norm = want_rot &&
                              p36_gpu_add_rms_norm_q8_k_rot_tensor(
                                  rt->norm, rt->inp_q8, rt->had_q8, rt->next_hidden,
                                  rt->next_hidden, rt->hidden, rt->had_signs, rot_off,
                                  g_p36_hadamard.inv_sqrt_block,
                                  e->model.map, e->model.size,
                                  l->post_attention_norm->abs_offset,
                                  P36_N_EMBD, rows, P36_RMS_EPS) != 0;
            if (fused_norm) norm_rot_q8 = rt->had_q8;
            if (!fused_norm) {
                fused_norm = p36_gpu_add_rms_norm_q8_k_tensor(
                        rt->norm, rt->inp_q8, rt->next_hidden, rt->next_hidden, rt->hidden,
                        e->model.map, e->model.size,
                        l->post_attention_norm->abs_offset,
                        P36_N_EMBD, rows, P36_RMS_EPS) != 0;
            }
            if (fused_norm) {
                rt->inp_q8_valid = true;
            } else {
                ok = p36_gpu_add_rms_norm_tensor(
                        rt->norm, rt->next_hidden, rt->next_hidden, rt->hidden,
                        e->model.map, e->model.size,
                        l->post_attention_norm->abs_offset,
                        P36_N_EMBD, rows, P36_RMS_EPS) != 0;
            }
            if (ok) {
                ok = p36_forward_ffn_vulkan_model(
                        rt, &e->model, l, e->expert_weights_scale, il,
                        rows, rt->norm, rt->hidden, norm_rot_q8, true);
            }
        }
        if (ok && e->directional_steering_ffn_scale != 0.0f) {
            ok = p36_gpu_directional_steering_project_tensor(
                    rt->hidden, e->directional_steering_gpu, il,
                    P36_N_EMBD, rows,
                    e->directional_steering_ffn_scale) != 0;
        }
        if (ok) {
            const p36_tensor *next_norm = il + 1u < P36_N_LAYER
                ? e->weights.layer[il + 1u].attn_norm : e->weights.output_norm;
            p36_gpu_tensor *target_q8 = (il + 1u < P36_N_LAYER) ? rt->inp_q8 : NULL;
            bool fused_next = target_q8 && p36_gpu_add_rms_norm_q8_k_tensor(
                    rt->norm, target_q8, rt->hidden, rt->next_hidden, rt->hidden,
                    e->model.map, e->model.size, next_norm->abs_offset,
                    P36_N_EMBD, rows, P36_RMS_EPS) != 0;
            if (fused_next) {
                rt->inp_q8_valid = true;
            } else {
                ok = p36_gpu_add_rms_norm_tensor(
                        rt->norm, rt->hidden, rt->next_hidden, rt->hidden,
                        e->model.map, e->model.size, next_norm->abs_offset,
                        P36_N_EMBD, rows, P36_RMS_EPS) != 0;
            }
        }
        if (!ok) {
            p36_gpu_set_micro_batch(false);
            return false;
        }
    }
    p36_gpu_set_micro_batch(false);

    if (e->session_batch_logits_cap < rows) {
        p36_gpu_tensor *logits = p36_gpu_tensor_alloc_readback(
                (uint64_t)rows * P36_N_VOCAB * sizeof(float));
        if (!logits) return false;
        p36_gpu_tensor_free(e->session_batch_logits);
        e->session_batch_logits = logits;
        e->session_batch_logits_cap = rows;
    }
    if (!p36_gpu_tensor_matmul_scaled(
            &e->model, e->weights.output, rt->norm,
            e->session_batch_logits, P36_N_EMBD, P36_N_VOCAB, rows,
            p36_tensor_scalar_or(&e->model, e->weights.output_scale, 1.0f))) {
        return false;
    }
    for (int i = 0; i < count; i++) {
        p36_vulkan_runtime *dst = items[i].session->runtime;
        if (!p36_gpu_tensor_copy(
                dst->last_h, 0, rt->norm,
                (uint64_t)i * P36_N_EMBD * sizeof(float),
                (uint64_t)P36_N_EMBD * sizeof(float)) ||
            !p36_gpu_tensor_read(
                e->session_batch_logits,
                (uint64_t)i * P36_N_VOCAB * sizeof(float),
                items[i].session->logits,
                (uint64_t)P36_N_VOCAB * sizeof(float))) {
            return false;
        }
        items[i].session->logits_host_valid = true;
        items[i].session->gpu_top2_valid = false;
        items[i].session->spec_bonus_valid = false;
    }
    return true;
}

/* ---- Qwen4 batched decode ---------------------------------------------------
 * One token for each of `count` sessions in one forward.  The weight-bound work (embedding, the HC
 * mixers, every dense projection, the MoE, the head) runs once over `count` rows on the scratch of
 * the first session's runtime (b), which every runtime sizes for prefill_cap rows.  The stateful
 * work runs per row with n_tok = 1 on that row's OWN runtime, through the same calls as its
 * single-session forward: PLE conv history, attention core (KV store, QSA pool + select, attention),
 * GDN conv and delta-net state. */
#define P36_Q4B_MAX 8
/* Rows per forward.  The BCQ HC mixer takes its fused path only for n_tok <= 4 (p36_qwen4_mix_vulkan_into),
 * the path every single-session decode takes, so a forward never carries more than 4 rows. */
#define P36_Q4B_ROWS 4

typedef struct {
    p36_session *s;
    p36_vulkan_runtime *rt;
    uint32_t pos;
} p36_q4b_row;

/* Layer-1 PLE for the rows: per-row hash (each from its own checkpoint), one fetch, shared
 * key/value projections, then the per-session gate + dilated conv. */
static bool p36_qwen4_batch_ple(p36_engine *e, p36_vulkan_runtime *b, const p36_q4b_row *row,
                                const int *tokens, uint32_t rows) {
    const p36_qwen4_weights *q = &g_p36_qwen4;
    if (!q->ple_table) return true;
    const uint32_t e_dim = P36_Q4_PLE_HEADS * P36_Q4_PLE_DIM;
    const uint32_t hc_dim = P36_Q4_HC * P36_N_EMBD;
    p36_gpu_tensor *stage = b->q4_e_stage[b->q4_e_flip & 1u];
    b->q4_e_flip ^= 1u;
    float *emb = xmalloc((size_t)rows * e_dim * sizeof(float));
    uint64_t *hrows = xmalloc((size_t)rows * P36_Q4_PLE_HEADS * sizeof(uint64_t));
    const p36_tensor *tab = q->ple_table;
    const uint64_t row_bytes = tab->bytes / tab->dim[1];
    const uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
    for (uint32_t r = 0; r < rows; r++) {
        p36_qwen4_ple_rows(row[r].s, tokens + r, 0u, row[r].pos, hrows + (uint64_t)r * P36_Q4_PLE_HEADS);
        for (uint32_t h = 0; h < P36_Q4_PLE_HEADS; h++) {
            uintptr_t a = (uintptr_t)(q->ple_model.map + tab->abs_offset +
                                      hrows[(uint64_t)r * P36_Q4_PLE_HEADS + h] * row_bytes);
            uintptr_t a0 = a & ~(page - 1u);
            madvise((void *)a0, (a + row_bytes) - a0, MADV_WILLNEED);
        }
    }
    p36_qwen4_ple_fetch_ctx fctx = { hrows, emb };
    p36_parallel_for_rows(rows, 8, e->n_threads, p36_qwen4_ple_fetch_worker, &fctx);
    free(hrows);
    bool ok = p36_gpu_tensor_write(stage, 0, emb, (uint64_t)rows * e_dim * sizeof(float));
    free(emb);
    ok = ok &&
         p36_gpu_tensor_matmul_scaled(&e->model, q->ple_key, stage, b->q4_gate,
                                      e_dim, hc_dim, rows, 1.0f) &&
         p36_gpu_tensor_matmul_scaled(&e->model, q->ple_value, stage, b->q4_v,
                                      e_dim, P36_N_EMBD, rows, 1.0f);
    for (uint32_t r = 0; ok && r < rows; r++) {
        p36_gpu_tensor *x = p36_vulkan_row(b->q4_x, r, hc_dim);
        p36_gpu_tensor *g = p36_vulkan_row(b->q4_gate, r, hc_dim);
        p36_gpu_tensor *v = p36_vulkan_row(b->q4_v, r, P36_N_EMBD);
        p36_gpu_tensor *xn = p36_vulkan_row(b->q4_xn, r, hc_dim);
        p36_vulkan_runtime *rt = row[r].rt;
        ok = x && g && v && xn && rt->q4_seq && rt->q4_ple_state &&
             p36_gpu_qwen4_ple_tensor(x, g, v, xn, rt->q4_seq, rt->q4_ple_state,
                                      e->model.map, e->model.size,
                                      q->ple_norm_key->abs_offset, q->ple_norm_query->abs_offset,
                                      q->ple_norm_conv->abs_offset, q->ple_conv1d->abs_offset,
                                      1u, P36_RMS_EPS);
        p36_gpu_tensor_free(xn);
        p36_gpu_tensor_free(v);
        p36_gpu_tensor_free(g);
        p36_gpu_tensor_free(x);
    }
    return ok;
}

/* Full attention: shared q/k/v and output projections, per-row core on the row's runtime. */
static bool p36_qwen4_batch_full_attn(p36_engine *e, p36_vulkan_runtime *b, const p36_q4b_row *row,
                                      uint32_t rows, const p36_layer_weights *l, uint32_t il,
                                      p36_gpu_tensor *inp, p36_gpu_tensor *out) {
    const p36_model *m = &e->model;
    const p36_gpu_tensor *qkv_q8 = b->inp_q8;
    if (p36_hadamard_rotate_enabled(l->attn_q) ||
        p36_hadamard_rotate_enabled(l->attn_k) ||
        p36_hadamard_rotate_enabled(l->attn_v)) {
        if (!p36_hadamard_prepare(b, inp, P36_N_EMBD, rows)) return false;
        qkv_q8 = b->had_q8;
    } else if ((!p36_tensor_is_bcq(l->attn_q) && l->attn_q->type != P36_TENSOR_Q8_0) ||
               (!p36_tensor_is_bcq(l->attn_k) && l->attn_k->type != P36_TENSOR_Q8_0) ||
               (!p36_tensor_is_bcq(l->attn_v) && l->attn_v->type != P36_TENSOR_Q8_0)) {
        if (!b->inp_q8_valid && !p36_gpu_quantize_q8_k_tensor(b->inp_q8, inp, P36_N_EMBD, rows))
            return false;
    }
    b->inp_q8_valid = false;
    if (!p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_q, inp, qkv_q8, b->attn_qg,
                                                  P36_N_EMBD, P36_N_HEAD * P36_N_HEAD_DIM * 2u, rows,
                                                  p36_tensor_scalar_or(m, l->attn_q_scale, 1.0f)) ||
        !p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_k, inp, qkv_q8, b->attn_k,
                                                  P36_N_EMBD, P36_N_HEAD_KV * P36_N_HEAD_DIM, rows,
                                                  p36_tensor_scalar_or(m, l->attn_k_scale, 1.0f)) ||
        !p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_v, inp, qkv_q8, b->attn_v,
                                                  P36_N_EMBD, P36_N_HEAD_KV * P36_N_VALUE_DIM, rows,
                                                  p36_tensor_scalar_or(m, l->attn_v_scale, 1.0f))) {
        fprintf(stderr, "p36: qwen4 batch attention projections failed at layer=%u\n", il);
        return false;
    }
    for (uint32_t r = 0; r < rows; r++) {
        p36_vulkan_runtime *rt = row[r].rt;
        p36_gpu_tensor *in = p36_vulkan_row(inp, r, P36_N_EMBD);
        p36_gpu_tensor *qg = p36_vulkan_row(b->attn_qg, r, P36_N_HEAD * P36_N_HEAD_DIM * 2u);
        p36_gpu_tensor *q = p36_vulkan_row(b->attn_q, r, P36_N_HEAD * P36_N_HEAD_DIM);
        p36_gpu_tensor *k = p36_vulkan_row(b->attn_k, r, P36_N_HEAD_KV * P36_N_HEAD_DIM);
        p36_gpu_tensor *v = p36_vulkan_row(b->attn_v, r, P36_N_HEAD_KV * P36_N_VALUE_DIM);
        p36_gpu_tensor *ao = p36_vulkan_row(b->attn_out, r, P36_N_SSM_INNER);
        const uint32_t pos = row[r].pos;
        bool ok = in && qg && q && k && v && ao &&
                  p36_full_attn_core_vulkan(rt, row[r].s, m, l, &rt->full[il], e->quality, il, pos,
                                            (uint32_t)((int32_t)pos + row[r].s->rope_delta), NULL, 1u,
                                            in, false, qg, q, k, v, ao);
        p36_gpu_tensor_free(ao);
        p36_gpu_tensor_free(v);
        p36_gpu_tensor_free(k);
        p36_gpu_tensor_free(q);
        p36_gpu_tensor_free(qg);
        p36_gpu_tensor_free(in);
        if (!ok) {
            fprintf(stderr, "p36: qwen4 batch attention row %u failed at layer=%u pos=%u\n", r, il, pos);
            return false;
        }
    }
    if (p36_hadamard_rotate_enabled(l->attn_output)) {
        return p36_hadamard_prepare(b, b->attn_out, P36_N_SSM_INNER, rows) &&
               p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_output, b->attn_out, b->had_q8, out,
                                                        P36_N_SSM_INNER, P36_N_EMBD, rows,
                                                        p36_tensor_scalar_or(m, l->attn_output_scale, 1.0f));
    }
    return p36_gpu_tensor_matmul_scaled(m, l->attn_output, b->attn_out, out,
                                        P36_N_SSM_INNER, P36_N_EMBD, rows,
                                        p36_tensor_scalar_or(m, l->attn_output_scale, 1.0f));
}

/* GDN: shared projections, per-row conv and delta-net on the row's state, row-wise gates, l2 norm
 * and tail.  This is the generic branch of p36_forward_recurrent_vulkan (the one BCQ weights take at
 * n_tok = 1: the fused front and the pair kernels need Q8_0/IQ2_S weights). */
static bool p36_qwen4_batch_recurrent(p36_engine *e, p36_vulkan_runtime *b, const p36_q4b_row *row,
                                      uint32_t rows, const p36_layer_weights *l, uint32_t il,
                                      p36_gpu_tensor *inp, p36_gpu_tensor *out) {
    const p36_model *m = &e->model;
    const bool recur_need_q8 = (!p36_tensor_is_bcq(l->attn_qkv) && l->attn_qkv->type != P36_TENSOR_Q8_0) ||
                               (!p36_tensor_is_bcq(l->attn_gate) && l->attn_gate->type != P36_TENSOR_Q8_0);
    if (recur_need_q8 && !b->inp_q8_valid &&
        !p36_gpu_quantize_q8_k_tensor(b->inp_q8, inp, P36_N_EMBD, rows)) return false;
    b->inp_q8_valid = false;
    const p36_gpu_tensor *qkv_q8 = b->inp_q8;
    if (p36_hadamard_rotate_enabled(l->attn_qkv) || p36_hadamard_rotate_enabled(l->attn_gate)) {
        if (!p36_hadamard_prepare(b, inp, P36_N_EMBD, rows)) return false;
        qkv_q8 = b->had_q8;
    }
    if (!p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_qkv, inp, qkv_q8, b->recur_qkv,
                                                  P36_N_EMBD, P36_N_SSM_CONV_DIM, rows,
                                                  p36_tensor_scalar_or(m, l->attn_qkv_scale, 1.0f)) ||
        !p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_gate, inp, qkv_q8, b->recur_z,
                                                  P36_N_EMBD, P36_N_SSM_INNER, rows,
                                                  p36_tensor_scalar_or(m, l->attn_gate_scale, 1.0f)) ||
        !(p36_recur_q8_reuse(l->ssm_beta, recur_need_q8) ?
              p36_gpu_tensor_matmul_q8_or_float_scaled :
              p36_gpu_tensor_matmul_dense_q8_scaled)(
            m, l->ssm_beta, inp, b->inp_q8, b->recur_beta, P36_N_EMBD, P36_N_SSM_DT_RANK, rows,
            p36_tensor_scalar_or(m, l->ssm_beta_scale, 1.0f)) ||
        !(p36_recur_q8_reuse(l->ssm_alpha, recur_need_q8) ?
              p36_gpu_tensor_matmul_q8_or_float_scaled :
              p36_gpu_tensor_matmul_dense_q8_scaled)(
            m, l->ssm_alpha, inp, b->inp_q8, b->recur_alpha, P36_N_EMBD, P36_N_SSM_DT_RANK, rows,
            p36_tensor_scalar_or(m, l->ssm_alpha_scale, 1.0f))) {
        fprintf(stderr, "p36: qwen4 batch recurrent projections failed at layer=%u\n", il);
        return false;
    }
    for (uint32_t r = 0; r < rows; r++) {
        p36_vulkan_runtime *rt = row[r].rt;
        p36_vulkan_recurrent_cache *cache = &rt->recurrent[il];
        p36_gpu_tensor *qkv = p36_vulkan_row(b->recur_qkv, r, P36_N_SSM_CONV_DIM);
        p36_gpu_tensor *conv = p36_vulkan_row(b->recur_conv, r, P36_N_SSM_CONV_DIM);
        bool ok = qkv && conv;
        if (ok && rt->recur_conv_fused) {
            ok = p36_gpu_recurrent_conv_silu_tensor(cache->conv, qkv, conv, m->map, m->size,
                                                    l->ssm_conv1d->abs_offset, P36_N_SSM_CONV_DIM,
                                                    P36_N_SSM_CONV, 1u) != 0;
        } else if (ok) {
            ok = p36_gpu_recurrent_conv_step_tensor(cache->conv, qkv, rt->recur_window, 1u) != 0 &&
                 p36_gpu_ssm_conv_silu_tensor(conv, rt->recur_window, m->map, m->size,
                                              l->ssm_conv1d->abs_offset, P36_N_SSM_CONV_DIM,
                                              P36_N_SSM_CONV, 1u) != 0;
        }
        p36_gpu_tensor_free(conv);
        p36_gpu_tensor_free(qkv);
        if (!ok) {
            fprintf(stderr, "p36: qwen4 batch conv row %u failed at layer=%u\n", r, il);
            return false;
        }
    }
    if (!p36_gpu_delta_net_gates_tensor(b->recur_gb, b->recur_alpha, b->recur_beta,
                                        m->map, m->size, l->ssm_dt->abs_offset, l->ssm_a->abs_offset,
                                        P36_N_SSM_DT_RANK, rows)) return false;
    {
        const char *env = getenv("P36_VK_DELTA_QKV");
        bool fused = !e->quality && !e->ssd_streaming &&
                     (!env || !env[0] || env[0] != '0') &&
                     p36_gpu_delta_qkv_l2_norm_tensor(b->recur_q, b->recur_k, b->recur_v, b->recur_conv,
                                                      P36_N_SSM_DT_RANK, P36_N_SSM_GROUP, P36_N_SSM_STATE,
                                                      P36_N_SSM_CONV_DIM, rows, P36_RMS_EPS);
        if (!fused &&
            (!p36_gpu_delta_qk_l2_norm_tensor(b->recur_q, b->recur_k, b->recur_conv,
                                              P36_N_SSM_DT_RANK, P36_N_SSM_GROUP, P36_N_SSM_STATE,
                                              P36_N_SSM_CONV_DIM, rows, P36_RMS_EPS) ||
             !p36_gpu_extract_recurrent_v_tensor(b->recur_v, b->recur_conv, rows))) return false;
    }
    for (uint32_t r = 0; r < rows; r++) {
        p36_vulkan_recurrent_cache *cache = &row[r].rt->recurrent[il];
        p36_gpu_tensor *q = p36_vulkan_row(b->recur_q, r, P36_N_SSM_INNER);
        p36_gpu_tensor *k = p36_vulkan_row(b->recur_k, r, P36_N_SSM_INNER);
        p36_gpu_tensor *v = p36_vulkan_row(b->recur_v, r, P36_N_SSM_INNER);
        p36_gpu_tensor *gb = p36_vulkan_row(b->recur_gb, r, P36_N_SSM_DT_RANK * 2u);
        p36_gpu_tensor *proj = p36_vulkan_row(b->recur_proj, r, P36_N_SSM_INNER);
        bool ok = q && k && v && gb && proj &&
                  p36_gpu_delta_net_decode_tensor(cache->state, q, k, v, gb, proj,
                                                  P36_N_SSM_DT_RANK, P36_N_SSM_STATE, 1u) != 0;
        p36_gpu_tensor_free(proj);
        p36_gpu_tensor_free(gb);
        p36_gpu_tensor_free(v);
        p36_gpu_tensor_free(k);
        p36_gpu_tensor_free(q);
        if (!ok) {
            fprintf(stderr, "p36: qwen4 batch delta-net row %u failed at layer=%u\n", r, il);
            return false;
        }
    }
    return p36_recurrent_tail_vulkan(e, b, l, il, rows, out);
}

/* Layers [lo, hi) for `count` sessions, one decode token each (the Qwen4 batched decode rows; the pool batch runs a
 * stage range of it).  b = the first session's runtime holds every shared buffer.
 * lo == 0 embeds the tokens; lo > 0 expects the count boundary rows in b->q4_x (as p36_qwen4_stage_rows).
 * hi < P36_N_LAYER stops with the boundary rows in b->q4_x.  hi == P36_N_LAYER runs the head mixer and, per row, the
 * copies p36_vulkan_update_last_h makes; with want_logits also the lm_head over the rows and each row's logits into its
 * own rt->logits; with host_logits also into s->logits (the full-model batched decode). */
static bool p36_qwen4_batch_rows(p36_session **ss, const int *tok_in, int count, uint32_t lo, uint32_t hi,
                                 bool want_logits, bool host_logits) {
    if (!ss || !tok_in || count < 1 || count > P36_Q4B_ROWS || lo >= hi || hi > P36_N_LAYER) return false;
    p36_session *first = ss[0];
    p36_engine *e = first->engine;
    p36_vulkan_runtime *b = (p36_vulkan_runtime *)first->runtime;
    const p36_qwen4_weights *q = &g_p36_qwen4;
    const uint32_t rows = (uint32_t)count;
    const uint32_t hc_dim = P36_Q4_HC * P36_N_EMBD;
    p36_q4b_row row[P36_Q4B_MAX];
    int tokens[P36_Q4B_MAX];
    for (int i = 0; i < count; i++) {
        p36_session *s = ss[i];
        row[i].s = s;
        row[i].rt = (p36_vulkan_runtime *)s->runtime;
        row[i].pos = (uint32_t)s->checkpoint.len;
        tokens[i] = tok_in[i];
        s->spec_tail_valid = false;   /* as p36_forward_tokens_vulkan_into_range */
        s->logits_stale = false;
    }
    p36_gpu_stream_expert_cache_note_tokens(rows);

    if (lo == 0u) {
        p36_gpu_tensor *stage = b->embed_stage[b->embed_flip & 1u];
        b->embed_flip ^= 1u;
        if (!p36_gpu_embed_tokens(&e->model, e->weights.token_embd, tokens, rows, stage) ||
            !p36_gpu_copy_f32_tensor(b->hidden, stage, rows * P36_N_EMBD) ||
            !p36_gpu_qwen4_hc_combine_tensor(b->q4_x, b->hidden, NULL, rows)) {
            fprintf(stderr, "p36: qwen4 batch embed failed\n");
            return false;
        }
    }
    const p36_gpu_tensor *pending_b = NULL;
    for (uint32_t il = lo; il < hi; il++) {
        const p36_layer_weights *l = &e->weights.layer[il];
        const p36_qwen4_layer *ql = &q->layer[il];
        if (il == P36_Q4_PLE_LAYER && pending_b) {
            if (!p36_gpu_qwen4_hc_combine_tensor(b->q4_x, pending_b, b->q4_inj, rows)) {
                fprintf(stderr, "p36: qwen4 batch layer %u combine failed (rows=%u)\n", il, rows);
                return false;
            }
            pending_b = NULL;
        }
        bool ok = (il != P36_Q4_PLE_LAYER || p36_qwen4_batch_ple(e, b, row, tokens, rows)) &&
                  p36_qwen4_mix_vulkan_cbn(e, b, b->q4_x, pending_b, b->norm,
                                           ql->hc_attn_norm, ql->hc_attn_down_inject,
                                           ql->hc_attn_up, rows) &&
                  (l->kind == P36_LAYER_FULL_ATTN
                       ? p36_qwen4_batch_full_attn(e, b, row, rows, l, il, b->norm, b->next_hidden)
                       : p36_qwen4_batch_recurrent(e, b, row, rows, l, il, b->norm, b->next_hidden)) &&
                  p36_qwen4_mix_vulkan_cbn(e, b, b->q4_x, b->next_hidden, b->norm,
                                           ql->hc_ffn_norm, ql->hc_ffn_down_inject,
                                           ql->hc_ffn_up, rows) &&
                  p36_forward_ffn_vulkan_model(b, &e->model, l, e->expert_weights_scale, il,
                                               rows, b->norm, b->hidden, NULL, true);
        if (!ok) {
            fprintf(stderr, "p36: qwen4 batch layer %u failed (rows=%u)\n", il, rows);
            return false;
        }
        pending_b = b->hidden;
    }
    if (hi < P36_N_LAYER) {
        if (pending_b && !p36_gpu_qwen4_hc_combine_tensor(b->q4_x, pending_b, b->q4_inj, rows)) {
            fprintf(stderr, "p36: qwen4 batch stage combine failed (rows=%u)\n", rows);
            return false;
        }
        return true;   /* not the last stage: the boundary rows stay in b->q4_x */
    }
    /* MTP by load (rebase/mtp_by_load/DESIGN.md section 3): a row whose runtime has the MTP fill on gets exactly the
     * fill of its 1-row forward (p36_qwen4_stage_rows: before the head mixer, h_before = its q4_last_h, its token
     * embedded through its own staging buffer, its own MTP KV), one row at a time on its own runtime. The fill's
     * attention writes that runtime's next_hidden row 0, which its single forward then leaves in last_h_raw. */
    bool filled[P36_Q4B_MAX] = {false};
    if (q->mtp_bcq_ready) {
        if (pending_b) {
            if (!p36_gpu_qwen4_hc_combine_tensor(b->q4_x, pending_b, b->q4_inj, rows)) {
                fprintf(stderr, "p36: qwen4 batch MTP pre-combine failed (rows=%u)\n", rows);
                return false;
            }
            pending_b = NULL;
        }
        for (uint32_t r = 0; r < rows; r++) {
            p36_vulkan_runtime *rt = row[r].rt;
            if (!rt->mtp_enabled) continue;
            p36_gpu_tensor *stage = rt->embed_stage[rt->embed_flip & 1u];
            rt->embed_flip ^= 1u;
            p36_gpu_tensor *h_row = p36_gpu_tensor_view(b->q4_x, (uint64_t)r * hc_dim * sizeof(float),
                                                        (uint64_t)hc_dim * sizeof(float));
            const bool ok = h_row && p36_gpu_embed_tokens(&e->model, e->weights.token_embd, &tokens[r], 1u, stage) &&
                            p36_qwen4_mtp_prefill_kv(row[r].s, &tokens[r], rt->q4_last_h, h_row, stage, NULL, row[r].pos, 1u);
            p36_gpu_tensor_free(h_row);
            if (!ok) {
                fprintf(stderr, "p36: qwen4 batch MTP KV fill of row %u failed at pos=%u\n", r, row[r].pos);
                return false;
            }
            filled[r] = true;
        }
    }
    if (!p36_qwen4_mix_vulkan_cbn(e, b, b->q4_x, pending_b, b->norm,
                                  q->output_hc_norm, q->output_hc_down, q->output_hc_up, rows))
        return false;
#define Q4B_RAW_SRC(r) (filled[r] ? row[r].rt->next_hidden : b->next_hidden)
#define Q4B_RAW_OFF(r) (filled[r] ? 0u : (uint64_t)(r) * P36_N_EMBD * sizeof(float))
    if (!want_logits) {   /* a last stage asked for no logits: only the head state (p36_vulkan_update_last_h) per row */
        for (uint32_t r = 0; r < rows; r++) {
            p36_vulkan_runtime *rt = row[r].rt;
            if (!rt->last_h ||
                !p36_gpu_tensor_copy(rt->last_h, 0, b->norm,
                                     (uint64_t)r * P36_N_EMBD * sizeof(float), P36_N_EMBD * sizeof(float)) ||
                (rt->last_h_raw &&
                 !p36_gpu_tensor_copy(rt->last_h_raw, 0, Q4B_RAW_SRC(r), Q4B_RAW_OFF(r), P36_N_EMBD * sizeof(float))) ||
                (rt->q4_last_h &&
                 !p36_gpu_tensor_copy(rt->q4_last_h, 0, b->q4_x,
                                      (uint64_t)r * hc_dim * sizeof(float), (uint64_t)hc_dim * sizeof(float))))
                return false;
        }
        return true;
    }

    if (e->session_batch_logits_cap < rows) {
        p36_gpu_tensor *logits = p36_gpu_tensor_alloc_readback((uint64_t)rows * P36_N_VOCAB * sizeof(float));
        if (!logits) return false;
        p36_gpu_tensor_free(e->session_batch_logits);
        e->session_batch_logits = logits;
        e->session_batch_logits_cap = rows;
    }
    /* the single-session head (c15 logits:), over all rows */
    const float out_scale = p36_tensor_scalar_or(&e->model, e->weights.output_scale, 1.0f);
    bool ok = p36_hadamard_rotate_enabled(e->weights.output)
        ? p36_hadamard_prepare(b, b->norm, P36_N_EMBD, rows) &&
          p36_gpu_tensor_matmul_q8_or_float_scaled(&e->model, e->weights.output, b->norm, b->had_q8,
                                                   e->session_batch_logits, P36_N_EMBD, P36_N_VOCAB,
                                                   rows, out_scale)
        : p36_gpu_tensor_matmul_scaled(&e->model, e->weights.output, b->norm, e->session_batch_logits,
                                       P36_N_EMBD, P36_N_VOCAB, rows, out_scale);
    if (!ok) {
        fprintf(stderr, "p36: qwen4 batch output projection failed\n");
        return false;
    }
    const uint64_t vb = (uint64_t)P36_N_VOCAB * sizeof(float);
    for (uint32_t r = 0; r < rows; r++) {
        p36_vulkan_runtime *rt = row[r].rt;
        /* the session's own buffers get what its single-session forward leaves there */
        if (!p36_gpu_tensor_copy(rt->logits, 0, e->session_batch_logits, (uint64_t)r * vb, vb) ||
            !p36_gpu_tensor_copy(rt->last_h, 0, b->norm,
                                 (uint64_t)r * P36_N_EMBD * sizeof(float), P36_N_EMBD * sizeof(float)) ||
            (rt->last_h_raw &&
             !p36_gpu_tensor_copy(rt->last_h_raw, 0, Q4B_RAW_SRC(r), Q4B_RAW_OFF(r), P36_N_EMBD * sizeof(float))) ||
            (rt->q4_last_h &&
             !p36_gpu_tensor_copy(rt->q4_last_h, 0, b->q4_x,
                                  (uint64_t)r * hc_dim * sizeof(float), (uint64_t)hc_dim * sizeof(float)))) {
            return false;
        }
    }
#undef Q4B_RAW_SRC
#undef Q4B_RAW_OFF
    for (uint32_t r = 0; host_logits && r < rows; r++) {
        p36_session *s = row[r].s;
        if (!p36_gpu_tensor_read(e->session_batch_logits, (uint64_t)r * vb, s->logits, vb)) return false;
        s->logits_host_valid = true;
        s->gpu_top2_valid = false;
        s->spec_bonus_valid = false;
    }
    return true;
}

static bool p36_qwen4_batch_forward_rows(p36_decode_item *items, int count) {
    if (!items || count < 1 || count > P36_Q4B_ROWS) return false;
    p36_session *ss[P36_Q4B_MAX];
    int tokens[P36_Q4B_MAX];
    for (int i = 0; i < count; i++) { ss[i] = items[i].session; tokens[i] = items[i].token; }
    return p36_qwen4_batch_rows(ss, tokens, count, 0u, P36_N_LAYER, true, true);
}

/* 5..8 sessions run as forwards of at most P36_Q4B_ROWS rows. */
static bool p36_qwen4_sessions_eval_batch_vulkan(p36_decode_item *items, int count) {
    if (!items || count < 1 || count > P36_Q4B_MAX) return false;
    for (int at = 0; at < count; at += P36_Q4B_ROWS) {
        const int n = count - at < P36_Q4B_ROWS ? count - at : P36_Q4B_ROWS;
        if (!p36_qwen4_batch_forward_rows(items + at, n)) return false;
    }
    return true;
}

/* Qwen4 batched decode support.  Anything the driver above does not reproduce
 * exactly keeps the ordered single-session path. */
/* Rows of `count` sessions over layers [lo, hi) (pool batch: a stage range).  Same rules as the full-model check;
 * the runtime must hold the range, and the PLE state is needed only when layer 1 is in it. */
/* mtp_fill_rows: the caller accepts rows whose MTP fill is on (the rows driver fills them one by one, MTP by load);
 * without it such rows keep the serial path. Below the last layer the fill never runs, so it does not matter there. */
static bool p36_qwen4_batch_rows_supported_ex(p36_session **ss, int count, p36_engine *e, uint32_t lo, uint32_t hi,
                                              bool mtp_fill_rows) {
    if (!ss || !e || count < 2 || count > P36_Q4B_MAX || lo >= hi || hi > P36_N_LAYER) return false;
    const bool fill_ok = mtp_fill_rows || hi < P36_N_LAYER;
    if (e->variant != P36_VARIANT_QWEN4EXP) return false;
    const char *en = getenv("P36_Q4_SESSION_BATCH");
    if (en && en[0] == '0') return false;
    if (!e->model.is_bcq) {
        /* GGUF Qwen4: at n_tok 1 the GDN takes the fused front / q8_0 pair kernels and the
         * shared-FFN decode kernel, the rows path does not: same math, not the same bits. */
        const char *g = getenv("P36_Q4_BATCH_GGUF");
        if (!g || g[0] != '1') return false;
    }
    if (e->quality || e->ssd_streaming) return false;
    const bool ple = lo <= P36_Q4_PLE_LAYER && P36_Q4_PLE_LAYER < hi && g_p36_qwen4.ple_table;
    for (int i = 0; i < count; i++) {
        p36_session *s = ss[i];
        p36_vulkan_runtime *rt = s ? (p36_vulkan_runtime *)s->runtime : NULL;
        if (!s || s->engine != e || s->vision_state || !s->checkpoint_valid || !rt ||
            rt->mflashkv != NULL ||
            rt->prefill_cap < (uint32_t)count ||
            rt->layer_lo > lo || rt->layer_hi < hi ||
            (rt->mtp_enabled && !fill_ok) || rt->clover_preview || rt->qsa_split_verify || rt->attn_kv_only ||
            !rt->q4_x || (ple && (!rt->q4_seq || !rt->q4_ple_state)))
            return false;
        for (int j = 0; j < i; j++) if (ss[j] == s) return false;
    }
    return true;
}

static bool p36_qwen4_batch_rows_supported(p36_session **ss, int count, p36_engine *e, uint32_t lo, uint32_t hi) {
    return p36_qwen4_batch_rows_supported_ex(ss, count, e, lo, hi, false);
}

static bool p36_qwen4_sessions_batch_supported(p36_decode_item *items, int count, p36_engine *e) {
    if (!items || !e || count < 2 || count > P36_Q4B_MAX) return false;
    p36_session *ss[P36_Q4B_MAX];
    for (int i = 0; i < count; i++) {
        ss[i] = items[i].session;
        p36_vulkan_runtime *rt = ss[i] ? (p36_vulkan_runtime *)ss[i]->runtime : NULL;
        if (!rt || rt->layer_lo != 0u || rt->layer_hi != P36_N_LAYER) return false;   /* full-model runtimes only */
    }
    return p36_qwen4_batch_rows_supported(ss, count, e, 0u, P36_N_LAYER);
}
#endif
