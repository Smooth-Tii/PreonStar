/* session mRoPE rows, full-attention and recurrent forward, Qwen4 mix, PLE rows.
 * Split out of core_15_forward_tokens_cpu.inc (textual include, order matters: see MAP.md). */
#ifndef P36_NO_GPU
/* The per-sequence part of full attention, after the q/k/v projections: q heads norm + rope into q,
 * k norm + rope + KV store into this runtime's cache, the QSA indexer (projection, pooled keys,
 * sparse select) and attention into attn_out.  qg/q/k/v/attn_out are the projection rows of this
 * sequence (rt's own scratch in the single-session forward, row views of the batch scratch in the
 * Qwen4 batched decode).  Everything stateful (KV, QSA pool, scores, qsa_* scratch) comes
 * from rt, so a batched row runs exactly the calls of its own n_tok = 1 forward. */
/* M-RoPE position (t, h, w) of KV row `row` in a vision session: an image row sits on its
 * grid, a text row at row + the rope_delta of the images before it (the layout
 * p36_session_sync_vision feeds the forward).  vision_open counts the image being prefilled. */
static void p36_session_row_mrope(const p36_session *s, uint32_t row, uint32_t out[3]) {
    /* a --qpool worker has no spans: every row it asks for here is text after the images */
    int32_t delta = s->vision_spans ? 0 : s->rope_delta;
    const size_t n = s->vision_spans ? s->vision_count + (s->vision_open ? 1u : 0u) : 0u;
    for (size_t k = 0; k < n; k++) {
        const p36_vision_span *sp = &s->vision_spans[k];
        const uint32_t start = sp->token_start, end = start + sp->embedding.token_count;
        const uint32_t gw = sp->embedding.grid_width, gh = sp->embedding.grid_height;
        if (row < start) break;
        const uint32_t base = (uint32_t)((int32_t)start + delta);
        if (row < end) {
            out[0] = base;
            out[1] = base + (row - start) / gw;
            out[2] = base + (row - start) % gw;
            return;
        }
        delta = (int32_t)(base + (gw > gh ? gw : gh)) - (int32_t)end;
    }
    out[0] = out[1] = out[2] = (uint32_t)((int32_t)row + delta);
}

/* M-RoPE positions of the up to 3 rows of pos0's QSA block that are below pos0. */
static void p36_session_qsa_pre(const p36_session *s, uint32_t pos0, uint32_t pre[9]) {
    if (s->q4s_pre_valid) {
        memcpy(pre, s->q4s_pre, sizeof(s->q4s_pre));
        return;
    }
    for (uint32_t p = pos0 & ~3u; p < pos0; p++)
        p36_session_row_mrope(s, p, pre + 3u * (p - (pos0 & ~3u)));
}

/* Norm + RoPE + KV store into explicit destination tensors (direct-to-pool or staging/cache). */
static bool p36_vulkan_store_kv_rows_dst(const p36_model *m,
                                         const p36_layer_weights *l,
                                         const p36_vulkan_full_attn_cache *cache,
                                         bool quality,
                                         uint32_t il,
                                         p36_gpu_tensor *dst_k,
                                         p36_gpu_tensor *dst_v,
                                         uint32_t dst_pos0,
                                         uint32_t dst_cap,
                                         uint32_t pos0,
                                         uint32_t rope_pos0,
                                         const uint32_t *positions,
                                         uint32_t n_tok,
                                         p36_gpu_tensor *k,
                                         p36_gpu_tensor *v) {
    const char *env = getenv("P36_VK_NORM_ROPE_KV");
    const bool norm_rope_on = (!env || !env[0] || env[0] != '0');
    const bool fused_kv = !positions && !quality && norm_rope_on &&
                          cache->type_k == 0u && cache->type_v == 0u &&
                          cache->k_row_bytes == P36_N_HEAD_KV * P36_N_HEAD_DIM * sizeof(uint16_t) &&
                          cache->v_row_bytes == P36_N_HEAD_KV * P36_N_VALUE_DIM * sizeof(uint16_t);
    if (fused_kv) {
        return p36_gpu_rms_norm_rope_qwen_kv_store_tensor_at(
                   dst_k, dst_v, k, v,
                   m->map, m->size, l->attn_k_norm->abs_offset,
                   P36_N_HEAD_DIM, P36_N_HEAD_KV,
                   dst_pos0, rope_pos0, n_tok, dst_cap, P36_RMS_EPS) != 0;
    }
    if (!positions && !quality && norm_rope_on &&
        cache->type_k == P36_KV_CACHE_Q8_0 &&
        (cache->type_v == P36_KV_CACHE_Q4_0 ||
         cache->type_v == P36_KV_CACHE_Q8_0) &&
        (P36_N_HEAD_DIM % 32u) == 0u &&
        (P36_N_VALUE_DIM % 32u) == 0u &&
        p36_gpu_rms_norm_rope_qwen_kv_store_quant_tensor_at(
            dst_k, dst_v, k, v,
            m->map, m->size, l->attn_k_norm->abs_offset,
            P36_N_HEAD_DIM, P36_N_HEAD_KV,
            dst_pos0, rope_pos0, n_tok, dst_cap, P36_RMS_EPS,
            cache->k_row_bytes, cache->v_row_bytes)) {
        return true;
    }
    if (!p36_vulkan_prepare_attn_heads(k, k, m, l->attn_k_norm,
                                       P36_N_HEAD_DIM, P36_N_HEAD_KV,
                                       rope_pos0, n_tok, positions,
                                       quality)) {
        return false;
    }
    /* Diagnostic (SealKV codec check): the first prefill chunk's K (normed + roped) and
     * V rows of every layer, as [n_tok][n_kv][256] f32, into P36_VK_DUMP_DIR. */
    if (pos0 == 0u && n_tok >= 64u && getenv("P36_SEALKV_DUMP")) {
        char tag[64];
        p36_gpu_synchronize();
        snprintf(tag, sizeof(tag), "kv_l%u_k_p0_n%u", il, n_tok);
        p36_vk_layer0_dump(tag, k, (uint64_t)n_tok * P36_N_HEAD_KV * P36_N_HEAD_DIM * sizeof(float));
        snprintf(tag, sizeof(tag), "kv_l%u_v_p0_n%u", il, n_tok);
        p36_vk_layer0_dump(tag, v, (uint64_t)n_tok * P36_N_HEAD_KV * P36_N_VALUE_DIM * sizeof(float));
    }
    if (p36_kv_is_sealkv(cache->type_k)) {
        /* SealKV: rotated f16 rows into the sink/ring; blocks are sealed after attention */
        return p36_gpu_sealkv_store_tensor(cache->k, cache->v, k, v, pos0, n_tok,
                                           P36_SEALKV_SINK, cache->ring) != 0;
    }
    return p36_gpu_attn_kv_store_tensor(dst_k, dst_v,
                                        k, v,
                                        dst_pos0, n_tok, dst_cap,
                                        P36_N_HEAD_KV * P36_N_HEAD_DIM,
                                        P36_N_HEAD_KV * P36_N_VALUE_DIM,
                                        cache->type_k,
                                        cache->type_v,
                                        cache->k_row_bytes,
                                        cache->v_row_bytes) != 0;
}

/* Norm + RoPE + KV store (or staged MFlashKV / SealKV store) for K and V projections. */
static bool p36_vulkan_store_kv_rows(p36_vulkan_runtime *rt,
                                     const p36_model *m,
                                     const p36_layer_weights *l,
                                     p36_vulkan_full_attn_cache *cache,
                                     bool quality,
                                     uint32_t il,
                                     uint32_t pos0,
                                     uint32_t rope_pos0,
                                     const uint32_t *positions,
                                     uint32_t n_tok,
                                     p36_gpu_tensor *k,
                                     p36_gpu_tensor *v) {
    p36_gpu_tensor *dst_k = cache->paged ? rt->mflashkv_k_stage : cache->k;
    p36_gpu_tensor *dst_v = cache->paged ? rt->mflashkv_v_stage : cache->v;
    const uint32_t dst_pos0 = cache->paged ? 0u : pos0;
    const uint32_t dst_cap = cache->paged ? rt->prefill_cap : cache->cap;
    return p36_vulkan_store_kv_rows_dst(m, l, cache, quality, il,
                                        dst_k, dst_v, dst_pos0, dst_cap,
                                        pos0, rope_pos0, positions, n_tok, k, v);
}

static bool p36_qsa_is_active(const p36_vulkan_runtime *rt,
                              const p36_session *vs,
                              uint32_t il,
                              uint32_t pos0,
                              uint32_t rope_pos0,
                              const uint32_t *positions,
                              bool quality) {
    return g_p36_shape.variant == P36_VARIANT_QWEN4EXP &&
           rt->qsa_max_blocks > 0u &&
           rt->qsa_kpool_q8[il] != NULL &&
           g_p36_qwen4.layer[il].idx_q_proj != NULL &&
           g_p36_qwen4.layer[il].idx_q_norm != NULL &&
           g_p36_qwen4.layer[il].idx_k_norm != NULL &&
           (vs && vs->vision_state ? true : !positions && rope_pos0 == pos0) &&
           !quality && !rt->clover_preview;
}

/* QSA indexer projection + pooled key quantization + Q RoPE (writes only qsa_* buffers). */
static bool p36_vulkan_qsa_index_pool(p36_vulkan_runtime *rt,
                                      const p36_session *vs,
                                      const p36_model *m,
                                      uint32_t il,
                                      uint32_t pos0,
                                      uint32_t rope_pos0,
                                      const uint32_t *positions,
                                      uint32_t n_tok,
                                      const p36_gpu_tensor *qkv_in,
                                      bool qsa_need_sparse,
                                      bool kv_only) {
    /* Vision session: the indexer rotates with the main attention's M-RoPE positions. */
    p36_qsa_rope qrope = {0}, *qrope_p = NULL;
    if (vs && vs->vision_state) {
        qrope.rope_pos0 = rope_pos0;
        qrope.mpos = positions;
        p36_session_qsa_pre(vs, pos0, qrope.pre);
        qrope_p = &qrope;
    }
    const p36_qwen4_layer *ql = &g_p36_qwen4.layer[il];
    const p36_gpu_tensor *q_in = rt->qsa_qk;
    const p36_gpu_tensor *k_in = rt->qsa_qk;
    uint32_t q_stride = 640u, k_stride = 640u, k_off = 512u;
    bool ok = true;
    if (ql->idx_k_proj != NULL) {
        /* Split GGUF indexer weights: idx_q_proj [512, 2048], idx_k_proj [128, 2048] */
        q_stride = 512u; k_stride = 128u; k_off = 0u;
        k_in = rt->qsa_k;
        ok = p36_gpu_tensor_matmul_scaled(m, ql->idx_k_proj, qkv_in, rt->qsa_k,
                                          P36_N_EMBD, 128u, n_tok, 1.0f);
        if (ok && qsa_need_sparse) {
            ok = p36_gpu_tensor_matmul_scaled(m, ql->idx_q_proj, qkv_in, rt->qsa_qk,
                                              P36_N_EMBD, 512u, n_tok, 1.0f);
        }
    } else {
        /* Fused BCQ indexer weight: index_qk_proj [640, 2048] = [Q(512) | K(128)] */
        ok = p36_gpu_tensor_matmul_scaled(m, ql->idx_q_proj, qkv_in, rt->qsa_qk,
                                          P36_N_EMBD, 640u, n_tok, 1.0f);
    }
    if (ok && il < P36_N_LAYER && !rt->clover_preview &&
        n_tok > 1u && n_tok <= P36_MTP_MAX_DRAFT && rt->qsa_spec_qk_rows[il]) {
        const p36_gpu_tensor *src_k = (ql->idx_k_proj != NULL) ? rt->qsa_k : rt->qsa_qk;
        const uint32_t k_w = (ql->idx_k_proj != NULL) ? 128u : 640u;
        ok = p36_gpu_copy_f32_tensor(rt->qsa_spec_qk_rows[il], src_k, n_tok * k_w) != 0;
        rt->qsa_spec_pos0 = pos0;
    }
    if (ok) {
        ok = p36_gpu_qsa_pool_qrope_tensor(
                 rt->qsa_q, rt->qsa_kraw_tail[il], rt->qsa_kpool_q8[il], rt->qsa_kpool_sc[il],
                 q_in, k_in, m->map, m->size,
                 ql->idx_q_norm->abs_offset, ql->idx_k_norm->abs_offset,
                 pos0, n_tok, q_stride, k_stride, k_off,
                 (qsa_need_sparse && !kv_only) ? 1u : 0u, P36_RMS_EPS, qrope_p) != 0;
    }
    return ok;
}

/* Sub-batched paged QSA attention fallback when the full chunk doesn't fit in pool_slots
 * (or on non-overlapped callers).  Caller must have flushed any prior GPU writes before t0=0. */
static bool p36_vulkan_paged_attn_subbatch(p36_vulkan_runtime *rt,
                                           const p36_vulkan_full_attn_cache *cache,
                                           uint32_t pos0,
                                           uint32_t n_tok,
                                           uint32_t init_sub_cap,
                                           const uint32_t *sel_ptr,
                                           uint32_t *slot_blk_ptr,
                                           uint8_t *k_pool_ptr,
                                           uint8_t *v_pool_ptr,
                                           const p36_gpu_tensor *q,
                                           const p36_gpu_tensor *qg,
                                           p36_gpu_tensor *attn_out) {
    const uint32_t cap = (rt->prefill_cap > 0u) ? rt->prefill_cap : 1u;
    uint32_t t0 = 0u;
    while (t0 < n_tok) {
        uint32_t sub = n_tok - t0;
        if (sub > cap) sub = cap;
        if (t0 == 0u && init_sub_cap > 0u && sub > init_sub_cap) sub = init_sub_cap;
        if (t0 > 0u && !p36_gpu_flush()) return false;
        while (!p36_mflashkv_prepare_batch(rt->mflashkv, cache->mflash_layer,
                                           pos0 + t0, sub,
                                           sel_ptr + (size_t)t0 * 512u,
                                           slot_blk_ptr, k_pool_ptr, v_pool_ptr)) {
            if (sub <= 1u) return false;
            sub >>= 1u;
        }
        if (t0 == 0u && sub == n_tok) {
            if (!p36_gpu_qsa_attn_paged_tensor(
                    attn_out, q, qg,
                    rt->mflashkv_k_pool, rt->mflashkv_v_pool, rt->mflashkv_slot_blk,
                    pos0, sub,
                    P36_N_HEAD, P36_N_HEAD_KV, P36_N_HEAD_DIM,
                    cache->type_k, cache->type_v,
                    cache->k_row_bytes, cache->v_row_bytes,
                    rt->qsa_split_verify ? 1u : 0u)) {
                return false;
            }
        } else {
            const uint64_t q_row_bytes = (uint64_t)P36_N_HEAD * P36_N_HEAD_DIM * sizeof(float);
            const uint64_t qg_row_bytes = (uint64_t)P36_N_HEAD * P36_N_HEAD_DIM * 2u * sizeof(float);
            const uint64_t out_row_bytes = (uint64_t)P36_N_HEAD * P36_N_HEAD_DIM * sizeof(float);
            p36_gpu_tensor *q_v = p36_gpu_tensor_view(q, (uint64_t)t0 * q_row_bytes, (uint64_t)sub * q_row_bytes);
            p36_gpu_tensor *qg_v = p36_gpu_tensor_view(qg, (uint64_t)t0 * qg_row_bytes, (uint64_t)sub * qg_row_bytes);
            p36_gpu_tensor *out_v = p36_gpu_tensor_view(attn_out, (uint64_t)t0 * out_row_bytes, (uint64_t)sub * out_row_bytes);
            const bool ok = q_v && qg_v && out_v &&
                p36_gpu_qsa_attn_paged_tensor(
                    out_v, q_v, qg_v,
                    rt->mflashkv_k_pool, rt->mflashkv_v_pool, rt->mflashkv_slot_blk,
                    pos0 + t0, sub,
                    P36_N_HEAD, P36_N_HEAD_KV, P36_N_HEAD_DIM,
                    cache->type_k, cache->type_v,
                    cache->k_row_bytes, cache->v_row_bytes,
                    rt->qsa_split_verify ? 1u : 0u) != 0;
            p36_gpu_tensor_free(out_v);
            p36_gpu_tensor_free(qg_v);
            p36_gpu_tensor_free(q_v);
            if (!ok) return false;
        }
        t0 += sub;
    }
    return true;
}

static bool p36_full_attn_core_vulkan(p36_vulkan_runtime *rt,
                                      const p36_session *vs,
                                      const p36_model *m,
                                      const p36_layer_weights *l,
                                      p36_vulkan_full_attn_cache *cache,
                                      bool quality,
                                      uint32_t il,
                                      uint32_t pos0,
                                      uint32_t rope_pos0,
                                      const uint32_t *positions,
                                      uint32_t n_tok,
                                      const p36_gpu_tensor *qkv_in,
                                      bool kv_only,
                                      p36_gpu_tensor *qg,
                                      p36_gpu_tensor *q,
                                      p36_gpu_tensor *k,
                                      p36_gpu_tensor *v,
                                      p36_gpu_tensor *attn_out) {
    if (!kv_only &&
        !p36_vulkan_prepare_attn_heads(q, qg, m, l->attn_q_norm,
                                       P36_N_HEAD_DIM * 2u, P36_N_HEAD,
                                       rope_pos0, n_tok, positions, quality)) return false;
    if (!p36_vulkan_store_kv_rows(rt, m, l, cache, quality, il, pos0, rope_pos0,
                                  positions, n_tok, k, v)) return false;
    const bool sealkv = p36_kv_is_sealkv(cache->type_k);
    if (rt->clover_preview) p36_gpu_set_attn_bidirectional(true);
    const bool qsa_active = p36_qsa_is_active(rt, vs, il, pos0, rope_pos0, positions, quality);
    bool attn_ok = true;
    if (cache->paged && !qsa_active && !kv_only) {
        fprintf(stderr, "p36: MFlashKV paged KV needs the QSA attention path (layer %u)\n", il);
        return false;
    }
    if (sealkv && !qsa_active && !kv_only) {
        fprintf(stderr, "p36: SealKV needs the QSA attention path (layer %u: quality, clover preview "
                        "or a missing indexer weight)\n", il);
        return false;
    }
    /* SealKV: {bound, ring, sink} for the attention kernels (positions [sink, bound) are sealed) */
    const uint32_t seal_pc[3] = { p36_sealkv_bound(pos0), cache->ring, P36_SEALKV_SINK };
    if (qsa_active) {
        /* SealKV and MFlashKV always take the QSA kernels: below 2048 keys qsa_topk keeps every block. */
        const bool qsa_need_sparse = (pos0 + n_tok > 2048u) || sealkv || cache->paged;
        attn_ok = p36_vulkan_qsa_index_pool(rt, vs, m, il, pos0, rope_pos0, positions,
                                            n_tok, qkv_in, qsa_need_sparse, kv_only);
        if (kv_only) {
            /* pooled index keys and kraw_tail are updated: commit staged KV rows if paged */
            if (attn_ok && cache->paged) {
                const uint8_t *k_stage_ptr = (const uint8_t *)p36_gpu_tensor_contents(rt->mflashkv_k_stage);
                const uint8_t *v_stage_ptr = (const uint8_t *)p36_gpu_tensor_contents(rt->mflashkv_v_stage);
                uint8_t *k_pool_ptr = (uint8_t *)p36_gpu_tensor_contents(rt->mflashkv_k_pool);
                uint8_t *v_pool_ptr = (uint8_t *)p36_gpu_tensor_contents(rt->mflashkv_v_pool);
                if (!k_stage_ptr || !v_stage_ptr || !k_pool_ptr || !v_pool_ptr ||
                    !p36_mflashkv_commit_rows(rt->mflashkv, cache->mflash_layer, pos0, n_tok,
                                              k_stage_ptr, v_stage_ptr, k_pool_ptr, v_pool_ptr)) {
                    attn_ok = false;
                }
            }
        } else if (attn_ok && qsa_need_sparse && cache->paged) {
            attn_ok = p36_gpu_qsa_select_blocks_tensor(
                          rt->qsa_scores, rt->qsa_sel_blk,
                          rt->qsa_q, rt->qsa_kpool_q8[il], rt->qsa_kpool_sc[il],
                          pos0, n_tok, rt->qsa_max_blocks) != 0;
            if (attn_ok) {
                const uint32_t *sel_ptr = (const uint32_t *)p36_gpu_tensor_contents(rt->qsa_sel_blk);
                const uint8_t *k_stage_ptr = (const uint8_t *)p36_gpu_tensor_contents(rt->mflashkv_k_stage);
                const uint8_t *v_stage_ptr = (const uint8_t *)p36_gpu_tensor_contents(rt->mflashkv_v_stage);
                uint8_t *k_pool_ptr = (uint8_t *)p36_gpu_tensor_contents(rt->mflashkv_k_pool);
                uint8_t *v_pool_ptr = (uint8_t *)p36_gpu_tensor_contents(rt->mflashkv_v_pool);
                uint32_t *slot_blk_ptr = (uint32_t *)p36_gpu_tensor_contents(rt->mflashkv_slot_blk);
                if (!sel_ptr || !k_stage_ptr || !v_stage_ptr || !k_pool_ptr || !v_pool_ptr || !slot_blk_ptr ||
                    !p36_mflashkv_commit_rows(rt->mflashkv, cache->mflash_layer, pos0, n_tok,
                                              k_stage_ptr, v_stage_ptr, k_pool_ptr, v_pool_ptr) ||
                    !p36_vulkan_paged_attn_subbatch(rt, cache, pos0, n_tok, 0u,
                                                    sel_ptr, slot_blk_ptr, k_pool_ptr, v_pool_ptr,
                                                    q, qg, attn_out)) {
                    attn_ok = false;
                }
            }
        } else if (attn_ok && qsa_need_sparse) {
            attn_ok = p36_gpu_qsa_select_and_attn_tensor(
                          attn_out, rt->qsa_scores, rt->qsa_sel_blk,
                          rt->qsa_q, rt->qsa_kpool_q8[il], rt->qsa_kpool_sc[il],
                          q, qg, cache->k, cache->v,
                          pos0, n_tok, rt->qsa_max_blocks,
                          P36_N_HEAD, P36_N_HEAD_KV, P36_N_HEAD_DIM,
                          cache->type_k, cache->type_v,
                          cache->k_row_bytes, cache->v_row_bytes,
                          rt->qsa_split_verify ? 1u : 0u, sealkv ? seal_pc : NULL) != 0;
        } else if (attn_ok) {
            attn_ok = p36_gpu_attn_decode_tensor(attn_out, q, qg,
                                                 cache->k, cache->v, rt->scores,
                                                 m->map, m->size,
                                                 l->attn_sinks ? l->attn_sinks->abs_offset : 0,
                                                 l->attn_sinks != NULL,
                                                 pos0, n_tok,
                                                 P36_N_HEAD, P36_N_HEAD_KV, P36_N_HEAD_DIM,
                                                 cache->type_k, cache->type_v,
                                                 cache->k_row_bytes, cache->v_row_bytes) != 0;
        }
    } else if (cache->paged && kv_only) {
        const uint8_t *k_stage_ptr = (const uint8_t *)p36_gpu_tensor_contents(rt->mflashkv_k_stage);
        const uint8_t *v_stage_ptr = (const uint8_t *)p36_gpu_tensor_contents(rt->mflashkv_v_stage);
        uint8_t *k_pool_ptr = (uint8_t *)p36_gpu_tensor_contents(rt->mflashkv_k_pool);
        uint8_t *v_pool_ptr = (uint8_t *)p36_gpu_tensor_contents(rt->mflashkv_v_pool);
        if (!k_stage_ptr || !v_stage_ptr || !k_pool_ptr || !v_pool_ptr ||
            !p36_mflashkv_commit_rows(rt->mflashkv, cache->mflash_layer, pos0, n_tok,
                                      k_stage_ptr, v_stage_ptr, k_pool_ptr, v_pool_ptr)) {
            attn_ok = false;
        }
    } else if (!kv_only) {
        attn_ok = p36_gpu_attn_decode_tensor(attn_out,
                                             q,
                                             qg,
                                             cache->k,
                                             cache->v,
                                             rt->scores,
                                             m->map,
                                             m->size,
                                             l->attn_sinks ? l->attn_sinks->abs_offset : 0,
                                             l->attn_sinks != NULL,
                                             pos0,
                                             n_tok,
                                             P36_N_HEAD,
                                             P36_N_HEAD_KV,
                                             P36_N_HEAD_DIM,
                                             cache->type_k,
                                             cache->type_v,
                                             cache->k_row_bytes,
                                             cache->v_row_bytes) != 0;
    }
    if (rt->clover_preview) p36_gpu_set_attn_bidirectional(false);
    if (!attn_ok) {
        return false;
    }
    if (sealkv) {
        /* Seal the blocks that left the window during this forward: [bound(pos0), bound(end)). */
        const uint32_t b0 = p36_sealkv_bound(pos0), b1 = p36_sealkv_bound(pos0 + n_tok);
        if (b1 > b0) {
            const uint32_t blk0 = (b0 - P36_SEALKV_SINK) / P36_SEALKV_BLOCK;
            const uint32_t nblk = (b1 - b0) / P36_SEALKV_BLOCK;
            const uint32_t blk_off = p36_sealkv_blk_off(cache->ring);
            if (!p36_gpu_sealkv_seal_tensor(cache->k, p36_sealkv_bits(cache->type_k), blk0, nblk,
                                            P36_SEALKV_SINK, cache->ring,
                                            p36_sealkv_row_words(cache->type_k),
                                            p36_sealkv_blk_words(cache->type_k), blk_off) ||
                !p36_gpu_sealkv_seal_tensor(cache->v, p36_sealkv_bits(cache->type_v), blk0, nblk,
                                            P36_SEALKV_SINK, cache->ring,
                                            p36_sealkv_row_words(cache->type_v),
                                            p36_sealkv_blk_words(cache->type_v), blk_off)) {
                fprintf(stderr, "p36: SealKV seal failed at layer=%u blocks=[%u,%u)\n", il, blk0, blk0 + nblk);
                return false;
            }
        }
        /* Diagnostic (P36_SEALKV_DUMP, parity vs tests/sealkv/sealkv_ref.py): the whole cache
         * tensors of each layer after the first chunk. */
        const char *dpos = getenv("P36_SEALKV_DUMP_POS");   /* also q, gate, output at that pos0 */
        const bool at_pos = dpos && dpos[0] && pos0 == (uint32_t)strtoul(dpos, NULL, 10);
        if ((pos0 == 0u || at_pos) && getenv("P36_SEALKV_DUMP")) {
            char tag[96];
            const uint32_t end = pos0 + n_tok;
            p36_gpu_synchronize();
            snprintf(tag, sizeof(tag), "cache_l%u_k_%s_r%u_n%u_p%u", il, p36_kv_cache_type_name(cache->type_k), cache->ring, end, pos0);
            p36_vk_layer0_dump(tag, cache->k, p36_sealkv_bytes(cache->type_k, cache->ring, end));
            snprintf(tag, sizeof(tag), "cache_l%u_v_%s_r%u_n%u_p%u", il, p36_kv_cache_type_name(cache->type_v), cache->ring, end, pos0);
            p36_vk_layer0_dump(tag, cache->v, p36_sealkv_bytes(cache->type_v, cache->ring, end));
            if (at_pos && !kv_only) {
                snprintf(tag, sizeof(tag), "attn_l%u_q_p%u_n%u", il, pos0, n_tok);
                p36_vk_layer0_dump(tag, q, (uint64_t)n_tok * P36_N_HEAD * P36_N_HEAD_DIM * sizeof(float));
                snprintf(tag, sizeof(tag), "attn_l%u_qg_p%u_n%u", il, pos0, n_tok);
                p36_vk_layer0_dump(tag, qg, (uint64_t)n_tok * P36_N_HEAD * P36_N_HEAD_DIM * 2u * sizeof(float));
                snprintf(tag, sizeof(tag), "attn_l%u_out_p%u_n%u", il, pos0, n_tok);
                p36_vk_layer0_dump(tag, attn_out, (uint64_t)n_tok * P36_N_HEAD * P36_N_HEAD_DIM * sizeof(float));
            }
        }
    }
    return true;
}

static bool p36_vulkan_prepare_qkv_q8(p36_vulkan_runtime *rt,
                                      const p36_layer_weights *l,
                                      const p36_gpu_tensor *inp,
                                      uint32_t n_tok,
                                      const p36_gpu_tensor **qkv_q8_out) {
    const p36_gpu_tensor *qkv_q8 = rt->inp_q8;
    if (p36_hadamard_rotate_enabled(l->attn_q) ||
        p36_hadamard_rotate_enabled(l->attn_k) ||
        p36_hadamard_rotate_enabled(l->attn_v)) {
        if (!p36_hadamard_prepare(rt, inp, P36_N_EMBD, n_tok)) {
            rt->inp_q8_valid = false;
            return false;
        }
        qkv_q8 = rt->had_q8;
    } else if ((!p36_tensor_is_bcq(l->attn_q) && l->attn_q->type != P36_TENSOR_Q8_0) ||
               (!p36_tensor_is_bcq(l->attn_k) && l->attn_k->type != P36_TENSOR_Q8_0) ||
               (!p36_tensor_is_bcq(l->attn_v) && l->attn_v->type != P36_TENSOR_Q8_0)) {
        if (!rt->inp_q8_valid &&
            !p36_gpu_quantize_q8_k_tensor(rt->inp_q8, inp, P36_N_EMBD, n_tok)) {
            rt->inp_q8_valid = false;
            return false;
        }
    }
    rt->inp_q8_valid = false;
    *qkv_q8_out = qkv_q8;
    return true;
}

static bool p36_vulkan_project_qkv(const p36_model *m,
                                   const p36_layer_weights *l,
                                   uint32_t il,
                                   uint32_t pos0,
                                   uint32_t n_tok,
                                   const p36_gpu_tensor *qkv_in,
                                   const p36_gpu_tensor *qkv_q8,
                                   bool kv_only,
                                   p36_gpu_tensor *attn_qg,
                                   p36_gpu_tensor *attn_k,
                                   p36_gpu_tensor *attn_v) {
    if (!kv_only &&
        !p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_q, qkv_in, qkv_q8, attn_qg,
                                                  P36_N_EMBD, P36_N_HEAD * P36_N_HEAD_DIM * 2u, n_tok,
                                                  p36_tensor_scalar_or(m, l->attn_q_scale, 1.0f))) {
        fprintf(stderr, "p36: full_attn attn_q failed at layer=%u pos=%u\n", il, pos0);
        return false;
    }
    if (!p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_k, qkv_in, qkv_q8, attn_k,
                                                  P36_N_EMBD, P36_N_HEAD_KV * P36_N_HEAD_DIM, n_tok,
                                                  p36_tensor_scalar_or(m, l->attn_k_scale, 1.0f))) {
        fprintf(stderr, "p36: full_attn attn_k failed at layer=%u pos=%u\n", il, pos0);
        return false;
    }
    if (!p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_v, qkv_in, qkv_q8, attn_v,
                                                  P36_N_EMBD, P36_N_HEAD_KV * P36_N_VALUE_DIM, n_tok,
                                                  p36_tensor_scalar_or(m, l->attn_v_scale, 1.0f))) {
        fprintf(stderr, "p36: full_attn attn_v failed at layer=%u pos=%u\n", il, pos0);
        return false;
    }
    return true;
}

static bool p36_forward_full_attn_vulkan_model(p36_vulkan_runtime *rt,
                                               const p36_session *vs,
                                               const p36_model *m,
                                               const p36_layer_weights *l,
                                               p36_vulkan_full_attn_cache *cache,
                                               bool quality,
                                               uint32_t il,
                                               uint32_t pos0,
                                               uint32_t rope_pos0,
                                               const uint32_t *positions,
                                               uint32_t n_tok,
                                               const p36_gpu_tensor *inp,
                                               p36_gpu_tensor *out) {
    if (!rt || !m || !l || !cache || !inp || !out) return false;
    const p36_gpu_tensor *qkv_in = inp;
    /* rt->attn_kv_only (MTP KV fill): write this layer's K/V cache and QSA pooled index keys,
     * skip Q, attention and the output projection.  Nothing reads the slice's layer output. */
    const bool kv_only = rt->attn_kv_only;
    const bool qsa_active = p36_qsa_is_active(rt, vs, il, pos0, rope_pos0, positions, quality);
    const char *no_ov_env = getenv("P36_NVME_KV_NO_OVERLAP");
    const bool overlap = cache->paged && !kv_only && qsa_active &&
                         (!no_ov_env || !no_ov_env[0] || no_ov_env[0] != '1');
    if (overlap) {
        /* Phase 1: QSA indexer + block selection first (reads only qkv_in). */
        if (!p36_vulkan_qsa_index_pool(rt, vs, m, il, pos0, rope_pos0, positions, n_tok,
                                       qkv_in, true, false) ||
            !p36_gpu_qsa_select_blocks_tensor(
                rt->qsa_scores, rt->qsa_sel_blk,
                rt->qsa_q, rt->qsa_kpool_q8[il], rt->qsa_kpool_sc[il],
                pos0, n_tok, rt->qsa_max_blocks)) {
            rt->inp_q8_valid = false;
            return false;
        }
        /* Flush and wait for qsa_sel_blk; this also guarantees any prior layer's
         * qsa_attn_paged has finished reading pool/slot_blk, and keeps the GPU idle
         * so grabbing host pointers below triggers zero extra flushes. */
        const uint32_t *sel_ptr = (const uint32_t *)p36_gpu_tensor_contents(rt->qsa_sel_blk);
        if (!sel_ptr) {
            rt->inp_q8_valid = false;
            return false;
        }
        const uint8_t *k_stage_ptr = (const uint8_t *)p36_gpu_tensor_contents(rt->mflashkv_k_stage);
        const uint8_t *v_stage_ptr = (const uint8_t *)p36_gpu_tensor_contents(rt->mflashkv_v_stage);
        uint8_t *k_pool_ptr = (uint8_t *)p36_gpu_tensor_contents(rt->mflashkv_k_pool);
        uint8_t *v_pool_ptr = (uint8_t *)p36_gpu_tensor_contents(rt->mflashkv_v_pool);
        uint32_t *slot_blk_ptr = (uint32_t *)p36_gpu_tensor_contents(rt->mflashkv_slot_blk);
        if (!k_stage_ptr || !v_stage_ptr || !k_pool_ptr || !v_pool_ptr || !slot_blk_ptr) {
            rt->inp_q8_valid = false;
            return false;
        }

        /* Phase 1.5 (for n_tok <= 16, standard positions): pre-reserve direct pool slots
         * so Phase 2 writes KV rows directly into mflashkv_k_pool/v_pool, eliminating Sync #2
         * and commit_rows while keeping full GPU/NVMe overlap. */
        const bool direct_store = (n_tok <= 16u) && !positions;
        uint32_t dslots[8];
        if (direct_store) {
            if (p36_mflashkv_reserve_direct_slots(rt->mflashkv, cache->mflash_layer,
                                                  pos0, n_tok, dslots, 8u,
                                                  k_pool_ptr, v_pool_ptr) == 0u) {
                rt->inp_q8_valid = false;
                return false;
            }
        }

        /* Phase 2: Submit GPU Q/K/V + Q norm/RoPE + direct-to-pool (or staged) KV store asynchronously. */
        const p36_gpu_tensor *qkv_q8 = NULL;
        if (!p36_vulkan_prepare_qkv_q8(rt, l, inp, n_tok, &qkv_q8) ||
            !p36_vulkan_project_qkv(m, l, il, pos0, n_tok, qkv_in, qkv_q8, false,
                                    rt->attn_qg, rt->attn_k, rt->attn_v) ||
            !p36_vulkan_prepare_attn_heads(rt->attn_q, rt->attn_qg, m, l->attn_q_norm,
                                           P36_N_HEAD_DIM * 2u, P36_N_HEAD,
                                           rope_pos0, n_tok, positions, quality)) {
            return false;
        }
        if (direct_store) {
            const uint32_t pool_cap = p36_mflashkv_pool_slots(rt->mflashkv) * P36_MFKV_BLK_TOKS;
            if (n_tok == 1u) {
                if (!p36_vulkan_store_kv_rows_dst(m, l, cache, quality, il,
                                                  rt->mflashkv_k_pool, rt->mflashkv_v_pool,
                                                  dslots[0] * P36_MFKV_BLK_TOKS + (pos0 & 3u),
                                                  pool_cap, pos0, rope_pos0, NULL, 1u,
                                                  rt->attn_k, rt->attn_v)) {
                    return false;
                }
            } else {
                const uint64_t k_row_f32_bytes = (uint64_t)P36_N_HEAD_KV * P36_N_HEAD_DIM * sizeof(float);
                const uint64_t v_row_f32_bytes = (uint64_t)P36_N_HEAD_KV * P36_N_VALUE_DIM * sizeof(float);
                const uint32_t blk0 = pos0 >> 2;
                uint32_t done = 0u;
                while (done < n_tok) {
                    const uint32_t cur_pos = pos0 + done;
                    const uint32_t blk_i = (cur_pos >> 2) - blk0;
                    const uint32_t lane0 = cur_pos & 3u;
                    uint32_t take = P36_MFKV_BLK_TOKS - lane0;
                    if (take > n_tok - done) take = n_tok - done;
                    p36_gpu_tensor *k_v = p36_gpu_tensor_view(
                        rt->attn_k, (uint64_t)done * k_row_f32_bytes, (uint64_t)take * k_row_f32_bytes);
                    p36_gpu_tensor *v_v = p36_gpu_tensor_view(
                        rt->attn_v, (uint64_t)done * v_row_f32_bytes, (uint64_t)take * v_row_f32_bytes);
                    const bool store_ok = k_v && v_v &&
                        p36_vulkan_store_kv_rows_dst(m, l, cache, quality, il,
                                                     rt->mflashkv_k_pool, rt->mflashkv_v_pool,
                                                     dslots[blk_i] * P36_MFKV_BLK_TOKS + lane0,
                                                     pool_cap, cur_pos, rope_pos0 + done, NULL, take,
                                                     k_v, v_v);
                    p36_gpu_tensor_free(v_v);
                    p36_gpu_tensor_free(k_v);
                    if (!store_ok) return false;
                    done += take;
                }
            }
        } else {
            if (!p36_vulkan_store_kv_rows(rt, m, l, cache, quality, il, pos0, rope_pos0,
                                          positions, n_tok, rt->attn_k, rt->attn_v)) {
                return false;
            }
        }
        if (!p36_gpu_submit_async()) {
            return false;
        }

        /* Phase 3: Concurrent CPU LRU + NVMe io_uring reads while GPU executes Phase 2.
         * Never call p36_gpu_tensor_contents() before p36_gpu_flush() completes. */
        const bool prep_ok = p36_mflashkv_prepare_batch(
            rt->mflashkv, cache->mflash_layer, pos0, n_tok,
            sel_ptr, slot_blk_ptr, k_pool_ptr, v_pool_ptr);
        if (direct_store) {
            if (prep_ok) {
                /* Skip Sync #2 and commit_rows: Phase 2 wrote KV directly into k_pool/v_pool
                 * and Vulkan hazard tracking + submission order serialize Phase 4. */
                if (!p36_gpu_qsa_attn_paged_tensor(
                        rt->attn_out, rt->attn_q, rt->attn_qg,
                        rt->mflashkv_k_pool, rt->mflashkv_v_pool, rt->mflashkv_slot_blk,
                        pos0, n_tok,
                        P36_N_HEAD, P36_N_HEAD_KV, P36_N_HEAD_DIM,
                        cache->type_k, cache->type_v,
                        cache->k_row_bytes, cache->v_row_bytes,
                        rt->qsa_split_verify ? 1u : 0u)) {
                    return false;
                }
            } else {
                if (!p36_gpu_flush() ||
                    !p36_vulkan_paged_attn_subbatch(rt, cache, pos0, n_tok,
                                                    (n_tok > 1u) ? (n_tok >> 1u) : 1u,
                                                    sel_ptr, slot_blk_ptr, k_pool_ptr, v_pool_ptr,
                                                    rt->attn_q, rt->attn_qg, rt->attn_out)) {
                    return false;
                }
            }
        } else {
            if (!p36_gpu_flush()) return false;

            if (prep_ok) {
                if (!p36_mflashkv_commit_rows_keep_pin(rt->mflashkv, cache->mflash_layer, pos0, n_tok,
                                                      k_stage_ptr, v_stage_ptr, k_pool_ptr, v_pool_ptr) ||
                    !p36_gpu_qsa_attn_paged_tensor(
                        rt->attn_out, rt->attn_q, rt->attn_qg,
                        rt->mflashkv_k_pool, rt->mflashkv_v_pool, rt->mflashkv_slot_blk,
                        pos0, n_tok,
                        P36_N_HEAD, P36_N_HEAD_KV, P36_N_HEAD_DIM,
                        cache->type_k, cache->type_v,
                        cache->k_row_bytes, cache->v_row_bytes,
                        rt->qsa_split_verify ? 1u : 0u)) {
                    return false;
                }
            } else {
                if (!p36_mflashkv_commit_rows(rt->mflashkv, cache->mflash_layer, pos0, n_tok,
                                              k_stage_ptr, v_stage_ptr, k_pool_ptr, v_pool_ptr) ||
                    !p36_vulkan_paged_attn_subbatch(rt, cache, pos0, n_tok,
                                                    (n_tok > 1u) ? (n_tok >> 1u) : 1u,
                                                    sel_ptr, slot_blk_ptr, k_pool_ptr, v_pool_ptr,
                                                    rt->attn_q, rt->attn_qg, rt->attn_out)) {
                    return false;
                }
            }
        }
    } else {
        const p36_gpu_tensor *qkv_q8 = NULL;
        if (!p36_vulkan_prepare_qkv_q8(rt, l, inp, n_tok, &qkv_q8) ||
            !p36_vulkan_project_qkv(m, l, il, pos0, n_tok, qkv_in, qkv_q8, kv_only,
                                    rt->attn_qg, rt->attn_k, rt->attn_v) ||
            !p36_full_attn_core_vulkan(rt, vs, m, l, cache, quality, il, pos0, rope_pos0, positions, n_tok,
                                       qkv_in, kv_only, rt->attn_qg, rt->attn_q, rt->attn_k, rt->attn_v,
                                       rt->attn_out)) {
            return false;
        }
        if (kv_only) return true;
    }
    if (p36_hadamard_rotate_enabled(l->attn_output)) {
        if (!p36_hadamard_prepare(rt, rt->attn_out, P36_N_SSM_INNER, n_tok) ||
            !p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_output, rt->attn_out, rt->had_q8, out,
                                                      P36_N_SSM_INNER, P36_N_EMBD, n_tok,
                                                      p36_tensor_scalar_or(m, l->attn_output_scale, 1.0f))) {
            fprintf(stderr, "p36: full_attn attn_output failed at layer=%u pos=%u\n", il, pos0);
            return false;
        }
    } else if (!p36_gpu_tensor_matmul_scaled(m, l->attn_output, rt->attn_out, out,
                                             P36_N_SSM_INNER, P36_N_EMBD, n_tok,
                                             p36_tensor_scalar_or(m, l->attn_output_scale, 1.0f))) {
        fprintf(stderr, "p36: full_attn attn_output failed at layer=%u pos=%u\n", il, pos0);
        return false;
    }
    return true;
}

static bool p36_forward_full_attn_vulkan(p36_session *s,
                                         const p36_layer_weights *l,
                                         uint32_t il,
                                         uint32_t pos0,
                                         const uint32_t *positions,
                                         uint32_t n_tok,
                                         const p36_gpu_tensor *inp,
                                         p36_gpu_tensor *out) {
    p36_engine *e;
    p36_vulkan_runtime *rt;
    if (!s) return false;
    e = s->engine;
    rt = (p36_vulkan_runtime *)s->runtime;
    return p36_forward_full_attn_vulkan_model(rt,
                                              s,
                                              &e->model,
                                              l,
                                              &rt->full[il],
                                              e->quality,
                                              il,
                                              pos0,
                                              (uint32_t)((int32_t)pos0 + s->rope_delta),
                                              positions,
                                              n_tok,
                                              inp,
                                              out);
}

/* K-quant alpha/beta on a MoE file can read the live q8_K input: the
 * float route would quantize the same row into identical bytes first. */
static bool p36_recur_q8_reuse(const p36_tensor *t, bool live) {
    return live && !P36_MODEL_DENSE && !p36_hadamard_rotate_enabled(t) &&
           (t->type == P36_TENSOR_Q2_K || t->type == P36_TENSOR_Q3_K ||
            t->type == P36_TENSOR_Q4_K || t->type == P36_TENSOR_Q5_K ||
            t->type == P36_TENSOR_Q6_K);
}

/* GDN tail shared by the single-session forward and the Qwen4 batched decode: norm + gate of
 * rt->recur_proj by rt->recur_z over n_tok rows, then ssm_out into out.  Row-wise kernels only. */
static bool p36_recurrent_tail_vulkan(p36_engine *e, p36_vulkan_runtime *rt,
                                      const p36_layer_weights *l, uint32_t il,
                                      uint32_t n_tok, p36_gpu_tensor *out) {
    bool norm_gate_q8 = false;
    if (!p36_tensor_is_bcq(l->ssm_out)) {
        norm_gate_q8 = !e->quality &&
            p36_gpu_recurrent_norm_gate_q8_k_tensor(
                rt->recur_proj, rt->inp_q8, rt->recur_z,
                e->model.map, e->model.size, l->ssm_norm->abs_offset,
                n_tok * P36_N_SSM_DT_RANK, P36_RMS_EPS);
    }
    bool norm_gate_fused = norm_gate_q8 || (!e->quality &&
        p36_gpu_recurrent_norm_gate_tensor(
            rt->recur_proj, rt->recur_z, e->model.map, e->model.size,
            l->ssm_norm->abs_offset, P36_N_SSM_STATE,
            n_tok * P36_N_SSM_DT_RANK, P36_RMS_EPS));
    /* qwen4exp gates the GDN output with sigmoid(z), qwen35 with silu(z);
     * the fused kernels follow p36_gpu_set_recurrent_gate_sigmoid. */
    if (!norm_gate_fused &&
        (!p36_gpu_rms_norm_weight_rows_tensor(
             rt->recur_proj, rt->recur_proj,
             e->model.map, e->model.size, l->ssm_norm->abs_offset,
             P36_N_SSM_STATE, n_tok * P36_N_SSM_DT_RANK, P36_RMS_EPS) ||
         !(e->variant == P36_VARIANT_QWEN4EXP ?
           p36_gpu_qwen4_sigmoid_mul_tensor(rt->recur_proj, rt->recur_proj, rt->recur_z,
                                            n_tok * P36_N_SSM_INNER) :
           p36_gpu_swiglu_tensor(
             rt->recur_proj, rt->recur_z, rt->recur_proj,
             n_tok * P36_N_SSM_INNER, 0.0f, 1.0f)))) {
        return false;
    }
    if (e->quality && !p36_gpu_tensor_all_finite(rt->recur_proj, n_tok * P36_N_SSM_INNER)) {
        fprintf(stderr, "p36: recurrent gated proj non-finite at layer=%u\n", il);
        return false;
    }
    float out_scale = p36_tensor_scalar_or(&e->model, l->ssm_out_scale, 1.0f);
    if (p36_hadamard_rotate_enabled(l->ssm_out) &&
        !p36_hadamard_prepare_grouped(rt, rt->recur_proj, P36_N_SSM_INNER, n_tok)) {
        return false;
    }
    bool out_ok = p36_hadamard_rotate_enabled(l->ssm_out) ?
        p36_gpu_tensor_matmul_q8_or_float_scaled(
            &e->model, l->ssm_out, rt->recur_proj, rt->had_q8, out,
            P36_N_SSM_INNER, P36_N_EMBD, n_tok, out_scale) :
        norm_gate_q8 ?
        p36_gpu_tensor_matmul_q8_or_float_scaled(
            &e->model, l->ssm_out, rt->recur_proj, rt->inp_q8, out,
            P36_N_SSM_INNER, P36_N_EMBD, n_tok, out_scale) :
        p36_gpu_tensor_matmul_scaled(
            &e->model, l->ssm_out, rt->recur_proj, out,
            P36_N_SSM_INNER, P36_N_EMBD, n_tok, out_scale);
    if (!out_ok) {
        fprintf(stderr, "p36: recurrent ssm_out failed at layer=%u\n", il);
        return false;
    }
    return true;
}

static bool p36_forward_recurrent_vulkan(p36_session *s,
                                         const p36_layer_weights *l,
                                         uint32_t il,
                                         uint32_t n_tok,
                                         const p36_gpu_tensor *inp,
                                         p36_gpu_tensor *out) {
    p36_engine *e;
    p36_vulkan_runtime *rt;
    p36_vulkan_recurrent_cache *cache;
    if (!s || !l || !inp || !out) return false;
    e = s->engine;
    rt = (p36_vulkan_runtime *)s->runtime;
    cache = &rt->recurrent[il];
    const char *q8_pair_env = getenv("P36_VK_Q8_PAIR");
    bool q8_pair = !getenv("P36_VK_STRICT_PARITY") &&
                   (!q8_pair_env || q8_pair_env[0] != '0');
    const bool recur_need_q8 = (!p36_tensor_is_bcq(l->attn_qkv) && l->attn_qkv->type != P36_TENSOR_Q8_0) ||
                               (!p36_tensor_is_bcq(l->attn_gate) && l->attn_gate->type != P36_TENSOR_Q8_0);
    if (recur_need_q8 &&
        !rt->inp_q8_valid &&
        !p36_gpu_quantize_q8_k_tensor(rt->inp_q8, inp, P36_N_EMBD, n_tok)) {
        return false;
    }
    rt->inp_q8_valid = false;
    /* rt->inp_q8 now holds q8_K(inp) and nothing below writes it before
     * the alpha/beta projections, so K-quant ones can read it directly
     * instead of quantizing inp again (MoE files route them float-side). */
    const bool inp_q8_live = recur_need_q8;
    const p36_gpu_tensor *qkv_in = inp;
    const p36_gpu_tensor *qkv_q8 = rt->inp_q8;
    if (p36_hadamard_rotate_enabled(l->attn_qkv) ||
        p36_hadamard_rotate_enabled(l->attn_gate)) {
        if (!p36_hadamard_prepare(rt, inp, P36_N_EMBD, n_tok)) return false;
        qkv_q8 = rt->had_q8;
    }
    bool pair_projected = q8_pair && n_tok == 1u &&
                          l->attn_qkv->type == P36_TENSOR_Q8_0 &&
                          l->attn_gate->type == P36_TENSOR_Q8_0 &&
                          p36_gpu_matmul_q8_0_pair_scaled_tensor(
                              rt->recur_qkv, rt->recur_z,
                              e->model.map, e->model.size,
                              l->attn_qkv->abs_offset, l->attn_gate->abs_offset,
                              P36_N_EMBD, P36_N_SSM_CONV_DIM, P36_N_SSM_INNER, inp,
                              p36_tensor_scalar_or(&e->model, l->attn_qkv_scale, 1.0f),
                              p36_tensor_scalar_or(&e->model, l->attn_gate_scale, 1.0f));
    if (!pair_projected) {
        bool serial_qkv = n_tok > 1u && n_tok <= 4u &&
                          getenv("P36_VK_SERIAL_QKV") != NULL;
        if (serial_qkv) {
            /* Diagnostic parity probe: project one row at a time into that
             * row's slot, so the batch dump compares equal-width rows. */
            for (uint32_t t = 0; t < n_tok; t++) {
                p36_gpu_tensor *in = p36_gpu_tensor_view(
                    qkv_in, (uint64_t)t * P36_N_EMBD * sizeof(float),
                    P36_N_EMBD * sizeof(float));
                p36_gpu_tensor *q = p36_gpu_tensor_view(
                    rt->recur_qkv, (uint64_t)t * P36_N_SSM_CONV_DIM * sizeof(float),
                    P36_N_SSM_CONV_DIM * sizeof(float));
                p36_gpu_tensor *z = p36_gpu_tensor_view(
                    rt->recur_z, (uint64_t)t * P36_N_SSM_INNER * sizeof(float),
                    P36_N_SSM_INNER * sizeof(float));
                bool ok = in && q && z &&
                    p36_gpu_tensor_matmul_q8_or_float_scaled(
                        &e->model, l->attn_qkv, in, qkv_q8, q,
                        P36_N_EMBD, P36_N_SSM_CONV_DIM, 1,
                        p36_tensor_scalar_or(&e->model, l->attn_qkv_scale, 1.0f)) &&
                    p36_gpu_tensor_matmul_q8_or_float_scaled(
                        &e->model, l->attn_gate, in, qkv_q8, z,
                        P36_N_EMBD, P36_N_SSM_INNER, 1,
                        p36_tensor_scalar_or(&e->model, l->attn_gate_scale, 1.0f));
                p36_gpu_tensor_free(in);
                p36_gpu_tensor_free(q);
                p36_gpu_tensor_free(z);
                if (!ok) {
                    fprintf(stderr, "p36: recurrent serial qkv failed at layer=%u row=%u\n",
                            il, t);
                    return false;
                }
            }
        } else {
            if (!p36_gpu_tensor_matmul_q8_or_float_scaled(&e->model, l->attn_qkv, qkv_in, qkv_q8, rt->recur_qkv,
                                                          P36_N_EMBD, P36_N_SSM_CONV_DIM, n_tok,
                                                          p36_tensor_scalar_or(&e->model, l->attn_qkv_scale, 1.0f))) {
                fprintf(stderr, "p36: recurrent attn_qkv failed at layer=%u\n", il);
                return false;
            }
            /* The z gate dispatch records before the host conv step so the flush
             * the conv's qkv read triggers completes both projections. */
            if (!p36_gpu_tensor_matmul_q8_or_float_scaled(&e->model, l->attn_gate, qkv_in, qkv_q8, rt->recur_z,
                                                          P36_N_EMBD, P36_N_SSM_INNER, n_tok,
                                                          p36_tensor_scalar_or(&e->model, l->attn_gate_scale, 1.0f))) {
                fprintf(stderr, "p36: recurrent attn_gate failed at layer=%u\n", il);
                return false;
            }
        }
    }
    if (il == 0u && getenv("P36_VK_DUMP_QKV")) {
        static uint32_t qkv_call;
        char tag[48];
        p36_gpu_synchronize();
        snprintf(tag, sizeof(tag), "qkv_pre_%u", qkv_call++);
        p36_vk_layer0_dump(tag, rt->recur_qkv,
            (uint64_t)n_tok * P36_N_SSM_CONV_DIM * sizeof(float));
    }
    bool front=false;
    if (!rt->clover_preview && !e->quality && !e->ssd_streaming && n_tok==1u && rt->recur_conv_fused &&
        P36_N_SSM_STATE==128u && P36_N_SSM_CONV==4u &&
        l->ssm_alpha->type==P36_TENSOR_Q8_0 && l->ssm_beta->type==P36_TENSOR_Q8_0) {
        const uint64_t offsets[5]={l->ssm_conv1d->abs_offset,l->ssm_alpha->abs_offset,
            l->ssm_beta->abs_offset,l->ssm_dt->abs_offset,l->ssm_a->abs_offset};
        front=p36_gpu_gdn_front_tensor(cache->conv,rt->recur_qkv,inp,
            rt->recur_q,rt->recur_k,rt->recur_v,rt->recur_gb,
            e->model.map,e->model.size,offsets,P36_N_EMBD,P36_N_SSM_GROUP,P36_N_SSM_DT_RANK,
            p36_tensor_scalar_or(&e->model,l->ssm_alpha_scale,1.0f),
            p36_tensor_scalar_or(&e->model,l->ssm_beta_scale,1.0f),P36_RMS_EPS)!=0;
    }
    if (front) goto recurrent_update;
    /* alpha/beta read only inp (clean since the qkv barrier): issue them
     * before the conv step so they share qkv/gate's barrier epoch instead
     * of each draining the queue behind conv. */
    pair_projected = q8_pair && n_tok == 1u &&
                     l->ssm_beta->type == P36_TENSOR_Q8_0 &&
                     l->ssm_alpha->type == P36_TENSOR_Q8_0 &&
                     p36_gpu_matmul_q8_0_pair_scaled_tensor(
                         rt->recur_beta, rt->recur_alpha,
                         e->model.map, e->model.size,
                         l->ssm_beta->abs_offset, l->ssm_alpha->abs_offset,
                         P36_N_EMBD, P36_N_SSM_DT_RANK, P36_N_SSM_DT_RANK, inp,
                         p36_tensor_scalar_or(&e->model, l->ssm_beta_scale, 1.0f),
                         p36_tensor_scalar_or(&e->model, l->ssm_alpha_scale, 1.0f));
    /* Both IQ2_S (this file's shape): one shared Q8_K quantize instead of
     * the two the individual calls below would each do internally, plus
     * one dispatch instead of two -- ssm_alpha/beta are tiny (2048x32) so
     * dispatch/quantize overhead dominates their cost, not DRAM bandwidth
     * (see research/karpathy/evidence/raw/iq2m-reprofile-2026-09-21.md). */
    if (!pair_projected && n_tok == 1u &&
        l->ssm_beta->type == P36_TENSOR_IQ2_S &&
        l->ssm_alpha->type == P36_TENSOR_IQ2_S) {
        if (!rt->inp_q8_valid &&
            !p36_gpu_quantize_q8_k_tensor(rt->inp_q8, inp, P36_N_EMBD, n_tok)) {
            return false;
        }
        rt->inp_q8_valid = false;
        pair_projected = p36_gpu_matmul_iq2s_pair_scaled_tensor(
            rt->recur_beta, rt->recur_alpha,
            e->model.map, e->model.size,
            l->ssm_beta->abs_offset, l->ssm_alpha->abs_offset,
            P36_N_EMBD, P36_N_SSM_DT_RANK, P36_N_SSM_DT_RANK, rt->inp_q8,
            p36_tensor_scalar_or(&e->model, l->ssm_beta_scale, 1.0f),
            p36_tensor_scalar_or(&e->model, l->ssm_alpha_scale, 1.0f));
    }
    if (!pair_projected) {
        if (!(p36_recur_q8_reuse(l->ssm_beta, inp_q8_live) ?
                  p36_gpu_tensor_matmul_q8_or_float_scaled :
                  p36_gpu_tensor_matmul_dense_q8_scaled)(
                &e->model, l->ssm_beta, inp, rt->inp_q8, rt->recur_beta,
                P36_N_EMBD, P36_N_SSM_DT_RANK, n_tok,
                p36_tensor_scalar_or(&e->model, l->ssm_beta_scale, 1.0f))) {
            fprintf(stderr, "p36: recurrent ssm_beta failed at layer=%u\n", il);
            return false;
        }
        if (!(p36_recur_q8_reuse(l->ssm_alpha, inp_q8_live) ?
                  p36_gpu_tensor_matmul_q8_or_float_scaled :
                  p36_gpu_tensor_matmul_dense_q8_scaled)(
                &e->model, l->ssm_alpha, inp, rt->inp_q8, rt->recur_alpha,
                P36_N_EMBD, P36_N_SSM_DT_RANK, n_tok,
                p36_tensor_scalar_or(&e->model, l->ssm_alpha_scale, 1.0f))) {
            fprintf(stderr, "p36: recurrent ssm_alpha failed at layer=%u\n", il);
            return false;
        }
    }
    {
        if (rt->clover_preview && l->ssm_conv1d_right) {
            if (!p36_gpu_clover_conv_silu_tensor(
                    cache->conv, rt->recur_qkv, rt->recur_conv,
                    e->model.map, e->model.size,
                    l->ssm_conv1d->abs_offset, l->ssm_conv1d_right->abs_offset,
                    P36_N_SSM_CONV_DIM, P36_N_SSM_CONV, n_tok)) {
                return false;
            }
        } else if (!rt->recur_conv_fused) {
            if (!p36_gpu_recurrent_conv_step_tensor(cache->conv, rt->recur_qkv,
                                                    rt->recur_window, n_tok)) return false;
            if (!p36_gpu_ssm_conv_silu_tensor(rt->recur_conv,
                                              rt->recur_window,
                                              e->model.map,
                                              e->model.size,
                                              l->ssm_conv1d->abs_offset,
                                              P36_N_SSM_CONV_DIM,
                                              P36_N_SSM_CONV,
                                              n_tok)) return false;
        } else if (!p36_gpu_recurrent_conv_silu_tensor(
                       cache->conv, rt->recur_qkv, rt->recur_conv,
                       e->model.map, e->model.size, l->ssm_conv1d->abs_offset,
                       P36_N_SSM_CONV_DIM, P36_N_SSM_CONV, n_tok)) {
            return false;
        }
    }
    /* The gates read only alpha/beta, already behind the conv barrier, so
     * they ride that epoch instead of draining again after qkv_l2. */
    if (!p36_gpu_delta_net_gates_tensor(
            rt->recur_gb, rt->recur_alpha, rt->recur_beta,
            e->model.map, e->model.size, l->ssm_dt->abs_offset,
            l->ssm_a->abs_offset, P36_N_SSM_DT_RANK, n_tok)) {
        return false;
    }
    if (!rt->clover_preview && n_tok > 1u && n_tok <= P36_MTP_MAX_DRAFT &&
        rt->spec_recur_qkv[il] && rt->spec_recur_gb[il]) {
        if (!p36_gpu_copy_f32_tensor(rt->spec_recur_qkv[il], rt->recur_qkv,
                                     n_tok * P36_N_SSM_CONV_DIM) ||
            !p36_gpu_copy_f32_tensor(rt->spec_recur_gb[il], rt->recur_gb,
                                     n_tok * P36_N_SSM_DT_RANK * 2u)) {
            return false;
        }
    }
    if (e->quality && !p36_gpu_tensor_all_finite(rt->recur_conv, n_tok * P36_N_SSM_CONV_DIM)) {
        fprintf(stderr, "p36: recurrent conv non-finite at layer=%u\n", il);
        return false;
    }
    {
        const char *env = getenv("P36_VK_DELTA_QKV");
        bool fused = !e->quality && !e->ssd_streaming &&
                     (!env || !env[0] || env[0] != '0') &&
                     p36_gpu_delta_qkv_l2_norm_tensor(
                         rt->recur_q, rt->recur_k, rt->recur_v,
                         rt->recur_conv, P36_N_SSM_DT_RANK,
                         P36_N_SSM_GROUP, P36_N_SSM_STATE,
                         P36_N_SSM_CONV_DIM, n_tok, P36_RMS_EPS);
        if (!fused) {
            if (!p36_gpu_delta_qk_l2_norm_tensor(rt->recur_q,
                                                 rt->recur_k,
                                                 rt->recur_conv,
                                                 P36_N_SSM_DT_RANK,
                                                 P36_N_SSM_GROUP,
                                                 P36_N_SSM_STATE,
                                                 P36_N_SSM_CONV_DIM,
                                                 n_tok,
                                                 P36_RMS_EPS)) {
                return false;
            }
            if (!p36_gpu_extract_recurrent_v_tensor(rt->recur_v, rt->recur_conv, n_tok)) return false;
        }
    }
recurrent_update:
    if (e->quality && !p36_gpu_tensor_all_finite(rt->recur_gb, n_tok * P36_N_SSM_DT_RANK * 2u)) {
        fprintf(stderr, "p36: recurrent gate non-finite at layer=%u\n", il);
        return false;
    }
    if (rt->clover_preview && l->ssm_bd_logit_scale &&
        l->ssm_bd_history_bias && l->ssm_bd_history_weight) {
        float log_ratio = logf((float)n_tok / (float)(rt->clover_block_size ? rt->clover_block_size : 32u));
        if (!p36_gpu_clover_bd_gdn_tensor(
                cache->state, rt->recur_q, rt->recur_k, rt->recur_v, rt->recur_gb,
                rt->recur_proj, e->model.map, e->model.size,
                l->ssm_bd_logit_scale->abs_offset,
                l->ssm_bd_history_bias->abs_offset,
                l->ssm_bd_history_weight->abs_offset,
                P36_N_SSM_DT_RANK, P36_N_SSM_STATE,
                n_tok, log_ratio)) {
            return false;
        }
    } else if (!p36_gpu_delta_net_decode_tensor(cache->state,
                                                rt->recur_q,
                                                rt->recur_k,
                                                rt->recur_v,
                                                rt->recur_gb,
                                                rt->recur_proj,
                                                P36_N_SSM_DT_RANK,
                                                P36_N_SSM_STATE,
                                                n_tok)) {
        return false;
    }
    if (e->quality && !p36_gpu_tensor_all_finite(rt->recur_proj, n_tok * P36_N_SSM_INNER)) {
        fprintf(stderr, "p36: recurrent delta decode non-finite at layer=%u\n", il);
        return false;
    }
    return p36_recurrent_tail_vulkan(e, rt, l, il, n_tok, out);
}

/* Forward n_tok prompt tokens at positions pos0..pos0+n_tok-1 through the
 * Vulkan runtime, optionally leaving the last token's logits in s->logits.
 * Each token runs the exact arithmetic of the single-token path; batching
 * only widens the matmul dispatches and lets the host parity ops process
 * the whole chunk per GPU round-trip, which is where prefill time went. */
/* ---- qwen4exp (Qwen4-35B-A3B) -------------------------------------------
 * The residual is 4 streams (rt->q4_x).  Each block reads a gated mean of the
 * normalised streams (the "mix", which replaces attn_norm/post_attention_norm)
 * and its output is added back to every stream with a learned per-stream
 * weight (the "combine").  The GDN, attention and MoE blocks are the qwen35moe
 * ones, reading rt->norm and writing a pure block output.  Math reference:
 * llama-inkling2 src/models/qwen4exp.cpp (build_hc_mix / build_hc_combine /
 * build_ple); kernels in src/vulkan/vk_15_qwen4.inc. */

/* mix: out_dst = block input; rt->q4_inj = per-stream combine weights
 * (down_inject's last 4 rows), absent for the output head mixer. */
static bool p36_qwen4_mix_vulkan_cbn(p36_engine *e, p36_vulkan_runtime *rt,
                                     p36_gpu_tensor *x_in, const p36_gpu_tensor *combine_b,
                                     p36_gpu_tensor *out_dst,
                                     const p36_tensor *norm_w, const p36_tensor *down,
                                     const p36_tensor *up, uint32_t n_tok) {
    static int cbn_on = -1;
    if (cbn_on < 0) {
        const char *v = getenv("P36_HC_COMBINE_NORM");
        cbn_on = !(v && v[0] == '0' && v[1] == '\0');
    }
    const uint32_t hc_dim = P36_Q4_HC * P36_N_EMBD;
    const uint32_t ld = (uint32_t)down->dim[1];   /* 260 with inject, 256 head */
    rt->inp_q8_valid = false;
    bool norm_ok;
    if (combine_b && cbn_on) {
        norm_ok = p36_gpu_qwen4_hc_combine_norm_tensor(rt->q4_xn, x_in, combine_b, rt->q4_inj,
                                                       e->model.map, e->model.size,
                                                       norm_w->abs_offset, n_tok, P36_RMS_EPS) != 0;
    } else {
        norm_ok = (!combine_b || p36_gpu_qwen4_hc_combine_tensor(x_in, combine_b, rt->q4_inj, n_tok) != 0) &&
                  p36_gpu_qwen4_hc_norm_tensor(rt->q4_xn, x_in, e->model.map, e->model.size,
                                               norm_w->abs_offset, n_tok, P36_RMS_EPS) != 0;
    }
    if (!norm_ok) return false;
    if (e->model.is_bcq && n_tok <= 4u && ld == 260u &&
        down->type == P36_TENSOR_BCQ_Q8R && up->type == P36_TENSOR_BCQ_Q8R) {
        return p36_gpu_bcq_hc_down_lo_tensor(rt->q4_lo, rt->q4_inj, rt->q4_xn, down->bcq_id, n_tok) != 0 &&
               p36_gpu_bcq_hc_up_mean_tensor(out_dst, rt->q4_lo, rt->q4_xn, up->bcq_id, n_tok) != 0;
    }
    return p36_gpu_tensor_matmul_scaled(&e->model, down, rt->q4_xn, rt->q4_li,
                                        hc_dim, ld, n_tok, 1.0f) &&
           p36_gpu_qwen4_hc_lo_tensor(rt->q4_lo, ld > P36_Q4_HC_LOW_RANK ? rt->q4_inj : NULL,
                                      rt->q4_li, ld, n_tok) &&
           p36_gpu_tensor_matmul_scaled(&e->model, up, rt->q4_lo, rt->q4_gate,
                                        P36_Q4_HC_LOW_RANK, hc_dim, n_tok, 1.0f) &&
           p36_gpu_qwen4_hc_mean_tensor(out_dst, rt->q4_xn, rt->q4_gate, n_tok);
}

static bool p36_qwen4_mix_vulkan_into(p36_engine *e, p36_vulkan_runtime *rt,
                                      p36_gpu_tensor *x_in, p36_gpu_tensor *out_dst,
                                      const p36_tensor *norm_w, const p36_tensor *down,
                                      const p36_tensor *up, uint32_t n_tok) {
    return p36_qwen4_mix_vulkan_cbn(e, rt, x_in, NULL, out_dst, norm_w, down, up, n_tok);
}

/* PLE n-gram rows for token t (0..n_tok-1 of this chunk at pos0): the
 * 2- and 3-gram ending at t, hashed into 8 heads each.  A predecessor that
 * is missing or EOS, and everything older, reads as EOS; t's own EOS does
 * not cut its context (llm_graph_input_qwen4exp_ple::set_input).
 * Image rows hash their image_pad prompt id like any text token: there is no image branch,
 * so q->ple_image_id (qwen4exp.ple.image_token_id) is loaded but deliberately never read. */
static void p36_qwen4_ple_rows(const p36_session *s, const int *tokens, uint32_t t,
                               uint32_t pos0, uint64_t rows[P36_Q4_PLE_HEADS]) {
    const p36_qwen4_weights *q = &g_p36_qwen4;
    uint64_t ctx[P36_Q4_PLE_NGRAM];
    bool cut = false;
    ctx[0] = (uint64_t)(uint32_t)tokens[t];
    for (uint32_t k = 1; k < P36_Q4_PLE_NGRAM; k++) {
        int64_t tok = -1;
        if (k <= t) tok = tokens[t - k];
        else if (pos0 + t >= k && pos0 + t - k < (uint32_t)s->checkpoint.len)
            tok = s->checkpoint.v[pos0 + t - k];
        cut = cut || tok < 0 || tok == (int64_t)q->ple_eos_id;
        ctx[k] = cut ? q->ple_eos_id : (uint64_t)tok;
    }
    const uint32_t per_gram = P36_Q4_PLE_HEADS / (P36_Q4_PLE_NGRAM - 1u);
    for (uint32_t n = 2; n <= P36_Q4_PLE_NGRAM; n++) {
        uint64_t mixed = ctx[0] * q->ple_mult[0];          /* u64 wraparound, as the reference */
        for (uint32_t j = 1; j < n; j++) mixed ^= ctx[j] * q->ple_mult[j];
        for (uint32_t g = 0; g < per_gram; g++) {
            uint32_t h = (n - 2u) * per_gram + g;
            rows[h] = mixed % q->ple_vocab[h] + q->ple_offset[h];
        }
    }
}

/* PS-17, P36_PLE_PREFETCH_MTP=1 (default off): page-cache hints for the PLE rows of the MTP draft
 * and verify tokens, issued before the gather that reads them.  The hinted rows are the rows
 * p36_qwen4_ple_vulkan gathers for the same tokens, so only the timing of the NVMe read moves.
 * Hints go out per draft token as the host learns it (the next MTP eval overlaps the read) and for
 * the rest of the verify batch before the verify forward.  One stderr line at exit with the counts. */
#include "p36_ple_hint.h"
static uint64_t g_p36_ple_hint_calls, g_p36_ple_hint_bytes;

static void p36_ple_hint_report(void) {
    fprintf(stderr, "p36: P36_PLE_PREFETCH_MTP hints: %llu madvise calls, %llu bytes (%.1f MiB)\n",
            (unsigned long long)__atomic_load_n(&g_p36_ple_hint_calls, __ATOMIC_RELAXED),
            (unsigned long long)__atomic_load_n(&g_p36_ple_hint_bytes, __ATOMIC_RELAXED),
            (double)__atomic_load_n(&g_p36_ple_hint_bytes, __ATOMIC_RELAXED) / 1048576.0);
}

static bool p36_ple_prefetch_mtp_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("P36_PLE_PREFETCH_MTP");
        on = v && !strcmp(v, "1");
        if (on) atexit(p36_ple_hint_report);
    }
    return on;
}

/* Hint the PLE rows of verify tokens [t0, t1) at pos0.  Rows of all the tokens go out as merged
 * page runs, one madvise per run.  Errors are ignored: a missed hint only costs the old latency. */
static void p36_qwen4_ple_hint_rows(const p36_session *s, const int *tokens,
                                    uint32_t t0, uint32_t t1, uint32_t pos0) {
    enum { P36_PLE_HINT_CAP = P36_MTP_MAX_DRAFT * P36_Q4_PLE_HEADS };
    if (t1 <= t0 || t1 > P36_MTP_MAX_DRAFT) return;
    const p36_qwen4_weights *q = &g_p36_qwen4;
    const p36_tensor *tab = q->ple_table;
    const uint64_t row_bytes = tab->bytes / tab->dim[1];
    uintptr_t addr[P36_PLE_HINT_CAP], lo[P36_PLE_HINT_CAP], hi[P36_PLE_HINT_CAP];
    uint64_t len[P36_PLE_HINT_CAP];
    uint64_t rows[P36_Q4_PLE_HEADS];
    size_t n = 0;
    for (uint32_t t = t0; t < t1; t++) {
        p36_qwen4_ple_rows(s, tokens, t, pos0, rows);
        for (uint32_t h = 0; h < P36_Q4_PLE_HEADS; h++, n++) {
            addr[n] = (uintptr_t)(q->ple_model.map + tab->abs_offset + rows[h] * row_bytes);
            len[n] = row_bytes;
        }
    }
    const size_t m = p36_ple_hint_merge(addr, len, n, (uintptr_t)sysconf(_SC_PAGESIZE), lo, hi);
    for (size_t i = 0; i < m; i++) {
        (void)madvise((void *)lo[i], (size_t)(hi[i] - lo[i]), MADV_WILLNEED);
        __atomic_fetch_add(&g_p36_ple_hint_calls, 1, __ATOMIC_RELAXED);
        __atomic_fetch_add(&g_p36_ple_hint_bytes, (uint64_t)(hi[i] - lo[i]), __ATOMIC_RELAXED);
    }
}

/* MTP draft hook: hint verify tokens [*hinted, n) once and advance *hinted.  Does nothing unless
 * P36_PLE_PREFETCH_MTP=1 and the Qwen4 PLE table is loaded, so other models never reach it. */
static void p36_qwen4_ple_hint_tail(const p36_session *s, const int *tokens, int *hinted,
                                    int n, uint32_t pos0) {
    if (*hinted >= n || !s->engine || s->engine->variant != P36_VARIANT_QWEN4EXP ||
        !g_p36_qwen4.ple_table || !p36_ple_prefetch_mtp_on()) return;
    p36_qwen4_ple_hint_rows(s, tokens, (uint32_t)*hinted, (uint32_t)n, pos0);
    *hinted = n;
}

/* Layer-1 PLE: gather 16 table rows per token on the CPU (the 10.7 GiB table
 * never leaves the page cache), project to key/value on the GPU, then the
 * gate + dilated conv kernel adds into every residual stream. */
typedef struct {
    const uint64_t *rows;
    float *emb;
} p36_qwen4_ple_fetch_ctx;
#endif
