/* Qwen4 PLE fetch, MTP slice, stage rows, layer loop, forward_tokens_into*, per-session attention.
 * Split out of core_15_forward_tokens_cpu.inc (textual include, order matters: see MAP.md). */
#ifndef P36_NO_GPU
/* IQ4_NL / Q5_1 dequant of the hashed n-gram rows for tokens [t0, t1). */
static void p36_qwen4_ple_fetch_worker(void *vctx, uint64_t t0, uint64_t t1) {
    const p36_qwen4_ple_fetch_ctx *c = vctx;
    const p36_qwen4_weights *q = &g_p36_qwen4;
    const p36_tensor *tab = q->ple_table;
    const uint64_t row_bytes = tab->bytes / tab->dim[1];
    const uint32_t e_dim = P36_Q4_PLE_HEADS * P36_Q4_PLE_DIM;
    for (uint64_t t = t0; t < t1; t++) {
        const uint64_t *rows = c->rows + t * P36_Q4_PLE_HEADS;
        for (uint32_t h = 0; h < P36_Q4_PLE_HEADS; h++) {
            const uint8_t *raw = q->ple_model.map + tab->abs_offset + rows[h] * row_bytes;
            float *dst = c->emb + t * e_dim + h * P36_Q4_PLE_DIM;
            if (tab->type == P36_TENSOR_BCQ_PLE_Q4) {
                uint16_t s16;
                memcpy(&s16, raw, 2);
                const float sc = p36_f16_to_f32(s16);
                const uint8_t *nb = raw + 4;
                for (uint32_t j = 0; j < P36_Q4_PLE_DIM / 2u; j++) {
                    uint8_t b = nb[j];
                    dst[2u * j]      = ((float)(int)(b & 0x0Fu) - 8.0f) * sc;
                    dst[2u * j + 1u] = ((float)(int)(b >> 4u)   - 8.0f) * sc;
                }
            } else if (tab->type == P36_TENSOR_BCQ_PLE_Q8) {
                uint16_t s16;
                memcpy(&s16, raw, 2);
                const float sc = p36_f16_to_f32(s16);
                const int8_t *qb = (const int8_t *)(raw + 4);
                for (uint32_t j = 0; j < P36_Q4_PLE_DIM; j++) dst[j] = (float)qb[j] * sc;
            } else if (tab->type == P36_TENSOR_BCQ_PLE_BF16) {
                for (uint32_t j = 0; j < P36_Q4_PLE_DIM; j++) {
                    uint16_t b16;
                    memcpy(&b16, raw + 2u * j, 2);
                    const uint32_t u = (uint32_t)b16 << 16;
                    memcpy(&dst[j], &u, 4);
                }
            } else if (tab->type == P36_TENSOR_Q8_0) {
                p36_dequantize_row_q8_0((const p36_block_q8_0 *)raw, dst, P36_Q4_PLE_DIM);
            } else if (tab->type == P36_TENSOR_Q5_1) {
                p36_dequantize_row_q5_1((const p36_block_q5_1 *)raw, dst, P36_Q4_PLE_DIM);
            } else {
                p36_dequantize_row_iq4_nl((const p36_block_iq4_nl *)raw, dst, P36_Q4_PLE_DIM);
            }
        }
    }
}

static bool p36_qwen4_ple_upload_cpu(p36_session *s, p36_vulkan_runtime *rt,
                                     const int *tokens, uint32_t n_tok, uint32_t pos0,
                                     p36_gpu_tensor *stage) {
    p36_engine *e = s->engine;
    const p36_qwen4_weights *q = &g_p36_qwen4;
    (void)rt;
    if (!q->ple_table) return true;
    const uint32_t e_dim = P36_Q4_PLE_HEADS * P36_Q4_PLE_DIM;
    float *emb = xmalloc((size_t)n_tok * e_dim * sizeof(float));
    uint64_t *rows = xmalloc((size_t)n_tok * P36_Q4_PLE_HEADS * sizeof(uint64_t));
    /* Each row is a random page of the 10.7 GiB mmap that memory pressure
     * keeps evicting, so the fetch is disk-latency bound.  Hash every row
     * first and ask for all the pages at once (async readahead, deep queue)
     * instead of faulting them in one by one: decode 2.5 -> ~0.3 ms/token. */
    const p36_tensor *tab = q->ple_table;
    const uint64_t row_bytes = tab->bytes / tab->dim[1];
    const uintptr_t page = (uintptr_t)sysconf(_SC_PAGESIZE);
    for (uint32_t t = 0; t < n_tok; t++) {
        p36_qwen4_ple_rows(s, tokens, t, pos0, rows + (uint64_t)t * P36_Q4_PLE_HEADS);
        for (uint32_t h = 0; h < P36_Q4_PLE_HEADS; h++) {
            uintptr_t a = (uintptr_t)(q->ple_model.map + tab->abs_offset +
                                      rows[(uint64_t)t * P36_Q4_PLE_HEADS + h] * row_bytes);
            uintptr_t a0 = a & ~(page - 1u);
            madvise((void *)a0, (a + row_bytes) - a0, MADV_WILLNEED);
        }
    }
    p36_qwen4_ple_fetch_ctx fctx = { rows, emb };
    p36_parallel_for_rows(n_tok, 8, e->n_threads, p36_qwen4_ple_fetch_worker, &fctx);
    free(rows);
    bool ok = p36_gpu_tensor_write(stage, 0, emb, (uint64_t)n_tok * e_dim * sizeof(float));
    free(emb);
    return ok;
}

static bool p36_qwen4_ple_gpu(p36_session *s, p36_vulkan_runtime *rt,
                              const p36_gpu_tensor *stage, uint32_t n_tok) {
    p36_engine *e = s->engine;
    const p36_qwen4_weights *q = &g_p36_qwen4;
    if (!q->ple_table) return true;
    const uint32_t e_dim = P36_Q4_PLE_HEADS * P36_Q4_PLE_DIM;
    /* key -> q4_gate and gated -> q4_xn: both are free until the next mix. */
    bool ok = p36_gpu_tensor_matmul_scaled(&e->model, q->ple_key, stage, rt->q4_gate,
                                           e_dim, P36_Q4_HC * P36_N_EMBD, n_tok, 1.0f) &&
              p36_gpu_tensor_matmul_scaled(&e->model, q->ple_value, stage, rt->q4_v,
                                           e_dim, P36_N_EMBD, n_tok, 1.0f) &&
              p36_gpu_qwen4_ple_tensor(rt->q4_x, rt->q4_gate, rt->q4_v, rt->q4_xn, rt->q4_seq,
                                       rt->q4_ple_state, e->model.map, e->model.size,
                                       q->ple_norm_key->abs_offset, q->ple_norm_query->abs_offset,
                                       q->ple_norm_conv->abs_offset, q->ple_conv1d->abs_offset,
                                       n_tok, P36_RMS_EPS);
    if (ok && n_tok > 1u && n_tok <= P36_MTP_MAX_DRAFT && rt->q4_ple_spec_seq) {
        ok = p36_gpu_copy_f32_tensor(rt->q4_ple_spec_seq, rt->q4_seq,
                                     (9u + n_tok) * P36_Q4_HC * P36_N_EMBD) != 0;
    }
    return ok;
}

static bool p36_qwen4_ple_vulkan(p36_session *s, p36_vulkan_runtime *rt,
                                 const int *tokens, uint32_t n_tok, uint32_t pos0) {
    const p36_qwen4_weights *q = &g_p36_qwen4;
    if (!q->ple_table) return true;
    p36_gpu_tensor *stage = rt->q4_e_stage[rt->q4_e_flip & 1u];
    rt->q4_e_flip ^= 1u;
    return p36_qwen4_ple_upload_cpu(s, rt, tokens, n_tok, pos0, stage) &&
           p36_qwen4_ple_gpu(s, rt, stage, n_tok);
}

static void p36_qwen4_note_draft_tokens(p36_engine *e, p36_vulkan_runtime *rt,
                                        const int *tokens, uint32_t n_tok);

static bool p36_qwen4_mtp_forward_slice(p36_session *s, const int *tokens,
                                        const p36_gpu_tensor *h_in, uint32_t pos0,
                                        uint32_t n_tok, bool need_logits, bool kv_only,
                                        const p36_gpu_tensor *emb_rows, uint32_t emb_row0,
                                        const uint32_t *positions) {
    p36_engine *e = s->engine;
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    const p36_qwen4_weights *q = &g_p36_qwen4;
    const p36_layer_weights *ml = &q->mtp_layer;
    const p36_qwen4_layer *mql = &q->layer[P36_N_LAYER];
    const uint32_t hc_dim = P36_Q4_HC * P36_N_EMBD;
    if (!q->mtp_bcq_ready || !rt->mtp_enabled || !n_tok) return false;
    rt->q4_mtp_fh_valid = false;
    rt->q4_mtp_fh_topk_valid = false;

    /* A prompt-fill slice copies its embedding rows from the main pass's staging buffer
     * (emb_rows: same values, no host write).  The host path below maps a staging buffer and
     * waits for the whole queue: once per 64-row slice, 31 drains per 4K prompt.  Short slices
     * (decode refresh) keep the staged host path: the BF16 BCQ table has no device row fetch,
     * and host-writing rows straight into views of q4_mtp_tok_embd changed MTP greedy output
     * (bisected 2026-12-07; likely a missed wait on the view). */
    const uint64_t erow_b = (uint64_t)P36_N_EMBD * sizeof(float);
    bool emb_ok;
    if (emb_rows) {
        emb_ok = p36_gpu_tensor_copy(rt->q4_mtp_tok_embd, 0, emb_rows,
                                     (uint64_t)emb_row0 * erow_b, (uint64_t)n_tok * erow_b) != 0;
    } else {
        p36_gpu_tensor *stage = rt->embed_stage[rt->embed_flip & 1u];
        rt->embed_flip ^= 1u;
        emb_ok = p36_gpu_embed_tokens(&e->model, e->weights.token_embd, tokens, n_tok, stage) &&
                 p36_gpu_copy_f32_tensor(rt->q4_mtp_tok_embd, stage, n_tok * P36_N_EMBD);
    }
    if (!emb_ok ||
        !p36_gpu_rms_norm_weight_rows_tensor(rt->q4_mtp_e_norm, rt->q4_mtp_tok_embd,
                                             e->model.map, e->model.size,
                                             q->mtp_pre_fc_norm_emb->abs_offset,
                                             P36_N_EMBD, n_tok, P36_RMS_EPS) ||
        !p36_gpu_tensor_matmul_scaled(&e->model, q->mtp_fc_emb, rt->q4_mtp_e_norm,
                                      rt->q4_mtp_e_proj, P36_N_EMBD, P36_N_EMBD, n_tok, 1.0f) ||
        !p36_gpu_qwen4_hc_norm_tensor(rt->q4_mtp_h_norm, h_in, e->model.map, e->model.size,
                                      q->mtp_pre_fc_norm_h->abs_offset, n_tok, P36_RMS_EPS) ||
        !p36_gpu_tensor_matmul_scaled(&e->model, q->mtp_fc_h, rt->q4_mtp_h_norm,
                                      rt->q4_mtp_x, P36_N_EMBD, P36_N_EMBD,
                                      n_tok * P36_Q4_HC, 1.0f) ||
        !p36_gpu_qwen4_mtp_add_tensor(rt->q4_mtp_x, rt->q4_mtp_e_proj, n_tok)) {
        return false;
    }

    if (!p36_qwen4_mix_vulkan_into(e, rt, rt->q4_mtp_x, rt->norm,
                                   mql->hc_attn_norm, mql->hc_attn_down_inject,
                                   mql->hc_attn_up, n_tok)) {
        return false;
    }
    /* kv_only (prompt KV fill, post-commit refresh): the MTP layer's K/V and QSA keys are all
     * these rows leave behind; the next draft starts from q4_last_h, not q4_mtp_cur. */
    rt->attn_kv_only = kv_only;
    const bool attn_ok = p36_forward_full_attn_vulkan_model(rt, s, &e->model, ml, &rt->mtp_full,
                                            e->quality, P36_N_LAYER, pos0,
                                            (uint32_t)((int32_t)pos0 + s->rope_delta),
                                            positions, n_tok, rt->norm, rt->next_hidden);
    rt->attn_kv_only = false;
    if (!attn_ok) return false;
    if (kv_only) return true;
    if (!p36_qwen4_mix_vulkan_cbn(e, rt, rt->q4_mtp_x, rt->next_hidden, rt->norm,
                                  mql->hc_ffn_norm, mql->hc_ffn_down_inject,
                                  mql->hc_ffn_up, n_tok) ||
        !p36_forward_ffn_vulkan_model(rt, &e->model, ml, e->mtp_expert_weights_scale,
                                      P36_N_LAYER, n_tok, rt->norm, rt->hidden, NULL, false) ||
        !p36_gpu_qwen4_hc_combine_tensor(rt->q4_mtp_x, rt->hidden, rt->q4_inj, n_tok)) {
        return false;
    }

    /* Save last row's 4-stream HC residual for recursive MTP drafting */
    if (!p36_gpu_tensor_copy(rt->q4_mtp_cur, 0, rt->q4_mtp_x,
                             (uint64_t)(n_tok - 1u) * hc_dim * sizeof(float),
                             (uint64_t)hc_dim * sizeof(float))) {
        return false;
    }
    if (!need_logits) return true;

    /* Final MTP head HC mixer -> rt->mtp_head [2048] */
    if (!p36_qwen4_mix_vulkan_into(e, rt, rt->q4_mtp_x, rt->mtp_head,
                                   q->mtp_head_hc_norm, q->mtp_head_hc_down,
                                   q->mtp_head_hc_up, 1u)) {
        return false;
    }

    /* BCQ-native FlashHead fast path (~0.12 ms vs ~1.6 ms full lm_head, 0 quality loss) */
    const char *fh_dis = getenv("P36_FH_DISABLE");
    if (p36_gpu_bcq_has_flashhead() && (!fh_dis || fh_dis[0] != '1')) {
        uint32_t top_p = 32u;
        const char *tp = getenv("P36_FH_TOPP");
        if (tp && tp[0]) {
            long v = strtol(tp, NULL, 10);
            if (v >= 1 && v <= 64) top_p = (uint32_t)v;
        }
        if (rt->q4_mtp_fh_want_topk) {
            int n = p36_gpu_bcq_flashhead_topk(rt->mtp_head, top_p,
                                               rt->q4_mtp_fh_topk_ids,
                                               rt->q4_mtp_fh_topk_vals,
                                               P36_GPU_FH_TOPK);
            if (n <= 0) return false;
            rt->q4_mtp_fh_topk_n = n;
            rt->q4_mtp_fh_topk_valid = true;
            return true;
        }
        int32_t t1 = -1, t2 = -1;
        float margin = 0.0f;
        if (!p36_gpu_bcq_flashhead_top2(rt->mtp_head, top_p, &t1, &t2, &margin)) return false;
        rt->q4_mtp_fh_top1 = t1;
        rt->q4_mtp_fh_margin = margin;
        rt->q4_mtp_fh_valid = (t1 >= 0);
        return true;
    }

    /* Bucketed lm_head: draft from the hot rows matching scripts active in this session
     * (en_ascii + special always on; latin_ext/cjk/cyrillic/arabic/other auto-enabled from
     * prompt and emitted tokens).  Cold and inactive rows stay -inf in mtp_logits; verify
     * still runs the full head, so output stays lossless in law.
     * P36_MTP_HOT_HEAD=0 disables hot-only; P36_MTP_SCRIPT_HEAD=0 keeps all hot rows active. */
    {
        const char *hh = getenv("P36_MTP_HOT_HEAD");
        if (!(hh && !strcmp(hh, "0")) && p36_tensor_is_bcq(e->weights.output)) {
            p36_qwen4_note_draft_tokens(e, rt, tokens, n_tok);
            if (rt->q4_mtp_vocab_cats) {
                if (p36_gpu_bcq_dense_hot_masked_tensor(rt->mtp_logits, rt->mtp_head,
                                                        e->weights.output->bcq_id, 1u,
                                                        rt->q4_mtp_hot_script_mask,
                                                        &rt->q4_mtp_hot_gpu_mask)) {
                    rt->q4_mtp_hot_head_init = true;
                    return true;
                }
            }
            if (!rt->q4_mtp_hot_head_init) {
                if (!p36_gpu_tensor_fill_u32(rt->mtp_logits, 0,
                                             (uint64_t)P36_N_VOCAB * sizeof(float), 0xff800000u)) {
                    return false;
                }
                rt->q4_mtp_hot_head_init = true;
            }
            if (p36_gpu_bcq_dense_hot_tensor(rt->mtp_logits, rt->mtp_head, e->weights.output->bcq_id, 1u)) return true;
        }
    }

    /* Fallback: full exact lm_head */
    if (!p36_gpu_tensor_matmul_scaled(&e->model, e->weights.output, rt->mtp_head,
                                      rt->mtp_logits, P36_N_EMBD, P36_N_VOCAB, 1u, 1.0f)) {
        return false;
    }
    return true;
}

/* Script bitmask for dynamic multilingual MTP draft head on bucketed lm_head:
 *   0x01 en_ascii (ASCII id < 151936 + common punctuation/math U+00A0..BF, U+2000..27FF)
 *   0x02 special (<|...|>, <think>, </think>) -- always on
 *   0x04 latin_hi_ascii (ASCII id >= 151936: unaccented PT/ES/FR/DE/IT/ID words)
 *   0x08 latin_acc (U+00C0..U+024F)
 *   0x10 cjk (CJK unified, kana, hangul, fullwidth)
 *   0x20 cyrillic (U+0400..U+04FF)
 *   0x40 arabic (U+0600..U+06FF)
 *   0x80 other_script (Thai, Devanagari, Hebrew, Greek, etc.) */
#define P36_Q4_SCRIPT_BASE 0x03u

static uint8_t p36_qwen4_classify_token(p36_engine *e, int tid) {
    size_t len = 0;
    char *txt = p36_token_text(e, tid, &len);
    uint8_t cat = 0;
    if (txt && len >= 2 && ((txt[0] == '<' && txt[1] == '|') ||
        !strcmp(txt, "<think>") || !strcmp(txt, "</think>"))) {
        free(txt);
        return 0x02u;
    }
    uint64_t pos = 0;
    while (txt && pos < len) {
        const unsigned char c0 = (unsigned char)txt[pos++];
        uint32_t cp = c0;
        if (c0 >= 0xf0u && pos + 2 < len) {
            cp = ((uint32_t)(c0 & 0x07u) << 18) | (((uint32_t)txt[pos] & 0x3fu) << 12) |
                 (((uint32_t)txt[pos + 1] & 0x3fu) << 6) | ((uint32_t)txt[pos + 2] & 0x3fu);
            pos += 3;
        } else if (c0 >= 0xe0u && pos + 1 < len) {
            cp = ((uint32_t)(c0 & 0x0fu) << 12) | (((uint32_t)txt[pos] & 0x3fu) << 6) |
                 ((uint32_t)txt[pos + 1] & 0x3fu);
            pos += 2;
        } else if (c0 >= 0xc0u && pos < len) {
            cp = ((uint32_t)(c0 & 0x1fu) << 6) | ((uint32_t)txt[pos] & 0x3fu);
            pos += 1;
        }
        if (cp <= 0x7fu || (cp >= 0x00a0u && cp <= 0x00bfu) ||
            (cp >= 0x2000u && cp <= 0x27ffu)) {
            continue;
        }
        if ((cp >= 0x3000u && cp <= 0x30ffu) || (cp >= 0x3400u && cp <= 0x4dbfu) ||
            (cp >= 0x4e00u && cp <= 0x9fffu) || (cp >= 0xac00u && cp <= 0xd7afu) ||
            (cp >= 0xff00u && cp <= 0xffefu)) {
            cat |= 0x10u;
        } else if (cp >= 0x0400u && cp <= 0x04ffu) {
            cat |= 0x20u;
        } else if (cp >= 0x0600u && cp <= 0x06ffu) {
            cat |= 0x40u;
        } else if (cp >= 0x00c0u && cp <= 0x024fu) {
            cat |= 0x08u;
        } else if (cp > 0x024fu) {
            cat |= 0x80u;
        }
    }
    free(txt);
    if (cat != 0u) return cat;
    return (tid >= 151936) ? 0x04u : 0x01u;
}

static bool p36_qwen4_init_draft_scripts(p36_engine *e, p36_vulkan_runtime *rt) {
    if (rt->q4_mtp_hot_script_init) return (rt->q4_mtp_vocab_cats != NULL);
    rt->q4_mtp_hot_script_init = true;
    rt->q4_mtp_hot_script_mask = P36_Q4_SCRIPT_BASE;
    rt->q4_mtp_hot_gpu_mask = 0u;
    const char *env = getenv("P36_MTP_SCRIPT_HEAD");
    if (env && !strcmp(env, "0")) return false;
    if (!e || !p36_tensor_is_bcq(e->weights.output)) return false;
    uint8_t *cats = xmalloc((size_t)P36_N_VOCAB);
    const int n_voc = (e->vocab.n_vocab < (int)P36_N_VOCAB) ? e->vocab.n_vocab : (int)P36_N_VOCAB;
    for (int i = 0; i < n_voc; i++) cats[i] = p36_qwen4_classify_token(e, i);
    for (uint32_t i = (uint32_t)n_voc; i < P36_N_VOCAB; i++) cats[i] = 0x01u;
    if (!p36_gpu_bcq_register_draft_scripts(e->weights.output->bcq_id, cats, P36_N_VOCAB)) {
        free(cats);
        return false;
    }
    rt->q4_mtp_vocab_cats = cats;
    rt->q4_mtp_vocab_cats_n = P36_N_VOCAB;
    return true;
}

static void p36_qwen4_note_draft_tokens(p36_engine *e, p36_vulkan_runtime *rt,
                                        const int *tokens, uint32_t n_tok) {
    if (!tokens || !n_tok || !p36_qwen4_init_draft_scripts(e, rt)) return;
    uint8_t m = rt->q4_mtp_hot_script_mask;
    for (uint32_t i = 0; i < n_tok; i++) {
        int t = tokens[i];
        if (t < 0 || (uint32_t)t >= rt->q4_mtp_vocab_cats_n) continue;
        uint8_t c = rt->q4_mtp_vocab_cats[t];
        if (c == 0x02u) continue;
        m |= c;
        if (c & 0x0cu) m |= 0x0cu; /* keep accented + unaccented Latin-ext together */
    }
    rt->q4_mtp_hot_script_mask = m;
}

/* Prefill / catch-up MTP KV cache for tokens[0..n_tok-1] at pos0..pos0+n_tok-1.
 * h_rows[0..n_tok-1] holds h[pos0..pos0+n_tok-1] (target 4-stream HC residual);
 * MTP pairs token[t] with h_prev = (t==0 ? h_before : h_rows[t-1]). */
static bool p36_qwen4_mtp_prefill_kv(p36_session *s, const int *tokens,
                                     const p36_gpu_tensor *h_before,
                                     const p36_gpu_tensor *h_rows,
                                     const p36_gpu_tensor *emb_rows,
                                     const uint32_t *positions,
                                     uint32_t pos0, uint32_t n_tok) {
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    if (pos0 == 0u && rt->q4_mtp_hot_script_init) {
        rt->q4_mtp_hot_script_mask = P36_Q4_SCRIPT_BASE;
    }
    p36_qwen4_note_draft_tokens(s->engine, rt, tokens, n_tok);
    const uint32_t hc_dim = P36_Q4_HC * P36_N_EMBD;
    const uint64_t row_b = (uint64_t)hc_dim * sizeof(float);
    const uint32_t mcap = rt->prefill_cap < 64u ? rt->prefill_cap : 64u;
    /* image session: the first slice ends on a QSA block, so no later slice needs positions of rows below it */
    const uint32_t cut = s->vision_state && mcap > 3u ? pos0 & 3u : 0u;
    for (uint32_t off = 0, sn = 0; off < n_tok; off += sn) {
        sn = n_tok - off;
        if (sn > mcap - (off ? 0u : cut)) sn = mcap - (off ? 0u : cut);
        /* Row 0 gets h[pos0 + off - 1] */
        if (off == 0u) {
            if (pos0 == 0u || !h_before) {
                if (!p36_gpu_tensor_fill_zero(rt->q4_mtp_h_in, 0, row_b)) return false;
            } else {
                if (!p36_gpu_tensor_copy(rt->q4_mtp_h_in, 0, h_before, 0, row_b)) return false;
            }
        } else {
            if (!p36_gpu_tensor_copy(rt->q4_mtp_h_in, 0, h_rows, (uint64_t)(off - 1u) * row_b, row_b))
                return false;
        }
        /* Rows 1..sn-1 get h_rows[off .. off + sn - 2] */
        if (sn > 1u) {
            if (!p36_gpu_tensor_copy(rt->q4_mtp_h_in, row_b, h_rows,
                                     (uint64_t)off * row_b, (uint64_t)(sn - 1u) * row_b))
                return false;
        }
        if (!p36_qwen4_mtp_forward_slice(s, tokens + off, rt->q4_mtp_h_in, pos0 + off, sn, false, true,
                                         emb_rows, off, positions ? positions + 3u * off : NULL))
            return false;
    }
    return true;
}

/* Is the QSA block of pos0 free of image rows? A CUDA graph derives the position of the block from rope_pos0. */
static bool p36_qwen4_block_is_text(const p36_session *s, uint32_t pos0) {
    if (!s->vision_state || !(pos0 & 3u)) return true;
    uint32_t pre[9];
    p36_session_qsa_pre(s, pos0, pre);
    const uint32_t rp = (uint32_t)((int32_t)(pos0 & ~3u) + s->rope_delta);
    return pre[0] == rp && pre[1] == rp && pre[2] == rp;
}

/* Layers [lo, hi) of the Qwen4 forward.  lo == 0 embeds the tokens (or takes the
 * vision rows); lo > 0 expects the 4-stream residual rt->q4_x of layer lo already
 * in place (the pipeline-stage boundary, [n_tok][4][2048] f32).  hi == P36_N_LAYER
 * runs the MTP KV fill and the output head mixer, leaving the final hidden rows in
 * rt->norm for the shared logits projection; hi < P36_N_LAYER stops after layer
 * hi - 1 and leaves the boundary in rt->q4_x.  [0, P36_N_LAYER) is the full forward. */
static bool p36_qwen4_stage_rows(p36_session *s, const int *tokens,
                                 const float *embeddings,
                                 const uint32_t *positions, uint32_t n_tok, uint32_t pos0,
                                 bool is_spec_verify, uint32_t lo, uint32_t hi) {
    p36_engine *e = s->engine;
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    const p36_qwen4_weights *q = &g_p36_qwen4;
    if (lo >= hi || hi > P36_N_LAYER || lo < rt->layer_lo || hi > rt->layer_hi) {
        fprintf(stderr, "p36: qwen4 layers [%u,%u) are outside this runtime [%u,%u)\n",
                lo, hi, rt->layer_lo, rt->layer_hi);
        return false;
    }
    /* CUDA Graph fast path for standalone --cuda decode (n_tok==1) and MTP verify (n_tok==2..15):
     * hoists CPU token embedding + PLE gather into fixed mapped stage[0] buffers before launch,
     * then replays all ~350-700 layer kernels via a single cudaGraphLaunch with dynamic d_step. */
    const bool cu_graph_ok = p36_gpu_cuda_graphs_active() &&
                             n_tok >= 1u && n_tok <= 15u &&
                             !embeddings && !positions && p36_qwen4_block_is_text(s, pos0) &&
                             !e->quality && !rt->clover_preview && !rt->attn_kv_only &&
                             !rt->mflashkv && !p36_kv_is_sealkv(e->cache_type_k) &&
                             !getenv("P36_VK_DUMP_LAYER") && !getenv("P36_VK_SWEEP_LAYERS");
    if (cu_graph_ok) {
        const bool need_mtp_post = (hi == P36_N_LAYER) && !is_spec_verify && rt->mtp_enabled && q->mtp_bcq_ready;
        const bool include_head = (hi == P36_N_LAYER) && !need_mtp_post;
        const uint32_t kv_max = pos0 + n_tok;
        const uint32_t rope_pos0 = (uint32_t)((int64_t)pos0 + (int64_t)s->rope_delta);
        uint32_t regime = 0u;
        if (kv_max <= 2048u) {
            regime = (kv_max < 64u) ? 0u : (kv_max < 512u) ? 1u : 2u;
        } else {
            const uint32_t n_blk = kv_max >> 2u;
            regime = (n_blk <= 512u) ? 3u : (4u + ((n_blk + 255u) >> 8u));
        }
        const uint64_t key_hi = (uint64_t)(uintptr_t)rt;
        const uint64_t key_lo = ((uint64_t)lo) | ((uint64_t)hi << 8) | ((uint64_t)n_tok << 16) |
                                ((uint64_t)(include_head ? 1u : 0u) << 24) |
                                ((uint64_t)(rt->qsa_split_verify ? 1u : 0u) << 25) |
                                ((uint64_t)(s->vision_state ? 1u : 0u) << 26) |
                                ((uint64_t)regime << 32);
        p36_gpu_tensor *emb_stage = rt->embed_stage[0];
        p36_gpu_tensor *ple_stage = rt->q4_e_stage[0];
        if (lo == 0 && !p36_gpu_embed_tokens(&e->model, e->weights.token_embd, tokens, n_tok, emb_stage)) {
            fprintf(stderr, "p36: qwen4 embed failed at pos=%u\n", pos0);
            return false;
        }
        if (lo <= P36_Q4_PLE_LAYER && P36_Q4_PLE_LAYER < hi &&
            !p36_qwen4_ple_upload_cpu(s, rt, tokens, n_tok, pos0, ple_stage)) {
            fprintf(stderr, "p36: qwen4 ple upload failed at pos=%u\n", pos0);
            return false;
        }
        p36_gpu_tensor *out_a = include_head ? rt->norm : rt->q4_x;
        p36_gpu_tensor *out_b = include_head ? rt->q4_x : rt->hidden;
        p36_gpu_tensor *out_c = include_head ? rt->hidden : NULL;
        int lrc = p36_gpu_cuda_graph_try_launch(key_hi, key_lo, pos0, rope_pos0, n_tok, out_a, out_b, out_c);
        if (lrc < 0) return false;
        if (lrc == 0) {
            const bool cap = p36_gpu_cuda_graph_begin_capture(pos0, rope_pos0, n_tok) != 0;
            bool ok = true;
            if (lo == 0) {
                ok = p36_gpu_copy_f32_tensor(rt->hidden, emb_stage, n_tok * P36_N_EMBD) &&
                     p36_gpu_qwen4_hc_combine_tensor(rt->q4_x, rt->hidden, NULL, n_tok);
            }
            const p36_gpu_tensor *pending_b = NULL;
            for (uint32_t il = lo; ok && il < hi; il++) {
                const p36_layer_weights *l = &e->weights.layer[il];
                const p36_qwen4_layer *ql = &q->layer[il];
                if (il == P36_Q4_PLE_LAYER && pending_b) {
                    ok = p36_gpu_qwen4_hc_combine_tensor(rt->q4_x, pending_b, rt->q4_inj, n_tok);
                    pending_b = NULL;
                }
                ok = ok &&
                     (il != P36_Q4_PLE_LAYER || p36_qwen4_ple_gpu(s, rt, ple_stage, n_tok)) &&
                     p36_qwen4_mix_vulkan_cbn(e, rt, rt->q4_x, pending_b, rt->norm,
                                              ql->hc_attn_norm, ql->hc_attn_down_inject,
                                              ql->hc_attn_up, n_tok) &&
                     (l->kind == P36_LAYER_FULL_ATTN
                          ? p36_forward_full_attn_vulkan(s, l, il, pos0, NULL, n_tok,
                                                         rt->norm, rt->next_hidden)
                          : p36_forward_recurrent_vulkan(s, l, il, n_tok, rt->norm, rt->next_hidden)) &&
                     p36_qwen4_mix_vulkan_cbn(e, rt, rt->q4_x, rt->next_hidden, rt->norm,
                                              ql->hc_ffn_norm, ql->hc_ffn_down_inject,
                                              ql->hc_ffn_up, n_tok) &&
                     p36_forward_ffn_vulkan(s, l, il, n_tok, rt->norm, rt->hidden, NULL);
                pending_b = rt->hidden;
            }
            if (ok && include_head) {
                ok = p36_qwen4_mix_vulkan_cbn(e, rt, rt->q4_x, pending_b, rt->norm,
                                              q->output_hc_norm, q->output_hc_down,
                                              q->output_hc_up, n_tok);
            } else if (ok && pending_b) {
                ok = p36_gpu_qwen4_hc_combine_tensor(rt->q4_x, pending_b, rt->q4_inj, n_tok);
            }
            if (cap) {
                if (!p36_gpu_cuda_graph_end_capture(key_hi, key_lo, ok ? 0 : 1, out_a, out_b, out_c)) {
                    fprintf(stderr, "p36: qwen4 CUDA graph capture/launch failed at pos=%u\n", pos0);
                    return false;
                }
            }
            if (!ok) {
                fprintf(stderr, "p36: qwen4 graphed forward failed at pos=%u\n", pos0);
                return false;
            }
        }
        if (hi < P36_N_LAYER || include_head) return true;
        /* Single-board / last-stage post-trunk MTP KV fill + output head mixer */
        if (lo > 0 && !p36_gpu_embed_tokens(&e->model, e->weights.token_embd, tokens, n_tok, emb_stage)) {
            fprintf(stderr, "p36: qwen4 MTP embed failed at pos=%u\n", pos0);
            return false;
        }
        if (!p36_qwen4_mtp_prefill_kv(s, tokens, rt->q4_last_h, rt->q4_x, emb_stage, NULL, pos0, n_tok)) {
            fprintf(stderr, "p36: qwen4 MTP KV prefill failed at pos=%u\n", pos0);
            return false;
        }
        return p36_qwen4_mix_vulkan_cbn(e, rt, rt->q4_x, NULL, rt->norm,
                                        q->output_hc_norm, q->output_hc_down,
                                        q->output_hc_up, n_tok);
    }
    p36_gpu_tensor *stage = rt->embed_stage[rt->embed_flip & 1u];
    rt->embed_flip ^= 1u;
    /* the residual starts as 4 copies of the token embedding; vision rows hand
     * us the merger output instead, while the PLE below still reads the real
     * prompt ids (image rows carry image_pad), exactly as in training */
    if (lo == 0) {
        bool emb_ok = embeddings
            ? p36_gpu_tensor_write(stage, 0, embeddings,
                                   (uint64_t)n_tok * P36_N_EMBD * sizeof(*embeddings))
            : p36_gpu_embed_tokens(&e->model, e->weights.token_embd, tokens, n_tok, stage);
        if (!emb_ok ||
            !p36_gpu_copy_f32_tensor(rt->hidden, stage, n_tok * P36_N_EMBD) ||
            !p36_gpu_qwen4_hc_combine_tensor(rt->q4_x, rt->hidden, NULL, n_tok)) {
            fprintf(stderr, "p36: qwen4 embed failed at pos=%u\n", pos0);
            return false;
        }
    }
    const p36_gpu_tensor *pending_b = NULL;
    for (uint32_t il = lo; il < hi; il++) {
        const p36_layer_weights *l = &e->weights.layer[il];
        const p36_qwen4_layer *ql = &q->layer[il];
        /* Kick the layers recorded so far before the PLE gather (CPU, ~0.5 ms), so the
         * GPU is not idle through it.  P36_PLE_KICK=0 disables. */
        static int ple_kick = -1;
        if (ple_kick < 0) { const char *k = getenv("P36_PLE_KICK"); ple_kick = !(k && !strcmp(k, "0")); }
        if (il == P36_Q4_PLE_LAYER && pending_b) {
            if (!p36_gpu_qwen4_hc_combine_tensor(rt->q4_x, pending_b, rt->q4_inj, n_tok)) {
                fprintf(stderr, "p36: qwen4 layer %u combine failed at pos=%u\n", il, pos0);
                return false;
            }
            pending_b = NULL;
        }
        bool ok = (il != P36_Q4_PLE_LAYER ||
                   ((!ple_kick || p36_gpu_flush_commands()) && p36_qwen4_ple_vulkan(s, rt, tokens, n_tok, pos0))) &&
                  p36_qwen4_mix_vulkan_cbn(e, rt, rt->q4_x, pending_b, rt->norm,
                                           ql->hc_attn_norm, ql->hc_attn_down_inject,
                                           ql->hc_attn_up, n_tok) &&
                  (l->kind == P36_LAYER_FULL_ATTN
                       ? p36_forward_full_attn_vulkan(s, l, il, pos0, positions, n_tok,
                                                      rt->norm, rt->next_hidden)
                       : p36_forward_recurrent_vulkan(s, l, il, n_tok, rt->norm, rt->next_hidden)) &&
                  p36_qwen4_mix_vulkan_cbn(e, rt, rt->q4_x, rt->next_hidden, rt->norm,
                                           ql->hc_ffn_norm, ql->hc_ffn_down_inject,
                                           ql->hc_ffn_up, n_tok) &&
                  p36_forward_ffn_vulkan(s, l, il, n_tok, rt->norm, rt->hidden, NULL);
        if (!ok) {
            fprintf(stderr, "p36: qwen4 layer %u failed at pos=%u\n", il, pos0);
            return false;
        }
        pending_b = rt->hidden;
    }
    if (hi < P36_N_LAYER) {
        if (pending_b && !p36_gpu_qwen4_hc_combine_tensor(rt->q4_x, pending_b, rt->q4_inj, n_tok)) {
            fprintf(stderr, "p36: qwen4 stage combine failed at pos=%u\n", pos0);
            return false;
        }
        return true;   /* not the last stage: the boundary stays in rt->q4_x */
    }
    /* Prefill Qwen4 BCQ MTP KV + QSA cache on prompt chunks (0 overhead when MTP off).
     * Image rows: only a --qpool last stage fills them (positions without embeddings, image_pad as the token). */
    if (!is_spec_verify && !embeddings && rt->mtp_enabled && q->mtp_bcq_ready) {
        if (pending_b) {
            if (!p36_gpu_qwen4_hc_combine_tensor(rt->q4_x, pending_b, rt->q4_inj, n_tok)) {
                fprintf(stderr, "p36: qwen4 MTP pre-combine failed at pos=%u\n", pos0);
                return false;
            }
            pending_b = NULL;
        }
        /* A last stage that did not embed fetches the same rows through the same
         * host staging buffer and device copy as the full forward. */
        if (lo > 0 && !p36_gpu_embed_tokens(&e->model, e->weights.token_embd, tokens, n_tok, stage)) {
            fprintf(stderr, "p36: qwen4 MTP embed failed at pos=%u\n", pos0);
            return false;
        }
        if (!p36_qwen4_mtp_prefill_kv(s, tokens, rt->q4_last_h, rt->q4_x, stage, positions, pos0, n_tok)) {
            fprintf(stderr, "p36: qwen4 MTP KV prefill failed at pos=%u\n", pos0);
            return false;
        }
    }
    /* the head mixer is the output norm: there is no separate one */
    return p36_qwen4_mix_vulkan_cbn(e, rt, rt->q4_x, pending_b, rt->norm,
                                    q->output_hc_norm, q->output_hc_down,
                                    q->output_hc_up, n_tok);
}

/* Embedding -> 40 layers -> output head mixer (the full forward).  A runtime that
 * holds only a layer range runs through p36_qwen4_stage_* instead. */
static bool p36_qwen4_layers_vulkan(p36_session *s, const int *tokens,
                                    const float *embeddings,
                                    const uint32_t *positions, uint32_t n_tok, uint32_t pos0,
                                    bool is_spec_verify) {
    return p36_qwen4_stage_rows(s, tokens, embeddings, positions, n_tok, pos0, is_spec_verify,
                                0u, P36_N_LAYER);
}

/* q4_lo/q4_hi: Qwen4 layer range ([0, P36_N_LAYER) = whole model).  A range that
 * stops before the last layer leaves the boundary in rt->q4_x and projects no
 * logits.  Other variants ignore it. */
static bool p36_forward_tokens_vulkan_into_range(p36_session *s,
                                                 const int *tokens,
                                                 const float *embeddings,
                                                 const uint32_t *positions,
                                                 uint32_t n_tok,
                                                 uint32_t pos0,
                                                 p36_gpu_tensor *logits_out,
                                                 bool logits_all_rows,
                                                 uint32_t q4_lo, uint32_t q4_hi) {
    p36_engine *e;
    p36_vulkan_runtime *rt;
    if (!s || !s->runtime || !tokens || n_tok == 0) return false;
    s->spec_tail_valid = false;   /* any forward invalidates the rollback snapshot */
    s->logits_stale = false;
    e = s->engine;
    rt = (p36_vulkan_runtime *)s->runtime;
    if (e->variant == P36_VARIANT_INKLING2_LOOP) {
        return p36_forward_tokens_inkling2_vulkan(s, tokens, embeddings, n_tok, pos0,
                                                  logits_out, logits_all_rows);
    }
    if (e->variant == P36_VARIANT_MUSE_GLIMMER) {
        return p36_forward_tokens_mg_vulkan(s, tokens, embeddings, n_tok, pos0,
                                            logits_out, logits_all_rows);
    }
    if (e->qpool && q4_lo == 0u && q4_hi == P36_N_LAYER) {
        /* --qpool: this engine holds layers [0,c1) only. Prefill and decode reach the pool through
         * p36_forward_tokens_vulkan; every other full-model caller (spec, clover, embeddings) is refused. */
        fprintf(stderr, "p36 qpool: a full-model forward on a pool session is refused\n");
        return false;
    }
    if (n_tok > rt->prefill_cap) return false;
    p36_gpu_stream_expert_cache_note_tokens(n_tok);
    if (e->variant == P36_VARIANT_QWEN4EXP) {
        if (q4_lo == 0u && q4_hi == P36_N_LAYER) {
            if (!p36_qwen4_layers_vulkan(s, tokens, embeddings, positions, n_tok, pos0, logits_all_rows)) return false;
        } else {
            if (!p36_qwen4_stage_rows(s, tokens, embeddings, positions, n_tok, pos0, logits_all_rows,
                                      q4_lo, q4_hi)) return false;
            if (q4_hi < P36_N_LAYER) return true;
        }
        goto logits;   /* shares the output projection below */
    }
    /* Embed into the host-only stage, then a queued device copy into the
     * GPU-written hidden tensor: mapping hidden here would wait out the
     * previous chunk's whole in-flight batch. */
    {
        p36_gpu_tensor *stage = rt->embed_stage[rt->embed_flip & 1u];
        rt->embed_flip ^= 1u;
        if (embeddings) {
            if (!p36_gpu_tensor_write(stage, 0, embeddings,
                    (uint64_t)n_tok * P36_N_EMBD * sizeof(*embeddings))) return false;
        } else if (!p36_gpu_embed_tokens(&e->model, e->weights.token_embd, tokens, n_tok, stage)) {
            fprintf(stderr, "p36: embed failed for %u tokens at pos=%u\n", n_tok, pos0);
            return false;
        }
        if (!p36_gpu_copy_f32_tensor(rt->hidden, stage, n_tok * P36_N_EMBD)) return false;
    }
    /* Every residual add feeds the next RMS norm (post-attention norm, the
     * next layer's attn norm, or the final output norm), so both adds fuse
     * with their norm; only layer 0's input norm stands alone. */
    if (!p36_gpu_rms_norm_weight_rows_tensor(rt->norm, rt->hidden,
                                             e->model.map, e->model.size,
                                             e->weights.layer[0].attn_norm->abs_offset,
                                             P36_N_EMBD, n_tok, P36_RMS_EPS)) {
        return false;
    }
    /* This standalone norm writes only f32, never inp_q8.  The flag can still be
     * true from the previous pass (the n_tok == 1 shared-FFN decode path returns
     * without consuming it, and a failed pass returns mid-layer), which would
     * make layer 0's quantize-or-skip checks reuse a stale q8 activation. */
    rt->inp_q8_valid = false;
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        const p36_layer_weights *l = &e->weights.layer[il];
        if (l->kind == P36_LAYER_FULL_ATTN) {
            bool serial_attn = n_tok > 1u && n_tok <= 4u &&
                               getenv("P36_VK_SERIAL_ATTN") != NULL;
            if (serial_attn) {
                for (uint32_t t = 0; t < n_tok; t++) {
                    uint64_t off = (uint64_t)t * P36_N_EMBD * sizeof(float);
                    p36_gpu_tensor *in = p36_gpu_tensor_view(rt->norm, off,
                                                             P36_N_EMBD * sizeof(float));
                    p36_gpu_tensor *out = p36_gpu_tensor_view(rt->next_hidden, off,
                                                              P36_N_EMBD * sizeof(float));
                    bool row_ok = in && out && p36_forward_full_attn_vulkan(
                        s, l, il, pos0 + t, positions ? positions + t : NULL,
                        1, in, out);
                    p36_gpu_tensor_free(in);
                    p36_gpu_tensor_free(out);
                    if (!row_ok) {
                        fprintf(stderr, "p36: attention serial row failed at layer=%u row=%u\n",
                                il, t);
                        return false;
                    }
                    if (p36_vk_dump_layer_hit(il, n_tok, pos0)) {
                        char tag[48];
                        p36_gpu_synchronize();
                        snprintf(tag, sizeof(tag), "attn_qg_row%u", t);
                        p36_vk_layer0_dump(tag, rt->attn_qg,
                            (uint64_t)P36_N_HEAD * P36_N_HEAD_DIM * 2u * sizeof(float));
                        snprintf(tag, sizeof(tag), "attn_q_row%u", t);
                        p36_vk_layer0_dump(tag, rt->attn_q,
                            (uint64_t)P36_N_HEAD * P36_N_HEAD_DIM * sizeof(float));
                        snprintf(tag, sizeof(tag), "attn_out_row%u", t);
                        p36_vk_layer0_dump(tag, rt->attn_out,
                            (uint64_t)P36_N_SSM_INNER * sizeof(float));
                    }
                }
            } else if (!p36_forward_full_attn_vulkan(s, l, il, pos0, positions,
                                                      n_tok, rt->norm, rt->next_hidden)) {
                fprintf(stderr, "p36: full attention block failed at pos=%u layer=%u\n", pos0, il);
                return false;
            }
            /* attn_qg aliases FFN scratch for dense layers, so snapshot the
             * attention intermediates before the FFN overwrites them. */
            if (!serial_attn && p36_vk_dump_layer_hit(il, n_tok, pos0)) {
                p36_gpu_synchronize();
                p36_vk_layer0_dump("attn_qg", rt->attn_qg,
                                   (uint64_t)n_tok * P36_N_HEAD *
                                   P36_N_HEAD_DIM * 2u * sizeof(float));
                p36_vk_layer0_dump("attn_q", rt->attn_q,
                                   (uint64_t)n_tok * P36_N_HEAD *
                                   P36_N_HEAD_DIM * sizeof(float));
                p36_vk_layer0_dump("attn_out", rt->attn_out,
                                   (uint64_t)n_tok * P36_N_SSM_INNER * sizeof(float));
            }
        } else {
            bool serial_recur = n_tok > 1u && n_tok <= 4u &&
                                getenv("P36_VK_SERIAL_RECURRENT") != NULL;
            if (serial_recur) {
                /* Diagnostic parity probe: feed the recurrent block one row
                 * at a time so conv/scan state follows the exact serial
                 * order. Attention and FFN stay batched. */
                for (uint32_t t = 0; t < n_tok; t++) {
                    uint64_t off = (uint64_t)t * P36_N_EMBD * sizeof(float);
                    p36_gpu_tensor *in = p36_gpu_tensor_view(rt->norm, off,
                                                             P36_N_EMBD * sizeof(float));
                    p36_gpu_tensor *out = p36_gpu_tensor_view(rt->next_hidden, off,
                                                              P36_N_EMBD * sizeof(float));
                    bool row_ok = in && out &&
                        p36_forward_recurrent_vulkan(s, l, il, 1, in, out);
                    p36_gpu_tensor_free(in);
                    p36_gpu_tensor_free(out);
                    if (!row_ok) {
                        fprintf(stderr, "p36: recurrent serial row failed at layer=%u row=%u\n",
                                il, t);
                        return false;
                    }
                    if (p36_vk_dump_layer_hit(il, n_tok, pos0)) {
                        char tag[48];
                        p36_gpu_synchronize();
                        snprintf(tag, sizeof(tag), "recur_qkv_row%u", t);
                        p36_vk_layer0_dump(tag, rt->recur_qkv,
                            (uint64_t)P36_N_SSM_CONV_DIM * sizeof(float));
                        snprintf(tag, sizeof(tag), "recur_conv_row%u", t);
                        p36_vk_layer0_dump(tag, rt->recur_conv,
                            (uint64_t)P36_N_SSM_CONV_DIM * sizeof(float));
                        snprintf(tag, sizeof(tag), "recur_z_row%u", t);
                        p36_vk_layer0_dump(tag, rt->recur_z,
                            (uint64_t)P36_N_SSM_INNER * sizeof(float));
                    }
                }
            } else if (!p36_forward_recurrent_vulkan(s, l, il, n_tok,
                                                     rt->norm, rt->next_hidden)) {
                fprintf(stderr, "p36: recurrent block failed at pos=%u layer=%u\n", pos0, il);
                return false;
            }
            if (!serial_recur && rt->recur_qkv && p36_vk_dump_layer_hit(il, n_tok, pos0)) {
                p36_gpu_synchronize();
                p36_vk_layer0_dump("recur_qkv_batch", rt->recur_qkv,
                    (uint64_t)n_tok * P36_N_SSM_CONV_DIM * sizeof(float));
                p36_vk_layer0_dump("recur_conv_batch", rt->recur_conv,
                    (uint64_t)n_tok * P36_N_SSM_CONV_DIM * sizeof(float));
                p36_vk_layer0_dump("recur_z_batch", rt->recur_z,
                    (uint64_t)n_tok * P36_N_SSM_INNER * sizeof(float));
            }
        }
        if (e->directional_steering_attn_scale != 0.0f &&
            !p36_gpu_directional_steering_project_tensor(
                rt->next_hidden,
                e->directional_steering_gpu,
                il,
                P36_N_EMBD,
                n_tok,
                e->directional_steering_attn_scale)) {
            return false;
        }
        if (e->quality && !p36_gpu_tensor_all_finite(rt->next_hidden, n_tok * P36_N_EMBD)) {
            fprintf(stderr, "p36: non-finite attn output at pos=%u layer=%u kind=%s\n",
                    pos0, il, l->kind == P36_LAYER_FULL_ATTN ? "full" : "recurrent");
            return false;
        }
        /* Folded gate/up weights make the FFN consume the rotated activation,
         * so let the fused norm emit it while the rows are still in LDS.  The
         * pointer is advisory: if the FFN decides it wants no rotation it
         * simply ignores it, and if it does want one and the pointer is NULL it
         * falls back to the standalone prepare. */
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
                              P36_N_EMBD, n_tok, P36_RMS_EPS) != 0;
        if (fused_norm) norm_rot_q8 = rt->had_q8;
        /* The plain fused norm writes rt->inp_q8 too; mark it so the FFN
         * reuses those bytes instead of quantizing the same row again. */
        bool norm_q8 = fused_norm;
        if (!norm_q8)
            norm_q8 = p36_gpu_add_rms_norm_q8_k_tensor(
                rt->norm, rt->inp_q8, rt->next_hidden, rt->next_hidden, rt->hidden,
                e->model.map, e->model.size, l->post_attention_norm->abs_offset,
                P36_N_EMBD, n_tok, P36_RMS_EPS) != 0;
        if (!norm_q8 &&
            !p36_gpu_add_rms_norm_tensor(
                rt->norm, rt->next_hidden, rt->next_hidden, rt->hidden,
                e->model.map, e->model.size, l->post_attention_norm->abs_offset,
                P36_N_EMBD, n_tok, P36_RMS_EPS)) {
            return false;
        }
        rt->inp_q8_valid = norm_q8;
        if (!p36_forward_ffn_vulkan(s, l, il, n_tok, rt->norm, rt->hidden, norm_rot_q8)) {
            fprintf(stderr, "p36: ffn block failed at pos=%u layer=%u\n", pos0, il);
            return false;
        }
        if (e->directional_steering_ffn_scale != 0.0f &&
            !p36_gpu_directional_steering_project_tensor(
                rt->hidden,
                e->directional_steering_gpu,
                il,
                P36_N_EMBD,
                n_tok,
                e->directional_steering_ffn_scale)) {
            return false;
        }
        if (e->quality && !p36_gpu_tensor_all_finite(rt->hidden, n_tok * P36_N_EMBD)) {
            fprintf(stderr, "p36: non-finite ffn output at pos=%u layer=%u\n", pos0, il);
            return false;
        }
        {
            const p36_tensor *next_norm = il + 1u < P36_N_LAYER ?
                e->weights.layer[il + 1u].attn_norm : e->weights.output_norm;
            p36_gpu_tensor *target_q8 = (il + 1u < P36_N_LAYER) ? rt->inp_q8 : NULL;
            bool fused_next = target_q8 && p36_gpu_add_rms_norm_q8_k_tensor(
                rt->norm, target_q8, rt->hidden, rt->next_hidden, rt->hidden,
                e->model.map, e->model.size, next_norm->abs_offset,
                P36_N_EMBD, n_tok, P36_RMS_EPS);
            if (!fused_next && !p36_gpu_add_rms_norm_tensor(
                    rt->norm, rt->hidden, rt->next_hidden, rt->hidden,
                    e->model.map, e->model.size, next_norm->abs_offset,
                    P36_N_EMBD, n_tok, P36_RMS_EPS)) {
                return false;
            }
            rt->inp_q8_valid = fused_next;
        }
        if (e->quality && !p36_gpu_tensor_all_finite(rt->hidden, n_tok * P36_N_EMBD)) {
            fprintf(stderr, "p36: non-finite hidden state at pos=%u layer=%u\n", pos0, il);
            return false;
        }
        if (il == 0u && n_tok > 1u && getenv("P36_VK_Q8_CHECK")) {
            static bool q8_probed;
            if (!q8_probed) {
                q8_probed = true;
                fprintf(stderr, "p36: q8 probe at layer0 rows=%u kind=%u qkv=%u gate=%u\n",
                        n_tok, (unsigned)l->kind,
                        (unsigned)l->attn_qkv->type, (unsigned)l->attn_gate->type);
                p36_vk_layer0_q8_probe(rt, n_tok);
            }
        }
        {
            static bool dumped;
            if (p36_vk_dump_layer_hit(il, n_tok, pos0) && !dumped) {
                const uint64_t act = (uint64_t)n_tok * P36_N_EMBD * sizeof(float);
                const uint64_t ssm = (uint64_t)n_tok * P36_N_SSM_CONV_DIM * sizeof(float);
                const uint64_t q8 = p36_gpu_tensor_bytes(rt->inp_q8);
                dumped = true;
                p36_gpu_synchronize();
                p36_vk_layer0_dump("norm", rt->norm, act);
                p36_vk_layer0_dump("hidden", rt->hidden, act);
                p36_vk_layer0_dump("next_hidden", rt->next_hidden, act);
                p36_vk_layer0_dump("inp_q8", rt->inp_q8, q8);
                p36_vk_layer0_dump("recur_qkv", rt->recur_qkv, ssm);
                p36_vk_layer0_dump("recur_conv", rt->recur_conv, ssm);
                if (!p36_layer_is_full_attention(il)) {
                    p36_vk_layer0_dump("cache_conv", rt->recurrent[il].conv,
                                       p36_gpu_tensor_bytes(rt->recurrent[il].conv));
                    p36_vk_layer0_dump("cache_state", rt->recurrent[il].state,
                                       p36_gpu_tensor_bytes(rt->recurrent[il].state));
                } else if (rt->full[il].k && rt->full[il].v) {
                    p36_vk_layer0_dump("cache_k", rt->full[il].k,
                                       p36_gpu_tensor_bytes(rt->full[il].k));
                    p36_vk_layer0_dump("cache_v", rt->full[il].v,
                                       p36_gpu_tensor_bytes(rt->full[il].v));
                }
            }
        }
        if (getenv("P36_VK_SWEEP_LAYERS")) {
            const char *sp = getenv("P36_VK_SWEEP_POS");
            uint32_t want_pos = (sp && sp[0]) ? (uint32_t)strtoul(sp, NULL, 10) : 0u;
            if (pos0 == want_pos) {
                const uint64_t act = (uint64_t)n_tok * P36_N_EMBD * sizeof(float);
                char tag[32];
                p36_gpu_synchronize();
                snprintf(tag, sizeof(tag), "L%02u_hidden", il);
                p36_vk_layer0_dump(tag, rt->hidden, act);
                snprintf(tag, sizeof(tag), "L%02u_ffn", il);
                p36_vk_layer0_dump(tag, rt->next_hidden, act);
            }
        }
    }
logits:
    if (e->quality && !p36_gpu_tensor_all_finite(rt->norm, n_tok * P36_N_EMBD)) {
        fprintf(stderr, "p36: non-finite output norm at pos=%u\n", pos0);
        return false;
    }
    if (logits_out) {
        const float out_scale = p36_tensor_scalar_or(&e->model, e->weights.output_scale, 1.0f);
        bool rot = p36_hadamard_rotate_enabled(e->weights.output);
        bool ok = true;
        p36_gpu_tensor *last = NULL;
        const p36_gpu_tensor *out_in = rt->norm;
        uint32_t rows = n_tok;
        if (!logits_all_rows) {
            last = p36_gpu_tensor_view(rt->norm,
                                       (uint64_t)(n_tok - 1u) * P36_N_EMBD * sizeof(float),
                                       (uint64_t)P36_N_EMBD * sizeof(float));
            out_in = last;
            rows = 1;
        }
        if (rot) {
            ok = out_in && p36_hadamard_prepare(rt, out_in, P36_N_EMBD, rows) &&
                 p36_gpu_tensor_matmul_q8_or_float_scaled(&e->model, e->weights.output,
                                                          out_in, rt->had_q8, logits_out,
                                                          P36_N_EMBD, P36_N_VOCAB, rows, out_scale);
        } else {
            ok = out_in && p36_gpu_tensor_matmul_scaled(&e->model, e->weights.output,
                                                        out_in, logits_out,
                                                        P36_N_EMBD, P36_N_VOCAB, rows, out_scale);
        }
        p36_gpu_tensor_free(last);
        if (!ok) {
            fprintf(stderr, "p36: output projection failed at pos=%u\n", pos0);
            return false;
        }
        if (e->quality && !p36_gpu_tensor_all_finite(logits_out, P36_N_VOCAB * (logits_all_rows ? n_tok : 1u))) {
            fprintf(stderr, "p36: non-finite logits at pos=%u\n", pos0);
            return false;
        }
    }
    return true;
}

static bool p36_forward_tokens_vulkan_into(p36_session *s,
                                           const int *tokens,
                                           const float *embeddings,
                                           const uint32_t *positions,
                                           uint32_t n_tok,
                                           uint32_t pos0,
                                           p36_gpu_tensor *logits_out,
                                           bool logits_all_rows) {
    return p36_forward_tokens_vulkan_into_range(s, tokens, embeddings, positions, n_tok, pos0,
                                                logits_out, logits_all_rows, 0u, P36_N_LAYER);
}

static bool p36_vulkan_update_last_h(p36_vulkan_runtime *rt, uint32_t row) {
    if (!rt) return false;
    if (rt->ink || rt->mg) return true;
    if (!rt->last_h) return false;
    if (p36_gpu_tensor_copy(rt->last_h,
                            0,
                            rt->norm,
                            (uint64_t)row * P36_N_EMBD * sizeof(float),
                            (uint64_t)P36_N_EMBD * sizeof(float)) == 0) return false;
    if (rt->last_h_raw &&
        p36_gpu_tensor_copy(rt->last_h_raw,
                            0,
                            rt->next_hidden,
                            (uint64_t)row * P36_N_EMBD * sizeof(float),
                            (uint64_t)P36_N_EMBD * sizeof(float)) == 0) return false;
    if (rt->q4_last_h && rt->q4_x &&
        p36_gpu_tensor_copy(rt->q4_last_h,
                            0,
                            rt->q4_x,
                            (uint64_t)row * P36_Q4_HC * P36_N_EMBD * sizeof(float),
                            (uint64_t)P36_Q4_HC * P36_N_EMBD * sizeof(float)) == 0) return false;
    return true;
}

static p36_gpu_tensor *p36_vulkan_row(p36_gpu_tensor *t, uint32_t row,
                                      uint64_t width) {
    uint64_t bytes = width * sizeof(float);
    return p36_gpu_tensor_view(t, (uint64_t)row * bytes, bytes);
}

static bool p36_sessions_full_attn_vulkan(p36_decode_item *items, int count,
                                          const p36_layer_weights *l,
                                          uint32_t il,
                                          p36_gpu_tensor *inp,
                                          p36_gpu_tensor *out) {
    p36_session *first = items[0].session;
    p36_engine *e = first->engine;
    p36_vulkan_runtime *batch = first->runtime;
    uint32_t rows = (uint32_t)count;

    if ((l->attn_q->type != P36_TENSOR_Q8_0 ||
         l->attn_k->type != P36_TENSOR_Q8_0 ||
         l->attn_v->type != P36_TENSOR_Q8_0) &&
        !batch->inp_q8_valid &&
        !p36_gpu_quantize_q8_k_tensor(batch->inp_q8, inp, P36_N_EMBD, rows)) {
        return false;
    }
    batch->inp_q8_valid = false;
    if (!p36_gpu_tensor_matmul_q8_or_float_scaled(
            &e->model, l->attn_q, inp, batch->inp_q8, batch->attn_qg,
            P36_N_EMBD, P36_N_HEAD * P36_N_HEAD_DIM * 2u, rows,
            p36_tensor_scalar_or(&e->model, l->attn_q_scale, 1.0f)) ||
        !p36_gpu_tensor_matmul_q8_or_float_scaled(
            &e->model, l->attn_k, inp, batch->inp_q8, batch->attn_k,
            P36_N_EMBD, P36_N_HEAD_KV * P36_N_HEAD_DIM, rows,
            p36_tensor_scalar_or(&e->model, l->attn_k_scale, 1.0f)) ||
        !p36_gpu_tensor_matmul_q8_or_float_scaled(
            &e->model, l->attn_v, inp, batch->inp_q8, batch->attn_v,
            P36_N_EMBD, P36_N_HEAD_KV * P36_N_VALUE_DIM, rows,
            p36_tensor_scalar_or(&e->model, l->attn_v_scale, 1.0f))) {
        return false;
    }

    for (int i = 0; i < count; i++) {
        p36_session *s = items[i].session;
        p36_vulkan_runtime *rt = s->runtime;
        p36_vulkan_full_attn_cache *cache = &rt->full[il];
        if (p36_kv_is_sealkv(cache->type_k) || cache->paged) {   /* this path stores rows itself; SealKV/paged need the core path */
            fprintf(stderr, "p36: SealKV/paged KV caches do not support the multi-session batched decode\n");
            return false;
        }
        uint32_t pos = (uint32_t)s->checkpoint.len;
        p36_gpu_tensor *qg = p36_vulkan_row(batch->attn_qg, (uint32_t)i,
                P36_N_HEAD * P36_N_HEAD_DIM * 2u);
        p36_gpu_tensor *q = p36_vulkan_row(batch->attn_q, (uint32_t)i,
                P36_N_HEAD * P36_N_HEAD_DIM);
        p36_gpu_tensor *k = p36_vulkan_row(batch->attn_k, (uint32_t)i,
                P36_N_HEAD_KV * P36_N_HEAD_DIM);
        p36_gpu_tensor *v = p36_vulkan_row(batch->attn_v, (uint32_t)i,
                P36_N_HEAD_KV * P36_N_VALUE_DIM);
        p36_gpu_tensor *attn = p36_vulkan_row(batch->attn_out, (uint32_t)i,
                P36_N_SSM_INNER);
        bool ok = qg && q && k && v && attn &&
            p36_vulkan_prepare_attn_heads(q, qg, &e->model, l->attn_q_norm,
                    P36_N_HEAD_DIM * 2u, P36_N_HEAD, pos, 1, NULL, e->quality);
        bool fused_kv = !e->quality && cache->type_k == P36_KV_CACHE_F16 &&
                        cache->type_v == P36_KV_CACHE_F16 &&
                        cache->k_row_bytes == P36_N_HEAD_KV * P36_N_HEAD_DIM * sizeof(uint16_t) &&
                        cache->v_row_bytes == P36_N_HEAD_KV * P36_N_VALUE_DIM * sizeof(uint16_t);
        const char *fused_env = getenv("P36_VK_NORM_ROPE_KV");
        fused_kv = fused_kv && (!fused_env || !fused_env[0] || fused_env[0] != '0');
        if (ok && fused_kv) {
            ok = p36_gpu_rms_norm_rope_qwen_kv_store_tensor(
                    cache->k, cache->v, k, v, e->model.map, e->model.size,
                    l->attn_k_norm->abs_offset, P36_N_HEAD_DIM,
                    P36_N_HEAD_KV, pos, 1, cache->cap, P36_RMS_EPS) != 0;
        } else if (ok) {
            ok = p36_vulkan_prepare_attn_heads(k, k, &e->model,
                    l->attn_k_norm, P36_N_HEAD_DIM, P36_N_HEAD_KV,
                    pos, 1, NULL, e->quality) &&
                 p36_gpu_attn_kv_store_tensor(
                    cache->k, cache->v, k, v, pos, 1, cache->cap,
                    P36_N_HEAD_KV * P36_N_HEAD_DIM,
                    P36_N_HEAD_KV * P36_N_VALUE_DIM,
                    cache->type_k, cache->type_v,
                    cache->k_row_bytes, cache->v_row_bytes) != 0;
        }
        if (ok) {
            ok = p36_gpu_attn_decode_tensor(
                    attn, q, qg, cache->k, cache->v, rt->scores,
                    e->model.map, e->model.size,
                    l->attn_sinks ? l->attn_sinks->abs_offset : 0,
                    l->attn_sinks != NULL, pos, 1,
                    P36_N_HEAD, P36_N_HEAD_KV, P36_N_HEAD_DIM,
                    cache->type_k, cache->type_v,
                    cache->k_row_bytes, cache->v_row_bytes) != 0;
        }
        p36_gpu_tensor_free(attn);
        p36_gpu_tensor_free(v);
        p36_gpu_tensor_free(k);
        p36_gpu_tensor_free(q);
        p36_gpu_tensor_free(qg);
        if (!ok) return false;
    }

    return p36_gpu_tensor_matmul_scaled(
            &e->model, l->attn_output, batch->attn_out, out,
            P36_N_SSM_INNER, P36_N_EMBD, rows,
            p36_tensor_scalar_or(&e->model, l->attn_output_scale, 1.0f));
}

static bool p36_sessions_recurrent_vulkan(p36_decode_item *items, int count,
                                          const p36_layer_weights *l,
                                          uint32_t il,
                                          p36_gpu_tensor *inp,
                                          p36_gpu_tensor *out) {
    p36_session *first = items[0].session;
    p36_engine *e = first->engine;
    p36_vulkan_runtime *batch = first->runtime;
    uint32_t rows = (uint32_t)count;

    if ((l->attn_qkv->type != P36_TENSOR_Q8_0 ||
         l->attn_gate->type != P36_TENSOR_Q8_0) &&
        !batch->inp_q8_valid &&
        !p36_gpu_quantize_q8_k_tensor(batch->inp_q8, inp, P36_N_EMBD, rows)) {
        return false;
    }
    batch->inp_q8_valid = false;
    if (!p36_gpu_tensor_matmul_q8_or_float_scaled(
            &e->model, l->attn_qkv, inp, batch->inp_q8, batch->recur_qkv,
            P36_N_EMBD, P36_N_SSM_CONV_DIM, rows,
            p36_tensor_scalar_or(&e->model, l->attn_qkv_scale, 1.0f)) ||
        !p36_gpu_tensor_matmul_q8_or_float_scaled(
            &e->model, l->attn_gate, inp, batch->inp_q8, batch->recur_z,
            P36_N_EMBD, P36_N_SSM_INNER, rows,
            p36_tensor_scalar_or(&e->model, l->attn_gate_scale, 1.0f)) ||
        !p36_gpu_tensor_matmul_dense_q8_scaled(
            &e->model, l->ssm_beta, inp, batch->inp_q8, batch->recur_beta,
            P36_N_EMBD, P36_N_SSM_DT_RANK, rows,
            p36_tensor_scalar_or(&e->model, l->ssm_beta_scale, 1.0f)) ||
        !p36_gpu_tensor_matmul_dense_q8_scaled(
            &e->model, l->ssm_alpha, inp, batch->inp_q8, batch->recur_alpha,
            P36_N_EMBD, P36_N_SSM_DT_RANK, rows,
            p36_tensor_scalar_or(&e->model, l->ssm_alpha_scale, 1.0f))) {
        return false;
    }

    for (int i = 0; i < count; i++) {
        p36_vulkan_runtime *rt = items[i].session->runtime;
        p36_vulkan_recurrent_cache *cache = &rt->recurrent[il];
        p36_gpu_tensor *qkv = p36_vulkan_row(batch->recur_qkv, (uint32_t)i,
                P36_N_SSM_CONV_DIM);
        p36_gpu_tensor *conv = p36_vulkan_row(batch->recur_conv, (uint32_t)i,
                P36_N_SSM_CONV_DIM);
        p36_gpu_tensor *q = p36_vulkan_row(batch->recur_q, (uint32_t)i,
                P36_N_SSM_INNER);
        p36_gpu_tensor *k = p36_vulkan_row(batch->recur_k, (uint32_t)i,
                P36_N_SSM_INNER);
        p36_gpu_tensor *v = p36_vulkan_row(batch->recur_v, (uint32_t)i,
                P36_N_SSM_INNER);
        p36_gpu_tensor *gb = p36_vulkan_row(batch->recur_gb, (uint32_t)i,
                P36_N_SSM_DT_RANK * 2u);
        p36_gpu_tensor *alpha = p36_vulkan_row(batch->recur_alpha, (uint32_t)i,
                P36_N_SSM_DT_RANK);
        p36_gpu_tensor *beta = p36_vulkan_row(batch->recur_beta, (uint32_t)i,
                P36_N_SSM_DT_RANK);
        p36_gpu_tensor *proj = p36_vulkan_row(batch->recur_proj, (uint32_t)i,
                P36_N_SSM_INNER);
        bool ok = qkv && conv && q && k && v && gb && alpha && beta && proj;
        if (ok) {
            if (rt->recur_conv_fused) {
                ok = p36_gpu_recurrent_conv_silu_tensor(
                        cache->conv, qkv, conv, e->model.map, e->model.size,
                        l->ssm_conv1d->abs_offset, P36_N_SSM_CONV_DIM,
                        P36_N_SSM_CONV, 1) != 0;
            } else {
                ok = p36_gpu_recurrent_conv_step_tensor(
                        cache->conv, qkv, rt->recur_window, 1) != 0 &&
                     p36_gpu_ssm_conv_silu_tensor(
                        conv, rt->recur_window, e->model.map, e->model.size,
                        l->ssm_conv1d->abs_offset, P36_N_SSM_CONV_DIM,
                        P36_N_SSM_CONV, 1) != 0;
            }
        }
        if (ok && !p36_gpu_delta_qkv_l2_norm_tensor(
                    q, k, v, conv, P36_N_SSM_DT_RANK, P36_N_SSM_GROUP,
                    P36_N_SSM_STATE, P36_N_SSM_CONV_DIM, 1, P36_RMS_EPS)) {
            ok = p36_gpu_delta_qk_l2_norm_tensor(
                    q, k, conv, P36_N_SSM_DT_RANK, P36_N_SSM_GROUP,
                    P36_N_SSM_STATE, P36_N_SSM_CONV_DIM, 1,
                    P36_RMS_EPS) != 0 &&
                 p36_gpu_extract_recurrent_v_tensor(v, conv, 1) != 0;
        }
        if (ok) {
            ok = p36_gpu_delta_net_gates_tensor(
                    gb, alpha, beta, e->model.map, e->model.size,
                    l->ssm_dt->abs_offset, l->ssm_a->abs_offset,
                    P36_N_SSM_DT_RANK, 1) != 0 &&
                 p36_gpu_delta_net_decode_tensor(
                    cache->state, q, k, v, gb, proj,
                    P36_N_SSM_DT_RANK, P36_N_SSM_STATE, 1) != 0;
        }
        p36_gpu_tensor_free(proj);
        p36_gpu_tensor_free(beta);
        p36_gpu_tensor_free(alpha);
        p36_gpu_tensor_free(gb);
        p36_gpu_tensor_free(v);
        p36_gpu_tensor_free(k);
        p36_gpu_tensor_free(q);
        p36_gpu_tensor_free(conv);
        p36_gpu_tensor_free(qkv);
        if (!ok) return false;
    }

    if (!p36_gpu_rms_norm_weight_rows_tensor(
            batch->recur_proj, batch->recur_proj,
            e->model.map, e->model.size, l->ssm_norm->abs_offset,
            P36_N_SSM_STATE, rows * P36_N_SSM_DT_RANK, P36_RMS_EPS) ||
        !p36_gpu_swiglu_tensor(batch->recur_proj, batch->recur_z,
                               batch->recur_proj,
                               rows * P36_N_SSM_INNER, 0.0f, 1.0f)) {
        return false;
    }
    return p36_gpu_tensor_matmul_scaled(
            &e->model, l->ssm_out, batch->recur_proj, out,
            P36_N_SSM_INNER, P36_N_EMBD, rows,
            p36_tensor_scalar_or(&e->model, l->ssm_out_scale, 1.0f));
}
#endif
