/* forward_tokens/embeddings/token, logits dump, speculative frontier snapshots, MTP pick, CPU forward.
 * Split out of core_15_forward_tokens_cpu.inc (textual include, order matters: see MAP.md). */
#ifndef P36_NO_GPU
/* P36_HOST_PROF: per-token host breakdown of the sampling handoff.  The
 * handoff is where the GPU sits idle with nothing recorded, so the question
 * is always which of these four phases owns the stall. */
static uint64_t p36_hprof_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

/* P36_LOGITS_DUMP=FILE (debug, logits parity gates): every forward that computes logits appends its
 * P36_N_VOCAB f32 row. The pool coordinator writes the rows it gets from the last stage (--parity) to the same file,
 * so cmp of a single-node run and a pool run decides bitwise logits parity. Off unless the variable is set. */
static FILE *p36_logits_dump_file(void) {
    static bool init;
    static FILE *f;
    if (!init) {
        init = true;
        const char *p = getenv("P36_LOGITS_DUMP");
        if (p && p[0]) {
            f = fopen(p, "wb");
            if (!f) fprintf(stderr, "p36: P36_LOGITS_DUMP: cannot open %s\n", p);
        }
    }
    return f;
}

static void p36_logits_dump_row(const float *row) {
    FILE *f = p36_logits_dump_file();
    if (!f || !row) return;
    if (fwrite(row, sizeof(float), P36_N_VOCAB, f) != P36_N_VOCAB) fprintf(stderr, "p36: P36_LOGITS_DUMP: write failed\n");
    fflush(f);
}

static bool q4pool_forward(p36_session *s, const int *tokens, uint32_t n_tok, uint32_t pos0, bool compute_logits);
static bool q4pool_forward_ex(p36_session *s, const int *tokens, const float *embeddings,
                              const uint32_t *positions, uint32_t n_tok, uint32_t pos0, bool compute_logits);

static bool p36_forward_tokens_vulkan(p36_session *s, const int *tokens, uint32_t n_tok,
                                      uint32_t pos0, bool compute_logits) {
    static bool hprof_on, hprof_init;
    static uint64_t hprof_prev_exit;
    uint64_t h0 = 0, h1 = 0, h2 = 0, h3 = 0, h4 = 0;
    p36_vulkan_runtime *rt;
    if (!hprof_init) {
        hprof_init = true;
        hprof_on = getenv("P36_HOST_PROF") != NULL;
    }
    if (hprof_on) h0 = p36_hprof_ns();
    if (!s) return false;
    /* --qpool: layers [0,c1) here, the rest and the head on the workers. This engine holds no logits. */
    if (s->engine->qpool) return q4pool_forward(s, tokens, n_tok, pos0, compute_logits);
    rt = (p36_vulkan_runtime *)s->runtime;
    if (!p36_forward_tokens_vulkan_into(s,
                                        tokens,
                                        NULL,
                                        NULL,
                                        n_tok,
                                        pos0,
                                        compute_logits ? rt->logits : NULL,
                                        false)) {
        return false;
    }
    if (hprof_on) h1 = p36_hprof_ns();
    if (!p36_vulkan_update_last_h(rt, n_tok - 1u)) return false;
    if (hprof_on) h2 = p36_hprof_ns();
    if (compute_logits) {
        s->gpu_top2_valid = false;
        s->logits_host_valid = false;
        s->spec_bonus_valid = false;
        /* Alternate buffers per token: the reader can still be waiting on
         * this result while the next token's dispatch writes the other. */
        p36_gpu_tensor *top2 = rt->top2[rt->top2_flip & 1u];
        s->gpu_top2_slot = (uint8_t)(rt->top2_flip & 1u);
        rt->top2_flip ^= 1u;
        if (p36_gpu_top2_tensor(top2, rt->logits, P36_N_VOCAB)) {
            int32_t ids[2] = {-1, -1};
            if (hprof_on) h3 = p36_hprof_ns();
            if (!p36_gpu_tensor_read(top2, 0, ids, sizeof(ids)))
                return false;
            if (hprof_on) h4 = p36_hprof_ns();
            s->gpu_top2[0] = ids[0];
            s->gpu_top2[1] = ids[1];
            s->gpu_top2_valid = ids[0] >= 0 && ids[1] >= 0;
        } else {
            if (!p36_gpu_tensor_read(
                    rt->logits, 0, s->logits,
                    (uint64_t)P36_N_VOCAB * sizeof(*s->logits))) {
                return false;
            }
            s->logits_host_valid = true;
        }
        if (p36_logits_dump_file()) {   /* debug only: a separate buffer, the session's logits state is unchanged */
            float *row = (float *)malloc((size_t)P36_N_VOCAB * sizeof(float));
            if (row && p36_gpu_tensor_read(rt->logits, 0, row, (uint64_t)P36_N_VOCAB * sizeof(float)))
                p36_logits_dump_row(row);
            free(row);
        }
    }
    if (hprof_on) {
        uint64_t h5 = p36_hprof_ns();
        fprintf(stderr,
                "hprof caller_gap=%.3f forward=%.3f last_h=%.3f top2=%.3f read=%.3f ms\n",
                (double)(h0 - hprof_prev_exit) / 1e6,
                (double)(h1 - h0) / 1e6,
                (double)(h2 - h1) / 1e6,
                (double)(h3 - h2) / 1e6,
                (double)(h4 - h3) / 1e6);
        hprof_prev_exit = h5;
    }
    return true;
}

static bool p36_forward_embeddings_vulkan(p36_session *s, const int *tokens,
                                           const float *embeddings,
                                           const uint32_t *positions,
                                           uint32_t n_tok, uint32_t pos0,
                                           bool compute_logits) {
    if (!s) return false;
    if (s->engine && s->engine->qpool)
        return q4pool_forward_ex(s, tokens, embeddings, positions, n_tok, pos0, compute_logits);
    p36_vulkan_runtime *rt = s->runtime;
    if (!rt || !p36_forward_tokens_vulkan_into(
            s, tokens, embeddings, positions, n_tok, pos0,
            compute_logits ? rt->logits : NULL, false) ||
        !p36_vulkan_update_last_h(rt, n_tok - 1u)) return false;
    if (compute_logits) {
        s->gpu_top2_valid = false;
        s->logits_host_valid = false;
        s->spec_bonus_valid = false;
    }
    return true;
}

static bool p36_forward_token_vulkan(p36_session *s, int token, uint32_t pos, bool compute_logits) {
    return p36_forward_tokens_vulkan(s, &token, 1, pos, compute_logits);
}

static uint64_t p36_vulkan_recurrent_conv_bytes(void) {
    return (uint64_t)(P36_N_SSM_CONV - 1u) * P36_N_SSM_CONV_DIM * sizeof(float);
}

static bool p36_vulkan_spec_frontier_copy(p36_vulkan_recurrent_cache *dst,
                                          const p36_vulkan_recurrent_cache *src) {
    if (!dst || !src || !dst->conv || !src->conv || !dst->state || !src->state) return false;
    if (!p36_gpu_tensor_copy(dst->conv, 0, src->conv, 0, p36_vulkan_recurrent_conv_bytes())) return false;
    if (p36_gpu_tensor_bytes(dst->state) != p36_gpu_tensor_bytes(src->state) ||
        !p36_gpu_tensor_copy(dst->state, 0, src->state, 0,
                             p36_gpu_tensor_bytes(src->state))) return false;
    return true;
}

/* Snapshot and restore of the per-layer frontier of layers [lo, hi): GDN conv + state,
 * QSA raw-key tails, and the PLE state when the range owns the PLE layer.  Each
 * pipeline stage keeps its own snapshot; [0, P36_N_LAYER) is the whole model. */
static bool p36_vulkan_spec_frontier_snapshot_range(p36_vulkan_runtime *rt, uint32_t lo, uint32_t hi) {
    if (!rt) return false;
    for (uint32_t il = lo; il < hi; il++) {
        if (p36_layer_is_full_attention(il)) {
            if (rt->qsa_kraw_tail[il] && rt->qsa_spec_kraw_tail[il] &&
                !p36_gpu_tensor_copy(rt->qsa_spec_kraw_tail[il], 0, rt->qsa_kraw_tail[il], 0,
                                     4u * 128u * sizeof(float))) return false;
            continue;
        }
        if (!p36_vulkan_spec_frontier_copy(&rt->spec_recurrent[il], &rt->recurrent[il])) return false;
    }
    if (p36_qwen4_range_has(lo, hi, P36_Q4_PLE_LAYER) && rt->q4_ple_state && rt->q4_ple_spec_state &&
        !p36_gpu_tensor_copy(rt->q4_ple_spec_state, 0, rt->q4_ple_state, 0,
                             9u * P36_Q4_HC * P36_N_EMBD * sizeof(float))) return false;
    /* A zero-row rewind needs the hidden state from before the commit.
     * The shifted input is idle from verify through MTP refresh (which
     * reads q4_x directly). The next prefill invalidates this snapshot. */
    if (hi == P36_N_LAYER && rt->q4_mtp_h_in &&
        !p36_gpu_tensor_copy(rt->q4_mtp_h_in, 0, rt->q4_last_h, 0,
                             P36_Q4_HC * P36_N_EMBD * sizeof(float))) return false;
    return true;
}

static bool p36_vulkan_spec_frontier_restore_range(p36_vulkan_runtime *rt, uint32_t lo, uint32_t hi) {
    if (!rt) return false;
    for (uint32_t il = lo; il < hi; il++) {
        if (p36_layer_is_full_attention(il)) {
            if (rt->qsa_kraw_tail[il] && rt->qsa_spec_kraw_tail[il] &&
                !p36_gpu_tensor_copy(rt->qsa_kraw_tail[il], 0, rt->qsa_spec_kraw_tail[il], 0,
                                     4u * 128u * sizeof(float))) return false;
            continue;
        }
        if (!p36_vulkan_spec_frontier_copy(&rt->recurrent[il], &rt->spec_recurrent[il])) return false;
    }
    if (p36_qwen4_range_has(lo, hi, P36_Q4_PLE_LAYER) && rt->q4_ple_state && rt->q4_ple_spec_state &&
        !p36_gpu_tensor_copy(rt->q4_ple_state, 0, rt->q4_ple_spec_state, 0,
                             9u * P36_Q4_HC * P36_N_EMBD * sizeof(float))) return false;
    if (hi == P36_N_LAYER && rt->q4_mtp_h_in &&
        !p36_gpu_tensor_copy(rt->q4_last_h, 0, rt->q4_mtp_h_in, 0,
                             P36_Q4_HC * P36_N_EMBD * sizeof(float))) return false;
    return true;
}

static bool p36_vulkan_spec_frontier_snapshot(p36_vulkan_runtime *rt) {
    return p36_vulkan_spec_frontier_snapshot_range(rt, 0u, P36_N_LAYER);
}

static bool p36_vulkan_spec_frontier_restore(p36_vulkan_runtime *rt) {
    return p36_vulkan_spec_frontier_restore_range(rt, 0u, P36_N_LAYER);
}

static bool p36_vulkan_verify_suffix_forward(p36_session *s,
                                             const int *tokens,
                                             uint32_t n_tok,
                                             uint32_t pos0) {
    p36_vulkan_runtime *rt;
    if (!s || !tokens || n_tok == 0 || n_tok > P36_MTP_MAX_DRAFT) return false;
    rt = (p36_vulkan_runtime *)s->runtime;
    if (!rt || !rt->spec_logits) return false;
    p36_gpu_set_micro_batch(true);
    rt->qsa_split_verify = true;   /* QSA layers: split-K attention per verify row */
    /* Project every row through the graph's own output path: it applies
     * the Hadamard rotation of the output weight when the loader pre-
     * rotated it, which a plain matmul on rt->norm would miss. */
    bool fwd = p36_forward_tokens_vulkan_into(s, tokens, NULL, NULL,
                                              n_tok, pos0, rt->spec_logits, true);
    rt->qsa_split_verify = false;
    p36_gpu_set_micro_batch(false);
    return fwd;
}

static bool p36_vulkan_verify_suffix_tops(p36_session *s,
                                          const int *tokens,
                                          uint32_t n_tok,
                                          uint32_t pos0,
                                          int *row_tops) {
    p36_vulkan_runtime *rt;
    if (!s || !tokens || n_tok == 0 || n_tok > P36_MTP_MAX_DRAFT) return false;
    rt = (p36_vulkan_runtime *)s->runtime;
    if (!rt || !rt->spec_logits || !rt->spec_tops) return false;
    const bool timed = getenv("P36_LOOKUP_TIME") != NULL;
    struct timespec t_start;
    if (timed) clock_gettime(CLOCK_MONOTONIC, &t_start);
    if (!p36_vulkan_verify_suffix_forward(s, tokens, n_tok, pos0)) return false;
    /* Top-2 of every row on the device, then one small read: pulling each
     * vocabulary row back on the host drains the queue once per draft and
     * costs more than the drafts can save.  The helper also leaves rt->logits
     * equal to the last row so later lazy host reads stay correct.
     * P36_VK_ARGMAX=0 keeps the plain per-row readback below. */
    if (p36_gpu_spec_verify_tops(rt->logits, rt->spec_tops, rt->spec_logits,
                                 n_tok, P36_N_VOCAB)) {
        int32_t tops[2 * P36_MTP_MAX_DRAFT];
        if (!p36_gpu_tensor_read(rt->spec_tops, 0, tops,
                                 (uint64_t)n_tok * 2u * sizeof(int32_t))) return false;
        if (timed) {
            struct timespec now;
            clock_gettime(CLOCK_MONOTONIC, &now);
            fprintf(stderr, "verify n=%u ms=%.3f\n", n_tok,
                    (now.tv_sec - t_start.tv_sec) * 1e3 +
                    (now.tv_nsec - t_start.tv_nsec) / 1e6);
        }
        for (uint32_t i = 0; i + 1u < n_tok; i++) row_tops[i] = tops[2u * i];
        s->gpu_top2[0] = tops[2u * (n_tok - 1u)];
        s->gpu_top2[1] = tops[2u * (n_tok - 1u) + 1u];
        s->gpu_top2_valid = s->gpu_top2[0] >= 0 && s->gpu_top2[1] >= 0;
        s->spec_tail_tops_raw = true;
        s->logits_host_valid = false;
        s->spec_bonus_valid = false;
        return true;
    }
    for (uint32_t i = 0; i + 1u < n_tok; i++) {
        if (!p36_gpu_tensor_read(rt->spec_logits,
                                 (uint64_t)i * P36_N_VOCAB * sizeof(*s->logits),
                                 s->logits,
                                 (uint64_t)P36_N_VOCAB * sizeof(*s->logits))) return false;
        row_tops[i] = sample_argmax(s->logits, P36_N_VOCAB);
    }
    bool ok = p36_gpu_tensor_read(
        rt->spec_logits,
        (uint64_t)(n_tok - 1u) * P36_N_VOCAB * sizeof(*s->logits),
        s->logits, (uint64_t)P36_N_VOCAB * sizeof(*s->logits)) != 0;
    if (ok) {
        s->logits_host_valid = true;
        s->gpu_top2_valid = false;
        s->spec_tail_tops_raw = false;
        s->spec_bonus_valid = false;
    }
    return ok;
}

/* Partial accept of the last verify for layers [lo, hi): restore the snapshot, then replay
 * the commit_n accepted rows from the data each layer saved during the verify (no layer
 * forward, no boundary).  Only the range that ends at P36_N_LAYER owns the head part
 * (last_h, logits row, top-2).  [0, P36_N_LAYER) is the whole model. */
static bool p36_vulkan_spec_commit_partial_range(p36_session *s, uint32_t commit_n,
                                                 uint32_t lo, uint32_t hi) {
    p36_engine *e;
    p36_vulkan_runtime *rt;
    int32_t ids[2] = {-1, -1};
    if (!s || commit_n == 0 || commit_n > P36_MTP_MAX_DRAFT || lo >= hi || hi > P36_N_LAYER) return false;
    const bool head = hi == P36_N_LAYER;
    e = s->engine;
    rt = (p36_vulkan_runtime *)s->runtime;
    if (!e || !rt || !rt->recur_conv_fused || (head && (!rt->spec_logits || !rt->spec_tops))) return false;
    if (head && s->spec_tail_tops_raw) {
        if (!p36_gpu_tensor_read(rt->spec_tops,
                                 (uint64_t)(commit_n - 1u) * 2u * sizeof(int32_t),
                                 ids, sizeof(ids))) return false;
    }
    if (!p36_vulkan_spec_frontier_restore_range(rt, lo, hi)) return false;
    /* Restore Qwen4 PLE state directly to after commit_n tokens (1 copy, 0 recompute) */
    if (p36_qwen4_range_has(lo, hi, P36_Q4_PLE_LAYER) && rt->q4_ple_state && rt->q4_ple_spec_seq) {
        const uint64_t row_b = (uint64_t)P36_Q4_HC * P36_N_EMBD * sizeof(float);
        if (!p36_gpu_tensor_copy(rt->q4_ple_state, 0, rt->q4_ple_spec_seq,
                                 (uint64_t)commit_n * row_b, 9u * row_b)) return false;
    }
    for (uint32_t il = lo; il < hi; il++) {
        if (p36_layer_is_full_attention(il)) {
            /* Replay QSA pooled keys / kraw_tail for the commit_n accepted rows */
            if (rt->qsa_max_blocks > 0u && rt->qsa_kpool_q8[il] && rt->qsa_spec_qk_rows[il] &&
                g_p36_qwen4.layer[il].idx_q_norm && g_p36_qwen4.layer[il].idx_k_norm) {
                const p36_qwen4_layer *ql = &g_p36_qwen4.layer[il];
                uint32_t k_stride = ql->idx_k_proj ? 128u : 640u;
                uint32_t k_off    = ql->idx_k_proj ? 0u   : 512u;
                /* a verify runs on text rows only: they sit at pos + rope_delta */
                p36_qsa_rope qrope = {0};
                if (s->vision_state) {
                    const uint32_t p0 = rt->qsa_spec_pos0;
                    qrope.rope_pos0 = (uint32_t)((int32_t)p0 + s->rope_delta);
                    if (s->q4s_pre_valid) {
                        memcpy(qrope.pre, s->q4s_pre, sizeof(qrope.pre));
                    } else {
                        for (uint32_t p = p0 & ~3u; p < p0; p++)
                            p36_session_row_mrope(s, p, qrope.pre + 3u * (p - (p0 & ~3u)));
                    }
                }
                if (!p36_gpu_qsa_pool_qrope_tensor(
                        rt->qsa_q, rt->qsa_kraw_tail[il], rt->qsa_kpool_q8[il], rt->qsa_kpool_sc[il],
                        rt->qsa_spec_qk_rows[il], rt->qsa_spec_qk_rows[il],
                        e->model.map, e->model.size,
                        ql->idx_q_norm->abs_offset, ql->idx_k_norm->abs_offset,
                        rt->qsa_spec_pos0, commit_n, k_stride, k_stride, k_off, 0u, P36_RMS_EPS,
                        s->vision_state ? &qrope : NULL)) {
                    return false;
                }
            }
            continue;
        }
        const p36_layer_weights *l = &e->weights.layer[il];
        p36_vulkan_recurrent_cache *cache = &rt->recurrent[il];
        if (!rt->spec_recur_qkv[il] || !rt->spec_recur_gb[il]) return false;
        if (!p36_gpu_recurrent_conv_silu_tensor(
                cache->conv, rt->spec_recur_qkv[il], rt->recur_conv,
                e->model.map, e->model.size, l->ssm_conv1d->abs_offset,
                P36_N_SSM_CONV_DIM, P36_N_SSM_CONV, commit_n)) return false;
        if (!p36_gpu_delta_qkv_l2_norm_tensor(
                rt->recur_q, rt->recur_k, rt->recur_v, rt->recur_conv,
                P36_N_SSM_DT_RANK, P36_N_SSM_GROUP, P36_N_SSM_STATE,
                P36_N_SSM_CONV_DIM, commit_n, P36_RMS_EPS)) return false;
        if (!p36_gpu_delta_net_decode_tensor(
                cache->state, rt->recur_q, rt->recur_k, rt->recur_v,
                rt->spec_recur_gb[il], rt->recur_proj,
                P36_N_SSM_DT_RANK, P36_N_SSM_STATE, commit_n)) return false;
    }
    if (rt->mflashkv && lo == 0u && hi == P36_N_LAYER) {
        p36_mflashkv_truncate(rt->mflashkv, s->spec_tail_start + commit_n);
    }
    if (!head) {
        s->gpu_top2_valid = false;
        s->logits_host_valid = false;
        s->spec_bonus_valid = false;
        return true;
    }
    if (!p36_vulkan_update_last_h(rt, commit_n - 1u)) return false;
    if (!p36_gpu_tensor_copy(rt->logits, 0, rt->spec_logits,
                             (uint64_t)(commit_n - 1u) * P36_N_VOCAB * sizeof(float),
                             (uint64_t)P36_N_VOCAB * sizeof(float))) return false;
    s->gpu_top2[0] = ids[0];
    s->gpu_top2[1] = ids[1];
    s->gpu_top2_valid = s->spec_tail_tops_raw && ids[0] >= 0 && ids[1] >= 0;
    s->logits_host_valid = false;
    s->spec_bonus_valid = false;
    return true;
}

static bool p36_vulkan_spec_commit_partial(p36_session *s, uint32_t commit_n) {
    return p36_vulkan_spec_commit_partial_range(s, commit_n, 0u, P36_N_LAYER);
}

/* Roll the session back to the first keep_n (>= 1) tokens of the last speculative step by
 * restoring the pre-verify snapshot and replaying only those rows' GDN state. */
static bool p36_vulkan_spec_rewind(p36_session *s, uint32_t keep_n) {
    p36_vulkan_runtime *rt;
    if (!s) return false;
    rt = (p36_vulkan_runtime *)s->runtime;
    if (keep_n > 0) {
        if (!p36_vulkan_spec_commit_partial(s, keep_n)) return false;
        /* Restore MTP layer-40 QSA raw tail to post-start_pos, then replay [1..keep_n-1]
         * so MTP QSA pooled blocks stay aligned after a mid-block server rewind (PS-02). */
        if (rt && g_p36_qwen4.mtp_bcq_ready && rt->mtp_enabled) {
            if (rt->qsa_kraw_tail[P36_N_LAYER] && rt->qsa_spec_kraw_tail[P36_N_LAYER]) {
                if (!p36_gpu_tensor_copy(rt->qsa_kraw_tail[P36_N_LAYER], 0,
                                         rt->qsa_spec_kraw_tail[P36_N_LAYER], 0,
                                         4u * 128u * sizeof(float))) return false;
            }
            const char *ref_env = getenv("P36_MTP_REFRESH");
            if (keep_n > 1u && (!ref_env || ref_env[0] != '0') &&
                (int)(s->spec_tail_start + keep_n) <= s->checkpoint.len) {
                p36_gpu_tensor *h_slice = p36_gpu_tensor_view(
                    rt->q4_x, 0, (uint64_t)(keep_n - 1u) * P36_Q4_HC * P36_N_EMBD * sizeof(float));
                bool ok = h_slice && p36_qwen4_mtp_forward_slice(
                    s, s->checkpoint.v + s->spec_tail_start + 1u, h_slice,
                    s->spec_tail_start + 1u, keep_n - 1u, false, true, NULL, 0u);
                p36_gpu_tensor_free(h_slice);
                if (!ok) return false;
            }
        }
        return true;
    }
    /* Nothing of the verified tail is kept: the snapshot is exactly the state after the
     * last kept token.  Its logits are gone, so mark them stale (p36_session_sync then
     * refuses to reuse the state for an identical prompt). */
    if (!rt || !p36_vulkan_spec_frontier_restore(rt)) return false;
    if (rt->mflashkv) {
        p36_mflashkv_truncate(rt->mflashkv, s->spec_tail_start);
    }
    if (g_p36_qwen4.mtp_bcq_ready && rt->mtp_enabled &&
        rt->qsa_kraw_tail[P36_N_LAYER] && rt->qsa_spec_kraw_tail[P36_N_LAYER]) {
        if (!p36_gpu_tensor_copy(rt->qsa_kraw_tail[P36_N_LAYER], 0,
                                 rt->qsa_spec_kraw_tail[P36_N_LAYER], 0,
                                 4u * 128u * sizeof(float))) return false;
    }
    s->gpu_top2_valid = false;
    s->logits_host_valid = false;
    s->spec_bonus_valid = false;
    s->logits_stale = true;
    return true;
}

static int p36_clover_preview_draft(p36_session *s, int first_tok, uint32_t pos0,
                                    uint32_t block_len, int *draft_out) {
    p36_engine *e;
    p36_vulkan_runtime *rt;
    int block_toks[P36_MTP_MAX_DRAFT];
    int32_t tops[2 * P36_MTP_MAX_DRAFT];
    int mask_id;
    bool fwd;
    if (!s || !draft_out || block_len <= 1u || block_len > P36_MTP_MAX_DRAFT) return 0;
    e = s->engine;
    rt = (p36_vulkan_runtime *)s->runtime;
    if (!e || !rt || !rt->spec_logits || !rt->spec_tops) return 0;
    mask_id = e->clover_mask_token_id > 0 ? e->clover_mask_token_id : 151669;
    block_toks[0] = first_tok;
    for (uint32_t i = 1; i < block_len; i++) block_toks[i] = mask_id;
    rt->clover_preview = true;
    p36_gpu_set_micro_batch(true);
    fwd = p36_forward_tokens_vulkan_into(s, block_toks, NULL, NULL,
                                         block_len, pos0, rt->spec_logits, true);
    p36_gpu_set_micro_batch(false);
    rt->clover_preview = false;
    if (!fwd) return 0;
    if (!p36_gpu_spec_verify_tops(rt->logits, rt->spec_tops, rt->spec_logits,
                                  block_len, P36_N_VOCAB)) return 0;
    if (!p36_gpu_tensor_read(rt->spec_tops, 0, tops,
                             (uint64_t)block_len * 2u * sizeof(int32_t))) return 0;
    for (uint32_t i = 1; i < block_len; i++) {
        int32_t t0 = tops[2u * i];
        int32_t t1 = tops[2u * i + 1u];
        draft_out[i - 1u] = (t0 == mask_id && t1 >= 0) ? t1 : t0;
    }
    return (int)(block_len - 1u);
}

static bool p36_mtp_concat(p36_gpu_tensor *out,
                           const p36_gpu_tensor *a,
                           const p36_gpu_tensor *b) {
    /* Device copies: mapping these GPU-written tensors on the host would
     * drain the whole in-flight draft pipeline. */
    return p36_gpu_tensor_copy(out, 0, a, 0, (uint64_t)P36_N_EMBD * sizeof(float)) &&
           p36_gpu_tensor_copy(out, (uint64_t)P36_N_EMBD * sizeof(float),
                               b, 0, (uint64_t)P36_N_EMBD * sizeof(float));
}

static bool p36_mtp_forward_vulkan(p36_session *s,
                                   int token,
                                   uint32_t pos,
                                   const p36_gpu_tensor *h_in,
                                   bool need_logits) {
    p36_engine *e;
    p36_vulkan_runtime *rt;
    p36_mtp_weights *mw;
    p36_layer_weights *l;
    if (!s || !h_in) return false;
    e = s->engine;
    rt = (p36_vulkan_runtime *)s->runtime;
    if (!e || !e->mtp_ready || !rt || !rt->mtp_enabled || !s->mtp_logits) return false;
    if (e->variant == P36_VARIANT_QWEN4EXP && g_p36_qwen4.mtp_bcq_ready) {
        return p36_qwen4_mtp_forward_slice(s, &token, h_in, pos, 1u, need_logits, false, NULL, 0u);
    }
    mw = &e->mtp_weights;
    l = &mw->block;

    if (!p36_gpu_embed_tokens(&e->model, mw->token_embd, &token, 1, rt->mtp_tok_embd)) return false;
    if (!p36_gpu_rms_norm_weight_rows_tensor(rt->mtp_e_norm,
                                             rt->mtp_tok_embd,
                                             e->mtp_model.map,
                                             e->mtp_model.size,
                                             mw->enorm->abs_offset,
                                             P36_N_EMBD,
                                             1,
                                             P36_RMS_EPS)) return false;
    if (!p36_gpu_rms_norm_weight_rows_tensor(rt->mtp_h_norm,
                                             h_in,
                                             e->mtp_model.map,
                                             e->mtp_model.size,
                                             mw->hnorm->abs_offset,
                                             P36_N_EMBD,
                                             1,
                                             P36_RMS_EPS)) return false;
    if (!p36_mtp_concat(rt->mtp_concat, rt->mtp_e_norm, rt->mtp_h_norm)) return false;
    if (!p36_gpu_tensor_matmul_scaled(&e->mtp_model,
                                      mw->eh_proj,
                                      rt->mtp_concat,
                                      rt->mtp_cur,
                                      P36_N_EMBD * 2u,
                                      P36_N_EMBD,
                                      1,
                                      1.0f)) return false;

    if (!p36_gpu_rms_norm_weight_rows_tensor(rt->norm,
                                             rt->mtp_cur,
                                             e->mtp_model.map,
                                             e->mtp_model.size,
                                             l->attn_norm->abs_offset,
                                             P36_N_EMBD,
                                             1,
                                             P36_RMS_EPS)) return false;
    if (!p36_forward_full_attn_vulkan_model(rt,
                                            s,
                                            &e->mtp_model,
                                            l,
                                            &rt->mtp_full,
                                            e->quality,
                                            P36_N_LAYER,
                                            pos,
                                            (uint32_t)((int32_t)pos + s->rope_delta),
                                            NULL,
                                            1,
                                            rt->norm,
                                            rt->mtp_next)) return false;
    if (!p36_gpu_add_tensor(rt->mtp_next, rt->mtp_next, rt->mtp_cur, P36_N_EMBD)) return false;
    if (!p36_gpu_rms_norm_weight_rows_tensor(rt->norm,
                                             rt->mtp_next,
                                             e->mtp_model.map,
                                             e->mtp_model.size,
                                             l->post_attention_norm->abs_offset,
                                             P36_N_EMBD,
                                             1,
                                             P36_RMS_EPS)) return false;
    if (!p36_forward_ffn_vulkan_model(rt,
                                      &e->mtp_model,
                                      l,
                                      e->mtp_expert_weights_scale,
                                      P36_N_LAYER,
                                      1,
                                      rt->norm,
                                      rt->mtp_cur,
                                      NULL,
                                      false)) return false;
    if (!p36_gpu_add_tensor(rt->mtp_cur, rt->mtp_next, rt->mtp_cur, P36_N_EMBD)) return false;
    if (!p36_gpu_rms_norm_weight_rows_tensor(rt->mtp_head,
                                             rt->mtp_cur,
                                             e->mtp_model.map,
                                             e->mtp_model.size,
                                             mw->shared_head_norm->abs_offset,
                                             P36_N_EMBD,
                                             1,
                                             P36_RMS_EPS)) return false;
    if (!need_logits) {
        /* Filling the head's KV for a row we already know (a lookup draft that
         * the verifier accepted): stop before the 508 MB output projection. */
        return true;
    }
    /* The shared projection is the target's own output tensor, so it needs the
     * target's own recipe: a Prism-rotated (ternary) output weight is only
     * consumable through the prepared q8_k activation, never as a raw float
     * row.  Mirrors p36_forward_tokens' logits branch. */
    {
        const float head_scale = p36_tensor_scalar_or(&e->model, e->weights.output_scale, 1.0f);
        bool head_ok;
        if (p36_hadamard_rotate_enabled(e->weights.output)) {
            head_ok = p36_hadamard_prepare(rt, rt->mtp_head, P36_N_EMBD, 1) &&
                      p36_gpu_tensor_matmul_q8_or_float_scaled(&e->model, e->weights.output,
                                                               rt->mtp_head, rt->had_q8,
                                                               rt->mtp_logits,
                                                               P36_N_EMBD, P36_N_VOCAB, 1,
                                                               head_scale);
        } else {
            head_ok = p36_gpu_tensor_matmul_scaled(&e->model, e->weights.output,
                                                   rt->mtp_head, rt->mtp_logits,
                                                   P36_N_EMBD, P36_N_VOCAB, 1,
                                                   head_scale);
        }
        if (!head_ok) return false;
    }
    if (e->quality && !p36_gpu_tensor_all_finite(rt->mtp_logits, P36_N_VOCAB)) return false;
    /* The row stays on the device: the drafter only needs top-2, and pulling
     * 1 MB of logits back per draft costs more than the draft itself. */
    return true;
}

static bool p36_mtp_eval_vulkan(p36_session *s,
                                int token,
                                uint32_t pos,
                                const p36_gpu_tensor *h_in) {
    return p36_mtp_forward_vulkan(s, token, pos, h_in, true);
}

/* Top-2 of the head's logits without the 1 MB readback: one device reduction,
 * then 8 bytes of ids and (only when a gate wants it) the two logit values. */
static int p36_mtp_pick(p36_session *s, float *margin) {
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    int32_t ids[2] = {-1, -1};
    if (!rt) return -1;
    if (rt->q4_mtp_fh_valid) {
        rt->q4_mtp_fh_valid = false;
        rt->q4_mtp_fh_topk_valid = false;
        if (margin) *margin = rt->q4_mtp_fh_margin;
        return rt->q4_mtp_fh_top1;
    }
    if (!rt->mtp_logits) return -1;
    if (p36_gpu_spec_verify_tops(rt->mtp_logits, rt->spec_tops, rt->mtp_logits,
                                 1u, P36_N_VOCAB) &&
        p36_gpu_tensor_read(rt->spec_tops, 0, ids, sizeof(ids)) != 0) {
        if (ids[0] < 0) return -1;
        if (margin) {
            float v0 = 0.0f, v1 = 0.0f;
            if (p36_gpu_tensor_read(rt->mtp_logits, (uint64_t)ids[0] * sizeof(float),
                                    &v0, sizeof(v0)) == 0) return -1;
            *margin = 0.0f;
            if (ids[1] >= 0) {
                if (p36_gpu_tensor_read(rt->mtp_logits, (uint64_t)ids[1] * sizeof(float),
                                        &v1, sizeof(v1)) == 0) return -1;
                *margin = v0 - v1;
            }
        }
        return ids[0];
    }
    /* Fallback for boards without the device reduction: read and sample. */
    if (p36_gpu_tensor_read(rt->mtp_logits, 0, s->mtp_logits,
                            (uint64_t)P36_N_VOCAB * sizeof(*s->mtp_logits)) == 0) return -1;
    return sample_argmax_margin(s->mtp_logits, P36_N_VOCAB, margin);
}
#endif

static bool p36_forward_token_cpu(p36_session *s, int token, uint32_t pos, bool compute_logits) {
    p36_engine *e;
    p36_cpu_runtime *rt;
    if (!s || !s->runtime) return false;
    e = s->engine;
    rt = (p36_cpu_runtime *)s->runtime;
    if (!p36_embed_token(e, token, rt->hidden)) {
        fprintf(stderr, "p36: embed failed for token=%d pos=%u\n", token, pos);
        return false;
    }
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        const p36_layer_weights *l = &e->weights.layer[il];
        p36_ref_rms_norm(rt->work0, rt->hidden, (const float *)(e->model.map + l->attn_norm->abs_offset), P36_N_EMBD, P36_RMS_EPS);
        if (l->kind == P36_LAYER_FULL_ATTN) {
            if (!p36_forward_full_attn(e, l, il, pos, rt->work0, rt->next_hidden, rt)) {
                fprintf(stderr, "p36: full attention block failed for token=%d pos=%u layer=%u\n", token, pos, il);
                return false;
            }
        } else {
            if (!p36_forward_recurrent(e, l, il, rt->work0, rt->next_hidden, rt)) {
                fprintf(stderr, "p36: recurrent block failed for token=%d pos=%u layer=%u\n", token, pos, il);
                return false;
            }
        }
        p36_directional_steering_project_rows(rt->next_hidden,
                                               e->directional_steering_dirs,
                                               il,
                                               1,
                                               e->directional_steering_attn_scale);
        if (!p36_all_finite(rt->next_hidden, P36_N_EMBD)) {
            fprintf(stderr, "p36: non-finite attn output at token=%d pos=%u layer=%u kind=%s\n",
                    token, pos, il, l->kind == P36_LAYER_FULL_ATTN ? "full" : "recurrent");
            return false;
        }
        for (uint32_t i = 0; i < P36_N_EMBD; i++) rt->next_hidden[i] += rt->hidden[i];
        p36_ref_rms_norm(rt->work0, rt->next_hidden, (const float *)(e->model.map + l->post_attention_norm->abs_offset), P36_N_EMBD, P36_RMS_EPS);
        if (!p36_forward_ffn(e, l, il, rt->work0, rt->work1, rt)) {
            fprintf(stderr, "p36: ffn block failed for token=%d pos=%u layer=%u\n", token, pos, il);
            return false;
        }
        p36_directional_steering_project_rows(rt->work1,
                                               e->directional_steering_dirs,
                                               il,
                                               1,
                                               e->directional_steering_ffn_scale);
        if (!p36_all_finite(rt->work1, P36_N_EMBD)) {
            fprintf(stderr, "p36: non-finite ffn output at token=%d pos=%u layer=%u\n", token, pos, il);
            return false;
        }
        for (uint32_t i = 0; i < P36_N_EMBD; i++) rt->hidden[i] = rt->next_hidden[i] + rt->work1[i];
        if (!p36_all_finite(rt->hidden, P36_N_EMBD)) {
            fprintf(stderr, "p36: non-finite hidden state at token=%d pos=%u layer=%u\n", token, pos, il);
            return false;
        }
    }
    p36_ref_rms_norm(rt->work0, rt->hidden, (const float *)(e->model.map + e->weights.output_norm->abs_offset), P36_N_EMBD, P36_RMS_EPS);
    if (!p36_all_finite(rt->work0, P36_N_EMBD)) {
        fprintf(stderr, "p36: non-finite output norm at token=%d pos=%u\n", token, pos);
        return false;
    }
    if (compute_logits) {
        const float *out_in = p36_hadamard_forward_rows(e->weights.output, rt->work0, rt->batch_had, P36_N_EMBD, 1u);
        if (!p36_tensor_matvec(e, e->weights.output, out_in, s->logits, rt->work1, P36_N_EMBD, P36_N_VOCAB)) {
            fprintf(stderr, "p36: output projection failed for token=%d pos=%u\n", token, pos);
            return false;
        }
        p36_scale_inplace(s->logits, P36_N_VOCAB,
                          p36_tensor_scalar_or(&e->model, e->weights.output_scale, 1.0f));
        if (!p36_all_finite(s->logits, P36_N_VOCAB)) {
            fprintf(stderr, "p36: non-finite logits at token=%d pos=%u\n", token, pos);
            return false;
        }
        s->logits_host_valid = true;
        s->gpu_top2_valid = false;
        s->spec_bonus_valid = false;
    }
    return true;
}
