#ifndef P36_NO_GPU
static void p36_mtp_timing_report(uint32_t pos, const char *exit_reason,
                                  int verify_n, int commit_n, int n_draft,
                                  double c0, double c_fwd, double c_draft,
                                  double c_snap, double c_verify, double c_commit,
                                  uint64_t r0, uint64_t f0) {
    fprintf(stderr,
            "p36: mtp cycle pos=%u %-12s verify_n=%d commit_n=%d drafts=%d "
            "fwd=%.2f draft=%.2f snap=%.2f verify=%.2f commit=%.2f total=%.2f ms "
            "read_kb=%.0f drains=%" PRIu64 "\n",
            pos, exit_reason ? exit_reason : "-", verify_n, commit_n, n_draft,
            (c_fwd - c0) * 1000.0, (c_draft - c_fwd) * 1000.0,
            (c_snap - c_draft) * 1000.0, (c_verify - c_snap) * 1000.0,
            (c_commit - c_verify) * 1000.0, (c_commit - c0) * 1000.0,
            (double)(p36_gpu_read_bytes() - r0) / 1024.0,
            p36_gpu_read_flushes() - f0);
}

/* Shared speculative commit: verify[] has just been forwarded as one batch
 * from start_pos, with row_tops[i] the argmax predicted after verify[i].
 * Accepts the longest prefix the target agrees with, leaves the KV frontier
 * and s->logits consistent with that prefix, and pushes it into the
 * checkpoint.  Both draft sources (MTP head, prompt lookup) end here so the
 * accept/rollback numerics exist once.  Returns 1 + commit_n, or -1. */
static int p36_spec_commit_tokens(p36_session *s, const int *verify, int verify_n,
                                  uint32_t start_pos, const int *row_tops,
                                  int eos_token, int *accepted,
                                  char *err, size_t errlen) {
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    int commit_n = 1;
    if (!rt) return -1;

    for (int i = 1; i < verify_n; i++) {
        if (row_tops[i - 1] != verify[i]) break;
        commit_n++;
    }
    for (int i = 0; i < commit_n; i++) {
        if (verify[i] == eos_token) {
            commit_n = i + 1;
            break;
        }
    }

    if (commit_n == verify_n) {
        /* Full accept: the verify pass already ran every committed token's
         * forward and left the last row's logits in s->logits; adopting its
         * KV/recurrent frontier makes the replay free. */
        if (!p36_vulkan_update_last_h(rt, (uint32_t)verify_n - 1u)) {
            if (err && errlen)
                snprintf(err, errlen, "spec frontier adopt failed at pos %u", start_pos);
            p36_session_invalidate(s);
            return -1;
        }
    } else {
        s->spec_tail_start = start_pos;
        if (!p36_vulkan_spec_commit_partial(s, (uint32_t)commit_n)) {
            if (!p36_vulkan_spec_frontier_restore(rt)) {
                if (err && errlen)
                    snprintf(err, errlen, "spec rollback failed at pos %u", start_pos);
                p36_session_invalidate(s);
                return -1;
            }
            if (rt->mflashkv) p36_mflashkv_truncate(rt->mflashkv, start_pos);
            /* Replay the accepted prefix as one batch; refreshes s->logits
             * and last_h from the last accepted row. */
            bool replay;
            p36_gpu_set_micro_batch(true);
            replay = p36_forward_tokens_vulkan(s, verify, (uint32_t)commit_n, start_pos, true);
            p36_gpu_set_micro_batch(false);
            if (!replay) {
                if (err && errlen)
                    snprintf(err, errlen, "spec accepted-prefix replay failed at pos %u", start_pos);
                p36_session_invalidate(s);
                return -1;
            }
        }
    }

    for (int i = 0; i < commit_n; i++) {
        accepted[1 + i] = verify[i];
        p36_tokens_push(&s->checkpoint, verify[i]);
    }
    s->checkpoint_valid = true;
    p36_mtp_stats_add(verify_n, commit_n, commit_n == verify_n);
    return 1 + commit_n;
}

/* Commit an already-verified prefix of length `commit_n` (1 <= commit_n <= verify_n)
 * for the one-forward cycle: verify[0] is the pending token, so the accepted count
 * is also the number of tokens handed back.  Handles full accept (frontier adopt),
 * partial accept (fast GDN/QSA partial replay or full rollback+replay), checkpoint
 * update, speculative telemetry, and Qwen4/lookup MTP KV refresh. */
static int p36_spec_commit_pending_n(p36_session *s, const int *verify, int verify_n,
                                     int commit_n, uint32_t start_pos,
                                     int *accepted, int head_covered, int n_lookup,
                                     char *err, size_t errlen) {
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    if (!rt || commit_n < 1 || commit_n > verify_n) return -1;
    if (commit_n == verify_n) {
        /* Every row was committed: the verify pass already ran each token's
         * forward, so adopting its frontier and logits is free. */
        if (!p36_vulkan_update_last_h(rt, (uint32_t)verify_n - 1u)) {
            if (err && errlen)
                snprintf(err, errlen, "spec frontier adopt failed at pos %u", start_pos);
            p36_session_invalidate(s);
            return -1;
        }
    } else {
        s->spec_tail_start = start_pos;
        if (!p36_vulkan_spec_commit_partial(s, (uint32_t)commit_n)) {
            if (!p36_vulkan_spec_frontier_restore(rt)) {
                if (err && errlen)
                    snprintf(err, errlen, "spec rollback failed at pos %u", start_pos);
                p36_session_invalidate(s);
                return -1;
            }
            if (rt->mflashkv) p36_mflashkv_truncate(rt->mflashkv, start_pos);
            bool replay;
            p36_gpu_set_micro_batch(true);
            replay = p36_forward_tokens_vulkan(s, verify, (uint32_t)commit_n, start_pos, true);
            p36_gpu_set_micro_batch(false);
            if (!replay) {
                if (err && errlen)
                    snprintf(err, errlen, "spec accepted-prefix replay failed at pos %u", start_pos);
                p36_session_invalidate(s);
                return -1;
            }
        }
    }
    for (int i = 0; i < commit_n; i++) {
        accepted[i] = verify[i];
        p36_tokens_push(&s->checkpoint, verify[i]);
    }
    s->checkpoint_valid = true;
    p36_mtp_stats_add(verify_n, commit_n, commit_n == verify_n);
    if (g_p36_qwen4.mtp_bcq_ready && rt->mtp_enabled) {
        if (rt->qsa_kraw_tail[P36_N_LAYER] && rt->qsa_spec_kraw_tail[P36_N_LAYER]) {
            (void)p36_gpu_tensor_copy(rt->qsa_kraw_tail[P36_N_LAYER], 0,
                                      rt->qsa_spec_kraw_tail[P36_N_LAYER], 0,
                                      4u * 128u * sizeof(float));
        }
        /* Refresh MTP KV slots [start_pos+1 .. start_pos+commit_n-1] using target's exact
         * 4-stream HC residuals rt->q4_x[0 .. commit_n-2] (1 batched MTP slice, ~0.35 ms,
         * 0 lm_head) so MTP KV & QSA never drift from target hidden states. */
        const char *ref_env = getenv("P36_MTP_REFRESH");
        if (commit_n > 1 && (!ref_env || ref_env[0] != '0')) {
            p36_gpu_tensor *h_slice = p36_gpu_tensor_view(
                rt->q4_x, 0, (uint64_t)(commit_n - 1) * P36_Q4_HC * P36_N_EMBD * sizeof(float));
            bool ok = h_slice && p36_qwen4_mtp_forward_slice(
                s, verify + 1, h_slice, start_pos + 1u, (uint32_t)(commit_n - 1), false, true, NULL, 0u, NULL);
            p36_gpu_tensor_free(h_slice);
            (void)ok;
        }
    } else if (n_lookup > 0 && commit_n > head_covered) {
        /* Lookup rows were committed without a head forward; fill the head's
         * KV for them (no output projection needed) so the next cycle's drafts
         * attend over the whole accepted prefix. */
        for (int i = head_covered; i < commit_n; i++) {
            p36_gpu_tensor *row_h = p36_vulkan_row(rt->next_hidden,
                                                   (uint32_t)(i - 1), P36_N_EMBD);
            bool ok = row_h && p36_mtp_forward_vulkan(s, verify[i],
                                                      start_pos + (uint32_t)i,
                                                      row_h, false);
            p36_gpu_tensor_free(row_h);
            if (!ok) break;
        }
    }
    return commit_n;
}

/* Greedy acceptance: the longest prefix the target's argmax agrees with, cut after an EOS.
 * Shared by the one-forward cycle and the last pipeline stage (pooled MTP). */
static int p36_spec_greedy_commit_n(const int *verify, int verify_n, const int *row_tops,
                                    int eos_token) {
    int commit_n = 1;
    for (int i = 1; i < verify_n; i++) {
        if (row_tops[i - 1] != verify[i]) break;
        commit_n++;
    }
    for (int i = 0; i < commit_n; i++) {
        if (verify[i] == eos_token) {
            commit_n = i + 1;
            break;
        }
    }
    return commit_n;
}

/* Commit for the one-forward cycle (greedy): verify[0] is the pending token,
 * and row_tops[i] is the target's argmax after verify[i]. */
static int p36_spec_commit_pending(p36_session *s, const int *verify, int verify_n,
                                   uint32_t start_pos, const int *row_tops,
                                   int eos_token, int *accepted,
                                   int head_covered, int n_lookup,
                                   char *err, size_t errlen) {
    const int commit_n = p36_spec_greedy_commit_n(verify, verify_n, row_tops, eos_token);
    return p36_spec_commit_pending_n(s, verify, verify_n, commit_n, start_pos,
                                     accepted, head_covered, n_lookup, err, errlen);
}

typedef struct {
    p36_gpu_penalty_entry *entries;
    uint32_t n;
    uint32_t cap;
    bool active;
    bool pen_active;
    float repeat_penalty;
    float presence_penalty;
    float frequency_penalty;
    int first_repeat_row;
} p36_spec_pen_table;

static bool p36_spec_pen_reserve(p36_spec_pen_table *pt, uint32_t need) {
    if (need <= pt->cap) return true;
    uint32_t cap = pt->cap ? pt->cap * 2u : 64u;
    while (cap < need) cap *= 2u;
    p36_gpu_penalty_entry *ne = realloc(pt->entries, (size_t)cap * sizeof(*ne));
    if (!ne) return false;
    pt->entries = ne;
    pt->cap = cap;
    return true;
}

static int32_t p36_spec_pen_get_or_add(p36_session *s, p36_spec_pen_table *pt, uint32_t id) {
    if (id >= P36_N_VOCAB) return -1;
    int32_t idx = s->spec_pen_map[id];
    if (idx >= 0) return idx;
    if (!p36_spec_pen_reserve(pt, pt->n + 1u)) return -1;
    idx = (int32_t)pt->n++;
    pt->entries[idx].id = id;
    pt->entries[idx].base_count = 0u;
    pt->entries[idx].bias_val = 0.0f;
    pt->entries[idx].verify_mask = 0u;
    s->spec_pen_map[id] = idx;
    return idx;
}

static bool p36_spec_pen_init(p36_session *s, const p36_spec_params *sp,
                              p36_spec_pen_table *pt) {
    memset(pt, 0, sizeof(*pt));
    if (!sp) return true;
    pt->repeat_penalty = sp->repeat_penalty > 0.0f ? sp->repeat_penalty : 1.0f;
    pt->presence_penalty = sp->presence_penalty;
    pt->frequency_penalty = sp->frequency_penalty;
    pt->first_repeat_row = P36_MTP_MAX_DRAFT;
    pt->pen_active = (pt->presence_penalty != 0.0f ||
                      pt->frequency_penalty != 0.0f ||
                      pt->repeat_penalty != 1.0f);
    const int n_bias = (sp->bias && sp->bias->n > 0) ? sp->bias->n : 0;
    if (!pt->pen_active && n_bias <= 0) return true;
    pt->active = true;

    if (!s->spec_pen_map) {
        s->spec_pen_map = malloc((size_t)P36_N_VOCAB * sizeof(*s->spec_pen_map));
        if (!s->spec_pen_map) return false;
        memset(s->spec_pen_map, 0xff, (size_t)P36_N_VOCAB * sizeof(*s->spec_pen_map));
    }
    const uint32_t est = (uint32_t)(pt->pen_active && sp->n_history > 0 ? sp->n_history : 0) +
                         (uint32_t)n_bias + (uint32_t)P36_MTP_MAX_DRAFT;
    if (est > 0u && !p36_spec_pen_reserve(pt, est < 64u ? 64u : est)) return false;

    if (pt->pen_active && sp->history && sp->n_history > 0) {
        for (int i = 0; i < sp->n_history; i++) {
            int tok = sp->history[i];
            if (tok < 0 || (uint32_t)tok >= P36_N_VOCAB) continue;
            int32_t idx = p36_spec_pen_get_or_add(s, pt, (uint32_t)tok);
            if (idx < 0) return false;
            if (++pt->entries[idx].base_count > 1u) pt->first_repeat_row = 0;
        }
    }
    for (int i = 0; i < n_bias; i++) {
        int id = sp->bias->ids[i];
        if (id < 0 || (uint32_t)id >= P36_N_VOCAB) continue;
        int32_t idx = p36_spec_pen_get_or_add(s, pt, (uint32_t)id);
        if (idx < 0) return false;
        pt->entries[idx].bias_val += sp->bias->vals[i];
    }
    return true;
}

static bool p36_spec_pen_finalize_verify(p36_session *s, p36_spec_pen_table *pt,
                                         const int *verify, int verify_n) {
    if (!pt->active || !pt->pen_active) return true;
    for (int j = 0; j < verify_n; j++) {
        int tok = verify[j];
        if (tok < 0 || (uint32_t)tok >= P36_N_VOCAB) continue;
        int32_t idx = p36_spec_pen_get_or_add(s, pt, (uint32_t)tok);
        if (idx < 0) return false;
        const uint32_t bit = 1u << (uint32_t)j;
        if (j < pt->first_repeat_row &&
            (pt->entries[idx].base_count || (pt->entries[idx].verify_mask & (bit - 1u))))
            pt->first_repeat_row = j;
        pt->entries[idx].verify_mask |= bit;
    }
    return true;
}

static void p36_spec_pen_cleanup(p36_session *s, p36_spec_pen_table *pt) {
    if (s && s->spec_pen_map && pt->entries) {
        for (uint32_t i = 0; i < pt->n; i++) {
            s->spec_pen_map[pt->entries[i].id] = -1;
        }
    }
    free(pt->entries);
    memset(pt, 0, sizeof(*pt));
}

static void p36_spec_pack_choose_params(const p36_spec_pen_table *pt, int top_k,
                                        float top_p, float min_p,
                                        bool *out_use_pack,
                                        float *out_cut_scaled,
                                        bool *out_need_full_sum) {
    if (top_p <= 0.0f || top_p > 1.0f) top_p = 1.0f;
    if (min_p < 0.0f) min_p = 0.0f;
    float reject_minp = P36_NEG_INF;
    bool have_minp = p36_spec_retreat_minp_cutoff(min_p, &reject_minp);

    if (top_k <= 0 && top_p >= 1.0f) {
        if (min_p > 1.0f) {
            *out_use_pack = true;
            *out_cut_scaled = -1.0f;
            *out_need_full_sum = false;
            return;
        }
        if (have_minp) {
            *out_use_pack = true;
            *out_cut_scaled = reject_minp;
            *out_need_full_sum = false;
            return;
        }
        /* Pure temperature sampling over all V tokens (min_p == 0, top_p == 1, top_k == 0):
         * every token has positive probability, so fall back to host row read. */
        *out_use_pack = false;
        *out_cut_scaled = P36_NEG_INF;
        *out_need_full_sum = false;
        return;
    }

    if (top_k <= 0 && top_p < 1.0f) {
        *out_use_pack = true;
        *out_cut_scaled = have_minp ? reject_minp : -9.21034f; /* log(1e-4) */
        *out_need_full_sum = true;
        return;
    }

    /* top_k > 0 */
    *out_use_pack = true;
    *out_need_full_sum = false;
    if (top_p >= 1.0f && have_minp) {
        /* Leave room for the missing mass in the normalized min-p test.
         * c = min_p / (1 + k * min_p) gives c * (1 + k * c) < min_p.
         * The decoder still checks the actual rounded interval. */
        const int k = top_k < 1024 ? top_k : 1024;
        *out_cut_scaled = reject_minp - log1pf((float)k * min_p);
    } else if (!(pt && pt->active) && top_k <= 64 && top_p <= 0.95f) {
        /* Leave penalties and biases on the wider cut. A single cut
         * bounds the omitted weight by ~0.0064 at k=64. */
        *out_cut_scaled = -9.21034f; /* log(1e-4) */
    } else {
        *out_cut_scaled = p36_spec_wide_cut;
    }
}

static void p36_session_set_spec_bonus(p36_session *s, int token,
                                       const p36_spec_params *sp,
                                       const int *verify, int commit_n) {
    if (!s || token < 0 || !sp) return;
    const int n_hist = (sp->history && sp->n_history > 0) ? sp->n_history : 0;
    const int n_bias = (sp->bias && sp->bias->n > 0) ? sp->bias->n : 0;
    s->spec_bonus_token = token;
    s->spec_bonus_temp = sp->temperature;
    s->spec_bonus_top_k = sp->top_k;
    s->spec_bonus_top_p = sp->top_p;
    s->spec_bonus_min_p = sp->min_p;
    s->spec_bonus_presence = sp->presence_penalty;
    s->spec_bonus_frequency = sp->frequency_penalty;
    s->spec_bonus_repeat = sp->repeat_penalty > 0.0f ? sp->repeat_penalty : 1.0f;
    s->spec_bonus_n_history = n_hist + commit_n;
    s->spec_bonus_last_hist = commit_n > 0 ? verify[commit_n - 1] :
        (n_hist > 0 ? sp->history[n_hist - 1] : -1);
    s->spec_bonus_n_bias = n_bias;
    s->spec_bonus_bias_ids = n_bias > 0 ? sp->bias->ids : NULL;
    s->spec_bonus_bias_vals = n_bias > 0 ? sp->bias->vals : NULL;
    s->spec_bonus_valid = true;
}

/* Pick a draft token (and its sparse distribution `out_dist` when stochastic)
 * from the MTP head output, applying penalties (history + verify[0..verify_n-1])
 * and logit_bias when active. */
static int p36_mtp_pick_spec(p36_session *s,
                             const p36_spec_params *sp,
                             p36_spec_pen_table *pt,
                             const int *verify, int verify_n,
                             bool stochastic,
                             float *margin,
                             p36_spec_dist *out_dist) {
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    if (!rt) return -1;

    /* Fast path: FlashHead returned top-32 draft candidates. */
    if (rt->q4_mtp_fh_topk_valid) {
        rt->q4_mtp_fh_topk_valid = false;
        int n = rt->q4_mtp_fh_topk_n;
        if (n <= 0) return -1;
        if (n > (int)P36_GPU_FH_TOPK) n = (int)P36_GPU_FH_TOPK;

        p36_sample_candidate cands[P36_GPU_FH_TOPK];
        for (int i = 0; i < n; i++) {
            int id = rt->q4_mtp_fh_topk_ids[i];
            float l = rt->q4_mtp_fh_topk_vals[i];
            if (pt && pt->active && id >= 0 && (uint32_t)id < P36_N_VOCAB) {
                int32_t idx = s->spec_pen_map[id];
                uint32_t cnt = (idx >= 0 && pt->pen_active) ? pt->entries[idx].base_count : 0u;
                if (pt->pen_active) {
                    for (int j = 0; j < verify_n; j++) {
                        if (verify[j] == id) cnt++;
                    }
                    if (cnt > 0u) {
                        if (pt->repeat_penalty != 1.0f) {
                            l = l > 0.0f ? (l / pt->repeat_penalty) : (l * pt->repeat_penalty);
                        }
                        l -= pt->presence_penalty;
                        if (pt->frequency_penalty != 0.0f) {
                            l -= (float)cnt * pt->frequency_penalty;
                        }
                    }
                }
                if (idx >= 0) l += pt->entries[idx].bias_val;
            }
            cands[i].id = id;
            cands[i].logit = l;
            cands[i].prob = 0.0f;
        }
        if (pt && pt->active) {
            qsort(cands, (size_t)n, sizeof(*cands), p36_spec_cand_cmp_desc);
        }
        if (margin) {
            *margin = (n >= 2) ? (cands[0].logit - cands[1].logit) : 0.0f;
        }
        if (!stochastic) return cands[0].id;

        int ids[P36_GPU_FH_TOPK];
        float vals[P36_GPU_FH_TOPK];
        for (int i = 0; i < n; i++) { ids[i] = cands[i].id; vals[i] = cands[i].logit; }
        if (!p36_spec_dist_from_sorted_cands(out_dist, ids, vals, n,
                                             sp->temperature, sp->top_k,
                                             sp->top_p, sp->min_p)) {
            return -1;
        }
        int tok = p36_spec_dist_sample(out_dist, sp->rng);
        p36_spec_dist_sort_by_id(out_dist);
        return tok;
    }

    if (!rt->mtp_logits) return -1;

    /* Full lm_head MTP path (GGUF MTP or P36_FH_DISABLE=1): apply penalties/bias
     * in place to rt->mtp_logits (scratch buffer overwritten each draft step). */
    bool gpu_pen_applied = false;
    if (pt && pt->active) {
        /* Temporarily fold verify[0..verify_n-1] into base_count for 1-row apply. */
        uint32_t orig_n = pt->n;
        int added_verify[P36_MTP_MAX_DRAFT];
        int n_added_v = 0;
        if (pt->pen_active) {
            for (int j = 0; j < verify_n; j++) {
                int tok = verify[j];
                if (tok < 0 || (uint32_t)tok >= P36_N_VOCAB) continue;
                int32_t idx = p36_spec_pen_get_or_add(s, pt, (uint32_t)tok);
                if (idx >= 0) {
                    pt->entries[idx].base_count++;
                    added_verify[n_added_v++] = idx;
                }
            }
        }
        if (pt->n > 0u &&
            p36_gpu_logits_penalize_upload(pt->entries, pt->n) &&
            p36_gpu_logits_penalize_rows_apply(rt->mtp_logits, 1u, P36_N_VOCAB, pt->n,
                                               pt->repeat_penalty, pt->presence_penalty,
                                               pt->frequency_penalty, pt->pen_active)) {
            gpu_pen_applied = true;
        }
        /* Restore base_count and drop any temporary entries added for verify[]. */
        for (int k = n_added_v - 1; k >= 0; k--) {
            pt->entries[added_verify[k]].base_count--;
        }
        while (pt->n > orig_n) {
            pt->n--;
            s->spec_pen_map[pt->entries[pt->n].id] = -1;
        }
    }

    if (!stochastic) {
        if (gpu_pen_applied || !(pt && pt->active)) {
            int32_t ids[2] = {-1, -1};
            if (p36_gpu_spec_verify_tops(NULL, rt->spec_tops, rt->mtp_logits,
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
        }
        if (p36_gpu_tensor_read(rt->mtp_logits, 0, s->mtp_logits,
                                (uint64_t)P36_N_VOCAB * sizeof(*s->mtp_logits)) == 0) return -1;
        if ((pt && pt->active) && !gpu_pen_applied) {
            /* CPU fallback apply penalties+bias directly onto scratch s->mtp_logits. */
            int total_hist = (sp->history && sp->n_history > 0 ? sp->n_history : 0) + verify_n;
            int *htmp = total_hist > 0 ? xmalloc((size_t)total_hist * sizeof(*htmp)) : NULL;
            int nh = 0;
            if (sp->history && sp->n_history > 0) {
                memcpy(htmp, sp->history, (size_t)sp->n_history * sizeof(*htmp));
                nh = sp->n_history;
            }
            for (int j = 0; j < verify_n; j++) htmp[nh++] = verify[j];
            uint64_t dummy_rng = 1;
            int tok = p36_sample_logits_penalized(
                s->mtp_logits, P36_N_VOCAB, 0.0f, 0, 1.0f, 0.0f,
                htmp, nh, pt->presence_penalty, pt->frequency_penalty,
                pt->repeat_penalty, sp->bias, &dummy_rng, s->sample_probs);
            free(htmp);
            if (margin) *margin = 0.0f;
            return tok;
        }
        return sample_argmax_margin(s->mtp_logits, P36_N_VOCAB, margin);
    }

    /* Stochastic full-vocab MTP draft: GPU pack -> exact draft distribution. */
    bool use_pack = false, need_full_sum = false;
    float cut_scaled = P36_NEG_INF;
    p36_spec_pack_choose_params(pt, sp->top_k, sp->top_p, sp->min_p,
                                &use_pack, &cut_scaled, &need_full_sum);
    bool got_dist = false;
    if (use_pack && rt->spec_pack && (gpu_pen_applied || !(pt && pt->active))) {
        if (p36_gpu_spec_logits_pack(rt->spec_pack, rt->mtp_logits, 1u, P36_N_VOCAB,
                                     sp->temperature, cut_scaled, need_full_sum)) {
            uint32_t pack_buf[P36_GPU_SPEC_PACK_WORDS(1u)];
            if (p36_gpu_tensor_read(rt->spec_pack, 0, pack_buf, sizeof(pack_buf))) {
                got_dist = p36_spec_dist_from_packed(
                    out_dist, pack_buf, 0u, 1u, P36_GPU_SPEC_PACK_CAP, P36_N_VOCAB,
                    sp->temperature, sp->top_k, sp->top_p, sp->min_p,
                    cut_scaled, need_full_sum);
            }
        }
    }
    if (!got_dist) {
        if (p36_gpu_tensor_read(rt->mtp_logits, 0, s->mtp_logits,
                                (uint64_t)P36_N_VOCAB * sizeof(*s->mtp_logits)) == 0) return -1;
        if ((pt && pt->active) && !gpu_pen_applied) {
            int total_hist = (sp->history && sp->n_history > 0 ? sp->n_history : 0) + verify_n;
            int *htmp = total_hist > 0 ? xmalloc((size_t)total_hist * sizeof(*htmp)) : NULL;
            int nh = 0;
            if (sp->history && sp->n_history > 0) {
                memcpy(htmp, sp->history, (size_t)sp->n_history * sizeof(*htmp));
                nh = sp->n_history;
            }
            for (int j = 0; j < verify_n; j++) htmp[nh++] = verify[j];
            got_dist = p36_spec_dist_from_full_logits(
                out_dist, s->mtp_logits, P36_N_VOCAB,
                sp->temperature, sp->top_k, sp->top_p, sp->min_p,
                htmp, nh, pt->presence_penalty, pt->frequency_penalty,
                pt->repeat_penalty, sp->bias, s->sample_probs);
            free(htmp);
        } else {
            got_dist = p36_spec_dist_from_full_logits(
                out_dist, s->mtp_logits, P36_N_VOCAB,
                sp->temperature, sp->top_k, sp->top_p, sp->min_p,
                NULL, 0, 0.0f, 0.0f, 1.0f, NULL, s->sample_probs);
        }
    }
    if (!got_dist) return -1;
    if (margin) {
        /* The draft gate (--mtp-margin) wants the raw top-1 minus top-2 logit gap, as the
         * FlashHead and greedy paths give it: p ~ exp(l / T), so the gap is T * ln(p1 / p2).
         * Left at 0 here, the gate refused every sampled draft on packs without FlashHead. */
        float p1 = 0.0f, p2 = 0.0f;
        for (int i = 0; i < out_dist->n; i++) {
            const float p = out_dist->probs[i];
            if (p > p1) { p2 = p1; p1 = p; }
            else if (p > p2) p2 = p;
        }
        *margin = p2 > 0.0f ? sp->temperature * logf(p1 / p2) : FLT_MAX;
    }
    int tok = p36_spec_dist_sample(out_dist, sp->rng);
    p36_spec_dist_sort_by_id(out_dist);
    return tok;
}

/* Host fallback: read raw row `row` from rt->spec_logits and build its exact
 * target distribution with penalties (history + verify[0..row]) and bias. */
static bool p36_spec_target_row_cpu_fallback(p36_session *s,
                                             uint32_t row,
                                             const int *verify,
                                             const p36_spec_params *sp,
                                             const p36_spec_pen_table *pt,
                                             p36_spec_dist *out) {
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    if (!p36_gpu_tensor_read(rt->spec_logits,
                             (uint64_t)row * P36_N_VOCAB * sizeof(*s->logits),
                             s->logits,
                             (uint64_t)P36_N_VOCAB * sizeof(*s->logits))) return false;
    s->logits_host_valid = false;
    int nh = (pt && pt->pen_active && sp->history && sp->n_history > 0) ? sp->n_history : 0;
    int total = (pt && pt->pen_active) ? (nh + (int)row + 1) : 0;
    int *htmp = total > 0 ? xmalloc((size_t)total * sizeof(*htmp)) : NULL;
    if (total > 0) {
        if (nh > 0) memcpy(htmp, sp->history, (size_t)nh * sizeof(*htmp));
        for (uint32_t j = 0; j <= row; j++) htmp[nh + (int)j] = verify[j];
    }
    bool ok = p36_spec_dist_from_full_logits(
        out, s->logits, P36_N_VOCAB,
        sp->temperature, sp->top_k, sp->top_p, sp->min_p,
        htmp, total,
        pt ? pt->presence_penalty : 0.0f,
        pt ? pt->frequency_penalty : 0.0f,
        pt ? pt->repeat_penalty : 1.0f,
        sp->bias, s->sample_probs);
    free(htmp);
    return ok;
}

static bool q4pool_rewind_tail(p36_session *s, int pos);   /* core_qwen4_pool.inc (pooled MTP) */
static bool p36_vulkan_verify_suffix_spec_post(p36_session *s, const int *verify, int verify_n,
                                               int eos_token, const p36_spec_params *sp,
                                               const p36_spec_pen_table *pt,
                                               const p36_spec_dist *draft_dists, bool stochastic,
                                               bool pen_uploaded, int *out_commit_n,
                                               int *out_bonus, bool *out_have_bonus);

/* Target verification supporting GPU-side penalties/logit_bias and exact
 * stochastic rejection + residual sampling.  Always leaves rt->spec_logits
 * and rt->logits containing exact RAW (unpenalized, unbiased) logits. */
static bool p36_vulkan_verify_suffix_spec(p36_session *s,
                                          const int *verify,
                                          int verify_n,
                                          uint32_t start_pos,
                                          int eos_token,
                                          const p36_spec_params *sp,
                                          const p36_spec_pen_table *pt,
                                          const p36_spec_dist *draft_dists,
                                          bool stochastic,
                                          int *out_commit_n,
                                          int *out_bonus,
                                          bool *out_have_bonus) {
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    if (!rt || !rt->spec_logits || !rt->spec_tops || verify_n <= 0 ||
        verify_n > P36_MTP_MAX_DRAFT) return false;

    bool pen_uploaded = false;
    if (pt && pt->active && pt->n > 0u) {
        pen_uploaded = p36_gpu_logits_penalize_upload(pt->entries, pt->n) != 0;
    }

    if (!p36_vulkan_verify_suffix_forward(s, verify, (uint32_t)verify_n, start_pos))
        return false;
    return p36_vulkan_verify_suffix_spec_post(s, verify, verify_n, eos_token, sp, pt, draft_dists,
                                              stochastic, pen_uploaded, out_commit_n, out_bonus,
                                              out_have_bonus);
}

/* The part of p36_vulkan_verify_suffix_spec after the target forward: rt->spec_logits holds the
 * verify rows.  Pooled MTP: the last pipeline stage runs its verify forward through the stage API and
 * then this, so the acceptance code exists once. */
static bool p36_vulkan_verify_suffix_spec_post(p36_session *s,
                                               const int *verify,
                                               int verify_n,
                                               int eos_token,
                                               const p36_spec_params *sp,
                                               const p36_spec_pen_table *pt,
                                               const p36_spec_dist *draft_dists,
                                               bool stochastic,
                                               bool pen_uploaded,
                                               int *out_commit_n,
                                               int *out_bonus,
                                               bool *out_have_bonus) {
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    const uint64_t row_bytes = (uint64_t)P36_N_VOCAB * sizeof(float);
    if (!rt || !rt->spec_logits || !rt->spec_tops || verify_n <= 0 ||
        verify_n > P36_MTP_MAX_DRAFT) return false;

    bool pen_applied = false;
    /* The CPU subtracts frequency once per occurrence. The GPU multiplies
     * by the count, which can turn a near tie into a tie. From the first
     * repeat on, build the sampled target from the raw row. The draft still
     * uses its actual proposal distribution for rejection sampling. */
    const int pack_until = stochastic && pt && pt->frequency_penalty != 0.0f
                         ? pt->first_repeat_row : verify_n;
    if (pack_until > 0 && pt && pt->active && pt->n > 0u && pen_uploaded) {
        pen_applied = p36_gpu_logits_penalize_rows_apply(
            rt->spec_logits, (uint32_t)verify_n, P36_N_VOCAB, pt->n,
            pt->repeat_penalty, pt->presence_penalty, pt->frequency_penalty,
            pt->pen_active) != 0;
    }

    *out_commit_n = 1;
    *out_bonus = -1;
    *out_have_bonus = false;

    if (!stochastic) {
        /* Greedy with penalties and/or logit_bias. */
        int32_t tops[2 * P36_MTP_MAX_DRAFT];
        bool gpu_ok = false;
        if (pen_applied || !(pt && pt->active)) {
            gpu_ok = p36_gpu_spec_verify_tops(NULL, rt->spec_tops, rt->spec_logits,
                                              (uint32_t)verify_n, P36_N_VOCAB) != 0;
        }
        if (pen_applied) {
            if (!p36_gpu_logits_penalize_rows_restore(rt->spec_logits, (uint32_t)verify_n,
                                                      P36_N_VOCAB, pt->n)) return false;
        }
        if (!p36_gpu_tensor_copy(rt->logits, 0, rt->spec_logits,
                                 (uint64_t)(verify_n - 1) * row_bytes, row_bytes)) return false;
        s->gpu_top2_valid = false;
        s->spec_tail_tops_raw = false;
        s->logits_host_valid = false;
        s->spec_bonus_valid = false;

        if (gpu_ok &&
            p36_gpu_tensor_read(rt->spec_tops, 0, tops,
                                (uint64_t)verify_n * 2u * sizeof(int32_t))) {
            int commit_n = 1;
            for (int i = 1; i < verify_n; i++) {
                if (tops[2 * (i - 1)] != verify[i]) break;
                commit_n++;
            }
            for (int i = 0; i < commit_n; i++) {
                if (verify[i] == eos_token) {
                    commit_n = i + 1;
                    break;
                }
            }
            *out_commit_n = commit_n;
            if (verify[commit_n - 1] != eos_token && tops[2 * (commit_n - 1)] >= 0) {
                *out_bonus = tops[2 * (commit_n - 1)];
                *out_have_bonus = true;
            }
            return true;
        }
        /* CPU fallback when GPU argmax or GPU penalty apply is unavailable. */
        int row_tops[P36_MTP_MAX_DRAFT];
        p36_spec_dist pd = {0};
        for (int r = 0; r < verify_n; r++) {
            if (!p36_spec_target_row_cpu_fallback(s, (uint32_t)r, verify, sp, pt, &pd)) {
                p36_spec_dist_free(&pd);
                return false;
            }
            row_tops[r] = pd.top1_id;
        }
        p36_spec_dist_free(&pd);
        int commit_n = 1;
        for (int i = 1; i < verify_n; i++) {
            if (row_tops[i - 1] != verify[i]) break;
            commit_n++;
        }
        for (int i = 0; i < commit_n; i++) {
            if (verify[i] == eos_token) { commit_n = i + 1; break; }
        }
        *out_commit_n = commit_n;
        if (verify[commit_n - 1] != eos_token && row_tops[commit_n - 1] >= 0) {
            *out_bonus = row_tops[commit_n - 1];
            *out_have_bonus = true;
        }
        return true;
    }

    /* Stochastic verification: GPU multi-row candidate pack -> exact rejection + residual. */
    bool use_pack = false, need_full_sum = false;
    float cut_scaled = P36_NEG_INF;
    p36_spec_pack_choose_params(pt, sp->top_k, sp->top_p, sp->min_p,
                                &use_pack, &cut_scaled, &need_full_sum);
    bool pack_dispatched = false;
    if (use_pack && rt->spec_pack && (pen_applied || !(pt && pt->active))) {
        pack_dispatched = p36_gpu_spec_logits_pack(
            rt->spec_pack, rt->spec_logits, (uint32_t)verify_n, P36_N_VOCAB,
            sp->temperature, cut_scaled, need_full_sum) != 0;
    }
    if (pen_applied) {
        if (!p36_gpu_logits_penalize_rows_restore(rt->spec_logits, (uint32_t)verify_n,
                                                  P36_N_VOCAB, pt->n)) return false;
    }
    if (!p36_gpu_tensor_copy(rt->logits, 0, rt->spec_logits,
                             (uint64_t)(verify_n - 1) * row_bytes, row_bytes)) return false;
    s->gpu_top2_valid = false;
    s->spec_tail_tops_raw = false;
    s->logits_host_valid = false;
    s->spec_bonus_valid = false;

    uint32_t *pack_u = NULL;
    if (pack_dispatched) {
        const uint64_t pbytes = P36_GPU_SPEC_PACK_BYTES((uint32_t)verify_n);
        pack_u = xmalloc((size_t)pbytes);
        if (!p36_gpu_tensor_read(rt->spec_pack, 0, pack_u, pbytes)) {
            free(pack_u);
            pack_u = NULL;
        }
    }

    p36_spec_dist p_row = {0};
    int commit_n = 1;
    bool rejected = false;
    for (int i = 0; i + 1 < verify_n; i++) {
        if (verify[i] == eos_token) break;
        bool got_p = false;
        if (pack_u && i < pack_until) {
            got_p = p36_spec_dist_from_packed(
                &p_row, pack_u, (uint32_t)i, (uint32_t)verify_n,
                P36_GPU_SPEC_PACK_CAP, P36_N_VOCAB,
                sp->temperature, sp->top_k, sp->top_p, sp->min_p,
                cut_scaled, need_full_sum);
        }
        if (!got_p) {
            if (!p36_spec_target_row_cpu_fallback(s, (uint32_t)i, verify, sp, pt, &p_row)) {
                p36_spec_dist_free(&p_row);
                free(pack_u);
                return false;
            }
        }
        int bonus = p_row.top1_id;
        if (p36_spec_reject_and_resample(&p_row, &draft_dists[i], verify[i + 1],
                                         sp->rng, &bonus)) {
            commit_n++;
            if (verify[i + 1] == eos_token) break;
        } else {
            rejected = true;
            *out_bonus = bonus;
            *out_have_bonus = (bonus >= 0);
            break;
        }
    }

    if (!rejected && commit_n == verify_n && verify[verify_n - 1] != eos_token) {
        bool got_p = false;
        if (pack_u && verify_n - 1 < pack_until) {
            got_p = p36_spec_dist_from_packed(
                &p_row, pack_u, (uint32_t)(verify_n - 1), (uint32_t)verify_n,
                P36_GPU_SPEC_PACK_CAP, P36_N_VOCAB,
                sp->temperature, sp->top_k, sp->top_p, sp->min_p,
                cut_scaled, need_full_sum);
        }
        if (!got_p) {
            if (!p36_spec_target_row_cpu_fallback(s, (uint32_t)(verify_n - 1),
                                                  verify, sp, pt, &p_row)) {
                p36_spec_dist_free(&p_row);
                free(pack_u);
                return false;
            }
        }
        int bonus = p36_spec_dist_sample(&p_row, sp->rng);
        *out_bonus = bonus;
        *out_have_bonus = (bonus >= 0);
    }

    p36_spec_dist_free(&p_row);
    free(pack_u);
    *out_commit_n = commit_n;
    return true;
}

/* Prompt lookup: the newest earlier copy of the last `order` tokens predicts
 * the continuation.  Pure host work over the live token history -- no model,
 * no GPU -- so a repeat-heavy turn (code blocks, file rewrites, echoed tool
 * output) gets drafts for free.  Returns the number of proposed tokens. */
static int p36_lookup_propose(const p36_session *s, int order, int k, int *out) {
    const int *v;
    uint32_t len, suffix, i, avail;
    if (!s || !out || order <= 0 || k <= 0) return 0;
    v = s->checkpoint.v;
    len = s->checkpoint.len;
    if (!v || len <= (uint32_t)order) return 0;
    suffix = len - (uint32_t)order;
    for (i = suffix; i-- > 0u; ) {
        if (memcmp(v + i, v + suffix, (size_t)order * sizeof(*v)) != 0) continue;
        avail = len - (i + (uint32_t)order);
        if (avail == 0u) continue;
        if (avail > (uint32_t)k) avail = (uint32_t)k;
        memcpy(out, v + i + (uint32_t)order, (size_t)avail * sizeof(*out));
        return (int)avail;
    }
    return 0;
}

/* One prompt-lookup speculative step: evaluate the pending token, draft from
 * the token history, then reuse the MTP verifier and commit path so the
 * accept/rollback numerics never fork by draft source. */
static int p36_session_eval_lookup(p36_session *s, int first_token, int max_tokens,
                                   int eos_token, int *accepted, int accepted_cap,
                                   char *err, size_t errlen) {
    p36_engine *e = s->engine;
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    int verify[P36_MTP_MAX_DRAFT];
    int row_tops[P36_MTP_MAX_DRAFT];
    int k, verify_n, rc;
    uint32_t start_pos;
    if (p36_session_eval_internal(s, first_token, false, err, errlen) != 0) return -1;
    accepted[0] = first_token;
    if (!rt || !rt->last_h || !rt->logits) return 1;
    k = e->lookup_k;
    if (k > P36_MTP_MAX_DRAFT) k = P36_MTP_MAX_DRAFT;
    if (k > accepted_cap - 1) k = accepted_cap - 1;
    if (k > max_tokens - 1) k = max_tokens - 1;
    if (k > s->ctx_size - s->checkpoint.len) k = s->ctx_size - s->checkpoint.len;
    if (first_token == eos_token || k <= 1) return 1;
    verify_n = p36_lookup_propose(s, e->lookup_order, k, verify);
    if (verify_n <= 1) return 1;
    /* The greedy token at this position is already known from the logits of
     * the token just committed.  A proposal that disagrees cannot be right,
     * so skip the verify batch rather than pay for it. */
    if (verify[0] != p36_session_argmax(s)) return 1;
    start_pos = (uint32_t)s->checkpoint.len;
    if (!p36_vulkan_spec_frontier_snapshot(rt)) return 1;
    if (!p36_vulkan_verify_suffix_tops(s, verify, (uint32_t)verify_n, start_pos, row_tops)) {
        if (!p36_vulkan_spec_frontier_restore(rt)) p36_session_invalidate(s);
        else if (rt->mflashkv) p36_mflashkv_truncate(rt->mflashkv, start_pos);
        if (err && errlen) snprintf(err, errlen, "lookup verifier failed at pos %u", start_pos);
        return -1;
    }
    rc = p36_spec_commit_tokens(s, verify, verify_n, start_pos, row_tops,
                                eos_token, accepted, err, errlen);
    if (rc > 1) {
        s->spec_tail_valid = true;
        s->spec_tail_start = start_pos;
        s->spec_tail_commit = rc - 1;
    }
    return rc < 0 ? -1 : rc;
}
#endif /* !P36_NO_GPU: speculative helpers need the Vulkan runtime */
#ifndef P36_NO_GPU
/* Clover block-diffusion self-speculative step (draft-self):
 * 1. Run a bidirectional block-diffusion preview over [first_token, mask, ..., mask]
 *    of length `block_len` (divisor of clover_block_size, up to 16) without mutating
 *    recurrent state or advancing full-attention KV cache.
 * 2. Read the argmax of the masked rows as `draft[0 .. block_len - 2]`.
 * 3. Verify `[first_token, draft[0], ..., draft[block_len - 2]]` causally in one
 *    batch and commit the accepted prefix via p36_spec_commit_pending_n. */
static int p36_session_eval_clover_step(p36_session *s, int first_token, int max_tokens,
                                        int eos_token, const p36_spec_params *sp,
                                        int *accepted, int accepted_cap,
                                        char *err, size_t errlen) {
    p36_engine *e = s->engine;
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    int draft[P36_MTP_MAX_DRAFT];
    int verify[P36_MTP_MAX_DRAFT];
    int row_tops[P36_MTP_MAX_DRAFT];
    int target_block = 8;
    const char *env_bs = getenv("P36_CLOVER_BLOCK");
    if (env_bs && env_bs[0]) {
        int v = atoi(env_bs);
        if (v >= 2 && v <= P36_MTP_MAX_DRAFT) target_block = v;
    }
    if (!rt || !rt->logits) return 0;
    int draft_cap = target_block;
    if (draft_cap > P36_MTP_MAX_DRAFT) draft_cap = P36_MTP_MAX_DRAFT;
    if (draft_cap > accepted_cap) draft_cap = accepted_cap;
    if (draft_cap > max_tokens) draft_cap = max_tokens;
    if (draft_cap > s->ctx_size - s->checkpoint.len) draft_cap = s->ctx_size - s->checkpoint.len;
    if (rt->prefill_cap > 0 && draft_cap > (int)rt->prefill_cap) draft_cap = (int)rt->prefill_cap;
    uint32_t cbs = e->clover_block_size ? e->clover_block_size : 32u;
    int block_len = 0;
    static const int cand_lens[] = { 16, 8, 4, 2 };
    for (size_t ci = 0; ci < sizeof(cand_lens) / sizeof(cand_lens[0]); ci++) {
        int c = cand_lens[ci];
        if (c <= draft_cap && (cbs % (uint32_t)c) == 0u) {
            block_len = c;
            break;
        }
    }
    if (first_token == eos_token || block_len <= 1 || getenv("P36_CLOVER_DISABLE") != NULL) {
        if (p36_session_eval_internal(s, first_token, false, err, errlen) != 0) return -1;
        accepted[0] = first_token;
        return 1;
    }
    uint32_t start_pos = (uint32_t)s->checkpoint.len;
    if (!p36_session_reserve_kv(s, start_pos + (uint32_t)block_len, start_pos)) {
        if (err && errlen) snprintf(err, errlen, "failed to grow Clover KV cache");
        return -1;
    }
    const bool mtp_timing = getenv("P36_MTP_TIMING") != NULL;
    double tc0 = 0.0, tc_draft = 0.0, tc_snap = 0.0, tc_verify = 0.0;
    uint64_t tr0 = 0, tf0 = 0;
    if (mtp_timing) {
        tc0 = p36_now_sec();
        tr0 = p36_gpu_read_bytes();
        tf0 = p36_gpu_read_flushes();
    }
    int n_draft = p36_clover_preview_draft(s, first_token, start_pos, (uint32_t)block_len, draft);
    if (mtp_timing) tc_draft = p36_now_sec();
    if (n_draft <= 0) {
        if (p36_session_eval_internal(s, first_token, false, err, errlen) != 0) return -1;
        accepted[0] = first_token;
        return 1;
    }
    verify[0] = first_token;
    int verify_n = 1;
    for (int i = 0; i < n_draft && verify_n < block_len; i++) {
        verify[verify_n++] = draft[i];
        if (draft[i] == eos_token) break;
    }
    const bool stochastic = (sp && sp->temperature > 0.0f && sp->rng != NULL);
    p36_spec_pen_table pt = {0};
    if (!p36_spec_pen_init(s, sp, &pt)) {
        p36_spec_pen_cleanup(s, &pt);
        if (err && errlen) snprintf(err, errlen, "Clover penalty table init failed");
        return -1;
    }
    const bool use_spec_path = stochastic || pt.active;
    if (use_spec_path && !p36_spec_pen_finalize_verify(s, &pt, verify, verify_n)) {
        p36_spec_pen_cleanup(s, &pt);
        if (err && errlen) snprintf(err, errlen, "Clover penalty finalize failed");
        return -1;
    }
    if (!p36_vulkan_spec_frontier_snapshot(rt)) {
        p36_spec_pen_cleanup(s, &pt);
        if (err && errlen) snprintf(err, errlen, "Clover state snapshot failed");
        return -1;
    }
    if (mtp_timing) tc_snap = p36_now_sec();
    int commit_n = -1;
    int bonus_tok = -1;
    bool have_bonus = false;
    if (!use_spec_path) {
        if (!p36_vulkan_verify_suffix_tops(s, verify, (uint32_t)verify_n, start_pos, row_tops)) {
            if (!p36_vulkan_spec_frontier_restore(rt)) p36_session_invalidate(s);
            p36_spec_pen_cleanup(s, &pt);
            if (err && errlen) snprintf(err, errlen, "Clover target verifier failed at pos %u", start_pos);
            return -1;
        }
        if (mtp_timing) tc_verify = p36_now_sec();
        commit_n = p36_spec_commit_pending(s, verify, verify_n, start_pos, row_tops,
                                           eos_token, accepted, verify_n, 0,
                                           err, errlen);
    } else {
        p36_spec_dist draft_dists[P36_MTP_MAX_DRAFT];
        memset(draft_dists, 0, sizeof(draft_dists));
        for (int i = 0; i + 1 < verify_n; i++) {
            p36_spec_dist_set_onehot(&draft_dists[i], verify[i + 1]);
        }
        int v_commit = 1;
        bool vok = p36_vulkan_verify_suffix_spec(s, verify, verify_n, start_pos, eos_token,
                                                 sp, &pt, draft_dists, stochastic,
                                                 &v_commit, &bonus_tok, &have_bonus);
        for (int i = 0; i < P36_MTP_MAX_DRAFT; i++) p36_spec_dist_free(&draft_dists[i]);
        if (!vok) {
            if (!p36_vulkan_spec_frontier_restore(rt)) p36_session_invalidate(s);
            p36_spec_pen_cleanup(s, &pt);
            if (err && errlen) snprintf(err, errlen, "Clover target verifier failed at pos %u", start_pos);
            return -1;
        }
        if (mtp_timing) tc_verify = p36_now_sec();
        commit_n = p36_spec_commit_pending_n(s, verify, verify_n, v_commit, start_pos,
                                             accepted, verify_n, 0, err, errlen);
        if (commit_n > 0 && have_bonus) {
            p36_session_set_spec_bonus(s, bonus_tok, sp, verify, commit_n);
        }
    }
    p36_spec_pen_cleanup(s, &pt);
    if (commit_n < 0) return -1;
    if (mtp_timing) {
        p36_mtp_timing_report(start_pos,
                              commit_n == verify_n ? "full-accept" : "partial",
                              verify_n, commit_n, n_draft, tc0, tc0, tc_draft,
                              tc_snap, tc_verify, p36_now_sec(), tr0, tf0);
    }
    return commit_n;
}

/* Blocks past 4 rows take the multi-row matvec routes only here; see
 * p36_gpu_set_wide_rows. */
static int p36_session_eval_clover(p36_session *s, int first_token, int max_tokens,
                                   int eos_token, const p36_spec_params *sp,
                                   int *accepted, int accepted_cap,
                                   char *err, size_t errlen) {
    p36_gpu_set_wide_rows(true);
    int rc = p36_session_eval_clover_step(s, first_token, max_tokens, eos_token, sp,
                                          accepted, accepted_cap, err, errlen);
    p36_gpu_set_wide_rows(false);
    return rc;
}
#endif

#ifndef P36_NO_GPU
/* One MTP speculative cycle in two phases.
 *
 * p36_spec_draft_phase sets the row budget, proposes lookup chains and runs
 * the MTP draft loop.  p36_spec_verify_phase snapshots the frontier, runs the
 * target verify forward, accepts and commits.  The verify forward goes
 * through a p36_spec_verify_ops table, so a pooled caller can substitute a
 * remote verify.  p36_session_eval_speculative calls both phases in order
 * with the local ops: the single-node cycle is unchanged. */
typedef struct {
    /* Greedy verify: one target forward over tokens[0..n_tok), the argmax of
     * every row into row_tops. */
    bool (*verify_tops)(p36_session *s, const int *tokens, uint32_t n_tok,
                        uint32_t pos0, int *row_tops);
    /* Sampled or penalized verify: the target forward plus the acceptance
     * against the draft distributions. */
    bool (*verify_spec)(p36_session *s, const int *verify, int verify_n,
                        uint32_t start_pos, int eos_token,
                        const p36_spec_params *sp, const p36_spec_pen_table *pt,
                        const p36_spec_dist *draft_dists, bool stochastic,
                        int *out_commit_n, int *out_bonus, bool *out_have_bonus);
} p36_spec_verify_ops;

static const p36_spec_verify_ops p36_spec_verify_local = {
    p36_vulkan_verify_suffix_tops,
    p36_vulkan_verify_suffix_spec,
};

/* State that one cycle carries from the draft phase to the verify phase. */
typedef struct {
    int verify[P36_MTP_MAX_DRAFT];
    p36_spec_dist draft_dists[P36_MTP_MAX_DRAFT];
    p36_spec_pen_table pt;
    int verify_n;
    int head_covered;
    int n_lookup;
    int n_draft;
    uint32_t start_pos;
    bool stochastic;
    bool use_spec_path;
    bool mtp_timing;
    double tc0, tc_fwd, tc_draft;
    uint64_t tr0, tf0;
} p36_spec_cycle;

static void p36_spec_cycle_release(p36_session *s, p36_spec_cycle *c) {
    for (int i = 0; i < P36_MTP_MAX_DRAFT; i++) p36_spec_dist_free(&c->draft_dists[i]);
    p36_spec_pen_cleanup(s, &c->pt);
}

/* Result of p36_spec_draft_rows. */
enum {
    P36_DR_ERR = -1,          /* failed, err set (the session may be invalidated) */
    P36_DR_NOTHING = 0,       /* no runtime state to draft from: the cycle returns 0 */
    P36_DR_PLAIN = 1,         /* no draft budget (or first_token is EOS): decode first_token plainly */
    P36_DR_PLAIN_GATED = 2,   /* the drafter ran but produced no row: decode plainly, "no-draft" report */
    P36_DR_VERIFY = 3         /* c holds verify rows (verify_n >= 2) */
};

/* Plan and draft the rows of one cycle for first_token at the session position: caps, KV
 * reserve, penalty table, prompt lookup, the MTP draft loop with the margin gate.  No target
 * forward.  Pooled MTP: the last pipeline stage calls this alone; p36_spec_draft_phase adds the plain
 * forward of the no-draft cases.  On every result except P36_DR_VERIFY, c holds nothing to free
 * (its timing fields stay valid). */
static int p36_spec_draft_rows(p36_session *s, int first_token,
                               int max_tokens, int eos_token,
                               const p36_spec_params *params,
                               int accepted_cap, p36_spec_cycle *c,
                               char *err, size_t errlen) {
    p36_engine *e = s->engine;
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    int lookup[P36_MTP_MAX_DRAFT];
    int mtp_cap = e->mtp_draft_tokens - 1;
    /* Single-board adaptive MTP draft depth (EMA of acceptance ratio): skip in stage/worker mode
     * (worker receives per-request draft_cap from coordinator via accepted_cap), quality, or strict parity. */
    if (!p36_session_is_qwen4_stage(s) && mtp_cap > 2 && !e->quality && !getenv("P36_VK_STRICT_PARITY")) {
        const char *ae = getenv("P36_MTP_ADAPT");
        if (ae && ae[0] && ae[0] != '0') {
            if (!s->mtp_adapt.on || s->mtp_adapt.max_k != mtp_cap - 1)
                p36_mtp_adapt_init(&s->mtp_adapt, 1, mtp_cap - 1);
            if (s->mtp_adapt.cur_k + 1 < mtp_cap) mtp_cap = s->mtp_adapt.cur_k + 1;
        }
    }
    /* A retry can leave just one token of budget. Combine both sources
     * before clamping so lookup cannot grow the block past that boundary. */
    int draft_cap = e->lookup_k > mtp_cap ? e->lookup_k : mtp_cap;
    int lookup_n = 0;
    int prev_token;

    memset(c, 0, sizeof(*c));
    if (!rt || !rt->last_h || !rt->logits) return P36_DR_NOTHING;

    c->stochastic = (params && params->temperature > 0.0f && params->rng != NULL);

    /* P36_MTP_TIMING: per-phase wall clock for one speculative cycle plus
     * the host readback volume and the GPU drains it caused.  Diagnostic
     * only: nothing below changes the tokens produced. */
    c->mtp_timing = getenv("P36_MTP_TIMING") != NULL;
    if (c->mtp_timing) {
        c->tc0 = p36_now_sec();
        c->tr0 = p36_gpu_read_bytes();
        c->tf0 = p36_gpu_read_flushes();
    }

    if (draft_cap > P36_MTP_MAX_DRAFT) draft_cap = P36_MTP_MAX_DRAFT;
    if (draft_cap > accepted_cap) draft_cap = accepted_cap;
    if (draft_cap > max_tokens) draft_cap = max_tokens;
    if (draft_cap > s->ctx_size - s->checkpoint.len) draft_cap = s->ctx_size - s->checkpoint.len;
    if (rt->prefill_cap > 0 && draft_cap > (int)rt->prefill_cap) draft_cap = (int)rt->prefill_cap;
    if (mtp_cap > draft_cap) mtp_cap = draft_cap;
    if (first_token == eos_token || draft_cap <= 1) return P36_DR_PLAIN;
    c->start_pos = (uint32_t)s->checkpoint.len;
    if (!p36_session_reserve_kv(s, c->start_pos + (uint32_t)draft_cap, c->start_pos)) {
        if (err && errlen) snprintf(err, errlen, "failed to grow MTP KV cache");
        return -1;
    }
    if (!p36_spec_pen_init(s, params, &c->pt)) {
        p36_spec_pen_cleanup(s, &c->pt);
        if (err && errlen) snprintf(err, errlen, "MTP penalty table init failed");
        return -1;
    }
    c->use_spec_path = c->stochastic || c->pt.active;

    /* Draft from the hidden the previous cycle left in last_h, before the
     * target runs: the verify pass below covers the pending token and every
     * draft in one target forward, so a cycle costs one forward no matter
     * how deep the draft goes. */
    if (e->lookup_k > 1 && draft_cap > 2)
        lookup_n = p36_lookup_propose(s, e->lookup_order, draft_cap - 1, lookup);
    c->verify[0] = first_token;
    c->verify_n = 1;
    prev_token = first_token;
    rt->q4_mtp_fh_want_topk = c->use_spec_path;
    int ple_hinted = 0;  /* verify rows already hinted (P36_PLE_PREFETCH_MTP) */
    while (c->verify_n < mtp_cap && prev_token != eos_token) {
        /* The draft token just picked is known: hint its PLE rows before the next MTP eval runs. */
        p36_qwen4_ple_hint_tail(s, c->verify, &ple_hinted, c->verify_n, c->start_pos);
        float margin = 0.0f;
        const p36_gpu_tensor *h = c->verify_n == 1
            ? (g_p36_qwen4.mtp_bcq_ready ? rt->q4_last_h
                                         : (rt->last_h_raw ? rt->last_h_raw : rt->last_h))
            : (g_p36_qwen4.mtp_bcq_ready ? rt->q4_mtp_cur : rt->mtp_cur);
        if (!p36_mtp_eval_vulkan(s, prev_token, c->start_pos + (uint32_t)c->verify_n - 1u, h)) {
            rt->q4_mtp_fh_want_topk = false;
            p36_spec_cycle_release(s, c);
            if (err && errlen)
                snprintf(err, errlen, "MTP draft failed at pos %u",
                         c->start_pos + (uint32_t)c->verify_n - 1u);
            p36_session_invalidate(s);
            return -1;
        }
        if (c->verify_n == 1 && rt->qsa_kraw_tail[P36_N_LAYER] && rt->qsa_spec_kraw_tail[P36_N_LAYER]) {
            (void)p36_gpu_tensor_copy(rt->qsa_spec_kraw_tail[P36_N_LAYER], 0,
                                      rt->qsa_kraw_tail[P36_N_LAYER], 0,
                                      4u * 128u * sizeof(float));
        }
        int tok = c->use_spec_path
            ? p36_mtp_pick_spec(s, params, &c->pt, c->verify, c->verify_n, c->stochastic,
                                &margin, &c->draft_dists[c->verify_n - 1])
            : p36_mtp_pick(s, &margin);
        if (tok < 0) break;
        /* The margin gate reads only the draft, never the target, so it
         * stays lossless under rejection sampling.  Without it sampled
         * decode verified ~4 rows to commit 1.75 (79 vs 90 t/s plain). */
        if (e->mtp_margin > 0.0f && margin < e->mtp_margin) break;
        c->verify[c->verify_n++] = tok;
        prev_token = tok;
        c->n_draft++;
        if (lookup_n > 2 && c->verify_n == 2 && lookup[0] == first_token &&
            tok == lookup[1] && tok != eos_token) {
            /* The draft agreed with the chain's first step: take the rest
             * of the chain, it costs verify rows and no head forward. */
            for (int li = 2; li < lookup_n && c->verify_n < draft_cap; li++) {
                if (c->stochastic) {
                    p36_spec_dist_set_onehot(&c->draft_dists[c->verify_n - 1], lookup[li]);
                }
                c->verify[c->verify_n++] = lookup[li];
                c->n_lookup++;
                if (lookup[li] == eos_token) break;
            }
            break;
        }
    }
    rt->q4_mtp_fh_want_topk = false;
    c->head_covered = c->verify_n;
    if (c->mtp_timing) {
        c->tc_fwd = p36_now_sec();
        c->tc_draft = c->tc_fwd;
    }
    if (c->verify_n <= 1 && lookup_n > 1 && lookup[0] == first_token &&
        first_token != eos_token) {
        /* No usable MTP draft, but the history repeats verbatim: verify the
         * lookup continuation in the same single target forward. */
        for (int li = 1; li < lookup_n && c->verify_n < draft_cap; li++) {
            if (c->stochastic) {
                p36_spec_dist_set_onehot(&c->draft_dists[c->verify_n - 1], lookup[li]);
            }
            c->verify[c->verify_n++] = lookup[li];
            c->n_lookup++;
            if (lookup[li] == eos_token) break;
        }
    }
    /* Last draft token and the lookup tails: hint what the loop did not, before the verify forward. */
    p36_qwen4_ple_hint_tail(s, c->verify, &ple_hinted, c->verify_n, c->start_pos);
    if (c->verify_n <= 1) {
        /* The gate took every draft: the caller decodes the pending token plainly. */
        p36_spec_cycle_release(s, c);
        return P36_DR_PLAIN_GATED;
    }
    return P36_DR_VERIFY;
}

/* Draft phase.  *need_verify = true: the cycle holds verify rows and the
 * caller must run p36_spec_verify_phase (return value 0).  Otherwise the
 * cycle is finished and the return value is the result of the cycle
 * (accepted count, 0, or -1) and c holds nothing to free. */
static int p36_spec_draft_phase(p36_session *s, int first_token,
                                int max_tokens, int eos_token,
                                const p36_spec_params *params,
                                int accepted_cap, int *accepted,
                                p36_spec_cycle *c, bool *need_verify,
                                char *err, size_t errlen) {
    *need_verify = false;
    const int r = p36_spec_draft_rows(s, first_token, max_tokens, eos_token, params, accepted_cap,
                                      c, err, errlen);
    switch (r) {
    case P36_DR_NOTHING:
        return 0;
    case P36_DR_PLAIN:
        if (p36_session_eval_internal(s, first_token, false, err, errlen) != 0) return -1;
        accepted[0] = first_token;
        return 1;
    case P36_DR_PLAIN_GATED:
        if (p36_session_eval_internal(s, first_token, false, err, errlen) != 0) return -1;
        accepted[0] = first_token;
        if (c->mtp_timing) {
            p36_mtp_timing_report(c->start_pos, "no-draft", 0, 1, 0, c->tc0, c->tc_draft,
                                  c->tc_draft, c->tc_draft, c->tc_draft, p36_now_sec(),
                                  c->tr0, c->tf0);
        }
        return 1;
    case P36_DR_VERIFY:
        *need_verify = true;
        return 0;
    default:
        return -1;
    }
}

/* Verify phase: snapshot, verify forward through ops, accept, commit.
 * Returns commit_n or -1.  Always releases c. */
static int p36_spec_verify_phase(p36_session *s, int eos_token,
                                 const p36_spec_params *params,
                                 int *accepted, p36_spec_cycle *c,
                                 const p36_spec_verify_ops *ops,
                                 char *err, size_t errlen) {
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    int row_tops[P36_MTP_MAX_DRAFT];
    int commit_n = -1;
    double tc_snap = 0.0, tc_verify = 0.0;
    int bonus_tok = -1;
    bool have_bonus = false;

    if (!ops) ops = &p36_spec_verify_local;
    if (c->use_spec_path && !p36_spec_pen_finalize_verify(s, &c->pt, c->verify, c->verify_n)) {
        p36_spec_cycle_release(s, c);
        if (err && errlen) snprintf(err, errlen, "MTP penalty finalize failed");
        return -1;
    }
    if (!p36_vulkan_spec_frontier_snapshot(rt)) {
        p36_spec_cycle_release(s, c);
        if (err && errlen) snprintf(err, errlen, "MTP state snapshot failed");
        return -1;
    }
    if (c->mtp_timing) tc_snap = p36_now_sec();

    if (!c->use_spec_path) {
        if (!ops->verify_tops(s, c->verify, (uint32_t)c->verify_n, c->start_pos, row_tops)) {
            if (!p36_vulkan_spec_frontier_restore(rt)) p36_session_invalidate(s);
            p36_spec_cycle_release(s, c);
            if (err && errlen) snprintf(err, errlen, "MTP target verifier failed at pos %u", c->start_pos);
            return -1;
        }
        if (c->mtp_timing) tc_verify = p36_now_sec();
        s->spec_tail_valid = g_p36_qwen4.mtp_bcq_ready;
        commit_n = p36_spec_commit_pending(s, c->verify, c->verify_n, c->start_pos, row_tops,
                                           eos_token, accepted, c->head_covered, c->n_lookup,
                                           err, errlen);
    } else {
        int v_commit = 1;
        if (!ops->verify_spec(s, c->verify, c->verify_n, c->start_pos, eos_token,
                              params, &c->pt, c->draft_dists, c->stochastic,
                              &v_commit, &bonus_tok, &have_bonus)) {
            if (!p36_vulkan_spec_frontier_restore(rt)) p36_session_invalidate(s);
            else if (rt->mflashkv) p36_mflashkv_truncate(rt->mflashkv, c->start_pos);
            p36_spec_cycle_release(s, c);
            if (err && errlen) snprintf(err, errlen, "MTP target verifier failed at pos %u", c->start_pos);
            return -1;
        }
        if (c->mtp_timing) tc_verify = p36_now_sec();
        s->spec_tail_valid = g_p36_qwen4.mtp_bcq_ready;
        commit_n = p36_spec_commit_pending_n(s, c->verify, c->verify_n, v_commit, c->start_pos,
                                             accepted, c->head_covered, c->n_lookup,
                                             err, errlen);
        if (commit_n > 0 && have_bonus) {
            p36_session_set_spec_bonus(s, bonus_tok, params, c->verify, commit_n);
        }
    }
    p36_spec_cycle_release(s, c);
    if (commit_n < 0) return -1;
    if (s->mtp_adapt.on && c->n_draft > 0) {
        int acc = commit_n - 1;
        if (acc > c->n_draft) acc = c->n_draft;
        (void)p36_mtp_adapt_update(&s->mtp_adapt, c->n_draft, acc);
    }
    s->spec_tail_start = c->start_pos;
    s->spec_tail_commit = commit_n;
    if (c->mtp_timing) {
        p36_mtp_timing_report(c->start_pos,
                              commit_n == c->verify_n ? "full-accept" : "partial",
                              c->verify_n, commit_n, c->n_draft, c->tc0, c->tc_fwd, c->tc_draft,
                              tc_snap, tc_verify, p36_now_sec(), c->tr0, c->tf0);
    }
    s->mtp_draft_valid = false;
    s->mtp_draft_token = -1;
    return commit_n;
}
#endif /* !P36_NO_GPU */

int p36_session_eval_speculative(p36_session *s, int first_token,
                                 int max_tokens, int eos_token,
                                 const p36_spec_params *params,
                                 int *accepted, int accepted_cap,
                                 char *err, size_t errlen) {
    p36_engine *e;
    if (!s || !accepted || accepted_cap <= 0 || max_tokens <= 0) return 0;
    e = s->engine;
#ifndef P36_NO_GPU
    if (e && e->variant == P36_VARIANT_CLOVER_35B_A3B &&
        p36_engine_uses_vulkan_runtime(e)) {
        return p36_session_eval_clover(s, first_token, max_tokens, eos_token, params,
                                       accepted, accepted_cap, err, errlen);
    }
#endif
    if (!e || !p36_engine_has_mtp(e) || e->mtp_draft_tokens <= 1 ||
        !p36_engine_uses_vulkan_runtime(e)) {
        /* No MTP head available: prompt lookup is the only draft source. */
#ifndef P36_NO_GPU
        const bool plain_greedy = !params ||
            (params->temperature <= 0.0f &&
             params->presence_penalty == 0.0f &&
             params->frequency_penalty == 0.0f &&
             (params->repeat_penalty == 0.0f || params->repeat_penalty == 1.0f) &&
             (!params->bias || params->bias->n <= 0));
        if (plain_greedy && e && e->lookup_k > 1 && p36_engine_uses_vulkan_runtime(e))
            return p36_session_eval_lookup(s, first_token, max_tokens, eos_token,
                                           accepted, accepted_cap, err, errlen);
#endif
        if (p36_session_eval_internal(s, first_token, false, err, errlen) != 0) return -1;
        accepted[0] = first_token;
        return 1;
    }
#ifndef P36_NO_GPU
    {
        p36_spec_cycle cycle;
        bool need_verify = false;
        int rc = p36_spec_draft_phase(s, first_token, max_tokens, eos_token, params,
                                      accepted_cap, accepted, &cycle, &need_verify,
                                      err, errlen);
        if (!need_verify) return rc;
        return p36_spec_verify_phase(s, eos_token, params, accepted, &cycle,
                                     &p36_spec_verify_local, err, errlen);
    }
#else
    (void)eos_token;
    (void)params;
    if (p36_session_eval_internal(s, first_token, false, err, errlen) != 0) return -1;
    accepted[0] = first_token;
    return 1;
#endif
}

int p36_session_eval_speculative_argmax(p36_session *s, int first_token,
                                        int max_tokens, int eos_token,
                                        int *accepted, int accepted_cap,
                                        char *err, size_t errlen) {
    return p36_session_eval_speculative(s, first_token, max_tokens, eos_token,
                                        NULL, accepted, accepted_cap, err, errlen);
}

const float *p36_session_logits(p36_session *s, int *n_vocab) {
    if (n_vocab) *n_vocab = P36_N_VOCAB;
    return p36_session_ensure_logits_host(s) ? s->logits : NULL;
}

static void p36_session_reset_runtime(p36_session *s) {
    if (!s) return;
    s->spec_tail_valid = false;
    s->spec_tail_tops_raw = false;
    s->spec_bonus_valid = false;
    s->logits_stale = false;
    s->logits_host_valid = false;
    s->gpu_top2_valid = false;
    memset(&s->mtp_adapt, 0, sizeof(s->mtp_adapt));
    if (s->engine->backend == P36_BACKEND_CUDA) {
#ifdef P36_HAVE_CUDA
        if (s->engine->mg_weights && ((p36_mg_weights *)s->engine->mg_weights)->cuda_ctx) {
            p36_mg_cuda_reset_kv((p36_mg_cuda_ctx *)((p36_mg_weights *)s->engine->mg_weights)->cuda_ctx);
        }
#endif
    } else if (p36_engine_uses_vulkan_runtime(s->engine)) {
#ifndef P36_NO_GPU
        (void)p36_vulkan_runtime_reset((p36_vulkan_runtime *)s->runtime);
#endif
    } else {
        p36_cpu_runtime_reset((p36_cpu_runtime *)s->runtime);
    }
}

void p36_session_invalidate(p36_session *s) {
    if (!s) return;
    p36_session_reset_runtime(s);
    s->mtp_draft_valid = false;
    s->mtp_draft_token = -1;
    s->checkpoint_valid = false;
    s->checkpoint.len = 0;
    s->vision_state = false;
    free(s->vision_spans);
    s->vision_spans = NULL;
    s->vision_count = 0;
    s->vision_open = false;
    s->rope_delta = 0;
    P36_SESSION_ASSERT(s, "invalidate");
}

/* Rewind a vision session to pos < its position without replaying image rows (see p36_session_rewind). */
static bool rewind_vision(p36_session *s, int pos) {
#ifndef P36_NO_GPU
    s->spec_bonus_valid = false;
    if (s->spec_tail_valid && !getenv("P36_REWIND_FULL") && p36_engine_uses_vulkan_runtime(s->engine) &&
        s->checkpoint.len == (int)s->spec_tail_start + s->spec_tail_commit && pos >= (int)s->spec_tail_start) {
        s->spec_tail_valid = false;
        if (p36_vulkan_spec_rewind(s, (uint32_t)(pos - (int)s->spec_tail_start))) {
            s->checkpoint.len = pos;
            return true;
        }
        /* partial replay failed: the mark below restores a known state */
    }
    s->spec_tail_valid = false;
    /* Copy first: the rollback shortens the token list and the vision sync reallocates the span array. */
    p36_tokens prefix = {0};
    for (int i = 0; i < pos; i++) p36_tokens_push(&prefix, s->checkpoint.v[i]);
    const size_t count = s->vision_count;
    p36_vision_span *spans = count ? malloc(count * sizeof(*spans)) : NULL;
    bool ok = !count || spans;
    if (ok && count) memcpy(spans, s->vision_spans, count * sizeof(*spans));
    const int at = ok ? p36_session_rollback_to_mark(s, pos, NULL, 0) : -1;
    ok = at >= 0 && (at == pos || p36_session_sync_vision(s, &prefix, spans, count, NULL, 0) == 0);
    free(spans);
    p36_tokens_free(&prefix);
    return ok;
#else
    (void)s; (void)pos;
    return false;
#endif
}

void p36_session_rewind(p36_session *s, int pos) {
    p36_tokens prefix = {0};
    if (!s) return;
    if (pos < 0) pos = 0;
    if (pos > s->checkpoint.len) pos = s->checkpoint.len;
    if (pos == s->checkpoint.len) return;
    if (s->vision_state) {
#ifndef P36_NO_GPU
        if (s->engine && s->engine->qpool) {
            if (q4pool_rewind_tail(s, pos)) return;
            p36_session_invalidate(s);
            return;
        }
#endif
        /* The token-only resync below cannot replay image rows.  A cut inside
         * the last speculative tail (rows after every image) rewinds in place;
         * otherwise roll back to the session mark (taken after the last image)
         * and replay the text from there.  Only when neither applies is the
         * session dropped, and the next prompt prefills from token 0. */
        if (rewind_vision(s, pos)) return;
        p36_session_invalidate(s);
        return;
    }
    s->spec_bonus_valid = false;
#ifndef P36_NO_GPU
    /* Qwen4 pool: a cut inside the last pooled spec cycle rewinds every stage cheaply. Any
     * other cut is the full resync below, a position-0 restart through the forward hook. */
    if (s->engine && s->engine->qpool) {
        if (q4pool_rewind_tail(s, pos)) return;
        s->spec_tail_valid = false;
    }
    /* Cheap path: the cut is inside the verified tail of the last speculative step. */
    if (s->spec_tail_valid && !getenv("P36_REWIND_FULL") && p36_engine_uses_vulkan_runtime(s->engine) &&
        s->checkpoint.len == (int)s->spec_tail_start + s->spec_tail_commit &&
        pos >= (int)s->spec_tail_start && pos < s->checkpoint.len) {
        uint32_t keep_n = (uint32_t)(pos - (int)s->spec_tail_start);
        s->spec_tail_valid = false;
        if (p36_vulkan_spec_rewind(s, keep_n)) {
            if (getenv("P36_LOOKUP_TIME")) fprintf(stderr, "rewind: cheap keep_n=%u\n", keep_n);
            s->checkpoint.len = pos;
            return;
        }
        /* partial replay failed: fall through to the full resync below */
    }
#endif
    s->spec_tail_valid = false;
    if (getenv("P36_LOOKUP_TIME")) fprintf(stderr, "rewind: FULL resync to pos=%d (len=%d tail_start=%u tail_commit=%d)\n", pos, s->checkpoint.len, s->spec_tail_start, s->spec_tail_commit);
    for (int i = 0; i < pos; i++) p36_tokens_push(&prefix, s->checkpoint.v[i]);
    P36X(if (p36x_rewound(s, &prefix)) return;)
    if (s->engine && s->engine->qpool && pos > 1 && p36_pool_rewind(s, pos - 1) > 0) {
        /* --qpool: every stage rolled back to a snapshot before pos; evaluate the rest (at least one token) */
        if (p36_session_sync(s, &prefix, NULL, 0) != 0) p36_session_invalidate(s);
        p36_tokens_free(&prefix);
        return;
    }
    p36_session_reset_runtime(s);
    s->mtp_draft_valid = false;
    s->mtp_draft_token = -1;
    s->checkpoint.len = 0;
    s->checkpoint_valid = false;
    if (pos > 0) {
        if (p36_session_sync(s, &prefix, NULL, 0) != 0) {
            p36_session_invalidate(s);
        }
    }
    p36_tokens_free(&prefix);
}

int p36_session_pos(p36_session *s) {
    return s ? s->checkpoint.len : 0;
}

int p36_session_ctx(p36_session *s) {
    return s ? s->ctx_size : 0;
}

int p36_engine_routed_quant_bits(p36_engine *e) {
    return e ? e->routed_quant_bits : 0;
}

bool p36_engine_is_qwen4(p36_engine *e) {
    return e && e->variant == P36_VARIANT_QWEN4EXP;
}

bool p36_engine_has_mtp(p36_engine *e) {
    return e && p36_backend_uses_graph(e->backend) && e->mtp_ready;
}

int p36_engine_mtp_draft_tokens(p36_engine *e) {
    return p36_engine_has_mtp(e) ? e->mtp_draft_tokens : 1;
}

/* Drafts per prompt-lookup step; 0 disables the lookup route. */
int p36_engine_lookup_k(p36_engine *e) {
    return e && p36_engine_uses_vulkan_runtime(e) ? e->lookup_k : 0;
}

/* Greedy decode can speculate when any draft source is armed. */
bool p36_engine_spec_enabled(p36_engine *e) {
    return p36_engine_mtp_draft_tokens(e) > 1 || p36_engine_lookup_k(e) > 1 ||
           /* Clover block speculation is opt-in: draft + verify measured
            * slower than plain decode (72 vs ~82 t/s at block 4). */
           (e && e->variant == P36_VARIANT_CLOVER_35B_A3B && getenv("P36_CLOVER_BLOCK") &&
            p36_engine_uses_vulkan_runtime(e));
}

const p36_tokens *p36_session_tokens(p36_session *s) {
    return s ? &s->checkpoint : NULL;
}

static void p36_payload_set_err(char *err, size_t errlen, const char *msg) {
    if (err && errlen) snprintf(err, errlen, "%s", msg ? msg : "session payload error");
}

static int p36_payload_copy_file_bytes(FILE *src, FILE *dst, uint64_t bytes,
                                       char *err, size_t errlen) {
    unsigned char *buf = malloc(P36_KV_IO_CHUNK);
    if (!buf) {
        p36_payload_set_err(err, errlen, "out of memory for staged session payload");
        return 1;
    }
    while (bytes) {
        size_t n = bytes < P36_KV_IO_CHUNK ? (size_t)bytes : P36_KV_IO_CHUNK;
        if (fread(buf, 1, n, src) != n) {
            free(buf);
            p36_payload_set_err(err, errlen, "failed to read staged session payload");
            return 1;
        }
        if (fwrite(buf, 1, n, dst) != n) {
            free(buf);
            p36_payload_set_err(err, errlen, "failed to write staged session payload");
            return 1;
        }
        bytes -= n;
    }
    free(buf);
    return 0;
}

static uint64_t p36_full_k_bytes(uint32_t rows, p36_kv_cache_type type) {
    return (uint64_t)rows * p36_kv_cache_row_bytes(type, P36_N_HEAD_KV * P36_N_HEAD_DIM);
}

static uint64_t p36_full_v_bytes(uint32_t rows, p36_kv_cache_type type) {
    return (uint64_t)rows * p36_kv_cache_row_bytes(type, P36_N_HEAD_KV * P36_N_VALUE_DIM);
}

static uint64_t p36_recurrent_conv_bytes(void) {
    return (uint64_t)(P36_N_SSM_CONV - 1u) * P36_N_SSM_CONV_DIM * sizeof(float);
}

static uint64_t p36_recurrent_state_bytes(void) {
    return (uint64_t)P36_N_SSM_STATE * P36_N_SSM_STATE * P36_N_SSM_DT_RANK * sizeof(float);
}

static int p36_payload_write_bytes(FILE *fp, const void *ptr, uint64_t bytes,
                                   char *err, size_t errlen) {
    if (bytes == 0) return 0;
    if (!ptr || fwrite(ptr, 1, (size_t)bytes, fp) != bytes) {
        p36_payload_set_err(err, errlen, "failed to write session payload");
        return 1;
    }
    return 0;
}

static int p36_payload_read_bytes(FILE *fp, void *ptr, uint64_t bytes,
                                  uint64_t *remaining, char *err, size_t errlen) {
    if (bytes == 0) return 0;
    if (!remaining || *remaining < bytes || !ptr ||
        fread(ptr, 1, (size_t)bytes, fp) != bytes)
    {
        p36_payload_set_err(err, errlen, "failed to read session payload");
        return 1;
    }
    *remaining -= bytes;
    return 0;
}

static int p36_payload_write_u32(FILE *fp, uint32_t v, char *err, size_t errlen) {
    return p36_payload_write_bytes(fp, &v, sizeof(v), err, errlen);
}

static int p36_payload_read_u32(FILE *fp, uint32_t *v, uint64_t *remaining,
                                char *err, size_t errlen) {
    return p36_payload_read_bytes(fp, v, sizeof(*v), remaining, err, errlen);
}

#ifndef P36_NO_GPU
/* Keep the checkpoint layout, but never persist unused slots from another
 * request. Read only the live prefix of each span and zero its padding. */
static int p36_payload_write_span(FILE *fp, const p36_gpu_tensor *tensor,
                                  uint64_t start, uint64_t live, uint64_t bytes,
                                  char *err, size_t errlen) {
    unsigned char *buf = malloc(P36_KV_IO_CHUNK);
    uint64_t off = 0;
    static int prof = -1;
    if (prof < 0) prof = getenv("P36_PAYLOAD_PROF") ? 1 : 0;
    double t_read = 0.0, t_write = 0.0;
    struct timespec ta, tb, tc;
    if (!buf) {
        p36_payload_set_err(err, errlen, "out of memory for GPU session payload");
        return 1;
    }
    while (off < bytes) {
        uint64_t n = bytes - off;
        if (n > P36_KV_IO_CHUNK) n = P36_KV_IO_CHUNK;
        if (prof) clock_gettime(CLOCK_MONOTONIC, &ta);
        uint64_t take = off < live ? live - off : 0;
        if (take > n) take = n;
        const bool rd = !take || p36_gpu_tensor_read(tensor, start + off, buf, take);
        if (take < n) memset(buf + take, 0, (size_t)(n - take));
        if (prof) clock_gettime(CLOCK_MONOTONIC, &tb);
        if (!rd || fwrite(buf, 1, (size_t)n, fp) != n)
        {
            free(buf);
            p36_payload_set_err(err, errlen, "failed to write GPU session payload");
            return 1;
        }
        if (prof) {
            clock_gettime(CLOCK_MONOTONIC, &tc);
            t_read += (double)(tb.tv_sec - ta.tv_sec) * 1e3 + (double)(tb.tv_nsec - ta.tv_nsec) / 1e6;
            t_write += (double)(tc.tv_sec - tb.tv_sec) * 1e3 + (double)(tc.tv_nsec - tb.tv_nsec) / 1e6;
        }
        off += n;
    }
    free(buf);
    if (prof && bytes >= (1u << 20))
        fprintf(stderr, "payload prof tensor %.2f MiB read %.1f ms write %.1f ms\n", (double)bytes / 1048576.0, t_read, t_write);
    return 0;
}

static int p36_payload_write_tensor(FILE *fp, const p36_gpu_tensor *tensor,
                                    uint64_t bytes, char *err, size_t errlen) {
    return p36_payload_write_span(fp, tensor, 0, bytes, bytes, err, errlen);
}

static int p36_payload_write_sealkv(FILE *fp, const p36_gpu_tensor *t, p36_kv_cache_type type,
                                    uint32_t ring, uint32_t rows, char *err, size_t errlen) {
    /* The first pass fills sink and ring in order. After wrap, every slot
     * belongs to this prompt. Blocks are only initialized through bound. */
    const uint64_t blocks = 4ull * p36_sealkv_blk_off(ring);
    const uint64_t filled = 4ull * (P36_SEALKV_HDR_WORDS + (uint64_t)rows * 256u);
    const uint64_t bound = p36_sealkv_bytes(type, ring, p36_sealkv_bound(rows));
    const uint64_t size = p36_sealkv_bytes(type, ring, rows);
    return p36_payload_write_span(fp, t, 0, filled < blocks ? filled : blocks, blocks, err, errlen) ||
           p36_payload_write_span(fp, t, blocks, bound - blocks, size - blocks, err, errlen);
}

static int p36_payload_read_tensor(p36_gpu_tensor *tensor, FILE *fp,
                                   uint64_t bytes, uint64_t *remaining,
                                   char *err, size_t errlen) {
    uint64_t off = 0;
    if (!remaining || *remaining < bytes) {
        p36_payload_set_err(err, errlen, "truncated GPU session payload");
        return 1;
    }
    unsigned char *buf = malloc(P36_KV_IO_CHUNK);
    if (!buf) {
        p36_payload_set_err(err, errlen, "out of memory for GPU session payload");
        return 1;
    }
    while (off < bytes) {
        uint64_t n = bytes - off;
        if (n > P36_KV_IO_CHUNK) n = P36_KV_IO_CHUNK;
        if (fread(buf, 1, (size_t)n, fp) != n ||
            !p36_gpu_tensor_write(tensor, off, buf, n))
        {
            free(buf);
            p36_payload_set_err(err, errlen, "failed to read GPU session payload");
            return 1;
        }
        off += n;
    }
    free(buf);
    *remaining -= bytes;
    return 0;
}

static int p36_payload_write_recurrent_state(FILE *fp,
                                              const p36_gpu_tensor *tensor,
                                              bool f16,
                                              char *err, size_t errlen) {
    if (!f16)
        return p36_payload_write_tensor(fp, tensor,
                                        p36_recurrent_state_bytes(), err, errlen);
    uint16_t half[8192];
    float full[8192];
    uint64_t elems = p36_recurrent_state_bytes() / sizeof(float);
    for (uint64_t off = 0; off < elems; off += 8192u) {
        uint64_t n = elems - off;
        if (n > 8192u) n = 8192u;
        if (!p36_gpu_tensor_read(tensor, off * sizeof(uint16_t), half,
                                  n * sizeof(uint16_t))) {
            p36_payload_set_err(err, errlen, "failed to read FP16 recurrent state");
            return 1;
        }
        for (uint64_t i = 0; i < n; i++) full[i] = p36_f16_to_f32(half[i]);
        if (fwrite(full, sizeof(float), (size_t)n, fp) != n) {
            p36_payload_set_err(err, errlen, "failed to write recurrent state");
            return 1;
        }
    }
    return 0;
}

static int p36_payload_read_recurrent_state(p36_gpu_tensor *tensor, FILE *fp,
                                             bool f16, uint64_t *remaining,
                                             char *err, size_t errlen) {
    uint64_t bytes = p36_recurrent_state_bytes();
    if (!f16)
        return p36_payload_read_tensor(tensor, fp, bytes, remaining, err, errlen);
    if (!remaining || *remaining < bytes) {
        p36_payload_set_err(err, errlen, "truncated recurrent state");
        return 1;
    }
    uint16_t half[8192];
    float full[8192];
    uint64_t elems = bytes / sizeof(float);
    for (uint64_t off = 0; off < elems; off += 8192u) {
        uint64_t n = elems - off;
        if (n > 8192u) n = 8192u;
        if (fread(full, sizeof(float), (size_t)n, fp) != n) {
            p36_payload_set_err(err, errlen, "failed to read recurrent state");
            return 1;
        }
        for (uint64_t i = 0; i < n; i++) half[i] = p36_f32_to_f16(full[i]);
        if (!p36_gpu_tensor_write(tensor, off * sizeof(uint16_t), half,
                                   n * sizeof(uint16_t))) {
            p36_payload_set_err(err, errlen, "failed to upload FP16 recurrent state");
            return 1;
        }
    }
    *remaining -= bytes;
    return 0;
}
#endif

/* Qwen4 (qwen4exp: GGUF and BCQ) carries state outside the Qwen3.5 layout:
 * the PLE conv history, the last-row residuals (MTP input), the QSA pooled
 * index keys of every full-attention layer (+ the MTP layer) and the MTP KV.
 * None of it can be rebuilt from the attention KV.  Without this section a
 * restored session ran with another prompt's PLE/QSA state (different logits
 * from the first decoded token, wrong sparse-attention picks past 2048) and
 * an empty MTP history.  One walker sizes, writes and reads it so the three
 * cannot drift apart. */
enum { P36_PAYLOAD_Q4_MAGIC = 0x54533451u }; /* "Q4ST" */
enum { P36_Q4W_SIZE, P36_Q4W_WRITE, P36_Q4W_READ };

#ifndef P36_NO_GPU
static bool p36_payload_has_q4(const p36_session *s) {
    return s && s->engine && s->engine->variant == P36_VARIANT_QWEN4EXP &&
           p36_engine_uses_vulkan_runtime(s->engine) && s->runtime &&
           ((const p36_vulkan_runtime *)s->runtime)->q4_ple_state;
}

static uint32_t p36_q4_payload_flags(const p36_vulkan_runtime *rt) {
    return (rt->qsa_max_blocks ? 1u : 0u) | ((rt->mtp_full.k || rt->mtp_full.paged) ? 2u : 0u) |
           (rt->last_h_raw ? 4u : 0u) | (rt->qsa_kpool_q8[P36_N_LAYER] ? 8u : 0u);
}

static int p36_q4_payload_walk(p36_session *s, uint32_t rows, int mode, FILE *fp,
                               uint64_t *bytes, uint64_t *remaining,
                               char *err, size_t errlen) {
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    const uint32_t flags = p36_q4_payload_flags(rt);
    if (mode == P36_Q4W_SIZE) {
        *bytes += 3u * sizeof(uint32_t);
    } else if (mode == P36_Q4W_WRITE) {
        if (p36_payload_write_u32(fp, P36_PAYLOAD_Q4_MAGIC, err, errlen) != 0 ||
            p36_payload_write_u32(fp, flags, err, errlen) != 0 ||
            p36_payload_write_u32(fp, rows, err, errlen) != 0) return 1;
    } else {
        uint32_t magic = 0, saved_flags = 0, saved_rows = 0;
        if (p36_payload_read_u32(fp, &magic, remaining, err, errlen) != 0 ||
            p36_payload_read_u32(fp, &saved_flags, remaining, err, errlen) != 0 ||
            p36_payload_read_u32(fp, &saved_rows, remaining, err, errlen) != 0) return 1;
        if (magic != P36_PAYLOAD_Q4_MAGIC || saved_rows != rows) {
            p36_payload_set_err(err, errlen, "KV checkpoint lacks Qwen4 PLE/QSA/MTP state");
            return 1;
        }
        if (saved_flags != flags) {
            p36_payload_set_err(err, errlen, "KV checkpoint Qwen4 state layout differs (QSA/MTP settings)");
            return 1;
        }
    }

    const uint32_t nblk_all = (rows + 3u) / 4u;
    const uint32_t nblk = nblk_all < rt->qsa_max_blocks ? nblk_all : rt->qsa_max_blocks;
    /* QSA only writes complete groups of four. Its partial group lives in
     * kraw_tail, not in the last on-disk index slot. */
    const uint32_t pad = nblk > rows / 4u;
    struct { p36_gpu_tensor *t; uint64_t n; uint32_t pad; } part[8 + 3 * (P36_MAX_LAYER + 1)] = {0};
    int np = 0;
    part[np].t = rt->q4_ple_state; part[np++].n = p36_gpu_tensor_bytes(rt->q4_ple_state);
    part[np].t = rt->q4_last_h;    part[np++].n = p36_gpu_tensor_bytes(rt->q4_last_h);
    part[np].t = rt->last_h;       part[np++].n = (uint64_t)P36_N_EMBD * sizeof(float);
    if (rt->last_h_raw) { part[np].t = rt->last_h_raw; part[np++].n = (uint64_t)P36_N_EMBD * sizeof(float); }
    for (uint32_t il = 0; il <= P36_N_LAYER; il++) {
        if (!rt->qsa_kpool_q8[il]) continue;
        part[np].pad = pad * 128u;
        part[np].t = rt->qsa_kpool_q8[il];  part[np++].n = (uint64_t)nblk * 128u;
        part[np].pad = pad * sizeof(float);
        part[np].t = rt->qsa_kpool_sc[il];  part[np++].n = (uint64_t)nblk * sizeof(float);
        part[np].t = rt->qsa_kraw_tail[il]; part[np++].n = 4u * 128u * sizeof(float);
    }
    if (rt->mtp_full.paged || rt->mflashkv) {
        p36_payload_set_err(err, errlen, "paged NVMe KV checkpoints are not supported");
        return 1;
    }
    if (rt->mtp_full.k) {
        if (rt->mtp_full.cap < rows) {
            p36_payload_set_err(err, errlen, "Vulkan MTP KV cache is shorter than checkpoint");
            return 1;
        }
        part[np].t = rt->mtp_full.k; part[np++].n = (uint64_t)rows * rt->mtp_full.k_row_bytes;
        part[np].t = rt->mtp_full.v; part[np++].n = (uint64_t)rows * rt->mtp_full.v_row_bytes;
    }
    for (int i = 0; i < np; i++) {
        if (!part[i].t || part[i].n > p36_gpu_tensor_bytes(part[i].t)) {
            p36_payload_set_err(err, errlen, "Qwen4 session state tensor missing or too small");
            return 1;
        }
        if (mode == P36_Q4W_SIZE) *bytes += part[i].n;
        else if (mode == P36_Q4W_WRITE) {
            if (p36_payload_write_span(fp, part[i].t, 0, part[i].n - part[i].pad,
                                       part[i].n, err, errlen) != 0) return 1;
        } else if (p36_payload_read_tensor(part[i].t, fp, part[i].n, remaining, err, errlen) != 0) {
            return 1;
        }
    }
    if (mode == P36_Q4W_READ) {
        rt->q4_mtp_fh_valid = false;
        rt->q4_mtp_fh_topk_valid = false;
        rt->q4_mtp_fh_want_topk = false;
    }
    return 0;
}
#endif

static uint64_t p36_session_payload_bytes_body(p36_session *s) {
    if (!s) return 0;
    if (s->engine && s->engine->qpool) return q4pool_payload_bytes(s);   /* --qpool: S1 record + key, workers keep theirs */
    uint32_t rows = (uint32_t)s->checkpoint.len;
    bool typed = s->engine &&
        (s->engine->cache_type_k != P36_KV_CACHE_F16 ||
         s->engine->cache_type_v != P36_KV_CACHE_F16);
    uint64_t bytes = (uint64_t)(typed ? P36_PAYLOAD_U32_FIELDS_TYPED_KV : P36_PAYLOAD_U32_FIELDS) * sizeof(uint32_t);
    bytes += (uint64_t)rows * sizeof(int32_t);
    bytes += (uint64_t)P36_N_VOCAB * sizeof(float);
    if (s->engine && s->engine->variant == P36_VARIANT_INKLING2_LOOP) {
        /* Must equal ink->swa_kv_cap (core_inkling2.inc, 1024), which is what
         * p36_session_save_payload writes and p36_session_load_payload reads.
         * It was 2048 here, so for rows > 1024 the declared payload was larger
         * than the bytes written (89,128,960 bytes too many at rows >= 2048)
         * and the disk KV store rejected every such file as truncated.
         * Nabu 2026-11-29. */
        uint32_t swa_cap = 1024u;
        uint32_t swa_rows = rows < swa_cap ? rows : swa_cap;
        uint64_t conv_layer_bytes = (2ull * 3ull * 1024ull + 2ull * 3ull * 2304ull) * sizeof(float);
        for (uint32_t il = 0; il < 48u; il++) {
            bool is_swa = ((il % 6u) != 5u);
            uint32_t kv_rows = is_swa ? swa_rows : ((rows + 31u) & ~31u);
            bytes += sizeof(uint32_t) + 2ull * (uint64_t)kv_rows * p36_ink_kv_row_bytes() + conv_layer_bytes;
        }
        return bytes;
    }
    if (s->engine && s->engine->variant == P36_VARIANT_MUSE_GLIMMER) {
        for (uint32_t il = 0; il < P36_N_LAYER; il++)
            bytes += sizeof(uint32_t) + 2ull * p36_mg_payload_rows(il, rows) * p36_mg_kv_row_bytes();
        return bytes;
    }
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        if (p36_layer_is_full_attention(il)) {
#ifndef P36_NO_GPU
            if (s->engine && p36_engine_uses_vulkan_runtime(s->engine) && s->runtime) {
                const p36_vulkan_runtime *rt = (const p36_vulkan_runtime *)s->runtime;
                if (rt->mflashkv || rt->full[il].paged) return 0;
            }
            if (p36_kv_is_sealkv(s->engine->cache_type_k)) {
                const p36_vulkan_full_attn_cache *c = &((p36_vulkan_runtime *)s->runtime)->full[il];
                bytes += 2u * sizeof(uint32_t) + p36_sealkv_bytes(c->type_k, c->ring, rows) +
                         p36_sealkv_bytes(c->type_v, c->ring, rows);
                continue;
            }
#endif
            bytes += sizeof(uint32_t) +
                     p36_full_k_bytes(rows, s->engine->cache_type_k) +
                     p36_full_v_bytes(rows, s->engine->cache_type_v);
        } else {
            bytes += p36_recurrent_conv_bytes() + p36_recurrent_state_bytes();
        }
    }
#ifndef P36_NO_GPU
    if (p36_payload_has_q4(s) &&
        p36_q4_payload_walk(s, rows, P36_Q4W_SIZE, NULL, &bytes, NULL, NULL, 0) != 0) return 0;
#endif
    return bytes;
}

uint64_t p36_session_payload_bytes(p36_session *s) {
    uint64_t bytes = p36_session_payload_bytes_body(s);
    /* Image-conditioned sessions append a vision state block after the layer
     * data (p36_session_save_payload); include it in the estimate. */
    if (bytes && s && s->vision_state && s->vision_count > 0 &&
        s->vision_count <= P36_PAYLOAD_VISION_MAX_SPANS)
        bytes += P36_PAYLOAD_VISION_FIXED_BYTES +
                 (uint64_t)s->vision_count * P36_PAYLOAD_VISION_SPAN_BYTES;
    return bytes;
}

int p36_session_write_staged_payload(const p36_session_payload_file *payload,
                                     FILE *fp, char *err, size_t errlen) {
    if (!payload || !payload->path || !fp) {
        p36_payload_set_err(err, errlen, "invalid staged session payload");
        return 1;
    }
    FILE *src = fopen(payload->path, "rb");
    if (!src) {
        p36_payload_set_err(err, errlen, "failed to open staged session payload");
        return 1;
    }
    int rc = p36_payload_copy_file_bytes(src, fp, payload->bytes, err, errlen);
    if (fclose(src) != 0 && rc == 0) {
        p36_payload_set_err(err, errlen, "failed to close staged session payload");
        return 1;
    }
    return rc;
}

void p36_session_payload_file_free(p36_session_payload_file *payload) {
    if (!payload) return;
    if (payload->path) {
        unlink(payload->path);
        free(payload->path);
    }
    memset(payload, 0, sizeof(*payload));
}

/* A Qwen4 pipeline-stage session holds state for its own layers only.  The payload format covers every
 * layer, so save and load refuse such a session (per-stage checkpoints are separate work). */
static bool p36_session_is_qwen4_stage(const p36_session *s) {
#ifndef P36_NO_GPU
    const p36_vulkan_runtime *rt = s && s->engine && s->engine->variant == P36_VARIANT_QWEN4EXP &&
                                   p36_engine_uses_vulkan_runtime(s->engine)
        ? (const p36_vulkan_runtime *)s->runtime : NULL;
    return rt && (rt->layer_lo != 0u || rt->layer_hi != P36_N_LAYER);
#else
    (void)s;
    return false;
#endif
}

int p36_session_stage_payload(p36_session *s, p36_session_payload_file *out,
                              char *err, size_t errlen) {
    if (!out) {
        p36_payload_set_err(err, errlen, "invalid session payload staging request");
        return 1;
    }
    memset(out, 0, sizeof(*out));
    if (p36_session_is_qwen4_stage(s)) {
        p36_payload_set_err(err, errlen, "a Qwen4 stage session has no full-model payload");
        return 1;
    }
    if (!s || !s->checkpoint_valid) {
        p36_payload_set_err(err, errlen, "session has no valid checkpoint to stage");
        return 1;
    }

    const char *tmpdir = getenv("TMPDIR");
    if (!tmpdir || !tmpdir[0]) tmpdir = "/tmp";
    size_t tmpl_len = strlen(tmpdir) + sizeof("/p36-session-payload.XXXXXX");
    char *tmpl = xmalloc(tmpl_len);
    snprintf(tmpl, tmpl_len, "%s/p36-session-payload.XXXXXX", tmpdir);
    int fd = mkstemp(tmpl);
    if (fd < 0) {
        free(tmpl);
        p36_payload_set_err(err, errlen, "failed to create staged session payload");
        return 1;
    }
    FILE *fp = fdopen(fd, "wb");
    if (!fp) {
        int saved = errno;
        close(fd);
        unlink(tmpl);
        free(tmpl);
        if (err && errlen)
            snprintf(err, errlen, "failed to open staged session payload: %s",
                     strerror(saved));
        return 1;
    }

    int rc = p36_session_save_payload(s, fp, err, errlen);
    if (rc == 0 && fflush(fp) != 0) {
        p36_payload_set_err(err, errlen, "failed to flush staged session payload");
        rc = 1;
    }
    off_t pos = -1;
    if (rc == 0) {
        pos = ftello(fp);
        if (pos < 0) {
            p36_payload_set_err(err, errlen, "failed to measure staged session payload");
            rc = 1;
        }
    }
    if (fclose(fp) != 0 && rc == 0) {
        p36_payload_set_err(err, errlen, "failed to close staged session payload");
        rc = 1;
    }
    if (rc != 0) {
        unlink(tmpl);
        free(tmpl);
        return 1;
    }
    out->path = p36_strdup(tmpl);
    out->bytes = (uint64_t)pos;
    free(tmpl);
    return 0;
}

static int p36_session_save_payload_body(p36_session *s, FILE *fp, char *err, size_t errlen) {
    if (!s || !fp) {
        if (err && errlen) snprintf(err, errlen, "invalid payload save arguments");
        return 1;
    }
    if (!s->checkpoint_valid) {
        p36_payload_set_err(err, errlen, "session has no valid checkpoint to save");
        return 1;
    }
    if (s->engine && s->engine->qpool) return q4pool_payload_save(s, fp, err, errlen) == 0 ? 0 : 1;   /* pool payload */
    if (p36_session_is_qwen4_stage(s)) {
        p36_payload_set_err(err, errlen, "a Qwen4 stage session has no full-model payload");
        return 1;
    }
    /* A cheap rewind to the start of the verified tail restores the state but not
     * the logits; rt->logits then holds the verifier's rows, and a payload that
     * stored them would answer an identical prompt with the wrong next token. */
    if (s->logits_stale) {
        p36_payload_set_err(err, errlen, "checkpoint logits are stale after a speculative rollback");
        return 1;
    }
    uint32_t rows = (uint32_t)s->checkpoint.len;
    bool typed = s->engine &&
        (s->engine->cache_type_k != P36_KV_CACHE_F16 ||
         s->engine->cache_type_v != P36_KV_CACHE_F16);
    const bool sealkv = s->engine && p36_kv_is_sealkv(s->engine->cache_type_k);
    uint32_t h[P36_PAYLOAD_U32_FIELDS_TYPED_KV] = {
        P36_PAYLOAD_MAGIC,
        sealkv ? P36_PAYLOAD_VERSION_SEALKV : typed ? P36_PAYLOAD_VERSION_TYPED_KV : P36_PAYLOAD_VERSION,
        (uint32_t)s->ctx_size,
        s->engine && s->engine->backend == P36_BACKEND_CPU ?
            ((p36_cpu_runtime *)s->runtime)->prefill_cap :
#ifndef P36_NO_GPU
            ((p36_vulkan_runtime *)s->runtime)->prefill_cap,
#else
            0,
#endif
        rows,
        P36_N_VOCAB,
        P36_N_LAYER,
        P36_N_HEAD_KV,
        P36_N_HEAD_DIM,
        P36_N_VALUE_DIM,
        P36_N_SSM_CONV,
        P36_N_SSM_CONV_DIM,
        P36_N_SSM_STATE,
        P36_N_SSM_DT_RANK,
        s->engine ? (uint32_t)s->engine->cache_type_k : 0,
        s->engine ? (uint32_t)s->engine->cache_type_v : 0,
    };
    uint32_t nfields = typed ? P36_PAYLOAD_U32_FIELDS_TYPED_KV : P36_PAYLOAD_U32_FIELDS;
    for (uint32_t i = 0; i < nfields; i++) {
        if (p36_payload_write_u32(fp, h[i], err, errlen) != 0) return 1;
    }
    if (p36_payload_write_bytes(fp, s->checkpoint.v,
                                (uint64_t)rows * sizeof(int32_t),
                                err, errlen) != 0) return 1;
    if (s->engine->backend == P36_BACKEND_CPU) {
        p36_cpu_runtime *rt = (p36_cpu_runtime *)s->runtime;
        if (!rt) return p36_unsupported_runtime(err, errlen);
        if (p36_payload_write_bytes(fp, s->logits,
                                    (uint64_t)P36_N_VOCAB * sizeof(float),
                                    err, errlen) != 0) return 1;
        for (uint32_t il = 0; il < P36_N_LAYER; il++) {
            if (p36_layer_is_full_attention(il)) {
                p36_full_attn_cache *c = &rt->full[il];
                if (!c->k || !c->v || c->len < rows) {
                    p36_payload_set_err(err, errlen, "CPU KV cache is shorter than checkpoint");
                    return 1;
                }
                if (p36_payload_write_u32(fp, rows, err, errlen) != 0 ||
                    p36_payload_write_bytes(fp, c->k, p36_full_k_bytes(rows, c->type_k), err, errlen) != 0 ||
                    p36_payload_write_bytes(fp, c->v, p36_full_v_bytes(rows, c->type_v), err, errlen) != 0)
                    return 1;
            } else {
                p36_recurrent_cache *c = &rt->recurrent[il];
                if (p36_payload_write_bytes(fp, c->conv, p36_recurrent_conv_bytes(), err, errlen) != 0 ||
                    p36_payload_write_bytes(fp, c->state, p36_recurrent_state_bytes(), err, errlen) != 0)
                    return 1;
            }
        }
        return 0;
    }
#ifdef P36_NO_GPU
    return p36_unsupported_runtime(err, errlen);
#else
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    if (!rt) return p36_unsupported_runtime(err, errlen);
    if (rt->mflashkv) {
        p36_payload_set_err(err, errlen, "session payload save is not supported with --nvme-kv-ram-mib");
        return 1;
    }
    if (s->logits_host_valid) {
        if (p36_payload_write_bytes(fp, s->logits,
                                    (uint64_t)P36_N_VOCAB * sizeof(float),
                                    err, errlen) != 0) return 1;
    } else if (p36_payload_write_tensor(fp, rt->logits,
                                        (uint64_t)P36_N_VOCAB * sizeof(float),
                                        err, errlen) != 0) {
        return 1;
    }
    if (s->engine && s->engine->variant == P36_VARIANT_INKLING2_LOOP) {
        p36_inkling2_runtime *ink = (p36_inkling2_runtime *)rt->ink;
        if (!ink) return p36_unsupported_runtime(err, errlen);
        const uint64_t conv_kv_bytes = 3ull * 1024ull * sizeof(float);
        const uint64_t conv_post_bytes = 3ull * 2304ull * sizeof(float);
        for (uint32_t il = 0; il < ink->n_logical; il++) {
            uint32_t kv_rows = ink->is_swa_logical[il]
                ? (rows < ink->swa_kv_cap ? rows : ink->swa_kv_cap)
                : ((rows + 31u) & ~31u);
            uint32_t cap = ink->is_swa_logical[il] ? ink->swa_kv_cap : ink->full_kv_cap;
            if (!ink->kv_k[il] || !ink->kv_v[il] || cap < kv_rows) {
                p36_payload_set_err(err, errlen, "Vulkan Inkling2 KV cache is shorter than checkpoint");
                return 1;
            }
            uint64_t kv_bytes = (uint64_t)kv_rows * p36_ink_kv_row_bytes();
            if (p36_payload_write_u32(fp, kv_rows, err, errlen) != 0 ||
                p36_payload_write_tensor(fp, ink->kv_k[il], kv_bytes, err, errlen) != 0 ||
                p36_payload_write_tensor(fp, ink->kv_v[il], kv_bytes, err, errlen) != 0 ||
                p36_payload_write_tensor(fp, ink->conv_k[il], conv_kv_bytes, err, errlen) != 0 ||
                p36_payload_write_tensor(fp, ink->conv_v[il], conv_kv_bytes, err, errlen) != 0 ||
                p36_payload_write_tensor(fp, ink->conv_attn_post[il], conv_post_bytes, err, errlen) != 0 ||
                p36_payload_write_tensor(fp, ink->conv_ffn_post[il], conv_post_bytes, err, errlen) != 0)
                return 1;
        }
        return 0;
    }
    if (s->engine && s->engine->variant == P36_VARIANT_MUSE_GLIMMER) {
        p36_mg_runtime *mg = (p36_mg_runtime *)rt->mg;
        if (!mg) return p36_unsupported_runtime(err, errlen);
        /* The KV buffers are private to the GPU: go through one host-visible buffer. */
        p36_gpu_tensor *host = p36_gpu_tensor_alloc_readback(rows * p36_mg_kv_row_bytes());
        int rc = host ? 0 : 1;
        if (!host) p36_payload_set_err(err, errlen, "out of memory for the Muse-Glimmer KV copy");
        for (uint32_t il = 0; il < mg->n_layer && rc == 0; il++) {
            const uint32_t kv_rows = p36_mg_payload_rows(il, rows);
            const uint64_t kv_bytes = kv_rows * p36_mg_kv_row_bytes();
            if (!mg->kv_k[il] || !mg->kv_v[il] || (!mg->is_swa[il] && mg->full_kv_cap < kv_rows)) {
                p36_payload_set_err(err, errlen, "Vulkan Muse-Glimmer KV cache is shorter than checkpoint");
                rc = 1;
                break;
            }
            rc = p36_payload_write_u32(fp, kv_rows, err, errlen);
            for (int v = 0; v < 2 && rc == 0; v++) {
                if (p36_gpu_tensor_copy(host, 0, v ? mg->kv_v[il] : mg->kv_k[il], 0, kv_bytes)) {
                    rc = p36_payload_write_tensor(fp, host, kv_bytes, err, errlen);
                } else {
                    p36_payload_set_err(err, errlen, "failed to copy the Muse-Glimmer KV cache");
                    rc = 1;
                }
            }
        }
        p36_gpu_tensor_free(host);
        return rc;
    }
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        if (p36_layer_is_full_attention(il)) {
            p36_vulkan_full_attn_cache *c = &rt->full[il];
            if (c->paged || !c->k || !c->v || c->cap < rows) {
                p36_payload_set_err(err, errlen, "Vulkan KV cache is shorter than checkpoint");
                return 1;
            }
            if (sealkv) {
                if (p36_payload_write_u32(fp, rows, err, errlen) != 0 ||
                    p36_payload_write_u32(fp, c->ring, err, errlen) != 0 ||
                    p36_payload_write_sealkv(fp, c->k, c->type_k, c->ring, rows, err, errlen) != 0 ||
                    p36_payload_write_sealkv(fp, c->v, c->type_v, c->ring, rows, err, errlen) != 0)
                    return 1;
                continue;
            }
            if (p36_payload_write_u32(fp, rows, err, errlen) != 0 ||
                p36_payload_write_tensor(fp, c->k, p36_full_k_bytes(rows, c->type_k), err, errlen) != 0 ||
                p36_payload_write_tensor(fp, c->v, p36_full_v_bytes(rows, c->type_v), err, errlen) != 0)
                return 1;
        } else {
            p36_vulkan_recurrent_cache *c = &rt->recurrent[il];
            if (p36_payload_write_tensor(fp, c->conv, p36_recurrent_conv_bytes(), err, errlen) != 0 ||
                p36_payload_write_recurrent_state(fp, c->state,
                                                  rt->recur_state_f16,
                                                  err, errlen) != 0)
                return 1;
        }
    }
    if (p36_payload_has_q4(s) &&
        p36_q4_payload_walk(s, rows, P36_Q4W_WRITE, fp, NULL, NULL, err, errlen) != 0) return 1;
    return 0;
#endif
}

/* Public save entry point: the layer data from the body, then — for an
 * image-conditioned session — the vision state block (span identities and
 * the M-RoPE rope delta) so a load can restore the multimodal position
 * metadata instead of dropping it.  The block carries identity metadata
 * only, never embedding floats; see p36_payload_vision.h. */
int p36_session_save_payload(p36_session *s, FILE *fp, char *err, size_t errlen) {
    if (s && s->vision_state) {
        if (s->vision_open) {
            p36_payload_set_err(err, errlen, "cannot save a session while an image is being prefilled");
            return 1;
        }
        if (s->engine && s->engine->qpool) {
            p36_payload_set_err(err, errlen, "vision checkpoints are not supported on a qpool session");
            return 1;
        }
        if (s->vision_count == 0 || s->vision_count > P36_PAYLOAD_VISION_MAX_SPANS ||
            !s->vision_spans) {
            p36_payload_set_err(err, errlen, "session vision state has no recordable spans");
            return 1;
        }
    }
    int rc = p36_session_save_payload_body(s, fp, err, errlen);
    if (rc != 0) return rc;
    if (s->vision_state) {
        p36_payload_vision v;
        memset(&v, 0, sizeof(v));
        v.rope_delta = s->rope_delta;
        v.count = (uint32_t)s->vision_count;
        for (size_t i = 0; i < s->vision_count; i++) {
            const p36_vision_span *sp = &s->vision_spans[i];
            v.span[i].token_start = sp->token_start;
            v.span[i].token_count = sp->embedding.token_count;
            v.span[i].grid_width = sp->embedding.grid_width;
            v.span[i].grid_height = sp->embedding.grid_height;
            memcpy(v.span[i].fingerprint, sp->embedding.fingerprint, 32);
        }
        if (p36_payload_vision_write(fp, &v, err, errlen) != 0) return 1;
    }
    return 0;
}

int p36_session_save_payload_ram(p36_session *s, FILE *fp, char *err, size_t errlen) {
    if (s && s->engine && s->engine->qpool) {
        if (!fp || !s->checkpoint_valid) {
            p36_payload_set_err(err, errlen, "session has no valid checkpoint to save");
            return 1;
        }
        if (s->vision_state) {
            p36_payload_set_err(err, errlen, "vision checkpoints are not supported on a qpool session");
            return 1;
        }
        return q4pool_payload_save_ram(s, fp, err, errlen) == 0 ? 0 : 1;
    }
    return p36_session_save_payload(s, fp, err, errlen);
}

/* Validate a loaded vision state block against the restored token history
 * and install it on the session.  Mirrors the span checks
 * p36_session_sync_vision runs on live input, so a corrupt or tampered
 * block fails fast instead of restoring position metadata that does not
 * match the KV rows. */
static int p36_session_restore_vision(p36_session *s, const p36_payload_vision *v,
                                      char *err, size_t errlen) {
    if (!p36_engine_has_vision(s->engine) ||
        !p36_engine_uses_vulkan_runtime(s->engine)) {
        p36_payload_set_err(err, errlen,
            "image-conditioned checkpoint requires the Vulkan backend with a --vision sidecar loaded");
        return 1;
    }
    const int pad = s->engine->vocab.image_pad_id;
    const int vstart = s->engine->vocab.vision_start_id;
    const int vend = s->engine->vocab.vision_end_id;
    if (pad < 0 || vstart < 0 || vend < 0) {
        p36_payload_set_err(err, errlen, "checkpoint vision block but the model vocabulary has no image tokens");
        return 1;
    }
    const uint32_t rows = (uint32_t)s->checkpoint.len;
    uint64_t previous_end = 0;
    for (uint32_t k = 0; k < v->count; k++) {
        const p36_payload_vision_span *sp = &v->span[k];
        const uint64_t end = (uint64_t)sp->token_start + sp->token_count;
        if (!sp->token_count || !sp->grid_width || !sp->grid_height ||
            (uint64_t)sp->grid_width * sp->grid_height != sp->token_count ||
            sp->token_start == 0 || sp->token_start - 1u < previous_end ||
            end >= (uint64_t)rows ||
            s->checkpoint.v[sp->token_start - 1u] != vstart ||
            s->checkpoint.v[end] != vend) {
            p36_payload_set_err(err, errlen, "checkpoint vision span does not match its token history");
            return 1;
        }
        for (uint64_t i = sp->token_start; i < end; i++) {
            if (s->checkpoint.v[i] != pad) {
                p36_payload_set_err(err, errlen, "checkpoint vision span does not cover image tokens");
                return 1;
            }
        }
        previous_end = end + 1;
    }
    p36_vision_span *spans = malloc((size_t)v->count * sizeof(*spans));
    if (!spans) {
        p36_payload_set_err(err, errlen, "out of memory restoring vision state");
        return 1;
    }
    for (uint32_t k = 0; k < v->count; k++) {
        memset(&spans[k], 0, sizeof(spans[k]));
        spans[k].token_start = v->span[k].token_start;
        spans[k].embedding.token_count = v->span[k].token_count;
        spans[k].embedding.grid_width = v->span[k].grid_width;
        spans[k].embedding.grid_height = v->span[k].grid_height;
        memcpy(spans[k].embedding.fingerprint, v->span[k].fingerprint, 32);
        /* embedding.data stays NULL: identity metadata only, exactly what a
         * live sync_vision stores; embedding floats are never persisted. */
    }
    free(s->vision_spans);
    s->vision_spans = spans;
    s->vision_count = v->count;
    s->rope_delta = v->rope_delta;
    s->vision_state = true;
    s->vision_open = false;
    return 0;
}

static int p36_session_load_payload_impl(p36_session *s, FILE *fp, uint64_t payload_bytes, char *err, size_t errlen) {
    if (!s || !fp) {
        if (err && errlen) snprintf(err, errlen, "invalid payload load arguments");
        return 1;
    }
    uint64_t remaining = payload_bytes;
    uint32_t magic = 0, version = 0, third = 0;
    if (p36_payload_read_u32(fp, &magic, &remaining, err, errlen) != 0 ||
        p36_payload_read_u32(fp, &version, &remaining, err, errlen) != 0 ||
        p36_payload_read_u32(fp, &third, &remaining, err, errlen) != 0)
    {
        if (err && errlen) snprintf(err, errlen, "failed to read session payload header");
        return 1;
    }
    if (magic != P36_PAYLOAD_MAGIC) {
        if (err && errlen) snprintf(err, errlen, "unsupported session payload format");
        return 1;
    }
    if (version == P36_PAYLOAD_VERSION_TOKEN_ONLY) {
        uint32_t n_tokens = third;
        if (n_tokens >= (uint32_t)s->ctx_size) {
            p36_payload_set_err(err, errlen, "token-only checkpoint does not fit current context");
            return 1;
        }
        if (remaining != (uint64_t)n_tokens * sizeof(int32_t)) {
            if (err && errlen) snprintf(err, errlen, "mismatched token-only payload size");
            return 1;
        }
        p36_tokens prompt = {0};
        for (uint32_t i = 0; i < n_tokens; i++) {
            int32_t tok = 0;
            if (p36_payload_read_bytes(fp, &tok, sizeof(tok), &remaining, err, errlen) != 0) {
                p36_tokens_free(&prompt);
                return 1;
            }
            p36_tokens_push(&prompt, tok);
        }
        s->checkpoint.len = 0;
        s->checkpoint_valid = false;
        int rc = prompt.len ? p36_session_sync(s, &prompt, err, errlen) : 0;
        if (!prompt.len) p36_session_reset_runtime(s);
        p36_tokens_free(&prompt);
        if (rc != 0) return 1;
        s->checkpoint_valid = true;
        return 0;
    }
    if (version != P36_PAYLOAD_VERSION && version != P36_PAYLOAD_VERSION_TYPED_KV &&
        version != P36_PAYLOAD_VERSION_SEALKV) {
        if (err && errlen) snprintf(err, errlen, "unsupported session payload version");
        return 1;
    }
    const bool sealkv = version == P36_PAYLOAD_VERSION_SEALKV;

    uint32_t nfields = version != P36_PAYLOAD_VERSION ?
        P36_PAYLOAD_U32_FIELDS_TYPED_KV : P36_PAYLOAD_U32_FIELDS;
    uint32_t h[P36_PAYLOAD_U32_FIELDS_TYPED_KV] = {0};
    h[0] = magic;
    h[1] = version;
    h[2] = third;
    for (uint32_t i = 3; i < nfields; i++) {
        if (p36_payload_read_u32(fp, &h[i], &remaining, err, errlen) != 0) return 1;
    }
    uint32_t saved_ctx = h[2];
    uint32_t n_tokens = h[4];
    if (saved_ctx > (uint32_t)s->ctx_size || n_tokens >= (uint32_t)s->ctx_size) {
        p36_payload_set_err(err, errlen, "KV checkpoint does not fit current context");
        return 1;
    }
    if (h[5] != P36_N_VOCAB || h[6] != P36_N_LAYER ||
        h[7] != P36_N_HEAD_KV || h[8] != P36_N_HEAD_DIM ||
        h[9] != P36_N_VALUE_DIM || h[10] != P36_N_SSM_CONV ||
        h[11] != P36_N_SSM_CONV_DIM || h[12] != P36_N_SSM_STATE ||
        h[13] != P36_N_SSM_DT_RANK)
    {
        p36_payload_set_err(err, errlen, "KV checkpoint was written for a different p36 layout");
        return 1;
    }
    p36_kv_cache_type payload_type_k = version != P36_PAYLOAD_VERSION ?
        (p36_kv_cache_type)h[14] : P36_KV_CACHE_F16;
    p36_kv_cache_type payload_type_v = version != P36_PAYLOAD_VERSION ?
        (p36_kv_cache_type)h[15] : P36_KV_CACHE_F16;
    /* SealKV types come only with the SealKV version, the others only without it */
    const bool types_ok = sealkv ?
        p36_kv_is_sealkv(payload_type_k) && p36_kv_is_sealkv(payload_type_v) :
        payload_type_k <= P36_KV_CACHE_Q4_0 && payload_type_v <= P36_KV_CACHE_Q4_0;
    if (!types_ok ||
        !s->engine ||
        s->engine->cache_type_k != payload_type_k ||
        s->engine->cache_type_v != payload_type_v)
    {
        p36_payload_set_err(err, errlen, "KV checkpoint was written with a different cache type");
        return 1;
    }
#ifndef P36_NO_GPU
    /* SealKV: the ring size comes from the prefill chunk size (h[3]); the ring rows load as they are */
    if (sealkv && (s->engine->backend == P36_BACKEND_CPU || !s->runtime ||
                   p36_sealkv_ring(h[3]) != p36_sealkv_ring(((p36_vulkan_runtime *)s->runtime)->prefill_cap))) {
        p36_payload_set_err(err, errlen, "KV checkpoint SealKV ring differs (another prefill chunk size)");
        return 1;
    }
    if (s->engine->backend != P36_BACKEND_CPU && s->runtime &&
        ((const p36_vulkan_runtime *)s->runtime)->mflashkv != NULL) {
        p36_payload_set_err(err, errlen, "session payload load is not supported with --nvme-kv-ram-mib");
        return 1;
    }
#endif

    /* From here the live state is overwritten: drop vision spans, rope_delta and
     * any pending MTP draft along with the checkpoint, not just the tokens. */
    p36_session_invalidate(s);
    if (!p36_session_reserve_kv(s, n_tokens, 0)) {
        p36_payload_set_err(err, errlen, "failed to grow KV cache for checkpoint");
        return 1;
    }
    for (uint32_t i = 0; i < n_tokens; i++) {
        int32_t tok = 0;
        if (p36_payload_read_bytes(fp, &tok, sizeof(tok), &remaining, err, errlen) != 0) return 1;
        p36_tokens_push(&s->checkpoint, tok);
    }
    if (s->engine->backend == P36_BACKEND_CPU) {
        p36_cpu_runtime *rt = (p36_cpu_runtime *)s->runtime;
        if (!rt) return p36_unsupported_runtime(err, errlen);
        if (p36_payload_read_bytes(fp, s->logits,
                                   (uint64_t)P36_N_VOCAB * sizeof(float),
                                   &remaining, err, errlen) != 0) return 1;
        s->logits_host_valid = true;
        s->gpu_top2_valid = false;
        s->spec_bonus_valid = false;
        for (uint32_t il = 0; il < P36_N_LAYER; il++) {
            if (p36_layer_is_full_attention(il)) {
                uint32_t rows = 0;
                p36_full_attn_cache *c = &rt->full[il];
                if (p36_payload_read_u32(fp, &rows, &remaining, err, errlen) != 0) return 1;
                if (rows != n_tokens || rows > c->cap) {
                    p36_payload_set_err(err, errlen, "KV checkpoint full-attention length mismatch");
                    return 1;
                }
                c->len = rows;
                if (p36_payload_read_bytes(fp, c->k, p36_full_k_bytes(rows, c->type_k), &remaining, err, errlen) != 0 ||
                    p36_payload_read_bytes(fp, c->v, p36_full_v_bytes(rows, c->type_v), &remaining, err, errlen) != 0)
                    return 1;
            } else {
                p36_recurrent_cache *c = &rt->recurrent[il];
                if (p36_payload_read_bytes(fp, c->conv, p36_recurrent_conv_bytes(), &remaining, err, errlen) != 0 ||
                    p36_payload_read_bytes(fp, c->state, p36_recurrent_state_bytes(), &remaining, err, errlen) != 0)
                    return 1;
            }
        }
    } else {
#ifdef P36_NO_GPU
        return p36_unsupported_runtime(err, errlen);
#else
        p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
        if (!rt) return p36_unsupported_runtime(err, errlen);
        if (p36_payload_read_tensor(rt->logits, fp,
                                    (uint64_t)P36_N_VOCAB * sizeof(float),
                                    &remaining, err, errlen) != 0) return 1;
        s->logits_host_valid = false;
        s->gpu_top2_valid = false;
        s->spec_bonus_valid = false;
        if (s->engine && s->engine->variant == P36_VARIANT_INKLING2_LOOP) {
            p36_inkling2_runtime *ink = (p36_inkling2_runtime *)rt->ink;
            if (!ink) return p36_unsupported_runtime(err, errlen);
            const uint64_t conv_kv_bytes = 3ull * 1024ull * sizeof(float);
            const uint64_t conv_post_bytes = 3ull * 2304ull * sizeof(float);
            for (uint32_t il = 0; il < ink->n_logical; il++) {
                uint32_t expected_rows = ink->is_swa_logical[il]
                    ? (n_tokens < ink->swa_kv_cap ? n_tokens : ink->swa_kv_cap)
                    : ((n_tokens + 31u) & ~31u);
                uint32_t cap = ink->is_swa_logical[il] ? ink->swa_kv_cap : ink->full_kv_cap;
                uint32_t kv_rows = 0;
                if (p36_payload_read_u32(fp, &kv_rows, &remaining, err, errlen) != 0) return 1;
                if (kv_rows != expected_rows || kv_rows > cap) {
                    p36_payload_set_err(err, errlen, "KV checkpoint Inkling2 KV length mismatch");
                    return 1;
                }
                uint64_t kv_bytes = (uint64_t)kv_rows * p36_ink_kv_row_bytes();
                if (p36_payload_read_tensor(ink->kv_k[il], fp, kv_bytes, &remaining, err, errlen) != 0 ||
                    p36_payload_read_tensor(ink->kv_v[il], fp, kv_bytes, &remaining, err, errlen) != 0 ||
                    p36_payload_read_tensor(ink->conv_k[il], fp, conv_kv_bytes, &remaining, err, errlen) != 0 ||
                    p36_payload_read_tensor(ink->conv_v[il], fp, conv_kv_bytes, &remaining, err, errlen) != 0 ||
                    p36_payload_read_tensor(ink->conv_attn_post[il], fp, conv_post_bytes, &remaining, err, errlen) != 0 ||
                    p36_payload_read_tensor(ink->conv_ffn_post[il], fp, conv_post_bytes, &remaining, err, errlen) != 0)
                    return 1;
            }
        } else if (s->engine && s->engine->variant == P36_VARIANT_MUSE_GLIMMER) {
            p36_mg_runtime *mg = (p36_mg_runtime *)rt->mg;
            if (!mg) return p36_unsupported_runtime(err, errlen);
            p36_gpu_tensor *host = p36_gpu_tensor_alloc_uninitialized(n_tokens * p36_mg_kv_row_bytes());
            int rc = host ? 0 : 1;
            if (!host) p36_payload_set_err(err, errlen, "out of memory for the Muse-Glimmer KV copy");
            for (uint32_t il = 0; il < mg->n_layer && rc == 0; il++) {
                const uint64_t kv_bytes = p36_mg_payload_rows(il, n_tokens) * p36_mg_kv_row_bytes();
                uint32_t kv_rows = 0;
                if ((rc = p36_payload_read_u32(fp, &kv_rows, &remaining, err, errlen)) != 0) break;
                if (kv_rows != p36_mg_payload_rows(il, n_tokens) || !mg->kv_k[il] || !mg->kv_v[il] ||
                    (!mg->is_swa[il] && kv_rows > mg->full_kv_cap)) {
                    p36_payload_set_err(err, errlen, "KV checkpoint Muse-Glimmer KV length mismatch");
                    rc = 1;
                    break;
                }
                for (int v = 0; v < 2 && rc == 0; v++) {
                    rc = p36_payload_read_tensor(host, fp, kv_bytes, &remaining, err, errlen);
                    if (rc == 0 && !p36_gpu_tensor_copy(v ? mg->kv_v[il] : mg->kv_k[il], 0, host, 0, kv_bytes)) {
                        p36_payload_set_err(err, errlen, "failed to copy the Muse-Glimmer KV cache");
                        rc = 1;
                    }
                }
            }
            if (rc == 0) p36_gpu_synchronize();
            p36_gpu_tensor_free(host);
            if (rc != 0) return 1;
        } else {
            for (uint32_t il = 0; il < P36_N_LAYER; il++) {
                if (p36_layer_is_full_attention(il)) {
                    uint32_t rows = 0;
                    p36_vulkan_full_attn_cache *c = &rt->full[il];
                    if (p36_payload_read_u32(fp, &rows, &remaining, err, errlen) != 0) return 1;
                    if (c->paged || !c->k || !c->v || rows != n_tokens || rows > c->cap) {
                        p36_payload_set_err(err, errlen, "KV checkpoint full-attention length mismatch");
                        return 1;
                    }
                    if (sealkv) {
                        uint32_t ring = 0;
                        if (p36_payload_read_u32(fp, &ring, &remaining, err, errlen) != 0) return 1;
                        if (ring != c->ring) {
                            p36_payload_set_err(err, errlen, "KV checkpoint SealKV ring differs");
                            return 1;
                        }
                        if (p36_payload_read_tensor(c->k, fp, p36_sealkv_bytes(c->type_k, ring, rows), &remaining, err, errlen) != 0 ||
                            p36_payload_read_tensor(c->v, fp, p36_sealkv_bytes(c->type_v, ring, rows), &remaining, err, errlen) != 0)
                            return 1;
                        continue;
                    }
                    if (p36_payload_read_tensor(c->k, fp, p36_full_k_bytes(rows, c->type_k), &remaining, err, errlen) != 0 ||
                        p36_payload_read_tensor(c->v, fp, p36_full_v_bytes(rows, c->type_v), &remaining, err, errlen) != 0)
                        return 1;
                } else {
                    p36_vulkan_recurrent_cache *c = &rt->recurrent[il];
                    if (p36_payload_read_tensor(c->conv, fp, p36_recurrent_conv_bytes(), &remaining, err, errlen) != 0 ||
                        p36_payload_read_recurrent_state(c->state, fp,
                                                         rt->recur_state_f16,
                                                         &remaining, err, errlen) != 0)
                        return 1;
                }
            }
            if (p36_payload_has_q4(s) &&
                p36_q4_payload_walk(s, n_tokens, P36_Q4W_READ, fp, NULL, &remaining, err, errlen) != 0)
                return 1;
        }
#endif
    }
    if (remaining != 0) {
        /* Optional vision state block, appended by p36_session_save_payload
         * for image-conditioned sessions.  Payloads written before it existed
         * end exactly after the layer data (remaining == 0) and load
         * unchanged; readers from before this block existed reject vision
         * payloads with their "trailing bytes in session payload" error
         * instead of misreading them. */
        p36_payload_vision v;
        if (p36_payload_vision_read(fp, remaining, &v, err, errlen) != 0 ||
            p36_session_restore_vision(s, &v, err, errlen) != 0) {
            p36_session_invalidate(s);
            return 1;
        }
        remaining = 0;
    }
    s->checkpoint_valid = true;
    return 0;
}

int p36_session_load_payload(p36_session *s, FILE *fp, uint64_t payload_bytes, char *err, size_t errlen) {
    if (s && s->engine && s->engine->qpool) {   /* pool payload: S1 record here, the workers load theirs by key */
        int rc = q4pool_payload_load(s, fp, payload_bytes, err, errlen) == 0 ? 0 : 1;
        if (rc == 0) P36_SESSION_ASSERT(s, "load_payload");
        return rc;
    }
    if (p36_session_is_qwen4_stage(s)) {
        p36_payload_set_err(err, errlen, "a Qwen4 stage session has no full-model payload");
        return 1;
    }
    int rc = p36_session_load_payload_impl(s, fp, payload_bytes, err, errlen);
    /* A load that fails after pushing tokens leaves valid=false with len>0
     * (BROKEN); make that an explicit empty session instead. */
    if (rc != 0 && s && !s->checkpoint_valid && s->checkpoint.len > 0) p36_session_invalidate(s);
    if (rc == 0) P36_SESSION_ASSERT(s, "load_payload");
    return rc;
}


/* ---- per-stage checkpoint: snapshot and restore of a layer range (docs/distributed-inference.md) ---- */
#define P36_STAGE_CKPT_MAGIC 0x31504b43u   /* "CKP1" */
/* parts: P36_CKPT_KV full-attention KV rows [kv_from, rows) (append-only), P36_CKPT_TAIL SWA rings + conv state (replaced at every checkpoint) */
#ifndef P36_NO_GPU
static int p36_payload_write_tensor_at(FILE *fp, const p36_gpu_tensor *tensor, uint64_t base, uint64_t bytes,
                                       char *err, size_t errlen) {
    unsigned char *buf = malloc(P36_KV_IO_CHUNK);
    uint64_t off = 0;
    if (!buf) {
        p36_payload_set_err(err, errlen, "out of memory for GPU session payload");
        return 1;
    }
    while (off < bytes) {
        uint64_t n = bytes - off;
        if (n > P36_KV_IO_CHUNK) n = P36_KV_IO_CHUNK;
        if (!p36_gpu_tensor_read(tensor, base + off, buf, n) || fwrite(buf, 1, (size_t)n, fp) != n) {
            free(buf);
            p36_payload_set_err(err, errlen, "failed to write GPU session payload");
            return 1;
        }
        off += n;
    }
    free(buf);
    return 0;
}

static int p36_payload_read_tensor_at(p36_gpu_tensor *tensor, FILE *fp, uint64_t base, uint64_t bytes,
                                      uint64_t *remaining, char *err, size_t errlen) {
    uint64_t off = 0;
    if (*remaining < bytes) {
        p36_payload_set_err(err, errlen, "truncated stage checkpoint");
        return 1;
    }
    unsigned char *buf = malloc(P36_KV_IO_CHUNK);
    if (!buf) {
        p36_payload_set_err(err, errlen, "out of memory for stage checkpoint");
        return 1;
    }
    while (off < bytes) {
        uint64_t n = bytes - off;
        if (n > P36_KV_IO_CHUNK) n = P36_KV_IO_CHUNK;
        if (fread(buf, 1, (size_t)n, fp) != n || !p36_gpu_tensor_write(tensor, base + off, buf, n)) {
            free(buf);
            p36_payload_set_err(err, errlen, "failed to restore stage checkpoint tensor");
            return 1;
        }
        off += n;
    }
    free(buf);
    *remaining -= bytes;
    return 0;
}

static p36_inkling2_runtime *p36_stage_ckpt_ink(p36_session *s, uint32_t il_start, uint32_t il_end, p36_vulkan_runtime **rt_out,
                                                char *err, size_t errlen) {
    if (!s || !s->engine || s->engine->variant != P36_VARIANT_INKLING2_LOOP || !s->runtime) {
        p36_payload_set_err(err, errlen, "stage checkpoint needs an Inkling2 Vulkan session");
        return NULL;
    }
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    p36_inkling2_runtime *ink = (p36_inkling2_runtime *)rt->ink;
    if (!ink || il_start >= il_end || il_end > ink->n_logical) {
        p36_payload_set_err(err, errlen, "stage checkpoint: bad layer range");
        return NULL;
    }
    *rt_out = rt;
    return ink;
}

int p36_inkling2_stage_snapshot(p36_session *s, uint32_t il_start, uint32_t il_end, uint32_t kv_from, uint32_t parts,
                                FILE *fp, char *err, size_t errlen) {
    p36_vulkan_runtime *rt = NULL;
    p36_inkling2_runtime *ink = p36_stage_ckpt_ink(s, il_start, il_end, &rt, err, errlen);
    if (!ink || !fp) return 1;
    if ((parts & ~(P36_CKPT_KV | P36_CKPT_TAIL)) != 0u || parts == 0u) {
        p36_payload_set_err(err, errlen, "stage checkpoint: bad parts");
        return 1;
    }
    if (!s->checkpoint_valid || s->checkpoint.len <= 0) {
        p36_payload_set_err(err, errlen, "stage checkpoint: session has no valid checkpoint");
        return 1;
    }
    const uint32_t rows = (uint32_t)s->checkpoint.len;
    const uint32_t padded = (rows + 31u) & ~31u;
    const uint32_t from = kv_from & ~31u;
    if (from > padded) {
        p36_payload_set_err(err, errlen, "stage checkpoint: kv_from is beyond the session");
        return 1;
    }
    const uint32_t hdr[9] = { P36_STAGE_CKPT_MAGIC, 2u, il_start, il_end, rows, from,
                              (uint32_t)s->engine->cache_type_k, (uint32_t)s->engine->cache_type_v, parts };
    for (int i = 0; i < 9; i++)
        if (p36_payload_write_u32(fp, hdr[i], err, errlen) != 0) return 1;
    const uint64_t conv_kv_bytes = 3ull * 1024ull * sizeof(float);
    const uint64_t conv_post_bytes = 3ull * 2304ull * sizeof(float);
    const uint64_t rowb = p36_ink_kv_row_bytes();
    for (uint32_t il = il_start; il < il_end; il++) {
        const bool swa = ink->is_swa_logical[il];
        const bool kv_here = (parts & P36_CKPT_KV) != 0u && !swa;       /* full-attention rows from `from` */
        const bool ring_here = (parts & P36_CKPT_TAIL) != 0u && swa;    /* the whole SWA ring */
        if (kv_here || ring_here) {
            const uint32_t start = swa ? 0u : from;
            const uint32_t count = swa ? (rows < ink->swa_kv_cap ? rows : ink->swa_kv_cap) : padded - from;
            const uint32_t cap = swa ? ink->swa_kv_cap : ink->full_kv_cap;
            if (!ink->kv_k[il] || !ink->kv_v[il] || cap < start + count) {
                p36_payload_set_err(err, errlen, "stage checkpoint: KV cache is shorter than the session");
                return 1;
            }
            if (p36_payload_write_u32(fp, start, err, errlen) != 0 || p36_payload_write_u32(fp, count, err, errlen) != 0 ||
                p36_payload_write_tensor_at(fp, ink->kv_k[il], (uint64_t)start * rowb, (uint64_t)count * rowb, err, errlen) != 0 ||
                p36_payload_write_tensor_at(fp, ink->kv_v[il], (uint64_t)start * rowb, (uint64_t)count * rowb, err, errlen) != 0)
                return 1;
        }
        if ((parts & P36_CKPT_TAIL) != 0u &&
            (p36_payload_write_tensor_at(fp, ink->conv_k[il], 0, conv_kv_bytes, err, errlen) != 0 ||
             p36_payload_write_tensor_at(fp, ink->conv_v[il], 0, conv_kv_bytes, err, errlen) != 0 ||
             p36_payload_write_tensor_at(fp, ink->conv_attn_post[il], 0, conv_post_bytes, err, errlen) != 0 ||
             p36_payload_write_tensor_at(fp, ink->conv_ffn_post[il], 0, conv_post_bytes, err, errlen) != 0))
            return 1;
    }
    return 0;
}

/* Apply one snapshot.  The session is NOT invalidated here (several ranges are applied into one session); p36_inkling2_ckpt_restore does it once when asked.
 * The caller supplies the exact byte length of the snapshot.  *rows_out is the position the snapshot was taken at. */
int p36_inkling2_stage_restore(p36_session *s, uint32_t il_start, uint32_t il_end, FILE *fp, uint64_t bytes,
                               uint32_t *rows_out, uint32_t *parts_out, char *err, size_t errlen) {
    p36_vulkan_runtime *rt = NULL;
    p36_inkling2_runtime *ink = p36_stage_ckpt_ink(s, il_start, il_end, &rt, err, errlen);
    if (!ink || !fp) return 1;
    uint64_t remaining = bytes;
    uint32_t h[9];
    for (int i = 0; i < 9; i++)
        if (p36_payload_read_u32(fp, &h[i], &remaining, err, errlen) != 0) return 1;
    if (h[0] != P36_STAGE_CKPT_MAGIC || h[1] != 2u || h[8] == 0u || (h[8] & ~(P36_CKPT_KV | P36_CKPT_TAIL)) != 0u || h[2] != il_start || h[3] != il_end ||
        h[6] != (uint32_t)s->engine->cache_type_k || h[7] != (uint32_t)s->engine->cache_type_v) {
        p36_payload_set_err(err, errlen, "stage checkpoint does not match this stage (range, version or cache type)");
        return 1;
    }
    const uint32_t rows = h[4], from = h[5];
    if (rows == 0 || rows >= (uint32_t)s->ctx_size || (from & 31u) != 0 || from > ((rows + 31u) & ~31u)) {
        p36_payload_set_err(err, errlen, "stage checkpoint: bad position");
        return 1;
    }
    const uint32_t padded = (rows + 31u) & ~31u;
    const uint32_t parts = h[8];
    if ((parts & P36_CKPT_KV) != 0u && padded > ink->full_kv_cap &&
        !p36_inkling2_vulkan_runtime_reserve_kv(rt, padded, ink->full_kv_limit, from)) {
        p36_payload_set_err(err, errlen, "stage checkpoint: failed to grow the KV cache");
        return 1;
    }
    const uint64_t conv_kv_bytes = 3ull * 1024ull * sizeof(float);
    const uint64_t conv_post_bytes = 3ull * 2304ull * sizeof(float);
    const uint64_t rowb = p36_ink_kv_row_bytes();
    for (uint32_t il = il_start; il < il_end; il++) {
        const bool swa = ink->is_swa_logical[il];
        const bool kv_here = (parts & P36_CKPT_KV) != 0u && !swa;
        const bool ring_here = (parts & P36_CKPT_TAIL) != 0u && swa;
        if (kv_here || ring_here) {
            const uint32_t exp_start = swa ? 0u : from;
            const uint32_t exp_count = swa ? (rows < ink->swa_kv_cap ? rows : ink->swa_kv_cap) : padded - from;
            uint32_t start = 0, count = 0;
            if (p36_payload_read_u32(fp, &start, &remaining, err, errlen) != 0 ||
                p36_payload_read_u32(fp, &count, &remaining, err, errlen) != 0)
                return 1;
            if (start != exp_start || count != exp_count || !ink->kv_k[il] || !ink->kv_v[il] ||
                (swa ? ink->swa_kv_cap : ink->full_kv_cap) < start + count) {
                p36_payload_set_err(err, errlen, "stage checkpoint: layer record does not match");
                return 1;
            }
            if (p36_payload_read_tensor_at(ink->kv_k[il], fp, (uint64_t)start * rowb, (uint64_t)count * rowb, &remaining, err, errlen) != 0 ||
                p36_payload_read_tensor_at(ink->kv_v[il], fp, (uint64_t)start * rowb, (uint64_t)count * rowb, &remaining, err, errlen) != 0)
                return 1;
        }
        if ((parts & P36_CKPT_TAIL) != 0u &&
            (p36_payload_read_tensor_at(ink->conv_k[il], fp, 0, conv_kv_bytes, &remaining, err, errlen) != 0 ||
             p36_payload_read_tensor_at(ink->conv_v[il], fp, 0, conv_kv_bytes, &remaining, err, errlen) != 0 ||
             p36_payload_read_tensor_at(ink->conv_attn_post[il], fp, 0, conv_post_bytes, &remaining, err, errlen) != 0 ||
             p36_payload_read_tensor_at(ink->conv_ffn_post[il], fp, 0, conv_post_bytes, &remaining, err, errlen) != 0))
            return 1;
    }
    if (remaining != 0) {
        p36_payload_set_err(err, errlen, "stage checkpoint: trailing bytes");
        return 1;
    }
    if (rows_out) *rows_out = rows;
    if (parts_out) *parts_out = parts;
    return 0;
}

/* Last step after the base and all deltas were applied: the session now stands at tokens[0..n). */
int p36_inkling2_stage_restore_finish(p36_session *s, const int32_t *tokens, uint32_t n, char *err, size_t errlen) {
    if (!s || !tokens || n == 0 || n >= (uint32_t)s->ctx_size) {
        p36_payload_set_err(err, errlen, "stage restore finish: bad arguments");
        return 1;
    }
    s->checkpoint.len = 0;
    for (uint32_t i = 0; i < n; i++) p36_tokens_push(&s->checkpoint, tokens[i]);
    s->spec_tail_valid = false;
    s->mtp_draft_valid = false;
    s->logits_stale = true;
    s->checkpoint_valid = true;
    return 0;
}
#else
int p36_inkling2_stage_snapshot(p36_session *s, uint32_t il_start, uint32_t il_end, uint32_t kv_from, uint32_t parts, FILE *fp, char *err, size_t errlen) {
    (void)s; (void)il_start; (void)il_end; (void)kv_from; (void)parts; (void)fp;
    p36_payload_set_err(err, errlen, "stage checkpoint needs the Vulkan backend");
    return 1;
}
int p36_inkling2_stage_restore(p36_session *s, uint32_t il_start, uint32_t il_end, FILE *fp, uint64_t bytes, uint32_t *rows_out, uint32_t *parts_out, char *err, size_t errlen) {
    (void)s; (void)il_start; (void)il_end; (void)fp; (void)bytes; (void)rows_out; (void)parts_out;
    p36_payload_set_err(err, errlen, "stage checkpoint needs the Vulkan backend");
    return 1;
}
int p36_inkling2_stage_restore_finish(p36_session *s, const int32_t *tokens, uint32_t n, char *err, size_t errlen) {
    (void)s; (void)tokens; (void)n;
    p36_payload_set_err(err, errlen, "stage checkpoint needs the Vulkan backend");
    return 1;
}
#endif


#include "p36_ckpt.h"
#ifndef P36_NO_GPU
int p36_inkling2_ckpt_take(p36_session *s, p36_ckpt_store *st, uint32_t il_start, uint32_t il_end, char *err, size_t errlen) {
    if (!s || !st || !s->checkpoint_valid || s->checkpoint.len <= 0) { p36_payload_set_err(err, errlen, "ckpt take: no valid session"); return -1; }
    if (p36_ckpt_busy(st)) return 1;
    const uint32_t rows = (uint32_t)s->checkpoint.len;
    uint32_t c_rows = 0, kv_end = 0;
    p36_ckpt_committed(st, &c_rows, &kv_end, NULL);
    if (c_rows > 0 && (c_rows >= rows || p36_ckpt_committed_hash(st) != p36_ckpt_hash_tokens(s->checkpoint.v, c_rows))) {
        p36_ckpt_reset(st);   /* another conversation took the slot, or it was rewound: start the chain again */
        kv_end = 0;
        c_rows = 0;
    }
    /* rows [c_rows, padded(c_rows)) were padding in the last part: start at the last full 32-row block */
    const uint32_t kv_from = c_rows ? (c_rows & ~31u) : kv_end;
    const uint32_t to = (rows + 31u) & ~31u;
    char *kv = NULL, *tail = NULL;
    size_t kv_len = 0, tail_len = 0;
    int rc = 0;
    if (to > kv_from) {
        FILE *f = open_memstream(&kv, &kv_len);
        if (!f) { p36_payload_set_err(err, errlen, "ckpt take: no memory stream"); return -1; }
        rc = p36_inkling2_stage_snapshot(s, il_start, il_end, kv_from, P36_CKPT_KV, f, err, errlen);
        fclose(f);
        if (rc != 0) { free(kv); return -1; }
    }
    FILE *g = open_memstream(&tail, &tail_len);
    if (!g) { free(kv); p36_payload_set_err(err, errlen, "ckpt take: no memory stream"); return -1; }
    rc = p36_inkling2_stage_snapshot(s, il_start, il_end, 0, P36_CKPT_TAIL, g, err, errlen);
    fclose(g);
    if (rc != 0) { free(kv); free(tail); return -1; }
    rc = p36_ckpt_submit(st, kv_from, to, kv, kv_len, tail, tail_len, rows, p36_ckpt_hash_tokens(s->checkpoint.v, rows));
    if (rc != 0) { free(kv); free(tail); if (rc < 0) p36_payload_set_err(err, errlen, "ckpt take: store refused the checkpoint"); return rc < 0 ? -1 : 1; }
    return 0;
}

int p36_inkling2_ckpt_restore(p36_session *s, const char *root, uint32_t slot, uint32_t il_start, uint32_t il_end, const int32_t *tokens, uint32_t n_tokens,
                              uint32_t want_rows, bool reset, uint32_t *rows_out, char *err, size_t errlen) {
    p36_ckpt_info info;
    int lr = p36_ckpt_load(root, slot, il_start, il_end, true, &info, err, errlen);
    if (lr == 1) return 1;
    if (lr != 0) return -1;
    int rc = -1;
    if (info.rows > n_tokens || (want_rows && info.rows != want_rows) || info.tok_hash != p36_ckpt_hash_tokens(tokens, info.rows)) {
        p36_payload_set_err(err, errlen, "ckpt restore: stored position or token hash does not match the history");
        rc = 1;
        goto done;
    }
    if (reset) p36_session_invalidate(s);   /* drops vision spans, rope_delta, the MTP draft and the token list along with the checkpoint */
    for (uint32_t i = 0; i <= info.n_kv; i++) {
        const char *nm = i < info.n_kv ? info.kv[i].name : info.tail_name;
        const uint64_t len = i < info.n_kv ? info.kv[i].len : info.tail_len;
        char path[640];
        snprintf(path, sizeof(path), "%s/%s", info.dir, nm);
        FILE *f = fopen(path, "rb");
        if (!f) { p36_payload_set_err(err, errlen, "ckpt restore: cannot open a checkpoint file"); goto done; }
        uint32_t rows = 0, parts = 0;
        int r = p36_inkling2_stage_restore(s, il_start, il_end, f, len, &rows, &parts, err, errlen);
        fclose(f);
        if (r != 0) goto done;
        const bool is_tail = i == info.n_kv;
        if (is_tail ? (rows != info.rows || parts != P36_CKPT_TAIL) : (((rows + 31u) & ~31u) != info.kv[i].to || parts != P36_CKPT_KV)) {
            p36_payload_set_err(err, errlen, "ckpt restore: a file does not match the manifest entry");
            goto done;
        }
    }
    if (p36_inkling2_stage_restore_finish(s, tokens, info.rows, err, errlen) != 0) goto done;
    if (rows_out) *rows_out = info.rows;
    rc = 0;
done:
    p36_ckpt_info_free(&info);
    return rc;
}
#else
int p36_inkling2_ckpt_take(p36_session *s, p36_ckpt_store *st, uint32_t il_start, uint32_t il_end, char *err, size_t errlen) {
    (void)s; (void)st; (void)il_start; (void)il_end; p36_payload_set_err(err, errlen, "needs the Vulkan backend"); return -1;
}
int p36_inkling2_ckpt_restore(p36_session *s, const char *root, uint32_t slot, uint32_t il_start, uint32_t il_end, const int32_t *tokens, uint32_t n_tokens,
                              uint32_t want_rows, bool reset, uint32_t *rows_out, char *err, size_t errlen) {
    (void)reset; (void)s; (void)root; (void)slot; (void)il_start; (void)il_end; (void)tokens; (void)n_tokens; (void)want_rows; (void)rows_out;
    p36_payload_set_err(err, errlen, "needs the Vulkan backend"); return -1;
}
#endif

int p36_session_save_snapshot(p36_session *s, p36_session_snapshot *snap, char *err, size_t errlen) {
    p36_payload_header hdr;
    uint64_t bytes;
    uint8_t *p;
    if (!s || !snap) {
        if (err && errlen) snprintf(err, errlen, "invalid snapshot save arguments");
        return 1;
    }
    bytes = sizeof(hdr) + (uint64_t)s->checkpoint.len * sizeof(int32_t);
    if (snap->cap < bytes) {
        snap->ptr = xrealloc(snap->ptr, (size_t)bytes);
        snap->cap = bytes;
    }
    hdr.magic = P36_PAYLOAD_MAGIC;
    hdr.version = P36_PAYLOAD_VERSION_TOKEN_ONLY;
    hdr.n_tokens = (uint32_t)s->checkpoint.len;
    memcpy(snap->ptr, &hdr, sizeof(hdr));
    p = snap->ptr + sizeof(hdr);
    if (hdr.n_tokens) memcpy(p, s->checkpoint.v, (size_t)hdr.n_tokens * sizeof(int32_t));
    snap->len = bytes;
    (void)err;
    (void)errlen;
    return 0;
}

int p36_session_load_snapshot(p36_session *s, const p36_session_snapshot *snap, char *err, size_t errlen) {
    const p36_payload_header *hdr;
    const int32_t *tok;
    if (!s || !snap || !snap->ptr || snap->len < sizeof(p36_payload_header)) {
        if (err && errlen) snprintf(err, errlen, "invalid snapshot payload");
        return 1;
    }
    hdr = (const p36_payload_header *)snap->ptr;
    if (hdr->magic != P36_PAYLOAD_MAGIC ||
        hdr->version != P36_PAYLOAD_VERSION_TOKEN_ONLY)
    {
        if (err && errlen) snprintf(err, errlen, "unsupported snapshot format");
        return 1;
    }
    if (snap->len != sizeof(*hdr) + (uint64_t)hdr->n_tokens * sizeof(int32_t)) {
        if (err && errlen) snprintf(err, errlen, "mismatched snapshot size");
        return 1;
    }
    tok = (const int32_t *)(snap->ptr + sizeof(*hdr));
    s->mtp_draft_valid = false;
    s->mtp_draft_token = -1;
    s->checkpoint.len = 0;
    s->checkpoint_valid = false;
    for (uint32_t i = 0; i < hdr->n_tokens; i++) p36_tokens_push(&s->checkpoint, tok[i]);
    if (s->checkpoint.len > 0) {
        p36_tokens prompt = {0};
        p36_tokens_copy(&prompt, &s->checkpoint);
        s->checkpoint.len = 0;
        s->checkpoint_valid = false;
        if (p36_session_sync(s, &prompt, err, errlen) != 0) {
            p36_tokens_free(&prompt);
            return 1;
        }
        p36_tokens_free(&prompt);
    } else {
        p36_session_reset_runtime(s);
    }
    s->checkpoint_valid = true;
    return 0;
}

void p36_session_snapshot_free(p36_session_snapshot *snap) {
    if (!snap) return;
    free(snap->ptr);
    memset(snap, 0, sizeof(*snap));
}

int p36_qwen35_n_layer(void) {
    return P36_N_LAYER;
}

int p36_qwen35_n_embd(void) {
    return P36_N_EMBD;
}

int p36_qwen35_n_vocab(void) {
    return P36_N_VOCAB;
}

int p36_engine_prefill_layers(p36_engine *e,
                              const p36_tokens *prompt,
                              int ctx_size,
                              float *layer_out,
                              float *logits,
                              char *err,
                              size_t errlen) {
    (void)e;
    (void)prompt;
    (void)ctx_size;
    (void)layer_out;
    (void)logits;
    return p36_unsupported_runtime(err, errlen);
}

int p36_compare_prefill_layers(p36_engine *p36_e,
                               p36_engine *other_e,
                               const p36_tokens *prompt,
                               int ctx_size,
                               float *p36_layer_out,
                               float *other_layer_out,
                               float *p36_logits,
                               float *other_logits,
                               char *err,
                               size_t errlen) {
    (void)p36_e;
    (void)other_e;
    (void)prompt;
    (void)ctx_size;
    (void)p36_layer_out;
    (void)other_layer_out;
    (void)p36_logits;
    (void)other_logits;
    return p36_unsupported_runtime(err, errlen);
}

/* Teacher-forced scoring for perplexity.  Runs tokens[0..len) through the
 * batched prefill graph with logits for every row, and for each position
 * p in [first, len) writes the negative log-likelihood of tokens[p] given
 * tokens[0..p), the argmax token, and the argmax probability.  Output arrays
 * hold len - first entries (any may be NULL except nll_out).  The session is
 * invalidated before and after: this is a measurement path, not a cache. */
int p36_session_score_tokens_rows(p36_session *s, const p36_tokens *tokens, int first,
                                  float *nll_out, int *argmax_out, float *pmax_out,
                                  p36_score_row_fn row_fn, void *row_ud,
                                  char *err, size_t errlen) {
    if (!s || !tokens || !nll_out || first < 1 || first >= tokens->len) {
        if (err && errlen) snprintf(err, errlen, "bad score arguments");
        return 1;
    }
#ifndef P36_NO_GPU
    if (!p36_engine_uses_vulkan_runtime(s->engine)) {
        if (err && errlen) snprintf(err, errlen, "scoring needs the Vulkan backend");
        return 1;
    }
    p36_engine *e = s->engine;
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    const uint32_t n_vocab = P36_N_VOCAB;
    uint32_t stride = n_vocab;
    if (e->variant == P36_VARIANT_INKLING2_LOOP && e->ink_hparams) {
        stride = ((const p36_inkling2_hparams *)e->ink_hparams)->n_vocab_padded;
    }
    uint32_t cap = rt ? rt->prefill_cap : 0u;
    if (!cap) {
        if (err && errlen) snprintf(err, errlen, "no Vulkan runtime");
        return 1;
    }
    if ((uint32_t)tokens->len < cap) cap = (uint32_t)tokens->len;
    /* Host-readable, not scratch: scratch can come from the device-private
     * pool, which has no host mapping, and these rows are read back. */
    p36_gpu_tensor *all = p36_gpu_tensor_alloc((uint64_t)cap * stride * sizeof(float));
    float *row = malloc((size_t)stride * sizeof(float) * cap);
    if (!all || !row) {
        p36_gpu_tensor_free(all);
        free(row);
        if (err && errlen) snprintf(err, errlen, "out of memory for %u-row logits", cap);
        return 1;
    }
    int rc = 0;
    p36_session_invalidate(s);
    p36_gpu_stream_expert_cache_reset_route_hotness();
    for (int i = 0; i < tokens->len && rc == 0; ) {
        int n = tokens->len - i;
        if (n > (int)cap) n = (int)cap;
        /* Row r predicts tokens[i + r + 1]; only keep rows feeding [first, len). */
        int r0 = first - 1 - i;
        if (r0 < 0) r0 = 0;
        int r1 = tokens->len - 1 - i;      /* exclusive */
        if (r1 > n) r1 = n;
        const bool want = r0 < r1;
        if (!p36_session_reserve_kv(s, (uint32_t)(i + n), (uint32_t)s->checkpoint.len) ||
            !p36_forward_tokens_vulkan_into(s, tokens->v + i, NULL, NULL, (uint32_t)n,
                                            (uint32_t)i, want ? all : NULL, want)) {
            if (err && errlen) snprintf(err, errlen, "score forward failed at token %d", i);
            rc = 1;
            break;
        }
        for (int j = 0; j < n; j++) p36_tokens_push(&s->checkpoint, tokens->v[i + j]);
        s->checkpoint_valid = true;
        if (want) {
            if (!p36_gpu_tensor_read(all, (uint64_t)r0 * stride * sizeof(float), row,
                                     (uint64_t)(r1 - r0) * stride * sizeof(float))) {
                if (err && errlen) snprintf(err, errlen, "logits readback failed");
                rc = 1;
                break;
            }
            for (int r = r0; r < r1; r++) {
                const float *lg = row + (size_t)(r - r0) * stride;
                const int target = tokens->v[i + r + 1];
                float mx = -INFINITY;
                int am = 0;
                for (uint32_t k = 0; k < n_vocab; k++) if (lg[k] > mx) { mx = lg[k]; am = (int)k; }
                double sum = 0.0;
                for (uint32_t k = 0; k < n_vocab; k++) sum += exp((double)lg[k] - mx);
                const double lse = (double)mx + log(sum);
                const int o = i + r + 1 - first;
                nll_out[o] = (target >= 0 && (uint32_t)target < n_vocab)
                    ? (float)(lse - lg[target]) : NAN;
                if (argmax_out) argmax_out[o] = am;
                if (pmax_out) pmax_out[o] = (float)exp((double)mx - lse);
                if (row_fn && row_fn(row_ud, o, lg, (int)n_vocab) != 0) {
                    if (err && errlen) snprintf(err, errlen, "score row callback failed at row %d", o);
                    rc = 1;
                    break;
                }
            }
        }
        i += n;
    }
    p36_gpu_tensor_free(all);
    free(row);
    p36_session_invalidate(s);
    return rc;
#else
    (void)argmax_out;
    (void)pmax_out;
    (void)row_fn;
    (void)row_ud;
    return p36_unsupported_runtime(err, errlen);
#endif
}

int p36_session_score_tokens(p36_session *s, const p36_tokens *tokens, int first,
                             float *nll_out, int *argmax_out, float *pmax_out,
                             char *err, size_t errlen) {
    return p36_session_score_tokens_rows(s, tokens, first, nll_out, argmax_out, pmax_out,
                                         NULL, NULL, err, errlen);
}
