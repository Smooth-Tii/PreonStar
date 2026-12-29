/* Qwen4 BCQ pipeline stages: run layers [il_start, il_end) of the Qwen4
 * forward on one engine, with the 4-stream residual q4_x as the boundary between stages.
 *
 * Boundary: p36_rpc_boundary v2, FP32, n_blocks 0, dim P36_QWEN4_BOUNDARY_DIM (4 x 2048).
 * Layout per row = rt->q4_x row: [stream][2048] f32.  32 KiB per token.
 *
 * Bit-identity with the full forward rests on these rules:
 *  - Row chunks: the caller runs the same row chunks as the full forward (prefill_cap rows per call).
 *  - Modes: verify and clover modes travel on the boundary (P36_RPC_F_VERIFY / _CLOVER) and every
 *        stage sets the same mode flags around its forward as the full path does.
 *  - MTP embed: the last stage embeds the tokens for the MTP KV fill itself (p36_qwen4_stage_rows).
 *  - FP32: the boundary is FP32 only.
 * Vision input (embeddings, M-RoPE positions) is out of scope here: the API takes token ids only.
 * The qwen35 multi-session batched decode (p36_sessions_eval_batch_vulkan) is never used.  A multi-row
 * stage_run_f runs its rows through the Qwen4 batched rows driver on this range when
 * p36_qwen4_batch_rows_supported holds (pool batch), else each row as its own
 * single-session forward. */

#include "p36_rpc_boundary.h"

#ifndef P36_NO_GPU

#define Q4S_FAIL(code, ...) \
    do { if (err && errlen) snprintf(err, errlen, __VA_ARGS__); ret = (code); goto done; } while (0)

enum { Q4S_MODE_NORMAL = 0, Q4S_MODE_VERIFY = 1, Q4S_MODE_CLOVER = 2 };

/* Common checks of every stage call.  Fills *rt_out. */
/* allow_vision: only the whole-model mark/rollback (core_qwen4_stage_snap.inc) takes vision sessions; the stage
 * forward cannot carry image rows. */
static int q4s_check_vis(p36_engine *e, p36_session *s, uint32_t il_start, uint32_t il_end,
                         p36_vulkan_runtime **rt_out, char *err, size_t errlen, bool allow_vision) {
    if (!e || e->variant != P36_VARIANT_QWEN4EXP || !p36_engine_uses_vulkan_runtime(e)) {
        if (err && errlen) snprintf(err, errlen, "qwen4 stage: needs a Qwen4 engine on the Vulkan backend");
        return -EINVAL;
    }
    if (!s || s->engine != e || !s->runtime) {
        if (err && errlen) snprintf(err, errlen, "qwen4 stage: session does not belong to this engine");
        return -EINVAL;
    }
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    uint32_t elo = 0, ehi = 0;
    p36_qwen4_engine_range(e, &elo, &ehi);
    if (il_start >= il_end || il_end > P36_N_LAYER || il_start < rt->layer_lo || il_end > rt->layer_hi ||
        il_start < elo || il_end > ehi) {
        if (err && errlen)
            snprintf(err, errlen, "qwen4 stage: layers [%u,%u) are not inside the loaded range [%u,%u) / runtime [%u,%u)",
                     il_start, il_end, elo, ehi, rt->layer_lo, rt->layer_hi);
        return -EINVAL;
    }
    if (s->vision_state && !allow_vision) {
        if (err && errlen) snprintf(err, errlen, "qwen4 stage: vision sessions are not supported in stage mode");
        return -ENOTSUP;
    }
    *rt_out = rt;
    return 0;
}

static int q4s_check(p36_engine *e, p36_session *s, uint32_t il_start, uint32_t il_end,
                     p36_vulkan_runtime **rt_out, char *err, size_t errlen) {
    return q4s_check_vis(e, s, il_start, il_end, rt_out, err, errlen, true);
}

void p36_qwen4_stage_set_pos3(p36_session *s, bool vision_on, int32_t rope_delta, const uint32_t pre[9]) {
    if (!s) return;
    s->vision_state = vision_on;
    s->rope_delta = vision_on ? rope_delta : 0;
    if (vision_on && pre) {
        memcpy(s->q4s_pre, pre, sizeof(s->q4s_pre));
        s->q4s_pre_valid = true;
    } else {
        s->q4s_pre_valid = false;
    }
}

/* One stage forward of n_tok rows of one session at pos0.  in_x (il_start > 0) and out_x
 * (il_end < P36_N_LAYER) are host rows of the boundary.  logits_dev: last stage only. */
static bool q4s_forward_run(p36_session *s, p36_vulkan_runtime *rt, const int *tokens,
                        const float *embeddings, const uint32_t *positions, uint32_t n_tok,
                        uint32_t pos0, uint32_t lo, uint32_t hi, const float *in_x, float *out_x,
                        int mode, p36_gpu_tensor *logits_dev) {
    const uint64_t bytes = (uint64_t)n_tok * P36_QWEN4_BOUNDARY_DIM * sizeof(float);
    p36_gpu_tensor *io = (lo > 0u || hi < P36_N_LAYER) ? p36_ink_stage_io_get(bytes) : NULL;
    if ((lo > 0u || hi < P36_N_LAYER) && !io) return false;
    if (lo > 0u) {
        /* Host rows go to a staging tensor, then a recorded device copy into q4_x.  q4_x is
         * read first by the HC mix kernel (into q4_xn), never directly by a BCQ dense or MoE
         * call, so the BCQ x16 activation cache cannot serve a stale copy. */
        if (!p36_gpu_tensor_write(io, 0, in_x, bytes) || !p36_gpu_tensor_copy(rt->q4_x, 0, io, 0, bytes))
            return false;
    }
    if (mode == Q4S_MODE_VERIFY) {
        if (!p36_vulkan_spec_frontier_snapshot_range(rt, lo, hi)) return false;
        p36_gpu_set_micro_batch(true);
        rt->qsa_split_verify = true;   /* as p36_vulkan_verify_suffix_forward */
    } else if (mode == Q4S_MODE_CLOVER) {
        rt->clover_preview = true;     /* as p36_clover_preview_draft */
        p36_gpu_set_micro_batch(true);
    }
    const bool all_rows = mode != Q4S_MODE_NORMAL;
    bool ok = p36_forward_tokens_vulkan_into_range(s, tokens, embeddings, positions, n_tok, pos0,
                                                   hi == P36_N_LAYER ? logits_dev : NULL, all_rows, lo, hi);
    if (mode == Q4S_MODE_VERIFY) {
        rt->qsa_split_verify = false;
        p36_gpu_set_micro_batch(false);
    } else if (mode == Q4S_MODE_CLOVER) {
        p36_gpu_set_micro_batch(false);
        rt->clover_preview = false;
    }
    if (!ok) return false;
    if (hi < P36_N_LAYER) {
        return p36_gpu_tensor_copy(io, 0, rt->q4_x, 0, bytes) && p36_gpu_tensor_read(io, 0, out_x, bytes);
    }
    /* last stage, plain forward: same last_h update as p36_forward_tokens_vulkan */
    if (mode == Q4S_MODE_NORMAL && !p36_vulkan_update_last_h(rt, n_tok - 1u)) return false;
    return true;
}

/* P36_STAGE_TIMING=1 (diagnostic) prints the time of each stage forward. It waits for the GPU after every one. */
static bool q4s_forward_ex(p36_session *s, p36_vulkan_runtime *rt, const int *tokens,
                           const float *embeddings, const uint32_t *positions, uint32_t n_tok,
                           uint32_t pos0, uint32_t lo, uint32_t hi, const float *in_x, float *out_x,
                           int mode, p36_gpu_tensor *logits_dev) {
    static int timing = -1;
    if (timing < 0) { const char *v = getenv("P36_STAGE_TIMING"); timing = v && v[0] && v[0] != '0'; }
    if (!timing) return q4s_forward_run(s, rt, tokens, embeddings, positions, n_tok, pos0, lo, hi, in_x, out_x, mode, logits_dev);
    const double t0 = p36_stage_now_ms();
    const bool ok = q4s_forward_run(s, rt, tokens, embeddings, positions, n_tok, pos0, lo, hi, in_x, out_x, mode, logits_dev);
    p36_gpu_synchronize();
    fprintf(stderr, "p36 stage timing: [%u,%u) rows %u pos %u %.2f ms\n", lo, hi, n_tok, pos0, p36_stage_now_ms() - t0);
    return ok;
}

static bool q4s_forward(p36_session *s, p36_vulkan_runtime *rt, const int *tokens, uint32_t n_tok,
                        uint32_t pos0, uint32_t lo, uint32_t hi, const float *in_x, float *out_x,
                        int mode, p36_gpu_tensor *logits_dev) {
    return q4s_forward_ex(s, rt, tokens, NULL, NULL, n_tok, pos0, lo, hi, in_x, out_x, mode, logits_dev);
}

/* Pool batch: one decode token for each of n sessions over layers [lo, hi) in ONE
 * forward (the Qwen4 batched rows driver), with the boundary I/O of q4s_forward: in_x / out_x are n host rows, through the same
 * staging tensor and device copies into / out of the first session's q4_x.  Last stage: the head state per row as
 * p36_vulkan_update_last_h, and with logits_dev each row's logits in its own rt->logits.  The caller checked
 * p36_qwen4_batch_rows_supported and reserved the KV of every row. */
static bool q4s_forward_batch(p36_session **ss, const int *tokens, uint32_t n, uint32_t lo, uint32_t hi,
                              const float *in_x, float *out_x, bool logits_dev) {
    p36_vulkan_runtime *b = (p36_vulkan_runtime *)ss[0]->runtime;
    const uint64_t bytes = (uint64_t)n * P36_QWEN4_BOUNDARY_DIM * sizeof(float);
    p36_gpu_tensor *io = (lo > 0u || hi < P36_N_LAYER) ? p36_ink_stage_io_get(bytes) : NULL;
    if ((lo > 0u || hi < P36_N_LAYER) && !io) return false;
    if (lo > 0u && (!p36_gpu_tensor_write(io, 0, in_x, bytes) || !p36_gpu_tensor_copy(b->q4_x, 0, io, 0, bytes)))
        return false;
    if (!p36_qwen4_batch_rows(ss, tokens, (int)n, lo, hi, logits_dev, false)) return false;
    if (hi < P36_N_LAYER) return p36_gpu_tensor_copy(io, 0, b->q4_x, 0, bytes) && p36_gpu_tensor_read(io, 0, out_x, bytes);
    return true;
}

/* Pool batch counters (stage_run_f): rows of every batched forward, and serial fallbacks of multi-row calls. */
static uint64_t g_q4s_batch_fwd[P36_QWEN4_BATCH_HIST], g_q4s_batch_serial;
void p36_qwen4_stage_batch_stats(uint64_t *fwd_by_rows, uint32_t n, uint64_t *serial) {
    for (uint32_t i = 0; i < n && i < P36_QWEN4_BATCH_HIST; i++) fwd_by_rows[i] = __atomic_load_n(&g_q4s_batch_fwd[i], __ATOMIC_RELAXED);
    if (serial) *serial = __atomic_load_n(&g_q4s_batch_serial, __ATOMIC_RELAXED);
}

/* Last stage: hand back the logits of a plain forward (last row) from rt->logits. */
static bool q4s_read_logits(p36_session *s, p36_vulkan_runtime *rt, float *logits_out, uint32_t flags) {
    s->gpu_top2_valid = false;
    s->logits_host_valid = false;
    s->spec_bonus_valid = false;
    if (!logits_out) return true;
    if (flags & P36_STAGE_TOP2) {
        p36_gpu_tensor *top2 = rt->top2[rt->top2_flip & 1u];
        s->gpu_top2_slot = (uint8_t)(rt->top2_flip & 1u);
        rt->top2_flip ^= 1u;
        int32_t ids[2] = {-1, -1};
        if (!p36_gpu_top2_tensor(top2, rt->logits, P36_N_VOCAB) || !p36_gpu_tensor_read(top2, 0, ids, sizeof(ids)))
            return false;
        s->gpu_top2[0] = ids[0];
        s->gpu_top2[1] = ids[1];
        s->gpu_top2_valid = ids[0] >= 0 && ids[1] >= 0;
        memcpy(logits_out, ids, sizeof(ids));
        return true;
    }
    if (!p36_gpu_tensor_read(rt->logits, 0, s->logits, (uint64_t)P36_N_VOCAB * sizeof(float))) return false;
    s->logits_host_valid = true;
    memcpy(logits_out, s->logits, (size_t)P36_N_VOCAB * sizeof(float));
    return true;
}

/* Last stage: all-row logits of a verify or clover forward from rt->spec_logits. */
static bool q4s_read_rows(p36_session *s, p36_vulkan_runtime *rt, uint32_t n_tok, float *logits_out,
                          uint32_t flags) {
    s->spec_bonus_valid = false;
    if (flags & P36_STAGE_TOP2) {
        int32_t tops[2 * P36_MTP_MAX_DRAFT];
        if (!p36_gpu_spec_verify_tops(rt->logits, rt->spec_tops, rt->spec_logits, n_tok, P36_N_VOCAB) ||
            !p36_gpu_tensor_read(rt->spec_tops, 0, tops, (uint64_t)n_tok * 2u * sizeof(int32_t)))
            return false;
        s->gpu_top2[0] = tops[2u * (n_tok - 1u)];
        s->gpu_top2[1] = tops[2u * (n_tok - 1u) + 1u];
        s->gpu_top2_valid = s->gpu_top2[0] >= 0 && s->gpu_top2[1] >= 0;
        s->spec_tail_tops_raw = true;
        s->logits_host_valid = false;
        if (logits_out) memcpy(logits_out, tops, (size_t)n_tok * 2u * sizeof(int32_t));
        return true;
    }
    s->spec_tail_tops_raw = false;
    s->gpu_top2_valid = false;
    s->logits_host_valid = false;
    if (!logits_out) return true;
    if (!p36_gpu_tensor_read(rt->spec_logits, 0, logits_out, (uint64_t)n_tok * P36_N_VOCAB * sizeof(float)))
        return false;
    memcpy(s->logits, logits_out + (size_t)(n_tok - 1u) * P36_N_VOCAB, (size_t)P36_N_VOCAB * sizeof(float));
    s->logits_host_valid = true;
    return true;
}

static uint32_t q4s_mode_of(uint32_t flags) {
    if (flags & P36_STAGE_VERIFY) return Q4S_MODE_VERIFY;
    if (flags & P36_STAGE_CLOVER) return Q4S_MODE_CLOVER;
    return Q4S_MODE_NORMAL;
}

int p36_qwen4_stage_prefill_pos3_f(p36_engine *e, p36_session *s, const int *tokens,
                                   const uint32_t *positions, uint32_t n_tok,
                                   uint32_t il_start, uint32_t il_end,
                                   const void *in_boundary, size_t in_bytes,
                                   void *out_boundary, size_t out_cap, size_t *out_bytes,
                                   float *logits_out, char *err, size_t errlen, uint32_t flags) {
    int ret = 0;
    bool fwd_started = false;
    float *rows_h = NULL;
    p36_vulkan_runtime *rt = NULL;
    int mode = Q4S_MODE_NORMAL;
    if (err && errlen) err[0] = '\0';
    if ((ret = q4s_check(e, s, il_start, il_end, &rt, err, errlen)) != 0) return ret;
    const uint32_t known = P36_STAGE_TOP2 | P36_STAGE_VERIFY | P36_STAGE_CLOVER | P36_STAGE_LOGITS_DEV | P36_STAGE_BOUNDARY_F16;
    if ((flags & ~known) != 0u || ((flags & P36_STAGE_VERIFY) && (flags & P36_STAGE_CLOVER)))
        Q4S_FAIL(-EINVAL, "qwen4 stage_prefill: flags 0x%x are not supported", flags);
    if ((flags & P36_STAGE_LOGITS_DEV) &&
        (il_end != P36_N_LAYER || logits_out || (flags & P36_STAGE_TOP2)))
        Q4S_FAIL(-EINVAL, "qwen4 stage_prefill: LOGITS_DEV needs the last stage, logits_out NULL and no TOP2");
    mode = (int)q4s_mode_of(flags);
    const bool first = il_start == 0u, last = il_end == P36_N_LAYER;
    if (!tokens || n_tok == 0u || n_tok > rt->prefill_cap || n_tok > P36_RPC_MAX_TOK ||
        (mode != Q4S_MODE_NORMAL && n_tok > P36_MTP_MAX_DRAFT) || (!s->checkpoint_valid && s->checkpoint.len != 0))
        Q4S_FAIL(-EINVAL, "qwen4 stage_prefill: bad session state or n_tok=%u (cap %u)", n_tok, rt->prefill_cap);
    if (mode == Q4S_MODE_VERIFY && (!rt->recur_conv_fused || (last && (!rt->spec_logits || !rt->spec_tops))))
        Q4S_FAIL(-ENOTSUP, "qwen4 stage_prefill: this runtime has no verify scratch");
    if (mode == Q4S_MODE_CLOVER && last && (!rt->spec_logits || !rt->spec_tops))
        Q4S_FAIL(-ENOTSUP, "qwen4 stage_prefill: this runtime has no clover scratch");
    if (!first && (!in_boundary || in_bytes == 0))
        Q4S_FAIL(-EINVAL, "qwen4 stage_prefill: il_start=%u needs an input boundary", il_start);
    if (!last && (!out_boundary || !out_bytes))
        Q4S_FAIL(-EINVAL, "qwen4 stage_prefill: il_end=%u needs an output boundary buffer", il_end);
    for (uint32_t t = 0; t < n_tok; t++)
        if (tokens[t] < 0 || tokens[t] >= (int)P36_N_VOCAB)
            Q4S_FAIL(-EINVAL, "qwen4 stage_prefill: token %u is invalid", t);
    const uint32_t pos0 = (uint32_t)s->checkpoint.len;
    if (pos0 + n_tok > (uint32_t)s->ctx_size)
        Q4S_FAIL(-ENOSPC, "qwen4 stage_prefill: chunk of %u tokens at %u exceeds the context", n_tok, pos0);
    const uint32_t wire_mode = (mode == Q4S_MODE_VERIFY ? P36_RPC_F_VERIFY : 0u) |
                               (mode == Q4S_MODE_CLOVER ? P36_RPC_F_CLOVER : 0u);
    const size_t vec_floats = (size_t)n_tok * P36_QWEN4_BOUNDARY_DIM;
    rows_h = (float *)malloc(vec_floats * sizeof(float));
    if (!rows_h) Q4S_FAIL(-ENOMEM, "qwen4 stage_prefill: host rows allocation failed");
    if (!first) {
        p36_rpc_boundary_hdr hdr;
        p36_rpc_row_desc rd[1];
        if (p36_rpc_boundary_unpack_cap(in_boundary, in_bytes, &hdr, rd, 1u, rows_h, vec_floats, NULL, 0, 0,
                                        P36_QWEN4_BOUNDARY_DIM) != 0)
            Q4S_FAIL(-EBADMSG, "qwen4 stage_prefill: input boundary does not parse or does not fit");
        if ((hdr.dtype != P36_RPC_DTYPE_FP32 && hdr.dtype != P36_RPC_DTYPE_FP16) || hdr.n_blocks != 0u)
            Q4S_FAIL(-EBADMSG, "qwen4 stage_prefill: input boundary must be FP32/FP16 with no blocks");
        if (!(hdr.flags & P36_RPC_F_PREFILL) || hdr.n_rows != 1u || hdr.n_tok != n_tok || hdr.il != il_start)
            Q4S_FAIL(-EBADMSG, "qwen4 stage_prefill: input boundary is not a %u-token message for layer %u", n_tok, il_start);
        if ((hdr.flags & (P36_RPC_F_VERIFY | P36_RPC_F_CLOVER)) != wire_mode)
            Q4S_FAIL(-EBADMSG, "qwen4 stage_prefill: boundary mode flags 0x%x do not match the call flags 0x%x",
                     hdr.flags & (P36_RPC_F_VERIFY | P36_RPC_F_CLOVER), wire_mode);
        if (rd[0].pos != pos0)
            Q4S_FAIL(-EBADMSG, "qwen4 stage_prefill: boundary position %u != session position %u", rd[0].pos, pos0);
    }
    const uint8_t out_dtype = (flags & P36_STAGE_BOUNDARY_F16) ? P36_RPC_DTYPE_FP16 : P36_RPC_DTYPE_FP32;
    if (!last) {
        p36_rpc_boundary_hdr eh;
        memset(&eh, 0, sizeof(eh));
        eh.n_rows = 1u; eh.n_tok = (uint16_t)n_tok; eh.dtype = out_dtype; eh.flags = P36_RPC_F_PREFILL;
        const size_t need = p36_rpc_boundary_bytes_v2(&eh, P36_QWEN4_BOUNDARY_DIM);
        if (out_cap < need)
            Q4S_FAIL(-ENOSPC, "qwen4 stage_prefill: outgoing boundary needs %zu bytes, buffer is %zu", need, out_cap);
    }
    if (!p36_session_reserve_kv(s, pos0 + n_tok, pos0))
        Q4S_FAIL(-ENOMEM, "qwen4 stage_prefill: failed to grow the KV cache to %u", pos0 + n_tok);
    if (mode == Q4S_MODE_NORMAL && pos0 == 0u) p36_gpu_stream_expert_cache_reset_route_hotness();
    s->mtp_draft_valid = false;
    fwd_started = true;
    p36_gpu_tensor *ldev = !last ? NULL : (mode != Q4S_MODE_NORMAL ? rt->spec_logits
                                                       : ((logits_out || (flags & P36_STAGE_LOGITS_DEV)) ? rt->logits : NULL));
    if (!q4s_forward_ex(s, rt, tokens, NULL, positions, n_tok, pos0, il_start, il_end, first ? NULL : rows_h, rows_h, mode, ldev))
        Q4S_FAIL(-EIO, "qwen4 stage_prefill: forward failed for layers [%u,%u) at %u", il_start, il_end, pos0);
    if (!last) {
        p36_rpc_boundary_hdr hdr;
        p36_rpc_row_desc rd[1];
        memset(&hdr, 0, sizeof(hdr));
        hdr.il = (uint16_t)il_end;
        hdr.pass = -1;
        hdr.n_rows = 1u;
        hdr.n_tok = (uint16_t)n_tok;
        hdr.dtype = out_dtype;
        hdr.flags = P36_RPC_F_PREFILL | wire_mode;
        rd[0].slot_id = 0; rd[0].pos = pos0;
        /* n_blocks is 0: the block pointer is never read (non-NULL only to satisfy -Wnonnull) */
        const int pack_rc = (out_dtype == P36_RPC_DTYPE_FP16)
            ? p36_rpc_boundary_pack_clamped(out_boundary, out_cap, out_bytes, &hdr, rd, rows_h, rows_h,
                                            (uint32_t)vec_floats, P36_QWEN4_BOUNDARY_DIM)
            : p36_rpc_boundary_pack(out_boundary, out_cap, out_bytes, &hdr, rd, rows_h, rows_h,
                                    (uint32_t)vec_floats, P36_QWEN4_BOUNDARY_DIM);
        if (pack_rc != 0)
            Q4S_FAIL(-ENOSPC, "qwen4 stage_prefill: output boundary does not fit (cap %zu)", out_cap);
    } else if (mode == Q4S_MODE_NORMAL) {
        if (!q4s_read_logits(s, rt, logits_out, flags)) Q4S_FAIL(-EIO, "qwen4 stage_prefill: reading logits failed");
    } else {
        if (!q4s_read_rows(s, rt, n_tok, logits_out, flags)) Q4S_FAIL(-EIO, "qwen4 stage_prefill: reading row logits failed");
    }
    if (mode == Q4S_MODE_NORMAL) {
        for (uint32_t t = 0; t < n_tok; t++) p36_tokens_push(&s->checkpoint, tokens[t]);
        s->checkpoint_valid = true;
    } else if (mode == Q4S_MODE_VERIFY) {
        /* The verified rows are not committed yet: p36_qwen4_stage_commit pushes the accepted ones. */
        s->spec_tail_valid = true;
        s->spec_tail_start = pos0;
        s->spec_tail_commit = 0;
    }
done:
    if (ret != 0 && fwd_started) {
        if (mode == Q4S_MODE_VERIFY && p36_vulkan_spec_frontier_restore_range(rt, il_start, il_end)) {
            s->spec_tail_valid = false;   /* state is back at the snapshot */
        } else {
            s->checkpoint_valid = false;  /* state was already advanced */
        }
    }
    free(rows_h);
    return ret;
}

int p36_qwen4_stage_prefill_f(p36_engine *e, p36_session *s, const int *tokens, uint32_t n_tok,
                              uint32_t il_start, uint32_t il_end,
                              const void *in_boundary, size_t in_bytes,
                              void *out_boundary, size_t out_cap, size_t *out_bytes,
                              float *logits_out, char *err, size_t errlen, uint32_t flags) {
    return p36_qwen4_stage_prefill_pos3_f(e, s, tokens, NULL, n_tok, il_start, il_end,
                                          in_boundary, in_bytes, out_boundary, out_cap, out_bytes,
                                          logits_out, err, errlen, flags);
}

int p36_qwen4_stage_run_f(p36_engine *e, p36_session **sessions, uint32_t n_rows, const int *tokens,
                          uint32_t il_start, uint32_t il_end,
                          const void *in_boundary, size_t in_bytes,
                          void *out_boundary, size_t out_cap, size_t *out_bytes,
                          float *logits_out, char *err, size_t errlen, uint32_t flags) {
    int ret = 0;
    uint32_t done_rows = 0;
    float *rows_h = NULL;
    p36_vulkan_runtime *rts[P36_RPC_MAX_ROWS] = {0};
    p36_rpc_row_desc rd[P36_RPC_MAX_ROWS];
    if (err && errlen) err[0] = '\0';
    if (!sessions || !tokens || n_rows == 0u || n_rows > P36_RPC_MAX_ROWS)
        Q4S_FAIL(-EINVAL, "qwen4 stage_run: n_rows=%u must be 1..%u", n_rows, P36_RPC_MAX_ROWS);
    if ((flags & ~(P36_STAGE_TOP2 | P36_STAGE_LOGITS_DEV | P36_STAGE_BOUNDARY_F16)) != 0u)
        Q4S_FAIL(-EINVAL, "qwen4 stage_run: flags 0x%x are not supported (verify runs through stage_prefill_f)", flags);
    const bool first = il_start == 0u, last = il_end == P36_N_LAYER;
    if ((flags & P36_STAGE_LOGITS_DEV) && (!last || logits_out || (flags & P36_STAGE_TOP2)))
        Q4S_FAIL(-EINVAL, "qwen4 stage_run: LOGITS_DEV needs the last stage, logits_out NULL and no TOP2");
    for (uint32_t r = 0; r < n_rows; r++) {
        if ((ret = q4s_check(e, sessions[r], il_start, il_end, &rts[r], err, errlen)) != 0) goto done;
        p36_session *s = sessions[r];
        for (uint32_t q = 0; q < r; q++)
            if (sessions[q] == s) Q4S_FAIL(-EINVAL, "qwen4 stage_run: session of row %u repeats row %u", r, q);
        if (!s->checkpoint_valid || s->checkpoint.len >= s->ctx_size)
            Q4S_FAIL(-EINVAL, "qwen4 stage_run: row %u has no valid checkpoint or a full context", r);
        if (tokens[r] < 0 || tokens[r] >= (int)P36_N_VOCAB)
            Q4S_FAIL(-EINVAL, "qwen4 stage_run: token of row %u is invalid", r);
        rd[r].slot_id = r;
        rd[r].pos = (uint32_t)s->checkpoint.len;
    }
    if (!first && (!in_boundary || in_bytes == 0))
        Q4S_FAIL(-EINVAL, "qwen4 stage_run: il_start=%u needs an input boundary", il_start);
    if (!last && (!out_boundary || !out_bytes))
        Q4S_FAIL(-EINVAL, "qwen4 stage_run: il_end=%u needs an output boundary buffer", il_end);
    const size_t vec_floats = (size_t)n_rows * P36_QWEN4_BOUNDARY_DIM;
    rows_h = (float *)malloc(vec_floats * sizeof(float));
    if (!rows_h) Q4S_FAIL(-ENOMEM, "qwen4 stage_run: host rows allocation failed");
    if (!first) {
        p36_rpc_boundary_hdr hdr;
        p36_rpc_row_desc in_rd[P36_RPC_MAX_ROWS];
        if (p36_rpc_boundary_unpack_cap(in_boundary, in_bytes, &hdr, in_rd, P36_RPC_MAX_ROWS, rows_h, vec_floats,
                                        NULL, 0, 0, P36_QWEN4_BOUNDARY_DIM) != 0)
            Q4S_FAIL(-EBADMSG, "qwen4 stage_run: input boundary does not parse or does not fit");
        if ((hdr.dtype != P36_RPC_DTYPE_FP32 && hdr.dtype != P36_RPC_DTYPE_FP16) || hdr.n_blocks != 0u ||
            (hdr.flags & P36_RPC_F_PREFILL) ||
            (hdr.flags & (P36_RPC_F_VERIFY | P36_RPC_F_CLOVER)) || hdr.n_rows != n_rows || hdr.il != il_start)
            Q4S_FAIL(-EBADMSG, "qwen4 stage_run: input boundary is not a %u-row FP32/FP16 decode message for layer %u",
                     n_rows, il_start);
        for (uint32_t r = 0; r < n_rows; r++)
            if (in_rd[r].pos != rd[r].pos)
                Q4S_FAIL(-EBADMSG, "qwen4 stage_run: row %u boundary position %u != session position %u",
                         r, in_rd[r].pos, rd[r].pos);
    }
    const uint8_t out_dtype = (flags & P36_STAGE_BOUNDARY_F16) ? P36_RPC_DTYPE_FP16 : P36_RPC_DTYPE_FP32;
    if (!last) {
        const size_t need = p36_rpc_boundary_bytes(n_rows, 0u, P36_QWEN4_BOUNDARY_DIM, out_dtype);
        if (out_cap < need)
            Q4S_FAIL(-ENOSPC, "qwen4 stage_run: outgoing boundary needs %zu bytes, buffer is %zu", need, out_cap);
    }
    const size_t out_stride = (flags & P36_STAGE_TOP2) ? 2u : (size_t)P36_N_VOCAB;   /* floats, or int32 pairs */
    /* rows with the MTP fill on are filled one by one inside the rows driver (MTP by load, QS_BR_MTP_FILL) */
    if (n_rows >= 2u && p36_qwen4_batch_rows_supported_ex(sessions, (int)n_rows, e, il_start, il_end, true)) {
        /* Pool batch: one forward over the rows (batched rows driver on this range). Every row's KV first. */
        for (uint32_t r = 0; r < n_rows; r++) {
            if (!p36_session_reserve_kv(sessions[r], rd[r].pos + 1u, rd[r].pos))
                Q4S_FAIL(-ENOMEM, "qwen4 stage_run: failed to grow the KV cache of row %u", r);
            sessions[r]->mtp_draft_valid = false;
            sessions[r]->spec_bonus_valid = false;
        }
        const bool ldev = last && (logits_out || (flags & P36_STAGE_LOGITS_DEV));
        if (!q4s_forward_batch(sessions, tokens, n_rows, il_start, il_end, first ? NULL : rows_h, rows_h, ldev)) {
            for (uint32_t r = 0; r < n_rows; r++) sessions[r]->checkpoint_valid = false;   /* every row was advanced together */
            Q4S_FAIL(-EIO, "qwen4 stage_run: batched forward of %u rows failed for layers [%u,%u)", n_rows, il_start, il_end);
        }
        for (uint32_t r = 0; r < n_rows; r++) {
            p36_session *s = sessions[r];
            if (last && !q4s_read_logits(s, rts[r], logits_out ? logits_out + (size_t)r * out_stride : NULL, flags)) {
                for (uint32_t q = r; q < n_rows; q++) sessions[q]->checkpoint_valid = false;
                Q4S_FAIL(-EIO, "qwen4 stage_run: reading logits of row %u failed", r);
            }
            p36_tokens_push(&s->checkpoint, tokens[r]);
            s->checkpoint_valid = true;
            done_rows++;
        }
        __atomic_add_fetch(&g_q4s_batch_fwd[n_rows < P36_QWEN4_BATCH_HIST ? n_rows : 0u], 1u, __ATOMIC_RELAXED);
        goto boundary_out;
    }
    if (n_rows >= 2u) __atomic_add_fetch(&g_q4s_batch_serial, 1u, __ATOMIC_RELAXED);
    for (uint32_t r = 0; r < n_rows; r++) {
        p36_session *s = sessions[r];
        p36_vulkan_runtime *rt = rts[r];
        const uint32_t pos = rd[r].pos;
        float *row = rows_h + (size_t)r * P36_QWEN4_BOUNDARY_DIM;
        if (!p36_session_reserve_kv(s, pos + 1u, pos))
            Q4S_FAIL(-ENOMEM, "qwen4 stage_run: failed to grow the KV cache of row %u", r);
        s->mtp_draft_valid = false;
        s->spec_bonus_valid = false;
        if (!q4s_forward(s, rt, &tokens[r], 1u, pos, il_start, il_end, first ? NULL : row, row,
                         Q4S_MODE_NORMAL, last && (logits_out || (flags & P36_STAGE_LOGITS_DEV)) ? rt->logits : NULL)) {
            s->checkpoint_valid = false;
            Q4S_FAIL(-EIO, "qwen4 stage_run: forward of row %u failed for layers [%u,%u)", r, il_start, il_end);
        }
        if (last && !q4s_read_logits(s, rt, logits_out ? logits_out + (size_t)r * out_stride : NULL, flags)) {
            s->checkpoint_valid = false;
            Q4S_FAIL(-EIO, "qwen4 stage_run: reading logits of row %u failed", r);
        }
        p36_tokens_push(&s->checkpoint, tokens[r]);
        s->checkpoint_valid = true;
        done_rows++;
    }
boundary_out:
    if (!last) {
        p36_rpc_boundary_hdr hdr;
        memset(&hdr, 0, sizeof(hdr));
        hdr.il = (uint16_t)il_end;
        hdr.pass = -1;
        hdr.n_rows = (uint8_t)n_rows;
        hdr.n_tok = (uint16_t)n_rows;
        hdr.dtype = out_dtype;
        /* n_blocks is 0: the block pointer is never read (non-NULL only to satisfy -Wnonnull) */
        const int pack_rc = (out_dtype == P36_RPC_DTYPE_FP16)
            ? p36_rpc_boundary_pack_clamped(out_boundary, out_cap, out_bytes, &hdr, rd, rows_h, rows_h,
                                            (uint32_t)vec_floats, P36_QWEN4_BOUNDARY_DIM)
            : p36_rpc_boundary_pack(out_boundary, out_cap, out_bytes, &hdr, rd, rows_h, rows_h,
                                    (uint32_t)vec_floats, P36_QWEN4_BOUNDARY_DIM);
        if (pack_rc != 0)
            Q4S_FAIL(-ENOSPC, "qwen4 stage_run: output boundary does not fit (cap %zu)", out_cap);
    }
done:
    (void)done_rows;
    free(rows_h);
    return ret;
}

/* Test only (pooled MTP gate): P36_TEST_FAIL_PARTIAL=1 makes every partial accept take the replay path (state restored to the
 * snapshot, -EIO), as if the partial replay had failed.  Set it on ONE stage process. */
static bool q4s_test_fail_partial(void) {
    const char *v = getenv("P36_TEST_FAIL_PARTIAL");
    return v && v[0] && v[0] != '0';
}

int p36_qwen4_stage_commit(p36_engine *e, p36_session *s, uint32_t il_start, uint32_t il_end,
                           const int *verify, uint32_t verify_n, uint32_t commit_n, char *err, size_t errlen) {
    int ret = 0;
    p36_vulkan_runtime *rt = NULL;
    if (err && errlen) err[0] = '\0';
    if ((ret = q4s_check(e, s, il_start, il_end, &rt, err, errlen)) != 0) return ret;
    if (!verify || verify_n == 0u || verify_n > P36_MTP_MAX_DRAFT || commit_n == 0u || commit_n > verify_n)
        Q4S_FAIL(-EINVAL, "qwen4 stage_commit: commit_n=%u verify_n=%u", commit_n, verify_n);
    if (!s->spec_tail_valid || s->spec_tail_start != (uint32_t)s->checkpoint.len || s->spec_tail_commit != 0)
        Q4S_FAIL(-ESTALE, "qwen4 stage_commit: no pending verify on this session");
    const bool last = il_end == P36_N_LAYER;
    const uint32_t start_pos = s->spec_tail_start;
    if (commit_n == verify_n) {
        /* every row was accepted: the verify already ran each token's forward */
        if (last && !p36_vulkan_update_last_h(rt, verify_n - 1u)) {
            p36_session_invalidate(s);
            Q4S_FAIL(-EIO, "qwen4 stage_commit: frontier adopt failed at %u", start_pos);
        }
    } else if (q4s_test_fail_partial() || !p36_vulkan_spec_commit_partial_range(s, commit_n, il_start, il_end)) {
        /* Replay path: no stage can re-forward alone.  Restore the snapshot and let the coordinator replay
         * the accepted rows through every stage, or invalidate the session. */
        bool restored = p36_vulkan_spec_frontier_restore_range(rt, il_start, il_end);
        s->spec_tail_valid = false;
        if (!restored) p36_session_invalidate(s);
        Q4S_FAIL(-EIO, "qwen4 stage_commit: partial replay failed at %u (%s); replay the accepted rows",
                 start_pos, restored ? "state restored to the snapshot" : "session invalidated");
    }
    for (uint32_t i = 0; i < commit_n; i++) p36_tokens_push(&s->checkpoint, verify[i]);
    s->checkpoint_valid = true;
    s->spec_tail_commit = (int)commit_n;
    if (last && g_p36_qwen4.mtp_bcq_ready && rt->mtp_enabled) {
        /* MTP KV refresh, as p36_spec_commit_pending_n */
        if (rt->qsa_kraw_tail[P36_N_LAYER] && rt->qsa_spec_kraw_tail[P36_N_LAYER]) {
            (void)p36_gpu_tensor_copy(rt->qsa_kraw_tail[P36_N_LAYER], 0,
                                      rt->qsa_spec_kraw_tail[P36_N_LAYER], 0, 4u * 128u * sizeof(float));
        }
        const char *ref_env = getenv("P36_MTP_REFRESH");
        if (commit_n > 1u && (!ref_env || ref_env[0] != '0')) {
            p36_gpu_tensor *h_slice = p36_gpu_tensor_view(
                rt->q4_x, 0, (uint64_t)(commit_n - 1u) * P36_Q4_HC * P36_N_EMBD * sizeof(float));
            bool ok = h_slice && p36_qwen4_mtp_forward_slice(
                s, verify + 1, h_slice, start_pos + 1u, commit_n - 1u, false, true, NULL, 0u);
            p36_gpu_tensor_free(h_slice);
            (void)ok;
        }
    }
done:
    return ret;
}

int p36_qwen4_stage_rewind(p36_engine *e, p36_session *s, uint32_t il_start, uint32_t il_end,
                           uint32_t keep_n, char *err, size_t errlen) {
    int ret = 0;
    p36_vulkan_runtime *rt = NULL;
    if (err && errlen) err[0] = '\0';
    if ((ret = q4s_check(e, s, il_start, il_end, &rt, err, errlen)) != 0) return ret;
    if (!s->spec_tail_valid || s->spec_tail_commit <= 0 ||
        s->checkpoint.len != (int)s->spec_tail_start + s->spec_tail_commit || keep_n >= (uint32_t)s->spec_tail_commit)
        Q4S_FAIL(-ESTALE, "qwen4 stage_rewind: keep_n=%u is not inside the last committed verify", keep_n);
    s->spec_tail_valid = false;
    s->spec_bonus_valid = false;
    bool ok;
    if (keep_n > 0u) {
        ok = p36_vulkan_spec_commit_partial_range(s, keep_n, il_start, il_end);
    } else {
        ok = p36_vulkan_spec_frontier_restore_range(rt, il_start, il_end);
        if (ok && rt->mflashkv) p36_mflashkv_truncate(rt->mflashkv, s->spec_tail_start);
        s->gpu_top2_valid = false;
        s->logits_host_valid = false;
        s->logits_stale = true;
    }
    if (!ok) {
        p36_session_invalidate(s);
        Q4S_FAIL(-EIO, "qwen4 stage_rewind: replay failed, session invalidated");
    }
    s->checkpoint.len = (int)s->spec_tail_start + (int)keep_n;
done:
    return ret;
}

/* Per-call MTP fill switch.  The runtime opens with rt->mtp_enabled from the engine options; the last-stage
 * forward and commit read it.  The MTP buffers exist only when the engine was opened with MTP (mtp_full.k). */
int p36_qwen4_stage_mtp_fill(p36_session *s, int on) {
    p36_vulkan_runtime *rt = s ? (p36_vulkan_runtime *)s->runtime : NULL;
    if (!rt || !s->engine || s->engine->variant != P36_VARIANT_QWEN4EXP) return -EINVAL;
    const int prev = rt->mtp_enabled ? 1 : 0;
    if (on && !rt->mtp_full.k && !rt->mtp_full.paged) return -ENOTSUP;
    rt->mtp_enabled = on != 0;
    return prev;
}

/* Drop a verify that ran (stage_prefill_f VERIFY) and will not be committed: restore the range snapshot. */
int p36_qwen4_stage_abort_verify(p36_engine *e, p36_session *s, uint32_t il_start, uint32_t il_end,
                                 char *err, size_t errlen) {
    int ret = 0;
    p36_vulkan_runtime *rt = NULL;
    if (err && errlen) err[0] = '\0';
    if ((ret = q4s_check(e, s, il_start, il_end, &rt, err, errlen)) != 0) return ret;
    if (!s->spec_tail_valid || s->spec_tail_start != (uint32_t)s->checkpoint.len || s->spec_tail_commit != 0)
        Q4S_FAIL(-ESTALE, "qwen4 stage_abort_verify: no pending verify on this session");
    s->spec_tail_valid = false;
    s->spec_bonus_valid = false;
    s->gpu_top2_valid = false;
    s->logits_host_valid = false;
    if (!p36_vulkan_spec_frontier_restore_range(rt, il_start, il_end)) {
        p36_session_invalidate(s);
        Q4S_FAIL(-EIO, "qwen4 stage_abort_verify: snapshot restore failed, session invalidated");
    }
    if (rt->mflashkv) p36_mflashkv_truncate(rt->mflashkv, s->spec_tail_start);
    if (il_end == P36_N_LAYER) s->logits_stale = true;   /* the verify overwrote rt->logits */
done:
    return ret;
}

/* ---- the speculative cycle of the last pipeline stage (pooled MTP) ----
 * The single-node cycle (core_19) split at the network: p36_qwen4_stage_spec_draft is the draft phase without the plain
 * forward (p36_spec_draft_rows), p36_qwen4_stage_spec_verify is the verify phase with the stage forward in place of the
 * full-model forward and p36_qwen4_stage_commit in place of p36_spec_commit_pending_n.  The cycle (draft rows, penalty
 * table, draft distributions) is held between the two, across one network round trip. */
struct p36_stage_spec {
    p36_spec_cycle c;
    bool held;
    int t0;
    uint32_t pos;
};

p36_stage_spec *p36_qwen4_stage_spec_new(void) {
    return (p36_stage_spec *)calloc(1, sizeof(p36_stage_spec));
}

void p36_qwen4_stage_spec_drop(p36_session *s, p36_stage_spec *st) {
    if (!st || !st->held) return;
    p36_spec_cycle_release(s, &st->c);
    st->held = false;
}

void p36_qwen4_stage_spec_free(p36_session *s, p36_stage_spec *st) {
    if (!st) return;
    p36_qwen4_stage_spec_drop(s, st);
    free(st);
}

int p36_qwen4_stage_spec_draft(p36_session *s, p36_stage_spec *st, int t0, int max_tokens, int accepted_cap,
                               const p36_spec_params *sp, int *rows, int *n_mtp, char *err, size_t errlen) {
    if (err && errlen) err[0] = '\0';
    if (n_mtp) *n_mtp = 0;
    if (!s || !st || !rows || !s->engine || s->engine->variant != P36_VARIANT_QWEN4EXP) return -EINVAL;
    p36_qwen4_stage_spec_drop(s, st);
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    if (!rt || !rt->mtp_enabled || !g_p36_qwen4.mtp_bcq_ready || s->engine->mtp_draft_tokens <= 1) return 0;
    if (max_tokens <= 0 || accepted_cap <= 0) return 0;   /* as p36_session_eval_speculative: nothing to draft */
    p36_spec_cycle *c = &st->c;
    const int r = p36_spec_draft_rows(s, t0, max_tokens, p36_token_eos(s->engine), sp, accepted_cap, c, err, errlen);
    if (r == P36_DR_ERR) return -EIO;
    /* The gate took every draft: *n_mtp = -1 tells the caller, which writes the single-node "no-draft" cycle record when the plain
     * step for this position really runs (a draft the server then replaces must leave no record). */
    if (r == P36_DR_PLAIN_GATED && n_mtp) *n_mtp = -1;
    if (r != P36_DR_VERIFY) return 0;
    st->held = true;
    st->t0 = t0;
    st->pos = c->start_pos;
    memcpy(rows, c->verify + 1, (size_t)(c->verify_n - 1) * sizeof(int));
    if (n_mtp) *n_mtp = c->n_draft;
    return c->verify_n - 1;
}

int p36_qwen4_stage_spec_verify(p36_engine *e, p36_session *s, p36_stage_spec *st, const int *verify, uint32_t n,
                                uint32_t il_start, uint32_t il_end, const void *in_boundary, size_t in_bytes,
                                const p36_spec_params *sp, uint32_t *commit_out, char *err, size_t errlen) {
    int ret = 0;
    if (err && errlen) err[0] = '\0';
    if (commit_out) *commit_out = 0;
    if (!s || !st || !verify || !commit_out) return -EINVAL;
    p36_spec_cycle *c = &st->c;
    if (!st->held) Q4S_FAIL(-ESTALE, "qwen4 stage_spec_verify: no drafted cycle on this session");
    if (il_end != P36_N_LAYER) Q4S_FAIL(-EINVAL, "qwen4 stage_spec_verify: only the last stage verifies a cycle");
    if (n < 2u || n > (uint32_t)c->verify_n || verify[0] != st->t0 || st->pos != (uint32_t)s->checkpoint.len ||
        memcmp(verify, c->verify, (size_t)n * sizeof(int)) != 0)
        Q4S_FAIL(-EINVAL, "qwen4 stage_spec_verify: %u rows at %d do not match the drafted cycle (%d rows at %u)",
                 n, s->checkpoint.len, c->verify_n, st->pos);
    if ((int)n < c->verify_n) {   /* the coordinator kept a prefix of the rows */
        c->verify_n = (int)n;
        if (c->head_covered > (int)n) c->head_covered = (int)n;
        if (c->n_draft > (int)n - 1) c->n_draft = (int)n - 1;
        if (c->n_draft + c->n_lookup > (int)n - 1) c->n_lookup = (int)n - 1 - c->n_draft;
    }
    const int eos = p36_token_eos(e);
    int commit_n = 1, bonus = -1;
    bool have_bonus = false;
    double tc_snap = 0.0, tc_verify = 0.0;
    if (c->mtp_timing) tc_snap = p36_now_sec();
    if (c->use_spec_path) {
        /* p36_vulkan_verify_suffix_spec: penalty upload, forward, then the acceptance (_post) */
        if (!p36_spec_pen_finalize_verify(s, &c->pt, c->verify, c->verify_n))
            Q4S_FAIL(-ENOMEM, "qwen4 stage_spec_verify: MTP penalty finalize failed");
        bool up = false;
        if (c->pt.active && c->pt.n > 0u) up = p36_gpu_logits_penalize_upload(c->pt.entries, c->pt.n) != 0;
        ret = p36_qwen4_stage_prefill_f(e, s, c->verify, n, il_start, il_end, in_boundary, in_bytes, NULL, 0, NULL,
                                        NULL, err, errlen, P36_STAGE_VERIFY);
        if (ret != 0) goto done;
        if (!p36_vulkan_verify_suffix_spec_post(s, c->verify, c->verify_n, eos, sp, &c->pt, c->draft_dists,
                                                c->stochastic, up, &commit_n, &bonus, &have_bonus)) {
            (void)p36_qwen4_stage_abort_verify(e, s, il_start, il_end, NULL, 0);
            Q4S_FAIL(-EIO, "qwen4 stage_spec_verify: acceptance failed at %u", st->pos);
        }
    } else {
        /* p36_vulkan_verify_suffix_tops: the forward, then every row's top-2 on the device (q4s_read_rows TOP2) */
        int32_t tops[2u * P36_MTP_MAX_DRAFT];
        int row_tops[P36_MTP_MAX_DRAFT];
        ret = p36_qwen4_stage_prefill_f(e, s, c->verify, n, il_start, il_end, in_boundary, in_bytes, NULL, 0, NULL,
                                        (float *)(void *)tops, err, errlen, P36_STAGE_VERIFY | P36_STAGE_TOP2);
        if (ret != 0) goto done;
        for (uint32_t i = 0; i + 1u < n; i++) row_tops[i] = tops[2u * i];
        commit_n = p36_spec_greedy_commit_n(c->verify, c->verify_n, row_tops, eos);
    }
    if (c->mtp_timing) tc_verify = p36_now_sec();
    *commit_out = (uint32_t)commit_n;
    ret = p36_qwen4_stage_commit(e, s, il_start, il_end, c->verify, n, (uint32_t)commit_n, err, errlen);
    if (ret != 0) goto done;   /* -EIO: back at the snapshot, the coordinator replays the commit_n accepted rows */
    if (have_bonus) p36_session_set_spec_bonus(s, bonus, sp, c->verify, commit_n);
    if (c->mtp_timing)
        p36_mtp_timing_report(st->pos, commit_n == c->verify_n ? "full-accept" : "partial", c->verify_n, commit_n,
                              c->n_draft, c->tc0, c->tc_fwd, c->tc_draft, tc_snap, tc_verify, p36_now_sec(),
                              c->tr0, c->tf0);
    s->mtp_draft_valid = false;
    s->mtp_draft_token = -1;
done:
    p36_qwen4_stage_spec_drop(s, st);
    return ret;
}

/* FNV-1a over the settings that change kernels or numerics.  Every stage of one pipeline must
 * report the same value: a later handshake compares them. */
uint64_t p36_qwen4_stage_config_hash(const p36_session *s) {
    if (!s || !s->engine || !s->runtime || s->engine->variant != P36_VARIANT_QWEN4EXP) return 0;
    const p36_engine *e = s->engine;
    const p36_vulkan_runtime *rt = (const p36_vulkan_runtime *)s->runtime;
    uint64_t v[10] = {
        (uint64_t)e->cache_type_k, (uint64_t)e->cache_type_v,
        (uint64_t)rt->recur_state_f16, (uint64_t)rt->recur_conv_fused,
        (uint64_t)rt->qsa_max_blocks, (uint64_t)s->ctx_size,
        (uint64_t)e->quality, (uint64_t)e->ssd_streaming,
        (uint64_t)rt->prefill_cap, (uint64_t)P36_N_LAYER,
    };
    uint64_t h = 1469598103934665603ull;
    const unsigned char *p = (const unsigned char *)v;
    for (size_t i = 0; i < sizeof(v); i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

/* ---- test hooks: the production single-engine paths, for the stage gate ---- */

/* Snapshot + p36_vulkan_verify_suffix_forward + all-row logits, as one MTP verify cycle. */
int p36_test_qwen4_verify(p36_session *s, const int *tokens, uint32_t n, float *logits_out,
                          char *err, size_t errlen) {
    p36_vulkan_runtime *rt = s ? (p36_vulkan_runtime *)s->runtime : NULL;
    if (!rt || !tokens || n == 0u || n > P36_MTP_MAX_DRAFT || !logits_out || !rt->spec_logits) {
        if (err && errlen) snprintf(err, errlen, "test verify: bad arguments or no spec scratch");
        return -EINVAL;
    }
    const uint32_t pos0 = (uint32_t)s->checkpoint.len;
    if (!p36_session_reserve_kv(s, pos0 + n, pos0) || !p36_vulkan_spec_frontier_snapshot(rt) ||
        !p36_vulkan_verify_suffix_forward(s, tokens, n, pos0) ||
        !p36_gpu_tensor_read(rt->spec_logits, 0, logits_out, (uint64_t)n * P36_N_VOCAB * sizeof(float))) {
        if (err && errlen) snprintf(err, errlen, "test verify: forward failed");
        return -EIO;
    }
    s->spec_tail_tops_raw = false;
    s->spec_tail_valid = true;
    s->spec_tail_start = pos0;
    s->spec_tail_commit = 0;
    return 0;
}

/* p36_spec_commit_pending_n (the production commit, MTP refresh included). */
int p36_test_qwen4_commit(p36_session *s, const int *verify, int verify_n, int commit_n,
                          char *err, size_t errlen) {
    int accepted[P36_MTP_MAX_DRAFT];
    if (!s || !s->spec_tail_valid || verify_n <= 0 || verify_n > (int)P36_MTP_MAX_DRAFT) return -EINVAL;
    int rc = p36_spec_commit_pending_n(s, verify, verify_n, commit_n, s->spec_tail_start, accepted, 0, 0,
                                       err, errlen);
    if (rc != commit_n) return -EIO;
    s->spec_tail_commit = commit_n;
    return 0;
}

/* q4_last_h (the MTP draft input), 4 x 2048 f32. */
int p36_test_qwen4_last_h(p36_session *s, float *out) {
    p36_vulkan_runtime *rt = s ? (p36_vulkan_runtime *)s->runtime : NULL;
    if (!rt || !rt->q4_last_h || !out) return -EINVAL;
    return p36_gpu_tensor_read(rt->q4_last_h, 0, out, (uint64_t)P36_QWEN4_BOUNDARY_DIM * sizeof(float)) ? 0 : -EIO;
}

/* One MTP draft from q4_last_h for `token` at the session position: top-1 id and margin.
 * Writes the MTP KV row at that position, so call it last. */
int p36_test_qwen4_mtp_draft(p36_session *s, int token, int *draft, float *margin) {
    p36_vulkan_runtime *rt = s ? (p36_vulkan_runtime *)s->runtime : NULL;
    if (!rt || !draft || !rt->mtp_enabled || !g_p36_qwen4.mtp_bcq_ready) return -ENOTSUP;
    if (!p36_qwen4_mtp_forward_slice(s, &token, rt->q4_last_h, (uint32_t)s->checkpoint.len, 1u, true, false,
                                     NULL, 0u)) return -EIO;
    float m = 0.0f;
    *draft = p36_mtp_pick(s, &m);
    if (margin) *margin = m;
    return *draft >= 0 ? 0 : -EIO;
}

static uint64_t q4s_hash_host(const unsigned char *p, uint64_t n) {
    uint64_t h = 0xcbf29ce484222325ull, i = 0;
    for (; i + 8u <= n; i += 8u) {
        uint64_t w;
        memcpy(&w, p + i, 8u);
        h = (h ^ w) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 29;
    }
    for (; i < n; i++) h = (h ^ p[i]) * 0x100000001B3ull;
    return h ^ n;
}

/* Content hash of every tensor this BCQ engine loaded: host raw arena tensors, the host-mapped
 * embedding, registered GPU dense tensors and the MoE layers (named "moe.<il>").  Returns the count,
 * or a negative errno. */
int p36_test_bcq_tensor_hashes(p36_engine *e, p36_tensor_hash_fn fn, void *ud) {
    if (!e || !fn || !e->model.is_bcq) return -EINVAL;
    int n = 0;
    char name[160];
    for (uint64_t i = 0; i < e->model.n_tensors; i++) {
        const p36_tensor *t = &e->model.tensors[i];
        uint64_t h = 0, b = t->bytes;
        if (t->bcq_id >= 0) {
            if (!p36_gpu_bcq_dense_hash(t->bcq_id, &h, &b)) return -EIO;
        } else if (t->in_head_map) {
            if (!e->model.bcq_head_map || t->abs_offset + t->bytes > e->model.bcq_head_size) return -EIO;
            h = q4s_hash_host(e->model.bcq_head_map + t->abs_offset, t->bytes);
        } else {
            if (!e->model.map || t->abs_offset + t->bytes > e->model.size) return -EIO;
            h = q4s_hash_host(e->model.map + t->abs_offset, t->bytes);
        }
        size_t len = t->name.len < sizeof(name) - 1u ? (size_t)t->name.len : sizeof(name) - 1u;
        memcpy(name, t->name.ptr, len);
        name[len] = '\0';
        fn(ud, name, b, h);
        n++;
    }
    uint32_t lo = 0, hi = 0;
    p36_qwen4_engine_range(e, &lo, &hi);
    for (uint32_t il = lo; il <= hi && il <= P36_N_LAYER; il++) {
        if (il == hi && !(hi == P36_N_LAYER && e->mtp_ready)) break;   /* layer 40 = MTP experts */
        uint64_t h = 0, b = 0;
        if (!p36_gpu_bcq_moe_hash(il, &h, &b)) return -EIO;
        snprintf(name, sizeof(name), "moe.%u", il);
        fn(ud, name, b, h);
        n++;
    }
    return n;
}

int p36_test_bcq_arena_stats(uint64_t *alloc_bytes, uint64_t *used_bytes, uint32_t *blocks) {
    return p36_gpu_bcq_arena_stats(alloc_bytes, used_bytes, blocks);
}

#undef Q4S_FAIL

#else  /* P36_NO_GPU */

int p36_test_bcq_arena_stats(uint64_t *alloc_bytes, uint64_t *used_bytes, uint32_t *blocks) {
    (void)alloc_bytes; (void)used_bytes; (void)blocks;
    return 0;
}

int p36_test_bcq_tensor_hashes(p36_engine *e, p36_tensor_hash_fn fn, void *ud) {
    (void)e; (void)fn; (void)ud;
    return -ENOSYS;
}

int p36_qwen4_stage_prefill_pos3_f(p36_engine *e, p36_session *s, const int *tokens,
                                   const uint32_t *positions, uint32_t n_tok,
                                   uint32_t il_start, uint32_t il_end,
                                   const void *in_boundary, size_t in_bytes,
                                   void *out_boundary, size_t out_cap, size_t *out_bytes,
                                   float *logits_out, char *err, size_t errlen, uint32_t flags) {
    (void)e; (void)s; (void)tokens; (void)positions; (void)n_tok; (void)il_start; (void)il_end; (void)in_boundary;
    (void)in_bytes; (void)out_boundary; (void)out_cap; (void)out_bytes; (void)logits_out; (void)flags;
    if (err && errlen) snprintf(err, errlen, "qwen4 stage needs the Vulkan backend");
    return -ENOSYS;
}
int p36_qwen4_stage_run_f(p36_engine *e, p36_session **sessions, uint32_t n_rows, const int *tokens,
                          uint32_t il_start, uint32_t il_end,
                          const void *in_boundary, size_t in_bytes,
                          void *out_boundary, size_t out_cap, size_t *out_bytes,
                          float *logits_out, char *err, size_t errlen, uint32_t flags) {
    (void)e; (void)sessions; (void)n_rows; (void)tokens; (void)il_start; (void)il_end; (void)in_boundary;
    (void)in_bytes; (void)out_boundary; (void)out_cap; (void)out_bytes; (void)logits_out; (void)flags;
    if (err && errlen) snprintf(err, errlen, "qwen4 stage needs the Vulkan backend");
    return -ENOSYS;
}
int p36_qwen4_stage_commit(p36_engine *e, p36_session *s, uint32_t il_start, uint32_t il_end,
                           const int *verify, uint32_t verify_n, uint32_t commit_n, char *err, size_t errlen) {
    (void)e; (void)s; (void)il_start; (void)il_end; (void)verify; (void)verify_n; (void)commit_n;
    if (err && errlen) snprintf(err, errlen, "qwen4 stage needs the Vulkan backend");
    return -ENOSYS;
}
int p36_qwen4_stage_rewind(p36_engine *e, p36_session *s, uint32_t il_start, uint32_t il_end,
                           uint32_t keep_n, char *err, size_t errlen) {
    (void)e; (void)s; (void)il_start; (void)il_end; (void)keep_n;
    if (err && errlen) snprintf(err, errlen, "qwen4 stage needs the Vulkan backend");
    return -ENOSYS;
}
uint64_t p36_qwen4_stage_config_hash(const p36_session *s) { (void)s; return 0; }
int p36_qwen4_stage_mtp_fill(p36_session *s, int on) { (void)s; (void)on; return -ENOTSUP; }
void p36_qwen4_stage_batch_stats(uint64_t *fwd_by_rows, uint32_t n, uint64_t *serial) {
    for (uint32_t i = 0; i < n; i++) fwd_by_rows[i] = 0;
    if (serial) *serial = 0;
}
int p36_qwen4_stage_abort_verify(p36_engine *e, p36_session *s, uint32_t il_start, uint32_t il_end,
                                 char *err, size_t errlen) {
    (void)e; (void)s; (void)il_start; (void)il_end;
    if (err && errlen) snprintf(err, errlen, "qwen4 stage needs the Vulkan backend");
    return -ENOSYS;
}
p36_stage_spec *p36_qwen4_stage_spec_new(void) { return NULL; }
void p36_qwen4_stage_spec_drop(p36_session *s, p36_stage_spec *st) { (void)s; (void)st; }
void p36_qwen4_stage_spec_free(p36_session *s, p36_stage_spec *st) { (void)s; (void)st; }
int p36_qwen4_stage_spec_draft(p36_session *s, p36_stage_spec *st, int t0, int max_tokens, int accepted_cap,
                               const p36_spec_params *sp, int *rows, int *n_mtp, char *err, size_t errlen) {
    (void)s; (void)st; (void)t0; (void)max_tokens; (void)accepted_cap; (void)sp; (void)rows; (void)n_mtp;
    if (err && errlen) snprintf(err, errlen, "qwen4 stage needs the Vulkan backend");
    return -ENOSYS;
}
int p36_qwen4_stage_spec_verify(p36_engine *e, p36_session *s, p36_stage_spec *st, const int *verify, uint32_t n,
                                uint32_t il_start, uint32_t il_end, const void *in_boundary, size_t in_bytes,
                                const p36_spec_params *sp, uint32_t *commit_out, char *err, size_t errlen) {
    (void)e; (void)s; (void)st; (void)verify; (void)n; (void)il_start; (void)il_end; (void)in_boundary;
    (void)in_bytes; (void)sp; (void)commit_out;
    if (err && errlen) snprintf(err, errlen, "qwen4 stage needs the Vulkan backend");
    return -ENOSYS;
}
int p36_test_qwen4_verify(p36_session *s, const int *tokens, uint32_t n, float *logits_out,
                          char *err, size_t errlen) {
    (void)s; (void)tokens; (void)n; (void)logits_out; (void)err; (void)errlen;
    return -ENOSYS;
}
int p36_test_qwen4_commit(p36_session *s, const int *verify, int verify_n, int commit_n,
                          char *err, size_t errlen) {
    (void)s; (void)verify; (void)verify_n; (void)commit_n; (void)err; (void)errlen;
    return -ENOSYS;
}
int p36_test_qwen4_last_h(p36_session *s, float *out) { (void)s; (void)out; return -ENOSYS; }
int p36_test_qwen4_mtp_draft(p36_session *s, int token, int *draft, float *margin) {
    (void)s; (void)token; (void)draft; (void)margin;
    return -ENOSYS;
}

#endif
