/* Qwen4 BCQ pipeline stages: snapshot / rollback / save / load of the state of layers [il_start, il_end).
 * The state list follows the single-node session payload and spec snapshot (below).
 *
 * State list = the tensors the single-node session payload (p36_q4_payload_walk, p36_session_save_payload) and spec
 * frontier snapshot keep, restricted to the range:
 *   GDN conv + state, QSA raw-key tails, the PLE conv history (layer-1 owner); last stage: q4_last_h, last_h,
 *   last_h_raw, the MTP QSA tail, the logits.  SAVE also writes full-attention KV rows, the QSA pooled keys and
 *   the MTP KV.  SNAPSHOT does not copy KV or pooled keys: rows >= pos are rewritten by the next forward and the
 *   pool kernel recomputes every block from pos0 using the raw-key tail (the same reason the spec snapshot skips them).
 *   SealKV is the exception: its FP16 window lives in a ring, so SNAPSHOT copies the window rows (q4w_seal_pieces).
 * Record format: p36_q4snap_fmt.h (unit test tests/test_q4snap_fmt.c).
 *
 * Card #280 (rebase/mtp_slot/DESIGN.md): the last stage's MTP KV watermark (s->q4_mtp_end, set by its owner, the
 * p36-stage worker) goes with the state.  SNAPSHOT keeps it in the slot, ROLLBACK hands it back; SAVE writes a version 2
 * record (watermark + MTP KV rows [kv_from, watermark)) when the runtime has an MTP KV; LOAD restores it (a version 1
 * record restores 0: a hole). */

#include "p36_q4snap_fmt.h"

#ifndef P36_NO_GPU

#define Q4W_FAIL(code, ...) \
    do { if (err && errlen) snprintf(err, errlen, __VA_ARGS__); ret = (code); goto done; } while (0)

static uint64_t q4w_tok_hash(const p36_session *s, uint32_t n) {
    return p36_ckpt_hash_tokens((const int32_t *)s->checkpoint.v, n);
}

static bool q4w_verify_pending(const p36_session *s) {
    return s->spec_tail_valid && s->spec_tail_commit == 0 && s->spec_tail_start == (uint32_t)s->checkpoint.len;
}

/* Checks of the save/load calls, which take a session only (as the Inkling stage checkpoint calls). */
static int q4w_check(p36_session *s, uint32_t lo, uint32_t hi, p36_vulkan_runtime **rt_out, char *err, size_t errlen) {
    if (!s || !s->engine) {
        if (err && errlen) snprintf(err, errlen, "qwen4 stage ckpt: no session");
        return -EINVAL;
    }
    if (p36_kv_is_sealkv(s->engine->cache_type_k)) {
        if (err && errlen) snprintf(err, errlen, "qwen4 stage ckpt: not with a SealKV KV cache");
        return -ENOTSUP;
    }
    if (s->runtime && ((const p36_vulkan_runtime *)s->runtime)->mflashkv != NULL) {
        if (err && errlen) snprintf(err, errlen, "qwen4 stage ckpt: not with --nvme-kv-ram-mib");
        return -ENOTSUP;
    }
    return q4s_check(s->engine, s, lo, hi, rt_out, err, errlen);
}

static void q4w_geom(const p36_session *s, const p36_vulkan_runtime *rt, p36_q4sc_geom *g) {
    memset(g, 0, sizeof(*g));
    g->n_layer = P36_N_LAYER;
    for (uint32_t il = 0; il < P36_N_LAYER && il < 64u; il++)
        if (p36_layer_is_full_attention(il)) g->attn_mask |= 1ull << il;
    g->k_row = p36_full_k_bytes(1u, s->engine->cache_type_k);
    g->v_row = p36_full_v_bytes(1u, s->engine->cache_type_v);
    g->mtp_k_row = rt->mtp_full.k_row_bytes;
    g->mtp_v_row = rt->mtp_full.v_row_bytes;
    g->qsa_blocks = rt->qsa_max_blocks;
    g->pool_q8_block = 128u;
    g->pool_sc_block = sizeof(float);
    g->kraw_bytes = 4u * 128u * sizeof(float);
    g->conv_bytes = p36_recurrent_conv_bytes();
    g->state_bytes = (uint64_t)P36_N_SSM_STATE * P36_N_SSM_STATE * P36_N_SSM_DT_RANK *
                     (rt->recur_state_f16 ? sizeof(uint16_t) : sizeof(float));
    g->ple_bytes = 9ull * P36_Q4_HC * P36_N_EMBD * sizeof(float);
    g->hc_bytes = (uint64_t)P36_Q4_HC * P36_N_EMBD * sizeof(float);
    g->embd_bytes = (uint64_t)P36_N_EMBD * sizeof(float);
    g->logits_bytes = (uint64_t)P36_N_VOCAB * sizeof(float);
}

/* Layout flags this runtime implies for [lo, hi) in a record of `version`.  LOGITS is added by the writer.
 * F_MTP: version 1 = the per-call fill switch was on at the save (WP7 as shipped; only a v1 writer uses it, and a v1
 * writer runs only without an MTP KV, so it is 0 there); version 2 = the runtime has an MTP KV at all (the fill switch
 * changes per step and says nothing about the state).  The loader always builds `want` with the version 2 meaning. */
static uint32_t q4w_flags(const p36_vulkan_runtime *rt, uint32_t lo, uint32_t hi, uint32_t version) {
    const bool last = hi == P36_N_LAYER;
    uint32_t f = 0;
    if (rt->qsa_max_blocks) f |= P36_Q4SC_F_QSA;
    if (rt->recur_state_f16) f |= P36_Q4SC_F_STATE_F16;
    if (p36_qwen4_range_has(lo, hi, P36_Q4_PLE_LAYER) && rt->q4_ple_state) f |= P36_Q4SC_F_PLE;
    if (last) {
        f |= P36_Q4SC_F_LAST;
        if ((version >= P36_Q4SC_VERSION_2 || rt->mtp_enabled) && rt->mtp_full.k) f |= P36_Q4SC_F_MTP;
        if (rt->qsa_max_blocks && rt->qsa_kpool_q8[P36_N_LAYER]) f |= P36_Q4SC_F_QSA_MTP;
        if (rt->last_h_raw) f |= P36_Q4SC_F_LAST_H_RAW;
    }
    return f;
}

/* The last stage keeps its logits only if they are current.  A host copy wins (the non-TOP2 verify path fills
 * s->logits without touching rt->logits): put it on the device so one copy path serves both. */
static bool q4w_logits_current(p36_session *s, p36_vulkan_runtime *rt) {
    if (s->logits_stale || !rt->logits) return false;
    if (s->logits_host_valid)
        return p36_gpu_tensor_write(rt->logits, 0, s->logits, (uint64_t)P36_N_VOCAB * sizeof(float)) != 0;
    return true;
}

/* ---- SNAPSHOT / ROLLBACK (GPU slots) ---- */

/* A piece is n bytes at offset o of tensor t. */
typedef struct { p36_gpu_tensor *t; uint64_t o, n; } q4w_piece;
enum { Q4W_MAX_PIECES = 6 * P36_MAX_LAYER + 8 };

/* SealKV: the FP16 window rows [bound(pos), pos) of K and V (at most WINDOW + 15 rows, 1 KiB each).
 * They sit in a ring (slot sink + (p - sink) % ring, vulkan/sealkv_store.comp) that later positions
 * overwrite, so a rollback must put them back.  Nothing else of the cache needs a copy:
 *  - sink rows (p < 128) and sealed blocks below bound(pos) are written only by forwards that start
 *    below pos (sealing is [bound(pos0), bound(end)), a function of positions only);
 *  - blocks sealed after the mark (bound(pos) and up, some of them covering positions below pos) are
 *    never read after the rollback: the attention reads sealed rows below bound(pos0) only, and the
 *    next forward reseals each block from the restored rows, which writes the same bytes. */
static int q4w_seal_pieces(const p36_vulkan_full_attn_cache *c, uint32_t pos, q4w_piece *p, int n) {
    const uint32_t b = p36_sealkv_bound(pos);
    if (pos <= b) return n;
    const uint32_t s0 = (b - P36_SEALKV_SINK) % c->ring, cnt = pos - b;
    const uint32_t n0 = cnt < c->ring - s0 ? cnt : c->ring - s0;   /* rows before the ring wraps */
    const uint64_t row = 256u * 4u, base = 4ull * P36_SEALKV_HDR_WORDS + (uint64_t)P36_SEALKV_SINK * row;
    p36_gpu_tensor *t[2] = { c->k, c->v };
    for (int r = 0; r < 2; r++) {
        p[n++] = (q4w_piece){ t[r], base + (uint64_t)s0 * row, (uint64_t)n0 * row };
        if (cnt > n0) p[n++] = (q4w_piece){ t[r], base, (uint64_t)(cnt - n0) * row };
    }
    return n;
}

/* The snapshot pieces of [lo, hi) at pos in slot order.  Returns the count, or -1 if a state tensor is missing. */
static int q4w_snap_pieces(const p36_vulkan_runtime *rt, uint32_t lo, uint32_t hi, bool with_logits, uint32_t pos,
                           q4w_piece *p) {
    int n = 0;
#define Q4W_PIECE(tt, nn) (p[n++] = (q4w_piece){ (tt), 0u, (nn) })
    for (uint32_t il = lo; il < hi; il++) {
        if (p36_layer_is_full_attention(il)) {
            if (rt->qsa_kraw_tail[il]) Q4W_PIECE(rt->qsa_kraw_tail[il], 4u * 128u * sizeof(float));
            const p36_vulkan_full_attn_cache *c = &rt->full[il];
            if (p36_kv_is_sealkv(c->type_k)) {
                if (!c->k || !c->v || !c->ring) return -1;
                n = q4w_seal_pieces(c, pos, p, n);
            }
            continue;
        }
        const p36_vulkan_recurrent_cache *c = &rt->recurrent[il];
        if (!c->conv || !c->state) return -1;
        Q4W_PIECE(c->conv, p36_gpu_tensor_bytes(c->conv));
        Q4W_PIECE(c->state, p36_gpu_tensor_bytes(c->state));
    }
    if (p36_qwen4_range_has(lo, hi, P36_Q4_PLE_LAYER) && rt->q4_ple_state)
        Q4W_PIECE(rt->q4_ple_state, 9ull * P36_Q4_HC * P36_N_EMBD * sizeof(float));
    if (hi == P36_N_LAYER) {
        if (!rt->q4_last_h || !rt->last_h) return -1;
        Q4W_PIECE(rt->q4_last_h, (uint64_t)P36_Q4_HC * P36_N_EMBD * sizeof(float));
        Q4W_PIECE(rt->last_h, (uint64_t)P36_N_EMBD * sizeof(float));
        if (rt->last_h_raw) Q4W_PIECE(rt->last_h_raw, (uint64_t)P36_N_EMBD * sizeof(float));
        if (rt->qsa_kraw_tail[P36_N_LAYER]) Q4W_PIECE(rt->qsa_kraw_tail[P36_N_LAYER], 4u * 128u * sizeof(float));
        if (with_logits) Q4W_PIECE(rt->logits, (uint64_t)P36_N_VOCAB * sizeof(float));
    }
#undef Q4W_PIECE
    return n;
}

static uint64_t q4w_align(uint64_t v) { return (v + 255u) & ~(uint64_t)255u; }

static uint64_t q4w_pieces_bytes(const q4w_piece *p, int n) {
    uint64_t b = 0;
    for (int i = 0; i < n; i++) b += q4w_align(p[i].n);
    return b;
}

uint64_t p36_qwen4_stage_snapshot_bytes(p36_session *s, uint32_t il_start, uint32_t il_end) {
    p36_vulkan_runtime *rt = NULL;
    q4w_piece p[Q4W_MAX_PIECES];
    if (!s || !s->engine || q4s_check(s->engine, s, il_start, il_end, &rt, NULL, 0) != 0) return 0;
    int n = q4w_snap_pieces(rt, il_start, il_end, il_end == P36_N_LAYER && rt->logits,
                            s->checkpoint_valid ? (uint32_t)s->checkpoint.len : 0u, p);
    return n < 0 ? 0 : q4w_pieces_bytes(p, n);
}

static int q4w_snapshot(p36_engine *e, p36_session *s, uint32_t il_start, uint32_t il_end,
                        uint32_t snap_id, uint32_t pos, char *err, size_t errlen, bool skip_logits) {
    int ret = 0;
    p36_vulkan_runtime *rt = NULL;
    q4w_piece p[Q4W_MAX_PIECES];
    if (err && errlen) err[0] = '\0';
    if ((ret = q4s_check(e, s, il_start, il_end, &rt, err, errlen)) != 0) return ret;
    if (snap_id >= P36_Q4_SNAP_SLOTS) Q4W_FAIL(-EINVAL, "qwen4 stage_snapshot: slot %u (max %u)", snap_id, P36_Q4_SNAP_SLOTS - 1u);
    if (!s->checkpoint_valid || (uint32_t)s->checkpoint.len != pos)
        Q4W_FAIL(-ESTALE, "qwen4 stage_snapshot: pos %u != session position %d", pos, s->checkpoint.len);
    if (q4w_verify_pending(s)) Q4W_FAIL(-EBUSY, "qwen4 stage_snapshot: an MTP verify is pending, commit it first");
    const bool last = il_end == P36_N_LAYER;
    const bool with_logits = !skip_logits && last && q4w_logits_current(s, rt);
    const int n = q4w_snap_pieces(rt, il_start, il_end, with_logits, pos, p);
    if (n < 0) Q4W_FAIL(-ENOTSUP, "qwen4 stage_snapshot: state of layers [%u,%u) is not allocated", il_start, il_end);
    const uint64_t total = q4w_pieces_bytes(p, n);
    p36_q4_snap_slot *sl = &rt->q4_snap[snap_id];
    sl->valid = false;
    sl->mark_seq = 0;   /* p36_session_mark stamps its own slots after this returns */
    sl->pinned = false;
    if (!sl->buf || sl->bytes < total) {
        p36_gpu_tensor_free(sl->buf);
        sl->buf = p36_gpu_tensor_alloc_readback(total ? total : 256u);
        sl->bytes = sl->buf ? total : 0;
        if (!sl->buf) Q4W_FAIL(-ENOMEM, "qwen4 stage_snapshot: no GPU memory for %llu bytes", (unsigned long long)total);
    }
    /* P36_SNAP_PROF=2: wait for the GPU before and after the copies, so the copy time is measured (measurement only:
     * it serializes the stage; the copies are otherwise recorded into the command stream and never waited for). */
    const char *pv = getenv("P36_SNAP_PROF");
    const bool timed = pv && pv[0] == '2';
    struct timespec ta, tb, tc;
    if (timed) { clock_gettime(CLOCK_MONOTONIC, &ta); (void)p36_gpu_synchronize(); clock_gettime(CLOCK_MONOTONIC, &tb); }
    uint64_t off = 0;
    for (int i = 0; i < n; i++) {
        if (!p36_gpu_tensor_copy(sl->buf, off, p[i].t, p[i].o, p[i].n)) Q4W_FAIL(-EIO, "qwen4 stage_snapshot: copy failed");
        off += q4w_align(p[i].n);
    }
    if (timed) {
        (void)p36_gpu_synchronize();
        clock_gettime(CLOCK_MONOTONIC, &tc);
        struct timespec rt;
        clock_gettime(CLOCK_REALTIME, &rt);
        fprintf(stderr, "p36 q4 snap timing [%u,%u) pos=%u pieces=%d bytes=%llu t=%.3f gpu_idle_wait_ms=%.3f copy_ms=%.3f\n",
                il_start, il_end, pos, n, (unsigned long long)total, (double)rt.tv_sec + rt.tv_nsec / 1e9,
                (tb.tv_sec - ta.tv_sec) * 1e3 + (tb.tv_nsec - ta.tv_nsec) / 1e6,
                (tc.tv_sec - tb.tv_sec) * 1e3 + (tc.tv_nsec - tb.tv_nsec) / 1e6);
    }
    sl->pos = pos;
    sl->lo = il_start;
    sl->hi = il_end;
    sl->gen = rt->q4_snap_gen;
    sl->tok_hash = q4w_tok_hash(s, pos);
    sl->logits_valid = with_logits;
    sl->mtp_end = (last && (rt->mtp_full.k || rt->mtp_full.paged)) ? (s->q4_mtp_end < pos ? s->q4_mtp_end : pos) : 0u;   /* card #280 */
    sl->valid = true;
    if (getenv("P36_SNAP_PROF"))
        fprintf(stderr, "p36 q4 snap [%u,%u) id=%u pos=%u bytes=%llu mtp_end=%u\n", il_start, il_end, snap_id, pos,
                (unsigned long long)total, sl->mtp_end);
done:
    return ret;
}

int p36_qwen4_stage_snapshot(p36_engine *e, p36_session *s, uint32_t il_start, uint32_t il_end,
                             uint32_t snap_id, uint32_t pos, char *err, size_t errlen) {
    return q4w_snapshot(e, s, il_start, il_end, snap_id, pos, err, errlen, false);
}

/* Session flags after the state moved to a new position without a forward (rollback, load). */
static void q4w_after_restore(p36_session *s, p36_vulkan_runtime *rt) {
    s->spec_tail_valid = false;
    s->spec_tail_tops_raw = false;
    s->spec_bonus_valid = false;
    s->mtp_draft_valid = false;
    s->mtp_draft_token = -1;
    s->gpu_top2_valid = false;
    s->logits_host_valid = false;
    rt->inp_q8_valid = false;
    rt->q4_mtp_fh_valid = false;
    rt->q4_mtp_fh_topk_valid = false;
    rt->q4_mtp_fh_want_topk = false;
}

static int q4w_rollback(p36_engine *e, p36_session *s, uint32_t il_start, uint32_t il_end,
                        uint32_t snap_id, uint32_t pos, char *err, size_t errlen) {
    int ret = 0;
    p36_vulkan_runtime *rt = NULL;
    q4w_piece p[Q4W_MAX_PIECES];
    if (err && errlen) err[0] = '\0';
    if ((ret = q4s_check(e, s, il_start, il_end, &rt, err, errlen)) != 0) return ret;
    if (snap_id >= P36_Q4_SNAP_SLOTS) Q4W_FAIL(-EINVAL, "qwen4 stage_rollback: slot %u (max %u)", snap_id, P36_Q4_SNAP_SLOTS - 1u);
    p36_q4_snap_slot *sl = &rt->q4_snap[snap_id];
    if (!sl->valid || sl->gen != rt->q4_snap_gen)
        Q4W_FAIL(-ESTALE, "qwen4 stage_rollback: slot %u is empty or the runtime was reset since", snap_id);
    if (sl->lo != il_start || sl->hi != il_end)
        Q4W_FAIL(-EINVAL, "qwen4 stage_rollback: slot %u holds layers [%u,%u), not [%u,%u)", snap_id, sl->lo, sl->hi,
                 il_start, il_end);
    if (sl->pos != pos) Q4W_FAIL(-ESTALE, "qwen4 stage_rollback: slot %u is at %u, not %u", snap_id, sl->pos, pos);
    if (!s->checkpoint_valid || (uint32_t)s->checkpoint.len < pos || q4w_tok_hash(s, pos) != sl->tok_hash)
        Q4W_FAIL(-ESTALE, "qwen4 stage_rollback: the session no longer holds the tokens of slot %u", snap_id);
    const int n = q4w_snap_pieces(rt, il_start, il_end, sl->logits_valid, pos, p);
    if (n < 0 || q4w_pieces_bytes(p, n) > sl->bytes) Q4W_FAIL(-EIO, "qwen4 stage_rollback: slot layout does not match");
    uint64_t off = 0;
    for (int i = 0; i < n; i++) {
        if (!p36_gpu_tensor_copy(p[i].t, p[i].o, sl->buf, off, p[i].n)) {
            p36_session_invalidate(s);
            Q4W_FAIL(-EIO, "qwen4 stage_rollback: copy failed, session invalidated");
        }
        off += q4w_align(p[i].n);
    }
    s->checkpoint.len = (int)pos;
    s->checkpoint_valid = true;
    if (rt->mflashkv) p36_mflashkv_truncate(rt->mflashkv, pos);
    q4w_after_restore(s, rt);
    s->logits_stale = !(il_end == P36_N_LAYER && sl->logits_valid);
    /* card #280: the snapshot's MTP KV watermark.  The MTP KV rows below it are not copied (same rule as the KV: rows
     * < pos are not rewritten while the prefix hash holds); the owner combines this with its live watermark, which
     * catches the one case where they were (qs_mtp_kv_after_rollback). */
    s->q4_mtp_end = sl->mtp_end;
done:
    return ret;
}

int p36_qwen4_stage_rollback(p36_engine *e, p36_session *s, uint32_t il_start, uint32_t il_end,
                             uint32_t snap_id, uint32_t pos, char *err, size_t errlen) {
    return q4w_rollback(e, s, il_start, il_end, snap_id, pos, err, errlen);
}

/* ---- Session mark: the server's cheap rewind for whole local Qwen4 sessions ----
 * Image rows live in KV below the mark. Neither the image spans nor rope_delta are part of the snapshot,
 * so a mark must cover every image, including any appended without a session reset. */
static bool q4w_whole_range(p36_session *s, uint32_t *lo, uint32_t *hi) {
    p36_qwen4_engine_range(s->engine, lo, hi);
    return *lo == 0u && *hi == P36_N_LAYER && !s->engine->qpool && p36_engine_uses_vulkan_runtime(s->engine);
}

static bool q4w_mark_vision_reaches_end(const p36_session *s, uint32_t pos) {
    if (!s || !s->vision_count) return false;
    for (size_t k = 0; k < s->vision_count; k++) {
        if ((uint64_t)s->vision_spans[k].token_start + s->vision_spans[k].embedding.token_count >= (uint64_t)pos)
            return true;
    }
    return false;
}

static int q4w_session_mark_impl(p36_session *s, bool pinned, char *err, size_t errlen) {
    uint32_t lo = 0, hi = 0;
    if (err && errlen) err[0] = '\0';
    if (!s || !s->engine || s->engine->variant != P36_VARIANT_QWEN4EXP || !q4w_whole_range(s, &lo, &hi)) {
        if (err && errlen) snprintf(err, errlen, "session mark: needs a whole local Qwen4 engine");
        return -ENOTSUP;
    }
    if (!s->checkpoint_valid || s->checkpoint.len <= 0) {
        if (err && errlen) snprintf(err, errlen, "session mark: session has no checkpoint");
        return -ESTALE;
    }
    const uint32_t at = (uint32_t)s->checkpoint.len;
    if (q4w_mark_vision_reaches_end(s, at)) {
        if (err && errlen) snprintf(err, errlen, "session mark: an image reaches the session position");
        return -EINVAL;
    }
    p36_vulkan_runtime *rt = s->runtime;
    if (!rt) return -EINVAL;
    const uint64_t th = q4w_tok_hash(s, at);
    if (pinned) {
        const p36_q4_snap_slot *sl0 = &rt->q4_snap[0];
        if (sl0->valid && sl0->gen == rt->q4_snap_gen && sl0->mark_seq && sl0->pinned &&
            sl0->pos == at && sl0->tok_hash == th)
            return 0;
    } else {
        for (uint32_t i = 0; i < P36_Q4_SNAP_SLOTS; i++) {   /* already marked here: keep existing slot */
            const p36_q4_snap_slot *sl = &rt->q4_snap[i];
            if (sl->valid && sl->gen == rt->q4_snap_gen && sl->mark_seq && sl->pos == at && sl->tok_hash == th)
                return 0;
        }
    }
    uint64_t newest = 0;
    for (uint32_t i = 0; i < P36_Q4_SNAP_SLOTS; i++) {
        const p36_q4_snap_slot *sl = &rt->q4_snap[i];
        if (sl->valid && sl->gen == rt->q4_snap_gen && sl->mark_seq > newest) newest = sl->mark_seq;
    }
    /* Slot 0 is reserved for pinned anchors; non-pinned ring marks rotate strictly across slots 1..P36_Q4_SNAP_SLOTS-1. */
    uint32_t id = 0u;
    if (!pinned) {
        id = 1u;
        bool found_free = false;
        for (uint32_t i = 1u; i < P36_Q4_SNAP_SLOTS; i++) {
            const p36_q4_snap_slot *sl = &rt->q4_snap[i];
            const bool live = sl->valid && sl->gen == rt->q4_snap_gen;
            if (!live) { id = i; found_free = true; break; }
            if (sl->mark_seq < rt->q4_snap[id].mark_seq) id = i;
        }
        (void)found_free;
    }
    int rc = q4w_snapshot(s->engine, s, lo, hi, id, at, err, errlen, pinned);
    if (rc == 0) {
        rt->q4_snap[id].mark_seq = newest + 1u;
        rt->q4_snap[id].pinned = pinned;
    }
    return rc;
}

int p36_session_mark(p36_session *s, char *err, size_t errlen) {
    if (s && s->engine && s->engine->qpool) {
        const int rc = p36_pool_mark_prompt(s, false);
        if (err && errlen) snprintf(err, errlen, "%s", rc ? "pool snapshot refused" : "");
        return rc;
    }
    return q4w_session_mark_impl(s, false, err, errlen);
}

int p36_session_mark_pinned(p36_session *s, bool pinned) {
    if (!s || !s->engine) return -EINVAL;
    if (s->engine->qpool) return p36_pool_mark_prompt(s, pinned);
    P36X(if (p36x_session_on(s)) return p36x_pool_mark(s, pinned);)
    char err[256];
    return q4w_session_mark_impl(s, pinned, err, sizeof(err));
}

int p36_session_rollback_to_mark(p36_session *s, int max_pos, char *err, size_t errlen) {
    uint32_t lo = 0, hi = 0;
    if (err && errlen) err[0] = '\0';
    if (s && s->engine && s->engine->qpool) {
        const int at = p36_pool_rewind(s, max_pos);
        if (at <= 0 && err && errlen) snprintf(err, errlen, "no pool snapshot at or before %d", max_pos);
        return at;
    }
    if (!s || !s->engine || s->engine->variant != P36_VARIANT_QWEN4EXP || !s->runtime ||
        !q4w_whole_range(s, &lo, &hi)) {
        if (err && errlen) snprintf(err, errlen, "session mark: needs a whole local Qwen4 engine");
        return -ENOTSUP;
    }
    /* The furthest usable mark first: q4w_rollback refuses one whose tokens the session no longer holds. */
    p36_vulkan_runtime *rt = s->runtime;
    int rc = -ESTALE;
    if (err && errlen) snprintf(err, errlen, "session mark: no mark at or before %d", max_pos);
    for (int tries = 0; tries < (int)P36_Q4_SNAP_SLOTS; tries++) {
        int best = -1;
        for (uint32_t i = 0; i < P36_Q4_SNAP_SLOTS; i++) {
            const p36_q4_snap_slot *sl = &rt->q4_snap[i];
            if (!sl->valid || sl->gen != rt->q4_snap_gen || !sl->mark_seq || sl->lo != lo || sl->hi != hi ||
                (int)sl->pos > max_pos) continue;
            if (best < 0 || sl->pos > rt->q4_snap[best].pos) best = (int)i;
        }
        if (best < 0) break;
        const uint32_t pos = rt->q4_snap[best].pos;
        if (s->vision_count) {
            const p36_vision_span *last = &s->vision_spans[s->vision_count - 1];
            if ((uint64_t)last->token_start + last->embedding.token_count >= pos) break;
        }
        rc = q4w_rollback(s->engine, s, lo, hi, (uint32_t)best, pos, err, errlen);
        if (rc == 0) {
            /* Replaying even the same tokens in different chunks can overwrite KV below a later mark. */
            for (uint32_t i = 0; i < P36_Q4_SNAP_SLOTS; i++) {
                if (rt->q4_snap[i].mark_seq && rt->q4_snap[i].pos > pos) {
                    rt->q4_snap[i].valid = false;
                    rt->q4_snap[i].pinned = false;
                }
            }
            return (int)pos;
        }
        if (rc != -ESTALE) return rc;
        max_pos = (int)pos - 1;   /* that mark's tokens are gone; try an earlier one */
    }
    return rc;
}

/* Highest valid local Qwen4 snapshot <= max_pos (or 0). Called by p36_session_reusable_prefix in core_qwen4_pool.inc. */
static int q4w_reusable_prefix(const p36_session *s, int common, int prompt_len) {
    uint32_t lo = 0, hi = 0;
    if (!s || !s->engine || s->engine->variant != P36_VARIANT_QWEN4EXP || !s->runtime || !s->checkpoint_valid)
        return 0;
    p36_qwen4_engine_range(s->engine, &lo, &hi);
    if (lo != 0u || hi != P36_N_LAYER || s->engine->qpool || !p36_engine_uses_vulkan_runtime(s->engine))
        return 0;
    const p36_vulkan_runtime *rt = (const p36_vulkan_runtime *)s->runtime;
    int best = 0;
    for (uint32_t i = 0; i < P36_Q4_SNAP_SLOTS; i++) {
        const p36_q4_snap_slot *sl = &rt->q4_snap[i];
        if (!sl->valid || sl->gen != rt->q4_snap_gen || !sl->mark_seq || sl->lo != lo || sl->hi != hi ||
            sl->pos == 0u || (int)sl->pos > common)
            continue;
        if ((int)sl->pos == prompt_len && !sl->logits_valid) continue;
        if (q4w_mark_vision_reaches_end(s, sl->pos)) continue;
        if ((int)sl->pos > s->checkpoint.len || q4w_tok_hash(s, sl->pos) != sl->tok_hash) continue;
        if ((int)sl->pos > best) best = (int)sl->pos;
    }
    return best;
}

/* ---- SAVE / LOAD (records, p36_q4snap_fmt.h) ---- */

/* The header this session would write (flags without LOGITS) for [lo, hi) at rows / kv_from / parts.
 * version 0 = the writer's choice: version 2 (MTP KV watermark) when the last stage has an MTP KV, else version 1 (the
 * same bytes as before card #280, so a record without MTP still loads in an older build).  Else the record's version
 * (a loader building the header it expects).  mtp_end (version 2 writer): s->q4_mtp_end, capped at rows. */
static void q4w_hdr(p36_session *s, p36_vulkan_runtime *rt, uint32_t lo, uint32_t hi, uint32_t rows,
                    uint32_t kv_from, uint32_t parts, uint32_t version, p36_q4sc_hdr *h) {
    memset(h, 0, sizeof(*h));
    if (!version) version = (hi == P36_N_LAYER && rt->mtp_full.k) ? P36_Q4SC_VERSION_2 : P36_Q4SC_VERSION_1;
    h->magic = P36_Q4SC_MAGIC;
    h->version = version;
    h->il_start = lo;
    h->il_end = hi;
    h->rows = rows;
    h->kv_from = kv_from;
    h->type_k = (uint32_t)s->engine->cache_type_k;
    h->type_v = (uint32_t)s->engine->cache_type_v;
    h->parts = parts;
    h->flags = q4w_flags(rt, lo, hi, version);
    h->ctx = (uint32_t)s->ctx_size;
    h->prefill_cap = rt->prefill_cap;
    h->cfg_hash = p36_qwen4_stage_config_hash(s);
    if (version >= P36_Q4SC_VERSION_2 && (h->flags & P36_Q4SC_F_MTP))
        h->mtp_end = s->q4_mtp_end < rows ? s->q4_mtp_end : rows;
}

uint64_t p36_qwen4_stage_save_bytes(p36_session *s, uint32_t il_start, uint32_t il_end, uint32_t kv_from, uint32_t parts) {
    p36_vulkan_runtime *rt = NULL;
    p36_q4sc_hdr h;
    p36_q4sc_geom g;
    if (q4w_check(s, il_start, il_end, &rt, NULL, 0) != 0 || !s->checkpoint_valid) return 0;
    q4w_hdr(s, rt, il_start, il_end, (uint32_t)s->checkpoint.len, kv_from, parts, 0u, &h);
    if ((parts & P36_Q4SC_PART_TAIL) && il_end == P36_N_LAYER && !s->logits_stale) h.flags |= P36_Q4SC_F_LOGITS;
    if (p36_q4sc_hdr_check(&h, P36_N_LAYER)) return 0;
    q4w_geom(s, rt, &g);
    return p36_q4sc_bytes(&h, &g);
}

/* One walker for write and read, in the order of p36_q4snap_fmt.h.  Read mode: *remaining counts down. */
static int q4w_body(p36_vulkan_runtime *rt, const p36_q4sc_hdr *h, bool write, FILE *fp,
                    uint64_t *remaining, char *err, size_t errlen) {
    if (!rt || rt->mflashkv) {
        p36_payload_set_err(err, errlen, "qwen4 stage ckpt: not with --nvme-kv-ram-mib");
        return 1;
    }
    const uint32_t rows = h->rows, from = h->kv_from;
    const uint32_t nblk = p36_q4sc_nblk(rows, rt->qsa_max_blocks), b0 = from / 4u;
    const uint32_t nb = nblk > b0 ? nblk - b0 : 0u;
    const bool qsa = (h->flags & P36_Q4SC_F_QSA) != 0u;
#define Q4W_IO(t, base, n) \
    (write ? p36_payload_write_tensor_at(fp, (t), (base), (n), err, errlen) \
           : p36_payload_read_tensor_at((t), fp, (base), (n), remaining, err, errlen))
    if (h->parts & P36_Q4SC_PART_KV) {
        for (uint32_t il = h->il_start; il < h->il_end; il++) {
            if (!p36_layer_is_full_attention(il)) continue;
            p36_vulkan_full_attn_cache *c = &rt->full[il];
            if (!c->k || !c->v || c->cap < rows) {
                p36_payload_set_err(err, errlen, "qwen4 stage ckpt: KV cache is shorter than the checkpoint");
                return 1;
            }
            if (Q4W_IO(c->k, (uint64_t)from * c->k_row_bytes, (uint64_t)(rows - from) * c->k_row_bytes) != 0 ||
                Q4W_IO(c->v, (uint64_t)from * c->v_row_bytes, (uint64_t)(rows - from) * c->v_row_bytes) != 0)
                return 1;
            if (qsa) {
                if (!rt->qsa_kpool_q8[il] || !rt->qsa_kpool_sc[il]) {
                    p36_payload_set_err(err, errlen, "qwen4 stage ckpt: QSA pool missing");
                    return 1;
                }
                if (Q4W_IO(rt->qsa_kpool_q8[il], (uint64_t)b0 * 128u, (uint64_t)nb * 128u) != 0 ||
                    Q4W_IO(rt->qsa_kpool_sc[il], (uint64_t)b0 * sizeof(float), (uint64_t)nb * sizeof(float)) != 0)
                    return 1;
            }
        }
        if (h->flags & P36_Q4SC_F_MTP) {
            /* v1: rows [from, rows).  v2 (card #280): rows [from, mtp_end), the rows below the watermark */
            p36_vulkan_full_attn_cache *c = &rt->mtp_full;
            const uint32_t mn = p36_q4sc_mtp_rows(h);
            if (!c->k || !c->v || (mn && c->cap < from + mn)) {
                p36_payload_set_err(err, errlen, "qwen4 stage ckpt: MTP KV cache is shorter than the checkpoint");
                return 1;
            }
            if (mn && (Q4W_IO(c->k, (uint64_t)from * c->k_row_bytes, (uint64_t)mn * c->k_row_bytes) != 0 ||
                       Q4W_IO(c->v, (uint64_t)from * c->v_row_bytes, (uint64_t)mn * c->v_row_bytes) != 0))
                return 1;
        }
        if (h->flags & P36_Q4SC_F_QSA_MTP) {
            if (Q4W_IO(rt->qsa_kpool_q8[P36_N_LAYER], (uint64_t)b0 * 128u, (uint64_t)nb * 128u) != 0 ||
                Q4W_IO(rt->qsa_kpool_sc[P36_N_LAYER], (uint64_t)b0 * sizeof(float), (uint64_t)nb * sizeof(float)) != 0)
                return 1;
        }
    }
    if (h->parts & P36_Q4SC_PART_TAIL) {
        for (uint32_t il = h->il_start; il < h->il_end; il++) {
            if (p36_layer_is_full_attention(il)) {
                if (qsa && Q4W_IO(rt->qsa_kraw_tail[il], 0, 4u * 128u * sizeof(float)) != 0) return 1;
                continue;
            }
            p36_vulkan_recurrent_cache *c = &rt->recurrent[il];
            const uint64_t sb = (uint64_t)P36_N_SSM_STATE * P36_N_SSM_STATE * P36_N_SSM_DT_RANK *
                                (rt->recur_state_f16 ? sizeof(uint16_t) : sizeof(float));
            if (!c->conv || !c->state || p36_gpu_tensor_bytes(c->state) != sb ||
                p36_gpu_tensor_bytes(c->conv) != p36_recurrent_conv_bytes()) {
                p36_payload_set_err(err, errlen, "qwen4 stage ckpt: GDN state missing or of another size");
                return 1;
            }
            if (Q4W_IO(c->conv, 0, p36_recurrent_conv_bytes()) != 0 || Q4W_IO(c->state, 0, sb) != 0) return 1;
        }
        if ((h->flags & P36_Q4SC_F_PLE) && Q4W_IO(rt->q4_ple_state, 0, 9ull * P36_Q4_HC * P36_N_EMBD * sizeof(float)) != 0)
            return 1;
        if (h->flags & P36_Q4SC_F_LAST) {
            if (Q4W_IO(rt->q4_last_h, 0, (uint64_t)P36_Q4_HC * P36_N_EMBD * sizeof(float)) != 0 ||
                Q4W_IO(rt->last_h, 0, (uint64_t)P36_N_EMBD * sizeof(float)) != 0)
                return 1;
            if ((h->flags & P36_Q4SC_F_LAST_H_RAW) && Q4W_IO(rt->last_h_raw, 0, (uint64_t)P36_N_EMBD * sizeof(float)) != 0)
                return 1;
            if ((h->flags & P36_Q4SC_F_QSA_MTP) && Q4W_IO(rt->qsa_kraw_tail[P36_N_LAYER], 0, 4u * 128u * sizeof(float)) != 0)
                return 1;
            if ((h->flags & P36_Q4SC_F_LOGITS) && Q4W_IO(rt->logits, 0, (uint64_t)P36_N_VOCAB * sizeof(float)) != 0)
                return 1;
        }
    }
#undef Q4W_IO
    return 0;
}

int p36_qwen4_stage_save(p36_session *s, uint32_t il_start, uint32_t il_end, uint32_t kv_from, uint32_t parts,
                         FILE *fp, char *err, size_t errlen) {
    int ret = 0;
    p36_vulkan_runtime *rt = NULL;
    p36_q4sc_hdr h;
    if (err && errlen) err[0] = '\0';
    if ((ret = q4w_check(s, il_start, il_end, &rt, err, errlen)) != 0) return ret;
    if (!fp) Q4W_FAIL(-EINVAL, "qwen4 stage_save: no file");
    if (!s->checkpoint_valid || s->checkpoint.len <= 0) Q4W_FAIL(-EINVAL, "qwen4 stage_save: session has no valid checkpoint");
    if (q4w_verify_pending(s)) Q4W_FAIL(-EBUSY, "qwen4 stage_save: an MTP verify is pending, commit it first");
    q4w_hdr(s, rt, il_start, il_end, (uint32_t)s->checkpoint.len, kv_from, parts, 0u, &h);
    if ((parts & P36_Q4SC_PART_TAIL) && il_end == P36_N_LAYER && q4w_logits_current(s, rt)) h.flags |= P36_Q4SC_F_LOGITS;
    const char *why = p36_q4sc_hdr_check(&h, P36_N_LAYER);
    if (why) Q4W_FAIL(-EINVAL, "qwen4 stage_save: %s (rows %u, kv_from %u, parts %u)", why, h.rows, kv_from, parts);
    uint32_t w[P36_Q4SC_HDR_WORDS + P36_Q4SC_EXT_WORDS];
    p36_q4sc_hdr_pack(&h, w);
    p36_q4sc_ext_pack(&h, w + P36_Q4SC_HDR_WORDS);
    const uint32_t nw = P36_Q4SC_HDR_WORDS + p36_q4sc_ext_words(h.version);
    for (uint32_t i = 0; i < nw; i++)
        if (p36_payload_write_u32(fp, w[i], err, errlen) != 0) Q4W_FAIL(-EIO, "qwen4 stage_save: header write failed");
    if (q4w_body(rt, &h, true, fp, NULL, err, errlen) != 0) { ret = -EIO; goto done; }
done:
    return ret;
}

int p36_qwen4_stage_load(p36_session *s, uint32_t il_start, uint32_t il_end, FILE *fp, uint64_t bytes,
                         uint32_t *rows_out, uint32_t *parts_out, char *err, size_t errlen) {
    int ret = 0;
    p36_vulkan_runtime *rt = NULL;
    p36_q4sc_hdr h, want;
    p36_q4sc_geom g;
    uint64_t remaining = bytes;
    uint32_t w[P36_Q4SC_HDR_WORDS];
    if (err && errlen) err[0] = '\0';
    if ((ret = q4w_check(s, il_start, il_end, &rt, err, errlen)) != 0) return ret;
    if (!fp) Q4W_FAIL(-EINVAL, "qwen4 stage_load: no file");
    for (uint32_t i = 0; i < P36_Q4SC_HDR_WORDS; i++)
        if (p36_payload_read_u32(fp, &w[i], &remaining, err, errlen) != 0) Q4W_FAIL(-EBADMSG, "qwen4 stage_load: short header");
    p36_q4sc_hdr_unpack(w, &h);
    if (h.version == P36_Q4SC_VERSION_2) {   /* card #280: the extension (MTP KV watermark) follows the header */
        uint32_t x[P36_Q4SC_EXT_WORDS];
        for (uint32_t i = 0; i < P36_Q4SC_EXT_WORDS; i++)
            if (p36_payload_read_u32(fp, &x[i], &remaining, err, errlen) != 0) Q4W_FAIL(-EBADMSG, "qwen4 stage_load: short header");
        const char *xw = p36_q4sc_ext_unpack(x, &h);
        if (xw) Q4W_FAIL(-EBADMSG, "qwen4 stage_load: %s", xw);
    }
    const char *why = p36_q4sc_hdr_check(&h, P36_N_LAYER);
    if (why) Q4W_FAIL(-EBADMSG, "qwen4 stage_load: %s", why);
    /* want: F_MTP = the runtime has an MTP KV, for every record version; p36_q4sc_hdr_match does not compare a v1
     * record's F_MTP (it followed the fill switch at the save), so a v1 record loads whatever the switch is now */
    q4w_hdr(s, rt, il_start, il_end, h.rows, h.kv_from, h.parts, P36_Q4SC_VERSION_2, &want);
    if ((why = p36_q4sc_hdr_match(&h, &want)) != NULL) Q4W_FAIL(-EBADMSG, "qwen4 stage_load: %s", why);
    q4w_geom(s, rt, &g);
    if (p36_q4sc_bytes(&h, &g) != bytes)
        Q4W_FAIL(-EBADMSG, "qwen4 stage_load: record is %llu bytes, its header says %llu", (unsigned long long)bytes,
                 (unsigned long long)p36_q4sc_bytes(&h, &g));
    if (h.parts & P36_Q4SC_PART_KV) {
        /* the MTP KV grows only while the per-call fill switch is on (p36_vulkan_runtime_reserve_kv): a record with
         * MTP rows needs it on for the reserve, whatever the last step of this session did */
        const bool mtp_on = rt->mtp_enabled;
        if ((h.flags & P36_Q4SC_F_MTP) && rt->mtp_full.k) rt->mtp_enabled = true;
        const bool ok = p36_session_reserve_kv(s, h.rows, h.kv_from);
        rt->mtp_enabled = mtp_on;
        if (!ok) Q4W_FAIL(-ENOMEM, "qwen4 stage_load: failed to grow the KV cache to %u", h.rows);
    }
    rt->q4_snap_gen++;   /* the state no longer matches any snapshot slot */
    if (q4w_body(rt, &h, false, fp, &remaining, err, errlen) != 0) {
        s->checkpoint_valid = false;
        s->q4_mtp_end = s->q4_mtp_cov = 0u;
        ret = -EIO;
        goto done;
    }
    if (remaining != 0) Q4W_FAIL(-EBADMSG, "qwen4 stage_load: trailing bytes");
    q4w_after_restore(s, rt);
    /* card #280: MTP KV watermark.  KV parts extend the restored prefix, the tail sets the watermark (0 for a v1 record:
     * a hole, so no draft until the request refills) and ends the chain. */
    s->q4_mtp_cov = p36_q4sc_mtp_cov_after_kv(s->q4_mtp_cov, &h);
    if (h.parts & P36_Q4SC_PART_TAIL) {
        s->q4_mtp_end = p36_q4sc_mtp_end_after_tail(s->q4_mtp_cov, &h);
        s->q4_mtp_cov = 0u;
    }
    if (h.parts & P36_Q4SC_PART_TAIL) {
        if (h.flags & P36_Q4SC_F_LOGITS) {
            if (!p36_gpu_tensor_read(rt->logits, 0, s->logits, (uint64_t)P36_N_VOCAB * sizeof(float)))
                Q4W_FAIL(-EIO, "qwen4 stage_load: logits read-back failed");
            s->logits_host_valid = true;
            s->logits_stale = false;
        } else {
            s->logits_stale = true;
        }
    }
    if (rows_out) *rows_out = h.rows;
    if (parts_out) *parts_out = h.parts;
done:
    return ret;
}

int p36_qwen4_stage_load_finish(p36_session *s, const int32_t *tokens, uint32_t n, char *err, size_t errlen) {
    if (err && errlen) err[0] = '\0';
    if (!s || !tokens || n == 0 || n >= (uint32_t)s->ctx_size) {
        if (err && errlen) snprintf(err, errlen, "qwen4 stage_load_finish: bad arguments");
        return -EINVAL;
    }
    s->checkpoint.len = 0;
    for (uint32_t i = 0; i < n; i++) p36_tokens_push(&s->checkpoint, tokens[i]);
    s->checkpoint_valid = true;
    /* a record is text: the M-RoPE offset of an earlier image in this session must not move its rows */
    free(s->vision_spans);
    s->vision_spans = NULL;
    s->vision_count = 0;
    s->vision_state = false;
    s->rope_delta = 0;
    s->q4s_pre_valid = false;
    s->spec_tail_valid = false;
    s->mtp_draft_valid = false;
    return 0;
}

/* ---- p36_ckpt store wrappers (contract of p36_inkling2_ckpt_take / _restore) ---- */

int p36_qwen4_ckpt_take(p36_session *s, p36_ckpt_store *st, uint32_t il_start, uint32_t il_end, char *err, size_t errlen) {
    if (!s || !st || !s->checkpoint_valid || s->checkpoint.len <= 0) {
        p36_payload_set_err(err, errlen, "qwen4 ckpt take: no valid session");
        return -1;
    }
    if (p36_ckpt_busy(st)) return 1;
    const uint32_t rows = (uint32_t)s->checkpoint.len;
    uint32_t c_rows = 0, kv_end = 0;
    p36_ckpt_committed(st, &c_rows, &kv_end, NULL);
    if (c_rows > 0 && (c_rows >= rows || p36_ckpt_committed_hash(st) != q4w_tok_hash(s, c_rows))) {
        p36_ckpt_reset(st);   /* another conversation took the slot, or it was rewound: start the chain again */
        kv_end = 0;
        c_rows = 0;
    }
    /* the store chains KV parts on 32-row boundaries: rows [c_rows & ~31, c_rows) are written again */
    const uint32_t kv_from = c_rows ? (c_rows & ~31u) : kv_end;
    const uint32_t to = (rows + 31u) & ~31u;
    char *kv = NULL, *tail = NULL;
    size_t kv_len = 0, tail_len = 0;
    int rc = 0;
    if (rows > kv_from) {
        FILE *f = open_memstream(&kv, &kv_len);
        if (!f) { p36_payload_set_err(err, errlen, "qwen4 ckpt take: no memory stream"); return -1; }
        rc = p36_qwen4_stage_save(s, il_start, il_end, kv_from, P36_CKPT_KV, f, err, errlen);
        fclose(f);
        if (rc != 0) { free(kv); return -1; }
    }
    FILE *g = open_memstream(&tail, &tail_len);
    if (!g) { free(kv); p36_payload_set_err(err, errlen, "qwen4 ckpt take: no memory stream"); return -1; }
    rc = p36_qwen4_stage_save(s, il_start, il_end, 0, P36_CKPT_TAIL, g, err, errlen);
    fclose(g);
    if (rc != 0) { free(kv); free(tail); return -1; }
    rc = p36_ckpt_submit(st, kv_from, to, kv, kv_len, tail, tail_len, rows, q4w_tok_hash(s, rows));
    if (rc != 0) {
        free(kv);
        free(tail);
        if (rc < 0) p36_payload_set_err(err, errlen, "qwen4 ckpt take: store refused the checkpoint");
        return rc < 0 ? -1 : 1;
    }
    return 0;
}

int p36_qwen4_ckpt_restore(p36_session *s, const char *root, uint32_t slot, uint32_t il_start, uint32_t il_end,
                           const int32_t *tokens, uint32_t n_tokens, uint32_t want_rows, bool reset,
                           uint32_t *rows_out, char *err, size_t errlen) {
    p36_ckpt_info info;
    int lr = p36_ckpt_load(root, slot, il_start, il_end, true, &info, err, errlen);
    if (lr == 1) return 1;
    if (lr != 0) return -1;
    int rc = -1;
    if (info.rows > n_tokens || (want_rows && info.rows != want_rows) ||
        info.tok_hash != p36_ckpt_hash_tokens(tokens, info.rows)) {
        p36_payload_set_err(err, errlen, "qwen4 ckpt restore: stored position or token hash does not match the history");
        rc = 1;
        goto done;
    }
    if (reset) p36_session_invalidate(s);
    for (uint32_t i = 0; i <= info.n_kv; i++) {
        const char *nm = i < info.n_kv ? info.kv[i].name : info.tail_name;
        const uint64_t len = i < info.n_kv ? info.kv[i].len : info.tail_len;
        char path[640];
        snprintf(path, sizeof(path), "%s/%s", info.dir, nm);
        FILE *f = fopen(path, "rb");
        if (!f) { p36_payload_set_err(err, errlen, "qwen4 ckpt restore: cannot open a checkpoint file"); goto done; }
        uint32_t rows = 0, parts = 0;
        int r = p36_qwen4_stage_load(s, il_start, il_end, f, len, &rows, &parts, err, errlen);
        fclose(f);
        if (r != 0) goto done;
        const bool is_tail = i == info.n_kv;
        if (is_tail ? (rows != info.rows || parts != P36_CKPT_TAIL)
                    : (((rows + 31u) & ~31u) != info.kv[i].to || parts != P36_CKPT_KV)) {
            p36_payload_set_err(err, errlen, "qwen4 ckpt restore: a file does not match the manifest entry");
            goto done;
        }
    }
    if (p36_qwen4_stage_load_finish(s, tokens, info.rows, err, errlen) != 0) goto done;
    if (rows_out) *rows_out = info.rows;
    rc = 0;
done:
    p36_ckpt_info_free(&info);
    return rc;
}

#undef Q4W_FAIL

#else /* P36_NO_GPU */

int p36_qwen4_stage_snapshot(p36_engine *e, p36_session *s, uint32_t il_start, uint32_t il_end,
                             uint32_t snap_id, uint32_t pos, char *err, size_t errlen) {
    (void)e; (void)s; (void)il_start; (void)il_end; (void)snap_id; (void)pos;
    if (err && errlen) snprintf(err, errlen, "qwen4 stage snapshot needs the Vulkan backend");
    return -ENOTSUP;
}
int p36_qwen4_stage_rollback(p36_engine *e, p36_session *s, uint32_t il_start, uint32_t il_end,
                             uint32_t snap_id, uint32_t pos, char *err, size_t errlen) {
    (void)e; (void)s; (void)il_start; (void)il_end; (void)snap_id; (void)pos;
    if (err && errlen) snprintf(err, errlen, "qwen4 stage rollback needs the Vulkan backend");
    return -ENOTSUP;
}
uint64_t p36_qwen4_stage_snapshot_bytes(p36_session *s, uint32_t il_start, uint32_t il_end) {
    (void)s; (void)il_start; (void)il_end;
    return 0;
}
int p36_qwen4_stage_save(p36_session *s, uint32_t il_start, uint32_t il_end, uint32_t kv_from, uint32_t parts,
                         FILE *fp, char *err, size_t errlen) {
    (void)s; (void)il_start; (void)il_end; (void)kv_from; (void)parts; (void)fp;
    if (err && errlen) snprintf(err, errlen, "qwen4 stage save needs the Vulkan backend");
    return -ENOTSUP;
}
uint64_t p36_qwen4_stage_save_bytes(p36_session *s, uint32_t il_start, uint32_t il_end, uint32_t kv_from, uint32_t parts) {
    (void)s; (void)il_start; (void)il_end; (void)kv_from; (void)parts;
    return 0;
}
int p36_qwen4_stage_load(p36_session *s, uint32_t il_start, uint32_t il_end, FILE *fp, uint64_t bytes,
                         uint32_t *rows_out, uint32_t *parts_out, char *err, size_t errlen) {
    (void)s; (void)il_start; (void)il_end; (void)fp; (void)bytes; (void)rows_out; (void)parts_out;
    if (err && errlen) snprintf(err, errlen, "qwen4 stage load needs the Vulkan backend");
    return -ENOTSUP;
}
int p36_qwen4_stage_load_finish(p36_session *s, const int32_t *tokens, uint32_t n, char *err, size_t errlen) {
    (void)s; (void)tokens; (void)n;
    if (err && errlen) snprintf(err, errlen, "qwen4 stage load needs the Vulkan backend");
    return -ENOTSUP;
}
int p36_qwen4_ckpt_take(p36_session *s, p36_ckpt_store *st, uint32_t il_start, uint32_t il_end, char *err, size_t errlen) {
    (void)s; (void)st; (void)il_start; (void)il_end;
    p36_payload_set_err(err, errlen, "needs the Vulkan backend");
    return -1;
}
int p36_qwen4_ckpt_restore(p36_session *s, const char *root, uint32_t slot, uint32_t il_start, uint32_t il_end,
                           const int32_t *tokens, uint32_t n_tokens, uint32_t want_rows, bool reset,
                           uint32_t *rows_out, char *err, size_t errlen) {
    (void)s; (void)root; (void)slot; (void)il_start; (void)il_end; (void)tokens; (void)n_tokens; (void)want_rows;
    (void)reset; (void)rows_out;
    p36_payload_set_err(err, errlen, "needs the Vulkan backend");
    return -1;
}
int p36_session_mark(p36_session *s, char *err, size_t errlen) {
    (void)s;
    if (err && errlen) snprintf(err, errlen, "session mark needs the Vulkan backend");
    return -ENOTSUP;
}
int p36_session_mark_pinned(p36_session *s, bool pinned) {
    (void)s; (void)pinned;
    return -ENOTSUP;
}
int p36_session_rollback_to_mark(p36_session *s, int max_pos, char *err, size_t errlen) {
    (void)s; (void)max_pos;
    if (err && errlen) snprintf(err, errlen, "session mark needs the Vulkan backend");
    return -ENOTSUP;
}
static int q4w_reusable_prefix(const p36_session *s, int common, int prompt_len) {
    (void)s; (void)common; (void)prompt_len;
    return 0;
}
#endif

/* Card #280: the MTP KV watermark that SNAPSHOT / SAVE take and ROLLBACK / LOAD give back (both builds). */
void p36_qwen4_stage_set_mtp_end(p36_session *s, uint32_t end) {
    if (s) s->q4_mtp_end = end;
}
uint32_t p36_qwen4_stage_mtp_end(const p36_session *s) {
    return s ? s->q4_mtp_end : 0u;
}
