/* Inkling-2 batched sessions, stage release, pool open.
 * Split out of core_inkling2.inc (textual include, order matters: see MAP.md). */
#ifndef P36_NO_GPU
static void p36_inkling2_batch_free(p36_engine *e) {
    p36_ink_batch_state *b = e ? (p36_ink_batch_state *)e->ink_batch : NULL;
    if (!b) return;
    for (int k = 0; k < P36_INK_RV_COUNT; k++)
        for (uint32_t r = 0; r < P36_INK_BATCH_MAX; r++) p36_gpu_tensor_free(b->rv[k][r]);
    p36_inkling2_scratch_free(&b->sc);
    p36_gpu_tensor_free(b->stage[0]);
    p36_gpu_tensor_free(b->stage[1]);
    p36_gpu_tensor_free(b->logits);
    free(b);
    e->ink_batch = NULL;
}

static p36_ink_batch_state *p36_inkling2_batch_get(p36_engine *e, const p36_inkling2_hparams *hp) {
    if (e->ink_batch) return (p36_ink_batch_state *)e->ink_batch;
    p36_ink_batch_state *b = xcalloc(1, sizeof(*b));
    e->ink_batch = b;
    const uint64_t D = hp->n_embd;
    const uint64_t Q = (uint64_t)hp->n_head * hp->n_head_dim;
    const uint64_t KV = (uint64_t)hp->n_head_kv * hp->n_head_dim;
    if (!p36_inkling2_scratch_init(&b->sc, P36_INK_BATCH_MAX, false)) goto fail;
    b->stage[0] = p36_gpu_tensor_alloc((uint64_t)P36_INK_BATCH_MAX * D * sizeof(float));
    b->stage[1] = p36_gpu_tensor_alloc((uint64_t)P36_INK_BATCH_MAX * D * sizeof(float));
    b->logits = p36_gpu_tensor_alloc((uint64_t)P36_INK_BATCH_MAX * hp->n_vocab_padded * sizeof(float));
    if (!b->stage[0] || !b->stage[1] || !b->logits) goto fail;
    {
        p36_gpu_tensor *base[P36_INK_RV_COUNT] = {
            [P36_INK_RV_Q] = b->sc.q_buf,          [P36_INK_RV_K] = b->sc.k_buf,
            [P36_INK_RV_V] = b->sc.v_buf,          [P36_INK_RV_R] = b->sc.r_buf,
            [P36_INK_RV_SINKS] = b->sc.sinks_buf,  [P36_INK_RV_GATE] = b->sc.gate_buf,
            [P36_INK_RV_KDYN] = b->sc.k_dyn,       [P36_INK_RV_VDYN] = b->sc.v_dyn,
            [P36_INK_RV_ATTN_OUT] = b->sc.attn_out, [P36_INK_RV_WO_OUT] = b->sc.wo_out,
            [P36_INK_RV_CUR] = b->sc.cur,          [P36_INK_RV_FFN_INP] = b->sc.ffn_inp,
            [P36_INK_RV_MOE_OUT] = b->sc.moe_out,
        };
        const uint64_t width[P36_INK_RV_COUNT] = {
            [P36_INK_RV_Q] = Q, [P36_INK_RV_K] = KV, [P36_INK_RV_V] = KV,
            [P36_INK_RV_R] = (uint64_t)hp->n_head * hp->n_relative,
            [P36_INK_RV_SINKS] = hp->n_head, [P36_INK_RV_GATE] = Q,
            [P36_INK_RV_KDYN] = (uint64_t)hp->n_conv * hp->n_head_kv,
            [P36_INK_RV_VDYN] = (uint64_t)hp->n_conv * hp->n_head_kv,
            [P36_INK_RV_ATTN_OUT] = Q, [P36_INK_RV_WO_OUT] = D,
            [P36_INK_RV_CUR] = D, [P36_INK_RV_FFN_INP] = D, [P36_INK_RV_MOE_OUT] = D,
        };
        for (int k = 0; k < P36_INK_RV_COUNT; k++) {
            const uint64_t bytes = width[k] * sizeof(float);
            for (uint32_t r = 0; r < P36_INK_BATCH_MAX; r++) {
                b->rv[k][r] = p36_gpu_tensor_view(base[k], (uint64_t)r * bytes, bytes);
                if (!b->rv[k][r]) goto fail;
            }
        }
    }
    return b;

fail:
    fprintf(stderr, "p36: inkling2 batch scratch alloc failed\n");
    p36_inkling2_batch_free(e);
    return NULL;
}

/* Vision sessions decode like text sessions on Inkling: p36_session_sync_vision forces
 * rope_delta to 0 for P36_VARIANT_INKLING2_LOOP and the forward pass ignores the 3-axis image
 * positions, so a row's decode position is checkpoint.len exactly as for a text row. The Qwen
 * driver needs rope_delta, which is why it excludes vision sessions. P36_INK_BATCH_VISION=0
 * puts image sessions back on the ordered path. */
static bool p36_ink_batch_vision_enabled(void) {
    const char *v = getenv("P36_INK_BATCH_VISION");
    return !(v && v[0] == '0');
}

static bool p36_inkling2_sessions_batch_supported(p36_decode_item *items, int count, p36_engine *e) {
    const char *en = getenv("P36_INK_SESSION_BATCH");
    if (en && en[0] && !strcmp(en, "0")) return false;
    if (!items || !e || count < 2 || count > (int)P36_INK_BATCH_MAX) return false;
    if (e->ink_harmonic) return false;
    const p36_inkling2_hparams *hp = (const p36_inkling2_hparams *)e->ink_hparams;
    if (!hp || !e->ink_weights || hp->n_vocab_unpadded != (uint32_t)P36_N_VOCAB) return false;
    for (int i = 0; i < count; i++) {
        p36_session *s = items[i].session;
        p36_vulkan_runtime *rt = s ? (p36_vulkan_runtime *)s->runtime : NULL;
        if (!s || s->engine != e || (s->vision_state && !p36_ink_batch_vision_enabled()) ||
            !s->checkpoint_valid || !rt || !rt->ink)
            return false;
    }
    return true;
}

/* One forward over `count` rows.  live < 0: every row is live.  live >= 0:
 * only that row is live, the rest mirror it (E3 split mode). */
static bool p36_inkling2_batch_forward(p36_ink_batch_state *b, p36_engine *e,
                                       p36_decode_item *items, int count, int live) {
    const p36_inkling2_hparams *hp = (const p36_inkling2_hparams *)e->ink_hparams;
    p36_ink_row row[P36_INK_BATCH_MAX];
    int tokens[P36_INK_BATCH_MAX];
    for (int r = 0; r < count; r++) {
        const int src = (live < 0) ? r : live;
        p36_session *s = items[src].session;
        row[r].ink = (p36_inkling2_runtime *)((p36_vulkan_runtime *)s->runtime)->ink;
        row[r].pos0 = (uint32_t)s->checkpoint.len;
        row[r].n_tok = 1u;
        row[r].ghost_of = (live < 0 || r == live) ? -1 : live;
        tokens[r] = items[src].token;
    }
    p36_gpu_tensor *stage = b->stage[b->stage_flip & 1u];
    b->stage_flip ^= 1u;
    p36_ink_fwd f = {
        .m = &e->model, .hp = hp, .w = (const p36_inkling2_weights *)e->ink_weights,
        .sc = &b->sc, .row = row, .n_row = (uint32_t)count, .n_tok = (uint32_t)count,
        .rv = b->rv,
    };
    f.pool = e->pool;
    return p36_inkling2_forward_rows(&f, tokens, NULL, stage, b->logits, true);
}

static bool p36_inkling2_batch_read_logits(p36_ink_batch_state *b, const p36_inkling2_hparams *hp,
                                           p36_session *s, int r) {
    /* Rows are n_vocab_padded apart in the LM-head output, not P36_N_VOCAB. */
    if (!p36_gpu_tensor_read(b->logits, (uint64_t)r * hp->n_vocab_padded * sizeof(float),
                             s->logits, (uint64_t)hp->n_vocab_unpadded * sizeof(float)))
        return false;
    s->logits_host_valid = true;
    s->gpu_top2_valid = false;
    s->spec_bonus_valid = false;
    return true;
}

/* Several planned sessions: an idle session must not keep its prefill slab (~250 MB at chunk 1024). */
static void p36_session_release_prefill_slab(p36_session *s) {
    if (!s || !s->engine || s->engine->planned_sessions <= 1u || !s->runtime) return;
    if (s->engine->variant != P36_VARIANT_INKLING2_LOOP) return;
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    p36_inkling2_runtime *ink = (p36_inkling2_runtime *)rt->ink;
    if (!ink || ink->prefill.cap == 0) return;
    p36_gpu_synchronize();
    p36_inkling2_scratch_free(&ink->prefill);
    p36_gpu_trim_scratch();
}

static bool p36_inkling2_sessions_eval_batch_vulkan(p36_decode_item *items, int count) {
    p36_engine *e = items[0].session->engine;
    const p36_inkling2_hparams *hp = (const p36_inkling2_hparams *)e->ink_hparams;
    if (!hp || count < 1 || count > (int)P36_INK_BATCH_MAX) return false;
    p36_ink_batch_state *b = p36_inkling2_batch_get(e, hp);
    if (!b) return false;

    for (int i = 0; i < count; i++) {
        p36_session *s = items[i].session;
        p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
        p36_inkling2_runtime *ink = (p36_inkling2_runtime *)rt->ink;
        const uint32_t pos = (uint32_t)s->checkpoint.len;
        if (pos + 1u > ink->full_kv_cap &&
            !p36_inkling2_vulkan_runtime_reserve_kv(rt, pos + 1u, ink->full_kv_limit, pos)) {
            fprintf(stderr, "p36: inkling2 batch failed to grow full KV cache to %u\n", pos + 1u);
            return false;
        }
        /* Same as the single-session decode path: drop the lazy prefill slab. */
        if (ink->prefill.cap != 0) {
            p36_gpu_synchronize();
            p36_inkling2_scratch_free(&ink->prefill);
            p36_gpu_trim_scratch();
        }
        s->spec_tail_valid = false;
        s->logits_stale = false;
    }

    const char *split_env = getenv("P36_INK_BATCH_SPLIT");
    const bool split = split_env && !strcmp(split_env, "1");
    if (getenv("P36_VK_SESSION_BATCH_LOG"))
        fprintf(stderr, "p36: inkling2 session batch rows=%d split=%d\n", count, split ? 1 : 0);
    bool ok = true;
    p36_gpu_set_q8_nx_rows(getenv("P36_INK_Q8_NX") ? getenv("P36_INK_Q8_NX")[0] != '0' : true);
    if (!split) {
        ok = p36_inkling2_batch_forward(b, e, items, count, -1);
        for (int i = 0; ok && i < count; i++)
            ok = p36_inkling2_batch_read_logits(b, hp, items[i].session, i);
    } else {
        for (int i = 0; ok && i < count; i++)
            ok = p36_inkling2_batch_forward(b, e, items, count, i) &&
                 p36_inkling2_batch_read_logits(b, hp, items[i].session, i);
    }
    p36_gpu_set_q8_nx_rows(false);
    return ok;
}

/* ---- Pipeline stage execution (RPC) ----------------------------------------
 * One decode step for 1..4 sessions (one token each) over logical layers
 * [il_start, il_end).  A stage process owns its sessions' KV and conv state for its own layers
 * and advances each session by the step token when it finishes, so the position of the next
 * step is checkpoint.len on every stage.  What crosses a cut is sc->cur, the n_blocks
 * block vectors of sc->blocks_normed and the scalar n_blocks (see src/core/p36_rpc_boundary.h).
 * Cuts are legal before the loop core (il <= loop_start), after it
 * (il >= loop_start + n_core * loop_count) and at 0 and n_logical_layer; the core's per-pass
 * state is rebuilt inside the core and never leaves it. */
#include "p36_rpc_boundary.h"

static bool p36_inkling2_cut_legal(const p36_inkling2_hparams *hp, uint32_t il) {
    const uint32_t n_core = hp->loop_count > 1 ? (hp->loop_end - hp->loop_start) : 0;
    if (il > hp->n_logical_layer) return false;
    if (il == 0 || il == hp->n_logical_layer || n_core == 0) return true;
    /* Only the two boundaries of the loop core are tested and documented. */
    return il == hp->loop_start || il == hp->loop_start + n_core * hp->loop_count;
}

/* The block count and prelude count a boundary at layer il must carry: the same bookkeeping as layer_rows
 * (a block is pushed at every physical layer with ip % attn_res_block_size == 0; the loop start saves the
 * count in pass 0 and restores it in later passes). A receiver must not trust the sender's values: they pick
 * the GPU block slots that later layers write. */
static bool p36_inkling2_expected_blocks(const p36_inkling2_hparams *hp, uint32_t il, uint32_t *n_blocks, uint32_t *prelude) {
    const uint32_t n_core = hp->loop_count > 1 ? (hp->loop_end - hp->loop_start) : 0;
    uint32_t n = 0, pre = 0;
    for (uint32_t l = 0; l < il; l++) {
        uint32_t ip;
        int pass = -1;
        if (n_core > 0 && l >= hp->loop_start && l < hp->loop_start + n_core * hp->loop_count) {
            pass = (int)((l - hp->loop_start) / n_core);
            ip = hp->loop_start + ((l - hp->loop_start) % n_core);
        } else if (n_core > 0 && l >= hp->loop_start + n_core * hp->loop_count) {
            ip = hp->loop_end + (l - (hp->loop_start + n_core * hp->loop_count));
        } else {
            ip = l;
        }
        if (n_core > 0 && ip == hp->loop_start && pass >= 0) {
            if (pass == 0) pre = n; else n = pre;
        }
        if (hp->attn_res_block_size != 0u && (ip % hp->attn_res_block_size) == 0u) n++;
    }
    if (n > P36_RPC_MAX_BLOCKS || pre > P36_RPC_MAX_BLOCKS) return false;
    *n_blocks = n;
    *prelude = pre;
    return true;
}

/* Host-visible transfer tensor for the cut state (cur plus up to 4 blocks, n vector rows each).
 * Grows on demand; one per process. */
static p36_gpu_tensor *p36_ink_stage_io_get(uint64_t bytes) {
    static p36_gpu_tensor *io;
    static uint64_t io_bytes;
    if (io && io_bytes >= bytes) return io;
    if (io) { p36_gpu_synchronize(); p36_gpu_tensor_free(io); io = NULL; io_bytes = 0; }
    io = p36_gpu_tensor_alloc_readback(bytes);
    if (io) io_bytes = bytes;
    return io;
}

#include <time.h>
static double p36_stage_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}
static int g_stage_prof_on = -1;
static double g_stage_prof_sum[4];
static int g_stage_prof_n;

#define P36_INK_STAGE_FAIL(code, ...) \
    do { if (err && errlen) snprintf(err, errlen, __VA_ARGS__); ret = (code); goto done; } while (0)

int p36_inkling2_stage_run(p36_engine *e, p36_session **sessions, uint32_t n_rows,
                           const int *tokens, uint32_t il_start, uint32_t il_end,
                           const void *in_boundary, size_t in_bytes,
                           void *out_boundary, size_t out_cap, size_t *out_bytes,
                           float *logits_out, char *err, size_t errlen) {
    return p36_inkling2_stage_run_f(e, sessions, n_rows, tokens, il_start, il_end, in_boundary, in_bytes,
                                    out_boundary, out_cap, out_bytes, logits_out, err, errlen, 0u);
}

int p36_inkling2_stage_run_f(p36_engine *e, p36_session **sessions, uint32_t n_rows,
                             const int *tokens, uint32_t il_start, uint32_t il_end,
                             const void *in_boundary, size_t in_bytes,
                             void *out_boundary, size_t out_cap, size_t *out_bytes,
                             float *logits_out, char *err, size_t errlen, uint32_t flags) {
    if (g_stage_prof_on < 0) g_stage_prof_on = getenv("P36_STAGE_PROF") ? 1 : 0;
    double pf0 = g_stage_prof_on ? p36_stage_now_ms() : 0.0, pf1 = 0.0, pf2 = 0.0, pf3 = 0.0;
    int ret = 0;
    float *cur_h = NULL, *blocks_h = NULL;
    bool nx_set = false;
    bool fwd_started = false;
    if (err && errlen) err[0] = '\0';
    if (!e || e->variant != P36_VARIANT_INKLING2_LOOP || !sessions || !tokens ||
        n_rows == 0 || n_rows > P36_INK_BATCH_MAX || n_rows > P36_RPC_MAX_ROWS)
        P36_INK_STAGE_FAIL(-EINVAL, "stage_run: bad engine, sessions or n_rows=%u", n_rows);
    const p36_inkling2_hparams *hp = (const p36_inkling2_hparams *)e->ink_hparams;
    const p36_inkling2_weights *w = (const p36_inkling2_weights *)e->ink_weights;
    if (!hp || !w || hp->n_vocab_unpadded != (uint32_t)P36_N_VOCAB)
        P36_INK_STAGE_FAIL(-EINVAL, "stage_run: engine has no Inkling weights or an unexpected vocab");
    const bool no_head = (flags & P36_STAGE_NO_HEAD) != 0u, head_only = (flags & P36_STAGE_HEAD_ONLY) != 0u;
    const bool top2_mode = (flags & P36_STAGE_TOP2) != 0u;
    if ((flags & ~(P36_STAGE_NO_HEAD | P36_STAGE_HEAD_ONLY | P36_STAGE_TOP2)) != 0u || (no_head && head_only) ||
        (no_head && il_end != hp->n_logical_layer) ||
        (head_only && (il_start != hp->n_logical_layer || il_end != hp->n_logical_layer)) ||
        (!head_only && il_start >= il_end) || il_end > hp->n_logical_layer ||
        !p36_inkling2_cut_legal(hp, il_start) || !p36_inkling2_cut_legal(hp, il_end))
        P36_INK_STAGE_FAIL(-EINVAL, "stage_run: layers [%u,%u) flags %u are not a legal stage (a cut inside the loop core or out of range)",
                           il_start, il_end, flags);
    const bool first = il_start == 0;
    const bool last = head_only || (il_end == hp->n_logical_layer && !no_head);
    if (top2_mode && !last)
        P36_INK_STAGE_FAIL(-EINVAL, "stage_run: P36_STAGE_TOP2 needs the last or the head-only stage");
    if (!first && (!in_boundary || in_bytes == 0))
        P36_INK_STAGE_FAIL(-EINVAL, "stage_run: il_start=%u needs an input boundary", il_start);
    if (!last && (!out_boundary || !out_bytes))
        P36_INK_STAGE_FAIL(-EINVAL, "stage_run: il_end=%u needs an output boundary buffer", il_end);
    if (last && !logits_out)
        P36_INK_STAGE_FAIL(-EINVAL, "stage_run: the last stage needs a logits buffer");
    const uint32_t D = hp->n_embd;

    p36_ink_row row[P36_INK_BATCH_MAX];
    for (uint32_t r = 0; r < n_rows; r++) {
        p36_session *s = sessions[r];
        p36_vulkan_runtime *rt = s ? (p36_vulkan_runtime *)s->runtime : NULL;
        p36_inkling2_runtime *ink = rt ? (p36_inkling2_runtime *)rt->ink : NULL;
        if (!s || s->engine != e || !ink || !s->checkpoint_valid)
            P36_INK_STAGE_FAIL(-EINVAL, "stage_run: session %u is not a valid Inkling session", r);
        for (uint32_t j = 0; j < r; j++)
            if (sessions[j] == s) P36_INK_STAGE_FAIL(-EINVAL, "stage_run: session repeated at rows %u and %u", j, r);
        if (tokens[r] < 0 || tokens[r] >= (int)P36_N_VOCAB)
            P36_INK_STAGE_FAIL(-EINVAL, "stage_run: row %u has an invalid token", r);
        const uint32_t pos = (uint32_t)s->checkpoint.len;
        if (!head_only && pos >= (uint32_t)s->ctx_size)
            P36_INK_STAGE_FAIL(-ENOSPC, "stage_run: row %u reached its context limit", r);
        if (!head_only && pos + 1u > ink->full_kv_cap &&
            !p36_inkling2_vulkan_runtime_reserve_kv(rt, pos + 1u, ink->full_kv_limit, pos))
            P36_INK_STAGE_FAIL(-ENOMEM, "stage_run: row %u failed to grow the KV cache to %u", r, pos + 1u);
        if (ink->prefill.cap != 0) {   /* same as the decode paths: drop the lazy prefill slab */
            p36_gpu_synchronize();
            p36_inkling2_scratch_free(&ink->prefill);
            p36_gpu_trim_scratch();
        }
        s->spec_tail_valid = false;
        s->mtp_draft_valid = false;
        s->logits_stale = false;
        row[r].ink = ink;
        row[r].pos0 = pos;
        row[r].n_tok = 1u;
        row[r].ghost_of = -1;
    }

    p36_inkling2_scratch *sc;
    p36_gpu_tensor *stage = NULL, *glogits;
    p36_gpu_tensor *(*rv)[P36_INK_BATCH_MAX] = NULL;
    p36_vulkan_runtime *rt0 = (p36_vulkan_runtime *)sessions[0]->runtime;
    if (n_rows == 1u) {
        sc = &row[0].ink->decode;
        glogits = rt0->logits;
        if (first) { stage = rt0->embed_stage[rt0->embed_flip & 1u]; rt0->embed_flip ^= 1u; }
    } else {
        p36_ink_batch_state *b = p36_inkling2_batch_get(e, hp);
        if (!b) P36_INK_STAGE_FAIL(-ENOMEM, "stage_run: batch scratch allocation failed");
        sc = &b->sc;
        glogits = b->logits;
        rv = b->rv;
        if (first) { stage = b->stage[b->stage_flip & 1u]; b->stage_flip ^= 1u; }
        p36_gpu_set_q8_nx_rows(getenv("P36_INK_Q8_NX") ? getenv("P36_INK_Q8_NX")[0] != '0' : true);
        nx_set = true;
    }
    const uint32_t gpu_stride = sc->cap * D;     /* floats between blocks in sc->blocks_normed */
    const uint32_t host_stride = n_rows * D;     /* compact host staging */
    p36_gpu_tensor *io = p36_ink_stage_io_get((uint64_t)(1u + P36_RPC_MAX_BLOCKS) * P36_INK_BATCH_MAX * D * sizeof(float));
    cur_h = (float *)malloc((size_t)n_rows * D * sizeof(float));
    blocks_h = (float *)malloc((size_t)P36_RPC_MAX_BLOCKS * host_stride * sizeof(float));
    if (!cur_h || !blocks_h) P36_INK_STAGE_FAIL(-ENOMEM, "stage_run: host staging allocation failed");

    p36_ink_fwd f = {
        .m = &e->model, .hp = hp, .w = w, .sc = sc,
        .row = row, .n_row = n_rows, .n_tok = n_rows, .rv = rv,
    };
    f.skip_head = no_head;

    if (g_stage_prof_on) pf1 = p36_stage_now_ms();
    if (!first) {
        p36_rpc_boundary_hdr hdr;
        p36_rpc_row_desc rd[P36_RPC_MAX_ROWS];
        if (p36_rpc_boundary_unpack_cap(in_boundary, in_bytes, &hdr, rd, P36_RPC_MAX_ROWS, cur_h, (size_t)n_rows * D,
                                        blocks_h, (size_t)P36_RPC_MAX_BLOCKS * host_stride, host_stride, D) != 0)
            P36_INK_STAGE_FAIL(-EBADMSG, "stage_run: input boundary does not parse or does not fit this stage's buffers");
        if ((hdr.flags & P36_RPC_F_PREFILL) || hdr.dtype != P36_RPC_DTYPE_FP32)
            P36_INK_STAGE_FAIL(-EBADMSG, "stage_run: input boundary must be an FP32 decode message");
        {
            uint32_t eb = 0, ep = 0;
            if (!p36_inkling2_expected_blocks(hp, il_start, &eb, &ep) || hdr.n_blocks != eb || hdr.prelude_n_blocks != ep)
                P36_INK_STAGE_FAIL(-EBADMSG, "stage_run: boundary carries %u blocks (%u prelude), layer %u needs %u (%u)",
                                   hdr.n_blocks, hdr.prelude_n_blocks, il_start, eb, ep);
        }
        if (hdr.n_rows != n_rows || hdr.il != il_start)
            P36_INK_STAGE_FAIL(-EBADMSG, "stage_run: input boundary is for %u rows at layer %u, stage needs %u rows at layer %u",
                               hdr.n_rows, hdr.il, n_rows, il_start);
        for (uint32_t r = 0; r < n_rows && !head_only; r++)   /* the head does not use positions */
            if (rd[r].pos != row[r].pos0)
                P36_INK_STAGE_FAIL(-EBADMSG, "stage_run: row %u boundary position %u != session position %u",
                                   r, rd[r].pos, row[r].pos0);
        /* sc->cur and sc->blocks_normed are device-local: go through the host-visible io tensor. */
        const uint64_t vec_bytes = (uint64_t)n_rows * D * sizeof(float);
        if (!io || !p36_gpu_tensor_write(io, 0, cur_h, vec_bytes) ||
            !p36_gpu_tensor_copy(sc->cur, 0, io, 0, vec_bytes))
            P36_INK_STAGE_FAIL(-EIO, "stage_run: restoring cur failed");
        for (uint32_t b = 0; b < hdr.n_blocks; b++)
            if (!p36_gpu_tensor_write(io, (uint64_t)(1u + b) * vec_bytes, blocks_h + (size_t)b * host_stride, vec_bytes) ||
                !p36_gpu_tensor_copy(sc->blocks_normed, (uint64_t)b * gpu_stride * sizeof(float),
                                     io, (uint64_t)(1u + b) * vec_bytes, vec_bytes))
                P36_INK_STAGE_FAIL(-EIO, "stage_run: restoring block %u failed", b);
        f.n_blocks = hdr.n_blocks;
        f.prelude_n_blocks = hdr.prelude_n_blocks;
        f.bank_n = 0;
    }

    if (!last) {   /* refuse BEFORE the forward if the outgoing boundary cannot fit the caller's buffer */
        uint32_t eb = 0, ep = 0;
        if (!p36_inkling2_expected_blocks(hp, il_end, &eb, &ep))
            P36_INK_STAGE_FAIL(-EINVAL, "stage_run: no block count is defined for layer %u", il_end);
        const size_t need = p36_rpc_boundary_bytes(n_rows, eb, D, P36_RPC_DTYPE_FP32);
        if (out_cap < need)
            P36_INK_STAGE_FAIL(-ENOSPC, "stage_run: outgoing boundary needs %zu bytes, buffer is %zu", need, out_cap);
    }
    if (g_stage_prof_on) pf2 = p36_stage_now_ms();
    fwd_started = true;
    if (!p36_inkling2_stage_rows(&f, il_start, il_end, tokens, NULL, stage, last ? glogits : NULL, true))
        P36_INK_STAGE_FAIL(-EIO, "stage_run: forward failed for layers [%u,%u)", il_start, il_end);
    if (g_stage_prof_on) pf3 = p36_stage_now_ms();

    if (!last) {
        p36_rpc_boundary_hdr hdr;
        p36_rpc_row_desc rd[P36_RPC_MAX_ROWS];
        memset(&hdr, 0, sizeof(hdr));
        hdr.il = (uint16_t)il_end;
        hdr.pass = -1;
        hdr.n_rows = (uint8_t)n_rows;
        hdr.n_tok = (uint16_t)n_rows;     /* decode message: n_tok == n_rows */
        hdr.n_blocks = (uint8_t)f.n_blocks;
        hdr.prelude_n_blocks = (uint8_t)f.prelude_n_blocks;
        hdr.dtype = P36_RPC_DTYPE_FP32;
        for (uint32_t r = 0; r < n_rows; r++) { rd[r].slot_id = r; rd[r].pos = row[r].pos0; }
        const uint64_t vec_bytes = (uint64_t)n_rows * D * sizeof(float);
        if (!io || !p36_gpu_tensor_copy(io, 0, sc->cur, 0, vec_bytes))
            P36_INK_STAGE_FAIL(-EIO, "stage_run: copying cur out failed");
        for (uint32_t b = 0; b < f.n_blocks; b++)
            if (!p36_gpu_tensor_copy(io, (uint64_t)(1u + b) * vec_bytes, sc->blocks_normed,
                                     (uint64_t)b * gpu_stride * sizeof(float), vec_bytes))
                P36_INK_STAGE_FAIL(-EIO, "stage_run: copying block %u out failed", b);
        /* the read waits for the queued copies */
        if (!p36_gpu_tensor_read(io, 0, cur_h, vec_bytes))
            P36_INK_STAGE_FAIL(-EIO, "stage_run: reading cur failed");
        for (uint32_t b = 0; b < f.n_blocks; b++)
            if (!p36_gpu_tensor_read(io, (uint64_t)(1u + b) * vec_bytes, blocks_h + (size_t)b * host_stride, vec_bytes))
                P36_INK_STAGE_FAIL(-EIO, "stage_run: reading block %u failed", b);
        if (p36_rpc_boundary_pack(out_boundary, out_cap, out_bytes, &hdr, rd, cur_h, blocks_h, host_stride, D) != 0)
            P36_INK_STAGE_FAIL(-ENOSPC, "stage_run: output boundary does not fit (cap %zu)", out_cap);
    } else if (top2_mode) {
        static p36_gpu_tensor *t2[P36_INK_BATCH_MAX];   /* 2 int32 per row, process wide like the io tensor */
        for (uint32_t r = 0; r < n_rows; r++) {
            if (!t2[r]) t2[r] = p36_gpu_tensor_alloc(2u * sizeof(int32_t));
            p36_gpu_tensor *view = t2[r] ? p36_gpu_tensor_view(glogits, (uint64_t)r * hp->n_vocab_padded * sizeof(float),
                                                               (uint64_t)hp->n_vocab_unpadded * sizeof(float)) : NULL;
            const int ok = view && p36_gpu_top2_tensor(t2[r], view, hp->n_vocab_unpadded);
            p36_gpu_tensor_free(view);
            if (!ok) P36_INK_STAGE_FAIL(-EIO, "stage_run: GPU top2 of row %u failed", r);
        }
        for (uint32_t r = 0; r < n_rows; r++)
            if (!p36_gpu_tensor_read(t2[r], 0, (int32_t *)logits_out + 2u * r, 2u * sizeof(int32_t)))
                P36_INK_STAGE_FAIL(-EIO, "stage_run: reading top2 of row %u failed", r);
    } else {
        for (uint32_t r = 0; r < n_rows; r++) {
            p36_session *s = sessions[r];
            const uint64_t off = (n_rows == 1u) ? 0u : (uint64_t)r * hp->n_vocab_padded * sizeof(float);
            if (!p36_gpu_tensor_read(glogits, off, s->logits, (uint64_t)hp->n_vocab_unpadded * sizeof(float)))
                P36_INK_STAGE_FAIL(-EIO, "stage_run: reading logits of row %u failed", r);
            memcpy(logits_out + (size_t)r * hp->n_vocab_unpadded, s->logits,
                   (size_t)hp->n_vocab_unpadded * sizeof(float));
        }
    }

    if (g_stage_prof_on) {
        const double pf4 = p36_stage_now_ms();
        g_stage_prof_sum[0] += pf1 - pf0; g_stage_prof_sum[1] += pf2 - pf1; g_stage_prof_sum[2] += pf3 - pf2; g_stage_prof_sum[3] += pf4 - pf3;
        if (++g_stage_prof_n == 64) {
            fprintf(stderr, "stage_run prof il %u-%u flags %u rows %u, mean of 64 calls: setup %.3f restore %.3f forward %.3f output %.3f ms\n",
                    il_start, il_end, flags, n_rows, g_stage_prof_sum[0] / 64.0, g_stage_prof_sum[1] / 64.0,
                    g_stage_prof_sum[2] / 64.0, g_stage_prof_sum[3] / 64.0);
            g_stage_prof_n = 0; g_stage_prof_sum[0] = g_stage_prof_sum[1] = g_stage_prof_sum[2] = g_stage_prof_sum[3] = 0.0;
        }
    }
    for (uint32_t r = 0; r < n_rows; r++) {     /* every stage advances its own sessions */
        p36_session *s = sessions[r];
        if (!head_only) p36_tokens_push(&s->checkpoint, tokens[r]);   /* the head stage must not advance the session */
        s->checkpoint_valid = true;
        s->gpu_top2_valid = false;
        s->logits_host_valid = last && !top2_mode;
    }
done:
    /* A failure after the forward started has already shifted this stage's conv histories and written KV: the
     * session must not be used again until it is re-synced (the production decode path does the same). */
    if (ret != 0 && fwd_started)
        for (uint32_t r = 0; r < n_rows; r++) sessions[r]->checkpoint_valid = false;
    if (nx_set) p36_gpu_set_q8_nx_rows(false);
    free(cur_h);
    free(blocks_h);
    return ret;
}
/* One prefill chunk of ONE session through layers [il_start, il_end): tokens[0..n_tok) at positions
 * checkpoint.len and up.  Same cut rules and boundary as p36_inkling2_stage_run, with the
 * boundary flagged P36_RPC_F_PREFILL and carrying n_tok rows per vector.  The session is advanced
 * by n_tok tokens on success.  On the last stage logits_out may be NULL (no LM head for a chunk
 * that is not the end of the prompt) or hold n_vocab floats for the chunk's last token. */
int p36_inkling2_stage_prefill(p36_engine *e, p36_session *s, const int *tokens, uint32_t n_tok,
                               uint32_t il_start, uint32_t il_end,
                               const void *in_boundary, size_t in_bytes,
                               void *out_boundary, size_t out_cap, size_t *out_bytes,
                               float *logits_out, char *err, size_t errlen) {
    return p36_inkling2_stage_prefill_f(e, s, tokens, n_tok, il_start, il_end, in_boundary, in_bytes,
                                        out_boundary, out_cap, out_bytes, logits_out, err, errlen, 0u);
}

int p36_inkling2_stage_prefill_f(p36_engine *e, p36_session *s, const int *tokens, uint32_t n_tok,
                                 uint32_t il_start, uint32_t il_end,
                                 const void *in_boundary, size_t in_bytes,
                                 void *out_boundary, size_t out_cap, size_t *out_bytes,
                                 float *logits_out, char *err, size_t errlen, uint32_t flags) {
    int ret = 0;
    bool fwd_started = false;
    float *cur_h = NULL, *blocks_h = NULL;
    if (err && errlen) err[0] = '\0';
    p36_vulkan_runtime *rt = s ? (p36_vulkan_runtime *)s->runtime : NULL;
    p36_inkling2_runtime *ink = rt ? (p36_inkling2_runtime *)rt->ink : NULL;
    const p36_inkling2_hparams *hp = e ? (const p36_inkling2_hparams *)e->ink_hparams : NULL;
    const p36_inkling2_weights *w = e ? (const p36_inkling2_weights *)e->ink_weights : NULL;
    if (!e || e->variant != P36_VARIANT_INKLING2_LOOP || !s || s->engine != e || !ink || !hp || !w ||
        !tokens || n_tok == 0 || n_tok > ink->prefill_cap || n_tok > P36_RPC_MAX_TOK ||
        hp->n_vocab_unpadded != (uint32_t)P36_N_VOCAB || (!s->checkpoint_valid && s->checkpoint.len != 0))
        P36_INK_STAGE_FAIL(-EINVAL, "stage_prefill: bad engine, session or n_tok=%u", n_tok);
    const bool no_head = (flags & P36_STAGE_NO_HEAD) != 0u, head_only = (flags & P36_STAGE_HEAD_ONLY) != 0u;
    if ((flags & ~(P36_STAGE_NO_HEAD | P36_STAGE_HEAD_ONLY)) != 0u || (no_head && head_only) ||
        (no_head && il_end != hp->n_logical_layer) ||
        (head_only && (il_start != hp->n_logical_layer || il_end != hp->n_logical_layer)) ||
        (!head_only && il_start >= il_end) || il_end > hp->n_logical_layer ||
        !p36_inkling2_cut_legal(hp, il_start) || !p36_inkling2_cut_legal(hp, il_end))
        P36_INK_STAGE_FAIL(-EINVAL, "stage_prefill: layers [%u,%u) flags %u are not a legal stage", il_start, il_end, flags);
    const bool first = il_start == 0;
    const bool last = head_only || (il_end == hp->n_logical_layer && !no_head);
    if (!first && (!in_boundary || in_bytes == 0))
        P36_INK_STAGE_FAIL(-EINVAL, "stage_prefill: il_start=%u needs an input boundary", il_start);
    if (!last && (!out_boundary || !out_bytes))
        P36_INK_STAGE_FAIL(-EINVAL, "stage_prefill: il_end=%u needs an output boundary buffer", il_end);
    const uint32_t D = hp->n_embd;
    const uint32_t pos0 = (uint32_t)s->checkpoint.len;
    if (!head_only && pos0 + n_tok > (uint32_t)s->ctx_size)
        P36_INK_STAGE_FAIL(-ENOSPC, "stage_prefill: chunk of %u tokens at %u exceeds the context", n_tok, pos0);
    for (uint32_t t = 0; t < n_tok; t++)
        if (tokens[t] < 0 || tokens[t] >= (int)P36_N_VOCAB)
            P36_INK_STAGE_FAIL(-EINVAL, "stage_prefill: token %u is invalid", t);
    if (!head_only && pos0 + n_tok > ink->full_kv_cap &&
        !p36_inkling2_vulkan_runtime_reserve_kv(rt, pos0 + n_tok, ink->full_kv_limit, pos0))
        P36_INK_STAGE_FAIL(-ENOMEM, "stage_prefill: failed to grow the KV cache to %u", pos0 + n_tok);
    s->spec_tail_valid = false;
    s->mtp_draft_valid = false;
    s->logits_stale = false;

    p36_inkling2_scratch *sc;
    p36_gpu_tensor *stage;
    if (n_tok == 1u) {
        if (ink->prefill.cap != 0) { p36_gpu_synchronize(); p36_inkling2_scratch_free(&ink->prefill); p36_gpu_trim_scratch(); }
        sc = &ink->decode;
        stage = rt->embed_stage[rt->embed_flip & 1u];
        if (first) rt->embed_flip ^= 1u;
    } else {
        uint32_t want_cap = 64u;
        while (want_cap < n_tok && want_cap < ink->prefill_cap) want_cap <<= 1u;
        if (want_cap > ink->prefill_cap) want_cap = ink->prefill_cap;
        if (ink->prefill.cap < want_cap) {
            if (ink->prefill.cap != 0) { p36_gpu_synchronize(); p36_inkling2_scratch_free(&ink->prefill); p36_gpu_trim_scratch(); }
            if (!p36_inkling2_scratch_init(&ink->prefill, want_cap, true))
                P36_INK_STAGE_FAIL(-ENOMEM, "stage_prefill: prefill scratch allocation failed (cap=%u)", want_cap);
        }
        sc = &ink->prefill;
        stage = sc->embed_stage;
    }
    const uint32_t gpu_stride = sc->cap * D;
    const uint32_t host_stride = n_tok * D;
    const uint64_t vec_bytes = (uint64_t)n_tok * D * sizeof(float);
    p36_gpu_tensor *io = p36_ink_stage_io_get((uint64_t)(1u + P36_RPC_MAX_BLOCKS) * vec_bytes);
    cur_h = (float *)malloc((size_t)vec_bytes);
    blocks_h = (float *)malloc((size_t)P36_RPC_MAX_BLOCKS * vec_bytes);
    if (!io || !cur_h || !blocks_h) P36_INK_STAGE_FAIL(-ENOMEM, "stage_prefill: staging allocation failed");

    const p36_ink_row row = { ink, pos0, n_tok, -1 };
    p36_ink_fwd f = {
        .m = &e->model, .hp = hp, .w = w, .sc = sc,
        .row = &row, .n_row = 1u, .n_tok = n_tok, .rv = NULL,
    };
    f.skip_head = no_head;

    if (!first) {
        p36_rpc_boundary_hdr hdr;
        p36_rpc_row_desc rd[P36_RPC_MAX_ROWS];
        if (p36_rpc_boundary_unpack_cap(in_boundary, in_bytes, &hdr, rd, 1u, cur_h, (size_t)vec_bytes / sizeof(float),
                                        blocks_h, (size_t)P36_RPC_MAX_BLOCKS * host_stride, host_stride, D) != 0)
            P36_INK_STAGE_FAIL(-EBADMSG, "stage_prefill: input boundary does not parse or does not fit this stage's buffers");
        if (hdr.dtype != P36_RPC_DTYPE_FP32)
            P36_INK_STAGE_FAIL(-EBADMSG, "stage_prefill: input boundary must be FP32");
        {
            uint32_t eb = 0, ep = 0;
            if (!p36_inkling2_expected_blocks(hp, il_start, &eb, &ep) || hdr.n_blocks != eb || hdr.prelude_n_blocks != ep)
                P36_INK_STAGE_FAIL(-EBADMSG, "stage_prefill: boundary carries %u blocks (%u prelude), layer %u needs %u (%u)",
                                   hdr.n_blocks, hdr.prelude_n_blocks, il_start, eb, ep);
        }
        if (!(hdr.flags & P36_RPC_F_PREFILL) || hdr.n_rows != 1u || hdr.n_tok != n_tok || hdr.il != il_start)
            P36_INK_STAGE_FAIL(-EBADMSG, "stage_prefill: input boundary is not a %u-token prefill message for layer %u",
                               n_tok, il_start);
        if (!head_only && rd[0].pos != pos0)   /* the head does not use positions */
            P36_INK_STAGE_FAIL(-EBADMSG, "stage_prefill: boundary position %u != session position %u", rd[0].pos, pos0);
        if (!p36_gpu_tensor_write(io, 0, cur_h, vec_bytes) || !p36_gpu_tensor_copy(sc->cur, 0, io, 0, vec_bytes))
            P36_INK_STAGE_FAIL(-EIO, "stage_prefill: restoring cur failed");
        for (uint32_t b = 0; b < hdr.n_blocks; b++)
            if (!p36_gpu_tensor_write(io, (uint64_t)(1u + b) * vec_bytes, blocks_h + (size_t)b * host_stride, vec_bytes) ||
                !p36_gpu_tensor_copy(sc->blocks_normed, (uint64_t)b * gpu_stride * sizeof(float),
                                     io, (uint64_t)(1u + b) * vec_bytes, vec_bytes))
                P36_INK_STAGE_FAIL(-EIO, "stage_prefill: restoring block %u failed", b);
        f.n_blocks = hdr.n_blocks;
        f.prelude_n_blocks = hdr.prelude_n_blocks;
        f.bank_n = 0;
    }

    if (!last) {   /* refuse BEFORE the forward if the outgoing boundary cannot fit the caller's buffer */
        uint32_t eb = 0, ep = 0;
        if (!p36_inkling2_expected_blocks(hp, il_end, &eb, &ep))
            P36_INK_STAGE_FAIL(-EINVAL, "stage_prefill: no block count is defined for layer %u", il_end);
        p36_rpc_boundary_hdr eh;
        memset(&eh, 0, sizeof(eh));
        eh.n_rows = 1u; eh.n_tok = (uint16_t)n_tok; eh.n_blocks = (uint8_t)eb; eh.dtype = P36_RPC_DTYPE_FP32; eh.flags = P36_RPC_F_PREFILL;
        const size_t need = p36_rpc_boundary_bytes_v2(&eh, D);
        if (out_cap < need)
            P36_INK_STAGE_FAIL(-ENOSPC, "stage_prefill: outgoing boundary needs %zu bytes, buffer is %zu", need, out_cap);
    }
    fwd_started = true;
    if (!p36_inkling2_stage_rows(&f, il_start, il_end, tokens, NULL, stage,
                                 (last && logits_out) ? rt->logits : NULL, false))
        P36_INK_STAGE_FAIL(-EIO, "stage_prefill: forward failed for layers [%u,%u)", il_start, il_end);

    if (!last) {
        p36_rpc_boundary_hdr hdr;
        p36_rpc_row_desc rd[1];
        memset(&hdr, 0, sizeof(hdr));
        hdr.il = (uint16_t)il_end;
        hdr.pass = -1;
        hdr.n_rows = 1u;
        hdr.n_tok = (uint16_t)n_tok;
        hdr.n_blocks = (uint8_t)f.n_blocks;
        hdr.prelude_n_blocks = (uint8_t)f.prelude_n_blocks;
        hdr.dtype = P36_RPC_DTYPE_FP32;
        hdr.flags = P36_RPC_F_PREFILL;
        rd[0].slot_id = 0; rd[0].pos = pos0;
        if (!p36_gpu_tensor_copy(io, 0, sc->cur, 0, vec_bytes))
            P36_INK_STAGE_FAIL(-EIO, "stage_prefill: copying cur out failed");
        for (uint32_t b = 0; b < f.n_blocks; b++)
            if (!p36_gpu_tensor_copy(io, (uint64_t)(1u + b) * vec_bytes, sc->blocks_normed,
                                     (uint64_t)b * gpu_stride * sizeof(float), vec_bytes))
                P36_INK_STAGE_FAIL(-EIO, "stage_prefill: copying block %u out failed", b);
        if (!p36_gpu_tensor_read(io, 0, cur_h, vec_bytes))
            P36_INK_STAGE_FAIL(-EIO, "stage_prefill: reading cur failed");
        for (uint32_t b = 0; b < f.n_blocks; b++)
            if (!p36_gpu_tensor_read(io, (uint64_t)(1u + b) * vec_bytes, blocks_h + (size_t)b * host_stride, vec_bytes))
                P36_INK_STAGE_FAIL(-EIO, "stage_prefill: reading block %u failed", b);
        if (p36_rpc_boundary_pack(out_boundary, out_cap, out_bytes, &hdr, rd, cur_h, blocks_h, host_stride, D) != 0)
            P36_INK_STAGE_FAIL(-ENOSPC, "stage_prefill: output boundary does not fit (cap %zu)", out_cap);
    } else if (logits_out) {
        if (!p36_gpu_tensor_read(rt->logits, 0, s->logits, (uint64_t)hp->n_vocab_unpadded * sizeof(float)))
            P36_INK_STAGE_FAIL(-EIO, "stage_prefill: reading logits failed");
        memcpy(logits_out, s->logits, (size_t)hp->n_vocab_unpadded * sizeof(float));
    }

    if (!head_only) for (uint32_t t = 0; t < n_tok; t++) p36_tokens_push(&s->checkpoint, tokens[t]);   /* the head stage must not advance the session */
    s->checkpoint_valid = true;
    s->gpu_top2_valid = false;
    s->logits_host_valid = last && logits_out;
done:
    if (ret != 0 && fwd_started) s->checkpoint_valid = false;   /* see stage_run: state was already advanced */
    free(cur_h);
    free(blocks_h);
    return ret;
}
/* Drop the session's prefill slab (~250 MB at chunk 512 to 1024) once its prefill is over. Unlike the server path this does
 * not look at planned_sessions: p36-stage holds up to 8 stage sessions on one engine and must free each slab as soon as the
 * row's prefill ends, or the slabs of all rows add up during a multi-row prefill. */
void p36_inkling2_stage_release_prefill(p36_session *s) {
    if (!s || !s->engine || !s->runtime || s->engine->variant != P36_VARIANT_INKLING2_LOOP) return;
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    p36_inkling2_runtime *ink = (p36_inkling2_runtime *)rt->ink;
    if (!ink || ink->prefill.cap == 0) return;
    p36_gpu_synchronize();
    p36_inkling2_scratch_free(&ink->prefill);
    p36_gpu_trim_scratch();
}
#undef P36_INK_STAGE_FAIL
#undef INK_CHK
#include "core_inkling2_pool.inc"
#else  /* P36_NO_GPU */
static bool p36_ink_pool_open(p36_engine *e, const p36_engine_options *opt) {
    (void)e; (void)opt;
    fprintf(stderr, "p36 pool: --pool-connect needs the Vulkan backend\n");
    return false;
}
static void p36_ink_pool_close(p36_engine *e) { (void)e; }
static bool p36_ink_pool_register(p36_engine *e, p36_session *s) { (void)e; (void)s; return true; }
static void p36_ink_pool_unregister(p36_engine *e, p36_session *s) { (void)e; (void)s; }
void p36_inkling2_stage_release_prefill(p36_session *s) { (void)s; }
int p36_inkling2_stage_run_f(p36_engine *e, p36_session **sessions, uint32_t n_rows,
                             const int *tokens, uint32_t il_start, uint32_t il_end,
                             const void *in_boundary, size_t in_bytes,
                             void *out_boundary, size_t out_cap, size_t *out_bytes,
                             float *logits_out, char *err, size_t errlen, uint32_t flags) {
    (void)flags;
    return p36_inkling2_stage_run(e, sessions, n_rows, tokens, il_start, il_end, in_boundary, in_bytes,
                                  out_boundary, out_cap, out_bytes, logits_out, err, errlen);
}
int p36_inkling2_stage_prefill_f(p36_engine *e, p36_session *s, const int *tokens, uint32_t n_tok,
                                 uint32_t il_start, uint32_t il_end,
                                 const void *in_boundary, size_t in_bytes,
                                 void *out_boundary, size_t out_cap, size_t *out_bytes,
                                 float *logits_out, char *err, size_t errlen, uint32_t flags) {
    (void)flags;
    return p36_inkling2_stage_prefill(e, s, tokens, n_tok, il_start, il_end, in_boundary, in_bytes,
                                      out_boundary, out_cap, out_bytes, logits_out, err, errlen);
}
int p36_inkling2_stage_run(p36_engine *e, p36_session **sessions, uint32_t n_rows,
                           const int *tokens, uint32_t il_start, uint32_t il_end,
                           const void *in_boundary, size_t in_bytes,
                           void *out_boundary, size_t out_cap, size_t *out_bytes,
                           float *logits_out, char *err, size_t errlen) {
    (void)e; (void)sessions; (void)n_rows; (void)tokens; (void)il_start; (void)il_end;
    (void)in_boundary; (void)in_bytes; (void)out_boundary; (void)out_cap; (void)out_bytes;
    (void)logits_out;
    if (err && errlen) snprintf(err, errlen, "stage_run needs the Vulkan backend");
    return -ENOSYS;
}

int p36_inkling2_stage_prefill(p36_engine *e, p36_session *s, const int *tokens, uint32_t n_tok,
                               uint32_t il_start, uint32_t il_end,
                               const void *in_boundary, size_t in_bytes,
                               void *out_boundary, size_t out_cap, size_t *out_bytes,
                               float *logits_out, char *err, size_t errlen) {
    (void)e; (void)s; (void)tokens; (void)n_tok; (void)il_start; (void)il_end;
    (void)in_boundary; (void)in_bytes; (void)out_boundary; (void)out_cap; (void)out_bytes;
    (void)logits_out;
    if (err && errlen) snprintf(err, errlen, "stage_prefill needs the Vulkan backend");
    return -ENOSYS;
}
#endif
