/* Part of src/p36.c, only with make P36_EXPERIMENTAL_POOL=1: the engine calls of src/exp/p36x.h, for a QFN model (src/exp/qfn). */

#include "exp/p36x.h"
#include "exp/qfn/qfn_model.inc"
#include "exp/qfn/qfn_runtime.inc"

static bool p36x_is_pool_model(const p36_engine *e) { return e && qfn.on && e->variant == P36_VARIANT_QWEN4EXP; }

static bool p36x_chain_options_refused(const p36_engine_options *o, bool pool_model);

/* Called when the header is checked and nothing is uploaded yet. An end behind the last layer means the last layer. */
static bool p36x_stage_refused(p36_engine *e, const p36_engine_options *opt) {
    const bool ours = p36x_is_pool_model(e);
    bool no = opt->pool_connect && p36x_chain_options_refused(opt, ours);
    if (!no && ours) {
        no = qfn_options_refused(e, opt);
        if (e->stage_il_end > P36_N_LAYER) e->stage_il_end = P36_N_LAYER;
        if (!no && e->stage_il_start >= e->stage_il_end) {
            fprintf(stderr, "p36: layers [%u,%u): the model has %u layers\n", e->stage_il_start, e->stage_il_end, P36_N_LAYER);
            no = true;
        }
    }
    if (no) p36_engine_close(e);
    return no;
}

int p36_engine_stage_width(p36_engine *e) { return p36x_is_pool_model(e) ? (int)P36X_RES : 0; }
int p36_engine_n_layer(p36_engine *e) { return e ? (int)P36_N_LAYER : 0; }
/* Not p36_engine_prefill_chunk: main cuts that to 256 on this GPU, for attention kernels that QFN does not use. */
uint32_t p36_engine_stage_rows(p36_engine *e) {
    return e && e->prefill_cap_override && e->prefill_cap_override < P36X_MAX_STEP ? e->prefill_cap_override : P36X_MAX_STEP;
}

static int p36x_failed(const char *what, const char *err) {
    fprintf(stderr, "p36: pool stage: %s: %s\n", what, err);
    return -1;
}

/* The state of this board in a session of this model, or NULL. */
static qfn_chat *p36x_chat(const p36_session *s) { return s && s->runtime && p36x_is_pool_model(s->engine) ? ((p36_vulkan_runtime *)s->runtime)->x : NULL; }
static bool p36x_range_ok(const p36_session *s, uint32_t lo, uint32_t hi) {
    const p36_vulkan_runtime *rt = s->runtime;
    return lo < hi && lo >= rt->layer_lo && hi <= rt->layer_hi;
}

int p36_qwen_stage_forward(p36_session *s, const int *tokens, uint32_t n_tok, uint32_t pos0, uint32_t il0, uint32_t il1,
                           const float *in_hidden, float *out_hidden, bool want_logits) {
    qfn_chat *c = p36x_chat(s);
    if (!c || !p36x_range_ok(s, il0, il1) || want_logits || !tokens || !out_hidden || (il0 > 0u) != (in_hidden != NULL) || n_tok == 0u) return p36x_failed("forward", "bad call");
    if ((!s->checkpoint_valid && s->checkpoint.len != 0) || pos0 != (uint32_t)s->checkpoint.len || n_tok > (uint32_t)s->ctx_size - pos0)
        return p36x_failed("forward", "the rows do not follow the session, or do not fit in it");
    for (uint32_t i = 0; i < n_tok; i++) if (tokens[i] < 0 || tokens[i] >= (int)P36_N_VOCAB) return p36x_failed("forward", "bad token");
    if (!p36_session_reserve_kv(s, pos0 + n_tok, pos0)) return p36x_failed("forward", "no memory for the KV cache");
    if (c->draft_n != n_tok) c->draft_n = 0u;
    else if (!qfn_draft_keep(c, tokens, in_hidden)) return p36x_failed("forward", "out of memory");
    s->logits_stale = true;                 /* no logits on a stage */
    s->logits_host_valid = s->gpu_top2_valid = false;
    for (uint32_t at = 0, n; at < n_tok; at += n) {
        n = n_tok - at < P36X_MAX_STEP ? n_tok - at : P36X_MAX_STEP;
        const size_t off = (size_t)at * P36X_RES;
        s->checkpoint_valid = qfn_forward(s, tokens + at, n, pos0 + at, il0, il1, in_hidden ? in_hidden + off : NULL, out_hidden + off);
        if (!s->checkpoint_valid) return p36x_failed("forward", "the layers failed");
        for (uint32_t i = 0; i < n; i++) p36_tokens_push(&s->checkpoint, tokens[at + i]);
    }
    return 0;
}

int p36_qwen_head_forward(p36_session *s, const float *hidden, uint32_t n_rows, float *logits) {
    p36_engine *e = s ? s->engine : NULL;
    if (!p36x_chat(s) || !qfn_in_stage(e, e->weights.output) || !hidden || n_rows != 1u) return p36x_failed("head", "bad call");
    p36_vulkan_runtime *rt = s->runtime;
    bool ok = qfn_head(rt, hidden);
    if (ok && logits) ok = p36_gpu_tensor_read(rt->logits, 0, logits, (uint64_t)P36_N_VOCAB * sizeof(float));
    if (ok && !logits) {                    /* as p36_forward_tokens_vulkan does it: the two best now, the rest when somebody asks */
        int32_t top[2];
        ok = q4s_read_logits(s, rt, (float *)(void *)top, P36_STAGE_TOP2);
        s->logits_stale = false;
    }
    return ok ? 0 : p36x_failed("head", "the kernels failed");
}

int p36_session_snapshot_stage(p36_session *s, uint32_t il_lo, uint32_t il_hi, uint32_t snap_id, int pos) {
    if (!p36x_chat(s) || !p36x_range_ok(s, il_lo, il_hi) || snap_id >= QFN_DRAFT_MARK || !s->checkpoint_valid || pos != s->checkpoint.len) return p36x_failed("snapshot", "bad call");
    return qfn_mark_set(s, snap_id) ? 0 : p36x_failed("snapshot", "no memory");
}
int p36_session_rollback_stage(p36_session *s, uint32_t il_lo, uint32_t il_hi, uint32_t snap_id, int expected_pos) {
    if (!p36x_chat(s) || !p36x_range_ok(s, il_lo, il_hi) || snap_id >= QFN_DRAFT_MARK) return p36x_failed("rollback", "bad call");
    return qfn_mark_back(s, snap_id, (uint32_t)expected_pos) ? 0 : p36x_failed("rollback", "there is no such mark");
}

/* Draft rows, the plain way: back to the state in front of the step, and the rows that stay once more. */
int p36_session_spec_snapshot(p36_session *s, uint32_t n_tok) {
    qfn_chat *c = p36x_chat(s);
    if (!c || n_tok == 0u || n_tok > QFN_DRAFT_ROWS || !qfn_mark_set(s, QFN_DRAFT_MARK)) return p36x_failed("draft rows", "not possible");
    c->draft_n = n_tok;
    return 0;
}
void p36_session_spec_capture_end(p36_session *s) { (void)s; }   /* the forward has kept the rows */
int p36_session_spec_rollback(p36_session *s, uint32_t keep_n) {
    qfn_chat *c = p36x_chat(s);
    const uint32_t n = c ? c->draft_n : 0u, pos = c ? c->mark[QFN_DRAFT_MARK].pos : 0u;
    if (n == 0u || keep_n > n || (uint32_t)s->checkpoint.len != pos + n) return p36x_failed("draft rollback", "no draft rows");
    if (keep_n == n) return 0;
    const p36_vulkan_runtime *rt = s->runtime;
    if (!qfn_mark_back(s, QFN_DRAFT_MARK, pos)) return p36x_failed("draft rollback", "the state is gone");
    if (keep_n == 0u) return 0;
    return p36_qwen_stage_forward(s, c->draft_tokens, keep_n, pos, rt->layer_lo, rt->layer_hi, rt->layer_lo ? c->draft_rows : NULL, c->draft_rows + (size_t)QFN_DRAFT_ROWS * P36X_RES, false);
}
