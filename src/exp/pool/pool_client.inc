/* Part of src/p36.c, only with make P36_EXPERIMENTAL_POOL=1: the sessions of the engine on the coordinator of pool_chain.inc.
 *
 * With --pool-connect and a QFN model every forward of a session goes through p36x_chain_forward. The head runs here, so the logits
 * are where the session expects them, and sampling, JSON mode and the rest of the server work as on one board. The server drives the
 * pool with the p36_pool_* calls of src/p36.h, as it does for --qpool. */

#include "exp/pool/pool_chain.inc"

static chain *g_chain;                      /* one model per process, as g_p36_qwen4 */
static const char *g_chain_cuts;            /* --pool-cut with more than one number */

void p36_pool_cuts(const char *list) { g_chain_cuts = list; }

static bool p36x_chain_on(const p36_engine *e) { return g_chain && e && g_chain->e == e; }
static bool p36x_session_on(const p36_session *s) { return s && p36x_chain_on(s->engine); }
static chain_slot *p36x_chain_slot(const p36_session *s) {
    if (!s || !p36x_chain_on(s->engine)) return NULL;
    for (uint32_t i = 0; i < QS3_MAX_SLOTS; i++) if (g_chain->slot[i].owner == s) return &g_chain->slot[i];
    return NULL;
}

/* ---- open and close ---- */

/* The model is known, nothing is uploaded yet. True = the options do not fit, the reason is printed. */
static bool p36x_chain_options_refused(const p36_engine_options *o, bool pool_model) {
    if (!pool_model) {
        const bool more = g_chain_cuts || (o->pool_connect && strchr(o->pool_connect, ','));
        if (more) fprintf(stderr, "p36 pool: more than one worker needs a Qwen3.8-Flash-Next model\n");
        return more;
    }
    const char *no = o->mtp_path || o->mtp_draft_tokens > 1 ? "--mtp" : o->lookup_k > 1 ? "--lookup-k" : o->vision_path ? "images" :
                     o->pool_spare ? "--pool-spare" : o->pool_secret_file ? "--pool-auth-secret-file" : o->pool_ckpt_dir ? "--pool-ckpt-dir" :
                     o->pool_cut_end ? "--pool-cut-end" : NULL;
    if (no) fprintf(stderr, "p36 pool: %s does not work with Qwen3.8-Flash-Next over the pool\n", no);
    else if (o->pool_cut == 0u) fprintf(stderr, "p36 pool: --pool-cut is needed: the first layer of each worker\n");
    else return false;
    return true;
}

/* The engine is open but for the experts, which are loaded here. True = no experts or no pool, the engine is closed. */
static bool p36x_chain_refused(p36_engine *e, const p36_engine_options *opt) {
    if (!p36x_is_pool_model(e)) return false;
    if (!qfn_load_experts(e)) { p36_engine_close(e); return true; }
    if (!opt->pool_connect) return false;
    const uint32_t cap = p36_engine_stage_rows(e);
    char one[16];
    snprintf(one, sizeof(one), "%u", opt->pool_cut);
    const chain_opts o = { opt->pool_connect, g_chain_cuts ? g_chain_cuts : one, opt->model_path,
                           cap < QS3_MAX_CHUNK ? cap : QS3_MAX_CHUNK, opt->pool_budget_s > 0 ? opt->pool_budget_s : 120 };
    g_chain = chain_open(e, &o);
    if (g_chain) return false;
    p36_engine_close(e);
    return true;
}
static void p36x_chain_close(p36_engine *e) {
    if (p36x_chain_on(e)) {
        chain_close(g_chain);
        g_chain = NULL;
    }
    if (p36x_is_pool_model(e)) qfn_close();
}

/* A new session gets a slot on every worker. True = there is none, the session is gone. */
static bool p36x_session_refused(p36_engine *e, p36_session *s) {
    if (!p36x_chain_on(e) || chain_add(g_chain, s, (uint32_t)s->ctx_size)) return false;
    p36_session_free(s);
    return true;
}
static void p36x_session_gone(p36_session *s) {
    chain_slot *q = p36x_chain_slot(s);
    if (q) chain_remove(g_chain, q);
}

/* ---- forward ---- */

/* The head on the row that came back: from now on the session has logits. */
static bool p36x_chain_head(p36_session *s, const chain_slot *q) {
    pthread_mutex_lock(&g_chain->op_mu);
    const bool ok = q->row_end == q->len && p36_qwen_head_forward(s, q->row, 1u, NULL) == 0;
    pthread_mutex_unlock(&g_chain->op_mu);
    return ok;
}

/* Before a prompt: a session that the workers do not hold any more starts at position 0, and that connects again. */
static void p36x_before_sync(p36_session *s) {
    const chain_slot *q = p36x_chain_slot(s);
    if (!q) return;
    if (chain_down(g_chain)) chain_break(g_chain, 0, "the connection to a worker is closed", 0);
    else if (!s->checkpoint_valid || q->len == (uint32_t)s->checkpoint.len) return;
    p36_session_invalidate(s);
}

/* The prompt leaves the tokens of the session: back to the last mark in front of that. The sync then goes on from there. */
static bool p36x_went_back(p36_session *s, const p36_tokens *prompt) {
    if (!p36x_chain_on(s->engine) || !s->checkpoint_valid) return false;
    return p36x_pool_rewind(s, p36x_reusable_prefix(s, p36_session_common_prefix(s, prompt), prompt->len)) > 0;
}
/* The end of p36_session_rewind: back to a mark, then the rest of prefix again. At least one token, the head needs its row. */
static bool p36x_rewound(p36_session *s, p36_tokens *prefix) {
    if (!p36x_chain_on(s->engine) || p36x_pool_rewind(s, prefix->len - 1) <= 0) return false;
    if (p36_session_sync(s, prefix, NULL, 0) != 0) p36_session_invalidate(s);
    p36_tokens_free(prefix);
    return true;
}

/* The server announces that more of the prompt follows. */
static bool p36x_prefill_more(p36_session *s, bool more) {
    if (!p36x_session_on(s)) return false;
    s->q4p_more = more;
    return true;
}

/* The callers in core_18 push the tokens after the forward, so the push of the stage forward is taken back. */
static bool p36x_chain_forward(p36_session *s, const int *tokens, uint32_t n_tok, uint32_t pos0, bool compute_logits) {
    chain_slot *q = p36x_chain_slot(s);
    const bool head = compute_logits && !s->q4p_more;   /* more of the prompt follows: nobody reads these logits */
    if (!q) return false;
    bool ok = true;
    for (uint32_t at = 0, n; ok && at < n_tok; at += n) {
        n = n_tok - at < g_chain->rows ? n_tok - at : g_chain->rows;
        ok = chain_forward(g_chain, q, s, tokens + at, n, pos0 + at, head && at + n == n_tok ? CHAIN_ROW : CHAIN_ACK);
    }
    if (ok && head) ok = p36x_chain_head(s, q);
    s->checkpoint.len = (int)pos0;
    return ok;
}

/* ---- p36_pool_* of src/p36.h ---- */

static int p36x_pool_submit(p36_session *s, int token, char *err, size_t errlen) {
    chain_slot *q = p36x_chain_slot(s);
    s->mtp_draft_valid = s->spec_bonus_valid = false;
    if (q && s->checkpoint_valid && chain_forward(g_chain, q, s, &token, 1u, (uint32_t)s->checkpoint.len, CHAIN_STEP)) return 0;
    if (err && errlen) snprintf(err, errlen, "%s", chain_broken(g_chain) ? "pool broken" : "the decode step failed");
    return 1;
}
static int p36x_pool_submit_many(p36_session **ss, const int *tokens, int n, int *rc, char *errs, size_t errlen) {
    int ok = 0;
    for (int i = 0; i < n; i++) ok += (rc[i] = p36x_pool_submit(ss[i], tokens[i], errs ? errs + (size_t)i * errlen : NULL, errlen)) == 0;
    return ok;
}
static int p36x_pool_wait_next(int ms, p36_session **out) {
    chain_slot *q = NULL;
    const int r = chain_next(g_chain, ms, &q);
    *out = r == 1 ? q->owner : NULL;
    return r;
}
static int p36x_pool_finish(p36_session *s, char *err, size_t errlen) {
    const chain_slot *q = p36x_chain_slot(s);
    if (q && p36x_chain_head(s, q)) return 0;
    if (err && errlen) snprintf(err, errlen, "no finished decode step");
    return 1;
}
static int p36x_pool_settle(void) { return chain_settle(g_chain); }
void p36_pool_decode_wake(p36_engine *e) { if (p36x_chain_on(e)) chain_wake(g_chain); }

/* the last mark at or before pos, or -1 */
static int p36x_mark_before(const chain_slot *q, int pos) {
    int best = -1;
    for (uint32_t i = 0; i < QS3_SNAP_SLOTS; i++)
        if (q->mark_pos[i] && q->mark_pos[i] <= (uint32_t)pos && (best < 0 || q->mark_pos[i] > q->mark_pos[best])) best = (int)i;
    return best;
}
/* Where the last question of the user begins. p36_session_mark_pinned keeps the last mark in front of it. */
void p36_pool_turn(p36_session *s, int at) {
    chain_slot *q = p36x_chain_slot(s);
    if (q) q->turn = at;
}
/* Three marks per session. Mark 0: the end of the system prompt. The others: p36x_sync_marked. A new one replaces the older of them, but
 * not the last one in front of the question. */
static int p36x_pool_mark(p36_session *s, bool pinned) {
    chain_slot *q = p36x_chain_slot(s);
    if (!q || !s->checkpoint_valid) return -ESTALE;
    uint32_t id = 0;
    if (!pinned) {
        const int last = p36x_mark_before(q, (int)q->len);
        if (last >= 0 && q->len - q->mark_pos[last] < 128u) return 0;
        const int keep = p36x_mark_before(q, q->turn);
        for (uint32_t i = 1; i < QS3_SNAP_SLOTS; i++) if ((int)i != keep && (id == 0u || q->mark_pos[i] < q->mark_pos[id])) id = i;
    }
    return chain_mark(g_chain, q, s, id) ? 0 : -EIO;
}
/* A mark at the end of the prompt counts when its row was kept: the head runs again, and no token is read. */
static int p36x_reusable_prefix(const p36_session *s, int common, int prompt_len) {
    const chain_slot *q = p36x_chain_slot(s);
    int id = q ? p36x_mark_before(q, common < prompt_len ? common : prompt_len) : -1;
    if (id >= 0 && q->mark_pos[id] == (uint32_t)prompt_len && !q->mark_row[id]) id = p36x_mark_before(q, prompt_len - 1);
    return id < 0 ? 0 : (int)q->mark_pos[id];
}
/* Returns the new position, 0 = the session starts over, -1 = nothing changed. With the row of the mark there are logits too. */
static int p36x_pool_rewind(p36_session *s, int keep) {
    chain_slot *q = p36x_chain_slot(s);
    if (!q || keep <= 0 || !s->checkpoint_valid || q->len != (uint32_t)s->checkpoint.len) return -1;
    for (int id; (id = p36x_mark_before(q, keep)) >= 0; ) {
        const int r = chain_back(g_chain, q, s, (uint32_t)id);
        if (r > 0 && (q->row_end == 0u || p36x_chain_head(s, q))) return (int)q->len;
        if (r != 0) { p36_session_invalidate(s); return 0; }
        if (q->mark_pos[id]) break;         /* the pool is broken */
    }
    return -1;
}

static bool p36x_pool_status(p36_engine *e, p36_pool_status *o) {
    if (!o || !p36x_chain_on(e)) return false;
    chain_status(g_chain, o);
    return true;
}
bool p36_pool_worker(p36_engine *e, int k, const char **host, int *port, uint32_t *first, uint32_t *end) {
    if (!p36x_chain_on(e) || k < 0 || k >= g_chain->nw) return false;
    *host = g_chain->host[k]; *port = g_chain->port[k]; *first = g_chain->cut[k]; *end = g_chain->cut[k + 1];
    return true;
}
static bool p36x_slot_info(p36_session *s, int *slot, uint32_t *len) {
    const chain_slot *q = p36x_chain_slot(s);
    if (!q) return false;
    if (slot) *slot = (int)(q - g_chain->slot);
    if (len) *len = q->len;
    return true;
}
