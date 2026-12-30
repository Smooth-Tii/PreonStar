/* Part of src/p36.c, only with make P36_EXPERIMENTAL_POOL=1: the memory of a chat with a QFN model, and the loop over its layers.
 * The parts of a layer are in p36_qfn_kernels.h. Any range of layers works, the state is only there for the layers of this board. */

/* A mark: the state of the layers after pos tokens. K, V and the index go by position, so they need no copy. */
enum { QFN_MARKS = 4, QFN_DRAFT_MARK = 3, QFN_DRAFT_ROWS = 16, QFN_IO_BYTES = P36X_MAX_STEP * P36X_RES * 4 };
typedef struct { bool valid; uint32_t pos; uint8_t *state; } qfn_mark;

typedef struct {
    p36x_attention_cache cache[QFN_LAYERS];             /* attention layers */
    p36_gpu_tensor *state[QFN_LAYERS], *back[QFN_LAYERS];  /* delta net layers */
    p36_gpu_tensor *ngram;                              /* the rows the conv of the n-gram block looks back */
    qfn_mark mark[QFN_MARKS];
    uint32_t draft_n;                                   /* rows of the draft step, 0 = none */
    int draft_tokens[QFN_DRAFT_ROWS];
    float *draft_rows;                                  /* its input rows, and room for as many output rows */
} qfn_chat;

/* Buffers for one step of up to 512 rows, shared by all chats: only one step runs at a time.
 * The CPU may write such a buffer only when the GPU has finished all that reads it. p36_gpu_tensor_contents and p36_gpu_tensor_write do not
 * see to that: for a buffer that the GPU has ever written they wait for its writes, not for its reads. So whoever fills io for the GPU
 * waits before io is filled again, by reading a result of that work or with p36_gpu_synchronize. */
static struct { p36_gpu_tensor *residual, *out, *inject, *rows, *io /* rows and states from and to the CPU */; p36x_vec cur; } qfn_work;

static bool p36x_qfn_on(void) { return qfn.on; }
/* The rows of a prompt step. Main cuts them to 256 on this GPU, for attention kernels that QFN does not use. */
static bool p36x_qfn_step(uint32_t *rows) {
    if (qfn.on && *rows > P36X_MAX_STEP) *rows = P36X_MAX_STEP;
    return qfn.on;
}

static void qfn_runtime_close(void) {
    p36_gpu_tensor *t[] = { qfn_work.residual, qfn_work.out, qfn_work.inject, qfn_work.rows, qfn_work.io, qfn_work.cur.f32, qfn_work.cur.f16 };
    if (qfn_work.residual) p36_gpu_synchronize();
    for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) p36_gpu_tensor_free(t[i]);
    memset(&qfn_work, 0, sizeof(qfn_work));
}
static bool qfn_work_ready(void) {
    const uint64_t row = (uint64_t)P36X_MAX_STEP * sizeof(float);
    if (qfn_work.inject) return true;
    qfn_work.residual = p36_gpu_tensor_alloc(row * P36X_RES);
    qfn_work.cur.f32 = p36_gpu_tensor_alloc(row * P36X_EMBD);
    qfn_work.cur.f16 = p36_gpu_tensor_alloc(row * P36X_EMBD / 2u);
    qfn_work.out = p36_gpu_tensor_alloc(row * P36X_EMBD);
    qfn_work.rows = qfn.table ? p36_gpu_tensor_alloc_staging(row * P36X_EMBD) : NULL;
    qfn_work.io = p36_gpu_tensor_alloc_readback(QFN_IO_BYTES);
    if (qfn_work.io && qfn_work.residual && qfn_work.cur.f32 && qfn_work.cur.f16 && qfn_work.out && (!qfn.table || qfn_work.rows)) qfn_work.inject = p36_gpu_tensor_alloc(row * P36X_STREAMS);
    if (!qfn_work.inject) qfn_runtime_close();
    return qfn_work.inject != NULL;
}

/* ---- the memory of a chat ---- */

static void p36x_qfn_runtime_free(p36_vulkan_runtime *rt) {
    qfn_chat *c = rt->x;
    p36_gpu_synchronize();
    for (uint32_t il = 0; il < QFN_LAYERS; il++) {
        p36x_qfn_cache_free(&c->cache[il]);
        p36_gpu_tensor_free(c->state[il]);
        p36_gpu_tensor_free(c->back[il]);
    }
    p36_gpu_tensor_free(c->ngram);
    for (int i = 0; i < QFN_MARKS; i++) free(c->mark[i].state);
    free(c->draft_rows);
    free(c);
    p36_gpu_tensor_free(rt->logits);
    p36_gpu_tensor_free(rt->top2[0]);
    p36_gpu_tensor_free(rt->top2[1]);
    free(rt);
}

static bool p36x_qfn_runtime_reset(p36_vulkan_runtime *rt) {
    qfn_chat *c = rt->x;
    c->draft_n = 0u;
    for (int i = 0; i < QFN_MARKS; i++) c->mark[i].valid = false;
    for (uint32_t il = rt->layer_lo; il < rt->layer_hi; il++)
        if (c->state[il] && (!p36_gpu_tensor_zero(c->state[il]) || !p36_gpu_tensor_zero(c->back[il]))) return false;
    return !c->ngram || p36_gpu_tensor_zero(c->ngram);
}

static uint32_t qfn_four(uint32_t n) { return (n + 3u) & ~3u; }     /* the rows of a cache are a multiple of 4 */

static p36_vulkan_runtime *p36x_qfn_runtime_create(int ctx_size, uint32_t lo, uint32_t hi) {
    if (!qfn_work_ready()) return NULL;
    p36_vulkan_runtime *rt = xcalloc(1, sizeof(*rt));
    qfn_chat *c = rt->x = xcalloc(1, sizeof(*c));
    rt->layer_lo = lo;
    rt->layer_hi = hi;
    rt->prefill_cap = P36X_MAX_STEP;
    rt->logits = p36_gpu_tensor_alloc_readback((uint64_t)P36_N_VOCAB * sizeof(float));
    rt->top2[0] = p36_gpu_tensor_alloc_readback(2u * sizeof(int32_t));
    rt->top2[1] = p36_gpu_tensor_alloc_readback(2u * sizeof(int32_t));
    bool ok = rt->logits && rt->top2[0] && rt->top2[1];
    for (uint32_t il = lo; ok && il < hi; il++) {
        if (p36_layer_is_full_attention(il)) { ok = p36x_qfn_cache_alloc(&c->cache[il], qfn_four(p36_kv_initial_cap(ctx_size))); continue; }
        c->state[il] = p36_gpu_tensor_alloc(P36X_DELTA_STATE_BYTES);
        c->back[il] = p36_gpu_tensor_alloc(P36X_DELTA_BACK_BYTES);
        ok = c->state[il] && c->back[il];
        if (ok && il == QFN_NGRAM_LAYER) ok = (c->ngram = p36_gpu_tensor_alloc((uint64_t)P36X_NGRAM_BACK * P36X_RES * sizeof(float))) != NULL;
    }
    if (ok) return rt;
    p36x_qfn_runtime_free(rt);
    return NULL;
}

static bool qfn_cache_grow(p36x_attention_cache *c, uint32_t rows, uint32_t keep) {
    p36x_attention_cache n;
    p36_gpu_trim_scratch();
    if (!p36x_qfn_cache_alloc(&n, rows)) return false;
    bool ok = keep == 0u || (p36_gpu_tensor_copy(n.k, 0, c->k, 0, (uint64_t)keep * P36X_KV_ROW_Q8) && p36_gpu_tensor_copy(n.v, 0, c->v, 0, (uint64_t)keep * P36X_KV_ROW_Q8) &&
                             p36_gpu_tensor_copy(n.index_raw, 0, c->index_raw, 0, (uint64_t)keep * P36X_INDEX_RAW_ROW) &&
                             p36_gpu_tensor_copy(n.index, 0, c->index, 0, (uint64_t)qfn_four(keep) / 4u * P36X_INDEX_ROW));
    ok = p36_gpu_synchronize() && ok;
    if (ok) { const p36x_attention_cache old = *c; *c = n; n = old; }
    p36x_qfn_cache_free(&n);
    return ok;
}

/* Room for need tokens, the first keep of them hold text. In steps of a quarter, or exactly need if there is no memory for that. */
static bool p36x_qfn_runtime_reserve(p36_vulkan_runtime *rt, uint32_t need, uint32_t limit, uint32_t keep) {
    qfn_chat *c = rt->x;
    for (uint32_t il = rt->layer_lo; il < rt->layer_hi; il++) {
        p36x_attention_cache *a = &c->cache[il];
        if (!p36_layer_is_full_attention(il) || need <= a->rows) continue;
        const uint32_t next = qfn_four(p36_kv_next_cap(a->rows, need, qfn_four(limit)));
        if ((next == 0u || !qfn_cache_grow(a, next, keep)) && (next == qfn_four(need) || !qfn_cache_grow(a, qfn_four(need), keep))) return false;
    }
    return true;
}

/* ---- the layers ---- */

/* The first input: the row of the token, 4 times. On another board: the rows that came from the board in front. */
static bool qfn_input(const p36_engine *e, const int *tokens, const float *in, uint32_t n) {
    const uint64_t bytes = (uint64_t)n * P36X_RES * sizeof(float);
    float *x = p36_gpu_tensor_contents(qfn_work.io);
    if (!x) return false;
    if (in) memcpy(x, in, bytes);
    else for (uint32_t t = 0; t < n; t++, x += P36X_RES) {
        if (!p36_embed_token(e, tokens[t], x)) return false;
        for (uint32_t k = 1; k < P36X_STREAMS; k++) memcpy(x + k * P36X_EMBD, x, P36X_EMBD * sizeof(float));
    }
    return p36_gpu_tensor_copy(qfn_work.residual, 0, qfn_work.io, 0, bytes) != 0;
}

/* The GPU works on the layers in front while the rows of the table are read. It only reads the buffer they go to. */
static bool qfn_ngram_block(const p36_session *s, qfn_chat *c, const int *tokens, uint32_t n, uint32_t pos0) {
    const int prev[2] = { pos0 > 1u ? s->checkpoint.v[pos0 - 2u] : -1, pos0 > 0u ? s->checkpoint.v[pos0 - 1u] : -1 };
    if (!p36_gpu_submit_async()) return false;
    float *rows = p36_gpu_tensor_contents(qfn_work.rows);
    if (!rows || !qfn_table_read(qfn.table, tokens, n, prev, rows)) { fprintf(stderr, "p36: cannot read the n-gram table\n"); return false; }
    return p36x_qfn_ngram(qfn_work.residual, c->ngram, qfn_work.rows, &qfn.ngram, n) != 0;
}

/* Layers [il0,il1) on n rows, up to 512. in: NULL in front of layer 0. out: the 4 streams behind layer il1 - 1. */
static bool qfn_forward(p36_session *s, const int *tokens, uint32_t n, uint32_t pos0, uint32_t il0, uint32_t il1, const float *in, float *out) {
    const uint64_t bytes = (uint64_t)n * P36X_RES * sizeof(float);
    qfn_chat *c = ((p36_vulkan_runtime *)s->runtime)->x;
    p36_gpu_tensor *const res = qfn_work.residual, *const y = qfn_work.out, *const inj = qfn_work.inject;
    const p36_gpu_tensor *block = NULL, *block_inj = NULL;      /* the block in front, not added to the residual yet */
    if (!qfn_input(s->engine, tokens, in, n)) return false;
    for (uint32_t il = il0; il < il1; il++) {
        const qfn_layer *l = &qfn.layer[il];
        if (il == QFN_NGRAM_LAYER) {
            if ((block && !p36x_qfn_add(res, block, block_inj, n)) || !qfn_ngram_block(s, c, tokens, n, pos0)) return false;
            block = block_inj = NULL;
        }
        if (!p36x_qfn_mix(&qfn_work.cur, inj, res, block, block_inj, &l->mix[0], n) ||
            !(p36_layer_is_full_attention(il) ? p36x_qfn_attention(y, &c->cache[il], &qfn_work.cur, &l->attention, pos0, n)
                                              : p36x_qfn_delta(y, c->state[il], c->back[il], &qfn_work.cur, &l->delta, n)) ||
            !p36x_qfn_mix(&qfn_work.cur, inj, res, y, inj, &l->mix[1], n) || !p36x_qfn_ffn(y, &qfn_work.cur, &l->ffn, n)) {
            fprintf(stderr, "p36: layer %u failed\n", il);
            return false;
        }
        block = y;
        block_inj = inj;
    }
    return p36x_qfn_add(res, block, block_inj, n) && p36_gpu_tensor_copy(qfn_work.io, 0, res, 0, bytes) && p36_gpu_tensor_read(qfn_work.io, 0, out, bytes);
}

/* The logits of one row behind the last layer, in rt->logits. */
static bool qfn_head(p36_vulkan_runtime *rt, const float *row) {
    const uint64_t bytes = P36X_RES * sizeof(float);
    return p36_gpu_tensor_write(qfn_work.io, 0, row, bytes) && p36_gpu_tensor_copy(qfn_work.residual, 0, qfn_work.io, 0, bytes) &&
           p36x_qfn_head(rt->logits, qfn_work.residual, NULL, NULL, &qfn.head, 1u);
}

/* ---- marks ---- */

/* The state of all layers to a mark (save), or back, in pieces of the size of the transfer buffer. Returns its bytes, 0 = failed.
 * to_from NULL: only the bytes. On the way back it waits for each piece, see qfn_work. */
static uint64_t qfn_state_copy(const p36_vulkan_runtime *rt, uint8_t *to_from, bool save) {
    const qfn_chat *c = rt->x;
    p36_gpu_tensor *const io = qfn_work.io, *t[2 * QFN_LAYERS + 1];
    uint32_t n = 0;
    uint64_t done = 0;
    for (uint32_t il = rt->layer_lo; il < rt->layer_hi; il++) if (c->state[il]) { t[n++] = c->state[il]; t[n++] = c->back[il]; }
    if (c->ngram) t[n++] = c->ngram;
    for (uint32_t i = 0, k; i < n; i = k) {
        uint64_t part = 0, at = 0;
        for (k = i; k < n && part + p36_gpu_tensor_bytes(t[k]) <= QFN_IO_BYTES; k++) part += p36_gpu_tensor_bytes(t[k]);
        if (to_from && !save && !p36_gpu_tensor_write(io, 0, to_from + done, part)) return 0;
        for (uint32_t j = i; to_from && j < k; at += p36_gpu_tensor_bytes(t[j++]))
            if (!(save ? p36_gpu_tensor_copy(io, at, t[j], 0, p36_gpu_tensor_bytes(t[j])) : p36_gpu_tensor_copy(t[j], 0, io, at, p36_gpu_tensor_bytes(t[j])))) return 0;
        if (to_from && !(save ? p36_gpu_tensor_read(io, 0, to_from + done, part) : p36_gpu_synchronize())) return 0;
        done += part;
    }
    return done + 1u;                                   /* a range of attention layers only has no state to copy */
}

static bool qfn_mark_set(p36_session *s, uint32_t id) {
    const p36_vulkan_runtime *rt = s->runtime;
    qfn_mark *m = &((qfn_chat *)rt->x)->mark[id];
    m->valid = false;
    if (!m->state && !(m->state = malloc((size_t)qfn_state_copy(rt, NULL, true)))) return false;
    m->pos = (uint32_t)s->checkpoint.len;
    return m->valid = qfn_state_copy(rt, m->state, true) != 0u;
}
static bool qfn_mark_back(p36_session *s, uint32_t id, uint32_t pos) {
    const p36_vulkan_runtime *rt = s->runtime;
    qfn_chat *c = rt->x;
    if (!c->mark[id].valid || c->mark[id].pos != pos || pos > (uint32_t)s->checkpoint.len) return false;
    s->checkpoint_valid = qfn_state_copy(rt, c->mark[id].state, false) != 0u;
    for (int i = 0; i < QFN_MARKS; i++) if (c->mark[i].pos > pos) c->mark[i].valid = false;    /* their rows are written over now */
    s->checkpoint.len = (int)pos;
    s->logits_stale = true;
    s->logits_host_valid = s->gpu_top2_valid = false;
    c->draft_n = 0u;
    return s->checkpoint_valid;
}

/* A step of draft_n rows starts: keep what it takes to run the first of them again. */
static bool qfn_draft_keep(qfn_chat *c, const int *tokens, const float *in) {
    const size_t rows = (size_t)QFN_DRAFT_ROWS * P36X_RES;
    if (!c->draft_rows && !(c->draft_rows = malloc(2u * rows * sizeof(float)))) return false;
    memcpy(c->draft_tokens, tokens, c->draft_n * sizeof(int));
    if (in) memcpy(c->draft_rows, in, (size_t)c->draft_n * P36X_RES * sizeof(float));
    return true;
}
