/* Sampling on the last stage and the STEP frame code of the Qwen4 BCQ stage wire. Pure header, unit test
 * tests/test_qs_sample.c, tests/test_qs_json.c. Ported from an earlier p36_qstage_sample.h (protocol v3, head on the
 * last stage) with the hidden state replaced by a p36_rpc_boundary message. The pooled MTP structs (qs_spec_req /
 * qs_spec_res) and the JSON mode state (qs_json_wire, QS_SF_JSON) are here too. */
#ifndef P36_QSTAGE_SAMPLE_H
#define P36_QSTAGE_SAMPLE_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "p36_json_mode.h"

#ifndef QS_STEP
#error "include p36_qstage_proto.h first"
#endif

/* ---- sampling request (earlier protocol v3) ---- */
#define QS_MAX_BIAS 1536u
#define QS_SF_IGNORE_EOS 1u        /* an EOS sample is replaced by the penalized argmax without EOS */
#define QS_SF_USE_BIAS 2u          /* apply the slot's stored logit bias */
#define QS_SF_BIAS_SET 4u          /* the frame carries n_bias pairs: store them for the slot */
/* response_format JSON mode with the head on the last stage. The coordinator sets QS_SF_JSON only for a token that must
 * be constrained (the server rule: not in a think block, not a forced think close, not in a tool call). A qs_json_wire
 * (the validator state BEFORE this token) follows the bias block. The worker runs the single-node pick on its logits
 * (p36_session_json_pick, after the sampler and before the ignore_eos replacement, the server's order) unless the think
 * close was taken by its rank. The reply is qs_sample_res followed by a qs_json_wire (the state AFTER the token, and
 * `how`). The state travels, the worker keeps none: a rollback or a restarted slot needs no JSON handling.
 * Only on a plain QS_STEP with QS_F_SAMPLE: refused with QS_F_DRAFT and in QS_STEP_BATCH (QS_PE_SAMPLE).
 * Served by a worker whose CREATE reply carries QS_CAP_JSON; an older worker refuses the flag (QS_PE_SAMPLE).
 * Without the flag nothing changes on the wire. */
#define QS_SF_JSON 8u
#define QS_SF_KNOWN_STEP (QS_SF_IGNORE_EOS | QS_SF_USE_BIAS | QS_SF_BIAS_SET | QS_SF_JSON)
#define QS_SF_KNOWN_BATCH (QS_SF_IGNORE_EOS | QS_SF_USE_BIAS | QS_SF_BIAS_SET)
typedef struct {
    float temperature, top_p, min_p, presence, frequency, repeat;
    int32_t top_k;
    int32_t close_id;              /* think-close token ranked first (-1: none) */
    int32_t close_limit;           /* rank limit for close_id (0: no ranking) */
    uint32_t n_gen;                /* penalty history: the last n_gen tokens of the slot */
    uint32_t flags;                /* QS_SF_* */
    uint32_t n_bias;               /* with QS_SF_BIAS_SET: pairs in the frame */
    uint64_t rng;                  /* sampler state before this token */
} qs_sample_req;
typedef struct {
    int32_t token;                 /* the selected token */
    int32_t close_rank;            /* > 0: close_id was selected by its rank (rng unchanged) */
    uint64_t rng_after;
} qs_sample_res;

_Static_assert(sizeof(qs_sample_req) == 56 && sizeof(qs_sample_res) == 16, "sample structs on the wire");

/* ---- JSON mode state on the wire (QS_SF_JSON) ----
 * p36_json_state without its pointer: lit_kind is the literal being matched (0 none, 1 true, 2 false, 3 null).
 * how: reply only, p36_json_pick's *how (0 sampler token kept, 1 top64, 2 full scan, 3 end of answer); 0 in a request.
 * pad0 / pad1 are reserved: must be zero (a request with them set is refused). */
typedef struct {
    uint64_t is_obj;
    uint32_t st;                   /* p36_json_st */
    uint8_t depth, uni_left, str_is_key, lit_len, lit_pos, lit_kind;
    uint8_t how;
    uint8_t pad0;
    uint32_t pad1;
} qs_json_wire;
_Static_assert(sizeof(qs_json_wire) == 24, "qs_json_wire on the wire");

static inline void qs_json_pack(qs_json_wire *w, const p36_json_state *j, int how) {
    memset(w, 0, sizeof(*w));
    w->is_obj = j->is_obj; w->st = (uint32_t)j->st; w->depth = j->depth; w->uni_left = j->uni_left;
    w->str_is_key = j->str_is_key; w->lit_len = j->lit_len; w->lit_pos = j->lit_pos;
    w->lit_kind = j->lit == NULL ? 0u : j->lit[0] == 't' ? 1u : j->lit[0] == 'f' ? 2u : 3u;
    w->how = (uint8_t)how;
}
/* 0, or -1 for a state no validator can be in (a corrupt frame must not index outside the literal tables). */
static inline int qs_json_unpack(p36_json_state *j, const qs_json_wire *w) {
    static const char *const lits[4] = { NULL, "true", "false", "null" };
    static const uint8_t lens[4] = { 0u, 4u, 5u, 4u };
    if (w->st >= (uint32_t)P36_JS_BAD || w->depth > P36_JSON_MAX_DEPTH || w->lit_kind > 3u || w->uni_left > 4u ||
        w->str_is_key > 1u || w->pad0 != 0u || w->pad1 != 0u) return -1;
    if (w->st == (uint32_t)P36_JS_LIT && (w->lit_kind == 0u || w->lit_len != lens[w->lit_kind] || w->lit_pos >= w->lit_len)) return -1;
    memset(j, 0, sizeof(*j));
    j->st = (p36_json_st)w->st; j->depth = w->depth; j->uni_left = w->uni_left; j->str_is_key = w->str_is_key;
    j->lit_len = w->lit_len; j->lit_pos = w->lit_pos; j->lit = lits[w->lit_kind]; j->is_obj = w->is_obj;
    return 0;
}
/* A request's state: a valid state with how == 0. */
static inline int qs_json_req_ok(const qs_json_wire *w) {
    p36_json_state t;
    return w->how == 0u && qs_json_unpack(&t, w) == 0;
}

/* The worker's JSON step on a sampled token. pick(ctx, preferred, state, how) is p36_session_json_pick in the worker
 * (it advances the state unless it returns EOS) and a fake-logits pick in the unit test. Returns the token to send: the
 * sampler's token untouched when QS_SF_JSON is not set or the think close was taken by its rank (out zeroed), else the
 * pick; -1 for a state the worker refuses or a failed pick. out gets the reply block (state after the token, how). */
typedef int (*qs_json_pick_fn)(void *ctx, int preferred, p36_json_state *st, int *how);
static inline int qs_json_apply(uint32_t req_flags, int close_rank, const qs_json_wire *in, int token, qs_json_pick_fn pick,
                                void *ctx, qs_json_wire *out) {
    if (out) memset(out, 0, sizeof(*out));
    if (!(req_flags & QS_SF_JSON) || close_rank > 0) {
        if (out && in && (req_flags & QS_SF_JSON)) *out = *in;   /* rank taken: the state is unchanged */
        return token;
    }
    p36_json_state st;
    if (!in || qs_json_unpack(&st, in) != 0) return -1;
    int how = 0;
    const int t = pick(ctx, token, &st, &how);
    if (t < 0) return -1;
    if (out) qs_json_pack(out, &st, how);
    return t;
}

/* ---- pooled MTP (QS_F_DRAFT) ---- */
/* Follows the sample request (and its bias pairs) when QS_F_DRAFT is set. budget: tokens the request may still produce,
 * the rows of this step included (the single-node max_tokens argument); the draft for the next token uses
 * budget - committed rows. draft_cap: verify rows at most (0 = the worker's own cap); it can lower, never raise. */
typedef struct { uint32_t budget, draft_cap, flags, pad; } qs_spec_req;
/* qs_spec_req.flags: QS_SQ_TOKEN = do not sample: draft for the token in `pad` (sample-only steps only). The server
 * replaced the sampled token (hard think close, EOS -> think close); a single node drafts for the replacement. */
#define QS_SQ_TOKEN 1u
#define QS_SR_HOLE 1u      /* no draft: the MTP KV is not complete at the position; the token is sampled */
#define QS_SR_REPLAY 2u    /* status -EIO: the last stage's partial replay failed, it is back at its snapshot; nothing
                            * was sampled; replay the commit_n accepted rows through every stage */
/* Reply body of a QS_F_DRAFT step (instead of qs_sample_res). rows: rows of this step (0 sample-only, 1 plain, k+1
 * verify, or a replay). commit_n: rows committed (== rows unless a verify). next_t0: sampled after them; drafts[0..n_draft)
 * the rows drafted for it (n_mtp of them by the MTP head, the rest by prompt lookup). mtp_kv_end: the slot's watermark.
 * rng: rng_accepted = after the verify's acceptance (before the sample), rng_sampled = after the sample (before the
 * draft), rng_after = after the draft. A server that replaces next_t0 restarts from the state a single node has. */
typedef struct {
    int32_t status;
    uint32_t rows, commit_n;
    int32_t next_t0, close_rank;
    uint32_t n_draft, n_mtp, mtp_kv_end;
    uint64_t rng_after;
    uint32_t flags, pad;
    int32_t drafts[QS_MAX_VERIFY];
    uint64_t rng_accepted, rng_sampled;
} qs_spec_res;
_Static_assert(sizeof(qs_spec_req) == 16 && sizeof(qs_spec_res) == 128, "spec structs on the wire");

/* ---- STEP parse ---- */
enum {
    QS_PE_SHORT = -1,       /* shorter than its header / request / bias / tokens */
    QS_PE_FLAGS = -2,       /* reserved or unknown flag, or an illegal combination */
    QS_PE_NTOK = -3,        /* n_tok out of range for the mode */
    QS_PE_HEAD = -4,        /* head flags on a worker without the last layer, or NEED_HIDDEN on the last stage */
    QS_PE_SAMPLE = -5,      /* bad sample request (unknown QS_SF_*, bias count) */
    QS_PE_BOUNDARY = -6,    /* boundary blob missing, not FP32 / no blocks, or its header disagrees with the STEP */
    QS_PE_PARITY = -7,      /* QS_F_LOGITS_OUT without --parity */
    QS_PE_BATCH = -8        /* QS_STEP_BATCH: bad magic, a slot out of range or repeated */
};
static inline const char *qs_parse_strerror(int rc) {
    switch (rc) {
    case QS_PE_SHORT: return "frame length does not match its contents";
    case QS_PE_FLAGS: return "reserved, unknown or conflicting STEP flags";
    case QS_PE_NTOK: return "n_tok out of range for this step";
    case QS_PE_HEAD: return "head flags do not match this stage (last stage: logits/sample/top2, others: NEED_HIDDEN)";
    case QS_PE_SAMPLE: return "bad sample request";
    case QS_PE_BOUNDARY: return "boundary message missing or inconsistent with the STEP header";
    case QS_PE_PARITY: return "QS_F_LOGITS_OUT needs a worker started with --parity";
    case QS_PE_BATCH: return "batch header: bad magic, or a slot out of range or repeated";
    default: return "ok";
    }
}

typedef struct {
    qs_step h;
    qs_sample_req req;             /* zero without QS_F_SAMPLE */
    qs_spec_req spec;              /* zero without QS_F_DRAFT */
    const uint8_t *bias_ids;       /* n_bias int32 (copy out with memcpy), NULL without QS_SF_BIAS_SET */
    const uint8_t *bias_vals;
    const uint8_t *json;           /* QS_SF_JSON: a qs_json_wire (copy out with memcpy), else NULL */
    const uint8_t *toks;           /* n_tok int32 */
    int has_pos3;                  /* QS_F_POS3 set on STEP */
    qs_pos3_hdr pos3;              /* zero without QS_F_POS3 */
    const uint8_t *mpos;           /* pos3.has_mpos ? n_tok * 3 uint32_t (copy out with memcpy) : NULL */
    const uint8_t *bnd;            /* the boundary message (n_tok > 0), NULL for a sample-only step */
    size_t bnd_bytes;
    int prefill;                   /* boundary carries P36_RPC_F_PREFILL: stage_prefill_f, else stage_run_f */
} qs_step_view;

/* Layout: qs_step | [qs_sample_req | bias ids | bias vals | qs_json_wire (QS_SF_JSON) | qs_spec_req (QS_F_DRAFT)] |
 * tokens (n_tok x int32) | boundary message.
 * last: this worker owns layer 40 (head). parity: the worker runs with --parity. Returns 0 or a QS_PE_* code. */
static inline int qs_step_parse(const uint8_t *buf, size_t len, int last, int parity, qs_step_view *v) {
    memset(v, 0, sizeof(*v));
    if (len < sizeof(qs_step)) return QS_PE_SHORT;
    memcpy(&v->h, buf, sizeof(qs_step));
    const uint32_t f = v->h.flags;
    if (f & ~QS_F_KNOWN_V5) return QS_PE_FLAGS;
    const uint32_t head = f & QS_F_HEAD_MASK;
    if (head & (head - 1u)) return QS_PE_FLAGS;                               /* at most one head reply kind */
    if (head && !last) return QS_PE_HEAD;
    if ((f & QS_F_MTP_FILL) && !last) return QS_PE_HEAD;                      /* the MTP KV lives on the last stage */
    if ((f & QS_F_NEED_HIDDEN) && last) return QS_PE_HEAD;
    if ((f & QS_F_LOGITS_OUT) && !parity) return QS_PE_PARITY;
    if ((f & QS_F_DRAFT) && !(f & QS_F_SAMPLE)) return QS_PE_FLAGS;          /* a draft follows a sample */
    /* verify replies rows (LOGITS_OUT / TOP2), or is a spec cycle (SAMPLE | DRAFT) */
    if ((f & QS_F_VERIFY) && (f & QS_F_LOGITS)) return QS_PE_FLAGS;
    if ((f & QS_F_VERIFY) && (f & QS_F_SAMPLE) && !(f & QS_F_DRAFT)) return QS_PE_FLAGS;
    if ((f & QS_F_VERIFY) && (f & QS_F_DRAFT) && v->h.n_tok < 2u) return QS_PE_NTOK;
    if (v->h.n_tok > QS_MAX_CHUNK) return QS_PE_NTOK;
    if (v->h.n_tok == 0u && !(f & QS_F_SAMPLE)) return QS_PE_NTOK;          /* only a sample-only step carries no rows */
    if (v->h.n_tok == 0u && (f & (QS_F_VERIFY | QS_F_NEED_HIDDEN | QS_F_MTP_FILL | QS_F_POS3 | QS_F_HIDDEN_F16))) return QS_PE_NTOK;
    if ((f & QS_F_VERIFY) && v->h.n_tok > QS_MAX_VERIFY) return QS_PE_NTOK;
    size_t off = sizeof(qs_step);
    if (f & QS_F_SAMPLE) {
        if (len < off + sizeof(qs_sample_req)) return QS_PE_SHORT;
        memcpy(&v->req, buf + off, sizeof(qs_sample_req));
        off += sizeof(qs_sample_req);
        if (v->req.flags & ~QS_SF_KNOWN_STEP) return QS_PE_SAMPLE;
        if ((v->req.flags & QS_SF_JSON) && (f & QS_F_DRAFT)) return QS_PE_SAMPLE;   /* JSON mode never speculates */
        if (v->req.flags & QS_SF_BIAS_SET) {
            if (v->req.n_bias > QS_MAX_BIAS) return QS_PE_SAMPLE;
            const size_t nb = (size_t)v->req.n_bias * 4u;
            if (len < off + 2u * nb) return QS_PE_SHORT;
            v->bias_ids = buf + off; off += nb;
            v->bias_vals = buf + off; off += nb;
        } else if (v->req.n_bias != 0u) return QS_PE_SAMPLE;
        if (v->req.flags & QS_SF_JSON) {
            if (len < off + sizeof(qs_json_wire)) return QS_PE_SHORT;
            qs_json_wire jw;
            memcpy(&jw, buf + off, sizeof(jw));
            if (!qs_json_req_ok(&jw)) return QS_PE_SAMPLE;
            v->json = buf + off; off += sizeof(qs_json_wire);
        }
        if (f & QS_F_DRAFT) {
            if (len < off + sizeof(qs_spec_req)) return QS_PE_SHORT;
            memcpy(&v->spec, buf + off, sizeof(qs_spec_req));
            off += sizeof(qs_spec_req);
            if ((v->spec.flags & ~QS_SQ_TOKEN) != 0u || v->spec.draft_cap > QS_MAX_VERIFY) return QS_PE_SAMPLE;
            if ((v->spec.flags & QS_SQ_TOKEN) && v->h.n_tok != 0u) return QS_PE_SAMPLE;   /* a forced token: sample-only */
        }
    }
    const size_t tb = (size_t)v->h.n_tok * 4u;
    if (len < off + tb) return QS_PE_SHORT;
    v->toks = buf + off;
    off += tb;
    if (v->h.n_tok == 0u) return len == off ? 0 : QS_PE_SHORT;
    if (f & QS_F_POS3) {
        if (len < off + sizeof(qs_pos3_hdr)) return QS_PE_SHORT;
        memcpy(&v->pos3, buf + off, sizeof(qs_pos3_hdr));
        if (v->pos3.has_mpos > 1u || v->pos3.pad != 0u) return QS_PE_FLAGS;
        off += sizeof(qs_pos3_hdr);
        if (v->pos3.has_mpos) {
            const size_t mb = (size_t)v->h.n_tok * 3u * sizeof(uint32_t);
            if (len < off + mb) return QS_PE_SHORT;
            v->mpos = buf + off;
            off += mb;
        }
        v->has_pos3 = 1;
    }
    /* the boundary: the rest of the frame, a v2 FP32/FP16 message with no blocks that agrees with the STEP header */
    if (len - off < sizeof(p36_rpc_boundary_hdr)) return QS_PE_BOUNDARY;
    p36_rpc_boundary_hdr bh;
    memcpy(&bh, buf + off, sizeof(bh));
    const uint8_t want_dtype = (f & QS_F_HIDDEN_F16) ? P36_RPC_DTYPE_FP16 : P36_RPC_DTYPE_FP32;
    if (bh.magic != P36_RPC_MAGIC || p36_rpc_boundary_hdr_check(&bh) != 0 || bh.dtype != want_dtype ||
        bh.n_blocks != 0u || (bh.flags & P36_RPC_F_CLOVER))
        return QS_PE_BOUNDARY;
    if (p36_rpc_boundary_bytes_v2(&bh, QS_EMBD) != len - off) return QS_PE_BOUNDARY;
    v->prefill = (bh.flags & P36_RPC_F_PREFILL) != 0u;
    if (v->has_pos3 && v->pos3.has_mpos && !v->prefill) return QS_PE_BOUNDARY;
    if (p36_rpc_boundary_vec_rows(&bh) != v->h.n_tok) return QS_PE_BOUNDARY;
    if (!v->prefill && v->h.n_tok != 1u) return QS_PE_NTOK;                 /* one slot per STEP: decode = 1 row */
    if (((bh.flags & P36_RPC_F_VERIFY) != 0u) != ((f & QS_F_VERIFY) != 0u)) return QS_PE_BOUNDARY;   /* verify flag: wire == boundary */
    if ((f & QS_F_VERIFY) && !v->prefill) return QS_PE_BOUNDARY;
    p36_rpc_row_desc rd;
    memcpy(&rd, buf + off + sizeof(bh), sizeof(rd));
    if (rd.pos != v->h.pos0) return QS_PE_BOUNDARY;
    v->bnd = buf + off;
    v->bnd_bytes = len - off;
    return 0;
}

/* Write header, sample request (+ bias), the spec request (QS_F_DRAFT) and tokens to dst. Returns the offset where the
 * boundary message goes. */
static inline size_t qs_step_build_full(uint8_t *dst, const qs_step *h, const qs_sample_req *r, const int32_t *bias_ids,
                                        const float *bias_vals, const qs_json_wire *jw, const qs_spec_req *sq,
                                        const int32_t *toks) {
    size_t off = 0;
    memcpy(dst, h, sizeof(*h)); off += sizeof(*h);
    if (r) {
        memcpy(dst + off, r, sizeof(*r)); off += sizeof(*r);
        if ((r->flags & QS_SF_BIAS_SET) && r->n_bias && bias_ids && bias_vals) {
            memcpy(dst + off, bias_ids, (size_t)r->n_bias * 4u); off += (size_t)r->n_bias * 4u;
            memcpy(dst + off, bias_vals, (size_t)r->n_bias * 4u); off += (size_t)r->n_bias * 4u;
        }
        if ((r->flags & QS_SF_JSON) && jw) { memcpy(dst + off, jw, sizeof(*jw)); off += sizeof(*jw); }
        if (sq && (h->flags & QS_F_DRAFT)) { memcpy(dst + off, sq, sizeof(*sq)); off += sizeof(*sq); }
    }
    if (h->n_tok) { memcpy(dst + off, toks, (size_t)h->n_tok * 4u); off += (size_t)h->n_tok * 4u; }
    return off;
}
static inline size_t qs_step_build_spec(uint8_t *dst, const qs_step *h, const qs_sample_req *r, const int32_t *bias_ids,
                                        const float *bias_vals, const qs_spec_req *sq, const int32_t *toks) {
    return qs_step_build_full(dst, h, r, bias_ids, bias_vals, NULL, sq, toks);
}
static inline size_t qs_step_build(uint8_t *dst, const qs_step *h, const qs_sample_req *r, const int32_t *bias_ids,
                                   const float *bias_vals, const int32_t *toks) {
    return qs_step_build_full(dst, h, r, bias_ids, bias_vals, NULL, NULL, toks);
}

/* Body length of a STEP reply (after the qs_step echo) for the fixed-size kinds; NEED_HIDDEN replies a boundary message
 * (p36_rpc_boundary_bytes_v2 of its header). rows: n_tok with VERIFY, else 1. A sample step whose request carried
 * QS_SF_JSON replies qs_sample_res + qs_json_wire: qs_reply_body_len_j with json = 1. */
static inline size_t qs_reply_body_len(uint32_t flags, uint32_t n_tok, uint32_t n_vocab);
static inline size_t qs_reply_body_len_j(uint32_t flags, uint32_t n_tok, uint32_t n_vocab, int json) {
    const size_t b = qs_reply_body_len(flags, n_tok, n_vocab);
    return (json && (flags & QS_F_SAMPLE) && !(flags & QS_F_DRAFT)) ? b + sizeof(qs_json_wire) : b;
}
static inline size_t qs_reply_body_len(uint32_t flags, uint32_t n_tok, uint32_t n_vocab) {
    const size_t rows = (flags & QS_F_VERIFY) ? n_tok : 1u;
    if (flags & QS_F_DRAFT) return sizeof(qs_spec_res);
    if (flags & QS_F_SAMPLE) return sizeof(qs_sample_res);
    if (flags & QS_F_LOGITS_OUT) return rows * (size_t)n_vocab * sizeof(float);
    if (flags & QS_F_TOP2) return rows * 2u * sizeof(int32_t);
    return sizeof(int32_t);   /* ack (QS_F_LOGITS, plain step) */
}

/* ---- Pool batch: QS_STEP_BATCH ----
 * Layout: qs_bstep | n_rows x qs_brow | per row extra_len bytes [qs_sample_req | bias ids | bias vals] | n_rows x int32
 * tokens | boundary message (decode, n_rows rows, row r at rows[r].pos0). Flags are common to all rows. */
#define QS_BF_ALLOWED (QS_F_NEED_HIDDEN | QS_F_HIDDEN_F16 | QS_F_PRIO | QS_F_SAMPLE | QS_F_LOGITS | QS_F_LOGITS_OUT | QS_F_TOP2)
typedef struct {
    qs_sample_req req;             /* zero without QS_F_SAMPLE */
    const uint8_t *bias_ids;       /* n_bias int32 (memcpy out), NULL without QS_SF_BIAS_SET */
    const uint8_t *bias_vals;
} qs_brow_view;
typedef struct {
    qs_bstep h;
    qs_brow rows[QS_MAX_BATCH];
    qs_brow_view rv[QS_MAX_BATCH];
    const uint8_t *toks;           /* n_rows int32 */
    const uint8_t *bnd;            /* the boundary message */
    size_t bnd_bytes;
} qs_bstep_view;

/* last / parity as qs_step_parse. Returns 0 or a QS_PE_* code. */
static inline int qs_bstep_parse(const uint8_t *buf, size_t len, int last, int parity, qs_bstep_view *v) {
    memset(v, 0, sizeof(*v));
    if (len < sizeof(qs_bstep)) return QS_PE_SHORT;
    memcpy(&v->h, buf, sizeof(qs_bstep));
    if (v->h.magic != QS_BSTEP_MAGIC) return QS_PE_BATCH;
    const uint32_t n = v->h.n_rows, f = v->h.flags;
    if (n < 2u || n > QS_MAX_BATCH) return QS_PE_NTOK;
    if (f & ~QS_BF_ALLOWED) return QS_PE_FLAGS;
    const uint32_t head = f & QS_F_HEAD_MASK;
    if (head & (head - 1u)) return QS_PE_FLAGS;
    if (head && !last) return QS_PE_HEAD;
    if ((f & QS_F_NEED_HIDDEN) && last) return QS_PE_HEAD;
    if ((f & QS_F_LOGITS_OUT) && !parity) return QS_PE_PARITY;
    size_t off = sizeof(qs_bstep);
    if (len - off < (size_t)n * sizeof(qs_brow)) return QS_PE_SHORT;
    memcpy(v->rows, buf + off, (size_t)n * sizeof(qs_brow));
    off += (size_t)n * sizeof(qs_brow);
    for (uint32_t r = 0; r < n; r++) {
        if (v->rows[r].rflags & ~QS_BR_KNOWN) return QS_PE_BATCH;   /* reserved bits must be zero */
        if ((v->rows[r].rflags & QS_BR_MTP_FILL) && !last) return QS_PE_HEAD;   /* the MTP head is on the last stage */
        if (v->rows[r].slot >= QS_MAX_SLOTS) return QS_PE_BATCH;
        for (uint32_t q = 0; q < r; q++) if (v->rows[q].slot == v->rows[r].slot) return QS_PE_BATCH;
    }
    for (uint32_t r = 0; r < n; r++) {
        const size_t el = v->rows[r].extra_len;
        if (len - off < el) return QS_PE_SHORT;
        if (!(f & QS_F_SAMPLE)) {
            if (el != 0u) return QS_PE_SAMPLE;
            continue;
        }
        if (el < sizeof(qs_sample_req)) return QS_PE_SAMPLE;
        qs_brow_view *rv = &v->rv[r];
        memcpy(&rv->req, buf + off, sizeof(qs_sample_req));
        if (rv->req.flags & ~QS_SF_KNOWN_BATCH) return QS_PE_SAMPLE;   /* QS_SF_JSON rows run as single STEPs */
        if (rv->req.flags & QS_SF_BIAS_SET) {
            if (rv->req.n_bias > QS_MAX_BIAS) return QS_PE_SAMPLE;
            const size_t nb = (size_t)rv->req.n_bias * 4u;
            if (el != sizeof(qs_sample_req) + 2u * nb) return QS_PE_SAMPLE;
            rv->bias_ids = buf + off + sizeof(qs_sample_req);
            rv->bias_vals = rv->bias_ids + nb;
        } else if (rv->req.n_bias != 0u || el != sizeof(qs_sample_req)) return QS_PE_SAMPLE;
        off += el;
    }
    if (len - off < (size_t)n * 4u) return QS_PE_SHORT;
    v->toks = buf + off;
    off += (size_t)n * 4u;
    if (len - off < sizeof(p36_rpc_boundary_hdr)) return QS_PE_BOUNDARY;
    p36_rpc_boundary_hdr bh;
    memcpy(&bh, buf + off, sizeof(bh));
    const uint8_t want_dtype = (f & QS_F_HIDDEN_F16) ? P36_RPC_DTYPE_FP16 : P36_RPC_DTYPE_FP32;
    if (bh.magic != P36_RPC_MAGIC || p36_rpc_boundary_hdr_check(&bh) != 0 || bh.dtype != want_dtype ||
        bh.n_blocks != 0u || (bh.flags & (P36_RPC_F_CLOVER | P36_RPC_F_PREFILL | P36_RPC_F_VERIFY)))
        return QS_PE_BOUNDARY;
    if (p36_rpc_boundary_bytes_v2(&bh, QS_EMBD) != len - off) return QS_PE_BOUNDARY;
    if (bh.n_rows != n || bh.n_tok != n) return QS_PE_BOUNDARY;
    for (uint32_t r = 0; r < n; r++) {
        p36_rpc_row_desc rd;
        memcpy(&rd, buf + off + sizeof(bh) + (size_t)r * sizeof(rd), sizeof(rd));
        if (rd.pos != v->rows[r].pos0) return QS_PE_BOUNDARY;
    }
    v->bnd = buf + off;
    v->bnd_bytes = len - off;
    return 0;
}

/* Header, rows, extras (extras[r], rows[r].extra_len bytes; NULL rows with extra_len 0) and tokens to dst. Returns the
 * offset where the boundary message goes. */
static inline size_t qs_bstep_build(uint8_t *dst, const qs_bstep *h, const qs_brow *rows, const uint8_t *const *extras,
                                    const int32_t *toks) {
    size_t off = 0;
    memcpy(dst, h, sizeof(*h)); off += sizeof(*h);
    memcpy(dst + off, rows, (size_t)h->n_rows * sizeof(qs_brow)); off += (size_t)h->n_rows * sizeof(qs_brow);
    for (uint32_t r = 0; r < h->n_rows; r++) {
        if (rows[r].extra_len && extras && extras[r]) memcpy(dst + off, extras[r], rows[r].extra_len);
        off += rows[r].extra_len;
    }
    memcpy(dst + off, toks, (size_t)h->n_rows * 4u); off += (size_t)h->n_rows * 4u;
    return off;
}

/* Echo of a batch reply (header + rows) and its body length for the fixed-size kinds (NEED_HIDDEN: a boundary message). */
static inline size_t qs_bstep_echo_len(uint32_t n_rows) { return sizeof(qs_bstep) + (size_t)n_rows * sizeof(qs_brow); }
static inline size_t qs_breply_body_len(uint32_t flags, uint32_t n_rows, uint32_t n_vocab) {
    if (flags & QS_F_SAMPLE) return (size_t)n_rows * sizeof(qs_sample_res);
    if (flags & QS_F_LOGITS_OUT) return (size_t)n_rows * (size_t)n_vocab * sizeof(float);
    if (flags & QS_F_TOP2) return (size_t)n_rows * 2u * sizeof(int32_t);
    return sizeof(int32_t);   /* ack (QS_F_LOGITS, plain) */
}

/* Group size of the coordinator: R rows (to submit + continuous in flight) over S stages, at most cap
 * (<= QS_MAX_BATCH). 1 = no batch. */
static inline uint32_t qs_batch_group(uint32_t rows, uint32_t stages, uint32_t cap) {
    if (cap > QS_MAX_BATCH) cap = QS_MAX_BATCH;
    if (cap < 1u) cap = 1u;
    if (stages < 1u) stages = 1u;
    uint32_t g = (rows + stages - 1u) / stages;
    if (g < 1u) g = 1u;
    return g > cap ? cap : g;
}

/* Start of the penalty history inside the slot's tokens [0, pos): -1 when n_gen does not fit. */
static inline long qs_gen_start(uint32_t pos, uint32_t n_gen) { return n_gen <= pos ? (long)(pos - n_gen) : -1L; }

/* FNV-1a over a logit bias, for the coordinator's "already stored on the worker" check. */
static inline uint64_t qs_bias_hash(const int *ids, const float *vals, int n) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t *p;
    h ^= (uint64_t)(uint32_t)n; h *= 1099511628211ull;
    for (int i = 0; i < n; i++) {
        p = (const uint8_t *)&ids[i]; for (int k = 0; k < 4; k++) { h ^= p[k]; h *= 1099511628211ull; }
        p = (const uint8_t *)&vals[i]; for (int k = 0; k < 4; k++) { h ^= p[k]; h *= 1099511628211ull; }
    }
    return h;
}

#endif
