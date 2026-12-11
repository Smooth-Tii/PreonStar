/* Sampling on the last stage and the STEP frame code of the Qwen4 BCQ stage wire. Pure header, unit test
 * tests/test_qs_sample.c. Ported from an earlier p36_qstage_sample.h (protocol v3, head on the last stage)
 * without the JSON mode (the stage wire carries no JSON state: QS_SF_JSON is refused) and with the hidden
 * state replaced by a p36_rpc_boundary message. The pooled MTP structs (qs_spec_req / qs_spec_res) are here too. */
#ifndef P36_QSTAGE_SAMPLE_H
#define P36_QSTAGE_SAMPLE_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifndef QS_STEP
#error "include p36_qstage_proto.h first"
#endif

/* ---- sampling request (earlier protocol v3, without the JSON mode: no JSON state on the stage wire) ---- */
#define QS_MAX_BIAS 1536u
#define QS_SF_IGNORE_EOS 1u        /* an EOS sample is replaced by the penalized argmax without EOS */
#define QS_SF_USE_BIAS 2u          /* apply the slot's stored logit bias */
#define QS_SF_BIAS_SET 4u          /* the frame carries n_bias pairs: store them for the slot */
#define QS_SF_JSON 8u              /* RESERVED (JSON mode): refused here */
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
    QS_PE_PARITY = -7       /* QS_F_LOGITS_OUT without --parity */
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
    default: return "ok";
    }
}

typedef struct {
    qs_step h;
    qs_sample_req req;             /* zero without QS_F_SAMPLE */
    qs_spec_req spec;              /* zero without QS_F_DRAFT */
    const uint8_t *bias_ids;       /* n_bias int32 (copy out with memcpy), NULL without QS_SF_BIAS_SET */
    const uint8_t *bias_vals;
    const uint8_t *toks;           /* n_tok int32 */
    const uint8_t *bnd;            /* the boundary message (n_tok > 0), NULL for a sample-only step */
    size_t bnd_bytes;
    int prefill;                   /* boundary carries P36_RPC_F_PREFILL: stage_prefill_f, else stage_run_f */
} qs_step_view;

/* Layout: qs_step | [qs_sample_req | bias ids | bias vals] | tokens (n_tok x int32) | boundary message.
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
    if (v->h.n_tok == 0u && (f & (QS_F_VERIFY | QS_F_NEED_HIDDEN | QS_F_MTP_FILL))) return QS_PE_NTOK;
    if ((f & QS_F_VERIFY) && v->h.n_tok > QS_MAX_VERIFY) return QS_PE_NTOK;
    size_t off = sizeof(qs_step);
    if (f & QS_F_SAMPLE) {
        if (len < off + sizeof(qs_sample_req)) return QS_PE_SHORT;
        memcpy(&v->req, buf + off, sizeof(qs_sample_req));
        off += sizeof(qs_sample_req);
        if (v->req.flags & ~(QS_SF_IGNORE_EOS | QS_SF_USE_BIAS | QS_SF_BIAS_SET)) return QS_PE_SAMPLE;
        if (v->req.flags & QS_SF_BIAS_SET) {
            if (v->req.n_bias > QS_MAX_BIAS) return QS_PE_SAMPLE;
            const size_t nb = (size_t)v->req.n_bias * 4u;
            if (len < off + 2u * nb) return QS_PE_SHORT;
            v->bias_ids = buf + off; off += nb;
            v->bias_vals = buf + off; off += nb;
        } else if (v->req.n_bias != 0u) return QS_PE_SAMPLE;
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
    /* the boundary: the rest of the frame, a v2 FP32 message with no blocks that agrees with the STEP header */
    if (len - off < sizeof(p36_rpc_boundary_hdr)) return QS_PE_BOUNDARY;
    p36_rpc_boundary_hdr bh;
    memcpy(&bh, buf + off, sizeof(bh));
    if (bh.magic != P36_RPC_MAGIC || p36_rpc_boundary_hdr_check(&bh) != 0 || bh.dtype != P36_RPC_DTYPE_FP32 ||
        bh.n_blocks != 0u || (bh.flags & P36_RPC_F_CLOVER))
        return QS_PE_BOUNDARY;
    if (p36_rpc_boundary_bytes_v2(&bh, QS_EMBD) != len - off) return QS_PE_BOUNDARY;
    v->prefill = (bh.flags & P36_RPC_F_PREFILL) != 0u;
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
static inline size_t qs_step_build_spec(uint8_t *dst, const qs_step *h, const qs_sample_req *r, const int32_t *bias_ids,
                                        const float *bias_vals, const qs_spec_req *sq, const int32_t *toks) {
    size_t off = 0;
    memcpy(dst, h, sizeof(*h)); off += sizeof(*h);
    if (r) {
        memcpy(dst + off, r, sizeof(*r)); off += sizeof(*r);
        if ((r->flags & QS_SF_BIAS_SET) && r->n_bias && bias_ids && bias_vals) {
            memcpy(dst + off, bias_ids, (size_t)r->n_bias * 4u); off += (size_t)r->n_bias * 4u;
            memcpy(dst + off, bias_vals, (size_t)r->n_bias * 4u); off += (size_t)r->n_bias * 4u;
        }
        if (sq && (h->flags & QS_F_DRAFT)) { memcpy(dst + off, sq, sizeof(*sq)); off += sizeof(*sq); }
    }
    if (h->n_tok) { memcpy(dst + off, toks, (size_t)h->n_tok * 4u); off += (size_t)h->n_tok * 4u; }
    return off;
}
static inline size_t qs_step_build(uint8_t *dst, const qs_step *h, const qs_sample_req *r, const int32_t *bias_ids,
                                   const float *bias_vals, const int32_t *toks) {
    return qs_step_build_spec(dst, h, r, bias_ids, bias_vals, NULL, toks);
}

/* Body length of a STEP reply (after the qs_step echo) for the fixed-size kinds; NEED_HIDDEN replies a boundary message
 * (p36_rpc_boundary_bytes_v2 of its header). rows: n_tok with VERIFY, else 1. */
static inline size_t qs_reply_body_len(uint32_t flags, uint32_t n_tok, uint32_t n_vocab) {
    const size_t rows = (flags & QS_F_VERIFY) ? n_tok : 1u;
    if (flags & QS_F_DRAFT) return sizeof(qs_spec_res);
    if (flags & QS_F_SAMPLE) return sizeof(qs_sample_res);
    if (flags & QS_F_LOGITS_OUT) return rows * (size_t)n_vocab * sizeof(float);
    if (flags & QS_F_TOP2) return rows * 2u * sizeof(int32_t);
    return sizeof(int32_t);   /* ack (QS_F_LOGITS, plain step) */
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
