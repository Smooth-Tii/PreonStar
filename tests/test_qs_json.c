/* Unit test of response_format JSON mode with the head on the last stage (--qpool): the QS_SF_JSON STEP field, the
 * validator state on the wire (qs_json_wire), the refusals, the reply size, the QS_CAP_JSON bit, and the worker pick path
 * (qs_json_apply) against the single-node pick on the same fake logits, token by token through real frames.
 * Pure headers: no engine, no GPU. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../p36_qstage_proto.h"
#include "../p36_qstage_sample.h"

_Static_assert(sizeof(qs_json_wire) == 24, "qs_json_wire is 24 bytes on the wire");
_Static_assert(QS_SF_JSON == 8u && (QS_SF_JSON & (QS_SF_IGNORE_EOS | QS_SF_USE_BIAS | QS_SF_BIAS_SET)) == 0u, "QS_SF_JSON is its own bit");
_Static_assert(QS_CAP_JSON == 8u, "QS_CAP_JSON is CREATE caps bit 3 (bit 2 = QS_CAP_BATCH_MTP, reserved)");
_Static_assert((QS_CAP_JSON & (QS_CAP_MTP | QS_CAP_BATCH | 4u | 0xff00u)) == 0u, "QS_CAP_JSON shares no bit with the other capabilities");

static int fails, total;
#define CHECK(c, msg) do { total++; if (!(c)) { fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); fails++; } } while (0)

/* fake vocabulary (as tests/test_json_mode.c) */
static const char *VOC[] = {
    "```json", "{", "\n", "Sure", "\"a\"", ":", "1", "}", "<|im_end|>", "", " {", "}\n", "\"", "x", "tru", "e", "\\", "n",
    ",", " \"b\"", "[", "]", "null"
};
#define NV ((uint32_t)(sizeof(VOC) / sizeof(VOC[0])))
#define T_FENCE 0
#define T_OPEN 1
#define T_KEY 4
#define T_COLON 5
#define T_ONE 6
#define T_CLOSE 7
#define T_EOS 8
#define T_TRU 14
#define T_E 15

static char *fake_text(void *ctx, int t, size_t *len) {
    (void)ctx;
    if (t < 0 || (uint32_t)t >= NV || t == T_EOS) return NULL;   /* special tokens are never valid */
    *len = strlen(VOC[t]);
    return strdup(VOC[t]);
}

/* the twin of p36_session_json_pick over fixed logits: advances the state unless it returns EOS */
typedef struct { float lg[NV]; } fake_head;
static int fake_pick(void *ctx, int preferred, p36_json_state *st, int *how) {
    const fake_head *h = ctx;
    p36_json_state next = *st;
    int tok = p36_json_pick(h->lg, NV, preferred, st, fake_text, NULL, T_EOS, &next, how);
    if (tok != T_EOS) *st = next;
    return tok;
}

static uint8_t *buf;
static float *rows;

/* STEP + sample request (+ bias, + JSON state) + one decode token + a real one-row decode boundary */
static size_t frame(const qs_step *h, const qs_sample_req *r, const int32_t *bids, const float *bvals,
                    const qs_json_wire *jw, const int32_t *toks) {
    size_t off = qs_step_build_full(buf, h, r, bids, bvals, jw, NULL, toks);
    if (h->n_tok == 0u) return off;
    p36_rpc_boundary_hdr bh; memset(&bh, 0, sizeof(bh));
    bh.il = 20; bh.pass = -1; bh.n_rows = (uint8_t)h->n_tok; bh.n_tok = (uint16_t)h->n_tok;
    bh.dtype = P36_RPC_DTYPE_FP32; bh.flags = 0u;
    p36_rpc_row_desc rd[4];
    for (int i = 0; i < 4; i++) { rd[i].slot_id = (uint32_t)i; rd[i].pos = h->pos0 + (uint32_t)i; }
    for (size_t i = 0; i < (size_t)h->n_tok * QS_EMBD; i++) rows[i] = (float)i * 0.25f;
    size_t nb = 0;
    if (p36_rpc_boundary_pack(buf + off, (size_t)8 << 20, &nb, &bh, rd, rows, rows, h->n_tok * QS_EMBD, QS_EMBD) != 0) return 0;
    return off + nb;
}

static qs_sample_req req(uint32_t flags, uint32_t n_bias) {
    qs_sample_req r; memset(&r, 0, sizeof(r));
    r.temperature = 0.7f; r.top_p = 0.95f; r.top_k = 20; r.close_id = -1; r.flags = flags; r.n_bias = n_bias; r.rng = 77u;
    return r;
}

/* One token through the pool path: coordinator packs the state into a STEP, the worker parses it, runs qs_json_apply on
 * the sampler's token, packs the reply; the coordinator unpacks it. Returns the token, *st becomes the state after it. */
static int pool_select(const fake_head *hd, int sampled, int close_rank, p36_json_state *st, int *how, int *ok) {
    const int32_t tok[1] = { 3 };
    qs_sample_req r = req(QS_SF_JSON, 0u);
    qs_json_wire in; qs_json_pack(&in, st, 0);
    const qs_step h = { 2u, 10u, 1u, QS_F_SAMPLE | QS_F_PRIO };
    size_t len = frame(&h, &r, NULL, NULL, &in, tok);
    qs_step_view v;
    *ok = 0;
    if (!len || qs_step_parse(buf, len, 1, 0, &v) != 0 || !v.json) return -2;
    qs_json_wire win, wout;
    memcpy(&win, v.json, sizeof(win));
    const int t = qs_json_apply(v.req.flags, close_rank, &win, sampled, fake_pick, (void *)hd, &wout);
    if (t < 0) return -1;
    uint8_t reply[sizeof(qs_sample_res) + sizeof(qs_json_wire)];
    qs_sample_res res = { t, close_rank, 99u };
    memcpy(reply, &res, sizeof(res)); memcpy(reply + sizeof(res), &wout, sizeof(wout));
    if (sizeof(reply) != qs_reply_body_len_j(h.flags, h.n_tok, NV, 1)) return -3;
    qs_json_wire back; memcpy(&back, reply + sizeof(res), sizeof(back));
    if (close_rank > 0) { *how = 0; return t; }
    if (qs_json_unpack(st, &back) != 0) return -4;
    *how = back.how; *ok = 1;
    return t;
}

/* The same token through the single-node path (server_16 json_active): p36_json_pick on the logits, in place. */
static int local_select(const fake_head *hd, int sampled, p36_json_state *st, int *how) {
    return fake_pick((void *)hd, sampled, st, how);
}

int main(void) {
    buf = malloc((size_t)8 << 20);
    rows = malloc((size_t)4 * QS_EMBD * sizeof(float));
    if (!buf || !rows) return 1;

    /* ---- wire round trip of the validator state ---- */
    p36_json_state j; p36_json_init(&j);
    for (const char *p = "{\"a\":[1,{\"b\":tru"; *p; p++) CHECK(p36_json_feed(&j, (unsigned char)*p), "prefix feeds");
    CHECK(j.st == P36_JS_LIT && j.depth == 3, "state is inside a literal at depth 3");
    qs_json_wire w; qs_json_pack(&w, &j, 2);
    p36_json_state k;
    CHECK(qs_json_unpack(&k, &w) == 0 && w.how == 2, "unpack the packed state");
    CHECK(k.st == j.st && k.depth == j.depth && k.is_obj == j.is_obj && k.lit_pos == j.lit_pos && !strcmp(k.lit, "true"), "state round trip");
    CHECK(p36_json_feed(&k, 'e') && p36_json_feed(&k, '}') && p36_json_feed(&k, ']') && p36_json_feed(&k, '}') && p36_json_complete(&k),
          "the unpacked state keeps validating to the end");
    qs_json_wire bad = w; bad.st = (uint32_t)P36_JS_BAD;
    CHECK(qs_json_unpack(&k, &bad) != 0, "BAD state refused");
    bad = w; bad.depth = P36_JSON_MAX_DEPTH + 1;
    CHECK(qs_json_unpack(&k, &bad) != 0, "depth over the cap refused");
    bad = w; bad.lit_kind = 0;
    CHECK(qs_json_unpack(&k, &bad) != 0, "LIT state without a literal refused");
    bad = w; bad.lit_pos = bad.lit_len;
    CHECK(qs_json_unpack(&k, &bad) != 0, "literal position past its end refused");
    bad = w; bad.lit_kind = 9;
    CHECK(qs_json_unpack(&k, &bad) != 0, "unknown literal kind refused");
    bad = w; bad.pad0 = 1;
    CHECK(qs_json_unpack(&k, &bad) != 0, "reserved pad0 must be zero");
    bad = w; bad.pad1 = 1;
    CHECK(qs_json_unpack(&k, &bad) != 0, "reserved pad1 must be zero");

    /* ---- STEP frames ---- */
    const int32_t toks[1] = { 11 };
    {
        qs_sample_req r = req(QS_SF_JSON | QS_SF_USE_BIAS | QS_SF_BIAS_SET, 2u);
        const int32_t bid[2] = { 3, 4 }; const float bv[2] = { -1.0f, -2.0f };
        qs_json_wire in; qs_json_pack(&in, &j, 0);
        qs_step h = { 1u, 5u, 1u, QS_F_SAMPLE | QS_F_PRIO };
        size_t len = frame(&h, &r, bid, bv, &in, toks);
        qs_step_view v;
        CHECK(len && qs_step_parse(buf, len, 1, 0, &v) == 0, "a JSON sample step parses");
        qs_json_wire got; memcpy(&got, v.json, sizeof(got));
        CHECK(v.json == buf + sizeof(qs_step) + sizeof(qs_sample_req) + 16u, "the state sits right after the bias block");
        CHECK(v.toks == v.json + sizeof(qs_json_wire), "the tokens follow the state");
        CHECK(!memcmp(&got, &in, sizeof(in)), "the state round trips through the frame");
        int32_t t0; memcpy(&t0, v.toks, 4);
        CHECK(t0 == 11 && v.bnd != NULL, "token and boundary still parse after the state");
        CHECK(qs_step_parse(buf, len - 1u, 1, 0, &v) != 0, "one byte short is refused");
        CHECK(qs_step_parse(buf, len, 0, 0, &v) == QS_PE_HEAD, "a JSON sample on a non-last worker is refused");
        /* reserved bytes and a request-side how */
        qs_json_wire b2 = in; b2.pad1 = 7u;
        len = frame(&h, &r, bid, bv, &b2, toks);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_SAMPLE, "a state with pad1 (reserved) set is refused");
        b2 = in; b2.pad0 = 1u;
        len = frame(&h, &r, bid, bv, &b2, toks);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_SAMPLE, "a state with pad0 (reserved) set is refused");
        b2 = in; b2.str_is_key = 2u;
        len = frame(&h, &r, bid, bv, &b2, toks);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_SAMPLE, "a state with str_is_key > 1 is refused");
        b2 = in; b2.how = 1u;
        len = frame(&h, &r, bid, bv, &b2, toks);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_SAMPLE, "a request state with how != 0 is refused");
        b2 = in; b2.st = 200u;
        len = frame(&h, &r, bid, bv, &b2, toks);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_SAMPLE, "a corrupt request state is refused");
        /* sample-only step (n_tok 0) carries the state too */
        qs_step h0 = { 1u, 6u, 0u, QS_F_SAMPLE | QS_F_PRIO };
        len = frame(&h0, &r, bid, bv, &in, toks);   /* n_tok 0: no token written */
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == 0 && v.json && v.h.n_tok == 0u, "a sample-only JSON step parses");
        /* JSON never with DRAFT */
        qs_spec_req sq = { 8u, 0u, 0u, 0u };
        qs_step hd = { 1u, 6u, 0u, QS_F_SAMPLE | QS_F_DRAFT | QS_F_PRIO };
        len = qs_step_build_full(buf, &hd, &r, bid, bv, &in, &sq, toks);   /* n_tok 0: no token written */
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_SAMPLE, "QS_SF_JSON with QS_F_DRAFT is refused (JSON never speculates)");
    }
    {   /* without the flag the frame is exactly the old one */
        qs_sample_req r = req(0u, 0u);
        qs_step h = { 1u, 5u, 1u, QS_F_SAMPLE | QS_F_PRIO };
        uint8_t a[256], b[256];
        qs_json_wire in; p36_json_state z; p36_json_init(&z); qs_json_pack(&in, &z, 0);
        size_t na = qs_step_build(a, &h, &r, NULL, NULL, toks);
        size_t nb = qs_step_build_full(b, &h, &r, NULL, NULL, &in, NULL, toks);
        CHECK(na == nb && !memcmp(a, b, na), "unset: a state passed without the flag is not written");
        CHECK(na == sizeof(qs_step) + sizeof(qs_sample_req) + 4u, "unset: no extra bytes on the wire");
        size_t len = frame(&h, &r, NULL, NULL, NULL, toks);
        qs_step_view v;
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == 0 && v.json == NULL, "unset: parses, no state");
        CHECK(qs_reply_body_len_j(h.flags, 1u, NV, 0) == sizeof(qs_sample_res), "unset: reply is qs_sample_res");
    }
    CHECK(qs_reply_body_len_j(QS_F_SAMPLE, 1u, NV, 1) == sizeof(qs_sample_res) + sizeof(qs_json_wire), "JSON reply adds the state");
    CHECK(qs_reply_body_len_j(QS_F_LOGITS, 1u, NV, 1) == sizeof(int32_t), "no sample, no state in the reply");
    CHECK(qs_reply_body_len_j(QS_F_SAMPLE | QS_F_DRAFT, 1u, NV, 1) == sizeof(qs_spec_res), "a DRAFT reply never carries a state");
    CHECK(qs_caps_json(QS_CAP_JSON) && !qs_caps_json(QS_CAP_MTP | QS_CAP_BATCH | (4u << 8)), "QS_CAP_JSON reads only its bit");
    CHECK(!qs_caps_json(0u), "an older worker (caps 0) does not serve JSON mode");
    CHECK(!qs_caps_json(4u), "QS_CAP_BATCH_MTP (bit 2, reserved) does not read as JSON mode");
    CHECK(qs_caps_mtp(QS_CAP_MTP | QS_CAP_JSON | (4u << 8)) && qs_caps_batch(QS_CAP_BATCH | QS_CAP_JSON), "QS_CAP_JSON leaves the MTP / batch bits readable");

    /* ---- pool pick == single-node pick, token by token ----
     * A scripted "sampler" that keeps proposing bad tokens: a fence first, chatter, an EOS inside a literal. Each step
     * runs the local pick on a copy of the state and the pool path on another, on the same logits. */
    {
        struct { int sampled, best, second; } script[] = {
            { T_FENCE, T_FENCE, T_OPEN },   /* fence rejected: '{' from the top 64 */
            { 3, 3, T_KEY },                /* "Sure" inside the object: the key */
            { T_COLON, T_COLON, -1 },
            { T_TRU, T_TRU, -1 },           /* "tru" */
            { T_EOS, T_EOS, T_E },          /* EOS inside the literal: 'e' */
            { 18, 18, -1 },                 /* "," */
            { 19, 19, -1 },                 /* " \"b\"" */
            { T_COLON, T_COLON, -1 },
            { 20, 20, -1 },                 /* "[" */
            { 22, 22, -1 },                 /* "null" */
            { T_CLOSE, T_CLOSE, 21 },       /* '}' rejected inside the array: ']' */
            { T_CLOSE, T_CLOSE, -1 },       /* the top-level close: complete */
            { T_OPEN, T_OPEN, 2 },          /* after the close only whitespace */
        };
        p36_json_state sl, sp; p36_json_init(&sl); p36_json_init(&sp);
        int same = 1, srv_same = 1, n = (int)(sizeof(script) / sizeof(script[0]));
        p36_json_state saved[16]; int saved_tok[16];
        for (int i = 0; i < n; i++) {
            fake_head hd;
            for (uint32_t q = 0; q < NV; q++) hd.lg[q] = -(float)q;
            hd.lg[script[i].best] = 10.0f;
            if (script[i].second >= 0) hd.lg[script[i].second] = 9.0f;
            int hl = -1, hp = -1, ok = 0;
            saved[i] = sp;
            const p36_json_state before = sp;
            const int tl = local_select(&hd, script[i].sampled, &sl, &hl);
            const int tp = pool_select(&hd, script[i].sampled, 0, &sp, &hp, &ok);
            saved_tok[i] = tp;
            /* the server owns the state: its own advance over the returned token's text equals the worker's state */
            if (tp >= 0 && tp != T_EOS) {
                p36_json_state mine;
                if (!p36_json_try(&before, VOC[tp], strlen(VOC[tp]), &mine) || mine.st != sp.st || mine.depth != sp.depth ||
                    mine.is_obj != sp.is_obj || mine.lit_pos != sp.lit_pos || mine.uni_left != sp.uni_left) srv_same = 0;
            }
            if (tl != tp || hl != hp || !ok || memcmp(&sl.st, &sp.st, sizeof(sl.st)) || sl.depth != sp.depth ||
                sl.is_obj != sp.is_obj || sl.lit_pos != sp.lit_pos || (sl.lit != NULL) != (sp.lit != NULL) ||
                (sl.lit && strcmp(sl.lit, sp.lit))) {
                fprintf(stderr, "  step %d: local %d how %d, pool %d how %d ok %d\n", i, tl, hl, tp, hp, ok);
                same = 0;
            }
            if (i == 11) CHECK(p36_json_complete(&sp), "the scripted object completes on the pool path");
        }
        CHECK(same, "pool pick == single-node pick on every scripted token (token, how, state)");
        CHECK(srv_same, "the server's own advance over each returned token == the worker's returned state");
        /* Stateless worker: after a rollback (or a worker restart) the server resends an OLDER state. Replaying the script
         * from step 3 with the saved states gives the same tokens: the worker carries nothing from the later steps. */
        int replay_ok = 1;
        for (int i = 3; i < n; i++) {
            fake_head hd;
            for (uint32_t q = 0; q < NV; q++) hd.lg[q] = -(float)q;
            hd.lg[script[i].best] = 10.0f;
            if (script[i].second >= 0) hd.lg[script[i].second] = 9.0f;
            p36_json_state st = saved[i];
            int hp = -1, ok = 0;
            if (pool_select(&hd, script[i].sampled, 0, &st, &hp, &ok) != saved_tok[i] || !ok) replay_ok = 0;
        }
        CHECK(replay_ok, "replay from an older state (rollback / reconnect) gives the same tokens: the worker is stateless");
    }
    /* no token continues the object: both paths end with EOS, how 3, the state unchanged (the server reports "error") */
    {
        fake_head hd;
        for (uint32_t q = 0; q < NV; q++) hd.lg[q] = -(float)q;
        p36_json_state sl, sp; p36_json_init(&sl);
        for (const char *p = "{\"a\":nul"; *p; p++) p36_json_feed(&sl, (unsigned char)*p);
        sp = sl;
        int hl = -1, hp = -1, ok = 0;
        const int tl = local_select(&hd, T_EOS, &sl, &hl);
        const int tp = pool_select(&hd, T_EOS, 0, &sp, &hp, &ok);
        CHECK(tl == T_EOS && tp == T_EOS && hl == 3 && hp == 3 && ok, "nothing valid (\"nul\" needs 'l', no such token): EOS, how 3 on both");
        CHECK(!p36_json_complete(&sp) && sp.st == P36_JS_LIT && sp.lit_pos == 3, "the state is unchanged: the object is truncated");
    }
    /* a think-close rank on the last stage: the token passes untouched, the state does not move */
    {
        fake_head hd;
        for (uint32_t q = 0; q < NV; q++) hd.lg[q] = -(float)q;
        p36_json_state st; p36_json_init(&st);
        qs_json_wire in, out; qs_json_pack(&in, &st, 0);
        CHECK(qs_json_apply(QS_SF_JSON, 2, &in, 99, fake_pick, &hd, &out) == 99 && !memcmp(&in, &out, sizeof(in)),
              "a think-close rank is never constrained, the state is echoed");
        CHECK(qs_json_apply(0u, 0, NULL, T_FENCE, fake_pick, &hd, &out) == T_FENCE, "unset: the worker is a no-op");
        CHECK(qs_json_apply(QS_SF_JSON, 0, NULL, T_FENCE, fake_pick, &hd, &out) == -1, "the flag without a state is refused");
        qs_json_wire corrupt = in; corrupt.st = 200u;
        CHECK(qs_json_apply(QS_SF_JSON, 0, &corrupt, T_FENCE, fake_pick, &hd, &out) == -1, "a corrupt state is refused");
    }

    free(buf); free(rows);
    if (fails) { fprintf(stderr, "test_qs_json: %d of %d failed\n", fails, total); return 1; }
    printf("test_qs_json: %d/%d ok\n", total, total);
    return 0;
}
