/* Unit test of the Qwen4 stage wire frame code (p36_qstage_proto.h + p36_qstage_sample.h): STEP build/parse
 * round trip with a real p36_rpc_boundary message, the refusals (reserved flags, vision, fp16, verify flag on the wire vs
 * the boundary, head flags on the wrong stage, parity), reply sizes, ids, the penalty-history window and the bias hash.
 * Ported from an earlier tests/test_qs_sample.c, JSON parts dropped. */
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>
#include "../src/p36_qstage_proto.h"
#include "../src/p36_qstage_sample.h"
#include "../src/p36_qstage_pick.h"

_Static_assert(QS_PICK_STEP == QS_STEP && QS_PICK_F_PRIO == QS_F_PRIO, "pick constants follow the protocol");

static int fails;
#define CHECK(c, msg) do { if (!(c)) { fprintf(stderr, "FAIL: %s\n", msg); fails++; } } while (0)

static uint8_t *buf;
static float *rows;

static qs_sample_req req(uint32_t flags, uint32_t n_bias) {
    qs_sample_req r; memset(&r, 0, sizeof(r));
    r.temperature = 0.7f; r.top_p = 0.95f; r.min_p = 0.05f; r.repeat = 1.1f; r.top_k = 20;
    r.close_id = 7; r.close_limit = 3; r.n_gen = 5; r.flags = flags; r.n_bias = n_bias; r.rng = 0x0123456789abcdefull;
    return r;
}

/* STEP header (+ request) + tokens + a boundary of n_tok rows at pos0. bflags: P36_RPC_F_* of the boundary. */
static const qs_spec_req *g_sq;   /* the spec request written after the sample request of a QS_F_DRAFT step */
static size_t frame(const qs_step *h, const qs_sample_req *r, const int32_t *bids, const float *bvals, const int32_t *toks,
                    uint32_t bflags, uint32_t bpos) {
    size_t off = qs_step_build_spec(buf, h, r, bids, bvals, g_sq, toks);
    if (h->n_tok == 0u) return off;
    p36_rpc_boundary_hdr bh; memset(&bh, 0, sizeof(bh));
    const int prefill = (bflags & P36_RPC_F_PREFILL) != 0u;
    bh.il = 20; bh.pass = -1; bh.n_rows = prefill ? 1u : (uint8_t)h->n_tok; bh.n_tok = (uint16_t)h->n_tok;
    bh.dtype = P36_RPC_DTYPE_FP32; bh.flags = bflags;
    p36_rpc_row_desc rd[4];
    for (int i = 0; i < 4; i++) { rd[i].slot_id = (uint32_t)i; rd[i].pos = bpos + (prefill ? 0u : (uint32_t)i); }
    for (size_t i = 0; i < (size_t)h->n_tok * QS_EMBD; i++) rows[i] = (float)i * 0.25f;
    size_t nb = 0;
    if (p36_rpc_boundary_pack(buf + off, (size_t)64 << 20, &nb, &bh, rd, rows, rows, h->n_tok * QS_EMBD, QS_EMBD) != 0) return 0;
    return off + nb;
}

int main(void) {
    buf = malloc((size_t)72 << 20);
    rows = malloc((size_t)QS_MAX_CHUNK * QS_EMBD * sizeof(float));
    if (!buf || !rows) return 1;
    const int32_t toks[4] = { 11, 12, 13, 14 };
    const int32_t bids[3] = { 5, 6, 9 };
    const float bvals[3] = { -100.0f, 2.5f, 0.25f };

    /* decode step with a sample request and a bias, on the last stage */
    {
        qs_step h = { 3u, 40u, 1u, QS_F_SAMPLE | QS_F_PRIO };
        qs_sample_req r = req(QS_SF_USE_BIAS | QS_SF_BIAS_SET | QS_SF_IGNORE_EOS, 3u);
        size_t len = frame(&h, &r, bids, bvals, toks, 0u, 40u);
        qs_step_view v;
        CHECK(len > 0 && qs_step_parse(buf, len, 1, 0, &v) == 0, "decode sample step parses");
        CHECK(v.h.slot == 3u && v.h.pos0 == 40u && !v.prefill, "header round trip, decode boundary");
        CHECK(v.req.rng == r.rng && v.req.n_gen == 5u && v.req.close_id == 7, "request round trip");
        int32_t id; float val; memcpy(&id, v.bias_ids + 8, 4); memcpy(&val, v.bias_vals + 4, 4);
        CHECK(id == 9 && val == 2.5f, "bias round trip");
        CHECK(v.bnd_bytes == p36_rpc_boundary_bytes(1u, 0u, QS_EMBD, P36_RPC_DTYPE_FP32), "decode boundary is one 32 KiB row");
        p36_rpc_boundary_hdr oh; p36_rpc_row_desc ord[4];
        CHECK(p36_rpc_boundary_unpack_cap(v.bnd, v.bnd_bytes, &oh, ord, 4u, rows, QS_EMBD, rows, 0, 0, QS_EMBD) == 0 &&
              rows[QS_EMBD - 1] == (float)(QS_EMBD - 1) * 0.25f, "boundary unpacks with the stage API's checks");
        CHECK(qs_step_parse(buf, len - 1u, 1, 0, &v) != 0, "one byte short is refused");
        CHECK(qs_step_parse(buf, len, 0, 0, &v) == QS_PE_HEAD, "sample on a non-last worker is refused");
    }
    /* prefill chunk, no head: plain ack; on a middle stage with NEED_HIDDEN */
    {
        qs_step h = { 0u, 0u, 4u, 0u };
        size_t len = frame(&h, NULL, NULL, NULL, toks, P36_RPC_F_PREFILL, 0u);
        qs_step_view v;
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == 0 && v.prefill && v.h.n_tok == 4u, "prefill chunk parses");
        int32_t t3; memcpy(&t3, v.toks + 12, 4);
        CHECK(t3 == 14, "tokens round trip");
        h.flags = QS_F_NEED_HIDDEN;
        len = frame(&h, NULL, NULL, NULL, toks, P36_RPC_F_PREFILL, 0u);
        CHECK(qs_step_parse(buf, len, 0, 0, &v) == 0, "NEED_HIDDEN on a middle stage parses");
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_HEAD, "NEED_HIDDEN on the last stage is refused");
        h.flags = 0u;
        len = frame(&h, NULL, NULL, NULL, toks, P36_RPC_F_PREFILL, 7u);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_BOUNDARY, "boundary position != pos0 is refused");
        len = frame(&h, NULL, NULL, NULL, toks, 0u, 0u);   /* 4 decode rows in one STEP */
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_NTOK, "a decode STEP carries one row (one slot)");
    }
    /* the verify flag on the wire must agree with the boundary */
    {
        qs_step h = { 1u, 100u, 4u, QS_F_VERIFY | QS_F_LOGITS_OUT | QS_F_PRIO };
        size_t len = frame(&h, NULL, NULL, NULL, toks, P36_RPC_F_PREFILL | P36_RPC_F_VERIFY, 100u);
        qs_step_view v;
        CHECK(qs_step_parse(buf, len, 1, 1, &v) == 0, "verify step with LOGITS_OUT parses with --parity");
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_PARITY, "LOGITS_OUT without --parity is refused");
        CHECK(qs_reply_body_len(h.flags, 4u, 1000u) == 4u * 1000u * 4u, "verify LOGITS_OUT replies every row");
        h.flags = QS_F_VERIFY | QS_F_TOP2;
        len = frame(&h, NULL, NULL, NULL, toks, P36_RPC_F_PREFILL, 100u);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_BOUNDARY, "QS_F_VERIFY with a non-verify boundary is refused");
        h.flags = QS_F_TOP2;
        len = frame(&h, NULL, NULL, NULL, toks, P36_RPC_F_PREFILL | P36_RPC_F_VERIFY, 100u);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_BOUNDARY, "a verify boundary without QS_F_VERIFY is refused");
        h.flags = QS_F_VERIFY | QS_F_SAMPLE;
        qs_sample_req r = req(0u, 0u);
        len = frame(&h, &r, NULL, NULL, toks, P36_RPC_F_PREFILL | P36_RPC_F_VERIFY, 100u);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_FLAGS, "VERIFY with SAMPLE is refused in v5");
        int32_t many[17] = {0};
        h.flags = QS_F_VERIFY; h.n_tok = 17u;
        len = frame(&h, NULL, NULL, NULL, many, P36_RPC_F_PREFILL | P36_RPC_F_VERIFY, 100u);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_NTOK, "a verify above 16 rows is refused");
    }
    /* sample-only step: no rows, no boundary */
    {
        qs_step h = { 1u, 99u, 0u, QS_F_SAMPLE | QS_F_PRIO };
        qs_sample_req r = req(QS_SF_USE_BIAS, 0u);
        size_t len = frame(&h, &r, NULL, NULL, NULL, 0u, 0u);
        qs_step_view v;
        CHECK(len == sizeof(qs_step) + sizeof(qs_sample_req), "sample-only length");
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == 0 && v.h.n_tok == 0u && !v.bnd, "sample-only parses");
        h.flags = QS_F_LOGITS;
        memcpy(buf, &h, sizeof(h));
        CHECK(qs_step_parse(buf, sizeof(qs_step), 1, 0, &v) == QS_PE_NTOK, "an empty step without SAMPLE is refused");
    }
    /* reserved and conflicting flags */
    {
        const uint32_t reserved[2] = { QS_F_DRAFT, 1u << 20 };
        for (int i = 0; i < 2; i++) {
            qs_step h = { 0u, 0u, 1u, reserved[i] };
            size_t len = frame(&h, NULL, NULL, NULL, toks, P36_RPC_F_PREFILL, 0u);
            qs_step_view v;
            CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_FLAGS, "a reserved STEP flag is refused");
        }
        /* QS_F_HIDDEN_F16: cap bit, FP16 boundary round-trip, and strict dtype agreement */
        CHECK(qs_caps_hidden_f16(QS_CAP_HIDDEN_F16) && !qs_caps_hidden_f16(0u), "QS_CAP_HIDDEN_F16 bit");
        {
            qs_step h = { 0u, 12u, 2u, QS_F_HIDDEN_F16 | QS_F_LOGITS };
            qs_step_view v;
            size_t off = qs_step_build(buf, &h, NULL, NULL, NULL, toks);
            p36_rpc_boundary_hdr bh;
            memset(&bh, 0, sizeof(bh));
            bh.magic = P36_RPC_MAGIC; bh.il = 20u; bh.pass = -1; bh.n_rows = 1u; bh.n_tok = 2u;
            bh.dtype = P36_RPC_DTYPE_FP16; bh.flags = P36_RPC_F_PREFILL;
            p36_rpc_row_desc rd = { 0u, 12u };
            memcpy(buf + off, &bh, sizeof(bh));
            memcpy(buf + off + sizeof(bh), &rd, sizeof(rd));
            const size_t f16_bnd = p36_rpc_boundary_bytes_v2(&bh, QS_EMBD);
            memset(buf + off + sizeof(bh) + sizeof(rd), 0, (size_t)2u * QS_EMBD * sizeof(uint16_t));
            CHECK(qs_step_parse(buf, off + f16_bnd, 1, 0, &v) == 0 && v.bnd_bytes == f16_bnd,
                  "QS_F_HIDDEN_F16 with FP16 boundary parses");
            /* flag without FP16 dtype or FP16 dtype without flag must be refused */
            h.flags = QS_F_LOGITS;
            memcpy(buf, &h, sizeof(h));
            CHECK(qs_step_parse(buf, off + f16_bnd, 1, 0, &v) == QS_PE_BOUNDARY,
                  "FP16 boundary without QS_F_HIDDEN_F16 is refused");
            h.flags = QS_F_HIDDEN_F16 | QS_F_LOGITS;
            size_t f32_len = frame(&h, NULL, NULL, NULL, toks, P36_RPC_F_PREFILL, 0u);
            CHECK(qs_step_parse(buf, f32_len, 1, 0, &v) == QS_PE_BOUNDARY,
                  "QS_F_HIDDEN_F16 with FP32 boundary is refused");
            /* sample-only step with QS_F_HIDDEN_F16 refused */
            qs_step h0 = { 0u, 12u, 0u, QS_F_SAMPLE | QS_F_HIDDEN_F16 };
            qs_sample_req r0 = req(0u, 0u);
            size_t l0 = frame(&h0, &r0, NULL, NULL, NULL, 0u, 0u);
            CHECK(qs_step_parse(buf, l0, 1, 0, &v) == QS_PE_NTOK, "sample-only with QS_F_HIDDEN_F16 is refused");
        }
        qs_step h = { 0u, 0u, 1u, QS_F_LOGITS | QS_F_TOP2 };
        size_t len = frame(&h, NULL, NULL, NULL, toks, P36_RPC_F_PREFILL, 0u);
        qs_step_view v;
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_FLAGS, "two head reply kinds are refused");
        h.flags = 0u;
        len = frame(&h, NULL, NULL, NULL, toks, P36_RPC_F_PREFILL | P36_RPC_F_CLOVER, 0u);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_BOUNDARY, "a clover boundary is refused in v5");
        h.flags = QS_F_SAMPLE;
        qs_sample_req r = req(QS_SF_JSON, 0u);
        len = frame(&h, &r, NULL, NULL, toks, P36_RPC_F_PREFILL, 0u);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) != 0, "QS_SF_JSON without its qs_json_wire is refused (tests/test_qs_json.c)");
        r = req(0u, 2u);
        len = frame(&h, &r, NULL, NULL, toks, P36_RPC_F_PREFILL, 0u);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_SAMPLE, "n_bias without QS_SF_BIAS_SET is refused");
        r = req(QS_SF_BIAS_SET, QS_MAX_BIAS + 1u);
        memcpy(buf + sizeof(qs_step), &r, sizeof(r));
        CHECK(qs_step_parse(buf, sizeof(qs_step) + sizeof(r) + (QS_MAX_BIAS + 1u) * 8u, 1, 0, &v) == QS_PE_SAMPLE,
              "a bias over QS_MAX_BIAS is refused");
    }
    /* reply sizes, ids, HELLO */
    CHECK(qs_reply_body_len(QS_F_SAMPLE, 1u, 1000u) == sizeof(qs_sample_res), "sample reply");
    CHECK(qs_reply_body_len(QS_F_TOP2, 1u, 1000u) == 8u, "top2 reply");
    CHECK(qs_reply_body_len(QS_F_LOGITS, 1u, 1000u) == 4u && qs_reply_body_len(0u, 4u, 1000u) == 4u, "ack replies");
    CHECK(qs_msg_id_known(QS_SPEC_ABORT) && qs_msg_id_served(QS_SPEC_ABORT) &&
          qs_msg_id_known(QS_SAVE_STAGE_RAM) && qs_msg_id_served(QS_SAVE_STAGE_RAM) &&
          qs_caps_ram_ckpt(QS_CAP_RAM_CKPT) && !qs_caps_ram_ckpt(0u) &&
          !qs_msg_id_served(QS_VENC) && qs_msg_id_served(QS_HELLO_EXT) && qs_msg_id_served(QS_SPEC_COMMIT), "served ids");
    /* pooled MTP frames (QS_F_DRAFT, qs_spec_req / qs_spec_res, capability bits in qs_create_res.pad) */
    {
        const qs_spec_req sq = { 37u, 0u, 0u, 0u };
        g_sq = &sq;
        qs_step_view v;
        qs_step h = { 2u, 50u, 0u, QS_F_SAMPLE | QS_F_DRAFT | QS_F_PRIO };   /* spec start: sample-only + draft */
        qs_sample_req r = req(QS_SF_USE_BIAS | QS_SF_BIAS_SET, 3u);
        size_t len = frame(&h, &r, bids, bvals, NULL, 0u, 0u);
        CHECK(len == sizeof(qs_step) + sizeof(r) + 3u * 8u + sizeof(qs_spec_req), "draft sample-only length (request, bias, spec)");
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == 0 && v.spec.budget == 37u && v.req.n_bias == 3u, "draft sample-only parses");
        CHECK(qs_step_parse(buf, len - 1u, 1, 0, &v) == QS_PE_SHORT, "a truncated spec request is refused");
        CHECK(qs_step_parse(buf, len, 0, 0, &v) == QS_PE_HEAD, "DRAFT on a non-last worker is refused");
        h.n_tok = 1u; h.flags |= QS_F_MTP_FILL;                               /* plain 1-row spec step */
        len = frame(&h, &r, bids, bvals, toks, 0u, 50u);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == 0 && v.spec.budget == 37u && !v.prefill, "draft plain decode step parses");
        h.n_tok = 4u; h.flags |= QS_F_VERIFY;                                 /* spec cycle */
        len = frame(&h, &r, bids, bvals, toks, P36_RPC_F_PREFILL | P36_RPC_F_VERIFY, 50u);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == 0 && v.h.n_tok == 4u && v.prefill, "VERIFY | SAMPLE | DRAFT parses");
        h.n_tok = 1u;
        len = frame(&h, &r, bids, bvals, toks, P36_RPC_F_PREFILL | P36_RPC_F_VERIFY, 50u);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_NTOK, "a 1-row spec verify is refused");
        h.n_tok = 4u; h.flags = QS_F_VERIFY | QS_F_DRAFT;                      /* DRAFT without SAMPLE */
        len = frame(&h, NULL, NULL, NULL, toks, P36_RPC_F_PREFILL | P36_RPC_F_VERIFY, 50u);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_FLAGS, "DRAFT without SAMPLE is refused");
        const qs_spec_req bad = { 5u, 0u, 2u, 0u };
        g_sq = &bad;
        h.n_tok = 0u; h.flags = QS_F_SAMPLE | QS_F_DRAFT;
        r = req(0u, 0u);
        len = frame(&h, &r, NULL, NULL, NULL, 0u, 0u);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_SAMPLE, "unknown spec request flags are refused");
        g_sq = NULL;
        CHECK(qs_reply_body_len(QS_F_SAMPLE | QS_F_DRAFT, 0u, 1000u) == sizeof(qs_spec_res) &&
              qs_reply_body_len(QS_F_VERIFY | QS_F_SAMPLE | QS_F_DRAFT, 4u, 1000u) == 128u, "spec replies are one qs_spec_res");
        /* forced token (redraft): sample-only only */
        const qs_spec_req fq = { 9u, 0u, QS_SQ_TOKEN, 1234u };
        g_sq = &fq;
        h.n_tok = 0u; h.flags = QS_F_SAMPLE | QS_F_DRAFT;
        len = frame(&h, &r, NULL, NULL, NULL, 0u, 0u);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == 0 && (v.spec.flags & QS_SQ_TOKEN) && v.spec.pad == 1234u, "a forced-token redraft parses");
        h.n_tok = 1u;
        len = frame(&h, &r, NULL, NULL, toks, 0u, 0u);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_SAMPLE, "a forced token with rows is refused");
        g_sq = NULL;
        /* capability bits: an older worker sends pad 0 = no MTP */
        qs_create_res old = { 0, 0u, 1ull };
        CHECK(!qs_caps_mtp(old.pad) && qs_caps_mtp_draft(old.pad) == 0, "pad 0 (older worker) = no MTP capability");
        CHECK(qs_caps_mtp(qs_caps_make(1, 5)) && qs_caps_mtp_draft(qs_caps_make(1, 5)) == 5, "MTP worker with 5 drafts");
        CHECK(!qs_caps_mtp(qs_caps_make(1, 1)) && qs_caps_make(0, 5) == 0u, "no MTP: draft <= 1 or no head");
        qs_create_res nw = { 0, qs_caps_make(1, 4), 2ull }, rt2;
        uint8_t wire[sizeof(nw)]; memcpy(wire, &nw, sizeof(nw)); memcpy(&rt2, wire, sizeof(rt2));
        CHECK(qs_caps_mtp(rt2.pad) && qs_create_check(&rt2, 2ull, NULL, 0) == 0, "caps ride the CREATE reply, the hash check is unchanged");
    }
    /* vision M-RoPE on STEP (QS_F_POS3, qs_pos3_hdr, QS_CAP_POS3) */
    {
        CHECK(!qs_caps_pos3(0u) && qs_caps_pos3(QS_CAP_POS3) && qs_caps_pos3(qs_caps_make(1, 4) | QS_CAP_POS3),
              "QS_CAP_POS3 capability bit");
        CHECK(sizeof(qs_pos3_hdr) == 48u && qs_pos3_bytes(0u, 4u) == 48u && qs_pos3_bytes(1u, 4u) == 96u,
              "qs_pos3_hdr layout and byte length");
        /* build helper: STEP + tokens + pos3 (+ mpos) + boundary */
        const uint32_t mpos[12] = { 10u, 10u, 10u,  10u, 10u, 11u,  10u, 11u, 10u,  10u, 11u, 11u };
        qs_pos3_hdr p3;
        memset(&p3, 0, sizeof(p3));
        p3.rope_delta = -24;
        p3.has_mpos = 1u;
        p3.pre[0] = 7u; p3.pre[1] = 7u; p3.pre[2] = 7u;
        qs_step h = { 1u, 10u, 4u, QS_F_POS3 };
        size_t off = qs_step_build_spec(buf, &h, NULL, NULL, NULL, NULL, toks);
        memcpy(buf + off, &p3, sizeof(p3)); off += sizeof(p3);
        memcpy(buf + off, mpos, sizeof(mpos)); off += sizeof(mpos);
        p36_rpc_boundary_hdr bh; memset(&bh, 0, sizeof(bh));
        bh.il = 20; bh.pass = -1; bh.n_rows = 1u; bh.n_tok = 4u;
        bh.dtype = P36_RPC_DTYPE_FP32; bh.flags = P36_RPC_F_PREFILL;
        p36_rpc_row_desc rd = { 0u, 10u };
        size_t nb = 0;
        CHECK(p36_rpc_boundary_pack(buf + off, (size_t)64 << 20, &nb, &bh, &rd, rows, rows, 4u * QS_EMBD, QS_EMBD) == 0,
              "pack pos3 image chunk boundary");
        qs_step_view v;
        CHECK(qs_step_parse(buf, off + nb, 1, 0, &v) == 0 && v.has_pos3 && v.pos3.rope_delta == -24 &&
              v.pos3.has_mpos == 1u && v.pos3.pre[0] == 7u && v.mpos != NULL && v.prefill,
              "QS_F_POS3 image chunk with mpos parses on last stage");
        uint32_t m_last = 0;
        memcpy(&m_last, v.mpos + 11u * 4u, 4u);
        CHECK(m_last == 11u, "mpos round trip");
        h.flags = QS_F_POS3 | QS_F_NEED_HIDDEN;
        memcpy(buf, &h, sizeof(h));
        CHECK(qs_step_parse(buf, off + nb, 0, 0, &v) == 0 && v.has_pos3 && v.pos3.has_mpos == 1u,
              "QS_F_POS3 with NEED_HIDDEN parses on middle stage");
        /* invalid has_mpos / pad */
        qs_pos3_hdr bad = p3;
        bad.has_mpos = 2u;
        memcpy(buf + sizeof(qs_step) + 4u * 4u, &bad, sizeof(bad));
        CHECK(qs_step_parse(buf, off + nb, 0, 0, &v) == QS_PE_FLAGS, "pos3 has_mpos > 1 is refused");
        bad = p3; bad.pad = 1u;
        memcpy(buf + sizeof(qs_step) + 4u * 4u, &bad, sizeof(bad));
        CHECK(qs_step_parse(buf, off + nb, 0, 0, &v) == QS_PE_FLAGS, "pos3 nonzero pad is refused");
        /* truncated pos3 */
        memcpy(buf + sizeof(qs_step) + 4u * 4u, &p3, sizeof(p3));
        CHECK(qs_step_parse(buf, sizeof(qs_step) + 4u * 4u + 16u, 0, 0, &v) == QS_PE_SHORT,
              "truncated pos3 header is refused");
        /* decode step with QS_F_POS3 and has_mpos == 0 */
        qs_step hd = { 2u, 41u, 1u, QS_F_POS3 | QS_F_SAMPLE | QS_F_PRIO };
        qs_sample_req r = req(0u, 0u);
        off = qs_step_build_spec(buf, &hd, &r, NULL, NULL, NULL, toks);
        qs_pos3_hdr p3d;
        memset(&p3d, 0, sizeof(p3d));
        p3d.rope_delta = -100; p3d.has_mpos = 0u;
        p3d.pre[0] = 30u;
        memcpy(buf + off, &p3d, sizeof(p3d)); off += sizeof(p3d);
        memset(&bh, 0, sizeof(bh));
        bh.il = 20; bh.pass = -1; bh.n_rows = 1u; bh.n_tok = 1u;
        bh.dtype = P36_RPC_DTYPE_FP32; bh.flags = 0u;
        rd.slot_id = 0u; rd.pos = 41u;
        CHECK(p36_rpc_boundary_pack(buf + off, (size_t)64 << 20, &nb, &bh, &rd, rows, rows, QS_EMBD, QS_EMBD) == 0,
              "pack pos3 decode boundary");
        CHECK(qs_step_parse(buf, off + nb, 1, 0, &v) == 0 && v.has_pos3 && v.pos3.rope_delta == -100 &&
              v.pos3.has_mpos == 0u && v.mpos == NULL && !v.prefill,
              "QS_F_POS3 decode step with has_mpos=0 parses");
        /* has_mpos=1 on a non-prefill decode boundary is refused */
        p3d.has_mpos = 1u;
        off = qs_step_build_spec(buf, &hd, &r, NULL, NULL, NULL, toks);
        memcpy(buf + off, &p3d, sizeof(p3d)); off += sizeof(p3d);
        memcpy(buf + off, mpos, 12u); off += 12u;
        CHECK(p36_rpc_boundary_pack(buf + off, (size_t)64 << 20, &nb, &bh, &rd, rows, rows, QS_EMBD, QS_EMBD) == 0,
              "pack decode boundary for mpos check");
        CHECK(qs_step_parse(buf, off + nb, 1, 0, &v) == QS_PE_BOUNDARY,
              "QS_F_POS3 has_mpos=1 without prefill boundary is refused");
        /* QS_F_POS3 on sample-only (n_tok=0) is refused */
        qs_step h0 = { 2u, 41u, 0u, QS_F_POS3 | QS_F_SAMPLE };
        off = qs_step_build_spec(buf, &h0, &r, NULL, NULL, NULL, toks);
        CHECK(qs_step_parse(buf, off, 1, 0, &v) == QS_PE_NTOK, "QS_F_POS3 on sample-only step is refused");
    }
    /* snapshot frames 37..40 are served (snapshot, rollback, save, load) */
    CHECK(QS_SNAPSHOT == 37u && QS_ROLLBACK == 38u && QS_SAVE_STAGE == 39u && QS_LOAD_STAGE == 40u &&
          qs_msg_id_served(QS_SNAPSHOT) && qs_msg_id_served(QS_ROLLBACK) && qs_msg_id_served(QS_SAVE_STAGE) &&
          qs_msg_id_served(QS_LOAD_STAGE), "snapshot ids 37..40 served");
    {
        char nm[256];
        qs_ckpt_name(nm, sizeof(nm), "/d", 0x00ab00cd00ef0012ull, 20u, 40u);
        CHECK(!strcmp(nm, "/d/q4p-00ab00cd00ef0012-20-40.q4sc"), "stage record name");
    }
    CHECK(QS_HELLO_EXT == 30u && QS_SPEC_ABORT == 45u && QS_F_DRAFT == 128u && QS_F_MTP_FILL == 256u &&
          QS_F_LOGITS_OUT == 512u, "frozen wire ids");
    for (uint32_t id = 1; id <= 11; id++) CHECK(!qs_msg_id_known(id), "KL frame types 1..11 stay KL's");
    {
        p36_rpc_hello w = qs_make_hello(20u, 40u, 248320u, 4096u, 256u, 0x1234567887654321ull, 1u, 2u, 0);
        p36_rpc_hello c = qs_make_hello(0u, 20u, 248320u, 4096u, 256u, 0x1234567887654321ull, 0u, 2u, 0);
        CHECK(p36_rpc_hello_validate(&c, &w) == 0 && p36_rpc_hello_validate(&w, &c) == 0, "pair [0,20)+[20,40) validates");
        p36_rpc_hello old = c; old.loop_count = 4u;
        CHECK(p36_rpc_hello_validate(&old, &w) == P36_RPC_E_DIMS, "another qstage version is refused");
        p36_rpc_hello gap = qs_make_hello(0u, 19u, 248320u, 4096u, 256u, 0x1234567887654321ull, 0u, 2u, 0);
        CHECK(p36_rpc_hello_validate(&gap, &w) == P36_RPC_E_RANGE, "a gap between the ranges is refused");
        p36_rpc_hello s3 = qs_make_hello(30u, 40u, 248320u, 4096u, 256u, 1u, 2u, 3u, 0);
        p36_rpc_hello c3 = qs_make_hello(0u, 30u, 248320u, 4096u, 256u, 1u, 0u, 3u, 0);
        CHECK(p36_rpc_hello_validate(&c3, &s3) == 0, "3 stages: the coordinator presents [0, worker start)");
    }
    /* MTP_FILL is a last-stage, rows-only flag */
    {
        qs_step_view v;
        qs_step h = { 0u, 0u, 4u, QS_F_MTP_FILL };
        size_t len = frame(&h, NULL, NULL, NULL, toks, P36_RPC_F_PREFILL, 0u);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == 0 && (v.h.flags & QS_F_MTP_FILL), "MTP_FILL prefill on the last stage parses");
        CHECK(qs_step_parse(buf, len, 0, 0, &v) == QS_PE_HEAD, "MTP_FILL on a non-last stage is refused");
        h.n_tok = 1u; h.pos0 = 40u; h.flags = QS_F_SAMPLE | QS_F_MTP_FILL | QS_F_PRIO;
        qs_sample_req r = req(0u, 0u);
        len = frame(&h, &r, NULL, NULL, toks, 0u, 40u);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == 0 && (v.h.flags & QS_F_MTP_FILL) && (v.h.flags & QS_F_SAMPLE),
              "MTP_FILL with SAMPLE on a decode step parses");
        h.n_tok = 4u; h.pos0 = 100u; h.flags = QS_F_VERIFY | QS_F_TOP2 | QS_F_MTP_FILL;
        len = frame(&h, NULL, NULL, NULL, toks, P36_RPC_F_PREFILL | P36_RPC_F_VERIFY, 100u);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == 0, "MTP_FILL with a verify parses (the commit fills)");
        h.n_tok = 0u; h.flags = QS_F_SAMPLE | QS_F_MTP_FILL;
        len = frame(&h, &r, NULL, NULL, NULL, 0u, 0u);
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_NTOK, "MTP_FILL on a sample-only step is refused (no rows to fill)");
        CHECK(qs_mtp_kv_advance(0u, 0u, 1024u, 1) == 1024u && qs_mtp_kv_advance(1024u, 1024u, 1u, 1) == 1025u,
              "filled steps move the MTP watermark");
        CHECK(qs_mtp_kv_advance(1025u, 1025u, 1u, 0) == 1025u, "an unfilled step leaves the watermark");
        CHECK(qs_mtp_kv_advance(1025u, 1026u, 1u, 1) == 1025u && qs_mtp_kv_advance(5u, 9u, 4u, 1) == 5u,
              "a filled step after a hole does not close the hole");
        CHECK(qs_mtp_kv_ready(1025u, 1025u) && !qs_mtp_kv_ready(1025u, 1026u), "a spec cycle needs end == pos");
        CHECK(qs_mtp_kv_rewind(110u, 100u, 3u) == 103u && qs_mtp_kv_rewind(101u, 100u, 3u) == 101u && qs_mtp_kv_rewind(100u, 100u, 0u) == 100u,
              "a rewind cuts the watermark to the kept rows");
        /* card #280: WP7 ROLLBACK restores the snapshot's watermark, cut to the live one when that went lower since */
        CHECK(qs_mtp_kv_after_rollback(3000u, 2048u, 2048u) == 2048u, "rollback after decoding on: the snapshot's watermark");
        CHECK(qs_mtp_kv_after_rollback(1500u, 1500u, 2048u) == 1500u, "a snapshot taken over a hole keeps the hole");
        CHECK(qs_mtp_kv_after_rollback(1024u, 2048u, 2048u) == 1024u,
              "live watermark cut below the snapshot's (rollback to a lower snapshot since): the hole stays");
        CHECK(qs_mtp_kv_after_rollback(4096u, 1500u, 2048u) == 1500u,
              "refilled past the snapshot after a cut: still the snapshot's watermark, never more");
        CHECK(qs_mtp_kv_ready(qs_mtp_kv_after_rollback(3000u, 2048u, 2048u), 2048u) &&
              !qs_mtp_kv_ready(qs_mtp_kv_after_rollback(3000u, 1500u, 2048u), 2048u),
              "the first draft after a rollback needs restored watermark == restored position");
        qs_load_res lr;
        memset(&lr, 0, sizeof(lr));
        CHECK(sizeof(lr) == 16u && offsetof(qs_load_res, mtp_end) == 12u && lr.mtp_end == 0u,
              "qs_load_res.mtp_end sits in the former pad (an older worker's 0 = hole)");
    }
    /* LOGITS_OUT is a parity-only flag on the last stage (every kind of step) */
    {
        qs_step_view v;
        qs_step h = { 0u, 40u, 1u, QS_F_LOGITS_OUT };
        size_t len = frame(&h, NULL, NULL, NULL, toks, 0u, 40u);
        CHECK(qs_step_parse(buf, len, 1, 1, &v) == 0, "decode LOGITS_OUT parses with --parity");
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_PARITY, "decode LOGITS_OUT without --parity is refused");
        CHECK(qs_step_parse(buf, len, 0, 1, &v) == QS_PE_HEAD, "LOGITS_OUT on a non-last stage is refused even with --parity");
        CHECK(qs_reply_body_len(QS_F_LOGITS_OUT, 1u, 1000u) == 4000u, "decode LOGITS_OUT replies one row");
        h.flags = QS_F_LOGITS_OUT | QS_F_SAMPLE;
        qs_sample_req r = req(0u, 0u);
        len = frame(&h, &r, NULL, NULL, toks, 0u, 40u);
        CHECK(qs_step_parse(buf, len, 1, 1, &v) == QS_PE_FLAGS, "LOGITS_OUT with SAMPLE is refused");
    }
    /* bcq.json fingerprint (HELLO) */
    {
        char dir[] = "/tmp/test_qs_fpXXXXXX";
        char dir2[] = "/tmp/test_qs_fpXXXXXX";
        CHECK(mkdtemp(dir) && mkdtemp(dir2), "temp dirs");
        char f[256], f2[256], pad[256];
        snprintf(f, sizeof(f), "%s/bcq.json", dir);
        snprintf(f2, sizeof(f2), "%s/bcq.json", dir2);
        snprintf(pad, sizeof(pad), "%s/padding", dir2);
        CHECK(qs_stage_fingerprint(dir) == 0, "a directory without bcq.json has no fingerprint");
        FILE *fp = fopen(f, "wb"); fputs("{\"layers\":40,\"q\":\"AAAA\"}", fp); fclose(fp);
        fp = fopen(f2, "wb"); fputs("{\"layers\":40,\"q\":\"AAAA\"}", fp); fclose(fp);
        fp = fopen(pad, "wb"); fputs("x", fp); fclose(fp);
        const uint64_t a = qs_stage_fingerprint(dir);
        CHECK(a != 0 && a == qs_stage_fingerprint(dir2), "same bcq.json content = same fingerprint (the directory itself does not count)");
        CHECK(a == qs_file_fingerprint(f), "the directory fingerprint is the bcq.json file fingerprint");
        fp = fopen(f2, "wb"); fputs("{\"layers\":40,\"q\":\"AAAB\"}", fp); fclose(fp);   /* same size, one byte differs */
        const uint64_t b = qs_stage_fingerprint(dir2);
        CHECK(b != 0 && b != a, "same size, different content = different fingerprint");
        CHECK(qs_stage_fingerprint(f) == p36_rpc_model_fingerprint(f) && qs_stage_fingerprint(f) == 0,
              "a plain file is fingerprinted as a GGUF model (a JSON file is not one: 0)");
        CHECK(qs_stage_fingerprint("/nonexistent/qs") == 0 && qs_stage_fingerprint(NULL) == 0,
              "an unreadable path is 0 (the worker refuses to start)");
        remove(f); remove(f2); remove(pad); rmdir(dir); rmdir(dir2);
        p36_rpc_hello w = qs_make_hello(20u, 40u, 248320u, 4096u, 256u, a, 1u, 2u, 0);
        p36_rpc_hello c = qs_make_hello(0u, 20u, 248320u, 4096u, 256u, b, 0u, 2u, 0);
        CHECK(p36_rpc_hello_validate(&c, &w) != 0, "the HELLO refuses a different bcq.json");
        c = qs_make_hello(0u, 20u, 248320u, 4096u, 256u, a, 0u, 2u, 0);
        CHECK(p36_rpc_hello_validate(&c, &w) == 0, "the HELLO accepts the same bcq.json");
    }
    /* HELLO_EXT numerics env list */
    {
        CHECK(qs_env_name_ok("P36_VK_FOO", 10) && qs_env_name_ok("P36_VK_RECURRENT_BAR", 20) &&
              qs_env_name_ok("P36_VK_STRICT_PARITY", 20) && qs_env_name_ok("P36_QSA_MAX", 11) &&
              qs_env_name_ok("P36_MTP_REFRESH", 15) && qs_env_name_ok("P36_REWIND_FULL", 15), "numerics names are in");
        CHECK(!qs_env_name_ok("P36_VK_PROF", 11) && !qs_env_name_ok("P36_MTP_TIMING", 14) && !qs_env_name_ok("P36_VK_LOG", 10) &&
              !qs_env_name_ok("P36_QPOOL_X", 11) && !qs_env_name_ok("P36_SERVER_PORT", 15) && !qs_env_name_ok("HOME", 4) &&
              !qs_env_name_ok("P36_VK_", 7) && !qs_env_name_ok("P36_MTP_DEBUG", 13), "profiling, logging, pool, server and foreign names are out");
        char *env1[] = { "HOME=/root", "P36_VK_B=2", "P36_QPOOL_N=3", "P36_VK_A=1", "P36_VK_X_PROF=1", "P36_MTP_REFRESH=0", NULL };
        char *env2[] = { "P36_MTP_REFRESH=0", "P36_VK_A=1", "PATH=/bin", "P36_VK_B=2", "P36_SERVER_X=9", NULL };
        char l1[512], l2[512], names[256];
        const int n1 = qs_env_collect(env1, l1, sizeof(l1)), n2 = qs_env_collect(env2, l2, sizeof(l2));
        CHECK(n1 > 0 && n1 == n2 && !memcmp(l1, l2, (size_t)n1), "the list is filtered and sorted: order and noise do not matter");
        CHECK(!strcmp(l1, "P36_MTP_REFRESH=0\nP36_VK_A=1\nP36_VK_B=2\n"), "list format NAME=VALUE per line, sorted");
        CHECK(qs_env_diff(l1, (size_t)n1, l2, (size_t)n2, names, sizeof(names)) == 0, "equal lists: no difference");
        char *env3[] = { "P36_MTP_REFRESH=0", "P36_VK_A=1", "P36_VK_B=3", NULL };       /* one value changed */
        char l3[512];
        const int n3 = qs_env_collect(env3, l3, sizeof(l3));
        CHECK(qs_env_diff(l1, (size_t)n1, l3, (size_t)n3, names, sizeof(names)) == 1 && !strcmp(names, "P36_VK_B"),
              "one changed value is one difference, named");
        char *env4[] = { "P36_VK_A=1", "P36_VK_B=2", "P36_VK_NEW=1", NULL };            /* one missing, one extra */
        char l4[512];
        const int n4 = qs_env_collect(env4, l4, sizeof(l4));
        CHECK(qs_env_diff(l1, (size_t)n1, l4, (size_t)n4, names, sizeof(names)) == 2 &&
              !strcmp(names, "P36_MTP_REFRESH,P36_VK_NEW"), "a name set on one side only is a difference");
        CHECK(qs_env_diff(l1, (size_t)n1, "garbage", 7, names, sizeof(names)) == -1, "an unparsable list is refused");
        CHECK(qs_env_collect(env1, l1, 8) == -1, "a list that does not fit is refused");
        CHECK(qs_env_diff("", 0, "", 0, names, sizeof(names)) == 0, "two empty lists agree");
        /* the frame itself over a socket pair: type 30, payload = the list, reply RESULT qs_hello_ext_res + names */
        int sp[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0, "socketpair");
        CHECK(p36_rpc_send(sp[0], QS_HELLO_EXT, l3, (size_t)n3, NULL) == 0, "HELLO_EXT frame sends");
        char rx[QS_ENV_MAX]; uint32_t t = 0; size_t rn = 0;
        CHECK(p36_rpc_recv(sp[1], &t, rx, sizeof(rx), &rn, NULL) == 0 && t == QS_HELLO_EXT && rn == (size_t)n3 &&
              !memcmp(rx, l3, rn), "HELLO_EXT payload round trips");
        const int nd = qs_env_diff(l1, (size_t)n1, rx, rn, names, sizeof(names));
        uint8_t rep[sizeof(qs_hello_ext_res) + 64];
        qs_hello_ext_res er = { nd ? -22 : 0, (uint32_t)nd };
        memcpy(rep, &er, sizeof(er)); memcpy(rep + sizeof(er), names, strlen(names));
        CHECK(p36_rpc_send(sp[1], P36_RPC_MSG_RESULT, rep, sizeof(er) + strlen(names), NULL) == 0, "reply sends");
        uint8_t rb[128];
        CHECK(p36_rpc_recv(sp[0], &t, rb, sizeof(rb), &rn, NULL) == 0 && t == P36_RPC_MSG_RESULT && rn == sizeof(er) + 8u, "reply arrives");
        qs_hello_ext_res er2; memcpy(&er2, rb, sizeof(er2));
        CHECK(er2.status == -22 && er2.n_diff == 1u && !memcmp(rb + sizeof(er2), "P36_VK_B", 8), "reply round trips: status, count, names");
        close(sp[0]); close(sp[1]);
    }
    /* config hash on the CREATE reply */
    {
        char msg[256];
        qs_create_res ok = { 0, 0u, 0x1122334455667788ull }, bad = ok, dead = ok;
        bad.config_hash ^= 1ull; dead.status = -2;
        CHECK(qs_create_check(&ok, 0x1122334455667788ull, msg, sizeof(msg)) == 0, "equal config hash is accepted");
        CHECK(qs_create_check(&bad, 0x1122334455667788ull, msg, sizeof(msg)) == -2 && strstr(msg, "config hash differs") &&
              strstr(msg, "1122334455667788") && strstr(msg, "1122334455667789"), "a config hash mismatch is refused, both hashes in the message");
        CHECK(qs_create_check(&dead, 0x1122334455667788ull, msg, sizeof(msg)) == -1 && strstr(msg, "could not create"), "a failed CREATE is refused");
        qs_create_res rr = { 0, 0u, 0x0102030405060708ull }, r2;
        uint8_t wire[sizeof(rr)]; memcpy(wire, &rr, sizeof(rr)); memcpy(&r2, wire, sizeof(r2));
        CHECK(r2.config_hash == rr.config_hash && r2.status == 0, "CREATE reply round trips");
    }
    /* penalty history and bias hash */
    CHECK(qs_gen_start(10u, 3u) == 7 && qs_gen_start(10u, 10u) == 0 && qs_gen_start(10u, 11u) == -1, "history window");
    CHECK(qs_bias_hash(bids, bvals, 3) == qs_bias_hash(bids, bvals, 3), "hash is stable");
    CHECK(qs_bias_hash(bids, bvals, 3) != qs_bias_hash(bids, bvals, 2), "hash covers the count");
    free(buf); free(rows);
    if (fails) { fprintf(stderr, "test_qs_sample: %d failures\n", fails); return 1; }
    printf("test_qs_sample: ok\n");
    return 0;
}
