/* Unit test of the Qwen4 stage wire frame code (p36_qstage_proto.h + p36_qstage_sample.h): STEP build/parse
 * round trip with a real p36_rpc_boundary message, the refusals (reserved flags, vision, fp16, verify flag on the wire vs
 * the boundary, head flags on the wrong stage, parity), reply sizes, ids, the penalty-history window and the bias hash.
 * Ported from an earlier tests/test_qs_sample.c, JSON parts dropped. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "../p36_qstage_proto.h"
#include "../p36_qstage_sample.h"
#include "../p36_qstage_pick.h"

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
static size_t frame(const qs_step *h, const qs_sample_req *r, const int32_t *bids, const float *bvals, const int32_t *toks,
                    uint32_t bflags, uint32_t bpos) {
    size_t off = qs_step_build(buf, h, r, bids, bvals, toks);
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
        const uint32_t reserved[5] = { QS_F_HIDDEN_F16, QS_F_POS3, QS_F_DRAFT, QS_F_MTP_FILL, 1u << 20 };
        for (int i = 0; i < 5; i++) {
            qs_step h = { 0u, 0u, 1u, reserved[i] };
            size_t len = frame(&h, NULL, NULL, NULL, toks, P36_RPC_F_PREFILL, 0u);
            qs_step_view v;
            CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_FLAGS, "a reserved STEP flag is refused");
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
        CHECK(qs_step_parse(buf, len, 1, 0, &v) == QS_PE_SAMPLE, "JSON mode is refused (no p36_json_mode.h here)");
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
    CHECK(qs_msg_id_known(QS_SPEC_ABORT) && !qs_msg_id_served(QS_SPEC_ABORT) && !qs_msg_id_served(QS_SNAPSHOT) &&
          !qs_msg_id_served(QS_VENC) && !qs_msg_id_served(QS_HELLO_EXT) && qs_msg_id_served(QS_SPEC_COMMIT), "served ids");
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
    /* penalty history and bias hash */
    CHECK(qs_gen_start(10u, 3u) == 7 && qs_gen_start(10u, 10u) == 0 && qs_gen_start(10u, 11u) == -1, "history window");
    CHECK(qs_bias_hash(bids, bvals, 3) == qs_bias_hash(bids, bvals, 3), "hash is stable");
    CHECK(qs_bias_hash(bids, bvals, 3) != qs_bias_hash(bids, bvals, 2), "hash covers the count");
    free(buf); free(rows);
    /* HELLO fingerprint: a BCQ directory by its bcq.json, a file as a GGUF model */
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
    }
    if (fails) { fprintf(stderr, "test_qs_sample: %d failures\n", fails); return 1; }
    printf("test_qs_sample: ok\n");
    return 0;
}
