/* Unit test of the pool batch wire pieces: QS_STEP_BATCH (frame 46) build/parse
 * round trip with a real p36_rpc_boundary message and over a socket pair, every refusal of qs_bstep_parse, the reply
 * echo and body sizes, the QS_CAP_BATCH capability bit next to the MTP bits, the id tables, the coordinator's group size
 * and the pick lane with batch frames (slot masks). Pure headers: no engine, no GPU. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>
#include "../src/p36_qstage_proto.h"
#include "../src/p36_qstage_sample.h"
#include "../src/p36_qstage_pick.h"

_Static_assert(QS_PICK_STEP_BATCH == QS_STEP_BATCH, "pick constant follows the protocol");

static int fails;
#define CHECK(c, msg) do { if (!(c)) { fprintf(stderr, "FAIL: %s\n", msg); fails++; } } while (0)

static uint8_t *buf;
static float *vec;

static qs_sample_req req(uint32_t flags, uint32_t n_bias, uint64_t rng) {
    qs_sample_req r; memset(&r, 0, sizeof(r));
    r.temperature = 0.6f; r.top_p = 0.9f; r.top_k = 40; r.close_id = -1; r.n_gen = 3; r.flags = flags; r.n_bias = n_bias;
    r.rng = rng;
    return r;
}

/* A batch frame of n rows at slots[] / pos[] with flags; extras per row (sample request [+ bias]); boundary rows with
 * row r filled with r + 0.5. bflags / bpos_shift / bn_rows let a test break the boundary. Returns the frame length. */
typedef struct {
    uint32_t n, flags, magic;
    uint32_t slots[QS_MAX_BATCH], pos[QS_MAX_BATCH];
    uint8_t extra[QS_MAX_BATCH][sizeof(qs_sample_req) + 16];
    uint32_t extra_len[QS_MAX_BATCH];
    uint32_t bflags, bn_rows, bpos_shift;
} bspec;

static size_t bframe(const bspec *b) {
    qs_bstep h = { b->magic ? b->magic : QS_BSTEP_MAGIC, b->n, b->flags, 77u };
    qs_brow rows[QS_MAX_BATCH];
    const uint8_t *ex[QS_MAX_BATCH];
    int32_t toks[QS_MAX_BATCH];
    memset(rows, 0, sizeof(rows));
    for (uint32_t r = 0; r < b->n && r < QS_MAX_BATCH; r++) {
        rows[r].slot = b->slots[r]; rows[r].pos0 = b->pos[r]; rows[r].extra_len = b->extra_len[r];
        ex[r] = b->extra[r];
        toks[r] = (int32_t)(1000 + r);
    }
    size_t off = qs_bstep_build(buf, &h, rows, ex, toks);
    const uint32_t nr = b->bn_rows ? b->bn_rows : b->n;
    p36_rpc_boundary_hdr bh; memset(&bh, 0, sizeof(bh));
    bh.il = 21; bh.pass = -1; bh.n_rows = (uint8_t)nr; bh.n_tok = (uint16_t)nr; bh.dtype = P36_RPC_DTYPE_FP32; bh.flags = b->bflags;
    if (bh.flags & P36_RPC_F_PREFILL) { bh.n_rows = 1; bh.n_tok = (uint16_t)nr; }
    p36_rpc_row_desc rd[QS_MAX_BATCH];
    for (uint32_t r = 0; r < QS_MAX_BATCH; r++) { rd[r].slot_id = r; rd[r].pos = b->pos[r] + (r == 1 ? b->bpos_shift : 0u); }
    for (uint32_t r = 0; r < nr; r++) for (uint32_t i = 0; i < QS_EMBD; i++) vec[(size_t)r * QS_EMBD + i] = (float)r + 0.5f;
    size_t bl = 0;
    if (p36_rpc_boundary_pack(buf + off, (size_t)64 << 20, &bl, &bh, rd, vec, vec, nr * QS_EMBD, QS_EMBD) != 0) return 0;
    return off + bl;
}

static bspec base(uint32_t n, uint32_t flags) {
    bspec b; memset(&b, 0, sizeof(b));
    b.n = n; b.flags = flags;
    for (uint32_t r = 0; r < QS_MAX_BATCH; r++) { b.slots[r] = r * 2u + 1u; b.pos[r] = 100u + 7u * r; }
    if (flags & QS_F_SAMPLE) {
        for (uint32_t r = 0; r < n; r++) {
            qs_sample_req q = req(QS_SF_USE_BIAS, 0, 0x1111ull * (r + 1u));
            memcpy(b.extra[r], &q, sizeof(q));
            b.extra_len[r] = sizeof(q);
        }
    }
    return b;
}

static qs_qent st(uint32_t slot, int prio) { qs_qent e = { QS_PICK_STEP, slot, prio ? QS_PICK_F_PRIO : 0u, 0u, 0u }; return e; }
static qs_qent bt(uint32_t mask, int prio) { qs_qent e = { QS_PICK_STEP_BATCH, 0u, prio ? QS_PICK_F_PRIO : 0u, 0u, mask }; return e; }
static qs_qent ctl(void) { qs_qent e = { 31u, 0u, 0u, 0u, 0u }; return e; }

int main(void) {
    buf = (uint8_t *)malloc((size_t)64 << 20);
    vec = (float *)malloc((size_t)QS_MAX_BATCH * QS_EMBD * sizeof(float));
    if (!buf || !vec) { fprintf(stderr, "oom\n"); return 1; }

    /* ids and sizes */
    CHECK(QS_STEP_BATCH == 46u && qs_msg_id_known(QS_STEP_BATCH) && qs_msg_id_served(QS_STEP_BATCH), "frame 46 known and served");
    CHECK(QS_SNAPSHOT == 37u && QS_SPEC_ABORT == 45u && qs_msg_id_served(QS_SPEC_ABORT), "37..45 unchanged");
    CHECK(qs_msg_id_known(QS_SAVE_STAGE_RAM) && qs_msg_id_served(QS_SAVE_STAGE_RAM) &&
          !qs_msg_id_known(48u) && !qs_msg_id_served(QS_VENC), "47 served (RAM save), 48 unknown, vision still reserved");
    for (uint32_t id = 1; id <= 11; id++) CHECK(!qs_msg_id_known(id), "KL frame types 1..11 stay KL's");
    CHECK(QS_MAX_BATCH == P36_RPC_MAX_ROWS && sizeof(qs_bstep) == 16 && sizeof(qs_brow) == 16, "batch sizes");
    CHECK(qs_bstep_echo_len(4) == 80u, "echo = header + 4 rows");

    /* round trip: last stage, SAMPLE, 3 rows, one with a bias set */
    {
        bspec b = base(3, QS_F_SAMPLE | QS_F_PRIO);
        qs_sample_req q = req(QS_SF_USE_BIAS | QS_SF_BIAS_SET, 2, 0x2222ull);
        int32_t ids[2] = { 5, 9 }; float vals[2] = { -1.5f, 2.25f };
        memcpy(b.extra[1], &q, sizeof(q)); memcpy(b.extra[1] + sizeof(q), ids, 8); memcpy(b.extra[1] + sizeof(q) + 8, vals, 8);
        b.extra_len[1] = sizeof(q) + 16u;
        const size_t len = bframe(&b);
        qs_bstep_view v;
        CHECK(len > 0 && qs_bstep_parse(buf, len, 1, 0, &v) == 0, "3-row SAMPLE batch parses on the last stage");
        CHECK(v.h.n_rows == 3 && v.h.seq == 77u && v.h.flags == (QS_F_SAMPLE | QS_F_PRIO), "header round trips");
        CHECK(v.rows[0].slot == 1 && v.rows[1].slot == 3 && v.rows[2].slot == 5 && v.rows[2].pos0 == 114u, "rows round trip");
        CHECK(v.rv[0].req.rng == 0x1111ull && v.rv[2].req.rng == 0x3333ull && v.rv[1].req.n_bias == 2, "per-row requests");
        int32_t id1; float v1;
        memcpy(&id1, v.rv[1].bias_ids + 4, 4); memcpy(&v1, v.rv[1].bias_vals + 4, 4);
        CHECK(id1 == 9 && v1 == 2.25f && v.rv[0].bias_ids == NULL, "row 1 bias pairs, row 0 none");
        int32_t t2; memcpy(&t2, v.toks + 8, 4);
        CHECK(t2 == 1002, "tokens");
        p36_rpc_boundary_hdr bh; memcpy(&bh, v.bnd, sizeof(bh));
        CHECK(bh.n_rows == 3 && !(bh.flags & P36_RPC_F_PREFILL), "decode boundary of 3 rows");
        const float *row2 = (const float *)(const void *)(v.bnd + sizeof(bh) + 3u * sizeof(p36_rpc_row_desc)) + 2u * QS_EMBD;
        float x; memcpy(&x, row2 + 17, 4);
        CHECK(x == 2.5f, "boundary row 2 holds its rows");
        CHECK(qs_bstep_parse(buf, len - 1, 1, 0, &v) == QS_PE_BOUNDARY, "one byte short = boundary refused");
        CHECK(qs_bstep_parse(buf, len, 0, 0, &v) == QS_PE_HEAD, "SAMPLE on a non-last stage is refused");
        /* the frame over a socket pair as KL frame type 46 */
        int sp[2];
        CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0, "socketpair");
        CHECK(p36_rpc_send(sp[0], QS_STEP_BATCH, buf, len, NULL) == 0, "batch frame sends");
        uint8_t *rx = (uint8_t *)malloc(len);
        uint32_t t = 0; size_t rn = 0;
        CHECK(rx && p36_rpc_recv(sp[1], &t, rx, len, &rn, NULL) == 0 && t == QS_STEP_BATCH && rn == len && !memcmp(rx, buf, len),
              "batch frame round trips through the KL transport");
        CHECK(rx && qs_bstep_parse(rx, rn, 1, 0, &v) == 0, "received frame parses");
        free(rx);
        close(sp[0]); close(sp[1]);
    }
    /* non-last stage: NEED_HIDDEN, no extras */
    {
        bspec b = base(2, QS_F_NEED_HIDDEN | QS_F_PRIO);
        const size_t len = bframe(&b);
        qs_bstep_view v;
        CHECK(qs_bstep_parse(buf, len, 0, 0, &v) == 0, "NEED_HIDDEN batch parses on stage A");
        CHECK(qs_bstep_parse(buf, len, 1, 0, &v) == QS_PE_HEAD, "NEED_HIDDEN on the last stage is refused");
        b.extra_len[0] = 4;
        CHECK(qs_bstep_parse(buf, bframe(&b), 0, 0, &v) == QS_PE_SAMPLE, "extras without SAMPLE are refused");
    }
    /* refusals */
    {
        qs_bstep_view v;
        bspec b = base(2, QS_F_LOGITS);
        CHECK(qs_bstep_parse(buf, bframe(&b), 1, 0, &v) == 0, "LOGITS batch parses");
        b = base(1, QS_F_LOGITS);
        CHECK(qs_bstep_parse(buf, bframe(&b), 1, 0, &v) == QS_PE_NTOK, "a batch of 1 is refused (use STEP)");
        { qs_bstep h = { QS_BSTEP_MAGIC, 5u, QS_F_LOGITS, 1u }; memcpy(buf, &h, sizeof(h));
          CHECK(qs_bstep_parse(buf, 4096, 1, 0, &v) == QS_PE_NTOK, "more than QS_MAX_BATCH rows are refused"); }
        b = base(2, QS_F_LOGITS); b.magic = 0x12345678u;
        CHECK(qs_bstep_parse(buf, bframe(&b), 1, 0, &v) == QS_PE_BATCH, "bad magic is refused");
        static const uint32_t bad_flags[] = { QS_F_VERIFY, QS_F_DRAFT | QS_F_SAMPLE, QS_F_MTP_FILL, QS_F_POS3, 1u << 20 };
        for (size_t i = 0; i < sizeof(bad_flags) / sizeof(bad_flags[0]); i++) {
            b = base(2, QS_F_LOGITS | bad_flags[i]);
            CHECK(qs_bstep_parse(buf, bframe(&b), 1, 0, &v) == QS_PE_FLAGS, "verify / draft / MTP fill / pos3 / unknown refused");
        }
        /* QS_F_HIDDEN_F16 batch: FP16 boundary accepted, FP32 boundary mismatch refused */
        {
            b = base(2, QS_F_LOGITS | QS_F_HIDDEN_F16);
            CHECK(qs_bstep_parse(buf, bframe(&b), 1, 0, &v) == QS_PE_BOUNDARY, "batch QS_F_HIDDEN_F16 with FP32 boundary refused");
            qs_bstep bh = { QS_BSTEP_MAGIC, 2u, QS_F_LOGITS | QS_F_HIDDEN_F16, 9u };
            qs_brow br[2] = { { 0u, 10u, 0u, 0u }, { 1u, 20u, 0u, 0u } };
            int32_t tk[2] = { 5, 6 };
            size_t off = qs_bstep_build(buf, &bh, br, NULL, tk);
            p36_rpc_boundary_hdr bd;
            memset(&bd, 0, sizeof(bd));
            bd.magic = P36_RPC_MAGIC; bd.il = 20u; bd.pass = -1; bd.n_rows = 2u; bd.n_tok = 2u;
            bd.dtype = P36_RPC_DTYPE_FP16;
            memcpy(buf + off, &bd, sizeof(bd));
            p36_rpc_row_desc rd[2] = { { 0u, 10u }, { 1u, 20u } };
            memcpy(buf + off + sizeof(bd), rd, sizeof(rd));
            const size_t f16_bnd = p36_rpc_boundary_bytes(2u, 0u, QS_EMBD, P36_RPC_DTYPE_FP16);
            memset(buf + off + sizeof(bd) + sizeof(rd), 0, (size_t)2u * QS_EMBD * sizeof(uint16_t));
            CHECK(qs_bstep_parse(buf, off + f16_bnd, 1, 0, &v) == 0 && v.bnd_bytes == f16_bnd,
                  "batch QS_F_HIDDEN_F16 with FP16 boundary parses");
            bh.flags = QS_F_LOGITS;
            memcpy(buf, &bh, sizeof(bh));
            CHECK(qs_bstep_parse(buf, off + f16_bnd, 1, 0, &v) == QS_PE_BOUNDARY,
                  "batch FP16 boundary without QS_F_HIDDEN_F16 refused");
        }
        b = base(2, QS_F_LOGITS | QS_F_TOP2);
        CHECK(qs_bstep_parse(buf, bframe(&b), 1, 0, &v) == QS_PE_FLAGS, "two head kinds are refused");
        b = base(2, QS_F_LOGITS_OUT);
        CHECK(qs_bstep_parse(buf, bframe(&b), 1, 0, &v) == QS_PE_PARITY && qs_bstep_parse(buf, bframe(&b), 1, 1, &v) == 0,
              "LOGITS_OUT needs --parity");
        b = base(2, QS_F_LOGITS); b.slots[1] = b.slots[0];
        CHECK(qs_bstep_parse(buf, bframe(&b), 1, 0, &v) == QS_PE_BATCH, "a repeated slot is refused");
        b = base(2, QS_F_LOGITS);
        {   /* qs_brow.rflags (the former pad): unknown bits must be zero; bit 0 = MTP fill, last stage */
            size_t len = bframe(&b);
            CHECK(qs_bstep_parse(buf, len, 1, 0, &v) == 0, "rflags 0 parses");
            const uint32_t two = 2u;
            memcpy(buf + sizeof(qs_bstep) + sizeof(qs_brow) + offsetof(qs_brow, rflags), &two, 4);   /* row 1 */
            CHECK(qs_bstep_parse(buf, len, 1, 0, &v) == QS_PE_BATCH, "an unknown qs_brow.rflags bit is refused");
            const uint32_t one = QS_BR_MTP_FILL;
            memcpy(buf + sizeof(qs_bstep) + sizeof(qs_brow) + offsetof(qs_brow, rflags), &one, 4);
            CHECK(qs_bstep_parse(buf, len, 1, 0, &v) == 0 && v.rows[1].rflags == QS_BR_MTP_FILL && v.rows[0].rflags == 0u,
                  "QS_BR_MTP_FILL parses on the last stage, per row");
        }
        b = base(2, QS_F_NEED_HIDDEN);
        {
            size_t len = bframe(&b);
            const uint32_t one = QS_BR_MTP_FILL;
            memcpy(buf + sizeof(qs_bstep) + offsetof(qs_brow, rflags), &one, 4);
            CHECK(qs_bstep_parse(buf, len, 0, 0, &v) == QS_PE_HEAD, "QS_BR_MTP_FILL is refused on a non-last stage");
        }
        b = base(2, QS_F_LOGITS); b.slots[0] = QS_MAX_SLOTS;
        CHECK(qs_bstep_parse(buf, bframe(&b), 1, 0, &v) == QS_PE_BATCH, "a slot out of range is refused");
        b = base(3, QS_F_LOGITS); b.bpos_shift = 1;
        CHECK(qs_bstep_parse(buf, bframe(&b), 1, 0, &v) == QS_PE_BOUNDARY, "boundary row position != row pos0 is refused");
        b = base(3, QS_F_LOGITS); b.bn_rows = 2;
        CHECK(qs_bstep_parse(buf, bframe(&b), 1, 0, &v) == QS_PE_BOUNDARY, "boundary rows != n_rows is refused");
        b = base(2, QS_F_LOGITS); b.bflags = P36_RPC_F_VERIFY;
        CHECK(qs_bstep_parse(buf, bframe(&b), 1, 0, &v) == QS_PE_BOUNDARY, "a verify boundary is refused");
        b = base(2, QS_F_SAMPLE); b.extra_len[1] = sizeof(qs_sample_req) - 4u;
        CHECK(qs_bstep_parse(buf, bframe(&b), 1, 0, &v) == QS_PE_SAMPLE, "a short sample request is refused");
        b = base(2, QS_F_SAMPLE);
        { qs_sample_req q = req(QS_SF_BIAS_SET, 3, 1); memcpy(b.extra[0], &q, sizeof(q)); }   /* says 3 pairs, carries none */
        CHECK(qs_bstep_parse(buf, bframe(&b), 1, 0, &v) == QS_PE_SAMPLE, "bias count != extra_len is refused");
        b = base(2, QS_F_SAMPLE);
        { qs_sample_req q = req(QS_SF_JSON, 0, 1); memcpy(b.extra[1], &q, sizeof(q)); }
        CHECK(qs_bstep_parse(buf, bframe(&b), 1, 0, &v) == QS_PE_SAMPLE, "QS_SF_JSON in a batch row is refused (JSON rows run as single STEPs)");
        CHECK(qs_bstep_parse(buf, 10, 1, 0, &v) == QS_PE_SHORT, "shorter than the header");
        b = base(2, QS_F_LOGITS);
        CHECK(qs_bstep_parse(buf, 16 + 20, 1, 0, &v) == QS_PE_SHORT, "rows cut off");
        qs_step_view sv;
        b = base(2, QS_F_LOGITS);
        CHECK(qs_step_parse(buf, bframe(&b), 1, 0, &sv) != 0, "a batch frame never parses as a STEP");
    }
    /* reply sizes */
    CHECK(qs_breply_body_len(QS_F_SAMPLE | QS_F_PRIO, 4, 1000) == 4u * sizeof(qs_sample_res), "SAMPLE body = rows x 16");
    CHECK(qs_breply_body_len(QS_F_LOGITS, 3, 1000) == 4u, "LOGITS body = one ack");
    CHECK(qs_breply_body_len(QS_F_LOGITS_OUT, 2, 1000) == 2u * 1000u * 4u, "LOGITS_OUT body = rows x vocab f32");
    CHECK(qs_breply_body_len(QS_F_TOP2, 3, 1000) == 24u, "TOP2 body = rows x 2 i32");
    CHECK(QS_BSTEP_MAGIC >= QS_MAX_SLOTS, "a batch echo cannot read as a STEP slot");
    /* capability bits */
    CHECK(qs_caps_batch(QS_CAP_BATCH) && !qs_caps_batch(0u) && !qs_caps_batch(qs_caps_make(1, 5)), "batch bit alone");
    CHECK(qs_caps_mtp(qs_caps_make(1, 5) | QS_CAP_BATCH) && qs_caps_mtp_draft(qs_caps_make(1, 5) | QS_CAP_BATCH) == 5,
          "the batch bit leaves the MTP bits alone");
    CHECK(!qs_caps_mtp(QS_CAP_BATCH), "batch without MTP is no MTP");
    /* the bit means "batches will run": not with MTP sessions, not when disabled */
    CHECK(qs_caps_batch_bit(0, 0) == QS_CAP_BATCH, "no-MTP worker advertises batching");
    CHECK(qs_caps_batch_bit(1, 0) == 0u && !qs_caps_batch(qs_caps_make(1, 5) | qs_caps_batch_bit(1, 0)),
          "an MTP worker does not advertise batching");
    CHECK(qs_caps_batch_bit(0, 1) == 0u, "P36_QSTAGE_BATCH=0 hides it");
    /* group size: ceil(R / S) clamped */
    CHECK(qs_batch_group(1, 2, 4) == 1 && qs_batch_group(2, 2, 4) == 1, "np1, np2: singles");
    CHECK(qs_batch_group(3, 2, 4) == 2 && qs_batch_group(4, 2, 4) == 2, "np3, np4: groups of 2");
    CHECK(qs_batch_group(8, 2, 4) == 4 && qs_batch_group(16, 2, 4) == 4, "np8: groups of 4, clamped");
    CHECK(qs_batch_group(4, 2, 1) == 1 && qs_batch_group(4, 1, 4) == 4 && qs_batch_group(4, 2, 9) == 2 && qs_batch_group(0, 0, 0) == 1,
          "cap 1 = off, split 1 = one group, bad args clamp");
    /* pick lane */
    {
        qs_qent q[8];
        q[0] = st(0, 0); q[1] = bt((1u << 1) | (1u << 2), 1);
        CHECK(qs_pick(q, 2) == 1, "a prio batch of slots 1,2 overtakes a slot-0 chunk");
        q[0] = st(2, 0); q[1] = bt((1u << 1) | (1u << 2), 1);
        CHECK(qs_pick(q, 2) == 0, "a batch never passes an older frame of one of its slots");
        q[0] = bt((1u << 1) | (1u << 2), 0); q[1] = st(2, 1); q[2] = st(3, 1);
        CHECK(qs_pick(q, 3) == 2, "a queued batch blocks its own slots' later steps, not others");
        q[0] = st(0, 0); q[1] = ctl(); q[2] = bt(1u << 1, 1);
        CHECK(qs_pick(q, 3) == 0, "a batch does not pass a control frame");
        q[0] = bt(0u, 0); q[1] = st(1, 1);
        CHECK(qs_pick(q, 2) == 0, "an unparsable batch (mask 0) blocks every slot");
        q[0] = st(0, 0); q[1] = bt(1u << 3, 1);
        CHECK(qs_has_runnable_prio(q, 2) == 1, "a prio batch is runnable");
        q[0] = st(0, 0); q[1] = st(1, 1);
        CHECK(qs_pick(q, 2) == 1 && qs_pick_bits(&q[0]) == 1u && qs_pick_bits(&q[1]) == 2u && qs_pick_bits(&(qs_qent){ 31u, 0, 0, 0, 0 }) == 0u,
              "STEP behaviour unchanged");
    }
    free(buf); free(vec);
    if (fails) { fprintf(stderr, "test_qs_batch: %d failure(s)\n", fails); return 1; }
    printf("test_qs_batch: ok\n");
    return 0;
}
