/* Unit test of the Qwen4 stage checkpoint record format (src/core/p36_q4snap_fmt.h).  No model, no GPU.
 * Expected sizes are computed by hand from the Qwen4-35B-A3B shapes: 40 layers, attention at
 * (il+1)%4==0, q8_0 K/V rows 544 B, QSA 1024 blocks (ctx 4096), GDN conv 3 x 8192 f32, state 128x128x32. */
#include <stdio.h>
#include <string.h>

#include "../src/core/p36_q4snap_fmt.h"

static int g_fail, g_pass;
#define CHECK(c, ...) do { if (c) g_pass++; else { g_fail++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static p36_q4sc_geom geom(int f16) {
    p36_q4sc_geom g;
    memset(&g, 0, sizeof(g));
    g.n_layer = 40;
    for (uint32_t il = 0; il < 40; il++) if ((il + 1u) % 4u == 0u) g.attn_mask |= 1ull << il;
    g.k_row = g.v_row = g.mtp_k_row = g.mtp_v_row = 544;
    g.qsa_blocks = 1024;
    g.pool_q8_block = 128;
    g.pool_sc_block = 4;
    g.kraw_bytes = 2048;
    g.conv_bytes = 3u * 8192u * 4u;
    g.state_bytes = 128ull * 128u * 32u * (f16 ? 2u : 4u);
    g.ple_bytes = 9ull * 8192u * 4u;
    g.hc_bytes = 8192ull * 4u;
    g.embd_bytes = 2048ull * 4u;
    g.logits_bytes = 248320ull * 4u;
    return g;
}

static p36_q4sc_hdr hdr(uint32_t lo, uint32_t hi, uint32_t rows, uint32_t from, uint32_t parts, uint32_t flags) {
    p36_q4sc_hdr h;
    memset(&h, 0, sizeof(h));
    h.magic = P36_Q4SC_MAGIC; h.version = P36_Q4SC_VERSION_1; h.il_start = lo; h.il_end = hi; h.rows = rows;
    h.kv_from = from; h.type_k = 8; h.type_v = 8; h.parts = parts; h.flags = flags; h.ctx = 4096; h.prefill_cap = 1024;
    h.cfg_hash = 0x0123456789abcdefull;
    return h;
}

/* field-wise compare (the struct has tail padding since mtp_end, so memcmp would read indeterminate bytes) */
static int hdr_eq(const p36_q4sc_hdr *a, const p36_q4sc_hdr *b) {
    return a->magic == b->magic && a->version == b->version && a->il_start == b->il_start && a->il_end == b->il_end &&
           a->rows == b->rows && a->kv_from == b->kv_from && a->type_k == b->type_k && a->type_v == b->type_v &&
           a->parts == b->parts && a->flags == b->flags && a->ctx == b->ctx && a->prefill_cap == b->prefill_cap &&
           a->cfg_hash == b->cfg_hash && a->mtp_end == b->mtp_end;
}

/* card #280: the same header as version 2 with an MTP KV watermark */
static p36_q4sc_hdr v2(p36_q4sc_hdr h, uint32_t mtp_end) {
    h.version = P36_Q4SC_VERSION_2;
    h.mtp_end = mtp_end;
    return h;
}

int main(void) {
    const p36_q4sc_geom g = geom(1), g32 = geom(0);
    const uint32_t KT = P36_Q4SC_PART_KV | P36_Q4SC_PART_TAIL;
    const uint32_t LASTF = P36_Q4SC_F_QSA | P36_Q4SC_F_STATE_F16 | P36_Q4SC_F_LAST | P36_Q4SC_F_MTP |
                           P36_Q4SC_F_QSA_MTP | P36_Q4SC_F_LAST_H_RAW | P36_Q4SC_F_LOGITS;

    /* header round trip, 64-bit hash split */
    {
        p36_q4sc_hdr a = hdr(20, 40, 2006, 0, KT, LASTF), b;
        uint32_t w[P36_Q4SC_HDR_WORDS];
        p36_q4sc_hdr_pack(&a, w);
        p36_q4sc_hdr_unpack(w, &b);
        CHECK(hdr_eq(&a, &b), "header pack/unpack round trip");
        CHECK(w[12] == 0x89abcdefu && w[13] == 0x01234567u, "config hash words %08x %08x", w[12], w[13]);
        CHECK(p36_q4sc_hdr_check(&a, 40) == NULL, "valid last-stage header rejected: %s", p36_q4sc_hdr_check(&a, 40));
    }
    /* sizes: [0,20) first stage with PLE, rows 2006 (QSA block 501 half full), base record */
    {
        p36_q4sc_hdr h = hdr(0, 20, 2006, 0, KT, P36_Q4SC_F_QSA | P36_Q4SC_F_STATE_F16 | P36_Q4SC_F_PLE);
        CHECK(p36_q4sc_nblk(2006, 1024) == 502, "nblk 2006 -> %u", p36_q4sc_nblk(2006, 1024));
        CHECK(p36_q4sc_kv_bytes(&h, &g) == 11243960ull, "[0,20) KV %llu", (unsigned long long)p36_q4sc_kv_bytes(&h, &g));
        CHECK(p36_q4sc_tail_bytes(&h, &g) == 17508352ull, "[0,20) tail %llu", (unsigned long long)p36_q4sc_tail_bytes(&h, &g));
        CHECK(p36_q4sc_bytes(&h, &g) == 28752368ull, "[0,20) total %llu", (unsigned long long)p36_q4sc_bytes(&h, &g));
    }
    /* [20,40) last stage: MTP KV, pool 40, last_h, raw, kraw 40, logits */
    {
        p36_q4sc_hdr h = hdr(20, 40, 2006, 0, KT, LASTF);
        CHECK(p36_q4sc_kv_bytes(&h, &g) == 13492752ull, "[20,40) KV %llu", (unsigned long long)p36_q4sc_kv_bytes(&h, &g));
        CHECK(p36_q4sc_tail_bytes(&h, &g) == 18257920ull, "[20,40) tail %llu", (unsigned long long)p36_q4sc_tail_bytes(&h, &g));
        CHECK(p36_q4sc_bytes(&h, &g) == 31750728ull, "[20,40) total %llu", (unsigned long long)p36_q4sc_bytes(&h, &g));
        h.flags &= ~(uint32_t)P36_Q4SC_F_LOGITS;
        CHECK(p36_q4sc_bytes(&h, &g) == 31750728ull - 993280ull, "[20,40) without logits");
    }
    /* KV delta from 1984 to 2006: 22 rows, blocks 496..501 (6) */
    {
        p36_q4sc_hdr h = hdr(20, 40, 2006, 1984, P36_Q4SC_PART_KV, LASTF);
        CHECK(p36_q4sc_bytes(&h, &g) == 148424ull, "[20,40) KV delta %llu", (unsigned long long)p36_q4sc_bytes(&h, &g));
        CHECK(p36_q4sc_hdr_check(&h, 40) == NULL, "delta header rejected");
    }
    /* 3-stage split: [0,1) one GDN layer no PLE; [1,21) holds PLE */
    {
        p36_q4sc_hdr a = hdr(0, 1, 2006, 0, P36_Q4SC_PART_TAIL, P36_Q4SC_F_QSA | P36_Q4SC_F_STATE_F16);
        CHECK(p36_q4sc_bytes(&a, &g) == 56ull + 1146880ull, "[0,1) tail %llu", (unsigned long long)p36_q4sc_bytes(&a, &g));
        p36_q4sc_hdr b = hdr(1, 21, 2006, 0, P36_Q4SC_PART_TAIL, P36_Q4SC_F_QSA | P36_Q4SC_F_STATE_F16 | P36_Q4SC_F_PLE);
        CHECK(p36_q4sc_bytes(&b, &g) == 56ull + 17508352ull, "[1,21) tail %llu", (unsigned long long)p36_q4sc_bytes(&b, &g));
    }
    /* f32 GDN state, no QSA (ctx <= 2048): no kraw tails, no pool */
    {
        p36_q4sc_hdr a = hdr(0, 20, 100, 0, P36_Q4SC_PART_TAIL, 0);
        CHECK(p36_q4sc_bytes(&a, &g32) == 56ull + 32931840ull, "f32 tail %llu", (unsigned long long)p36_q4sc_bytes(&a, &g32));
        p36_q4sc_geom gn = g;
        gn.qsa_blocks = 0;
        p36_q4sc_hdr b = hdr(0, 20, 100, 0, P36_Q4SC_PART_KV, 0);
        CHECK(p36_q4sc_bytes(&b, &gn) == 56ull + 544000ull, "no-QSA KV %llu", (unsigned long long)p36_q4sc_bytes(&b, &gn));
    }
    /* refusals */
    {
        struct { const char *what; p36_q4sc_hdr h; } bad[16];
        int n = 0;
        p36_q4sc_hdr ok = hdr(0, 20, 2006, 0, KT, P36_Q4SC_F_QSA);
        bad[n].what = "magic"; bad[n].h = ok; bad[n++].h.magic = 0;
        bad[n].what = "version"; bad[n].h = ok; bad[n++].h.version = 3;
        bad[n].what = "empty range"; bad[n].h = ok; bad[n++].h.il_end = 0;
        bad[n].what = "range past n_layer"; bad[n].h = ok; bad[n].h.il_end = 41; bad[n++].h.flags |= P36_Q4SC_F_LAST;
        bad[n].what = "no parts"; bad[n].h = ok; bad[n++].h.parts = 0;
        bad[n].what = "unknown part"; bad[n].h = ok; bad[n++].h.parts = 4;
        bad[n].what = "unknown flag"; bad[n].h = ok; bad[n++].h.flags |= 256u;
        bad[n].what = "last range without LAST"; bad[n].h = ok; bad[n++].h.il_end = 40;
        bad[n].what = "LAST on a middle range"; bad[n].h = ok; bad[n++].h.flags |= P36_Q4SC_F_LAST;
        bad[n].what = "MTP on a middle range"; bad[n].h = ok; bad[n++].h.flags |= P36_Q4SC_F_MTP;
        bad[n].what = "QSA_MTP without QSA"; bad[n].h = hdr(20, 40, 2006, 0, KT, P36_Q4SC_F_LAST | P36_Q4SC_F_QSA_MTP); n++;
        bad[n].what = "rows 0"; bad[n].h = ok; bad[n++].h.rows = 0;
        bad[n].what = "rows >= ctx"; bad[n].h = ok; bad[n++].h.rows = 4096;
        bad[n].what = "kv_from not 32-aligned"; bad[n].h = ok; bad[n++].h.kv_from = 1000;
        bad[n].what = "kv_from past rows"; bad[n].h = ok; bad[n++].h.kv_from = 2016;
        for (int i = 0; i < n; i++) CHECK(p36_q4sc_hdr_check(&bad[i].h, 40) != NULL, "refusal not raised: %s", bad[i].what);
        CHECK(p36_q4sc_hdr_check(&ok, 40) == NULL, "valid header rejected");
    }
    /* matching a stored header to the loading session */
    {
        p36_q4sc_hdr want = hdr(20, 40, 2006, 0, KT, LASTF & ~(uint32_t)P36_Q4SC_F_LOGITS);
        p36_q4sc_hdr got = hdr(20, 40, 2006, 0, KT, LASTF);
        CHECK(p36_q4sc_hdr_match(&got, &want) == NULL, "LOGITS must not be compared");
        p36_q4sc_hdr x = got; x.ctx = 8192;           CHECK(p36_q4sc_hdr_match(&x, &want) != NULL, "ctx mismatch accepted");
        x = got; x.cfg_hash ^= 1u;                    CHECK(p36_q4sc_hdr_match(&x, &want) != NULL, "config hash mismatch accepted");
        x = got; x.il_start = 21;                     CHECK(p36_q4sc_hdr_match(&x, &want) != NULL, "range mismatch accepted");
        x = got; x.type_v = 2;                        CHECK(p36_q4sc_hdr_match(&x, &want) != NULL, "KV type mismatch accepted");
        x = got; x.prefill_cap = 512;                 CHECK(p36_q4sc_hdr_match(&x, &want) != NULL, "prefill cap mismatch accepted");
        x = got; x.flags &= ~(uint32_t)P36_Q4SC_F_STATE_F16; CHECK(p36_q4sc_hdr_match(&x, &want) != NULL, "GDN precision mismatch accepted");
    }
    /* ---- card #280: version 2 = + MTP KV watermark ---- */
    const uint64_t MTP_ROW = 544u + 544u;   /* MTP K + V row */
    /* header + extension round trip; the extension is read only for version 2 */
    {
        p36_q4sc_hdr a = v2(hdr(20, 40, 2006, 0, KT, LASTF), 1999), b;
        uint32_t w[P36_Q4SC_HDR_WORDS + P36_Q4SC_EXT_WORDS];
        p36_q4sc_hdr_pack(&a, w);
        p36_q4sc_ext_pack(&a, w + P36_Q4SC_HDR_WORDS);
        p36_q4sc_hdr_unpack(w, &b);
        CHECK(b.mtp_end == 0u, "unpack of the 14 header words alone leaves mtp_end 0");
        CHECK(p36_q4sc_ext_words(b.version) == 4u && p36_q4sc_ext_words(P36_Q4SC_VERSION_1) == 0u, "extension words by version");
        CHECK(p36_q4sc_ext_unpack(w + P36_Q4SC_HDR_WORDS, &b) == NULL, "valid extension rejected");
        CHECK(hdr_eq(&a, &b), "v2 header + extension round trip");
        CHECK(w[P36_Q4SC_HDR_WORDS] == 1999u, "extension word 0 = mtp_end (%u)", w[P36_Q4SC_HDR_WORDS]);
        CHECK(p36_q4sc_hdr_check(&b, 40) == NULL, "valid v2 header rejected: %s", p36_q4sc_hdr_check(&b, 40));
        w[P36_Q4SC_HDR_WORDS + 2] = 7u;
        CHECK(p36_q4sc_ext_unpack(w + P36_Q4SC_HDR_WORDS, &b) != NULL, "non-zero reserved extension word accepted");
        CHECK(p36_q4sc_hdr_bytes(&a) == 72u && p36_q4sc_hdr_bytes(&b) == 72u, "v2 header bytes");
        p36_q4sc_hdr c1 = hdr(20, 40, 2006, 0, KT, LASTF);
        CHECK(p36_q4sc_hdr_bytes(&c1) == 56u, "v1 header bytes unchanged");
    }
    /* size accounting: the v2 MTP KV holds rows [kv_from, mtp_end) only; everything else as v1 */
    {
        p36_q4sc_hdr h1 = hdr(20, 40, 2006, 0, KT, LASTF);
        p36_q4sc_hdr h = v2(h1, 2006);   /* complete MTP KV: v1 bytes + 16 B extension */
        CHECK(p36_q4sc_mtp_rows(&h1) == 2006u && p36_q4sc_mtp_rows(&h) == 2006u, "MTP rows complete");
        CHECK(p36_q4sc_kv_bytes(&h, &g) == 13492752ull, "v2 [20,40) KV %llu", (unsigned long long)p36_q4sc_kv_bytes(&h, &g));
        CHECK(p36_q4sc_bytes(&h, &g) == 31750728ull + 16ull, "v2 [20,40) total %llu", (unsigned long long)p36_q4sc_bytes(&h, &g));
        h = v2(h1, 1000);                /* hole at 1000: 1006 MTP rows fewer */
        CHECK(p36_q4sc_mtp_rows(&h) == 1000u, "MTP rows to the watermark");
        CHECK(p36_q4sc_bytes(&h, &g) == 31750744ull - 1006ull * MTP_ROW, "v2 hole total %llu", (unsigned long long)p36_q4sc_bytes(&h, &g));
        CHECK(p36_q4sc_bytes(&h, &g) == 30656216ull, "v2 hole total by hand");
        h = v2(h1, 0);                   /* watermark 0: no MTP rows at all */
        CHECK(p36_q4sc_bytes(&h, &g) == 29568216ull, "v2 watermark 0 total %llu", (unsigned long long)p36_q4sc_bytes(&h, &g));
        p36_q4sc_hdr d1 = hdr(20, 40, 2006, 1984, P36_Q4SC_PART_KV, LASTF);
        p36_q4sc_hdr d = v2(d1, 2006);   /* KV delta from 1984 */
        CHECK(p36_q4sc_bytes(&d, &g) == 148424ull + 16ull, "v2 delta %llu", (unsigned long long)p36_q4sc_bytes(&d, &g));
        d = v2(d1, 1990);
        CHECK(p36_q4sc_bytes(&d, &g) == 131032ull, "v2 delta, watermark 1990: %llu", (unsigned long long)p36_q4sc_bytes(&d, &g));
        d = v2(d1, 1000);                /* watermark below kv_from: no MTP rows in this part */
        CHECK(p36_q4sc_mtp_rows(&d) == 0u && p36_q4sc_bytes(&d, &g) == 124504ull, "v2 delta, watermark below kv_from: %llu",
              (unsigned long long)p36_q4sc_bytes(&d, &g));
        p36_q4sc_hdr t = v2(hdr(20, 40, 2006, 0, P36_Q4SC_PART_TAIL, LASTF), 2006);   /* tail only: + extension */
        p36_q4sc_hdr t1 = hdr(20, 40, 2006, 0, P36_Q4SC_PART_TAIL, LASTF);
        CHECK(p36_q4sc_bytes(&t, &g) == p36_q4sc_bytes(&t1, &g) + 16ull, "v2 tail = v1 tail + 16");
        p36_q4sc_hdr s1 = hdr(0, 20, 2006, 0, KT, P36_Q4SC_F_QSA | P36_Q4SC_F_STATE_F16 | P36_Q4SC_F_PLE);
        CHECK(p36_q4sc_bytes(&s1, &g) == 28752368ull, "S1 record (no MTP, written as v1) unchanged");
    }
    /* v2 refusals */
    {
        p36_q4sc_hdr x = hdr(20, 40, 2006, 0, KT, LASTF);
        x.mtp_end = 5;
        CHECK(p36_q4sc_hdr_check(&x, 40) != NULL, "watermark in a v1 record accepted");
        x = v2(hdr(20, 40, 2006, 0, KT, LASTF), 2007);
        CHECK(p36_q4sc_hdr_check(&x, 40) != NULL, "watermark past rows accepted");
        x = v2(hdr(20, 40, 2006, 0, KT, P36_Q4SC_F_LAST | P36_Q4SC_F_QSA), 100);
        CHECK(p36_q4sc_hdr_check(&x, 40) != NULL, "watermark without an MTP KV accepted");
        x = v2(hdr(20, 40, 2006, 0, KT, P36_Q4SC_F_LAST | P36_Q4SC_F_QSA), 0);
        CHECK(p36_q4sc_hdr_check(&x, 40) == NULL, "v2 without MTP and watermark 0 rejected");
    }
    /* watermark after a load: old records give a hole, chains give min(tail, restored prefix) */
    {
        p36_q4sc_hdr o = hdr(20, 40, 2006, 0, KT, LASTF);   /* a record written before card #280 */
        uint32_t cov = p36_q4sc_mtp_cov_after_kv(777u, &o);
        CHECK(cov == 0u && p36_q4sc_mtp_end_after_tail(cov, &o) == 0u, "v1 record: hole recorded (watermark 0)");
        p36_q4sc_hdr a = v2(o, 2006);
        cov = p36_q4sc_mtp_cov_after_kv(0u, &a);
        CHECK(p36_q4sc_mtp_end_after_tail(cov, &a) == 2006u, "v2 complete: watermark = rows");
        a = v2(o, 1000);
        cov = p36_q4sc_mtp_cov_after_kv(0u, &a);
        CHECK(p36_q4sc_mtp_end_after_tail(cov, &a) == 1000u, "v2 with a hole: the hole is kept");
        /* p36_ckpt chain: KV from 0 at 1984, KV delta from 1984 at 2006, tail at 2006 */
        p36_q4sc_hdr kA = v2(hdr(20, 40, 1984, 0, P36_Q4SC_PART_KV, LASTF), 1984);
        p36_q4sc_hdr kB = v2(hdr(20, 40, 2006, 1984, P36_Q4SC_PART_KV, LASTF), 2006);
        p36_q4sc_hdr tl = v2(hdr(20, 40, 2006, 0, P36_Q4SC_PART_TAIL, LASTF), 2006);
        cov = p36_q4sc_mtp_cov_after_kv(p36_q4sc_mtp_cov_after_kv(0u, &kA), &kB);
        CHECK(cov == 2006u && p36_q4sc_mtp_cov_after_kv(cov, &tl) == 2006u && p36_q4sc_mtp_end_after_tail(cov, &tl) == 2006u,
              "chain: watermark 2006 (cov %u)", cov);
        p36_q4sc_hdr kA1 = hdr(20, 40, 1984, 0, P36_Q4SC_PART_KV, LASTF);   /* old base part, new delta */
        cov = p36_q4sc_mtp_cov_after_kv(p36_q4sc_mtp_cov_after_kv(0u, &kA1), &kB);
        CHECK(p36_q4sc_mtp_end_after_tail(cov, &tl) == 0u, "chain on a v1 base: hole (cov %u)", cov);
        p36_q4sc_hdr kAh = v2(hdr(20, 40, 1984, 0, P36_Q4SC_PART_KV, LASTF), 1000);   /* base with a hole at 1000 */
        p36_q4sc_hdr kBh = v2(hdr(20, 40, 2006, 1984, P36_Q4SC_PART_KV, LASTF), 2006);
        cov = p36_q4sc_mtp_cov_after_kv(p36_q4sc_mtp_cov_after_kv(0u, &kAh), &kBh);
        CHECK(p36_q4sc_mtp_end_after_tail(cov, &tl) == 1000u, "chain: a tail never claims rows no part brought (%u)",
              p36_q4sc_mtp_end_after_tail(cov, &tl));
        p36_q4sc_hdr kBc = v2(hdr(20, 40, 2006, 1984, P36_Q4SC_PART_KV, LASTF), 1500);   /* cut below the delta */
        p36_q4sc_hdr tc = v2(hdr(20, 40, 2006, 0, P36_Q4SC_PART_TAIL, LASTF), 1500);
        cov = p36_q4sc_mtp_cov_after_kv(p36_q4sc_mtp_cov_after_kv(0u, &kA), &kBc);
        CHECK(cov == 1984u && p36_q4sc_mtp_end_after_tail(cov, &tc) == 1500u, "chain: watermark cut below the delta (cov %u)", cov);
        CHECK(p36_q4sc_mtp_end_after_tail(0u, &tl) == 0u, "tail alone (no KV part loaded): hole");
    }
    /* card #280 fix (gate run_20261212-074545 phase C): a v1 record written by 0188bae4 with the OLD F_MTP meaning (the
     * fill switch at the save) goes through the loader's steps of p36_qwen4_stage_load: header words -> unpack ->
     * check -> match against the loader's want (F_MTP = the runtime has an MTP KV) -> size -> watermark. */
    {
        const uint32_t BASE = P36_Q4SC_F_QSA | P36_Q4SC_F_STATE_F16 | P36_Q4SC_F_LAST | P36_Q4SC_F_QSA_MTP |
                              P36_Q4SC_F_LAST_H_RAW;
        p36_q4sc_hdr want = hdr(22, 40, 30720, 0, KT, BASE | P36_Q4SC_F_MTP);   /* MTP worker, any fill switch state */
        want.version = P36_Q4SC_VERSION_2;
        p36_q4sc_hdr want_nomtp = hdr(22, 40, 30720, 0, KT, BASE);              /* --no-mtp worker */
        want_nomtp.version = P36_Q4SC_VERSION_2;
        want.ctx = want_nomtp.ctx = 131072;   /* the gate's ctx: 30720 rows need ctx > rows */
        for (int with_mtp = 0; with_mtp < 2; with_mtp++) {
            /* the old writer: F_MTP only when the last step had the fill on; LOGITS present */
            p36_q4sc_hdr old = hdr(22, 40, 30720, 0, KT, BASE | P36_Q4SC_F_LOGITS | (with_mtp ? P36_Q4SC_F_MTP : 0u));
            old.ctx = 131072;
            uint32_t w[P36_Q4SC_HDR_WORDS];
            p36_q4sc_hdr_pack(&old, w);
            p36_q4sc_hdr got;
            p36_q4sc_hdr_unpack(w, &got);
            CHECK(p36_q4sc_ext_words(got.version) == 0u, "v1: no extension to read");
            CHECK(p36_q4sc_hdr_check(&got, 40) == NULL, "v1 (fill %s at save) rejected by the check", with_mtp ? "on" : "off");
            const char *m = p36_q4sc_hdr_match(&got, &want);
            CHECK(m == NULL, "v1 record (fill %s at save) refused by an MTP worker: %s", with_mtp ? "on" : "off", m ? m : "");
            CHECK(p36_q4sc_bytes(&got, &g) == p36_q4sc_bytes(&old, &g), "v1 size from the words");
            CHECK(p36_q4sc_mtp_rows(&got) == (with_mtp ? 30720u : 0u), "v1 MTP rows read: %u", p36_q4sc_mtp_rows(&got));
            const uint32_t cov = p36_q4sc_mtp_cov_after_kv(0u, &got);
            CHECK(p36_q4sc_mtp_end_after_tail(cov, &got) == 0u, "v1 load gives watermark 0 (hole recorded)");
            const char *n = p36_q4sc_hdr_match(&got, &want_nomtp);
            if (with_mtp) CHECK(n != NULL, "v1 record with MTP rows accepted by a runtime without an MTP KV");
            else CHECK(n == NULL, "v1 record without MTP refused by a --no-mtp worker: %s", n ? n : "");
        }
        /* v1 never relaxes anything else */
        p36_q4sc_hdr x = hdr(22, 40, 30720, 0, KT, (BASE | P36_Q4SC_F_MTP) & ~(uint32_t)P36_Q4SC_F_STATE_F16);
        x.ctx = 131072;
        CHECK(p36_q4sc_hdr_match(&x, &want) != NULL, "v1: GDN precision mismatch accepted");
        /* v2 stays strict on F_MTP: a v2 record and the runtime agree on the allocation */
        p36_q4sc_hdr v = v2(hdr(22, 40, 30720, 0, KT, BASE), 0);
        v.ctx = 131072;
        CHECK(p36_q4sc_hdr_match(&v, &want) != NULL, "v2 without MTP accepted by an MTP runtime");
        v = v2(hdr(22, 40, 30720, 0, KT, BASE | P36_Q4SC_F_MTP), 30720);
        v.ctx = 131072;
        CHECK(p36_q4sc_hdr_match(&v, &want) == NULL, "v2 with MTP refused by an MTP runtime");
    }
    printf("test_q4snap_fmt: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
