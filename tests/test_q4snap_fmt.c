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
    h.magic = P36_Q4SC_MAGIC; h.version = P36_Q4SC_VERSION; h.il_start = lo; h.il_end = hi; h.rows = rows;
    h.kv_from = from; h.type_k = 8; h.type_v = 8; h.parts = parts; h.flags = flags; h.ctx = 4096; h.prefill_cap = 1024;
    h.cfg_hash = 0x0123456789abcdefull;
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
        CHECK(memcmp(&a, &b, sizeof(a)) == 0, "header pack/unpack round trip");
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
        bad[n].what = "version"; bad[n].h = ok; bad[n++].h.version = 2;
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
    printf("test_q4snap_fmt: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
