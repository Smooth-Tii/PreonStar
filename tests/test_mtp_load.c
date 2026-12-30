/* Unit test of MTP by load (rebase/mtp_by_load/DESIGN.md): the depth table (parse, lookup, format, draft cap), the
 * per-request switching state machine, the forced replay schedule, and the MTP KV fill bookkeeping across spec cycles
 * and batched plain rows (QS_BR_MTP_FILL through a real QS_STEP_BATCH frame, the capability bits, the coordinator's
 * row rule, the worker's and the coordinator's watermarks). Pure headers: no engine, no GPU. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/p36_mtp_load.h"
#include "../src/p36_qstage_proto.h"
#include "../src/p36_qstage_sample.h"

static int fails;
#define CHECK(c, msg) do { if (!(c)) { fprintf(stderr, "FAIL: %s\n", msg); fails++; } } while (0)

static void test_table(void) {
    p36_mtp_load_table t;
    char err[128], txt[160];
    CHECK(p36_mtp_load_parse("default", &t, err, sizeof(err)) == 0 && t.on, "default parses");
    for (int n = 1; n <= P36_MTP_LOAD_MAX_N; n++)
        CHECK(p36_mtp_load_k(&t, n) == P36_MTP_LOAD_D, "default: MTP (d) at every stream count (SPEED_2NODE v3.0)");
    CHECK(p36_mtp_load_k(&t, 0) == P36_MTP_LOAD_D && p36_mtp_load_k(&t, -3) == P36_MTP_LOAD_D, "n < 1 reads as 1");
    CHECK(p36_mtp_load_k(&t, 99) == P36_MTP_LOAD_D, "n above the table reads as the largest entry");
    p36_mtp_load_format(&t, txt, sizeof(txt));
    CHECK(!strcmp(txt, "1:d"), "default formats as 1:d");
    p36_mtp_load_table t2;
    CHECK(p36_mtp_load_parse("1:d,2:d,3:d,4:d", &t2, err, sizeof(err)) == 0 && !memcmp(&t, &t2, sizeof(t)),
          "default == 1:d,2:d,3:d,4:d");
    CHECK(p36_mtp_load_parse("strong", &t2, err, sizeof(err)) == 0 && !memcmp(&t, &t2, sizeof(t)), "strong == default");
    CHECK(p36_mtp_load_parse("weak", &t, err, sizeof(err)) == 0 && t.on && p36_mtp_load_k(&t, 1) == P36_MTP_LOAD_D &&
          p36_mtp_load_k(&t, 2) == 0 && p36_mtp_load_k(&t, 4) == 0 && p36_mtp_load_k(&t, 16) == 0,
          "weak (nf4b-class): MTP at 1 stream, plain batched from 2");
    p36_mtp_load_format(&t, txt, sizeof(txt));
    CHECK(!strcmp(txt, "1:d,2:0"), "weak formats as 1:d,2:0");
    CHECK(p36_mtp_load_parse(txt, &t2, err, sizeof(err)) == 0 && !memcmp(&t, &t2, sizeof(t)), "format round trip");

    CHECK(p36_mtp_load_parse("1:3,2:2,4:0", &t, err, sizeof(err)) == 0, "explicit table parses");
    CHECK(p36_mtp_load_k(&t, 1) == 3 && p36_mtp_load_k(&t, 2) == 2 && p36_mtp_load_k(&t, 3) == 2 && p36_mtp_load_k(&t, 4) == 0 &&
          p36_mtp_load_k(&t, 16) == 0, "an entry holds up to the next key");
    CHECK(p36_mtp_load_parse("1:0", &t, err, sizeof(err)) == 0 && p36_mtp_load_k(&t, 1) == 0 && t.on, "all-plain table");
    CHECK(p36_mtp_load_parse("fixed", &t, err, sizeof(err)) == 0 && !t.on && p36_mtp_load_k(&t, 1) == P36_MTP_LOAD_D,
          "fixed = off");
    CHECK(p36_mtp_load_parse("off", &t, err, sizeof(err)) == 0 && !t.on, "off = fixed");
    p36_mtp_load_format(&t, txt, sizeof(txt));
    CHECK(!strcmp(txt, "fixed"), "fixed formats as fixed");

    const char *bad[] = { "", "2:d", "1:d,1:0", "1:d,3:0,2:0", "1:17", "1:-1", "1:x", "1:d,", "1:d;2:0", "0:d", "17:0",
                          "1", "1:", ":d", "1:d,2" };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        char m[96];
        snprintf(m, sizeof(m), "table '%s' is refused", bad[i]);
        CHECK(p36_mtp_load_parse(bad[i], &t, err, sizeof(err)) == -1 && !t.on && err[0], m);
    }
    CHECK(p36_mtp_load_parse(NULL, &t, NULL, 0) == -1, "NULL is refused without an err buffer");

    /* draft cap: d, or k at or above the worker's depth = 0 (the fixed-mode bytes); else k + 1 verify rows */
    CHECK(p36_mtp_load_draft_cap(P36_MTP_LOAD_D, 5) == 0u, "d = the worker's own cap");
    CHECK(p36_mtp_load_draft_cap(5, 5) == 0u && p36_mtp_load_draft_cap(9, 5) == 0u, "k >= worker depth = the worker's own cap");
    CHECK(p36_mtp_load_draft_cap(1, 5) == 2u && p36_mtp_load_draft_cap(4, 5) == 5u, "k < worker depth = k + 1 rows");
    CHECK(p36_mtp_load_draft_cap(0, 5) == 0u, "k = 0 sends no cap (no spec step is made)");
    CHECK(p36_mtp_load_draft_cap(3, 0) == 0u, "no MTP worker: no cap");
    CHECK(p36_mtp_load_draft_cap(15, 16) == 16u && p36_mtp_load_draft_cap(15, 16) <= QS_MAX_VERIFY, "largest cap fits the wire");
}

static void test_switching(void) {
    p36_mtp_load_state st;
    memset(&st, 0, sizeof(st));
    /* request start, 1 stream: nothing pending -> the sample-only start */
    CHECK(p36_mtp_load_decide(&st, P36_MTP_LOAD_D, 0, 0, 1) == P36_ML_TO_SPEC_START && st.spec && st.n_on == 1, "start");
    CHECK(p36_mtp_load_decide(&st, P36_MTP_LOAD_D, 0, 1, 1) == P36_ML_SPEC, "spec goes on with a held cycle");
    CHECK(p36_mtp_load_decide(&st, 3, 0, 1, 0) == P36_ML_SPEC && st.k == 3, "k changes inside spec mode: no switch");
    /* load rises: k 0 with a held cycle -> its t0 becomes a plain token */
    CHECK(p36_mtp_load_decide(&st, 0, 0, 1, 1) == P36_ML_TO_PLAIN && !st.spec && st.n_off == 1, "spec -> plain drops drafts");
    CHECK(p36_mtp_load_decide(&st, 0, 1, 0, 1) == P36_ML_PLAIN && st.n_off == 1, "plain stays plain");
    /* load drops with a pending token, but a think close is being ranked: wait */
    CHECK(p36_mtp_load_decide(&st, P36_MTP_LOAD_D, 1, 0, 0) == P36_ML_PLAIN && !st.spec && st.n_defer == 1, "deferred");
    CHECK(p36_mtp_load_decide(&st, P36_MTP_LOAD_D, 1, 0, 1) == P36_ML_TO_SPEC_STEP && st.spec && st.n_on == 2,
          "plain -> spec with a pending token = one 1-row spec step");
    /* spec mode without a held cycle (a rewind dropped it) and k 0: plain, nothing to drop */
    CHECK(p36_mtp_load_decide(&st, 0, 0, 0, 1) == P36_ML_PLAIN && !st.spec && st.n_off == 2, "spec without cycle -> plain");
    CHECK(p36_mtp_load_decide(&st, 2, 0, 0, 1) == P36_ML_TO_SPEC_START, "plain -> spec with nothing pending = start");
    CHECK(st.n_on == 3 && st.n_off == 2 && st.n_defer == 1, "counters");

    /* a run of loads with table 1:d,2:0: the mode follows k, one switch per change */
    p36_mtp_load_table t;
    CHECK(p36_mtp_load_parse("1:d,2:0", &t, NULL, 0) == 0, "1:d,2:0");
    const int loads[] = { 1, 1, 2, 2, 3, 1, 1, 4, 4, 1 };
    memset(&st, 0, sizeof(st));
    int spec_have = 0, pend = 0, prev_spec = 0, switches = 0;
    for (size_t i = 0; i < sizeof(loads) / sizeof(loads[0]); i++) {
        const int a = p36_mtp_load_decide(&st, p36_mtp_load_k(&t, loads[i]), pend, spec_have, 1);
        if (st.spec != prev_spec) switches++;
        prev_spec = st.spec;
        /* what the generator does afterwards: spec leaves a held cycle, plain leaves a pending token */
        if (a == P36_ML_TO_PLAIN || a == P36_ML_PLAIN) { spec_have = 0; pend = 1; }
        else { spec_have = 1; pend = 0; }
        CHECK(st.spec == (loads[i] == 1), "mode follows the table");
    }
    CHECK(switches == 5 && st.n_on == 3 && st.n_off == 2, "5 switches for 1,1,2,2,3,1,1,4,4,1");
}

static void test_force(void) {
    p36_mtp_load_force f;
    CHECK(p36_mtp_load_force_parse("120:d,180:0,260:d", &f) == 3, "schedule parses");
    CHECK(p36_mtp_load_force_k(&f, 100, 7) == 7, "before the first entry: fallback");
    CHECK(p36_mtp_load_force_k(&f, 120, 7) == P36_MTP_LOAD_D && p36_mtp_load_force_k(&f, 179, 7) == P36_MTP_LOAD_D, "first");
    CHECK(p36_mtp_load_force_k(&f, 180, 7) == 0 && p36_mtp_load_force_k(&f, 259, 7) == 0, "second");
    CHECK(p36_mtp_load_force_k(&f, 260, 7) == P36_MTP_LOAD_D && p36_mtp_load_force_k(&f, 99999, 7) == P36_MTP_LOAD_D, "last");
    CHECK(p36_mtp_load_force_parse("", &f) == 0 && f.n == 0, "empty schedule");
    CHECK(p36_mtp_load_force_parse(NULL, &f) == 0, "no schedule");
    CHECK(p36_mtp_load_force_parse("+0:0,+64:d", &f) == 2 && f.rel, "relative schedule parses");
    CHECK(p36_mtp_load_force_k(&f, 0, 7) == 0, "relative before anchoring reads from 0");
    p36_mtp_load_force_anchor(&f, 300);
    CHECK(!f.rel && f.pos[0] == 300 && f.pos[1] == 364, "anchored at the first decode position");
    CHECK(p36_mtp_load_force_k(&f, 299, 7) == 7 && p36_mtp_load_force_k(&f, 300, 7) == 0 &&
          p36_mtp_load_force_k(&f, 363, 7) == 0 && p36_mtp_load_force_k(&f, 364, 7) == P36_MTP_LOAD_D, "anchored lookups");
    p36_mtp_load_force_anchor(&f, 1000);
    CHECK(f.pos[0] == 300, "anchoring twice is a no-op");
    CHECK(p36_mtp_load_force_parse("+0:0,64:d", &f) == -1 && p36_mtp_load_force_parse("0:0,+64:d", &f) == -1,
          "relative and absolute entries do not mix");
    CHECK(p36_mtp_load_force_parse("5:1,5:0", &f) == -1, "positions must increase");
    CHECK(p36_mtp_load_force_parse("5:x", &f) == -1 && p36_mtp_load_force_parse("5", &f) == -1 &&
          p36_mtp_load_force_parse("5:17", &f) == -1 && p36_mtp_load_force_parse("-1:0", &f) == -1, "bad schedules");
}

static void test_caps(void) {
    /* a worker without MTP batches as before; an MTP worker now batches with MTP-fill rows; the switch off = old rule */
    CHECK(qs_caps_batch_bits(0, 0, 0) == QS_CAP_BATCH && qs_caps_batch_bits(0, 0, 1) == QS_CAP_BATCH, "no MTP: batch");
    CHECK(qs_caps_batch_bits(1, 0, 0) == (QS_CAP_BATCH | QS_CAP_BATCH_MTP), "MTP worker: batch + batch-MTP");
    CHECK(qs_caps_batch_bits(1, 0, 1) == qs_caps_batch_bit(1, 0) && qs_caps_batch_bits(1, 0, 1) == 0u,
          "P36_QSTAGE_BATCH_MTP=0: the pool-batch rule");
    CHECK(qs_caps_batch_bits(1, 1, 0) == 0u && qs_caps_batch_bits(0, 1, 0) == 0u, "P36_QSTAGE_BATCH=0: nothing");
    const uint32_t mtpw = qs_caps_make(1, 5) | qs_caps_batch_bits(1, 0, 0);
    const uint32_t oldw = qs_caps_make(1, 5) | qs_caps_batch_bit(1, 0);   /* a pool-batch worker with MTP */
    const uint32_t plainw = qs_caps_make(0, 0) | qs_caps_batch_bits(0, 0, 0);
    CHECK(qs_caps_mtp(mtpw) && qs_caps_mtp_draft(mtpw) == 5 && qs_caps_batch(mtpw) && qs_caps_batch_mtp(mtpw), "MTP worker caps");
    CHECK(!qs_caps_batch_mtp(QS_CAP_BATCH_MTP), "batch-MTP without batch is nothing");
    CHECK(qs_batch_row_ok(mtpw, 1) && qs_batch_row_ok(mtpw, 0), "MTP worker: fill and plain rows batch");
    CHECK(!qs_batch_row_ok(oldw, 1) && !qs_batch_row_ok(oldw, 0), "old MTP worker: no batches (as before)");
    CHECK(!qs_batch_row_ok(plainw, 1) && qs_batch_row_ok(plainw, 0), "no-MTP worker: fill rows stay single");
    CHECK(qs_brow_fill(QS_BR_MTP_FILL, 0) && qs_brow_fill(0u, 1) && !qs_brow_fill(0u, 0), "row fill rule");
}

/* One QS_STEP_BATCH of n rows (decode boundary included), rflags per row; parsed back as the last stage. */
static uint8_t *buf;
static float *vec;
static int batch_roundtrip(uint32_t n, const uint32_t *slots, const uint32_t *pos, const uint32_t *rflags, qs_bstep_view *v) {
    memset(v, 0, sizeof(*v));
    qs_bstep h = { QS_BSTEP_MAGIC, n, QS_F_LOGITS | QS_F_PRIO, 9u };
    qs_brow rows[QS_MAX_BATCH];
    const uint8_t *ex[QS_MAX_BATCH] = { NULL, NULL, NULL, NULL };
    int32_t toks[QS_MAX_BATCH];
    memset(rows, 0, sizeof(rows));
    for (uint32_t r = 0; r < n; r++) {
        rows[r].slot = slots[r]; rows[r].pos0 = pos[r]; rows[r].rflags = rflags[r];
        toks[r] = (int32_t)(500 + r);
    }
    size_t off = qs_bstep_build(buf, &h, rows, ex, toks);
    p36_rpc_boundary_hdr bh;
    memset(&bh, 0, sizeof(bh));
    bh.il = 21; bh.pass = -1; bh.n_rows = (uint8_t)n; bh.n_tok = (uint16_t)n; bh.dtype = P36_RPC_DTYPE_FP32;
    p36_rpc_row_desc rd[QS_MAX_BATCH];
    for (uint32_t r = 0; r < n; r++) { rd[r].slot_id = r; rd[r].pos = pos[r]; }
    for (size_t i = 0; i < (size_t)n * QS_EMBD; i++) vec[i] = 0.25f;
    size_t bl = 0;
    if (p36_rpc_boundary_pack(buf + off, (size_t)64 << 20, &bl, &bh, rd, vec, vec, n * QS_EMBD, QS_EMBD) != 0) return -100;
    return qs_bstep_parse(buf, off + bl, 1, 0, v);
}

/* The KV fill bookkeeping of one MTP-eligible slot over a mixed run: prefill (filled), spec cycles (commit advances),
 * plain batched rows with QS_BR_MTP_FILL (worker and coordinator advance by 1 each), and the hole a fill-less row
 * leaves. A spec start / cycle is allowed only when the mirror equals the position (p36_pool_spec_*: D6). */
static void test_fill_bookkeeping(void) {
    const uint32_t caps = qs_caps_make(1, 5) | qs_caps_batch_bits(1, 0, 0);
    uint32_t pos = 0, worker_end = 0, mirror_end = 0;
    /* prefill of an MTP-on request: every row filled */
    mirror_end = qs_mtp_kv_advance(mirror_end, 0u, 1000u, 1);
    worker_end = qs_mtp_kv_advance(worker_end, 0u, 1000u, 1);
    pos = 1000u;
    CHECK(mirror_end == pos && worker_end == pos, "prefill filled");
    /* np1: two spec cycles, commit 3 then 1 */
    for (uint32_t c = 0; c < 2; c++) {
        const uint32_t commit = c ? 1u : 3u;
        CHECK(mirror_end == pos, "spec cycle allowed (no hole)");
        worker_end = qs_mtp_kv_advance(worker_end, pos, commit, 1);
        mirror_end = qs_mtp_kv_advance(mirror_end, pos, commit, 1);
        pos += commit;
    }
    CHECK(pos == 1004u && mirror_end == pos && worker_end == pos, "cycles keep the watermark at the position");
    /* np2 with k 0: plain batched steps; this slot (row 1) and another slot without MTP (row 0) */
    uint32_t other = 700u, other_end = 0u;
    for (int step = 0; step < 6; step++) {
        const int fill_this = 1;   /* q4p_row_fill: an MTP-eligible request */
        const int fill_other = 0;
        CHECK(qs_batch_row_ok(caps, fill_this) && qs_batch_row_ok(caps, fill_other), "both rows may join the group");
        const uint32_t slots[2] = { 3u, 5u }, p[2] = { other, pos };
        const uint32_t rf[2] = { fill_other ? QS_BR_MTP_FILL : 0u, fill_this ? QS_BR_MTP_FILL : 0u };
        qs_bstep_view v;
        CHECK(batch_roundtrip(2u, slots, p, rf, &v) == 0, "batch with a fill row parses on the last stage");
        /* worker: q4w_step_batch */
        const int wf1 = qs_brow_fill(v.rows[1].rflags, 0), wf0 = qs_brow_fill(v.rows[0].rflags, 0);
        CHECK(wf1 == 1 && wf0 == 0, "the fill bit arrives on its own row only");
        worker_end = qs_mtp_kv_advance(worker_end, v.rows[1].pos0, 1u, wf1);
        other_end = qs_mtp_kv_advance(other_end, v.rows[0].pos0, 1u, wf0);
        /* coordinator: q4p_submit_group, from the rflags it sent */
        mirror_end = qs_mtp_kv_advance(mirror_end, pos, 1u, (rf[1] & QS_BR_MTP_FILL) != 0u);
        pos++; other++;
        CHECK(mirror_end == worker_end, "mirror == worker watermark after a batched step");
    }
    CHECK(pos == 1010u && mirror_end == pos, "after 6 plain batched steps the MTP KV is complete: MTP resumes at once");
    CHECK(other_end == 0u, "the non-MTP row left its watermark alone");
    /* back to np1: the switch step (1-row spec step = plain STEP SAMPLE|DRAFT|MTP_FILL) */
    CHECK(mirror_end == pos, "switch step allowed");
    worker_end = qs_mtp_kv_advance(worker_end, pos, 1u, 1);
    mirror_end = qs_mtp_kv_advance(mirror_end, pos, 1u, 1);
    pos++;
    CHECK(mirror_end == pos && worker_end == pos, "switch step keeps it complete");
    /* a row that did NOT fill (an old worker, or a fill-less frame) is a hole: MTP is refused from there (-2) */
    const uint32_t s1[2] = { 3u, 5u }, p1[2] = { other, pos }, rf0[2] = { 0u, 0u };
    qs_bstep_view v;
    CHECK(batch_roundtrip(2u, s1, p1, rf0, &v) == 0, "batch without fill bits parses");
    worker_end = qs_mtp_kv_advance(worker_end, pos, 1u, qs_brow_fill(v.rows[1].rflags, 0));
    mirror_end = qs_mtp_kv_advance(mirror_end, pos, 1u, 0);
    pos++;
    CHECK(mirror_end != pos && worker_end == mirror_end, "a fill-less row leaves a hole on both sides");
    mirror_end = qs_mtp_kv_advance(mirror_end, pos, 1u, 1);
    pos++;
    CHECK(mirror_end != pos, "a hole stays (a later filled row does not close it)");
    /* Enki condition: old coordinator + new MTP worker. A batch row without QS_BR_MTP_FILL on an MTP-enabled worker
     * (--mtp-fill request) runs unfilled; the worker's watermark records the gap and both worker guards refuse:
     * q4w_sample_draft (no draft, QS_SR_HOLE) and q4w_spec_step (error frame) use qs_mtp_kv_ready. */
    {
        uint32_t wend = 0u, wpos = 0u;
        wend = qs_mtp_kv_advance(wend, 0u, 200u, 1);   /* prefill filled */
        wpos = 200u;
        CHECK(qs_mtp_kv_ready(wend, wpos), "complete before the old coordinator's batch");
        const uint32_t s2[2] = { 1u, 2u }, p2[2] = { wpos, 50u }, rfo[2] = { 0u, 0u };   /* old coordinator: rflags 0 */
        qs_bstep_view vo;
        CHECK(batch_roundtrip(2u, s2, p2, rfo, &vo) == 0, "old-coordinator batch parses on a new worker");
        const int wf = qs_brow_fill(vo.rows[0].rflags, 0);
        CHECK(!wf, "no fill bit, no --mtp-fill always: the row runs unfilled");
        wend = qs_mtp_kv_advance(wend, vo.rows[0].pos0, 1u, wf);
        wpos++;
        CHECK(wend == 200u && wend < wpos, "the gap is recorded: mtp_kv_end < position");
        CHECK(!qs_mtp_kv_ready(wend, wpos), "DRAFT refused (QS_SR_HOLE) and VERIFY refused (error frame) at the gap");
        for (int i = 0; i < 5; i++) { wend = qs_mtp_kv_advance(wend, wpos, 1u, 1); wpos++; }
        CHECK(!qs_mtp_kv_ready(wend, wpos), "later filled rows never close the gap: still refused");
        wend = qs_mtp_kv_advance(0u, 0u, 300u, 1);   /* a restart at 0 (CREATE / pos-0 STEP) refilled from scratch */
        CHECK(qs_mtp_kv_ready(wend, 300u), "only a full refill from position 0 makes the slot draftable again");
    }
    /* WP7 rollback / SPEC_REWIND cut the watermark back */
    CHECK(qs_mtp_kv_rewind(1010u, 1005u, 0u) == 1005u, "rewind cuts the watermark");
}

static void test_adapt(void) {
    p36_mtp_adapt_state a;
    p36_mtp_adapt_init(&a, 1, 5);
    CHECK(a.on == 1 && a.cur_k == 5, "adapt starts optimistic at max_k");
    /* Repeated low acceptance steps cur_k down smoothly toward min/1 */
    for (int i = 0; i < 6; i++) p36_mtp_adapt_update(&a, a.cur_k, 0);
    CHECK(a.cur_k <= 2 && a.cur_k >= 1, "low acceptance reduces draft depth");
    /* Full accepts ramp cur_k straight back up to max_k */
    for (int i = 0; i < 6; i++) p36_mtp_adapt_update(&a, a.cur_k, a.cur_k);
    CHECK(a.cur_k == 5, "full accepts ramp draft depth back to max_k");
    /* Effective k never overrides load k == 0 and never raises above load_k */
    CHECK(p36_mtp_adapt_effective_k(&a, 0) == 0, "load k=0 stays plain");
    CHECK(p36_mtp_adapt_effective_k(&a, 3) == 3, "load k=3 caps adapt k=5");
    CHECK(p36_mtp_adapt_effective_k(&a, P36_MTP_LOAD_D) == 5, "load k=d uses adapt k");
    p36_mtp_adapt_init(&a, 0, 5);
    CHECK(!a.on && p36_mtp_adapt_effective_k(&a, P36_MTP_LOAD_D) == P36_MTP_LOAD_D, "disabled adapt is a no-op");
}

int main(void) {
    buf = (uint8_t *)malloc((size_t)64 << 20);
    vec = (float *)malloc((size_t)QS_MAX_BATCH * QS_EMBD * sizeof(float));
    if (!buf || !vec) { fprintf(stderr, "out of memory\n"); return 1; }
    test_table();
    test_switching();
    test_force();
    test_caps();
    test_fill_bookkeeping();
    test_adapt();
    free(buf);
    free(vec);
    if (fails) { fprintf(stderr, "test_mtp_load: %d failure(s)\n", fails); return 1; }
    printf("test_mtp_load ok\n");
    return 0;
}
