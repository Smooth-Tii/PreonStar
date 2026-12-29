/* p36-stage --qwen4: pipeline stages of a Qwen4 BCQ model. Included by p36_stage.c, so it shares the KL
 * process structure: transport and HELLO/auth (p36_rpc.h), ERROR frames, exit codes (1 failure, 2 the peer reported an
 * error, 3 transport), the step deadline and the alert hook. The stage compute is the engine's BCQ forward through the
 * public stage API in p36.h (p36_qwen4_stage_prefill_f / _run_f / _commit / _rewind / _config_hash). The wire is
 * p36_qstage_proto.h + p36_qstage_sample.h (frame ids, layouts and rules).
 *
 *   worker:      p36-stage --qwen4 --role worker --listen IP PORT -m BCQ_DIR --range LO HI [--ctx N] [--prefill-chunk N]
 *                [--no-mtp] [--parity] [--mtp-fill request|always] [--n-stages N] [--stage-id K] [--auth-secret-file F]
 *       (Handshake: the HELLO fingerprint is <BCQ_DIR>/bcq.json; HELLO_EXT env check before CREATE; LOGITS_OUT needs --parity;
 *       SAMPLE keeps the logits on the GPU; QS_F_MTP_FILL fills the MTP KV per STEP, --mtp-fill always fills every row.)
 *       (Snapshots: frames 37..40 snapshot / roll back / save / load the slot session, core_qwen4_stage_snap.inc; SAVE and
 *       LOAD need --ckpt-dir, records q4p-<key>-<lo>-<hi>.q4sc, --ckpt-max-gb removes the oldest.)
 *       serves layers [LO,HI) of every slot. HI == 40: the last stage (logits, top2, sampling on this process).
 *       (Pool batch: frame 46 QS_STEP_BATCH runs 2..4 slots in one stage forward, CREATE
 *       reports QS_CAP_BATCH unless P36_QSTAGE_BATCH=0; P36_QSTAGE_DUMP_DIR writes every logits row per request for the
 *       parity gate; P36_QSTAGE_BATCH_STATS_EVERY sets the "batch stats" line interval.)
 *   coordinator: p36-stage --qwen4 --role coordinator --connect IP PORT -m BCQ_DIR --cut C --corpus FILE [--depth 1500]
 *                [--steps 32] [--ctx 4096] [--prefill-chunk N] [--no-spec] [--dump PREFIX]
 *                [--kill-at-step K --kill-cmd CMD] [--recover-budget-s S] [--step-deadline-ms MS]
 *       the gate driver: runs [0,C) here and the worker [C,40); the script of tests/test_qwen4_stage_split (prefill in
 *       engine chunks, greedy decode, two verifies with partial and full accept, a decode after each). --dump writes the
 *       boundary bytes this process sends (PREFIX.bnd) and every logits row (PREFIX.f32), the same files as
 *       test_qwen4_stage_split --dump-chain, so cmp decides parity with the in-process split.
 * Recovery (KL pool semantics, a re-sync, not an invalidate): on a lost or failing worker the coordinator reattaches
 * within the budget, rebuilds BOTH stages from scratch by replaying its journal with the same calls as the original
 * run (same chunks, decode steps one by one, verify + commit), checks that the replayed logits equal the live ones
 * bit for bit, and retries the failed operation. Vision is refused (the stage API takes token ids only). */

#include <dirent.h>
#include <stdarg.h>
#include <sys/socket.h>
#include <utime.h>
#include "p36_qstage_proto.h"
#include "src/core/p36_q4snap_fmt.h"   /* the record header (logits flag of a loaded record) */
#include "p36_qstage_sample.h"
#include "p36_qstage_pick.h"
#if defined(P36_HAVE_CUDA) && !defined(P36_NO_GPU)
#include "p36_gpu.h"
#endif

extern char **environ;

/* --sessions N: engine session count; default 2 (the live session plus one during a re-sync), a --qpool worker
 * needs one per server slot. */
static int g_sessions = 2;
/* --ram-kv-pool-mib N (or P36_QSTAGE_RAM_KV_MIB): bounded in-RAM LRU store for QS_SAVE_STAGE_RAM / QS_LOAD_STAGE. */
static uint64_t g_ckpt_ram_bytes = 0;

/* The spec settings of the last stage (the p36-server --mtp-draft / --mtp-margin / --lookup-k / --lookup-order,
 * same meaning and defaults except the draft count, which stays 4 as before when not given) and the KV types (-ctk/-ctv;
 * not given = 0 as before, which is f16). They must match the single-node reference for per-cycle parity. */
typedef struct {
    int mtp_draft;          /* 0 = 4 (the earlier fixed value) */
    float mtp_margin;       /* < 0 = the p36-server default 3.0 */
    int lookup_k, lookup_order;
    bool ctk_set, ctv_set;
    p36_kv_cache_type ctk, ctv;
} q4_eopt;
static q4_eopt g_q4_eopt = { 0, -1.0f, 0, 3, false, false, P36_KV_CACHE_F16, P36_KV_CACHE_F16 };

static void q4w_log(const char *fmt, ...) {
    time_t now = time(NULL);
    struct tm tm;
    localtime_r(&now, &tm);
    char ts[16];
    strftime(ts, sizeof(ts), "%H:%M:%S", &tm);
    va_list ap;
    va_start(ap, fmt);
    flockfile(stderr);
    fprintf(stderr, "%s p36-stage: ", ts);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    fflush(stderr);
    funlockfile(stderr);
    va_end(ap);
}

static p36_engine *q4_open_engine(const char *model, uint32_t lo, uint32_t hi, int ctx, int chunk, bool mtp) {
    p36_engine_options opt;
    memset(&opt, 0, sizeof(opt));
    opt.model_path = model;
    opt.backend = P36_BACKEND_VULKAN;
    opt.context_size = ctx;
    opt.session_count = g_sessions;     /* default 2: the live session plus one during a re-sync; a --qpool worker needs one per server slot */
    opt.prefill_chunk = chunk > 0 ? (uint32_t)chunk : 0u;
    /* as tests/test_qwen4_stage_split: every stage gets the verify scratch */
    opt.mtp_draft_tokens = mtp ? (g_q4_eopt.mtp_draft > 1 ? g_q4_eopt.mtp_draft : 4) : 0;
    opt.mtp_margin = g_q4_eopt.mtp_margin >= 0.0f ? g_q4_eopt.mtp_margin : 3.0f;
    opt.lookup_k = g_q4_eopt.lookup_k;
    opt.lookup_order = g_q4_eopt.lookup_order;
    if (g_q4_eopt.ctk_set) opt.cache_type_k = g_q4_eopt.ctk;
    if (g_q4_eopt.ctv_set) opt.cache_type_v = g_q4_eopt.ctv;
    opt.stage_il_start = lo;
    opt.stage_il_end = hi;
    p36_engine *e = NULL;
    if (p36_engine_open(&e, &opt) != 0 || !e) { fprintf(stderr, "qwen4 stage: engine open failed [%u,%u)\n", lo, hi); return NULL; }
    if (!p36_engine_is_qwen4(e)) { fprintf(stderr, "qwen4 stage: %s is not a Qwen4 model\n", model); p36_engine_close(e); return NULL; }
    uint64_t a = 0, u = 0;
    uint32_t nb = 0;
    (void)p36_test_bcq_arena_stats(&a, &u, &nb);   /* returns 1 with a GPU, 0 without; compare with stage_arena_bytes.py --cut */
    if (a > 0) {
        const double gib = 1024.0 * 1024.0 * 1024.0;
        q4w_log("arena [%u,%u): %.2f GiB used / %.2f GiB alloc (%u block%s)",
                lo, hi, (double)u / gib, (double)a / gib, nb, nb == 1u ? "" : "s");
    }
    return e;
}

static size_t q4_bnd_bytes(uint32_t rows) {
    return sizeof(p36_rpc_boundary_hdr) + 4u * sizeof(p36_rpc_row_desc) + (size_t)rows * QS_EMBD * sizeof(float);
}

/* ================= worker ================= */

#define Q4W_RA 3   /* read-ahead buffers */
typedef struct {
    p36_session *s;
    uint32_t ctx;
    int32_t *toks; uint32_t toks_cap;   /* the slot's tokens by position (penalty history of the sampler) */
    int *bias_ids; float *bias_vals; int n_bias;
    uint32_t logits_pos;                /* position whose logits the session holds, UINT32_MAX = none */
    int32_t vtok[QS_MAX_VERIFY];        /* the last verify of the slot */
    uint32_t v_start, v_n;
    uint32_t v_pre[9];                  /* QS_F_POS3 QSA pre[9] for the pending/last verify */
    int32_t v_rope_delta;
    bool v_pre_valid;
    bool v_pending;
    bool v_fill;                        /* the pending verify ran with MTP fill: its commit fills too */
    uint32_t mtp_kv_end;                /* positions [0, mtp_kv_end) have MTP KV rows (qs_mtp_kv_*) */
    p36_stage_spec *spec;               /* the drafted cycle held between a DRAFT reply and its verify STEP */
    bool nd_pending;                    /* the last draft was gated at nd_pos: the "no-draft" record is due when */
    uint32_t nd_pos;                    /*        the plain step for nd_pos arrives (P36_MTP_TIMING) */
    FILE *dump;                         /* pool batch gate: P36_QSTAGE_DUMP_DIR, this slot's request's logits rows */
    /* Live worker observability counters for the current turn on this slot. */
    uint32_t req_prefill_tok;
    uint32_t req_prefill_logged;
    double req_prefill_t0;
    double req_prefill_ms;
    bool in_prefill;
    uint64_t req_decode_tok;
    uint64_t req_decode_steps;
    uint64_t req_spec_cycles;
    uint64_t req_spec_drafted;
    uint64_t req_spec_accepted;
    double req_decode_t0;
} q4w_slot;

/* ---- pool batch gate: P36_QSTAGE_DUMP_DIR=DIR (last stage, debug only) ----
 * Every logits row the last stage computes for a slot (the final prefill row, each decode row; not verify, not TOP2) is
 * appended, after the step's sampling, to DIR/k<key>-<seq>.f32. key = FNV-1a of the slot's first prompt chunk (the STEP
 * at position 0), seq = the first free number for that key in this directory. So the same prompt run alone and then in a
 * batch writes k<key>-0.f32 and k<key>-1.f32, and cmp decides bitwise parity per request. */
static const char *q4w_dump_dir(void) {
    static int init;
    static const char *d;
    if (!init) { init = 1; d = getenv("P36_QSTAGE_DUMP_DIR"); if (d && !d[0]) d = NULL; }
    return d;
}

static void q4w_dump_open(q4w_slot *sl, const int32_t *tok, uint32_t n) {
    const char *dir = q4w_dump_dir();
    if (sl->dump) { fclose(sl->dump); sl->dump = NULL; }
    if (!dir || !n) return;
    uint64_t h = 1469598103934665603ull;
    const uint8_t *p = (const uint8_t *)tok;
    for (size_t i = 0; i < (size_t)n * 4u; i++) { h ^= p[i]; h *= 1099511628211ull; }
    char path[700];
    for (int seq = 0; seq < 10000; seq++) {
        snprintf(path, sizeof(path), "%s/k%016llx-%d.f32", dir, (unsigned long long)h, seq);
        struct stat st;
        if (stat(path, &st) == 0) continue;
        sl->dump = fopen(path, "wb");
        if (!sl->dump) fprintf(stderr, "worker: P36_QSTAGE_DUMP_DIR: cannot create %s\n", path);
        return;
    }
}

static void q4w_dump_row(q4w_slot *sl) {
    if (!sl->dump) return;
    int nv = 0;
    const float *lg = p36_session_logits(sl->s, &nv);
    if (!lg || nv <= 0 || fwrite(lg, sizeof(float), (size_t)nv, sl->dump) != (size_t)nv) {
        fprintf(stderr, "worker: P36_QSTAGE_DUMP_DIR: logits row not written\n");
        return;
    }
    fflush(sl->dump);
}

typedef struct {
    int fd;
    uint8_t *buf[Q4W_RA];
    size_t cap, len[Q4W_RA];
    uint32_t type[Q4W_RA], skipped[Q4W_RA];
    int rc[Q4W_RA];
    bool full[Q4W_RA];
    int ord[Q4W_RA], n;                 /* buffers in arrival order */
    bool stop;
    pthread_mutex_t mu;
    pthread_cond_t cv;
} q4w_ra;

static void *q4w_reader(void *arg) {
    q4w_ra *q = (q4w_ra *)arg;
    for (;;) {
        pthread_mutex_lock(&q->mu);
        int k = -1;
        while (!q->stop) {
            for (int i = 0; i < Q4W_RA; i++) if (!q->full[i]) { k = i; break; }
            if (k >= 0) break;
            pthread_cond_wait(&q->cv, &q->mu);
        }
        if (q->stop) { pthread_mutex_unlock(&q->mu); break; }
        pthread_mutex_unlock(&q->mu);
        uint32_t t = 0;
        size_t n = 0;
        int rc = p36_rpc_recv(q->fd, &t, q->buf[k], q->cap, &n, NULL);
        pthread_mutex_lock(&q->mu);
        q->type[k] = t; q->len[k] = n; q->rc[k] = rc; q->skipped[k] = 0; q->full[k] = true;
        q->ord[q->n++] = k;
        pthread_cond_broadcast(&q->cv);
        pthread_mutex_unlock(&q->mu);
        if (rc != 0) break;   /* the main thread sees the error as the last frame */
    }
    return NULL;
}

static void q4w_free_slot(q4w_slot *sl) {
    if (sl->dump) fclose(sl->dump);
    if (sl->spec) p36_qwen4_stage_spec_free(sl->s, sl->spec);   /* before the session: it cleans the session's penalty map */
    if (sl->s) p36_session_free(sl->s);
    free(sl->toks); free(sl->bias_ids); free(sl->bias_vals);
    memset(sl, 0, sizeof(*sl));
    sl->logits_pos = UINT32_MAX;
}

static int q4w_store_toks(q4w_slot *sl, uint32_t pos0, const void *toks, uint32_t n) {
    const uint32_t need = pos0 + n;
    if (need > sl->toks_cap) {
        uint32_t cap = sl->toks_cap ? sl->toks_cap : 4096u;
        while (cap < need) cap *= 2u;
        int32_t *p = (int32_t *)realloc(sl->toks, (size_t)cap * sizeof(int32_t));
        if (!p) return -1;
        sl->toks = p; sl->toks_cap = cap;
    }
    memcpy(sl->toks + pos0, toks, (size_t)n * 4u);
    return 0;
}

static int q4w_store_bias(q4w_slot *sl, const qs_step_view *v) {
    free(sl->bias_ids); free(sl->bias_vals);
    sl->bias_ids = NULL; sl->bias_vals = NULL; sl->n_bias = 0;
    const uint32_t n = v->req.n_bias;
    if (!n) return 0;
    sl->bias_ids = (int *)malloc((size_t)n * sizeof(int));
    sl->bias_vals = (float *)malloc((size_t)n * sizeof(float));
    if (!sl->bias_ids || !sl->bias_vals) return -1;
    for (uint32_t i = 0; i < n; i++) {
        int32_t id; float val;
        memcpy(&id, v->bias_ids + (size_t)i * 4u, 4); memcpy(&val, v->bias_vals + (size_t)i * 4u, 4);
        sl->bias_ids[i] = (int)id; sl->bias_vals[i] = val;
    }
    sl->n_bias = (int)n;
    return 0;
}

static int q4w_json_pick(void *ctx, int preferred, p36_json_state *st, int *how) {
    return p36_session_json_pick((p36_session *)ctx, preferred, st, how);
}

/* The earlier v3 per-token selection on the last stage, in the server's order: think-close rank, else the penalized
 * sampler, then (QS_SF_JSON) the JSON pick, then the EOS replacement for ignore_eos. The session holds the logits of
 * the current position. jin: the request's qs_json_wire (QS_SF_JSON) or NULL; jout: the reply's (zeroed without it). */
static int q4w_sample(p36_engine *e, q4w_slot *sl, const qs_sample_req *q, const uint8_t *jin, qs_json_wire *jout,
                      qs_sample_res *res) {
    p36_session *s = sl->s;
    const uint32_t pos = (uint32_t)p36_session_pos(s);
    const long g0 = qs_gen_start(pos, q->n_gen);
    if (g0 < 0 || (q->n_gen && !sl->toks)) return -1;
    const int *gen = q->n_gen ? (const int *)(sl->toks + g0) : NULL;
    const p36_logit_bias bias = { (q->flags & QS_SF_USE_BIAS) ? sl->bias_ids : NULL,
                                  (q->flags & QS_SF_USE_BIAS) ? sl->bias_vals : NULL,
                                  (q->flags & QS_SF_USE_BIAS) ? sl->n_bias : 0 };
    uint64_t rng = q->rng;
    int close_rank = 0;
    if (q->close_id >= 0 && q->close_limit > 0) close_rank = p36_session_token_rank(s, q->close_id, q->close_limit);
    int token = close_rank > 0 ? q->close_id :
        p36_session_sample_penalized(s, q->temperature, q->top_k, q->top_p, q->min_p, gen, (int)q->n_gen,
                                     q->presence, q->frequency, q->repeat, &bias, &rng);
    if (jout) memset(jout, 0, sizeof(*jout));
    if (q->flags & QS_SF_JSON) {
        /* the server's order: the pick sees the sampler's token before any EOS replacement (server_16 json_active) */
        qs_json_wire in;
        if (!jin) return -1;
        memcpy(&in, jin, sizeof(in));
        token = qs_json_apply(q->flags, close_rank, &in, token, q4w_json_pick, s, jout);
        if (token < 0) return -1;
    }
    const int eos = p36_token_eos(e);
    if ((q->flags & QS_SF_IGNORE_EOS) && token == eos)
        token = p36_session_argmax_penalized_excluding(s, eos, gen, (int)q->n_gen, q->presence, q->frequency, q->repeat, &bias);
    if (token < 0) return -1;
    res->token = token; res->close_rank = close_rank; res->rng_after = rng;
    return 0;
}

#define Q4W_RAM_CKPT_MAX 16
typedef struct {
    uint64_t key;
    uint8_t *data;
    uint64_t bytes;
    uint64_t last_used;
} q4w_ram_ckpt_entry;

typedef struct {
    p36_engine *e;
    uint32_t lo, hi;
    int ctx_default;
    bool last, parity;
    bool mtp_cap;          /* engine opened with an MTP head (not --no-mtp) */
    bool fill_always;      /* --mtp-fill always: fill every row whatever the STEP says (no holes) */
    bool env_ok;           /* HELLO_EXT received and equal: CREATE is refused before it */
    int n_vocab;
    q4w_slot slot[QS_MAX_SLOTS];
    uint8_t *out;          /* reply: qs_step echo + body */
    size_t out_cap;
    float *lg;             /* QS_MAX_VERIFY x n_vocab */
    uint32_t *mpos_buf;    /* reusable aligned scratch for QS_F_POS3 mpos (cap_rows * 3 u32) */
    uint32_t mpos_cap;
    q4w_ram_ckpt_entry ram_ckpt[Q4W_RAM_CKPT_MAX];
    int ram_ckpt_len;
    uint64_t ram_ckpt_used;
    uint64_t ram_ckpt_budget;
    uint64_t ram_ckpt_clock;
    uint64_t n_dec1;       /* pool batch counters: single-slot decode STEPs, QS_STEP_BATCH frames by rows */
    uint64_t n_batch[QS_MAX_BATCH + 1u];
    uint64_t n_batch_fill;  /* MTP by load: batch rows that carried QS_BR_MTP_FILL (or --mtp-fill always) */
    double start_ms;
    double last_status_ms;
    long status_every_s;
    uint64_t tot_requests;
    uint64_t tot_prefill_tok;
    uint64_t tot_decode_tok;
    uint64_t tot_spec_cycles;
    uint64_t tot_spec_drafted;
    uint64_t tot_spec_accepted;
} q4w_t;

/* "worker: batch stats ..." every P36_QSTAGE_BATCH_STATS_EVERY (64) batch frames and at FREE (the gate reads the last line). */
static void q4w_batch_stats(const q4w_t *W, const char *when) {
    uint64_t fwd[P36_QWEN4_BATCH_HIST] = {0}, serial = 0;
    p36_qwen4_stage_batch_stats(fwd, P36_QWEN4_BATCH_HIST, &serial);
    flockfile(stderr);
    fprintf(stderr, "worker: batch stats (%s): decode_steps=%llu batch_frames rows2=%llu rows3=%llu rows4=%llu "
                    "batched_forwards rows2=%llu rows3=%llu rows4=%llu serial_fallbacks=%llu mtp_fill_rows=%llu\n", when,
            (unsigned long long)W->n_dec1, (unsigned long long)W->n_batch[2], (unsigned long long)W->n_batch[3],
            (unsigned long long)W->n_batch[4], (unsigned long long)fwd[2], (unsigned long long)fwd[3],
            (unsigned long long)fwd[4], (unsigned long long)serial, (unsigned long long)W->n_batch_fill);
    fflush(stderr);
    funlockfile(stderr);
}

static void q4w_slot_log_summary(const q4w_slot *sl, uint32_t slot_id, const char *reason) {
    if (!sl || (sl->req_prefill_tok == 0u && sl->req_decode_tok == 0u)) return;
    char pf[96] = "", dec[160] = "", mtp[96] = "";
    if (sl->req_prefill_tok > 0u) {
        const double pf_s = sl->req_prefill_ms > 0.0 ? sl->req_prefill_ms / 1000.0 : 0.0;
        snprintf(pf, sizeof(pf), "prefill %u tok (%.2fs, %.0f t/s)", sl->req_prefill_tok, pf_s,
                 pf_s > 0.0 ? (double)sl->req_prefill_tok / pf_s : 0.0);
    }
    if (sl->req_decode_tok > 0u) {
        const double dec_s = sl->req_decode_t0 > 0.0 ? (now_ms() - sl->req_decode_t0) / 1000.0 : 0.0;
        snprintf(dec, sizeof(dec), "%sgen %llu tok in %.2fs (%.1f t/s, %llu step%s)",
                 pf[0] ? " | " : "", (unsigned long long)sl->req_decode_tok, dec_s,
                 dec_s > 0.0 ? (double)sl->req_decode_tok / dec_s : 0.0,
                 (unsigned long long)sl->req_decode_steps, sl->req_decode_steps == 1u ? "" : "s");
    }
    if (sl->req_spec_cycles > 0u) {
        const double pct = sl->req_spec_drafted > 0u
            ? 100.0 * (double)sl->req_spec_accepted / (double)sl->req_spec_drafted : 0.0;
        snprintf(mtp, sizeof(mtp), " | mtp %.1f%% (%llu/%llu, %llu cyc)", pct,
                 (unsigned long long)sl->req_spec_accepted, (unsigned long long)sl->req_spec_drafted,
                 (unsigned long long)sl->req_spec_cycles);
    }
    q4w_log("slot %u %s: %s%s%s", slot_id, reason, pf, dec, mtp);
}

static void q4w_slot_note_prefill_done(q4w_slot *sl, uint32_t slot_id) {
    if (!sl || !sl->in_prefill) return;
    sl->in_prefill = false;
    const double pf_s = sl->req_prefill_ms > 0.0 ? sl->req_prefill_ms / 1000.0 : 0.0;
    q4w_log("slot %u prefill done: %u tok in %.2fs (%.0f t/s)", slot_id, sl->req_prefill_tok,
            pf_s, pf_s > 0.0 ? (double)sl->req_prefill_tok / pf_s : 0.0);
}

static void q4w_maybe_status(q4w_t *W) {
    if (W->status_every_s <= 0) return;
    const double now = now_ms();
    if (now - W->last_status_ms < (double)W->status_every_s * 1000.0) return;
    W->last_status_ms = now;
    char msg[512];
    size_t at = 0;
    int active = 0;
    for (uint32_t i = 0; i < QS_MAX_SLOTS; i++) {
        const q4w_slot *sl = &W->slot[i];
        if (!sl->s || (!sl->in_prefill && sl->req_decode_tok == 0u)) continue;
        active++;
        const int pos = p36_session_pos(sl->s);
        char one[144];
        if (sl->in_prefill) {
            const double pf_s = sl->req_prefill_ms > 0.0 ? sl->req_prefill_ms / 1000.0 : 0.0;
            snprintf(one, sizeof(one), "s%u prefill %u tok (%.0f t/s)", i, sl->req_prefill_tok,
                     pf_s > 0.0 ? (double)sl->req_prefill_tok / pf_s : 0.0);
        } else if (sl->req_spec_cycles > 0u) {
            const double dec_s = sl->req_decode_t0 > 0.0 ? (now - sl->req_decode_t0) / 1000.0 : 0.0;
            const double pct = sl->req_spec_drafted > 0u
                ? 100.0 * (double)sl->req_spec_accepted / (double)sl->req_spec_drafted : 0.0;
            snprintf(one, sizeof(one), "s%u pos=%d +%llu tok (%.1f t/s, mtp %.1f%%)", i, pos,
                     (unsigned long long)sl->req_decode_tok,
                     dec_s > 0.0 ? (double)sl->req_decode_tok / dec_s : 0.0, pct);
        } else {
            const double dec_s = sl->req_decode_t0 > 0.0 ? (now - sl->req_decode_t0) / 1000.0 : 0.0;
            snprintf(one, sizeof(one), "s%u pos=%d +%llu tok (%.1f t/s)", i, pos,
                     (unsigned long long)sl->req_decode_tok,
                     dec_s > 0.0 ? (double)sl->req_decode_tok / dec_s : 0.0);
        }
        const int w = snprintf(msg + at, sizeof(msg) - at, "%s%s", at ? " | " : "", one);
        if (w > 0 && (size_t)w < sizeof(msg) - at) at += (size_t)w;
    }
    if (!active) return;
    if (W->n_batch[2] || W->n_batch[3] || W->n_batch[4]) {
        snprintf(msg + at, sizeof(msg) - at, " | batch 2r=%llu 3r=%llu 4r=%llu",
                 (unsigned long long)W->n_batch[2], (unsigned long long)W->n_batch[3],
                 (unsigned long long)W->n_batch[4]);
    }
    q4w_log("activity: %s", msg);
}

static void q4w_log_shutdown(const q4w_t *W, const char *reason) {
    for (uint32_t i = 0; i < QS_MAX_SLOTS; i++) {
        if (W->slot[i].s) q4w_slot_log_summary(&W->slot[i], i, "done");
    }
    const double up_s = W->start_ms > 0.0 ? (now_ms() - W->start_ms) / 1000.0 : 0.0;
    if (W->tot_spec_cycles > 0u) {
        const double pct = W->tot_spec_drafted > 0u
            ? 100.0 * (double)W->tot_spec_accepted / (double)W->tot_spec_drafted : 0.0;
        q4w_log("shutdown (%s): uptime %.1fs | reqs=%llu prefill=%llu tok decode=%llu tok | mtp %.1f%% (%llu/%llu, %llu cyc)",
                reason, up_s, (unsigned long long)W->tot_requests, (unsigned long long)W->tot_prefill_tok,
                (unsigned long long)W->tot_decode_tok, pct,
                (unsigned long long)W->tot_spec_accepted, (unsigned long long)W->tot_spec_drafted,
                (unsigned long long)W->tot_spec_cycles);
    } else {
        q4w_log("shutdown (%s): uptime %.1fs | reqs=%llu prefill=%llu tok decode=%llu tok",
                reason, up_s, (unsigned long long)W->tot_requests, (unsigned long long)W->tot_prefill_tok,
                (unsigned long long)W->tot_decode_tok);
    }
}

static int q4w_reply_int(int fd, int32_t v) { return rpc_send(fd, P36_RPC_MSG_RESULT, &v, sizeof(v), NULL); }

/* ---- pooled MTP on the last stage ---- */

/* The single-node p36_spec_params from a sample request: the penalty history is the last n_gen tokens before the session position. */
static int q4w_spec_params(q4w_slot *sl, const qs_sample_req *q, p36_logit_bias *bias, uint64_t *rng, p36_spec_params *sp) {
    const uint32_t pos = (uint32_t)p36_session_pos(sl->s);
    const long g0 = qs_gen_start(pos, q->n_gen);
    if (g0 < 0 || (q->n_gen && !sl->toks)) return -1;
    bias->ids = (q->flags & QS_SF_USE_BIAS) ? sl->bias_ids : NULL;
    bias->vals = (q->flags & QS_SF_USE_BIAS) ? sl->bias_vals : NULL;
    bias->n = (q->flags & QS_SF_USE_BIAS) ? sl->n_bias : 0;
    *rng = q->rng;
    memset(sp, 0, sizeof(*sp));
    sp->temperature = q->temperature; sp->top_k = q->top_k; sp->top_p = q->top_p; sp->min_p = q->min_p;
    sp->history = q->n_gen ? (const int *)(sl->toks + g0) : NULL;
    sp->n_history = (int)q->n_gen;
    sp->presence_penalty = q->presence; sp->frequency_penalty = q->frequency; sp->repeat_penalty = q->repeat;
    sp->bias = bias;
    sp->rng = rng;
    return 0;
}

/* After `committed` rows of a DRAFT step: sample the next token (penalty history + committed), then draft for it as the
 * next p36_session_eval_speculative would (budget - committed as its max_tokens). Fills sr. 0 or -1 (err set). */
static int q4w_sample_draft(q4w_t *W, q4w_slot *sl, const qs_sample_req *req, uint64_t rng_in, const qs_spec_req *sq,
                            uint32_t committed, qs_spec_res *sr, char *err, size_t errlen) {
    qs_sample_req q = *req;
    q.n_gen += committed;
    q.rng = rng_in;
    qs_sample_res res;
    memset(&res, 0, sizeof(res));
    sr->rng_accepted = rng_in;
    if (sq->flags & QS_SQ_TOKEN) {   /* the server replaced the token: draft for it, nothing sampled (rng unchanged) */
        if ((int32_t)sq->pad < 0 || (int32_t)sq->pad >= W->n_vocab) { snprintf(err, errlen, "forced token out of range"); return -1; }
        res.token = (int32_t)sq->pad;
        res.rng_after = rng_in;
    } else if (q4w_sample(W->e, sl, &q, NULL, NULL, &res) != 0) { snprintf(err, errlen, "sampling failed"); return -1; }
    sr->rng_sampled = res.rng_after;
    sr->next_t0 = res.token;
    sr->close_rank = res.close_rank;
    sr->rng_after = res.rng_after;
    const uint32_t pos = (uint32_t)p36_session_pos(sl->s);
    if (!qs_mtp_kv_ready(sl->mtp_kv_end, pos)) {
        sr->flags |= QS_SR_HOLE;   /* drafting needs the MTP KV of every earlier row */
    } else if (W->mtp_cap) {
        p36_logit_bias bias;
        uint64_t rng = res.rng_after;
        p36_spec_params sp;
        q.rng = res.rng_after;
        if (q4w_spec_params(sl, &q, &bias, &rng, &sp) != 0) { snprintf(err, errlen, "penalty history out of range"); return -1; }
        if (!sl->spec && !(sl->spec = p36_qwen4_stage_spec_new())) { snprintf(err, errlen, "out of memory"); return -1; }
        if (p36_qwen4_stage_mtp_fill(sl->s, 1) < 0) { snprintf(err, errlen, "cannot switch the MTP fill"); return -1; }
        const int budget = sq->budget > committed ? (int)(sq->budget - committed) : 0;
        const int cap = sq->draft_cap ? (int)sq->draft_cap : (int)QS_MAX_VERIFY + 1;   /* as p36-server: toks[17] */
        int rows[QS_MAX_VERIFY], n_mtp = 0;
        const int nd = p36_qwen4_stage_spec_draft(sl->s, sl->spec, res.token, budget, cap, &sp, rows, &n_mtp, err, errlen);
        if (nd < 0) return -1;
        sl->nd_pending = nd == 0 && n_mtp < 0;
        sl->nd_pos = pos;
        if (n_mtp < 0) n_mtp = 0;
        if (nd > (int)QS_MAX_VERIFY - 1) { snprintf(err, errlen, "draft of %d rows exceeds the verify cap", nd); return -1; }
        sr->n_draft = (uint32_t)nd;
        sr->n_mtp = (uint32_t)n_mtp;
        memcpy(sr->drafts, rows, (size_t)nd * sizeof(int32_t));
        sr->rng_after = rng;   /* a stochastic draft consumes the rng */
    }
    sr->mtp_kv_end = sl->mtp_kv_end;
    return 0;
}

/* A spec cycle: VERIFY | SAMPLE | DRAFT. Verify the held cycle's rows, accept, commit, then sample and draft the next.
 * 0 = go on, 1 = stop (error reported). */
static int q4w_spec_step(q4w_t *W, int fd, q4w_slot *sl, const qs_step_view *v, const int *tk, bool fill) {
    char err[256] = {0};
    const qs_step h = v->h;
    p36_logit_bias bias;
    uint64_t rng = 0;
    p36_spec_params sp;
    if (!sl->spec || !fill) { worker_err(fd, "STEP refused", "a spec cycle needs a drafted cycle and QS_F_MTP_FILL"); return 1; }
    /* MTP by load (Enki condition): never verify drafts over an MTP KV with a gap (a batched row without the fill bit
     * leaves mtp_kv_end < position). The held-cycle rule below already implies it; this does not rely on it. */
    if (!qs_mtp_kv_ready(sl->mtp_kv_end, h.pos0)) {
        worker_err(fd, "STEP refused", "spec cycle over an MTP KV gap (mtp_kv_end < position): no draft or verify from a hole");
        return 1;
    }
    if (q4w_spec_params(sl, &v->req, &bias, &rng, &sp) != 0) { worker_err(fd, "STEP", "penalty history out of range"); return 1; }
    if (p36_qwen4_stage_mtp_fill(sl->s, 1) < 0) { worker_err(fd, "STEP", "cannot switch the MTP fill"); return 1; }
    if (v->has_pos3) {
        p36_qwen4_stage_set_pos3(sl->s, true, v->pos3.rope_delta, v->pos3.pre);
        memcpy(sl->v_pre, v->pos3.pre, sizeof(sl->v_pre));
        sl->v_rope_delta = v->pos3.rope_delta;
        sl->v_pre_valid = true;
    } else {
        sl->v_pre_valid = false;
    }
    uint32_t commit = 0;
    int rc = p36_qwen4_stage_spec_verify(W->e, sl->s, sl->spec, tk, h.n_tok, W->lo, W->hi, v->bnd, v->bnd_bytes, &sp,
                                         &commit, err, sizeof(err));
    if (v->has_pos3) p36_qwen4_stage_set_pos3(sl->s, true, v->pos3.rope_delta, NULL);
    qs_spec_res sr;
    memset(&sr, 0, sizeof(sr));
    sr.rows = h.n_tok;
    sr.commit_n = commit;
    sl->v_pending = false;
    sl->logits_pos = UINT32_MAX;
    if (rc == -EIO && commit > 0u && sl->s && p36_session_pos(sl->s) == (int)h.pos0) {
        /* Replay path: back at the snapshot, nothing committed or sampled: the coordinator replays the accepted rows */
        fprintf(stderr, "worker: slot %u spec cycle at %u: %s; asking for a replay of %u rows\n", h.slot, h.pos0, err, commit);
        sr.status = -EIO;
        sr.flags = QS_SR_REPLAY;
        sr.mtp_kv_end = sl->mtp_kv_end;
    } else if (rc != 0) {
        worker_err(fd, "spec cycle failed", err);
        return 1;
    } else {
        if (q4w_store_toks(sl, h.pos0, tk, commit) != 0) { worker_err(fd, "STEP", "token history allocation failed"); return 1; }
        sl->mtp_kv_end = qs_mtp_kv_advance(sl->mtp_kv_end, h.pos0, commit, 1);
        sl->v_start = h.pos0; sl->v_n = h.n_tok; sl->v_fill = true;   /* for a later QS_SPEC_REWIND inside this tail */
        memcpy(sl->vtok, tk, (size_t)h.n_tok * 4u);
        sl->logits_pos = h.pos0 + commit;
        if (q4w_sample_draft(W, sl, &v->req, rng, &v->spec, commit, &sr, err, sizeof(err)) != 0) {
            worker_err(fd, "spec cycle", err);
            return 1;
        }
        if (sl->req_decode_t0 == 0.0) sl->req_decode_t0 = now_ms();
        sl->req_decode_tok += commit;
        sl->req_decode_steps++;
        sl->req_spec_cycles++;
        const uint64_t drafted = h.n_tok > 1u ? (uint64_t)(h.n_tok - 1u) : 0u;
        const uint64_t accepted = commit > 1u ? (uint64_t)(commit - 1u) : 0u;
        sl->req_spec_drafted += drafted;
        sl->req_spec_accepted += accepted;
        W->tot_decode_tok += commit;
        W->tot_spec_cycles++;
        W->tot_spec_drafted += drafted;
        W->tot_spec_accepted += accepted;
        q4w_maybe_status(W);
    }
    uint8_t *body = W->out + sizeof(qs_step);
    memcpy(body, &sr, sizeof(sr));
    memcpy(W->out, &h, sizeof(h));
    return rpc_send(fd, P36_RPC_MSG_RESULT, W->out, sizeof(h) + sizeof(sr), NULL) != 0;
}

/* One STEP. 0 = go on, 1 = stop (error already reported or the send failed). */
static int q4w_step(q4w_t *W, int fd, const uint8_t *buf, size_t len) {
    char err[256] = {0};
    qs_step_view v;
    int prc = qs_step_parse(buf, len, W->last, W->parity, &v);
    if (prc != 0) { worker_err(fd, "STEP refused", qs_parse_strerror(prc)); return 1; }
    const qs_step h = v.h;
    if (h.slot >= QS_MAX_SLOTS || !W->slot[h.slot].s) { worker_err(fd, "STEP refused", "slot does not exist"); return 1; }
    q4w_slot *sl = &W->slot[h.slot];
    if (h.n_tok && h.pos0 == 0u && p36_session_pos(sl->s) != 0) {   /* the slot starts over */
        const uint32_t ctx = sl->ctx;
        q4w_slot_log_summary(sl, h.slot, "turn done");
        q4w_free_slot(sl);
        sl->ctx = ctx;
        if (p36_session_create(&sl->s, W->e, (int)ctx) != 0) { worker_err(fd, "STEP", "session re-create failed"); return 1; }
    }
    if (h.n_tok && h.pos0 != (uint32_t)p36_session_pos(sl->s)) {
        snprintf(err, sizeof(err), "slot %u is at %d, STEP at %u (out of sync: the coordinator must re-sync the slot)",
                 h.slot, p36_session_pos(sl->s), h.pos0);
        worker_err(fd, "STEP refused", err);
        return 1;
    }
    if (W->last && h.n_tok && h.pos0 == 0u && q4w_dump_dir()) {   /* pool batch gate: a new request in this slot */
        int32_t t0[256];
        const uint32_t nk = h.n_tok < 256u ? h.n_tok : 256u;
        memcpy(t0, v.toks, (size_t)nk * 4u);
        q4w_dump_open(sl, t0, nk);
    }
    if (h.n_tok == 1u && !v.prefill) W->n_dec1++;
    if ((h.flags & QS_F_SAMPLE) && (v.req.flags & QS_SF_BIAS_SET) && q4w_store_bias(sl, &v) != 0) {
        worker_err(fd, "STEP", "bias allocation failed");
        return 1;
    }
    if ((h.flags & QS_F_MTP_FILL) && !W->mtp_cap) {
        worker_err(fd, "STEP refused", "QS_F_MTP_FILL on a worker started with --no-mtp (no MTP head)");
        return 1;
    }
    if ((h.flags & QS_F_DRAFT) && !W->mtp_cap) {
        worker_err(fd, "STEP refused", "QS_F_DRAFT on a worker started with --no-mtp (no MTP head)");
        return 1;
    }
    const bool has_mpos = v.has_pos3 && v.pos3.has_mpos != 0u;
    const bool fill = !has_mpos && W->last && W->mtp_cap && ((h.flags & QS_F_MTP_FILL) != 0u || W->fill_always);
    const bool verify = (h.flags & QS_F_VERIFY) != 0u;
    if (verify && (h.flags & QS_F_DRAFT)) {   /* a pooled MTP cycle (parse: SAMPLE set, 2..16 rows) */
        int32_t vt[QS_MAX_VERIFY];
        memcpy(vt, v.toks, (size_t)h.n_tok * 4u);
        return q4w_spec_step(W, fd, sl, &v, (const int *)vt, fill);
    }
    if (sl->spec) p36_qwen4_stage_spec_drop(sl->s, sl->spec);   /* any other STEP ends a drafted cycle */
    if (sl->nd_pending && (h.flags & QS_F_DRAFT) && h.n_tok == 1u && h.pos0 == sl->nd_pos && getenv("P36_MTP_TIMING"))
        /* the single-node record of a gated cycle (p36_spec_draft_phase "no-draft"); the timing fields are not comparable */
        fprintf(stderr, "p36: mtp cycle pos=%u %-12s verify_n=0 commit_n=1 drafts=0 fwd=0.00 (pool: plain step)\n",
                h.pos0, "no-draft");
    sl->nd_pending = false;
    const uint32_t rows = verify ? h.n_tok : 1u;
    uint8_t *body = W->out + sizeof(qs_step);
    const size_t body_cap = W->out_cap - sizeof(qs_step);
    size_t blen = 0;
    if (h.n_tok) {
        int32_t toks[16];
        const int *tk = (const int *)(const void *)v.toks;
        if (((uintptr_t)v.toks & 3u) != 0u) {   /* frames are 4-byte aligned in practice; copy if not */
            if (h.n_tok > 16u) { worker_err(fd, "STEP", "unaligned token block"); return 1; }
            memcpy(toks, v.toks, (size_t)h.n_tok * 4u);
            tk = toks;
        }
        const uint32_t *mpos_ptr = NULL;
        if (v.has_pos3) {
            p36_qwen4_stage_set_pos3(sl->s, true, v.pos3.rope_delta, v.pos3.pre);
            if (has_mpos) {
                if (h.n_tok > W->mpos_cap) {
                    worker_err(fd, "STEP", "mpos exceeds worker prefill cap");
                    return 1;
                }
                memcpy(W->mpos_buf, v.mpos, (size_t)h.n_tok * 3u * sizeof(uint32_t));
                mpos_ptr = W->mpos_buf;
            }
        } else if (h.pos0 == 0u) {
            p36_qwen4_stage_set_pos3(sl->s, false, 0, NULL);
        }
        /* LOGITS_OUT / TOP2 reply rows to the host. SAMPLE / LOGITS keep the logits on the GPU (P36_STAGE_LOGITS_DEV):
         * no 993 KB readback per step, the session sampler reads rt->logits (host row only for penalties). */
        void *lg = (h.flags & (QS_F_LOGITS_OUT | QS_F_TOP2)) ? (void *)W->lg : NULL;
        const bool dev = !verify && (h.flags & (QS_F_SAMPLE | QS_F_LOGITS)) != 0u;
        const uint32_t api = (verify ? P36_STAGE_VERIFY : 0u) | ((h.flags & QS_F_TOP2) ? P36_STAGE_TOP2 : 0u) |
                             (dev ? P36_STAGE_LOGITS_DEV : 0u) |
                             ((h.flags & QS_F_HIDDEN_F16) ? P36_STAGE_BOUNDARY_F16 : 0u);
        size_t ob = 0;
        if (W->last && W->mtp_cap && p36_qwen4_stage_mtp_fill(sl->s, fill ? 1 : 0) < 0) {
            if (v.has_pos3) p36_qwen4_stage_set_pos3(sl->s, true, v.pos3.rope_delta, NULL);
            worker_err(fd, "STEP", "cannot switch the MTP fill");
            return 1;
        }
        int rc = v.prefill
            ? p36_qwen4_stage_prefill_pos3_f(W->e, sl->s, tk, mpos_ptr, h.n_tok, W->lo, W->hi, v.bnd, v.bnd_bytes,
                                             W->last ? NULL : body, W->last ? 0 : body_cap, W->last ? NULL : &ob,
                                             (float *)lg, err, sizeof(err), api)
            : p36_qwen4_stage_run_f(W->e, &sl->s, 1u, tk, W->lo, W->hi, v.bnd, v.bnd_bytes,
                                    W->last ? NULL : body, W->last ? 0 : body_cap, W->last ? NULL : &ob,
                                    (float *)lg, err, sizeof(err), api);
        if (v.has_pos3) p36_qwen4_stage_set_pos3(sl->s, true, v.pos3.rope_delta, NULL);
        if (rc != 0) { worker_err(fd, verify ? "stage verify failed" : "stage forward failed", err); return 1; }
        if (v.prefill && !verify) {
            if (h.pos0 == 0u) {
                sl->req_prefill_t0 = now_ms();
                sl->req_prefill_ms = 0.0;
                sl->req_prefill_tok = 0u;
                sl->req_prefill_logged = 0u;
                sl->in_prefill = true;
                sl->req_decode_tok = 0u;
                sl->req_decode_steps = 0u;
                sl->req_spec_cycles = 0u;
                sl->req_spec_drafted = 0u;
                sl->req_spec_accepted = 0u;
                sl->req_decode_t0 = 0.0;
                W->tot_requests++;
                q4w_log("slot %u prefill started (chunk=%u)", h.slot, p36_engine_prefill_chunk(W->e));
            }
            sl->req_prefill_tok += h.n_tok;
            sl->req_prefill_ms = now_ms() - sl->req_prefill_t0;
            W->tot_prefill_tok += h.n_tok;
            if (sl->req_prefill_tok - sl->req_prefill_logged >= 8192u) {
                sl->req_prefill_logged = sl->req_prefill_tok;
                const double pf_s = sl->req_prefill_ms > 0.0 ? sl->req_prefill_ms / 1000.0 : 0.0;
                q4w_log("slot %u prefill %u tok (%.1fs, %.0f t/s)", h.slot, sl->req_prefill_tok, pf_s,
                        pf_s > 0.0 ? (double)sl->req_prefill_tok / pf_s : 0.0);
            }
        } else if (!verify) {
            q4w_slot_note_prefill_done(sl, h.slot);
            if (sl->req_decode_t0 == 0.0) sl->req_decode_t0 = now_ms();
            sl->req_decode_tok += h.n_tok;
            sl->req_decode_steps++;
            W->tot_decode_tok += h.n_tok;
        }
        if (verify) {
            memcpy(sl->vtok, tk, (size_t)h.n_tok * 4u);
            sl->v_start = h.pos0; sl->v_n = h.n_tok; sl->v_pending = true; sl->v_fill = fill;
            if (v.has_pos3) {
                memcpy(sl->v_pre, v.pos3.pre, sizeof(sl->v_pre));
                sl->v_rope_delta = v.pos3.rope_delta;
                sl->v_pre_valid = true;
            } else {
                sl->v_pre_valid = false;
            }
            sl->logits_pos = UINT32_MAX;
        } else {
            sl->v_pending = false;
            sl->mtp_kv_end = qs_mtp_kv_advance(sl->mtp_kv_end, h.pos0, h.n_tok, fill);
            if (q4w_store_toks(sl, h.pos0, tk, h.n_tok) != 0) { worker_err(fd, "STEP", "token history allocation failed"); return 1; }
            sl->logits_pos = (h.flags & (QS_F_SAMPLE | QS_F_LOGITS | QS_F_LOGITS_OUT)) ? h.pos0 + h.n_tok : UINT32_MAX;
        }
        if (h.flags & QS_F_NEED_HIDDEN) blen = ob;
    } else if (sl->logits_pos != (uint32_t)p36_session_pos(sl->s)) {
        worker_err(fd, "STEP refused", "a sample-only step needs the logits of the current position");
        return 1;
    } else {
        q4w_slot_note_prefill_done(sl, h.slot);
    }
    if (h.flags & QS_F_DRAFT) {   /* sample, then draft for the sampled token (plain step, replay or sample-only) */
        qs_spec_res sr;
        memset(&sr, 0, sizeof(sr));
        sr.rows = h.n_tok;
        sr.commit_n = h.n_tok;
        if (q4w_sample_draft(W, sl, &v.req, v.req.rng, &v.spec, h.n_tok, &sr, err, sizeof(err)) != 0) {
            worker_err(fd, "STEP", err);
            return 1;
        }
        memcpy(body, &sr, sizeof(sr));
        blen = sizeof(sr);
    } else if (h.flags & QS_F_SAMPLE) {
        qs_sample_res res;
        qs_json_wire jout;
        memset(&res, 0, sizeof(res));
        if (q4w_sample(W->e, sl, &v.req, v.json, &jout, &res) != 0) { worker_err(fd, "STEP", "sampling failed"); return 1; }
        memcpy(body, &res, sizeof(res));
        blen = sizeof(res);
        if (v.req.flags & QS_SF_JSON) { memcpy(body + blen, &jout, sizeof(jout)); blen += sizeof(jout); }
    } else if (h.flags & QS_F_LOGITS_OUT) {
        blen = (size_t)rows * (size_t)W->n_vocab * sizeof(float);
        memcpy(body, W->lg, blen);
    } else if (h.flags & QS_F_TOP2) {
        blen = (size_t)rows * 2u * sizeof(int32_t);
        memcpy(body, W->lg, blen);
    } else if (!(h.flags & QS_F_NEED_HIDDEN)) {
        const int32_t ack = 0;
        memcpy(body, &ack, sizeof(ack));
        blen = sizeof(ack);
    }
    if (sl->dump && h.n_tok && !verify && (h.flags & (QS_F_SAMPLE | QS_F_LOGITS | QS_F_LOGITS_OUT))) q4w_dump_row(sl);
    q4w_maybe_status(W);
    memcpy(W->out, &h, sizeof(h));
    return rpc_send(fd, P36_RPC_MSG_RESULT, W->out, sizeof(h) + blen, NULL) != 0;
}

/* Pool batch (QS_STEP_BATCH): 2..4 slots, one decode token each, ONE stage forward
 * (p36_qwen4_stage_run_f with n_rows sessions takes the Qwen4 batched rows driver). Per row afterwards exactly what q4w_step
 * does for a plain 1-row decode STEP, in row order. 0 = go on, 1 = stop. */
static int q4w_step_batch(q4w_t *W, int fd, const uint8_t *buf, size_t len) {
    char err[256] = {0};
    qs_bstep_view v;
    const int prc = qs_bstep_parse(buf, len, W->last, W->parity, &v);
    if (prc != 0) { worker_err(fd, "STEP_BATCH refused", qs_parse_strerror(prc)); return 1; }
    const uint32_t n = v.h.n_rows, f = v.h.flags;
    p36_session *ss[QS_MAX_BATCH];
    q4w_slot *sl[QS_MAX_BATCH];
    int tk[QS_MAX_BATCH];
    bool fillr[QS_MAX_BATCH] = {false};
    for (uint32_t r = 0; r < n; r++) {
        int32_t t;
        memcpy(&t, v.toks + (size_t)r * 4u, 4);
        tk[r] = (int)t;
        sl[r] = &W->slot[v.rows[r].slot];
        if (!sl[r]->s) { worker_err(fd, "STEP_BATCH refused", "slot does not exist"); return 1; }
        ss[r] = sl[r]->s;
        if (v.rows[r].pos0 == 0u || v.rows[r].pos0 != (uint32_t)p36_session_pos(ss[r])) {
            snprintf(err, sizeof(err), "row %u: slot %u is at %d, batch row at %u (a batch row continues a slot)", r,
                     v.rows[r].slot, p36_session_pos(ss[r]), v.rows[r].pos0);
            worker_err(fd, "STEP_BATCH refused", err);
            return 1;
        }
    }
    for (uint32_t r = 0; r < n; r++) {
        if ((f & QS_F_SAMPLE) && (v.rv[r].req.flags & QS_SF_BIAS_SET)) {
            qs_step_view tv;
            memset(&tv, 0, sizeof(tv));
            tv.req = v.rv[r].req; tv.bias_ids = v.rv[r].bias_ids; tv.bias_vals = v.rv[r].bias_vals;
            if (q4w_store_bias(sl[r], &tv) != 0) { worker_err(fd, "STEP_BATCH", "bias allocation failed"); return 1; }
        }
        if (sl[r]->spec) p36_qwen4_stage_spec_drop(ss[r], sl[r]->spec);   /* any other STEP ends a drafted cycle */
        sl[r]->nd_pending = false;
        /* MTP by load: QS_BR_MTP_FILL (or --mtp-fill always) fills this row's MTP KV; the rows driver runs the
         * single-session fill per row after the batched layers (rebase/mtp_by_load/DESIGN.md section 3) */
        if ((v.rows[r].rflags & QS_BR_MTP_FILL) && !W->mtp_cap) {
            worker_err(fd, "STEP_BATCH refused", "QS_BR_MTP_FILL on a worker without an MTP head (--no-mtp)");
            return 1;
        }
        fillr[r] = W->last && W->mtp_cap && qs_brow_fill(v.rows[r].rflags, W->fill_always);
        if (W->last && W->mtp_cap && p36_qwen4_stage_mtp_fill(ss[r], fillr[r] ? 1 : 0) < 0) {
            worker_err(fd, "STEP_BATCH", "cannot switch the MTP fill");
            return 1;
        }
    }
    const size_t echo = qs_bstep_echo_len(n);
    uint8_t *body = W->out + echo;
    const size_t body_cap = W->out_cap - echo;
    size_t ob = 0, blen = 0;
    void *lg = (f & (QS_F_LOGITS_OUT | QS_F_TOP2)) ? (void *)W->lg : NULL;
    const bool dev = (f & (QS_F_SAMPLE | QS_F_LOGITS)) != 0u;
    const uint32_t api = ((f & QS_F_TOP2) ? P36_STAGE_TOP2 : 0u) | (dev ? P36_STAGE_LOGITS_DEV : 0u) |
                         ((f & QS_F_HIDDEN_F16) ? P36_STAGE_BOUNDARY_F16 : 0u);
    const int rc = p36_qwen4_stage_run_f(W->e, ss, n, tk, W->lo, W->hi, v.bnd, v.bnd_bytes,
                                         W->last ? NULL : body, W->last ? 0 : body_cap, W->last ? NULL : &ob,
                                         (float *)lg, err, sizeof(err), api);
    if (rc != 0) { worker_err(fd, "stage batch forward failed", err); return 1; }
    for (uint32_t r = 0; r < n; r++) {
        const uint32_t pos0 = v.rows[r].pos0;
        sl[r]->v_pending = false;
        sl[r]->mtp_kv_end = qs_mtp_kv_advance(sl[r]->mtp_kv_end, pos0, 1u, fillr[r]);
        if (fillr[r]) W->n_batch_fill++;
        if (q4w_store_toks(sl[r], pos0, &tk[r], 1u) != 0) { worker_err(fd, "STEP_BATCH", "token history allocation failed"); return 1; }
        sl[r]->logits_pos = (f & (QS_F_SAMPLE | QS_F_LOGITS | QS_F_LOGITS_OUT)) ? pos0 + 1u : UINT32_MAX;
        q4w_slot_note_prefill_done(sl[r], v.rows[r].slot);
        if (sl[r]->req_decode_t0 == 0.0) sl[r]->req_decode_t0 = now_ms();
        sl[r]->req_decode_tok++;
        sl[r]->req_decode_steps++;
        W->tot_decode_tok++;
    }
    if (f & QS_F_SAMPLE) {
        for (uint32_t r = 0; r < n; r++) {
            qs_sample_res res;
            memset(&res, 0, sizeof(res));
            if (q4w_sample(W->e, sl[r], &v.rv[r].req, NULL, NULL, &res) != 0) { worker_err(fd, "STEP_BATCH", "sampling failed"); return 1; }
            memcpy(body + (size_t)r * sizeof(res), &res, sizeof(res));
        }
        blen = (size_t)n * sizeof(qs_sample_res);
    } else if (f & QS_F_LOGITS_OUT) {
        blen = (size_t)n * (size_t)W->n_vocab * sizeof(float);
        memcpy(body, W->lg, blen);
    } else if (f & QS_F_TOP2) {
        blen = (size_t)n * 2u * sizeof(int32_t);
        memcpy(body, W->lg, blen);
    } else if (f & QS_F_NEED_HIDDEN) {
        blen = ob;
    } else {
        const int32_t ack = 0;
        memcpy(body, &ack, sizeof(ack));
        blen = sizeof(ack);
    }
    if (f & (QS_F_SAMPLE | QS_F_LOGITS | QS_F_LOGITS_OUT))
        for (uint32_t r = 0; r < n; r++) if (sl[r]->dump) q4w_dump_row(sl[r]);
    W->n_batch[n]++;
    static long every = -1;   /* P36_QSTAGE_BATCH_STATS_EVERY: a stats line every N batch frames (default 64) */
    if (every < 0) { const char *ev = getenv("P36_QSTAGE_BATCH_STATS_EVERY"); every = ev && atol(ev) > 0 ? atol(ev) : 64L; }
    const uint64_t nb = W->n_batch[2] + W->n_batch[3] + W->n_batch[4];
    if (nb % (uint64_t)every == 0u) q4w_batch_stats(W, "running");
    q4w_maybe_status(W);
    memcpy(W->out, &v.h, sizeof(v.h));
    memcpy(W->out + sizeof(v.h), v.rows, (size_t)n * sizeof(qs_brow));
    return rpc_send(fd, P36_RPC_MSG_RESULT, W->out, echo + blen, NULL) != 0;
}

/* ---- snapshot frames 37..40 (p36_qstage_proto.h). A refusal is a status in the RESULT and the worker
 * keeps serving; only a malformed frame is an ERROR (and stops, as every malformed frame). ---- */

static q4w_slot *q4w_slot_of(q4w_t *W, uint32_t slot) {
    return slot < QS_MAX_SLOTS && W->slot[slot].s ? &W->slot[slot] : NULL;
}

/* A slot whose session failed a load: a fresh session at position 0 (the next STEP at 0 works as for a new slot). */
static int q4w_slot_restart(q4w_t *W, q4w_slot *sl) {
    const uint32_t ctx = sl->ctx;
    q4w_free_slot(sl);
    sl->ctx = ctx;
    return p36_session_create(&sl->s, W->e, (int)ctx);
}

static int q4w_snap(q4w_t *W, int fd, uint32_t type, const uint8_t *buf, size_t len) {
    char err[256] = {0};
    qs_snap q;
    if (len != sizeof(q)) { worker_err(fd, type == QS_SNAPSHOT ? "SNAPSHOT" : "ROLLBACK", "bad length"); return 1; }
    memcpy(&q, buf, sizeof(q));
    q4w_slot *sl = q4w_slot_of(W, q.slot);
    int32_t rc;
    if (!sl) { rc = -ENOENT; snprintf(err, sizeof(err), "slot does not exist"); }
    else if (sl->v_pending) { rc = -EBUSY; snprintf(err, sizeof(err), "a verify is pending (commit or rewind it first)"); }
    else if (type == QS_SNAPSHOT) {
        p36_qwen4_stage_set_mtp_end(sl->s, sl->mtp_kv_end);   /* card #280: the snapshot keeps the watermark */
        rc = p36_qwen4_stage_snapshot(W->e, sl->s, W->lo, W->hi, q.snap_id, q.pos, err, sizeof(err));
    } else {
        rc = p36_qwen4_stage_rollback(W->e, sl->s, W->lo, W->hi, q.snap_id, q.pos, err, sizeof(err));
        if (rc == 0) {
            /* card #280: the snapshot's watermark, cut to the live one if that went below it since */
            sl->mtp_kv_end = qs_mtp_kv_after_rollback(sl->mtp_kv_end, p36_qwen4_stage_mtp_end(sl->s), q.pos);
            sl->logits_pos = UINT32_MAX;   /* the coordinator evaluates at least one token after a rollback */
            if (sl->spec) p36_qwen4_stage_spec_drop(sl->s, sl->spec);   /* a held cycle belongs to another position */
            sl->nd_pending = false;
        }
    }
    if (rc != 0) fprintf(stderr, "worker: %s slot %u pos %u id %u: %d %s\n", type == QS_SNAPSHOT ? "snapshot" : "rollback",
                         q.slot, q.pos, q.snap_id, (int)rc, err);
    return q4w_reply_int(fd, rc) != 0;
}

/* Keep the q4p-*.q4sc records of the checkpoint dir under --ckpt-max-gb: the oldest (mtime) go first, never `keep`. */
static void q4w_ckpt_evict(const char *keep) {
    if (!g_ckpt_dir || !g_ckpt_cap_bytes) return;
    for (int guard = 0; guard < 4096; guard++) {
        DIR *d = opendir(g_ckpt_dir);
        if (!d) return;
        uint64_t total = 0;
        char oldest[640] = {0};
        time_t ot = 0;
        struct dirent *de;
        while ((de = readdir(d)) != NULL) {
            const size_t nl = strlen(de->d_name);
            if (strncmp(de->d_name, "q4p-", 4) != 0 || nl < 6 || strcmp(de->d_name + nl - 5, ".q4sc") != 0) continue;
            char p[640];
            struct stat st;
            snprintf(p, sizeof(p), "%s/%s", g_ckpt_dir, de->d_name);
            if (stat(p, &st) != 0) continue;
            total += (uint64_t)st.st_size;
            if (keep && !strcmp(p, keep)) continue;
            if (!oldest[0] || st.st_mtime < ot) { snprintf(oldest, sizeof(oldest), "%s", p); ot = st.st_mtime; }
        }
        closedir(d);
        if (total <= g_ckpt_cap_bytes || !oldest[0]) return;
        fprintf(stderr, "worker: checkpoint dir over %.2f GB, removing %s\n", (double)g_ckpt_cap_bytes / 1073741824.0, oldest);
        if (unlink(oldest) != 0) return;
    }
}

static void q4w_ram_ckpt_free(q4w_t *W) {
    for (int i = 0; i < W->ram_ckpt_len; i++) free(W->ram_ckpt[i].data);
    memset(W->ram_ckpt, 0, sizeof(W->ram_ckpt));
    W->ram_ckpt_len = 0;
    W->ram_ckpt_used = 0;
}

static q4w_ram_ckpt_entry *q4w_ram_ckpt_find(q4w_t *W, uint64_t key) {
    for (int i = 0; i < W->ram_ckpt_len; i++) {
        if (W->ram_ckpt[i].key == key) {
            W->ram_ckpt[i].last_used = ++W->ram_ckpt_clock;
            return &W->ram_ckpt[i];
        }
    }
    return NULL;
}

static int q4w_ram_ckpt_put(q4w_t *W, uint64_t key, uint8_t *data, uint64_t bytes) {
    if (!W->ram_ckpt_budget || bytes == 0 || bytes > W->ram_ckpt_budget) return -ENOSPC;
    /* Replace existing key if present */
    for (int i = 0; i < W->ram_ckpt_len; i++) {
        if (W->ram_ckpt[i].key == key) {
            W->ram_ckpt_used -= W->ram_ckpt[i].bytes;
            free(W->ram_ckpt[i].data);
            for (int j = i + 1; j < W->ram_ckpt_len; j++) W->ram_ckpt[j - 1] = W->ram_ckpt[j];
            W->ram_ckpt_len--;
            break;
        }
    }
    while (W->ram_ckpt_len > 0 && (W->ram_ckpt_len >= Q4W_RAM_CKPT_MAX || W->ram_ckpt_used + bytes > W->ram_ckpt_budget)) {
        int victim = 0;
        for (int i = 1; i < W->ram_ckpt_len; i++) {
            if (W->ram_ckpt[i].last_used < W->ram_ckpt[victim].last_used) victim = i;
        }
        W->ram_ckpt_used -= W->ram_ckpt[victim].bytes;
        free(W->ram_ckpt[victim].data);
        for (int j = victim + 1; j < W->ram_ckpt_len; j++) W->ram_ckpt[j - 1] = W->ram_ckpt[j];
        W->ram_ckpt_len--;
    }
    if (W->ram_ckpt_len >= Q4W_RAM_CKPT_MAX || W->ram_ckpt_used + bytes > W->ram_ckpt_budget) return -ENOSPC;
    q4w_ram_ckpt_entry *e = &W->ram_ckpt[W->ram_ckpt_len++];
    e->key = key;
    e->data = data;
    e->bytes = bytes;
    e->last_used = ++W->ram_ckpt_clock;
    W->ram_ckpt_used += bytes;
    return 0;
}

static int q4w_save_ram(q4w_t *W, int fd, const uint8_t *buf, size_t len) {
    char err[1024] = {0};
    qs_save q;
    if (len != sizeof(q)) { worker_err(fd, "SAVE_STAGE_RAM", "bad length"); return 1; }
    memcpy(&q, buf, sizeof(q));
    q4w_slot *sl = q4w_slot_of(W, q.slot);
    qs_save_res r;
    memset(&r, 0, sizeof(r));
    if (!W->ram_ckpt_budget) { r.status = -ENOTSUP; snprintf(err, sizeof(err), "no --ram-kv-pool-mib on this worker"); }
    else if (!sl) { r.status = -ENOENT; snprintf(err, sizeof(err), "slot does not exist"); }
    else if (q.rows == 0u || p36_session_pos(sl->s) != (int)q.rows) {
        r.status = -ESTALE;
        snprintf(err, sizeof(err), "slot is at %d, the save is for %u", p36_session_pos(sl->s), q.rows);
    } else if (sl->v_pending) { r.status = -EBUSY; snprintf(err, sizeof(err), "a verify is pending"); }
    else {
        char *mbuf = NULL;
        size_t mlen = 0;
        FILE *f = open_memstream(&mbuf, &mlen);
        if (!f) { r.status = -ENOMEM; snprintf(err, sizeof(err), "open_memstream failed"); }
        else {
            p36_qwen4_stage_set_mtp_end(sl->s, sl->mtp_kv_end);
            int rc = p36_qwen4_stage_save(sl->s, W->lo, W->hi, 0u, P36_CKPT_KV | P36_CKPT_TAIL, f, err, sizeof(err));
            if (fclose(f) != 0 && rc == 0) { rc = -ENOMEM; snprintf(err, sizeof(err), "memstream close failed"); }
            if (rc == 0) {
                rc = q4w_ram_ckpt_put(W, q.key, (uint8_t *)mbuf, (uint64_t)mlen);
                if (rc == 0) {
                    r.bytes = (uint64_t)mlen;
                    mbuf = NULL;
                } else {
                    snprintf(err, sizeof(err), "record %.1f MiB exceeds worker --ram-kv-pool-mib (%.1f MiB)",
                             (double)mlen / 1048576.0, (double)W->ram_ckpt_budget / 1048576.0);
                }
            }
            free(mbuf);
            r.status = rc;
        }
    }
    if (r.status != 0) q4w_log("ramkv save slot %u rows %u failed: %d %s", q.slot, q.rows, (int)r.status, err);
    else q4w_log("ramkv saved slot %u rows %u (%.1f MiB, pool %.1f/%.1f MiB, mtp_end=%u)",
                 q.slot, q.rows, (double)r.bytes / 1048576.0,
                 (double)W->ram_ckpt_used / 1048576.0, (double)W->ram_ckpt_budget / 1048576.0,
                 sl ? sl->mtp_kv_end : 0u);
    return rpc_send(fd, P36_RPC_MSG_RESULT, &r, sizeof(r), NULL) != 0;
}

static int q4w_save(q4w_t *W, int fd, const uint8_t *buf, size_t len) {
    char err[1024] = {0};
    qs_save q;
    if (len != sizeof(q)) { worker_err(fd, "SAVE_STAGE", "bad length"); return 1; }
    memcpy(&q, buf, sizeof(q));
    q4w_slot *sl = q4w_slot_of(W, q.slot);
    qs_save_res r;
    memset(&r, 0, sizeof(r));
    if (!g_ckpt_dir) { r.status = -ENOTSUP; snprintf(err, sizeof(err), "no --ckpt-dir on this worker"); }
    else if (!sl) { r.status = -ENOENT; snprintf(err, sizeof(err), "slot does not exist"); }
    else if (q.rows == 0u || p36_session_pos(sl->s) != (int)q.rows) {
        r.status = -ESTALE;
        snprintf(err, sizeof(err), "slot is at %d, the save is for %u", p36_session_pos(sl->s), q.rows);
    } else if (sl->v_pending) { r.status = -EBUSY; snprintf(err, sizeof(err), "a verify is pending"); }
    else {
        char path[640], tmp[700];
        qs_ckpt_name(path, sizeof(path), g_ckpt_dir, q.key, W->lo, W->hi);
        snprintf(tmp, sizeof(tmp), "%s.tmp.%ld", path, (long)getpid());
        FILE *f = fopen(tmp, "wb");
        if (!f) { r.status = -errno; snprintf(err, sizeof(err), "cannot create %s: %s", tmp, strerror(errno)); }
        else {
            p36_qwen4_stage_set_mtp_end(sl->s, sl->mtp_kv_end);   /* card #280: a version 2 record carries it */
            int rc = p36_qwen4_stage_save(sl->s, W->lo, W->hi, 0u, P36_CKPT_KV | P36_CKPT_TAIL, f, err, sizeof(err));
            if (fflush(f) != 0 && rc == 0) { rc = -EIO; snprintf(err, sizeof(err), "write %s: %s", tmp, strerror(errno)); }
            if (fclose(f) != 0 && rc == 0) { rc = -EIO; snprintf(err, sizeof(err), "close %s: %s", tmp, strerror(errno)); }
            if (rc == 0 && rename(tmp, path) != 0) { rc = -errno; snprintf(err, sizeof(err), "rename %s: %s", path, strerror(errno)); }
            struct stat st;
            if (rc == 0 && stat(path, &st) == 0) r.bytes = (uint64_t)st.st_size;
            if (rc != 0) unlink(tmp);
            else q4w_ckpt_evict(path);
            r.status = rc;
        }
    }
    if (r.status != 0) fprintf(stderr, "worker: save slot %u rows %u: %d %s\n", q.slot, q.rows, (int)r.status, err);
    else fprintf(stderr, "worker: saved slot %u rows %u bytes %llu mtp_end %u\n", q.slot, q.rows, (unsigned long long)r.bytes,
                 sl ? sl->mtp_kv_end : 0u);
    return rpc_send(fd, P36_RPC_MSG_RESULT, &r, sizeof(r), NULL) != 0;
}

static int q4w_load(q4w_t *W, int fd, const uint8_t *buf, size_t len) {
    char err[1024] = {0};
    qs_load q;
    if (len < sizeof(q)) { worker_err(fd, "LOAD_STAGE", "bad length"); return 1; }
    memcpy(&q, buf, sizeof(q));
    if (len != sizeof(q) + (size_t)q.n_tok * 4u) { worker_err(fd, "LOAD_STAGE", "token count does not match the frame"); return 1; }
    q4w_slot *sl = q4w_slot_of(W, q.slot);
    qs_load_res r;
    memset(&r, 0, sizeof(r));
    int32_t *toks = NULL;
    if (!g_ckpt_dir && !W->ram_ckpt_budget) {
        r.status = -ENOTSUP;
        snprintf(err, sizeof(err), "no --ckpt-dir or --ram-kv-pool-mib on this worker");
        goto reply;
    }
    if (!sl) { r.status = -ENOENT; snprintf(err, sizeof(err), "slot does not exist"); goto reply; }
    if (q.n_tok == 0u || q.n_tok >= sl->ctx) { r.status = -EINVAL; snprintf(err, sizeof(err), "%u tokens for a ctx of %u", q.n_tok, sl->ctx); goto reply; }
    toks = (int32_t *)malloc((size_t)q.n_tok * 4u);
    if (!toks) { r.status = -ENOMEM; goto reply; }
    memcpy(toks, buf + sizeof(q), (size_t)q.n_tok * 4u);
    {
        char path[640] = {0};
        FILE *f = NULL;
        uint64_t fsize = 0;
        bool from_ram = false;
        q4w_ram_ckpt_entry *re = W->ram_ckpt_budget ? q4w_ram_ckpt_find(W, q.key) : NULL;
        if (re && re->data && re->bytes > 0) {
            f = fmemopen(re->data, (size_t)re->bytes, "rb");
            if (f) { fsize = re->bytes; from_ram = true; }
        }
        if (!f && g_ckpt_dir) {
            qs_ckpt_name(path, sizeof(path), g_ckpt_dir, q.key, W->lo, W->hi);
            struct stat st;
            f = fopen(path, "rb");
            if (f && fstat(fileno(f), &st) == 0) {
                fsize = (uint64_t)st.st_size;
            } else {
                if (f) { fclose(f); f = NULL; }
            }
        }
        if (!f) {
            r.status = -ENOENT;
            snprintf(err, sizeof(err), "no record for key %016llx", (unsigned long long)q.key);
            goto reply;
        }
        uint32_t w[P36_Q4SC_HDR_WORDS];   /* the header first: the logits flag is not in the load's outputs */
        p36_q4sc_hdr h;
        memset(&h, 0, sizeof(h));
        if (fread(w, sizeof(uint32_t), P36_Q4SC_HDR_WORDS, f) == P36_Q4SC_HDR_WORDS) p36_q4sc_hdr_unpack(w, &h);
        rewind(f);
        uint32_t rows = 0, parts = 0;
        if (sl->v_pending) { r.status = -EBUSY; snprintf(err, sizeof(err), "a verify is pending"); fclose(f); goto reply; }
        int rc = p36_qwen4_stage_load(sl->s, W->lo, W->hi, f, fsize, &rows, &parts, err, sizeof(err));
        fclose(f);
        if (rc == 0 && (rows != q.n_tok || parts != (P36_CKPT_KV | P36_CKPT_TAIL) || h.rows != rows)) {
            rc = -EBADMSG;
            snprintf(err, sizeof(err), "record holds %u rows (parts %u), the load is for %u tokens", rows, parts, q.n_tok);
        }
        if (rc == 0) rc = p36_qwen4_stage_load_finish(sl->s, toks, q.n_tok, err, sizeof(err));
        if (rc == 0 && q4w_store_toks(sl, 0u, toks, q.n_tok) != 0) rc = -ENOMEM;
        if (rc != 0) {   /* the session may hold part of the record: start the slot over */
            if (q4w_slot_restart(W, sl) != 0) { worker_err(fd, "LOAD_STAGE", "session re-create failed"); free(toks); return 1; }
        } else {
            if (!from_ram && path[0]) (void)utime(path, NULL);   /* recently used: last to be evicted */
            sl->v_pending = false;
            if (sl->spec) p36_qwen4_stage_spec_drop(sl->s, sl->spec);   /* a held cycle is not slot state */
            sl->nd_pending = false;
            /* card #280: a version 2 record restores its MTP KV watermark; a version 1 record gives 0 (the hole stays:
             * no MTP cycle until the request refills). The draft guard (qs_mtp_kv_ready) needs it == the position. */
            const uint32_t me = W->last && W->mtp_cap ? p36_qwen4_stage_mtp_end(sl->s) : 0u;
            sl->mtp_kv_end = me <= rows ? me : 0u;
            r.rows = rows;
            r.logits = (W->last && (h.flags & P36_Q4SC_F_LOGITS)) ? 1u : 0u;
            r.mtp_end = sl->mtp_kv_end;   /* PROPOSED wire (was pad = 0): the coordinator's mirror */
            sl->logits_pos = r.logits ? rows : UINT32_MAX;
            q4w_log("loaded slot %u rows %u (%s, v%u, mtp_end=%u%s)", q.slot, rows, from_ram ? "ramkv" : "disk",
                    h.version, sl->mtp_kv_end, sl->mtp_kv_end == rows ? "" : ", MTP hole");
        }
        r.status = rc;
    }
reply:
    free(toks);
    if (r.status != 0) fprintf(stderr, "worker: load slot %u (%u tokens): %d %s\n", q.slot, q.n_tok, (int)r.status, err);
    return rpc_send(fd, P36_RPC_MSG_RESULT, &r, sizeof(r), NULL) != 0;
}

/* One frame of any type. 0 = go on, 1 = stop with failure, 2 = clean end (KL FREE). */
static int q4w_handle(q4w_t *W, int fd, uint32_t type, const uint8_t *buf, size_t len) {
    char err[256] = {0};
    if (type == QS_STEP) return q4w_step(W, fd, buf, len);
    if (type == QS_STEP_BATCH) return q4w_step_batch(W, fd, buf, len);
    if (type == QS_HELLO_EXT) {   /* the numerics env list. A difference is refused and the worker stops */
        char mine[QS_ENV_MAX + 1u];
        uint8_t reply[sizeof(qs_hello_ext_res) + QS_ENV_NAMES_MAX + 1u];
        if (len > QS_ENV_MAX) { worker_err(fd, "HELLO_EXT", "env list too long"); return 1; }
        const int ml = qs_env_collect(environ, mine, sizeof(mine));
        if (ml < 0) { worker_err(fd, "HELLO_EXT", "this worker's env list does not fit"); return 1; }
        char *names = (char *)(reply + sizeof(qs_hello_ext_res));
        const int nd = qs_env_diff(mine, (size_t)ml, (const char *)buf, len, names, QS_ENV_NAMES_MAX + 1u);
        if (nd < 0) { worker_err(fd, "HELLO_EXT", "env list does not parse (NAME=VALUE lines)"); return 1; }
        qs_hello_ext_res er = { nd == 0 ? 0 : -EINVAL, (uint32_t)nd };
        memcpy(reply, &er, sizeof(er));
        const size_t nl = nd ? strlen(names) : 0u;
        const int src = rpc_send(fd, P36_RPC_MSG_RESULT, reply, sizeof(er) + nl, NULL);
        if (nd) q4w_log("HELLO_EXT refused: numerics env differs on %d name(s): %s", nd, names);
        else { W->env_ok = true; q4w_log("numerics env verified"); }
        return (src != 0 || nd != 0) ? 1 : 0;
    }
    if (type == QS_CREATE) {
        qs_create c;
        if (!W->env_ok) { worker_err(fd, "CREATE refused", "send HELLO_EXT (numerics env list) first"); return 1; }
        if (len != sizeof(c)) { worker_err(fd, "CREATE", "bad length"); return 1; }
        memcpy(&c, buf, sizeof(c));
        if (c.slot >= QS_MAX_SLOTS) { worker_err(fd, "CREATE", "slot out of range"); return 1; }
        q4w_free_slot(&W->slot[c.slot]);
        W->slot[c.slot].ctx = c.ctx ? c.ctx : (uint32_t)W->ctx_default;
        qs_create_res r;
        memset(&r, 0, sizeof(r));
        if (p36_session_create(&W->slot[c.slot].s, W->e, (int)W->slot[c.slot].ctx) != 0) {
            r.status = -2;
            q4w_log("slot %u create failed (ctx=%u)", c.slot, W->slot[c.slot].ctx);
        } else {
            r.config_hash = p36_qwen4_stage_config_hash(W->slot[c.slot].s);
            /* capability bits in the former pad (0 from an older worker = no MTP) */
            const int mtp_sessions = W->last && W->mtp_cap && p36_engine_has_mtp(W->e);
            r.pad = qs_caps_make(mtp_sessions, p36_engine_mtp_draft_tokens(W->e));
            /* pool batch: QS_STEP_BATCH will run batched. With MTP sessions also QS_CAP_BATCH_MTP: rows that carry
             * QS_BR_MTP_FILL are filled one by one after the batched layers (MTP by load). P36_QSTAGE_BATCH=0: no
             * batching (A/B); P36_QSTAGE_BATCH_MTP=0: the old rule (an MTP worker does not batch) */
            const char *qb = getenv("P36_QSTAGE_BATCH");
            const char *qbm = getenv("P36_QSTAGE_BATCH_MTP");
            r.pad |= qs_caps_batch_bits(mtp_sessions, qb && qb[0] == '0', qbm && qbm[0] == '0');
            /* response_format: QS_SF_JSON on a sample STEP. P36_QSTAGE_NO_JSON=1 (gate only) plays an older worker */
            const char *nj = getenv("P36_QSTAGE_NO_JSON");
            if (W->last && !(nj && nj[0] == '1')) r.pad |= QS_CAP_JSON;
            /* vision M-RoPE: QS_F_POS3 on STEP (every stage, not just last). P36_QSTAGE_NO_POS3=1 plays an older worker */
            const char *np = getenv("P36_QSTAGE_NO_POS3");
            if (!(np && np[0] == '1')) r.pad |= QS_CAP_POS3;
            /* FP16 hidden-state wire: QS_F_HIDDEN_F16 on STEP/STEP_BATCH. P36_QSTAGE_NO_HIDDEN_F16=1 plays an older worker */
            const char *nf16 = getenv("P36_QSTAGE_NO_HIDDEN_F16");
            if (!(nf16 && nf16[0] == '1')) r.pad |= QS_CAP_HIDDEN_F16;
            /* In-RAM checkpoint store (--ram-kv-pool-mib / P36_QSTAGE_RAM_KV_MIB) */
            if (W->ram_ckpt_budget > 0) r.pad |= QS_CAP_RAM_CKPT;
            char caps_str[128];
            snprintf(caps_str, sizeof(caps_str), "%s%s%s%s%s%s%s",
                     qs_caps_mtp(r.pad) ? "mtp" : "",
                     qs_caps_batch(r.pad) ? (qs_caps_mtp(r.pad) ? ",batch" : "batch") : "",
                     qs_caps_batch_mtp(r.pad) ? ",batch-mtp" : "",
                     qs_caps_json(r.pad) ? ",json" : "",
                     qs_caps_pos3(r.pad) ? ",pos3" : "",
                     qs_caps_hidden_f16(r.pad) ? ",f16" : "",
                     qs_caps_ram_ckpt(r.pad) ? ",ramkv" : "");
            q4w_log("slot %u created (ctx=%u, caps=%s)", c.slot, W->slot[c.slot].ctx,
                    caps_str[0] ? caps_str : "none");
        }
        return rpc_send(fd, P36_RPC_MSG_RESULT, &r, sizeof(r), NULL) != 0;
    }
    if (type == QS_FREE) {
        uint32_t slot;
        if (len != sizeof(slot)) { worker_err(fd, "FREE", "bad length"); return 1; }
        memcpy(&slot, buf, sizeof(slot));
        if (slot < QS_MAX_SLOTS) {
            if (W->slot[slot].req_prefill_tok > 0u || W->slot[slot].req_decode_tok > 0u)
                q4w_slot_log_summary(&W->slot[slot], slot, "freed");
            else if (W->slot[slot].s)
                q4w_log("slot %u freed", slot);
            q4w_free_slot(&W->slot[slot]);
        }
        return q4w_reply_int(fd, 0) != 0;
    }
    if (type == QS_SPEC_COMMIT || type == QS_SPEC_REWIND || type == QS_SPEC_ABORT) {
        qs_spec_ctl q;
        if (len != sizeof(q)) { worker_err(fd, "SPEC", "bad length"); return 1; }
        memcpy(&q, buf, sizeof(q));
        if (q.slot >= QS_MAX_SLOTS || !W->slot[q.slot].s) { worker_err(fd, "SPEC", "slot does not exist"); return 1; }
        q4w_slot *sl = &W->slot[q.slot];
        int32_t rc;
        if (sl->spec) p36_qwen4_stage_spec_drop(sl->s, sl->spec);   /* a control frame ends a drafted cycle */
        if (type == QS_SPEC_ABORT) {   /* a verify that will not be committed goes back to its snapshot */
            if (!sl->v_pending || q.start != sl->v_start || q.verify_n != sl->v_n) {
                rc = -ESTALE;
                snprintf(err, sizeof(err), "no pending verify at %u of %u rows", q.start, q.verify_n);
            } else {
                rc = p36_qwen4_stage_abort_verify(W->e, sl->s, W->lo, W->hi, err, sizeof(err));
                sl->v_pending = false;
            }
            if (rc != 0) fprintf(stderr, "worker: abort slot %u: %d %s\n", q.slot, rc, err);
            sl->logits_pos = UINT32_MAX;
            return q4w_reply_int(fd, rc) != 0;
        }
        if (type == QS_SPEC_COMMIT) {
            if (!sl->v_pending || q.start != sl->v_start || q.verify_n != sl->v_n || q.n == 0u || q.n > sl->v_n) {
                rc = -ESTALE;
                snprintf(err, sizeof(err), "no pending verify at %u of %u rows", q.start, q.verify_n);
            } else {
                if (W->last && W->mtp_cap) (void)p36_qwen4_stage_mtp_fill(sl->s, sl->v_fill ? 1 : 0);
                if (sl->v_pre_valid) p36_qwen4_stage_set_pos3(sl->s, true, sl->v_rope_delta, sl->v_pre);
                rc = p36_qwen4_stage_commit(W->e, sl->s, W->lo, W->hi, sl->vtok, sl->v_n, q.n, err, sizeof(err));
                if (sl->v_pre_valid) p36_qwen4_stage_set_pos3(sl->s, true, sl->v_rope_delta, NULL);
                sl->v_pending = false;
                if (rc == 0 && q4w_store_toks(sl, sl->v_start, sl->vtok, q.n) != 0) rc = -ENOMEM;
                if (rc == 0) sl->mtp_kv_end = qs_mtp_kv_advance(sl->mtp_kv_end, sl->v_start, q.n, sl->v_fill);
            }
        } else {
            if (q.start == sl->v_start && sl->v_pre_valid)
                p36_qwen4_stage_set_pos3(sl->s, true, sl->v_rope_delta, sl->v_pre);
            rc = q.start != sl->v_start ? -ESTALE
                                        : p36_qwen4_stage_rewind(W->e, sl->s, W->lo, W->hi, q.n, err, sizeof(err));
            if (q.start == sl->v_start && sl->v_pre_valid)
                p36_qwen4_stage_set_pos3(sl->s, true, sl->v_rope_delta, NULL);
            if (rc == 0) sl->mtp_kv_end = qs_mtp_kv_rewind(sl->mtp_kv_end, q.start, q.n);
        }
        if (rc != 0) fprintf(stderr, "worker: %s slot %u: %d %s\n", type == QS_SPEC_COMMIT ? "commit" : "rewind", q.slot, rc, err);
        /* a rewind that keeps rows replays the head part too (logits of row keep_n - 1): the position has logits */
        sl->logits_pos = (type == QS_SPEC_REWIND && rc == 0 && q.n > 0u && W->last) ? q.start + q.n : UINT32_MAX;
        return q4w_reply_int(fd, rc) != 0;
    }
    if (type == QS_SNAPSHOT || type == QS_ROLLBACK) return q4w_snap(W, fd, type, buf, len);
    if (type == QS_SAVE_STAGE) return q4w_save(W, fd, buf, len);
    if (type == QS_SAVE_STAGE_RAM) return q4w_save_ram(W, fd, buf, len);
    if (type == QS_LOAD_STAGE) return q4w_load(W, fd, buf, len);
    if (type == P36_RPC_MSG_FREE) {
        q4w_log_shutdown(W, "coordinator FREE");
        q4w_batch_stats(W, "end");
        return 2;
    }
    if (qs_msg_id_known(type)) {   /* reserved (vision, SPEC_ABORT): refused, nothing changed */
        snprintf(err, sizeof(err), "frame type %u is reserved and not served by this v%u worker", type, QS_PROTO_VERSION);
        worker_err(fd, "refused", err);
        return 0;
    }
    snprintf(err, sizeof(err), "unknown frame type %u", type);
    worker_err(fd, "refused", err);
    return 1;
}

static int q4_run_worker(const char *model, const char *ip, int port, uint32_t lo, uint32_t hi, int ctx, int chunk,
                         bool mtp, bool parity, bool fill_always, uint32_t n_stages, uint32_t stage_id) {
    p36_engine *e = q4_open_engine(model, lo, hi, ctx, chunk, mtp);
    if (!e) return 1;
    q4w_t W;
    memset(&W, 0, sizeof(W));
    W.e = e; W.lo = lo; W.hi = hi; W.ctx_default = ctx; W.last = hi == QS_N_LAYER; W.parity = parity;
    W.mtp_cap = mtp; W.fill_always = fill_always;
    W.n_vocab = p36_engine_vocab_size(e);
    W.start_ms = now_ms();
    W.last_status_ms = W.start_ms;
    W.ram_ckpt_budget = g_ckpt_ram_bytes;
    if (!W.ram_ckpt_budget) {
        const char *re = getenv("P36_QSTAGE_RAM_KV_MIB");
        if (re && re[0]) {
            long mib = atol(re);
            if (mib > 0) W.ram_ckpt_budget = (uint64_t)mib * 1048576ull;
        }
    }
    {
        const char *se = getenv("P36_QSTAGE_STATUS_EVERY_S");
        if (se && se[0]) {
            long v = atol(se);
            W.status_every_s = v >= 0 ? v : 5L;
        } else {
            W.status_every_s = 5L;
        }
    }
    for (uint32_t i = 0; i < QS_MAX_SLOTS; i++) W.slot[i].logits_pos = UINT32_MAX;
    const uint32_t cap_rows = p36_engine_prefill_chunk(e);
    const size_t lg_bytes = (size_t)QS_MAX_VERIFY * (size_t)W.n_vocab * sizeof(float);
    W.out_cap = qs_bstep_echo_len(QS_MAX_BATCH) + (lg_bytes > q4_bnd_bytes(cap_rows) ? lg_bytes : q4_bnd_bytes(cap_rows));
    W.out = malloc(W.out_cap);
    W.lg = malloc(lg_bytes);
    W.mpos_cap = cap_rows;
    W.mpos_buf = (uint32_t *)malloc((size_t)cap_rows * 3u * sizeof(uint32_t));
    q4w_ra R;
    memset(&R, 0, sizeof(R));
    R.cap = sizeof(qs_step) + sizeof(qs_sample_req) + (size_t)QS_MAX_BIAS * 8u + sizeof(qs_json_wire) +
            sizeof(qs_spec_req) + (size_t)cap_rows * 4u + sizeof(qs_pos3_hdr) + (size_t)cap_rows * 12u +
            q4_bnd_bytes(cap_rows);
    {   /* pool batch: the largest QS_STEP_BATCH (4 rows, each with a full bias set) */
        const size_t bcap = qs_bstep_echo_len(QS_MAX_BATCH) +
                            (size_t)QS_MAX_BATCH * (sizeof(qs_sample_req) + (size_t)QS_MAX_BIAS * 8u + 4u) +
                            q4_bnd_bytes(QS_MAX_BATCH);
        if (R.cap < bcap) R.cap = bcap;
    }
    for (int i = 0; i < Q4W_RA; i++) R.buf[i] = malloc(R.cap);
    if (!W.out || !W.lg || !W.mpos_buf || !R.buf[0] || !R.buf[1] || !R.buf[2]) { fprintf(stderr, "worker: out of memory\n"); return 1; }

    int lfd = p36_rpc_listen(ip, port, 4, NULL);
    if (lfd < 0) { q4w_log("listen %s:%d failed: %s", ip, port, p36_rpc_strerror(lfd)); return 1; }
    {
        char head_desc[128] = "";
        if (W.last) {
            if (mtp && p36_engine_has_mtp(e)) {
                snprintf(head_desc, sizeof(head_desc), " +head+mtp(draft=%d,margin=%.1f,fill=%s)",
                         p36_engine_mtp_draft_tokens(e),
                         (double)(g_q4_eopt.mtp_margin >= 0.0f ? g_q4_eopt.mtp_margin : 3.0f),
                         fill_always ? "always" : "request");
            } else {
                snprintf(head_desc, sizeof(head_desc), " +head(no-mtp)");
            }
        }
        q4w_log("listening on %s:%d | stage [%u,%u) of %u%s | ctx=%d chunk=%u sessions=%d kv=%s/%s%s",
                ip, port, lo, hi, QS_N_LAYER, head_desc, ctx, cap_rows, g_sessions,
                p36_kv_cache_type_name(p36_engine_cache_type_k(e)),
                p36_kv_cache_type_name(p36_engine_cache_type_v(e)),
                parity ? " parity" : "");
    }
    p36_rpc_hello local = qs_make_hello(lo, hi, (uint32_t)W.n_vocab, (uint32_t)ctx, cap_rows, g_model_fp, stage_id, n_stages,
                                        g_secret_len > 0);
    p36_rpc_hello peer = {0};
    int fd = -1, rc = 0;
    for (;;) {   /* a connection that fails the handshake is dropped, the worker keeps listening (KL) */
        p36_rpc_set_idle_timeout_ms(10000);
        fd = p36_rpc_accept(lfd, -1);
        if (fd < 0) { q4w_log("accept failed: %s", p36_rpc_strerror(fd)); return 1; }
        p36_rpc_opts ho = { .deadline_ms = 10000 };
        rc = p36_rpc_send_hello(fd, &local, &ho);
        if (rc == 0) rc = p36_rpc_recv_hello(fd, &peer, &ho);
        if (rc == 0) rc = p36_rpc_hello_validate(&local, &peer);
        if (rc == 0 && peer.il_end != lo) rc = P36_RPC_E_RANGE;   /* the coordinator delivers everything before this stage */
        if (rc == 0 && g_secret_len) rc = p36_rpc_auth_accept(fd, g_secret, g_secret_len, &local, &peer, &ho);
        if (rc == 0) break;
        q4w_log("handshake failed, connection dropped: %s", p36_rpc_strerror(rc));
        close(fd);
    }
    close(lfd);
    p36_rpc_set_idle_timeout_ms(0);   /* wait for the next frame as long as the coordinator is busy */
    q4w_log("coordinator attached | upstream [%u,%u) -> here [%u,%u) | fp=%016llx",
            peer.il_start, peer.il_end, lo, hi, (unsigned long long)g_model_fp);

    R.fd = fd;
    pthread_mutex_init(&R.mu, NULL);
    pthread_cond_init(&R.cv, NULL);
    pthread_t th;
    if (pthread_create(&th, NULL, q4w_reader, &R) != 0) return 1;
    int result = 1;
    for (;;) {
        pthread_mutex_lock(&R.mu);
        while (R.n == 0) pthread_cond_wait(&R.cv, &R.mu);
        qs_qent q[Q4W_RA];
        for (int i = 0; i < R.n; i++) {
            const int k = R.ord[i];
            qs_step hs = {0};
            uint32_t mask = 0;
            if (R.rc[k] == 0 && R.type[k] == QS_STEP && R.len[k] >= sizeof(hs)) memcpy(&hs, R.buf[k], sizeof(hs));
            if (R.rc[k] == 0 && R.type[k] == QS_STEP_BATCH && R.len[k] >= sizeof(qs_bstep)) {
                qs_bstep bh;   /* pool batch: STEP-like over the slots of its rows; a short or bad one runs in order */
                memcpy(&bh, R.buf[k], sizeof(bh));
                hs.flags = bh.flags;
                if (bh.n_rows <= QS_MAX_BATCH && R.len[k] >= qs_bstep_echo_len(bh.n_rows)) {
                    for (uint32_t j = 0; j < bh.n_rows; j++) {
                        qs_brow br;
                        memcpy(&br, R.buf[k] + sizeof(bh) + (size_t)j * sizeof(br), sizeof(br));
                        mask |= br.slot < 32u ? (1u << br.slot) : 0xffffffffu;
                    }
                }
                if (!mask) hs.flags = 0;   /* not parsable here: no priority, q4w_step_batch refuses it in order */
            }
            q[i].type = R.rc[k] == 0 ? R.type[k] : 0u;
            q[i].slot = hs.slot; q[i].flags = hs.flags; q[i].skipped = R.skipped[k]; q[i].mask = mask;
        }
        const int pi = qs_pick(q, R.n);
        for (int i = 0; i < R.n; i++) R.skipped[R.ord[i]] = q[i].skipped;
        const int k = R.ord[pi];
        const int frc = R.rc[k];
        const uint32_t ft = R.type[k];
        const size_t fl = R.len[k];
        pthread_mutex_unlock(&R.mu);
        int hrc;
        if (frc == P36_RPC_E_CLOSED) {
            note_transport("worker: coordinator closed the connection without FREE (aborted run)", frc);
            q4w_log_shutdown(&W, "coordinator disconnected");
            hrc = 1;
        } else if (frc != 0) {
            note_transport("worker: recv failed", frc);
            q4w_log_shutdown(&W, "transport error");
            hrc = 1;
        } else {
            hrc = q4w_handle(&W, fd, ft, R.buf[k], fl);
        }
        pthread_mutex_lock(&R.mu);
        for (int i = pi; i + 1 < R.n; i++) R.ord[i] = R.ord[i + 1];
        R.n--;
        R.full[k] = false;
        if (hrc != 0) R.stop = true;
        pthread_cond_broadcast(&R.cv);
        pthread_mutex_unlock(&R.mu);
        if (hrc == 2) { result = 0; break; }
        if (hrc != 0) break;
    }
    shutdown(fd, SHUT_RDWR);   /* unblocks the reader */
    pthread_join(th, NULL);
    close(fd);
    for (uint32_t i = 0; i < QS_MAX_SLOTS; i++) q4w_free_slot(&W.slot[i]);
    q4w_ram_ckpt_free(&W);
    for (int i = 0; i < Q4W_RA; i++) free(R.buf[i]);
    free(W.out); free(W.lg); free(W.mpos_buf);
    p36_engine_close(e);
    return result;
}

/* ================= coordinator (gate driver) ================= */

enum { Q4J_PREFILL = 1, Q4J_DECODE = 2, Q4J_VERIFY = 3 };
typedef struct { int kind; uint32_t off, n, commit_n; bool logits; } q4j_op;

typedef struct {
    p36_engine *e;
    const char *ip; int port;
    uint32_t cut; int ctx; int n_vocab;
    int fd;
    p36_session *s;
    uint8_t *msg; size_t msg_cap;
    uint8_t *res; size_t res_cap;
    bool live;                      /* false during a replay: nothing is dumped */
    bool mtp;                       /* the run uses MTP: every STEP carries QS_F_MTP_FILL (the worker fills per request) */
    FILE *dbnd, *dlg;
    q4j_op *ops; int n_ops, cap_ops;
    int32_t *jt; uint32_t n_jt, cap_jt;
    float *last; size_t last_n;     /* logits of the newest JOURNALED live op that produced any */
    float *cur; size_t cur_n;       /* logits of the live op in flight (copied to last when it is journaled) */
    float *rep; size_t rep_n;       /* the newest logits of the replay */
    size_t cur_bnd_off, cur_bnd_len; /* outgoing boundary of the live pass in flight, inside msg */
    double attach_deadline_ms;
} q4c_t;

static int q4c_argmax(const float *x, int n) {   /* tests/test_qwen4_stage_split argmax_row */
    int b = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}

static const p36_rpc_opts *q4c_opts(q4c_t *C, p36_rpc_opts *o) {
    if (C->attach_deadline_ms <= 0.0) return &g_step_opts;
    double left = C->attach_deadline_ms - now_ms();
    if (left < 200.0) left = 200.0;
    if (left > (double)g_step_opts.deadline_ms) left = (double)g_step_opts.deadline_ms;
    o->deadline_ms = (int)left; o->cancel = NULL; o->cancel_ud = NULL;
    return o;
}

/* One pass through both stages. rows_out (logits) receives rows x n_vocab when want_logits. 0, 1 = local failure,
 * negative = RPC failure (transport, or the worker reported an error: g_exit_code 2). */
static int q4c_pass(q4c_t *C, int kind, const int *toks, uint32_t n, bool want_logits, float *rows_out) {
    char err[256] = {0};
    p36_rpc_opts po;
    const uint32_t pos0 = (uint32_t)p36_session_pos(C->s);
    const bool verify = kind == Q4J_VERIFY;
    qs_step h = { 0u, pos0, n, (want_logits ? QS_F_LOGITS_OUT : 0u) | (verify ? QS_F_VERIFY : 0u) |
                               (kind != Q4J_PREFILL ? QS_F_PRIO : 0u) | (C->mtp ? QS_F_MTP_FILL : 0u) };
    const size_t off = qs_step_build(C->msg, &h, NULL, NULL, NULL, (const int32_t *)toks);
    size_t bb = 0;
    int rc = kind == Q4J_DECODE
        ? p36_qwen4_stage_run_f(C->e, &C->s, 1u, toks, 0u, C->cut, NULL, 0, C->msg + off, C->msg_cap - off, &bb,
                                NULL, err, sizeof(err), 0u)
        : p36_qwen4_stage_prefill_f(C->e, C->s, toks, n, 0u, C->cut, NULL, 0, C->msg + off, C->msg_cap - off, &bb,
                                    NULL, err, sizeof(err), verify ? P36_STAGE_VERIFY : 0u);
    if (rc != 0) { fprintf(stderr, "coord: local stage [0,%u) failed: %s\n", C->cut, err); return 1; }
    if (C->live) { C->cur_bnd_off = off; C->cur_bnd_len = bb; }   /* dumped by q4c_journal, once the op succeeded */
    rc = rpc_send(C->fd, QS_STEP, C->msg, off + bb, q4c_opts(C, &po));
    if (rc != 0) return rc;
    uint32_t rt = 0;
    size_t rl = 0;
    rc = coord_recv(C->fd, &rt, C->res, C->res_cap, &rl, q4c_opts(C, &po));
    if (rc != 0) return rc;
    const size_t body = qs_reply_body_len(h.flags, n, (uint32_t)C->n_vocab);
    qs_step echo;
    if (rt != P36_RPC_MSG_RESULT || rl != sizeof(qs_step) + body) { fprintf(stderr, "coord: bad STEP reply (type %u, %zu bytes)\n", rt, rl); return 1; }
    memcpy(&echo, C->res, sizeof(echo));
    if (memcmp(&echo, &h, sizeof(h)) != 0) { fprintf(stderr, "coord: STEP reply for another step\n"); return 1; }
    if (want_logits) {
        memcpy(rows_out, C->res + sizeof(qs_step), body);
        memcpy(C->live ? C->cur : C->rep, rows_out, body);
        if (C->live) C->cur_n = body / sizeof(float); else C->rep_n = body / sizeof(float);
    }
    return 0;
}

static int q4c_commit(q4c_t *C, const int *v, uint32_t vn, uint32_t cn) {
    char err[256] = {0};
    p36_rpc_opts po;
    const uint32_t start = (uint32_t)p36_session_pos(C->s);
    int rc = p36_qwen4_stage_commit(C->e, C->s, 0u, C->cut, v, vn, cn, err, sizeof(err));
    if (rc != 0) { fprintf(stderr, "coord: local commit failed: %s\n", err); return 1; }
    qs_spec_ctl q = { 0u, start, vn, cn };
    rc = rpc_send(C->fd, QS_SPEC_COMMIT, &q, sizeof(q), q4c_opts(C, &po));
    if (rc != 0) return rc;
    uint32_t rt = 0;
    size_t rl = 0;
    int32_t st = -1;
    rc = coord_recv(C->fd, &rt, &st, sizeof(st), &rl, q4c_opts(C, &po));
    if (rc != 0) return rc;
    if (rt != P36_RPC_MSG_RESULT || rl != sizeof(st) || st != 0) {
        fprintf(stderr, "coord: worker commit returned %d (the gate has no replay of rejected partial commits)\n", (int)st);
        return 1;
    }
    return 0;
}

static int q4c_journal(q4c_t *C, int kind, const int *t, uint32_t n, uint32_t cn, bool logits) {
    if (C->n_ops == C->cap_ops) {
        C->cap_ops = C->cap_ops ? 2 * C->cap_ops : 256;
        q4j_op *p = realloc(C->ops, (size_t)C->cap_ops * sizeof(*p));
        if (!p) return 1;
        C->ops = p;
    }
    if (C->n_jt + n > C->cap_jt) {
        uint32_t cap = C->cap_jt ? C->cap_jt : 8192u;
        while (cap < C->n_jt + n) cap *= 2u;
        int32_t *p = realloc(C->jt, (size_t)cap * sizeof(int32_t));
        if (!p) return 1;
        C->jt = p; C->cap_jt = cap;
    }
    memcpy(C->jt + C->n_jt, t, (size_t)n * sizeof(int32_t));
    C->ops[C->n_ops++] = (q4j_op){ kind, C->n_jt, n, cn, logits };
    C->n_jt += n;
    if (logits) { memcpy(C->last, C->cur, C->cur_n * sizeof(float)); C->last_n = C->cur_n; }
    /* The dumps hold committed operations only: an op that failed and was retried after a re-sync is written once
     * (a kill test once dumped the boundary of a failed decode step twice). C->msg still holds
     * the last pass of this op (a verify's commit does not touch it). */
    if (C->dbnd && fwrite(C->msg + C->cur_bnd_off, 1, C->cur_bnd_len, C->dbnd) != C->cur_bnd_len) return 1;
    if (logits && C->dlg && fwrite(C->cur, sizeof(float), C->cur_n, C->dlg) != C->cur_n) return 1;
    return 0;
}

/* One journaled operation: a pass, plus the commit for a verify. */
static int q4c_op(q4c_t *C, int kind, const int *t, uint32_t n, uint32_t cn, bool logits, float *rows) {
    int rc = q4c_pass(C, kind, t, n, logits, rows);
    if (rc == 0 && kind == Q4J_VERIFY) rc = q4c_commit(C, t, n, cn);
    return rc;
}

/* connect, HELLO (+auth), CREATE slot 0 on both sides and compare the config hashes. 0, >0 local/config failure, <0 RPC. */
static int q4c_attach_once(q4c_t *C) {
    int fd = p36_rpc_connect(C->ip, C->port, 2000);
    if (fd < 0) return fd;
    C->fd = fd;
    p36_rpc_hello local = qs_make_hello(0u, C->cut, (uint32_t)C->n_vocab, (uint32_t)C->ctx, p36_engine_prefill_chunk(C->e),
                                        g_model_fp, 0u, 2u, g_secret_len > 0);
    p36_rpc_hello peer = {0};
    p36_rpc_opts ho = { .deadline_ms = 10000 };
    int rc = p36_rpc_send_hello(fd, &local, &ho);
    if (rc == 0) rc = p36_rpc_recv_hello(fd, &peer, &ho);
    if (rc == 0) rc = p36_rpc_hello_validate(&local, &peer);
    if (rc == 0 && (peer.il_start != C->cut || peer.il_end != QS_N_LAYER)) rc = P36_RPC_E_RANGE;
    if (rc == 0 && peer.prefill_cap != local.prefill_cap) {
        fprintf(stderr, "coord: worker prefill cap %u != %u (rows per call must match)\n", peer.prefill_cap, local.prefill_cap);
        return 2;
    }
    if (rc == 0 && g_secret_len) {
        rc = p36_rpc_auth_connect(fd, g_secret, g_secret_len, &local, &peer, &ho);
        if (rc != 0) rc = P36_RPC_E_AUTH;
    }
    if (rc != 0) return rc;
    {   /* the numerics env list must agree before any slot exists */
        char env[QS_ENV_MAX + 1u], names[QS_ENV_NAMES_MAX + 1u];
        const int el = qs_env_collect(environ, env, sizeof(env));
        if (el < 0) { fprintf(stderr, "coord: numerics env list does not fit (%u bytes, %u lines)\n", QS_ENV_MAX, QS_ENV_LINES); return 1; }
        rc = rpc_send(fd, QS_HELLO_EXT, env, (size_t)el, &ho);
        uint32_t et = 0;
        size_t el_rx = 0;
        uint8_t eb[sizeof(qs_hello_ext_res) + QS_ENV_NAMES_MAX];
        if (rc == 0) rc = coord_recv(fd, &et, eb, sizeof(eb), &el_rx, &ho);
        if (rc != 0) return rc;
        qs_hello_ext_res er;
        if (et != P36_RPC_MSG_RESULT || el_rx < sizeof(er)) { fprintf(stderr, "coord: bad HELLO_EXT reply\n"); return 1; }
        memcpy(&er, eb, sizeof(er));
        if (er.status != 0) {
            const size_t nl = el_rx - sizeof(er);
            memcpy(names, eb + sizeof(er), nl); names[nl] = 0;
            fprintf(stderr, "coord: worker refuses: numerics env differs on %u name(s): %s\n", er.n_diff, names);
            return 2;
        }
    }
    if (p36_session_create(&C->s, C->e, C->ctx) != 0) return 1;
    qs_create cr = { 0u, (uint32_t)C->ctx };
    rc = rpc_send(fd, QS_CREATE, &cr, sizeof(cr), &ho);
    uint32_t rt = 0;
    size_t rl = 0;
    qs_create_res res;
    memset(&res, 0, sizeof(res));
    if (rc == 0) rc = coord_recv(fd, &rt, &res, sizeof(res), &rl, &ho);
    if (rc != 0) return rc;
    if (rt != P36_RPC_MSG_RESULT || rl != sizeof(res)) return 1;
    char cerr[256];
    const int ck = qs_create_check(&res, p36_qwen4_stage_config_hash(C->s), cerr, sizeof(cerr));
    if (ck != 0) { fprintf(stderr, "coord: CREATE refused: %s\n", cerr); return ck == -2 ? 2 : 1; }
    return 0;
}

static void q4c_close(q4c_t *C) {
    if (C->fd >= 0) { close(C->fd); C->fd = -1; }
    if (C->s) { p36_session_free(C->s); C->s = NULL; }
}

/* attach + replay the journal. 0, or the failing code. *bitwise: replayed logits == live logits. */
static int q4c_resync(q4c_t *C, double deadline, bool *bitwise) {
    int rc = 1;
    C->attach_deadline_ms = deadline;
    while (now_ms() < deadline) {
        q4c_close(C);
        rc = q4c_attach_once(C);
        if (rc == 0) break;
        if (rc > 0 || (rc <= P36_RPC_E_VERSION && rc >= P36_RPC_E_RANGE) || rc == P36_RPC_E_AUTH) { C->attach_deadline_ms = 0.0; return rc ? rc : 1; }
        struct timespec ts = { 1, 0 };
        nanosleep(&ts, NULL);   /* the worker is still starting */
    }
    if (rc != 0) { C->attach_deadline_ms = 0.0; return rc; }
    C->live = false;
    C->rep_n = 0;
    float *rows = malloc((size_t)QS_MAX_VERIFY * (size_t)C->n_vocab * sizeof(float));
    if (!rows) return 1;
    for (int i = 0; i < C->n_ops && rc == 0; i++) {
        const q4j_op *o = &C->ops[i];
        rc = q4c_op(C, o->kind, C->jt + o->off, o->n, o->commit_n, o->logits, rows);
    }
    free(rows);
    C->live = true;
    C->attach_deadline_ms = 0.0;
    *bitwise = rc == 0 && C->rep_n == C->last_n && memcmp(C->rep, C->last, C->last_n * sizeof(float)) == 0;
    return rc;
}

static int q4_run_coordinator(const char *model, const char *ip, int port, uint32_t cut, const char *corpus_path, int depth,
                              int steps, int ctx, int chunk, bool mtp, bool spec, const char *dump, int kill_at,
                              const char *kill_cmd, int budget_s) {
    p36_engine *e = q4_open_engine(model, 0u, cut, ctx, chunk, mtp);
    if (!e) return 1;
    q4c_t C;
    memset(&C, 0, sizeof(C));
    C.e = e; C.ip = ip; C.port = port; C.cut = cut; C.ctx = ctx; C.fd = -1; C.live = true; C.mtp = mtp;
    C.n_vocab = p36_engine_vocab_size(e);
    const int nv = C.n_vocab;
    /* the prompt: the first `depth` tokens of the corpus, as test_qwen4_stage_split */
    p36_tokens prompt = {0};
    {
        FILE *fp = fopen(corpus_path, "rb");
        if (!fp) { fprintf(stderr, "coord: cannot open %s\n", corpus_path); return 1; }
        fseek(fp, 0, SEEK_END);
        long fsz = ftell(fp);
        rewind(fp);
        char *txt = malloc((size_t)fsz + 1u);
        if (!txt || fread(txt, 1, (size_t)fsz, fp) != (size_t)fsz) { fclose(fp); return 1; }
        txt[fsz] = '\0';
        fclose(fp);
        p36_tokens all = {0};
        p36_tokenize_text(e, txt, &all);
        free(txt);
        if (all.len < depth || depth < 202) { fprintf(stderr, "coord: corpus too short (%d tokens) or depth < 202\n", all.len); return 1; }
        for (int i = 0; i < depth; i++) p36_tokens_push(&prompt, all.v[i]);
        p36_tokens_free(&all);
    }
    const uint32_t cap = p36_engine_prefill_chunk(e);
    C.msg_cap = sizeof(qs_step) + (size_t)cap * 4u + q4_bnd_bytes(cap);
    C.res_cap = sizeof(qs_step) + (size_t)QS_MAX_VERIFY * (size_t)nv * sizeof(float) + 64u;
    C.msg = malloc(C.msg_cap);
    C.res = malloc(C.res_cap);
    C.last = malloc((size_t)QS_MAX_VERIFY * (size_t)nv * sizeof(float));
    C.rep = malloc((size_t)QS_MAX_VERIFY * (size_t)nv * sizeof(float));
    C.cur = malloc((size_t)QS_MAX_VERIFY * (size_t)nv * sizeof(float));
    if (!C.cur) return 1;
    float *got = malloc((size_t)QS_MAX_VERIFY * (size_t)nv * sizeof(float));
    if (!C.msg || !C.res || !C.last || !C.rep || !got) return 1;
    if (dump) {
        char p[1024];
        snprintf(p, sizeof(p), "%s.bnd", dump);
        C.dbnd = fopen(p, "wb");
        snprintf(p, sizeof(p), "%s.f32", dump);
        C.dlg = fopen(p, "wb");
        if (!C.dbnd || !C.dlg) { fprintf(stderr, "coord: cannot write %s.bnd/.f32\n", dump); return 1; }
    }
    printf("QWEN4 coordinator: stage [0,%u) here, worker [%u,40) at %s:%d, prompt %d tokens, chunk %u, ctx %d, %d decode steps, spec %s\n",
           cut, cut, ip, port, depth, cap, ctx, steps, spec ? "on" : "off");
    const double budget_ms = (double)budget_s * 1000.0;
    int rc = 1;
    {
        double t0 = now_ms();
        C.attach_deadline_ms = t0 + budget_ms;
        while (now_ms() < C.attach_deadline_ms) {
            q4c_close(&C);
            rc = q4c_attach_once(&C);
            if (rc == 0 || rc > 0 || (rc <= P36_RPC_E_VERSION && rc >= P36_RPC_E_RANGE) || rc == P36_RPC_E_AUTH) break;
            struct timespec ts = { 1, 0 };
            nanosleep(&ts, NULL);
        }
        C.attach_deadline_ms = 0.0;
        if (rc != 0) {
            snprintf(g_last_err, sizeof(g_last_err), "coord: initial attach failed: %s", rc < 0 ? p36_rpc_strerror(rc) : "local or config failure");
            fprintf(stderr, "%s\n", g_last_err);
            g_exit_code = rc < 0 ? 3 : 1;
            return 1;
        }
        printf("ATTACHED after %.0f ms, config hash %016llx\n", now_ms() - t0, (unsigned long long)p36_qwen4_stage_config_hash(C.s));
    }
    int events = 0, resync_bad = 0;
    double pause_total = 0.0;
    bool killed = false;
    /* every operation of the script goes through here: run it, journal it on success, re-sync and retry on a worker fault */
#define Q4C_DO(kind_, t_, n_, cn_, lg_) do {                                                                        \
        for (;;) {                                                                                                 \
            int r_ = q4c_op(&C, (kind_), (t_), (n_), (cn_), (lg_), got);                                           \
            if (r_ == 0) { if (q4c_journal(&C, (kind_), (t_), (n_), (cn_), (lg_)) != 0) return 1; break; }         \
            if (r_ > 0 || budget_s <= 0 || (g_exit_code != 2 && g_exit_code != 3)) { if (r_ > 0) g_exit_code = 1; return 1; } \
            events++;                                                                                              \
            const double tf_ = now_ms();                                                                           \
            snprintf(g_last_err, sizeof(g_last_err), "operation %d failed, re-sync within %d s", C.n_ops, budget_s); \
            fprintf(stderr, "coord: DEGRADED: %s\n", g_last_err);                                                  \
            run_alert_hook("coordinator", 4);                                                                      \
            g_exit_code = 1;                                                                                       \
            bool bw_ = false;                                                                                      \
            int s_ = q4c_resync(&C, tf_ + budget_ms, &bw_);                                                        \
            if (s_ != 0) { g_exit_code = s_ < 0 ? 3 : 1; snprintf(g_last_err, sizeof(g_last_err), "coord: not re-synced within %d s: %s", budget_s, s_ < 0 ? p36_rpc_strerror(s_) : "local failure"); fprintf(stderr, "%s\n", g_last_err); return 1; } \
            pause_total += now_ms() - tf_;                                                                         \
            if (!bw_) resync_bad++;                                                                                \
            printf("RESYNC after %.0f ms: %d journal ops replayed, replayed logits %s the live ones\n",           \
                   now_ms() - tf_, C.n_ops, bw_ ? "bitwise EQUAL to" : "DIFFER from");                            \
            run_alert_hook("coordinator", 5);                                                                      \
            g_last_err[0] = '\0';                                                                                  \
        }                                                                                                          \
    } while (0)

    const double t_all = now_ms();
    float *last = malloc((size_t)nv * sizeof(float));
    if (!last) return 1;
    for (int pos = 0; pos < prompt.len; pos += (int)cap) {
        const uint32_t nt = (uint32_t)(prompt.len - pos) < cap ? (uint32_t)(prompt.len - pos) : cap;
        const bool fin = pos + (int)nt >= prompt.len;
        Q4C_DO(Q4J_PREFILL, prompt.v + pos, nt, 0u, fin);
    }
    memcpy(last, got, (size_t)nv * sizeof(float));
    {
        const double pf_ms = now_ms() - t_all;
        printf("PREFILL %d tokens in %.0f ms (%.1f t/s, chunk %u, incl. any re-sync)\n", prompt.len, pf_ms,
               prompt.len / (pf_ms / 1000.0), cap);
    }
    uint64_t fnv = 1469598103934665603ull;
    double t_dec = now_ms();
    double *step_ms = malloc((size_t)(steps > 0 ? steps : 1) * sizeof(double));
    int *gen = malloc((size_t)(steps > 0 ? steps : 1) * sizeof(int));
    if (!step_ms || !gen) return 1;
    for (int i = 0; i < steps; i++) {
        const double ts0 = now_ms();
        if (kill_cmd && kill_at == i && !killed) {
            killed = true;
            printf("KILL before decode step %d: %s\n", i, kill_cmd);
            int kr = system(kill_cmd);
            printf("KILL command returned %d\n", kr);
        }
        int t = q4c_argmax(last, nv);
        fnv = (fnv ^ (uint64_t)(uint32_t)t) * 1099511628211ull;
        Q4C_DO(Q4J_DECODE, &t, 1u, 0u, true);
        memcpy(last, got, (size_t)nv * sizeof(float));
        step_ms[i] = now_ms() - ts0;   /* wall time of the step: both stages, the hop, the full-logits reply (and a re-sync) */
        gen[i] = t;
    }
    const double dec_ms = now_ms() - t_dec;
    printf("DECODE_STEP_MS");
    for (int i = 0; i < steps; i++) printf(" %.2f", step_ms[i]);
    printf("\n");
    if (steps > 0) {
        double *srt = malloc((size_t)steps * sizeof(double));
        if (srt) {
            memcpy(srt, step_ms, (size_t)steps * sizeof(double));
            qsort(srt, (size_t)steps, sizeof(double), cmp_double);
            printf("DECODE_STEP p50=%.2f ms p90=%.2f ms min=%.2f ms max=%.2f ms\n", srt[steps / 2],
                   srt[(int)((double)(steps - 1) * 0.9)], srt[0], srt[steps - 1]);
            free(srt);
        }
    }
    printf("TEXT ");   /* the greedy continuation, for a coherence check by eye */
    for (int i = 0; i < steps; i++) {
        size_t tl = 0;
        char *tx = p36_token_text(e, gen[i], &tl);
        if (tx) { fwrite(tx, 1, tl, stdout); free(tx); }
    }
    printf("\nTEXT_END\n");
    free(step_ms); free(gen);
    if (spec) {
        int va[4] = { q4c_argmax(last, nv), prompt.v[100], prompt.v[101], prompt.v[102] };
        Q4C_DO(Q4J_VERIFY, va, 4u, 2u, true);
        int t1 = q4c_argmax(got + (size_t)1 * nv, nv);
        Q4C_DO(Q4J_DECODE, &t1, 1u, 0u, true);
        int vb[3] = { q4c_argmax(got, nv), prompt.v[200], prompt.v[201] };
        Q4C_DO(Q4J_VERIFY, vb, 3u, 3u, true);
        int t2 = q4c_argmax(got + (size_t)2 * nv, nv);
        Q4C_DO(Q4J_DECODE, &t2, 1u, 0u, true);
        fnv = (fnv ^ (uint64_t)(uint32_t)t1) * 1099511628211ull;
        fnv = (fnv ^ (uint64_t)(uint32_t)t2) * 1099511628211ull;
        printf("SPEC verify A 4 rows accept 2, verify B 3 rows accept 3, decode after each: done\n");
    }
#undef Q4C_DO
    uint32_t end_sig = 0;
    p36_rpc_send(C.fd, P36_RPC_MSG_FREE, &end_sig, sizeof(end_sig), NULL);
    if (C.dbnd) fclose(C.dbnd);
    if (C.dlg) fclose(C.dlg);
    printf("TOKENS decode=%d fnv=%016llx\n", steps, (unsigned long long)fnv);
    printf("DECODE %d steps in %.0f ms (%.2f t/s incl. full-logits readback and transfer)\n", steps, dec_ms,
           steps > 0 ? steps / (dec_ms / 1000.0) : 0.0);
    printf("RECOVERY events=%d pause_ms_total=%.0f resync_not_bitwise=%d budget_s=%d\n", events, pause_total, resync_bad, budget_s);
    printf("RESULT %s\n", resync_bad ? "FAIL (a re-sync replay did not reproduce the live logits)" : "OK");
    q4c_close(&C);
    free(C.msg); free(C.res); free(C.last); free(C.rep); free(C.cur); free(got); free(last); free(C.ops); free(C.jt);
    p36_tokens_free(&prompt);
    p36_engine_close(e);
    return resync_bad ? 1 : 0;
}

/* p36-stage --qwen4 ...: argument parsing and dispatch. */
static int q4_main(int argc, char **argv) {
    const char *role = NULL, *host = "127.0.0.1", *model = NULL, *corpus = NULL, *auth_file = NULL, *dump = NULL, *kill_cmd = NULL;
    int port = 9921, lo = -1, hi = -1, cut = 20, ctx = 4096, chunk = 0, depth = 1500, steps = 32, kill_at = -1;
    int budget_s = 600, step_deadline_ms = 120000, n_stages = 2, stage_id = -1;
    bool mtp = true, spec = true, parity = false, fill_always = false;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--qwen4")) continue;
        else if (!strcmp(argv[i], "--role") && i + 1 < argc) role = argv[++i];
        else if ((!strcmp(argv[i], "--listen") || !strcmp(argv[i], "--connect")) && i + 2 < argc) { host = argv[++i]; port = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "-m") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--range") && i + 2 < argc) { lo = atoi(argv[++i]); hi = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--cut") && i + 1 < argc) cut = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--prefill-chunk") && i + 1 < argc) chunk = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--corpus") && i + 1 < argc) corpus = argv[++i];
        else if (!strcmp(argv[i], "--depth") && i + 1 < argc) depth = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--steps") && i + 1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];
        else if (!strcmp(argv[i], "--kill-at-step") && i + 1 < argc) kill_at = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--kill-cmd") && i + 1 < argc) kill_cmd = argv[++i];
        else if (!strcmp(argv[i], "--recover-budget-s") && i + 1 < argc) budget_s = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--step-deadline-ms") && i + 1 < argc) step_deadline_ms = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--n-stages") && i + 1 < argc) n_stages = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--stage-id") && i + 1 < argc) stage_id = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--auth-secret-file") && i + 1 < argc) auth_file = argv[++i];
        else if (!strcmp(argv[i], "--ckpt-dir") && i + 1 < argc) g_ckpt_dir = argv[++i];   /* SAVE/LOAD records */
        else if (!strcmp(argv[i], "--ckpt-max-gb") && i + 1 < argc) g_ckpt_cap_bytes = (uint64_t)(atof(argv[++i]) * 1073741824.0);
        else if (!strcmp(argv[i], "--ram-kv-pool-mib") && i + 1 < argc) {
            long mib = atol(argv[++i]);
            g_ckpt_ram_bytes = mib > 0 ? (uint64_t)mib * 1048576ull : 0ull;
        }
        else if ((!strcmp(argv[i], "-ctk") || !strcmp(argv[i], "--cache-type-k")) && i + 1 < argc) {
            if (!p36_parse_kv_cache_type(argv[++i], &g_q4_eopt.ctk)) { fprintf(stderr, "p36-stage --qwen4: invalid cache type for %s\n", argv[i - 1]); return 1; }
            g_q4_eopt.ctk_set = true;
        }
        else if ((!strcmp(argv[i], "-ctv") || !strcmp(argv[i], "--cache-type-v")) && i + 1 < argc) {
            if (!p36_parse_kv_cache_type(argv[++i], &g_q4_eopt.ctv)) { fprintf(stderr, "p36-stage --qwen4: invalid cache type for %s\n", argv[i - 1]); return 1; }
            g_q4_eopt.ctv_set = true;
        }
        else if (!strcmp(argv[i], "--sessions") && i + 1 < argc) {
            g_sessions = atoi(argv[++i]);
            if (g_sessions < 1 || g_sessions > (int)QS_MAX_SLOTS) { fprintf(stderr, "--sessions: 1..%u\n", QS_MAX_SLOTS); return 1; }
        }
        else if (!strcmp(argv[i], "--no-mtp")) mtp = false;
        else if (!strcmp(argv[i], "--cuda")) {
#if defined(P36_HAVE_CUDA) && !defined(P36_NO_GPU)
            p36_gpu_select_cuda(true);
#else
            fprintf(stderr, "p36-stage --qwen4: --cuda requires a WITH_CUDA=1 build\n");
            return 1;
#endif
        }
        else if (!strcmp(argv[i], "--no-spec")) spec = false;
        else if (!strcmp(argv[i], "--parity")) parity = true;
        else if (!strcmp(argv[i], "--mtp-fill") && i + 1 < argc) {   /* worker: request (default) or always (no MTP KV holes) */
            const char *m = argv[++i];
            if (!strcmp(m, "always")) fill_always = true;
            else if (strcmp(m, "request")) { fprintf(stderr, "--mtp-fill: request or always\n"); return 1; }
        }
        else if (!strcmp(argv[i], "--mtp-draft") && i + 1 < argc) g_q4_eopt.mtp_draft = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mtp-margin") && i + 1 < argc) g_q4_eopt.mtp_margin = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--lookup-k") && i + 1 < argc) g_q4_eopt.lookup_k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--lookup-order") && i + 1 < argc) g_q4_eopt.lookup_order = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mmproj") || !strcmp(argv[i], "--image")) { fprintf(stderr, "p36-stage --qwen4: vision is not supported in stage mode\n"); return 1; }
        else { fprintf(stderr, "p36-stage --qwen4: unknown argument %s\n", argv[i]); return 1; }
    }
    const bool worker = role && !strcmp(role, "worker"), coord = role && !strcmp(role, "coordinator");
    if ((!worker && !coord) || !model || (worker && (lo < 0 || hi <= lo || hi > (int)QS_N_LAYER)) ||
        (coord && (!corpus || cut < 1 || cut >= (int)QS_N_LAYER)) || port < 1 || port > 65535 || ctx < 1 || chunk < 0 ||
        steps < 0 || step_deadline_ms < 100 || n_stages < 2 || n_stages > 8) {
        fprintf(stderr,
                "Usage: p36-stage --qwen4 --role worker --listen IP PORT -m BCQ_DIR --range LO HI [--ctx N] [--prefill-chunk N]\n"
                "                 [--no-mtp] [--parity] [--mtp-fill request|always] [--n-stages N] [--stage-id K] [--auth-secret-file F]\n"
                "                 [--ckpt-dir DIR [--ckpt-max-gb G]]   (SAVE/LOAD records of this stage, oldest removed over G)\n"
                "                 [--ram-kv-pool-mib N]                (in-RAM LRU checkpoint store for cross-slot --qpool RAMKV)\n"
                "                 [--sessions N] (default 2)\n"
                "                 [--mtp-draft N (4)] [--mtp-margin M (3.0)] [--lookup-k K] [--lookup-order O] [-ctk T] [-ctv T] (KV cache type, as p36-server; default f16)\n"
                "       p36-stage --qwen4 --role coordinator --connect IP PORT -m BCQ_DIR --cut C --corpus FILE [--depth 1500]\n"
                "                 [--steps 32] [--ctx 4096] [--prefill-chunk N] [--no-mtp] [--no-spec] [--dump PREFIX]\n"
                "                 [--kill-at-step K --kill-cmd CMD] [--recover-budget-s 600] [--step-deadline-ms 120000]\n"
                "Wire: p36_qstage_proto.h.\n");
        return 1;
    }
    if (coord && spec && !mtp) { fprintf(stderr, "--no-mtp needs --no-spec (a verify needs the spec scratch)\n"); return 1; }
    if (stage_id < 0) stage_id = worker ? (hi == (int)QS_N_LAYER ? n_stages - 1 : 1) : 0;
    if (auth_file) {
        int n = p36_rpc_load_secret(auth_file, g_secret, sizeof(g_secret));
        if (n < 0) { fprintf(stderr, "--auth-secret-file %s: %s\n", auth_file, p36_rpc_strerror(n)); return 1; }
        g_secret_len = (size_t)n;
    }
    if (worker && !g_secret_len && !strcmp(host, "0.0.0.0"))
        fprintf(stderr, "p36-stage: WARNING the worker listens on all interfaces without --auth-secret-file\n");
    g_step_opts.deadline_ms = step_deadline_ms;
    g_model_path = model;
    g_model_fp = qs_stage_fingerprint(model);   /* a BCQ directory: its bcq.json (shared with the --qpool coordinator) */
    if (g_model_fp == 0) { fprintf(stderr, "cannot fingerprint %s, refusing to start\n", model); return 1; }
    int rc = worker ? q4_run_worker(model, host, port, (uint32_t)lo, (uint32_t)hi, ctx, chunk, mtp, parity, fill_always, (uint32_t)n_stages, (uint32_t)stage_id)
                    : q4_run_coordinator(model, host, port, (uint32_t)cut, corpus, depth, steps, ctx, chunk, mtp, spec, dump,
                                         kill_at, kill_cmd, budget_s);
    if (rc != 0 && g_exit_code > 1) rc = g_exit_code;
    run_alert_hook(role, rc);
    return rc;
}
