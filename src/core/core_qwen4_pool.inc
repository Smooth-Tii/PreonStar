/* Qwen4 BCQ pool coordinator (--qpool). Interface: the p36_pool_* calls in p36.h.
 * Wire: p36_qstage_proto.h (v5, frozen).
 * Ported from an earlier pool coordinator, for 1 or 2 workers.
 *
 * Topology. This engine is S1 = the p36-server process: embedding, PLE and layers [0,c1). The workers are
 * `p36-stage --qwen4 --role worker`. One worker: it owns [c1,40) and the head (S_last). Two workers: worker A owns
 * [c1,c2), worker B owns [c2,40) and the head; worker A's hidden state comes back to S1 and the relay thread forwards it
 * to worker B (S1 -> A -> S1 -> B -> S1). The head, the sampler and MTP always run on S_last: this engine holds no
 * logits, p36_session_sample* refuse, and the server samples through p36_pool_sample_arm / _take / _now.
 *
 * S1 runs its own layers with the static stage helper q4s_forward (core_qwen4_stage.inc), NOT p36_qwen4_stage_prefill_f:
 * the session code (p36_session_prefill_range, p36_session_eval_internal) pushes the checkpoint itself. The rows
 * q4s_forward reads back are written straight into the STEP frame's boundary message (FP32, no blocks).
 *
 * Threads and sockets. Every main-thread entry point takes op_mu. Main writes every frame to the
 * first worker and reads every reply of the last stage. With two workers the relay thread reads worker A's replies and
 * writes worker B's frames; sample-only frames go from main straight to worker B, so writes to the last stage's fd take
 * wl_mu. `mu` guards the ring and the per-slot state the pump writes; it is never held across a socket call or a GPU
 * forward. Lock order: server inference_mu -> op_mu -> wl_mu -> mu.
 *
 * Replies are KL RESULT frames: the 16-byte qs_step echo, then the body. The worker may answer out of send
 * order (priority lane, QS_F_PRIO on decode steps), so each in-flight step is a ring entry matched by its echo.
 *
 * Failures: a closed socket, a KL ERROR frame or a missed deadline sets `broken`; every wait polls it (50 ms tick). A
 * broken pool fails every call. The next position-0 forward or session create with no step in flight tries ONE
 * reconnect (at most every 10 s) and re-creates the registered slots; their sessions restart at position 0.
 *
 * Pooled MTP (p36_pool_spec_*) is at the end of this file. Snapshot / rollback / save / load on
 * every stage (frames 37..40) is the block before the forward hook. */

/* Cuts: "c1" (one worker) or "c1,c2" (two). NULL = 20 for one worker, 13,27 for two. The HELLO refuses a worker whose
 * range differs, so a wrong default fails at startup, never silently. */
static bool q4pool_parse_cuts(const p36_engine_options *opt, uint32_t cuts[2], int *n_workers, char *err, size_t errlen) {
    int nw = 0;
    cuts[0] = cuts[1] = 0u;
    if (!opt || !opt->qpool_addr || !opt->qpool_addr[0]) { snprintf(err, errlen, "--qpool needs HOST:PORT[,HOST:PORT]"); return false; }
    nw = 1;
    for (const char *p = opt->qpool_addr; *p; p++) if (*p == ',') nw++;
    if (nw > 2) { snprintf(err, errlen, "--qpool takes one or two workers, got '%s'", opt->qpool_addr); return false; }
    if (!opt->qpool_cuts || !opt->qpool_cuts[0]) {
        if (nw == 1) cuts[0] = 20u; else { cuts[0] = 13u; cuts[1] = 27u; }
    } else {
        const char *p = opt->qpool_cuts;
        int n = 0;
        while (*p) {
            char *end = NULL;
            long v = strtol(p, &end, 10);
            if (end == p || v < 1 || v >= (long)P36_N_LAYER || n == 2 || (n == 1 && (uint32_t)v <= cuts[0]) ||
                (*end != ',' && *end != '\0')) {
                snprintf(err, errlen, "--qpool-cuts '%s': need C1 or C1,C2 with 1 <= C1 < C2 < %u", opt->qpool_cuts, (unsigned)P36_N_LAYER);
                return false;
            }
            cuts[n++] = (uint32_t)v;
            p = *end ? end + 1 : end;
        }
        if (n != nw) { snprintf(err, errlen, "--qpool-cuts needs one cut per worker: %d worker(s), %d cut(s)", nw, n); return false; }
    }
    *n_workers = nw;
    return true;
}

#ifndef P36_NO_GPU

#include <poll.h>
#include <sys/socket.h>
#include "p36_qstage_proto.h"
#include "p36_qstage_sample.h"

extern char **environ;   /* HELLO_EXT: the numerics env list (qs_env_collect) */

#define Q4P_RING 16u
#define Q4P_DL_DECODE_MS 10000
#define Q4P_DL_PREFILL_MS 60000
#define Q4P_DL_CTRL_MS 30000
#define Q4P_EXTRA_CAP (sizeof(qs_sample_req) + (size_t)QS_MAX_BIAS * 8u + sizeof(qs_json_wire) + sizeof(qs_spec_req))

enum { Q4P_ST_A = 0, Q4P_ST_LAST = 1, Q4P_ST_DONE = 2 };     /* sent to worker A (relay pending), to the last stage, done */
/* last-stage reply body: int32 ack, qs_sample_res, logits rows, qs_spec_res */
enum { Q4P_R_ACK = 0, Q4P_R_SAMPLE = 1, Q4P_R_ROWS = 2, Q4P_R_SPEC = 3, Q4P_R_SNAP = 4 };   /* SNAP: int32 RESULT of an ordered SNAPSHOT */
enum { Q4P_K_PLAIN = 1, Q4P_K_SPEC = 2 };                    /* kind of a slot's in-flight continuous step */

typedef struct {
    uint32_t slot, pos0, n_tok;
    uint32_t lflags;                    /* STEP flags of the frame to the last stage (head kind | QS_F_PRIO) */
    uint8_t st, rk;
    p36_session *sess;                  /* continuous step: its session (the reply is parked for wait_next) */
    p36_session *rsess;                 /* QS_F_SAMPLE: the session that receives the result */
    const uint8_t *extra;               /* relay: qs_sample_req + bias for the last stage (the session's q4p_extra) */
    uint32_t extra_len;
    bool rjson;                         /* the sample request carried QS_SF_JSON: the reply adds a qs_json_wire */
    float *lg_dst;                      /* QS_F_LOGITS_OUT: the rows land here */
    /* pool batch (QS_STEP_BATCH, one worker only): nb rows of continuous decode, matched by bseq; 0 = a STEP entry */
    uint8_t nb;
    uint32_t bseq;
    uint32_t bslot[QS_MAX_BATCH], bpos[QS_MAX_BATCH];
    p36_session *bsess[QS_MAX_BATCH];
    uint32_t snap_id, snap_ep;          /* Q4P_R_SNAP: snapshot slot and the slot's snapshot epoch when it was sent */
    double snap_t;                      /* Q4P_R_SNAP: send time (P36_SNAP_PROF) */
    qs_pos3_hdr pos3;                   /* relay: QS_F_POS3 header for worker B */
    uint32_t *mpos;                     /* relay: QS_F_POS3 per-token (t,h,w) for worker B when pos3.has_mpos */
    int32_t toks[QS_MAX_CHUNK];         /* relay: the tokens travel to the last stage too */
} q4p_ent;

typedef struct {
    int nw;                             /* workers: 1 or 2 */
    int fd[2];                          /* fd[0] first worker, fd[nw-1] last stage */
    uint32_t cut[2];                    /* first layer of each worker */
    char addr[2][128];
    uint64_t fp;
    uint32_t ctx, prefill_cap, n_vocab;
    uint8_t secret[256];
    size_t secret_len;
    bool parity;                        /* --parity: head steps return the logits rows (QS_F_LOGITS_OUT) */
    bool fp16_wire;                     /* P36_QPOOL_HOP_F16 != 0 and !parity: send FP16 boundaries when workers support QS_CAP_HIDDEN_F16 */
    int mtp_fill;                       /* --qpool-mtp-fill (QS_F_MTP_FILL) */
    int dl_decode, dl_prefill, dl_ctrl; /* reply deadlines, ms */
    int dec_warm;                       /* a decode step has come back (atomic): until then decode gets the prefill deadline */
    uint32_t window;                    /* prefill chunks in flight besides the one computed now */
    pthread_mutex_t op_mu, wl_mu, mu;
    pthread_cond_t cv;
    int broken;                         /* atomic */
    bool stop, relay_busy, relay_alive;
    pthread_t relay;
    q4p_ent ring[Q4P_RING];
    uint32_t head, tail, n_a;           /* n_a: entries waiting for worker A (relay work) */
    bool used[QS_MAX_SLOTS];
    uint32_t slot_ctx[QS_MAX_SLOTS];
    uint64_t slot_hash[QS_MAX_SLOTS];   /* config hash of S1's session */
    uint32_t remote_len[QS_MAX_SLOTS];  /* tokens every worker holds for the slot */
    uint32_t logits_pos[QS_MAX_SLOTS];  /* position the last stage holds logits for, UINT32_MAX = none */
    uint32_t mtp_end[QS_MAX_SLOTS];     /* mirror of the worker's mtp_kv_end: [0, mtp_end) has MTP KV rows */
    uint64_t bias_hash[QS_MAX_SLOTS];
    bool bias_known[QS_MAX_SLOTS];
    /* snap_pos[slot][k]: position of snapshot slot k on EVERY stage (S1 and each worker took it), UINT32_MAX = none.
     * Slot 0 is reserved for pinned anchors (system+tools); slots 1..snap_slots-1 form the rolling ring. */
    uint32_t snap_pos[QS_MAX_SLOTS][P36_Q4_SNAP_SLOTS];
    uint32_t snap_mtp[QS_MAX_SLOTS][P36_Q4_SNAP_SLOTS]; /* card #280: mtp_end mirror when snapshot k was issued */
    bool snap_pinned[QS_MAX_SLOTS][P36_Q4_SNAP_SLOTS];
    uint64_t snap_seq[QS_MAX_SLOTS][P36_Q4_SNAP_SLOTS];
    uint64_t snap_seq_ctr;
    uint32_t snap_slots;                /* effective slots (P36_Q4_SNAP_SLOTS; auto-capped to 2 if worker rejects >=2) */
    bool snap_on;                       /* P36_QPOOL_SNAP != 0: snapshot at the end of a prompt (rollback target) */
    bool snap_legacy;                   /* P36_QPOOL_SNAP=legacy: the old rule (every slice end, behind a full drain) */
    bool snap_ok;                       /* every worker answered a SNAPSHOT with 0 once: ordered snapshots are safe */
    int snap_prof;                      /* P36_SNAP_PROF: 1 = log, 2 = also time the device copies (synchronizes) */
    uint32_t snap_ep[QS_MAX_SLOTS][P36_Q4_SNAP_SLOTS];  /* bumped whenever snap_pos[slot][k] is cleared or reissued */
    uint32_t snap_open;                 /* ordered SNAPSHOT entries in the ring (they do not count as prefill chunks in flight) */
    bool snap_off;                       /* a worker refused frames 37..40 (built without them): no snapshot, rollback, save */
    uint32_t snap_grid;                 /* snapshot positions are multiples of it (the prefill cap: the same chunk rows) */
    int dl_ckpt;                        /* SAVE / LOAD reply deadline, ms (P36_QPOOL_CKPT_MS) */
    /* pooled MTP and per-worker capabilities */
    uint32_t caps;                      /* capability bits of the last stage (its CREATE reply, qs_caps_*): 0 = no MTP */
    uint32_t w_caps[2];                 /* capability bits reported by each worker k in QS_CREATE */
    qs_spec_res spec_res[QS_MAX_SLOTS]; /* the last QS_F_DRAFT reply of the slot (written by the pump under mu) */
    bool spec_valid[QS_MAX_SLOTS];
    int32_t spec_v[QS_MAX_SLOTS][QS_MAX_VERIFY];   /* rows of the slot's spec step in flight */
    uint32_t spec_n[QS_MAX_SLOTS], spec_pos[QS_MAX_SLOTS];
    p36_pool_spec_result spec_out[QS_MAX_SLOTS];   /* the finished cycle, for p36_pool_spec_take */
    bool spec_out_valid[QS_MAX_SLOTS];
    p36_session *cont_sess[QS_MAX_SLOTS];
    int cont_tok[QS_MAX_SLOTS];
    uint8_t cont_kind[QS_MAX_SLOTS];
    double cont_t[QS_MAX_SLOTS];
    uint32_t cont_n;                    /* continuous steps not yet handed out by wait_next */
    uint32_t park[QS_MAX_SLOTS], park_head, park_n;
    double last_reconnect_ms;
    /* pool batch */
    bool batch_on;                      /* P36_QPOOL_BATCH != 0 (the worker must also report QS_CAP_BATCH) */
    uint32_t batch_max, batch_split;    /* P36_QPOOL_BATCH_MAX (QS_MAX_BATCH), P36_QPOOL_BATCH_SPLIT (stages = nw + 1) */
    uint32_t bseq;                      /* last batch sequence number sent */
    uint64_t n_groups[QS_MAX_BATCH + 1u], n_single;   /* groups sent by size; continuous single steps */
    uint64_t reconnects;
    uint64_t errors;
    uint64_t prefill_chunks;
    uint64_t prefill_tokens;
    uint64_t decode_steps;
    uint64_t spec_cycles;
    uint64_t spec_draft_tokens;
    uint64_t spec_accepted_tokens;
    uint64_t spec_full_accepts;
    uint64_t spec_replays;
    uint64_t bytes_tx;
    uint64_t bytes_rx;
    char last_err[128];
    uint8_t *m1;                        /* main: active frame buffer for the first worker */
    uint8_t *m1_buf[2];                 /* ping-pong send buffers so async prefill send overlaps next chunk */
    int tx_cur;
    bool tx_alive, tx_stop, tx_busy;
    pthread_t tx_thr;
    pthread_mutex_t tx_mu;
    pthread_cond_t tx_cv;
    const uint8_t *tx_ptr;
    size_t tx_len;
    int tx_dl;
    uint32_t tx_slot, tx_pos0;
    uint8_t *m2;                        /* relay: worker A's reply lands at Q4P_RA_OFF, the frame to worker B is built in front */
    uint8_t *rl;                        /* main: last-stage reply */
    uint8_t *ms;                        /* main: sample-only frame */
    float *lg;                          /* QS_F_LOGITS_OUT rows (QS_MAX_VERIFY x n_vocab) */
    size_t m1_cap, m2_cap, rl_cap;
} q4p_pool;

#define Q4P_RA_OFF (sizeof(qs_step) + Q4P_EXTRA_CAP + (size_t)QS_MAX_CHUNK * 4u + \
                    sizeof(qs_pos3_hdr) + (size_t)QS_MAX_CHUNK * 12u)

static q4p_pool *q4p_of(p36_engine *e) { return e ? (q4p_pool *)e->qpool : NULL; }
static bool q4p_pos3_ok(const q4p_pool *Q) {
    if (!Q || Q->nw <= 0) return false;
    for (int k = 0; k < Q->nw; k++) {
        if (!qs_caps_pos3(__atomic_load_n(&Q->w_caps[k], __ATOMIC_ACQUIRE))) return false;
    }
    return true;
}
static bool q4p_fp16_ok(const q4p_pool *Q) {
    if (!Q || !Q->fp16_wire || Q->parity || Q->nw <= 0) return false;
    for (int k = 0; k < Q->nw; k++) {
        if (!qs_caps_hidden_f16(__atomic_load_n(&Q->w_caps[k], __ATOMIC_ACQUIRE))) return false;
    }
    return true;
}
static double q4p_now_ms(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6; }
static int q4p_cancel_cb(void *ud) { return __atomic_load_n(&((q4p_pool *)ud)->broken, __ATOMIC_ACQUIRE) != 0; }
static int q4p_cancel_stop_cb(void *ud) { q4p_pool *Q = (q4p_pool *)ud; return q4p_cancel_cb(ud) || __atomic_load_n(&Q->stop, __ATOMIC_ACQUIRE); }
static bool q4p_is_broken(q4p_pool *Q) { return __atomic_load_n(&Q->broken, __ATOMIC_ACQUIRE) != 0; }

static void q4p_set_broken_ex(q4p_pool *Q, const char *why, bool silent) {
    pthread_mutex_lock(&Q->mu);
    if (!Q->broken) {
        if (!silent) {
            fprintf(stderr, "p36 qpool: pool broken: %s\n", why);
            Q->errors++;
        }
        if (why && why[0]) {
            size_t n = strlen(why);
            if (n >= sizeof(Q->last_err)) n = sizeof(Q->last_err) - 1;
            memcpy(Q->last_err, why, n);
            Q->last_err[n] = '\0';
        }
    }
    __atomic_store_n(&Q->broken, 1, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&Q->cv);
    pthread_mutex_unlock(&Q->mu);
    pthread_mutex_lock(&Q->tx_mu);
    pthread_cond_broadcast(&Q->tx_cv);
    pthread_mutex_unlock(&Q->tx_mu);
}

static void q4p_set_broken(q4p_pool *Q, const char *why) {
    q4p_set_broken_ex(Q, why, false);
}

static int q4p_env_ms(const char *name, int def) {
    const char *v = getenv(name);
    long ms = v && v[0] ? strtol(v, NULL, 10) : 0L;
    return ms > 0 ? (int)ms : def;
}

static int q4p_dl_dec(const q4p_pool *Q) { return __atomic_load_n(&Q->dec_warm, __ATOMIC_ACQUIRE) ? Q->dl_decode : Q->dl_prefill; }
static int q4p_dl_for(const q4p_pool *Q, uint32_t n_tok) { return n_tok <= 1u ? q4p_dl_dec(Q) : Q->dl_prefill; }

/* One frame with a deadline for its first byte (the reply time), polling `broken` every 50 ms. */
static int q4p_recv(q4p_pool *Q, int fd, int deadline_ms, uint32_t *type, void *buf, size_t cap, size_t *len, bool relay) {
    p36_rpc_opts o = { .deadline_ms = deadline_ms, .cancel = relay ? q4p_cancel_stop_cb : q4p_cancel_cb, .cancel_ud = Q };
    const double t_end = q4p_now_ms() + deadline_ms;
    for (;;) {
        if (o.cancel(Q)) return P36_RPC_E_CANCELLED;
        const double left = t_end - q4p_now_ms();
        if (left <= 0.0) return P36_RPC_E_TIMEOUT;
        struct pollfd p = { fd, POLLIN, 0 };
        int r = poll(&p, 1, left > 50.0 ? 50 : (int)left + 1);
        if (r < 0) { if (errno == EINTR) continue; return P36_RPC_E_IO; }
        if (r > 0) break;
    }
    int rc = p36_rpc_recv(fd, type, buf, cap, len, &o);
    if (rc == 0 && len) __atomic_fetch_add(&Q->bytes_rx, (uint64_t)(*len + P36_RPC_FRAME_BYTES), __ATOMIC_RELAXED);
    return rc;
}

static const char *q4p_who(const q4p_pool *Q, int k);

static void q4p_tx_flush(q4p_pool *Q) {
    if (!Q->tx_alive) return;
    pthread_mutex_lock(&Q->tx_mu);
    while (Q->tx_busy && !q4p_is_broken(Q)) pthread_cond_wait(&Q->tx_cv, &Q->tx_mu);
    pthread_mutex_unlock(&Q->tx_mu);
}

static void *q4p_tx_main(void *arg) {
    q4p_pool *Q = (q4p_pool *)arg;
    for (;;) {
        pthread_mutex_lock(&Q->tx_mu);
        while (!Q->tx_stop && !Q->tx_busy) pthread_cond_wait(&Q->tx_cv, &Q->tx_mu);
        if (Q->tx_stop && !Q->tx_busy) { pthread_mutex_unlock(&Q->tx_mu); break; }
        const uint8_t *ptr = Q->tx_ptr;
        const size_t len = Q->tx_len;
        const int dl = Q->tx_dl;
        const uint32_t slot = Q->tx_slot, pos0 = Q->tx_pos0;
        pthread_mutex_unlock(&Q->tx_mu);
        p36_rpc_opts o = { .deadline_ms = dl, .cancel = q4p_cancel_stop_cb, .cancel_ud = Q };
        int r = p36_rpc_send(Q->fd[0], QS_STEP, ptr, len, &o);
        if (r == 0) {
            __atomic_fetch_add(&Q->bytes_tx, (uint64_t)(len + P36_RPC_FRAME_BYTES), __ATOMIC_RELAXED);
        } else if (r != P36_RPC_E_CANCELLED) {
            char why[200];
            snprintf(why, sizeof(why), "%s send at slot %u position %u: %s", q4p_who(Q, 0), slot, pos0, p36_rpc_strerror(r));
            q4p_set_broken(Q, why);
        }
        pthread_mutex_lock(&Q->tx_mu);
        Q->tx_busy = false;
        pthread_cond_broadcast(&Q->tx_cv);
        pthread_mutex_unlock(&Q->tx_mu);
    }
    return NULL;
}

static int q4p_send(q4p_pool *Q, int fd, uint32_t type, const void *payload, size_t len, int deadline_ms, bool relay) {
    if (!relay && fd == Q->fd[0] && Q->tx_alive) q4p_tx_flush(Q);
    if (q4p_is_broken(Q)) return P36_RPC_E_CANCELLED;
    p36_rpc_opts o = { .deadline_ms = deadline_ms, .cancel = relay ? q4p_cancel_stop_cb : q4p_cancel_cb, .cancel_ud = Q };
    int rc = p36_rpc_send(fd, type, payload, len, &o);
    if (rc == 0) __atomic_fetch_add(&Q->bytes_tx, (uint64_t)(len + P36_RPC_FRAME_BYTES), __ATOMIC_RELAXED);
    return rc;
}

/* "worker X error N: text" from a KL ERROR frame (int32 code + text). */
static void q4p_err_frame(char *why, size_t wl, const char *who, const uint8_t *p, size_t len) {
    int32_t code = 0;
    if (len >= 4u) memcpy(&code, p, 4);
    int tl = len > 4u ? (int)(len - 4u) : 0;
    if (tl > 160) tl = 160;
    snprintf(why, wl, "%s reported error %d: %.*s", who, (int)code, tl, (const char *)p + 4);
}

static const char *q4p_who(const q4p_pool *Q, int k) {
    if (Q->nw == 1) return "worker (last stage)";
    return k == 0 ? "worker A" : "worker B (last stage)";
}

/* ---- relay thread (two workers): worker A's tagged replies go on to worker B as soon as they arrive ---- */
static void *q4p_relay_main(void *arg) {
    q4p_pool *Q = (q4p_pool *)arg;
    for (;;) {
        pthread_mutex_lock(&Q->mu);
        while (!Q->stop && (Q->broken || Q->n_a == 0u)) pthread_cond_wait(&Q->cv, &Q->mu);
        if (Q->stop) { pthread_mutex_unlock(&Q->mu); break; }
        int dl = q4p_dl_dec(Q);
        for (uint32_t i = Q->head; i != Q->tail; i++) {
            const q4p_ent *x = &Q->ring[i % Q4P_RING];
            if (x->st == Q4P_ST_A && x->n_tok > 1u) dl = Q->dl_prefill;
        }
        Q->relay_busy = true;
        pthread_mutex_unlock(&Q->mu);

        uint32_t type = 0;
        size_t len = 0, off = 0, bl = 0;
        char why[256];
        why[0] = 0;
        qs_step h;
        memset(&h, 0, sizeof(h));
        uint8_t *rep = Q->m2 + Q4P_RA_OFF;
        int r = q4p_recv(Q, Q->fd[0], dl, &type, rep, Q->m2_cap - Q4P_RA_OFF, &len, true);
        if (r != 0) snprintf(why, sizeof(why), "worker A receive: %s", p36_rpc_strerror(r));
        else if (type == P36_RPC_MSG_ERROR) q4p_err_frame(why, sizeof(why), "worker A", rep, len);
        else if (type != P36_RPC_MSG_RESULT || len < sizeof(h) + sizeof(p36_rpc_boundary_hdr))
            snprintf(why, sizeof(why), "worker A reply type %u of %zu bytes, expected a STEP result", type, len);
        else {
            memcpy(&h, rep, sizeof(h));
            p36_rpc_boundary_hdr bh;
            memcpy(&bh, rep + sizeof(h), sizeof(bh));
            bl = len - sizeof(h);
            const uint8_t want_dtype = (h.flags & QS_F_HIDDEN_F16) ? P36_RPC_DTYPE_FP16 : P36_RPC_DTYPE_FP32;
            if (bh.magic != P36_RPC_MAGIC || p36_rpc_boundary_hdr_check(&bh) != 0 || bh.dtype != want_dtype ||
                bh.il != Q->cut[1] || p36_rpc_boundary_bytes_v2(&bh, QS_EMBD) != bl)
                snprintf(why, sizeof(why), "worker A returned a bad boundary at slot %u position %u", h.slot, h.pos0);
        }
        if (!why[0]) {
            pthread_mutex_lock(&Q->mu);
            q4p_ent *en = NULL;
            for (uint32_t i = Q->head; i != Q->tail; i++) {
                q4p_ent *x = &Q->ring[i % Q4P_RING];
                if (x->st == Q4P_ST_A && x->slot == h.slot && x->pos0 == h.pos0 && x->n_tok == h.n_tok) { en = x; break; }
            }
            if (en && (((en->lflags & QS_F_HIDDEN_F16) != 0u) != ((h.flags & QS_F_HIDDEN_F16) != 0u))) {
                snprintf(why, sizeof(why), "worker A dtype mismatch at slot %u position %u", h.slot, h.pos0);
                en = NULL;
            }
            if (en) {
                const size_t p3b = (en->lflags & QS_F_POS3) ? qs_pos3_bytes(en->pos3.has_mpos, en->n_tok) : 0u;
                off = sizeof(qs_step) + en->extra_len + (size_t)en->n_tok * 4u + p3b;
                memmove(Q->m2 + off, rep + sizeof(h), bl);
                const qs_step hb = { en->slot, en->pos0, en->n_tok, en->lflags };
                size_t mo = 0;
                memcpy(Q->m2 + mo, &hb, sizeof(hb)); mo += sizeof(hb);
                if (en->extra_len) { memcpy(Q->m2 + mo, en->extra, en->extra_len); mo += en->extra_len; }
                memcpy(Q->m2 + mo, en->toks, (size_t)en->n_tok * 4u); mo += (size_t)en->n_tok * 4u;
                if (en->lflags & QS_F_POS3) {
                    memcpy(Q->m2 + mo, &en->pos3, sizeof(en->pos3)); mo += sizeof(en->pos3);
                    if (en->pos3.has_mpos && en->mpos) {
                        memcpy(Q->m2 + mo, en->mpos, (size_t)en->n_tok * 3u * sizeof(uint32_t));
                        mo += (size_t)en->n_tok * 3u * sizeof(uint32_t);
                    }
                    free(en->mpos);
                    en->mpos = NULL;
                }
                en->st = Q4P_ST_LAST;   /* before the send: worker B's reply may come back before this thread runs again */
                Q->n_a--;
            } else snprintf(why, sizeof(why), "worker A reply for slot %u position %u matches no open step", h.slot, h.pos0);
            pthread_mutex_unlock(&Q->mu);
        }
        if (!why[0]) {
            pthread_mutex_lock(&Q->wl_mu);
            r = q4p_send(Q, Q->fd[1], QS_STEP, Q->m2, off + bl, q4p_dl_for(Q, h.n_tok), true);
            pthread_mutex_unlock(&Q->wl_mu);
            if (r != 0) snprintf(why, sizeof(why), "worker B send at slot %u position %u: %s", h.slot, h.pos0, p36_rpc_strerror(r));
        }
        pthread_mutex_lock(&Q->mu);
        Q->relay_busy = false;
        if (why[0] && !Q->stop && r != P36_RPC_E_CANCELLED) {
            if (!Q->broken) {
                fprintf(stderr, "p36 qpool: pool broken: %s\n", why);
                Q->errors++;
                snprintf(Q->last_err, sizeof(Q->last_err), "%s", why);
            }
            __atomic_store_n(&Q->broken, 1, __ATOMIC_RELEASE);
        }
        pthread_cond_broadcast(&Q->cv);
        pthread_mutex_unlock(&Q->mu);
    }
    return NULL;
}

static bool q4p_start_relay(q4p_pool *Q) {
    __atomic_store_n(&Q->stop, false, __ATOMIC_RELEASE);
    Q->tx_stop = false;
    Q->tx_busy = false;
    if (pthread_create(&Q->tx_thr, NULL, q4p_tx_main, Q) != 0) {
        fprintf(stderr, "p36 qpool: cannot start the async sender thread\n");
        return false;
    }
    Q->tx_alive = true;
    if (Q->nw < 2) return true;
    if (pthread_create(&Q->relay, NULL, q4p_relay_main, Q) != 0) {
        fprintf(stderr, "p36 qpool: cannot start the relay thread\n");
        pthread_mutex_lock(&Q->tx_mu); Q->tx_stop = true; pthread_cond_broadcast(&Q->tx_cv); pthread_mutex_unlock(&Q->tx_mu);
        pthread_join(Q->tx_thr, NULL);
        Q->tx_alive = false;
        return false;
    }
    Q->relay_alive = true;
    return true;
}

static void q4p_stop_relay(q4p_pool *Q) {
    if (Q->tx_alive) {
        pthread_mutex_lock(&Q->tx_mu);
        Q->tx_stop = true;
        pthread_cond_broadcast(&Q->tx_cv);
        pthread_mutex_unlock(&Q->tx_mu);
        pthread_join(Q->tx_thr, NULL);
        Q->tx_alive = false;
        Q->tx_busy = false;
    }
    if (!Q->relay_alive) return;
    pthread_mutex_lock(&Q->mu);
    __atomic_store_n(&Q->stop, true, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&Q->cv);
    pthread_mutex_unlock(&Q->mu);
    pthread_join(Q->relay, NULL);
    Q->relay_alive = false;
}

/* ---- connection: KL HELLO (+ auth) per worker ---- */
static int q4p_connect_one(q4p_pool *Q, int k) {
    char host[128];
    snprintf(host, sizeof(host), "%s", Q->addr[k]);
    char *cp = strrchr(host, ':');
    if (!cp || cp == host || atoi(cp + 1) <= 0) { fprintf(stderr, "p36 qpool: bad address '%s', expected HOST:PORT\n", Q->addr[k]); return -1; }
    *cp = 0;
    int fd = p36_rpc_connect(host, atoi(cp + 1), 10000);
    if (fd < 0) { fprintf(stderr, "p36 qpool: cannot connect to %s: %s\n", Q->addr[k], p36_rpc_strerror(fd)); return -1; }
    int sz = 4 * 1024 * 1024;   /* room for 8 parallel decode frames and some prefill slack */
    (void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sz, sizeof(sz));
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &sz, sizeof(sz));
    const uint32_t want_end = k == Q->nw - 1 ? QS_N_LAYER : Q->cut[k + 1];
    /* the coordinator presents everything before the worker: [0, its first layer) */
    p36_rpc_hello local = qs_make_hello(0u, Q->cut[k], Q->n_vocab, Q->ctx, Q->prefill_cap, Q->fp, 0u, (uint32_t)Q->nw + 1u,
                                        Q->secret_len > 0);
    p36_rpc_hello peer;
    memset(&peer, 0, sizeof(peer));
    p36_rpc_opts ho = { .deadline_ms = 10000 };
    struct pollfd hp = { fd, POLLIN, 0 };
    int rc = p36_rpc_send_hello(fd, &local, &ho);
    if (rc == 0 && poll(&hp, 1, 10000) != 1) rc = P36_RPC_E_TIMEOUT;
    if (rc == 0) rc = p36_rpc_recv_hello(fd, &peer, &ho);
    if (rc == 0) rc = p36_rpc_hello_validate(&local, &peer);
    if (rc == 0 && (peer.il_start != Q->cut[k] || peer.il_end != want_end)) rc = P36_RPC_E_RANGE;
    if (rc == 0 && peer.prefill_cap != Q->prefill_cap) {
        fprintf(stderr, "p36 qpool: %s prefill cap %u != %u here (every stage must run the same rows per call)\n",
                Q->addr[k], peer.prefill_cap, Q->prefill_cap);
        close(fd);
        return -1;
    }
    if (rc == 0 && Q->secret_len) rc = p36_rpc_auth_connect(fd, Q->secret, Q->secret_len, &local, &peer, &ho);
    if (rc == 0) {   /* the numerics env list, before any CREATE (the worker refuses CREATE until it agrees) */
        char env[QS_ENV_MAX + 1u], names[QS_ENV_NAMES_MAX + 1u];
        uint8_t eb[sizeof(qs_hello_ext_res) + QS_ENV_NAMES_MAX];
        const int el = qs_env_collect(environ, env, sizeof(env));
        if (el < 0) { fprintf(stderr, "p36 qpool: numerics env list does not fit (%u bytes, %u lines)\n", QS_ENV_MAX, QS_ENV_LINES); close(fd); return -1; }
        uint32_t et = 0;
        size_t elr = 0;
        rc = p36_rpc_send(fd, QS_HELLO_EXT, env, (size_t)el, &ho);
        if (rc == 0 && poll(&hp, 1, 10000) != 1) rc = P36_RPC_E_TIMEOUT;
        if (rc == 0) rc = p36_rpc_recv(fd, &et, eb, sizeof(eb), &elr, &ho);
        if (rc == 0) {
            qs_hello_ext_res er;
            if (et != P36_RPC_MSG_RESULT || elr < sizeof(er)) {
                fprintf(stderr, "p36 qpool: %s: bad HELLO_EXT reply (type %u, %zu bytes): a v5 worker without HELLO_EXT?\n", Q->addr[k], et, elr);
                close(fd);
                return -1;
            }
            memcpy(&er, eb, sizeof(er));
            if (er.status != 0) {
                const size_t nl = elr - sizeof(er);
                memcpy(names, eb + sizeof(er), nl);
                names[nl] = 0;
                fprintf(stderr, "p36 qpool: worker %s refuses: numerics env differs on %u name(s): %s\n", Q->addr[k], er.n_diff, names);
                close(fd);
                return -2;
            }
        }
    }
    if (rc != 0) {
        fprintf(stderr, "p36 qpool: handshake with %s failed: %s (the worker must own [%u,%u) of the same model, %u stages, wire v%u; it said [%u,%u))\n",
                Q->addr[k], p36_rpc_strerror(rc), Q->cut[k], want_end, (unsigned)Q->nw + 1u, QS_PROTO_VERSION, peer.il_start, peer.il_end);
        close(fd);
        return -1;
    }
    return fd;
}

/* env_mismatch: set when a worker refused the numerics env (the coordinator then exits 2 at startup). */
static bool q4p_connect_all(q4p_pool *Q, bool *env_mismatch) {
    for (int k = 0; k < Q->nw; k++) {
        Q->fd[k] = q4p_connect_one(Q, k);
        if (Q->fd[k] < 0) {
            if (Q->fd[k] == -2 && env_mismatch) *env_mismatch = true;
            Q->fd[k] = -1;
            for (int j = 0; j < k; j++) { close(Q->fd[j]); Q->fd[j] = -1; }
            return false;
        }
    }
    return true;
}

static void q4p_clear_slot_snaps(q4p_pool *Q, uint32_t slot) {
    for (uint32_t k = 0; k < P36_Q4_SNAP_SLOTS; k++) {
        Q->snap_pos[slot][k] = UINT32_MAX;
        Q->snap_pinned[slot][k] = false;
        Q->snap_seq[slot][k] = 0u;
        Q->snap_ep[slot][k]++;
    }
}

static void q4p_cap_legacy_snaps(q4p_pool *Q) {
    if (Q->snap_slots <= 2u) return;
    Q->snap_slots = 2u;
    for (uint32_t s_i = 0; s_i < QS_MAX_SLOTS; s_i++) {
        for (uint32_t k = 2u; k < P36_Q4_SNAP_SLOTS; k++) {
            Q->snap_pos[s_i][k] = UINT32_MAX;
            Q->snap_pinned[s_i][k] = false;
            Q->snap_seq[s_i][k] = 0u;
            Q->snap_ep[s_i][k]++;
        }
    }
}

static void q4p_free(q4p_pool *Q) {
    for (uint32_t i = 0; i < Q4P_RING; i++) { free(Q->ring[i].mpos); Q->ring[i].mpos = NULL; }
    free(Q->m1_buf[0]); free(Q->m1_buf[1]); free(Q->m2); free(Q->rl); free(Q->ms); free(Q->lg);
    pthread_mutex_destroy(&Q->tx_mu); pthread_cond_destroy(&Q->tx_cv);
    pthread_mutex_destroy(&Q->op_mu); pthread_mutex_destroy(&Q->wl_mu); pthread_mutex_destroy(&Q->mu);
    pthread_cond_destroy(&Q->cv);
    free(Q);
}

static bool q4pool_open(p36_engine *e, const p36_engine_options *opt) {
    if (e->variant != P36_VARIANT_QWEN4EXP || !p36_engine_uses_vulkan_runtime(e)) {
        fprintf(stderr, "p36 qpool: --qpool needs a Qwen4 BCQ model on the Vulkan backend\n");
        return false;
    }
    uint32_t cuts[2];
    int nw = 0;
    char perr[160];
    if (!q4pool_parse_cuts(opt, cuts, &nw, perr, sizeof(perr))) { fprintf(stderr, "p36 qpool: %s\n", perr); return false; }
    q4p_pool *Q = (q4p_pool *)calloc(1, sizeof(*Q));
    if (!Q) return false;
    Q->nw = nw;
    Q->fd[0] = Q->fd[1] = -1;
    Q->cut[0] = cuts[0]; Q->cut[1] = cuts[1];
    {
        const char *a = opt->qpool_addr, *c = strchr(a, ',');
        snprintf(Q->addr[0], sizeof(Q->addr[0]), "%.*s", c ? (int)(c - a) : (int)strlen(a), a);
        if (c) snprintf(Q->addr[1], sizeof(Q->addr[1]), "%s", c + 1);
    }
    Q->fp = qs_stage_fingerprint(opt->model_path);   /* <dir>/bcq.json for a BCQ directory: the worker's own function */
    Q->ctx = (uint32_t)e->context_size;
    Q->prefill_cap = p36_engine_prefill_chunk(e);
    Q->n_vocab = (uint32_t)p36_engine_vocab_size(e);
    Q->parity = opt->qpool_parity;
    {
        const char *hf = getenv("P36_QPOOL_HOP_F16");
        Q->fp16_wire = !Q->parity && !(hf && hf[0] == '0');
    }
    Q->mtp_fill = opt->qpool_mtp_fill;
    const int all = q4p_env_ms("P36_QPOOL_REPLY_TIMEOUT_MS", 0);
    Q->dl_decode = all ? all : q4p_env_ms("P36_QPOOL_DECODE_MS", Q4P_DL_DECODE_MS);
    Q->dl_prefill = all ? all : q4p_env_ms("P36_QPOOL_PREFILL_MS", Q4P_DL_PREFILL_MS);
    Q->dl_ctrl = all ? all : q4p_env_ms("P36_QPOOL_CTRL_MS", Q4P_DL_CTRL_MS);
    { const char *w = getenv("P36_QPOOL_WINDOW"); long v = w && w[0] ? strtol(w, NULL, 10) : 2L; Q->window = v >= 0 && v <= 8 ? (uint32_t)v : 2u; }
    Q->snap_slots = P36_Q4_SNAP_SLOTS;
    for (uint32_t i = 0; i < QS_MAX_SLOTS; i++) {
        Q->logits_pos[i] = UINT32_MAX;
        q4p_clear_slot_snaps(Q, i);
    }
    {
        const char *sv = getenv("P36_QPOOL_SNAP");
        Q->snap_on = !(sv && sv[0] == '0');
        Q->snap_legacy = sv && strcmp(sv, "legacy") == 0;
        const char *pv = getenv("P36_SNAP_PROF");
        Q->snap_prof = pv && pv[0] ? (pv[0] == '2' ? 2 : 1) : 0;
    }
    Q->snap_grid = Q->prefill_cap;
    Q->dl_ckpt = q4p_env_ms("P36_QPOOL_CKPT_MS", 300000);
    {
        const char *b = getenv("P36_QPOOL_BATCH");
        Q->batch_on = !(b && b[0] == '0');
        const char *bm = getenv("P36_QPOOL_BATCH_MAX");
        long v = bm && bm[0] ? strtol(bm, NULL, 10) : (long)QS_MAX_BATCH;
        Q->batch_max = v >= 1 && v <= (long)QS_MAX_BATCH ? (uint32_t)v : QS_MAX_BATCH;
        const char *bs = getenv("P36_QPOOL_BATCH_SPLIT");
        v = bs && bs[0] ? strtol(bs, NULL, 10) : (long)(nw + 1);
        Q->batch_split = v >= 1 && v <= 8 ? (uint32_t)v : (uint32_t)(nw + 1);
    }
    pthread_mutex_init(&Q->op_mu, NULL); pthread_mutex_init(&Q->wl_mu, NULL); pthread_mutex_init(&Q->mu, NULL);
    pthread_cond_init(&Q->cv, NULL);
    pthread_mutex_init(&Q->tx_mu, NULL); pthread_cond_init(&Q->tx_cv, NULL);
    if (!Q->fp) { fprintf(stderr, "p36 qpool: cannot fingerprint %s\n", opt->model_path); q4p_free(Q); return false; }
    if (Q->prefill_cap == 0u || Q->prefill_cap > QS_MAX_CHUNK) { fprintf(stderr, "p36 qpool: prefill cap %u is outside 1..%u\n", Q->prefill_cap, QS_MAX_CHUNK); q4p_free(Q); return false; }
    {
        const char *sf = getenv("P36_QPOOL_SECRET_FILE");   /* the workers' --auth-secret-file */
        if (sf && sf[0]) {
            int n = p36_rpc_load_secret(sf, Q->secret, sizeof(Q->secret));
            if (n < 0) { fprintf(stderr, "p36 qpool: P36_QPOOL_SECRET_FILE %s: %s\n", sf, p36_rpc_strerror(n)); q4p_free(Q); return false; }
            Q->secret_len = (size_t)n;
        }
    }
    const size_t bnd = sizeof(p36_rpc_boundary_hdr) + sizeof(p36_rpc_row_desc) + (size_t)Q->prefill_cap * QS_EMBD * sizeof(float);
    const size_t rows = (size_t)QS_MAX_VERIFY * Q->n_vocab * sizeof(float);
    Q->m1_cap = sizeof(qs_step) + Q4P_EXTRA_CAP + (size_t)Q->prefill_cap * 4u +
                sizeof(qs_pos3_hdr) + (size_t)Q->prefill_cap * 12u + bnd;
    Q->m2_cap = Q->nw == 2 ? Q4P_RA_OFF + sizeof(qs_step) + bnd : 0u;
    Q->rl_cap = sizeof(qs_step) + rows + 64u;
    Q->m1_buf[0] = (uint8_t *)malloc(Q->m1_cap);
    Q->m1_buf[1] = (uint8_t *)malloc(Q->m1_cap);
    Q->m1 = Q->m1_buf[0];
    Q->m2 = Q->nw == 2 ? (uint8_t *)malloc(Q->m2_cap) : NULL;
    Q->rl = (uint8_t *)malloc(Q->rl_cap);
    Q->ms = (uint8_t *)malloc(sizeof(qs_step) + Q4P_EXTRA_CAP);
    Q->lg = (float *)malloc(rows);
    if (!Q->m1_buf[0] || !Q->m1_buf[1] || (Q->nw == 2 && !Q->m2) || !Q->rl || !Q->ms || !Q->lg) { fprintf(stderr, "p36 qpool: out of memory\n"); q4p_free(Q); return false; }
    {
        bool env_bad = false;
        if (!q4p_connect_all(Q, &env_bad)) {
            q4p_free(Q);
            if (env_bad) { fprintf(stderr, "p36 qpool: refusing to start (numerics env differs from a worker)\n"); exit(2); }
            return false;
        }
    }
    if (!q4p_start_relay(Q)) { for (int k = 0; k < Q->nw; k++) close(Q->fd[k]); q4p_free(Q); return false; }
    /* the first-byte waits are ours (q4p_recv); the process-wide idle limit stays as a backstop */
    p36_rpc_set_idle_timeout_ms(Q->dl_prefill > Q->dl_ctrl ? Q->dl_prefill : Q->dl_ctrl);
    e->qpool = Q;
    if (Q->nw == 2)
        fprintf(stderr, "p36 qpool: pooled MTP is OFF with two workers (3 stages): SPEC_COMMIT/REWIND replies on worker A's "
                        "socket collide with the relay thread (not solved yet); requests decode plain\n");
    return true;
}

static void q4pool_close(p36_engine *e) {
    q4p_pool *Q = q4p_of(e);
    if (!Q) return;
    __atomic_store_n(&Q->stop, true, __ATOMIC_RELEASE);
    q4p_set_broken_ex(Q, "engine closed", true);   /* silent: wakes every wait without printing "pool broken" on clean shutdown */
    q4p_stop_relay(Q);
    for (int k = 0; k < Q->nw; k++) {
        if (Q->fd[k] < 0) continue;
        uint32_t end_sig = 0;   /* KL FREE: the worker exits 0 */
        p36_rpc_opts o = { .deadline_ms = 1000 };
        (void)p36_rpc_send(Q->fd[k], P36_RPC_MSG_FREE, &end_sig, sizeof(end_sig), &o);
        close(Q->fd[k]);
    }
    q4p_free(Q);
    e->qpool = NULL;
}

/* ---- the ring (op_mu held by the caller) ---- */

/* Read ONE last-stage reply and complete its entry. block: wait for it (the longest deadline among the open entries);
 * else only if a frame is readable now. 1 = handled, 0 = nothing open or readable, -1 = broken. */
static int q4p_pump(q4p_pool *Q, bool block) {
    if (q4p_is_broken(Q)) return -1;
    int dl = q4p_dl_dec(Q);
    bool any = false;
    pthread_mutex_lock(&Q->mu);
    for (uint32_t i = Q->head; i != Q->tail; i++) {
        const q4p_ent *x = &Q->ring[i % Q4P_RING];
        if (x->st != Q4P_ST_DONE) { any = true; if (x->n_tok > 1u) dl = Q->dl_prefill; }
    }
    pthread_mutex_unlock(&Q->mu);
    if (!any) return 0;
    const int fdl = Q->fd[Q->nw - 1];
    if (!block) { struct pollfd p = { fdl, POLLIN, 0 }; if (poll(&p, 1, 0) != 1) return 0; }
    uint32_t type = 0;
    size_t len = 0;
    int r = q4p_recv(Q, fdl, dl, &type, Q->rl, Q->rl_cap, &len, false);
    char why[256];
    why[0] = 0;
    if (r == 0 && type == P36_RPC_MSG_RESULT && len == sizeof(int32_t)) {
        /* the status of an ordered SNAPSHOT (no STEP reply is this short). The worker serves non-STEP frames in send order
         * (qs_pick: they are barriers), so it belongs to the oldest open snapshot entry. */
        int32_t st;
        memcpy(&st, Q->rl, sizeof(st));
        pthread_mutex_lock(&Q->mu);
        q4p_ent *en = NULL;
        for (uint32_t i = Q->head; i != Q->tail; i++) {
            q4p_ent *x = &Q->ring[i % Q4P_RING];
            if (x->st == Q4P_ST_LAST && x->rk == Q4P_R_SNAP) { en = x; break; }
        }
        if (en) {
            const uint32_t slot = en->slot, id = en->snap_id, pos = en->pos0;
            const bool cur = en->snap_ep == Q->snap_ep[slot][id];
            const double ms = q4p_now_ms() - en->snap_t;
            if (st == 0 && cur) Q->snap_pos[slot][id] = pos;
            else if (st == -EINVAL && id >= 2u && Q->snap_slots > 2u) {
                q4p_cap_legacy_snaps(Q);
                fprintf(stderr, "p36 qpool: %s rejected snap_id %u (-EINVAL), capping snap_slots to 2\n",
                        q4p_who(Q, Q->nw - 1), id);
            }
            en->st = Q4P_ST_DONE;
            if (Q->snap_open) Q->snap_open--;
            while (Q->head != Q->tail && Q->ring[Q->head % Q4P_RING].st == Q4P_ST_DONE) Q->head++;
            pthread_cond_broadcast(&Q->cv);
            pthread_mutex_unlock(&Q->mu);
            if (st != 0) fprintf(stderr, "p36 qpool: %s snapshot of slot %u at %u: %d (no rollback target there)\n", q4p_who(Q, Q->nw - 1), slot, pos, (int)st);
            else if (Q->snap_prof) {
                struct timespec rt;
                clock_gettime(CLOCK_REALTIME, &rt);
                fprintf(stderr, "p36 qpool: slot %u snapshot %u at %u on every stage%s [snapprof t=%.3f mode=ordered reply_after_ms=%.2f]\n",
                        slot, id, pos, cur ? "" : " (stale epoch, dropped)", (double)rt.tv_sec + rt.tv_nsec / 1e9, ms);
            }
            return 1;
        }
        pthread_mutex_unlock(&Q->mu);
        snprintf(why, sizeof(why), "%s sent a 4-byte RESULT but no snapshot is open", q4p_who(Q, Q->nw - 1));
        q4p_set_broken(Q, why);
        return -1;
    }
    qs_step h;
    memset(&h, 0, sizeof(h));
    if (r != 0) snprintf(why, sizeof(why), "%s receive: %s", q4p_who(Q, Q->nw - 1), p36_rpc_strerror(r));
    else if (type == P36_RPC_MSG_ERROR) q4p_err_frame(why, sizeof(why), q4p_who(Q, Q->nw - 1), Q->rl, len);
    else if (type != P36_RPC_MSG_RESULT || len < sizeof(h)) snprintf(why, sizeof(why), "%s reply type %u of %zu bytes", q4p_who(Q, Q->nw - 1), type, len);
    else memcpy(&h, Q->rl, sizeof(h));
    if (!why[0] && h.slot == QS_BSTEP_MAGIC) {   /* pool batch reply: qs_bstep echo (magic first) + rows + body */
        qs_bstep bh;
        memcpy(&bh, Q->rl, sizeof(bh));
        pthread_mutex_lock(&Q->mu);
        q4p_ent *en = NULL;
        for (uint32_t i = Q->head; i != Q->tail; i++) {
            q4p_ent *x = &Q->ring[i % Q4P_RING];
            if (x->st == Q4P_ST_LAST && x->nb && x->bseq == bh.seq) { en = x; break; }
        }
        if (!en || bh.n_rows != en->nb || bh.flags != en->lflags || len < qs_bstep_echo_len(en->nb))
            snprintf(why, sizeof(why), "last-stage batch reply seq %u (%u rows) matches no open batch", bh.seq, bh.n_rows);
        else {
            const size_t ech = qs_bstep_echo_len(en->nb), blen = len - ech;
            for (uint32_t k = 0; k < en->nb && !why[0]; k++) {
                qs_brow br;
                memcpy(&br, Q->rl + sizeof(bh) + (size_t)k * sizeof(br), sizeof(br));
                if (br.slot != en->bslot[k] || br.pos0 != en->bpos[k])
                    snprintf(why, sizeof(why), "batch reply seq %u row %u is slot %u position %u, sent slot %u position %u",
                             bh.seq, k, br.slot, br.pos0, en->bslot[k], en->bpos[k]);
            }
            if (!why[0] && blen != qs_breply_body_len(en->lflags, en->nb, Q->n_vocab))
                snprintf(why, sizeof(why), "batch reply seq %u body of %zu bytes", bh.seq, blen);
            if (!why[0]) {
                __atomic_store_n(&Q->dec_warm, 1, __ATOMIC_RELEASE);
                for (uint32_t k = 0; k < en->nb; k++) {
                    p36_session *bs = en->bsess[k];
                    if (en->lflags & QS_F_SAMPLE) {
                        qs_sample_res res;
                        memcpy(&res, Q->rl + ech + (size_t)k * sizeof(res), sizeof(res));
                        bs->q4p_res_token = res.token;
                        bs->q4p_res_rank = res.close_rank;
                        bs->q4p_res_rng = res.rng_after;
                        bs->q4p_res_json_ok = false;   /* JSON rows never join a batch */
                        bs->q4p_res_valid = true;
                    }
                    bs->q4p_pref_pos = en->bpos[k];
                    if (Q->cont_sess[en->bslot[k]] == bs && Q->park_n < QS_MAX_SLOTS) {
                        Q->park[(Q->park_head + Q->park_n) % QS_MAX_SLOTS] = en->bslot[k];
                        Q->park_n++;
                    }
                }
                en->st = Q4P_ST_DONE;
                while (Q->head != Q->tail && Q->ring[Q->head % Q4P_RING].st == Q4P_ST_DONE) Q->head++;
                pthread_cond_broadcast(&Q->cv);
            }
        }
        pthread_mutex_unlock(&Q->mu);
        if (why[0]) { q4p_set_broken(Q, why); return -1; }
        return 1;
    }
    if (!why[0]) {
        pthread_mutex_lock(&Q->mu);
        q4p_ent *en = NULL;
        for (uint32_t i = Q->head; i != Q->tail; i++) {
            q4p_ent *x = &Q->ring[i % Q4P_RING];
            if (x->st == Q4P_ST_LAST && !x->nb && x->slot == h.slot && x->pos0 == h.pos0 && x->n_tok == h.n_tok &&
                x->lflags == h.flags) { en = x; break; }
        }
        const uint8_t *body = Q->rl + sizeof(h);
        const size_t blen = len - sizeof(h);
        if (!en) snprintf(why, sizeof(why), "last-stage reply for slot %u position %u flags 0x%x matches no open step", h.slot, h.pos0, h.flags);
        else if (blen != qs_reply_body_len_j(en->lflags, en->n_tok, Q->n_vocab, en->rjson))
            snprintf(why, sizeof(why), "last-stage reply of %zu bytes at slot %u position %u", blen, h.slot, h.pos0);
        else {
            if (en->rk == Q4P_R_SAMPLE && en->rsess) {
                qs_sample_res res;
                memcpy(&res, body, sizeof(res));
                en->rsess->q4p_res_json_ok = false;
                if (en->rjson) {   /* the validator state after the token */
                    qs_json_wire jw;
                    memcpy(&jw, body + sizeof(res), sizeof(jw));
                    if (qs_json_unpack(&en->rsess->q4p_res_json, &jw) != 0 || jw.how > 3u)
                        snprintf(why, sizeof(why), "%s returned an invalid JSON state at slot %u position %u",
                                 q4p_who(Q, Q->nw - 1), h.slot, h.pos0);
                    else { en->rsess->q4p_res_json_ok = true; en->rsess->q4p_res_how = jw.how; }
                }
                en->rsess->q4p_res_token = res.token;
                en->rsess->q4p_res_rank = res.close_rank;
                en->rsess->q4p_res_rng = res.rng_after;
                en->rsess->q4p_res_valid = !why[0];
            } else if (en->rk == Q4P_R_ROWS && en->lg_dst) {
                memcpy(en->lg_dst, body, blen);
            } else if (en->rk == Q4P_R_SPEC && en->slot < QS_MAX_SLOTS) {   /* read by the spec finish/start */
                memcpy(&Q->spec_res[en->slot], body, sizeof(qs_spec_res));
                Q->spec_valid[en->slot] = true;
            }
            if (en->sess) {   /* a continuous step: stored for wait_next */
                if (en->n_tok == 1u) __atomic_store_n(&Q->dec_warm, 1, __ATOMIC_RELEASE);
                en->sess->q4p_pref_pos = en->pos0;
                if (Q->cont_sess[en->slot] == en->sess && Q->park_n < QS_MAX_SLOTS) {
                    Q->park[(Q->park_head + Q->park_n) % QS_MAX_SLOTS] = en->slot;
                    Q->park_n++;
                }
            }
            en->st = Q4P_ST_DONE;
            while (Q->head != Q->tail && Q->ring[Q->head % Q4P_RING].st == Q4P_ST_DONE) Q->head++;
            pthread_cond_broadcast(&Q->cv);
        }
        pthread_mutex_unlock(&Q->mu);
    }
    if (why[0]) { if (r != P36_RPC_E_CANCELLED) q4p_set_broken(Q, why); return -1; }
    return 1;
}

/* Pump until the entry at ring index idx is done. */
static bool q4p_pump_until(q4p_pool *Q, uint32_t idx) {
    for (;;) {
        pthread_mutex_lock(&Q->mu);
        const bool done = (int32_t)(idx - Q->head) < 0 || Q->ring[idx % Q4P_RING].st == Q4P_ST_DONE;
        pthread_mutex_unlock(&Q->mu);
        if (done) return true;
        if (q4p_pump(Q, true) < 0) return false;
    }
}

/* Pump until at most `keep` entries are in the ring. with_snap false: ordered SNAPSHOT entries do not count (they are
 * not prefill chunks; the window of chunks in flight stays the same with or without a snapshot between them). */
static bool q4p_drain_ex(q4p_pool *Q, uint32_t keep, bool with_snap) {
    for (;;) {
        if (q4p_is_broken(Q)) return false;
        pthread_mutex_lock(&Q->mu);
        uint32_t n = Q->tail - Q->head;
        if (!with_snap)
            for (uint32_t i = Q->head; i != Q->tail; i++) if (Q->ring[i % Q4P_RING].rk == Q4P_R_SNAP) n--;
        pthread_mutex_unlock(&Q->mu);
        if (n <= keep) return true;
        if (q4p_pump(Q, true) < 0) return false;
    }
}
static bool q4p_drain(q4p_pool *Q, uint32_t keep) { return q4p_drain_ex(Q, keep, false); }

/* Continuous steps on the workers (ring entries, not sessions: a pool batch of k sessions is ONE entry). The prefill
 * window counts entries; before pool batching this equalled cont_n - park_n. */
static uint32_t q4p_cont_inflight(q4p_pool *Q) {
    uint32_t n = 0;
    pthread_mutex_lock(&Q->mu);
    for (uint32_t i = Q->head; i != Q->tail; i++) {
        const q4p_ent *x = &Q->ring[i % Q4P_RING];
        if (x->st != Q4P_ST_DONE && (x->nb || x->sess)) n++;
    }
    pthread_mutex_unlock(&Q->mu);
    return n;
}

/* Empty ring and idle relay: main owns every fd in both directions (CREATE, FREE). */
static bool q4p_quiesce(q4p_pool *Q) {
    q4p_tx_flush(Q);
    if (!q4p_drain_ex(Q, 0, true)) return false;
    pthread_mutex_lock(&Q->mu);
    while ((Q->relay_busy || Q->n_a != 0u) && !Q->broken) pthread_cond_wait(&Q->cv, &Q->mu);
    const bool ok = !Q->broken;
    pthread_mutex_unlock(&Q->mu);
    return ok;
}

static void q4p_build_pos3(const p36_session *s, const uint32_t *positions, uint32_t pos0, qs_pos3_hdr *p3) {
    memset(p3, 0, sizeof(*p3));
    p3->rope_delta = s->rope_delta;
    p3->has_mpos = positions ? 1u : 0u;
    const uint32_t g0 = pos0 & ~3u;
    for (uint32_t p = g0; p < pos0; p++)
        p36_session_row_mrope(s, p, p3->pre + 3u * (p - g0));
}

/* The frame for one step in Q->m1: STEP header, [sample request], tokens, [pos3 + mpos], then the boundary message
 * whose rows the local layers [0,c1) write in place. n_tok 1 without positions = a decode message (stage_run_f on
 * the worker), else a prefill message (stage_prefill_pos3_f). Returns the frame length, 0 on failure. */
static size_t q4p_local_frame(q4p_pool *Q, p36_session *s, const int *tokens, const float *embeddings,
                              const uint32_t *positions, uint32_t n_tok, uint32_t pos0, uint32_t flags,
                              const uint8_t *extra, uint32_t extra_len, int mode, qs_pos3_hdr *p3_out) {
    p36_vulkan_runtime *rt = NULL;
    char err[200];
    if (q4s_check(s->engine, s, 0u, Q->cut[0], &rt, err, sizeof(err)) != 0) { fprintf(stderr, "p36 qpool: %s\n", err); return 0; }
    const qs_step h = { (uint32_t)s->q4p_slot, pos0, n_tok, flags };
    size_t off = 0;
    memcpy(Q->m1, &h, sizeof(h)); off += sizeof(h);
    if (extra_len) { memcpy(Q->m1 + off, extra, extra_len); off += extra_len; }
    memcpy(Q->m1 + off, tokens, (size_t)n_tok * 4u); off += (size_t)n_tok * 4u;
    if (flags & QS_F_POS3) {
        qs_pos3_hdr p3;
        q4p_build_pos3(s, positions, pos0, &p3);
        if (p3_out) *p3_out = p3;
        memcpy(Q->m1 + off, &p3, sizeof(p3)); off += sizeof(p3);
        if (positions) {
            const size_t mb = (size_t)n_tok * 3u * sizeof(uint32_t);
            memcpy(Q->m1 + off, positions, mb);
            off += mb;
        }
    }
    const bool f16 = (flags & QS_F_HIDDEN_F16) != 0u;
    p36_rpc_boundary_hdr bh;
    memset(&bh, 0, sizeof(bh));
    bh.magic = P36_RPC_MAGIC;
    bh.il = (uint16_t)Q->cut[0];
    bh.pass = -1;
    bh.n_rows = 1u;
    bh.n_tok = (uint16_t)n_tok;
    bh.dtype = f16 ? P36_RPC_DTYPE_FP16 : P36_RPC_DTYPE_FP32;
    bh.flags = ((n_tok > 1u || positions != NULL) ? P36_RPC_F_PREFILL : 0u) | (mode == Q4S_MODE_VERIFY ? P36_RPC_F_VERIFY : 0u);
    const p36_rpc_row_desc rd = { 0u, pos0 };
    memcpy(Q->m1 + off, &bh, sizeof(bh)); off += sizeof(bh);
    memcpy(Q->m1 + off, &rd, sizeof(rd)); off += sizeof(rd);
    const size_t rb_f32 = (size_t)n_tok * QS_EMBD * sizeof(float);
    if (off + rb_f32 > Q->m1_cap) { fprintf(stderr, "p36 qpool: frame of %u rows does not fit\n", n_tok); return 0; }
    s->mtp_draft_valid = false;
    s->spec_bonus_valid = false;
    if (!q4s_forward_ex(s, rt, tokens, embeddings, positions, n_tok, pos0, 0u, Q->cut[0], NULL,
                        (float *)(void *)(Q->m1 + off), mode, NULL)) {
        fprintf(stderr, "p36 qpool: local layers [0,%u) failed at position %u\n", Q->cut[0], pos0);
        if (mode == Q4S_MODE_VERIFY) (void)p36_vulkan_spec_frontier_restore_range(rt, 0u, Q->cut[0]);
        return 0;
    }
    if (f16) p36_rpc_f32_to_f16_clamped_buf(Q->m1 + off, (const float *)(const void *)(Q->m1 + off), (size_t)n_tok * QS_EMBD);
    const size_t rb = f16 ? (size_t)n_tok * QS_EMBD * sizeof(uint16_t) : rb_f32;
    if (mode == Q4S_MODE_VERIFY) {   /* as p36_qwen4_stage_prefill_f VERIFY: p36_qwen4_stage_commit pushes the accepted rows */
        s->spec_tail_valid = true;
        s->spec_tail_start = pos0;
        s->spec_tail_commit = 0;
    }
    return off + rb;
}

/* Push a ring entry, then send the frame in Q->m1 to the first worker. */
static bool q4p_push_send(q4p_pool *Q, const q4p_ent *tmpl, const int *tokens, const qs_pos3_hdr *p3,
                          const uint32_t *positions, size_t frame_len) {
    uint32_t *mpos_copy = NULL;
    if (Q->nw == 2 && (tmpl->lflags & QS_F_POS3) && p3 && p3->has_mpos && positions && tmpl->n_tok) {
        const size_t mb = (size_t)tmpl->n_tok * 3u * sizeof(uint32_t);
        mpos_copy = (uint32_t *)malloc(mb);
        if (!mpos_copy) { fprintf(stderr, "p36 qpool: out of memory copying vision positions for relay\n"); return false; }
        memcpy(mpos_copy, positions, mb);
    }
    pthread_mutex_lock(&Q->mu);
    while (Q->tail - Q->head >= Q4P_RING && !Q->broken) pthread_cond_wait(&Q->cv, &Q->mu);
    if (Q->broken) { pthread_mutex_unlock(&Q->mu); free(mpos_copy); return false; }
    q4p_ent *en = &Q->ring[Q->tail % Q4P_RING];
    free(en->mpos);
    en->mpos = NULL;
    en->slot = tmpl->slot; en->pos0 = tmpl->pos0; en->n_tok = tmpl->n_tok; en->lflags = tmpl->lflags;
    en->rk = tmpl->rk; en->sess = tmpl->sess; en->rsess = tmpl->rsess; en->extra = tmpl->extra; en->extra_len = tmpl->extra_len;
    en->rjson = tmpl->rjson;
    en->lg_dst = tmpl->lg_dst;
    en->nb = 0;   /* a STEP entry (pool batch entries go through q4p_push_send_batch) */
    en->st = Q->nw == 1 ? Q4P_ST_LAST : Q4P_ST_A;
    if (Q->nw == 2) {
        memcpy(en->toks, tokens, (size_t)tmpl->n_tok * 4u);
        if ((tmpl->lflags & QS_F_POS3) && p3) { en->pos3 = *p3; en->mpos = mpos_copy; mpos_copy = NULL; }
        Q->n_a++;
    }
    Q->tail++;
    pthread_cond_broadcast(&Q->cv);
    pthread_mutex_unlock(&Q->mu);
    free(mpos_copy);
    if (tmpl->n_tok > 1u && frame_len >= 65536u && Q->tx_alive) {
        q4p_tx_flush(Q);
        if (q4p_is_broken(Q)) return false;
        pthread_mutex_lock(&Q->tx_mu);
        Q->tx_ptr = Q->m1;
        Q->tx_len = frame_len;
        Q->tx_dl = q4p_dl_for(Q, tmpl->n_tok);
        Q->tx_slot = tmpl->slot;
        Q->tx_pos0 = tmpl->pos0;
        Q->tx_busy = true;
        Q->tx_cur ^= 1;
        Q->m1 = Q->m1_buf[Q->tx_cur];
        pthread_cond_signal(&Q->tx_cv);
        pthread_mutex_unlock(&Q->tx_mu);
        return true;
    }
    int r = q4p_send(Q, Q->fd[0], QS_STEP, Q->m1, frame_len, q4p_dl_for(Q, tmpl->n_tok), false);
    if (r != 0) {
        char why[200];
        snprintf(why, sizeof(why), "%s send at slot %u position %u: %s", q4p_who(Q, 0), tmpl->slot, tmpl->pos0, p36_rpc_strerror(r));
        if (r != P36_RPC_E_CANCELLED) q4p_set_broken(Q, why);
        return false;
    }
    return true;
}

/* Does a plain step of s fill the MTP KV on the last stage? (an MTP-on request, or --qpool-mtp-fill always) */
static bool q4p_row_fill(const q4p_pool *Q, const p36_session *s) { return s->q4p_mtp || Q->mtp_fill == 2; }

/* One step of one session through every stage. need_head: the last stage computes the logits of the last row, and
 * samples them when the session is armed (p36_pool_sample_arm). With --parity the rows come back instead
 * (QS_F_LOGITS_OUT) and *sample_after asks the caller for a sample-only step. cont: a continuous decode step. */
static bool q4p_step_ex(q4p_pool *Q, p36_session *s, const int *tokens, const float *embeddings,
                        const uint32_t *positions, uint32_t n_tok, uint32_t pos0, bool need_head,
                        bool prio, bool cont, bool *sample_after) {
    const uint32_t slot = (uint32_t)s->q4p_slot;
    const bool pos3 = s->vision_state;
    if (pos3 && !q4p_pos3_ok(Q)) {
        fprintf(stderr, "p36 qpool: vision with --qpool requires worker(s) reporting QS_CAP_POS3 (rebuild p36-stage)\n");
        return false;
    }
    const bool f16 = q4p_fp16_ok(Q);
    q4p_ent t;
    memset(&t, 0, sizeof(t));
    t.slot = slot; t.pos0 = pos0; t.n_tok = n_tok;
    t.lflags = (prio ? QS_F_PRIO : 0u) | (pos3 ? QS_F_POS3 : 0u) | (f16 ? QS_F_HIDDEN_F16 : 0u);
    t.rk = Q4P_R_ACK;
    t.sess = cont ? s : NULL;
    bool armed = false;
    if (sample_after) *sample_after = false;
    if (need_head) {
        if (Q->parity && !cont) {
            t.lflags |= QS_F_LOGITS_OUT; t.rk = Q4P_R_ROWS; t.lg_dst = Q->lg;
            if (sample_after) *sample_after = s->q4p_armed;
        } else if (s->q4p_armed) {
            t.lflags |= QS_F_SAMPLE; t.rk = Q4P_R_SAMPLE; t.rsess = s; t.extra = s->q4p_extra; t.extra_len = s->q4p_extra_len;
            t.rjson = s->q4p_json;
            armed = true;
        } else {
            t.lflags |= QS_F_LOGITS;
        }
    }
    /* an MTP-on request (or --qpool-mtp-fill always) fills the MTP KV on the last stage, image rows too */
    const bool fill = q4p_row_fill(Q, s);
    if (fill) t.lflags |= QS_F_MTP_FILL;
    const uint32_t first = Q->nw == 1 ? t.lflags : (QS_F_NEED_HIDDEN | (prio ? QS_F_PRIO : 0u) | (pos3 ? QS_F_POS3 : 0u) | (f16 ? QS_F_HIDDEN_F16 : 0u));
    qs_pos3_hdr p3;
    memset(&p3, 0, sizeof(p3));
    const size_t fl = q4p_local_frame(Q, s, tokens, embeddings, positions, n_tok, pos0, first,
                                      Q->nw == 1 ? t.extra : NULL, Q->nw == 1 ? t.extra_len : 0u,
                                      Q4S_MODE_NORMAL, &p3);
    if (!fl) return false;
    pthread_mutex_lock(&Q->mu);
    if (pos0 == 0u) {   /* a slot restart at position 0 drops these on the worker (a new session: no snapshot slots either) */
        Q->bias_known[slot] = false;
        Q->mtp_end[slot] = 0u;
        q4p_clear_slot_snaps(Q, slot);
    }
    Q->mtp_end[slot] = qs_mtp_kv_advance(Q->mtp_end[slot], pos0, n_tok, fill);
    if (armed) {
        qs_sample_req rq;
        memcpy(&rq, s->q4p_extra, sizeof(rq));
        s->q4p_armed = false;
        s->q4p_res_valid = false;
        if (rq.flags & QS_SF_BIAS_SET) { Q->bias_hash[slot] = s->q4p_bias_hash; Q->bias_known[slot] = true; }
    }
    Q->logits_pos[slot] = need_head ? pos0 + n_tok : UINT32_MAX;
    pthread_mutex_unlock(&Q->mu);
    const bool pushed = q4p_push_send(Q, &t, tokens, pos3 ? &p3 : NULL, positions, fl);
    if (pushed) {
        if (n_tok > 1u || positions != NULL) {
            __atomic_fetch_add(&Q->prefill_chunks, 1u, __ATOMIC_RELAXED);
            __atomic_fetch_add(&Q->prefill_tokens, n_tok, __ATOMIC_RELAXED);
        } else if (n_tok == 1u) {
            __atomic_fetch_add(&Q->decode_steps, 1u, __ATOMIC_RELAXED);
        }
    }
    return pushed;
}

static bool q4p_step(q4p_pool *Q, p36_session *s, const int *tokens, uint32_t n_tok, uint32_t pos0, bool need_head,
                     bool prio, bool cont, bool *sample_after) {
    return q4p_step_ex(Q, s, tokens, NULL, NULL, n_tok, pos0, need_head, prio, cont, sample_after);
}

/* A sample-only step (n_tok 0) straight to the last stage, on the logits it holds for the session's position. Pushes and
 * sends; *idx = its ring index. The caller waits. 0 = sent, -1 = failed (err set). */
static int q4p_send_sample_only(q4p_pool *Q, p36_session *s, uint32_t *idx, char *err, size_t errlen, bool draft) {
    const uint32_t slot = (uint32_t)s->q4p_slot, pos = (uint32_t)s->checkpoint.len;
    qs_sample_req r;
    memcpy(&r, s->q4p_extra, sizeof(r));
    /* draft: the last stage also drafts for the sampled token; s->q4p_extra ends with the qs_spec_req */
    const qs_step h = { slot, pos, 0u, QS_F_SAMPLE | QS_F_PRIO | (draft ? QS_F_DRAFT : 0u) };
    memcpy(Q->ms, &h, sizeof(h));
    memcpy(Q->ms + sizeof(h), s->q4p_extra, s->q4p_extra_len);
    pthread_mutex_lock(&Q->wl_mu);   /* with two workers the relay writes the last stage's fd too */
    pthread_mutex_lock(&Q->mu);
    while (Q->tail - Q->head >= Q4P_RING && !Q->broken) pthread_cond_wait(&Q->cv, &Q->mu);
    if (Q->broken) {
        pthread_mutex_unlock(&Q->mu);
        pthread_mutex_unlock(&Q->wl_mu);
        if (err && errlen) snprintf(err, errlen, "pool broken");
        return -1;
    }
    q4p_ent *en = &Q->ring[Q->tail % Q4P_RING];
    free(en->mpos);
    memset(en, 0, offsetof(q4p_ent, toks));
    en->slot = slot; en->pos0 = pos; en->n_tok = 0u; en->lflags = h.flags; en->st = Q4P_ST_LAST;
    en->rk = draft ? Q4P_R_SPEC : Q4P_R_SAMPLE; en->rsess = s;
    en->rjson = !draft && (r.flags & QS_SF_JSON) != 0u;
    *idx = Q->tail;
    s->q4p_res_valid = false;
    if (draft) Q->spec_valid[slot] = false;
    s->q4p_armed = false;
    Q->tail++;
    if (r.flags & QS_SF_BIAS_SET) { Q->bias_hash[slot] = s->q4p_bias_hash; Q->bias_known[slot] = true; }
    pthread_cond_broadcast(&Q->cv);
    pthread_mutex_unlock(&Q->mu);
    int sr = q4p_send(Q, Q->fd[Q->nw - 1], QS_STEP, Q->ms, sizeof(h) + s->q4p_extra_len, q4p_dl_dec(Q), false);
    pthread_mutex_unlock(&Q->wl_mu);
    if (sr != 0) {
        char why[200];
        snprintf(why, sizeof(why), "%s sample send at slot %u position %u: %s", q4p_who(Q, Q->nw - 1), slot, pos, p36_rpc_strerror(sr));
        if (sr != P36_RPC_E_CANCELLED) q4p_set_broken(Q, why);
        if (err && errlen) snprintf(err, errlen, "%s", why);
        return -1;
    }
    return 0;
}

/* CREATE or FREE on every worker: all sends first, then every reply. 0, -2 (a worker refused or the config hash differs:
 * soft, this slot only) or -1 (broken). want_hash: CREATE only. */
static int q4p_ctrl_all(q4p_pool *Q, uint32_t type, const void *payload, size_t plen, uint64_t want_hash) {
    for (int k = 0; k < Q->nw; k++) {
        if (q4p_send(Q, Q->fd[k], type, payload, plen, Q->dl_ctrl, false) != 0) {
            q4p_set_broken(Q, type == QS_CREATE ? "CREATE send failed" : "FREE send failed");
            return -1;
        }
    }
    int rc = 0;
    for (int k = 0; k < Q->nw; k++) {
        uint32_t t = 0;
        size_t len = 0;
        uint8_t buf[512];
        int r = q4p_recv(Q, Q->fd[k], Q->dl_ctrl, &t, buf, sizeof(buf), &len, false);
        char why[256];
        if (r != 0) {
            snprintf(why, sizeof(why), "%s %s reply: %s", q4p_who(Q, k), type == QS_CREATE ? "CREATE" : "FREE", p36_rpc_strerror(r));
            q4p_set_broken(Q, why);
            return -1;
        }
        if (t == P36_RPC_MSG_ERROR) {   /* the worker exits after an ERROR on CREATE/FREE */
            q4p_err_frame(why, sizeof(why), q4p_who(Q, k), buf, len);
            q4p_set_broken(Q, why);
            return -1;
        }
        if (type == QS_CREATE) {
            qs_create_res cr;
            if (t != P36_RPC_MSG_RESULT || len != sizeof(cr)) { q4p_set_broken(Q, "bad CREATE reply"); return -1; }
            memcpy(&cr, buf, sizeof(cr));
            if (cr.status != 0) {
                fprintf(stderr, "p36 qpool: %s cannot create the slot (status %d: no room for another session)\n", q4p_who(Q, k), (int)cr.status);
                rc = -2;
            } else if (cr.config_hash != want_hash) {
                fprintf(stderr, "p36 qpool: config hash of %s %016llx != %016llx here (KV types, GDN state, QSA blocks, ctx, prefill cap, "
                                "quality, SSD streaming must match on every stage): slot refused\n",
                        q4p_who(Q, k), (unsigned long long)cr.config_hash, (unsigned long long)want_hash);
                rc = -2;
            } else {
                __atomic_store_n(&Q->w_caps[k], cr.pad, __ATOMIC_RELEASE);
                if (k == Q->nw - 1) Q->caps = cr.pad;   /* capability bits of the last stage (0 from an older worker = no MTP) */
            }
        } else if (t != P36_RPC_MSG_RESULT || len != 4u) { q4p_set_broken(Q, "bad FREE reply"); return -1; }
    }
    return rc;
}

static int q4p_create_slot(q4p_pool *Q, uint32_t slot) {
    const qs_create c = { slot, Q->slot_ctx[slot] };
    Q->bias_known[slot] = false;
    Q->logits_pos[slot] = UINT32_MAX;
    Q->remote_len[slot] = 0u;
    Q->mtp_end[slot] = 0u;
    q4p_clear_slot_snaps(Q, slot);
    int rc = q4p_ctrl_all(Q, QS_CREATE, &c, sizeof(c), Q->slot_hash[slot]);
    if (rc == -2 && q4p_ctrl_all(Q, QS_FREE, &slot, sizeof(slot), 0) == -1) return -1;   /* free it where it worked */
    return rc;
}

/* One reconnect when broken and nothing is in flight. Re-creates every registered slot at position 0. */
static bool q4p_try_reconnect(q4p_pool *Q) {
    const double now = q4p_now_ms();
    if (Q->cont_n || now - Q->last_reconnect_ms < 10000.0) return false;
    Q->last_reconnect_ms = now;
    fprintf(stderr, "p36 qpool: pool broken, trying one reconnect\n");
    q4p_stop_relay(Q);
    for (int k = 0; k < Q->nw; k++) { if (Q->fd[k] >= 0) close(Q->fd[k]); Q->fd[k] = -1; }
    pthread_mutex_lock(&Q->mu);
    for (uint32_t i = 0; i < Q4P_RING; i++) { free(Q->ring[i].mpos); Q->ring[i].mpos = NULL; }
    Q->head = Q->tail = Q->n_a = 0u;
    Q->w_caps[0] = Q->w_caps[1] = 0u;
    Q->snap_open = 0u;
    Q->snap_ok = false;   /* a new worker process: the first snapshot proves snapshot support on it again (synchronous) */
    Q->snap_slots = P36_Q4_SNAP_SLOTS;
    Q->relay_busy = false;
    Q->cont_n = Q->park_n = Q->park_head = 0u;
    for (uint32_t i = 0; i < QS_MAX_SLOTS; i++) Q->cont_sess[i] = NULL;
    pthread_mutex_unlock(&Q->mu);
    if (!q4p_connect_all(Q, NULL)) return false;
    __atomic_store_n(&Q->broken, 0, __ATOMIC_RELEASE);
    pthread_mutex_lock(&Q->mu);
    Q->last_err[0] = '\0';
    Q->reconnects++;
    pthread_mutex_unlock(&Q->mu);
    if (!q4p_start_relay(Q)) { q4p_set_broken(Q, "relay thread"); return false; }
    for (uint32_t i = 0; i < QS_MAX_SLOTS; i++) {
        if (!Q->used[i]) continue;
        int rc = q4p_create_slot(Q, i);
        if (rc == -1) return false;
        if (rc == -2) Q->used[i] = false;   /* that session's next call fails */
    }
    fprintf(stderr, "p36 qpool: reconnected\n");
    return true;
}

/* ---- session registration (core_17 session create, core_18 session free) ---- */

static bool q4pool_register(p36_engine *e, p36_session *s) {
    q4p_pool *Q = q4p_of(e);
    if (!Q) return true;
    s->q4p_slot = -1;
    bool ok = false;
    int slot = -1;
    pthread_mutex_lock(&Q->op_mu);
    if (Q->cont_n) { fprintf(stderr, "p36 qpool: session create while decode steps are in flight: refused\n"); goto out; }
    if (q4p_is_broken(Q) && !q4p_try_reconnect(Q)) goto out;
    for (uint32_t i = 0; i < QS_MAX_SLOTS; i++) if (!Q->used[i]) { slot = (int)i; break; }
    if (slot < 0 || !q4p_quiesce(Q)) goto out;
    Q->slot_ctx[slot] = (uint32_t)s->ctx_size;
    Q->slot_hash[slot] = p36_qwen4_stage_config_hash(s);
    if (q4p_create_slot(Q, (uint32_t)slot) != 0) goto out;
    Q->used[slot] = true;
    s->q4p_slot = slot;
    ok = true;
out:
    pthread_mutex_unlock(&Q->op_mu);
    return ok;
}

static void q4pool_unregister(p36_engine *e, p36_session *s) {
    q4p_pool *Q = q4p_of(e);
    if (!Q || s->q4p_slot < 0 || (uint32_t)s->q4p_slot >= QS_MAX_SLOTS) return;
    pthread_mutex_lock(&Q->op_mu);
    const uint32_t slot = (uint32_t)s->q4p_slot;
    if (Q->used[slot] && !q4p_is_broken(Q) && !Q->cont_n && !Q->cont_sess[slot] && q4p_quiesce(Q))
        (void)q4p_ctrl_all(Q, QS_FREE, &slot, sizeof(slot), 0);   /* -1 marks the pool broken; FREE has no soft error */
    Q->used[slot] = false;   /* freed here in every case; a closed connection frees every worker slot */
    Q->remote_len[slot] = 0u;
    Q->logits_pos[slot] = UINT32_MAX;
    q4p_clear_slot_snaps(Q, slot);   /* a snapshot reply still in flight for this slot is dropped */
    if (Q->cont_sess[slot] == s) Q->cont_sess[slot] = NULL;
    s->q4p_slot = -1;
    pthread_mutex_unlock(&Q->op_mu);
}

/* ---- snapshot / rollback / save / load on every stage (frames 37..40, p36_qstage_proto.h) ----
 *
 * Every call here holds op_mu and runs on a quiesced pool (empty ring, idle relay): the control replies are plain RESULT
 * frames, not STEP echoes, so no STEP may be in flight. S1's own layers [0,c1) use the same stage calls locally.
 * Exception: with one worker, a SNAPSHOT is an ordered pipeline op (q4pool_snapshot), its status comes back
 * through the pump. Rollback, save and load still quiesce first.
 *
 * Snapshots (GPU, 2 per slot and stage): taken ONCE per prompt, before the prefill chunk that starts on the last grid
 * point (a multiple of the prefill cap, > 0) before the prompt end (the server names the end of a sliced prompt,
 * p36_session_set_prefill_end). P36_QPOOL_SNAP=legacy restores the old rule (every call that computes logits, i.e.
 * every server slice, behind a full drain. It cost 17-37% prefill). On the grid, a resume from the
 * snapshot runs the same chunk rows as a prefill from position 0, so the result is bitwise the single-node one.
 * A request whose prompt leaves the slot's tokens (p36_session_sync, p36_session_rewind, the server's sliced prefill)
 * calls p36_pool_rewind: every stage rolls back to the newest snapshot inside the common prefix, then the prefill
 * continues from there. Without a usable snapshot the old path runs: a restart at position 0.
 *
 * Save / load (p36_session_save_payload / _load_payload on a pool session, so the server's --kv-disk-dir works): the
 * payload holds S1's record and a key; every worker writes its own record under that key to its --ckpt-dir. */

static uint64_t q4p_mix64(uint64_t x) {   /* splitmix64 finalizer */
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

/* A snapshot control frame to every worker: every send, then every reply (exactly rep_len bytes each) into rep + k*rep_len.
 * 0 = every worker answered (each reply starts with its int32 status), -1 = broken (the pool is marked broken),
 * -2 = a worker refused the frame type (that worker has no snapshot frames: they are turned off for the pool, it keeps serving). */
static int q4p_snap_all(q4p_pool *Q, uint32_t type, const void *payload, size_t plen, uint8_t *rep, size_t rep_len, int dl) {
    static const char *const nm[] = { "SNAPSHOT", "ROLLBACK", "SAVE_STAGE", "LOAD_STAGE" };
    const char *name = type >= QS_SNAPSHOT && type <= QS_LOAD_STAGE ? nm[type - QS_SNAPSHOT] : "SNAPSHOT_CTL";
    char why[256];
    for (int k = 0; k < Q->nw; k++) {
        int r = q4p_send(Q, Q->fd[k], type, payload, plen, dl, false);
        if (r != 0) {
            snprintf(why, sizeof(why), "%s %s send: %s", q4p_who(Q, k), name, p36_rpc_strerror(r));
            q4p_set_broken(Q, why);
            return -1;
        }
    }
    int rc = 0;
    for (int k = 0; k < Q->nw; k++) {
        uint32_t t = 0;
        size_t len = 0;
        uint8_t buf[512];
        int r = q4p_recv(Q, Q->fd[k], dl, &t, buf, sizeof(buf), &len, false);
        if (r != 0) {
            snprintf(why, sizeof(why), "%s %s reply: %s", q4p_who(Q, k), name, p36_rpc_strerror(r));
            q4p_set_broken(Q, why);
            return -1;
        }
        if (t == P36_RPC_MSG_ERROR) {   /* a worker without snapshot frames refuses ids 37..40 and keeps serving */
            q4p_err_frame(why, sizeof(why), q4p_who(Q, k), buf, len);
            if (!Q->snap_off) fprintf(stderr, "p36 qpool: %s refused %s (%s): snapshot, rollback and save/load are off for this pool\n",
                                     q4p_who(Q, k), name, why);
            Q->snap_off = true;
            rc = -2;
            continue;
        }
        if (t != P36_RPC_MSG_RESULT || len != rep_len) {
            snprintf(why, sizeof(why), "%s %s reply type %u of %zu bytes, expected %zu", q4p_who(Q, k), name, t, len, rep_len);
            q4p_set_broken(Q, why);
            return -1;
        }
        memcpy(rep + (size_t)k * rep_len, buf, rep_len);
    }
    return rc;
}

/* First non-zero worker status of the replies, 0 if all are 0. */
static int32_t q4p_snap_status(const q4p_pool *Q, const uint8_t *rep, size_t rep_len, int *who) {
    for (int k = 0; k < Q->nw; k++) {
        int32_t st;
        memcpy(&st, rep + (size_t)k * rep_len, sizeof(st));
        if (st != 0) { if (who) *who = k; return st; }
    }
    return 0;
}

/* P36_SNAP_PROF: one log line per snapshot (mode, ring entries open, drain, local copy and wire times). */
static void q4p_snap_prof(const q4p_pool *Q, uint32_t slot, uint32_t id, uint32_t pos, const char *mode, uint32_t ring_open,
                          double quiesce_ms, double local_ms, double wire_ms, bool done) {
    if (!Q->snap_prof) return;
    struct timespec rt;
    clock_gettime(CLOCK_REALTIME, &rt);
    if (done)
        fprintf(stderr, "p36 qpool: slot %u snapshot %u at %u on every stage [snapprof t=%.3f mode=%s ring_open=%u quiesce_ms=%.2f "
                        "local_ms=%.2f wire_ms=%.2f]\n", slot, id, pos, (double)rt.tv_sec + rt.tv_nsec / 1e9, mode, ring_open,
                quiesce_ms, local_ms, wire_ms);
    else
        fprintf(stderr, "p36 qpool: slot %u sends snapshot id %u for %u [snapprof t=%.3f mode=%s ring_open=%u quiesce_ms=0 local_ms=%.2f "
                        "send_ms=%.2f]\n", slot, id, pos, (double)rt.tv_sec + rt.tv_nsec / 1e9, mode, ring_open, local_ms, wire_ms);
}

/* SNAPSHOT slot snap_id of every stage at the session position. 0, or -errno (the slot's mirror is cleared first, so a
 * failure on any stage leaves no half snapshot in use).
 * Ordered (one worker, after one synchronous snapshot proved snapshot support on it, not P36_QPOOL_SNAP=legacy): no pipeline drain.
 * S1 copies its layers now (its forward of every chunk before pos is complete: the boundary rows were read back), then the
 * SNAPSHOT frame goes down the worker's socket behind the chunks in flight. The worker serves frames of one connection in
 * order (a non-STEP frame is a barrier in qs_pick), so it copies its layers after the chunk that ends at pos and before
 * the next one. The int32 status comes back through the pump (Q4P_R_SNAP); the mirror snap_pos is set only then.
 * Every reader of snap_pos as a rollback target (rollback, save, load) quiesces first, so it sees every status. */
static int q4pool_snapshot_ex(q4p_pool *Q, p36_session *s, uint32_t snap_id, bool pinned) {
    if (Q->snap_off || !Q->snap_on) return -ENOTSUP;
    if (snap_id >= Q->snap_slots || s->q4p_slot < 0) return -EINVAL;
    const uint32_t slot = (uint32_t)s->q4p_slot, pos = (uint32_t)s->checkpoint.len;
    char err[256];
    Q->snap_pos[slot][snap_id] = UINT32_MAX;
    Q->snap_pinned[slot][snap_id] = pinned;
    Q->snap_seq[slot][snap_id] = ++Q->snap_seq_ctr;
    Q->snap_ep[slot][snap_id]++;
    if (pos == 0u || pos != Q->remote_len[slot]) return -ESTALE;
    const bool ordered = Q->nw == 1 && Q->snap_ok && !Q->snap_legacy;
    pthread_mutex_lock(&Q->mu);
    const uint32_t ring_open = Q->tail - Q->head;
    /* card #280: the mirror advances when a step is sent, and the worker runs the SNAPSHOT after every step sent before
     * it, so this is the worker's watermark at its snapshot */
    Q->snap_mtp[slot][snap_id] = Q->mtp_end[slot];
    pthread_mutex_unlock(&Q->mu);
    const double t0 = q4p_now_ms();
    if (!ordered && !q4p_quiesce(Q)) return -EIO;
    const double t1 = q4p_now_ms();
    int rc = p36_qwen4_stage_snapshot(s->engine, s, 0u, Q->cut[0], snap_id, pos, err, sizeof(err));
    const double t2 = q4p_now_ms();
    if (rc != 0) { fprintf(stderr, "p36 qpool: local snapshot at %u: %s\n", pos, err); return rc; }
    const qs_snap q = { slot, snap_id, pos, 0u };
    if (ordered) {
        /* Drain with op_mu held so we never deadlock in pthread_cond_wait on a full ring. */
        if (!q4p_drain_ex(Q, Q4P_RING - 1u, true)) return -EIO;
        pthread_mutex_lock(&Q->mu);
        if (Q->broken || Q->tail - Q->head >= Q4P_RING) { pthread_mutex_unlock(&Q->mu); return -EIO; }
        q4p_ent *en = &Q->ring[Q->tail % Q4P_RING];
        free(en->mpos);
        memset(en, 0, offsetof(q4p_ent, toks));
        en->slot = slot; en->pos0 = pos; en->n_tok = 0u; en->st = Q4P_ST_LAST; en->rk = Q4P_R_SNAP;
        en->snap_id = snap_id; en->snap_ep = Q->snap_ep[slot][snap_id]; en->snap_t = t2;
        Q->snap_open++;
        Q->tail++;
        pthread_cond_broadcast(&Q->cv);
        pthread_mutex_unlock(&Q->mu);
        const int r = q4p_send(Q, Q->fd[0], QS_SNAPSHOT, &q, sizeof(q), Q->dl_ctrl, false);
        if (r != 0) {
            char why[200];
            snprintf(why, sizeof(why), "%s SNAPSHOT send: %s", q4p_who(Q, 0), p36_rpc_strerror(r));
            if (r != P36_RPC_E_CANCELLED) q4p_set_broken(Q, why);
            return -EIO;
        }
        q4p_snap_prof(Q, slot, snap_id, pos, "ordered", ring_open, 0.0, t2 - t1, q4p_now_ms() - t2, false);
        return 0;
    }
    uint8_t rep[2 * sizeof(int32_t)];
    int r = q4p_snap_all(Q, QS_SNAPSHOT, &q, sizeof(q), rep, sizeof(int32_t), Q->dl_ctrl);
    if (r != 0) return r == -2 ? -ENOTSUP : -EIO;
    int who = 0;
    const int32_t st = q4p_snap_status(Q, rep, sizeof(int32_t), &who);
    if (st != 0) {
        if (st == -EINVAL && snap_id >= 2u && Q->snap_slots > 2u) {
            q4p_cap_legacy_snaps(Q);
            fprintf(stderr, "p36 qpool: %s rejected snap_id %u (-EINVAL), capping snap_slots to 2\n",
                    q4p_who(Q, who), snap_id);
        } else {
            fprintf(stderr, "p36 qpool: %s snapshot at %u: %d\n", q4p_who(Q, who), pos, (int)st);
        }
        return st;
    }
    Q->snap_pos[slot][snap_id] = pos;
    Q->snap_ok = true;
    q4p_snap_prof(Q, slot, snap_id, pos, "drain", ring_open, t1 - t0, t2 - t1, q4p_now_ms() - t2, true);
    return 0;
}

static int q4pool_snapshot(q4p_pool *Q, p36_session *s, uint32_t snap_id) {
    return q4pool_snapshot_ex(Q, s, snap_id, false);
}

/* ROLLBACK every stage to snapshot snap_id. 0 = the session and every worker stand at that position. -ESTALE etc. =
 * refused before anything moved (the session is unchanged). -EIO = S1 moved but a worker did not: the session is
 * invalidated (empty), so the next forward restarts every stage at position 0. */
static int q4pool_rollback(q4p_pool *Q, p36_session *s, uint32_t snap_id) {
    if (Q->snap_off) return -ENOTSUP;
    if (snap_id >= Q->snap_slots || s->q4p_slot < 0) return -EINVAL;
    const uint32_t slot = (uint32_t)s->q4p_slot, pos = Q->snap_pos[slot][snap_id];
    char err[256];
    if (pos == UINT32_MAX || pos == 0u) return -ESTALE;
    if (!q4p_quiesce(Q)) return -EIO;
    int rc = p36_qwen4_stage_rollback(s->engine, s, 0u, Q->cut[0], snap_id, pos, err, sizeof(err));
    if (rc != 0) {   /* the prefix changed or the runtime was reset since: this snapshot is gone on S1 */
        fprintf(stderr, "p36 qpool: local rollback of slot %u to %u refused: %s\n", slot, pos, err);
        Q->snap_pos[slot][snap_id] = UINT32_MAX;
        Q->snap_pinned[slot][snap_id] = false;
        Q->snap_seq[slot][snap_id] = 0u;
        Q->snap_ep[slot][snap_id]++;
        if (!s->checkpoint_valid) return -EIO;   /* a failed copy invalidated the session */
        return rc;
    }
    const qs_snap q = { slot, snap_id, pos, 0u };
    uint8_t rep[2 * sizeof(int32_t)];
    int r = q4p_snap_all(Q, QS_ROLLBACK, &q, sizeof(q), rep, sizeof(int32_t), Q->dl_ctrl);
    int who = 0;
    const int32_t st = r == 0 ? q4p_snap_status(Q, rep, sizeof(int32_t), &who) : -EIO;
    if (r != 0 || st != 0) {
        if (r == 0) fprintf(stderr, "p36 qpool: %s rollback of slot %u to %u: %d, the slot restarts at position 0\n",
                            q4p_who(Q, who), slot, pos, (int)st);
        q4p_clear_slot_snaps(Q, slot);
        p36_session_invalidate(s);
        return -EIO;
    }
    for (uint32_t k = 0; k < P36_Q4_SNAP_SLOTS; k++) {
        if (Q->snap_pos[slot][k] != UINT32_MAX && Q->snap_pos[slot][k] > pos) {
            Q->snap_pos[slot][k] = UINT32_MAX;
            Q->snap_pinned[slot][k] = false;
            Q->snap_seq[slot][k] = 0u;
            Q->snap_ep[slot][k]++;
        }
    }
    Q->remote_len[slot] = pos;
    Q->logits_pos[slot] = UINT32_MAX;
    Q->mtp_end[slot] = qs_mtp_kv_after_rollback(Q->mtp_end[slot], Q->snap_mtp[slot][snap_id], pos);   /* card #280: = worker */
    s->logits_stale = false;   /* S1 holds no logits; the pool's own mirror is logits_pos */
    s->q4p_pref_valid = false;
    s->q4p_logits_deferred = false;
    if (getenv("P36_SNAP_PROF")) fprintf(stderr, "p36 qpool: slot %u rolled back to %u (snapshot %u) on every stage\n", slot, pos, snap_id);
    return 0;
}

static bool q4p_slot_snap_inflight(q4p_pool *Q, uint32_t slot, uint32_t snap_id) {
    for (uint32_t i = Q->head; i != Q->tail; i++) {
        const q4p_ent *en = &Q->ring[i % Q4P_RING];
        if (en->st == Q4P_ST_LAST && en->rk == Q4P_R_SNAP && en->slot == slot &&
            en->snap_id == snap_id && en->snap_ep == Q->snap_ep[slot][snap_id])
            return true;
    }
    return false;
}

static bool q4p_slot_has_snap(q4p_pool *Q, uint32_t slot, uint32_t pos, uint32_t *slot_out) {
    bool found = false;
    pthread_mutex_lock(&Q->mu);
    for (uint32_t k = 0; k < Q->snap_slots; k++) {
        if (Q->snap_pos[slot][k] == pos) {
            if (slot_out) *slot_out = k;
            found = true;
            break;
        }
    }
    if (!found) {
        for (uint32_t i = Q->head; i != Q->tail; i++) {
            const q4p_ent *en = &Q->ring[i % Q4P_RING];
            if (en->st == Q4P_ST_LAST && en->rk == Q4P_R_SNAP && en->slot == slot &&
                en->pos0 == pos && en->snap_ep == Q->snap_ep[slot][en->snap_id]) {
                if (slot_out) *slot_out = en->snap_id;
                found = true;
                break;
            }
        }
    }
    pthread_mutex_unlock(&Q->mu);
    return found;
}

static bool q4p_slot_has_snap_near(q4p_pool *Q, uint32_t slot, uint32_t pos, uint32_t min_delta) {
    bool found = false;
    pthread_mutex_lock(&Q->mu);
    for (uint32_t k = 0; k < Q->snap_slots; k++) {
        const uint32_t p = Q->snap_pos[slot][k];
        if (p != UINT32_MAX && p <= pos && pos - p < min_delta) { found = true; break; }
    }
    if (!found) {
        for (uint32_t i = Q->head; i != Q->tail; i++) {
            const q4p_ent *en = &Q->ring[i % Q4P_RING];
            if (en->st == Q4P_ST_LAST && en->rk == Q4P_R_SNAP && en->slot == slot &&
                en->pos0 <= pos && pos - en->pos0 < min_delta && en->snap_ep == Q->snap_ep[slot][en->snap_id]) {
                found = true;
                break;
            }
        }
    }
    pthread_mutex_unlock(&Q->mu);
    return found;
}

/* Pick the best non-pinned slot in 1..Q->snap_slots-1 (never overwriting pinned slot 0). */
static uint32_t q4p_pick_ring_snap_slot(q4p_pool *Q, uint32_t slot, uint32_t pos) {
    const uint32_t n = Q->snap_slots > 1u ? Q->snap_slots : 1u;
    if (n <= 1u) return 0u;
    pthread_mutex_lock(&Q->mu);
    uint32_t pick = 1u;
    bool have = false;
    for (uint32_t k = 1u; k < n; k++) {
        if (Q->snap_pinned[slot][k]) continue;
        if (Q->snap_pos[slot][k] == UINT32_MAX && !q4p_slot_snap_inflight(Q, slot, k)) {
            pick = k;
            have = true;
            break;
        }
    }
    if (!have) {
        for (uint32_t k = 1u; k < n; k++) {
            if (Q->snap_pinned[slot][k]) continue;
            if (Q->snap_pos[slot][k] != UINT32_MAX && Q->snap_pos[slot][k] > pos) {
                if (!have || Q->snap_seq[slot][k] < Q->snap_seq[slot][pick]) { pick = k; have = true; }
            }
        }
    }
    if (!have) {
        for (uint32_t k = 1u; k < n; k++) {
            if (Q->snap_pinned[slot][k]) continue;
            if (!have || Q->snap_seq[slot][k] < Q->snap_seq[slot][pick]) { pick = k; have = true; }
        }
    }
    pthread_mutex_unlock(&Q->mu);
    return pick;
}

/* Before a prefill chunk at pos0: snapshot when it computes logits and starts on the grid (see the block comment).
 * Never evicts pinned slot 0 or duplicates an existing snapshot at pos0. */
static void q4p_maybe_snapshot(q4p_pool *Q, p36_session *s, uint32_t n_tok, uint32_t pos0, bool compute_logits) {
    if (pos0 == 0u || s->vision_state || Q->snap_off || !Q->snap_on || pos0 % Q->snap_grid != 0u) return;
    if (Q->snap_legacy) {   /* the old rule: every call that computes logits, i.e. every server slice end */
        if (!compute_logits || n_tok < 2u) return;
    } else {
        /* once per prompt: at the last grid point before its end. The server names the end of a sliced prompt
         * (p36_session_set_prefill_end); without it the call that needs the logits is the end. */
        uint32_t end = s->q4p_end > 0 ? (uint32_t)s->q4p_end : 0u;
        if (!end) {
            if (!compute_logits || s->q4p_more || n_tok < 2u) return;
            end = pos0 + n_tok;
        }
        if (end <= pos0 || ((end - 1u) / Q->snap_grid) * Q->snap_grid != pos0) return;
    }
    const uint32_t slot = (uint32_t)s->q4p_slot;
    if (q4p_slot_has_snap(Q, slot, pos0, NULL)) return;
    const uint32_t k = q4p_pick_ring_snap_slot(Q, slot, pos0);
    (void)q4pool_snapshot(Q, s, k);
}

/* SAVE: every worker writes its record under `key`, S1 writes its own into fp (pool payload, see q4pool_payload_save).
 * When ram_only is true, sends QS_SAVE_STAGE_RAM so workers store in their in-RAM LRU pool without touching disk. */
static int q4pool_save_disk_ex(q4p_pool *Q, p36_session *s, uint64_t key, FILE *fp, bool ram_only, char *err, size_t errlen) {
    const uint32_t slot = (uint32_t)s->q4p_slot, rows = (uint32_t)s->checkpoint.len;
    const qs_save q = { slot, rows, key };
    const uint32_t msg_type = ram_only ? QS_SAVE_STAGE_RAM : QS_SAVE_STAGE;
    for (int k = 0; k < Q->nw; k++) {   /* the workers write while S1 writes its record */
        int r = q4p_send(Q, Q->fd[k], msg_type, &q, sizeof(q), Q->dl_ckpt, false);
        if (r != 0) {
            char why[200];
            snprintf(why, sizeof(why), "%s SAVE_STAGE send: %s", q4p_who(Q, k), p36_rpc_strerror(r));
            q4p_set_broken(Q, why);
            if (err && errlen) snprintf(err, errlen, "%s", why);
            return -EIO;
        }
    }
    int lrc = p36_qwen4_stage_save(s, 0u, Q->cut[0], 0u, P36_CKPT_KV | P36_CKPT_TAIL, fp, err, errlen);
    int rc = 0;
    for (int k = 0; k < Q->nw; k++) {
        uint32_t t = 0;
        size_t len = 0;
        uint8_t buf[512];
        char why[256];
        int r = q4p_recv(Q, Q->fd[k], Q->dl_ckpt, &t, buf, sizeof(buf), &len, false);
        if (r != 0 || (t != P36_RPC_MSG_RESULT && t != P36_RPC_MSG_ERROR) || (t == P36_RPC_MSG_RESULT && len != sizeof(qs_save_res))) {
            snprintf(why, sizeof(why), "%s SAVE_STAGE reply: %s (type %u, %zu bytes)", q4p_who(Q, k), r ? p36_rpc_strerror(r) : "bad reply", t, len);
            q4p_set_broken(Q, why);
            if (err && errlen) snprintf(err, errlen, "%s", why);
            return -EIO;
        }
        if (t == P36_RPC_MSG_ERROR) {
            q4p_err_frame(why, sizeof(why), q4p_who(Q, k), buf, len);
            if (!ram_only) Q->snap_off = true;
            if (err && errlen) snprintf(err, errlen, "%s (that worker has no %s)", why,
                                        ram_only ? "in-RAM checkpoint store" : "snapshot frames");
            rc = -ENOTSUP;
            continue;
        }
        qs_save_res sr;
        memcpy(&sr, buf, sizeof(sr));
        if (sr.status != 0 && rc == 0) {
            rc = sr.status;
            if (err && errlen) snprintf(err, errlen, "%s could not save its stage record: %d%s", q4p_who(Q, k), (int)sr.status,
                                        sr.status == -ENOTSUP
                                            ? (ram_only ? " (start it with --ram-kv-pool-mib)" : " (start it with --ckpt-dir)")
                                            : "");
        }
    }
    if (lrc != 0 && rc == 0) rc = lrc;
    return rc;
}

/* LOAD: every worker loads its record of `key`; S1 loads its own from fp (rec bytes). On success every stage stands at
 * tokens[0..rows) and *logits says whether the last stage holds the logits of position rows. *mtp_end = the last
 * stage's MTP KV watermark after the load (card #280; 0 = hole, also from a worker that predates it). */
static int q4pool_load_disk(q4p_pool *Q, p36_session *s, uint32_t rows, uint64_t key, const int32_t *tokens, FILE *fp,
                            uint64_t rec, bool *logits, uint32_t *mtp_end, char *err, size_t errlen) {
    const uint32_t slot = (uint32_t)s->q4p_slot;
    const size_t fl = sizeof(qs_load) + (size_t)rows * 4u;
    uint8_t *frame = (uint8_t *)malloc(fl);
    if (!frame) { if (err && errlen) snprintf(err, errlen, "out of memory"); return -ENOMEM; }
    const qs_load q = { slot, rows, key };
    memcpy(frame, &q, sizeof(q));
    memcpy(frame + sizeof(q), tokens, (size_t)rows * 4u);
    for (int k = 0; k < Q->nw; k++) {   /* the workers load while S1 loads */
        int r = q4p_send(Q, Q->fd[k], QS_LOAD_STAGE, frame, fl, Q->dl_ckpt, false);
        if (r != 0) {
            char why[200];
            snprintf(why, sizeof(why), "%s LOAD_STAGE send: %s", q4p_who(Q, k), p36_rpc_strerror(r));
            q4p_set_broken(Q, why);
            if (err && errlen) snprintf(err, errlen, "%s", why);
            free(frame);
            return -EIO;
        }
    }
    free(frame);
    uint32_t lrows = 0, parts = 0;
    int lrc = p36_qwen4_stage_load(s, 0u, Q->cut[0], fp, rec, &lrows, &parts, err, errlen);
    if (lrc == 0 && (lrows != rows || parts != (P36_CKPT_KV | P36_CKPT_TAIL))) {
        lrc = -EBADMSG;
        if (err && errlen) snprintf(err, errlen, "S1 record holds %u rows (parts %u), the payload says %u", lrows, parts, rows);
    }
    if (lrc == 0) lrc = p36_qwen4_stage_load_finish(s, tokens, rows, err, errlen);
    int rc = 0;
    *logits = false;
    *mtp_end = 0u;
    for (int k = 0; k < Q->nw; k++) {
        uint32_t t = 0;
        size_t len = 0;
        uint8_t buf[512];
        char why[256];
        int r = q4p_recv(Q, Q->fd[k], Q->dl_ckpt, &t, buf, sizeof(buf), &len, false);
        if (r != 0 || (t != P36_RPC_MSG_RESULT && t != P36_RPC_MSG_ERROR) || (t == P36_RPC_MSG_RESULT && len != sizeof(qs_load_res))) {
            snprintf(why, sizeof(why), "%s LOAD_STAGE reply: %s (type %u, %zu bytes)", q4p_who(Q, k), r ? p36_rpc_strerror(r) : "bad reply", t, len);
            q4p_set_broken(Q, why);
            if (err && errlen) snprintf(err, errlen, "%s", why);
            return -EIO;
        }
        if (t == P36_RPC_MSG_ERROR) {
            q4p_err_frame(why, sizeof(why), q4p_who(Q, k), buf, len);
            Q->snap_off = true;
            if (err && errlen) snprintf(err, errlen, "%s (that worker has no snapshot frames)", why);
            rc = -ENOTSUP;
            continue;
        }
        qs_load_res lr;
        memcpy(&lr, buf, sizeof(lr));
        if ((lr.status != 0 || lr.rows != rows) && rc == 0) {
            rc = lr.status ? lr.status : -EBADMSG;
            if (err && errlen) snprintf(err, errlen, "%s could not load its stage record: %d", q4p_who(Q, k), (int)lr.status);
        }
        if (k == Q->nw - 1 && lr.status == 0) {
            *logits = lr.logits != 0u;
            *mtp_end = lr.mtp_end <= rows ? lr.mtp_end : 0u;   /* card #280 (PROPOSED wire: was pad = 0) */
        }
    }
    if (lrc != 0 && rc == 0) rc = lrc;
    return rc;
}

/* Pool payload (the server's --kv-disk-dir file body on a --qpool server): Q4P_PL_WORDS u32 (magic "Q4PP", version, rows,
 * n_workers, cut0, cut1, key lo, key hi, fingerprint lo, hi), tokens (rows x int32), u64 record bytes, S1's stage record
 * (KV + tail from row 0). The workers' records live in their --ckpt-dir under the key. */
#define Q4P_PL_MAGIC 0x50503451u
#define Q4P_PL_VERSION 1u
#define Q4P_PL_WORDS 10u

static uint64_t q4pool_payload_bytes(p36_session *s) {
    q4p_pool *Q = s ? q4p_of(s->engine) : NULL;
    if (!Q || s->q4p_slot < 0 || !s->checkpoint_valid || s->checkpoint.len <= 0 || Q->snap_off) return 0;
    const uint64_t rec = p36_qwen4_stage_save_bytes(s, 0u, Q->cut[0], 0u, P36_CKPT_KV | P36_CKPT_TAIL);
    if (!rec) return 0;
    return (uint64_t)Q4P_PL_WORDS * 4u + (uint64_t)s->checkpoint.len * 4u + 8u + rec;
}

static int q4pool_payload_save_ex(p36_session *s, FILE *fp, bool ram_only, char *err, size_t errlen) {
    q4p_pool *Q = s ? q4p_of(s->engine) : NULL;
    if (!Q || !fp) { if (err && errlen) snprintf(err, errlen, "no pool"); return -EINVAL; }
    int rc = -ESTALE;
    pthread_mutex_lock(&Q->op_mu);
    const int sl = s->q4p_slot;
    const uint32_t rows = (uint32_t)s->checkpoint.len;
    if (Q->snap_off) { rc = -ENOTSUP; if (err && errlen) snprintf(err, errlen, "a pool worker has no stage save/load"); goto out; }
    if (ram_only && !p36_pool_ramkv_supported(s->engine)) {
        rc = -ENOTSUP;
        if (err && errlen) snprintf(err, errlen, "pool workers do not advertise QS_CAP_RAM_CKPT (--ram-kv-pool-mib)");
        goto out;
    }
    if (q4p_is_broken(Q) || sl < 0 || !Q->used[sl] || Q->cont_sess[sl] || !s->checkpoint_valid || rows == 0u ||
        Q->remote_len[sl] != rows) {
        if (err && errlen) snprintf(err, errlen, "pool slot %d is not in a state to save (session at %u, workers at %u)", sl, rows,
                                    sl >= 0 ? Q->remote_len[sl] : 0u);
        goto out;
    }
    if (!q4p_quiesce(Q)) { rc = -EIO; if (err && errlen) snprintf(err, errlen, "pool broken"); goto out; }
    const uint64_t rec = p36_qwen4_stage_save_bytes(s, 0u, Q->cut[0], 0u, P36_CKPT_KV | P36_CKPT_TAIL);
    if (!rec) { rc = -EINVAL; if (err && errlen) snprintf(err, errlen, "S1 record size unknown"); goto out; }
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    static uint64_t ctr;
    const uint64_t key = q4p_mix64(p36_ckpt_hash_tokens((const int32_t *)s->checkpoint.v, rows) ^
                                   q4p_mix64((uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec) ^
                                   q4p_mix64(((uint64_t)getpid() << 32) ^ __atomic_add_fetch(&ctr, 1u, __ATOMIC_RELAXED)));
    const uint32_t w[Q4P_PL_WORDS] = { Q4P_PL_MAGIC, Q4P_PL_VERSION, rows, (uint32_t)Q->nw, Q->cut[0], Q->cut[1],
                                       (uint32_t)key, (uint32_t)(key >> 32), (uint32_t)Q->fp, (uint32_t)(Q->fp >> 32) };
    if (fwrite(w, sizeof(uint32_t), Q4P_PL_WORDS, fp) != Q4P_PL_WORDS ||
        fwrite(s->checkpoint.v, sizeof(int32_t), rows, fp) != rows || fwrite(&rec, sizeof(rec), 1, fp) != 1) {
        rc = -EIO;
        if (err && errlen) snprintf(err, errlen, "pool payload header write failed");
        goto out;
    }
    rc = q4pool_save_disk_ex(Q, s, key, fp, ram_only, err, errlen);
    if (rc == 0 && getenv("P36_SNAP_PROF"))
        fprintf(stderr, "p36 qpool: slot %d saved (%s) at %u rows, key %016llx, S1 record %llu bytes\n", sl,
                ram_only ? "ram" : "disk", rows, (unsigned long long)key, (unsigned long long)rec);
out:
    pthread_mutex_unlock(&Q->op_mu);
    return rc;
}

static int q4pool_payload_save(p36_session *s, FILE *fp, char *err, size_t errlen) {
    return q4pool_payload_save_ex(s, fp, false, err, errlen);
}

static int q4pool_payload_save_ram(p36_session *s, FILE *fp, char *err, size_t errlen) {
    return q4pool_payload_save_ex(s, fp, true, err, errlen);
}

static int q4pool_payload_load(p36_session *s, FILE *fp, uint64_t bytes, char *err, size_t errlen) {
    q4p_pool *Q = s ? q4p_of(s->engine) : NULL;
    if (!Q || !fp) { if (err && errlen) snprintf(err, errlen, "no pool"); return -EINVAL; }
    uint32_t w[Q4P_PL_WORDS];
    uint64_t rec = 0;
    int32_t *tok = NULL;
    int rc = -EBADMSG;
    if (fread(w, sizeof(uint32_t), Q4P_PL_WORDS, fp) != Q4P_PL_WORDS || w[0] != Q4P_PL_MAGIC || w[1] != Q4P_PL_VERSION) {
        if (err && errlen) snprintf(err, errlen, "not a pool payload (a single-node payload cannot load into a --qpool session)");
        return rc;
    }
    const uint32_t rows = w[2];
    const uint64_t key = (uint64_t)w[6] | ((uint64_t)w[7] << 32), fp_id = (uint64_t)w[8] | ((uint64_t)w[9] << 32);
    if (w[3] != (uint32_t)Q->nw || w[4] != Q->cut[0] || w[5] != Q->cut[1] || fp_id != Q->fp) {
        if (err && errlen) snprintf(err, errlen, "pool payload of another pool layout or model (%u workers, cuts %u,%u)", w[3], w[4], w[5]);
        return rc;
    }
    if (rows == 0u || rows >= (uint32_t)s->ctx_size) { if (err && errlen) snprintf(err, errlen, "pool payload of %u rows", rows); return rc; }
    tok = (int32_t *)malloc((size_t)rows * 4u);
    if (!tok) { if (err && errlen) snprintf(err, errlen, "out of memory"); return -ENOMEM; }
    if (fread(tok, sizeof(int32_t), rows, fp) != rows || fread(&rec, sizeof(rec), 1, fp) != 1 ||
        (uint64_t)Q4P_PL_WORDS * 4u + (uint64_t)rows * 4u + 8u + rec != bytes) {
        if (err && errlen) snprintf(err, errlen, "pool payload is truncated or of another size");
        free(tok);
        return rc;
    }
    pthread_mutex_lock(&Q->op_mu);
    const int sl = s->q4p_slot;
    bool logits = false;
    if (Q->snap_off) { rc = -ENOTSUP; if (err && errlen) snprintf(err, errlen, "a pool worker has no stage save/load"); goto out; }
    if (sl < 0 || !Q->used[sl] || Q->cont_sess[sl]) { rc = -EBUSY; if (err && errlen) snprintf(err, errlen, "pool slot %d is busy or gone", sl); goto out; }
    if (q4p_is_broken(Q) && !q4p_try_reconnect(Q)) { rc = -EIO; if (err && errlen) snprintf(err, errlen, "pool broken"); goto out; }
    if (!q4p_quiesce(Q)) { rc = -EIO; if (err && errlen) snprintf(err, errlen, "pool broken"); goto out; }
    q4p_clear_slot_snaps(Q, (uint32_t)sl);   /* a load moves every stage off its snapshots */
    uint32_t mtp_end = 0u;
    rc = q4pool_load_disk(Q, s, rows, key, tok, fp, rec, &logits, &mtp_end, err, errlen);
    if (rc != 0) {
        p36_session_invalidate(s);   /* S1 and the workers may disagree: the next forward restarts every stage at 0 */
        Q->logits_pos[sl] = UINT32_MAX;
        goto out;
    }
    Q->remote_len[sl] = rows;
    Q->logits_pos[sl] = logits ? rows : UINT32_MAX;
    Q->mtp_end[sl] = mtp_end;      /* card #280: the worker's restored watermark (0 = hole: v1 record or older worker) */
    s->logits_stale = false;       /* S1 holds no logits; the pool mirror is logits_pos */
    s->q4p_pref_valid = false;
    s->q4p_logits_deferred = false;
    if (getenv("P36_SNAP_PROF"))
        fprintf(stderr, "p36 qpool: slot %d loaded %u rows (key %016llx), last stage logits %s, mtp_end %u\n", sl, rows,
                (unsigned long long)key, logits ? "restored" : "absent", mtp_end);
out:
    pthread_mutex_unlock(&Q->op_mu);
    free(tok);
    return rc;
}

/* p36.h. Roll every stage of the session's slot back to the newest snapshot at or before `keep` (keep < the session
 * position). Returns the new position (> 0), 0 when the session was invalidated (a worker failed after S1 moved: restart
 * at 0), -1 when nothing was usable (nothing changed). */
int p36_pool_rewind(p36_session *s, int keep) {
    P36X(if (p36x_session_on(s)) return p36x_pool_rewind(s, keep);)
    q4p_pool *Q = s ? q4p_of(s->engine) : NULL;
    if (!Q || s->q4p_slot < 0 || keep <= 0) return -1;
    int got = -1;
    pthread_mutex_lock(&Q->op_mu);
    const uint32_t slot = (uint32_t)s->q4p_slot, len = (uint32_t)s->checkpoint.len;
    if (Q->snap_off || q4p_is_broken(Q) || !Q->used[slot] || Q->cont_sess[slot] || !s->checkpoint_valid || Q->remote_len[slot] != len)
        goto out;
    if (Q->snap_open && !q4p_quiesce(Q)) goto out;   /* an ordered snapshot's status is still on the wire: take it first */
    for (uint32_t tries = 0; tries < Q->snap_slots && got < 0; tries++) {
        int best = -1;
        for (uint32_t k = 0; k < Q->snap_slots; k++) {
            const uint32_t p = Q->snap_pos[slot][k];
            if (p != UINT32_MAX && p > 0u && p <= (uint32_t)keep && p <= len && (best < 0 || p > Q->snap_pos[slot][best])) best = (int)k;
        }
        if (best < 0) break;
        const uint32_t at = Q->snap_pos[slot][best];
        if (q4w_mark_vision_reaches_end(s, at)) break;   /* rope_delta and the spans are not in a snapshot */
        const int rc = q4pool_rollback(Q, s, (uint32_t)best);
        if (rc == 0) got = (int)at;
        else if (rc == -EIO) { got = 0; break; }
        /* refused on S1 (that slot's prefix is gone): its mirror is cleared, try the other one */
    }
out:
    pthread_mutex_unlock(&Q->op_mu);
    return got;
}

int p36_pool_mark_prompt(p36_session *s, bool pinned) {
    P36X(if (p36x_session_on(s)) return 0;)   /* p36x_sync_marked has set the marks */
    q4p_pool *Q = s ? q4p_of(s->engine) : NULL;
    if (!s || !s->engine) return -EINVAL;
    if (!Q) return 0;
    int rc = 0;
    pthread_mutex_lock(&Q->op_mu);
    if (Q->snap_off || !Q->snap_on || q4w_mark_vision_reaches_end(s, (uint32_t)s->checkpoint.len)) goto out;
    if (q4p_is_broken(Q) || s->q4p_slot < 0 || !Q->used[s->q4p_slot] ||
        Q->cont_sess[s->q4p_slot] || !s->checkpoint_valid) {
        rc = -ESTALE;
        goto out;
    }
    const uint32_t slot = (uint32_t)s->q4p_slot, pos = (uint32_t)s->checkpoint.len;
    if (pos == 0u) goto out;
    if (pos != Q->remote_len[slot]) { rc = -ESTALE; goto out; }
    uint32_t existing = 0u;
    if (q4p_slot_has_snap(Q, slot, pos, &existing)) {
        if (pinned) Q->snap_pinned[slot][existing] = true;
        goto out;
    }
    const bool ordered = Q->nw == 1 && Q->snap_ok && !Q->snap_legacy;
    /* On 2-worker (!ordered) pools, avoid draining if an existing snapshot is already within 128 tokens,
     * but allow mid-generation </think> and periodic marks once >=128 tokens of progress exist. */
    if (!ordered && !pinned && q4p_slot_has_snap_near(Q, slot, pos, 128u)) goto out;
    uint32_t id = pinned ? 0u : q4p_pick_ring_snap_slot(Q, slot, pos);
    rc = q4pool_snapshot_ex(Q, s, id, pinned);
    if (rc == -EINVAL && !pinned && id >= 2u && Q->snap_slots <= 2u) {
        id = q4p_pick_ring_snap_slot(Q, slot, pos);
        rc = q4pool_snapshot_ex(Q, s, id, pinned);
    }
out:
    pthread_mutex_unlock(&Q->op_mu);
    return rc;
}

static int q4p_reusable_prefix(const p36_session *s, int common, int prompt_len) {
    q4p_pool *Q = s ? q4p_of(s->engine) : NULL;
    if (!Q || Q->snap_off || s->q4p_slot < 0 || !s->checkpoint_valid) return 0;
    const uint32_t slot = (uint32_t)s->q4p_slot;
    const int max_pos = common < prompt_len ? common : prompt_len - 1;
    if (max_pos <= 0 || !Q->used[slot] || Q->remote_len[slot] != (uint32_t)s->checkpoint.len) return 0;
    uint32_t best = 0u;
    pthread_mutex_lock(&Q->mu);
    for (uint32_t k = 0; k < Q->snap_slots; k++) {
        const uint32_t p = Q->snap_pos[slot][k];
        if (p != UINT32_MAX && p > 0u && (int)p <= max_pos && p > best && !q4w_mark_vision_reaches_end(s, p)) best = p;
    }
    for (uint32_t i = Q->head; i != Q->tail; i++) {
        const q4p_ent *en = &Q->ring[i % Q4P_RING];
        if (en->st == Q4P_ST_LAST && en->rk == Q4P_R_SNAP && en->slot == slot &&
            en->snap_ep == Q->snap_ep[slot][en->snap_id] && en->pos0 > 0u &&
            (int)en->pos0 <= max_pos && en->pos0 > best && !q4w_mark_vision_reaches_end(s, en->pos0))
            best = en->pos0;
    }
    pthread_mutex_unlock(&Q->mu);
    return (int)best;
}

/* ---- the forward hook (core_15 p36_forward_tokens_vulkan / p36_forward_embeddings_vulkan):
 * every prefill chunk (text or vision embeddings) and every p36_session_eval ---- */

static bool q4pool_forward_ex(p36_session *s, const int *tokens, const float *embeddings,
                              const uint32_t *positions, uint32_t n_tok, uint32_t pos0, bool compute_logits) {
    q4p_pool *Q = q4p_of(s->engine);
    s->gpu_top2_valid = false;   /* no logits on this engine */
    s->logits_host_valid = false;
    s->spec_bonus_valid = false;
    if (!tokens || n_tok == 0u || n_tok > Q->prefill_cap) return false;
    bool ok = false;
    pthread_mutex_lock(&Q->op_mu);
    if (n_tok == 1u && !embeddings && !positions && s->q4p_pref_valid && s->q4p_pref_pos == pos0) {
        /* p36_pool_decode_finish: the continuous step for this position is done on every stage, only the commit is left */
        s->q4p_pref_valid = false;
        ok = true;
        goto out;
    }
    s->q4p_pref_valid = false;
    if (q4p_is_broken(Q) && !(pos0 == 0u && q4p_try_reconnect(Q))) { fprintf(stderr, "p36 qpool: pool broken\n"); goto out; }
    if (s->q4p_slot < 0 || !Q->used[s->q4p_slot]) { fprintf(stderr, "p36 qpool: the session has no worker slot\n"); goto out; }
    const uint32_t slot = (uint32_t)s->q4p_slot;
    if (Q->cont_sess[slot]) { fprintf(stderr, "p36 qpool: slot %u has a continuous step in flight: forward refused\n", slot); goto out; }
    if (pos0 != 0u && pos0 != Q->remote_len[slot]) {   /* a prefix change goes through p36_pool_rewind first */
        fprintf(stderr, "p36 qpool: slot %u call at position %u but the workers hold %u tokens (out of sync), failing this "
                        "request (the next one restarts at position 0)\n", slot, pos0, Q->remote_len[slot]);
        goto out;
    }
    /* The end of a prompt (or of a server slice) on the prefill grid is a rollback target for a later request.
     * Allowed during continuous decode when single-worker ordered snapshots are active (no full pipeline quiesce). */
    if (!Q->cont_n || (Q->nw == 1 && Q->snap_ok && !Q->snap_legacy))
        q4p_maybe_snapshot(Q, s, n_tok, pos0, compute_logits);
    /* prefill chunks in flight besides this one; continuous steps in the ring do not count (interleaved prefill) */
    if (!q4p_drain(Q, Q->window + q4p_cont_inflight(Q))) goto out;
    const bool defer = compute_logits && s->q4p_more;
    const bool need_head = compute_logits && !defer;
    s->q4p_logits_deferred = defer;
    const uint32_t idx = Q->tail;   /* this call's ring index (op_mu held: no other push in between) */
    bool sample_after = false;
    if (!q4p_step_ex(Q, s, tokens, embeddings, positions, n_tok, pos0, need_head, false, false, &sample_after)) goto out;
    Q->remote_len[slot] = pos0 + n_tok;
    if (!need_head) { ok = true; goto out; }
    if (!q4p_pump_until(Q, idx)) goto out;
    if (Q->parity) {
        p36_logits_dump_row(Q->lg);   /* P36_LOGITS_DUMP: the same rows a single-node run writes (core_15) */
        if (sample_after) {   /* parity: the armed sample runs on the logits the last stage now holds */
            uint32_t si = 0;
            char serr[200];
            if (q4p_send_sample_only(Q, s, &si, serr, sizeof(serr), false) != 0) { fprintf(stderr, "p36 qpool: %s\n", serr); goto out; }
            if (!q4p_pump_until(Q, si)) goto out;
        }
    }
    ok = true;
out:
    pthread_mutex_unlock(&Q->op_mu);
    return ok;
}

static bool q4pool_forward(p36_session *s, const int *tokens, uint32_t n_tok, uint32_t pos0, bool compute_logits) {
    return q4pool_forward_ex(s, tokens, NULL, NULL, n_tok, pos0, compute_logits);
}

/* ---- the p36_pool_* interface (p36.h) ---- */

bool p36_qpool_available(void) { return true; }

bool p36_pool_decode_supported(p36_engine *e) { return q4p_of(e) != NULL P36X(|| p36x_chain_on(e)); }

bool p36_pool_head_remote(p36_engine *e) { return q4p_of(e) != NULL; }

/* Continuous decode: the local layers and the send for one session's next token. The step samples on the last stage when
 * the session is armed. 0 = submitted, 1 = refused (err set). */
/* The checks of a continuous step and the KV reserve, before any local layer runs (op_mu held). 0 or 1 (err set). */
static int q4p_cont_check(q4p_pool *Q, p36_session *s, char *err, size_t errlen) {
    const uint32_t pos = (uint32_t)s->checkpoint.len;
    if (q4p_is_broken(Q)) { if (err && errlen) snprintf(err, errlen, "pool broken"); return 1; }
    if (!s->checkpoint_valid || s->q4p_slot < 0 || !Q->used[s->q4p_slot] || pos != Q->remote_len[s->q4p_slot] ||
        Q->cont_sess[s->q4p_slot]) {
        if (err && errlen) snprintf(err, errlen, "continuous step for slot %d at position %u does not continue the workers' tokens", s->q4p_slot, pos);
        return 1;
    }
    /* context and KV reserve BEFORE the local layers write the KV at pos */
    if (pos >= (uint32_t)s->ctx_size) { if (err && errlen) snprintf(err, errlen, "context exhausted"); return 1; }
    if (!p36_session_reserve_kv(s, pos + 1u, pos)) { if (err && errlen) snprintf(err, errlen, "failed to grow KV cache"); return 1; }
    return 0;
}

/* The bookkeeping of a submitted continuous step (op_mu held). */
static void q4p_cont_mark(q4p_pool *Q, p36_session *s, int token, uint32_t pos, double t) {
    const uint32_t slot = (uint32_t)s->q4p_slot;
    Q->remote_len[slot] = pos + 1u;
    Q->cont_sess[slot] = s;
    Q->cont_tok[slot] = token;
    Q->cont_kind[slot] = Q4P_K_PLAIN;
    Q->cont_t[slot] = t;
    Q->cont_n++;
}

/* One continuous single-slot step (op_mu held, q4p_cont_check passed). 0 or 1. */
static int q4p_submit_one(q4p_pool *Q, p36_session *s, int token, char *err, size_t errlen) {
    const uint32_t pos = (uint32_t)s->checkpoint.len;
    s->q4p_pref_valid = false;
    if (!q4p_step(Q, s, &token, 1u, pos, true, true, true, NULL)) { if (err && errlen) snprintf(err, errlen, "continuous submit failed"); return 1; }
    q4p_cont_mark(Q, s, token, pos, q4p_now_ms());
    __atomic_fetch_add(&Q->n_single, 1u, __ATOMIC_RELAXED);
    return 0;
}

int p36_pool_decode_submit(p36_session *s, int token, char *err, size_t errlen) {
    P36X(if (p36x_session_on(s)) return p36x_pool_submit(s, token, err, errlen);)
    q4p_pool *Q = s ? q4p_of(s->engine) : NULL;
    if (!Q) { if (err && errlen) snprintf(err, errlen, "continuous decode needs --qpool"); return 1; }
    pthread_mutex_lock(&Q->op_mu);
    int rc = q4p_cont_check(Q, s, err, errlen);
    if (rc == 0) rc = q4p_submit_one(Q, s, token, err, errlen);
    pthread_mutex_unlock(&Q->op_mu);
    return rc;
}

/* ---- pool batch: N sessions per STEP ---- */

static bool q4p_batch_ok(q4p_pool *Q) {
    return Q->batch_on && Q->nw == 1 && qs_caps_batch(__atomic_load_n(&Q->caps, __ATOMIC_ACQUIRE));
}

/* Push a batch ring entry, then send the QS_STEP_BATCH frame in Q->m1 to the worker (one worker: the last stage). */
static bool q4p_push_send_batch(q4p_pool *Q, const q4p_ent *tmpl, size_t frame_len) {
    pthread_mutex_lock(&Q->mu);
    while (Q->tail - Q->head >= Q4P_RING && !Q->broken) pthread_cond_wait(&Q->cv, &Q->mu);
    if (Q->broken) { pthread_mutex_unlock(&Q->mu); return false; }
    q4p_ent *en = &Q->ring[Q->tail % Q4P_RING];
    free(en->mpos);
    memset(en, 0, offsetof(q4p_ent, toks));
    en->slot = tmpl->bslot[0]; en->pos0 = tmpl->bpos[0]; en->n_tok = 1u; en->lflags = tmpl->lflags;
    en->rk = (tmpl->lflags & QS_F_SAMPLE) ? Q4P_R_SAMPLE : Q4P_R_ACK;
    en->nb = tmpl->nb; en->bseq = tmpl->bseq;
    for (uint32_t k = 0; k < tmpl->nb; k++) { en->bslot[k] = tmpl->bslot[k]; en->bpos[k] = tmpl->bpos[k]; en->bsess[k] = tmpl->bsess[k]; }
    en->st = Q4P_ST_LAST;
    Q->tail++;
    pthread_cond_broadcast(&Q->cv);
    pthread_mutex_unlock(&Q->mu);
    int r = q4p_send(Q, Q->fd[0], QS_STEP_BATCH, Q->m1, frame_len, q4p_dl_dec(Q), false);
    if (r != 0) {
        char why[200];
        snprintf(why, sizeof(why), "%s batch send (seq %u, %u rows): %s", q4p_who(Q, 0), tmpl->bseq, tmpl->nb, p36_rpc_strerror(r));
        if (r != P36_RPC_E_CANCELLED) q4p_set_broken(Q, why);
        return false;
    }
    return true;
}

/* One group of n (2..QS_MAX_BATCH) continuous steps that passed q4p_cont_check, all armed (sample) or none: S1's layers
 * [0, c1) in ONE batched forward, written into a QS_STEP_BATCH frame, sent as ONE ring entry. op_mu held.
 * 0 = sent; 1 = S1 cannot batch these rows (nothing done: the caller sends them one by one); -1 = failed after the
 * local forward started (the caller fails every row: their S1 state advanced together). */
static int q4p_submit_group(q4p_pool *Q, p36_session **ss, const int *tokens, uint32_t n, bool sample) {
    p36_engine *e = ss[0]->engine;
    if (n < 2u || n > QS_MAX_BATCH || !p36_qwen4_batch_rows_supported(ss, (int)n, e, 0u, Q->cut[0])) return 1;
    const bool f16 = q4p_fp16_ok(Q);
    q4p_ent t;
    memset(&t, 0, offsetof(q4p_ent, toks));
    t.lflags = QS_F_PRIO | (sample ? QS_F_SAMPLE : QS_F_LOGITS) | (f16 ? QS_F_HIDDEN_F16 : 0u);
    t.nb = (uint8_t)n;
    t.bseq = ++Q->bseq;
    qs_bstep bh = { QS_BSTEP_MAGIC, n, t.lflags, t.bseq };
    qs_brow rows[QS_MAX_BATCH];
    const uint8_t *extras[QS_MAX_BATCH];
    int32_t tk[QS_MAX_BATCH];
    memset(rows, 0, sizeof(rows));
    for (uint32_t r = 0; r < n; r++) {
        p36_session *s = ss[r];
        t.bslot[r] = (uint32_t)s->q4p_slot;
        t.bpos[r] = (uint32_t)s->checkpoint.len;
        t.bsess[r] = s;
        rows[r].slot = t.bslot[r];
        rows[r].pos0 = t.bpos[r];
        rows[r].extra_len = sample ? s->q4p_extra_len : 0u;
        /* MTP by load: an MTP-fill row keeps the MTP KV complete through plain batched steps (QS_BR_MTP_FILL, sent only
         * when the last stage reported QS_CAP_BATCH_MTP: submit_many checked qs_batch_row_ok) */
        rows[r].rflags = q4p_row_fill(Q, s) ? QS_BR_MTP_FILL : 0u;
        extras[r] = sample ? s->q4p_extra : NULL;
        tk[r] = (int32_t)tokens[r];
    }
    size_t off = qs_bstep_build(Q->m1, &bh, rows, extras, tk);
    p36_rpc_boundary_hdr bd;
    memset(&bd, 0, sizeof(bd));
    bd.magic = P36_RPC_MAGIC;
    bd.il = (uint16_t)Q->cut[0];
    bd.pass = -1;
    bd.n_rows = (uint8_t)n;
    bd.n_tok = (uint16_t)n;
    bd.dtype = f16 ? P36_RPC_DTYPE_FP16 : P36_RPC_DTYPE_FP32;
    const size_t rb_f32 = (size_t)n * QS_EMBD * sizeof(float);
    if (off + sizeof(bd) + (size_t)n * sizeof(p36_rpc_row_desc) + rb_f32 > Q->m1_cap) return 1;
    memcpy(Q->m1 + off, &bd, sizeof(bd)); off += sizeof(bd);
    for (uint32_t r = 0; r < n; r++) {
        const p36_rpc_row_desc rd = { r, t.bpos[r] };
        memcpy(Q->m1 + off, &rd, sizeof(rd)); off += sizeof(rd);
    }
    for (uint32_t r = 0; r < n; r++) {
        ss[r]->q4p_pref_valid = false;
        ss[r]->mtp_draft_valid = false;
        ss[r]->spec_bonus_valid = false;
    }
    if (!q4s_forward_batch(ss, tokens, n, 0u, Q->cut[0], NULL, (float *)(void *)(Q->m1 + off), false)) {
        fprintf(stderr, "p36 qpool: batched local layers [0,%u) failed for %u rows\n", Q->cut[0], n);
        return -1;
    }
    if (f16) p36_rpc_f32_to_f16_clamped_buf(Q->m1 + off, (const float *)(const void *)(Q->m1 + off), (size_t)n * QS_EMBD);
    const size_t rb = f16 ? (size_t)n * QS_EMBD * sizeof(uint16_t) : rb_f32;
    pthread_mutex_lock(&Q->mu);
    for (uint32_t r = 0; r < n; r++) {   /* as q4p_step for each row (pos0 > 0: a decode never restarts a slot) */
        p36_session *s = ss[r];
        const uint32_t slot = t.bslot[r];
        Q->mtp_end[slot] = qs_mtp_kv_advance(Q->mtp_end[slot], t.bpos[r], 1u, (rows[r].rflags & QS_BR_MTP_FILL) != 0u);
        if (sample) {
            qs_sample_req rq;
            memcpy(&rq, s->q4p_extra, sizeof(rq));
            s->q4p_armed = false;
            s->q4p_res_valid = false;
            if (rq.flags & QS_SF_BIAS_SET) { Q->bias_hash[slot] = s->q4p_bias_hash; Q->bias_known[slot] = true; }
        }
        Q->logits_pos[slot] = t.bpos[r] + 1u;
    }
    pthread_mutex_unlock(&Q->mu);
    if (!q4p_push_send_batch(Q, &t, off + rb)) return -1;
    __atomic_fetch_add(&Q->decode_steps, n, __ATOMIC_RELAXED);
    const double now = q4p_now_ms();
    for (uint32_t r = 0; r < n; r++) q4p_cont_mark(Q, ss[r], tokens[r], t.bpos[r], now);
    __atomic_fetch_add(&Q->n_groups[n], 1u, __ATOMIC_RELAXED);
    static long every = -1;   /* P36_QPOOL_BATCH_STATS_EVERY: a stats line every N groups (default 64) */
    if (every < 0) { const char *ev = getenv("P36_QPOOL_BATCH_STATS_EVERY"); every = ev && atol(ev) > 0 ? atol(ev) : 64L; }
    const uint64_t ng = Q->n_groups[2] + Q->n_groups[3] + Q->n_groups[4];
    if (ng % (uint64_t)every == 0u)
        fprintf(stderr, "p36 qpool: batch stats: singles=%llu groups rows2=%llu rows3=%llu rows4=%llu\n",
                (unsigned long long)Q->n_single, (unsigned long long)Q->n_groups[2], (unsigned long long)Q->n_groups[3],
                (unsigned long long)Q->n_groups[4]);
    return 0;
}

/* Rows of continuous steps in flight (sessions; op_mu held). */
static uint32_t q4p_cont_rows(q4p_pool *Q) { return Q->cont_n - Q->park_n; }

int p36_pool_decode_submit_many(p36_engine *e, p36_session **ss, const int *tokens, int n, int *rc, char *errs, size_t errlen) {
    P36X(if (p36x_chain_on(e)) return p36x_pool_submit_many(ss, tokens, n, rc, errs, errlen);)
    q4p_pool *Q = q4p_of(e);
    int ok = 0;
    for (int i = 0; i < n; i++) { rc[i] = 1; if (errs && errlen) errs[(size_t)i * errlen] = 0; }
    if (!Q) {
        for (int i = 0; i < n; i++) if (errs && errlen) snprintf(errs + (size_t)i * errlen, errlen, "continuous decode needs --qpool");
        return 0;
    }
#define Q4P_ERR(i) (errs && errlen ? errs + (size_t)(i) * errlen : NULL)
    pthread_mutex_lock(&Q->op_mu);
    /* every row's checks and KV reserve first; batchable rows go into one list per head kind */
    int lst[2][64], nl[2] = {0, 0}, single[64], ns = 0;
    for (int i = 0; i < n && i < 64; i++) {
        p36_session *s = ss[i];
        if (!s || q4p_of(s->engine) != Q) { if (Q4P_ERR(i)) snprintf(Q4P_ERR(i), errlen, "not a session of this pool"); continue; }
        if (q4p_cont_check(Q, s, Q4P_ERR(i), errlen) != 0) continue;
        /* MTP by load: an MTP-fill row joins a group when the last stage fills batch rows (QS_CAP_BATCH_MTP).
         * A JSON-mode sample (QS_SF_JSON) or vision session (QS_F_POS3) runs as a single STEP:
         * QS_STEP_BATCH carries neither JSON state nor M-RoPE pos3 metadata. */
        const bool batchable = q4p_batch_ok(Q) && qs_batch_row_ok(__atomic_load_n(&Q->caps, __ATOMIC_ACQUIRE), q4p_row_fill(Q, s)) &&
                               !(s->q4p_armed && s->q4p_json) && !s->vision_state;
        if (!batchable) { single[ns++] = i; continue; }
        const int k = s->q4p_armed ? 1 : 0;
        lst[k][nl[k]++] = i;
    }
    const uint32_t g = q4p_batch_ok(Q) ? qs_batch_group((uint32_t)(nl[0] + nl[1]) + q4p_cont_rows(Q), Q->batch_split, Q->batch_max) : 1u;
    for (int k = 0; k < 2; k++) {
        for (int at = 0; at < nl[k];) {
            const int m = nl[k] - at < (int)g ? nl[k] - at : (int)g;
            if (m >= 2) {
                p36_session *gs[QS_MAX_BATCH];
                int gt[QS_MAX_BATCH];
                for (int j = 0; j < m; j++) { gs[j] = ss[lst[k][at + j]]; gt[j] = tokens[lst[k][at + j]]; }
                const int gr = q4p_submit_group(Q, gs, gt, (uint32_t)m, k == 1);
                if (gr == 0) { for (int j = 0; j < m; j++) rc[lst[k][at + j]] = 0; ok += m; at += m; continue; }
                if (gr < 0) {
                    for (int j = 0; j < m; j++) if (Q4P_ERR(lst[k][at + j])) snprintf(Q4P_ERR(lst[k][at + j]), errlen, "batched submit failed");
                    at += m;
                    continue;
                }
            }
            for (int j = 0; j < m; j++) single[ns++] = lst[k][at + j];   /* a group of 1, or S1 cannot batch them */
            at += m;
        }
    }
    for (int j = 0; j < ns; j++) {
        const int i = single[j];
        rc[i] = q4p_submit_one(Q, ss[i], tokens[i], Q4P_ERR(i), errlen);
        if (rc[i] == 0) ok++;
    }
#undef Q4P_ERR
    pthread_mutex_unlock(&Q->op_mu);
    return ok;
}

/* Largest group the pool may form now (1 = batching off). */
int p36_pool_batch_rows(p36_engine *e) {
    q4p_pool *Q = q4p_of(e);
    return Q && q4p_batch_ok(Q) ? (int)Q->batch_max : 1;
}

/* 1 when the server should hold `pending` posted plain steps a little longer: the group size for them plus the rows in
 * flight is larger than pending, and a continuous entry with fewer rows than that is in flight (its sessions will post
 * soon and can join). Full groups in flight (np3: {2} + the odd one) never make it wait. */
int p36_pool_batch_want(p36_engine *e, int pending) {
    q4p_pool *Q = q4p_of(e);
    if (!Q || pending < 1 || !q4p_batch_ok(Q)) return 0;
    pthread_mutex_lock(&Q->op_mu);
    const uint32_t g = qs_batch_group((uint32_t)pending + q4p_cont_rows(Q), Q->batch_split, Q->batch_max);
    int want = 0;
    if ((uint32_t)pending < g) {
        pthread_mutex_lock(&Q->mu);
        for (uint32_t i = Q->head; i != Q->tail && !want; i++) {
            const q4p_ent *x = &Q->ring[i % Q4P_RING];
            if (x->st == Q4P_ST_DONE || x->rk == Q4P_R_SPEC) continue;   /* MTP cycles never join a group */
            const uint32_t rows = x->nb ? x->nb : (x->sess ? 1u : 0u);
            if (rows && rows < g) want = 1;
        }
        pthread_mutex_unlock(&Q->mu);
    }
    pthread_mutex_unlock(&Q->op_mu);
    return want;
}

/* 1 = *out is the session whose step came back (call p36_pool_decode_finish next), 0 = nothing within timeout_ms,
 * -1 = the pool broke: every in-flight step is lost (the caller fails them). */
int p36_pool_decode_wait_next(p36_engine *e, int timeout_ms, p36_session **out) {
    P36X(if (p36x_chain_on(e)) return p36x_pool_wait_next(timeout_ms, out);)
    q4p_pool *Q = q4p_of(e);
    *out = NULL;
    if (!Q) return -1;
    if (q4p_is_broken(Q)) goto broken;
    pthread_mutex_lock(&Q->op_mu);
    if (!Q->park_n && Q->cont_n) {
        const bool none = !Q->cont_n;
        pthread_mutex_unlock(&Q->op_mu);
        if (none) return 0;
        struct pollfd p = { Q->fd[Q->nw - 1], POLLIN, 0 };
        int r = poll(&p, 1, timeout_ms > 0 ? timeout_ms : 0);
        if (r < 0 && errno == EINTR) return 0;
        if (r < 0) { q4p_set_broken(Q, "poll on the last stage's socket failed"); goto broken; }
        if (r == 0) {
            if (q4p_is_broken(Q)) goto broken;
            /* a hung last stage (socket open, no reply) against the decode deadline */
            double oldest = 0.0;
            pthread_mutex_lock(&Q->mu);
            for (uint32_t i = Q->head; i != Q->tail; i++) {
                const q4p_ent *x = &Q->ring[i % Q4P_RING];
                if (x->st != Q4P_ST_DONE && x->sess && Q->cont_sess[x->slot] == x->sess && (oldest == 0.0 || Q->cont_t[x->slot] < oldest))
                    oldest = Q->cont_t[x->slot];
                if (x->st != Q4P_ST_DONE && x->nb && Q->cont_sess[x->bslot[0]] == x->bsess[0] &&
                    (oldest == 0.0 || Q->cont_t[x->bslot[0]] < oldest))   /* pool batch: its first row's submit time */
                    oldest = Q->cont_t[x->bslot[0]];
            }
            pthread_mutex_unlock(&Q->mu);
            if (oldest > 0.0 && q4p_now_ms() - oldest > (double)q4p_dl_dec(Q)) { q4p_set_broken(Q, "last-stage decode reply deadline"); goto broken; }
            return 0;
        }
        pthread_mutex_lock(&Q->op_mu);
        while (!Q->park_n) {   /* handle what has arrived, until a continuous step is parked */
            int pr = q4p_pump(Q, false);
            if (pr < 0) { pthread_mutex_unlock(&Q->op_mu); goto broken; }
            if (pr == 0) break;
        }
    }
    p36_session *s = NULL;
    if (Q->park_n) {
        s = Q->cont_sess[Q->park[Q->park_head]];
        Q->park_head = (Q->park_head + 1u) % QS_MAX_SLOTS;
        Q->park_n--;
        if (s) { s->q4p_pref_valid = true; Q->cont_n--; *out = s; }
    }
    pthread_mutex_unlock(&Q->op_mu);
    return s ? 1 : 0;
broken:
    pthread_mutex_lock(&Q->op_mu);
    Q->cont_n = Q->park_n = Q->park_head = 0u;
    for (uint32_t i = 0; i < QS_MAX_SLOTS; i++) Q->cont_sess[i] = NULL;
    pthread_mutex_unlock(&Q->op_mu);
    return -1;
}

/* ---- pooled MTP. One worker only (see p36_pool_spec_supported). ---- */

/* One spec step of session s: rows [pos, pos+n) through every stage; the last stage samples after them and drafts for
 * the sampled token. verify: a speculative verify (S1 runs its layers in VERIFY mode and commits at finish), else plain
 * rows (a 1-row decode or a replay; S1's checkpoint is pushed by the caller). s->q4p_extra holds the sample and
 * spec requests. op_mu held. cont: a continuous step (parked for wait_next). *idx = its ring index. */
static bool q4p_spec_send(q4p_pool *Q, p36_session *s, const int *tokens, uint32_t n, uint32_t pos, bool verify, bool cont,
                          uint32_t *idx) {
    const uint32_t slot = (uint32_t)s->q4p_slot;
    const bool pos3 = s->vision_state;
    if (pos3 && !q4p_pos3_ok(Q)) {
        fprintf(stderr, "p36 qpool: vision with --qpool requires worker(s) reporting QS_CAP_POS3 (rebuild p36-stage)\n");
        return false;
    }
    const bool f16 = q4p_fp16_ok(Q);
    q4p_ent t;
    memset(&t, 0, sizeof(t));
    t.slot = slot; t.pos0 = pos; t.n_tok = n;
    t.lflags = QS_F_SAMPLE | QS_F_DRAFT | QS_F_PRIO | QS_F_MTP_FILL | (verify ? QS_F_VERIFY : 0u) |
               (pos3 ? QS_F_POS3 : 0u) | (f16 ? QS_F_HIDDEN_F16 : 0u);
    t.rk = Q4P_R_SPEC; t.rsess = s; t.sess = cont ? s : NULL; t.extra = s->q4p_extra; t.extra_len = s->q4p_extra_len;
    qs_pos3_hdr p3;
    memset(&p3, 0, sizeof(p3));
    const size_t fl = q4p_local_frame(Q, s, tokens, NULL, NULL, n, pos, t.lflags, t.extra, t.extra_len,
                                      verify ? Q4S_MODE_VERIFY : Q4S_MODE_NORMAL, &p3);
    if (!fl) return false;
    qs_sample_req rq;
    memcpy(&rq, s->q4p_extra, sizeof(rq));
    pthread_mutex_lock(&Q->mu);
    Q->spec_valid[slot] = false;
    if (!verify) Q->mtp_end[slot] = qs_mtp_kv_advance(Q->mtp_end[slot], pos, n, 1);
    Q->logits_pos[slot] = UINT32_MAX;
    if (rq.flags & QS_SF_BIAS_SET) { Q->bias_hash[slot] = s->q4p_bias_hash; Q->bias_known[slot] = true; }
    pthread_mutex_unlock(&Q->mu);
    *idx = Q->tail;   /* op_mu held: no other push in between */
    return q4p_push_send(Q, &t, tokens, pos3 ? &p3 : NULL, NULL, fl);
}

/* The spec step's reply (pump wrote it under mu). */
static bool q4p_spec_reply(q4p_pool *Q, uint32_t slot, qs_spec_res *res) {
    pthread_mutex_lock(&Q->mu);
    const bool ok = Q->spec_valid[slot];
    if (ok) *res = Q->spec_res[slot];
    Q->spec_valid[slot] = false;
    pthread_mutex_unlock(&Q->mu);
    return ok;
}

/* S1 alone re-runs rows its partial replay could not (replay path on this stage; the workers have committed). */
static bool q4p_local_rows(q4p_pool *Q, p36_session *s, const int *tokens, uint32_t n, uint32_t pos) {
    p36_vulkan_runtime *rt = NULL;
    char err[200];
    if (q4s_check(s->engine, s, 0u, Q->cut[0], &rt, err, sizeof(err)) != 0) return false;
    float *scratch = (float *)malloc((size_t)n * QS_EMBD * sizeof(float));
    const bool ok = scratch && q4s_forward(s, rt, tokens, n, pos, 0u, Q->cut[0], NULL, scratch, Q4S_MODE_NORMAL, NULL);
    free(scratch);
    return ok;
}

/* Finish a spec step handed out by wait_next (op_mu NOT held: the 1-row case evaluates through the forward hook).
 * Leaves the cycle's result for p36_pool_spec_take. 0, or 1 with err set. */
static int q4p_spec_finish(q4p_pool *Q, p36_session *s, char *err, size_t errlen) {
    const uint32_t slot = (uint32_t)s->q4p_slot;
    const uint32_t n = Q->spec_n[slot], pos = Q->spec_pos[slot];
    int v[QS_MAX_VERIFY];
    for (uint32_t i = 0; i < n && i < QS_MAX_VERIFY; i++) v[i] = Q->spec_v[slot][i];
    Q->spec_out_valid[slot] = false;
    qs_spec_res res;
    if (!q4p_spec_reply(Q, slot, &res) || res.rows != n) {
        if (err && errlen) snprintf(err, errlen, "the last stage returned no spec result for slot %u", slot);
        return 1;
    }
    const uint32_t commit = res.commit_n;
    char cerr[256] = {0};
    bool fill_verified = false;
    if (n == 1u) {
        if (res.status != 0 || commit != 1u) { if (err && errlen) snprintf(err, errlen, "plain spec step failed on the last stage"); return 1; }
        if (p36_session_eval_internal(s, v[0], false, err, errlen) != 0) return 1;   /* the forward hook finds the step done */
    } else if (res.status == 0) {
        if (commit < 1u || commit > n) { if (err && errlen) snprintf(err, errlen, "spec cycle commit_n %u of %u rows", commit, n); return 1; }
        int rc = p36_qwen4_stage_commit(s->engine, s, 0u, Q->cut[0], v, n, commit, cerr, sizeof(cerr));
        if (rc == -EIO && s->checkpoint_valid && s->checkpoint.len == (int)pos) {
            /* replay path on S1: back at its snapshot; the workers committed, so S1 re-runs the accepted rows alone */
            fprintf(stderr, "p36 qpool: slot %u: %s; re-running %u rows locally\n", slot, cerr, commit);
            if (!q4p_local_rows(Q, s, v, commit, pos)) { if (err && errlen) snprintf(err, errlen, "local replay of the accepted rows failed"); return 1; }
            for (uint32_t i = 0; i < commit; i++) p36_tokens_push(&s->checkpoint, v[i]);
            s->checkpoint_valid = true;
        } else if (rc != 0) {
            if (err && errlen) snprintf(err, errlen, "S1 commit: %s", cerr);
            return 1;
        }
        fill_verified = true;
        p36_mtp_stats_add((int)n, (int)commit, commit == n);
        __atomic_fetch_add(&Q->spec_cycles, 1u, __ATOMIC_RELAXED);
        __atomic_fetch_add(&Q->spec_draft_tokens, (uint64_t)(n - 1u), __ATOMIC_RELAXED);
        __atomic_fetch_add(&Q->spec_accepted_tokens, (uint64_t)(commit - 1u), __ATOMIC_RELAXED);
        if (commit == n) __atomic_fetch_add(&Q->spec_full_accepts, 1u, __ATOMIC_RELAXED);
        __atomic_fetch_add(&Q->decode_steps, (uint64_t)commit, __ATOMIC_RELAXED);
    } else if ((res.flags & QS_SR_REPLAY) && commit >= 1u && commit <= n) {
        /* Replay path on the last stage: it is back at its snapshot and sampled nothing. S1 goes back too, then the accepted
         * rows go through every stage as plain rows (the single-node fallback, a core_19 re-forward) and that step samples and drafts. */
        fprintf(stderr, "p36 qpool: slot %u: last-stage partial replay failed at %u, replaying %u rows\n", slot, pos, commit);
        if (p36_qwen4_stage_abort_verify(s->engine, s, 0u, Q->cut[0], cerr, sizeof(cerr)) != 0) {
            if (err && errlen) snprintf(err, errlen, "S1 abort: %s", cerr);
            return 1;
        }
        uint32_t idx = 0;
        pthread_mutex_lock(&Q->op_mu);
        const bool ok = q4p_spec_send(Q, s, v, commit, pos, false, false, &idx) && q4p_pump_until(Q, idx);
        pthread_mutex_unlock(&Q->op_mu);
        if (!ok || !q4p_spec_reply(Q, slot, &res) || res.status != 0 || res.rows != commit) {
            if (err && errlen) snprintf(err, errlen, "replay of the accepted rows failed");
            return 1;
        }
        for (uint32_t i = 0; i < commit; i++) p36_tokens_push(&s->checkpoint, v[i]);
        s->checkpoint_valid = true;
        p36_mtp_stats_add((int)n, (int)commit, false);
        __atomic_fetch_add(&Q->spec_cycles, 1u, __ATOMIC_RELAXED);
        __atomic_fetch_add(&Q->spec_draft_tokens, (uint64_t)(n - 1u), __ATOMIC_RELAXED);
        __atomic_fetch_add(&Q->spec_accepted_tokens, (uint64_t)(commit - 1u), __ATOMIC_RELAXED);
        __atomic_fetch_add(&Q->spec_replays, 1u, __ATOMIC_RELAXED);
        __atomic_fetch_add(&Q->decode_steps, (uint64_t)commit, __ATOMIC_RELAXED);
    } else {
        if (err && errlen) snprintf(err, errlen, "spec cycle failed on the last stage (status %d)", (int)res.status);
        return 1;
    }
    pthread_mutex_lock(&Q->op_mu);
    pthread_mutex_lock(&Q->mu);
    Q->remote_len[slot] = pos + commit;
    if (fill_verified) Q->mtp_end[slot] = qs_mtp_kv_advance(Q->mtp_end[slot], pos, commit, 1);
    Q->logits_pos[slot] = pos + commit;
    pthread_mutex_unlock(&Q->mu);
    pthread_mutex_unlock(&Q->op_mu);
    p36_pool_spec_result *o = &Q->spec_out[slot];
    memset(o, 0, sizeof(*o));
    o->verify_n = (int)n;
    o->commit_n = (int)commit;
    for (uint32_t i = 0; i < commit; i++) o->accepted[i] = v[i];
    o->next_t0 = res.next_t0;
    o->close_rank = res.close_rank;
    o->n_draft = res.n_draft <= (uint32_t)P36_POOL_SPEC_MAX_DRAFT ? (int)res.n_draft : 0;
    for (int i = 0; i < o->n_draft; i++) o->drafts[i] = res.drafts[i];
    o->rng_after = res.rng_after;
    o->rng_accepted = res.rng_accepted;
    o->rng_sampled = res.rng_sampled;
    o->flags = res.flags;
    Q->spec_out_valid[slot] = true;
    return 0;
}

/* Finish the step wait_next handed out: the local commit (the token goes into the checkpoint; the forward hook finds
 * the step done). A spec cycle (p36_pool_spec_submit) is finished here too and read with p36_pool_spec_take. */
int p36_pool_decode_finish(p36_session *s, char *err, size_t errlen) {
    P36X(if (p36x_session_on(s)) return p36x_pool_finish(s, err, errlen);)
    q4p_pool *Q = s ? q4p_of(s->engine) : NULL;
    if (!Q || s->q4p_slot < 0) { if (err && errlen) snprintf(err, errlen, "no continuous step to finish"); return 1; }
    pthread_mutex_lock(&Q->op_mu);
    const uint32_t slot = (uint32_t)s->q4p_slot;
    const bool mine = Q->cont_sess[slot] == s;
    const int token = Q->cont_tok[slot];
    const uint8_t kind = Q->cont_kind[slot];
    if (mine) Q->cont_sess[slot] = NULL;
    pthread_mutex_unlock(&Q->op_mu);
    if (!mine || !s->q4p_pref_valid) { if (err && errlen) snprintf(err, errlen, "no continuous step to finish"); return 1; }
    if (kind != Q4P_K_PLAIN) {   /* the spec cycle's commit on S1 (stage_commit), or the replay */
        const int src = q4p_spec_finish(Q, s, err, errlen);
        s->q4p_pref_valid = false;
        return src;
    }
    int rc = p36_session_eval_internal(s, token, false, err, errlen);
    s->q4p_pref_valid = false;
    return rc;
}

/* Interleaved prefill, before the slice that needs logits: handle what has arrived (non-blocking) and return the
 * prefill chunks still in flight (0 = settled, -1 = broken). */
int p36_pool_prefill_settle(p36_engine *e) {
    P36X(if (p36x_chain_on(e)) return p36x_pool_settle();)
    q4p_pool *Q = q4p_of(e);
    if (!Q) return 0;
    if (q4p_is_broken(Q)) return -1;
    pthread_mutex_lock(&Q->op_mu);
    int left = 0;
    while (q4p_pump(Q, false) > 0) {}
    if (q4p_is_broken(Q)) left = -1;
    else {
        pthread_mutex_lock(&Q->mu);
        for (uint32_t i = Q->head; i != Q->tail; i++) {
            const q4p_ent *x = &Q->ring[i % Q4P_RING];
            if (x->st != Q4P_ST_DONE && !x->sess && x->n_tok > 0u) left++;
        }
        pthread_mutex_unlock(&Q->mu);
    }
    pthread_mutex_unlock(&Q->op_mu);
    return left;
}

/* The sample request in s->q4p_extra: qs_sample_req, then the bias pairs when the last stage does not hold this bias. */
static int q4p_build_extra(q4p_pool *Q, p36_session *s, const p36_remote_sample *rq, char *err, size_t errlen) {
    if (!Q || s->q4p_slot < 0) { if (err && errlen) snprintf(err, errlen, "the session has no pool slot"); return -1; }
    if (rq->bias.n < 0 || rq->bias.n > (int)QS_MAX_BIAS || (rq->bias.n > 0 && (!rq->bias.ids || !rq->bias.vals))) {
        if (err && errlen) snprintf(err, errlen, "logit bias of %d entries: the pool takes at most %u", rq->bias.n, QS_MAX_BIAS);
        return -1;
    }
    if (rq->n_gen < 0 || (uint32_t)rq->n_gen > (uint32_t)s->checkpoint.len + 1u) {
        if (err && errlen) snprintf(err, errlen, "penalty history longer than the session");
        return -1;
    }
    if (!s->q4p_extra) s->q4p_extra = (uint8_t *)malloc(Q4P_EXTRA_CAP);
    if (!s->q4p_extra) { if (err && errlen) snprintf(err, errlen, "out of memory"); return -1; }
    const uint32_t slot = (uint32_t)s->q4p_slot;
    qs_sample_req r;
    memset(&r, 0, sizeof(r));
    r.temperature = rq->temperature; r.top_p = rq->top_p; r.min_p = rq->min_p;
    r.presence = rq->presence_penalty; r.frequency = rq->frequency_penalty; r.repeat = rq->repeat_penalty;
    r.top_k = rq->top_k; r.close_id = rq->close_id; r.close_limit = rq->close_limit;
    r.n_gen = (uint32_t)rq->n_gen; r.rng = rq->rng;
    if (rq->ignore_eos) r.flags |= QS_SF_IGNORE_EOS;
    uint32_t len = (uint32_t)sizeof(r);
    if (rq->bias.n > 0) {
        r.flags |= QS_SF_USE_BIAS;
        const uint64_t hsh = qs_bias_hash(rq->bias.ids, rq->bias.vals, rq->bias.n);
        pthread_mutex_lock(&Q->mu);
        const bool known = Q->bias_known[slot] && Q->bias_hash[slot] == hsh;
        pthread_mutex_unlock(&Q->mu);
        if (!known) {   /* the last stage learns it with this step (bias_known is set when the step is pushed) */
            r.flags |= QS_SF_BIAS_SET;
            r.n_bias = (uint32_t)rq->bias.n;
            for (int i = 0; i < rq->bias.n; i++) {
                const int32_t id = rq->bias.ids[i];
                memcpy(s->q4p_extra + len + (size_t)i * 4u, &id, 4);
                memcpy(s->q4p_extra + len + (size_t)rq->bias.n * 4u + (size_t)i * 4u, &rq->bias.vals[i], 4);
            }
            len += (uint32_t)rq->bias.n * 8u;
        }
        s->q4p_bias_hash = hsh;
    }
    s->q4p_json = false;
    if (rq->json) {   /* response_format: the validator state before this token follows the bias block */
        if (!qs_caps_json(__atomic_load_n(&Q->caps, __ATOMIC_ACQUIRE))) {
            if (err && errlen) snprintf(err, errlen, "response_format needs a last-stage worker that serves JSON mode (QS_CAP_JSON)");
            return -1;
        }
        r.flags |= QS_SF_JSON;
        qs_json_wire jw;
        qs_json_pack(&jw, &rq->json_st, 0);
        memcpy(s->q4p_extra + len, &jw, sizeof(jw));
        len += (uint32_t)sizeof(jw);
        s->q4p_json = true;
    }
    memcpy(s->q4p_extra, &r, sizeof(r));
    s->q4p_extra_len = len;
    return 0;
}

bool p36_pool_json_supported(p36_engine *e) {
    q4p_pool *Q = q4p_of(e);
    return Q && qs_caps_json(__atomic_load_n(&Q->caps, __ATOMIC_ACQUIRE));
}

int p36_pool_sample_arm(p36_session *s, const p36_remote_sample *rq, char *err, size_t errlen) {
    q4p_pool *Q = s ? q4p_of(s->engine) : NULL;
    if (!Q || !rq) { if (err && errlen) snprintf(err, errlen, "no pool"); return -1; }
    if (q4p_build_extra(Q, s, rq, err, errlen) != 0) return -1;
    pthread_mutex_lock(&Q->mu);
    s->q4p_res_valid = false;
    s->q4p_armed = true;
    pthread_mutex_unlock(&Q->mu);
    return 0;
}

int p36_pool_sample_take(p36_session *s, p36_remote_sample_result *out) {
    q4p_pool *Q = s ? q4p_of(s->engine) : NULL;
    if (!Q || !out) return -1;
    pthread_mutex_lock(&Q->mu);   /* the pump writes the result under mu */
    const bool ok = s->q4p_res_valid;
    if (ok) {
        out->token = s->q4p_res_token; out->close_rank = s->q4p_res_rank; out->rng_after = s->q4p_res_rng; s->q4p_res_valid = false;
        out->json_ok = s->q4p_res_json_ok; out->json_how = s->q4p_res_how;
        if (s->q4p_res_json_ok) out->json_st = s->q4p_res_json; else p36_json_init(&out->json_st);
        s->q4p_res_json_ok = false;
    }
    s->q4p_armed = false;   /* an armed request that no step took (the eval failed before sending) is dropped */
    pthread_mutex_unlock(&Q->mu);
    return ok ? 0 : -1;
}

/* Sample the logits the last stage holds for the session's position (the first token after a prefill). op_mu is not
 * held while waiting, so the continuous decode worker keeps pumping. */
int p36_pool_sample_now(p36_session *s, const p36_remote_sample *rq, p36_remote_sample_result *out, char *err, size_t errlen) {
    q4p_pool *Q = s ? q4p_of(s->engine) : NULL;
    if (!Q || !rq || !out) { if (err && errlen) snprintf(err, errlen, "no pool"); return -1; }
    if (q4p_build_extra(Q, s, rq, err, errlen) != 0) return -1;
    pthread_mutex_lock(&Q->op_mu);
    const uint32_t slot = (uint32_t)s->q4p_slot, pos = (uint32_t)s->checkpoint.len;
    uint32_t idx = 0;
    if (q4p_is_broken(Q)) { if (err && errlen) snprintf(err, errlen, "pool broken"); goto fail; }
    if (!s->checkpoint_valid || !Q->used[slot] || pos != Q->remote_len[slot] || Q->cont_sess[slot]) {
        if (err && errlen) snprintf(err, errlen, "sample at slot %u position %u does not match the workers' %u tokens", slot, pos, Q->remote_len[slot]);
        goto fail;
    }
    if (Q->logits_pos[slot] != pos) {   /* the worker would refuse it and break the pool; fail this request only */
        if (err && errlen) snprintf(err, errlen, "no logits on the last stage for slot %u position %u (they are for %d): the request needs a re-evaluation",
                                    slot, pos, Q->logits_pos[slot] == UINT32_MAX ? -1 : (int)Q->logits_pos[slot]);
        goto fail;
    }
    if (q4p_send_sample_only(Q, s, &idx, err, errlen, false) != 0) goto fail;
    pthread_mutex_unlock(&Q->op_mu);
    {   /* the last stage answers after the step it is computing (a prefill chunk at most): the prefill deadline */
        const double t_end = q4p_now_ms() + Q->dl_prefill;
        for (;;) {
            pthread_mutex_lock(&Q->mu);
            const bool done = s->q4p_res_valid;
            pthread_mutex_unlock(&Q->mu);
            if (done) break;
            if (q4p_is_broken(Q)) { if (err && errlen) snprintf(err, errlen, "pool broken"); return -1; }
            if (q4p_now_ms() > t_end) { q4p_set_broken(Q, "last-stage sample reply deadline"); if (err && errlen) snprintf(err, errlen, "sample reply deadline"); return -1; }
            struct pollfd p = { Q->fd[Q->nw - 1], POLLIN, 0 };
            (void)poll(&p, 1, 2);
            pthread_mutex_lock(&Q->op_mu);
            const int pr = q4p_pump(Q, false);
            pthread_mutex_unlock(&Q->op_mu);
            if (pr < 0) { if (err && errlen) snprintf(err, errlen, "pool broken"); return -1; }
        }
    }
    (void)idx;
    return p36_pool_sample_take(s, out) == 0 ? 0 : -1;
fail:
    pthread_mutex_unlock(&Q->op_mu);
    return -1;
}

/* ---- Pooled MTP, the p36_pool_spec_* interface ---- */
void p36_pool_session_set_mtp(p36_session *s, bool on) { if (s) s->q4p_mtp = on; }

/* MTP by load: verify-row cap of the next spec steps (qs_spec_req.draft_cap; above QS_MAX_VERIFY = the worker's own). */
void p36_pool_session_set_draft_cap(p36_session *s, uint32_t verify_rows) {
    if (s) s->q4p_draft_cap = verify_rows > QS_MAX_VERIFY ? 0u : verify_rows;
}

int p36_pool_mtp_draft_tokens(p36_engine *e) {
    q4p_pool *Q = q4p_of(e);
    const uint32_t caps = Q ? __atomic_load_n(&Q->caps, __ATOMIC_ACQUIRE) : 0u;
    return qs_caps_mtp(caps) ? qs_caps_mtp_draft(caps) : 0;
}

bool p36_pool_batch_mtp(p36_engine *e) {
    q4p_pool *Q = q4p_of(e);
    return Q && q4p_batch_ok(Q) && qs_caps_batch_mtp(__atomic_load_n(&Q->caps, __ATOMIC_ACQUIRE));
}

/* One worker whose CREATE reply carried QS_CAP_MTP. Two workers (3 stages) are refused: QS_SPEC_COMMIT / _REWIND replies
 * on worker A's fd would be read by the relay thread, which expects STEP results (not solved yet). */
bool p36_pool_spec_supported(p36_engine *e) {
    q4p_pool *Q = q4p_of(e);
    return Q && Q->nw == 1 && qs_caps_mtp(__atomic_load_n(&Q->caps, __ATOMIC_ACQUIRE));
}

bool p36_pool_ramkv_supported(p36_engine *e) {
    q4p_pool *Q = q4p_of(e);
    if (!Q || Q->snap_off || Q->nw <= 0) return false;
    for (int k = 0; k < Q->nw; k++) {
        if (!qs_caps_ram_ckpt(__atomic_load_n(&Q->w_caps[k], __ATOMIC_ACQUIRE))) return false;
    }
    return true;
}

static int q4p_spec_refusal(q4p_pool *Q, char *err, size_t errlen) {
    if (!err || !errlen) return -1;
    if (!Q) snprintf(err, errlen, "pooled MTP needs --qpool");
    else if (Q->nw != 1)
        snprintf(err, errlen, "pooled MTP with two workers (3 stages) is not implemented: SPEC_COMMIT/REWIND replies on worker "
                              "A's socket collide with the relay thread");
    else snprintf(err, errlen, "pooled MTP needs a last-stage worker with an MTP head (started without --no-mtp, --mtp-draft > 1)");
    return -1;
}

/* s->q4p_extra = sample request (+ bias) + qs_spec_req {budget}. */
static int q4p_spec_extra(q4p_pool *Q, p36_session *s, const p36_remote_sample *rq, uint32_t budget, int forced,
                          char *err, size_t errlen) {
    if (rq && rq->json) {   /* JSON mode never speculates (the single-node path skips spec under json_mode too) */
        if (err && errlen) snprintf(err, errlen, "pooled MTP is refused for a response_format request");
        return -1;
    }
    if (q4p_build_extra(Q, s, rq, err, errlen) != 0) return -1;
    /* draft_cap: MTP by load (k drafts = k + 1 verify rows), 0 = the worker's own cap (the fixed-mode path) */
    const qs_spec_req sq = { budget, s->q4p_draft_cap, forced >= 0 ? QS_SQ_TOKEN : 0u, forced >= 0 ? (uint32_t)forced : 0u };
    memcpy(s->q4p_extra + s->q4p_extra_len, &sq, sizeof(sq));
    s->q4p_extra_len += (uint32_t)sizeof(sq);
    return 0;
}

/* Sample-only spec step: sample (or take `forced`, >= 0) and draft, synchronously. */
static int q4p_spec_start_impl(p36_session *s, const p36_remote_sample *rq, uint32_t draft_cap, int forced,
                               p36_pool_spec_result *out, char *err, size_t errlen) {
    q4p_pool *Q = s ? q4p_of(s->engine) : NULL;
    if (!Q || !rq || !out || !p36_pool_spec_supported(s->engine)) return q4p_spec_refusal(Q, err, errlen);
    if (q4p_spec_extra(Q, s, rq, draft_cap, forced, err, errlen) != 0) return -1;
    pthread_mutex_lock(&Q->op_mu);
    const uint32_t slot = (uint32_t)s->q4p_slot, pos = (uint32_t)s->checkpoint.len;
    uint32_t idx = 0;
    if (q4p_is_broken(Q)) { if (err && errlen) snprintf(err, errlen, "pool broken"); goto fail; }
    if (!s->checkpoint_valid || !Q->used[slot] || pos != Q->remote_len[slot] || Q->cont_sess[slot]) {
        if (err && errlen) snprintf(err, errlen, "spec start at slot %u position %u does not match the workers' %u tokens", slot, pos, Q->remote_len[slot]);
        goto fail;
    }
    if (Q->mtp_end[slot] != pos) { pthread_mutex_unlock(&Q->op_mu); return -2; }   /* MTP KV hole, decode plain */
    if (Q->logits_pos[slot] != pos) {
        if (err && errlen) snprintf(err, errlen, "no logits on the last stage for slot %u position %u", slot, pos);
        goto fail;
    }
    if (q4p_send_sample_only(Q, s, &idx, err, errlen, true) != 0) goto fail;
    pthread_mutex_unlock(&Q->op_mu);
    {
        const double t_end = q4p_now_ms() + Q->dl_prefill;
        for (;;) {
            pthread_mutex_lock(&Q->mu);
            const bool done = Q->spec_valid[slot];
            pthread_mutex_unlock(&Q->mu);
            if (done) break;
            if (q4p_is_broken(Q)) { if (err && errlen) snprintf(err, errlen, "pool broken"); return -1; }
            if (q4p_now_ms() > t_end) { q4p_set_broken(Q, "last-stage spec start reply deadline"); if (err && errlen) snprintf(err, errlen, "spec start reply deadline"); return -1; }
            struct pollfd p = { Q->fd[Q->nw - 1], POLLIN, 0 };
            (void)poll(&p, 1, 2);
            pthread_mutex_lock(&Q->op_mu);
            const int pr = q4p_pump(Q, false);
            pthread_mutex_unlock(&Q->op_mu);
            if (pr < 0) { if (err && errlen) snprintf(err, errlen, "pool broken"); return -1; }
        }
    }
    (void)idx;
    qs_spec_res res;
    if (!q4p_spec_reply(Q, slot, &res) || res.status != 0 || res.rows != 0u) {
        if (err && errlen) snprintf(err, errlen, "the last stage returned no spec start result");
        return -1;
    }
    if (res.flags & QS_SR_HOLE) {   /* the worker's watermark says hole although our mirror did not: trust the worker */
        pthread_mutex_lock(&Q->mu);
        Q->mtp_end[slot] = res.mtp_kv_end;
        pthread_mutex_unlock(&Q->mu);
        return -2;
    }
    memset(out, 0, sizeof(*out));
    out->next_t0 = res.next_t0;
    out->close_rank = res.close_rank;
    out->n_draft = res.n_draft <= (uint32_t)P36_POOL_SPEC_MAX_DRAFT ? (int)res.n_draft : 0;
    for (int i = 0; i < out->n_draft; i++) out->drafts[i] = res.drafts[i];
    out->rng_after = res.rng_after;
    out->rng_accepted = res.rng_accepted;
    out->rng_sampled = res.rng_sampled;
    out->flags = res.flags;
    return 0;
fail:
    pthread_mutex_unlock(&Q->op_mu);
    return -1;
}

int p36_pool_spec_start(p36_session *s, const p36_remote_sample *rq, uint32_t draft_cap, p36_pool_spec_result *out,
                        char *err, size_t errlen) {
    return q4p_spec_start_impl(s, rq, draft_cap, -1, out, err, errlen);
}

int p36_pool_spec_redraft(p36_session *s, int token, const p36_remote_sample *rq, uint32_t draft_cap,
                          p36_pool_spec_result *out, char *err, size_t errlen) {
    if (token < 0) { if (err && errlen) snprintf(err, errlen, "redraft needs a token"); return -1; }
    return q4p_spec_start_impl(s, rq, draft_cap, token, out, err, errlen);
}

int p36_pool_spec_submit(p36_session *s, const int *verify, int n, const p36_remote_sample *rq, uint32_t draft_cap,
                         char *err, size_t errlen) {
    q4p_pool *Q = s ? q4p_of(s->engine) : NULL;
    if (!Q || !rq || !verify || !p36_pool_spec_supported(s->engine)) return q4p_spec_refusal(Q, err, errlen);
    if (n < 1 || n > (int)QS_MAX_VERIFY) { if (err && errlen) snprintf(err, errlen, "spec cycle of %d rows (1..%u)", n, QS_MAX_VERIFY); return -1; }
    if (q4p_spec_extra(Q, s, rq, draft_cap, -1, err, errlen) != 0) return -1;
    int rc = -1;
    pthread_mutex_lock(&Q->op_mu);
    const uint32_t pos = (uint32_t)s->checkpoint.len;
    const uint32_t slot = (uint32_t)s->q4p_slot;
    uint32_t idx = 0;
    if (q4p_is_broken(Q)) { if (err && errlen) snprintf(err, errlen, "pool broken"); goto out; }
    if (!s->checkpoint_valid || s->q4p_slot < 0 || !Q->used[slot] || pos != Q->remote_len[slot] || Q->cont_sess[slot]) {
        if (err && errlen) snprintf(err, errlen, "spec cycle for slot %d at position %u does not continue the workers' tokens", s->q4p_slot, pos);
        goto out;
    }
    if (Q->mtp_end[slot] != pos) { rc = -2; goto out; }   /* MTP KV hole */
    if (pos + (uint32_t)n > (uint32_t)s->ctx_size) { if (err && errlen) snprintf(err, errlen, "context exhausted"); goto out; }
    if (!p36_session_reserve_kv(s, pos + (uint32_t)n, pos)) { if (err && errlen) snprintf(err, errlen, "failed to grow KV cache"); goto out; }
    s->q4p_pref_valid = false;
    for (int i = 0; i < n; i++) Q->spec_v[slot][i] = verify[i];
    Q->spec_n[slot] = (uint32_t)n;
    Q->spec_pos[slot] = pos;
    Q->spec_out_valid[slot] = false;
    if (!q4p_spec_send(Q, s, verify, (uint32_t)n, pos, n >= 2, true, &idx)) { if (err && errlen) snprintf(err, errlen, "spec submit failed"); goto out; }
    Q->remote_len[slot] = n == 1 ? pos + 1u : pos;   /* a verify commits at finish */
    Q->cont_sess[slot] = s;
    Q->cont_tok[slot] = verify[0];
    Q->cont_kind[slot] = Q4P_K_SPEC;
    Q->cont_t[slot] = q4p_now_ms();
    Q->cont_n++;
    rc = 0;
out:
    pthread_mutex_unlock(&Q->op_mu);
    return rc;
}

int p36_pool_spec_take(p36_session *s, p36_pool_spec_result *out) {
    q4p_pool *Q = s ? q4p_of(s->engine) : NULL;
    if (!Q || !out || s->q4p_slot < 0 || (uint32_t)s->q4p_slot >= QS_MAX_SLOTS) return -1;
    const uint32_t slot = (uint32_t)s->q4p_slot;
    if (!Q->spec_out_valid[slot]) return -1;
    *out = Q->spec_out[slot];
    Q->spec_out_valid[slot] = false;
    return 0;
}

/* QS_SPEC_* control frame to every worker with the ring empty (the reply is an int32, not a STEP result). op_mu held.
 * Returns the first nonzero worker status, 0, or -1000 when the transport failed (the pool is then broken). */
static int q4p_spec_ctl_all(q4p_pool *Q, uint32_t type, const qs_spec_ctl *c) {
    if (!q4p_quiesce(Q)) return -1000;
    int rc = 0;
    for (int k = 0; k < Q->nw; k++) {
        if (q4p_send(Q, Q->fd[k], type, c, sizeof(*c), Q->dl_ctrl, false) != 0) { q4p_set_broken(Q, "spec control send failed"); return -1000; }
        uint32_t t = 0;
        size_t len = 0;
        uint8_t buf[512];
        if (q4p_recv(Q, Q->fd[k], Q->dl_ctrl, &t, buf, sizeof(buf), &len, false) != 0) { q4p_set_broken(Q, "spec control reply"); return -1000; }
        if (t == P36_RPC_MSG_ERROR) {
            char why[256];
            q4p_err_frame(why, sizeof(why), q4p_who(Q, k), buf, len);
            q4p_set_broken(Q, why);
            return -1000;
        }
        int32_t v = 0;
        if (t != P36_RPC_MSG_RESULT || len != sizeof(v)) { q4p_set_broken(Q, "bad spec control reply"); return -1000; }
        memcpy(&v, buf, sizeof(v));
        if (v != 0 && rc == 0) rc = v;
    }
    return rc;
}

/* p36_session_rewind on a pool session (core_19 hook): a cut inside the last committed spec cycle rewinds S1 and every
 * worker cheaply (QS_SPEC_REWIND). true = handled (the session is at pos, or invalidated when a stage failed: the next
 * request restarts at position 0). false = not inside the tail: the caller's full resync. */
static bool q4pool_rewind_tail(p36_session *s, int pos) {
    q4p_pool *Q = q4p_of(s->engine);
    if (!Q || s->q4p_slot < 0 || (uint32_t)s->q4p_slot >= QS_MAX_SLOTS) return false;
    if (!s->spec_tail_valid || getenv("P36_REWIND_FULL") || s->spec_tail_commit <= 0 ||
        s->checkpoint.len != (int)s->spec_tail_start + s->spec_tail_commit ||
        pos < (int)s->spec_tail_start || pos >= s->checkpoint.len) return false;
    const uint32_t slot = (uint32_t)s->q4p_slot;
    const uint32_t start = s->spec_tail_start, keep = (uint32_t)pos - start;
    char err[256] = {0};
    pthread_mutex_lock(&Q->op_mu);
    bool ok = !q4p_is_broken(Q) && !Q->cont_sess[slot] && Q->remote_len[slot] == (uint32_t)s->checkpoint.len;
    if (ok) ok = p36_qwen4_stage_rewind(s->engine, s, 0u, Q->cut[0], keep, err, sizeof(err)) == 0;
    if (ok) {
        const qs_spec_ctl c = { slot, start, Q->spec_n[slot], keep };
        const int rc = q4p_spec_ctl_all(Q, QS_SPEC_REWIND, &c);
        if (rc != 0) { snprintf(err, sizeof(err), "worker rewind status %d", rc); ok = false; }
    }
    pthread_mutex_lock(&Q->mu);
    if (ok) {
        Q->remote_len[slot] = (uint32_t)pos;
        Q->mtp_end[slot] = qs_mtp_kv_rewind(Q->mtp_end[slot], start, keep);
        Q->logits_pos[slot] = keep > 0u ? (uint32_t)pos : UINT32_MAX;
    } else {
        Q->logits_pos[slot] = UINT32_MAX;
    }
    pthread_mutex_unlock(&Q->mu);
    pthread_mutex_unlock(&Q->op_mu);
    if (!ok) {
        fprintf(stderr, "p36 qpool: slot %u rewind to %d failed (%s): session invalidated, the next request restarts at 0\n",
                slot, pos, err[0] ? err : "pool busy or broken");
        p36_session_invalidate(s);
    }
    return true;
}

bool p36_pool_get_status(p36_engine *e, p36_pool_status *out) {
    P36X(if (p36x_pool_status(e, out)) return true;)
    q4p_pool *Q = q4p_of(e);
    if (!Q || !out) return false;
    memset(out, 0, sizeof(*out));
    out->nw = Q->nw;
    out->n_layers = P36_N_LAYER ? P36_N_LAYER : QS_N_LAYER;
    out->cuts[0] = Q->cut[0];
    out->cuts[1] = Q->cut[1];
    snprintf(out->addr[0], sizeof(out->addr[0]), "%s", Q->addr[0]);
    snprintf(out->addr[1], sizeof(out->addr[1]), "%s", Q->addr[1]);
    out->w_caps[0] = __atomic_load_n(&Q->w_caps[0], __ATOMIC_ACQUIRE);
    out->w_caps[1] = __atomic_load_n(&Q->w_caps[1], __ATOMIC_ACQUIRE);
    out->batch_on = q4p_batch_ok(Q);
    out->batch_max = Q->batch_max;
    pthread_mutex_lock(&Q->mu);
    out->broken = Q->broken != 0;
    snprintf(out->last_err, sizeof(out->last_err), "%s", Q->last_err);
    out->inflight_ring = Q->tail - Q->head;
    out->inflight_cont = Q->cont_n;
    for (uint32_t i = 0; i < QS_MAX_SLOTS; i++) {
        if (Q->used[i]) out->active_slots++;
    }
    out->reconnects = Q->reconnects;
    out->errors = Q->errors;
    pthread_mutex_unlock(&Q->mu);
    out->n_single = __atomic_load_n(&Q->n_single, __ATOMIC_RELAXED);
    for (uint32_t r = 2; r <= QS_MAX_BATCH && r < 5u; r++)
        out->n_groups[r] = __atomic_load_n(&Q->n_groups[r], __ATOMIC_RELAXED);
    out->prefill_chunks = __atomic_load_n(&Q->prefill_chunks, __ATOMIC_RELAXED);
    out->prefill_tokens = __atomic_load_n(&Q->prefill_tokens, __ATOMIC_RELAXED);
    out->decode_steps = __atomic_load_n(&Q->decode_steps, __ATOMIC_RELAXED);
    out->spec_cycles = __atomic_load_n(&Q->spec_cycles, __ATOMIC_RELAXED);
    out->spec_draft_tokens = __atomic_load_n(&Q->spec_draft_tokens, __ATOMIC_RELAXED);
    out->spec_accepted_tokens = __atomic_load_n(&Q->spec_accepted_tokens, __ATOMIC_RELAXED);
    out->spec_full_accepts = __atomic_load_n(&Q->spec_full_accepts, __ATOMIC_RELAXED);
    out->spec_replays = __atomic_load_n(&Q->spec_replays, __ATOMIC_RELAXED);
    out->bytes_tx = __atomic_load_n(&Q->bytes_tx, __ATOMIC_RELAXED);
    out->bytes_rx = __atomic_load_n(&Q->bytes_rx, __ATOMIC_RELAXED);
    return true;
}

void p36_pool_slot_info(p36_session *s, int *slot_out, uint32_t *remote_len_out, uint32_t *mtp_end_out) {
    if (slot_out) *slot_out = -1;
    if (remote_len_out) *remote_len_out = 0u;
    if (mtp_end_out) *mtp_end_out = 0u;
    q4p_pool *Q = s ? q4p_of(s->engine) : NULL;
    P36X(if (p36x_slot_info(s, slot_out, remote_len_out)) return;)
    if (!Q || s->q4p_slot < 0 || (uint32_t)s->q4p_slot >= QS_MAX_SLOTS) return;
    const uint32_t slot = (uint32_t)s->q4p_slot;
    if (slot_out) *slot_out = (int)slot;
    pthread_mutex_lock(&Q->mu);
    if (remote_len_out) *remote_len_out = Q->remote_len[slot];
    if (mtp_end_out) *mtp_end_out = Q->mtp_end[slot];
    pthread_mutex_unlock(&Q->mu);
}

#else  /* P36_NO_GPU: no stage forward, no pool */

static bool q4pool_open(p36_engine *e, const p36_engine_options *opt) {
    (void)e; (void)opt;
    fprintf(stderr, "p36 qpool: --qpool needs the Vulkan build\n");
    return false;
}
static void q4pool_close(p36_engine *e) { (void)e; }
static bool q4pool_register(p36_engine *e, p36_session *s) { (void)e; (void)s; return true; }
static void q4pool_unregister(p36_engine *e, p36_session *s) { (void)e; (void)s; }
static uint64_t q4pool_payload_bytes(p36_session *s) { (void)s; return 0; }
static int q4pool_payload_save(p36_session *s, FILE *fp, char *err, size_t errlen) {
    (void)s; (void)fp; if (err && errlen) snprintf(err, errlen, "no GPU"); return -ENOTSUP;
}
static int q4pool_payload_save_ram(p36_session *s, FILE *fp, char *err, size_t errlen) {
    (void)s; (void)fp; if (err && errlen) snprintf(err, errlen, "no GPU"); return -ENOTSUP;
}
static int q4pool_payload_load(p36_session *s, FILE *fp, uint64_t bytes, char *err, size_t errlen) {
    (void)s; (void)fp; (void)bytes; if (err && errlen) snprintf(err, errlen, "no GPU"); return -ENOTSUP;
}
int p36_pool_rewind(p36_session *s, int keep) { (void)s; (void)keep; return -1; }
int p36_pool_mark_prompt(p36_session *s, bool pinned) { (void)s; (void)pinned; return -ENOTSUP; }
static int q4p_reusable_prefix(const p36_session *s, int common, int prompt_len) {
    (void)s; (void)common; (void)prompt_len;
    return 0;
}
bool p36_qpool_available(void) { return false; }
bool p36_pool_decode_supported(p36_engine *e) { (void)e; return false; }
int p36_pool_decode_submit(p36_session *s, int token, char *err, size_t errlen) {
    (void)s; (void)token; if (err && errlen) snprintf(err, errlen, "no GPU"); return 1;
}
int p36_pool_decode_submit_many(p36_engine *e, p36_session **ss, const int *tokens, int n, int *rc, char *errs, size_t errlen) {
    (void)e; (void)ss; (void)tokens;
    for (int i = 0; i < n; i++) { rc[i] = 1; if (errs && errlen) snprintf(errs + (size_t)i * errlen, errlen, "no GPU"); }
    return 0;
}
int p36_pool_batch_rows(p36_engine *e) { (void)e; return 1; }
int p36_pool_batch_want(p36_engine *e, int pending) { (void)e; (void)pending; return 0; }
int p36_pool_decode_wait_next(p36_engine *e, int timeout_ms, p36_session **out) { (void)e; (void)timeout_ms; if (out) *out = NULL; return -1; }
int p36_pool_decode_finish(p36_session *s, char *err, size_t errlen) { (void)s; if (err && errlen) snprintf(err, errlen, "no GPU"); return 1; }
int p36_pool_prefill_settle(p36_engine *e) { (void)e; return 0; }
bool p36_pool_head_remote(p36_engine *e) { (void)e; return false; }
bool p36_pool_json_supported(p36_engine *e) { (void)e; return false; }
int p36_pool_sample_arm(p36_session *s, const p36_remote_sample *rq, char *err, size_t errlen) {
    (void)s; (void)rq; if (err && errlen) snprintf(err, errlen, "no GPU"); return -1;
}
int p36_pool_sample_take(p36_session *s, p36_remote_sample_result *out) { (void)s; (void)out; return -1; }
int p36_pool_sample_now(p36_session *s, const p36_remote_sample *rq, p36_remote_sample_result *out, char *err, size_t errlen) {
    (void)s; (void)rq; (void)out; if (err && errlen) snprintf(err, errlen, "no GPU"); return -1;
}
void p36_pool_session_set_mtp(p36_session *s, bool on) { (void)s; (void)on; }
bool p36_pool_spec_supported(p36_engine *e) { (void)e; return false; }
void p36_pool_session_set_draft_cap(p36_session *s, uint32_t verify_rows) { (void)s; (void)verify_rows; }
int p36_pool_mtp_draft_tokens(p36_engine *e) { (void)e; return 0; }
bool p36_pool_batch_mtp(p36_engine *e) { (void)e; return false; }
bool p36_pool_ramkv_supported(p36_engine *e) { (void)e; return false; }
int p36_pool_spec_start(p36_session *s, const p36_remote_sample *rq, uint32_t draft_cap, p36_pool_spec_result *out,
                        char *err, size_t errlen) {
    (void)s; (void)rq; (void)draft_cap; (void)out; if (err && errlen) snprintf(err, errlen, "no GPU"); return -1;
}
int p36_pool_spec_submit(p36_session *s, const int *verify, int n, const p36_remote_sample *rq, uint32_t draft_cap,
                         char *err, size_t errlen) {
    (void)s; (void)verify; (void)n; (void)rq; (void)draft_cap; if (err && errlen) snprintf(err, errlen, "no GPU"); return -1;
}
int p36_pool_spec_take(p36_session *s, p36_pool_spec_result *out) { (void)s; (void)out; return -1; }
int p36_pool_spec_redraft(p36_session *s, int token, const p36_remote_sample *rq, uint32_t draft_cap,
                          p36_pool_spec_result *out, char *err, size_t errlen) {
    (void)s; (void)token; (void)rq; (void)draft_cap; (void)out; if (err && errlen) snprintf(err, errlen, "no GPU"); return -1;
}
bool p36_pool_get_status(p36_engine *e, p36_pool_status *out) { (void)e; (void)out; return false; }
void p36_pool_slot_info(p36_session *s, int *slot_out, uint32_t *remote_len_out, uint32_t *mtp_end_out) {
    (void)s;
    if (slot_out) *slot_out = -1;
    if (remote_len_out) *remote_len_out = 0u;
    if (mtp_end_out) *mtp_end_out = 0u;
}

#endif

int p36_session_reusable_prefix(p36_session *s, int common, int prompt_len) {
    if (!s || !s->engine || !s->checkpoint_valid || common <= 0 || prompt_len <= 0) return 0;
    const int live = s->checkpoint.len;
    if (common > live) common = live;
    if (common > prompt_len) common = prompt_len;
    if (common == live && prompt_len >= live) return live;
    if (s->engine->qpool) return q4p_reusable_prefix(s, common, prompt_len);
    P36X(if (p36x_session_on(s)) return p36x_reusable_prefix(s, common, prompt_len);)
    if (s->engine->variant == P36_VARIANT_QWEN4EXP) return q4w_reusable_prefix(s, common, prompt_len);
    if (s->engine->variant == P36_VARIANT_MUSE_GLIMMER && p36_engine_uses_vulkan_runtime(s->engine)) {
        const int pos = common < prompt_len ? common : prompt_len - 1;
        const int win = 2048, ring = (int)P36_MG_SWA_RING(2048u);
        if (pos > 0 && pos < live && !(live > ring && live - pos > ring - win)) return pos;
    }
    return 0;
}
