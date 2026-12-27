/* core_inkling2_pool.inc: pool client inside the engine (docs/distributed-inference.md).
 *
 * With --pool-connect the engine runs only layers [0,cut) plus the final mix and LM head locally and sends the boundary at layer `cut` to a
 * remote worker (p36-stage --role worker --head-local) that runs layers [cut,48) and returns the boundary at layer 48.  The hook sits in
 * p36_inkling2_forward_rows, so every decode and prefill path of the server (single session, native batch, prefill chunks, GPU sampler)
 * works unchanged: the logits come out in the same GPU tensor as always.
 *
 * Each local session owns one slot on the worker (ink->pool_slot).  The worker slot is created when a session starts at position 0 and must
 * follow the session by append only: p36_session_sync already resets a session whenever the new prompt does not extend its history, so a
 * rollback never reaches the pool except through p36_session_rewind, which also re-prefills from 0.  A slot that is out of sync is refused
 * (no silent wrong output).
 *
 * Failure: the RPC to the worker fails, stalls past the step deadline, or the worker reports an error.  The client raises the DEGRADED alert
 * (P36_POOL_ALERT_CMD), reconnects (primary, then the spare after the grace period, P36_POOL_SPARE_START_CMD once for an on-demand spare),
 * re-syncs every live session from its token history (a full re-prefill through the pool, the same path as a new prompt) and retries the call.
 * The pause is bounded by the budget (default 120 s), after which the call fails and the request gets an error.
 *
 * Not supported with the pool (refused at startup): MTP, disk KV cache.  Vision sessions cannot be replayed after a recovery and are dropped.
 */
#include "p36_rpc.h"
#include <pthread.h>
#include <unistd.h>

#define P36_POOL_MAX_SLOTS 8
#define P36_POOL_CHUNK 1024u                              /* tokens per remote prefill call, keeps every frame well under the 64 MiB cap */
#define P36_POOL_BUF (48u * 1024u * 1024u + 64u * 1024u)   /* 1024 tokens x 5 vectors of layer 48 = 45 MiB */
#define P36_POOL_MSG_CREATE  6u                          /* wire messages of p36_stage.c */
#define P36_POOL_MSG_PREFILL 7u
#define P36_POOL_MSG_WORK2   9u
#define P36_POOL_MSG_CKPT    10u
#define P36_POOL_MSG_RESTORE 11u
#include "p36_ckpt.h"
#include <sys/socket.h>

static int p36_session_prefill_range(p36_session *s, const p36_tokens *prompt, int start, char *err, size_t errlen);   /* core_18 */

typedef struct { uint32_t slot, ctx, n_tok; } p36_pool_create_t;
typedef struct { uint32_t slot, n_tok, want_logits, bnd_bytes; } p36_pool_prefill_t;
typedef struct { int32_t tokens[4]; uint32_t slots[4]; uint32_t n_rows; } p36_pool_work2_t;
typedef struct { uint32_t slot, rows; uint64_t hash; } p36_pool_ckpt_t;
typedef struct { uint32_t slot, ctx, rows, pad; uint64_t hash; } p36_pool_restore_t;

/* A prefill chunk that was sent but whose reply has not been consumed yet (pipelined across forward calls). */
typedef struct {
    uint32_t sub, slot;
    uint64_t seq;               /* order of the hand-over, 1 and up */
    bool want_logits, discard;  /* discard: the session was reset or freed, the reply is consumed and nothing is applied */
    p36_ink_row row;
    p36_ink_fwd f;              /* the session's model and scratch pointers at the time (the row pointer is replaced at finish) */
    int toks[P36_POOL_CHUNK];
} p36_pool_pend_t;

typedef struct p36_ink_pool {
    p36_engine *e;
    int fd;
    char host[2][64];
    int port[2], n_targets, target;
    uint32_t cut, cut_end;                               /* worker holds [cut,cut_end); cut_end == n_logical: single cut */
    bool ring;                                           /* cut_end < n_logical: this node runs [cut_end,n) and the head */
    int budget_s, grace_s;
    uint8_t secret[256];
    size_t secret_len;
    uint64_t fingerprint;
    int32_t remote_len[P36_POOL_MAX_SLOTS];             /* tokens the worker slot holds, -1 = not created yet */
    p36_session *sess[P36_POOL_MAX_SLOTS];
    bool in_recovery, spare_started;
    double recover_deadline_ms;                          /* absolute time by which the running recovery must be done */
    uint8_t *msg, *msg2, *rep;
    float *host_vec;                                     /* staging for one boundary: (1 + MAX_BLOCKS) vectors */
    char last_err[256];
    int events;
    /* per-stage checkpoints of the local slice [0,cut), the worker keeps its own */
    char ckpt_dir[256];
    int ckpt_interval;
    uint64_t ckpt_cap_bytes;
    bool worker_ckpt;
    p36_ckpt_store *cstore[P36_POOL_MAX_SLOTS];
    p36_ckpt_store *cstore2[P36_POOL_MAX_SLOTS];         /* ring: the master's second range [cut_end,n) */
    uint32_t ckpt_last[P36_POOL_MAX_SLOTS], ckpt_try[P36_POOL_MAX_SLOTS];
    int ckpt_taken, ckpt_restored;
    bool prof; double pf_head, pf_pack, pf_send, pf_wait, pf_fin, pf_t0, pf_start; int pf_n;   /* P36_POOL_PROF */
    p36_pool_pend_t pend[4];                             /* chunks in flight, oldest first, of any session */
    int pend_n, pend_slot;
    uint64_t pend_seq, pend_done;                        /* last sequence number handed out / finished */
    void *snd;                                           /* p36_pool_sender_t of the pipelined prefill: chunk i is sent while i-1 is finished and i+1 is headed */
    pthread_t snd_th;
    int snd_buf;
    p36_inkling2_scratch tail_sc;                        /* ring: scratch of the deferred tail layers, owned here because the engine frees the prefill scratch on any one-token call */
    bool tail_sc_ok;
} p36_ink_pool;

static void p36_pool_note(p36_ink_pool *P, const char *what, int rc) {
    snprintf(P->last_err, sizeof(P->last_err), "%s: %s", what, p36_rpc_strerror(rc));
    fprintf(stderr, "p36 pool: %s\n", P->last_err);
}

/* Alert hook: the engine makes no network call, the operator's command decides (mail, push, chat). */
static void p36_pool_alert(p36_ink_pool *P, const char *event) {
    const char *cmd = getenv("P36_POOL_ALERT_CMD");
    if (!cmd || !cmd[0]) return;
    char msg[512];
    snprintf(msg, sizeof(msg), "p36-server pool %s: %s", event, P->last_err[0] ? P->last_err : "no detail recorded");
    setenv("P36_POOL_ALERT_MSG", msg, 1);
    setenv("P36_POOL_ALERT_ROLE", "server", 1);
    (void)system(cmd);
}

static void p36_pool_drop_connection(p36_ink_pool *P) {
    if (P->fd >= 0) { close(P->fd); P->fd = -1; }
    for (int i = 0; i < P36_POOL_MAX_SLOTS; i++) P->remote_len[i] = -1;
}

/* Connect, HELLO, optional secret handshake. 0 or a negative RPC code. */
static int p36_pool_connect_once(p36_ink_pool *P, int target) {
    p36_engine *e = P->e;
    const p36_inkling2_hparams *hp = (const p36_inkling2_hparams *)e->ink_hparams;
    int fd = p36_rpc_connect(P->host[target], P->port[target], 2000);
    if (fd < 0) return fd;
    P->fd = fd;
    p36_rpc_hello local, peer;
    memset(&local, 0, sizeof(local));
    memset(&peer, 0, sizeof(peer));
    local.version = P36_RPC_VERSION;
    local.n_logical_layer = hp->n_logical_layer;
    local.n_embd = hp->n_embd;
    local.n_vocab = (uint32_t)p36_engine_vocab_size(e);
    local.loop_start = hp->loop_start; local.loop_end = hp->loop_end; local.loop_count = hp->loop_count;
    local.il_start = 0u; local.il_end = P->cut;
    if (P->ring) { local.il2_start = P->cut_end; local.il2_end = hp->n_logical_layer; }
    local.ctx_size = (uint32_t)e->context_size;
    local.prefill_cap = p36_engine_prefill_chunk(e);
    local.fingerprint_lo = (uint32_t)(P->fingerprint & 0xFFFFFFFFu);
    local.fingerprint_hi = (uint32_t)(P->fingerprint >> 32);
    local.flags = P36_RPC_HF_BATCH_MAX4 | P36_RPC_HF_HEAD_LOCAL | (P->ring ? P36_RPC_HF_RING : 0u) | (P->secret_len ? P36_RPC_HF_AUTH : 0u);
    p36_rpc_opts ho = { .deadline_ms = 10000 };
    int rc = p36_rpc_send_hello(fd, &local, &ho);
    if (rc == 0) rc = p36_rpc_recv_hello(fd, &peer, &ho);
    if (rc == 0) rc = p36_rpc_hello_validate(&local, &peer);
    if (rc == P36_RPC_E_DIMS) {
        fprintf(stderr, "p36 pool: dims mismatch local(embd=%u,nl=%u,vocab=%u,loop=%u..%ux%u,stages=%u,flags=0x%x) vs peer(embd=%u,nl=%u,vocab=%u,loop=%u..%ux%u,stages=%u,flags=0x%x)\n",
                local.n_embd, local.n_logical_layer, local.n_vocab, local.loop_start, local.loop_end, local.loop_count, local.n_stages, local.flags,
                peer.n_embd, peer.n_logical_layer, peer.n_vocab, peer.loop_start, peer.loop_end, peer.loop_count, peer.n_stages, peer.flags);
    }
    if (rc == 0 && P->secret_len) {
        rc = p36_rpc_auth_connect(fd, P->secret, P->secret_len, &local, &peer, &ho);
        if (rc != 0) rc = P36_RPC_E_AUTH;
    }
    if (rc != 0) { close(fd); P->fd = -1; return rc; }
    P->target = target;
    for (int i = 0; i < P36_POOL_MAX_SLOTS; i++) P->remote_len[i] = -1;
    return 0;
}

/* Attach with retries until the deadline: the primary first, after the grace period the spare and the primary in turn. */
static int p36_pool_attach(p36_ink_pool *P, double deadline_ms) {
    const double t0 = p36_stage_now_ms();
    int rc = P36_RPC_E_TIMEOUT, flip = 0;
    while (p36_stage_now_ms() < deadline_ms) {
        int target = 0;
        if (P->n_targets > 1 && p36_stage_now_ms() - t0 >= (double)P->grace_s * 1000.0) {
            target = (flip++ & 1) ? 0 : 1;
            if (!P->spare_started) {
                P->spare_started = true;
                const char *cmd = getenv("P36_POOL_SPARE_START_CMD");
                if (cmd && cmd[0]) { fprintf(stderr, "p36 pool: starting the spare with P36_POOL_SPARE_START_CMD\n"); (void)system(cmd); }
            }
        }
        rc = p36_pool_connect_once(P, target);
        if (rc == 0) return 0;
        if ((rc <= P36_RPC_E_VERSION && rc >= P36_RPC_E_RANGE) || rc == P36_RPC_E_AUTH) {   /* configuration errors are not retried */
            p36_pool_note(P, "attach refused", rc);
            return rc;
        }
        struct timespec ts = { 1, 0 };
        nanosleep(&ts, NULL);
    }
    return rc;
}

static int p36_pool_flush(p36_ink_pool *P, bool discard);   /* defined with the pipelined prefill below */
struct p36_ink_pool;
static void p36_pool_snd_halt(struct p36_ink_pool *P);

static bool p36_ink_pool_open(p36_engine *e, const p36_engine_options *opt) {
    if (e->variant != P36_VARIANT_INKLING2_LOOP) { fprintf(stderr, "p36 pool: only Inkling-2 models can use --pool-connect\n"); return false; }
    p36_ink_pool *P = (p36_ink_pool *)calloc(1, sizeof(*P));
    if (!P) return false;
    P->e = e; P->fd = -1; P->cut = opt->pool_cut ? opt->pool_cut : 6u;
    {
        const p36_inkling2_hparams *hp0 = (const p36_inkling2_hparams *)e->ink_hparams;
        P->cut_end = (opt->pool_cut_end > 0u && opt->pool_cut_end < hp0->n_logical_layer) ? opt->pool_cut_end : hp0->n_logical_layer;
        P->ring = P->cut_end < hp0->n_logical_layer;
        if (!p36_inkling2_cut_legal(hp0, P->cut) || (P->ring && !p36_inkling2_cut_legal(hp0, P->cut_end)) || P->cut >= P->cut_end) {
            fprintf(stderr, "p36 pool: the split [%u,%u) is not legal for this model\n", P->cut, P->cut_end);
            free(P);
            return false;
        }
    }
    P->budget_s = opt->pool_budget_s > 0 ? opt->pool_budget_s : 120;
    P->grace_s = opt->pool_grace_s >= 0 ? opt->pool_grace_s : 10;
    if (opt->pool_ckpt_dir && opt->pool_ckpt_dir[0]) {
        snprintf(P->ckpt_dir, sizeof(P->ckpt_dir), "%s", opt->pool_ckpt_dir);
        P->ckpt_interval = opt->pool_ckpt_interval > 0 ? opt->pool_ckpt_interval : 4096;
        P->ckpt_cap_bytes = opt->pool_ckpt_max_gb > 0.0 ? (uint64_t)(opt->pool_ckpt_max_gb * 1073741824.0) : 0u;
        P->worker_ckpt = true;
    }
    const char *targets[2] = { opt->pool_connect, opt->pool_spare };
    for (int i = 0; i < 2; i++) {
        if (!targets[i]) continue;
        const char *colon = strrchr(targets[i], ':');
        if (!colon || colon == targets[i] || (size_t)(colon - targets[i]) >= sizeof(P->host[0]) || atoi(colon + 1) <= 0) {
            fprintf(stderr, "p36 pool: bad address '%s', expected HOST:PORT\n", targets[i]);
            free(P);
            return false;
        }
        memcpy(P->host[P->n_targets], targets[i], (size_t)(colon - targets[i]));
        P->port[P->n_targets] = atoi(colon + 1);
        P->n_targets++;
    }
    if (opt->pool_secret_file) {
        int n = p36_rpc_load_secret(opt->pool_secret_file, P->secret, sizeof(P->secret));
        if (n < 0) {
            fprintf(stderr, "p36 pool: --pool-auth-secret-file %s: %s (must exist, be non-empty and not readable by group or others)\n",
                    opt->pool_secret_file, p36_rpc_strerror(n));
            free(P);
            return false;
        }
        P->secret_len = (size_t)n;
    }
    P->fingerprint = p36_rpc_model_fingerprint(opt->model_path);
    P->msg = (uint8_t *)malloc(P36_POOL_BUF);
    P->msg2 = (uint8_t *)malloc(P36_POOL_BUF);
    P->rep = (uint8_t *)malloc(P36_POOL_BUF);
    P->host_vec = (float *)malloc((size_t)(1u + P36_RPC_MAX_BLOCKS) * P36_POOL_CHUNK * 2304u * sizeof(float));
    if (!P->fingerprint || !P->msg || !P->msg2 || !P->rep || !P->host_vec) {
        fprintf(stderr, "p36 pool: cannot fingerprint the model file or allocate buffers\n");
        free(P->msg); free(P->msg2); free(P->rep); free(P->host_vec); free(P);
        return false;
    }
    for (int i = 0; i < P36_POOL_MAX_SLOTS; i++) P->remote_len[i] = -1;
    const double t0 = p36_stage_now_ms();
    int rc = p36_pool_attach(P, t0 + (double)P->budget_s * 1000.0);
    if (rc != 0) {
        fprintf(stderr, "p36 pool: cannot attach to the worker within %d s: %s\n", P->budget_s, p36_rpc_strerror(rc));
        free(P->msg); free(P->msg2); free(P->rep); free(P->host_vec); free(P);
        return false;
    }
    fprintf(stderr, "p36 pool: attached to %s:%d after %.0f ms, cut %u, head and sampler on this node\n",
            P->host[P->target], P->port[P->target], p36_stage_now_ms() - t0, P->cut);
    e->pool = P;
    return true;
}

static void p36_ink_pool_close(p36_engine *e) {
    p36_ink_pool *P = e ? (p36_ink_pool *)e->pool : NULL;
    if (!P) return;
    if (P->pend_n > 0 && P->fd >= 0) (void)p36_pool_flush(P, true);
    p36_pool_snd_halt(P);
    if (P->tail_sc_ok) { p36_gpu_synchronize(); p36_inkling2_scratch_free(&P->tail_sc); P->tail_sc_ok = false; }
    if (P->fd >= 0) {
        uint32_t sig = 0;
        p36_rpc_opts o = { .deadline_ms = 1000 };
        (void)p36_rpc_send(P->fd, P36_RPC_MSG_FREE, &sig, sizeof(sig), &o);
        close(P->fd);
    }
    for (int i = 0; i < P36_POOL_MAX_SLOTS; i++) { if (P->cstore[i]) p36_ckpt_close(P->cstore[i]); if (P->cstore2[i]) p36_ckpt_close(P->cstore2[i]); }
    free(P->msg); free(P->msg2); free(P->rep); free(P->host_vec); free(P);
    e->pool = NULL;
}

static bool p36_ink_pool_register(p36_engine *e, p36_session *s) {
    p36_ink_pool *P = (p36_ink_pool *)e->pool;
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    p36_inkling2_runtime *ink = rt ? (p36_inkling2_runtime *)rt->ink : NULL;
    if (!ink) return false;
    for (int i = 0; i < P36_POOL_MAX_SLOTS; i++) {
        if (!P->sess[i]) { P->sess[i] = s; ink->pool_slot = i; P->remote_len[i] = -1; return true; }
    }
    return false;
}

static void p36_ink_pool_unregister(p36_engine *e, p36_session *s) {
    p36_ink_pool *P = e ? (p36_ink_pool *)e->pool : NULL;
    if (!P) return;
    for (int i = 0; i < P36_POOL_MAX_SLOTS; i++) if (P->sess[i] == s) {
        for (int q = 0; q < P->pend_n; q++) if ((int)P->pend[q].slot == i) P->pend[q].discard = true;   /* the session goes away: its replies are consumed, nothing is applied */
        P->sess[i] = NULL; P->remote_len[i] = -1;
        if (P->cstore[i]) { p36_ckpt_close(P->cstore[i]); P->cstore[i] = NULL; p36_ckpt_remove(P->ckpt_dir, (uint32_t)i, 0u, P->cut); }
        if (P->cstore2[i]) { p36_ckpt_close(P->cstore2[i]); P->cstore2[i] = NULL; p36_ckpt_remove(P->ckpt_dir, (uint32_t)i, P->cut_end, P->e->ink_hparams ? ((const p36_inkling2_hparams *)P->e->ink_hparams)->n_logical_layer : 48u); }
        P->ckpt_last[i] = P->ckpt_try[i] = 0u;
    }
}

/* ---- one remote call ---- */
static p36_rpc_opts p36_pool_step_opts(const p36_ink_pool *P) {
    p36_rpc_opts so = { .deadline_ms = 10000 };
    if (P->in_recovery) {   /* bounded by what is left of the recovery budget, at most 120 s, at least 200 ms */
        double left = P->recover_deadline_ms - p36_stage_now_ms();
        if (left < 200.0) left = 200.0;
        if (left > 120000.0) left = 120000.0;
        so.deadline_ms = (int)left;
    }
    return so;
}

static int p36_pool_recv_reply(p36_ink_pool *P, uint32_t want_rep_type, size_t *rep_len, const p36_rpc_opts *so) {
    uint32_t rtype = 0;
    int rc = p36_rpc_recv(P->fd, &rtype, P->rep, P36_POOL_BUF, rep_len, so);
    if (rc != 0) { p36_pool_note(P, "receive failed", rc); return rc; }
    if (rtype == P36_RPC_MSG_ERROR) {
        int32_t code = 0;
        if (*rep_len >= sizeof(code)) memcpy(&code, P->rep, sizeof(code));
        snprintf(P->last_err, sizeof(P->last_err), "worker reported error %d: %.*s", (int)code,
                 (int)(*rep_len > 4u ? (*rep_len > 200u ? 200u : *rep_len - 4u) : 0u), (const char *)P->rep + 4);
        fprintf(stderr, "p36 pool: %s\n", P->last_err);
        return P36_RPC_E_IO;
    }
    if (rtype != want_rep_type) { snprintf(P->last_err, sizeof(P->last_err), "unexpected reply type %u", rtype); return 1; }
    return 0;
}

static int p36_pool_snd_wait_idle(p36_ink_pool *P);

static int p36_pool_rpc(p36_ink_pool *P, uint32_t type, size_t len, uint32_t want_rep_type, size_t *rep_len) {
    if (p36_pool_snd_wait_idle(P) != 0) { snprintf(P->last_err, sizeof(P->last_err), "send failed in the sender thread"); return P36_RPC_E_IO; }
    p36_rpc_opts so = p36_pool_step_opts(P);
    int rc = p36_rpc_send(P->fd, type, P->msg, len, &so);
    if (rc != 0) { p36_pool_note(P, "send failed", rc); return rc; }
    return p36_pool_recv_reply(P, want_rep_type, rep_len, &so);
}

static int p36_pool_slot_create(p36_ink_pool *P, uint32_t slot, uint32_t ctx) {
    p36_pool_create_t ch = { .slot = slot, .ctx = ctx, .n_tok = 0u };
    memcpy(P->msg, &ch, sizeof(ch));
    size_t rl = 0;
    int rc = p36_pool_rpc(P, P36_POOL_MSG_CREATE, sizeof(ch), P36_RPC_MSG_RESULT, &rl);
    if (rc != 0) return rc;
    int32_t ack = -1;
    if (rl != sizeof(ack)) return 1;
    memcpy(&ack, P->rep, sizeof(ack));
    if (ack != 0) { snprintf(P->last_err, sizeof(P->last_err), "worker refused slot %u", slot); return 1; }
    P->remote_len[slot] = 0;
    return 0;
}

/* Copy cur and the blocks of the staged state to the host and pack them as a boundary message after `off` bytes of prefix. */
static int p36_pool_pack_to(p36_ink_pool *P, p36_ink_fwd *f, bool prefill, const uint32_t *slots, uint8_t *dst, size_t off, size_t *bytes) {
    const uint32_t D = f->hp->n_embd, n = f->n_tok, gpu_stride = f->sc->cap * D;
    const uint64_t vec_bytes = (uint64_t)n * D * sizeof(float);
    p36_gpu_tensor *io = p36_ink_stage_io_get((uint64_t)(1u + P36_RPC_MAX_BLOCKS) * P36_POOL_CHUNK * D * sizeof(float));
    if (!io || f->n_blocks > P36_RPC_MAX_BLOCKS || !p36_gpu_tensor_copy(io, 0, f->sc->cur, 0, vec_bytes)) return 1;
    for (uint32_t b = 0; b < f->n_blocks; b++)
        if (!p36_gpu_tensor_copy(io, (uint64_t)(1u + b) * vec_bytes, f->sc->blocks_normed, (uint64_t)b * gpu_stride * sizeof(float), vec_bytes)) return 1;
    if (!p36_gpu_tensor_read(io, 0, P->host_vec, (1u + f->n_blocks) * vec_bytes)) return 1;
    p36_rpc_boundary_hdr hdr;
    p36_rpc_row_desc rd[P36_RPC_MAX_ROWS];
    memset(&hdr, 0, sizeof(hdr));
    hdr.il = (uint16_t)P->cut; hdr.pass = -1;
    hdr.n_rows = (uint8_t)(prefill ? 1u : f->n_row);
    hdr.n_tok = (uint16_t)n;
    hdr.n_blocks = (uint8_t)f->n_blocks; hdr.prelude_n_blocks = (uint8_t)f->prelude_n_blocks;
    hdr.dtype = P36_RPC_DTYPE_FP32;
    hdr.flags = prefill ? P36_RPC_F_PREFILL : 0u;
    for (uint32_t r = 0; r < hdr.n_rows; r++) { rd[r].slot_id = slots[r]; rd[r].pos = f->row[r].pos0; }
    return p36_rpc_boundary_pack(dst + off, P36_POOL_BUF - off, bytes, &hdr, rd, P->host_vec, P->host_vec + (size_t)n * D, n * D, D) == 0 ? 0 : 1;
}

/* Restore the boundary at layer cut_end (48 for the single cut) from the reply into the staged state. */
static int p36_pool_unpack(p36_ink_pool *P, p36_ink_fwd *f, bool prefill, size_t rep_len) {
    const uint32_t D = f->hp->n_embd, n = f->n_tok, gpu_stride = f->sc->cap * D;
    const uint64_t vec_bytes = (uint64_t)n * D * sizeof(float);
    p36_rpc_boundary_hdr hdr;
    p36_rpc_row_desc rd[P36_RPC_MAX_ROWS];
    if (p36_rpc_boundary_unpack_cap(P->rep, rep_len, &hdr, rd, P36_RPC_MAX_ROWS, P->host_vec, (size_t)n * D,
                                    P->host_vec + (size_t)n * D, (size_t)P36_RPC_MAX_BLOCKS * n * D, n * D, D) != 0) return 1;
    uint32_t eb = 0, ep = 0;
    if (hdr.dtype != P36_RPC_DTYPE_FP32 || !p36_inkling2_expected_blocks(f->hp, P->cut_end, &eb, &ep) ||
        hdr.n_blocks != eb || hdr.prelude_n_blocks != ep || hdr.il != P->cut_end ||
        hdr.n_rows != (prefill ? 1u : f->n_row) || hdr.n_tok != n || (prefill != ((hdr.flags & P36_RPC_F_PREFILL) != 0u))) return 1;
    p36_gpu_tensor *io = p36_ink_stage_io_get((uint64_t)(1u + P36_RPC_MAX_BLOCKS) * P36_POOL_CHUNK * D * sizeof(float));
    if (!io || !p36_gpu_tensor_write(io, 0, P->host_vec, (1u + hdr.n_blocks) * vec_bytes) ||
        !p36_gpu_tensor_copy(f->sc->cur, 0, io, 0, vec_bytes)) return 1;
    for (uint32_t b = 0; b < hdr.n_blocks; b++)
        if (!p36_gpu_tensor_copy(f->sc->blocks_normed, (uint64_t)b * gpu_stride * sizeof(float), io, (uint64_t)(1u + b) * vec_bytes, vec_bytes)) return 1;
    f->n_blocks = hdr.n_blocks; f->prelude_n_blocks = hdr.prelude_n_blocks; f->bank_n = 0;
    return 0;
}

typedef struct {
    p36_ink_pool *P;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    bool busy, stop, has_work;
    uint8_t *buf;
    size_t len;
    p36_rpc_opts so;
    int err;
} p36_pool_sender_t;

static void *p36_pool_sender_fn(void *arg) {
    p36_pool_sender_t *S = (p36_pool_sender_t *)arg;
    for (;;) {
        pthread_mutex_lock(&S->mu);
        while (!S->has_work && !S->stop) pthread_cond_wait(&S->cv, &S->mu);
        if (S->stop && !S->has_work) { pthread_mutex_unlock(&S->mu); break; }
        uint8_t *buf = S->buf;
        size_t len = S->len;
        p36_rpc_opts so = S->so;
        S->has_work = false;
        pthread_mutex_unlock(&S->mu);

        int rc = p36_rpc_send(S->P->fd, P36_POOL_MSG_PREFILL, buf, len, &so);

        pthread_mutex_lock(&S->mu);
        if (rc != 0 && S->err == 0) S->err = rc;
        S->busy = false;
        pthread_cond_broadcast(&S->cv);
        pthread_mutex_unlock(&S->mu);
    }
    return NULL;
}

/* Persistent sender of the pipelined prefill. Halt it (it may be blocked in a send) before the connection is replaced. */
static bool p36_pool_snd_start(p36_ink_pool *P) {
    if (P->snd) return true;
    p36_pool_sender_t *S = (p36_pool_sender_t *)calloc(1, sizeof(*S));
    if (!S) return false;
    S->P = P;
    pthread_mutex_init(&S->mu, NULL);
    pthread_cond_init(&S->cv, NULL);
    if (pthread_create(&P->snd_th, NULL, p36_pool_sender_fn, S) != 0) { pthread_cond_destroy(&S->cv); pthread_mutex_destroy(&S->mu); free(S); return false; }
    P->snd = S;
    return true;
}

static int p36_pool_snd_wait_idle(p36_ink_pool *P) {   /* returns the sticky send error of the sender thread, 0 if none */
    if (!P->snd) return 0;
    p36_pool_sender_t *S = (p36_pool_sender_t *)P->snd;
    pthread_mutex_lock(&S->mu);
    while (S->busy) pthread_cond_wait(&S->cv, &S->mu);
    int e = S->err;
    pthread_mutex_unlock(&S->mu);
    return e;
}

static void p36_pool_snd_halt(p36_ink_pool *P) {
    if (!P->snd) return;
    p36_pool_sender_t *S = (p36_pool_sender_t *)P->snd;
    if (P->fd >= 0) shutdown(P->fd, SHUT_RDWR);   /* a send blocked on a dead peer returns */
    pthread_mutex_lock(&S->mu);
    S->stop = true;
    pthread_cond_broadcast(&S->cv);
    pthread_mutex_unlock(&S->mu);
    pthread_join(P->snd_th, NULL);
    pthread_cond_destroy(&S->cv);
    pthread_mutex_destroy(&S->mu);
    free(S);
    P->snd = NULL;
}

/* Windowed prefill (2 chunks in flight with a dedicated sender thread): overlaps local [0,cut) with worker [cut,48). */
static int p36_pool_prefill_windowed(p36_ink_pool *P, p36_ink_fwd *f, const uint32_t *slots, const int *tokens,
                                     const float *embeddings, p36_gpu_tensor *stage, p36_gpu_tensor *logits_out, bool all_rows) {
    const uint32_t D = f->hp->n_embd, total = f->n_tok;
    p36_pool_sender_t S;
    memset(&S, 0, sizeof(S));
    S.P = P;
    pthread_mutex_init(&S.mu, NULL);
    pthread_cond_init(&S.cv, NULL);
    pthread_t sthr;
    if (pthread_create(&sthr, NULL, p36_pool_sender_fn, &S) != 0) {
        pthread_cond_destroy(&S.cv);
        pthread_mutex_destroy(&S.mu);
        return 1;
    }

    uint8_t *sbuf[2] = { P->msg, P->msg2 };
    int buf_idx = 0, in_flight = 0, rc = 0;
    size_t last_rep_len = 0;
    uint32_t last_off = 0, last_sub = 0;
    p36_ink_row last_row = f->row[0];
    p36_ink_fwd last_f = *f;

    for (uint32_t off = 0; off < total; off += P36_POOL_CHUNK) {
        uint32_t sub = total - off;
        if (sub > P36_POOL_CHUNK) sub = P36_POOL_CHUNK;
        const bool last = off + sub == total;
        const bool need_head = last && logits_out != NULL;
        p36_ink_row row2 = f->row[0];
        p36_ink_fwd f2 = *f;
        row2.pos0 += off; row2.n_tok = sub;
        f2.row = &row2; f2.n_tok = sub;
        if (!p36_inkling2_stage_rows(&f2, 0u, P->cut, tokens + off, embeddings ? embeddings + (size_t)off * D : NULL, stage, NULL, false)) {
            rc = 1; break;
        }
        pthread_mutex_lock(&S.mu);
        while (S.busy) pthread_cond_wait(&S.cv, &S.mu);
        int serr = S.err;
        pthread_mutex_unlock(&S.mu);
        if (serr != 0) { p36_pool_note(P, "send failed", serr); rc = serr; break; }

        uint8_t *dst = sbuf[buf_idx];
        p36_pool_prefill_t ph = { .slot = slots[0], .n_tok = sub, .want_logits = need_head ? 1u : 0u, .bnd_bytes = 0u };
        const size_t pre = sizeof(ph) + (size_t)sub * sizeof(int32_t);
        for (uint32_t t = 0; t < sub; t++) ((int32_t *)(dst + sizeof(ph)))[t] = tokens[off + t];
        size_t bytes = 0;
        if (p36_pool_pack_to(P, &f2, true, slots, dst, pre, &bytes) != 0) { rc = 1; break; }
        ph.bnd_bytes = (uint32_t)bytes;
        memcpy(dst, &ph, sizeof(ph));

        while (in_flight >= 2) {
            p36_rpc_opts so = p36_pool_step_opts(P);
            size_t rl = 0;
            rc = p36_pool_recv_reply(P, P36_RPC_MSG_RESULT, &rl, &so);
            if (rc != 0) break;
            int32_t ack = -1;
            if (rl != sizeof(ack)) { rc = 1; break; }
            memcpy(&ack, P->rep, sizeof(ack));
            if (ack != 0) { rc = 1; break; }
            in_flight--;
        }
        if (rc != 0) break;

        pthread_mutex_lock(&S.mu);
        if (S.err != 0) { serr = S.err; pthread_mutex_unlock(&S.mu); p36_pool_note(P, "send failed", serr); rc = serr; break; }
        S.buf = dst; S.len = pre + bytes; S.so = p36_pool_step_opts(P);
        S.busy = true; S.has_work = true;
        pthread_cond_broadcast(&S.cv);
        pthread_mutex_unlock(&S.mu);
        buf_idx ^= 1;

        if (!last) {
            in_flight++;
        } else {
            last_off = off; last_sub = sub; last_row = row2; last_f = f2; last_f.row = &last_row;
            while (in_flight > 0) {
                p36_rpc_opts so = p36_pool_step_opts(P);
                size_t rl = 0;
                rc = p36_pool_recv_reply(P, P36_RPC_MSG_RESULT, &rl, &so);
                if (rc != 0) break;
                int32_t ack = -1;
                if (rl != sizeof(ack)) { rc = 1; break; }
                memcpy(&ack, P->rep, sizeof(ack));
                if (ack != 0) { rc = 1; break; }
                in_flight--;
            }
            if (rc != 0) break;
            p36_rpc_opts so = p36_pool_step_opts(P);
            rc = p36_pool_recv_reply(P, P36_RPC_MSG_RESULT, &last_rep_len, &so);
        }
    }

    pthread_mutex_lock(&S.mu);
    while (S.busy) pthread_cond_wait(&S.cv, &S.mu);
    S.stop = true;
    pthread_cond_broadcast(&S.cv);
    int serr = S.err;
    pthread_mutex_unlock(&S.mu);
    pthread_join(sthr, NULL);
    pthread_cond_destroy(&S.cv);
    pthread_mutex_destroy(&S.mu);

    if (rc == 0 && serr != 0) { p36_pool_note(P, "send failed", serr); return serr; }
    if (rc != 0) return rc;

    if (logits_out != NULL) {
        if (p36_pool_unpack(P, &last_f, true, last_rep_len) != 0) return 1;
        if (!p36_inkling2_stage_rows(&last_f, f->hp->n_logical_layer, f->hp->n_logical_layer, tokens + last_off, NULL, stage,
                                     logits_out, all_rows)) return 1;
    } else {
        int32_t ack = -1;
        if (last_rep_len != sizeof(ack)) return 1;
        memcpy(&ack, P->rep, sizeof(ack));
        if (ack != 0) return 1;
    }
    P->remote_len[slots[0]] += (int32_t)total;
    (void)last_sub;
    return 0;
}

/* Consume the reply of the oldest pending chunk.  Ring: unpack the boundary at cut_end and run [cut_end,n) here (the head too when the chunk asked for logits).
 * Single cut: an ack, or for the final chunk the boundary at n and the head.  0 ok, 1 local failure, negative RPC code. */
static int p36_pool_pend_finish_one(p36_ink_pool *P, p36_gpu_tensor *logits_out, bool all_rows, bool discard) {
    p36_pool_pend_t *e0 = &P->pend[0];
    p36_rpc_opts so = p36_pool_step_opts(P);
    size_t rl = 0;
    const double pf0 = P->prof ? p36_stage_now_ms() : 0.0;
    int rc = p36_pool_recv_reply(P, P36_RPC_MSG_RESULT, &rl, &so);
    if (P->prof) { P->pf_wait += p36_stage_now_ms() - pf0; P->pf_t0 = p36_stage_now_ms(); }
    if (rc != 0) return rc;
    if (discard || e0->discard) { P->pend_done = e0->seq; memmove(&P->pend[0], &P->pend[1], (size_t)(P->pend_n - 1) * sizeof(P->pend[0])); P->pend_n--; return 0; }   /* the session was reset: the reply is consumed, nothing is applied */
    int ret = 0;
    p36_ink_row row = e0->row;
    p36_ink_fwd f2 = e0->f;
    f2.row = &row; f2.n_tok = e0->sub; f2.n_row = 1u;
    if (P->ring && !P->tail_sc_ok) { if (p36_inkling2_scratch_init(&P->tail_sc, P36_POOL_CHUNK, true)) P->tail_sc_ok = true; else ret = 1; }
    if (P->ring && P->tail_sc_ok) f2.sc = &P->tail_sc;
    if (ret == 0 && (P->ring || e0->want_logits)) {
        p36_gpu_tensor *lg = e0->want_logits ? logits_out : NULL;
        if (p36_pool_unpack(P, &f2, true, rl) != 0) ret = 1;
        else if ((P->ring || lg) && !p36_inkling2_stage_rows(&f2, P->cut_end, f2.hp->n_logical_layer, e0->toks, NULL, f2.sc->embed_stage, lg, all_rows)) ret = 1;
    } else {
        int32_t ack = -1;
        if (rl != sizeof(ack)) ret = 1;
        else { memcpy(&ack, P->rep, sizeof(ack)); if (ack != 0) ret = 1; }
    }
    if (P->prof) P->pf_fin += p36_stage_now_ms() - P->pf_t0;
    P->pend_done = e0->seq;
    memmove(&P->pend[0], &P->pend[1], (size_t)(P->pend_n - 1) * sizeof(P->pend[0]));
    P->pend_n--;
    return ret;
}

/* Everything pending is finished in order (no logits wanted). Called before any other message goes to the worker. */
static int p36_pool_flush(p36_ink_pool *P, bool discard) {
    while (P->pend_n > 0) {
        int rc = p36_pool_pend_finish_one(P, NULL, false, discard);
        if (rc != 0) { P->pend_n = 0; return rc; }
    }
    return 0;
}

/* One prefill chunk (at most P36_POOL_CHUNK tokens) of a single row: head here, send, keep up to 2 chunks in flight across calls. */
static int p36_pool_prefill_pipelined(p36_ink_pool *P, p36_ink_fwd *f, const uint32_t *slots, const int *tokens, const float *embeddings,
                                      p36_gpu_tensor *stage, p36_gpu_tensor *logits_out, bool all_rows) {
    const uint32_t D = f->hp->n_embd, sub = f->n_tok;
    p36_inkling2_runtime *sink = f->row[0].ink;
    const bool defer = logits_out != NULL && sink->pool_more;   /* more of the prompt follows: these logits would be thrown away, do not drain the pipeline for them */
    const bool need_head = logits_out != NULL && !defer;
    sink->logits_deferred = defer;
    p36_ink_row row = f->row[0];
    p36_ink_fwd f2 = *f;
    if (!P->prof && getenv("P36_POOL_PROF")) { P->prof = true; P->pf_start = p36_stage_now_ms(); }
    double pt0 = P->prof ? p36_stage_now_ms() : 0.0;
    if (!p36_inkling2_stage_rows(&f2, 0u, P->cut, tokens, embeddings, stage, NULL, false)) return 1;
    if (P->prof) { P->pf_head += p36_stage_now_ms() - pt0; pt0 = p36_stage_now_ms(); }
    (void)D;
    if (!p36_pool_snd_start(P)) return 1;
    uint8_t *dst = P->snd_buf ? P->msg2 : P->msg;   /* the buffer of the send before the previous one: that send finished before the previous hand-off */
    P->snd_buf ^= 1;
    p36_pool_prefill_t ph = { .slot = slots[0], .n_tok = sub, .want_logits = need_head ? 1u : 0u, .bnd_bytes = 0u };
    const size_t pre = sizeof(ph) + (size_t)sub * sizeof(int32_t);
    for (uint32_t t = 0; t < sub; t++) ((int32_t *)(dst + sizeof(ph)))[t] = tokens[t];
    size_t bytes = 0;
    if (p36_pool_pack_to(P, &f2, true, slots, dst, pre, &bytes) != 0) return 1;
    ph.bnd_bytes = (uint32_t)bytes;
    memcpy(dst, &ph, sizeof(ph));
    if (P->prof) { P->pf_pack += p36_stage_now_ms() - pt0; pt0 = p36_stage_now_ms(); }
    int rc = p36_pool_snd_wait_idle(P);   /* the previous chunk must be on the wire before this one is handed over */
    if (rc != 0) { p36_pool_note(P, "send failed", rc); return rc; }
    {
        p36_pool_sender_t *S = (p36_pool_sender_t *)P->snd;
        pthread_mutex_lock(&S->mu);
        S->buf = dst; S->len = pre + bytes; S->so = p36_pool_step_opts(P);
        S->busy = true; S->has_work = true;
        pthread_cond_broadcast(&S->cv);
        pthread_mutex_unlock(&S->mu);
    }
    if (P->prof) P->pf_send += p36_stage_now_ms() - pt0;
    p36_pool_pend_t *pe = &P->pend[P->pend_n];
    pe->sub = sub; pe->slot = slots[0]; pe->want_logits = need_head; pe->discard = false; pe->row = row; pe->f = *f;
    pe->seq = ++P->pend_seq;
    const uint64_t my_seq = pe->seq;
    memcpy(pe->toks, tokens, (size_t)sub * sizeof(int));
    P->pend_n++;
    P->remote_len[slots[0]] += (int32_t)sub;
    if (!need_head) {
        while (P->pend_n >= 2) { rc = p36_pool_pend_finish_one(P, NULL, false, false); if (rc != 0) { P->pend_n = 0; return rc; } }
        if (P->prof && ++P->pf_n == 8) {
            fprintf(stderr, "p36 pool prof pipelined: 8 chunks in %.0f ms: head %.0f pack %.0f send %.0f blocked-for-reply %.0f finish(unpack+tail) %.0f ms\n", p36_stage_now_ms() - P->pf_start,
                    P->pf_head, P->pf_pack, P->pf_send, P->pf_wait, P->pf_fin);
            P->pf_n = 0; P->pf_head = P->pf_pack = P->pf_send = P->pf_wait = P->pf_fin = 0.0; P->pf_start = p36_stage_now_ms();
        }
        return 0;
    }
    while (P->pend_done < my_seq) {   /* the final chunk: everything before it, then it with the head; entries queued behind it (other sessions) stay pending */
        rc = p36_pool_pend_finish_one(P, P->pend[0].seq == my_seq ? logits_out : NULL, all_rows, false);
        if (rc != 0) { P->pend_n = 0; return rc; }
    }
    return 0;
}

/* Ring windowed prefill: the worker returns the boundary at cut_end for every chunk and this node runs [cut_end,n) (and the head for the last chunk) when it arrives,
 * while the worker already computes the next chunk (2 chunks in flight). */
typedef struct { uint32_t off, sub; p36_ink_row row; } p36_pool_ring_chunk_t;

static int p36_pool_ring_finish(p36_ink_pool *P, const p36_ink_fwd *f, const p36_pool_ring_chunk_t *c, const int *tokens, p36_gpu_tensor *stage,
                                p36_gpu_tensor *logits_out, bool all_rows, size_t rl) {
    p36_ink_row row = c->row;
    p36_ink_fwd f2 = *f;
    f2.row = &row; f2.n_tok = c->sub;
    if (p36_pool_unpack(P, &f2, true, rl) != 0) return 1;
    return p36_inkling2_stage_rows(&f2, P->cut_end, f->hp->n_logical_layer, tokens + c->off, NULL, stage, logits_out, all_rows) ? 0 : 1;
}

static int p36_pool_prefill_windowed_ring(p36_ink_pool *P, p36_ink_fwd *f, const uint32_t *slots, const int *tokens,
                                          const float *embeddings, p36_gpu_tensor *stage, p36_gpu_tensor *logits_out, bool all_rows) {
    const uint32_t D = f->hp->n_embd, total = f->n_tok;
    p36_pool_sender_t S;
    memset(&S, 0, sizeof(S));
    S.P = P;
    pthread_mutex_init(&S.mu, NULL);
    pthread_cond_init(&S.cv, NULL);
    pthread_t sthr;
    if (pthread_create(&sthr, NULL, p36_pool_sender_fn, &S) != 0) {
        pthread_cond_destroy(&S.cv);
        pthread_mutex_destroy(&S.mu);
        return 1;
    }
    uint8_t *sbuf[2] = { P->msg, P->msg2 };
    int buf_idx = 0, rc = 0;
    const bool prof = getenv("P36_POOL_PROF") != NULL;
    double t_head = 0, t_pack = 0, t_wait = 0, t_fin = 0, tp0 = prof ? p36_stage_now_ms() : 0.0, tq;
    p36_pool_ring_chunk_t q[2];
    int qh = 0, qn = 0;
    for (uint32_t off = 0; off < total && rc == 0; off += P36_POOL_CHUNK) {
        uint32_t sub = total - off;
        if (sub > P36_POOL_CHUNK) sub = P36_POOL_CHUNK;
        const bool last = off + sub == total;
        const bool need_head = last && logits_out != NULL;
        p36_ink_row row2 = f->row[0];
        p36_ink_fwd f2 = *f;
        row2.pos0 += off; row2.n_tok = sub;
        f2.row = &row2; f2.n_tok = sub;
        tq = prof ? p36_stage_now_ms() : 0.0;
        if (!p36_inkling2_stage_rows(&f2, 0u, P->cut, tokens + off, embeddings ? embeddings + (size_t)off * D : NULL, stage, NULL, false)) { rc = 1; break; }
        if (prof) { t_head += p36_stage_now_ms() - tq; tq = p36_stage_now_ms(); }
        pthread_mutex_lock(&S.mu);
        while (S.busy) pthread_cond_wait(&S.cv, &S.mu);
        int serr = S.err;
        pthread_mutex_unlock(&S.mu);
        if (serr != 0) { p36_pool_note(P, "send failed", serr); rc = serr; break; }
        uint8_t *dst = sbuf[buf_idx];
        p36_pool_prefill_t ph = { .slot = slots[0], .n_tok = sub, .want_logits = need_head ? 1u : 0u, .bnd_bytes = 0u };
        const size_t pre = sizeof(ph) + (size_t)sub * sizeof(int32_t);
        for (uint32_t t = 0; t < sub; t++) ((int32_t *)(dst + sizeof(ph)))[t] = tokens[off + t];
        size_t bytes = 0;
        if (p36_pool_pack_to(P, &f2, true, slots, dst, pre, &bytes) != 0) { rc = 1; break; }
        ph.bnd_bytes = (uint32_t)bytes;
        memcpy(dst, &ph, sizeof(ph));
        if (prof) t_pack += p36_stage_now_ms() - tq;
        while (qn >= 2) {   /* the oldest chunk's boundary: finish it here before more work is queued */
            p36_rpc_opts so = p36_pool_step_opts(P);
            size_t rl = 0;
            tq = prof ? p36_stage_now_ms() : 0.0;
            rc = p36_pool_recv_reply(P, P36_RPC_MSG_RESULT, &rl, &so);
            if (prof) { t_wait += p36_stage_now_ms() - tq; tq = p36_stage_now_ms(); }
            if (rc != 0) break;
            if (p36_pool_ring_finish(P, f, &q[qh], tokens, stage, NULL, all_rows, rl) != 0) { rc = 1; break; }
            if (prof) t_fin += p36_stage_now_ms() - tq;
            qh ^= 1; qn--;
        }
        if (rc != 0) break;
        pthread_mutex_lock(&S.mu);
        if (S.err != 0) { serr = S.err; pthread_mutex_unlock(&S.mu); p36_pool_note(P, "send failed", serr); rc = serr; break; }
        S.buf = dst; S.len = pre + bytes; S.so = p36_pool_step_opts(P);
        S.busy = true; S.has_work = true;
        pthread_cond_broadcast(&S.cv);
        pthread_mutex_unlock(&S.mu);
        buf_idx ^= 1;
        q[(qh + qn) & 1].off = off; q[(qh + qn) & 1].sub = sub; q[(qh + qn) & 1].row = row2;
        qn++;
    }
    while (rc == 0 && qn > 0) {   /* the rest, in order; the last chunk also gets the head */
        p36_rpc_opts so = p36_pool_step_opts(P);
        size_t rl = 0;
        tq = prof ? p36_stage_now_ms() : 0.0;
        rc = p36_pool_recv_reply(P, P36_RPC_MSG_RESULT, &rl, &so);
        if (prof) { t_wait += p36_stage_now_ms() - tq; tq = p36_stage_now_ms(); }
        if (rc != 0) break;
        if (p36_pool_ring_finish(P, f, &q[qh], tokens, stage, qn == 1 ? logits_out : NULL, all_rows, rl) != 0) { rc = 1; break; }
        if (prof) t_fin += p36_stage_now_ms() - tq;
        qh ^= 1; qn--;
    }
    if (prof) fprintf(stderr, "p36 pool prof ring: %u tokens, head %.0f pack %.0f blocked-in-recv %.0f finish(unpack+tail) %.0f of %.0f ms total\n", total, t_head, t_pack, t_wait, t_fin, p36_stage_now_ms() - tp0);
    pthread_mutex_lock(&S.mu);
    while (S.busy) pthread_cond_wait(&S.cv, &S.mu);
    S.stop = true;
    pthread_cond_broadcast(&S.cv);
    int serr = S.err;
    pthread_mutex_unlock(&S.mu);
    pthread_join(sthr, NULL);
    pthread_cond_destroy(&S.cv);
    pthread_mutex_destroy(&S.mu);
    if (rc == 0 && serr != 0) { p36_pool_note(P, "send failed", serr); return serr; }
    if (rc != 0) return rc;
    P->remote_len[slots[0]] += (int32_t)total;
    return 0;
}

/* One forward through the pool. 0 ok, 1 local failure (not recoverable), negative RPC code (recoverable). */
static int p36_pool_forward_once(p36_ink_pool *P, p36_ink_fwd *f, const int *tokens, const float *embeddings, p36_gpu_tensor *stage,
                                 p36_gpu_tensor *logits_out, bool all_rows) {
    const uint32_t D = f->hp->n_embd;
    const bool prefill = f->n_row == 1u && f->n_tok > 1u;
    if (f->n_row > 4u || (!prefill && f->n_tok != f->n_row)) return 1;
    if (prefill) stage = f->sc->embed_stage;   /* the prefill scratch may have been re-created by a recovery since the caller took the pointer */
    if (P->pend_n > 0) {   /* pending prefill chunks of any session may be followed by the next prefill chunk of any session; anything else drains the pipeline first */
        const bool one_chunk = prefill && f->n_tok <= P36_POOL_CHUNK;
        if (!one_chunk) { int frc = p36_pool_flush(P, false); if (frc != 0) return frc; }
        else if (f->row[0].pos0 == 0u) {   /* this session started over: ITS pending chunks belong to the old conversation, the others stay */
            for (int q = 0; q < P->pend_n; q++) if ((int)P->pend[q].slot == f->row[0].ink->pool_slot) P->pend[q].discard = true;
        }
        const int sl_now = f->row[0].ink->pool_slot;
        if (one_chunk && sl_now >= 0 && sl_now < P36_POOL_MAX_SLOTS && (P->remote_len[sl_now] < 0 || (f->row[0].pos0 == 0u && P->remote_len[sl_now] != 0))) {
            int frc = p36_pool_flush(P, false);   /* a CREATE for this slot follows: its reply must not queue behind pending chunks */
            if (frc != 0) return frc;
        }
    }
    uint32_t slots[4];
    for (uint32_t r = 0; r < f->n_row; r++) {
        const int sl = f->row[r].ink->pool_slot;
        if (sl < 0 || sl >= P36_POOL_MAX_SLOTS) return 1;
        slots[r] = (uint32_t)sl;
        const uint32_t pos0 = f->row[r].pos0;
        if (P->remote_len[sl] < 0 || (pos0 == 0u && P->remote_len[sl] != 0)) {     /* a session that starts over gets a fresh worker slot */
            if (pos0 != 0u) { snprintf(P->last_err, sizeof(P->last_err), "worker slot %d is not in sync at position %u", sl, pos0); return 1; }
            int rc = p36_pool_slot_create(P, slots[r], f->row[r].ink->full_kv_limit);
            if (rc != 0) return rc;
        }
        if ((uint32_t)P->remote_len[sl] != pos0) {
            snprintf(P->last_err, sizeof(P->last_err), "worker slot %d holds %d tokens, the session is at %u (rollback is not supported)", sl, P->remote_len[sl], pos0);
            fprintf(stderr, "p36 pool: %s\n", P->last_err);
            return 1;
        }
    }
    const uint32_t total = f->n_tok;
    if (getenv("P36_POOL_PROF")) {
        static int ncall;
        ncall++;
        if (ncall <= 60 || ncall % 20 == 0)
            fprintf(stderr, "p36 pool call %d: n_row %u n_tok %u pos0 %u logits %d path %s\n", ncall, f->n_row, total, f->row[0].pos0, logits_out != NULL,
                    !prefill ? "decode" : (total <= P36_POOL_CHUNK && !getenv("P36_POOL_NO_PIPE")) ? "pipelined" : (P->ring ? "windowed-ring" : "windowed"));
    }
    if (prefill && total <= P36_POOL_CHUNK && !getenv("P36_POOL_NO_PIPE"))
        return p36_pool_prefill_pipelined(P, f, slots, tokens, embeddings, stage, logits_out, all_rows);
    if (prefill && total > P36_POOL_CHUNK)
        return P->ring ? p36_pool_prefill_windowed_ring(P, f, slots, tokens, embeddings, stage, logits_out, all_rows)
                       : p36_pool_prefill_windowed(P, f, slots, tokens, embeddings, stage, logits_out, all_rows);
    for (uint32_t off = 0; off < total; off += (prefill ? P36_POOL_CHUNK : total)) {
        uint32_t sub = total - off;
        if (prefill && sub > P36_POOL_CHUNK) sub = P36_POOL_CHUNK;
        const bool last = off + sub == total;
        const bool need_head = last && logits_out != NULL;
        p36_ink_row row2 = f->row[0];
        p36_ink_fwd f2 = *f;
        if (prefill) { row2.pos0 += off; row2.n_tok = sub; f2.row = &row2; f2.n_tok = sub; }
        if (!p36_inkling2_stage_rows(&f2, 0u, P->cut, tokens + off, embeddings ? embeddings + (size_t)off * D : NULL, stage, NULL, false)) return 1;
        size_t bytes = 0, rep_len = 0;
        int rc;
        if (prefill) {
            p36_pool_prefill_t ph = { .slot = slots[0], .n_tok = sub, .want_logits = need_head ? 1u : 0u, .bnd_bytes = 0u };
            const size_t pre = sizeof(ph) + (size_t)sub * sizeof(int32_t);
            for (uint32_t t = 0; t < sub; t++) ((int32_t *)(P->msg + sizeof(ph)))[t] = tokens[off + t];
            if (p36_pool_pack_to(P, &f2, true, slots, P->msg, pre, &bytes) != 0) return 1;
            ph.bnd_bytes = (uint32_t)bytes;
            memcpy(P->msg, &ph, sizeof(ph));
            rc = p36_pool_rpc(P, P36_POOL_MSG_PREFILL, pre + bytes, P36_RPC_MSG_RESULT, &rep_len);
        } else {
            p36_pool_work2_t w2;
            memset(&w2, 0, sizeof(w2));
            w2.n_rows = f->n_row;
            for (uint32_t r = 0; r < f->n_row; r++) { w2.tokens[r] = tokens[r]; w2.slots[r] = slots[r]; }
            if (p36_pool_pack_to(P, &f2, false, slots, P->msg, sizeof(w2), &bytes) != 0) return 1;
            memcpy(P->msg, &w2, sizeof(w2));
            rc = p36_pool_rpc(P, P36_POOL_MSG_WORK2, sizeof(w2) + bytes, P36_RPC_MSG_RESULT, &rep_len);
        }
        if (rc != 0) return rc;
        if (P->ring || !prefill || need_head) {
            if (p36_pool_unpack(P, &f2, prefill, rep_len) != 0) return 1;
            p36_gpu_tensor *lg = (!prefill || last) ? logits_out : NULL;
            if ((P->ring || lg) && !p36_inkling2_stage_rows(&f2, P->cut_end, f->hp->n_logical_layer, tokens + off, NULL, stage, lg, all_rows)) return 1;
        } else {
            int32_t ack = -1;
            if (rep_len != sizeof(ack)) return 1;
            memcpy(&ack, P->rep, sizeof(ack));
            if (ack != 0) return 1;
        }
        if (prefill) P->remote_len[slots[0]] += (int32_t)sub;
        else for (uint32_t r = 0; r < f->n_row; r++) P->remote_len[slots[r]] += 1;
    }
    return 0;
}

/* Try to rebuild session `slot` from the checkpoints of both stages.  0: restored, the session stands at *rows_out tokens (always fewer than the history, so the caller
 * replays at least one token and gets valid logits).  1: not possible (no checkpoint, history differs, worker refused), the caller does the full re-prefill. */
static int p36_pool_restore_session(p36_ink_pool *P, int slot, const p36_tokens *snap, uint32_t *rows_out) {
    if (!P->ckpt_dir[0] || !P->worker_ckpt || P->fd < 0) return 1;
    p36_session *s = P->sess[slot];
    const uint32_t n_log = ((const p36_inkling2_hparams *)P->e->ink_hparams)->n_logical_layer;
    if (P->cstore[slot]) (void)p36_ckpt_wait(P->cstore[slot]);
    if (P->cstore2[slot]) (void)p36_ckpt_wait(P->cstore2[slot]);
    p36_ckpt_info info;
    char err[200] = {0};
    if (p36_ckpt_load(P->ckpt_dir, (uint32_t)slot, 0u, P->cut, false, &info, err, sizeof(err)) != 0) return 1;
    const uint32_t R = info.rows;
    const uint64_t hash = info.tok_hash;
    p36_ckpt_info_free(&info);
    if (P->ring) {   /* the master's second range must hold the same position and history */
        if (p36_ckpt_load(P->ckpt_dir, (uint32_t)slot, P->cut_end, n_log, false, &info, err, sizeof(err)) != 0) return 1;
        const bool same = info.rows == R && info.tok_hash == hash;
        p36_ckpt_info_free(&info);
        if (!same) return 1;
    }
    if (R == 0u || (int)R >= snap->len || p36_ckpt_hash_tokens(snap->v, R) != hash) return 1;
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    p36_inkling2_runtime *ink = rt ? (p36_inkling2_runtime *)rt->ink : NULL;
    const size_t need = sizeof(p36_pool_restore_t) + (size_t)R * sizeof(int32_t);
    if (!ink || need > P36_POOL_BUF) return 1;
    p36_pool_restore_t rr = { .slot = (uint32_t)slot, .ctx = ink->full_kv_limit, .rows = R, .pad = 0u, .hash = hash };
    memcpy(P->msg, &rr, sizeof(rr));
    memcpy(P->msg + sizeof(rr), snap->v, (size_t)R * sizeof(int32_t));
    size_t rl = 0;
    if (p36_pool_rpc(P, P36_POOL_MSG_RESTORE, need, P36_RPC_MSG_RESULT, &rl) != 0 || rl != sizeof(int32_t)) return 1;
    int32_t ack = -1;
    memcpy(&ack, P->rep, sizeof(ack));
    if (ack == -2) { P->worker_ckpt = false; fprintf(stderr, "p36 pool: the worker has no checkpoint directory, checkpoints are off\n"); }
    if (ack != 0) return 1;
    uint32_t got = 0;
    if (p36_inkling2_ckpt_restore(s, P->ckpt_dir, (uint32_t)slot, 0u, P->cut, snap->v, (uint32_t)snap->len, R, true, &got, err, sizeof(err)) != 0 ||
        (P->ring && p36_inkling2_ckpt_restore(s, P->ckpt_dir, (uint32_t)slot, P->cut_end, n_log, snap->v, (uint32_t)snap->len, R, false, &got, err, sizeof(err)) != 0)) {
        fprintf(stderr, "p36 pool: local restore of session %d not possible: %s\n", slot, err);
        P->remote_len[slot] = -1;   /* the worker slot holds a state the session does not: the full path creates it again */
        return 1;
    }
    P->remote_len[slot] = (int32_t)R;
    *rows_out = R;
    return 0;
}

/* Checkpoint schedule: at the start of a forward, every session whose position passed its last checkpoint by ckpt_interval tokens gets one.  The worker is asked first
 * (it snapshots, 20 to 50 ms, and writes in the background), then the local slice.  A busy writer or a refusal skips the checkpoint, the next try is 256 tokens later. */
static void p36_pool_ckpt_maybe(p36_ink_pool *P, const p36_ink_fwd *f) {
    if (!P->ckpt_dir[0] || !P->worker_ckpt || P->in_recovery || P->fd < 0) return;
    for (uint32_t r = 0; r < f->n_row; r++) {
        const int sl = f->row[r].ink->pool_slot;
        if (sl < 0 || sl >= P36_POOL_MAX_SLOTS) continue;
        p36_session *s = P->sess[sl];
        const uint32_t pos0 = f->row[r].pos0;
        if (!s || s->vision_state || !s->checkpoint_valid || pos0 == 0u || (uint32_t)s->checkpoint.len != pos0 || P->remote_len[sl] != (int32_t)pos0) continue;
        if (pos0 < P->ckpt_last[sl]) { P->ckpt_last[sl] = 0u; P->ckpt_try[sl] = 0u; }   /* the session started over */
        if (pos0 < P->ckpt_last[sl] + (uint32_t)P->ckpt_interval) continue;
        if (P->ckpt_try[sl] && pos0 < P->ckpt_try[sl] + 256u) continue;
        P->ckpt_try[sl] = pos0;
        char err[200] = {0};
        if (!P->cstore[sl]) {
            P->cstore[sl] = p36_ckpt_open(P->ckpt_dir, (uint32_t)sl, 0u, P->cut, err, sizeof(err));
            if (!P->cstore[sl]) { fprintf(stderr, "p36 pool: checkpoint store: %s, checkpoints are off\n", err); P->worker_ckpt = false; return; }
        }
        if (P->ring && !P->cstore2[sl]) {
            P->cstore2[sl] = p36_ckpt_open(P->ckpt_dir, (uint32_t)sl, P->cut_end, f->hp->n_logical_layer, err, sizeof(err));
            if (!P->cstore2[sl]) { fprintf(stderr, "p36 pool: checkpoint store: %s, checkpoints are off\n", err); P->worker_ckpt = false; return; }
        }
        if (p36_ckpt_failed(P->cstore[sl]) || (P->ring && p36_ckpt_failed(P->cstore2[sl]))) {   /* the disk refused the last commit: do not pile up files, retry later */
            if (pos0 < P->ckpt_try[sl] + 8192u) continue;
        }
        if (p36_ckpt_busy(P->cstore[sl]) || (P->ring && p36_ckpt_busy(P->cstore2[sl]))) continue;
        if (P->pend_n > 0 && p36_pool_flush(P, false) != 0) return;   /* the worker's replies are in order: finish the pending chunks before a checkpoint message */
        if (P->ckpt_cap_bytes) {   /* disk budget: drop stale stores of other sessions, skip this checkpoint while still over */
            uint32_t lm = 0;
            for (int q = 0; q < P36_POOL_MAX_SLOTS; q++) if (P->cstore[q] || P->cstore2[q]) lm |= 1u << q;
            if (p36_ckpt_evict_stale(P->ckpt_dir, lm, P->ckpt_cap_bytes) >= P->ckpt_cap_bytes) continue;
        }
        const double t0 = p36_stage_now_ms();
        p36_pool_ckpt_t cr = { .slot = (uint32_t)sl, .rows = pos0, .hash = p36_ckpt_hash_tokens(s->checkpoint.v, pos0) };
        memcpy(P->msg, &cr, sizeof(cr));
        size_t rl = 0;
        if (p36_pool_rpc(P, P36_POOL_MSG_CKPT, sizeof(cr), P36_RPC_MSG_RESULT, &rl) != 0) return;   /* a transport failure is found and handled by the forward that follows */
        int32_t st = -1;
        if (rl != sizeof(st)) return;
        memcpy(&st, P->rep, sizeof(st));
        if (st == -2) { P->worker_ckpt = false; fprintf(stderr, "p36 pool: the worker has no checkpoint directory, checkpoints are off\n"); return; }
        if (st != 0) continue;
        int tr = p36_inkling2_ckpt_take(s, P->cstore[sl], 0u, P->cut, err, sizeof(err));
        if (tr == 0 && P->ring) tr = p36_inkling2_ckpt_take(s, P->cstore2[sl], P->cut_end, f->hp->n_logical_layer, err, sizeof(err));
        if (tr == 0) {
            P->ckpt_last[sl] = pos0;
            P->ckpt_taken++;
            fprintf(stderr, "p36 pool: checkpoint of session %d at %u tokens, %.0f ms\n", sl, pos0, p36_stage_now_ms() - t0);
        } else if (tr < 0) fprintf(stderr, "p36 pool: local checkpoint of session %d failed: %s\n", sl, err);
    }
}

/* Rebuild the worker's state of every live session from a snapshot of its token history: a full re-prefill through the pool.
 * The snapshots are taken once before the first attempt, so a failure in the middle of a re-sync loses nothing. */
static bool p36_pool_resync_all(p36_ink_pool *P, p36_tokens *snap, const p36_ink_fwd *inflight) {
    for (int i = 0; i < P36_POOL_MAX_SLOTS; i++) {
        p36_session *s = P->sess[i];
        if (!s || snap[i].len <= 0) continue;
        {   /* first choice: restore both stages from their checkpoints and replay only what came after */
            uint32_t R = 0;
            if (p36_pool_restore_session(P, i, &snap[i], &R) == 0) {
                char err2[160] = {0};
                bool busy2 = false;
                for (uint32_t r = 0; r < inflight->n_row; r++)
                    if (inflight->row[r].ink == (p36_inkling2_runtime *)((p36_vulkan_runtime *)s->runtime)->ink) busy2 = true;
                const double q0 = p36_stage_now_ms();
                int rc2 = busy2 ? p36_session_prefill_range(s, &snap[i], (int)R, err2, sizeof(err2)) : p36_session_sync(s, &snap[i], err2, sizeof(err2));
                if (rc2 != 0) { snprintf(P->last_err, sizeof(P->last_err), "replay after the restore of session %d failed: %s", i, err2); return false; }
                P->ckpt_restored++;
                P->ckpt_last[i] = R;
                fprintf(stderr, "p36 pool: session %d restored from its checkpoint at %u tokens, %d tokens replayed in %.0f ms\n", i, R, snap[i].len - (int)R, p36_stage_now_ms() - q0);
                continue;
            }
        }
        s->checkpoint_valid = false;     /* makes the sync start over from position 0 */
        s->checkpoint.len = 0;
        char err[160] = {0};
        bool busy = false;               /* part of the call that was interrupted: its scratch buffers must survive */
        for (uint32_t r = 0; r < inflight->n_row; r++)
            if (inflight->row[r].ink == (p36_inkling2_runtime *)((p36_vulkan_runtime *)s->runtime)->ink) busy = true;
        int rc;
        if (busy) {
            /* the same reset as p36_session_sync does for a prompt that does not extend the history, but no release of the prefill scratch */
            p36_session_reset_runtime(s);
            s->vision_state = false;
            free(s->vision_spans); s->vision_spans = NULL; s->vision_count = 0;
            s->rope_delta = 0; s->mtp_draft_valid = false; s->mtp_draft_token = -1;
            s->checkpoint.len = 0; s->checkpoint_valid = false;
            rc = p36_session_prefill_range(s, &snap[i], 0, err, sizeof(err));
        } else {
            rc = p36_session_sync(s, &snap[i], err, sizeof(err));
        }
        if (rc != 0) { snprintf(P->last_err, sizeof(P->last_err), "resync of session %d failed: %s", i, err); return false; }
    }
    return true;
}

static bool p36_pool_recover(p36_ink_pool *P, const p36_ink_fwd *inflight) {
    const double t0 = p36_stage_now_ms();
    const double deadline = t0 + (double)P->budget_s * 1000.0;
    P->in_recovery = true;
    p36_pool_snd_halt(P);
    P->pend_n = 0;   /* the connection is about to be replaced; the token history holds those chunks and the re-sync rebuilds them */
    P->recover_deadline_ms = deadline;
    P->events++;
    p36_tokens snap[P36_POOL_MAX_SLOTS];
    memset(snap, 0, sizeof(snap));
    for (int i = 0; i < P36_POOL_MAX_SLOTS; i++) {   /* history of every live session, taken before anything is reset */
        p36_session *s = P->sess[i];
        if (!s || !s->checkpoint_valid || s->checkpoint.len <= 0) continue;
        if (s->vision_state) {   /* the images are not kept, the state cannot be replayed */
            fprintf(stderr, "p36 pool: session %d holds a vision prompt, dropped (cannot be replayed)\n", i);
            s->checkpoint_valid = false; s->checkpoint.len = 0;
            continue;
        }
        for (int t = 0; t < s->checkpoint.len; t++) p36_tokens_push(&snap[i], s->checkpoint.v[t]);
    }
    {
        char why[200];
        snprintf(why, sizeof(why), "%.*s",
                 (int)sizeof(why) - 1, P->last_err[0] ? P->last_err : "worker lost");
        snprintf(P->last_err, sizeof(P->last_err), "%s, recovering within %d s", why, P->budget_s);
    }
    fprintf(stderr, "p36 pool: DEGRADED: %s\n", P->last_err);
    p36_pool_alert(P, "DEGRADED");
    bool ok = false;
    while (p36_stage_now_ms() < deadline) {
        p36_pool_drop_connection(P);
        int rc = p36_pool_attach(P, deadline);
        if (rc != 0) break;
        if (p36_pool_resync_all(P, snap, inflight)) { ok = true; break; }
        fprintf(stderr, "p36 pool: re-sync failed (%s), trying again\n", P->last_err);
    }
    P->in_recovery = false;
    for (int i = 0; i < P36_POOL_MAX_SLOTS; i++) p36_tokens_free(&snap[i]);
    if (!ok) {
        snprintf(P->last_err, sizeof(P->last_err), "not recovered within %d s", P->budget_s);
        fprintf(stderr, "p36 pool: %s\n", P->last_err);
        p36_pool_alert(P, "FAILED");
        return false;
    }
    snprintf(P->last_err, sizeof(P->last_err), "attached to %s:%d after %.0f ms", P->host[P->target], P->port[P->target], p36_stage_now_ms() - t0);
    fprintf(stderr, "p36 pool: RECOVERED: %s\n", P->last_err);
    p36_pool_alert(P, "RECOVERED");
    P->last_err[0] = '\0';
    return true;
}

static bool p36_ink_pool_forward(p36_ink_fwd *f, const int *tokens, const float *embeddings, p36_gpu_tensor *stage,
                                 p36_gpu_tensor *logits_out, bool all_rows) {
    p36_ink_pool *P = (p36_ink_pool *)f->pool;
    p36_pool_ckpt_maybe(P, f);
    for (int attempt = 0; attempt < 8; attempt++) {
        int rc = p36_pool_forward_once(P, f, tokens, embeddings, stage, logits_out, all_rows);
        if (rc == 0) return true;
        if (rc > 0 || P->in_recovery || P->budget_s <= 0) return false;
        if (!p36_pool_recover(P, f)) return false;
    }
    return false;
}
