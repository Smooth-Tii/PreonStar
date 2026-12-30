/* p36-qstage: the worker of the experimental pool. It runs layers [A,B) of every session for a coordinator on another board.
 *
 *   p36-qstage worker --model FILE --cut A [--end B] --listen IP:PORT [--ctx N] [--ple-file FILE] [-ctk TYPE] [-ctv TYPE]
 *
 * One coordinator at a time. The protocol is in p36_qstage_proto_v3.h. There is no authentication: use it in a trusted network. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "p36.h"
#include "p36x.h"
#include "p36_rpc.h"
#include "p36_qstage_io.h"
_Static_assert(QS_PICK_STEP == QS3_STEP && QS_PICK_F_PRIO == QS3_F_PRIO, "p36_qstage_pick.h follows the protocol");

#define QS_ARENA_BYTES ((size_t)104 << 20)   /* the frames that wait: 4 prompt steps of 512 rows of 10240 floats, and decode steps */
_Static_assert(QS_ARENA_BYTES >= sizeof(qs3_step) + (size_t)QS3_MAX_CHUNK * 4u * (QS3_EMBD_MAX + 1u), "the largest STEP fits");

typedef struct {
    p36_session *sess;
    uint32_t pos, ctx;
    uint32_t snap_pos, snap_n;              /* the last QS3_F_SPEC_SNAP step, snap_n 0 = none */
} qs_slot;

typedef struct {
    p36_engine *e;
    uint32_t cut, end, ctx, width;
    uint32_t version;                       /* of this connection */
    qs_slot slot[QS3_MAX_SLOTS];
    int32_t *toks;                          /* QS3_MAX_CHUNK */
    float *in;                              /* QS3_MAX_CHUNK rows */
    uint8_t *reply, *sent;                  /* qs3_step, then QS3_MAX_CHUNK rows. sent: the sender may still read it */
    uint8_t *arena;
    qs_io io;                               /* of this connection */
} qs_worker;

static int send_code(qs_worker *w, uint32_t type, int32_t code) { return !qs_io_send(&w->io, type, &code, sizeof(code), false); }

static void slot_close(qs_slot *q) {
    p36_session_free(q->sess);
    memset(q, 0, sizeof(*q));
}
/* A new chat of the same size takes the memory of the old one. */
static bool slot_open(qs_worker *w, qs_slot *q, uint32_t ctx) {
    if (q->sess && q->ctx == ctx) {
        p36_session_invalidate(q->sess);
        q->pos = q->snap_n = 0u;
        return true;
    }
    slot_close(q);
    q->ctx = ctx;
    if (p36_session_create(&q->sess, w->e, (int)ctx) != 0) q->sess = NULL;
    return q->sess != NULL;
}
static qs_slot *slot_of(qs_worker *w, uint32_t i) { return i < QS3_MAX_SLOTS && w->slot[i].sess ? &w->slot[i] : NULL; }

/* The handlers return 0 = go on, 1 = close the connection (a send failed, or the layers failed). */
static int on_step(qs_worker *w, const uint8_t *buf, size_t len) {
    qs3_step_view v;
    qs_slot *q = qs3_step_parse(buf, len, w->width, &v) == 0 ? slot_of(w, v.h.slot) : NULL;
    if (!q) return send_code(w, QS3_ERR, QS3_E_FRAME);
    if (v.h.pos0 == 0u && q->pos != 0u && !slot_open(w, q, q->ctx)) return send_code(w, QS3_ERR, QS3_E_SESSION);   /* the chat starts over */
    if (q->snap_n && v.h.pos0 > q->snap_pos && v.h.pos0 < q->snap_pos + q->snap_n && q->pos == q->snap_pos + q->snap_n) {
        /* the coordinator goes on inside the draft rows: the rows from pos0 on were wrong */
        if (p36_session_spec_rollback(q->sess, v.h.pos0 - q->snap_pos) != 0) return send_code(w, QS3_ERR, QS3_E_REWIND);
        q->pos = v.h.pos0;
        q->snap_n = 0u;
    }
    if (v.h.pos0 != q->pos) return send_code(w, QS3_ERR, QS3_E_POS);
    if (v.h.n_tok > q->ctx - q->pos) return send_code(w, QS3_ERR, QS3_E_FRAME);
    q->snap_n = 0u;                         /* draft rows can be dropped only right after their step */

    const size_t values = (size_t)v.h.n_tok * w->width;
    memcpy(w->toks, v.toks, (size_t)v.h.n_tok * sizeof(int32_t));
    if (v.h.flags & QS3_F_HIDDEN_F16) qs3_unpack_f16(w->in, v.hid, values);
    else memcpy(w->in, v.hid, v.hid_bytes);
    float *out = (float *)(void *)(w->reply + sizeof(v.h));
    const bool draft = (v.h.flags & QS3_F_SPEC_SNAP) != 0u;
    int rc = draft ? p36_session_spec_snapshot(q->sess, v.h.n_tok) : 0;
    if (rc == 0) rc = p36_qwen_stage_forward(q->sess, w->toks, v.h.n_tok, v.h.pos0, w->cut, w->end, w->in, out, false);
    if (rc != 0) { (void)send_code(w, QS3_ERR, QS3_E_FORWARD); return 1; }
    if (draft) { p36_session_spec_capture_end(q->sess); q->snap_pos = v.h.pos0; q->snap_n = v.h.n_tok; }
    q->pos += v.h.n_tok;

    size_t body = sizeof(int32_t);
    if (v.h.flags & QS3_F_NEED_HIDDEN) {
        body = values * qs3_hid_elem(v.h.flags);
        if (v.h.flags & QS3_F_HIDDEN_F16) qs3_pack_f16(out, out, values);
    } else memset(out, 0, body);
    if (w->version < 2u) return !qs_io_send(&w->io, QS3_RESULT, out, body, false);
    memcpy(w->reply, &v.h, sizeof(v.h));
    const bool large = v.h.n_tok > 16u;     /* the next step runs while it is sent */
    if (!qs_io_send(&w->io, QS3_RESULT_T, w->reply, sizeof(v.h) + body, large)) return 1;
    if (large) { uint8_t *const b = w->reply; w->reply = w->sent; w->sent = b; }
    return 0;
}

static int32_t on_create(qs_worker *w, const uint8_t *buf) {
    qs3_create c; memcpy(&c, buf, sizeof(c));
    if (c.slot >= QS3_MAX_SLOTS) return QS3_E_SLOT;
    return slot_open(w, &w->slot[c.slot], c.ctx ? c.ctx : w->ctx) ? 0 : QS3_E_SESSION;
}

static int32_t on_free(qs_worker *w, const uint8_t *buf) {
    uint32_t i; memcpy(&i, buf, sizeof(i));
    if (i >= QS3_MAX_SLOTS) return QS3_E_SLOT;
    slot_close(&w->slot[i]);
    return 0;
}

static int32_t on_snapshot(qs_worker *w, const uint8_t *buf, bool back) {
    qs3_snap_req r; memcpy(&r, buf, sizeof(r));
    qs_slot *q = slot_of(w, r.slot);
    if (!q || r.snap_id >= QS3_SNAP_SLOTS || r.pos > q->ctx || (back ? r.pos > q->pos : r.pos != q->pos)) return QS3_E_SLOT;
    if ((back ? p36_session_rollback_stage : p36_session_snapshot_stage)(q->sess, w->cut, w->end, r.snap_id, (int)r.pos) != 0) return QS3_E_SLOT;
    if (back) { q->pos = r.pos; q->snap_n = 0u; }
    return 0;
}

static int32_t on_rewind(qs_worker *w, const uint8_t *buf) {
    qs3_spec_ctl c; memcpy(&c, buf, sizeof(c));
    qs_slot *q = slot_of(w, c.slot);
    if (!q || !q->snap_n || q->snap_n != c.snap_n || q->snap_pos != c.snap_pos || q->pos != c.snap_pos + c.snap_n || c.keep_n > c.snap_n ||
        p36_session_spec_rollback(q->sess, c.keep_n) != 0) return QS3_E_REWIND;
    q->pos = c.snap_pos + c.keep_n;
    q->snap_n = 0u;
    return 0;
}

static int on_frame(qs_worker *w, uint32_t type, const uint8_t *buf, size_t len) {
    if (type == QS3_STEP) return on_step(w, buf, len);
    if (type == QS3_CREATE && len == sizeof(qs3_create)) return send_code(w, QS3_RESULT, on_create(w, buf));
    if (type == QS3_FREE && len == sizeof(uint32_t)) return send_code(w, QS3_RESULT, on_free(w, buf));
    if (type == QS3_SNAPSHOT && len == sizeof(qs3_snap_req)) return send_code(w, QS3_RESULT, on_snapshot(w, buf, false));
    if (type == QS3_ROLLBACK && len == sizeof(qs3_snap_req)) return send_code(w, QS3_RESULT, on_snapshot(w, buf, true));
    if (type == QS3_SPEC_REWIND && len == sizeof(qs3_spec_ctl)) return send_code(w, QS3_RESULT, on_rewind(w, buf));
    fprintf(stderr, "p36-qstage: frame type %u with %zu bytes refused\n", type, len);
    return send_code(w, QS3_ERR, QS3_E_FRAME);
}

/* Serve one connection until it closes. Frames that still wait are dropped then. */
static void serve(qs_worker *w, int fd) {
    if (!qs_io_start(&w->io, fd, w->arena, QS_ARENA_BYTES, w->version < 2u)) { fprintf(stderr, "p36-qstage: cannot start a thread\n"); return; }
    for (int k; (k = qs_io_next(&w->io)) >= 0; ) {
        const qs_frame f = w->io.q[k];      /* the reader only appends */
        const int stop = on_frame(w, f.type, w->arena + f.off, f.len);
        qs_io_done(&w->io, k);
        if (stop) break;
    }
    qs_io_stop(&w->io, true, true);
    for (uint32_t i = 0; i < QS3_MAX_SLOTS; i++) slot_close(&w->slot[i]);
}

/* HELLO of both sides. The worker answers only a coordinator that fits. */
static bool handshake(qs_worker *w, int fd, qs3_hello mine) {
    const p36_rpc_opts limit = { .deadline_ms = 10000 };
    qs3_hello peer; memset(&peer, 0, sizeof(peer));
    uint32_t type = 0; size_t len = 0;
    const int r = p36_rpc_recv(fd, &type, &peer, sizeof(peer), &len, &limit);
    if (r != 0 || type != QS3_HELLO || len != sizeof(peer)) { fprintf(stderr, "p36-qstage: no HELLO of this protocol (type %u, %zu bytes)\n", type, len); return false; }
    mine.version = qs3_worker_version(peer.version);
    const int bad = qs3_hello_check(&peer, &mine);
    if (bad) {
        fprintf(stderr, "p36-qstage: coordinator refused: %s\n", bad == -1 ? "another protocol version" : bad == -2 ? "another model file" : "its layers do not end where ours start");
        return false;
    }
    w->version = mine.version;
    return p36_rpc_send(fd, QS3_HELLO, &mine, sizeof(mine), &limit) == 0;
}

static int run(qs_worker *w, const char *ip, int port, qs3_hello mine) {
    const int lfd = p36_rpc_listen(ip, port, 4, &port);
    if (lfd < 0) { fprintf(stderr, "p36-qstage: cannot listen on %s:%d: %s\n", ip, port, p36_rpc_strerror(lfd)); return 1; }
    fprintf(stderr, "p36-qstage: layers [%u,%u), listening on %s:%d\n", w->cut, w->end, ip, port);
    for (;;) {
        const int fd = p36_rpc_accept(lfd, -1);
        if (fd < 0) { fprintf(stderr, "p36-qstage: accept failed: %s\n", p36_rpc_strerror(fd)); close(lfd); return 1; }
        p36_rpc_set_idle_timeout_ms(10000);
        if (handshake(w, fd, mine)) {
            fprintf(stderr, "p36-qstage: coordinator connected, protocol version %u\n", w->version);
            p36_rpc_set_idle_timeout_ms(0);  /* the next request may come tomorrow */
            serve(w, fd);
            fprintf(stderr, "p36-qstage: connection closed\n");
        }
        close(fd);
    }
}

static int usage(FILE *fp, int rc) {
    fprintf(fp, "Usage: p36-qstage worker --model FILE --cut A [--end B] --listen IP:PORT [--ctx N] [--ple-file FILE]\n"
                "       [-ctk TYPE] [-ctv TYPE]\n"
                "Worker of the experimental pool (docs/exp/README.md).\n"
                "  --model FILE        the same file as on the coordinator\n"
                "  --cut A, --end B    run layers [A,B). Default end: the last layer\n"
                "  --listen IP:PORT    address for the coordinator, no authentication\n"
                "  --ctx N             tokens per session. Default: 4096\n"
                "  --ple-file FILE     the file with the n-gram table, only for the worker that runs layer 1\n"
                "  -ctk TYPE, -ctv TYPE  type of the KV cache, the same as on the coordinator\n");
    return rc;
}

static bool number(const char *s, uint32_t *out) {
    char *end;
    const unsigned long v = strtoul(s, &end, 10);
    *out = (uint32_t)v;
    return s[0] >= '0' && s[0] <= '9' && !*end && v <= 1u << 24;
}

int main(int argc, char **argv) {
    const char *model = NULL, *addr = NULL;
    uint32_t cut = 0, end = 0, ctx = 4096, port = 0;
    bool ctk_given = false, ctv_given = false;
    p36_kv_cache_type ctk = p36_default_kv_cache_type_k(P36_BACKEND_VULKAN, false);
    p36_kv_cache_type ctv = p36_default_kv_cache_type_v(P36_BACKEND_VULKAN, false);
    if (argc == 2 && (!strcmp(argv[1], "--help") || !strcmp(argv[1], "-h"))) return usage(stdout, 0);
    if (argc < 2 || strcmp(argv[1], "worker")) return usage(stderr, 2);
    for (int i = 2; i < argc; i += 2) {
        const char *k = argv[i], *v = i + 1 < argc ? argv[i + 1] : "";
        bool ok = v[0] != 0;
        if (!strcmp(k, "--model")) model = v;
        else if (!strcmp(k, "--listen")) addr = v;
        else if (!strcmp(k, "--cut")) ok = number(v, &cut);
        else if (!strcmp(k, "--end")) ok = number(v, &end) && end > 0u;
        else if (!strcmp(k, "--ctx")) ok = number(v, &ctx) && ctx > 0u;
        else if (!strcmp(k, "-ctk")) ok = ctk_given = p36_parse_kv_cache_type(v, &ctk);
        else if (!strcmp(k, "-ctv")) ok = ctv_given = p36_parse_kv_cache_type(v, &ctv);
        else if (!strcmp(k, "--ple-file")) p36_engine_ple_file(v);
        else ok = false;
        if (!ok) { fprintf(stderr, "p36-qstage: unknown option or bad value: %s %s\n", k, v); return 2; }
    }
    const char *colon = addr ? strrchr(addr, ':') : NULL;
    char ip[64];
    if (!model || cut == 0u || !colon || (size_t)(colon - addr) >= sizeof(ip) || !number(colon + 1, &port) || port > 65535u) return usage(stderr, 2);
    memcpy(ip, addr, (size_t)(colon - addr));
    ip[colon - addr] = 0;

    p36_engine_options opt; memset(&opt, 0, sizeof(opt));
    opt.model_path = model;
    opt.backend = P36_BACKEND_VULKAN;
    opt.context_size = (int)ctx;
    opt.stage_il_start = cut;
    opt.stage_il_end = end ? end : UINT32_MAX;
    opt.stage_drop_head = true;
    opt.warm_weights = true;                /* load the weights now, not in the first request */
    opt.cache_type_k = ctk;
    opt.cache_type_v = ctv;
    p36_engine_kv_types_given(ctk_given, ctv_given);
    qs_worker w; memset(&w, 0, sizeof(w));
    if (p36_engine_open(&w.e, &opt) != 0) return 1;
    const uint32_t n_layer = (uint32_t)p36_engine_n_layer(w.e);
    w.cut = cut; w.end = end ? end : n_layer; w.ctx = ctx; w.width = (uint32_t)p36_engine_stage_width(w.e);
    int rc = 2;
    if (w.end > n_layer || cut >= w.end || w.width == 0u || w.width > QS3_EMBD_MAX) fprintf(stderr, "p36-qstage: layers [%u,%u) of %u, width %u: not possible\n", cut, w.end, n_layer, w.width);
    else {
        const size_t rows = (size_t)QS3_MAX_CHUNK * w.width * sizeof(float);
        w.toks = malloc(QS3_MAX_CHUNK * sizeof(int32_t));
        w.in = malloc(rows);
        w.reply = malloc(sizeof(qs3_step) + rows);
        w.sent = malloc(sizeof(qs3_step) + rows);
        w.arena = malloc(QS_ARENA_BYTES);
        rc = 1;
        if (w.toks && w.in && w.reply && w.sent && w.arena)
            rc = run(&w, ip, (int)port, qs3_make_hello(p36_rpc_model_fingerprint(model), n_layer, w.width, cut, w.end, ctx));
        else fprintf(stderr, "p36-qstage: out of memory\n");
    }
    free(w.toks); free(w.in); free(w.reply); free(w.sent); free(w.arena);
    p36_engine_close(w.e);
    return rc;
}
