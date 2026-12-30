/* Wire protocol of the experimental pool: a coordinator that runs the first layers and the head, and one or more p36-qstage
 * workers that run a layer range each. Pure header, no engine. Test: tests/exp/test_qstage_wire.c.
 *
 * It is not the protocol of p36-stage --qwen4 (src/p36_qstage_proto.h). The HELLO here is another frame type with its own
 * magic word, so a worker of one kind refuses a coordinator of the other kind.
 *
 * Frames travel with p36_rpc_send / p36_rpc_recv, the payload in host byte order (all boards little-endian x86_64):
 *   HELLO    both ways. Model, layer ranges and version must fit, else the worker closes the connection.
 *   CREATE   opens a session in a slot. FREE closes it.
 *   STEP     qs3_step, n_tok tokens, n_tok rows of hidden state. The worker runs its layers on them.
 *   RESULT   answer to a control frame, int32: 0 or a negative code.
 *   RESULT_T answer to a STEP: the qs3_step as sent, then the hidden state (QS3_F_NEED_HIDDEN) or an int32 0.
 *   ERR      int32, a frame that was refused (QS3_E_*). */
#ifndef P36_QSTAGE_PROTO_V3_H
#define P36_QSTAGE_PROTO_V3_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "p36_rpc.h"

#define QS3_MAGIC 0x51535447u
#define QS3_VERSION 2u          /* 1: STEP replies without the header, strictly in order. 2: tagged replies, priority lane */
#define QS3_EMBD_MAX 10240u     /* floats per token between two stages */
#define QS3_MAX_CHUNK 1024u     /* rows of one STEP */
#define QS3_MAX_SLOTS 8u
#define QS3_SNAP_SLOTS 3u       /* snapshots per session */

/* frame types */
#define QS3_HELLO 30u
#define QS3_CREATE 31u          /* qs3_create -> RESULT */
#define QS3_STEP 32u            /* qs3_step ... -> RESULT_T (version 1: RESULT) */
#define QS3_RESULT 33u
#define QS3_ERR 34u
#define QS3_FREE 35u            /* uint32 slot -> RESULT */
#define QS3_RESULT_T 36u
#define QS3_SNAPSHOT 37u        /* qs3_snap_req -> RESULT: keep the state of the slot at pos */
#define QS3_ROLLBACK 38u        /* qs3_snap_req -> RESULT: back to that state */
#define QS3_SPEC_REWIND 44u     /* qs3_spec_ctl -> RESULT: keep only keep_n rows of the last QS3_F_SPEC_SNAP step */
/* Reserved for the next parts, this worker refuses them: 39, 40, 50, 51 saved sessions, 41, 42 images, 47 to 49 split head.
 * 45 and 46 stay unused, they have a meaning in src/p36_qstage_proto.h. */

/* STEP flags. A worker refuses every other bit. */
#define QS3_F_NEED_HIDDEN 1u    /* the reply carries the hidden state */
#define QS3_F_SPEC_SNAP 2u      /* draft rows: a later STEP inside these rows drops the rest of them */
#define QS3_F_HIDDEN_F16 4u     /* hidden states of the STEP and of its reply as fp16. Lossy */
#define QS3_F_PRIO 8u           /* may overtake older STEPs of other slots (src/p36_qstage_pick.h) */
#define QS3_F_KNOWN (QS3_F_NEED_HIDDEN | QS3_F_SPEC_SNAP | QS3_F_HIDDEN_F16 | QS3_F_PRIO)
/* Reserved: 16 and 32 stay unused, 64 image positions, 128 split head, bits 8 to 15 prefill share. */

/* codes of ERR and RESULT */
#define QS3_E_SLOT (-1)         /* no such slot, or no snapshot */
#define QS3_E_SESSION (-2)      /* the session could not be made */
#define QS3_E_FRAME (-3)        /* length, flags or row count are wrong, or the slot has no session */
#define QS3_E_POS (-4)          /* pos0 is not where the session stands: start it again */
#define QS3_E_FORWARD (-5)      /* the layers failed. The worker closes the connection */
#define QS3_E_REWIND (-6)       /* the draft rows are gone */

typedef struct { uint32_t magic, version, n_layer, n_embd, il_start, il_end, fp_hi, fp_lo, ctx; } qs3_hello;
typedef struct { uint32_t slot, ctx; } qs3_create;            /* ctx 0 = the worker's --ctx */
typedef struct { uint32_t slot, pos0, n_tok, flags; } qs3_step;
typedef struct { uint32_t slot, snap_id, pos; } qs3_snap_req;
typedef struct { uint32_t slot, keep_n, snap_pos, snap_n; } qs3_spec_ctl;
_Static_assert(sizeof(qs3_hello) == 36u && sizeof(qs3_create) == 8u && sizeof(qs3_step) == 16u && sizeof(qs3_snap_req) == 12u &&
               sizeof(qs3_spec_ctl) == 16u, "wire sizes");

static inline size_t qs3_hid_elem(uint32_t flags) { return (flags & QS3_F_HIDDEN_F16) ? 2u : 4u; }

/* f32 -> f16, round to nearest even. In place is fine: element i is written at byte 2i and read from byte 4i. */
static inline void qs3_pack_f16(void *dst, const float *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    for (size_t i = 0; i < n; i++) { const _Float16 h = (_Float16)src[i]; memcpy(d + 2u * i, &h, 2u); }
}
static inline void qs3_unpack_f16(float *dst, const void *src, size_t n) {
    const uint8_t *s = (const uint8_t *)src;
    for (size_t i = 0; i < n; i++) { _Float16 h; memcpy(&h, s + 2u * i, 2u); dst[i] = (float)h; }
}

/* il_start, il_end: a worker names its layers. The coordinator names [0, first layer of this worker). */
static inline qs3_hello qs3_make_hello(uint64_t model_fp, uint32_t n_layer, uint32_t n_embd, uint32_t il_start, uint32_t il_end, uint32_t ctx) {
    const qs3_hello h = { QS3_MAGIC, QS3_VERSION, n_layer, n_embd, il_start, il_end, (uint32_t)(model_fp >> 32), (uint32_t)model_fp, ctx };
    return h;
}

/* The version a worker answers: the coordinator's if it knows it, else its own. qs3_hello_check then needs them equal. */
static inline uint32_t qs3_worker_version(uint32_t asked) { return asked >= 1u && asked <= QS3_VERSION ? asked : QS3_VERSION; }

/* Both sides run it. 0 = fits, -1 = not this protocol or another version, -2 = another model, -3 = the layers do not join.
 * A coordinator that needs the worker to reach the last layer checks work->il_end itself. */
static inline int qs3_hello_check(const qs3_hello *coord, const qs3_hello *work) {
    if (coord->magic != QS3_MAGIC || work->magic != QS3_MAGIC || coord->version != work->version) return -1;
    if (coord->n_layer != work->n_layer || coord->n_embd != work->n_embd || coord->fp_hi != work->fp_hi || coord->fp_lo != work->fp_lo ||
        (coord->fp_hi | coord->fp_lo) == 0u) return -2;   /* fingerprint 0 = the file could not be read */
    if (coord->il_start != 0u || coord->il_end == 0u || coord->il_end != work->il_start || work->il_end <= work->il_start ||
        work->il_end > work->n_layer) return -3;
    return 0;
}

/* The parts of a STEP frame. The pointers are not aligned: copy out with memcpy. */
typedef struct {
    qs3_step h;
    const uint8_t *toks;        /* n_tok int32 */
    const uint8_t *hid;         /* n_tok x embd values */
    size_t hid_bytes;
} qs3_step_view;

/* 0, or -1 for a frame that must be refused. */
static inline int qs3_step_parse(const uint8_t *buf, size_t len, uint32_t embd, qs3_step_view *v) {
    memset(v, 0, sizeof(*v));
    if (len < sizeof(v->h)) return -1;
    memcpy(&v->h, buf, sizeof(v->h));
    if ((v->h.flags & ~QS3_F_KNOWN) || v->h.n_tok == 0u || v->h.n_tok > QS3_MAX_CHUNK) return -1;
    const size_t tok_bytes = (size_t)v->h.n_tok * sizeof(int32_t);
    v->hid_bytes = (size_t)v->h.n_tok * embd * qs3_hid_elem(v->h.flags);
    if (len != sizeof(v->h) + tok_bytes + v->hid_bytes) return -1;
    v->toks = buf + sizeof(v->h);
    v->hid = v->toks + tok_bytes;
    return 0;
}

#endif
