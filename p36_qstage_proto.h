/* Wire protocol of the Qwen4 BCQ pipeline stages, the control frames the coordinator and the p36-stage
 * --qwen4 worker exchange on top of the KL transport (p36_rpc.h). Pure header: no engine, no sockets, so
 * tests/test_qs_sample.c checks the frame code in make check.
 *
 * Ported from an earlier qstage protocol (p36_qstage_proto.h, protocol v1-v4) with these changes:
 *  - HELLO is the KL p36_rpc_hello (18 words, auth handshake, p36_rpc_hello_validate). The earlier qs_hello is gone.
 *  - The hidden state of a STEP is a p36_rpc_boundary v2 FP32 message (the bytes p36_qwen4_stage_*_f write), not raw
 *    floats. Its header carries P36_RPC_F_PREFILL and P36_RPC_F_VERIFY; the STEP flags must agree with it.
 *  - Errors are KL ERROR frames (int32 code + text). Every other reply is a KL RESULT frame.
 * Frames travel in host byte order after the KL frame header (both ends little-endian x86_64, as KL). */
#ifndef P36_QSTAGE_PROTO_H
#define P36_QSTAGE_PROTO_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include "p36_rpc.h"

/* Wire version. It rides in the KL HELLO as loop_count (loop_start = loop_end = 0 for Qwen4), which
 * p36_rpc_hello_validate compares: a different version is refused with P36_RPC_E_DIMS. */
#define QS_PROTO_VERSION 5u
#define QS_N_LAYER 40u                 /* Qwen4 trunk layers */
#define QS_EMBD 8192u                  /* boundary floats per token: 4 x 2048 (P36_QWEN4_BOUNDARY_DIM) */
#define QS_MAX_CHUNK 4096u             /* rows of one STEP (== P36_RPC_MAX_TOK) */
#define QS_MAX_VERIFY 16u              /* rows of a VERIFY step (P36_MTP_MAX_DRAFT) */
#define QS_MAX_SLOTS 8u

/* ---- frame types (the KL frame "type" word). KL owns 1..11. ---- */
#define QS_HELLO_EXT 30u     /* RESERVED: numerics env list after the HELLO. Refused in v5. */
#define QS_CREATE 31u        /* qs_create -> RESULT qs_create_res */
#define QS_STEP 32u          /* qs_step ... -> RESULT qs_step echo + body (see qs_reply_body_len) */
/* 33 (QS_RESULT), 34 (QS_ERR), 36 (QS_RESULT_T) were reply ids of the earlier protocol. Not used here: replies are KL RESULT / ERROR. */
#define QS_FREE 35u          /* uint32 slot -> RESULT int32 0 */
#define QS_SNAPSHOT 37u      /* RESERVED for per-stage snapshots. Refused in v5. */
#define QS_ROLLBACK 38u      /* RESERVED for per-stage snapshots. Refused in v5. */
#define QS_SAVE_STAGE 39u    /* RESERVED for per-stage snapshots. Refused in v5. */
#define QS_LOAD_STAGE 40u    /* RESERVED for per-stage snapshots. Refused in v5. */
#define QS_VENC 41u          /* RESERVED, vision (out of scope). Refused in v5. */
#define QS_VENC_CAP 42u      /* RESERVED, vision. Refused in v5. */
#define QS_SPEC_COMMIT 43u   /* qs_spec_ctl (n = commit_n) -> RESULT int32: 0, or -errno (-EIO: replay the accepted rows) */
#define QS_SPEC_REWIND 44u   /* qs_spec_ctl (n = keep_n)   -> RESULT int32: 0, or -errno */
#define QS_SPEC_ABORT 45u    /* RESERVED for pooled MTP (needs p36_qwen4_stage_abort_verify). Refused in v5. */

/* ---- STEP flags ---- */
#define QS_F_NEED_HIDDEN 1u      /* non-last worker: reply body = the outgoing boundary message */
#define QS_F_VERIFY 2u           /* the rows are a speculative verify (P36_STAGE_VERIFY); == P36_RPC_F_VERIFY in the boundary */
#define QS_F_HIDDEN_F16 4u       /* RESERVED (fp16 hidden state). FP32 only in v5: refused */
#define QS_F_PRIO 8u             /* may overtake older queued STEPs of other slots (p36_qstage_pick.h) */
#define QS_F_SAMPLE 16u          /* last stage: compute logits, sample (qs_sample_req follows the header), reply qs_sample_res */
#define QS_F_LOGITS 32u          /* last stage: compute the logits and keep them in the slot's session, reply the ack */
#define QS_F_POS3 64u            /* RESERVED, vision M-RoPE positions: refused */
#define QS_F_DRAFT 128u          /* RESERVED for pooled MTP: draft after the sample, append qs_draft_res */
#define QS_F_MTP_FILL 256u       /* RESERVED: fill MTP KV for these rows */
#define QS_F_LOGITS_OUT 512u     /* last stage, parity: reply rows x n_vocab f32 (VERIFY: all rows). Worker needs --parity */
#define QS_F_TOP2 1024u          /* last stage: reply rows x 2 int32 (argmax, second), found on the GPU */
#define QS_F_KNOWN_V5 (QS_F_NEED_HIDDEN | QS_F_VERIFY | QS_F_PRIO | QS_F_SAMPLE | QS_F_LOGITS | QS_F_LOGITS_OUT | QS_F_TOP2)
#define QS_F_HEAD_MASK (QS_F_SAMPLE | QS_F_LOGITS | QS_F_LOGITS_OUT | QS_F_TOP2)

typedef struct { uint32_t slot, ctx; } qs_create;
/* config_hash = p36_qwen4_stage_config_hash of the slot's new session. The coordinator
 * compares it with the hash of its own slot session and refuses the slot on a difference. 0 = not a Qwen4 session. */
typedef struct { int32_t status; uint32_t pad; uint64_t config_hash; } qs_create_res;
typedef struct { uint32_t slot, pos0, n_tok, flags; } qs_step;
/* commit: n = commit_n; rewind: n = keep_n. start = position of the verify's first row (the session position before
 * the verify). verify_n = rows of that verify. The worker keeps the verify tokens from the STEP, none travel here. */
typedef struct { uint32_t slot, start, verify_n, n; } qs_spec_ctl;

/* Every message id goes into this switch: a duplicate value is a compile error (duplicate case). */
static inline int qs_msg_id_known(uint32_t id) {
    switch (id) {
    case QS_HELLO_EXT: case QS_CREATE: case QS_STEP: case QS_FREE: case QS_SNAPSHOT: case QS_ROLLBACK:
    case QS_SAVE_STAGE: case QS_LOAD_STAGE: case QS_VENC: case QS_VENC_CAP: case QS_SPEC_COMMIT: case QS_SPEC_REWIND:
    case QS_SPEC_ABORT:
        return 1;
    default:
        return 0;
    }
}
/* 1 for an id this v5 worker serves, 0 for a reserved or unknown one (refused with an ERROR frame). */
static inline int qs_msg_id_served(uint32_t id) {
    return id == QS_CREATE || id == QS_STEP || id == QS_FREE || id == QS_SPEC_COMMIT || id == QS_SPEC_REWIND;
}
_Static_assert((QS_F_NEED_HIDDEN | QS_F_VERIFY | QS_F_HIDDEN_F16 | QS_F_PRIO | QS_F_SAMPLE | QS_F_LOGITS | QS_F_POS3 |
                QS_F_DRAFT | QS_F_MTP_FILL | QS_F_LOGITS_OUT | QS_F_TOP2) ==
               (QS_F_NEED_HIDDEN + QS_F_VERIFY + QS_F_HIDDEN_F16 + QS_F_PRIO + QS_F_SAMPLE + QS_F_LOGITS + QS_F_POS3 +
                QS_F_DRAFT + QS_F_MTP_FILL + QS_F_LOGITS_OUT + QS_F_TOP2), "qs step flags share a bit");
_Static_assert(sizeof(qs_step) == 16 && sizeof(qs_spec_ctl) == 16 && sizeof(qs_create_res) == 16, "fixed wire sizes");

/* HELLO of a Qwen4 stage: KL p36_rpc_hello with the Qwen4 dims and the qstage version in loop_count. The coordinator
 * presents [0, worker.il_start) (everything before that worker), so the ranges touch for 2 and for 3 stages. */
static inline p36_rpc_hello qs_make_hello(uint32_t il_start, uint32_t il_end, uint32_t n_vocab, uint32_t ctx,
                                          uint32_t prefill_cap, uint64_t fingerprint, uint32_t stage_id, uint32_t n_stages,
                                          int auth) {
    p36_rpc_hello h;
    memset(&h, 0, sizeof(h));
    h.version = P36_RPC_VERSION;
    h.n_logical_layer = QS_N_LAYER;
    h.n_embd = QS_EMBD;
    h.n_vocab = n_vocab;
    h.loop_start = 0u; h.loop_end = 0u; h.loop_count = QS_PROTO_VERSION;
    h.il_start = il_start; h.il_end = il_end;
    h.ctx_size = ctx; h.prefill_cap = prefill_cap;
    h.fingerprint_hi = (uint32_t)(fingerprint >> 32); h.fingerprint_lo = (uint32_t)fingerprint;
    h.flags = auth ? P36_RPC_HF_AUTH : 0u;
    h.stage_id = stage_id; h.n_stages = n_stages;
    return h;
}

/* Model fingerprint for the HELLO. A BCQ model is a directory, and the stages of a pipeline hold different file
 * subsets (the experts of their own layers only), so the directory itself is no model identity: it is fingerprinted
 * by its <dir>/bcq.json, 64-bit FNV-1a over the file size and the whole content (qs_file_fingerprint). A model file
 * is fingerprinted by p36_rpc_model_fingerprint (GGUF header and tensor-info block). Returns 0 when nothing can be
 * read (the caller refuses to start: the handshake would compare 0 with 0). */
#define QS_FP_FILE_MAX (64ull << 20)   /* bcq.json is a few KiB; anything above this is not a manifest */
static inline uint64_t qs_file_fingerprint(const char *path) {
    struct stat st;
    if (!path || stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
        (unsigned long long)st.st_size > QS_FP_FILE_MAX) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    uint64_t h = 1469598103934665603ull;
    const uint64_t sz = (uint64_t)st.st_size;
    const unsigned char *p = (const unsigned char *)&sz;
    for (size_t i = 0; i < sizeof(sz); i++) { h ^= p[i]; h *= 1099511628211ull; }
    unsigned char buf[4096];
    uint64_t total = 0;
    size_t got;
    while ((got = fread(buf, 1, sizeof(buf), f)) > 0) {
        for (size_t i = 0; i < got; i++) { h ^= buf[i]; h *= 1099511628211ull; }
        total += got;
    }
    const int bad = ferror(f) || total != sz;
    fclose(f);
    if (bad) return 0;
    return h ? h : 1u;
}
static inline uint64_t qs_stage_fingerprint(const char *model) {
    struct stat sb;
    if (!model) return 0;
    if (stat(model, &sb) == 0 && S_ISDIR(sb.st_mode)) {
        char mf[4096];
        const int n = snprintf(mf, sizeof(mf), "%s/bcq.json", model);
        if (n < 0 || (size_t)n >= sizeof(mf)) return 0;
        return qs_file_fingerprint(mf);
    }
    return p36_rpc_model_fingerprint(model);
}

#endif
