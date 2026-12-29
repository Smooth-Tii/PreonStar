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
#include <stdlib.h>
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
#define QS_HELLO_EXT 30u     /* C->W: the numerics env list (text, see qs_env_collect) after HELLO + auth -> RESULT qs_hello_ext_res + names */
#define QS_CREATE 31u        /* qs_create -> RESULT qs_create_res */
#define QS_STEP 32u          /* qs_step ... -> RESULT qs_step echo + body (see qs_reply_body_len) */
/* 33 (QS_RESULT), 34 (QS_ERR), 36 (QS_RESULT_T) were reply ids of the earlier protocol. Not used here: replies are KL RESULT / ERROR. */
#define QS_FREE 35u          /* uint32 slot -> RESULT int32 0 */
/* 37..40: per-stage snapshots, served by a worker built with them. A v5 worker without them refuses them with an
 * ERROR frame and keeps serving. The coordinator then turns snapshots off for the pool (no version bump: the HELLO is unchanged). Every semantic
 * failure is a status in the RESULT, the worker keeps serving; only a malformed frame is an ERROR. */
#define QS_SNAPSHOT 37u      /* qs_snap -> RESULT int32: 0, or -errno (p36_qwen4_stage_snapshot of the slot's session) */
#define QS_ROLLBACK 38u      /* qs_snap -> RESULT int32: 0, or -errno (p36_qwen4_stage_rollback); the slot is then at pos */
#define QS_SAVE_STAGE 39u    /* qs_save -> RESULT qs_save_res: the worker writes its record to its --ckpt-dir */
#define QS_LOAD_STAGE 40u    /* qs_load + n_tok x int32 tokens -> RESULT qs_load_res: the worker loads its record */
#define QS_VENC 41u          /* RESERVED, vision (out of scope). Refused in v5. */
#define QS_VENC_CAP 42u      /* RESERVED, vision. Refused in v5. */
#define QS_SPEC_COMMIT 43u   /* qs_spec_ctl (n = commit_n) -> RESULT int32: 0, or -errno (-EIO: replay the accepted rows) */
#define QS_SPEC_REWIND 44u   /* qs_spec_ctl (n = keep_n)   -> RESULT int32: 0, or -errno */
#define QS_SPEC_ABORT 45u    /* qs_spec_ctl (n = 0): drop a pending verify (p36_qwen4_stage_abort_verify) -> RESULT int32 */
/* Pool batch: one decode token for each of 2..QS_MAX_BATCH slots in ONE stage forward.
 * qs_bstep + n_rows x qs_brow + per-row extras + n_rows tokens + an n_rows decode boundary -> RESULT qs_bstep echo +
 * the rows + body (qs_breply_body_len). Sent only to a worker whose CREATE reply carried QS_CAP_BATCH. */
#define QS_STEP_BATCH 46u
/* In-RAM worker checkpoint save (same qs_save / qs_save_res layout as QS_SAVE_STAGE, but stored in the worker's
 * bounded in-RAM LRU pool without touching disk; QS_LOAD_STAGE checks RAM first then --ckpt-dir). Sent only when
 * every worker's CREATE reply carried QS_CAP_RAM_CKPT. */
#define QS_SAVE_STAGE_RAM 47u

/* ---- STEP flags ---- */
#define QS_F_NEED_HIDDEN 1u      /* non-last worker: reply body = the outgoing boundary message */
#define QS_F_VERIFY 2u           /* the rows are a speculative verify (P36_STAGE_VERIFY); == P36_RPC_F_VERIFY in the boundary */
#define QS_F_HIDDEN_F16 4u       /* boundary hidden state travels as IEEE FP16 (2x smaller wire; negotiated via QS_CAP_HIDDEN_F16) */
#define QS_F_PRIO 8u             /* may overtake older queued STEPs of other slots (p36_qstage_pick.h) */
#define QS_F_SAMPLE 16u          /* last stage: compute logits, sample (qs_sample_req follows the header), reply qs_sample_res */
#define QS_F_LOGITS 32u          /* last stage: compute the logits and keep them in the slot's session, reply the ack */
#define QS_F_POS3 64u            /* vision M-RoPE metadata + optional per-token (t,h,w) positions follow tokens */
#define QS_F_DRAFT 128u          /* last stage, with SAMPLE: draft for the sampled token; qs_spec_req in, qs_spec_res out */
#define QS_F_MTP_FILL 256u       /* last stage only: fill the MTP KV for these rows; the slot keeps mtp_kv_end */
#define QS_F_LOGITS_OUT 512u     /* last stage, parity: reply rows x n_vocab f32 (VERIFY: all rows). Worker needs --parity */
#define QS_F_TOP2 1024u          /* last stage: reply rows x 2 int32 (argmax, second), found on the GPU */
#define QS_F_KNOWN_V5 (QS_F_NEED_HIDDEN | QS_F_VERIFY | QS_F_HIDDEN_F16 | QS_F_PRIO | QS_F_SAMPLE | QS_F_LOGITS | QS_F_POS3 | QS_F_DRAFT | QS_F_MTP_FILL | QS_F_LOGITS_OUT | QS_F_TOP2)
#define QS_F_HEAD_MASK (QS_F_SAMPLE | QS_F_LOGITS | QS_F_LOGITS_OUT | QS_F_TOP2)

/* HELLO_EXT reply: status 0 = the env lists agree. Else -EINVAL, n_diff = number of differing names, and the text after
 * the struct is the comma separated list of those names (at most QS_ENV_NAMES_MAX bytes). */
typedef struct { int32_t status; uint32_t n_diff; } qs_hello_ext_res;
typedef struct { uint32_t slot, ctx; } qs_create;
/* config_hash = p36_qwen4_stage_config_hash of the slot's new session. The coordinator
 * compares it with the hash of its own slot session and refuses the slot on a difference. 0 = not a Qwen4 session. */
typedef struct { int32_t status; uint32_t pad; uint64_t config_hash; } qs_create_res;
/* qs_create_res.pad carries the worker's capabilities (it was always 0 before, so an older worker reads as "no
 * capability"): bit 0 QS_CAP_MTP = this last stage holds an MTP head and serves QS_F_DRAFT; bits 8..15 = its
 * mtp_draft_tokens. Layout unchanged. */
#define QS_CAP_MTP 1u
static inline uint32_t qs_caps_make(int mtp, int mtp_draft_tokens) {
    const uint32_t d = mtp_draft_tokens < 0 ? 0u : mtp_draft_tokens > 255 ? 255u : (uint32_t)mtp_draft_tokens;
    return mtp ? (QS_CAP_MTP | (d << 8)) : 0u;
}
static inline int qs_caps_mtp(uint32_t caps) { return (caps & QS_CAP_MTP) != 0u && ((caps >> 8) & 0xffu) > 1u; }
static inline int qs_caps_mtp_draft(uint32_t caps) { return (int)((caps >> 8) & 0xffu); }
/* Pool batch: bit 1 = this worker serves QS_STEP_BATCH (rows run through the Qwen4 batched rows driver).
 * An older worker sends 0 and gets one STEP per session. */
#define QS_CAP_BATCH 2u
static inline int qs_caps_batch(uint32_t caps) { return (caps & QS_CAP_BATCH) != 0u; }
/* The bit a worker advertises. It means "batches WILL run as one forward": a worker whose sessions are MTP-enabled (last
 * stage with an MTP head) would run every row serially (the rows driver refuses mtp_enabled), so it does not set it;
 * disabled = P36_QSTAGE_BATCH=0. */
static inline uint32_t qs_caps_batch_bit(int mtp_sessions, int disabled) {
    return (mtp_sessions || disabled) ? 0u : QS_CAP_BATCH;
}
/* JSON mode: bit 3 = this last stage serves QS_SF_JSON on a QS_F_SAMPLE STEP (p36_qstage_sample.h). An older worker sends
 * 0 and refuses the flag; the coordinator then keeps refusing response_format with --qpool.
 * Vision M-RoPE: bit 4 = this worker serves QS_F_POS3 on QS_STEP (vision embeddings run on coordinator, worker receives
 * rope_delta + QSA pre[9] + optional per-token (t,h,w) positions).
 * FP16 wire: bit 5 = this worker serves QS_F_HIDDEN_F16 on QS_STEP and QS_STEP_BATCH (P36_RPC_DTYPE_FP16 boundaries).
 * RAM checkpoint store: bit 6 = this worker serves QS_SAVE_STAGE_RAM and checks its in-RAM LRU store in QS_LOAD_STAGE.
 * Bit 7 stays reserved: 0. */
#define QS_CAP_JSON 8u
#define QS_CAP_POS3 16u
#define QS_CAP_HIDDEN_F16 32u
#define QS_CAP_RAM_CKPT 64u
#define QS_CAP_MTP_DRAFT_MASK 0xff00u   /* bits 8..15: mtp_draft_tokens (qs_caps_make) */
static inline int qs_caps_hidden_f16(uint32_t caps) { return (caps & QS_CAP_HIDDEN_F16) != 0u; }
static inline int qs_caps_ram_ckpt(uint32_t caps) { return (caps & QS_CAP_RAM_CKPT) != 0u; }
/* MTP by load (rebase/mtp_by_load/DESIGN.md, PROPOSED, needs Enki's sign-off): bit 2 QS_CAP_BATCH_MTP = this last stage
 * holds an MTP head AND runs a QS_STEP_BATCH whose rows carry QS_BR_MTP_FILL as one forward plus a per-row MTP fill
 * (the single-session fill call of a 1-row STEP). Such a worker also sets QS_CAP_BATCH: the bit means "batches run as
 * one forward" again, now true for MTP workers. batch_mtp_disabled = P36_QSTAGE_BATCH_MTP=0: the old rule. */
#define QS_CAP_BATCH_MTP 4u
static inline int qs_caps_batch_mtp(uint32_t caps) { return qs_caps_batch(caps) && (caps & QS_CAP_BATCH_MTP) != 0u; }
static inline uint32_t qs_caps_batch_bits(int mtp_sessions, int disabled, int batch_mtp_disabled) {
    if (disabled) return 0u;
    if (!mtp_sessions) return QS_CAP_BATCH;
    return batch_mtp_disabled ? 0u : (QS_CAP_BATCH | QS_CAP_BATCH_MTP);
}
/* May a plain continuous row go into a QS_STEP_BATCH? fill = the row fills the MTP KV on the last stage. */
static inline int qs_batch_row_ok(uint32_t caps, int fill) { return fill ? qs_caps_batch_mtp(caps) : qs_caps_batch(caps); }
/* every capability bit is its own: OR == sum means no two share a bit (as the STEP flag check) */
_Static_assert((QS_CAP_MTP | QS_CAP_BATCH | QS_CAP_BATCH_MTP | QS_CAP_JSON | QS_CAP_POS3 | QS_CAP_HIDDEN_F16 |
                QS_CAP_RAM_CKPT | QS_CAP_MTP_DRAFT_MASK) ==
               (QS_CAP_MTP + QS_CAP_BATCH + QS_CAP_BATCH_MTP + QS_CAP_JSON + QS_CAP_POS3 + QS_CAP_HIDDEN_F16 +
                QS_CAP_RAM_CKPT + QS_CAP_MTP_DRAFT_MASK),
               "QS_CAP_* bits are disjoint");
_Static_assert(QS_CAP_BATCH_MTP == 4u && QS_CAP_JSON == 8u && QS_CAP_POS3 == 16u && QS_CAP_HIDDEN_F16 == 32u &&
               QS_CAP_RAM_CKPT == 64u,
               "caps bit 2 = BATCH_MTP, bit 3 = JSON, bit 4 = POS3, bit 5 = HIDDEN_F16, bit 6 = RAM_CKPT");
static inline int qs_caps_json(uint32_t caps) { return (caps & QS_CAP_JSON) != 0u; }
static inline int qs_caps_pos3(uint32_t caps) { return (caps & QS_CAP_POS3) != 0u; }
typedef struct { uint32_t slot, pos0, n_tok, flags; } qs_step;
/* Follows tokens when QS_F_POS3 is set on a QS_STEP (n_tok > 0): vision session M-RoPE state.
 * rope_delta: current session M-RoPE offset for text/MTP rows.
 * has_mpos: 1 = n_tok * 3 uint32_t (t,h,w) positions immediately follow this struct (image rows);
 *           0 = post-image text rows (every row sits at pos + rope_delta on all 3 axes).
 * pre[9]: 3D M-RoPE (t,h,w) for the (pos0 & 3) preceding rows in [pos0 & ~3, pos0) for QSA block pooling. */
typedef struct {
    int32_t rope_delta;
    uint32_t has_mpos;
    uint32_t pre[9];
    uint32_t pad;
} qs_pos3_hdr;
_Static_assert(sizeof(qs_pos3_hdr) == 48, "qs_pos3_hdr fixed wire size");
static inline size_t qs_pos3_bytes(uint32_t has_mpos, uint32_t n_tok) {
    return sizeof(qs_pos3_hdr) + (has_mpos ? (size_t)n_tok * 3u * sizeof(uint32_t) : 0u);
}
/* QS_STEP_BATCH header and row. magic tells a batch reply from a STEP reply (a STEP echo starts with its slot, which is
 * < QS_MAX_SLOTS). seq: chosen by the coordinator, echoed, matches the reply to its ring entry. extra_len: bytes of this
 * row's qs_sample_req (+ bias pairs) in the extras block, 0 without QS_F_SAMPLE. */
#define QS_BSTEP_MAGIC 0x31425351u   /* "QSB1" */
#define QS_MAX_BATCH 4u              /* == P36_RPC_MAX_ROWS: rows of one decode boundary */
typedef struct { uint32_t magic, n_rows, flags, seq; } qs_bstep;
typedef struct { uint32_t slot, pos0, extra_len, rflags; } qs_brow;
/* qs_brow.rflags (was the reserved pad, which had to be 0): per-row flags. MTP by load (PROPOSED): bit 0
 * QS_BR_MTP_FILL = last stage only, fill this row's MTP KV (as QS_F_MTP_FILL on a 1-row STEP); only to a worker with
 * QS_CAP_BATCH_MTP. Every other bit is reserved and must be 0 (QS_PE_BATCH). */
#define QS_BR_MTP_FILL 1u
#define QS_BR_KNOWN QS_BR_MTP_FILL
/* Does the last stage fill this row? (--mtp-fill always fills every row, as for a STEP.) */
static inline int qs_brow_fill(uint32_t rflags, int fill_always) { return fill_always || (rflags & QS_BR_MTP_FILL) != 0u; }
/* commit: n = commit_n; rewind: n = keep_n. start = position of the verify's first row (the session position before
 * the verify). verify_n = rows of that verify. The worker keeps the verify tokens from the STEP, none travel here. */
typedef struct { uint32_t slot, start, verify_n, n; } qs_spec_ctl;
/* SNAPSHOT / ROLLBACK: snap_id 0..1 (GPU slot of the slot's session), pos = the session position (SNAPSHOT) or the
 * snapshot position (ROLLBACK). SAVE: rows = the position the coordinator expects the slot at; key = the record name
 * (the worker writes <ckpt-dir>/q4p-<key>-<lo>-<hi>.q4sc, KV + tail from row 0). LOAD: the worker loads that record into
 * the slot's session, then sets its tokens to the n_tok tokens that follow the struct (n_tok must equal the record rows). */
typedef struct { uint32_t slot, snap_id, pos, pad; } qs_snap;
typedef struct { uint32_t slot, rows; uint64_t key; } qs_save;
typedef struct { int32_t status; uint32_t pad; uint64_t bytes; } qs_save_res;
typedef struct { uint32_t slot, n_tok; uint64_t key; } qs_load;
/* logits = 1: the record held the last stage's logits for position rows (a sample-only STEP at rows is served).
 * mtp_end (card #280, PROPOSED, was pad = 0): the last stage's MTP KV watermark after the load (version 2 record), <= rows.
 * 0 = a hole: a version 1 record, a stage without MTP, or a worker from before card #280 (which sends 0 here). */
typedef struct { int32_t status; uint32_t rows, logits, mtp_end; } qs_load_res;
/* Record file name of a stage (worker side). */
static inline int qs_ckpt_name(char *out, size_t cap, const char *dir, uint64_t key, uint32_t lo, uint32_t hi) {
    return snprintf(out, cap, "%s/q4p-%016llx-%u-%u.q4sc", dir, (unsigned long long)key, lo, hi);
}

/* Every message id goes into this switch: a duplicate value is a compile error (duplicate case). */
static inline int qs_msg_id_known(uint32_t id) {
    switch (id) {
    case QS_HELLO_EXT: case QS_CREATE: case QS_STEP: case QS_FREE: case QS_SNAPSHOT: case QS_ROLLBACK:
    case QS_SAVE_STAGE: case QS_LOAD_STAGE: case QS_VENC: case QS_VENC_CAP: case QS_SPEC_COMMIT: case QS_SPEC_REWIND:
    case QS_SPEC_ABORT: case QS_STEP_BATCH: case QS_SAVE_STAGE_RAM:
        return 1;
    default:
        return 0;
    }
}
/* 1 for an id this worker serves, 0 for a reserved or unknown one (refused with an ERROR frame). */
static inline int qs_msg_id_served(uint32_t id) {
    return id == QS_HELLO_EXT || id == QS_CREATE || id == QS_STEP || id == QS_FREE || id == QS_SPEC_COMMIT || id == QS_SPEC_REWIND ||
           id == QS_SPEC_ABORT || id == QS_STEP_BATCH || id == QS_SAVE_STAGE_RAM ||
           id == QS_SNAPSHOT || id == QS_ROLLBACK || id == QS_SAVE_STAGE || id == QS_LOAD_STAGE;
}
_Static_assert((QS_F_NEED_HIDDEN | QS_F_VERIFY | QS_F_HIDDEN_F16 | QS_F_PRIO | QS_F_SAMPLE | QS_F_LOGITS | QS_F_POS3 |
                QS_F_DRAFT | QS_F_MTP_FILL | QS_F_LOGITS_OUT | QS_F_TOP2) ==
               (QS_F_NEED_HIDDEN + QS_F_VERIFY + QS_F_HIDDEN_F16 + QS_F_PRIO + QS_F_SAMPLE + QS_F_LOGITS + QS_F_POS3 +
                QS_F_DRAFT + QS_F_MTP_FILL + QS_F_LOGITS_OUT + QS_F_TOP2), "qs step flags share a bit");
_Static_assert(sizeof(qs_step) == 16 && sizeof(qs_spec_ctl) == 16 && sizeof(qs_create_res) == 16 && sizeof(qs_hello_ext_res) == 8, "fixed wire sizes");
_Static_assert(sizeof(qs_bstep) == 16 && sizeof(qs_brow) == 16 && QS_MAX_BATCH == P36_RPC_MAX_ROWS, "fixed batch wire sizes");
_Static_assert(QS_BSTEP_MAGIC >= QS_MAX_SLOTS, "a batch echo must not read as a STEP slot");
_Static_assert(sizeof(qs_snap) == 16 && sizeof(qs_save) == 16 && sizeof(qs_save_res) == 16 && sizeof(qs_load) == 16 &&
               sizeof(qs_load_res) == 16, "fixed snapshot wire sizes");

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

/* ---- handshake additions: model fingerprint and numerics env list ---- */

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

/* Numerics env list (HELLO_EXT). Every variable that changes a kernel or the numerics must agree on all stages: the
 * config hash only covers settings kept in the session. Included: P36_VK_* (with P36_VK_RECURRENT_* and
 * P36_VK_STRICT_PARITY), P36_QSA_*, P36_MTP_*, P36_REWIND_FULL. Excluded: names ending _PROF or _TIMING, names
 * containing LOG, DEBUG, TRACE or VERBOSE (logging), and P36_QPOOL*, P36_SERVER_* (never in the prefixes above). */
#define QS_ENV_MAX 8192u        /* bytes of the HELLO_EXT payload */
#define QS_ENV_NAMES_MAX 1024u  /* bytes of the differing-name list in the reply */
#define QS_ENV_LINES 256u
static inline int qs_env_name_ok(const char *name, size_t nlen) {
    static const char *const pre[] = { "P36_VK_", "P36_QSA_", "P36_MTP_" };
    int in = 0;
    for (size_t i = 0; i < sizeof(pre) / sizeof(pre[0]); i++) {
        const size_t pl = strlen(pre[i]);
        if (nlen > pl && !memcmp(name, pre[i], pl)) in = 1;
    }
    if (nlen == 15u && !memcmp(name, "P36_REWIND_FULL", 15)) in = 1;
    if (!in) return 0;
    char tmp[128];
    if (nlen >= sizeof(tmp)) return 0;
    memcpy(tmp, name, nlen); tmp[nlen] = 0;
    static const char *const tail[] = { "_PROF", "_TIMING" };
    for (size_t i = 0; i < sizeof(tail) / sizeof(tail[0]); i++) {
        const size_t tl = strlen(tail[i]);
        if (nlen >= tl && !memcmp(tmp + nlen - tl, tail[i], tl)) return 0;
    }
    static const char *const has[] = { "LOG", "DEBUG", "TRACE", "VERBOSE" };
    for (size_t i = 0; i < sizeof(has) / sizeof(has[0]); i++) if (strstr(tmp, has[i])) return 0;
    if (nlen == 13u && !memcmp(tmp, "P36_MTP_ADAPT", 13)) return 0;   /* coordinator-side draft_cap policy */
    return 1;
}
static inline int qs_env_cmp(const void *a, const void *b) {
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}
/* Sorted "NAME=VALUE\n" lines of the included variables of envp (NULL-terminated, as environ). Returns the byte count
 * (NUL after it, not counted), or -1 when it does not fit cap or QS_ENV_LINES. */
static inline int qs_env_collect(char *const *envp, char *out, size_t cap) {
    const char *sel[QS_ENV_LINES];
    size_t n = 0;
    for (size_t i = 0; envp && envp[i]; i++) {
        const char *eq = strchr(envp[i], '=');
        if (!eq || !qs_env_name_ok(envp[i], (size_t)(eq - envp[i]))) continue;
        if (n == QS_ENV_LINES) return -1;
        sel[n++] = envp[i];
    }
    qsort(sel, n, sizeof(sel[0]), qs_env_cmp);
    size_t off = 0;
    for (size_t i = 0; i < n; i++) {
        const size_t l = strlen(sel[i]);
        if (off + l + 2u > cap) return -1;
        memcpy(out + off, sel[i], l); off += l;
        out[off++] = '\n';
    }
    if (off >= cap) return -1;
    out[off] = 0;
    return (int)off;
}
typedef struct { const char *name, *val; size_t nlen, vlen; } qs_env_ent;
static inline int qs_env_parse(const char *t, size_t len, qs_env_ent *e) {
    int n = 0;
    size_t i = 0;
    while (i < len) {
        const char *ln = t + i;
        const char *nl = (const char *)memchr(ln, '\n', len - i);
        const size_t l = nl ? (size_t)(nl - ln) : len - i;
        const char *eq = (const char *)memchr(ln, '=', l);
        if (!eq) return -1;
        if (n == (int)QS_ENV_LINES) return -1;
        e[n].name = ln; e[n].nlen = (size_t)(eq - ln); e[n].val = eq + 1; e[n].vlen = l - e[n].nlen - 1u;
        n++;
        i += l + (nl ? 1u : 0u);
    }
    return n;
}
static inline const qs_env_ent *qs_env_find(const qs_env_ent *e, int n, const qs_env_ent *k) {
    for (int i = 0; i < n; i++) if (e[i].nlen == k->nlen && !memcmp(e[i].name, k->name, k->nlen)) return &e[i];
    return NULL;
}
/* Compare two env lists. Returns the number of names that are set on one side only or differ in value (0 = agree),
 * -1 when a list does not parse. names gets the comma separated list (truncated at cap, always NUL ended). */
static inline int qs_env_diff(const char *a, size_t alen, const char *b, size_t blen, char *names, size_t cap) {
    qs_env_ent ea[QS_ENV_LINES], eb[QS_ENV_LINES];
    const int na = qs_env_parse(a, alen, ea), nb = qs_env_parse(b, blen, eb);
    if (na < 0 || nb < 0) return -1;
    if (names && cap) names[0] = 0;
    size_t off = 0;
    int diff = 0;
    for (int pass = 0; pass < 2; pass++) {
        const qs_env_ent *x = pass ? eb : ea, *y = pass ? ea : eb;
        const int nx = pass ? nb : na, ny = pass ? na : nb;
        for (int i = 0; i < nx; i++) {
            const qs_env_ent *o = qs_env_find(y, ny, &x[i]);
            if (pass && o) continue;                                   /* pass 1: only names missing on the first side */
            if (o && o->vlen == x[i].vlen && !memcmp(o->val, x[i].val, x[i].vlen)) continue;
            diff++;
            if (names && off + x[i].nlen + 2u < cap) {
                if (off) names[off++] = ',';
                memcpy(names + off, x[i].name, x[i].nlen); off += x[i].nlen;
                names[off] = 0;
            }
        }
    }
    return diff;
}

/* CREATE reply check, coordinator side. 0 = ok; else a message in err (clear, names both hashes). */
static inline int qs_create_check(const qs_create_res *r, uint64_t mine, char *err, size_t errlen) {
    if (r->status != 0) { snprintf(err, errlen, "worker could not create the slot (status %d)", (int)r->status); return -1; }
    if (r->config_hash != mine) {
        snprintf(err, errlen, "config hash differs: local %016llx worker %016llx (KV types, GDN state, QSA, ctx, prefill cap, quality)",
                 (unsigned long long)mine, (unsigned long long)r->config_hash);
        return -2;
    }
    return 0;
}

/* MTP KV watermark of a slot on the last stage: positions [0, end) have MTP KV rows. A STEP of n rows at pos0
 * advances it only when it was filled and starts exactly at the watermark. A hole (a step without MTP_FILL) stays
 * a hole: the watermark does not move past it. A restart at pos 0 resets it (the caller). */
static inline uint32_t qs_mtp_kv_advance(uint32_t end, uint32_t pos0, uint32_t n, int filled) {
    return (filled && end == pos0) ? pos0 + n : end;
}
/* A rewind to keep_n rows of a verify that started at start_pos cuts the watermark back. */
static inline uint32_t qs_mtp_kv_rewind(uint32_t end, uint32_t start_pos, uint32_t keep_n) {
    return end > start_pos + keep_n ? start_pos + keep_n : end;
}
/* A speculative cycle may start at pos only when the MTP KV is complete up to it. */
static inline int qs_mtp_kv_ready(uint32_t end, uint32_t pos) { return end == pos; }
/* Card #280. WP7 ROLLBACK to a snapshot at pos taken with watermark snap_end (<= pos): the snapshot's watermark, unless
 * the live one was cut below it since (a rollback to a lower snapshot, after which a draft may have written MTP KV rows
 * under snap_end): then the hole stays at the live value. Coordinator mirror and worker use the same rule. */
static inline uint32_t qs_mtp_kv_after_rollback(uint32_t live_end, uint32_t snap_end, uint32_t pos) {
    uint32_t e = snap_end < pos ? snap_end : pos;
    return live_end < e ? live_end : e;
}

#endif
