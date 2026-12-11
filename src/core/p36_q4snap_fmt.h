/* Record format of a Qwen4 pipeline-stage checkpoint.  Pure C, no GPU: the size and header rules are
 * shared by p36_qwen4_stage_save / _load (core_qwen4_stage_snap.inc) and the unit test tests/test_q4snap_fmt.c,
 * so the writer, the reader and the sizing cannot drift apart.
 *
 * Record = header (P36_Q4SC_HDR_WORDS u32) + body.
 * KV part (P36_Q4SC_PART_KV):
 *   per full-attention layer il in [il_start, il_end), ascending:
 *     K rows [kv_from, rows), V rows [kv_from, rows)
 *     if QSA: pool q8 blocks [kv_from/4, nblk), pool scale blocks [kv_from/4, nblk)    nblk = min(ceil(rows/4), qsa_blocks)
 *   if MTP: MTP K rows, MTP V rows [kv_from, rows)
 *   if QSA_MTP: pool q8 + scale blocks of layer 40, same block range
 * TAIL part (P36_Q4SC_PART_TAIL):
 *   per layer il in [il_start, il_end), ascending: attention -> kraw tail (if QSA); GDN -> conv, state
 *   if PLE: PLE conv history
 *   if LAST: q4_last_h, last_h, (LAST_H_RAW) last_h_raw, (QSA_MTP) kraw tail of layer 40, (LOGITS) logits
 */
#ifndef P36_Q4SNAP_FMT_H
#define P36_Q4SNAP_FMT_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define P36_Q4SC_MAGIC     0x43533451u   /* "Q4SC" */
#define P36_Q4SC_VERSION   1u
#define P36_Q4SC_HDR_WORDS 14u
#define P36_Q4SC_PART_KV   1u            /* = P36_CKPT_KV */
#define P36_Q4SC_PART_TAIL 2u            /* = P36_CKPT_TAIL */
#define P36_Q4SC_KV_ALIGN  32u           /* kv_from rule of the p36_ckpt chain; also a multiple of the QSA block (4) */

enum {
    P36_Q4SC_F_QSA        = 1u,    /* QSA pool + kraw tails present for the attention layers of the range */
    P36_Q4SC_F_MTP        = 2u,    /* last stage holds the MTP KV */
    P36_Q4SC_F_QSA_MTP    = 4u,    /* pool + kraw tail of layer 40 (MTP) */
    P36_Q4SC_F_STATE_F16  = 8u,    /* GDN state stored as the runtime holds it: f16 */
    P36_Q4SC_F_PLE        = 16u,   /* range owns the PLE layer */
    P36_Q4SC_F_LAST       = 32u,   /* il_end == n_layer */
    P36_Q4SC_F_LOGITS     = 64u,   /* tail carries valid logits */
    P36_Q4SC_F_LAST_H_RAW = 128u,
    P36_Q4SC_F_ALL        = 255u
};

typedef struct {
    uint32_t magic, version, il_start, il_end, rows, kv_from, type_k, type_v, parts, flags, ctx, prefill_cap;
    uint64_t cfg_hash;
} p36_q4sc_hdr;

/* Per-model geometry, in bytes.  attn_mask bit il = layer il is full attention (n_layer <= 64). */
typedef struct {
    uint32_t n_layer;
    uint64_t attn_mask;
    uint64_t k_row, v_row;         /* full-attention KV row bytes (cache type dependent) */
    uint64_t mtp_k_row, mtp_v_row;
    uint32_t qsa_blocks;           /* qsa_max_blocks of the runtime (0 = no QSA) */
    uint64_t pool_q8_block;        /* 128 */
    uint64_t pool_sc_block;        /* 4 */
    uint64_t kraw_bytes;           /* 4 x 128 f32 */
    uint64_t conv_bytes;           /* GDN conv history */
    uint64_t state_bytes;          /* GDN state as stored (f16 or f32) */
    uint64_t ple_bytes;            /* 9 x 4 x n_embd f32 */
    uint64_t hc_bytes;             /* q4_last_h: 4 x n_embd f32 */
    uint64_t embd_bytes;           /* last_h, last_h_raw: n_embd f32 */
    uint64_t logits_bytes;         /* n_vocab f32 */
} p36_q4sc_geom;

static inline void p36_q4sc_hdr_pack(const p36_q4sc_hdr *h, uint32_t w[P36_Q4SC_HDR_WORDS]) {
    w[0] = h->magic; w[1] = h->version; w[2] = h->il_start; w[3] = h->il_end; w[4] = h->rows; w[5] = h->kv_from;
    w[6] = h->type_k; w[7] = h->type_v; w[8] = h->parts; w[9] = h->flags; w[10] = h->ctx; w[11] = h->prefill_cap;
    w[12] = (uint32_t)(h->cfg_hash & 0xffffffffu); w[13] = (uint32_t)(h->cfg_hash >> 32);
}

static inline void p36_q4sc_hdr_unpack(const uint32_t w[P36_Q4SC_HDR_WORDS], p36_q4sc_hdr *h) {
    h->magic = w[0]; h->version = w[1]; h->il_start = w[2]; h->il_end = w[3]; h->rows = w[4]; h->kv_from = w[5];
    h->type_k = w[6]; h->type_v = w[7]; h->parts = w[8]; h->flags = w[9]; h->ctx = w[10]; h->prefill_cap = w[11];
    h->cfg_hash = (uint64_t)w[12] | ((uint64_t)w[13] << 32);
}

/* Structural check of a header on its own.  Returns NULL if valid, else a reason. */
static inline const char *p36_q4sc_hdr_check(const p36_q4sc_hdr *h, uint32_t n_layer) {
    if (h->magic != P36_Q4SC_MAGIC) return "bad magic";
    if (h->version != P36_Q4SC_VERSION) return "unknown version";
    if (h->il_start >= h->il_end || h->il_end > n_layer) return "bad layer range";
    if (h->parts == 0u || (h->parts & ~(P36_Q4SC_PART_KV | P36_Q4SC_PART_TAIL)) != 0u) return "bad parts";
    if ((h->flags & ~(uint32_t)P36_Q4SC_F_ALL) != 0u) return "unknown flags";
    if (((h->flags & P36_Q4SC_F_LAST) != 0u) != (h->il_end == n_layer)) return "LAST flag does not match the range";
    if ((h->flags & (P36_Q4SC_F_MTP | P36_Q4SC_F_QSA_MTP | P36_Q4SC_F_LOGITS | P36_Q4SC_F_LAST_H_RAW)) &&
        !(h->flags & P36_Q4SC_F_LAST)) return "last-stage flags on a middle stage";
    if ((h->flags & P36_Q4SC_F_QSA_MTP) && !(h->flags & P36_Q4SC_F_QSA)) return "QSA_MTP without QSA";
    if (h->rows == 0u || h->rows >= h->ctx) return "bad position";
    if ((h->kv_from % P36_Q4SC_KV_ALIGN) != 0u || h->kv_from > h->rows) return "bad kv_from";
    return NULL;
}

static inline uint32_t p36_q4sc_nblk(uint32_t rows, uint32_t qsa_blocks) {
    uint32_t n = (rows + 3u) / 4u;
    return n < qsa_blocks ? n : qsa_blocks;
}

static inline bool p36_q4sc_is_attn(const p36_q4sc_geom *g, uint32_t il) {
    return il < 64u && ((g->attn_mask >> il) & 1u) != 0u;
}

/* Body bytes of the KV part alone. */
static inline uint64_t p36_q4sc_kv_bytes(const p36_q4sc_hdr *h, const p36_q4sc_geom *g) {
    const uint64_t rows = (uint64_t)h->rows - h->kv_from;
    const uint32_t nblk = p36_q4sc_nblk(h->rows, g->qsa_blocks);
    const uint32_t b0 = h->kv_from / 4u;
    const uint64_t blks = nblk > b0 ? (uint64_t)(nblk - b0) : 0u;
    const uint64_t pool = (h->flags & P36_Q4SC_F_QSA) ? blks * (g->pool_q8_block + g->pool_sc_block) : 0u;
    uint64_t b = 0;
    for (uint32_t il = h->il_start; il < h->il_end; il++)
        if (p36_q4sc_is_attn(g, il)) b += rows * (g->k_row + g->v_row) + pool;
    if (h->flags & P36_Q4SC_F_MTP) b += rows * (g->mtp_k_row + g->mtp_v_row);
    if (h->flags & P36_Q4SC_F_QSA_MTP) b += blks * (g->pool_q8_block + g->pool_sc_block);
    return b;
}

/* Body bytes of the TAIL part alone. */
static inline uint64_t p36_q4sc_tail_bytes(const p36_q4sc_hdr *h, const p36_q4sc_geom *g) {
    uint64_t b = 0;
    for (uint32_t il = h->il_start; il < h->il_end; il++) {
        if (p36_q4sc_is_attn(g, il)) { if (h->flags & P36_Q4SC_F_QSA) b += g->kraw_bytes; }
        else b += g->conv_bytes + g->state_bytes;
    }
    if (h->flags & P36_Q4SC_F_PLE) b += g->ple_bytes;
    if (h->flags & P36_Q4SC_F_LAST) {
        b += g->hc_bytes + g->embd_bytes;
        if (h->flags & P36_Q4SC_F_LAST_H_RAW) b += g->embd_bytes;
        if (h->flags & P36_Q4SC_F_QSA_MTP) b += g->kraw_bytes;
        if (h->flags & P36_Q4SC_F_LOGITS) b += g->logits_bytes;
    }
    return b;
}

/* Whole record: header + the parts named in h->parts. */
static inline uint64_t p36_q4sc_bytes(const p36_q4sc_hdr *h, const p36_q4sc_geom *g) {
    uint64_t b = (uint64_t)P36_Q4SC_HDR_WORDS * sizeof(uint32_t);
    if (h->parts & P36_Q4SC_PART_KV) b += p36_q4sc_kv_bytes(h, g);
    if (h->parts & P36_Q4SC_PART_TAIL) b += p36_q4sc_tail_bytes(h, g);
    return b;
}

/* Does a stored header fit the session that loads it?  `want` carries the loader's range, cache types, ctx, prefill cap,
 * config hash and the flags its runtime implies (LOGITS is the writer's choice and is not compared).  NULL if it fits. */
static inline const char *p36_q4sc_hdr_match(const p36_q4sc_hdr *got, const p36_q4sc_hdr *want) {
    if (got->il_start != want->il_start || got->il_end != want->il_end) return "layer range differs";
    if (got->type_k != want->type_k || got->type_v != want->type_v) return "KV cache types differ";
    if (got->ctx != want->ctx) return "context size differs (QSA block count)";
    if (got->prefill_cap != want->prefill_cap) return "prefill cap differs";
    if (got->cfg_hash != want->cfg_hash) return "stage config hash differs";
    if ((got->flags & ~(uint32_t)P36_Q4SC_F_LOGITS) != (want->flags & ~(uint32_t)P36_Q4SC_F_LOGITS))
        return "runtime layout flags differ (QSA, MTP, GDN precision, PLE)";
    return NULL;
}
#endif
