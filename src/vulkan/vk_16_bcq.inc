/* =========================================================================
 * BCQ (BC-250-native XCOAL weight format) Vulkan runtime.
 *
 * Owns:
 *   - 6 wave32 compute pipelines (bcq_wht32, bcq_dense_{nf4b,q6r,q8r},
 *     bcq_moe_gate_up, bcq_moe_down)
 *   - Dedicated planned DEVICE_LOCAL bump arena (packs ~12 GiB of weights
 *     into <= 8 amdgpu BOs with zero wasted padding)
 *   - Global codebooks (cb_gu, cb_dn), packed 1-bit WHT-32 sign masks,
 *     dense tensor registry, and per-layer MoE (blob + expert_table) registry
 *   - Lazily grown GPU-only activation scratch (x16, mid, mid16)
 * ========================================================================= */

#define P36_VK_BCQ_MAX_DENSE  1024u
#define P36_VK_BCQ_MAX_LAYERS 64u
#define P36_VK_BCQ_ARENA_CAP  (2ull << 30) /* 2 GiB max block */

typedef struct {
    p36_gpu_tensor *buf;
    p36_gpu_tensor *perm_buf; /* optional U32[N] row->vocab permutation (FlashHead / bucketed lm_head) */
    p36_gpu_tensor *act_buf;  /* optional U32[N] active hot-row indices for script-masked MTP drafting */
    uint32_t *hot_perm;       /* CPU copy of perm[0..N-1] for script-masked draft compaction */
    uint8_t  *hot_cats;       /* CPU per-hot-row script bitmask */
    uint32_t n_active;        /* entries currently uploaded in act_buf */
    uint8_t  act_mask;        /* script mask corresponding to act_buf */
    bool     scripts_ready;
    uint32_t ldy;          /* perm_buf set: Y row stride (vocab size); rows scatter to perm[row] < ldy */
    bool has_cold;         /* bucketed lm_head: dense[cold_id] (nf4b, perm) writes the remaining rows */
    uint32_t cold_id;
    uint32_t codec_id;     /* 6=nf4b, 7=q6r, 8=q8r, 16=f16 */
    uint32_t N;            /* out_dim */
    uint32_t K;            /* in_dim */
    uint32_t hi_off_w;
    uint32_t sc_off_w;
    uint32_t lpr;
    uint32_t signs_off;
    bool rotate;
} p36_vk_bcq_dense_entry;

typedef struct {
    p36_gpu_tensor *blob;
    p36_gpu_tensor *et;
    p36_gpu_tensor *signs_buf; /* optional per-layer signs override (e.g. MTP layer 40) */
    uint32_t K;            /* hidden_size (2048) */
    uint32_t I;            /* moe_intermediate_size (512) */
    /* Per-layer codec totals over all 256 experts, for the profiler only: one expert's gu (or dn)
     * matrix is these / 256, so a dispatch that touches `slots` experts reads slots * avg. */
    uint64_t gu_bytes;
    uint64_t dn_bytes;
    uint32_t gu_signs_off;
    uint32_t dn_signs_off;
    uint32_t gu_codec_mask; /* bit 0=nf4b, 1=pv*, 2=q6r */
    uint32_t dn_codec_mask;
    bool gu_all_u8;
    bool dn_all_u8;
    bool v4;               /* BCQ v4 pair experts: *_v4 kernels and cb_v4 */
    bool gu_rot;
    bool dn_rot;
    bool ready;
} p36_vk_bcq_moe_entry;

typedef struct p36_vk_bcq_arena_block {
    p36_gpu_tensor *base;
    uint64_t used;
    struct p36_vk_bcq_arena_block *next;
} p36_vk_bcq_arena_block;

static struct {
    bool kernels_inited;
    p36_vk_kernel wht32;
    p36_vk_kernel dense_pv3;
    p36_vk_kernel dense_pv3_m8;
    p36_vk_kernel dense_pv3_m16;
    p36_vk_kernel dense_pv3_mm;
    p36_vk_kernel dense_nf4b;
    p36_vk_kernel dense_nf4b_mm;
    p36_vk_kernel mg_qk_norm_rope_kv;
    p36_vk_kernel mg_attn;
    p36_vk_kernel mg_attn_split;
    p36_vk_kernel mg_attn_combine;
    p36_vk_kernel bcq_rms_norm;
    p36_vk_kernel mg_post_add_pre_norm;
    p36_vk_kernel mg_logit_post;
    p36_vk_kernel dense_nf4b_m8;
    p36_vk_kernel dense_nf4b_m16;
    p36_vk_kernel dense_nf4b_perm;
    p36_vk_kernel dense_nf4b_perm_m8;
    p36_vk_kernel dense_nf4b_perm_m16;
    p36_vk_kernel dense_q6r;
    p36_vk_kernel dense_q6r_m2;
    p36_vk_kernel dense_q6r_m4;
    p36_vk_kernel dense_q6r_m8;
    p36_vk_kernel dense_q6r_m16;
    p36_vk_kernel dense_q6r_mm;
    p36_vk_kernel dense_q6r_f32;
    p36_vk_kernel dense_q6r_f32_w64;
    p36_vk_kernel dense_q8r;
    p36_vk_kernel dense_q8r_f32;
    p36_vk_kernel dense_q8r_f32_w64;
    p36_vk_kernel dense_q8r_f32_w64_m2;
    p36_vk_kernel dense_q8r_f32_w64_m4;
    p36_vk_kernel dense_q8r_f32_m2;
    p36_vk_kernel dense_q8r_f32_m4;
    p36_vk_kernel dense_q8r_f32_m8;
    p36_vk_kernel dense_q8r_f32_m16;
    p36_vk_kernel dense_q8r_mm;
    p36_vk_kernel dense_q8r_perm_m1;
    p36_vk_kernel dense_q8r_perm_act_m1;
    p36_vk_kernel dense_q8r_perm_m2;
    p36_vk_kernel dense_q8r_perm_m4;
    p36_vk_kernel dense_q8r_perm_m8;
    p36_vk_kernel dense_q8r_perm_mm;
    p36_vk_kernel hc_down_lo;
    p36_vk_kernel hc_down_lo_m2;
    p36_vk_kernel hc_down_lo_m4;
    p36_vk_kernel hc_up_mean;
    p36_vk_kernel hc_up_mean_m2;
    p36_vk_kernel hc_up_mean_m4;
    p36_vk_kernel dense_f16_f32;
    p36_vk_kernel dense_f16_f32_m2;
    p36_vk_kernel dense_f16_f32_m4;
    p36_vk_kernel dense_f16_f32_m8;
    p36_vk_kernel dense_f16_f32_m16;
    p36_vk_kernel fh_topp;
    p36_vk_kernel fh_lmhead;
    p36_vk_kernel fh_top2;
    p36_vk_kernel fh_topk;
    p36_vk_kernel moe_gu;
    p36_vk_kernel moe_dedup;
    p36_vk_kernel router_topk_dedup;
    p36_vk_kernel moe_gu_dedup;
    p36_vk_kernel moe_gu_dedup_u8;
    p36_vk_kernel moe_dn_dedup;
    p36_vk_kernel moe_dn_dedup_u8;
    p36_vk_kernel moe_dn;
    p36_vk_kernel moe_dn_tail;
    p36_vk_kernel moe_tiles;
    p36_vk_kernel moe_gu_grp;
    p36_vk_kernel moe_dn_grp;
    p36_vk_kernel moe_reduce;
    p36_vk_kernel moe_gu_v4, moe_gu_dedup_v4, moe_gu_grp_v4;   /* BCQ v4 (-DSPINOR) */
    p36_vk_kernel moe_dn_slot_v4, moe_dn_dedup_v4, moe_dn_grp_v4;
    p36_vk_kernel moe_dn_slot;      /* down split across slots (M < 16) */
    p36_vk_kernel moe_reduce_tail;  /* reduce + shared-expert add */
    p36_vk_kernel ink_moe_gu;         /* Inkling-2-Mini gate_up + SiTU (pv2/pv25/pv3/nf4b/q6r) */
    p36_vk_kernel ink_moe_dn;         /* Inkling-2-Mini down_proj (pv2/pv25/pv3/nf4b/q6r) */
    p36_vk_kernel ink_moe_dn_slot;    /* Inkling-2-Mini down_proj slot-split */
    p36_vk_kernel ink_moe_gu_grp;     /* Inkling-2-Mini grouped LDS prefill gate_up + SiTU */
    p36_vk_kernel ink_moe_dn_grp;     /* Inkling-2-Mini grouped LDS prefill down_proj */
    p36_vk_kernel ink_moe_reduce_conv;/* Inkling-2-Mini M=1 fused reduce + ffn_post_conv + res */

    p36_vk_bcq_arena_block *arena;
    p36_vk_bcq_arena_block *arena_cur;
    uint64_t *plan_sizes;
    uint32_t plan_count;
    uint32_t plan_next;

    p36_gpu_tensor *cb_gu;
    p36_gpu_tensor *cb_dn;
    p36_gpu_tensor *cb_v4;
    p36_gpu_tensor *signs;

    p36_vk_bcq_dense_entry dense[P36_VK_BCQ_MAX_DENSE];
    uint32_t n_dense;

    p36_vk_bcq_moe_entry moe[P36_VK_BCQ_MAX_LAYERS];

    p36_gpu_tensor *stage_buf;   /* host staging for uploads into unmapped VRAM */
    p36_gpu_tensor *x16_buf;
    uint64_t x16_bytes;
    p36_gpu_tensor *mid_buf;
    uint64_t mid_bytes;
    p36_gpu_tensor *mid16_buf;
    uint64_t mid16_bytes;
    p36_gpu_tensor *sp_buf;
    bool dedup_ready;
    uint64_t sp_bytes;
    p36_gpu_tensor *tm_buf;
    uint64_t tm_bytes;
    p36_gpu_tensor *thdr_buf;
    p36_gpu_tensor *dtmp_buf;
    uint64_t dtmp_bytes;

    /* BCQ-native FlashHead (cluster-sorted lm_head, zero weight duplication) */
    int32_t fh_lm_id;
    int32_t fh_cent_id;
    uint32_t fh_C;
    uint32_t fh_B;
    p36_gpu_tensor *fh_scores;
    p36_gpu_tensor *fh_topc;
    p36_gpu_tensor *fh_part;
    p36_gpu_tensor *fh_out4;
    p36_gpu_tensor *fh_out_topk;
    bool fh_ready;

    p36_gpu_tensor *mg_attn_part;
    uint64_t mg_attn_part_bytes;

    /* Cache of what currently lives in x16_buf so consecutive rotated dense
     * projections on the same activation (e.g. GDN in_proj_qkv + in_proj_z)
     * skip the duplicate bcq_wht32 dispatch. */
    const p36_gpu_tensor *x16_src_root;
    uint64_t x16_src_off;
    uint64_t x16_src_gen;
    uint32_t x16_M, x16_K, x16_do_rot, x16_signs_off;
} p36_vk_bcq;

static void p36_vk_bcq_init_kernels_unlocked(void) {
    if (p36_cu_on()) return;
    if (p36_vk_bcq.kernels_inited) return;
    p36_vk_bcq.wht32             = P36_VK_KERNEL("vulkan/bcq_wht32.spv",             3, 16, 1u << 2);
    p36_vk_bcq.dense_pv3         = P36_VK_KERNEL("vulkan/bcq_dense_pv3.spv",         4, 32, 1u << 2);
    p36_vk_bcq.dense_pv3_m8      = P36_VK_KERNEL("vulkan/bcq_dense_pv3_m8.spv",      4, 32, 1u << 2);
    p36_vk_bcq.dense_pv3_m16     = P36_VK_KERNEL("vulkan/bcq_dense_pv3_m16.spv",     4, 32, 1u << 2);
    p36_vk_bcq.dense_pv3_mm      = P36_VK_KERNEL("vulkan/bcq_dense_pv3_mm.spv",      4, 32, 1u << 2);
    p36_vk_bcq.dense_nf4b        = P36_VK_KERNEL("vulkan/bcq_dense_nf4b.spv",        4, 32, 1u << 2);
    p36_vk_bcq.dense_nf4b_mm     = P36_VK_KERNEL("vulkan/bcq_dense_nf4b_mm.spv",     4, 32, 1u << 2);
    p36_vk_bcq.mg_qk_norm_rope_kv = P36_VK_KERNEL("vulkan/bcq_mg_qk_norm_rope_kv.spv", 5, 32, (1u << 0) | (1u << 3) | (1u << 4));
    p36_vk_bcq.mg_attn           = P36_VK_KERNEL("vulkan/bcq_mg_attn.spv",           4, 32, 1u << 3);
    p36_vk_bcq.mg_attn_split     = P36_VK_KERNEL("vulkan/bcq_mg_attn_split.spv",     4, 32, 1u << 3);
    p36_vk_bcq.mg_attn_combine   = P36_VK_KERNEL("vulkan/bcq_mg_attn_combine.spv",   2, 12, 1u << 1);
    p36_vk_bcq.bcq_rms_norm      = P36_VK_KERNEL("vulkan/bcq_rms_norm.spv",        3, 12, 1u << 2);
    p36_vk_bcq.mg_post_add_pre_norm = P36_VK_KERNEL("vulkan/bcq_mg_post_add_pre_norm.spv", 5, 16, (1u << 2) | (1u << 4));
    p36_vk_bcq.mg_logit_post     = P36_VK_KERNEL("vulkan/bcq_mg_logit_post.spv",     1, 12, 1u << 0);
    p36_vk_bcq.dense_nf4b_m8     = P36_VK_KERNEL("vulkan/bcq_dense_nf4b_m8.spv",     4, 32, 1u << 2);
    p36_vk_bcq.dense_nf4b_m16    = P36_VK_KERNEL("vulkan/bcq_dense_nf4b_m16.spv",    4, 32, 1u << 2);
    p36_vk_bcq.dense_nf4b_perm     = P36_VK_KERNEL("vulkan/bcq_dense_nf4b_perm.spv",     5, 36, 1u << 2);
    p36_vk_bcq.dense_nf4b_perm_m8  = P36_VK_KERNEL("vulkan/bcq_dense_nf4b_perm_m8.spv",  5, 36, 1u << 2);
    p36_vk_bcq.dense_nf4b_perm_m16 = P36_VK_KERNEL("vulkan/bcq_dense_nf4b_perm_m16.spv", 5, 36, 1u << 2);
    p36_vk_bcq.dense_q6r         = P36_VK_KERNEL("vulkan/bcq_dense_q6r.spv",         4, 32, 1u << 2);
    p36_vk_bcq.dense_q6r_m2      = P36_VK_KERNEL("vulkan/bcq_dense_q6r_m2.spv",      4, 32, 1u << 2);
    p36_vk_bcq.dense_q6r_m4      = P36_VK_KERNEL("vulkan/bcq_dense_q6r_m4.spv",      4, 32, 1u << 2);
    p36_vk_bcq.dense_q6r_m8      = P36_VK_KERNEL("vulkan/bcq_dense_q6r_m8.spv",      4, 32, 1u << 2);
    p36_vk_bcq.dense_q6r_m16     = P36_VK_KERNEL("vulkan/bcq_dense_q6r_m16.spv",     4, 32, 1u << 2);
    p36_vk_bcq.dense_q6r_mm      = P36_VK_KERNEL(p36_vk.have_coopmat ? "vulkan/bcq_dense_q6r_mm_cm.spv" : "vulkan/bcq_dense_q6r_mm.spv", 4, 32, 1u << 2);
    p36_vk_bcq.dense_q6r_f32     = P36_VK_KERNEL("vulkan/bcq_dense_q6r_f32.spv",     3, 32, 1u << 2);
    p36_vk_bcq.dense_q6r_f32_w64 = P36_VK_KERNEL("vulkan/bcq_dense_q6r_f32_w64.spv", 3, 32, 1u << 2);
    p36_vk_bcq.dense_q8r         = P36_VK_KERNEL("vulkan/bcq_dense_q8r.spv",         4, 32, 1u << 2);
    p36_vk_bcq.dense_q8r_f32        = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32.spv",        3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_f32_w64    = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32_w64.spv",    3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_f32_w64_m2 = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32_w64_m2.spv", 3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_f32_w64_m4 = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32_w64_m4.spv", 3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_f32_m2     = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32_m2.spv",     3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_f32_m4     = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32_m4.spv",     3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_f32_m8     = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32_m8.spv",     3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_f32_m16    = P36_VK_KERNEL("vulkan/bcq_dense_q8r_f32_m16.spv",    3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_mm         = P36_VK_KERNEL(p36_vk.have_coopmat ? "vulkan/bcq_dense_q8r_mm_cm.spv" : "vulkan/bcq_dense_q8r_mm.spv", 3, 28, 1u << 2);
    p36_vk_bcq.dense_q8r_perm_m1    = P36_VK_KERNEL("vulkan/bcq_dense_q8r_perm_m1.spv",    4, 32, 1u << 2);
    p36_vk_bcq.dense_q8r_perm_act_m1 = P36_VK_KERNEL("vulkan/bcq_dense_q8r_perm_act_m1.spv", 5, 32, 1u << 2);
    p36_vk_bcq.dense_q8r_perm_m2    = P36_VK_KERNEL("vulkan/bcq_dense_q8r_perm_m2.spv",    4, 32, 1u << 2);
    p36_vk_bcq.dense_q8r_perm_m4    = P36_VK_KERNEL("vulkan/bcq_dense_q8r_perm_m4.spv",    4, 32, 1u << 2);
    p36_vk_bcq.dense_q8r_perm_m8    = P36_VK_KERNEL("vulkan/bcq_dense_q8r_perm_m8.spv",    4, 32, 1u << 2);
    p36_vk_bcq.dense_q8r_perm_mm    = P36_VK_KERNEL("vulkan/bcq_dense_q8r_perm_mm.spv",    4, 32, 1u << 2);
    p36_vk_bcq.hc_down_lo           = P36_VK_KERNEL("vulkan/bcq_hc_down_lo.spv",           4, 28, (1u << 2) | (1u << 3));
    p36_vk_bcq.hc_down_lo_m2        = P36_VK_KERNEL("vulkan/bcq_hc_down_lo_m2.spv",        4, 28, (1u << 2) | (1u << 3));
    p36_vk_bcq.hc_down_lo_m4        = P36_VK_KERNEL("vulkan/bcq_hc_down_lo_m4.spv",        4, 28, (1u << 2) | (1u << 3));
    p36_vk_bcq.hc_up_mean           = P36_VK_KERNEL("vulkan/bcq_hc_up_mean.spv",           4, 16, 1u << 3);
    p36_vk_bcq.hc_up_mean_m2        = P36_VK_KERNEL("vulkan/bcq_hc_up_mean_m2.spv",        4, 16, 1u << 3);
    p36_vk_bcq.hc_up_mean_m4        = P36_VK_KERNEL("vulkan/bcq_hc_up_mean_m4.spv",        4, 16, 1u << 3);
    p36_vk_bcq.dense_f16_f32     = P36_VK_KERNEL("vulkan/bcq_dense_f16_f32.spv",     3, 28, 1u << 2);
    p36_vk_bcq.dense_f16_f32_m2  = P36_VK_KERNEL("vulkan/bcq_dense_f16_f32_m2.spv",  3, 28, 1u << 2);
    p36_vk_bcq.dense_f16_f32_m4  = P36_VK_KERNEL("vulkan/bcq_dense_f16_f32_m4.spv",  3, 28, 1u << 2);
    p36_vk_bcq.dense_f16_f32_m8  = P36_VK_KERNEL("vulkan/bcq_dense_f16_f32_m8.spv",  3, 28, 1u << 2);
    p36_vk_bcq.dense_f16_f32_m16 = P36_VK_KERNEL("vulkan/bcq_dense_f16_f32_m16.spv", 3, 28, 1u << 2);
    p36_vk_bcq.fh_topp           = P36_VK_KERNEL("vulkan/bcq_fh_topp.spv",           2, 8,  1u << 1);
    p36_vk_bcq.fh_lmhead         = P36_VK_KERNEL("vulkan/bcq_fh_lmhead.spv",         5, 32, 1u << 4);
    p36_vk_bcq.fh_top2           = P36_VK_KERNEL("vulkan/bcq_fh_top2.spv",           2, 4,  1u << 1);
    p36_vk_bcq.fh_topk           = P36_VK_KERNEL("vulkan/bcq_fh_topk.spv",           2, 4,  1u << 1);
    p36_vk_bcq.moe_gu            = P36_VK_KERNEL("vulkan/bcq_moe_gate_up.spv",       6, 16, 1u << 4);
    p36_vk_bcq.moe_dedup         = P36_VK_KERNEL("vulkan/bcq_moe_dedup.spv",         4, 16, (1u << 1) | (1u << 2) | (1u << 3));
    p36_vk_bcq.router_topk_dedup = P36_VK_KERNEL("vulkan/router_topk_dedup.spv", 6, 16, (1u << 1) | (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5));
    p36_vk_bcq.moe_gu_dedup      = P36_VK_KERNEL("vulkan/bcq_moe_gate_up_dedup.spv",    8, 16, 1u << 6);
    p36_vk_bcq.moe_gu_dedup_u8   = P36_VK_KERNEL("vulkan/bcq_moe_gate_up_dedup_u8.spv", 8, 16, 1u << 6);
    p36_vk_bcq.moe_dn_dedup      = P36_VK_KERNEL("vulkan/bcq_moe_down_dedup.spv",       9, 16, 1u << 7);
    p36_vk_bcq.moe_dn_dedup_u8   = P36_VK_KERNEL("vulkan/bcq_moe_down_dedup_u8.spv",    9, 16, 1u << 7);
    p36_vk_bcq.moe_dn            = P36_VK_KERNEL("vulkan/bcq_moe_down.spv",          7, 16, 1u << 5);
    p36_vk_bcq.moe_dn_tail       = P36_VK_KERNEL("vulkan/bcq_moe_down_tail.spv",     9, 16, 1u << 5);
    p36_vk_bcq.moe_tiles         = P36_VK_KERNEL("vulkan/bcq_moe_tiles.spv",         4, 16, (1u << 1) | (1u << 2) | (1u << 3));
    p36_vk_bcq.moe_gu_grp        = P36_VK_KERNEL(p36_vk.have_coopmat ? "vulkan/bcq_moe_gate_up_grp_cm.spv" : "vulkan/bcq_moe_gate_up_grp.spv", 8, 16, 1u << 6);
    p36_vk_bcq.moe_dn_grp        = P36_VK_KERNEL(p36_vk.have_coopmat ? "vulkan/bcq_moe_down_grp_cm.spv" : "vulkan/bcq_moe_down_grp.spv", 9, 16, 1u << 7);
    p36_vk_bcq.moe_reduce        = P36_VK_KERNEL("vulkan/bcq_moe_reduce.spv",        2, 16, 1u << 1);
    p36_vk_bcq.moe_dn_slot       = P36_VK_KERNEL("vulkan/bcq_moe_down_slot.spv",     7, 16, 1u << 5); /* writes dtmp (binding 5) */
    p36_vk_bcq.moe_gu_v4         = P36_VK_KERNEL("vulkan/bcq_moe_gate_up_v4.spv",       6, 16, 1u << 4);
    p36_vk_bcq.moe_gu_dedup_v4   = P36_VK_KERNEL("vulkan/bcq_moe_gate_up_dedup_v4.spv", 8, 16, 1u << 6);
    p36_vk_bcq.moe_gu_grp_v4     = P36_VK_KERNEL(p36_vk.have_coopmat ? "vulkan/bcq_moe_gate_up_grp_cm_v4.spv" : "vulkan/bcq_moe_gate_up_grp_v4.spv", 8, 16, 1u << 6);
    p36_vk_bcq.moe_dn_slot_v4    = P36_VK_KERNEL("vulkan/bcq_moe_down_slot_v4.spv",     7, 16, 1u << 5);
    p36_vk_bcq.moe_dn_dedup_v4   = P36_VK_KERNEL("vulkan/bcq_moe_down_dedup_v4.spv",    9, 16, 1u << 7);
    p36_vk_bcq.moe_dn_grp_v4     = P36_VK_KERNEL(p36_vk.have_coopmat ? "vulkan/bcq_moe_down_grp_cm_v4.spv" : "vulkan/bcq_moe_down_grp_v4.spv", 9, 16, 1u << 7);
    p36_vk_bcq.moe_reduce_tail   = P36_VK_KERNEL("vulkan/bcq_moe_reduce_tail.spv",   4, 16, 1u << 1);
    p36_vk_bcq.ink_moe_gu          = P36_VK_KERNEL("vulkan/bcq_ink_moe_gate_up.spv",       6, 32, 1u << 4);
    p36_vk_bcq.ink_moe_dn          = P36_VK_KERNEL("vulkan/bcq_ink_moe_down.spv",          7, 16, 1u << 5);
    p36_vk_bcq.ink_moe_dn_slot     = P36_VK_KERNEL("vulkan/bcq_ink_moe_down_slot.spv",     7, 16, 1u << 5);
    p36_vk_bcq.ink_moe_gu_grp      = P36_VK_KERNEL("vulkan/bcq_ink_moe_gate_up_grp.spv",   8, 32, 1u << 6);
    p36_vk_bcq.ink_moe_dn_grp      = P36_VK_KERNEL("vulkan/bcq_ink_moe_down_grp.spv",      9, 16, 1u << 7);
    p36_vk_bcq.ink_moe_reduce_conv = P36_VK_KERNEL("vulkan/bcq_ink_moe_reduce_conv.spv",   5, 16, (1u << 2) | (1u << 4));
    p36_vk_bcq.kernels_inited = true;
}

static void p36_vk_bcq_trim_scratch_unlocked(void) {
    p36_vk_tensor_free_unlocked(p36_vk_bcq.stage_buf);
    p36_vk_bcq.stage_buf = NULL;
    p36_vk_tensor_free_unlocked(p36_vk_bcq.x16_buf);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.mid_buf);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.mid16_buf);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.sp_buf);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.tm_buf);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.thdr_buf);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.dtmp_buf);
    p36_vk_bcq.x16_buf = NULL;   p36_vk_bcq.x16_bytes = 0;
    p36_vk_bcq.mid_buf = NULL;   p36_vk_bcq.mid_bytes = 0;
    p36_vk_bcq.mid16_buf = NULL; p36_vk_bcq.mid16_bytes = 0;
    p36_vk_bcq.sp_buf = NULL;    p36_vk_bcq.sp_bytes = 0;
    p36_vk_bcq.tm_buf = NULL;    p36_vk_bcq.tm_bytes = 0;
    p36_vk_bcq.thdr_buf = NULL;
    p36_vk_bcq.dtmp_buf = NULL;  p36_vk_bcq.dtmp_bytes = 0;
    p36_vk_bcq.x16_src_root = NULL;
    p36_vk_bcq.dedup_ready = false;
}

void p36_gpu_bcq_trim_x16(void) {
    if (!p36_vk.ready) return;
    pthread_mutex_lock(&p36_vk_mu);
#ifdef P36_HAVE_CUDA
    if (p36_cu_on()) {
        p36_cu_state.x.root = NULL;
        p36_cu_trim_scratch();
    }
#endif
    if (p36_vk_bcq.x16_buf) {
        if (p36_vk_bcq.x16_buf->last_use_seq > p36_vk_completed_seq) {
            if (!p36_vk_flush_reason_unlocked("bcq_trim_x16")) {
                pthread_mutex_unlock(&p36_vk_mu);
                return;
            }
        }
        p36_vk_tensor_free_unlocked(p36_vk_bcq.x16_buf);
        p36_vk_bcq.x16_buf = NULL;
        p36_vk_bcq.x16_bytes = 0;
        p36_vk_bcq.x16_src_root = NULL;
    }
    pthread_mutex_unlock(&p36_vk_mu);
}

static void p36_vk_bcq_reset_resources_unlocked(void) {
    for (uint32_t i = 0; i < p36_vk_bcq.n_dense; i++) {
        p36_vk_tensor_free_unlocked(p36_vk_bcq.dense[i].buf);
        p36_vk_tensor_free_unlocked(p36_vk_bcq.dense[i].perm_buf);
        p36_vk_tensor_free_unlocked(p36_vk_bcq.dense[i].act_buf);
        free(p36_vk_bcq.dense[i].hot_perm);
        free(p36_vk_bcq.dense[i].hot_cats);
        p36_vk_bcq.dense[i].buf = NULL;
        p36_vk_bcq.dense[i].perm_buf = NULL;
        p36_vk_bcq.dense[i].act_buf = NULL;
        p36_vk_bcq.dense[i].hot_perm = NULL;
        p36_vk_bcq.dense[i].hot_cats = NULL;
        p36_vk_bcq.dense[i].n_active = 0;
        p36_vk_bcq.dense[i].act_mask = 0;
        p36_vk_bcq.dense[i].scripts_ready = false;
    }
    p36_vk_bcq.n_dense = 0;
    for (uint32_t i = 0; i < P36_VK_BCQ_MAX_LAYERS; i++) {
        p36_vk_tensor_free_unlocked(p36_vk_bcq.moe[i].blob);
        p36_vk_tensor_free_unlocked(p36_vk_bcq.moe[i].et);
        p36_vk_tensor_free_unlocked(p36_vk_bcq.moe[i].signs_buf);
        memset(&p36_vk_bcq.moe[i], 0, sizeof(p36_vk_bcq.moe[i]));
    }
    p36_vk_tensor_free_unlocked(p36_vk_bcq.fh_scores);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.fh_topc);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.fh_part);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.fh_out4);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.fh_out_topk);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.mg_attn_part);
    p36_vk_bcq.mg_attn_part = NULL; p36_vk_bcq.mg_attn_part_bytes = 0;
    p36_vk_bcq.fh_scores = NULL; p36_vk_bcq.fh_topc = NULL;
    p36_vk_bcq.fh_part = NULL;   p36_vk_bcq.fh_out4 = NULL;
    p36_vk_bcq.fh_out_topk = NULL;
    p36_vk_bcq.fh_ready = false; p36_vk_bcq.fh_lm_id = -1; p36_vk_bcq.fh_cent_id = -1;
    p36_vk_tensor_free_unlocked(p36_vk_bcq.cb_gu);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.cb_dn);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.cb_v4);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.signs);
    p36_vk_bcq.cb_gu = NULL;
    p36_vk_bcq.cb_dn = NULL;
    p36_vk_bcq.cb_v4 = NULL;
    p36_vk_bcq.signs = NULL;

    p36_vk_bcq_trim_scratch_unlocked();

    p36_vk_bcq_arena_block *b = p36_vk_bcq.arena;
    while (b) {
        p36_vk_bcq_arena_block *next = b->next;
        p36_vk_tensor_free_unlocked(b->base);
        free(b);
        b = next;
    }
    p36_vk_bcq.arena = NULL;
    p36_vk_bcq.arena_cur = NULL;
    free(p36_vk_bcq.plan_sizes);
    p36_vk_bcq.plan_sizes = NULL;
    p36_vk_bcq.plan_count = 0;
    p36_vk_bcq.plan_next = 0;
}

static void p36_vk_bcq_cleanup_unlocked(void) {
    p36_vk_bcq_reset_resources_unlocked();
    if (!p36_vk_bcq.kernels_inited) return;
    p36_vk_kernel_destroy(&p36_vk_bcq.wht32);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_pv3);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_pv3_m8);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_pv3_m16);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_pv3_mm);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_nf4b);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_nf4b_mm);
    p36_vk_kernel_destroy(&p36_vk_bcq.mg_qk_norm_rope_kv);
    p36_vk_kernel_destroy(&p36_vk_bcq.mg_attn);
    p36_vk_kernel_destroy(&p36_vk_bcq.mg_attn_split);
    p36_vk_kernel_destroy(&p36_vk_bcq.mg_attn_combine);
    p36_vk_kernel_destroy(&p36_vk_bcq.bcq_rms_norm);
    p36_vk_kernel_destroy(&p36_vk_bcq.mg_post_add_pre_norm);
    p36_vk_kernel_destroy(&p36_vk_bcq.mg_logit_post);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_nf4b_m8);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_nf4b_m16);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_nf4b_perm);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_nf4b_perm_m8);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_nf4b_perm_m16);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q6r);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q6r_m2);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q6r_m4);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q6r_m8);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q6r_m16);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q6r_mm);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32_w64);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32_w64_m2);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32_w64_m4);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32_m2);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32_m4);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32_m8);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_f32_m16);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_mm);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_perm_m1);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_perm_m2);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_perm_m4);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_perm_m8);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_q8r_perm_mm);
    p36_vk_kernel_destroy(&p36_vk_bcq.hc_down_lo);
    p36_vk_kernel_destroy(&p36_vk_bcq.hc_down_lo_m2);
    p36_vk_kernel_destroy(&p36_vk_bcq.hc_down_lo_m4);
    p36_vk_kernel_destroy(&p36_vk_bcq.hc_up_mean);
    p36_vk_kernel_destroy(&p36_vk_bcq.hc_up_mean_m2);
    p36_vk_kernel_destroy(&p36_vk_bcq.hc_up_mean_m4);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_f16_f32);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_f16_f32_m2);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_f16_f32_m4);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_f16_f32_m8);
    p36_vk_kernel_destroy(&p36_vk_bcq.dense_f16_f32_m16);
    p36_vk_kernel_destroy(&p36_vk_bcq.fh_topp);
    p36_vk_kernel_destroy(&p36_vk_bcq.fh_lmhead);
    p36_vk_kernel_destroy(&p36_vk_bcq.fh_top2);
    p36_vk_kernel_destroy(&p36_vk_bcq.fh_topk);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_gu);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_dedup);
    p36_vk_kernel_destroy(&p36_vk_bcq.router_topk_dedup);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_gu_dedup);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_gu_dedup_u8);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_dn_dedup);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_dn_dedup_u8);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_dn);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_dn_tail);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_tiles);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_gu_grp);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_dn_grp);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_reduce);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_dn_slot);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_gu_v4);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_gu_dedup_v4);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_gu_grp_v4);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_dn_slot_v4);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_dn_dedup_v4);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_dn_grp_v4);
    p36_vk_kernel_destroy(&p36_vk_bcq.moe_reduce_tail);
    p36_vk_kernel_destroy(&p36_vk_bcq.ink_moe_gu);
    p36_vk_kernel_destroy(&p36_vk_bcq.ink_moe_dn);
    p36_vk_kernel_destroy(&p36_vk_bcq.ink_moe_dn_slot);
    p36_vk_kernel_destroy(&p36_vk_bcq.ink_moe_gu_grp);
    p36_vk_kernel_destroy(&p36_vk_bcq.ink_moe_dn_grp);
    p36_vk_kernel_destroy(&p36_vk_bcq.ink_moe_reduce_conv);
    p36_vk_bcq.kernels_inited = false;
}

static struct {
    uint64_t alloc_bind_ns;
    uint64_t alloc_blocks;
    uint64_t alloc_bytes;
    uint64_t cpu_copy_ns;
    uint64_t copy_bytes;
    uint64_t single_copies;
    uint64_t single_bytes;
    uint64_t parallel_copies;
    uint64_t parallel_bytes;
    uint64_t flush_ns;
    uint64_t gpu_copy_wait_ns;
    uint64_t submit_count;
    VkMemoryPropertyFlags dst_mem_flags;
    VkMemoryPropertyFlags staging_mem_flags;
} p36_vk_bcq_uprof;

static void p36_vk_fmt_mem_flags(VkMemoryPropertyFlags f, char *buf, size_t cap) {
    if (!buf || cap == 0) return;
    buf[0] = '\0';
    if (f == 0) { snprintf(buf, cap, "none"); return; }
    size_t n = 0;
#define ADD_FLAG(bit, name) do { \
    if ((f & (bit)) && n + 1 < cap) { \
        n += (size_t)snprintf(buf + n, cap - n, "%s%s", n ? "|" : "", name); \
    } \
} while (0)
    ADD_FLAG(VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, "DEVICE_LOCAL");
    ADD_FLAG(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, "HOST_VISIBLE");
    ADD_FLAG(VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, "HOST_COHERENT");
    ADD_FLAG(VK_MEMORY_PROPERTY_HOST_CACHED_BIT, "HOST_CACHED");
    ADD_FLAG(VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT, "LAZY");
#undef ADD_FLAG
}

void p36_gpu_bcq_upload_prof_dump(const char *phase) {
    if (!p36_load_prof_enabled()) return;
    char dst_f[160], stg_f[160];
    p36_vk_fmt_mem_flags(p36_vk_bcq_uprof.dst_mem_flags, dst_f, sizeof(dst_f));
    p36_vk_fmt_mem_flags(p36_vk_bcq_uprof.staging_mem_flags, stg_f, sizeof(stg_f));
    double alloc_ms = p36_load_prof_ns_to_ms(p36_vk_bcq_uprof.alloc_bind_ns);
    double copy_ms  = p36_load_prof_ns_to_ms(p36_vk_bcq_uprof.cpu_copy_ns);
    double flush_ms = p36_load_prof_ns_to_ms(p36_vk_bcq_uprof.flush_ns);
    double wait_ms  = p36_load_prof_ns_to_ms(p36_vk_bcq_uprof.gpu_copy_wait_ns);
    double mib      = (double)p36_vk_bcq_uprof.copy_bytes / 1048576.0;
    double copy_mibs = copy_ms > 0.0 ? mib / (copy_ms * 1.0e-3) : 0.0;
    double s_mib    = (double)p36_vk_bcq_uprof.single_bytes / 1048576.0;
    double p_mib    = (double)p36_vk_bcq_uprof.parallel_bytes / 1048576.0;
    double bps      = p36_vk_bcq_uprof.submit_count
                        ? (double)p36_vk_bcq_uprof.copy_bytes / (double)p36_vk_bcq_uprof.submit_count / 1048576.0
                        : 0.0;
    fprintf(stderr,
            "p36: load_prof %s_detail: alloc_bind_ms=%.2f (%llu blks, %.2f MiB) "
            "cpu_copy_ms=%.2f (%.2f MiB, %.1f MiB/s; single=%llu/%.2fMiB par=%llu/%.2fMiB) "
            "flush_ms=%.2f gpu_copy_wait_ms=%.2f submit_count=%llu bytes_per_submit=%.2fMiB "
            "staging_flags=%s dst_flags=%s\n",
            phase ? phase : "bcq",
            alloc_ms, (unsigned long long)p36_vk_bcq_uprof.alloc_blocks,
            (double)p36_vk_bcq_uprof.alloc_bytes / 1048576.0,
            copy_ms, mib, copy_mibs,
            (unsigned long long)p36_vk_bcq_uprof.single_copies, s_mib,
            (unsigned long long)p36_vk_bcq_uprof.parallel_copies, p_mib,
            flush_ms, wait_ms,
            (unsigned long long)p36_vk_bcq_uprof.submit_count, bps,
            stg_f, dst_f);
    memset(&p36_vk_bcq_uprof, 0, sizeof(p36_vk_bcq_uprof));
}

/* Weights and GPU-only scratch. On a discrete GPU the driver can cap the DEVICE_LOCAL|HOST_VISIBLE type far below the
 * heap (RTX 3080, 10 GiB: about 4.2 GB), so take unmapped VRAM there; uploads then go through stage_buf. */
static p36_gpu_tensor *p36_vk_bcq_vram_alloc_unlocked(uint64_t bytes) {
#ifdef P36_HAVE_CUDA
    if (p36_cu_on()) return p36_cu_tensor_alloc_unlocked(bytes, false, false);
#endif
    p36_gpu_tensor *t = p36_vk.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
        ? p36_vk_tensor_alloc_dl_unlocked(bytes) : NULL;
    return t ? t : p36_vk_tensor_alloc_kind_unlocked(bytes, true, false);
}

static p36_gpu_tensor *p36_vk_bcq_arena_alloc_unlocked(uint64_t bytes) {
    const uint64_t need = p36_round_up_u64(bytes ? bytes : 4u, 256u);
    p36_vk_bcq_arena_block *blk = NULL;
    const bool lp = p36_load_prof_enabled();
    uint64_t t_alloc = 0;
    while (p36_vk_bcq.arena_cur &&
           p36_vk_bcq.arena_cur->base->alloc_bytes - p36_vk_bcq.arena_cur->used < need) {
        p36_vk_bcq.arena_cur = NULL;
    }
    if (!p36_vk_bcq.arena_cur && p36_vk_bcq.plan_next < p36_vk_bcq.plan_count) {
        uint64_t bsz = p36_vk_bcq.plan_sizes[p36_vk_bcq.plan_next++];
        if (lp) t_alloc = p36_load_prof_now_ns();
        p36_gpu_tensor *base = p36_vk_bcq_vram_alloc_unlocked(bsz);
        if (lp && base) {
            p36_vk_bcq_uprof.alloc_bind_ns += p36_load_prof_now_ns() - t_alloc;
            p36_vk_bcq_uprof.alloc_blocks++;
            p36_vk_bcq_uprof.alloc_bytes += base->alloc_bytes;
            p36_vk_bcq_uprof.dst_mem_flags |= p36_vk_last_alloc_mem_flags;
        }
        p36_vk_bcq_arena_block *nb = base ? calloc(1, sizeof(*nb)) : NULL;
        if (nb) {
            base->weight_only = true;
            nb->base = base;
            nb->next = p36_vk_bcq.arena;
            p36_vk_bcq.arena = nb;
            p36_vk_bcq.arena_cur = nb;
        } else {
            p36_vk_tensor_free_unlocked(base);
            free(p36_vk_bcq.plan_sizes);
            p36_vk_bcq.plan_sizes = NULL;
            p36_vk_bcq.plan_count = 0;
            p36_vk_bcq.plan_next = 0;
        }
    }
    if (p36_vk_bcq.arena_cur) {
        blk = p36_vk_bcq.arena_cur;
    } else {
        uint64_t best_left = UINT64_MAX;
        for (p36_vk_bcq_arena_block *b = p36_vk_bcq.arena; b; b = b->next) {
            uint64_t left = b->base->alloc_bytes - b->used;
            if (left >= need && left - need < best_left) {
                blk = b;
                best_left = left - need;
            }
        }
    }
    if (!blk) {
        uint64_t bsz = need > (256ull << 20) ? need : (256ull << 20);
        if (lp) t_alloc = p36_load_prof_now_ns();
        p36_gpu_tensor *base = p36_vk_bcq_vram_alloc_unlocked(bsz);
        if (!base && bsz > need) base = p36_vk_bcq_vram_alloc_unlocked(need);
        if (!base) base = p36_vk_tensor_alloc_kind_unlocked(need, false, false);
        if (!base) return NULL;
        if (lp) {
            p36_vk_bcq_uprof.alloc_bind_ns += p36_load_prof_now_ns() - t_alloc;
            p36_vk_bcq_uprof.alloc_blocks++;
            p36_vk_bcq_uprof.alloc_bytes += base->alloc_bytes;
            p36_vk_bcq_uprof.dst_mem_flags |= p36_vk_last_alloc_mem_flags;
        }
        blk = calloc(1, sizeof(*blk));
        if (!blk) {
            p36_vk_tensor_free_unlocked(base);
            return NULL;
        }
        base->weight_only = true;
        blk->base = base;
        blk->next = p36_vk_bcq.arena;
        p36_vk_bcq.arena = blk;
    }
    p36_gpu_tensor *view = p36_gpu_tensor_view(blk->base, blk->used, bytes);
    if (view) blk->used += need;
    return view;
}

static void p36_vk_bcq_copy_into_tensor_unlocked(p36_gpu_tensor *t, uint64_t dst_off,
                                                 const void *src, uint64_t bytes) {
    uint64_t root_off = 0;
    p36_gpu_tensor *root = p36_gpu_tensor_root(t, &root_off);
#ifdef P36_HAVE_CUDA
    if (p36_cu_on()) {
        if (!root || !root->cuda_ptr || (bytes && !p36_cu_memcpy_h2d((unsigned char *)root->cuda_ptr + root_off + dst_off, src, bytes))) {
            fprintf(stderr, "p36: CUDA BCQ weight upload failed\n");
            exit(1);
        }
        return;
    }
#endif
    if (!root->data) {   /* unmapped VRAM (discrete GPU) */
        const uint64_t cap = 64ull << 20;
        if (!p36_vk_bcq.stage_buf) p36_vk_bcq.stage_buf = p36_vk_tensor_alloc_kind_unlocked(cap, false, false);
        /* the first flush orders the copy after any dispatch that still reads the old bytes */
        bool ok = p36_vk_bcq.stage_buf && p36_vk_flush_reason_unlocked("bcq_vram_upload");
        for (uint64_t off = 0; ok && off < bytes; off += cap) {
            VkCommandBuffer cmd;
            VkBufferCopy copy = { .dstOffset = root_off + dst_off + off, .size = bytes - off < cap ? bytes - off : cap };
            memcpy(p36_vk_bcq.stage_buf->data, (const unsigned char *)src + off, (size_t)copy.size);
            ok = p36_vk_begin_batch_unlocked(&cmd);
            if (!ok) break;
            vkCmdCopyBuffer(cmd, p36_vk_bcq.stage_buf->buffer, root->buffer, 1, &copy);
            p36_vk_hazard_transfer = true;
            p36_vk_batch_count++;
            ok = p36_vk_flush_reason_unlocked("bcq_vram_upload");
        }
        if (!ok) {   /* no caller can continue with weights that did not arrive */
            fprintf(stderr, "p36: BCQ weight upload to VRAM failed\n");
            exit(1);
        }
        return;
    }
    unsigned char *dst = root->data + root_off + dst_off;
    const bool lp = p36_load_prof_enabled();
    uint64_t t0 = lp ? p36_load_prof_now_ns() : 0;
    if (bytes >= (4u << 20)) {
        p36_vk_weight_copy_ctx c = { dst, (const unsigned char *)src, bytes };
        p36_gpu_parallel_for_rows((bytes + ((1u << 20) - 1u)) >> 20, 4, p36_vk_weight_copy_rows, &c);
        if (lp) {
            p36_vk_bcq_uprof.parallel_copies++;
            p36_vk_bcq_uprof.parallel_bytes += bytes;
        }
    } else if (bytes) {
        memcpy(dst, src, (size_t)bytes);
        if (lp) {
            p36_vk_bcq_uprof.single_copies++;
            p36_vk_bcq_uprof.single_bytes += bytes;
        }
    }
    if (lp && bytes) {
        p36_vk_bcq_uprof.cpu_copy_ns += p36_load_prof_now_ns() - t0;
        p36_vk_bcq_uprof.copy_bytes += bytes;
    }
}

void p36_gpu_bcq_reset(void) {
    pthread_mutex_lock(&p36_vk_mu);
    if (p36_vk.ready) {
        if (p36_cu_on()) {
#ifdef P36_HAVE_CUDA
            (void)p36_cu_sync();
#endif
        } else {
            (void)p36_vk_flush_reason_unlocked("bcq_reset");
        }
        p36_vk_bcq_reset_resources_unlocked();
    }
    pthread_mutex_unlock(&p36_vk_mu);
}

int p36_gpu_bcq_arena_plan(const uint64_t *sizes, uint32_t count) {
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    free(p36_vk_bcq.plan_sizes);
    p36_vk_bcq.plan_sizes = NULL;
    p36_vk_bcq.plan_count = 0;
    p36_vk_bcq.plan_next = 0;
    uint64_t *blocks = calloc(count ? count : 1u, sizeof(*blocks));
    if (!blocks) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    uint32_t nb = 0;
    uint64_t used = 0;
    /* An APU has a small VRAM carve-out, and the driver places a buffer there only
     * when all of it fits. Give the first weight of about this size its own block. */
    uint64_t own = 0;
    const char *env = getenv("P36_BCQ_VRAM_BLOCK_MIB");
    if (env && *env) {
        char *end = NULL;
        const unsigned long mib = strtoul(env, &end, 10);
        if (end && !*end && mib <= (P36_VK_BCQ_ARENA_CAP >> 20)) own = (uint64_t)mib << 20;
        else fprintf(stderr, "p36: ignoring P36_BCQ_VRAM_BLOCK_MIB=%s\n", env);
    }
    for (uint32_t i = 0; i < count; i++) {
        uint64_t need = p36_round_up_u64(sizes[i] ? sizes[i] : 4u, 256u);
        if (own && need <= own && need > own - own / 4u) {
            if (used) blocks[nb++] = used;
            blocks[nb++] = need;
            used = 0;
            own = 0;
            continue;
        }
        if (used && (need > P36_VK_BCQ_ARENA_CAP || used > P36_VK_BCQ_ARENA_CAP - need)) {
            blocks[nb++] = used;
            used = 0;
        }
        if (need > P36_VK_BCQ_ARENA_CAP) blocks[nb++] = need;
        else used += need;
    }
    if (used) blocks[nb++] = used;
    p36_vk_bcq.plan_sizes = blocks;
    p36_vk_bcq.plan_count = nb;
    p36_vk_bcq.plan_next = 0;
    pthread_mutex_unlock(&p36_vk_mu);
    return 1;
}

int p36_gpu_bcq_set_codebooks(const uint32_t cb_gu[P36_BCQ_CB_WORDS], const uint32_t cb_dn[P36_BCQ_CB_WORDS]) {
    if (!cb_gu || !cb_dn) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_bcq_init_kernels_unlocked();
    p36_vk_tensor_free_unlocked(p36_vk_bcq.cb_gu);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.cb_dn);
    p36_vk_bcq.cb_gu = p36_vk_bcq_arena_alloc_unlocked(P36_BCQ_CB_WORDS * sizeof(uint32_t));
    p36_vk_bcq.cb_dn = p36_vk_bcq_arena_alloc_unlocked(P36_BCQ_CB_WORDS * sizeof(uint32_t));
    int ok = p36_vk_bcq.cb_gu != NULL && p36_vk_bcq.cb_dn != NULL;
    if (ok) {
        p36_vk_bcq_copy_into_tensor_unlocked(p36_vk_bcq.cb_gu, 0, cb_gu, P36_BCQ_CB_WORDS * sizeof(uint32_t));
        p36_vk_bcq_copy_into_tensor_unlocked(p36_vk_bcq.cb_dn, 0, cb_dn, P36_BCQ_CB_WORDS * sizeof(uint32_t));
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_bcq_set_codebooks_v4(const uint32_t cb[P36_BCQ_CB_V4_WORDS]) {
    pthread_mutex_lock(&p36_vk_mu);
    int ok = cb && p36_vk.ready;
    if (ok && p36_cu_on()) {
        fprintf(stderr, "p36: BCQ v4 packs need the Vulkan backend (no CUDA kernels yet)\n");
        ok = 0;
    }
    if (ok) {
        p36_vk_tensor_free_unlocked(p36_vk_bcq.cb_v4);
        p36_vk_bcq.cb_v4 = p36_vk_bcq_arena_alloc_unlocked(P36_BCQ_CB_V4_WORDS * sizeof(uint32_t));
        ok = p36_vk_bcq.cb_v4 != NULL;
    }
    if (ok) p36_vk_bcq_copy_into_tensor_unlocked(p36_vk_bcq.cb_v4, 0, cb, P36_BCQ_CB_V4_WORDS * sizeof(uint32_t));
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_bcq_set_signs(const uint32_t *words, uint32_t n_words) {
    uint32_t dummy[1] = {0};
    if (!words || n_words == 0) {
        words = dummy;
        n_words = 1;
    }
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_tensor_free_unlocked(p36_vk_bcq.signs);
    uint64_t bytes = (uint64_t)n_words * sizeof(uint32_t);
    p36_vk_bcq.signs = p36_vk_bcq_arena_alloc_unlocked(bytes);
    int ok = p36_vk_bcq.signs != NULL;
    if (ok) p36_vk_bcq_copy_into_tensor_unlocked(p36_vk_bcq.signs, 0, words, bytes);
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int32_t p36_gpu_bcq_register_dense(const void *data, uint64_t bytes,
                                   uint32_t codec_id, uint32_t N, uint32_t K,
                                   uint32_t hi_off_w, uint32_t sc_off_w,
                                   uint32_t lpr, uint32_t signs_off, bool rotate) {
    if (!data || !bytes || (codec_id != 4u && codec_id != 6u && codec_id != 7u && codec_id != 8u && codec_id != 16u)) return -1;
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready || p36_vk_bcq.n_dense >= P36_VK_BCQ_MAX_DENSE) {
        pthread_mutex_unlock(&p36_vk_mu);
        return -1;
    }
    p36_gpu_tensor *buf = p36_vk_bcq_arena_alloc_unlocked(bytes);
    if (!buf) {
        pthread_mutex_unlock(&p36_vk_mu);
        return -1;
    }
    p36_vk_bcq_copy_into_tensor_unlocked(buf, 0, data, bytes);
    int32_t id = (int32_t)p36_vk_bcq.n_dense++;
    p36_vk_bcq.dense[id] = (p36_vk_bcq_dense_entry){
        .buf = buf,
        .codec_id = codec_id,
        .N = N,
        .K = K,
        .hi_off_w = hi_off_w,
        .sc_off_w = sc_off_w,
        .lpr = lpr,
        .signs_off = signs_off,
        .rotate = rotate,
    };
    pthread_mutex_unlock(&p36_vk_mu);
    return id;
}

/* Merge two row-major q8r tensors A [rows_a, K] and B [rows_b, K] (non-rotated)
 * into a single [rows_a + rows_b, K] q8r tensor in VRAM: codes=[A|B], scales=[A|B]. */
int32_t p36_gpu_bcq_register_dense_merged_q8r(const void *data_a, uint32_t rows_a, uint32_t sc_off_a_w,
                                              const void *data_b, uint32_t rows_b, uint32_t sc_off_b_w,
                                              uint32_t K) {
    if (!data_a || !data_b || !rows_a || !rows_b || (K & 127u) != 0u) return -1;
    const uint64_t codes_a = (uint64_t)sc_off_a_w * 4u;
    const uint64_t codes_b = (uint64_t)sc_off_b_w * 4u;
    const uint64_t ng = (uint64_t)(K >> 7u);
    const uint64_t sc_a = (uint64_t)rows_a * ng * 2u;
    const uint64_t sc_b = (uint64_t)rows_b * ng * 2u;
    if (codes_a != (uint64_t)rows_a * K || codes_b != (uint64_t)rows_b * K ||
        (sc_a & 3u) != 0u || (sc_b & 3u) != 0u) return -1;
    const uint64_t total_codes = codes_a + codes_b;
    const uint64_t total_bytes = total_codes + sc_a + sc_b;

    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready || p36_vk_bcq.n_dense >= P36_VK_BCQ_MAX_DENSE) {
        pthread_mutex_unlock(&p36_vk_mu);
        return -1;
    }
    p36_gpu_tensor *buf = p36_vk_bcq_arena_alloc_unlocked(total_bytes);
    if (!buf) {
        pthread_mutex_unlock(&p36_vk_mu);
        return -1;
    }
    const uint8_t *pa = (const uint8_t *)data_a;
    const uint8_t *pb = (const uint8_t *)data_b;
    p36_vk_bcq_copy_into_tensor_unlocked(buf, 0,                  pa,           codes_a);
    p36_vk_bcq_copy_into_tensor_unlocked(buf, codes_a,            pb,           codes_b);
    p36_vk_bcq_copy_into_tensor_unlocked(buf, total_codes,        pa + codes_a, sc_a);
    p36_vk_bcq_copy_into_tensor_unlocked(buf, total_codes + sc_a, pb + codes_b, sc_b);
    int32_t id = (int32_t)p36_vk_bcq.n_dense++;
    p36_vk_bcq.dense[id] = (p36_vk_bcq_dense_entry){
        .buf = buf,
        .codec_id = 8u,
        .N = rows_a + rows_b,
        .K = K,
        .hi_off_w = (uint32_t)(total_codes >> 2u),
        .sc_off_w = (uint32_t)(total_codes >> 2u),
        .lpr = 1u,
        .signs_off = 0u,
        .rotate = false,
    };
    pthread_mutex_unlock(&p36_vk_mu);
    return id;
}

int p36_gpu_bcq_register_moe_layer(uint32_t layer, const void *blob, uint64_t blob_bytes,
                                   const uint32_t *et, uint32_t et_words,
                                   uint32_t K, uint32_t I,
                                   uint64_t gu_bytes, uint64_t dn_bytes,
                                   uint32_t gu_signs_off, bool gu_rot,
                                   uint32_t dn_signs_off, bool dn_rot) {
    if (layer >= P36_VK_BCQ_MAX_LAYERS || !blob || !blob_bytes || !et || !et_words) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_tensor_free_unlocked(p36_vk_bcq.moe[layer].blob);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.moe[layer].et);
    p36_gpu_tensor *b = p36_vk_bcq_arena_alloc_unlocked(blob_bytes);
    p36_gpu_tensor *e = b ? p36_vk_bcq_arena_alloc_unlocked((uint64_t)et_words * sizeof(uint32_t)) : NULL;
    if (!b || !e) {
        p36_vk_tensor_free_unlocked(b);
        p36_vk_tensor_free_unlocked(e);
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_bcq_copy_into_tensor_unlocked(b, 0, blob, blob_bytes);
    p36_vk_bcq_copy_into_tensor_unlocked(e, 0, et, (uint64_t)et_words * sizeof(uint32_t));
    uint32_t gu_mask = 0u, dn_mask = 0u;
    bool gu_all_u8 = (et_words >= 8u), dn_all_u8 = (et_words >= 8u), v4 = false;
    for (uint32_t ei = 0u; ei + 7u < et_words; ei += 8u) {
        uint32_t cgr = et[ei + 0u];
        uint32_t cdr = et[ei + 4u];
        uint32_t cg = cgr & 0xffu;
        uint32_t cd = cdr & 0xffu;
        if (cg == 6u) gu_mask |= 1u; else if (cg >= 2u && cg <= 4u) gu_mask |= 2u; else gu_mask |= 4u;
        if (cd == 6u) dn_mask |= 1u; else if (cd >= 2u && cd <= 4u) dn_mask |= 2u; else dn_mask |= 4u;
        if ((cgr & 0x100u) == 0u) gu_all_u8 = false;
        if ((cdr & 0x100u) == 0u) dn_all_u8 = false;
        if ((cgr | cdr) & P36_BCQ_ET_V4) v4 = true;
    }
    p36_vk_bcq.moe[layer] = (p36_vk_bcq_moe_entry){
        .blob = b,
        .et = e,
        .K = K,
        .I = I,
        .gu_bytes = gu_bytes,
        .dn_bytes = dn_bytes,
        .gu_signs_off = gu_signs_off,
        .dn_signs_off = dn_signs_off,
        .gu_codec_mask = gu_mask,
        .dn_codec_mask = dn_mask,
        .gu_all_u8 = gu_all_u8,
        .dn_all_u8 = dn_all_u8,
        .v4 = v4,
        .gu_rot = gu_rot,
        .dn_rot = dn_rot,
        .ready = true,
    };
    pthread_mutex_unlock(&p36_vk_mu);
    return 1;
}

static int p36_vk_bcq_ensure_scratch_unlocked(uint64_t need_x16, uint64_t need_mid, uint64_t need_mid16) {
    if (need_x16 > p36_vk_bcq.x16_bytes) {
        if (p36_vk_bcq.x16_buf && !p36_vk_flush_reason_unlocked("bcq_grow_x16")) return 0;
        p36_vk_tensor_free_unlocked(p36_vk_bcq.x16_buf);
        p36_vk_bcq.x16_buf = p36_vk_bcq_vram_alloc_unlocked(need_x16);
        p36_vk_bcq.x16_bytes = p36_vk_bcq.x16_buf ? need_x16 : 0;
        p36_vk_bcq.x16_src_root = NULL; /* invalidate cached WHT/F16 input on realloc (PS-04) */
        if (!p36_vk_bcq.x16_buf) return 0;
    }
    if (need_mid > p36_vk_bcq.mid_bytes) {
        if (p36_vk_bcq.mid_buf && !p36_vk_flush_reason_unlocked("bcq_grow_mid")) return 0;
        p36_vk_tensor_free_unlocked(p36_vk_bcq.mid_buf);
        p36_vk_bcq.mid_buf = p36_vk_bcq_vram_alloc_unlocked(need_mid);
        p36_vk_bcq.mid_bytes = p36_vk_bcq.mid_buf ? need_mid : 0;
        if (!p36_vk_bcq.mid_buf) return 0;
    }
    if (need_mid16 > p36_vk_bcq.mid16_bytes) {
        if (p36_vk_bcq.mid16_buf && !p36_vk_flush_reason_unlocked("bcq_grow_mid16")) return 0;
        p36_vk_tensor_free_unlocked(p36_vk_bcq.mid16_buf);
        p36_vk_bcq.mid16_buf = p36_vk_bcq_vram_alloc_unlocked(need_mid16);
        p36_vk_bcq.mid16_bytes = p36_vk_bcq.mid16_buf ? need_mid16 : 0;
        if (!p36_vk_bcq.mid16_buf) return 0;
    }
    return 1;
}

static int p36_vk_bcq_prep_x16_unlocked(const p36_gpu_tensor *x, uint32_t M, uint32_t K,
                                        uint32_t do_rot, uint32_t signs_off, const char *op) {
    uint64_t xoff = 0;
    const p36_gpu_tensor *xroot = p36_gpu_tensor_root(x, &xoff);
    if (xroot && xroot == p36_vk_bcq.x16_src_root &&
        xoff == p36_vk_bcq.x16_src_off &&
        xroot->write_gen == p36_vk_bcq.x16_src_gen &&
        M == p36_vk_bcq.x16_M && K == p36_vk_bcq.x16_K &&
        do_rot == p36_vk_bcq.x16_do_rot &&
        (!do_rot || signs_off == p36_vk_bcq.x16_signs_off)) {
        return 1;
    }
    struct { uint32_t M, K, do_rot, signs_off; } wpc = { M, K, do_rot, signs_off };
    const p36_gpu_tensor *wb[3] = {
        x,
        p36_vk_bcq.signs ? p36_vk_bcq.signs : p36_vk_bcq.cb_gu,
        p36_vk_bcq.x16_buf
    };
    uint32_t n_blk = M * (K >> 5u);
    int ok = p36_vk_run_unlocked(op, &p36_vk_bcq.wht32, wb, &wpc, sizeof(wpc),
                                 (n_blk + 7u) >> 3u, 1u, 1u);
    if (ok) {
        p36_vk_bcq.x16_src_root = xroot;
        p36_vk_bcq.x16_src_off = xoff;
        p36_vk_bcq.x16_src_gen = xroot ? xroot->write_gen : 0;
        p36_vk_bcq.x16_M = M;
        p36_vk_bcq.x16_K = K;
        p36_vk_bcq.x16_do_rot = do_rot;
        p36_vk_bcq.x16_signs_off = signs_off;
    } else {
        p36_vk_bcq.x16_src_root = NULL;
    }
    return ok;
}

static int p36_gpu_bcq_dense_one(p36_gpu_tensor *out, const p36_gpu_tensor *x,
                                 int32_t dense_id, uint32_t M);

/* A bucketed lm_head is two entries: hot q8r rows, then the nf4b cold sibling. Each scatters its
 * rows to perm[row], so together they write every vocab logit once. */
int p36_gpu_bcq_dense_tensor(p36_gpu_tensor *out, const p36_gpu_tensor *x,
                             int32_t dense_id, uint32_t M) {
    if (!p36_gpu_bcq_dense_one(out, x, dense_id, M)) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    const bool has_cold = p36_vk_bcq.dense[dense_id].has_cold;
    const int32_t cold_id = (int32_t)p36_vk_bcq.dense[dense_id].cold_id;
    pthread_mutex_unlock(&p36_vk_mu);
    return has_cold ? p36_gpu_bcq_dense_one(out, x, cold_id, M) : 1;
}

/* Bucketed lm_head, hot rows only: the cold nf4b sibling is skipped and its rows of
 * `out` are left as they are.  Returns 0 when dense_id has no cold sibling. */
int p36_gpu_bcq_dense_hot_tensor(p36_gpu_tensor *out, const p36_gpu_tensor *x,
                                 int32_t dense_id, uint32_t M) {
    if (dense_id < 0) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    const bool has_cold = (uint32_t)dense_id < p36_vk_bcq.n_dense && p36_vk_bcq.dense[dense_id].has_cold;
    pthread_mutex_unlock(&p36_vk_mu);
    return has_cold ? p36_gpu_bcq_dense_one(out, x, dense_id, M) : 0;
}

int p36_gpu_bcq_register_draft_scripts(int32_t hot_id, const uint8_t *vocab_cats, uint32_t V) {
    if (!vocab_cats || hot_id < 0) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready || (uint32_t)hot_id >= p36_vk_bcq.n_dense) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_bcq_dense_entry *h = &p36_vk_bcq.dense[hot_id];
    if (!h->has_cold || !h->hot_perm || h->ldy != V || h->codec_id != 8u) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    free(h->hot_cats);
    h->hot_cats = (uint8_t *)malloc(h->N);
    if (!h->hot_cats) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    for (uint32_t r = 0; r < h->N; r++) {
        uint32_t tid = h->hot_perm[r];
        h->hot_cats[r] = (tid < V) ? vocab_cats[tid] : 0x01u;
    }
    if (!h->act_buf) {
        h->act_buf = p36_vk_bcq_arena_alloc_unlocked((uint64_t)h->N * sizeof(uint32_t));
    }
    h->n_active = 0;
    h->act_mask = 0;
    h->scripts_ready = (h->act_buf != NULL);
    const int ok = h->scripts_ready ? 1 : 0;
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_bcq_dense_hot_masked_tensor(p36_gpu_tensor *out, const p36_gpu_tensor *x,
                                        int32_t dense_id, uint32_t M, uint8_t script_mask,
                                        uint8_t *last_gpu_mask) {
    if (!out || !x || M != 1u || dense_id < 0) return 0;
    if (script_mask == 0xffu) return p36_gpu_bcq_dense_hot_tensor(out, x, dense_id, M);

    uint32_t *tmp = NULL;
    uint32_t n_act = 0;
    bool need_reset = false;
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready || (uint32_t)dense_id >= p36_vk_bcq.n_dense || !p36_vk_bcq.cb_gu) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_bcq_dense_entry *h = &p36_vk_bcq.dense[dense_id];
    if (!h->has_cold || !h->scripts_ready || h->codec_id != 8u || h->rotate) {
        pthread_mutex_unlock(&p36_vk_mu);
        return p36_gpu_bcq_dense_hot_tensor(out, x, dense_id, M);
    }
    if (h->act_mask != script_mask || h->n_active == 0u ||
        (last_gpu_mask && *last_gpu_mask != script_mask)) {
        need_reset = true;
        tmp = (uint32_t *)malloc((size_t)h->N * sizeof(uint32_t));
        if (!tmp) {
            pthread_mutex_unlock(&p36_vk_mu);
            return 0;
        }
        for (uint32_t r = 0; r < h->N; r++) {
            if (h->hot_cats[r] & script_mask) tmp[n_act++] = r;
        }
        if (n_act == 0u || n_act == h->N) {
            free(tmp);
            h->act_mask = script_mask;
            h->n_active = h->N;
            pthread_mutex_unlock(&p36_vk_mu);
            if (last_gpu_mask) *last_gpu_mask = script_mask;
            return p36_gpu_bcq_dense_hot_tensor(out, x, dense_id, M);
        }
        p36_vk_bcq_copy_into_tensor_unlocked(h->act_buf, 0, tmp, (uint64_t)n_act * sizeof(uint32_t));
        free(tmp);
        h->n_active = n_act;
        h->act_mask = script_mask;
        if (getenv("P36_MTP_SCRIPT_LOG")) {
            fprintf(stderr, "p36: mtp draft script mask=0x%02x active=%u/%u (%.1f%%)\n",
                    script_mask, n_act, h->N, 100.0 * (double)n_act / (double)h->N);
        }
    }
    const uint32_t cur_n_act = h->n_active;
    const uint32_t cur_N = h->N;
    const uint32_t cur_K = h->K;
    const uint32_t cur_sc = h->sc_off_w;
    const uint32_t cur_ldy = h->ldy;
    const uint64_t w_bytes = h->buf->bytes;
    const p36_gpu_tensor *buf = h->buf;
    const p36_gpu_tensor *perm_buf = h->perm_buf;
    const p36_gpu_tensor *act_buf = h->act_buf;
    pthread_mutex_unlock(&p36_vk_mu);

    if (cur_n_act == cur_N) {
        if (last_gpu_mask) *last_gpu_mask = script_mask;
        return p36_gpu_bcq_dense_hot_tensor(out, x, dense_id, M);
    }
    if (need_reset) {
        /* Clear stale logits from any previously active script to -INFINITY (0xff800000). */
        if (!p36_gpu_tensor_fill_u32(out, 0, (uint64_t)cur_ldy * sizeof(float), 0xff800000u))
            return 0;
        if (last_gpu_mask) *last_gpu_mask = script_mask;
    }

    pthread_mutex_lock(&p36_vk_mu);
#ifdef P36_HAVE_CUDA
    if (p36_cu_on()) {
        p36_cu_dense_args a = {
            .w = p36_cu_ptr(buf), .cb = p36_cu_ptr(p36_vk_bcq.cb_gu), .signs = NULL,
            .perm = (const uint32_t *)p36_cu_ptr(perm_buf),
            .act = (const uint32_t *)p36_cu_ptr(act_buf),
            .x = (const float *)p36_cu_ptr(x), .out = (float *)p36_cu_ptr(out),
            .codec = 8u, .N = cur_N, .K = cur_K, .M = 1u, .hi_off_w = 0u,
            .sc_off_w = cur_sc, .lpr = 32u, .rotate = 0u, .signs_off = 0u,
            .ldy = cur_ldy, .n_act = cur_n_act, .x_cached = 0,
        };
        int ok = p36_cu_bcq_dense(&a);
        if (ok) p36_cu_mark_written(out);
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }
#endif
    p36_vk_bcq_init_kernels_unlocked();
    const uint32_t lpr = (cur_K >= 512u) ? 32u : ((cur_K >= 256u) ? 16u : 8u);
    const uint32_t rows_per_wg = 256u / lpr;
    struct { uint32_t base_w, N, K, M, sc_off_w, lpr, flags, ldy; } dpc = {
        0u, cur_n_act, cur_K, 1u, cur_sc, lpr, 0u, cur_ldy
    };
    const p36_gpu_tensor *db[5] = { buf, x, out, perm_buf, act_buf };
    p36_vk_prof_next_bytes = (uint64_t)((double)w_bytes * ((double)cur_n_act / (double)cur_N));
    int ok = p36_vk_run_unlocked("bcq_dense_q8r_perm_act_m1", &p36_vk_bcq.dense_q8r_perm_act_m1,
                                 db, &dpc, sizeof(dpc),
                                 (cur_n_act + rows_per_wg - 1u) / rows_per_wg, 1u, 1u);
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_bcq_register_head_bucket(int32_t hot_id, int32_t cold_id, const uint32_t *perm, uint32_t V) {
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready || hot_id < 0 || cold_id < 0 || !perm ||
        (uint32_t)hot_id >= p36_vk_bcq.n_dense || (uint32_t)cold_id >= p36_vk_bcq.n_dense) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_bcq_dense_entry *h = &p36_vk_bcq.dense[hot_id];
    p36_vk_bcq_dense_entry *c = &p36_vk_bcq.dense[cold_id];
    if (h->codec_id != 8u || c->codec_id != 6u || h->rotate || h->K != c->K ||
        h->N + c->N != V || h->perm_buf || c->perm_buf) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    h->perm_buf = p36_vk_bcq_arena_alloc_unlocked((uint64_t)h->N * sizeof(uint32_t));
    c->perm_buf = p36_vk_bcq_arena_alloc_unlocked((uint64_t)c->N * sizeof(uint32_t));
    int ok = h->perm_buf && c->perm_buf;
    if (ok) {
        p36_vk_bcq_copy_into_tensor_unlocked(h->perm_buf, 0, perm, (uint64_t)h->N * sizeof(uint32_t));
        p36_vk_bcq_copy_into_tensor_unlocked(c->perm_buf, 0, perm + h->N, (uint64_t)c->N * sizeof(uint32_t));
        free(h->hot_perm);
        h->hot_perm = (uint32_t *)malloc((uint64_t)h->N * sizeof(uint32_t));
        if (h->hot_perm) memcpy(h->hot_perm, perm, (uint64_t)h->N * sizeof(uint32_t));
        h->ldy = c->ldy = V;
        h->has_cold = true;
        h->cold_id = (uint32_t)cold_id;
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

/* Standalone native CUDA dense BCQ dispatch (all codecs, all M, perm/act). */
static int p36_cu_bcq_dense_unlocked(p36_gpu_tensor *out, const p36_gpu_tensor *x,
                                     const p36_vk_bcq_dense_entry *d, uint32_t M) {
#ifdef P36_HAVE_CUDA
    const p36_gpu_tensor *signs = p36_vk_bcq.signs ? p36_vk_bcq.signs : p36_vk_bcq.cb_gu;
    p36_cu_dense_args a = {
        .w = p36_cu_ptr(d->buf), .cb = p36_cu_ptr(p36_vk_bcq.cb_gu),
        .signs = p36_cu_ptr(signs),
        .perm = d->perm_buf ? (const uint32_t *)p36_cu_ptr(d->perm_buf) : NULL,
        .act = NULL,
        .x = (const float *)p36_cu_ptr(x), .out = (float *)p36_cu_ptr(out),
        .codec = d->codec_id, .N = d->N, .K = d->K, .M = M, .hi_off_w = d->hi_off_w,
        .sc_off_w = d->sc_off_w, .lpr = d->lpr, .rotate = d->rotate ? 1u : 0u,
        .signs_off = d->signs_off, .ldy = d->perm_buf ? d->ldy : d->N, .n_act = 0u, .x_cached = 0,
    };
    if (!a.w || !a.x || !a.out) return 0;
    uint64_t xoff = 0;
    const p36_gpu_tensor *xroot = p36_gpu_tensor_root((p36_gpu_tensor *)x, &xoff);
    a.x_cached = p36_cu_state.x.root == xroot && p36_cu_state.x.off == xoff &&
                 p36_cu_state.x.gen == xroot->write_gen &&
                 p36_cu_state.x.M == M && p36_cu_state.x.K == d->K &&
                 p36_cu_state.x.rot == a.rotate &&
                 (!a.rotate || p36_cu_state.x.signs_off == d->signs_off);
    int ok = p36_cu_bcq_dense(&a);
    if (!ok) { p36_cu_state.x.root = NULL; return 0; }
    if (M >= 16u && !d->perm_buf) {
        p36_cu_state.x.root = xroot; p36_cu_state.x.off = xoff; p36_cu_state.x.gen = xroot->write_gen;
        p36_cu_state.x.M = M; p36_cu_state.x.K = d->K; p36_cu_state.x.rot = a.rotate; p36_cu_state.x.signs_off = d->signs_off;
    } else if (d->codec_id == 6u || (d->codec_id == 7u && (d->rotate || M > 1u))) {
        p36_cu_state.x.root = xroot; p36_cu_state.x.off = xoff; p36_cu_state.x.gen = xroot->write_gen;
        p36_cu_state.x.M = M; p36_cu_state.x.K = d->K; p36_cu_state.x.rot = a.rotate; p36_cu_state.x.signs_off = d->signs_off;
    }
    p36_cu_mark_written(out);
    return 1;
#else
    (void)out; (void)x; (void)d; (void)M;
    return 0;
#endif
}

static int p36_gpu_bcq_dense_one(p36_gpu_tensor *out, const p36_gpu_tensor *x,
                                 int32_t dense_id, uint32_t M) {
    if (!out || !x || M == 0 || dense_id < 0) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready || (uint32_t)dense_id >= p36_vk_bcq.n_dense || !p36_vk_bcq.cb_gu) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_bcq_init_kernels_unlocked();
    const p36_vk_bcq_dense_entry *d = &p36_vk_bcq.dense[dense_id];
    const uint64_t x_bytes = (uint64_t)M * d->K * sizeof(float);
    const uint64_t y_bytes = (uint64_t)M * (d->perm_buf ? d->ldy : d->N) * sizeof(float);
    int ok = p36_gpu_tensor_range_ok(x, 0, x_bytes) &&
             p36_gpu_tensor_range_ok(out, 0, y_bytes);
    if (p36_cu_on()) {
        ok = ok && p36_cu_bcq_dense_unlocked(out, x, d, M);
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }
    if (ok && ((d->codec_id == 8u && !d->rotate) || d->codec_id == 16u)) {
        /* Direct F32-input fast path: skips bcq_wht32 completely! */
        if (d->perm_buf && d->codec_id == 8u) {
            if (M >= 16u && d->N >= 32u && (d->K & 127u) == 0u) {
                struct { uint32_t base_w, N, K, M, sc_off_w, lpr, flags, ldy; } dpc = {
                    0u, d->N, d->K, M, d->sc_off_w, 32u, 0u, d->ldy
                };
                const p36_gpu_tensor *db[4] = { d->buf, x, out, d->perm_buf };
                p36_vk_prof_next_bytes = d->buf->bytes;
                ok = p36_vk_run_unlocked("bcq_dense_q8r_perm_mm", &p36_vk_bcq.dense_q8r_perm_mm, db, &dpc, sizeof(dpc),
                                         (d->N + 127u) >> 7u, (M + 63u) >> 6u, 1u);
                pthread_mutex_unlock(&p36_vk_mu);
                return ok;
            }
            const uint32_t bm = (M >= 5u) ? 8u : ((M >= 3u) ? 4u : ((M == 2u) ? 2u : 1u));
            p36_vk_kernel *k = (bm == 8u) ? &p36_vk_bcq.dense_q8r_perm_m8
                             : ((bm == 4u) ? &p36_vk_bcq.dense_q8r_perm_m4
                             : ((bm == 2u) ? &p36_vk_bcq.dense_q8r_perm_m2
                             : &p36_vk_bcq.dense_q8r_perm_m1));
            const char *op = (bm == 8u) ? "bcq_dense_q8r_perm_m8"
                           : ((bm == 4u) ? "bcq_dense_q8r_perm_m4"
                           : ((bm == 2u) ? "bcq_dense_q8r_perm_m2"
                           : "bcq_dense_q8r_perm_m1"));
            const uint32_t lpr = (d->K >= 512u) ? 32u : ((d->K >= 256u) ? 16u : 8u);
            const uint32_t rn = (bm == 4u) ? 4u : ((bm == 2u) ? 2u : 1u);
            const uint32_t rows_per_wg = (256u / lpr) * rn;
            struct { uint32_t base_w, N, K, M, sc_off_w, lpr, flags, ldy; } dpc = {
                0u, d->N, d->K, M, d->sc_off_w, lpr, 0u, d->ldy
            };
            const p36_gpu_tensor *db[4] = { d->buf, x, out, d->perm_buf };
            p36_vk_prof_next_bytes = d->buf->bytes;
            ok = p36_vk_run_unlocked(op, k, db, &dpc, sizeof(dpc),
                                     (d->N + rows_per_wg - 1u) / rows_per_wg,
                                     (M + bm - 1u) / bm, 1u);
            pthread_mutex_unlock(&p36_vk_mu);
            return ok;
        }
        if (d->codec_id == 8u && M >= 16u && d->N >= 32u && (d->K & 127u) == 0u) {
            struct { uint32_t base_w, N, K, M, sc_off_w, lpr, flags; } dpc = {
                0u, d->N, d->K, M, d->sc_off_w, 32u, 0u
            };
            const p36_gpu_tensor *db[3] = { d->buf, x, out };
            p36_vk_prof_next_bytes = d->buf->bytes;
            ok = p36_vk_run_unlocked("bcq_dense_q8r_mm", &p36_vk_bcq.dense_q8r_mm, db, &dpc, sizeof(dpc),
                                     (d->N + 127u) >> 7u, (M + 63u) >> 6u, 1u);
            pthread_mutex_unlock(&p36_vk_mu);
            return ok;
        }
        const uint32_t bm = (M >= 16u) ? 16u : ((M >= 5u) ? 8u : ((M >= 3u) ? 4u : ((M == 2u) ? 2u : 1u)));
        if (d->codec_id == 8u && bm <= 4u && d->N <= 512u && d->K >= 2048u) {
            struct { uint32_t base_w, N, K, M, sc_off_w, lpr, flags; } dpc = {
                0u, d->N, d->K, M, d->sc_off_w, 32u, 0u
            };
            const p36_gpu_tensor *db[3] = { d->buf, x, out };
            p36_vk_kernel *k1 = (bm == 4u) ? &p36_vk_bcq.dense_q8r_f32_w64_m4
                              : ((bm == 2u) ? &p36_vk_bcq.dense_q8r_f32_w64_m2 : &p36_vk_bcq.dense_q8r_f32_w64);
            const char *op1 = (bm == 4u) ? "bcq_q8r_1row_m4"
                            : ((bm == 2u) ? "bcq_q8r_1row_m2" : "bcq_q8r_1row");
            const uint32_t rn1 = (bm == 4u) ? 4u : ((bm == 2u) ? 2u : 1u);
            p36_vk_prof_next_bytes = d->buf->bytes;
            ok = p36_vk_run_unlocked(op1, k1, db, &dpc, sizeof(dpc),
                                     (d->N + rn1 - 1u) / rn1, (M + bm - 1u) / bm, 1u);
            pthread_mutex_unlock(&p36_vk_mu);
            return ok;
        }
        p36_vk_kernel *k = (d->codec_id == 16u)
            ? (bm == 16u ? &p36_vk_bcq.dense_f16_f32_m16 : (bm == 8u ? &p36_vk_bcq.dense_f16_f32_m8
              : (bm == 4u ? &p36_vk_bcq.dense_f16_f32_m4 : (bm == 2u ? &p36_vk_bcq.dense_f16_f32_m2 : &p36_vk_bcq.dense_f16_f32))))
            : (bm == 16u ? &p36_vk_bcq.dense_q8r_f32_m16 : (bm == 8u ? &p36_vk_bcq.dense_q8r_f32_m8
              : (bm == 4u ? &p36_vk_bcq.dense_q8r_f32_m4 : (bm == 2u ? &p36_vk_bcq.dense_q8r_f32_m2 : &p36_vk_bcq.dense_q8r_f32))));
        const char *op = (d->codec_id == 16u)
            ? (bm == 16u ? "bcq_dense_f16_m16" : (bm == 8u ? "bcq_dense_f16_m8"
              : (bm == 4u ? "bcq_dense_f16_m4" : (bm == 2u ? "bcq_dense_f16_m2" : "bcq_dense_f16"))))
            : (bm == 16u ? "bcq_dense_q8r_m16" : (bm == 8u ? "bcq_dense_q8r_m8"
              : (bm == 4u ? "bcq_dense_q8r_m4" : (bm == 2u ? "bcq_dense_q8r_m2" : "bcq_dense_q8r"))));
        uint32_t lpr = d->codec_id == 16u
            ? (d->K >= 256u ? 32u : 16u)
            : (d->K >= 512u ? 32u : (d->K >= 256u ? 16u : 8u));
        const uint32_t rn = (d->codec_id == 8u)
            ? ((bm == 4u) ? 4u : ((bm == 2u) ? 2u : 1u)) : 1u;
        uint32_t rows_per_wg = (256u / lpr) * rn;
        struct { uint32_t base_w, N, K, M, sc_off_w, lpr, flags; } dpc = {
            0u, d->N, d->K, M, d->sc_off_w, lpr, 0u
        };
        const p36_gpu_tensor *db[3] = { d->buf, x, out };
        p36_vk_prof_next_bytes = d->buf->bytes;
        ok = p36_vk_run_unlocked(op, k, db, &dpc, sizeof(dpc),
                                 (d->N + rows_per_wg - 1u) / rows_per_wg,
                                 (M + bm - 1u) / bm, 1u);
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }
    if (ok && d->codec_id == 7u && !d->rotate && M == 1u && !d->perm_buf) {
        const bool use_w64 = (d->N <= 512u);
        const uint32_t wg = use_w64 ? 64u : 256u;
        const uint32_t rows_per_wg = wg / d->lpr;
        struct { uint32_t base_w, N, K, M, hi_off_w, sc_off_w, lpr, flags; } dpc = {
            0u, d->N, d->K, M, d->hi_off_w, d->sc_off_w, d->lpr, 0u
        };
        const p36_gpu_tensor *db[3] = { d->buf, x, out };
        p36_vk_prof_next_bytes = d->buf->bytes;
        ok = p36_vk_run_unlocked(use_w64 ? "bcq_dense_q6r_f32_w64" : "bcq_dense_q6r_f32",
                                 use_w64 ? &p36_vk_bcq.dense_q6r_f32_w64 : &p36_vk_bcq.dense_q6r_f32,
                                 db, &dpc, sizeof(dpc),
                                 (d->N + rows_per_wg - 1u) / rows_per_wg, 1u, 1u);
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }
    const uint64_t x16_need = (uint64_t)M * d->K * sizeof(uint16_t);
    ok = ok && p36_vk_bcq_ensure_scratch_unlocked(x16_need, 0, 0) &&
         p36_vk_bcq_prep_x16_unlocked(x, M, d->K, d->rotate ? 1u : 0u, d->signs_off, "bcq_wht32");
    if (ok) {
        if (d->codec_id == 4u && !d->perm_buf && M >= 24u && d->N >= 32u && (d->lpr == 32u || d->lpr == 16u || d->lpr == 8u)) {
            struct { uint32_t base_w, N, K, M, hi_off_w, sc_off_w, lpr, flags; } dpc = {
                0u, d->N, d->K, M, d->hi_off_w, d->sc_off_w, d->lpr, 0u
            };
            const p36_gpu_tensor *db[4] = { d->buf, p36_vk_bcq.x16_buf, out, p36_vk_bcq.cb_gu };
            p36_vk_prof_next_bytes = d->buf->bytes;
            ok = p36_vk_run_unlocked("bcq_dense_pv3_mm", &p36_vk_bcq.dense_pv3_mm, db, &dpc, sizeof(dpc),
                                     (d->N + 127u) >> 7u, (M + 63u) >> 6u, 1u);
            pthread_mutex_unlock(&p36_vk_mu);
            return ok;
        }
        if (d->codec_id == 6u && !d->perm_buf && M >= 24u && d->N >= 32u && (d->lpr == 32u || d->lpr == 16u || d->lpr == 8u)) {
            struct { uint32_t base_w, N, K, M, hi_off_w, sc_off_w, lpr, flags; } dpc = {
                0u, d->N, d->K, M, d->hi_off_w, d->sc_off_w, d->lpr, 0u
            };
            const p36_gpu_tensor *db[4] = { d->buf, p36_vk_bcq.x16_buf, out, p36_vk_bcq.cb_gu };
            p36_vk_prof_next_bytes = d->buf->bytes;
            ok = p36_vk_run_unlocked("bcq_dense_nf4b_mm", &p36_vk_bcq.dense_nf4b_mm, db, &dpc, sizeof(dpc),
                                     (d->N + 127u) >> 7u, (M + 63u) >> 6u, 1u);
            pthread_mutex_unlock(&p36_vk_mu);
            return ok;
        }
        if (d->codec_id == 7u && M >= 16u && d->N >= 32u && (d->lpr == 32u || d->lpr == 16u || d->lpr == 8u)) {
            struct { uint32_t base_w, N, K, M, hi_off_w, sc_off_w, lpr, flags; } dpc = {
                0u, d->N, d->K, M, d->hi_off_w, d->sc_off_w, d->lpr, 0u
            };
            const p36_gpu_tensor *db[4] = { d->buf, p36_vk_bcq.x16_buf, out, p36_vk_bcq.cb_gu };
            p36_vk_prof_next_bytes = d->buf->bytes;
            ok = p36_vk_run_unlocked("bcq_dense_q6r_mm", &p36_vk_bcq.dense_q6r_mm, db, &dpc, sizeof(dpc),
                                     (d->N + 127u) >> 7u, (M + 63u) >> 6u, 1u);
            pthread_mutex_unlock(&p36_vk_mu);
            return ok;
        }
        const uint32_t bm = (d->codec_id == 7u)
            ? ((M >= 16u) ? 16u : ((M >= 5u) ? 8u : ((M >= 3u) ? 4u : ((M == 2u) ? 2u : 1u))))
            : ((d->codec_id == 6u || d->codec_id == 4u) ? ((M >= 16u) ? 16u : ((M >= 4u) ? 8u : 1u)) : 1u);
        if (d->codec_id == 6u && d->perm_buf) {
            p36_vk_kernel *kp = bm == 16u ? &p36_vk_bcq.dense_nf4b_perm_m16
                              : (bm == 8u ? &p36_vk_bcq.dense_nf4b_perm_m8 : &p36_vk_bcq.dense_nf4b_perm);
            const char *opp = bm == 16u ? "bcq_dense_nf4b_perm_m16"
                            : (bm == 8u ? "bcq_dense_nf4b_perm_m8" : "bcq_dense_nf4b_perm");
            struct { uint32_t base_w, N, K, M, hi_off_w, sc_off_w, lpr, flags, ldy; } dpc = {
                0u, d->N, d->K, M, d->hi_off_w, d->sc_off_w, d->lpr, 0u, d->ldy
            };
            const p36_gpu_tensor *db[5] = { d->buf, p36_vk_bcq.x16_buf, out, p36_vk_bcq.cb_gu, d->perm_buf };
            p36_vk_prof_next_bytes = d->buf->bytes;
            ok = p36_vk_run_unlocked(opp, kp, db, &dpc, sizeof(dpc), (d->N + 256u / d->lpr - 1u) / (256u / d->lpr),
                                     (M + bm - 1u) / bm, 1u);
            pthread_mutex_unlock(&p36_vk_mu);
            return ok;
        }
        p36_vk_kernel *k = d->codec_id == 4u
            ? (bm == 16u ? &p36_vk_bcq.dense_pv3_m16 : (bm == 8u ? &p36_vk_bcq.dense_pv3_m8 : &p36_vk_bcq.dense_pv3))
            : (d->codec_id == 6u
                ? (bm == 16u ? &p36_vk_bcq.dense_nf4b_m16 : (bm == 8u ? &p36_vk_bcq.dense_nf4b_m8 : &p36_vk_bcq.dense_nf4b))
                : (d->codec_id == 7u
                    ? (bm == 16u ? &p36_vk_bcq.dense_q6r_m16 : (bm == 8u ? &p36_vk_bcq.dense_q6r_m8
                      : (bm == 4u ? &p36_vk_bcq.dense_q6r_m4 : (bm == 2u ? &p36_vk_bcq.dense_q6r_m2 : &p36_vk_bcq.dense_q6r))))
                    : &p36_vk_bcq.dense_q8r));
        const char *op = d->codec_id == 4u
            ? (bm == 16u ? "bcq_dense_pv3_m16" : (bm == 8u ? "bcq_dense_pv3_m8" : "bcq_dense_pv3"))
            : (d->codec_id == 6u
                ? (bm == 16u ? "bcq_dense_nf4b_m16" : (bm == 8u ? "bcq_dense_nf4b_m8" : "bcq_dense_nf4b"))
                : (d->codec_id == 7u
                    ? (bm == 16u ? "bcq_dense_q6r_m16" : (bm == 8u ? "bcq_dense_q6r_m8"
                      : (bm == 4u ? "bcq_dense_q6r_m4" : (bm == 2u ? "bcq_dense_q6r_m2" : "bcq_dense_q6r"))))
                    : "bcq_dense_q8r"));
        uint32_t lpr = d->codec_id == 8u
            ? (d->K >= 512u ? 32u : (d->K >= 256u ? 16u : 8u))
            : d->lpr;
        uint32_t rows_per_wg = 256u / lpr;
        struct { uint32_t base_w, N, K, M, hi_off_w, sc_off_w, lpr, flags; } dpc = {
            0u, d->N, d->K, M, d->hi_off_w, d->sc_off_w, lpr, 0u
        };
        const p36_gpu_tensor *db[4] = { d->buf, p36_vk_bcq.x16_buf, out, p36_vk_bcq.cb_gu };
        p36_vk_prof_next_bytes = d->buf->bytes;
        ok = p36_vk_run_unlocked(op, k, db, &dpc, sizeof(dpc),
                                 (d->N + rows_per_wg - 1u) / rows_per_wg,
                                 (M + bm - 1u) / bm, 1u);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

static int p36_vk_bcq_ensure_grp_scratch_unlocked(uint64_t need_sp, uint64_t need_tm, uint64_t need_dtmp) {
    if (need_sp > p36_vk_bcq.sp_bytes) {
        if (p36_vk_bcq.sp_buf && !p36_vk_flush_reason_unlocked("bcq_grow_sp")) return 0;
        p36_vk_tensor_free_unlocked(p36_vk_bcq.sp_buf);
        p36_vk_bcq.sp_buf = p36_vk_bcq_vram_alloc_unlocked(need_sp);
        p36_vk_bcq.sp_bytes = p36_vk_bcq.sp_buf ? need_sp : 0;
        if (!p36_vk_bcq.sp_buf) return 0;
    }
    if (need_tm > p36_vk_bcq.tm_bytes) {
        if (p36_vk_bcq.tm_buf && !p36_vk_flush_reason_unlocked("bcq_grow_tm")) return 0;
        p36_vk_tensor_free_unlocked(p36_vk_bcq.tm_buf);
        p36_vk_bcq.tm_buf = p36_vk_bcq_vram_alloc_unlocked(need_tm);
        p36_vk_bcq.tm_bytes = p36_vk_bcq.tm_buf ? need_tm : 0;
        if (!p36_vk_bcq.tm_buf) return 0;
    }
    if (!p36_vk_bcq.thdr_buf) {
        p36_vk_bcq.thdr_buf = p36_vk_bcq_vram_alloc_unlocked(16u);
        if (!p36_vk_bcq.thdr_buf) return 0;
    }
    if (need_dtmp > p36_vk_bcq.dtmp_bytes) {
        if (p36_vk_bcq.dtmp_buf && !p36_vk_flush_reason_unlocked("bcq_grow_dtmp")) return 0;
        p36_vk_tensor_free_unlocked(p36_vk_bcq.dtmp_buf);
        p36_vk_bcq.dtmp_buf = p36_vk_bcq_vram_alloc_unlocked(need_dtmp);
        p36_vk_bcq.dtmp_bytes = p36_vk_bcq.dtmp_buf ? need_dtmp : 0;
        if (!p36_vk_bcq.dtmp_buf) return 0;
    }
    return 1;
}

int p36_gpu_bcq_hc_down_lo_tensor(p36_gpu_tensor *lo, p36_gpu_tensor *inj,
                                  const p36_gpu_tensor *xn, int32_t dense_id, uint32_t M) {
    if (!lo || !inj || !xn || M == 0 || dense_id < 0) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready || (uint32_t)dense_id >= p36_vk_bcq.n_dense) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_bcq_init_kernels_unlocked();
    const p36_vk_bcq_dense_entry *d = &p36_vk_bcq.dense[dense_id];
    int ok = d->codec_id == 8u && !d->rotate && d->N == 260u && d->K == 8192u &&
             p36_gpu_tensor_range_ok(xn, 0, (uint64_t)M * 8192u * sizeof(float)) &&
             p36_gpu_tensor_range_ok(lo, 0, (uint64_t)M * 256u * sizeof(float)) &&
             p36_gpu_tensor_range_ok(inj, 0, (uint64_t)M * 4u * sizeof(float));
#ifdef P36_HAVE_CUDA
    if (p36_cu_on()) {
        if (ok) {
            ok = p36_cu_bcq_hc_down_lo(p36_cu_ptr(d->buf), (const float *)p36_cu_ptr(xn),
                                       (float *)p36_cu_ptr(lo), (float *)p36_cu_ptr(inj), M, d->sc_off_w);
            if (ok) { p36_cu_mark_written(lo); p36_cu_mark_written(inj); }
        }
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }
#endif
    if (ok) {
        const uint32_t bm = (M >= 3u) ? 4u : ((M == 2u) ? 2u : 1u);
        p36_vk_kernel *kh = (bm == 4u) ? &p36_vk_bcq.hc_down_lo_m4
                          : ((bm == 2u) ? &p36_vk_bcq.hc_down_lo_m2 : &p36_vk_bcq.hc_down_lo);
        const char *oph = (bm == 4u) ? "bcq_hc_down_lo_m4"
                        : ((bm == 2u) ? "bcq_hc_down_lo_m2" : "bcq_hc_down_lo");
        struct { uint32_t base_w, N, K, M, sc_off_w, lpr, flags; } dpc = {
            0u, d->N, d->K, M, d->sc_off_w, 32u, 0u
        };
        const p36_gpu_tensor *db[4] = { d->buf, xn, lo, inj };
        const uint32_t rnh = (bm == 4u) ? 4u : ((bm == 2u) ? 2u : 1u);
        p36_vk_prof_next_bytes = d->buf->bytes;
        ok = p36_vk_run_unlocked(oph, kh, db, &dpc, sizeof(dpc),
                                 (d->N + rnh - 1u) / rnh, (M + bm - 1u) / bm, 1u);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_bcq_hc_up_mean_tensor(p36_gpu_tensor *out, const p36_gpu_tensor *lo,
                                  const p36_gpu_tensor *xn, int32_t dense_id, uint32_t M) {
    if (!out || !lo || !xn || M == 0 || dense_id < 0) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready || (uint32_t)dense_id >= p36_vk_bcq.n_dense) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_bcq_init_kernels_unlocked();
    const p36_vk_bcq_dense_entry *d = &p36_vk_bcq.dense[dense_id];
    int ok = d->codec_id == 8u && !d->rotate && d->N == 8192u && d->K == 256u &&
             p36_gpu_tensor_range_ok(lo, 0, (uint64_t)M * 256u * sizeof(float)) &&
             p36_gpu_tensor_range_ok(xn, 0, (uint64_t)M * 8192u * sizeof(float)) &&
             p36_gpu_tensor_range_ok(out, 0, (uint64_t)M * 2048u * sizeof(float));
#ifdef P36_HAVE_CUDA
    if (p36_cu_on()) {
        if (ok) {
            ok = p36_cu_bcq_hc_up_mean(p36_cu_ptr(d->buf), (const float *)p36_cu_ptr(lo),
                                       (const float *)p36_cu_ptr(xn), (float *)p36_cu_ptr(out), M, d->sc_off_w);
            if (ok) p36_cu_mark_written(out);
        }
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }
#endif
    if (ok) {
        const uint32_t bm = (M >= 3u) ? 4u : ((M == 2u) ? 2u : 1u);
        p36_vk_kernel *ku = (bm == 4u) ? &p36_vk_bcq.hc_up_mean_m4
                          : ((bm == 2u) ? &p36_vk_bcq.hc_up_mean_m2 : &p36_vk_bcq.hc_up_mean);
        const char *opu = (bm == 4u) ? "bcq_hc_up_mean_m4"
                        : ((bm == 2u) ? "bcq_hc_up_mean_m2" : "bcq_hc_up_mean");
        struct { uint32_t base_w, sc_off_w, M, _pad; } pc = { 0u, d->sc_off_w, M, 0u };
        const p36_gpu_tensor *db[4] = { d->buf, lo, xn, out };
        p36_vk_prof_next_bytes = d->buf->bytes;
        ok = p36_vk_run_unlocked(opu, ku, db, &pc, sizeof(pc),
                                 128u, (M + bm - 1u) / bm, 1u);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_bcq_router_topk_dedup_tensor(p36_gpu_tensor *selected, p36_gpu_tensor *weights,
                                         const p36_gpu_tensor *logits, uint32_t n_expert,
                                         uint32_t n_used, uint32_t n_tok, float route_scale) {
    if (!selected || !weights || !logits || n_tok < 2u || n_tok > 4u ||
        n_expert == 0u || n_expert > 256u || n_used == 0u || n_used > 8u) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
#ifdef P36_HAVE_CUDA
    if (p36_cu_on()) {
        int ok = p36_cu_router_topk((uint32_t *)p36_cu_ptr(selected), (float *)p36_cu_ptr(weights),
                                    (const float *)p36_cu_ptr(logits), n_expert, n_used, n_tok, route_scale);
        if (ok) { p36_cu_mark_written(selected); p36_cu_mark_written(weights); }
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }
#endif
    p36_vk_bcq_init_kernels_unlocked();
    const uint32_t n_pairs = n_tok * n_used;
    int ok = p36_vk_bcq_ensure_grp_scratch_unlocked(
        (uint64_t)n_pairs * sizeof(uint32_t),
        (uint64_t)n_pairs * sizeof(uint32_t), 0u);
    if (ok) {
        struct { uint32_t n_expert, n_used, n_tok; float route_scale; } rpc = {
            n_expert, n_used, n_tok, route_scale
        };
        const p36_gpu_tensor *rb[6] = {
            logits, selected, weights, p36_vk_bcq.sp_buf, p36_vk_bcq.tm_buf, p36_vk_bcq.thdr_buf
        };
        ok = p36_vk_run_unlocked("bcq_router_topk_dedup", &p36_vk_bcq.router_topk_dedup,
                                 rb, &rpc, sizeof(rpc), 1u, 1u, 1u);
    }
    p36_vk_bcq.dedup_ready = (ok != 0);
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

/* Standalone native CUDA MoE dispatch (Tensor Core prefill + native decode). */
static int p36_cu_bcq_moe_unlocked(p36_gpu_tensor *out, const p36_gpu_tensor *x,
                                   const p36_gpu_tensor *ids, const p36_gpu_tensor *wts,
                                   const p36_gpu_tensor *shared_out, const p36_gpu_tensor *shared_scalar,
                                   const p36_vk_bcq_moe_entry *l, uint32_t top_k, uint32_t M) {
#ifdef P36_HAVE_CUDA
    const bool sh = shared_out && shared_scalar;
    const p36_gpu_tensor *signs = l->signs_buf ? l->signs_buf : (p36_vk_bcq.signs ? p36_vk_bcq.signs : p36_vk_bcq.cb_gu);
    p36_cu_moe_args a = {
        .blob = p36_cu_ptr(l->blob), .et = p36_cu_ptr(l->et),
        .cb_gu = p36_cu_ptr(p36_vk_bcq.cb_gu), .cb_dn = p36_cu_ptr(p36_vk_bcq.cb_dn),
        .signs = p36_cu_ptr(signs), .x = (const float *)p36_cu_ptr(x),
        .ids = (const uint32_t *)p36_cu_ptr(ids), .wts = (const float *)p36_cu_ptr(wts),
        .shared_out = sh ? (const float *)p36_cu_ptr(shared_out) : NULL,
        .shared_scalar = sh ? (const float *)p36_cu_ptr(shared_scalar) : NULL,
        .out = (float *)p36_cu_ptr(out), .M = M, .K = l->K, .I = l->I, .top_k = top_k,
        .gu_rot = l->gu_rot ? 1u : 0u, .gu_signs_off = l->gu_signs_off,
        .dn_rot = l->dn_rot ? 1u : 0u, .dn_signs_off = l->dn_signs_off,
    };
    if (!a.blob || !a.et || !a.cb_gu || !a.cb_dn || !a.signs || !a.x || !a.ids || !a.wts || !a.out ||
        (sh && (!a.shared_out || !a.shared_scalar))) return 0;
    p36_cu_state.x.root = NULL;
    if (!p36_cu_bcq_moe(&a)) return 0;
    p36_cu_mark_written(out);
    return 1;
#else
    (void)out; (void)x; (void)ids; (void)wts; (void)shared_out; (void)shared_scalar; (void)l; (void)top_k; (void)M;
    return 0;
#endif
}

int p36_gpu_bcq_moe_tensor(p36_gpu_tensor *out, const p36_gpu_tensor *x,
                           const p36_gpu_tensor *topk_ids, const p36_gpu_tensor *topk_wts,
                           const p36_gpu_tensor *shared_out, const p36_gpu_tensor *shared_scalar,
                           uint32_t layer, uint32_t top_k, uint32_t M) {
    if (!out || !x || !topk_ids || !topk_wts || M == 0 || top_k == 0 ||
        layer >= P36_VK_BCQ_MAX_LAYERS) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    const p36_vk_bcq_moe_entry *l = &p36_vk_bcq.moe[layer];
    if (!p36_vk.ready || !l->ready || !p36_vk_bcq.cb_gu || !p36_vk_bcq.cb_dn ||
        (l->v4 && (!p36_vk_bcq.cb_v4 || p36_cu_on()))) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_bcq_init_kernels_unlocked();
    const p36_gpu_tensor *cb_gu = l->v4 ? p36_vk_bcq.cb_v4 : p36_vk_bcq.cb_gu;
    const p36_gpu_tensor *cb_dn = l->v4 ? p36_vk_bcq.cb_v4 : p36_vk_bcq.cb_dn;
    const uint64_t x_bytes     = (uint64_t)M * l->K * sizeof(float);
    const uint64_t tk_bytes    = (uint64_t)M * top_k * sizeof(uint32_t);
    if (p36_cu_on()) {
        int ok = p36_gpu_tensor_range_ok(x, 0, x_bytes) && p36_gpu_tensor_range_ok(out, 0, x_bytes) &&
                 p36_gpu_tensor_range_ok(topk_ids, 0, tk_bytes) && p36_gpu_tensor_range_ok(topk_wts, 0, tk_bytes) &&
                 p36_cu_bcq_moe_unlocked(out, x, topk_ids, topk_wts, shared_out, shared_scalar, l, top_k, M);
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }
    const uint64_t x16_need    = (uint64_t)M * l->K * sizeof(uint16_t);
    const uint64_t mid_need    = (uint64_t)M * top_k * l->I * sizeof(float);
    const uint64_t mid16_need  = (uint64_t)M * top_k * l->I * sizeof(uint16_t);
    const bool use_grp = (M >= 16u && top_k <= 16u);
    /* Grouped GU -> WHT -> down -> reduce. WHT is the last reader
     * of the float intermediate. Down reads its separate half output,
     * so the down destination can hold the float intermediate first.
     * Keep the same root for the WAR edge, alongside WHT's RAW edge. */
    const bool reuse_down = use_grp && l->I <= l->K && M <= UINT32_MAX / top_k;
    int ok = p36_gpu_tensor_range_ok(x, 0, x_bytes) &&
             p36_gpu_tensor_range_ok(out, 0, x_bytes) &&
             p36_gpu_tensor_range_ok(topk_ids, 0, tk_bytes) &&
             p36_gpu_tensor_range_ok(topk_wts, 0, tk_bytes) &&
             p36_vk_bcq_ensure_scratch_unlocked(x16_need, reuse_down ? 0 : mid_need, mid16_need);
    const p36_gpu_tensor *sgn = l->signs_buf ? l->signs_buf : (p36_vk_bcq.signs ? p36_vk_bcq.signs : p36_vk_bcq.cb_gu);
    if (ok) {
        if (l->signs_buf) {
            /* Per-layer sign buffer (e.g. MTP layer): bypass global x16 cache to keep sign buffer unambiguous */
            struct { uint32_t M, K, do_rot, signs_off; } wpc = { M, l->K, l->gu_rot ? 1u : 0u, l->gu_signs_off };
            const p36_gpu_tensor *wb[3] = { x, sgn, p36_vk_bcq.x16_buf };
            uint32_t n_blk = M * (l->K >> 5u);
            ok = p36_vk_run_unlocked("bcq_wht32_gu", &p36_vk_bcq.wht32, wb, &wpc, sizeof(wpc),
                                     (n_blk + 7u) >> 3u, 1u, 1u);
            p36_vk_bcq.x16_src_root = NULL;
        } else {
            ok = p36_vk_bcq_prep_x16_unlocked(x, M, l->K, l->gu_rot ? 1u : 0u, l->gu_signs_off, "bcq_wht32_gu");
        }
    }
    if (ok && use_grp) {
        const uint32_t n_pairs = M * top_k;
        uint32_t max_tiles = ((n_pairs + 63u) >> 6u) + 256u;
        if (max_tiles > n_pairs) max_tiles = n_pairs;
        ok = p36_vk_bcq_ensure_grp_scratch_unlocked(
            (uint64_t)n_pairs * sizeof(uint32_t),
            (uint64_t)max_tiles * 16u,
            (uint64_t)n_pairs * l->K * sizeof(float));
        const p36_gpu_tensor *mid = reuse_down ? p36_vk_bcq.dtmp_buf : p36_vk_bcq.mid_buf;
        if (ok) {
            struct { uint32_t M, top_k, n_experts, _pad; } tpc = { M, top_k, 256u, 0u };
            const p36_gpu_tensor *tb[4] = {
                topk_ids, p36_vk_bcq.sp_buf, p36_vk_bcq.tm_buf, p36_vk_bcq.thdr_buf
            };
            ok = p36_vk_run_unlocked("bcq_moe_tiles", &p36_vk_bcq.moe_tiles, tb, &tpc, sizeof(tpc), 1u, 1u, 1u);
        }
        if (ok) {
            struct { uint32_t M, K, I, top_k; } gpc = { M, l->K, l->I, top_k };
            const p36_gpu_tensor *gb[8] = {
                l->blob, l->et, p36_vk_bcq.sp_buf, p36_vk_bcq.tm_buf, p36_vk_bcq.thdr_buf,
                p36_vk_bcq.x16_buf, mid, cb_gu
            };
            p36_vk_prof_next_bytes = (uint64_t)M * top_k * (l->gu_bytes / 256u);
            ok = p36_vk_run_unlocked("bcq_moe_gu_grp", l->v4 ? &p36_vk_bcq.moe_gu_grp_v4 : &p36_vk_bcq.moe_gu_grp, gb, &gpc, sizeof(gpc),
                                     (l->I + 63u) >> 6u, max_tiles, 1u);
        }
        if (ok) {
            struct { uint32_t M, K, do_rot, signs_off; } wpc = {
                M * top_k, l->I, l->dn_rot ? 1u : 0u, l->dn_signs_off
            };
            const p36_gpu_tensor *wb[3] = { mid, sgn, p36_vk_bcq.mid16_buf };
            uint32_t n_blk = M * top_k * (l->I >> 5u);
            ok = p36_vk_run_unlocked("bcq_wht32_dn", &p36_vk_bcq.wht32, wb, &wpc, sizeof(wpc),
                                     (n_blk + 7u) >> 3u, 1u, 1u);
        }
        if (ok) {
            struct { uint32_t M, N, K, top_k; } dpc = { M, l->K, l->I, top_k };
            const p36_gpu_tensor *db[9] = {
                l->blob, l->et, p36_vk_bcq.sp_buf, p36_vk_bcq.tm_buf, p36_vk_bcq.thdr_buf,
                topk_wts, p36_vk_bcq.mid16_buf, p36_vk_bcq.dtmp_buf, cb_dn
            };
            p36_vk_prof_next_bytes = (uint64_t)M * top_k * (l->dn_bytes / 256u);
            ok = p36_vk_run_unlocked("bcq_moe_dn_grp", l->v4 ? &p36_vk_bcq.moe_dn_grp_v4 : &p36_vk_bcq.moe_dn_grp, db, &dpc, sizeof(dpc),
                                     (l->K + 127u) >> 7u, max_tiles, 1u);
        }
        if (ok) {
            struct { uint32_t M, N, top_k, _pad; } rpc = { M, l->K, top_k, 0u };
            if (shared_out && shared_scalar) {
                const p36_gpu_tensor *rb[4] = {
                    p36_vk_bcq.dtmp_buf, out, shared_out, shared_scalar
                };
                ok = p36_vk_run_unlocked("bcq_moe_reduce_tail", &p36_vk_bcq.moe_reduce_tail,
                                         rb, &rpc, sizeof(rpc), (l->K + 255u) >> 8u, M, 1u);
            } else {
                const p36_gpu_tensor *rb[2] = { p36_vk_bcq.dtmp_buf, out };
                ok = p36_vk_run_unlocked("bcq_moe_reduce", &p36_vk_bcq.moe_reduce, rb, &rpc, sizeof(rpc),
                                         (l->K + 255u) >> 8u, M, 1u);
            }
        }
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }
    const bool use_dedup = (M >= 2u && M <= 4u && top_k <= 8u);
    if (ok && use_dedup) {
        const uint32_t n_pairs = M * top_k;
        ok = p36_vk_bcq_ensure_grp_scratch_unlocked(
            (uint64_t)n_pairs * sizeof(uint32_t),
            (uint64_t)n_pairs * sizeof(uint32_t),
            (uint64_t)n_pairs * l->K * sizeof(float));
        const bool need_dedup = !p36_vk_bcq.dedup_ready;
        p36_vk_bcq.dedup_ready = false;
        if (ok && need_dedup) {
            struct { uint32_t M, top_k, _p0, _p1; } upc = { M, top_k, 0u, 0u };
            const p36_gpu_tensor *ub[4] = {
                topk_ids, p36_vk_bcq.sp_buf, p36_vk_bcq.tm_buf, p36_vk_bcq.thdr_buf
            };
            ok = p36_vk_run_unlocked("bcq_moe_dedup", &p36_vk_bcq.moe_dedup, ub, &upc, sizeof(upc), 1u, 1u, 1u);
        }
        if (ok) {
            struct { uint32_t M, K, I, top_k; } gpc = { M, l->K, l->I, top_k };
            const p36_gpu_tensor *gb[8] = {
                l->blob, l->et, p36_vk_bcq.sp_buf, p36_vk_bcq.tm_buf, p36_vk_bcq.thdr_buf,
                p36_vk_bcq.x16_buf, p36_vk_bcq.mid_buf, cb_gu
            };
            p36_vk_prof_next_bytes = (uint64_t)M * top_k * (l->gu_bytes / 256u);
            p36_vk_kernel *kgu = l->v4 ? &p36_vk_bcq.moe_gu_dedup_v4 : l->gu_all_u8 ? &p36_vk_bcq.moe_gu_dedup_u8 : &p36_vk_bcq.moe_gu_dedup;
            ok = p36_vk_run_unlocked("bcq_moe_gu_dedup", kgu, gb, &gpc, sizeof(gpc),
                                     (l->I + 7u) >> 3u, n_pairs, 1u);
        }
        if (ok) {
            struct { uint32_t M, K, do_rot, signs_off; } wpc = {
                n_pairs, l->I, l->dn_rot ? 1u : 0u, l->dn_signs_off
            };
            const p36_gpu_tensor *wb[3] = { p36_vk_bcq.mid_buf, sgn, p36_vk_bcq.mid16_buf };
            uint32_t n_blk = n_pairs * (l->I >> 5u);
            ok = p36_vk_run_unlocked("bcq_wht32_dn", &p36_vk_bcq.wht32, wb, &wpc, sizeof(wpc),
                                     (n_blk + 7u) >> 3u, 1u, 1u);
        }
        if (ok) {
            struct { uint32_t M, N, K, top_k; } dpc = { M, l->K, l->I, top_k };
            const p36_gpu_tensor *db[9] = {
                l->blob, l->et, p36_vk_bcq.sp_buf, p36_vk_bcq.tm_buf, p36_vk_bcq.thdr_buf,
                topk_wts, p36_vk_bcq.mid16_buf, p36_vk_bcq.dtmp_buf, cb_dn
            };
            p36_vk_prof_next_bytes = (uint64_t)M * top_k * (l->dn_bytes / 256u);
            p36_vk_kernel *kdn = l->v4 ? &p36_vk_bcq.moe_dn_dedup_v4 : l->dn_all_u8 ? &p36_vk_bcq.moe_dn_dedup_u8 : &p36_vk_bcq.moe_dn_dedup;
            ok = p36_vk_run_unlocked("bcq_moe_dn_dedup", kdn, db, &dpc, sizeof(dpc),
                                     (l->K + 31u) >> 5u, n_pairs, 1u);
        }
        if (ok) {
            struct { uint32_t M, N, top_k, _pad; } rpc = { M, l->K, top_k, 0u };
            if (shared_out && shared_scalar) {
                const p36_gpu_tensor *rb[4] = {
                    p36_vk_bcq.dtmp_buf, out, shared_out, shared_scalar
                };
                ok = p36_vk_run_unlocked("bcq_moe_reduce_tail", &p36_vk_bcq.moe_reduce_tail,
                                         rb, &rpc, sizeof(rpc), (l->K + 255u) >> 8u, M, 1u);
            } else {
                const p36_gpu_tensor *rb[2] = { p36_vk_bcq.dtmp_buf, out };
                ok = p36_vk_run_unlocked("bcq_moe_reduce", &p36_vk_bcq.moe_reduce, rb, &rpc, sizeof(rpc),
                                         (l->K + 255u) >> 8u, M, 1u);
            }
        }
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }
    if (ok) {
        struct { uint32_t M, K, I, top_k; } gpc = { M, l->K, l->I, top_k };
        const p36_gpu_tensor *gb[6] = {
            l->blob, l->et, topk_ids, p36_vk_bcq.x16_buf, p36_vk_bcq.mid_buf, cb_gu
        };
        p36_vk_prof_next_bytes = (uint64_t)M * top_k * (l->gu_bytes / 256u);
        ok = p36_vk_run_unlocked("bcq_moe_gu", l->v4 ? &p36_vk_bcq.moe_gu_v4 : &p36_vk_bcq.moe_gu, gb, &gpc, sizeof(gpc),
                                 (l->I + 7u) >> 3u, top_k, M);
    }
    if (ok) {
        struct { uint32_t M, K, do_rot, signs_off; } wpc = {
            M * top_k, l->I, l->dn_rot ? 1u : 0u, l->dn_signs_off
        };
        const p36_gpu_tensor *wb[3] = { p36_vk_bcq.mid_buf, sgn, p36_vk_bcq.mid16_buf };
        uint32_t n_blk = M * top_k * (l->I >> 5u);
        ok = p36_vk_run_unlocked("bcq_wht32_dn", &p36_vk_bcq.wht32, wb, &wpc, sizeof(wpc),
                                 (n_blk + 7u) >> 3u, 1u, 1u);
    }
    /* Down projection split across slots. The fused one-WG-per-token form had a serialised
     * expert-table -> weight dependency chain and only N/32 workgroups for M=1 (64, i.e. 1.6 waves),
     * which measured 84 GB/s against 324 for the dense GEMVs; one dispatch per slot is 8x the
     * workgroups. The router weight goes into dtmp, so the reduce is a plain slot sum (same shape
     * as the grouped path's). The shared-expert add stays fused in the reduce variant. */
    if (ok) {
        ok = p36_vk_bcq_ensure_grp_scratch_unlocked(0u, 0u, (uint64_t)M * top_k * l->K * sizeof(float));
        if (ok) {
            struct { uint32_t M, N, K, top_k; } dpc = { M, l->K, l->I, top_k };
            const p36_gpu_tensor *db[7] = {
                l->blob, l->et, topk_ids, topk_wts, p36_vk_bcq.mid16_buf, p36_vk_bcq.dtmp_buf,
                cb_dn
            };
            p36_vk_prof_next_bytes = (uint64_t)M * top_k * (l->dn_bytes / 256u);
            ok = p36_vk_run_unlocked("bcq_moe_dn_slot", l->v4 ? &p36_vk_bcq.moe_dn_slot_v4 : &p36_vk_bcq.moe_dn_slot, db, &dpc, sizeof(dpc),
                                     (l->K + 31u) >> 5u, M, top_k);
        }
        if (ok) {
            struct { uint32_t M, N, top_k, _pad; } rpc = { M, l->K, top_k, 0u };
            if (shared_out && shared_scalar) {
                const p36_gpu_tensor *rb[4] = {
                    p36_vk_bcq.dtmp_buf, out, shared_out, shared_scalar
                };
                ok = p36_vk_run_unlocked("bcq_moe_reduce_tail", &p36_vk_bcq.moe_reduce_tail,
                                         rb, &rpc, sizeof(rpc), (l->K + 255u) >> 8u, M, 1u);
            } else {
                const p36_gpu_tensor *rb[2] = { p36_vk_bcq.dtmp_buf, out };
                ok = p36_vk_run_unlocked("bcq_moe_reduce", &p36_vk_bcq.moe_reduce, rb, &rpc, sizeof(rpc),
                                         (l->K + 255u) >> 8u, M, 1u);
            }
        }
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_bcq_ink_moe_ffn(p36_gpu_tensor *out, const p36_gpu_tensor *x,
                            const p36_gpu_tensor *topk_ids, const p36_gpu_tensor *topk_wts,
                            uint32_t layer, uint32_t M, uint32_t top_k,
                            float situ_beta, float situ_linear_beta,
                            const void *conv_map, uint64_t conv_map_size,
                            uint64_t conv_w_offset, p36_gpu_tensor *conv_state,
                            const p36_gpu_tensor *conv_res, float conv_inv_scale) {
    if (!out || !x || !topk_ids || !topk_wts || M == 0 || top_k == 0 ||
        layer >= P36_VK_BCQ_MAX_LAYERS) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    const p36_vk_bcq_moe_entry *l = &p36_vk_bcq.moe[layer];
    if (!p36_vk.ready || !l->ready || !p36_vk_bcq.cb_gu || !p36_vk_bcq.cb_dn) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_bcq_init_kernels_unlocked();
    const uint64_t x_bytes    = (uint64_t)M * l->K * sizeof(float);
    const uint64_t tk_bytes   = (uint64_t)M * top_k * sizeof(uint32_t);
    const uint64_t x16_need   = (uint64_t)M * l->K * sizeof(uint16_t);
    const uint64_t mid_need   = (uint64_t)M * top_k * l->I * sizeof(float);
    const uint64_t mid16_need = (uint64_t)M * top_k * l->I * sizeof(uint16_t);
    int ok = p36_gpu_tensor_range_ok(x, 0, x_bytes) &&
             p36_gpu_tensor_range_ok(out, 0, x_bytes) &&
             p36_gpu_tensor_range_ok(topk_ids, 0, tk_bytes) &&
             p36_gpu_tensor_range_ok(topk_wts, 0, tk_bytes) &&
             p36_vk_bcq_ensure_scratch_unlocked(x16_need, mid_need, mid16_need);
    const p36_gpu_tensor *sgn = l->signs_buf ? l->signs_buf : (p36_vk_bcq.signs ? p36_vk_bcq.signs : p36_vk_bcq.cb_gu);
    if (ok) {
        ok = p36_vk_bcq_prep_x16_unlocked(x, M, l->K, l->gu_rot ? 1u : 0u, l->gu_signs_off, "bcq_wht32_ink_gu");
    }
    if (ok && M >= 16u) {
        /* Expert-grouped BM=64 LDS-tiled prefill GEMM (reuses bcq_moe_tiles + bcq_moe_reduce) */
        const uint32_t n_pairs   = M * top_k;
        const uint32_t max_tiles = (n_pairs + 63u) / 64u + 128u;
        ok = p36_vk_bcq_ensure_grp_scratch_unlocked(
            (uint64_t)n_pairs * sizeof(uint32_t),
            (uint64_t)max_tiles * 4u * sizeof(uint32_t),
            (uint64_t)n_pairs * l->K * sizeof(float));
        if (ok) {
            struct { uint32_t M, top_k, n_experts, _pad; } tpc = { M, top_k, 128u, 0u };
            const p36_gpu_tensor *tb[4] = {
                topk_ids, p36_vk_bcq.sp_buf, p36_vk_bcq.tm_buf, p36_vk_bcq.thdr_buf
            };
            ok = p36_vk_run_unlocked("bcq_ink_moe_tiles", &p36_vk_bcq.moe_tiles, tb, &tpc, sizeof(tpc), 1u, 1u, 1u);
        }
        if (ok) {
            struct { uint32_t M, K, I, top_k; float situ_beta, inv_beta, situ_lb, inv_lb; } gpc = {
                M, l->K, l->I, top_k, situ_beta, 1.0f / situ_beta, situ_linear_beta, 1.0f / situ_linear_beta
            };
            const p36_gpu_tensor *gb[8] = {
                l->blob, l->et, p36_vk_bcq.sp_buf, p36_vk_bcq.tm_buf, p36_vk_bcq.thdr_buf,
                p36_vk_bcq.x16_buf, p36_vk_bcq.mid_buf, p36_vk_bcq.cb_gu
            };
            p36_vk_prof_next_bytes = l->gu_bytes;
            ok = p36_vk_run_unlocked("bcq_ink_moe_gu_grp", &p36_vk_bcq.ink_moe_gu_grp, gb, &gpc, sizeof(gpc),
                                     (l->I + 63u) >> 6u, max_tiles, 1u);
        }
        if (ok) {
            struct { uint32_t M, K, do_rot, signs_off; } wpc = {
                n_pairs, l->I, l->dn_rot ? 1u : 0u, l->dn_signs_off
            };
            const p36_gpu_tensor *wb[3] = { p36_vk_bcq.mid_buf, sgn, p36_vk_bcq.mid16_buf };
            uint32_t n_blk = n_pairs * (l->I >> 5u);
            ok = p36_vk_run_unlocked("bcq_wht32_ink_dn", &p36_vk_bcq.wht32, wb, &wpc, sizeof(wpc),
                                     (n_blk + 7u) >> 3u, 1u, 1u);
        }
        if (ok) {
            struct { uint32_t M, N, K, top_k; } dpc = { M, l->K, l->I, top_k };
            const p36_gpu_tensor *db[9] = {
                l->blob, l->et, p36_vk_bcq.sp_buf, p36_vk_bcq.tm_buf, p36_vk_bcq.thdr_buf,
                topk_wts, p36_vk_bcq.mid16_buf, p36_vk_bcq.dtmp_buf, p36_vk_bcq.cb_dn
            };
            p36_vk_prof_next_bytes = l->dn_bytes;
            ok = p36_vk_run_unlocked("bcq_ink_moe_dn_grp", &p36_vk_bcq.ink_moe_dn_grp, db, &dpc, sizeof(dpc),
                                     (l->K + 127u) >> 7u, max_tiles, 1u);
        }
        if (ok) {
            struct { uint32_t M, N, top_k, _pad; } rpc = { M, l->K, top_k, 0u };
            const p36_gpu_tensor *rb[2] = { p36_vk_bcq.dtmp_buf, out };
            ok = p36_vk_run_unlocked("bcq_moe_reduce", &p36_vk_bcq.moe_reduce, rb, &rpc, sizeof(rpc),
                                     (l->K + 255u) >> 8u, M, 1u);
        }
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }
    if (ok) {
        struct { uint32_t M, K, I, top_k; float situ_beta, inv_beta, situ_lb, inv_lb; } gpc = {
            M, l->K, l->I, top_k, situ_beta, 1.0f / situ_beta, situ_linear_beta, 1.0f / situ_linear_beta
        };
        const p36_gpu_tensor *gb[6] = {
            l->blob, l->et, topk_ids, p36_vk_bcq.x16_buf, p36_vk_bcq.mid_buf, p36_vk_bcq.cb_gu
        };
        p36_vk_prof_next_bytes = (uint64_t)M * top_k * (l->gu_bytes / 128u);
        ok = p36_vk_run_unlocked("bcq_ink_moe_gu", &p36_vk_bcq.ink_moe_gu, gb, &gpc, sizeof(gpc),
                                 (l->I + 31u) >> 5u, top_k, M);
    }
    if (ok) {
        struct { uint32_t M, K, do_rot, signs_off; } wpc = {
            M * top_k, l->I, l->dn_rot ? 1u : 0u, l->dn_signs_off
        };
        const p36_gpu_tensor *wb[3] = { p36_vk_bcq.mid_buf, sgn, p36_vk_bcq.mid16_buf };
        uint32_t n_blk = M * top_k * (l->I >> 5u);
        ok = p36_vk_run_unlocked("bcq_wht32_ink_dn", &p36_vk_bcq.wht32, wb, &wpc, sizeof(wpc),
                                 (n_blk + 7u) >> 3u, 1u, 1u);
    }
    if (ok) {
        ok = p36_vk_bcq_ensure_grp_scratch_unlocked(0u, 0u, (uint64_t)M * top_k * l->K * sizeof(float));
        if (ok) {
            struct { uint32_t M, N, K, top_k; } dpc = { M, l->K, l->I, top_k };
            const p36_gpu_tensor *db[7] = {
                l->blob, l->et, topk_ids, topk_wts, p36_vk_bcq.mid16_buf, p36_vk_bcq.dtmp_buf, p36_vk_bcq.cb_dn
            };
            p36_vk_prof_next_bytes = (uint64_t)M * top_k * (l->dn_bytes / 128u);
            ok = p36_vk_run_unlocked("bcq_ink_moe_dn_slot", &p36_vk_bcq.ink_moe_dn_slot, db, &dpc, sizeof(dpc),
                                     (l->K + 63u) >> 6u, M, top_k);
        }
        if (ok) {
            if (M == 1u && conv_map && conv_state && conv_res) {
                const uint64_t w_bytes = (uint64_t)l->K * 4u * sizeof(float);
                const unsigned char *w_src = p36_gpu_weight_bytes(conv_map, conv_map_size, conv_w_offset, w_bytes);
                p36_gpu_tensor *w_t = w_src ? p36_vk_weight_get_unlocked(w_src, w_bytes) : NULL;
                if (!w_t) {
                    ok = 0;
                } else {
                    struct { uint32_t N, top_k; float inv_scale; uint32_t _pad; } rcpc = {
                        l->K, top_k, conv_inv_scale, 0u
                    };
                    const p36_gpu_tensor *rb[5] = {
                        p36_vk_bcq.dtmp_buf, w_t, conv_state, conv_res, out
                    };
                    ok = p36_vk_run_unlocked("bcq_ink_moe_reduce_conv", &p36_vk_bcq.ink_moe_reduce_conv,
                                             rb, &rcpc, sizeof(rcpc), (l->K + 255u) >> 8u, 1u, 1u);
                }
            } else {
                struct { uint32_t M, N, top_k, _pad; } rpc = { M, l->K, top_k, 0u };
                const p36_gpu_tensor *rb[2] = { p36_vk_bcq.dtmp_buf, out };
                ok = p36_vk_run_unlocked("bcq_moe_reduce", &p36_vk_bcq.moe_reduce, rb, &rpc, sizeof(rpc),
                                         (l->K + 255u) >> 8u, M, 1u);
            }
        }
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_bcq_set_moe_signs(uint32_t layer, const uint32_t *words, uint32_t n_words) {
    if (layer >= P36_VK_BCQ_MAX_LAYERS || !words || !n_words) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready || !p36_vk_bcq.moe[layer].ready) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_tensor_free_unlocked(p36_vk_bcq.moe[layer].signs_buf);
    uint64_t bytes = (uint64_t)n_words * sizeof(uint32_t);
    p36_gpu_tensor *sb = p36_vk_bcq_arena_alloc_unlocked(bytes);
    int ok = sb != NULL;
    if (ok) p36_vk_bcq_copy_into_tensor_unlocked(sb, 0, words, bytes);
    p36_vk_bcq.moe[layer].signs_buf = sb;
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_bcq_register_flashhead(int32_t lm_dense_id, const uint32_t *perm, uint32_t V,
                                   const void *centroids_f16, uint32_t C, uint32_t K) {
    if (lm_dense_id < 0 || !perm || !centroids_f16 || !V || !C || C > 512u || (V % C) != 0u || !K) return 0;
    int32_t cent_id = p36_gpu_bcq_register_dense(centroids_f16, (uint64_t)C * K * sizeof(uint16_t),
                                                 16u, C, K, 0u, 0u, 1u, 0u, false);
    if (cent_id < 0) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready || (uint32_t)lm_dense_id >= p36_vk_bcq.n_dense) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_bcq_init_kernels_unlocked();
    p36_vk_bcq_dense_entry *d = &p36_vk_bcq.dense[lm_dense_id];
    if (d->N != V || d->K != K || d->codec_id != 8u) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_tensor_free_unlocked(d->perm_buf);
    d->perm_buf = p36_vk_bcq_arena_alloc_unlocked((uint64_t)V * sizeof(uint32_t));
    if (!d->perm_buf) {
        pthread_mutex_unlock(&p36_vk_mu);
        return 0;
    }
    p36_vk_bcq_copy_into_tensor_unlocked(d->perm_buf, 0, perm, (uint64_t)V * sizeof(uint32_t));
    d->ldy = V;

    const uint32_t B = V / C;
    const uint32_t gx = (B + 7u) >> 3u;
    const uint32_t max_p = 64u;
    p36_vk_tensor_free_unlocked(p36_vk_bcq.fh_scores);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.fh_topc);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.fh_part);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.fh_out4);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.fh_out_topk);
    p36_vk_tensor_free_unlocked(p36_vk_bcq.mg_attn_part);
    p36_vk_bcq.mg_attn_part = NULL; p36_vk_bcq.mg_attn_part_bytes = 0;
    p36_vk_bcq.fh_scores = p36_vk_tensor_alloc_kind_unlocked((uint64_t)C * sizeof(float), true, false);
    p36_vk_bcq.fh_topc   = p36_vk_tensor_alloc_kind_unlocked((uint64_t)max_p * sizeof(uint32_t), true, false);
    p36_vk_bcq.fh_part   = p36_vk_tensor_alloc_kind_unlocked((uint64_t)gx * max_p * 16u, true, false);
    p36_vk_bcq.fh_out4   = p36_vk_tensor_alloc_kind_unlocked(16u, true, true);
    p36_vk_bcq.fh_out_topk = p36_vk_tensor_alloc_kind_unlocked(
        (uint64_t)P36_GPU_FH_TOPK * (sizeof(int32_t) + sizeof(float)), true, true);
    int ok = p36_vk_bcq.fh_scores && p36_vk_bcq.fh_topc && p36_vk_bcq.fh_part &&
             p36_vk_bcq.fh_out4 && p36_vk_bcq.fh_out_topk;
    if (ok) {
        p36_vk_bcq.fh_lm_id = lm_dense_id;
        p36_vk_bcq.fh_cent_id = cent_id;
        p36_vk_bcq.fh_C = C;
        p36_vk_bcq.fh_B = B;
        p36_vk_bcq.fh_ready = true;
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_bcq_has_flashhead(void) {
    return p36_vk_bcq.fh_ready ? 1 : 0;
}

int p36_gpu_bcq_flashhead_top2(const p36_gpu_tensor *h, uint32_t top_p,
                               int32_t *out_top1, int32_t *out_top2, float *out_margin) {
    if (!h || !out_top1 || !p36_vk_bcq.fh_ready) return 0;
    if (top_p == 0u) top_p = 24u;
    if (top_p > 64u) top_p = 64u;
    if (top_p > p36_vk_bcq.fh_C) top_p = p36_vk_bcq.fh_C;
    if (!p36_gpu_bcq_dense_tensor(p36_vk_bcq.fh_scores, h, p36_vk_bcq.fh_cent_id, 1u)) return 0;

    pthread_mutex_lock(&p36_vk_mu);
    const p36_vk_bcq_dense_entry *d = &p36_vk_bcq.dense[p36_vk_bcq.fh_lm_id];
    const uint32_t gx = (p36_vk_bcq.fh_B + 7u) >> 3u;
    int ok = 1;
    {
        struct { uint32_t C, P; } tpc = { p36_vk_bcq.fh_C, top_p };
        const p36_gpu_tensor *tb[2] = { p36_vk_bcq.fh_scores, p36_vk_bcq.fh_topc };
        ok = p36_vk_run_unlocked("bcq_fh_topp", &p36_vk_bcq.fh_topp, tb, &tpc, sizeof(tpc), 1u, 1u, 1u);
    }
    if (ok) {
        struct { uint32_t base_w, N, K, sc_off_w, cluster_size, P, gx_tiles, _pad; } lpc = {
            0u, d->N, d->K, d->sc_off_w, p36_vk_bcq.fh_B, top_p, gx, 0u
        };
        const p36_gpu_tensor *lb[5] = { d->buf, h, p36_vk_bcq.fh_topc, d->perm_buf, p36_vk_bcq.fh_part };
        ok = p36_vk_run_unlocked("bcq_fh_lmhead", &p36_vk_bcq.fh_lmhead, lb, &lpc, sizeof(lpc),
                                 gx, top_p, 1u);
    }
    if (ok) {
        struct { uint32_t n_parts; } rpc = { gx * top_p };
        const p36_gpu_tensor *rb[2] = { p36_vk_bcq.fh_part, p36_vk_bcq.fh_out4 };
        ok = p36_vk_run_unlocked("bcq_fh_top2", &p36_vk_bcq.fh_top2, rb, &rpc, sizeof(rpc), 1u, 1u, 1u);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    if (!ok) return 0;

    uint32_t raw[4] = {0, 0, 0, 0};
    if (!p36_gpu_tensor_read(p36_vk_bcq.fh_out4, 0, raw, sizeof(raw))) return 0;
    *out_top1 = (int32_t)raw[0];
    if (out_top2) *out_top2 = (int32_t)raw[1];
    if (out_margin) {
        float v1 = 0.0f, v2 = 0.0f;
        memcpy(&v1, &raw[2], sizeof(float));
        memcpy(&v2, &raw[3], sizeof(float));
        *out_margin = (raw[1] != 0xFFFFFFFFu) ? (v1 - v2) : 0.0f;
    }
    return 1;
}

int p36_gpu_bcq_flashhead_topk(const p36_gpu_tensor *h, uint32_t top_p,
                               int32_t *out_ids, float *out_vals, uint32_t max_k) {
    if (!h || !out_ids || !out_vals || max_k == 0u || !p36_vk_bcq.fh_ready ||
        !p36_vk_bcq.fh_out_topk) return 0;
    if (top_p == 0u) top_p = 24u;
    if (top_p > 64u) top_p = 64u;
    if (top_p > p36_vk_bcq.fh_C) top_p = p36_vk_bcq.fh_C;
    if (!p36_gpu_bcq_dense_tensor(p36_vk_bcq.fh_scores, h, p36_vk_bcq.fh_cent_id, 1u)) return 0;

    pthread_mutex_lock(&p36_vk_mu);
    const p36_vk_bcq_dense_entry *d = &p36_vk_bcq.dense[p36_vk_bcq.fh_lm_id];
    const uint32_t gx = (p36_vk_bcq.fh_B + 7u) >> 3u;
    int ok = 1;
    {
        struct { uint32_t C, P; } tpc = { p36_vk_bcq.fh_C, top_p };
        const p36_gpu_tensor *tb[2] = { p36_vk_bcq.fh_scores, p36_vk_bcq.fh_topc };
        ok = p36_vk_run_unlocked("bcq_fh_topp", &p36_vk_bcq.fh_topp, tb, &tpc, sizeof(tpc), 1u, 1u, 1u);
    }
    if (ok) {
        struct { uint32_t base_w, N, K, sc_off_w, cluster_size, P, gx_tiles, _pad; } lpc = {
            0u, d->N, d->K, d->sc_off_w, p36_vk_bcq.fh_B, top_p, gx, 0u
        };
        const p36_gpu_tensor *lb[5] = { d->buf, h, p36_vk_bcq.fh_topc, d->perm_buf, p36_vk_bcq.fh_part };
        ok = p36_vk_run_unlocked("bcq_fh_lmhead", &p36_vk_bcq.fh_lmhead, lb, &lpc, sizeof(lpc),
                                 gx, top_p, 1u);
    }
    if (ok) {
        struct { uint32_t n_parts; } rpc = { gx * top_p };
        const p36_gpu_tensor *rb[2] = { p36_vk_bcq.fh_part, p36_vk_bcq.fh_out_topk };
        ok = p36_vk_run_unlocked("bcq_fh_topk", &p36_vk_bcq.fh_topk, rb, &rpc, sizeof(rpc), 1u, 1u, 1u);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    if (!ok) return 0;

    struct {
        int32_t ids[P36_GPU_FH_TOPK];
        float   vals[P36_GPU_FH_TOPK];
    } raw;
    if (!p36_gpu_tensor_read(p36_vk_bcq.fh_out_topk, 0, &raw, sizeof(raw))) return 0;
    uint32_t lim = max_k < P36_GPU_FH_TOPK ? max_k : P36_GPU_FH_TOPK;
    int n = 0;
    for (uint32_t i = 0; i < lim; i++) {
        if (raw.ids[i] < 0) break;
        out_ids[n] = raw.ids[i];
        out_vals[n] = raw.vals[i];
        n++;
    }
    return n;
}

/* ---- inspection for the pipeline-stage gate.  The arena is host-mapped (uploads are
 * plain memcpy into root->data), so contents are read on the host without a GPU copy. ---- */

static uint64_t p36_vk_bcq_hash_bytes(uint64_t h, const unsigned char *p, uint64_t n) {
    uint64_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        uint64_t w;
        memcpy(&w, p + i, 8u);
        h = (h ^ w) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 29;
    }
    for (; i < n; i++) h = (h ^ p[i]) * 0x100000001B3ull;
    return h ^ n;
}

static int p36_vk_bcq_hash_tensor_unlocked(const p36_gpu_tensor *t, uint64_t *h) {
    if (!t) return 1;
    uint64_t off = 0;
    p36_gpu_tensor *root = p36_gpu_tensor_root((p36_gpu_tensor *)t, &off);
#ifdef P36_HAVE_CUDA
    if (p36_cu_on()) {
        if (!root || !root->cuda_ptr) return 0;
        if (!t->bytes) { *h = p36_vk_bcq_hash_bytes(*h, NULL, 0); return 1; }
        unsigned char *buf = (unsigned char *)malloc((size_t)t->bytes);
        if (!buf) return 0;
        int ok = p36_cu_memcpy_d2h(buf, (const unsigned char *)root->cuda_ptr + off, t->bytes);
        if (ok) *h = p36_vk_bcq_hash_bytes(*h, buf, t->bytes);
        free(buf);
        return ok;
    }
#endif
    if (!root || !root->data) return 0;
    *h = p36_vk_bcq_hash_bytes(*h, root->data + off, t->bytes);
    return 1;
}

/* Allocated block bytes, used bytes (256-byte rounded allocations) and block count of the BCQ arena. */
int p36_gpu_bcq_arena_stats(uint64_t *alloc_bytes, uint64_t *used_bytes, uint32_t *blocks) {
    uint64_t a = 0, u = 0;
    uint32_t n = 0;
    pthread_mutex_lock(&p36_vk_mu);
    for (p36_vk_bcq_arena_block *b = p36_vk_bcq.arena; b; b = b->next) {
        a += b->base->alloc_bytes;
        u += b->used;
        n++;
    }
    pthread_mutex_unlock(&p36_vk_mu);
    if (alloc_bytes) *alloc_bytes = a;
    if (used_bytes) *used_bytes = u;
    if (blocks) *blocks = n;
    return 1;
}

/* Content hash of a registered dense tensor (weights + FlashHead permutation if any). */
int p36_gpu_bcq_dense_hash(int32_t id, uint64_t *hash, uint64_t *bytes) {
    int ok = 0;
    pthread_mutex_lock(&p36_vk_mu);
    if (id >= 0 && (uint32_t)id < p36_vk_bcq.n_dense && p36_vk_bcq.dense[id].buf) {
        const p36_vk_bcq_dense_entry *d = &p36_vk_bcq.dense[id];
        uint64_t h = 0xcbf29ce484222325ull ^ d->codec_id ^ ((uint64_t)d->N << 8) ^ ((uint64_t)d->K << 32);
        ok = p36_vk_bcq_hash_tensor_unlocked(d->buf, &h) && p36_vk_bcq_hash_tensor_unlocked(d->perm_buf, &h);
        if (hash) *hash = h;
        if (bytes) *bytes = d->buf->bytes + (d->perm_buf ? d->perm_buf->bytes : 0u);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

/* Content hash of a registered MoE layer (expert blob + expert table + own signs). 0 if not loaded. */
int p36_gpu_bcq_moe_hash(uint32_t layer, uint64_t *hash, uint64_t *bytes) {
    int ok = 0;
    pthread_mutex_lock(&p36_vk_mu);
    if (layer < P36_VK_BCQ_MAX_LAYERS && p36_vk_bcq.moe[layer].ready) {
        const p36_vk_bcq_moe_entry *m = &p36_vk_bcq.moe[layer];
        uint64_t h = 0xcbf29ce484222325ull ^ m->gu_signs_off ^ ((uint64_t)m->dn_signs_off << 32) ^
                     ((uint64_t)m->gu_rot << 1) ^ ((uint64_t)m->dn_rot << 2);
        ok = p36_vk_bcq_hash_tensor_unlocked(m->blob, &h) && p36_vk_bcq_hash_tensor_unlocked(m->et, &h) &&
             p36_vk_bcq_hash_tensor_unlocked(m->signs_buf, &h);
        if (hash) *hash = h;
        if (bytes) *bytes = m->blob->bytes + m->et->bytes + (m->signs_buf ? m->signs_buf->bytes : 0u);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

/* BCQ-native q8r / q6r vision matmuls: reuse the existing 128x64x32 LDS-tiled
 * f16vec2 GEMMs (bcq_dense_q8r_mm / bcq_dense_q6r_mm) directly on vision
 * weights with zero F16/Q8_0 expansion. */
static uint32_t p36_vk_bcq_gcd_u32(uint32_t a, uint32_t b) {
    while (b) { uint32_t t = a % b; a = b; b = t; }
    return a;
}

static int p36_gpu_vision_matmul_q8r_dispatch(p36_gpu_tensor *out,
                                              const p36_gpu_tensor *weights,
                                              uint64_t in_dim, uint64_t out_dim,
                                              const p36_gpu_tensor *x,
                                              uint64_t n_tok) {
    if (!out || !weights || !x || !in_dim || !out_dim || !n_tok ||
        (in_dim & 127u) != 0)
        return 0;
    uint64_t code_bytes = out_dim * in_dim;
    uint64_t scale_bytes = out_dim * (in_dim / 128u) * 2u;
    if (code_bytes + scale_bytes > weights->bytes) return 0;
    uint32_t sc_off_w = (uint32_t)(code_bytes >> 2u);
    uint32_t M = (uint32_t)n_tok;
    uint32_t N = (uint32_t)out_dim;
    uint32_t K = (uint32_t)in_dim;

    pthread_mutex_lock(&p36_vk_mu);
#ifdef P36_HAVE_CUDA
    if (p36_cu_on()) {
        p36_cu_dense_args a = {
            .w = p36_cu_ptr(weights), .cb = p36_cu_ptr(p36_vk_bcq.cb_gu), .signs = NULL,
            .perm = NULL, .act = NULL,
            .x = (const float *)p36_cu_ptr(x), .out = (float *)p36_cu_ptr(out),
            .codec = 8u, .N = N, .K = K, .M = M, .hi_off_w = 0u,
            .sc_off_w = sc_off_w, .lpr = 32u, .rotate = 0u, .signs_off = 0u,
            .ldy = N, .n_act = N, .x_cached = 0,
        };
        int ok = p36_cu_bcq_dense(&a) && p36_cu_mark_used(weights);
        if (ok) p36_cu_mark_written(out);
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }
#endif
    p36_vk_bcq_init_kernels_unlocked();
    const p36_gpu_tensor *db[3] = { weights, x, out };
    int ok = 0;
    if (M >= 16u && N >= 32u) {
        struct { uint32_t base_w, N, K, M, sc_off_w, lpr, flags; } dpc = {
            0u, N, K, M, sc_off_w, 32u, 0u
        };
        p36_vk_prof_next_bytes = code_bytes + scale_bytes;
        ok = p36_vk_run_unlocked("bcq_vision_q8r_mm", &p36_vk_bcq.dense_q8r_mm, db,
                                 &dpc, sizeof(dpc),
                                 (N + 127u) >> 7u, (M + 63u) >> 6u, 1u);
    } else {
        uint32_t bm = (M >= 16u) ? 16u : ((M >= 5u) ? 8u : ((M >= 3u) ? 4u : ((M == 2u) ? 2u : 1u)));
        p36_vk_kernel *k = (bm == 16u) ? &p36_vk_bcq.dense_q8r_f32_m16
                         : (bm == 8u)  ? &p36_vk_bcq.dense_q8r_f32_m8
                         : (bm == 4u)  ? &p36_vk_bcq.dense_q8r_f32_m4
                         : (bm == 2u)  ? &p36_vk_bcq.dense_q8r_f32_m2
                                       : &p36_vk_bcq.dense_q8r_f32;
        uint32_t lpr = (K >= 512u) ? 32u : ((K >= 256u) ? 16u : 8u);
        uint32_t rn = (bm == 4u) ? 4u : ((bm == 2u) ? 2u : 1u);
        uint32_t rows_per_wg = (256u / lpr) * rn;
        struct { uint32_t base_w, N, K, M, sc_off_w, lpr, flags; } dpc = {
            0u, N, K, M, sc_off_w, lpr, 0u
        };
        p36_vk_prof_next_bytes = code_bytes + scale_bytes;
        ok = p36_vk_run_unlocked("bcq_vision_q8r", k, db, &dpc, sizeof(dpc),
                                 (N + rows_per_wg - 1u) / rows_per_wg,
                                 (M + bm - 1u) / bm, 1u);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_vision_matmul_q8r_tensor(p36_gpu_tensor *out,
                                     const p36_gpu_tensor *weights,
                                     uint64_t in_dim, uint64_t out_dim,
                                     const p36_gpu_tensor *x,
                                     uint64_t n_tok) {
    return p36_gpu_vision_matmul_q8r_dispatch(out, weights, in_dim, out_dim, x, n_tok);
}

int p36_gpu_vision_matmul_q8r_mem(p36_gpu_tensor *out,
                                  const void *q8r_weights,
                                  uint64_t weight_bytes,
                                  uint64_t in_dim, uint64_t out_dim,
                                  const p36_gpu_tensor *x,
                                  uint64_t n_tok) {
    if (!out || !q8r_weights || !x || !in_dim || !out_dim || !n_tok ||
        (in_dim & 127u) != 0)
        return 0;
    uint64_t need = out_dim * in_dim + out_dim * (in_dim / 128u) * 2u;
    if (weight_bytes < need || !p36_vk_vision_weight_ensure(weight_bytes))
        return 0;
    unsigned char *dst = p36_gpu_tensor_contents_named(
        p36_vk_vision_weight, "submit_wait_vision_q8r_weight_reuse");
    if (!dst) return 0;
    memcpy(dst, q8r_weights, (size_t)weight_bytes);
    return p36_gpu_vision_matmul_q8r_dispatch(
        out, p36_vk_vision_weight, in_dim, out_dim, x, n_tok);
}

static int p36_gpu_vision_matmul_q6r_dispatch(p36_gpu_tensor *out,
                                              const p36_gpu_tensor *weights,
                                              uint64_t in_dim, uint64_t out_dim,
                                              const p36_gpu_tensor *x,
                                              uint64_t n_tok) {
    if (!out || !weights || !x || !in_dim || !out_dim || !n_tok ||
        (in_dim & 127u) != 0)
        return 0;
    uint32_t M = (uint32_t)n_tok;
    uint32_t N = (uint32_t)out_dim;
    uint32_t K = (uint32_t)in_dim;
    uint32_t nl = K >> 5u;
    uint32_t ng = K >> 7u;
    uint32_t lpr = p36_vk_bcq_gcd_u32(32u, nl);
    uint64_t code_bytes = (uint64_t)N * nl * 16u;
    uint64_t hi_bytes   = (uint64_t)N * nl * 8u;
    uint64_t sc_bytes   = (uint64_t)N * ng * 2u;
    if (code_bytes + hi_bytes + sc_bytes > weights->bytes) return 0;
    uint32_t hi_off_w = (uint32_t)(code_bytes >> 2u);
    uint32_t sc_off_w = (uint32_t)((code_bytes + hi_bytes) >> 2u);

    pthread_mutex_lock(&p36_vk_mu);
#ifdef P36_HAVE_CUDA
    if (p36_cu_on()) {
        p36_cu_dense_args a = {
            .w = p36_cu_ptr(weights), .cb = p36_cu_ptr(p36_vk_bcq.cb_gu), .signs = NULL,
            .perm = NULL, .act = NULL,
            .x = (const float *)p36_cu_ptr(x), .out = (float *)p36_cu_ptr(out),
            .codec = 7u, .N = N, .K = K, .M = M, .hi_off_w = hi_off_w,
            .sc_off_w = sc_off_w, .lpr = lpr, .rotate = 0u, .signs_off = 0u,
            .ldy = N, .n_act = N, .x_cached = 0,
        };
        int ok = p36_cu_bcq_dense(&a) && p36_cu_mark_used(weights);
        if (ok) p36_cu_mark_written(out);
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }
#endif
    p36_vk_bcq_init_kernels_unlocked();
    uint64_t x16_need = (uint64_t)M * K * sizeof(uint16_t);
    int ok = p36_vk_bcq_ensure_scratch_unlocked(x16_need, 0, 0) &&
             p36_vk_bcq_prep_x16_unlocked(x, M, K, 0u, 0u, "bcq_wht32");
    if (ok) {
        const p36_gpu_tensor *cb = p36_vk_bcq.cb_gu ? p36_vk_bcq.cb_gu : weights;
        struct { uint32_t base_w, N, K, M, hi_off_w, sc_off_w, lpr, flags; } dpc = {
            0u, N, K, M, hi_off_w, sc_off_w, lpr, 0u
        };
        const p36_gpu_tensor *db[4] = { weights, p36_vk_bcq.x16_buf, out, cb };
        p36_vk_prof_next_bytes = code_bytes + hi_bytes + sc_bytes;
        ok = p36_vk_run_unlocked("bcq_vision_q6r_mm", &p36_vk_bcq.dense_q6r_mm, db,
                                 &dpc, sizeof(dpc),
                                 (N + 127u) >> 7u, (M + 63u) >> 6u, 1u);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_vision_matmul_q6r_tensor(p36_gpu_tensor *out,
                                     const p36_gpu_tensor *weights,
                                     uint64_t in_dim, uint64_t out_dim,
                                     const p36_gpu_tensor *x,
                                     uint64_t n_tok) {
    return p36_gpu_vision_matmul_q6r_dispatch(out, weights, in_dim, out_dim, x, n_tok);
}

int p36_gpu_vision_matmul_q6r_mem(p36_gpu_tensor *out,
                                  const void *q6r_weights,
                                  uint64_t weight_bytes,
                                  uint64_t in_dim, uint64_t out_dim,
                                  const p36_gpu_tensor *x,
                                  uint64_t n_tok) {
    if (!out || !q6r_weights || !x || !in_dim || !out_dim || !n_tok ||
        (in_dim & 127u) != 0)
        return 0;
    uint32_t nl = (uint32_t)(in_dim >> 5u);
    uint32_t ng = (uint32_t)(in_dim >> 7u);
    uint64_t need = out_dim * nl * 24u + out_dim * ng * 2u;
    if (weight_bytes < need || !p36_vk_vision_weight_ensure(weight_bytes))
        return 0;
    unsigned char *dst = p36_gpu_tensor_contents_named(
        p36_vk_vision_weight, "submit_wait_vision_q6r_weight_reuse");
    if (!dst) return 0;
    memcpy(dst, q6r_weights, (size_t)weight_bytes);
    return p36_gpu_vision_matmul_q6r_dispatch(
        out, p36_vk_vision_weight, in_dim, out_dim, x, n_tok);
}


int p36_gpu_mg_qk_norm_rope_kv_tensor(p36_gpu_tensor *q, const p36_gpu_tensor *k_in,
                                      const p36_gpu_tensor *v_in, p36_gpu_tensor *k_cache,
                                      p36_gpu_tensor *v_cache, uint32_t pos0, uint32_t n_tok,
                                      uint32_t n_q, uint32_t n_kv, uint32_t win,
                                      float eps, float qk_scale, float rope_theta) {
    if (!q || !k_in || !v_in || !k_cache || !v_cache || n_tok == 0u) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready) { pthread_mutex_unlock(&p36_vk_mu); return 0; }
    p36_vk_bcq_init_kernels_unlocked();
    struct { uint32_t pos0, n_tok, n_q, n_kv, win; float eps, qk_scale, rope_theta; } pc = {
        pos0, n_tok, n_q, n_kv, win, eps, qk_scale, rope_theta
    };
    const p36_gpu_tensor *b[5] = { q, k_in, v_in, k_cache, v_cache };
    int ok = p36_vk_run_unlocked("bcq_mg_qk_norm_rope_kv", &p36_vk_bcq.mg_qk_norm_rope_kv,
                                 b, &pc, sizeof(pc), n_q + n_kv, n_tok, 1u);
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_mg_attn_tensor(p36_gpu_tensor *out, const p36_gpu_tensor *q,
                           const p36_gpu_tensor *k_cache, const p36_gpu_tensor *v_cache,
                           uint32_t pos0, uint32_t n_tok, uint32_t n_q, uint32_t n_kv,
                           uint32_t win, float scale) {
    if (!out || !q || !k_cache || !v_cache || n_tok == 0u || n_kv == 0u) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready) { pthread_mutex_unlock(&p36_vk_mu); return 0; }
    p36_vk_bcq_init_kernels_unlocked();

    const uint32_t max_pos = pos0 + n_tok - 1u;
    const uint32_t n_keys = (win > 0u && max_pos >= win) ? win : (max_pos + 1u);
    const uint64_t kv_bytes_est = (uint64_t)n_tok * n_keys * n_kv * 128u * 4u;

    /* Use split-K when n_tok == 1 and there are enough keys to parallelize across CUs/SMs. */
    if (n_tok == 1u && n_keys >= 128u) {
        uint32_t span_keys = (n_keys <= 1024u) ? 64u : ((n_keys <= 4096u) ? 128u : 256u);
        uint32_t n_spans = (n_keys + span_keys - 1u) / span_keys;
        if (n_spans > 64u) {
            n_spans = 64u;
            span_keys = (n_keys + n_spans - 1u) / n_spans;
        }
        const uint64_t need = (uint64_t)n_tok * n_q * n_spans * 33u * 16u;
        if (need > p36_vk_bcq.mg_attn_part_bytes) {
            if (p36_vk_bcq.mg_attn_part && !p36_vk_flush_reason_unlocked("mg_attn_part_grow")) {
                pthread_mutex_unlock(&p36_vk_mu);
                return 0;
            }
            p36_vk_tensor_free_unlocked(p36_vk_bcq.mg_attn_part);
            uint64_t alloc_sz = need < (2u << 20) ? (2u << 20) : need;
            p36_vk_bcq.mg_attn_part = !p36_vk.bc250
                ? p36_vk_tensor_alloc_dl_unlocked(alloc_sz)
                : p36_vk_tensor_alloc_kind_unlocked(alloc_sz, true, false);
            p36_vk_bcq.mg_attn_part_bytes = p36_vk_bcq.mg_attn_part ? alloc_sz : 0;
            if (!p36_vk_bcq.mg_attn_part) {
                pthread_mutex_unlock(&p36_vk_mu);
                return 0;
            }
        }
        struct { uint32_t pos0, n_tok, n_q, n_kv, win; float scale; uint32_t span_keys, n_spans; } pc = {
            pos0, n_tok, n_q, n_kv, win, scale, span_keys, n_spans
        };
        const p36_gpu_tensor *bs[4] = { q, k_cache, v_cache, p36_vk_bcq.mg_attn_part };
        p36_vk_prof_next_bytes = kv_bytes_est;
        int ok = p36_vk_run_unlocked("bcq_mg_attn_split", &p36_vk_bcq.mg_attn_split,
                                     bs, &pc, sizeof(pc), n_kv, n_tok, n_spans);
        if (ok) {
            struct { uint32_t n_q, n_tok, n_spans; } cpc = { n_q, n_tok, n_spans };
            const p36_gpu_tensor *bc[2] = { p36_vk_bcq.mg_attn_part, out };
            ok = p36_vk_run_unlocked("bcq_mg_attn_combine", &p36_vk_bcq.mg_attn_combine,
                                     bc, &cpc, sizeof(cpc), n_q, n_tok, 1u);
        }
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }

    struct { uint32_t pos0, n_tok, n_q, n_kv, win; float scale; uint32_t span_keys, n_spans; } pc = {
        pos0, n_tok, n_q, n_kv, win, scale, 0u, 1u
    };
    const p36_gpu_tensor *b[4] = { q, k_cache, v_cache, out };
    p36_vk_prof_next_bytes = kv_bytes_est;
    int ok = p36_vk_run_unlocked("bcq_mg_attn", &p36_vk_bcq.mg_attn,
                                 b, &pc, sizeof(pc), n_kv, n_tok, 1u);
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_mg_logit_post_tensor(p36_gpu_tensor *logits, uint32_t n, float mult, float softcap) {
    if (!logits || n == 0u) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready) { pthread_mutex_unlock(&p36_vk_mu); return 0; }
    p36_vk_bcq_init_kernels_unlocked();
    struct { uint32_t n; float mult, softcap; } pc = { n, mult, softcap };
    const p36_gpu_tensor *b[1] = { logits };
    int ok = p36_vk_run_unlocked("bcq_mg_logit_post", &p36_vk_bcq.mg_logit_post,
                                 b, &pc, sizeof(pc), (n + 255u) >> 8u, 1u, 1u);
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_bcq_rms_norm_rows_tensor(p36_gpu_tensor *out, const p36_gpu_tensor *x,
                                     const void *model_map, uint64_t model_size,
                                     uint64_t weight_offset, uint32_t has_weight,
                                     uint32_t n, uint32_t rows, float eps) {
    if (!out || !x || n == 0u || rows == 0u || (n & 3u) != 0u) return 0;
    const float *weight = NULL;
    if (has_weight) {
        weight = (const float *)p36_gpu_weight_bytes(model_map, model_size, weight_offset,
                                                     (uint64_t)n * sizeof(float));
        if (!weight) return 0;
    }
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready) { pthread_mutex_unlock(&p36_vk_mu); return 0; }
    p36_vk_bcq_init_kernels_unlocked();
    const p36_gpu_tensor *wt = x;
    if (has_weight) {
        wt = p36_vk_weight_get_unlocked(weight, (uint64_t)n * sizeof(float));
        if (!wt) { pthread_mutex_unlock(&p36_vk_mu); return 0; }
    }
    struct { uint32_t n, has_weight; float eps; } pc = { n, has_weight, eps };
    const p36_gpu_tensor *b[3] = { x, wt, out };
    p36_vk_prof_next_bytes = (uint64_t)rows * n * sizeof(float) * (has_weight ? 3u : 2u);
    int ok = p36_vk_run_unlocked("bcq_rms_norm", &p36_vk_bcq.bcq_rms_norm,
                                 b, &pc, sizeof(pc), rows, 1u, 1u);
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_mg_post_add_pre_norm_tensor(p36_gpu_tensor *h, p36_gpu_tensor *norm_out,
                                        const p36_gpu_tensor *proj_in,
                                        const void *model_map, uint64_t model_size,
                                        uint64_t w_post_off, uint64_t w_pre_off, uint32_t has_pre,
                                        uint32_t n, uint32_t rows, float post_eps, float pre_eps) {
    if (!h || !norm_out || !proj_in || n == 0u || rows == 0u || (n & 3u) != 0u) return 0;
    const float *wp = (const float *)p36_gpu_weight_bytes(model_map, model_size, w_post_off,
                                                         (uint64_t)n * sizeof(float));
    if (!wp) return 0;
    const float *wpre = NULL;
    if (has_pre) {
        wpre = (const float *)p36_gpu_weight_bytes(model_map, model_size, w_pre_off,
                                                   (uint64_t)n * sizeof(float));
        if (!wpre) return 0;
    }
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36_vk.ready) { pthread_mutex_unlock(&p36_vk_mu); return 0; }
    p36_vk_bcq_init_kernels_unlocked();
    const p36_gpu_tensor *wtp = p36_vk_weight_get_unlocked(wp, (uint64_t)n * sizeof(float));
    const p36_gpu_tensor *wtpre = has_pre ? p36_vk_weight_get_unlocked(wpre, (uint64_t)n * sizeof(float)) : wtp;
    if (!wtp || !wtpre) { pthread_mutex_unlock(&p36_vk_mu); return 0; }
    struct { uint32_t n, has_pre; float post_eps, pre_eps; } pc = { n, has_pre, post_eps, pre_eps };
    const p36_gpu_tensor *b[5] = { proj_in, wtp, h, wtpre, norm_out };
    p36_vk_prof_next_bytes = (uint64_t)rows * n * sizeof(float) * (has_pre ? 6u : 4u);
    int ok = p36_vk_run_unlocked("bcq_mg_post_add_pre_norm", &p36_vk_bcq.mg_post_add_pre_norm,
                                 b, &pc, sizeof(pc), rows, 1u, 1u);
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}
