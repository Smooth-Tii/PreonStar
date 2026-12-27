static p36_gpu_tensor *p36_vk_predequant_b16_unlocked(const p36_gpu_tensor *q8,
                                                      uint32_t n_tok,
                                                      uint32_t blocks) {
    const uint64_t total = (uint64_t)n_tok * blocks;
    const uint64_t bytes = total * 512u;
    uint64_t root_off = 0;
    p36_gpu_tensor *root = p36_gpu_tensor_root((p36_gpu_tensor *)q8, &root_off);
    if (root && p36_vk_b16_last.b16 &&
        p36_vk_b16_last.root == root && p36_vk_b16_last.root_off == root_off &&
        p36_vk_b16_last.write_gen == root->write_gen &&
        p36_vk_b16_last.n_tok == n_tok && p36_vk_b16_last.blocks == blocks) {
        return p36_vk_b16_last.b16;
    }
    p36_gpu_tensor *b16 = NULL;
    for (uint32_t k = 0; k < P36_VK_B16_RING; k++) {
        uint32_t i = (p36_vk_b16_next + 1u + k) % P36_VK_B16_RING;
        if (p36_vk_b16_ring[i].t && p36_vk_b16_ring[i].bytes == bytes &&
            p36_vk_b16_ring[i].t != p36_vk_b16_last.b16) {
            b16 = p36_vk_b16_ring[i].t;
            p36_vk_b16_next = i;
            break;
        }
    }
    if (!b16) {
        uint32_t i = (p36_vk_b16_next + 1u) % P36_VK_B16_RING;
        if (p36_vk_b16_ring[i].t == p36_vk_b16_last.b16 && p36_vk_b16_ring[i].t)
            i = (i + 1u) % P36_VK_B16_RING;
        if (p36_vk_b16_ring[i].t) p36_vk_tensor_release_unlocked(p36_vk_b16_ring[i].t);
        p36_vk_b16_ring[i].t = p36_vk_tensor_alloc_scratch_unlocked(bytes);
        p36_vk_b16_ring[i].bytes = p36_vk_b16_ring[i].t ? bytes : 0;
        b16 = p36_vk_b16_ring[i].t;
        p36_vk_b16_next = i;
        if (!b16) return NULL;
    }
    struct { uint32_t total_blocks; } push = { (uint32_t)total };
    const p36_gpu_tensor *bindings[2] = { q8, b16 };
    if (!p36_vk_run_unlocked("predequant_b16", &p36_vk.predequant_b16,
                             bindings, &push, sizeof(push),
                             (uint32_t)((total * 64u + 255u) / 256u), 1, 1)) {
        return NULL;
    }
    p36_vk_b16_last.root = root;
    p36_vk_b16_last.root_off = root_off;
    p36_vk_b16_last.write_gen = root ? root->write_gen : 0;
    p36_vk_b16_last.n_tok = n_tok;
    p36_vk_b16_last.blocks = blocks;
    p36_vk_b16_last.b16 = b16;
    return b16;
}

static int p36_vk_matmul_kquant_mmq_unlocked(p36_gpu_tensor *out,
                                             const p36_gpu_tensor *weights,
                                             const p36_gpu_tensor *q8,
                                             uint32_t type,
                                             uint32_t out_dim,
                                             uint32_t n_tok,
                                             uint32_t blocks,
                                             float scale) {
    p36_vk_kernel *kernel = NULL;
    bool fast = p36_vk_use_mmq_fast();
    if (type == P36_VK_TENSOR_Q5_K) kernel = fast ? &p36_vk.matmul_q5k_mmq_fast : &p36_vk.matmul_q5k_mmq;
    else if (type == P36_VK_TENSOR_Q6_K) kernel = fast ? &p36_vk.matmul_q6k_mmq_fast : &p36_vk.matmul_q6k_mmq;
    else return 0;
    struct {
        uint32_t out_dim;
        uint32_t n_tok;
        uint32_t blocks;
        float scale;
    } push = { out_dim, n_tok, blocks, scale };
    const p36_gpu_tensor *bindings[3] = { weights, q8, out };
    return p36_vk_run_unlocked("dense_kquant_mmq",
                               kernel,
                               bindings,
                               &push,
                               sizeof(push),
                               (out_dim + 7u) / 8u,
                               (n_tok + 3u) / 4u,
                               1);
}

/* Q4_K decode row-packing by shape: large out_dim (>= 4096) or
 * short K (<= 512 with out_dim >= 2048) saturates all 40 CUs at 4
 * rows/WG and saves ~5.6% by sharing q8 reads across 4 rows;
 * smaller out_dim (32, 512, or 2048 with K >= 2048) needs 1 row/WG
 * to keep the CUs full.  Same per-row lane order (bit-identical).
 * P36_VK_Q4K_DECODE_ROWS=1 or =4 forces a fixed row count. */
static uint32_t p36_vk_q4k_decode_rows(uint64_t in_dim, uint64_t out_dim) {
    static int q4_rows_env = -1;
    if (q4_rows_env < 0) {
        const char *e = getenv("P36_VK_Q4K_DECODE_ROWS");
        q4_rows_env = (e && e[0] == '4') ? 4 : (e && e[0] == '1') ? 1 : 0;
    }
    if (q4_rows_env > 0) return (uint32_t)q4_rows_env;
    return (out_dim >= 4096u || (out_dim >= 2048u && in_dim <= 512u) ||
            ((in_dim == 2304u || out_dim == 2304u) && out_dim >= 1024u)) ? 4u : 1u;
}

int p36_gpu_matmul_k_quant_q8_scaled_tensor(p36_gpu_tensor *out,
                                            const void *model_map,
                                            uint64_t model_size,
                                            uint64_t weight_offset,
                                            uint32_t weight_type,
                                            uint64_t in_dim,
                                            uint64_t out_dim,
                                            const p36_gpu_tensor *q8,
                                            uint64_t n_tok,
                                            float scale) {
    if (in_dim == 0 || (in_dim % 256u) != 0) return 0;
    if (in_dim > UINT32_MAX || out_dim > UINT32_MAX || n_tok > UINT32_MAX) return 0;
    const uint64_t block_bytes = p36_vk_kquant_row_bytes(weight_type);
    if (block_bytes == 0) return 0;
    const uint64_t blocks = in_dim / P36_VK_QK_K;
    const uint64_t row_bytes = blocks * block_bytes;
    if (row_bytes == 0 || row_bytes > UINT32_MAX) return 0;

    uint64_t out_bytes = 0;
    uint64_t q8_bytes = 0;
    uint64_t weight_bytes = 0;
    if (!p36_u64_mul_ok(n_tok, out_dim, &out_bytes) || !p36_u64_mul_ok(out_bytes, sizeof(float), &out_bytes)) return 0;
    if (!p36_u64_mul_ok(n_tok, blocks, &q8_bytes) || !p36_u64_mul_ok(q8_bytes, sizeof(p36_vk_block_q8_K), &q8_bytes)) return 0;
    if (!p36_u64_mul_ok(row_bytes, out_dim, &weight_bytes)) return 0;
    if (!p36_gpu_tensor_range_ok(out, 0, out_bytes) || !p36_gpu_tensor_range_ok(q8, 0, q8_bytes)) return 0;

    const unsigned char *source = p36_gpu_weight_bytes(model_map, model_size, weight_offset, weight_bytes);
    if (!source) return 0;

    /* Named for the dense-model launch scripts that first exercised it, but
     * the kernel itself only reads this one tensor's own dims/type/scale --
     * nothing here depends on the rest of the model being dense.  MoE models
     * carry K-quant non-expert tensors too (e.g. attn_qkv/output.weight on
     * Qwen3.8-35B-A3B-IQ2_M), and those hit the AVX2-style 8x8 generic
     * matmul_kquant fallback below unconditionally because this gate was
     * never widened past p36_gpu_dense_model. */
    if (!p36_gpu_quality && n_tok == 1u &&
        p36_vk_env_default_on("P36_VK_DENSE_KQUANT_DECODE")) {
        pthread_mutex_lock(&p36_vk_mu);
        p36_gpu_tensor *weights = p36_vk_weight_get_unlocked(source, weight_bytes);
        int ok = weights != NULL;
        if (ok) {
            struct {
                uint32_t in_dim;
                uint32_t out_dim;
                uint32_t n_tok;
                uint32_t blocks;
                uint32_t row_bytes;
                uint32_t type;
                float scale;
            } push = {
                (uint32_t)in_dim, (uint32_t)out_dim, 1u,
                (uint32_t)blocks, (uint32_t)row_bytes, weight_type, scale,
            };
            const p36_gpu_tensor *bindings[3] = { weights, q8, out };
            const char *op = weight_type == P36_VK_TENSOR_Q2_K ? "dense_q2k_decode" :
                             (weight_type == P36_VK_TENSOR_Q3_K ? "dense_q3k_decode" :
                             (weight_type == P36_VK_TENSOR_Q4_K ? "dense_q4k_decode" :
                             (weight_type == P36_VK_TENSOR_Q5_K ? "dense_q5k_decode" :
                                                                 "dense_q6k_decode")));
            op = p36_vk_prof_iq3_shape(
                weight_type, 1u, (uint32_t)in_dim, (uint32_t)out_dim, op);
            bool q4_full = weight_type == P36_VK_TENSOR_Q4_K &&
                           out_dim % 4u == 0u;
            bool q5_full = weight_type == P36_VK_TENSOR_Q5_K &&
                           out_dim % 4u == 0u;
            bool q3_full = weight_type == P36_VK_TENSOR_Q3_K &&
                           out_dim % 4u == 0u &&
                           p36_vk_env_default_on("P36_VK_DENSE_Q3K_DECODE");
            bool q2_full = weight_type == P36_VK_TENSOR_Q2_K &&
                           out_dim % 4u == 0u &&
                           p36_vk_env_default_on("P36_VK_DENSE_Q2K_DECODE");
            bool q6_opt = weight_type == P36_VK_TENSOR_Q6_K &&
                          p36_vk_env_default_on("P36_VK_DENSE_Q6K_DECODE");
            const bool kq_fast = p36_vk_env_on("P36_VK_DENSE_KQ_FAST");
            const bool q5_fast = weight_type == P36_VK_TENSOR_Q5_K &&
                                 (kq_fast || p36_vk_env_on("P36_VK_DENSE_Q5K_FAST"));
            const bool q6_fast = q6_opt &&
                                 (kq_fast || p36_vk_env_on("P36_VK_DENSE_Q6K_FAST"));
            const uint32_t q5_fast_rows =
                (out_dim >= 1024u && out_dim % 4u == 0u) ? 4u : 1u;
            const uint32_t q6_fast_rows =
                (out_dim > 512u && out_dim % 4u == 0u) ? 4u : 1u;
            const uint32_t rows =
                q4_full ? p36_vk_q4k_decode_rows(in_dim, out_dim) :
                q5_fast ? q5_fast_rows :
                q6_fast ? q6_fast_rows : 4u;
            p36_vk_kernel *kernel =
                q4_full ? (rows == 1u ? &p36_vk.dense_q4k_decode_r1
                                      : &p36_vk.dense_q4k_decode) :
                q5_fast ? (rows == 1u ? &p36_vk.dense_q5k_decode_fast_r1
                                      : &p36_vk.dense_q5k_decode_fast) :
                q5_full ? &p36_vk.dense_q5k_decode :
                q3_full ? &p36_vk.dense_q3k_decode :
                q2_full ? &p36_vk.dense_q2k_decode :
                q6_fast ? (rows == 1u ? &p36_vk.dense_q6k_decode_fast_r1
                                      : &p36_vk.dense_q6k_decode_fast) :
                q6_opt  ? &p36_vk.dense_q6k_decode :
                          &p36_vk.dense_kquant_decode;
            ok = p36_vk_run_unlocked(op, kernel,
                                     bindings, &push, sizeof(push),
                                     ((uint32_t)out_dim + rows - 1u) / rows, 1, 1);
        }
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }

    /* Small multi-row verify on the K-quant trunk: stream each weight block
     * once and broadcast it over up to four activation rows, instead of paying
     * the 128-row MMQ tile for a 2..4 token verifier. */
#ifndef P36_VK_KQUANT_ROWS
#define P36_VK_KQUANT_ROWS 4u
#endif
    bool kquant_rows = weight_type == P36_VK_TENSOR_Q3_K ||
                       weight_type == P36_VK_TENSOR_Q4_K ||
                       weight_type == P36_VK_TENSOR_Q5_K ||
                       weight_type == P36_VK_TENSOR_Q6_K;
    if (!p36_gpu_quality && kquant_rows && n_tok > 1u &&
        n_tok <= p36_vk_rows_max() &&
        out_dim % P36_VK_KQUANT_ROWS == 0u &&
        p36_vk_env_default_on("P36_VK_DENSE_KQUANT_ROWS")) {
        pthread_mutex_lock(&p36_vk_mu);
        p36_gpu_tensor *weights = p36_vk_weight_get_unlocked(source, weight_bytes);
        int ok = weights != NULL;
        if (ok) {
            struct {
                uint32_t in_dim;
                uint32_t out_dim;
                uint32_t n_tok;
                uint32_t blocks;
                uint32_t row_bytes;
                uint32_t type;
                float scale;
            } push = {
                (uint32_t)in_dim, (uint32_t)out_dim, (uint32_t)n_tok,
                (uint32_t)blocks, (uint32_t)row_bytes, weight_type, scale,
            };
            const p36_gpu_tensor *bindings[3] = { weights, q8, out };
            const char *op =
                weight_type == P36_VK_TENSOR_Q3_K ? "dense_q3k_rows" :
                weight_type == P36_VK_TENSOR_Q4_K ? "dense_q4k_rows" :
                weight_type == P36_VK_TENSOR_Q5_K ? "dense_q5k_rows" :
                                                    "dense_q6k_rows";
            /* The 4-row build computes all four token slots whatever n_tok
             * is, so a 2-row verify (the usual MTP draft-1 cycle) paid for
             * four; the 2- and 3-row builds do only the live rows, same math. */
            bool two = n_tok == 2u;
            bool three = n_tok == 3u;
            uint32_t gy = two || three ? 1u : ((uint32_t)n_tok + 3u) / 4u;
            p36_vk_kernel *kernel =
                weight_type == P36_VK_TENSOR_Q3_K ? (two ? &p36_vk.dense_q3k_rows2 : three ? &p36_vk.dense_q3k_rows3 : &p36_vk.dense_q3k_rows) :
                weight_type == P36_VK_TENSOR_Q4_K ? (two ? &p36_vk.dense_q4k_rows2 : three ? &p36_vk.dense_q4k_rows3 : &p36_vk.dense_q4k_rows) :
                weight_type == P36_VK_TENSOR_Q5_K ? (two ? &p36_vk.dense_q5k_rows2 : three ? &p36_vk.dense_q5k_rows3 : &p36_vk.dense_q5k_rows) :
                                                    (two ? &p36_vk.dense_q6k_rows2 : three ? &p36_vk.dense_q6k_rows3 : &p36_vk.dense_q6k_rows);
            ok = p36_vk_run_unlocked(op, kernel, bindings, &push, sizeof(push),
                                     ((uint32_t)out_dim + P36_VK_KQUANT_ROWS - 1u) /
                                         P36_VK_KQUANT_ROWS, gy, 1);
        }
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }

    /* Same widening as the decode branch above: prefill-side K-quant trunk
     * tensors are just as generic on a MoE model. */
    if (!p36_gpu_quality && n_tok > 1u &&
        p36_vk.have_f16 && p36_vk.subgroup_size_control &&
        p36_vk_env_default_on("P36_VK_DENSE_KQUANT_MMQ")) {
        pthread_mutex_lock(&p36_vk_mu);
        p36_gpu_tensor *weights = p36_vk_weight_get_unlocked(source, weight_bytes);
        int ok = weights != NULL;
        if (ok) {
            struct {
                uint32_t in_dim;
                uint32_t out_dim;
                uint32_t n_tok;
                uint32_t blocks;
                uint32_t row_bytes;
                uint32_t type;
                float scale;
            } push = {
                (uint32_t)in_dim, (uint32_t)out_dim, (uint32_t)n_tok,
                (uint32_t)blocks, (uint32_t)row_bytes, weight_type, scale,
            };
            p36_gpu_tensor *b16 = p36_vk_predequant_b16_unlocked(
                q8, (uint32_t)n_tok, (uint32_t)blocks);
            const p36_gpu_tensor *bindings[4] = { weights, q8, out, b16 };
            /* One pipeline, branch on push-constant type: label the profiler
             * row by type so per-arm changes are not lost in the shared row. */
            const char *mmq_op =
                weight_type == P36_VK_TENSOR_Q2_K ? "dense_kquant_mmq_q2k" :
                weight_type == P36_VK_TENSOR_Q3_K ? "dense_kquant_mmq_q3k" :
                weight_type == P36_VK_TENSOR_Q4_K ? "dense_kquant_mmq_q4k" :
                weight_type == P36_VK_TENSOR_Q5_K ? "dense_kquant_mmq_q5k" :
                weight_type == P36_VK_TENSOR_Q6_K ? "dense_kquant_mmq_q6k" :
                                                    "dense_kquant_mmq";
            const char *op = p36_vk_prof_iq3_shape(
                weight_type, (uint32_t)n_tok, (uint32_t)in_dim,
                (uint32_t)out_dim, mmq_op);
            p36_vk_kernel *mmq_kernel =
                (weight_type == P36_VK_TENSOR_Q4_K &&
                 p36_vk_env_default_on("P36_VK_DENSE_Q4K_MMQ"))
                    ? &p36_vk.dense_q4k_mmq :
                (weight_type == P36_VK_TENSOR_Q5_K &&
                 p36_vk_env_default_on("P36_VK_DENSE_Q5K_MMQ"))
                    ? &p36_vk.dense_q5k_mmq :
                (weight_type == P36_VK_TENSOR_Q6_K &&
                 p36_vk_env_default_on("P36_VK_DENSE_Q6K_MMQ"))
                    ? &p36_vk.dense_q6k_mmq
                    : &p36_vk.dense_kquant_mmq;
            ok = b16 != NULL &&
                 p36_vk_run_unlocked(op, mmq_kernel,
                                     bindings, &push, sizeof(push),
                                     ((uint32_t)out_dim + 63u) / 64u,
                                     ((uint32_t)n_tok + 127u) / 128u, 1);
        }
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }

    if (!p36_gpu_quality && p36_vk_use_mmq() &&
        (weight_type == P36_VK_TENSOR_Q5_K || weight_type == P36_VK_TENSOR_Q6_K) &&
        (n_tok % 4u) == 0u && n_tok >= 4u) {
        pthread_mutex_lock(&p36_vk_mu);
        p36_gpu_tensor *packed = p36_vk_packed_weight_get_unlocked(source, weight_bytes, weight_type,
                                                                   (uint32_t)in_dim, (uint32_t)out_dim);
        int ok = packed && p36_vk_matmul_kquant_mmq_unlocked(out, packed, q8, (uint32_t)weight_type,
                                                             (uint32_t)out_dim, (uint32_t)n_tok,
                                                             (uint32_t)blocks, scale);
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }

    pthread_mutex_lock(&p36_vk_mu);
    p36_gpu_tensor *weights = p36_vk_weight_get_unlocked(source, weight_bytes);
    int ok = weights != NULL;

    if (ok) {
        struct {
            uint32_t in_dim;
            uint32_t out_dim;
            uint32_t n_tok;
            uint32_t blocks;
            uint32_t row_bytes;
            uint32_t type;
            float scale;
        } mpush = {
            (uint32_t)in_dim,
            (uint32_t)out_dim,
            (uint32_t)n_tok,
            (uint32_t)blocks,
            (uint32_t)row_bytes,
            weight_type,
            scale,
        };
        const p36_gpu_tensor *mbindings[3] = { weights, q8, out };
        /* 8 rows x 8 AVX2 lanes per workgroup. */
        ok = p36_vk_run_unlocked("dense_kquant",
                                 &p36_vk.matmul_kquant,
                                 mbindings,
                                 &mpush,
                                 sizeof(mpush),
                                 ((uint32_t)out_dim + 7u) / 8u,
                                 ((uint32_t)n_tok + P36_VK_MATMUL_TOK_TILE - 1u) / P36_VK_MATMUL_TOK_TILE,
                                 1);
    }

    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

/* Optional f16 activations for the dense K-quant prefill MMQ.
 * The MMQ kernels read the activation only from the f16 panel (binding 3). The
 * default panel is f16(d * q) of a Q8_K quantization (256-value blocks), whose
 * error on heavy-tailed activations (block max/rms ~9, e.g. the Qwen3-Next
 * style ssm_out input) is about 2e-2 rel L2 at the GEMM output.
 * P36_VK_KQ_F16ACT=1 builds the panel as f16(x) straight from the f32
 * activation (about 5e-4 per value), as upstream CUDA does for batched
 * quantized GEMMs (dequantized f16 weights x f16 activations). Same kernels,
 * same tile order: only the panel contents change. Default off: the Q8_K
 * panel, unchanged. f16 overflows above 65504, so enable it only for models
 * whose GEMM inputs are normed activations. A ring of panels plus a one-entry
 * cache (keyed on the input's write_gen) lets several GEMMs on one input share
 * one conversion, as p36_vk_b16_last does for the Q8_K panel. */
static int p36_vk_kq_f16act_mode = -1;
static bool p36_vk_kq_f16act_on(void) {
    if (p36_vk_kq_f16act_mode < 0) {
        const char *v = getenv("P36_VK_KQ_F16ACT");
        p36_vk_kq_f16act_mode = (v && v[0] && v[0] != '0') ? 1 : 0;   /* default off */
    }
    return p36_vk_kq_f16act_mode != 0;
}
static p36_vk_kernel p36_vk_f16act_cvt;
static bool p36_vk_f16act_cvt_set;
enum { P36_VK_F16ACT_RING = 4 };
static struct { p36_gpu_tensor *t; uint64_t bytes; } p36_vk_f16act_ring[P36_VK_F16ACT_RING];
static uint32_t p36_vk_f16act_next;
static struct {
    const p36_gpu_tensor *root;
    uint64_t root_off;
    uint64_t write_gen;
    uint64_t floats;
    p36_gpu_tensor *panel;
} p36_vk_f16act_last;

static void p36_vk_f16act_ring_destroy_unlocked(bool with_kernel) {
    for (uint32_t i = 0; i < P36_VK_F16ACT_RING; i++) {
        if (p36_vk_f16act_ring[i].t) p36_vk_tensor_release_unlocked(p36_vk_f16act_ring[i].t);
        p36_vk_f16act_ring[i].t = NULL;
        p36_vk_f16act_ring[i].bytes = 0;
    }
    memset(&p36_vk_f16act_last, 0, sizeof(p36_vk_f16act_last));
    p36_vk_f16act_next = 0;
    if (with_kernel && p36_vk_f16act_cvt_set) {
        p36_vk_kernel_destroy(&p36_vk_f16act_cvt);
        p36_vk_f16act_cvt_set = false;
    }
}

static p36_gpu_tensor *p36_vk_f16act_panel_unlocked(const p36_gpu_tensor *x, uint64_t floats) {
    uint64_t root_off = 0;
    p36_gpu_tensor *root = p36_gpu_tensor_root((p36_gpu_tensor *)x, &root_off);
    if (root && p36_vk_f16act_last.panel && p36_vk_f16act_last.root == root &&
        p36_vk_f16act_last.root_off == root_off && p36_vk_f16act_last.write_gen == root->write_gen &&
        p36_vk_f16act_last.floats == floats) {
        return p36_vk_f16act_last.panel;
    }
    if ((floats % 4u) != 0u || floats / 4u > UINT32_MAX) return NULL;
    const uint64_t bytes = floats * 2u;
    uint32_t i = (p36_vk_f16act_next + 1u) % P36_VK_F16ACT_RING;
    if (p36_vk_f16act_ring[i].t == p36_vk_f16act_last.panel && p36_vk_f16act_ring[i].t)
        i = (i + 1u) % P36_VK_F16ACT_RING;
    if (!p36_vk_f16act_ring[i].t || p36_vk_f16act_ring[i].bytes < bytes) {
        if (p36_vk_f16act_ring[i].t) p36_vk_tensor_release_unlocked(p36_vk_f16act_ring[i].t);
        p36_vk_f16act_ring[i].t = p36_vk_tensor_alloc_scratch_unlocked(bytes);
        p36_vk_f16act_ring[i].bytes = p36_vk_f16act_ring[i].t ? bytes : 0;
        if (!p36_vk_f16act_ring[i].t) return NULL;
    }
    p36_vk_f16act_next = i;
    if (!p36_vk_f16act_cvt_set) {
        /* the plain f16vec4(vec4) conversion shader (built for Inkling, model independent) */
        p36_vk_f16act_cvt = P36_VK_KERNEL("vulkan/inkling2_f32_to_f16.spv", 2, 4, 1u << 1);
        p36_vk_f16act_cvt_set = true;
    }
    const uint32_t n4 = (uint32_t)(floats / 4u);
    const p36_gpu_tensor *bindings[2] = { x, p36_vk_f16act_ring[i].t };
    if (!p36_vk_run_unlocked("kq_f16act_cvt", &p36_vk_f16act_cvt, bindings, &n4, sizeof(n4),
                             (n4 + 255u) / 256u, 1, 1)) {
        return NULL;
    }
    p36_vk_f16act_last.root = root;
    p36_vk_f16act_last.root_off = root_off;
    p36_vk_f16act_last.write_gen = root ? root->write_gen : 0;
    p36_vk_f16act_last.floats = floats;
    p36_vk_f16act_last.panel = p36_vk_f16act_ring[i].t;
    return p36_vk_f16act_ring[i].t;
}

/* True when p36_gpu_matmul_k_quant_scaled_tensor would take the f16-activation MMQ for this call.
 * Callers that hold a pre-quantized Q8_K input (p36_gpu_tensor_matmul_q8_or_float_scaled) use it
 * to pass the f32 activation instead (for example a shared-expert gate/up). */
int p36_gpu_kq_f16act_applies(uint32_t weight_type, uint64_t in_dim, uint64_t out_dim, uint64_t n_tok) {
    if (!p36_vk_kq_f16act_on() || p36_gpu_quality || n_tok <= 1u || in_dim == 0 || (in_dim % 256u) != 0)
        return 0;
    if (weight_type != P36_VK_TENSOR_Q2_K && weight_type != P36_VK_TENSOR_Q3_K && weight_type != P36_VK_TENSOR_Q4_K &&
        weight_type != P36_VK_TENSOR_Q5_K && weight_type != P36_VK_TENSOR_Q6_K) return 0;
    const bool kquant_rows = weight_type != P36_VK_TENSOR_Q2_K;
    if (kquant_rows && n_tok <= p36_vk_rows_max() && out_dim % P36_VK_KQUANT_ROWS == 0u &&
        p36_vk_env_default_on("P36_VK_DENSE_KQUANT_ROWS")) return 0;
    return p36_vk.have_f16 && p36_vk.subgroup_size_control && p36_vk_env_default_on("P36_VK_DENSE_KQUANT_MMQ");
}

/* Returns 1 done, 0 failed, -1 not applicable (the caller takes the Q8_K path). */
static int p36_vk_matmul_kquant_f16act(p36_gpu_tensor *out, const void *model_map, uint64_t model_size,
                                       uint64_t weight_offset, uint32_t weight_type, uint64_t in_dim,
                                       uint64_t out_dim, const p36_gpu_tensor *x, uint64_t n_tok, float scale) {
    if (!p36_vk_kq_f16act_on() || p36_gpu_quality || n_tok <= 1u) return -1;
    if (in_dim == 0 || (in_dim % 256u) != 0 || in_dim > UINT32_MAX || out_dim > UINT32_MAX || n_tok > UINT32_MAX)
        return -1;
    /* only where the Q8_K call would take the MMQ branch (same gates, same order) */
    const bool kquant_rows = weight_type == P36_VK_TENSOR_Q3_K || weight_type == P36_VK_TENSOR_Q4_K ||
                             weight_type == P36_VK_TENSOR_Q5_K || weight_type == P36_VK_TENSOR_Q6_K;
    if (kquant_rows && n_tok <= p36_vk_rows_max() && out_dim % P36_VK_KQUANT_ROWS == 0u &&
        p36_vk_env_default_on("P36_VK_DENSE_KQUANT_ROWS")) return -1;
    if (!p36_vk.have_f16 || !p36_vk.subgroup_size_control || !p36_vk_env_default_on("P36_VK_DENSE_KQUANT_MMQ"))
        return -1;
    const uint64_t block_bytes = p36_vk_kquant_row_bytes(weight_type);
    if (block_bytes == 0) return -1;
    const uint64_t blocks = in_dim / P36_VK_QK_K;
    const uint64_t row_bytes = blocks * block_bytes;
    uint64_t weight_bytes = 0, out_bytes = 0;
    if (row_bytes == 0 || row_bytes > UINT32_MAX || !p36_u64_mul_ok(row_bytes, out_dim, &weight_bytes)) return -1;
    if (!p36_u64_mul_ok(n_tok, out_dim, &out_bytes) || !p36_u64_mul_ok(out_bytes, sizeof(float), &out_bytes)) return -1;
    if (!p36_gpu_tensor_range_ok(out, 0, out_bytes) ||
        !p36_gpu_tensor_range_ok(x, 0, n_tok * in_dim * sizeof(float))) return -1;
    const unsigned char *source = p36_gpu_weight_bytes(model_map, model_size, weight_offset, weight_bytes);
    if (!source) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    p36_gpu_tensor *weights = p36_vk_weight_get_unlocked(source, weight_bytes);
    p36_gpu_tensor *panel = weights ? p36_vk_f16act_panel_unlocked(x, n_tok * in_dim) : NULL;
    int ok = panel != NULL;
    if (ok) {
        struct {
            uint32_t in_dim, out_dim, n_tok, blocks, row_bytes, type;
            float scale;
        } push = { (uint32_t)in_dim, (uint32_t)out_dim, (uint32_t)n_tok, (uint32_t)blocks,
                   (uint32_t)row_bytes, weight_type, scale };
        /* binding 1 (Q8_K) is declared but not read by the MMQ kernels: bind the panel there too */
        const p36_gpu_tensor *bindings[4] = { weights, panel, out, panel };
        const char *op =
            weight_type == P36_VK_TENSOR_Q2_K ? "dense_kquant_mmq_q2k_f16act" :
            weight_type == P36_VK_TENSOR_Q3_K ? "dense_kquant_mmq_q3k_f16act" :
            weight_type == P36_VK_TENSOR_Q4_K ? "dense_kquant_mmq_q4k_f16act" :
            weight_type == P36_VK_TENSOR_Q5_K ? "dense_kquant_mmq_q5k_f16act" :
            weight_type == P36_VK_TENSOR_Q6_K ? "dense_kquant_mmq_q6k_f16act" : "dense_kquant_mmq_f16act";
        /* the same kernel choice as the Q8_K MMQ branch above */
        p36_vk_kernel *k =
            (weight_type == P36_VK_TENSOR_Q6_K && p36_vk_env_default_on("P36_VK_DENSE_Q6K_MMQ"))
                ? &p36_vk.dense_q6k_mmq
                : &p36_vk.dense_kquant_mmq;
        ok = p36_vk_run_unlocked(op, k, bindings, &push, sizeof(push),
                                 ((uint32_t)out_dim + 63u) / 64u, ((uint32_t)n_tok + 127u) / 128u, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok ? 1 : 0;
}

/* Optional f16 activations for the one-token K-quant decode GEMV
 * (P36_VK_DECODE_F16ACT=1, default off). The dense_*_decode_f16act builds
 * read binding 1 as a packed f16 copy of the f32 activation instead of its
 * Q8_K quantization (one 8-bit scale per 256 values), and use the same
 * kernel choice and row packing as the Q8_K decode branch of
 * p36_gpu_matmul_k_quant_q8_scaled_tensor. The f16 copy comes from the
 * same cached panel ring as the prefill path, so projections that read one
 * normed activation share one conversion. Q2_K and Q3_K take the generic
 * build (the specialised q2k/q3k decode kernels have no f16 variant). */
int p36_gpu_matmul_k_quant_f16act_scaled_tensor(p36_gpu_tensor *out,
                                                const void *model_map,
                                                uint64_t model_size,
                                                uint64_t weight_offset,
                                                uint32_t weight_type,
                                                uint64_t in_dim,
                                                uint64_t out_dim,
                                                const p36_gpu_tensor *x,
                                                float scale) {
    if (in_dim == 0 || (in_dim % 256u) != 0) return 0;
    if (in_dim > UINT32_MAX || out_dim > UINT32_MAX) return 0;
    const uint64_t block_bytes = p36_vk_kquant_row_bytes(weight_type);
    if (block_bytes == 0) return 0;
    const uint64_t blocks = in_dim / P36_VK_QK_K;
    const uint64_t row_bytes = blocks * block_bytes;
    if (row_bytes == 0 || row_bytes > UINT32_MAX) return 0;

    uint64_t out_bytes = 0, x_bytes = 0, weight_bytes = 0;
    if (!p36_u64_mul_ok(out_dim, sizeof(float), &out_bytes)) return 0;
    if (!p36_u64_mul_ok(in_dim, sizeof(float), &x_bytes)) return 0;
    if (!p36_u64_mul_ok(row_bytes, out_dim, &weight_bytes)) return 0;
    if (!p36_gpu_tensor_range_ok(out, 0, out_bytes) || !p36_gpu_tensor_range_ok(x, 0, x_bytes)) return 0;

    const unsigned char *source = p36_gpu_weight_bytes(model_map, model_size, weight_offset, weight_bytes);
    if (!source) return 0;

    pthread_mutex_lock(&p36_vk_mu);
    p36_gpu_tensor *weights = p36_vk_weight_get_unlocked(source, weight_bytes);
    p36_gpu_tensor *xf16 = weights ? p36_vk_f16act_panel_unlocked(x, in_dim) : NULL;
    int ok = weights != NULL && xf16 != NULL;
    if (ok) {
        struct {
            uint32_t in_dim;
            uint32_t out_dim;
            uint32_t n_tok;
            uint32_t blocks;
            uint32_t row_bytes;
            uint32_t type;
            float scale;
        } push = {
            (uint32_t)in_dim, (uint32_t)out_dim, 1u,
            (uint32_t)blocks, (uint32_t)row_bytes, weight_type, scale,
        };
        const p36_gpu_tensor *bindings[3] = { weights, xf16, out };
        const char *op = weight_type == P36_VK_TENSOR_Q2_K ? "dense_q2k_decode_f16act" :
                         (weight_type == P36_VK_TENSOR_Q3_K ? "dense_q3k_decode_f16act" :
                         (weight_type == P36_VK_TENSOR_Q4_K ? "dense_q4k_decode_f16act" :
                         (weight_type == P36_VK_TENSOR_Q5_K ? "dense_q5k_decode_f16act" :
                                                              "dense_q6k_decode_f16act")));
        const bool q4_full = weight_type == P36_VK_TENSOR_Q4_K && out_dim % 4u == 0u;
        const bool q5_full = weight_type == P36_VK_TENSOR_Q5_K && out_dim % 4u == 0u;
        const bool q6_opt = weight_type == P36_VK_TENSOR_Q6_K &&
                            p36_vk_env_default_on("P36_VK_DENSE_Q6K_DECODE");
        const uint32_t rows = q4_full ? p36_vk_q4k_decode_rows(in_dim, out_dim) : 4u;
        p36_vk_kernel *kernel = q4_full ? (rows == 1u ? &p36_vk.dense_q4k_decode_r1_f16act
                                                      : &p36_vk.dense_q4k_decode_f16act) :
                               q5_full ? &p36_vk.dense_q5k_decode_f16act :
                               q6_opt  ? &p36_vk.dense_q6k_decode_f16act :
                                         &p36_vk.dense_kquant_decode_f16act;
        ok = p36_vk_run_unlocked(op, kernel,
                                 bindings, &push, sizeof(push),
                                 ((uint32_t)out_dim + rows - 1u) / rows, 1, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

/* P36_VK_DECODE_F16ACT=1 (default off): see p36_gpu_matmul_k_quant_f16act_scaled_tensor. */
int p36_gpu_decode_f16act_enabled(void) {
    static int mode = -1;
    if (mode < 0)
        mode = p36_vk_env_on("P36_VK_DECODE_F16ACT") &&
               p36_vk_env_default_on("P36_VK_DENSE_KQUANT_DECODE");
    return mode;
}

int p36_gpu_matmul_k_quant_scaled_tensor(p36_gpu_tensor *out,
                                         const void *model_map,
                                         uint64_t model_size,
                                         uint64_t weight_offset,
                                         uint32_t weight_type,
                                         uint64_t in_dim,
                                         uint64_t out_dim,
                                         const p36_gpu_tensor *x,
                                         uint64_t n_tok,
                                         float scale) {
    {
        int r = p36_vk_matmul_kquant_f16act(out, model_map, model_size, weight_offset, weight_type,
                                            in_dim, out_dim, x, n_tok, scale);
        if (r >= 0) return r;
    }
    if (!p36_gpu_quality && n_tok == 1u && p36_gpu_decode_f16act_enabled()) {
        return p36_gpu_matmul_k_quant_f16act_scaled_tensor(
            out, model_map, model_size, weight_offset,
            weight_type, in_dim, out_dim, x, scale);
    }
    p36_gpu_tensor *q8 = p36_vk_quantize_q8_k_alloc_tensor(x, in_dim, n_tok);
    if (!q8) return 0;
    int ok = p36_gpu_matmul_k_quant_q8_scaled_tensor(out, model_map, model_size, weight_offset,
                                                     weight_type, in_dim, out_dim, q8, n_tok, scale);
    p36_gpu_tensor_free(q8);
    return ok;
}

int p36_gpu_matmul_k_quant_tensor(p36_gpu_tensor *out,
                                  const void *model_map,
                                  uint64_t model_size,
                                  uint64_t weight_offset,
                                  uint32_t weight_type,
                                  uint64_t in_dim,
                                  uint64_t out_dim,
                                  const p36_gpu_tensor *x,
                                  uint64_t n_tok) {
    return p36_gpu_matmul_k_quant_scaled_tensor(out, model_map, model_size, weight_offset,
                                                weight_type, in_dim, out_dim, x, n_tok, 1.0f);
}

/* Row-wise RMS norm on the host, the exact float-accumulation numerics of
 * p36_ref_rms_norm() (the mode the CPU parity gates were tuned for): scalar
 * square sum, 1/sqrtf scale, optional f32 weight. */
static void p36_vk_rms_norm_row(float *dst, const float *src, const float *weight, uint32_t n, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; i++) ss += src[i] * src[i];
    {
        float scale = 1.0f / sqrtf(ss / (float)n + eps);
        for (uint32_t i = 0; i < n; i++) {
            float v = src[i] * scale;
            dst[i] = weight ? v * weight[i] : v;
        }
    }
}

/* Fixed-size clone of the CPU engine's 128-wide norm: gcc compiles that
 * constant-size copy to an 8-lane ymm square-sum reduced in hsum pair
 * order; the explicit lanes reproduce those roundings exactly. */
static void p36_vk_rms_norm_row_128(float *dst, const float *src, const float *weight, float eps) {
    float lanes[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    float ss;
    for (uint32_t i = 0; i < 128u; i += 8u) {
        for (uint32_t k = 0; k < 8u; k++) lanes[k] += src[i + k] * src[i + k];
    }
    ss = ((lanes[0] + lanes[4]) + (lanes[2] + lanes[6]))
       + ((lanes[1] + lanes[5]) + (lanes[3] + lanes[7]));
    {
        float scale = 1.0f / sqrtf(ss / 128.0f + eps);
        for (uint32_t i = 0; i < 128u; i++) {
            float v = src[i] * scale;
            dst[i] = weight ? v * weight[i] : v;
        }
    }
}

typedef struct {
    float *out;
    const float *x;
    const float *weight;
    uint32_t n;
    float eps;
} p36_vk_rms_norm_ctx;

static void p36_vk_rms_norm_rows(void *opaque, uint64_t row0, uint64_t row1) {
    p36_vk_rms_norm_ctx *ctx = (p36_vk_rms_norm_ctx *)opaque;

    for (uint64_t r = row0; r < row1; r++) {
        if (ctx->n == 128u) p36_vk_rms_norm_row_128(ctx->out + r * 128u, ctx->x + r * 128u, ctx->weight, ctx->eps);
        else p36_vk_rms_norm_row(ctx->out + r * ctx->n, ctx->x + r * ctx->n, ctx->weight, ctx->n, ctx->eps);
    }
}

static int p36_vk_rms_norm_tensor(p36_gpu_tensor *out,
                                  const p36_gpu_tensor *x,
                                  const float *weight,
                                  uint32_t n,
                                  uint32_t rows,
                                  float eps) {
    if (n == 0 || rows == 0) return 0;
    uint64_t elems = 0;
    uint64_t bytes = 0;
    if (!p36_u64_mul_ok(n, rows, &elems) || !p36_u64_mul_ok(elems, sizeof(float), &bytes)) return 0;
    if (!p36_gpu_tensor_range_ok(out, 0, bytes) || !p36_gpu_tensor_range_ok(x, 0, bytes)) return 0;
#ifdef P36_HAVE_CUDA
    if (p36_cu_on()) {
        pthread_mutex_lock(&p36_vk_mu);
        p36_gpu_tensor *wt = weight ? p36_vk_weight_get_unlocked(weight, (uint64_t)n * sizeof(float)) : NULL;
        int ok = (!weight || wt != NULL) &&
                 p36_cu_rms_norm((float *)p36_cu_ptr(out), (const float *)p36_cu_ptr(x),
                                 wt ? (const float *)p36_cu_ptr(wt) : NULL, n, rows, eps);
        if (ok) p36_cu_mark_written(out);
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }
#endif

    /* Fast mode always norms on GPU: with f32-B dense matvecs the host no
     * longer reads activations afterwards, so a host norm here would be the
     * only remaining decode flush cause. */
    if (!p36_gpu_quality && p36_vk_use_gpu_rms()) {
        struct {
            uint32_t n;
            uint32_t has_weight;
            float eps;
        } push = { n, weight ? 1u : 0u, eps };
        pthread_mutex_lock(&p36_vk_mu);
        p36_gpu_tensor *wt = weight ? p36_vk_weight_get_unlocked(weight, (uint64_t)n * sizeof(float)) : (p36_gpu_tensor *)x;
        int ok = wt != NULL;
        if (ok) {
            const p36_gpu_tensor *bindings[3] = { x, wt, out };
            ok = p36_vk_run_unlocked("norm", &p36_vk.rms_norm, bindings, &push, sizeof(push), rows, 1, 1);
        }
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }

    p36_vk_rms_norm_ctx ctx;
    const float *xp = p36_vk_tensor_contents_labeled((p36_gpu_tensor *)x, "submit_wait_rms_norm_x");
    float *op = p36_vk_tensor_contents_labeled(out, "submit_wait_rms_norm_out");
    if (!xp || !op) return 0;
    ctx.out = op;
    ctx.x = xp;
    ctx.weight = weight;
    ctx.n = n;
    ctx.eps = eps;
    if (elems >= 8192u) p36_gpu_parallel_for_rows(rows, 2, p36_vk_rms_norm_rows, &ctx);
    else p36_vk_rms_norm_rows(&ctx, 0, rows);
    return 1;
}

int p36_gpu_rms_norm_plain_rows_tensor(p36_gpu_tensor *out,
                                       const p36_gpu_tensor *x,
                                       uint32_t n,
                                       uint32_t rows,
                                       float eps) {
    return p36_vk_rms_norm_tensor(out, x, NULL, n, rows, eps);
}

int p36_gpu_rms_norm_weight_rows_tensor(p36_gpu_tensor *out,
                                         const p36_gpu_tensor *x,
                                         const void *model_map,
                                        uint64_t model_size,
                                        uint64_t weight_offset,
                                        uint32_t n,
                                        uint32_t rows,
                                        float eps) {
    const float *weight = (const float *)p36_gpu_weight_bytes(model_map, model_size, weight_offset,
                                                              (uint64_t)n * sizeof(float));
    if (!weight) return 0;
    return p36_vk_rms_norm_tensor(out, x, weight, n, rows, eps);
}

/* SwiGLU on the host: p36_siluf()'s exact x / (1 + expf(-x)) with the same
 * scalar libm expf the CPU engine calls. */
typedef struct {
    float *out;
    const float *gate;
    const float *up;
    float clamp;
    float weight;
} p36_vk_swiglu_ctx;

static void p36_vk_swiglu_rows(void *opaque, uint64_t row0, uint64_t row1) {
    p36_vk_swiglu_ctx *ctx = (p36_vk_swiglu_ctx *)opaque;

    for (uint64_t i = row0; i < row1; i++) {
        float g = ctx->gate[i];
        float u = ctx->up[i];
        if (ctx->clamp > 1.0e-6f) {
            if (g > ctx->clamp) g = ctx->clamp;
            if (u > ctx->clamp) u = ctx->clamp;
            if (u < -ctx->clamp) u = -ctx->clamp;
        }
        ctx->out[i] = g / (1.0f + expf(-g)) * u * ctx->weight;
    }
}

int p36_gpu_swiglu_tensor(p36_gpu_tensor *out,
                          const p36_gpu_tensor *gate,
                          const p36_gpu_tensor *up,
                          uint32_t n,
                          float clamp,
                          float weight) {
    const uint64_t bytes = (uint64_t)n * sizeof(float);
    if (n == 0) return 0;
    if (!p36_gpu_tensor_range_ok(out, 0, bytes) ||
        !p36_gpu_tensor_range_ok(gate, 0, bytes) ||
        !p36_gpu_tensor_range_ok(up, 0, bytes)) {
        return 0;
    }
#ifdef P36_HAVE_CUDA
    if (p36_cu_on()) {
        pthread_mutex_lock(&p36_vk_mu);
        int ok = p36_cu_swiglu((float *)p36_cu_ptr(out), (const float *)p36_cu_ptr(gate),
                               (const float *)p36_cu_ptr(up), n, clamp, weight);
        if (ok) p36_cu_mark_written(out);
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }
#endif

    if (!p36_gpu_quality && p36_vk_use_gpu_swiglu()) {
        struct {
            uint32_t n;
            float clamp;
            float weight;
        } push = { n, clamp, weight };
        const p36_gpu_tensor *bindings[3] = { gate, up, out };
        pthread_mutex_lock(&p36_vk_mu);
        int ok = p36_vk_run_unlocked("swiglu", &p36_vk.swiglu, bindings, &push, sizeof(push), (n + 255u) / 256u, 1, 1);
        pthread_mutex_unlock(&p36_vk_mu);
        return ok;
    }

    p36_vk_swiglu_ctx ctx;
    const float *gp = p36_vk_tensor_contents_labeled((p36_gpu_tensor *)gate, "submit_wait_swiglu_gate");
    const float *upp = p36_vk_tensor_contents_labeled((p36_gpu_tensor *)up, "submit_wait_swiglu_up");
    float *op = p36_vk_tensor_contents_labeled(out, "submit_wait_swiglu_out");
    if (!gp || !upp || !op) return 0;

    ctx.out = op;
    ctx.gate = gp;
    ctx.up = upp;
    ctx.clamp = clamp;
    ctx.weight = weight;
    if (n >= 16384u) p36_gpu_parallel_for_rows(n, 1024, p36_vk_swiglu_rows, &ctx);
    else p36_vk_swiglu_rows(&ctx, 0, n);
    return 1;
}

int p36_gpu_swiglu_q8_k_tensor(p36_gpu_tensor *out,
                                p36_gpu_tensor *q8,
                                const p36_gpu_tensor *gate,
                                const p36_gpu_tensor *up,
                                uint32_t in_dim,
                                uint32_t n_tok,
                                float clamp,
                                float weight) {
    if (p36_gpu_quality || !p36_vk_env_default_on("P36_VK_SWIGLU_Q8") ||
        !in_dim || (in_dim & 255u) || !n_tok) return 0;
    uint64_t elems = (uint64_t)in_dim * n_tok;
    uint64_t bytes = elems * sizeof(float);
    uint32_t blocks = in_dim / 256u;
    uint64_t q8_bytes = (uint64_t)n_tok * blocks * sizeof(p36_vk_block_q8_K);
    if (!p36_gpu_tensor_range_ok(out, 0, bytes) ||
        !p36_gpu_tensor_range_ok(gate, 0, bytes) ||
        !p36_gpu_tensor_range_ok(up, 0, bytes) ||
        !p36_gpu_tensor_range_ok(q8, 0, q8_bytes)) return 0;
    struct {
        uint32_t in_dim;
        uint32_t blocks;
        uint32_t n_tok;
        float clamp;
        float weight;
    } push = { in_dim, blocks, n_tok, clamp, weight };
    const p36_gpu_tensor *bindings[4] = { gate, up, out, q8 };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk_run_unlocked("swiglu_q8_k", &p36_vk.swiglu_q8_k,
                                 bindings, &push, sizeof(push),
                                 blocks, n_tok, 1);
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_ffn_tail_tensor(p36_gpu_tensor *out,
                            const p36_gpu_tensor *shared,
                            const p36_gpu_tensor *scalar,
                            uint32_t out_dim,
                            uint32_t n_tok) {
    if (out_dim == 0 || n_tok == 0) return 0;
    if (!p36_gpu_tensor_range_ok(out, 0, (uint64_t)out_dim * n_tok * sizeof(float)) ||
        !p36_gpu_tensor_range_ok(shared, 0, (uint64_t)out_dim * n_tok * sizeof(float)) ||
        !p36_gpu_tensor_range_ok(scalar, 0, (uint64_t)n_tok * sizeof(float))) {
        return 0;
    }
    if (p36_gpu_quality || !p36_vk_use_gpu_ffn_tail()) {
        const float *sp = p36_vk_tensor_contents_labeled((p36_gpu_tensor *)shared, "submit_wait_ffn_tail_shared");
        const float *gp = p36_vk_tensor_contents_labeled((p36_gpu_tensor *)scalar, "submit_wait_ffn_tail_scalar");
        float *op = p36_vk_tensor_contents_labeled(out, "submit_wait_ffn_tail_out");
        if (!sp || !gp || !op) return 0;
        for (uint32_t t = 0; t < n_tok; t++) {
            float g = p36_vk_sigmoid_stable(gp[t]);
            if (!isfinite(g)) return 0;
            for (uint32_t j = 0; j < out_dim; j++) {
                uint64_t idx = (uint64_t)t * out_dim + j;
                op[idx] = fmaf(sp[idx], g, op[idx]);
            }
        }
        return 1;
    }
    struct {
        uint32_t out_dim;
        uint32_t n_tok;
    } push = { out_dim, n_tok };
    const p36_gpu_tensor *bindings[3] = { out, shared, scalar };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk_run_unlocked("moe_tail", &p36_vk.ffn_tail, bindings, &push, sizeof(push), (out_dim + 255u) / 256u, n_tok, 1);
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_fwht_tensor(p36_gpu_tensor *dst,
                        const p36_gpu_tensor *src,
                        uint32_t width,
                        uint32_t n_rows,
                        float scale) {
    uint64_t elems = 0;
    uint64_t act_bytes = 0;
    if (!dst || !src || width == 0 || n_rows == 0) return 0;
    if ((width % 1024u) != 0 || width > UINT32_MAX) return 0;
    if (!p36_u64_mul_ok(width, n_rows, &elems) ||
        !p36_u64_mul_ok(elems, sizeof(float), &act_bytes)) {
        return 0;
    }
    if (!p36_gpu_tensor_range_ok(src, 0, act_bytes) ||
        !p36_gpu_tensor_range_ok(dst, 0, act_bytes)) {
        return 0;
    }
    struct {
        uint32_t width;
        float    scale;
    } push = { width, scale };
    const p36_gpu_tensor *bindings[2] = { src, dst };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk_run_unlocked("fwht", &p36_vk.fwht, bindings, &push, sizeof(push),
                                 width / 1024u, n_rows, 1);
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_signs_mul_tensor(p36_gpu_tensor *dst,
                             const p36_gpu_tensor *src,
                             const p36_gpu_tensor *signs,
                             uint32_t width,
                             uint32_t n_rows,
                             uint32_t sign_offset,
                             uint32_t total_signs) {
    uint64_t elems = 0;
    uint64_t act_bytes = 0;
    uint64_t sign_bytes = 0;
    if (!dst || !src || !signs || width == 0 || n_rows == 0) return 0;
    if (!p36_u64_mul_ok(width, n_rows, &elems) ||
        !p36_u64_mul_ok(elems, sizeof(float), &act_bytes) ||
        !p36_u64_mul_ok(total_signs, sizeof(float), &sign_bytes)) {
        return 0;
    }
    if (sign_offset > total_signs || (uint64_t)sign_offset + width > total_signs) return 0;
    if (!p36_gpu_tensor_range_ok(src, 0, act_bytes) ||
        !p36_gpu_tensor_range_ok(dst, 0, act_bytes) ||
        !p36_gpu_tensor_range_ok(signs, 0, sign_bytes)) {
        return 0;
    }
    struct {
        uint32_t width;
        uint32_t sign_offset;
    } push = { width, sign_offset };
    const p36_gpu_tensor *bindings[3] = { src, signs, dst };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk_run_unlocked("signs_mul", &p36_vk.signs_mul, bindings, &push,
                                 sizeof(push), (width + 255u) / 256u, n_rows, 1);
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

