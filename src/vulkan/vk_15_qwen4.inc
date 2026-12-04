/* =========================================================================
 * Qwen4-35B-A3B (qwen4exp) Vulkan kernels and dispatch wrappers.
 *
 * qwen4exp is the qwen35moe trunk (GatedDeltaNet + gated full attention +
 * 256-expert MoE) with two additions handled here:
 *   - hyper-connections: the residual is 4 parallel streams [n_tok][4][2048];
 *     each block reads a gated mean of the normalised streams and its output
 *     is scattered back into every stream with a learned per-stream weight;
 *   - PLE: on layer 1, a hashed n-gram embedding is gated against the
 *     residual and passed through a dilated causal conv whose 9-row history
 *     is per-session state.
 * The matvecs between these steps use the existing Q8_0 / BF16 kernels.
 * ========================================================================= */

#define P36_QWEN4_EMBD   2048u
#define P36_QWEN4_HC     4u
#define P36_QWEN4_HC_DIM (P36_QWEN4_HC * P36_QWEN4_EMBD)
#define P36_QWEN4_PLE_DIL  3u                       /* conv dilation = n-gram size */
#define P36_QWEN4_PLE_HIST (3u * P36_QWEN4_PLE_DIL) /* (kernel 4 - 1) * dilation */

static p36_vk_kernel p36_vk_q4_hc_norm;
static p36_vk_kernel p36_vk_q4_hc_lo;
static p36_vk_kernel p36_vk_q4_hc_mean;
static p36_vk_kernel p36_vk_q4_hc_combine;
static p36_vk_kernel p36_vk_q4_hc_combine_norm;
static p36_vk_kernel p36_vk_q4_hc_inject;
static p36_vk_kernel p36_vk_q4_sigmoid_mul;
static p36_vk_kernel p36_vk_q4_ple_gate;
static p36_vk_kernel p36_vk_q4_ple_conv;
static bool p36_vk_q4_kernels_inited = false;

static void p36_vk_qwen4_init_kernels_unlocked(void) {
    if (p36_vk_q4_kernels_inited) return;
    p36_vk_q4_hc_norm     = P36_VK_KERNEL("vulkan/qwen4_hc_norm.spv", 3, 8, 1u << 2);
    p36_vk_q4_hc_lo       = P36_VK_KERNEL("vulkan/qwen4_hc_lo.spv", 3, 8, (1u << 1) | (1u << 2));
    p36_vk_q4_hc_mean     = P36_VK_KERNEL("vulkan/qwen4_hc_mean.spv", 3, 4, 1u << 2);
    p36_vk_q4_hc_combine  = P36_VK_KERNEL("vulkan/qwen4_hc_combine.spv", 3, 8, 1u << 0);
    p36_vk_q4_hc_combine_norm = P36_VK_KERNEL("vulkan/qwen4_hc_combine_norm.spv", 5, 12,
                                              (1u << 0) | (1u << 4));
    p36_vk_q4_hc_inject  = P36_VK_KERNEL("vulkan/qwen4_hc_inject.spv", 3, 8, 1u << 2);
    p36_vk_q4_sigmoid_mul = P36_VK_KERNEL("vulkan/qwen4_sigmoid_mul.spv", 3, 4, 1u << 2);
    p36_vk_q4_ple_gate    = P36_VK_KERNEL("vulkan/qwen4_ple_gate.spv", 8, 12, (1u << 6) | (1u << 7));
    p36_vk_q4_ple_conv    = P36_VK_KERNEL("vulkan/qwen4_ple_conv.spv", 4, 12, 1u << 3);
    p36_vk_q4_kernels_inited = true;
}

static void p36_vk_qwen4_cleanup_unlocked(void) {
    if (!p36_vk_q4_kernels_inited) return;
    p36_vk_kernel_destroy(&p36_vk_q4_hc_norm);
    p36_vk_kernel_destroy(&p36_vk_q4_hc_lo);
    p36_vk_kernel_destroy(&p36_vk_q4_hc_mean);
    p36_vk_kernel_destroy(&p36_vk_q4_hc_combine);
    p36_vk_kernel_destroy(&p36_vk_q4_hc_combine_norm);
    p36_vk_kernel_destroy(&p36_vk_q4_hc_inject);
    p36_vk_kernel_destroy(&p36_vk_q4_sigmoid_mul);
    p36_vk_kernel_destroy(&p36_vk_q4_ple_gate);
    p36_vk_kernel_destroy(&p36_vk_q4_ple_conv);
    p36_vk_q4_kernels_inited = false;
}

void p36_gpu_set_recurrent_gate_sigmoid(int on) {
    pthread_mutex_lock(&p36_vk_mu);
    p36_vk_gate_sigmoid = on != 0;
    pthread_mutex_unlock(&p36_vk_mu);
}

/* Bind a small f32/bf16 weight that lives in the model mmap. */
static p36_gpu_tensor *p36_vk_q4_weight_unlocked(const void *map, uint64_t size,
                                                 uint64_t off, uint64_t bytes) {
    const void *w = p36_gpu_weight_bytes(map, size, off, bytes);
    return w ? p36_vk_weight_get_unlocked(w, bytes) : NULL;
}

static int p36_vk_q4_ready_unlocked(void) {
    if (!p36_vk.ready) return 0;
    p36_vk_qwen4_init_kernels_unlocked();
    return 1;
}

int p36_gpu_qwen4_hc_norm_tensor(p36_gpu_tensor *out, const p36_gpu_tensor *x,
                                 const void *model_map, uint64_t model_size,
                                 uint64_t gamma_offset, uint32_t n_tok, float eps) {
    uint64_t bytes = (uint64_t)n_tok * P36_QWEN4_HC_DIM * sizeof(float);
    if (!n_tok || !p36_gpu_tensor_range_ok(out, 0, bytes) || !p36_gpu_tensor_range_ok(x, 0, bytes)) return 0;
    struct { uint32_t n_tok; float eps; } pc = { n_tok, eps };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk_q4_ready_unlocked();
    p36_gpu_tensor *g = ok ? p36_vk_q4_weight_unlocked(model_map, model_size, gamma_offset,
                                                       P36_QWEN4_HC_DIM * sizeof(float)) : NULL;
    ok = g != NULL;
    if (ok) {
        const p36_gpu_tensor *b[3] = { x, g, out };
        ok = p36_vk_run_unlocked("qwen4_hc_norm", &p36_vk_q4_hc_norm, b, &pc, sizeof(pc),
                                 P36_QWEN4_HC, n_tok, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

/* inject may be NULL only for the output head mixer (ld == 256). */
int p36_gpu_qwen4_hc_lo_tensor(p36_gpu_tensor *lo, p36_gpu_tensor *inject,
                               const p36_gpu_tensor *li, uint32_t ld, uint32_t n_tok) {
    if (!n_tok || (ld != 256u && ld != 260u) || (ld == 260u && !inject)) return 0;
    if (!p36_gpu_tensor_range_ok(li, 0, (uint64_t)n_tok * ld * sizeof(float)) ||
        !p36_gpu_tensor_range_ok(lo, 0, (uint64_t)n_tok * 256u * sizeof(float)) ||
        (inject && !p36_gpu_tensor_range_ok(inject, 0, (uint64_t)n_tok * 4u * sizeof(float)))) return 0;
    struct { uint32_t ld, n_tok; } pc = { ld, n_tok };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk_q4_ready_unlocked();
    if (ok) {
        /* with no inject the shader never writes binding 2, so lo stands in */
        const p36_gpu_tensor *b[3] = { li, lo, inject ? inject : lo };
        ok = p36_vk_run_unlocked("qwen4_hc_lo", &p36_vk_q4_hc_lo, b, &pc, sizeof(pc), n_tok, 1, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36_gpu_qwen4_hc_mean_tensor(p36_gpu_tensor *out, const p36_gpu_tensor *xn,
                                 const p36_gpu_tensor *gate, uint32_t n_tok) {
    uint64_t wide = (uint64_t)n_tok * P36_QWEN4_HC_DIM * sizeof(float);
    if (!n_tok || !p36_gpu_tensor_range_ok(xn, 0, wide) || !p36_gpu_tensor_range_ok(gate, 0, wide) ||
        !p36_gpu_tensor_range_ok(out, 0, (uint64_t)n_tok * P36_QWEN4_EMBD * sizeof(float))) return 0;
    struct { uint32_t n_tok; } pc = { n_tok };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk_q4_ready_unlocked();
    if (ok) {
        const p36_gpu_tensor *b[3] = { xn, gate, out };
        ok = p36_vk_run_unlocked("qwen4_hc_mean", &p36_vk_q4_hc_mean, b, &pc, sizeof(pc),
                                 P36_QWEN4_EMBD / 256u, n_tok, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

/* x[t][s] += b[t] * 2*sigmoid(inject[t][s]); with inject == NULL, x[t][s] = b[t]
 * (the residual starts as 4 copies of the embedding). */
int p36_gpu_qwen4_hc_combine_tensor(p36_gpu_tensor *x, const p36_gpu_tensor *b,
                                    const p36_gpu_tensor *inject, uint32_t n_tok) {
    if (!n_tok || !p36_gpu_tensor_range_ok(x, 0, (uint64_t)n_tok * P36_QWEN4_HC_DIM * sizeof(float)) ||
        !p36_gpu_tensor_range_ok(b, 0, (uint64_t)n_tok * P36_QWEN4_EMBD * sizeof(float)) ||
        (inject && !p36_gpu_tensor_range_ok(inject, 0, (uint64_t)n_tok * 4u * sizeof(float)))) return 0;
    struct { uint32_t n_tok, mode; } pc = { n_tok, inject ? 0u : 1u };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk_q4_ready_unlocked();
    if (ok) {
        const p36_gpu_tensor *bb[3] = { x, b, inject ? inject : b };
        ok = p36_vk_run_unlocked("qwen4_hc_combine", &p36_vk_q4_hc_combine, bb, &pc, sizeof(pc),
                                 P36_QWEN4_EMBD / 256u, n_tok, P36_QWEN4_HC);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

/* Fused qwen4_hc_combine -> qwen4_hc_norm in one pass: same arithmetic as the
 * two dispatches, without re-reading the 4-stream residual between them.
 * inject == NULL selects the residual init (x = four copies of b). */
int p36_gpu_qwen4_hc_combine_norm_tensor(p36_gpu_tensor *x, p36_gpu_tensor *out,
                                         const p36_gpu_tensor *b, const p36_gpu_tensor *inject,
                                         const void *model_map, uint64_t model_size,
                                         uint64_t gamma_offset, uint32_t n_tok, float eps) {
    uint64_t wide = (uint64_t)n_tok * P36_QWEN4_HC_DIM * sizeof(float);
    if (!n_tok || !b || !p36_gpu_tensor_range_ok(x, 0, wide) ||
        !p36_gpu_tensor_range_ok(out, 0, wide) ||
        !p36_gpu_tensor_range_ok(b, 0, (uint64_t)n_tok * P36_QWEN4_EMBD * sizeof(float)) ||
        (inject && !p36_gpu_tensor_range_ok(inject, 0, (uint64_t)n_tok * 4u * sizeof(float)))) return 0;
    struct { uint32_t n_tok, mode; float eps; } pc = { n_tok, inject ? 0u : 1u, eps };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk_q4_ready_unlocked();
    p36_gpu_tensor *g = ok ? p36_vk_q4_weight_unlocked(model_map, model_size, gamma_offset,
                                                       P36_QWEN4_HC_DIM * sizeof(float)) : NULL;
    ok = g != NULL;
    if (ok) {
        const p36_gpu_tensor *b5[5] = { x, b, inject ? inject : b, g, out };
        ok = p36_vk_run_unlocked("qwen4_hc_combine_norm", &p36_vk_q4_hc_combine_norm, b5,
                                 &pc, sizeof(pc), P36_QWEN4_HC, n_tok, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

/* The 260-row HC down is 256 low-rank rows plus 4 inject rows.  At prefill
 * sizes the generic Q8_0 path uses the 128-row f16 tile, so the last 4 rows
 * would pay for a full third tile.  Run the 256 rows through that same GEMM
 * and the 4 inject rows through qwen4_hc_inject, whose per-dot arithmetic
 * matches the tile it replaces (tests/test_qwen4_kernels checks bit-identity).
 * The head mixer has no inject rows and does not come here. */
int p36_gpu_qwen4_hc_down_tensor(const p36_gpu_tensor *x, p36_gpu_tensor *li,
                                 p36_gpu_tensor *inject,
                                 const void *model_map, uint64_t model_size,
                                 uint64_t weight_offset, uint32_t in_dim, uint32_t n_tok,
                                 uint32_t *ld) {
    if (!x || !li || !inject || !ld || !n_tok || in_dim == 0u || (in_dim % 32u) != 0u) return 0;
    uint64_t blocks = in_dim / 32u;
    uint64_t row_bytes = blocks * 34u;
    uint64_t out_rows = 260u;
    if (!p36_gpu_tensor_range_ok(li, 0, (uint64_t)n_tok * out_rows * sizeof(float)) ||
        !p36_gpu_tensor_range_ok(x, 0, (uint64_t)n_tok * in_dim * sizeof(float)) ||
        !p36_gpu_tensor_range_ok(inject, 0, (uint64_t)n_tok * 4u * sizeof(float))) return 0;
    int split = n_tok >= 32u && !p36_gpu_quality &&
                p36_vk_use_q8_0_f32b() && p36_vk_use_q8_0_gpu() && p36_vk_use_q8_mm_f16();
    if (!split) {
        if (!p36_gpu_matmul_q8_0_scaled_tensor(li, model_map, model_size, weight_offset,
                                               in_dim, out_rows, x, n_tok, 1.0f)) return 0;
        *ld = (uint32_t)out_rows;
        return 1;
    }
    if (!p36_gpu_matmul_q8_0_scaled_tensor(li, model_map, model_size, weight_offset,
                                           in_dim, 256u, x, n_tok, 1.0f)) return 0;
    const unsigned char *w = p36_gpu_weight_bytes(model_map, model_size,
                                                  weight_offset + row_bytes * 256u,
                                                  row_bytes * 4u);
    if (!w) return 0;
    /* hc_lo applies the 0.25 inject scale, so store the raw dot here. */
    struct { uint32_t n_tok, blocks; } pc = { n_tok, (uint32_t)blocks };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk_q4_ready_unlocked();
    p36_gpu_tensor *weights = ok ? p36_vk_weight_get_unlocked(w, row_bytes * 4u) : NULL;
    ok = weights != NULL;
    if (ok) {
        const p36_gpu_tensor *b[3] = { weights, x, inject };
        ok = p36_vk_run_unlocked("qwen4_hc_inject", &p36_vk_q4_hc_inject, b, &pc, sizeof(pc),
                                 (n_tok + 63u) / 64u, 1, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    if (!ok) return 0;
    *ld = 256u;
    return 1;
}

int p36_gpu_qwen4_sigmoid_mul_tensor(p36_gpu_tensor *y, const p36_gpu_tensor *x,
                                     const p36_gpu_tensor *g, uint32_t n) {
    uint64_t bytes = (uint64_t)n * sizeof(float);
    if (!n || !p36_gpu_tensor_range_ok(y, 0, bytes) || !p36_gpu_tensor_range_ok(x, 0, bytes) ||
        !p36_gpu_tensor_range_ok(g, 0, bytes)) return 0;
    struct { uint32_t n; } pc = { n };
    pthread_mutex_lock(&p36_vk_mu);
    int ok = p36_vk_q4_ready_unlocked();
    if (ok) {
        const p36_gpu_tensor *b[3] = { x, g, y };
        ok = p36_vk_run_unlocked("qwen4_sigmoid_mul", &p36_vk_q4_sigmoid_mul, b, &pc, sizeof(pc),
                                 (n + 255u) / 256u, 1, 1);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

/* PLE block for one chunk of n_tok tokens of ONE sequence (layer 1, before
 * its hyper-connection mix).  key [n_tok][8192] and value [n_tok][2048] are
 * the ple_key / ple_value matvecs of the gathered n-gram embedding.
 * seq is scratch of (HIST + n_tok) rows of 8192 floats: the conv history is
 * copied in front of this chunk's normalised rows, so a chunked prefill and a
 * token-by-token decode see the same window.  state holds the HIST rows and
 * is advanced to the last HIST rows of seq.  gated is [n_tok][8192] scratch. */
int p36_gpu_qwen4_ple_tensor(p36_gpu_tensor *x,
                             const p36_gpu_tensor *key, const p36_gpu_tensor *value,
                             p36_gpu_tensor *gated, p36_gpu_tensor *seq, p36_gpu_tensor *state,
                             const void *model_map, uint64_t model_size,
                             uint64_t norm_key_off, uint64_t norm_query_off,
                             uint64_t norm_conv_off, uint64_t conv_w_off,
                             uint32_t n_tok, float eps) {
    const uint64_t row = (uint64_t)P36_QWEN4_HC_DIM * sizeof(float);
    const uint64_t hist_bytes = (uint64_t)P36_QWEN4_PLE_HIST * row;
    if (!n_tok ||
        !p36_gpu_tensor_range_ok(x, 0, n_tok * row) || !p36_gpu_tensor_range_ok(key, 0, n_tok * row) ||
        !p36_gpu_tensor_range_ok(gated, 0, n_tok * row) ||
        !p36_gpu_tensor_range_ok(value, 0, (uint64_t)n_tok * P36_QWEN4_EMBD * sizeof(float)) ||
        !p36_gpu_tensor_range_ok(seq, 0, hist_bytes + n_tok * row) ||
        !p36_gpu_tensor_range_ok(state, 0, hist_bytes)) return 0;

    p36_gpu_tensor *seq_hist = p36_gpu_tensor_view(seq, 0, hist_bytes);
    p36_gpu_tensor *seq_tail = p36_gpu_tensor_view(seq, (uint64_t)n_tok * row, hist_bytes);
    int ok = seq_hist && seq_tail &&
             p36_gpu_copy_f32_tensor(seq_hist, state, P36_QWEN4_PLE_HIST * P36_QWEN4_HC_DIM);
    if (ok) {
        pthread_mutex_lock(&p36_vk_mu);
        ok = p36_vk_q4_ready_unlocked();
        const uint64_t nb = P36_QWEN4_HC_DIM * sizeof(float);
        p36_gpu_tensor *nk = ok ? p36_vk_q4_weight_unlocked(model_map, model_size, norm_key_off, nb) : NULL;
        p36_gpu_tensor *nq = nk ? p36_vk_q4_weight_unlocked(model_map, model_size, norm_query_off, nb) : NULL;
        p36_gpu_tensor *nc = nq ? p36_vk_q4_weight_unlocked(model_map, model_size, norm_conv_off, nb) : NULL;
        /* BF16 [8192 channels][4 taps] */
        p36_gpu_tensor *cw = nc ? p36_vk_q4_weight_unlocked(model_map, model_size, conv_w_off,
                                                            P36_QWEN4_HC_DIM * 4u * 2u) : NULL;
        ok = cw != NULL;
        if (ok) {
            struct { uint32_t n_tok, hist; float eps; } gpc = { n_tok, P36_QWEN4_PLE_HIST, eps };
            const p36_gpu_tensor *gb[8] = { key, value, x, nk, nq, nc, gated, seq };
            ok = p36_vk_run_unlocked("qwen4_ple_gate", &p36_vk_q4_ple_gate, gb, &gpc, sizeof(gpc),
                                     n_tok, 1, 1);
        }
        if (ok) {
            struct { uint32_t n_tok, hist, dil; } cpc = { n_tok, P36_QWEN4_PLE_HIST, P36_QWEN4_PLE_DIL };
            const p36_gpu_tensor *cb[4] = { seq, cw, gated, x };
            ok = p36_vk_run_unlocked("qwen4_ple_conv", &p36_vk_q4_ple_conv, cb, &cpc, sizeof(cpc),
                                     P36_QWEN4_HC_DIM / 256u, n_tok, 1);
        }
        pthread_mutex_unlock(&p36_vk_mu);
    }
    /* the last HIST rows of [history | chunk] become the next chunk's history */
    if (ok) ok = p36_gpu_copy_f32_tensor(state, seq_tail, P36_QWEN4_PLE_HIST * P36_QWEN4_HC_DIM);
    p36_gpu_tensor_free(seq_hist);
    p36_gpu_tensor_free(seq_tail);
    return ok;
}
