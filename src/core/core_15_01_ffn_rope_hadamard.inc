/* Vulkan FFN tail, RoPE and Hadamard helpers, layer-0 probes, FFN forward.
 * Split out of core_15_forward_tokens_cpu.inc (textual include, order matters: see MAP.md). */
static bool p36_forward_tokens_cpu(p36_session *s,
                                   const int *tokens,
                                   uint32_t n_tok,
                                   uint32_t pos0,
                                   bool compute_logits) {
    p36_engine *e;
    p36_cpu_runtime *rt;
    if (!s || !s->runtime || !tokens || n_tok == 0) return false;
    e = s->engine;
    rt = (p36_cpu_runtime *)s->runtime;
    if (n_tok > rt->prefill_cap) return false;
    for (uint32_t t = 0; t < n_tok; t++) {
        if (!p36_embed_token(e, tokens[t], rt->batch_hidden + (uint64_t)t * P36_N_EMBD)) {
            fprintf(stderr, "p36: embed failed for token=%d pos=%u\n", tokens[t], pos0 + t);
            return false;
        }
    }
    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        const p36_layer_weights *l = &e->weights.layer[il];
        p36_rms_norm_rows(rt->batch_norm,
                          rt->batch_hidden,
                          (const float *)(e->model.map + l->attn_norm->abs_offset),
                          n_tok,
                          P36_N_EMBD,
                          P36_RMS_EPS,
                          e->n_threads);
        if (l->kind == P36_LAYER_FULL_ATTN) {
            if (!p36_forward_full_attn_batch(e, l, il, pos0, rt->batch_norm, rt->batch_next_hidden, n_tok, rt)) {
                fprintf(stderr, "p36: full attention block failed at pos=%u layer=%u\n", pos0, il);
                return false;
            }
        } else {
            if (!p36_forward_recurrent_batch(e, l, il, rt->batch_norm, rt->batch_next_hidden, n_tok, rt)) {
                fprintf(stderr, "p36: recurrent block failed at pos=%u layer=%u\n", pos0, il);
                return false;
            }
        }
        p36_directional_steering_project_rows(rt->batch_next_hidden,
                                               e->directional_steering_dirs,
                                               il,
                                               n_tok,
                                               e->directional_steering_attn_scale);
        if (!p36_all_finite(rt->batch_next_hidden, n_tok * P36_N_EMBD)) {
            fprintf(stderr, "p36: non-finite attn output at pos=%u layer=%u kind=%s\n",
                    pos0, il, l->kind == P36_LAYER_FULL_ATTN ? "full" : "recurrent");
            return false;
        }
        p36_add_rows(rt->batch_next_hidden,
                     rt->batch_next_hidden,
                     rt->batch_hidden,
                     n_tok,
                     P36_N_EMBD,
                     e->n_threads);
        p36_rms_norm_rows(rt->batch_norm,
                          rt->batch_next_hidden,
                          (const float *)(e->model.map + l->post_attention_norm->abs_offset),
                          n_tok,
                          P36_N_EMBD,
                          P36_RMS_EPS,
                          e->n_threads);
        if (!p36_forward_ffn_batch(e, l, il, rt->batch_norm, rt->batch_hidden, n_tok, rt)) {
            fprintf(stderr, "p36: ffn block failed at pos=%u layer=%u\n", pos0, il);
            return false;
        }
        p36_directional_steering_project_rows(rt->batch_hidden,
                                               e->directional_steering_dirs,
                                               il,
                                               n_tok,
                                               e->directional_steering_ffn_scale);
        if (!p36_all_finite(rt->batch_hidden, n_tok * P36_N_EMBD)) {
            fprintf(stderr, "p36: non-finite ffn output at pos=%u layer=%u\n", pos0, il);
            return false;
        }
        p36_add_rows(rt->batch_hidden,
                     rt->batch_next_hidden,
                     rt->batch_hidden,
                     n_tok,
                     P36_N_EMBD,
                     e->n_threads);
        if (!p36_all_finite(rt->batch_hidden, n_tok * P36_N_EMBD)) {
            fprintf(stderr, "p36: non-finite hidden state at pos=%u layer=%u\n", pos0, il);
            return false;
        }
    }
    p36_rms_norm_rows(rt->batch_norm,
                      rt->batch_hidden,
                      (const float *)(e->model.map + e->weights.output_norm->abs_offset),
                      n_tok,
                      P36_N_EMBD,
                      P36_RMS_EPS,
                      e->n_threads);
    if (!p36_all_finite(rt->batch_norm, n_tok * P36_N_EMBD)) {
        fprintf(stderr, "p36: non-finite output norm at pos=%u\n", pos0);
        return false;
    }
    if (compute_logits) {
        const float *last = rt->batch_norm + (uint64_t)(n_tok - 1u) * P36_N_EMBD;
        last = p36_hadamard_forward_rows(e->weights.output, last, rt->batch_had, P36_N_EMBD, 1u);
        if (!p36_tensor_matvec(e, e->weights.output, last, s->logits, rt->work1, P36_N_EMBD, P36_N_VOCAB)) {
            fprintf(stderr, "p36: output projection failed at pos=%u\n", pos0);
            return false;
        }
        p36_scale_inplace(s->logits, P36_N_VOCAB,
                          p36_tensor_scalar_or(&e->model, e->weights.output_scale, 1.0f));
        if (!p36_all_finite(s->logits, P36_N_VOCAB)) {
            fprintf(stderr, "p36: non-finite logits at pos=%u\n", pos0);
            return false;
        }
        s->logits_host_valid = true;
        s->gpu_top2_valid = false;
        s->spec_bonus_valid = false;
    }
    return true;
}

#ifndef P36_NO_GPU
typedef struct {
    float *out;
    const float *shared;
    const float *scalar;
} p36_vulkan_ffn_tail_ctx;

static P36_MAYBE_UNUSED void p36_vulkan_ffn_tail_rows(void *opaque, uint64_t row0, uint64_t row1) {
    p36_vulkan_ffn_tail_ctx *ctx = (p36_vulkan_ffn_tail_ctx *)opaque;

    for (uint64_t t = row0; t < row1; t++) {
        float g = p36_sigmoidf(ctx->scalar[t]);
        const float *st = ctx->shared + t * P36_N_EMBD;
        float *ot = ctx->out + t * P36_N_EMBD;
        for (uint32_t j = 0; j < P36_N_EMBD; j++) ot[j] = fmaf(st[j], g, ot[j]);
    }
}

typedef struct {
    float *x;
    uint32_t n_head;
    uint32_t pos0;
    const uint32_t *positions;
} p36_vulkan_rope_ctx;

static void p36_vulkan_rope_rows(void *opaque, uint64_t row0, uint64_t row1) {
    p36_vulkan_rope_ctx *ctx = (p36_vulkan_rope_ctx *)opaque;

    for (uint64_t t = row0; t < row1; t++) {
        uint32_t pt = ctx->pos0 + (uint32_t)t;
        uint32_t ph = pt, pw = pt;
        if (ctx->positions) {
            pt = ctx->positions[t * 3u];
            ph = ctx->positions[t * 3u + 1u];
            pw = ctx->positions[t * 3u + 2u];
        }
        for (uint32_t h = 0; h < ctx->n_head; h++) {
            p36_apply_rope_axes(ctx->x + (t * ctx->n_head + h) * P36_N_HEAD_DIM,
                                P36_N_HEAD_DIM, pt, ph, pw);
        }
    }
}

static uint32_t p36_hadamard_total_signs(void) {
    uint32_t total = 0;
    for (uint32_t i = 0; i < g_p36_hadamard.n_widths; i++) {
        total += g_p36_hadamard.widths[i];
    }
    return total;
}

static int p36_hadamard_sign_offset(uint32_t width, uint32_t *offset) {
    uint32_t off = 0;
    if (!g_p36_hadamard.enabled) return 0;
    for (uint32_t i = 0; i < g_p36_hadamard.n_widths; i++) {
        if (g_p36_hadamard.widths[i] == width) {
            if (offset) *offset = off;
            return 1;
        }
        off += g_p36_hadamard.widths[i];
    }
    return 0;
}

/* Forward activation transform for a rotated weight: x' = H (s . x), quantized
 * directly to rt->had_q8 for the q8_K matmul path in a single fused dispatch.
 * rt->inp_q8 keeps the plain activation for the unrotated weights that share it. */
static bool p36_hadamard_prepare(p36_vulkan_runtime *rt,
                                 const p36_gpu_tensor *src,
                                 uint32_t width, uint32_t n_rows) {
    uint32_t offset = 0;
    /* DIAGNOSTIC: measures the fusion ceiling by leaving had_q8 stale. */
    if (getenv("P36_VK_SKIP_HADAMARD")) return true;
    if (!rt || !rt->had_q8 || !rt->had_signs) return false;
    if (!p36_hadamard_sign_offset(width, &offset)) return false;
    return p36_gpu_hadamard_prepare_tensor(rt->had_q8, src, rt->had_signs,
                                           width, n_rows, offset,
                                           p36_hadamard_total_signs(),
                                           g_p36_hadamard.inv_sqrt_block, 0);
}

/* Opt-in only.  Measured on BC-250 / Ternary-Bonsai-2-27B at ctx 2048:
 * fused 27.8 t/s vs 28.4 t/s unfused (byte-identical output).  The standalone
 * prepare runs 5 workgroups for a 5120-wide row, the epilogue runs serialised
 * inside the norm's single decode workgroup, so fusing costs more GPU time
 * than the dispatch it removes.  P36_VK_SKIP_HADAMARD puts the whole rotation
 * at ~+5%, i.e. even a free fusion cannot pay for itself here. */
static bool p36_vk_use_fused_had(void) {
    return getenv("P36_VK_FUSED_HAD") != NULL;
}

/* Diagnostic: does the fused norm's Q8 output agree with a fresh quantization
 * of the same norm rows? A row-1 mismatch means the epilogue wrote the wrong
 * row; a match means the consumer selected the wrong row. */
static void p36_vk_layer0_q8_probe(p36_vulkan_runtime *rt, uint32_t n_tok) {
    const uint64_t row = (P36_N_EMBD / P36_QK_K) * P36_VK_Q8_K_BYTES;
    const uint64_t bytes = (uint64_t)n_tok * row;
    p36_gpu_tensor *tmp = p36_gpu_tensor_alloc(bytes);
    p36_gpu_tensor *ha = p36_gpu_tensor_alloc(bytes);
    p36_gpu_tensor *hb = p36_gpu_tensor_alloc(bytes);
    unsigned char *a = malloc((size_t)bytes);
    unsigned char *b = malloc((size_t)bytes);
    if (!tmp || !ha || !hb || !a || !b) {
        fprintf(stderr, "p36: q8 probe alloc failed rows=%u\n", n_tok);
        goto done;
    }
    if (!p36_gpu_quantize_q8_k_tensor(tmp, rt->norm, P36_N_EMBD, n_tok)) {
        fprintf(stderr, "p36: q8 probe quantize failed rows=%u\n", n_tok);
        goto done;
    }
    if (!p36_gpu_tensor_copy(ha, 0, tmp, 0, bytes) ||
        !p36_gpu_tensor_copy(hb, 0, rt->inp_q8, 0, bytes) ||
        !p36_gpu_tensor_read(ha, 0, a, bytes) ||
        !p36_gpu_tensor_read(hb, 0, b, bytes)) {
        fprintf(stderr, "p36: q8 probe read failed rows=%u\n", n_tok);
        goto done;
    }
    for (uint32_t t = 0; t < n_tok; t++) {
        const uint8_t *ra = a + (uint64_t)t * row;
        const uint8_t *rb = b + (uint64_t)t * row;
        uint64_t i = 0;
        while (i < row && ra[i] == rb[i]) i++;
        fprintf(stderr, "p36: q8 probe row=%u %s at byte=%llu/%llu\n",
                t, i == row ? "match" : "MISMATCH",
                (unsigned long long)i, (unsigned long long)row);
    }
done:
    free(a); free(b);
    p36_gpu_tensor_free(tmp); p36_gpu_tensor_free(ha); p36_gpu_tensor_free(hb);
}

/* Diagnostic: pull one Vulkan tensor to disk so a batched forward and a
 * row-serialized forward can be diffed without guessing which kernel drifted.
 * Gated by P36_VK_DUMP_LAYER (or legacy P36_VK_DUMP_LAYER0); one file per
 * tensor under P36_VK_DUMP_DIR. P36_VK_DUMP_POS pins the token position. */
static bool p36_vk_dump_layer_hit(uint32_t il, uint32_t n_tok, uint32_t pos0) {
    const char *dl = getenv("P36_VK_DUMP_LAYER");
    const char *dp = getenv("P36_VK_DUMP_POS");
    uint32_t want;
    if (!(dl || getenv("P36_VK_DUMP_LAYER0"))) return false;
    if (n_tok < 2u || n_tok > 4u) return false;
    want = (dl && dl[0]) ? (uint32_t)strtoul(dl, NULL, 10) : 0u;
    if (il != want) return false;
    if (dp && dp[0] && pos0 != (uint32_t)strtoul(dp, NULL, 10)) return false;
    return true;
}

static void p36_vk_layer0_dump(const char *tag, const p36_gpu_tensor *t,
                               uint64_t bytes) {
    const char *dir = getenv("P36_VK_DUMP_DIR");
    char path[512];
    void *buf;
    FILE *f;
    if (!dir || !dir[0] || !t || bytes == 0) {
        fprintf(stderr, "p36: dump %s unavailable (bytes=%llu)\n", tag,
                (unsigned long long)bytes);
        return;
    }
    buf = malloc((size_t)bytes);
    if (!buf) return;
    {
        /* Scratch tensors (norm, qkv, conv) are device-local; bounce through
         * a host-visible allocation before reading. */
        p36_gpu_tensor *tmp = p36_gpu_tensor_alloc(bytes);
        int ok = tmp && p36_gpu_tensor_copy(tmp, 0, t, 0, bytes) &&
                 p36_gpu_tensor_read(tmp, 0, buf, bytes);
        p36_gpu_tensor_free(tmp);
        if (!ok) {
            fprintf(stderr, "p36: dump %s read failed (bytes=%llu tensor=%llu)\n", tag,
                    (unsigned long long)bytes,
                    (unsigned long long)p36_gpu_tensor_bytes(t));
            free(buf);
            return;
        }
    }
    snprintf(path, sizeof(path), "%s/%s.f32", dir, tag);
    f = fopen(path, "wb");
    if (f) {
        fwrite(buf, 1, (size_t)bytes, f);
        fclose(f);
    }
    free(buf);
}

/* Same, for a folded weight whose rotation axis kept the training V order
 * (prism.hadamard.gdn_v_grouped): the runtime activation is tiled, so permute
 * tiled -> grouped inside the fused kernel before the signs and the transform. */
static bool p36_hadamard_prepare_grouped(p36_vulkan_runtime *rt,
                                         const p36_gpu_tensor *src,
                                         uint32_t width, uint32_t n_rows) {
    uint32_t offset = 0;
    uint32_t n_v = P36_N_SSM_DT_RANK;
    uint32_t n_k = P36_N_SSM_GROUP;
    if (!rt || !rt->had_q8 || !rt->had_signs) return false;
    if (!n_k || !n_v || (n_v % n_k) != 0 || (width % n_v) != 0) return false;
    if (!p36_hadamard_sign_offset(width, &offset)) return false;
    return p36_gpu_hadamard_prepare_tensor(rt->had_q8, src, rt->had_signs,
                                           width, n_rows, offset,
                                           p36_hadamard_total_signs(),
                                           g_p36_hadamard.inv_sqrt_block, 1);
}

/* Opt-in routed-expert histogram (feature-gap #23), Vulkan path.  One
 * predictable branch per routed-MoE forward when profiling is off; when on,
 * reads back the router's selected expert ids and normalized top-k weights
 * for this layer (one submit+wait per tensor, acceptable for an opt-in
 * profiling run) and folds them into the process-global counters.  `il` may
 * equal P36_N_LAYER, which the counters record as the MTP draft head row. */
static void p36_expertprof_record_gpu(uint32_t il, p36_vulkan_runtime *rt, uint32_t n_tok) {
    const uint32_t *ids;
    const float *wts;
    if (!p36_expertprof_enabled()) return;
    ids = (const uint32_t *)p36_gpu_tensor_contents_named(rt->ffn_selected, "expertprof_selected");
    wts = (const float *)p36_gpu_tensor_contents_named(rt->ffn_weights, "expertprof_weights");
    if (!ids || !wts) return;
    p36_expertprof_record(il, ids, wts, n_tok, P36_N_EXPERT_USED);
}

static bool p36_forward_ffn_vulkan_model(p36_vulkan_runtime *rt,
                                         const p36_model *m,
                                         const p36_layer_weights *l,
                                         float expert_weights_scale,
                                         uint32_t il,
                                         uint32_t n_tok,
                                         const p36_gpu_tensor *inp,
                                         p36_gpu_tensor *out,
                                         const p36_gpu_tensor *inp_q8_rot,
                                         bool session_batch) {
    p36_gpu_moe_weight gate;
    p36_gpu_moe_weight up;
    p36_gpu_moe_weight down;
    const float *shared;
    const float *scalar;
    float *outp;
    if (!rt || !m || !l || !inp || !out) return false;
    if (P36_MODEL_DENSE) {
        const p36_gpu_tensor *ffn_in = inp;
        const p36_gpu_tensor *ffn_q8 = rt->inp_q8;
        bool gate_rot = p36_hadamard_rotate_enabled(l->ffn_gate_shexp) ||
                        p36_hadamard_rotate_enabled(l->ffn_up_shexp);
        if (gate_rot) {
            /* The fused norm can emit this rotation itself: same bytes, one
             * dispatch fewer, and it is already in LDS there. */
            if (inp_q8_rot) {
                ffn_q8 = inp_q8_rot;
            } else {
                if (!p36_hadamard_prepare(rt, inp, P36_N_EMBD, n_tok)) return false;
                /* The fused prepare writes only had_q8; folded weights always take
                 * the q8_K path, so ffn_in stays the f32 source and is unused.
                 * ponytail: a folded f32/f16/q8_0 weight would need the prepare
                 * kernel to also emit the f32 activation. */
                ffn_q8 = rt->had_q8;
            }
        } else if (!rt->inp_q8_valid && !p36_gpu_quantize_q8_k_tensor(rt->inp_q8, inp, P36_N_EMBD, n_tok)) {
            return false;
        }
        rt->inp_q8_valid = false;
        bool pair_projected = false;
        /* Vulkan prefill pair: one dispatch decodes the gate and up tiles
         * against a single staged activation tile.  Small 2..4-row batches
         * (MTP verify) skip the 128-row tile and fall through to the
         * single-projection nx kernels, which stream each weight once for
         * the whole batch. */
        {
            const char *iq3_pair = getenv("P36_VK_DENSE_IQ3_PAIR");
            if (!pair_projected && n_tok > 4u &&
                (!iq3_pair || iq3_pair[0] != '0') &&
                l->ffn_gate_shexp->type == P36_TENSOR_IQ3_XXS &&
                l->ffn_up_shexp->type == P36_TENSOR_IQ3_XXS) {
                pair_projected = p36_gpu_matmul_iq3_xxs_pair_mmq_tensor(
                    rt->ffn_shared_gate, rt->ffn_shared_up,
                    m->map, m->size,
                    l->ffn_gate_shexp->abs_offset,
                    l->ffn_up_shexp->abs_offset,
                    P36_N_EMBD, P36_N_FF_SHARED, ffn_q8, n_tok, 1.0f) != 0;
            }
        }
        if (!pair_projected &&
            (!p36_gpu_tensor_matmul_q8_or_float_scaled(
                 m, l->ffn_gate_shexp, ffn_in, ffn_q8,
                 rt->ffn_shared_gate, P36_N_EMBD, P36_N_FF_SHARED,
                 n_tok, 1.0f) ||
             !p36_gpu_tensor_matmul_q8_or_float_scaled(
                 m, l->ffn_up_shexp, ffn_in, ffn_q8,
                 rt->ffn_shared_up, P36_N_EMBD, P36_N_FF_SHARED,
                 n_tok, 1.0f))) {
            return false;
        }
        bool fused_swiglu_q8 = false;
        fused_swiglu_q8 = p36_gpu_swiglu_q8_k_tensor(
            rt->ffn_shared_mid, rt->inp_q8, rt->ffn_shared_gate,
            rt->ffn_shared_up, P36_N_FF_SHARED, n_tok, 0.0f, 1.0f);
        if (!fused_swiglu_q8 &&
            !p36_gpu_swiglu_tensor(
                 rt->ffn_shared_mid, rt->ffn_shared_gate,
                 rt->ffn_shared_up, n_tok * P36_N_FF_SHARED, 0.0f, 1.0f)) {
            return false;
        }
        const p36_gpu_tensor *down_in = rt->ffn_shared_mid;
        const p36_gpu_tensor *down_q8 = rt->inp_q8;
        if (p36_hadamard_rotate_enabled(l->ffn_down_shexp)) {
            if (!p36_hadamard_prepare(rt, rt->ffn_shared_mid, P36_N_FF_SHARED, n_tok)) {
                return false;
            }
            down_q8 = rt->had_q8;
        } else if (!fused_swiglu_q8 &&
                   !p36_gpu_quantize_q8_k_tensor(rt->inp_q8, rt->ffn_shared_mid,
                                                 P36_N_FF_SHARED, n_tok)) {
            return false;
        }
        if (!p36_gpu_tensor_matmul_q8_or_float_scaled(
                m, l->ffn_down_shexp, down_in, down_q8,
                out, P36_N_FF_SHARED, P36_N_EMBD, n_tok, 1.0f)) {
            return false;
        }
        return true;
    }
    if (!m->is_bcq) {
        gate.offset = l->ffn_gate_exps->abs_offset;
        gate.type = l->ffn_gate_exps->type;
        gate.scales_offset = l->ffn_gate_exps_scale ? l->ffn_gate_exps_scale->abs_offset : 0;
        gate.has_scales = l->ffn_gate_exps_scale != NULL;
        up.offset = l->ffn_up_exps->abs_offset;
        up.type = l->ffn_up_exps->type;
        up.scales_offset = l->ffn_up_exps_scale ? l->ffn_up_exps_scale->abs_offset : 0;
        up.has_scales = l->ffn_up_exps_scale != NULL;
        down.offset = l->ffn_down_exps->abs_offset;
        down.type = l->ffn_down_exps->type;
        down.scales_offset = l->ffn_down_exps_scale ? l->ffn_down_exps_scale->abs_offset : 0;
        down.has_scales = l->ffn_down_exps_scale != NULL;
    } else {
        memset(&gate, 0, sizeof(gate));
        memset(&up, 0, sizeof(up));
        memset(&down, 0, sizeof(down));
    }
    if (m->is_bcq) {
        rt->inp_q8_valid = false;
        /* Launch all independent inp-readers first so they overlap with zero barriers! */
        bool ok =
            p36_gpu_tensor_matmul_scaled(m, l->ffn_gate_inp, inp, rt->ffn_gate_logits,
                                         P36_N_EMBD, P36_N_EXPERT, n_tok, 1.0f) &&
            p36_gpu_tensor_matmul_scaled(m, l->ffn_gate_inp_shexp, inp, rt->ffn_scalar,
                                         P36_N_EMBD, 1, n_tok, 1.0f) &&
            p36_gpu_tensor_matmul_scaled(m, l->ffn_gate_shexp, inp, rt->ffn_shared_gate,
                                         P36_N_EMBD, P36_N_FF_SHARED, n_tok, 1.0f) &&
            p36_gpu_tensor_matmul_scaled(m, l->ffn_up_shexp, inp, rt->ffn_shared_up,
                                         P36_N_EMBD, P36_N_FF_SHARED, n_tok, 1.0f) &&
            /* Next wave: router_topk (+ fused dedup on M=2..4) and swiglu run in parallel! */
            ((n_tok >= 2u && n_tok <= 4u && P36_N_EXPERT <= 256u && P36_N_EXPERT_USED <= 8u)
                 ? p36_gpu_bcq_router_topk_dedup_tensor(rt->ffn_selected, rt->ffn_weights, rt->ffn_gate_logits,
                                                        P36_N_EXPERT, P36_N_EXPERT_USED, n_tok,
                                                        expert_weights_scale)
                 : p36_gpu_router_topk_tensor(rt->ffn_selected, rt->ffn_weights, rt->ffn_gate_logits,
                                              P36_N_EXPERT, P36_N_EXPERT_USED, n_tok,
                                              expert_weights_scale)) &&
            p36_gpu_swiglu_tensor(rt->ffn_shared_mid, rt->ffn_shared_gate, rt->ffn_shared_up,
                                  n_tok * P36_N_FF_SHARED, 0.0f, 1.0f) &&
            p36_gpu_tensor_matmul_scaled(m, l->ffn_down_shexp, rt->ffn_shared_mid, rt->ffn_shared_out,
                                         P36_N_FF_SHARED, P36_N_EMBD, n_tok, 1.0f);
        if (!ok) return false;
        p36_expertprof_record_gpu(il, rt, n_tok);
        /* Fuse ffn_tail directly into bcq_moe_reduce_tail for ALL batch sizes (decode & grouped prefill, PS-10). */
        return p36_gpu_bcq_moe_tensor(out, inp, rt->ffn_selected, rt->ffn_weights,
                                      rt->ffn_shared_out, rt->ffn_scalar,
                                      il, P36_N_EXPERT_USED, n_tok) != 0;
    }
    /* The router and the shared-expert gate scalar run on the host from the
     * host-written norm, and the shared-expert gate/up dispatches record
     * before the routed pass so the routed block's one flush completes them
     * too. */
    if (!p36_gpu_tensor_matmul_scaled(
            m, l->ffn_gate_inp, inp, rt->ffn_gate_logits,
            P36_N_EMBD, P36_N_EXPERT, n_tok, 1.0f) ||
        !(rt->clover_preview && n_tok > 1u
              ? p36_gpu_clover_router_topk_tensor(
                    rt->ffn_selected, rt->ffn_weights, rt->ffn_gate_logits,
                    P36_N_EXPERT, P36_N_EXPERT_USED, n_tok,
                    expert_weights_scale, 0.9f)
              : p36_gpu_router_topk_tensor(
                    rt->ffn_selected, rt->ffn_weights, rt->ffn_gate_logits,
                    P36_N_EXPERT, P36_N_EXPERT_USED, n_tok,
                    expert_weights_scale)) ||
        !p36_gpu_tensor_matmul_scaled(
            m, l->ffn_gate_inp_shexp, inp, rt->ffn_scalar,
            P36_N_EMBD, 1, n_tok, 1.0f)) {
        return false;
    }
    p36_expertprof_record_gpu(il, rt, n_tok);
    /* A non-Q8_0 shared expert never takes the fused decode branch below,
     * so record it before the routed pass: its gate/up only read the norm
     * q8, so they need no barrier after router_topk and overlap it and the
     * expert kernels instead of extending the per-layer dependency chain.
     * Same kernels, same inputs, same tail -- the order is the only change.
     * Decode/verify sized batches only: at prefill the shared GEMMs then
     * contend with the expert GEMMs and prefill measured ~3% slower. */
    const bool shared_first = n_tok <= 4u &&
                              (l->ffn_gate_shexp->type != P36_TENSOR_Q8_0 ||
                               l->ffn_up_shexp->type != P36_TENSOR_Q8_0 ||
                               l->ffn_down_shexp->type != P36_TENSOR_Q8_0);
    if (shared_first) {
        if (!rt->inp_q8_valid &&
            !p36_gpu_quantize_q8_k_tensor(rt->inp_q8, inp, P36_N_EMBD, n_tok)) {
            return false;
        }
        rt->inp_q8_valid = false;
        if (!p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->ffn_gate_shexp, inp, rt->inp_q8, rt->ffn_shared_gate,
                                                      P36_N_EMBD, P36_N_FF_SHARED, n_tok,
                                                      p36_tensor_scalar_or(m, l->ffn_gate_shexp_scale, 1.0f))) {
            return false;
        }
        if (!p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->ffn_up_shexp, inp, rt->inp_q8, rt->ffn_shared_up,
                                                      P36_N_EMBD, P36_N_FF_SHARED, n_tok,
                                                      p36_tensor_scalar_or(m, l->ffn_up_shexp_scale, 1.0f))) {
            return false;
        }
        if (!p36_gpu_swiglu_tensor(rt->ffn_shared_mid, rt->ffn_shared_gate, rt->ffn_shared_up,
                                   n_tok * P36_N_FF_SHARED, 0.0f, 1.0f)) {
            return false;
        }
        if (!p36_gpu_tensor_matmul_scaled(m, l->ffn_down_shexp, rt->ffn_shared_mid, rt->ffn_shared_out,
                                          P36_N_FF_SHARED, P36_N_EMBD, n_tok,
                                          p36_tensor_scalar_or(m, l->ffn_down_shexp_scale, 1.0f))) {
            return false;
        }
    }
    /* Fast routed pass, decode and prefill: f32 activations straight into
     * the fused IQ2_XXS gate/up and Q2_K down kernels, expert schedule
     * built and consumed on GPU. When it runs, the q8_K input staging is
     * only needed for k-quant shared-expert projections, which this model
     * does not have. */
    bool tail_done = false;
    bool routed_done =
        p36_gpu_moe_ffn_f32_tail_tensor(out, m->map, m->size,
                                        &gate, &up, &down,
                                        rt->ffn_selected, rt->ffn_weights,
                                        il, P36_N_EXPERT_USED, inp, n_tok,
                                        P36_N_EMBD, P36_N_FF_EXP, P36_N_EMBD, P36_N_EXPERT,
                                        shared_first ? rt->ffn_shared_out : NULL,
                                        shared_first ? rt->ffn_scalar : NULL,
                                        &tail_done) != 0;
    /* Diagnostic only: why a layer left the fused f32 expert path. */
    if (!routed_done && getenv("P36_VK_MOE_ROUTE_DEBUG")) {
        fprintf(stderr, "p36: moe f32 route miss il=%u n_tok=%u gate=%u up=%u down=%u\n",
                il, n_tok, gate.type, up.type, down.type);
    }
    if (routed_done && (n_tok == 1 || session_batch) &&
        l->ffn_gate_shexp->type == P36_TENSOR_Q8_0 &&
        l->ffn_up_shexp->type == P36_TENSOR_Q8_0 &&
        l->ffn_down_shexp->type == P36_TENSOR_Q8_0) {
        const char *env = getenv("P36_VK_SHARED_FFN_DECODE");
        if (!env || !env[0] || env[0] != '0') {
            /* All session-batch rows in one dispatch pair (A/B gate P36_VK_UPSTREAM_VERIFY).
             * Returns 0 without work when the gate is off, so the per-row loop below runs. */
            if (session_batch && n_tok > 1 && p36_gpu_shared_ffn_rows_tensor(
                    out, rt->ffn_shared_mid, inp, rt->ffn_scalar,
                    m->map, m->size,
                    l->ffn_gate_shexp->abs_offset,
                    l->ffn_up_shexp->abs_offset,
                    l->ffn_down_shexp->abs_offset,
                    P36_N_EMBD, P36_N_FF_SHARED, P36_N_EMBD,
                    p36_tensor_scalar_or(m, l->ffn_gate_shexp_scale, 1.0f),
                    p36_tensor_scalar_or(m, l->ffn_up_shexp_scale, 1.0f),
                    p36_tensor_scalar_or(m, l->ffn_down_shexp_scale, 1.0f), n_tok)) {
                return true;
            }
            if (n_tok == 1 && p36_gpu_shared_ffn_decode_tensor(
                    out, rt->ffn_shared_mid, inp, rt->ffn_scalar,
                    m->map, m->size,
                    l->ffn_gate_shexp->abs_offset,
                    l->ffn_up_shexp->abs_offset,
                    l->ffn_down_shexp->abs_offset,
                    P36_N_EMBD, P36_N_FF_SHARED, P36_N_EMBD,
                    p36_tensor_scalar_or(m, l->ffn_gate_shexp_scale, 1.0f),
                    p36_tensor_scalar_or(m, l->ffn_up_shexp_scale, 1.0f),
                    p36_tensor_scalar_or(m, l->ffn_down_shexp_scale, 1.0f))) {
                return true;
            }
            bool ok = true;
            for (uint32_t row = 0; session_batch && row < n_tok && ok; row++) {
                p36_gpu_tensor *row_out = p36_gpu_tensor_view(
                    out, (uint64_t)row * P36_N_EMBD * sizeof(float),
                    (uint64_t)P36_N_EMBD * sizeof(float));
                p36_gpu_tensor *row_mid = p36_gpu_tensor_view(
                    rt->ffn_shared_mid,
                    (uint64_t)row * P36_N_FF_SHARED * sizeof(float),
                    (uint64_t)P36_N_FF_SHARED * sizeof(float));
                p36_gpu_tensor *row_inp = p36_gpu_tensor_view(
                    inp, (uint64_t)row * P36_N_EMBD * sizeof(float),
                    (uint64_t)P36_N_EMBD * sizeof(float));
                p36_gpu_tensor *row_scalar = p36_gpu_tensor_view(
                    rt->ffn_scalar, (uint64_t)row * sizeof(float),
                    sizeof(float));
                ok = row_out && row_mid && row_inp && row_scalar &&
                    p36_gpu_shared_ffn_decode_tensor(
                        row_out, row_mid, row_inp, row_scalar,
                        m->map, m->size,
                        l->ffn_gate_shexp->abs_offset,
                        l->ffn_up_shexp->abs_offset,
                        l->ffn_down_shexp->abs_offset,
                        P36_N_EMBD, P36_N_FF_SHARED, P36_N_EMBD,
                        p36_tensor_scalar_or(m, l->ffn_gate_shexp_scale, 1.0f),
                        p36_tensor_scalar_or(m, l->ffn_up_shexp_scale, 1.0f),
                        p36_tensor_scalar_or(m, l->ffn_down_shexp_scale, 1.0f));
                p36_gpu_tensor_free(row_scalar);
                p36_gpu_tensor_free(row_inp);
                p36_gpu_tensor_free(row_mid);
                p36_gpu_tensor_free(row_out);
            }
            if (session_batch && ok) return true;
        }
    }
    if (!shared_first) {
        if ((!routed_done ||
             l->ffn_gate_shexp->type != P36_TENSOR_Q8_0 ||
             l->ffn_up_shexp->type != P36_TENSOR_Q8_0) &&
            !rt->inp_q8_valid &&
            !p36_gpu_quantize_q8_k_tensor(rt->inp_q8, inp, P36_N_EMBD, n_tok)) {
            return false;
        }
        rt->inp_q8_valid = false;
        if (!p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->ffn_gate_shexp, inp, rt->inp_q8, rt->ffn_shared_gate,
                                                      P36_N_EMBD, P36_N_FF_SHARED, n_tok,
                                                      p36_tensor_scalar_or(m, l->ffn_gate_shexp_scale, 1.0f))) {
            return false;
        }
        if (!p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->ffn_up_shexp, inp, rt->inp_q8, rt->ffn_shared_up,
                                                      P36_N_EMBD, P36_N_FF_SHARED, n_tok,
                                                      p36_tensor_scalar_or(m, l->ffn_up_shexp_scale, 1.0f))) {
            return false;
        }
    }
    if (!routed_done &&
        !p36_gpu_moe_ffn_q8_tensor(out, m->map, m->size,
                                   &gate, &up, &down,
                                   rt->ffn_selected, rt->ffn_weights,
                                   il, P36_N_EXPERT_USED, rt->inp_q8, n_tok,
                                   P36_N_EMBD, P36_N_FF_EXP, P36_N_EMBD, P36_N_EXPERT)) {
        return false;
    }
    if (!shared_first) {
        if (!p36_gpu_swiglu_tensor(rt->ffn_shared_mid, rt->ffn_shared_gate, rt->ffn_shared_up,
                                   n_tok * P36_N_FF_SHARED, 0.0f, 1.0f)) {
            return false;
        }
        if (!p36_gpu_tensor_matmul_scaled(m, l->ffn_down_shexp, rt->ffn_shared_mid, rt->ffn_shared_out,
                                          P36_N_FF_SHARED, P36_N_EMBD, n_tok,
                                          p36_tensor_scalar_or(m, l->ffn_down_shexp_scale, 1.0f))) {
            return false;
        }
    }
    /* Shared-expert tail on the host: the CPU compiles "out += shared * g"
     * to one fma after the down projection's scale, so the fused rounding
     * must be reproduced with fmaf() on the unscaled-by-g down output. */
    (void)shared;
    (void)scalar;
    (void)outp;
    if (tail_done) return true;
    return p36_gpu_ffn_tail_tensor(out, rt->ffn_shared_out, rt->ffn_scalar, P36_N_EMBD, n_tok) != 0;
}

static bool p36_forward_ffn_vulkan(p36_session *s,
                                   const p36_layer_weights *l,
                                   uint32_t il,
                                   uint32_t n_tok,
                                   const p36_gpu_tensor *inp,
                                   p36_gpu_tensor *out,
                                   const p36_gpu_tensor *inp_q8_rot) {
    p36_engine *e;
    if (!s) return false;
    e = s->engine;
    return p36_forward_ffn_vulkan_model((p36_vulkan_runtime *)s->runtime,
                                        &e->model,
                                        l,
                                        e->expert_weights_scale,
                                        il,
                                        n_tok,
                                        inp,
                                        out,
                                        inp_q8_rot,
                                        false);
}

/* RoPE stays on the host even on the Vulkan path: the rotated values feed KV
 * storage, so they must match the CPU reference bit for bit, and only the
 * p36_apply_rope_one() body compiled in this unit guarantees that.
 * Token row t rotates at absolute position pos0 + t. */
static bool p36_vulkan_rope_heads(p36_gpu_tensor *x, uint32_t n_head,
                                  uint32_t pos0, uint32_t n_tok,
                                  const uint32_t *positions, bool quality) {
    const char *env = getenv("P36_VK_GPU_ROPE");
    bool use_gpu = !env || !env[0] || env[0] != '0';
    if (positions)
        return p36_gpu_rope_qwen_mrope_rows_tensor(x, n_head,
                                                    positions, n_tok) != 0;
    if (!positions && !quality && use_gpu)
        return p36_gpu_rope_qwen_rows_tensor(x, n_head, pos0, n_tok) != 0;
    p36_vulkan_rope_ctx ctx;
    float *xp;
    float *bounce = NULL;
    uint64_t bytes = (uint64_t)n_tok * n_head * P36_N_HEAD_DIM * sizeof(float);
    if (p36_gpu_tensor_bytes(x) < bytes) return false;
    xp = p36_gpu_tensor_contents_named(x, "submit_wait_host_rope");
    if (!xp) {
        /* Device-local VRAM tensor (e.g. standalone CUDA or discrete Vulkan): bounce through host for M-RoPE. */
        bounce = (float *)malloc((size_t)bytes);
        if (!bounce || !p36_gpu_tensor_read(x, 0, bounce, bytes)) {
            free(bounce);
            return false;
        }
        xp = bounce;
    }
    ctx.x = xp;
    ctx.n_head = n_head;
    ctx.pos0 = pos0;
    ctx.positions = positions;
    if ((uint64_t)n_tok * n_head * P36_N_HEAD_DIM >= 4096u) p36_gpu_parallel_for_rows(n_tok, 2, p36_vulkan_rope_rows, &ctx);
    else p36_vulkan_rope_rows(&ctx, 0, n_tok);
    if (bounce) {
        const bool ok = p36_gpu_tensor_write(x, 0, bounce, bytes) != 0;
        free(bounce);
        return ok;
    }
    return true;
}

static bool p36_vulkan_prepare_attn_heads(p36_gpu_tensor *dst,
                                          const p36_gpu_tensor *src,
                                          const p36_model *m,
                                          const p36_tensor *norm,
                                          uint32_t src_stride,
                                          uint32_t n_head,
                                          uint32_t pos0,
                                          uint32_t n_tok,
                                          const uint32_t *positions,
                                          bool quality) {
    const char *env = getenv("P36_VK_NORM_ROPE");
    bool fused = !env || !env[0] || env[0] != '0';
    if (!positions && !quality && fused) {
        return p36_gpu_rms_norm_rope_qwen_rows_tensor(dst, src,
                                                       m->map, m->size,
                                                       norm->abs_offset,
                                                       src_stride, n_head,
                                                       pos0, n_tok,
                                                       P36_RMS_EPS) != 0;
    }
    if (positions && !quality && fused && p36_gpu_cuda_selected()) {
        return p36_gpu_rms_norm_mrope_qwen_rows_tensor(dst, src,
                                                        m->map, m->size,
                                                        norm->abs_offset,
                                                        src_stride, n_head,
                                                        positions, n_tok,
                                                        P36_RMS_EPS) != 0;
    }
    if (dst != src && !p36_gpu_extract_full_attn_q_tensor_ex(dst, src, n_tok, n_head)) return false;
    if (!p36_gpu_rms_norm_weight_rows_tensor(dst, dst,
                                             m->map, m->size, norm->abs_offset,
                                             P36_N_HEAD_DIM, n_tok * n_head,
                                             P36_RMS_EPS)) {
        return false;
    }
    return p36_vulkan_rope_heads(dst, n_head, pos0, n_tok, positions, quality);
}
#endif
