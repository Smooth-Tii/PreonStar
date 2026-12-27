/* Inkling-2 Adaptive-Harmonic depth scaling: weights, init, exit tokens, token mixing.
 * Split out of core_inkling2.inc (textual include, order matters: see MAP.md). */
/* =========================================================================
 * Inkling-2-Mini (inkling2_loop) model binding, Vulkan runtime, and forward.
 * ========================================================================= */

#define P36_INK_MAX_PHYS 32
#define P36_INK_MAX_LOGICAL 96
#define P36_INK_MAX_BLOCKS 8

typedef struct {
    uint32_t n_phys_layer;
    uint32_t n_logical_layer;
    uint32_t n_embd;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_head_dim;
    uint32_t n_expert;
    uint32_t n_expert_used;
    uint32_t n_ff_exp;
    uint32_t n_vocab_padded;
    uint32_t n_vocab_unpadded;
    uint32_t n_swa;
    uint32_t n_relative;
    uint32_t n_relative_extent;
    uint32_t n_conv;
    uint32_t attn_res_block_size;
    uint32_t loop_start;
    uint32_t loop_end;
    uint32_t loop_count;
    uint32_t loop_gate_rank;
    float rms_eps;
    float qk_clip;
    float rel_clip;
    float log_scale_floor;
    float log_scale_alpha;
    float situ_beta;
    float situ_linear_beta;
    float expert_weights_scale;
    float final_logit_softcapping;
    bool is_swa[P36_INK_MAX_PHYS];
} p36_inkling2_hparams;

/* =========================================================================
 * Adaptive-Harmonic-Inkling-2-Mini (Period-3 T in {3, 6} Orbit-2 sidecar).
 * Matches rapid-mlx/Adaptive-Harmonic-Inkling-2-Mini (2,068,994 params):
 *   modes: stock_t3 | naive_t6 | fixed_t6 | adaptive | adaptive_fast | adaptive_bal | phase_latch
 * ========================================================================= */

typedef enum {
    P36_INK_HARM_OFF = 0,
    P36_INK_HARM_NAIVE_T6,
    P36_INK_HARM_FIXED_T6,
    P36_INK_HARM_ADAPTIVE,
    P36_INK_HARM_PHASE_LATCH,
} p36_ink_harmonic_mode;

typedef struct {
    p36_ink_harmonic_mode mode;
    bool share_cache;
    bool adapt_prefill;
    bool has_weights;
    uint32_t hidden_size;
    uint32_t gate_rank;
    float alpha_scale;
    float tau3;
    int warmup_tokens;
    float ema_alpha;
    int hard_latch_steps;
    int think_enter_id;
    int think_exit_ids[8];
    int n_think_exit_ids;

    float g_h;
    float g_b;
    float tanh_g_h;
    float tanh_g_b;
    float *gate_h_down;     /* [R, 2*D] */
    float *gate_h_up;       /* [D, R] */
    float *gate_h_up_bias;  /* [D] */
    float *gate_b_down;     /* [R, 2*D] */
    float *gate_b_up;       /* [D, R] */
    float *gate_b_up_bias;  /* [D] */
    float *lora_h_down;     /* [R, 3*D] */
    float *lora_h_up;       /* [D, R] */
    float *lora_b_down;     /* [R, 3*D] */
    float *lora_b_up;       /* [D, R] */

    /* Telemetry */
    uint64_t decode_toks;
    uint64_t orbit1_toks;
    uint64_t orbit2_toks;
    uint64_t latched_reqs;
    double s3_sum;
} p36_ink_harmonic_sidecar;

static inline float p36_ink_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16u;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static bool p36_ink_harm_find_json_num(const char *json, const char *key, double *out) {
    if (!json || !key || !out) return false;
    char pat[96];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return false;
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ':') p++;
    char *endp = NULL;
    double v = strtod(p, &endp);
    if (endp == p) return false;
    *out = v;
    return true;
}

static bool p36_ink_harm_extract_tensor(const char *hdr, const uint8_t *data, uint64_t data_len,
                                        const char *name, float *dst, size_t n_elem) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", name);
    const char *p = strstr(hdr, pat);
    if (!p) return false;
    const char *obj = strchr(p + strlen(pat), '{');
    if (!obj) return false;
    const char *end = strchr(obj, '}');
    if (!end) return false;
    size_t obj_len = (size_t)(end - obj + 1);
    char *sub = xmalloc(obj_len + 1);
    memcpy(sub, obj, obj_len);
    sub[obj_len] = '\0';

    int dtype = 0; /* 1=BF16, 2=F16, 3=F32 */
    if (strstr(sub, "\"BF16\"")) dtype = 1;
    else if (strstr(sub, "\"F16\"")) dtype = 2;
    else if (strstr(sub, "\"F32\"")) dtype = 3;

    const char *off_p = strstr(sub, "\"data_offsets\"");
    uint64_t o0 = 0, o1 = 0;
    bool ok_off = false;
    if (off_p) {
        const char *br = strchr(off_p, '[');
        if (br) {
            char *ep1 = NULL, *ep2 = NULL;
            o0 = strtoull(br + 1, &ep1, 10);
            if (ep1 && *ep1) {
                while (*ep1 == ' ' || *ep1 == ',') ep1++;
                o1 = strtoull(ep1, &ep2, 10);
                ok_off = (ep2 != ep1 && o1 > o0 && o1 <= data_len);
            }
        }
    }
    free(sub);
    if (!dtype || !ok_off) return false;
    size_t elem_sz = (dtype == 3) ? 4u : 2u;
    if ((o1 - o0) != (uint64_t)n_elem * elem_sz) return false;
    const uint8_t *src = data + o0;
    if (dtype == 1) {
        const uint16_t *s16 = (const uint16_t *)src;
        for (size_t i = 0; i < n_elem; i++) dst[i] = p36_ink_bf16_to_f32(s16[i]);
    } else if (dtype == 2) {
        const uint16_t *s16 = (const uint16_t *)src;
        for (size_t i = 0; i < n_elem; i++) dst[i] = p36_f16_to_f32(s16[i]);
    } else {
        memcpy(dst, src, n_elem * sizeof(float));
    }
    return true;
}

static bool p36_ink_harm_load_weights(p36_ink_harmonic_sidecar *h, const char *sf_path) {
    FILE *fp = fopen(sf_path, "rb");
    if (!fp) {
        fprintf(stderr, "p36: harmonic sidecar cannot open %s\n", sf_path);
        return false;
    }
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return false; }
    long fsz = ftell(fp);
    if (fsz < 16) { fclose(fp); return false; }
    rewind(fp);
    uint64_t hdr_len = 0;
    if (fread(&hdr_len, 8, 1, fp) != 1 || hdr_len == 0 || hdr_len > (uint64_t)fsz - 8u || hdr_len > (16u << 20)) {
        fclose(fp);
        return false;
    }
    char *hdr = xmalloc((size_t)hdr_len + 1u);
    if (fread(hdr, 1, (size_t)hdr_len, fp) != (size_t)hdr_len) {
        free(hdr); fclose(fp); return false;
    }
    hdr[hdr_len] = '\0';
    uint64_t data_len = (uint64_t)fsz - 8u - hdr_len;
    uint8_t *data = xmalloc((size_t)data_len);
    if (fread(data, 1, (size_t)data_len, fp) != (size_t)data_len) {
        free(hdr); free(data); fclose(fp); return false;
    }
    fclose(fp);

    const size_t D = h->hidden_size;
    const size_t R = h->gate_rank;
    h->gate_h_down    = xmalloc(R * 2u * D * sizeof(float));
    h->gate_h_up      = xmalloc(D * R * sizeof(float));
    h->gate_h_up_bias = xmalloc(D * sizeof(float));
    h->gate_b_down    = xmalloc(R * 2u * D * sizeof(float));
    h->gate_b_up      = xmalloc(D * R * sizeof(float));
    h->gate_b_up_bias = xmalloc(D * sizeof(float));
    h->lora_h_down    = xmalloc(R * 3u * D * sizeof(float));
    h->lora_h_up      = xmalloc(D * R * sizeof(float));
    h->lora_b_down    = xmalloc(R * 3u * D * sizeof(float));
    h->lora_b_up      = xmalloc(D * R * sizeof(float));

    bool ok = true;
    ok &= p36_ink_harm_extract_tensor(hdr, data, data_len, "g_h", &h->g_h, 1);
    ok &= p36_ink_harm_extract_tensor(hdr, data, data_len, "g_b", &h->g_b, 1);
    ok &= p36_ink_harm_extract_tensor(hdr, data, data_len, "gate_h_down.weight", h->gate_h_down, R * 2u * D);
    ok &= p36_ink_harm_extract_tensor(hdr, data, data_len, "gate_h_up.weight",   h->gate_h_up,   D * R);
    ok &= p36_ink_harm_extract_tensor(hdr, data, data_len, "gate_h_up.bias",     h->gate_h_up_bias, D);
    ok &= p36_ink_harm_extract_tensor(hdr, data, data_len, "gate_b_down.weight", h->gate_b_down, R * 2u * D);
    ok &= p36_ink_harm_extract_tensor(hdr, data, data_len, "gate_b_up.weight",   h->gate_b_up,   D * R);
    ok &= p36_ink_harm_extract_tensor(hdr, data, data_len, "gate_b_up.bias",     h->gate_b_up_bias, D);
    ok &= p36_ink_harm_extract_tensor(hdr, data, data_len, "lora_h_down.weight", h->lora_h_down, R * 3u * D);
    ok &= p36_ink_harm_extract_tensor(hdr, data, data_len, "lora_h_up.weight",   h->lora_h_up,   D * R);
    ok &= p36_ink_harm_extract_tensor(hdr, data, data_len, "lora_b_down.weight", h->lora_b_down, R * 3u * D);
    ok &= p36_ink_harm_extract_tensor(hdr, data, data_len, "lora_b_up.weight",   h->lora_b_up,   D * R);
    free(hdr);
    free(data);
    if (!ok) {
        fprintf(stderr, "p36: harmonic sidecar %s missing/mismatched tensor(s)\n", sf_path);
        return false;
    }
    h->tanh_g_h = tanhf(h->g_h);
    h->tanh_g_b = tanhf(h->g_b);
    h->has_weights = true;
    return true;
}

static void p36_inkling2_harmonic_free(p36_engine *e) {
    if (!e || !e->ink_harmonic) return;
    p36_ink_harmonic_sidecar *h = (p36_ink_harmonic_sidecar *)e->ink_harmonic;
    if (h->decode_toks > 0) {
        double frac = (double)h->orbit2_toks / (double)h->decode_toks;
        double mean_p = 3.0 + 3.0 * frac;
        fprintf(stderr,
                "p36: harmonic stats: decode=%" PRIu64 " orbit1=%" PRIu64 " orbit2=%" PRIu64
                " (%.1f%%, mean_passes=%.2f, mean_s3=%.4f, latched=%" PRIu64 ")\n",
                h->decode_toks, h->orbit1_toks, h->orbit2_toks,
                100.0 * frac, mean_p, h->s3_sum / (double)h->decode_toks, h->latched_reqs);
    }
    free(h->gate_h_down);
    free(h->gate_h_up);
    free(h->gate_h_up_bias);
    free(h->gate_b_down);
    free(h->gate_b_up);
    free(h->gate_b_up_bias);
    free(h->lora_h_down);
    free(h->lora_h_up);
    free(h->lora_b_down);
    free(h->lora_b_up);
    free(h);
    e->ink_harmonic = NULL;
}

static const char *p36_ink_harm_mode_name(p36_ink_harmonic_mode m) {
    switch (m) {
    case P36_INK_HARM_NAIVE_T6:    return "naive_t6";
    case P36_INK_HARM_FIXED_T6:    return "fixed_t6";
    case P36_INK_HARM_ADAPTIVE:    return "adaptive";
    case P36_INK_HARM_PHASE_LATCH: return "phase_latch";
    default:                       return "stock_t3";
    }
}

static bool p36_inkling2_harmonic_init(p36_engine *e, const p36_engine_options *opt) {
    p36_inkling2_hparams *hp = (p36_inkling2_hparams *)e->ink_hparams;
    if (!hp) return true;

    g_p36_ink_n_logical = hp->n_logical_layer;
    g_p36_ink_harmonic_active = false;
    g_p36_ink_share_cache = false;

    const char *raw_mode = (opt && opt->harmonic_mode && opt->harmonic_mode[0])
                         ? opt->harmonic_mode : getenv("INKLING2_HARMONIC_MODE");
    const char *raw_sidecar = (opt && opt->harmonic_sidecar && opt->harmonic_sidecar[0])
                            ? opt->harmonic_sidecar : getenv("INKLING2_HARMONIC_SIDECAR");
    const char *env_enable = getenv("INKLING2_HARMONIC_ENABLE");
    bool enabled = (raw_mode && raw_mode[0]) || (raw_sidecar && raw_sidecar[0]) ||
                   (env_enable && env_enable[0] == '1');
    if (!enabled) return true;

    if (!raw_mode || !raw_mode[0]) raw_mode = "phase_latch";
    if (!strcmp(raw_mode, "stock_t3") || !strcmp(raw_mode, "off") || !strcmp(raw_mode, "none")) {
        return true;
    }

    p36_ink_harmonic_mode mode = P36_INK_HARM_OFF;
    bool tau_preset_bal = false;
    if (!strcmp(raw_mode, "naive_t6")) mode = P36_INK_HARM_NAIVE_T6;
    else if (!strcmp(raw_mode, "fixed_t6")) mode = P36_INK_HARM_FIXED_T6;
    else if (!strcmp(raw_mode, "phase_latch")) { mode = P36_INK_HARM_PHASE_LATCH; tau_preset_bal = true; }
    else if (!strcmp(raw_mode, "adaptive") || !strcmp(raw_mode, "adaptive_fast")) mode = P36_INK_HARM_ADAPTIVE;
    else if (!strcmp(raw_mode, "adaptive_bal") || !strcmp(raw_mode, "adaptive_balanced")) {
        mode = P36_INK_HARM_ADAPTIVE; tau_preset_bal = true;
    } else {
        fprintf(stderr, "p36: unsupported --harmonic-mode=%s\n", raw_mode);
        return false;
    }

    p36_ink_harmonic_sidecar *h = xcalloc(1, sizeof(*h));
    h->mode = mode;
    h->hidden_size = hp->n_embd;
    h->gate_rank = hp->loop_gate_rank ? hp->loop_gate_rank : 64u;
    h->alpha_scale = 2.0f;
    h->warmup_tokens = 768;
    h->ema_alpha = 0.08f;
    h->hard_latch_steps = 2048;
    h->think_enter_id = 200008;
    static const int default_exits[6] = { 200004, 200024, 200049, 200057, 200006, 200010 };
    memcpy(h->think_exit_ids, default_exits, sizeof(default_exits));
    h->n_think_exit_ids = 6;

    const char *env_share = getenv("INKLING2_HARMONIC_SHARE_CACHE");
    h->share_cache = (opt && opt->harmonic_share_cache) || (env_share && env_share[0] == '1');
    const char *env_ap = getenv("INKLING2_HARMONIC_ADAPTIVE_PREFILL");
    h->adapt_prefill = (env_ap && env_ap[0] == '1');

    char sf_buf[1024] = {0};
    char mf_buf[1024] = {0};
    if (mode != P36_INK_HARM_NAIVE_T6) {
        if (!raw_sidecar || !raw_sidecar[0]) {
            /* Auto-probe inside model directory (BCQ container) or shared default location. */
            struct stat st;
            if (opt && opt->model_path) {
                snprintf(sf_buf, sizeof(sf_buf), "%s/inkling2_harmonic_adapter.safetensors", opt->model_path);
                if (stat(sf_buf, &st) != 0 || !S_ISREG(st.st_mode)) sf_buf[0] = '\0';
            }
            if (!sf_buf[0]) {
                const char *home = getenv("HOME");
                if (home) {
                    snprintf(sf_buf, sizeof(sf_buf), "%s/bcq-models/shared/inkling2-harmonic/inkling2_harmonic_adapter.safetensors", home);
                    if (stat(sf_buf, &st) != 0 || !S_ISREG(st.st_mode)) sf_buf[0] = '\0';
                }
            }
            if (!sf_buf[0]) {
                fprintf(stderr, "p36: --harmonic-mode %s requires --harmonic-sidecar <path|dir>\n", raw_mode);
                free(h);
                return false;
            }
        } else if (strcmp(raw_sidecar, "zero_init") != 0) {
            struct stat st;
            if (stat(raw_sidecar, &st) == 0 && S_ISDIR(st.st_mode)) {
                snprintf(sf_buf, sizeof(sf_buf), "%s/inkling2_harmonic_adapter.safetensors", raw_sidecar);
                snprintf(mf_buf, sizeof(mf_buf), "%s/inkling2_harmonic_adapter.json", raw_sidecar);
            } else {
                snprintf(sf_buf, sizeof(sf_buf), "%s", raw_sidecar);
            }
        }
        if (sf_buf[0] && !mf_buf[0]) {
            const char *slash = strrchr(sf_buf, '/');
            if (slash) {
                size_t dlen = (size_t)(slash - sf_buf);
                if (dlen + 36 < sizeof(mf_buf)) {
                    memcpy(mf_buf, sf_buf, dlen);
                    snprintf(mf_buf + dlen, sizeof(mf_buf) - dlen, "/inkling2_harmonic_adapter.json");
                }
            } else {
                snprintf(mf_buf, sizeof(mf_buf), "inkling2_harmonic_adapter.json");
            }
        }
    }

    double tau3_bal = 1.457849, tau3_fast = 1.522414, tau3_latch = 1.457849;
    if (mf_buf[0]) {
        FILE *mfp = fopen(mf_buf, "rb");
        if (mfp) {
            fseek(mfp, 0, SEEK_END);
            long msz = ftell(mfp);
            if (msz > 0 && msz < 65536) {
                rewind(mfp);
                char *mj = xmalloc((size_t)msz + 1u);
                if (fread(mj, 1, (size_t)msz, mfp) == (size_t)msz) {
                    mj[msz] = '\0';
                    double v = 0;
                    if (p36_ink_harm_find_json_num(mj, "alpha_scale", &v) && v > 0) h->alpha_scale = (float)v;
                    if (p36_ink_harm_find_json_num(mj, "gate_rank", &v) && v > 0) h->gate_rank = (uint32_t)v;
                    if (p36_ink_harm_find_json_num(mj, "tau3_bal", &v)) tau3_bal = v;
                    if (p36_ink_harm_find_json_num(mj, "tau3_fast", &v)) tau3_fast = v;
                    if (p36_ink_harm_find_json_num(mj, "tau3_latch", &v)) tau3_latch = v;
                    if (p36_ink_harm_find_json_num(mj, "latch_warmup_tokens", &v) && v >= 0) h->warmup_tokens = (int)v;
                    if (p36_ink_harm_find_json_num(mj, "ema_alpha", &v) && v > 0) h->ema_alpha = (float)v;
                    if (p36_ink_harm_find_json_num(mj, "hard_latch_steps", &v) && v >= 0) h->hard_latch_steps = (int)v;
                }
                free(mj);
            }
            fclose(mfp);
        }
    }

    if (mode == P36_INK_HARM_PHASE_LATCH) h->tau3 = (float)tau3_latch;
    else h->tau3 = (float)(tau_preset_bal ? tau3_bal : tau3_fast);

    const char *env_tau3 = getenv("INKLING2_HARMONIC_TAU3");
    if (opt && opt->harmonic_tau3 > 0.0f) {
        h->tau3 = opt->harmonic_tau3;
    } else if (env_tau3 && env_tau3[0] && strcmp(env_tau3, "auto") != 0) {
        if (!strcmp(env_tau3, "fast")) h->tau3 = (float)tau3_fast;
        else if (!strcmp(env_tau3, "bal") || !strcmp(env_tau3, "balanced")) h->tau3 = (float)tau3_bal;
        else h->tau3 = (float)atof(env_tau3);
    }
    if (h->tau3 >= 1e6f) h->adapt_prefill = true;

    const char *env_wu = getenv("INKLING2_HARMONIC_LATCH_WARMUP");
    if (opt && opt->harmonic_warmup > 0) h->warmup_tokens = opt->harmonic_warmup;
    else if (env_wu && env_wu[0]) h->warmup_tokens = atoi(env_wu);

    const char *env_ema = getenv("INKLING2_HARMONIC_EMA_ALPHA");
    if (opt && opt->harmonic_ema_alpha > 0.0f) h->ema_alpha = opt->harmonic_ema_alpha;
    else if (env_ema && env_ema[0]) h->ema_alpha = (float)atof(env_ema);

    const char *env_hl = getenv("INKLING2_HARMONIC_HARD_LATCH_STEPS");
    if (opt && opt->harmonic_hard_latch != 0) h->hard_latch_steps = (opt->harmonic_hard_latch < 0) ? 0 : opt->harmonic_hard_latch;
    else if (env_hl && env_hl[0]) h->hard_latch_steps = atoi(env_hl);

    if (mode != P36_INK_HARM_NAIVE_T6 && sf_buf[0]) {
        if (!p36_ink_harm_load_weights(h, sf_buf)) {
            free(h->gate_h_down); free(h->gate_h_up); free(h->gate_h_up_bias);
            free(h->gate_b_down); free(h->gate_b_up); free(h->gate_b_up_bias);
            free(h->lora_h_down); free(h->lora_h_up);
            free(h->lora_b_down); free(h->lora_b_up);
            free(h);
            return false;
        }
    }

    /* Upgrade logical loop depth from T=3 (48 visits) to T=6 (84 visits). */
    if (hp->loop_count == 3u) {
        uint32_t n_core = hp->loop_end - hp->loop_start;
        hp->loop_count = 6u;
        hp->n_logical_layer = hp->n_phys_layer + 5u * n_core;
    }
    e->ink_harmonic = h;
    g_p36_ink_n_logical = hp->n_logical_layer;
    g_p36_ink_harmonic_active = true;
    g_p36_ink_share_cache = h->share_cache;

    fprintf(stderr,
            "p36: Adaptive-Harmonic-Inkling-2-Mini enabled (mode=%s, logical=%u, share_cache=%d, "
            "tau3=%.6f, g_h=%.5f, g_b=%.5f, warmup=%d, ema_alpha=%.3f, hard_latch=%d)\n",
            p36_ink_harm_mode_name(h->mode), hp->n_logical_layer, h->share_cache ? 1 : 0,
            h->tau3, h->g_h, h->g_b, h->warmup_tokens, h->ema_alpha, h->hard_latch_steps);
    return true;
}

static bool p36_ink_harm_is_exit_token(const p36_ink_harmonic_sidecar *h, int tok) {
    for (int i = 0; i < h->n_think_exit_ids; i++) {
        if (tok == h->think_exit_ids[i]) return true;
    }
    return false;
}

static P36_MAYBE_UNUSED bool p36_ink_harm_scan_phase(const p36_ink_harmonic_sidecar *h, const int *tokens,
                                    uint32_t n_tok, bool prev_in_thinking, bool is_cont) {
    if (!tokens || n_tok == 0) return is_cont ? prev_in_thinking : false;
    int last_enter = -1, last_exit = -1;
    for (uint32_t i = 0; i < n_tok; i++) {
        if (tokens[i] == h->think_enter_id) last_enter = (int)i;
        else if (p36_ink_harm_is_exit_token(h, tokens[i])) last_exit = (int)i;
    }
    if (last_enter < 0 && last_exit < 0) return is_cont ? prev_in_thinking : false;
    return last_enter > last_exit;
}

static void p36_ink_harm_rms_unit(const float *x, float *out, uint32_t D) {
    double ss = 0.0;
    for (uint32_t i = 0; i < D; i++) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)D) + 1.0e-6f);
    for (uint32_t i = 0; i < D; i++) out[i] = x[i] * inv;
}

/* Exact F32 implementation of Orbit2HarmonicSidecarPT.mix_orbit2 for one token. */
static P36_MAYBE_UNUSED void p36_ink_harm_mix_token(const p36_ink_harmonic_sidecar *h,
                                   const float *h1, const float *b1,
                                   const float *h2, const float *b2,
                                   float *h_out, float *b12_norm_out) {
    const uint32_t D = h->hidden_size;
    const uint32_t R = h->gate_rank;
    float *dh = xmalloc(D * sizeof(float));
    float *db = xmalloc(D * sizeof(float));
    float *u1 = xmalloc(D * sizeof(float));
    float *ub1 = xmalloc(D * sizeof(float));
    float *udh = xmalloc(D * sizeof(float));
    float *udb = xmalloc(D * sizeof(float));
    float *feat_gh = xmalloc(2u * D * sizeof(float));
    float *feat_gb = xmalloc(2u * D * sizeof(float));
    float *feat3   = xmalloc(3u * D * sizeof(float));
    float *b12_raw = xmalloc(D * sizeof(float));
    float z_gh[128], z_gb[128], z_lh[128], z_lb[128];

    for (uint32_t i = 0; i < D; i++) {
        dh[i] = h2[i] - h1[i];
        db[i] = b2[i] - b1[i];
    }
    p36_ink_harm_rms_unit(h1, u1, D);
    p36_ink_harm_rms_unit(b1, ub1, D);
    p36_ink_harm_rms_unit(dh, udh, D);
    p36_ink_harm_rms_unit(db, udb, D);

    memcpy(feat_gh, u1, D * sizeof(float));
    memcpy(feat_gh + D, udh, D * sizeof(float));
    memcpy(feat_gb, ub1, D * sizeof(float));
    memcpy(feat_gb + D, udb, D * sizeof(float));
    memcpy(feat3, u1, D * sizeof(float));
    memcpy(feat3 + D, udh, D * sizeof(float));
    memcpy(feat3 + 2u * D, udb, D * sizeof(float));

    const uint32_t D2 = 2u * D;
    const uint32_t D3 = 3u * D;
    for (uint32_t r = 0; r < R; r++) {
        const float *wgh = h->gate_h_down + (size_t)r * D2;
        const float *wgb = h->gate_b_down + (size_t)r * D2;
        const float *wlh = h->lora_h_down + (size_t)r * D3;
        const float *wlb = h->lora_b_down + (size_t)r * D3;
        float s_gh = 0.0f, s_gb = 0.0f, s_lh = 0.0f, s_lb = 0.0f;
        for (uint32_t j = 0; j < D2; j++) {
            s_gh += wgh[j] * feat_gh[j];
            s_gb += wgb[j] * feat_gb[j];
        }
        for (uint32_t j = 0; j < D3; j++) {
            s_lh += wlh[j] * feat3[j];
            s_lb += wlb[j] * feat3[j];
        }
        z_gh[r] = s_gh / (1.0f + expf(-s_gh));
        z_gb[r] = s_gb / (1.0f + expf(-s_gb));
        z_lh[r] = s_lh / (1.0f + expf(-s_lh));
        z_lb[r] = s_lb / (1.0f + expf(-s_lb));
    }

    for (uint32_t i = 0; i < D; i++) {
        const float *ugh = h->gate_h_up + (size_t)i * R;
        const float *ugb = h->gate_b_up + (size_t)i * R;
        const float *ulh = h->lora_h_up + (size_t)i * R;
        const float *ulb = h->lora_b_up + (size_t)i * R;
        float g_h_pre = h->gate_h_up_bias[i];
        float g_b_pre = h->gate_b_up_bias[i];
        float lh = 0.0f, lb = 0.0f;
        for (uint32_t r = 0; r < R; r++) {
            g_h_pre += ugh[r] * z_gh[r];
            g_b_pre += ugb[r] * z_gb[r];
            lh += ulh[r] * z_lh[r];
            lb += ulb[r] * z_lb[r];
        }
        float ah = h->alpha_scale / (1.0f + expf(-g_h_pre));
        float ab = h->alpha_scale / (1.0f + expf(-g_b_pre));
        h_out[i]   = h1[i] + h->tanh_g_h * (ah * dh[i]) + lh;
        b12_raw[i] = b1[i] + h->tanh_g_b * (ab * db[i]) + lb;
    }
    p36_ink_harm_rms_unit(b12_raw, b12_norm_out, D);

    free(dh); free(db); free(u1); free(ub1); free(udh); free(udb);
    free(feat_gh); free(feat_gb); free(feat3); free(b12_raw);
}

typedef struct {
    p36_tensor *attn_norm;
    p36_tensor *attn_q_inp_norm;
    p36_tensor *attn_k_inp_norm;
    p36_tensor *attn_v_inp_norm;
    p36_tensor *attn_k_conv_proj;
    p36_tensor *attn_v_conv_proj;
    p36_tensor *attn_q;
    p36_tensor *attn_k;
    p36_tensor *attn_v;
    p36_tensor *attn_output;
    p36_tensor *attn_gate;
    p36_tensor *attn_q_clip;
    p36_tensor *attn_sink_proj;
    p36_tensor *attn_rel;
    p36_tensor *attn_rel_bias;
    p36_tensor *attn_rel_clip;
    p36_tensor *attn_k_conv;
    p36_tensor *attn_v_conv;
    p36_tensor *attn_post_conv;
    p36_tensor *ffn_post_conv;
    p36_tensor *attn_res_query;
    p36_tensor *ffn_res_query;
    p36_tensor *ffn_norm;
    p36_tensor *ffn_gate_inp;
    p36_tensor *exp_probs_b;
    p36_tensor *ffn_gate_up_exps;
    p36_tensor *ffn_gate_up_exps_scale;
    p36_tensor *ffn_down_exps;
    p36_tensor *ffn_down_exps_scale;
    p36_tensor *loop_msg_query;
    p36_tensor *loop_down[4];
    p36_tensor *loop_forget[4];
    p36_tensor *loop_gain[4];
} p36_inkling2_layer_weights;

typedef struct {
    p36_tensor *token_embd;
    p36_tensor *token_embd_norm;
    p36_tensor *output;
    p36_tensor *output_norm;
    p36_tensor *output_res_query;
    p36_tensor *loop_res_query;
    p36_tensor *loop_kv_res_query;
    p36_inkling2_layer_weights layer[P36_INK_MAX_PHYS];
} p36_inkling2_weights;
