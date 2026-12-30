/* ---- --qpool option checks -------------------------------------------------------------------------------------------
 * server_qpool_check holds every refusal, so the unit tests can run it without the exit(2) of parse_options. */

#include "p36_config.h"
#if defined(P36_HAVE_CUDA) && !defined(P36_NO_GPU)
#include "p36_gpu.h"
#endif

#define SERVER_QPOOL_MAX_SESSIONS 8   /* QS_MAX_SLOTS of the stage protocol */

/* "HOST:PORT[,HOST:PORT]" -> number of workers (1 or 2), or 0 when the text is not that. */
static int server_qpool_count_workers(const char *list) {
    if (!list || !list[0]) return 0;
    int n = 0;
    const char *p = list;
    for (;;) {
        const char *end = strchr(p, ',');
        size_t len = end ? (size_t)(end - p) : strlen(p);
        const char *colon = NULL;
        for (size_t i = 0; i < len; i++) if (p[i] == ':') colon = p + i;
        if (!colon || colon == p || colon + 1 >= p + len) return 0;
        long port = 0;
        for (const char *d = colon + 1; d < p + len; d++) {
            if (*d < '0' || *d > '9') return 0;
            port = port * 10 + (*d - '0');
            if (port > 65535) return 0;
        }
        if (port < 1) return 0;
        if (++n > 2) return 0;
        if (!end) break;
        p = end + 1;
    }
    return n;
}

/* "C1[,C2]" -> number of cuts (1 or 2) with cuts[] filled, or 0 when the text is not that or the cuts do not increase. */
static int server_qpool_parse_cuts(const char *list, uint32_t cuts[2]) {
    if (!list || !list[0]) return 0;
    int n = 0;
    const char *p = list;
    for (;;) {
        char *end = NULL;
        errno = 0;
        long v = strtol(p, &end, 10);
        if (end == p || errno || v < 1 || v > 1000) return 0;
        if (*end != ',' && *end != '\0') return 0;
        if (n == 2) return 0;
        if (n == 1 && (uint32_t)v <= cuts[0]) return 0;
        cuts[n++] = (uint32_t)v;
        if (*end == '\0') break;
        p = end + 1;
    }
    return n;
}

/* true = ok. Otherwise err holds the refusal and the caller exits 2. The two env values (P36_SERVER_CONTINUOUS,
 * P36_QPOOL_HOP_F16) are passed in so the test does not touch the environment. */
static bool server_qpool_check(const server_config *c, const char *continuous_env, const char *hop_f16_env,
                               char *err, size_t errlen) {
    const p36_engine_options *e = &c->engine;
    if (!e->qpool_addr) {
        const char *needs = e->qpool_cuts ? "--qpool-cuts" : e->qpool_mtp ? "--qpool-mtp" :
                            e->qpool_mtp_fill ? "--qpool-mtp-fill" : e->qpool_parity ? "--parity" :
                            c->qpool_mtp_load ? "--qpool-mtp-load" : NULL;
        if (needs) { snprintf(err, errlen, "%s needs --qpool", needs); return false; }
        return true;
    }
    if (c->qpool_mtp_load) {
        p36_mtp_load_table t;
        char terr[96];
        if (p36_mtp_load_parse(c->qpool_mtp_load, &t, terr, sizeof(terr)) != 0) {
            snprintf(err, errlen, "--qpool-mtp-load '%s': %s", c->qpool_mtp_load, terr);
            return false;
        }
    }
    const int workers = server_qpool_count_workers(e->qpool_addr);
    if (workers == 0) {
        snprintf(err, errlen, "--qpool takes HOST:PORT or HOST:PORT,HOST:PORT (one or two stage workers), got '%s'", e->qpool_addr);
        return false;
    }
    if (e->qpool_cuts) {
        uint32_t cuts[2] = {0, 0};
        const int n = server_qpool_parse_cuts(e->qpool_cuts, cuts);
        if (n == 0) {
            snprintf(err, errlen, "--qpool-cuts takes C1 or C1,C2 (layer numbers, strictly increasing), got '%s'", e->qpool_cuts);
            return false;
        }
        if (n != workers) {
            snprintf(err, errlen, "--qpool-cuts needs one cut per worker: %d worker(s), %d cut(s)", workers, n);
            return false;
        }
    }
    /* --kv-disk-dir works with --qpool: the file keeps this engine's stage record, every worker keeps its own record under
     * the same key in its --ckpt-dir (a worker without one refuses the save, and the store is skipped). */
    if (c->n_models_dirs) {
        snprintf(err, errlen, "--qpool cannot be combined with --models-dir (a model swap would leave the workers on the old model)");
        return false;
    }
    /* --vision / --vision-dir works with --qpool: ViT runs on the coordinator and M-RoPE positions travel via QS_F_POS3. */
    if (e->backend == P36_BACKEND_CPU) {
        snprintf(err, errlen, "--qpool needs the Vulkan backend (the stage forward has no CPU path)");
        return false;
    }
    if (e->pool_connect) {
        snprintf(err, errlen, "--qpool cannot be combined with --pool-connect (that is the Inkling pool)");
        return false;
    }
    if (c->batched_sessions > SERVER_QPOOL_MAX_SESSIONS) {
        snprintf(err, errlen, "--qpool supports at most %d sessions (--batched-session)", SERVER_QPOOL_MAX_SESSIONS);
        return false;
    }
    if (c->batched_sessions > 0 && continuous_env && continuous_env[0] == '0') {
        snprintf(err, errlen, "--qpool with --batched-session needs continuous decode: P36_SERVER_CONTINUOUS=0 is refused");
        return false;
    }
    if (e->qpool_parity && hop_f16_env && hop_f16_env[0] == '1') {
        snprintf(err, errlen, "--parity refuses P36_QPOOL_HOP_F16=1 (the fp16 hop is not bitwise)");
        return false;
    }
    return true;
}

/* llama-server flags with no p36 equivalent (device split, batch sizes, mmap,
 * ...) are accepted with a note; ones that already match p36's behavior are
 * accepted silently.  Typos still fail as unknown options. */
static bool llama_noop_flag(int *i, int argc, char **argv) {
    static const char *const with_value[] = {
        "-b", "--batch-size", "-ub", "--ubatch-size", "--fit", "--fit-target",
        "-sm", "--split-mode", "-mg", "--main-gpu", "-ts", "--tensor-split", "-dev", "--device",
        "-tb", "--threads-batch", "--reasoning-format", "-to", "--timeout", NULL};
    static const char *const bare[] = {
        "--no-mmap", "--mlock", "-nocb", "--no-cont-batching", "--context-shift", "--no-webui",
        "--swa-full", "-kvu", "--kv-unified", "--no-warmup", "--spec-default", "--log-disable", NULL};
    /* Already how p36 behaves: accepted silently. */
    static const char *const same_value[] = {"--cache-reuse", NULL};
    static const char *const same_bare[] = {"--no-context-shift", "-cb", "--cont-batching", NULL};
    const char *a = argv[*i];
    for (const char *const *f = same_value; *f; f++)
        if (!strcmp(a, *f) && *i + 1 < argc) { (*i)++; return true; }
    for (const char *const *f = same_bare; *f; f++)
        if (!strcmp(a, *f)) return true;
    if (!strcmp(a, "-ngl") || !strcmp(a, "--n-gpu-layers") || !strcmp(a, "--gpu-layers")) {
        /* p36 always runs the whole model on the GPU. */
        if (*i + 1 >= argc) return false;
        const char *v = argv[++(*i)];
        if (!strcmp(v, "0"))
            server_log(P36_LOG_DEFAULT, "p36-server: %s 0 ignored: p36 runs the whole model on the GPU (use --cpu for the CPU reference path)", a);
        return true;
    }
    for (const char *const *f = with_value; *f; f++) {
        if (strcmp(a, *f)) continue;
        if (*i + 1 >= argc) return false;  /* let the unknown-option path report it */
        server_log(P36_LOG_DEFAULT, "p36-server: ignoring llama.cpp option %s %s", a, argv[*i + 1]);
        (*i)++;
        return true;
    }
    for (const char *const *f = bare; *f; f++) {
        if (strcmp(a, *f)) continue;
        server_log(P36_LOG_DEFAULT, "p36-server: ignoring llama.cpp option %s", a);
        return true;
    }
    if (!strcmp(a, "-fa") || !strcmp(a, "--flash-attn")) {
        /* bare in older llama.cpp, on|off|auto in newer */
        const char *v = *i + 1 < argc ? argv[*i + 1] : "";
        bool has_v = !strcmp(v, "on") || !strcmp(v, "off") || !strcmp(v, "auto");
        /* p36's attention is always fused; only "off" asks for something else. */
        if (!strcmp(v, "off"))
            server_log(P36_LOG_DEFAULT, "p36-server: %s off ignored: p36 attention is always fused", a);
        if (has_v) (*i)++;
        return true;
    }
    return false;
}

static void server_add_api_key(const char *k) {
    if (!*k) return;
    if (g_n_api_keys >= P36_MAX_API_KEYS) {
        server_log(P36_LOG_DEFAULT, "p36-server: more than %d API keys", P36_MAX_API_KEYS);
        exit(2);
    }
    g_api_keys[g_n_api_keys++] = xstrdup(k);
}

static void server_load_api_key_file(const char *path) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        server_log(P36_LOG_DEFAULT, "p36-server: cannot read %s: %s", path, strerror(errno));
        exit(2);
    }
    char line[512];
    while (fgets(line, sizeof(line), fp)) {
        line[strcspn(line, "\r\n")] = '\0';
        if (line[0]) server_add_api_key(line);
    }
    fclose(fp);
    if (g_n_api_keys == 0) {
        server_log(P36_LOG_DEFAULT, "p36-server: %s holds no API key", path);
        exit(2);
    }
}

static void server_add_cors_origins_csv(const char *csv, const char *opt_name) {
    char *origins = xstrdup(csv);
    int added = 0;
    for (char *o = strtok(origins, ","); o; o = strtok(NULL, ",")) {
        if (!server_add_cors_origin(o)) {
            server_log(P36_LOG_DEFAULT,
                       "p36-server: invalid or too many %s values: %s", opt_name, o);
            free(origins);
            exit(2);
        }
        added++;
    }
    free(origins);
    if (added == 0) {
        server_log(P36_LOG_DEFAULT,
                   "p36-server: %s requires at least one origin", opt_name);
        exit(2);
    }
}

static void server_apply_toml_config(server_config *c, const p36_config_data *t,
                                     const p36_config_data *cli,
                                     bool *cache_type_k_set, bool *cache_type_v_set) {
    const bool is_cpu = c->engine.backend == P36_BACKEND_CPU;
    if (!cli->has_model && t->has_model) {
        c->engine.model_path = xstrdup(t->model);
        c->model_explicit = true;
    }
    if (!cli->has_host && t->has_host) c->host = xstrdup(t->host);
    if (!cli->has_port && t->has_port) c->port = t->port;
    if (!cli->has_ctx && t->has_ctx) {
        c->ctx_auto = t->ctx_auto;
        if (!t->ctx_auto) c->ctx_size = t->ctx_size;
        c->ctx_explicit = true;
    }
    if (!*cache_type_k_set && t->has_cache_type_k) {
        if (!p36_parse_kv_cache_type(t->cache_type_k, &c->engine.cache_type_k)) {
            server_log(P36_LOG_DEFAULT, "p36-server: invalid cache_type_k in config: %s", t->cache_type_k);
            exit(2);
        }
        *cache_type_k_set = true;
    }
    if (!*cache_type_v_set && t->has_cache_type_v) {
        if (!p36_parse_kv_cache_type(t->cache_type_v, &c->engine.cache_type_v)) {
            server_log(P36_LOG_DEFAULT, "p36-server: invalid cache_type_v in config: %s", t->cache_type_v);
            exit(2);
        }
        *cache_type_v_set = true;
    }
    if (!cli->has_prefill_chunk && t->has_prefill_chunk &&
        !p36_config_env_prefill_chunk(is_cpu, NULL)) {
        c->engine.prefill_chunk = t->prefill_chunk;
        c->prefill_explicit = true;
    }
    if (!cli->has_batched_session && t->has_batched_session) {
        c->batched_sessions = t->batched_session;
    }
    if (!cli->has_mtp_draft && t->has_mtp_draft) {
        c->engine.mtp_draft_tokens = t->mtp_draft;
        c->mtp_draft_explicit = true;
    }
    if (!cli->has_mtp_margin && t->has_mtp_margin) c->engine.mtp_margin = t->mtp_margin;
    if (!cli->has_vision && t->has_vision) c->engine.vision_path = xstrdup(t->vision);
    if (!cli->has_mtp && t->has_mtp) c->engine.mtp_path = xstrdup(t->mtp);
    if (!cli->has_chat_template && t->has_chat_template &&
        !p36_config_env_chat_template(NULL)) {
        c->engine.chat_template = xstrdup(t->chat_template);
    }
    if (!cli->has_kv_disk_dir && t->has_kv_disk_dir) c->kv_disk_dir = xstrdup(t->kv_disk_dir);
    if (!cli->has_kv_disk_space_mb && t->has_kv_disk_space_mb) c->kv_disk_space_mb = t->kv_disk_space_mb;
    if (!cli->has_kv_system_checkpoint && t->has_kv_system_checkpoint) {
        c->kv_cache.system_checkpoint = t->kv_system_checkpoint;
    }
    if (!cli->has_mem_guard_mib && t->has_mem_guard_mib &&
        !p36_config_env_mem_guard_mib(NULL)) {
        c->mem_guard_mib = t->mem_guard_mib;
    }
    if (!cli->has_ram_kv_pool_mib && t->has_ram_kv_pool_mib) {
        c->ram_kv_pool_mib = (uint64_t)t->ram_kv_pool_mib;
    }
    if (!cli->has_exit_on_device_loss && t->has_exit_on_device_loss) {
        c->exit_on_device_loss = t->exit_on_device_loss;
    }
    if (!cli->has_cors && t->has_cors) c->enable_cors = t->cors;
    if (!cli->has_cors_origin && t->has_cors_origin) {
        c->enable_cors = true;
        server_add_cors_origins_csv(t->cors_origin, "cors_origin");
    }
    if (!cli->has_api_key_file && t->has_api_key_file) {
        server_load_api_key_file(t->api_key_file);
    }
    if (!cli->has_metrics && t->has_metrics) c->enable_metrics = t->metrics;
    if (!cli->has_slots && t->has_slots) c->enable_slots = t->slots;
    if (!cli->has_warm_weights && t->has_warm_weights) c->engine.warm_weights = t->warm_weights;
    if (!cli->has_ssd_streaming && t->has_ssd_streaming) c->engine.ssd_streaming = t->ssd_streaming;
    if (!cli->has_threads && t->has_threads && !p36_config_env_threads(NULL)) {
        c->engine.n_threads = t->threads;
    }
    if (!c->default_temperature_set && t->has_temp) {
        c->default_temperature = t->temp;
        c->default_temperature_set = true;
    }
    if (!c->default_top_k_set && t->has_top_k) {
        c->default_top_k = t->top_k;
        c->default_top_k_set = true;
    }
    if (!c->default_top_p_set && t->has_top_p) {
        c->default_top_p = t->top_p;
        c->default_top_p_set = true;
    }
    if (!c->default_min_p_set && t->has_min_p) {
        c->default_min_p = t->min_p;
        c->default_min_p_set = true;
    }
    if (!c->default_repeat_penalty_set && t->has_repeat_penalty) {
        c->default_repeat_penalty = t->repeat_penalty;
        c->default_repeat_penalty_set = true;
    }
    if (!cli->has_alias && t->has_alias) {
        char *alias = xstrdup(t->alias);
        alias[strcspn(alias, ",")] = '\0';
        if (alias[0]) g_model_alias = alias;
        else free(alias);
    }
    if (!cli->has_models_dir && t->has_models_dir) {
        c->models_dirs[c->n_models_dirs++] = xstrdup(t->models_dir);
    }
    if (!cli->has_vision_dir && t->has_vision_dir) {
        c->vision_dirs[c->n_vision_dirs++] = xstrdup(t->vision_dir);
    }
    if (!cli->has_trace && t->has_trace) c->trace_path = xstrdup(t->trace);
    if (!cli->has_auto && t->has_auto) c->auto_plan = t->auto_plan;
}

static server_config parse_options(int argc, char **argv) {
    server_config c = {
        .engine = {
            .model_path = P36_DEFAULT_MODEL_PATH,
            .backend = default_server_backend(),
            .mtp_draft_tokens = 1,
            .mtp_margin = 3.0f,
            .lookup_order = 3,
            .lookup_k = 0,
            .pool_grace_s = -1,
        },
        .host = "127.0.0.1",
        .port = 8000,
        .ctx_size = 32768,
        .default_tokens = P36_CONTEXT_MAX,
        .tool_memory_max_ids = P36_TOOL_MEMORY_DEFAULT_MAX_IDS,
        .mixed_prefill_quantum = server_prefill_quantum_default(true),
        .enable_slots = true,
        .mem_guard_mib = -1,
        .ram_kv_pool_mib = 0,
    };
    c.kv_cache = kv_cache_default_options();

    bool directional_steering_scale_set = false;
    bool cache_type_k_set = false;
    bool cache_type_v_set = false;
    bool show_help = false;
    const char *config_path = NULL;
    const char *profile_name = NULL;
    p36_config_data cli_set = {0};
    uint32_t image_min_tokens = P36_IMAGE_MIN_TOKENS_DEFAULT, image_max_tokens = P36_IMAGE_MAX_TOKENS_DEFAULT;
    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (!strcmp(arg, "-h") || !strcmp(arg, "--help")) {
            show_help = true;
        } else if (!strcmp(arg, "--config")) {
            config_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--profile")) {
            profile_name = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "-m") || !strcmp(arg, "--model")) {
            c.engine.model_path = need_arg(&i, argc, argv, arg);
            cli_set.has_model = true;
            c.model_explicit = true;
        P36X(} else if (p36x_pool_option(&i, argc, argv, arg)) {)
        } else if (!strcmp(arg, "--pool-connect")) {
            c.engine.pool_connect = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--pool-spare")) {
            c.engine.pool_spare = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--pool-auth-secret-file")) {
            c.engine.pool_secret_file = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--pool-budget-s")) {
            c.engine.pool_budget_s = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--pool-grace-s")) {
            c.engine.pool_grace_s = parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--pool-ckpt-dir")) {
            c.engine.pool_ckpt_dir = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--pool-ckpt-interval")) {
            c.engine.pool_ckpt_interval = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--pool-ckpt-max-gb")) {
            c.engine.pool_ckpt_max_gb = atof(need_arg(&i, argc, argv, arg));
        } else if (!strcmp(arg, "--pool-cut-end")) {
            c.engine.pool_cut_end = (uint32_t)parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--pool-cut")) {
            c.engine.pool_cut = (uint32_t)parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--qpool")) {
            c.engine.qpool_addr = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--qpool-cuts")) {
            c.engine.qpool_cuts = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--qpool-mtp")) {
            const char *v = need_arg(&i, argc, argv, arg);
            if (!strcmp(v, "on")) c.engine.qpool_mtp = 2;
            else if (!strcmp(v, "off")) c.engine.qpool_mtp = 1;
            else {
                server_log(P36_LOG_DEFAULT, "p36-server: invalid %s value: %s (on or off)", arg, v);
                exit(2);
            }
        } else if (!strcmp(arg, "--qpool-mtp-fill")) {
            const char *v = need_arg(&i, argc, argv, arg);
            if (!strcmp(v, "request")) c.engine.qpool_mtp_fill = 1;
            else if (!strcmp(v, "always")) c.engine.qpool_mtp_fill = 2;
            else {
                server_log(P36_LOG_DEFAULT, "p36-server: invalid %s value: %s (request or always)", arg, v);
                exit(2);
            }
        } else if (!strcmp(arg, "--qpool-mtp-load")) {
            c.qpool_mtp_load = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--parity")) {
            c.engine.qpool_parity = true;
        } else if (!strcmp(arg, "--chat-template") || !strcmp(arg, "--chat-template-file")) {
            c.engine.chat_template = need_arg(&i, argc, argv, arg);
            cli_set.has_chat_template = true;
        } else if (!strcmp(arg, "--vision") || !strcmp(arg, "--mmproj")) {
            c.engine.vision_path = need_arg(&i, argc, argv, arg);
            cli_set.has_vision = true;
        } else if (!strcmp(arg, "--harmonic-sidecar")) {
            c.engine.harmonic_sidecar = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--harmonic-mode")) {
            c.engine.harmonic_mode = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--harmonic-tau3")) {
            c.engine.harmonic_tau3 = parse_float_arg(need_arg(&i, argc, argv, arg), arg, 0.0f, 1e9f);
        } else if (!strcmp(arg, "--harmonic-warmup")) {
            c.engine.harmonic_warmup = parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--harmonic-ema-alpha")) {
            c.engine.harmonic_ema_alpha = parse_float_arg(need_arg(&i, argc, argv, arg), arg, 0.0f, 1.0f);
        } else if (!strcmp(arg, "--harmonic-hard-latch")) {
            int v = parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
            c.engine.harmonic_hard_latch = (v == 0) ? -1 : v;
        } else if (!strcmp(arg, "--harmonic-share-cache")) {
            c.engine.harmonic_share_cache = true;
        } else if (!strcmp(arg, "--mtp")) {
            c.engine.mtp_path = need_arg(&i, argc, argv, arg);
            cli_set.has_mtp = true;
        } else if (!strcmp(arg, "--mtp-draft")) {
            c.engine.mtp_draft_tokens = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
            cli_set.has_mtp_draft = true;
        } else if (!strcmp(arg, "--mtp-margin")) {
            c.engine.mtp_margin = parse_float_arg(need_arg(&i, argc, argv, arg), arg, 0.0f, 1000.0f);
            cli_set.has_mtp_margin = true;
        } else if (!strcmp(arg, "--lookup-order")) {
            c.engine.lookup_order = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--lookup-k")) {
            c.engine.lookup_k = parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "-c") || !strcmp(arg, "--ctx") || !strcmp(arg, "--ctx-size")) {
            /* llama.cpp: 0 = the model's own context; keep p36's default. */
            const char *v = need_arg(&i, argc, argv, arg);
            if (!strcmp(v, "auto")) {
                c.ctx_auto = true;
            } else if (strcmp(v, "0")) {
                c.ctx_auto = false;
                c.ctx_size = parse_int_arg(v, arg);
            }
            cli_set.has_ctx = true;
        } else if (!strcmp(arg, "-ctk") || !strcmp(arg, "--cache-type-k")) {
            if (!p36_parse_kv_cache_type(need_arg(&i, argc, argv, arg), &c.engine.cache_type_k)) {
                server_log(P36_LOG_DEFAULT, "p36-server: invalid cache type for %s", arg);
                exit(2);
            }
            cache_type_k_set = true;
        } else if (!strcmp(arg, "-ctv") || !strcmp(arg, "--cache-type-v")) {
            if (!p36_parse_kv_cache_type(need_arg(&i, argc, argv, arg), &c.engine.cache_type_v)) {
                server_log(P36_LOG_DEFAULT, "p36-server: invalid cache type for %s", arg);
                exit(2);
            }
            cache_type_v_set = true;
        } else if (!strcmp(arg, "-n") || !strcmp(arg, "--tokens") || !strcmp(arg, "--default-tokens") ||
                   !strcmp(arg, "--n-predict") || !strcmp(arg, "--predict")) {
            /* llama.cpp: -1 = unlimited, -2 = until context is full; keep p36's default. */
            const char *v = need_arg(&i, argc, argv, arg);
            if (strcmp(v, "-1") && strcmp(v, "-2")) c.default_tokens = parse_int_arg(v, arg);
        } else if (!strcmp(arg, "--presence-penalty") || !strcmp(arg, "--default-presence-penalty")) {
            c.default_presence_penalty = parse_float_arg(need_arg(&i, argc, argv, arg), arg, -2.0f, 2.0f);
            c.default_presence_penalty_set = true;
        } else if (!strcmp(arg, "--frequency-penalty") || !strcmp(arg, "--default-frequency-penalty")) {
            c.default_frequency_penalty = parse_float_arg(need_arg(&i, argc, argv, arg), arg, -2.0f, 2.0f);
            c.default_frequency_penalty_set = true;
        } else if (!strcmp(arg, "--ban-text")) {
            if (c.n_ban_text == 16) {
                server_log(P36_LOG_DEFAULT, "p36-server: too many --ban-text");
                exit(2);
            }
            c.ban_text[c.n_ban_text++] = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--temp") || !strcmp(arg, "--temperature")) {
            c.default_temperature = parse_float_arg(need_arg(&i, argc, argv, arg), arg, 0.0f, 100.0f);
            c.default_temperature_set = true;
        } else if (!strcmp(arg, "--top-k")) {
            c.default_top_k = parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
            c.default_top_k_set = true;
        } else if (!strcmp(arg, "--top-p")) {
            c.default_top_p = parse_float_arg(need_arg(&i, argc, argv, arg), arg, 0.0f, 1.0f);
            c.default_top_p_set = true;
        } else if (!strcmp(arg, "--min-p")) {
            c.default_min_p = parse_float_arg(need_arg(&i, argc, argv, arg), arg, 0.0f, 1.0f);
            c.default_min_p_set = true;
        } else if (!strcmp(arg, "--repeat-penalty")) {
            c.default_repeat_penalty = parse_float_arg(need_arg(&i, argc, argv, arg), arg, 0.5f, 2.0f);
            c.default_repeat_penalty_set = true;
        } else if (!strcmp(arg, "-t") || !strcmp(arg, "--threads")) {
            c.engine.n_threads = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
            cli_set.has_threads = true;
        } else if (!strcmp(arg, "--f32-fast-wide")) {
            p36_set_gpu_fast_path_env("P36_VK_F32_FAST_WIDE", "1");
        } else if (!strcmp(arg, "--attn-span")) {
            int span = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
            char span_buf[32];
            snprintf(span_buf, sizeof(span_buf), "%d", span);
            p36_set_gpu_fast_path_env("P36_VK_ATTN_SPAN", span_buf);
        } else if (!strcmp(arg, "--prefill-chunk")) {
            c.engine.prefill_chunk = (uint32_t)parse_int_arg(
                    need_arg(&i, argc, argv, arg), arg);
            cli_set.has_prefill_chunk = true;
        } else if (!strcmp(arg, "--host")) {
            c.host = need_arg(&i, argc, argv, arg);
            cli_set.has_host = true;
        } else if (!strcmp(arg, "--port")) {
            c.port = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
            if (c.port > 65535) {
                server_log(P36_LOG_DEFAULT, "p36-server: invalid value for --port: %d (must be 1..65535)", c.port);
                exit(2);
            }
            cli_set.has_port = true;
        } else if (!strcmp(arg, "--trace")) {
            c.trace_path = need_arg(&i, argc, argv, arg);
            cli_set.has_trace = true;
        } else if (!strcmp(arg, "-v") || !strcmp(arg, "--verbose") || !strcmp(arg, "--log-verbose")) {
            if (g_log_level < 1) g_log_level = 1;
        } else if (!strcmp(arg, "--debug")) {
            g_log_level = 2;
        } else if (!strcmp(arg, "--batched-session")) {
            c.batched_sessions = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
            cli_set.has_batched_session = true;
        } else if (!strcmp(arg, "--image-max-tokens")) {
            if (!server_parse_image_tokens_arg(need_arg(&i, argc, argv, arg), &image_max_tokens)) {
                server_log(P36_LOG_DEFAULT, "p36-server: invalid value for %s (1..%u)", arg, P36_IMAGE_MAX_TOKENS_LIMIT);
                exit(2);
            }
        } else if (!strcmp(arg, "--image-min-tokens")) {
            if (!server_parse_image_tokens_arg(need_arg(&i, argc, argv, arg), &image_min_tokens)) {
                server_log(P36_LOG_DEFAULT, "p36-server: invalid value for %s (1..%u)", arg, P36_IMAGE_MAX_TOKENS_LIMIT);
                exit(2);
            }
        } else if (!strcmp(arg, "--mixed-prefill-quantum")) {
            c.mixed_prefill_quantum = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--api-key")) {
            /* Comma-separated, as llama-server takes it. */
            char *keys = xstrdup(need_arg(&i, argc, argv, arg));
            for (char *k = strtok(keys, ","); k; k = strtok(NULL, ",")) server_add_api_key(k);
            cli_set.has_api_key_file = true;
        } else if (!strcmp(arg, "--api-key-file")) {
            server_load_api_key_file(need_arg(&i, argc, argv, arg));
            cli_set.has_api_key_file = true;
        } else if (!strcmp(arg, "--cors")) {
            c.enable_cors = true;
            cli_set.has_cors = true;
        } else if (!strcmp(arg, "--cors-origin")) {
            c.enable_cors = true;
            server_add_cors_origins_csv(need_arg(&i, argc, argv, arg), "--cors-origin");
            cli_set.has_cors = true;
            cli_set.has_cors_origin = true;
        } else if (!strcmp(arg, "--metrics")) {
            c.enable_metrics = true;
            cli_set.has_metrics = true;
        } else if (!strcmp(arg, "--expert-profile")) {
            /* Opt-in per-layer routed-expert histogram; dumps JSON on exit
             * and serves GET /expert-profile.  See docs/expert-profiling.md. */
            c.expert_profile_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--slots")) {
            c.enable_slots = true;
            cli_set.has_slots = true;
        } else if (!strcmp(arg, "--no-slots")) {
            c.enable_slots = false;
            cli_set.has_slots = true;
        } else if (!strcmp(arg, "--nothink") || !strcmp(arg, "--no-think")) {
            g_force_nothink = true;
        } else if (!strcmp(arg, "--kv-disk-dir")) {
            c.kv_disk_dir = need_arg(&i, argc, argv, arg);
            cli_set.has_kv_disk_dir = true;
        } else if (!strcmp(arg, "--models-dir") || !strcmp(arg, "--models")) {
            /* One or more directories: --models A B C (repeatable). */
            int first = c.n_models_dirs;
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                if (c.n_models_dirs == 8) die("--models: at most 8 directories");
                c.models_dirs[c.n_models_dirs++] = argv[++i];
            }
            if (c.n_models_dirs == first) die("--models requires a directory");
            cli_set.has_models_dir = true;
        } else if (!strcmp(arg, "--vision-dir")) {
            int first = c.n_vision_dirs;
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                if (c.n_vision_dirs == 8) die("--vision-dir: at most 8 directories");
                c.vision_dirs[c.n_vision_dirs++] = argv[++i];
            }
            if (c.n_vision_dirs == first) die("--vision-dir requires a directory");
            cli_set.has_vision_dir = true;
        } else if (!strcmp(arg, "--vision-for")) {
            const char *v = need_arg(&i, argc, argv, arg);
            if (!strchr(v, '=')) die("--vision-for expects MODEL_ID=FILE");
            if (c.n_vision_for == 32) die("--vision-for: at most 32 pairs");
            c.vision_for[c.n_vision_for++] = v;
        } else if (!strcmp(arg, "--kv-disk-space-mb")) {
            c.kv_disk_space_mb = (uint64_t)parse_int_arg(need_arg(&i, argc, argv, arg), arg);
            cli_set.has_kv_disk_space_mb = true;
        } else if (!strcmp(arg, "--kv-system-checkpoint")) {
            c.kv_cache.system_checkpoint = true;
            cli_set.has_kv_system_checkpoint = true;
        } else if (!strcmp(arg, "--kv-cache-min-tokens")) {
            c.kv_cache.min_tokens = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--kv-cache-cold-max-tokens")) {
            c.kv_cache.cold_max_tokens = parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--kv-cache-continued-interval-tokens")) {
            c.kv_cache.continued_interval_tokens = parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--kv-cache-boundary-trim-tokens")) {
            c.kv_cache.boundary_trim_tokens = parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--kv-cache-boundary-align-tokens")) {
            c.kv_cache.boundary_align_tokens = parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--kv-cache-reject-different-quant")) {
            c.kv_cache_reject_different_quant = true;
        } else if (!strcmp(arg, "--disable-exact-tool-replay")) {
            c.disable_exact_tool_replay = true;
        } else if (!strcmp(arg, "--tool-memory-max-ids")) {
            c.tool_memory_max_ids = parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--quality")) {
            c.engine.quality = true;
        } else if (!strcmp(arg, "--ssd-streaming")) {
            c.engine.ssd_streaming = true;
            cli_set.has_ssd_streaming = true;
        } else if (!strcmp(arg, "--ssd-streaming-cold")) {
            c.engine.ssd_streaming_cold = true;
        } else if (!strcmp(arg, "--ssd-streaming-cache-experts")) {
            uint32_t experts = 0;
            uint64_t bytes = 0;
            if (!p36_parse_streaming_cache_experts_arg(
                    need_arg(&i, argc, argv, arg), &experts, &bytes)) {
                server_log(P36_LOG_DEFAULT,
                           "p36-server: --ssd-streaming-cache-experts must be a positive count or <number>GB");
                exit(2);
            }
            c.engine.ssd_streaming_cache_experts = experts;
            c.engine.ssd_streaming_cache_bytes = bytes;
        } else if (!strcmp(arg, "--ssd-streaming-full-layers")) {
            c.engine.ssd_streaming = true;
            c.engine.ssd_streaming_full_layers = (uint32_t)
                parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
            c.engine.ssd_streaming_full_layers_set = true;
            cli_set.has_ssd_streaming = true;
        } else if (!strcmp(arg, "--ssd-streaming-preload-experts")) {
            c.engine.ssd_streaming_preload_experts = (uint32_t)
                parse_int_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--nvme-kv-ram-mib")) {
            c.engine.nvme_kv_ram_mib = (uint64_t)parse_nonneg_int_arg(
                need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--nvme-kv-path")) {
            c.engine.nvme_kv_path = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--simulate-used-memory")) {
            if (!p36_parse_gib_arg(need_arg(&i, argc, argv, arg),
                                   &c.engine.simulate_used_memory_bytes)) {
                server_log(P36_LOG_DEFAULT,
                           "p36-server: --simulate-used-memory must be a positive GiB value, e.g. 8GB");
                exit(2);
            }
        } else if (!strcmp(arg, "--dir-steering-file")) {
            c.engine.directional_steering_file = need_arg(&i, argc, argv, arg);
        } else if (!strcmp(arg, "--dir-steering-ffn")) {
            c.engine.directional_steering_ffn = parse_float_arg(need_arg(&i, argc, argv, arg), arg, -100.0f, 100.0f);
            directional_steering_scale_set = true;
        } else if (!strcmp(arg, "--dir-steering-attn")) {
            c.engine.directional_steering_attn = parse_float_arg(need_arg(&i, argc, argv, arg), arg, -100.0f, 100.0f);
            directional_steering_scale_set = true;
        } else if (!strcmp(arg, "--warm-weights")) {
            c.engine.warm_weights = true;
            cli_set.has_warm_weights = true;
        } else if (!strcmp(arg, "--vulkan")) {
            c.engine.backend = P36_BACKEND_VULKAN;
        } else if (!strcmp(arg, "--backend")) {
            c.engine.backend = parse_backend_arg(need_arg(&i, argc, argv, arg), arg);
        } else if (!strcmp(arg, "--cpu")) {
            c.engine.backend = P36_BACKEND_CPU;
        } else if (!strcmp(arg, "--jinja")) {
            c.engine.use_model_template = true;
            c.engine.disable_model_template = false;
        } else if (!strcmp(arg, "--no-jinja")) {
            c.engine.use_model_template = false;
            c.engine.disable_model_template = true;
        } else if (!strcmp(arg, "-s") || !strcmp(arg, "--seed")) {
            /* llama.cpp: -1 = random, which is p36's per-request default. */
            const char *v = need_arg(&i, argc, argv, arg);
            char *end = NULL;
            errno = 0;
            unsigned long long seed = strtoull(v, &end, 10);
            if (!strcmp(v, "-1")) c.default_seed = 0;
            else if (v[0] == '-' || !v[0] || *end || errno) {
                server_log(P36_LOG_DEFAULT, "p36-server: invalid value for %s: %s", arg, v);
                exit(2);
            } else c.default_seed = seed ? (uint64_t)seed : 1;  /* 0 would mean random */
        } else if (!strcmp(arg, "-a") || !strcmp(arg, "--alias")) {
            /* llama.cpp allows a comma-separated list; the first is the id. */
            char *alias = xstrdup(need_arg(&i, argc, argv, arg));
            alias[strcspn(alias, ",")] = '\0';
            g_model_alias = alias[0] ? alias : NULL;
            cli_set.has_alias = true;
        } else if (!strcmp(arg, "-np") || !strcmp(arg, "--parallel")) {
            /* llama.cpp slots = p36 batched sessions; 1 and -1 (auto) keep one. */
            const char *v = need_arg(&i, argc, argv, arg);
            if (strcmp(v, "-1") && strcmp(v, "1")) {
                int n = parse_int_arg(v, arg);
                if (!c.batched_sessions) c.batched_sessions = c.llama_parallel = n;
                cli_set.has_batched_session = true;
            }
        } else if (!strcmp(arg, "--chat-template-kwargs")) {
            const char *v = need_arg(&i, argc, argv, arg);
            request probe = {0};
            bool te = true, gt = false, pt = false;
            p36_think_mode eff = P36_THINK_HIGH;
            const char *q = v;
            bool ok = parse_chat_template_kwargs_ex(&q, &te, &gt, &pt, &eff, &probe);
            request_free(&probe);
            if (!ok) {
                server_log(P36_LOG_DEFAULT, "p36-server: %s needs a JSON object: %s", arg, v);
                exit(2);
            }
            g_default_tmpl_kwargs = v;
        } else if (!strcmp(arg, "--reasoning-budget")) {
            /* llama.cpp: -1 unlimited (default), 0 thinking off, N token cap. */
            const char *v = need_arg(&i, argc, argv, arg);
            if (!strcmp(v, "0")) g_default_thinking_off = true;
            else if (strcmp(v, "-1")) g_default_thinking_budget = parse_int_arg(v, arg);
        } else if (llama_noop_flag(&i, argc, argv)) {
            /* llama.cpp flag with no meaning here; accepted so llama-server
             * command lines run unchanged. */
        } else if (!strcmp(arg, "--plan")) {
            c.plan_only = true;
        } else if (!strcmp(arg, "--auto")) {
            /* Hardware-aware planner: picks KV type, --prefill-chunk,
             * --mtp-draft and --ctx from probed hardware + the memguard
             * plan. Explicit flags stay authoritative. */
            c.auto_plan = true;
            cli_set.has_auto = true;
        } else if (!strcmp(arg, "--mem-guard-mib")) {
            c.mem_guard_mib = parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
            cli_set.has_mem_guard_mib = true;
        } else if (!strcmp(arg, "--ram-kv-pool-mib")) {
            c.ram_kv_pool_mib = (uint64_t)parse_nonneg_int_arg(need_arg(&i, argc, argv, arg), arg);
            cli_set.has_ram_kv_pool_mib = true;
        } else if (!strcmp(arg, "--exit-on-device-loss")) {
            c.exit_on_device_loss = true;
            cli_set.has_exit_on_device_loss = true;
        } else if (!strcmp(arg, "--cuda")) {
#if defined(P36_HAVE_CUDA) && !defined(P36_NO_GPU)
            c.engine.backend = P36_BACKEND_VULKAN;
            p36_gpu_select_cuda(true);
#else
            server_log(P36_LOG_DEFAULT, "p36-server: %s is not supported; use --vulkan or --cpu", arg);
            exit(2);
#endif
        } else {
            server_log(P36_LOG_DEFAULT, "p36-server: unknown option: %s", arg);
            usage(stderr);
            exit(2);
        }
    }
    if (!show_help) {
        if (profile_name && !config_path) {
            server_log(P36_LOG_DEFAULT, "p36-server: --profile requires --config FILE");
            exit(2);
        }
        if (config_path) {
            p36_config_data toml = {0};
            char cfg_err[512];
            if (!p36_config_load_file(config_path, profile_name, &toml, cfg_err, sizeof(cfg_err))) {
                server_log(P36_LOG_DEFAULT, "p36-server: %s", cfg_err);
                exit(2);
            }
            server_apply_toml_config(&c, &toml, &cli_set, &cache_type_k_set, &cache_type_v_set);
            p36_config_free(&toml);
        }
        /* Passing a folder without bcq.json to -m/--model treats it as a
         * multi-model catalog directory (equivalent to --models-dir DIR). */
        if (c.model_explicit && c.engine.model_path &&
            server_is_dir(c.engine.model_path) && !server_is_bcq_dir(c.engine.model_path)) {
            if (c.n_models_dirs == 8) die("--models: at most 8 directories");
            server_log(P36_LOG_DEFAULT,
                       "p36-server: %s is a directory without bcq.json; serving its models (--models-dir)",
                       c.engine.model_path);
            c.models_dirs[c.n_models_dirs++] = c.engine.model_path;
            c.engine.model_path = NULL;
            c.model_explicit = false;
        } else if (c.n_models_dirs > 0 && !c.model_explicit) {
            /* --models-dir without -m starts unloaded (lazy load on client request). */
            c.engine.model_path = NULL;
        }
    }
    if (c.engine.pool_connect && !show_help) {
        if (c.engine.mtp_path || c.engine.mtp_draft_tokens > 1 || c.engine.lookup_k > 1 || c.kv_disk_dir || c.n_models_dirs) {
            server_log(P36_LOG_DEFAULT, "p36-server: --pool-connect cannot be combined with --mtp, --mtp-draft, --lookup-k, --kv-disk-dir or --models-dir "
                       "(they roll sessions back or save engine state that also lives on the worker)");
            exit(2);
        }
        if (P36X(!p36x_cut_waits_for_model() &&) c.engine.pool_cut != 0 && c.engine.pool_cut != 6 && c.engine.pool_cut != 42) {
            server_log(P36_LOG_DEFAULT, "p36-server: --pool-cut must be 6 or 42");
            exit(2);
        }
        if (c.engine.pool_cut_end != 0 && c.engine.pool_cut_end != 42 && c.engine.pool_cut_end != 48) {
            server_log(P36_LOG_DEFAULT, "p36-server: --pool-cut-end must be 42 (ring) or 48 (single cut)");
            exit(2);
        }
        if (c.engine.pool_cut_end == 42 && c.engine.pool_cut > 6) {
            server_log(P36_LOG_DEFAULT, "p36-server: --pool-cut-end 42 needs --pool-cut 6");
            exit(2);
        }
        if (c.batched_sessions > 8) {
            server_log(P36_LOG_DEFAULT, "p36-server: the pool supports at most 8 sessions (--batched-session)");
            exit(2);
        }
    }
    /* llama.cpp's -c is the total across -np slots; p36 gives each batched
     * session its own -c, so split it to keep llama.cpp's memory footprint. */
    if (!c.ctx_auto && c.llama_parallel > 1 && c.batched_sessions == c.llama_parallel)
        c.ctx_size = c.ctx_size / c.llama_parallel > 0 ? c.ctx_size / c.llama_parallel : 1;
    if (!show_help) {
        char qerr[256];
        if (!server_qpool_check(&c, getenv("P36_SERVER_CONTINUOUS"), getenv("P36_QPOOL_HOP_F16"), qerr, sizeof(qerr))) {
            server_log(P36_LOG_DEFAULT, "p36-server: %s", qerr);
            exit(2);
        }
    }
    if (c.engine.pool_spare && !c.engine.pool_connect && !show_help) {
        server_log(P36_LOG_DEFAULT, "p36-server: --pool-spare needs --pool-connect");
        exit(2);
    }
    if (c.kv_cache.system_checkpoint && !c.kv_disk_dir && !show_help) {
        server_log(P36_LOG_DEFAULT, "p36-server: --kv-system-checkpoint requires --kv-disk-dir DIR");
        exit(2);
    }
    if (c.ram_kv_pool_mib > 1048576u && !show_help) {
        server_log(P36_LOG_DEFAULT, "p36-server: --ram-kv-pool-mib supports at most 1048576 MiB");
        exit(2);
    }
    if (show_help) {
        usage(stdout);
        exit(0);
    }
    if (c.kv_cache.cold_max_tokens > 0 &&
        c.kv_cache.cold_max_tokens < c.kv_cache.min_tokens)
    {
        server_log(P36_LOG_DEFAULT,
                   "p36-server: --kv-cache-cold-max-tokens must be 0 or >= --kv-cache-min-tokens");
        exit(2);
    }
    if (c.engine.directional_steering_file && !directional_steering_scale_set) {
        c.engine.directional_steering_ffn = 1.0f;
    }
    if (image_min_tokens > image_max_tokens && image_min_tokens == P36_IMAGE_MIN_TOKENS_DEFAULT)
        image_min_tokens = image_max_tokens;   /* default min follows a low explicit max */
    if (image_min_tokens > image_max_tokens && !show_help) {
        /* an explicit min above max is an error */
        server_log(P36_LOG_DEFAULT, "p36-server: --image-min-tokens %u exceeds --image-max-tokens %u",
                   image_min_tokens, image_max_tokens);
        exit(2);
    }
    if (!show_help) p36_image_cap_set_server(image_min_tokens, image_max_tokens);
    if (!c.ctx_auto && c.ctx_size > P36_CONTEXT_MAX) {
        server_log(P36_LOG_DEFAULT,
                   "p36-server: --ctx must not exceed %d", P36_CONTEXT_MAX);
        exit(2);
    }
    /* Authority flags for the --auto planner: anything set from the CLI or
     * TOML (cache_type_*_set already covers both) beats an --auto choice. */
    if (cli_set.has_ctx) c.ctx_explicit = true;
    c.kv_k_explicit = cache_type_k_set;
    c.kv_v_explicit = cache_type_v_set;
    if (cli_set.has_prefill_chunk) c.prefill_explicit = true;
    if (cli_set.has_mtp_draft) c.mtp_draft_explicit = true;
    if (!cache_type_k_set)
        c.engine.cache_type_k = p36_default_kv_cache_type_k(c.engine.backend, c.engine.ssd_streaming);
    if (!cache_type_v_set)
        c.engine.cache_type_v = p36_default_kv_cache_type_v(c.engine.backend, c.engine.ssd_streaming);
    P36X(p36x_pool_options_done(&c);)
    return c;
}

#ifndef P36_SERVER_TEST
#include "server_19_main.inc"
#else
#include "server_20_tests_stream.inc"
#include "server_21_tests_request_tools.inc"
#include "server_22_tests_gguf_kv.inc"
#include "server_23_tests_http_qpool.inc"
#include "server_24_tests_images_run.inc"
#ifndef P36_SERVER_TEST_NO_MAIN
int main(int argc, char **argv) {
    int cli_rc = p36_cli_require_no_arguments(argc, argv, "p36_server_test");
    if (cli_rc) return cli_rc;
    p36_server_unit_tests_run();
    if (test_failures) {
        fprintf(stderr, "p36-server tests: %d failure(s)\n", test_failures);
        return 1;
    }
    puts("p36-server tests: ok");
    return 0;
}
#endif

#endif
