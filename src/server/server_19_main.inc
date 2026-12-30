/* the p36-server main() (normal build).
 * Split out of server_18_parse_options.inc (textual include, order matters: see MAP.md). */
#include "p36_load_prof.h"
#include "p36_autoplan.h"
typedef struct {
    p36_backend backend;
    uint32_t prefill_chunk;
    p36_kv_cache_type cache_type_k;
    p36_kv_cache_type cache_type_v;
} server_plan_ctx_ud;

static p36_mem_kv_type server_mem_kv_type(p36_kv_cache_type t) {
    switch (t) {
    case P36_KV_CACHE_F16: return P36_MEM_KV_F16;
    case P36_KV_CACHE_Q8_0: return P36_MEM_KV_Q8_0;
    case P36_KV_CACHE_Q4_0: return P36_MEM_KV_Q4_0;
    case P36_KV_CACHE_SEALKV4: return P36_MEM_KV_SEALKV4;
    case P36_KV_CACHE_SEALKV2: return P36_MEM_KV_SEALKV2;
    default: return P36_MEM_KV_F16;
    }
}

static p36_mem_ctx_est server_plan_ctx_cb(int ctx_size, void *ud) {
    const server_plan_ctx_ud *u = (const server_plan_ctx_ud *)ud;
    p36_context_memory m = p36_context_memory_estimate_configured(
        u->backend, ctx_size, u->prefill_chunk, u->cache_type_k, u->cache_type_v);
    p36_mem_ctx_est out = {
        .total_bytes = m.total_bytes,
        .raw_bytes = m.raw_bytes,
        .compressed_bytes = m.compressed_bytes,
        .scratch_bytes = m.scratch_bytes,
        .prefill_cap = m.prefill_cap,
    };
    return out;
}

static p36_mem_plan_input server_make_plan_input(const server_config *cfg,
                                                 server_plan_ctx_ud *cud) {
    cud->backend = cfg->engine.backend;
    cud->prefill_chunk = cfg->engine.prefill_chunk;
    cud->cache_type_k = cfg->engine.cache_type_k;
    cud->cache_type_v = cfg->engine.cache_type_v;
    uint64_t nvme_mib = cfg->engine.nvme_kv_ram_mib;
    if (nvme_mib == 0) {
        const char *env = getenv("P36_NVME_KV_RAM_MIB");
        if (env && env[0]) {
            char *end = NULL;
            errno = 0;
            unsigned long long v = strtoull(env, &end, 10);
            if (errno == 0 && end != env && *end == '\0' && env[0] != '-') {
                nvme_mib = (uint64_t)v;
            }
        }
    }
    uint64_t nvme_bytes = (nvme_mib > UINT64_MAX / 1048576ULL)
                              ? UINT64_MAX
                              : nvme_mib * 1048576ULL;
    p36_mem_plan_input pin = {
        .model_path = cfg->engine.model_path,
        .vision_path = cfg->engine.vision_path,
        .mtp_path = cfg->engine.mtp_path,
        .backend_name = p36_backend_name(cfg->engine.backend),
        .is_cpu = cfg->engine.backend == P36_BACKEND_CPU,
        .ssd_streaming = cfg->engine.ssd_streaming,
        .ctx_auto = cfg->ctx_auto,
        .cache_type_k = server_mem_kv_type(cfg->engine.cache_type_k),
        .cache_type_v = server_mem_kv_type(cfg->engine.cache_type_v),
        .ctx_size = cfg->ctx_size,
        .prefill_chunk = cfg->engine.prefill_chunk,
        .slot_count = cfg->batched_sessions > 0 ? cfg->batched_sessions : 1,
        .mtp_draft_tokens = cfg->engine.mtp_draft_tokens,
        .guard_bytes = p36_mem_guard_resolve_bytes(cfg->mem_guard_mib),
        .ram_kv_pool_bytes = cfg->ram_kv_pool_mib * 1048576ULL,
        .nvme_kv_ram_bytes = nvme_bytes,
        /* Only invoke the engine's estimator on CPU; on Vulkan it opens a device to probe gfx1013. */
        .ctx_fn = (cfg->engine.backend == P36_BACKEND_CPU) ? server_plan_ctx_cb : NULL,
        .ctx_ud = cud,
    };
    return pin;
}

static p36_kv_cache_type server_kv_cache_type_from_mem(p36_mem_kv_type t) {
    switch (t) {
    case P36_MEM_KV_Q8_0: return P36_KV_CACHE_Q8_0;
    case P36_MEM_KV_Q4_0: return P36_KV_CACHE_Q4_0;
    case P36_MEM_KV_SEALKV4: return P36_KV_CACHE_SEALKV4;
    case P36_MEM_KV_SEALKV2: return P36_KV_CACHE_SEALKV2;
    default: return P36_KV_CACHE_F16;
    }
}

/* Resolve --auto: probe host memory and (on Vulkan) the GPU, choose the KV
 * cache type / --prefill-chunk / --mtp-draft / --ctx from the probed hardware
 * plus the memguard plan, apply every choice that is not explicit, and print
 * the --plan-style readout to readout_fp. Explicit CLI/env/TOML values stay
 * authoritative. Returns 0 on success; logs and returns 1 on failure. */
static int server_resolve_auto(server_config *cfg, FILE *readout_fp) {
    const bool is_cpu = cfg->engine.backend == P36_BACKEND_CPU;
    char perr[256];

    p36_auto_hw_info hw;
    p36_auto_probe(&hw, !is_cpu);
    hw.is_cpu = is_cpu;

    /* Model facts first: the MTP candidate only makes sense when the model
     * actually carries an MTP shard (or --mtp was passed); the memguard
     * estimator otherwise counts draft>1 as MTP memory on plain GGUF models. */
    p36_mem_model_stats mstats;
    if (!p36_mem_inspect_model(cfg->engine.model_path, &mstats, perr, sizeof(perr))) {
        server_log(P36_LOG_ERROR, "p36-server: --auto: %s", perr);
        return 1;
    }
    const bool mtp_possible = mstats.has_mtp_shard ||
        (cfg->engine.mtp_path && cfg->engine.mtp_path[0]);

    const bool resolve_ctx = !cfg->ctx_explicit || cfg->ctx_auto;
    const int saved_mtp_draft = cfg->engine.mtp_draft_tokens;
    const bool saved_ctx_auto = cfg->ctx_auto;
    if (!cfg->mtp_draft_explicit && mtp_possible)
        cfg->engine.mtp_draft_tokens = P36_AUTO_MTP_DRAFT_CANDIDATE;
    cfg->ctx_auto = resolve_ctx;

    /* Candidate plan: current KV types / prefill chunk, MTP candidate depth,
     * ctx auto-sized, so max_safe_ctx and the verdict reflect what --auto
     * would run. */
    server_plan_ctx_ud cud;
    p36_mem_plan_input pin = server_make_plan_input(cfg, &cud);
    p36_mem_plan cand;
    if (!p36_mem_build_plan(&pin, NULL, &cand, perr, sizeof(perr))) {
        server_log(P36_LOG_ERROR, "p36-server: --auto: %s", perr);
        cfg->engine.mtp_draft_tokens = saved_mtp_draft;
        cfg->ctx_auto = saved_ctx_auto;
        return 1;
    }

    p36_auto_input in;
    memset(&in, 0, sizeof(in));
    in.hw = &hw;
    in.model_arch_name = cand.model.arch_name;
    in.model_has_mtp_shard = cand.model.has_mtp_shard;
    in.mtp_path_set = cfg->engine.mtp_path && cfg->engine.mtp_path[0];
    in.model_max_ctx_train = cand.model.max_ctx_train;
    in.plan_has_mem = cand.has_mem && cand.mem.has_mem_available;
    in.plan_verdict = cand.verdict;
    in.plan_mem_available_bytes = cand.mem.mem_available_bytes;
    in.plan_headroom_bytes = cand.safety_headroom_bytes;
    in.plan_total_estimated_bytes = cand.total_estimated_bytes;
    in.plan_max_safe_ctx = cand.max_safe_ctx;
    in.is_cpu = is_cpu;
    in.ssd_streaming = cfg->engine.ssd_streaming;
    in.quality = cfg->engine.quality;
    in.ctx_explicit = cfg->ctx_explicit;
    in.ctx_auto = saved_ctx_auto;
    in.ctx_size = cfg->ctx_size;
    in.kv_k_explicit = cfg->kv_k_explicit;
    in.kv_v_explicit = cfg->kv_v_explicit;
    in.cur_kv_k = server_mem_kv_type(cfg->engine.cache_type_k);
    in.cur_kv_v = server_mem_kv_type(cfg->engine.cache_type_v);
    in.prefill_explicit = cfg->prefill_explicit;
    in.cur_prefill_chunk = cfg->engine.prefill_chunk;
    in.prefill_env_set = p36_config_env_prefill_chunk(is_cpu, NULL);
    in.mtp_draft_explicit = cfg->mtp_draft_explicit;
    in.cur_mtp_draft = saved_mtp_draft;
    in.mtp_candidate = P36_AUTO_MTP_DRAFT_CANDIDATE;
    in.strict_parity_env = getenv("P36_VK_STRICT_PARITY") != NULL;

    p36_auto_choices ch;
    p36_auto_choose(&in, &ch);

    /* Apply the choices; explicit ones already equal the current values. */
    cfg->engine.cache_type_k = server_kv_cache_type_from_mem(ch.kv_k);
    cfg->engine.cache_type_v = server_kv_cache_type_from_mem(ch.kv_v);
    cfg->engine.prefill_chunk = ch.prefill_chunk;
    cfg->engine.mtp_draft_tokens = ch.mtp_draft;
    cfg->ctx_auto = ch.ctx_resolve;

    /* Final plan rebuilt with the chosen values. */
    p36_mem_plan_input pin2 = server_make_plan_input(cfg, &cud);
    p36_mem_plan final;
    if (!p36_mem_build_plan(&pin2, NULL, &final, perr, sizeof(perr))) {
        server_log(P36_LOG_ERROR, "p36-server: --auto: %s", perr);
        return 1;
    }

    if (ch.ctx_resolve) {
        if (!final.has_mem || !final.mem.has_mem_available) {
            server_log(P36_LOG_ERROR,
                       "p36-server: --auto: cannot read /proc/meminfo (MemAvailable); pass an explicit --ctx N");
            return 1;
        }
        if (final.ctx_auto_failed || final.resolved_ctx < P36_MEM_CTX_AUTO_MIN) {
            const double mib = 1024.0 * 1024.0;
            server_log(P36_LOG_ERROR,
                       "p36-server: --auto: cannot fit minimum %u tokens "
                       "(MemAvailable=%.0f MiB, min_est=%.0f MiB, headroom=%.0f MiB [%.0f MiB guard + %.0f MiB spike cushion]); "
                       "try --ssd-streaming, a smaller quant, --mtp-draft 1, or fewer --batched-session slots",
                       (unsigned)P36_MEM_CTX_AUTO_MIN,
                       (double)final.mem.mem_available_bytes / mib,
                       (double)final.total_estimated_bytes / mib,
                       (double)final.safety_headroom_bytes / mib,
                       (double)final.guard_bytes / mib,
                       (double)final.spike_cushion_bytes / mib);
            return 1;
        }
        cfg->ctx_size = (int)final.resolved_ctx;
        server_log(P36_LOG_DEFAULT,
                   "p36-server: resolved --ctx auto -> %d tokens (MemAvailable=%.0f MiB, est=%.0f MiB, headroom=%.0f MiB)",
                   cfg->ctx_size,
                   (double)final.mem.mem_available_bytes / (1024.0 * 1024.0),
                   (double)final.total_estimated_bytes / (1024.0 * 1024.0),
                   (double)final.safety_headroom_bytes / (1024.0 * 1024.0));
    } else {
        /* Explicit --ctx N: honor it, with the usual oversized-ctx warning. */
        char wmsg[320];
        if (p36_mem_explicit_ctx_warning(&pin2, &final, wmsg, sizeof(wmsg)))
            server_log(P36_LOG_DEFAULT, "p36-server: %s", wmsg);
    }

    p36_auto_print_readout(readout_fp, &in, &ch, &final);
    return 0;
}

/* Per-model planner callback used when --auto or --ctx auto is active in
 * catalog (--models-dir) mode: resolves KV types / prefill chunk / MTP draft /
 * context size for the model being loaded. */
static bool server_catalog_plan_model(const server *s, const char *model_path,
                                      const char *vision_path,
                                      p36_engine_options *opt,
                                      int *ctx_size_io) {
    const server_config *base = (const server_config *)s->plan_model_ud;
    if (!base) return true;
    server_config local = *base;
    local.engine = *opt;
    local.engine.model_path = model_path;
    local.engine.vision_path = vision_path;
    local.ctx_size = *ctx_size_io;
    if (local.auto_plan) {
        if (server_resolve_auto(&local, stderr) != 0) return false;
    } else if (local.ctx_auto) {
        server_plan_ctx_ud cud;
        p36_mem_plan_input pin = server_make_plan_input(&local, &cud);
        p36_mem_plan plan;
        char perr[256];
        if (!p36_mem_build_plan(&pin, NULL, &plan, perr, sizeof(perr))) {
            server_log(P36_LOG_ERROR, "p36-server: --ctx auto: %s", perr);
            return false;
        }
        if (!plan.has_mem || plan.ctx_auto_failed || plan.resolved_ctx < P36_MEM_CTX_AUTO_MIN) {
            server_log(P36_LOG_ERROR,
                       "p36-server: --ctx auto: cannot fit minimum %u tokens for %s",
                       (unsigned)P36_MEM_CTX_AUTO_MIN, model_path);
            return false;
        }
        local.ctx_size = (int)plan.resolved_ctx;
        server_log(P36_LOG_DEFAULT,
                   "p36-server: resolved --ctx auto -> %d tokens for %s",
                   local.ctx_size, model_path);
    }
    *opt = local.engine;
    *ctx_size_io = local.ctx_size;
    return true;
}

int main(int argc, char **argv) {
    uint64_t lp_main_t0 = p36_load_prof_enabled() ? p36_load_prof_now_ns() : 0;
    g_process_start_unix = (int64_t)time(NULL);
    p36_cli_expand_long_equals(&argc, &argv, "p36-server");
    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = stop_signal_handler;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    server_config cfg = parse_options(argc, argv);
    g_enable_cors = cfg.enable_cors;
    g_exit_on_device_loss = cfg.exit_on_device_loss ? 1 : 0;
    g_device_lost_exit = 0;
    if (g_model_alias && cfg.n_models_dirs) {
        server_log(P36_LOG_DEFAULT, "p36-server: --alias is ignored with --models-dir (catalog ids are used)");
        g_model_alias = NULL;
    }
    if (cfg.n_models_dirs && cfg.batched_sessions > 0) {
        server_log(P36_LOG_DEFAULT, "p36-server: --models-dir cannot be combined with --batched-session");
        return 2;
    }
    g_mem_guard_cli_mib = cfg.mem_guard_mib;
    if (cfg.plan_only) {
        if (!cfg.engine.model_path) {
            server_log(P36_LOG_ERROR, "p36-server: --plan requires a single model (-m FILE|BCQ_DIR)");
            return 1;
        }
        if (cfg.auto_plan && server_resolve_auto(&cfg, stdout) != 0)
            return 1;
        server_plan_ctx_ud cud;
        p36_mem_plan_input pin = server_make_plan_input(&cfg, &cud);
        p36_mem_plan plan;
        char perr[256];
        if (!p36_mem_build_plan(&pin, NULL, &plan, perr, sizeof(perr))) {
            server_log(P36_LOG_ERROR, "p36-server: --plan: %s", perr);
            return 1;
        }
        p36_mem_print_plan(stdout, &pin, &plan);
        if (cfg.ctx_auto && (!plan.has_mem || plan.ctx_auto_failed)) {
            server_log(P36_LOG_ERROR,
                       "p36-server: --ctx auto cannot fit minimum %u tokens under current memory budget",
                       (unsigned)P36_MEM_CTX_AUTO_MIN);
            return 1;
        }
        return 0;
    }
    /* Probe the catalog before any GPU state exists: probes fork. */
    server s;
    memset(&s, 0, sizeof(s));
    s.model_initial = -1;
    s.model_current = -1;
    s.model_loading = -1;
    server_config plan_base_cfg = cfg;
    if (cfg.n_models_dirs) {
        if (!server_models_scan(&s, cfg.models_dirs, cfg.n_models_dirs,
                                cfg.engine.model_path, &s.model_initial)) {
            if (cfg.engine.model_path) {
                server_log(P36_LOG_DEFAULT, "p36-server: cannot resolve startup model %s",
                           cfg.engine.model_path);
            } else {
                server_log(P36_LOG_DEFAULT, "p36-server: no loadable models found in --models-dir");
            }
            server_models_free(&s);
            return 1;
        }
        s.model_current = s.model_initial;
        server_models_pair_vision(&s, cfg.vision_dirs, cfg.n_vision_dirs, cfg.vision_for,
                                  cfg.n_vision_for, cfg.engine.vision_path);
        if (s.model_initial >= 0) {
            cfg.engine.model_path = s.models[s.model_initial].path;
            cfg.engine.vision_path = s.models[s.model_initial].vision;
        }
        if (cfg.auto_plan || cfg.ctx_auto) {
            s.plan_model_fn = server_catalog_plan_model;
            s.plan_model_ud = &plan_base_cfg;
        }
    }
    const bool start_loaded = (cfg.engine.model_path != NULL);
    bool mtp_requested = cfg.engine.mtp_path != NULL || cfg.engine.mtp_draft_tokens > 1;
    if (cfg.engine.qpool_addr) {
        /* The engine open below would ignore a pool it cannot build and serve on S1 alone: refuse first. */
        if (!p36_qpool_available()) {
            server_log(P36_LOG_DEFAULT, "p36-server: --qpool: the pool coordinator is not built into this binary");
            return 2;
        }
        server_qpool_init_globals();
        if (mtp_requested)
            server_log(P36_LOG_DEFAULT, "p36-server: --qpool: --mtp, --mtp-draft and --lookup-k belong on the last stage worker, MTP on this stage is ignored");
    } else if (cfg.batched_sessions > 0) {
        cfg.engine.mtp_path = NULL;
        cfg.engine.mtp_draft_tokens = 1;
    }

    if (!start_loaded) {
        /* Catalog-only startup: defer planning and engine open until load/request. */
    } else if (cfg.auto_plan) {
        if (server_resolve_auto(&cfg, stderr) != 0) {
            server_models_free(&s);
            return 1;
        }
    } else if (cfg.ctx_auto) {
        server_plan_ctx_ud cud;
        p36_mem_plan_input pin = server_make_plan_input(&cfg, &cud);
        p36_mem_plan plan;
        char perr[256];
        if (!p36_mem_build_plan(&pin, NULL, &plan, perr, sizeof(perr))) {
            server_log(P36_LOG_ERROR, "p36-server: --ctx auto: %s", perr);
            server_models_free(&s);
            return 1;
        }
        if (!plan.has_mem) {
            server_log(P36_LOG_ERROR,
                       "p36-server: --ctx auto: cannot read /proc/meminfo (MemAvailable); pass an explicit --ctx N");
            server_models_free(&s);
            return 1;
        }
        if (plan.ctx_auto_failed || plan.resolved_ctx < P36_MEM_CTX_AUTO_MIN) {
            const double mib = 1024.0 * 1024.0;
            server_log(P36_LOG_ERROR,
                       "p36-server: --ctx auto: cannot fit minimum %u tokens "
                       "(MemAvailable=%.0f MiB, min_est=%.0f MiB, headroom=%.0f MiB [%.0f MiB guard + %.0f MiB spike cushion]); "
                       "try --ssd-streaming, a smaller quant, --mtp-draft 1, or fewer --batched-session slots",
                       (unsigned)P36_MEM_CTX_AUTO_MIN,
                       (double)plan.mem.mem_available_bytes / mib,
                       (double)plan.total_estimated_bytes / mib,
                       (double)plan.safety_headroom_bytes / mib,
                       (double)plan.guard_bytes / mib,
                       (double)plan.spike_cushion_bytes / mib);
            server_models_free(&s);
            return 1;
        }
        cfg.ctx_size = (int)plan.resolved_ctx;
        server_log(P36_LOG_DEFAULT,
                   "p36-server: resolved --ctx auto -> %d tokens (MemAvailable=%.0f MiB, est=%.0f MiB, headroom=%.0f MiB)",
                   cfg.ctx_size,
                   (double)plan.mem.mem_available_bytes / (1024.0 * 1024.0),
                   (double)plan.total_estimated_bytes / (1024.0 * 1024.0),
                   (double)plan.safety_headroom_bytes / (1024.0 * 1024.0));
    } else if (!cfg.engine.qpool_addr && !cfg.engine.pool_connect) {
        server_plan_ctx_ud cud;
        p36_mem_plan_input pin = server_make_plan_input(&cfg, &cud);
        p36_mem_plan plan;
        char perr[256];
        char wmsg[320];
        if (p36_mem_build_plan(&pin, NULL, &plan, perr, sizeof(perr)) &&
            p36_mem_explicit_ctx_warning(&pin, &plan, wmsg, sizeof(wmsg))) {
            server_log(P36_LOG_DEFAULT, "p36-server: %s", wmsg);
        }
    }

    p36_engine *engine = NULL;
    cfg.engine.context_size = cfg.ctx_size;
    cfg.engine.session_count = cfg.batched_sessions > 0 ? cfg.batched_sessions : 1;
    /* Opt-in routed-expert histogram (feature-gap #23): remember the dump
     * path before the engine opens so p36_engine_open's model hook can arm
     * the counters.  Without the flag, P36_EXPERT_PROFILE still applies. */
    if (cfg.expert_profile_path) {
        p36_expertprof_set_dump_path(cfg.expert_profile_path);
    }
    if (start_loaded) {
        uint64_t lp_t0 = p36_load_prof_enabled() ? p36_load_prof_now_ns() : 0;
        if (p36_engine_open(&engine, &cfg.engine) != 0) {
            server_models_free(&s);
            return 1;
        }
        if (lp_t0) p36_load_prof_log("server_engine_open", p36_load_prof_elapsed_ms(lp_t0), 0);
    }
    if (cfg.engine.qpool_addr && !(p36_pool_decode_supported(engine) && p36_pool_head_remote(engine))) {
        server_log(P36_LOG_DEFAULT, "p36-server: --qpool: the engine did not come up as a pool coordinator (continuous decode and a remote head are required)");
        p36_engine_close(engine);
        return 1;
    }

    const int slot_count = cfg.batched_sessions > 0 ? cfg.batched_sessions : 1;
    if (start_loaded) {
        log_context_memory(cfg.engine.backend, cfg.ctx_size,
                           cfg.engine.prefill_chunk, slot_count,
                           cfg.engine.cache_type_k, cfg.engine.cache_type_v);
    } else {
        server_log(P36_LOG_DEFAULT,
                   "p36-server: catalog ready (%d model(s), none loaded; use POST /models/load or request \"model\")",
                   s.model_count);
    }
    {
        const uint64_t g_mib = p36_mem_guard_resolve_mib(cfg.mem_guard_mib);
        if (g_mib > 0) {
            server_log(P36_LOG_DEFAULT,
                       "p36-server: runtime memory guard %llu MiB (MemAvailable floor)",
                       (unsigned long long)g_mib);
        } else {
            server_log(P36_LOG_DEFAULT, "p36-server: runtime memory guard disabled");
        }
    }

    s.engine = engine;
    s.engine_opt = plan_base_cfg.engine;
    s.engine_opt.session_count = slot_count;
    s.base_ctx_size = plan_base_cfg.ctx_size;
    s.ctx_size = cfg.ctx_size;
    s.active_ctx_size = cfg.ctx_size;
    s.active_has_vision = engine != NULL && p36_engine_has_vision(engine);
    s.slot_count = slot_count;
    s.batched_mode = cfg.batched_sessions > 0;
    s.mixed_prefill_quantum = cfg.mixed_prefill_quantum;
    s.qpool = cfg.engine.qpool_addr != NULL;
    P36X(s.qpool |= p36x_pool_starts(&cfg, engine);)
    s.qpool_mtp_default = cfg.engine.qpool_mtp == 2;
    s.qpool_mtp_fill_always = cfg.engine.qpool_mtp_fill == 2;
    if (p36_mtp_load_parse(cfg.qpool_mtp_load ? cfg.qpool_mtp_load : "fixed", &s.qpool_mtp_load, NULL, 0) != 0)
        p36_mtp_load_fixed(&s.qpool_mtp_load);   /* server_qpool_check refused a bad table already */
    if (p36_mtp_load_force_parse(getenv("P36_QPOOL_MTP_LOAD_FORCE"), &s.qpool_mtp_force) < 0) {
        server_log(P36_LOG_DEFAULT, "p36-server: invalid P36_QPOOL_MTP_LOAD_FORCE (POS:K[,POS:K...], positions increasing)");
        exit(2);
    }
    s.qpool_parity = cfg.engine.qpool_parity;
    s.telemetry_enabled = cfg.enable_metrics;
    s.slots_enabled = cfg.enable_slots;
    p36_spec_stats_set_enabled(cfg.enable_metrics);
    s.last_prefill_slot = slot_count - 1;
    s.slots = xmalloc((size_t)slot_count * sizeof(*s.slots));
    memset(s.slots, 0, (size_t)slot_count * sizeof(*s.slots));
    if (s.batched_mode) {
        s.slot_threads = xmalloc((size_t)slot_count * sizeof(*s.slot_threads));
        memset(s.slot_threads, 0, (size_t)slot_count * sizeof(*s.slot_threads));
    }
    s.default_tokens = cfg.default_tokens;
    s.default_presence_penalty = cfg.default_presence_penalty;
    s.default_frequency_penalty = cfg.default_frequency_penalty;
    s.default_presence_penalty_set = cfg.default_presence_penalty_set;
    s.default_frequency_penalty_set = cfg.default_frequency_penalty_set;
    s.default_temperature = cfg.default_temperature;
    s.default_top_k = cfg.default_top_k;
    s.default_top_p = cfg.default_top_p;
    s.default_min_p = cfg.default_min_p;
    s.default_repeat_penalty = cfg.default_repeat_penalty;
    s.default_temperature_set = cfg.default_temperature_set;
    s.default_top_k_set = cfg.default_top_k_set;
    s.default_top_p_set = cfg.default_top_p_set;
    s.default_min_p_set = cfg.default_min_p_set;
    s.default_repeat_penalty_set = cfg.default_repeat_penalty_set;
    s.default_seed = cfg.default_seed;
    memcpy(s.ban_text, cfg.ban_text, sizeof(s.ban_text));
    s.n_ban_text = cfg.n_ban_text;
    if (s.engine) server_scan_bans(&s);
    s.disable_exact_tool_replay = cfg.disable_exact_tool_replay;
    s.tool_mem.max_entries = cfg.tool_memory_max_ids;
    if (cfg.kv_disk_dir) {
        uint64_t lp_t0 = p36_load_prof_enabled() ? p36_load_prof_now_ns() : 0;
        if (s.model_count > 0) {
            /* One cache directory per model: checkpoints never cross models. */
            s.kv_root = xstrdup(cfg.kv_disk_dir);
            s.kv_budget_mb = cfg.kv_disk_space_mb;
            s.kv_reject_different_quant = cfg.kv_cache_reject_different_quant;
            s.kv_opt = cfg.kv_cache;
            if (s.model_current >= 0) server_kv_open_for_model(&s, s.model_current);
        } else {
            kv_cache_open(&s.kv, cfg.kv_disk_dir, cfg.kv_disk_space_mb,
                          cfg.kv_cache_reject_different_quant, cfg.kv_cache);
            server_kv_set_identity(&s, cfg.engine.model_path);
        }
        if (lp_t0) p36_load_prof_log("server_kv_open", p36_load_prof_elapsed_ms(lp_t0), 0);
    }
    if (cfg.ram_kv_pool_mib > 0) {
        p36_ramkv_pool_init(&s.ramkv, cfg.ram_kv_pool_mib * 1048576ULL);
        if (cfg.engine.model_path) {
            server_ramkv_set_identity(&s, cfg.engine.model_path,
                                      cfg.engine.directional_steering_file);
        }
    }
    if (s.disable_exact_tool_replay) {
        server_log(P36_LOG_DEFAULT,
                   "p36-server: exact tool replay disabled; tool history uses canonical JSON rendering");
    }
    pthread_mutex_init(&s.mu, NULL);
    pthread_cond_init(&s.cv, NULL);
    pthread_cond_init(&s.clients_cv, NULL);
    pthread_mutex_init(&s.tool_mu, NULL);
    pthread_mutexattr_t recursive_attr;
    pthread_mutexattr_init(&recursive_attr);
    pthread_mutexattr_settype(&recursive_attr, PTHREAD_MUTEX_RECURSIVE);
    pthread_mutex_init(&s.kv_mu, &recursive_attr);
    pthread_mutex_init(&s.inference_mu, &recursive_attr);
    pthread_mutexattr_destroy(&recursive_attr);
    pthread_mutex_init(&s.model_mu, NULL);
    pthread_cond_init(&s.model_cv, NULL);
    {
        pthread_rwlockattr_t rwa;
        pthread_rwlockattr_init(&rwa);
#ifdef __GLIBC__
        /* A queued swap must not starve behind a steady stream of readers. */
        pthread_rwlockattr_setkind_np(&rwa, PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP);
#endif
        pthread_rwlock_init(&s.swap_lock, &rwa);
        pthread_rwlockattr_destroy(&rwa);
    }
    pthread_mutex_init(&s.trace_mu, NULL);
    {
        uint64_t lp_t0 = p36_load_prof_enabled() ? p36_load_prof_now_ns() : 0;
        for (int i = 0; i < slot_count; i++) {
            server_slot *slot = &s.slots[i];
            slot->srv = &s;
            slot->id = i;
            if (engine && p36_session_create(&slot->session, engine, cfg.ctx_size) != 0) {
                server_log(P36_LOG_DEFAULT,
                           "p36-server: failed to create %s session %d/%d",
                           p36_backend_name(cfg.engine.backend), i + 1, slot_count);
                server_close_resources(&s);
                return 1;
            }
        }
        if (lp_t0 && engine) p36_load_prof_log("server_session_create", p36_load_prof_elapsed_ms(lp_t0), 0);
    }
    s.session = s.slots[0].session;
    s.telemetry = telemetry_create(slot_count);
    telemetry_set_engine_speculative(&s);
    if (s.batched_mode) {
        server_log(P36_LOG_DEFAULT,
                   "p36-server: batched mode resident_sessions=%d prefill_quantum=%d mixed_prefill_quantum=%d decode_coalesce_us=%ld",
                   slot_count, server_prefill_quantum_for(&s, false),
                   server_prefill_quantum_for(&s, true), server_decode_coalesce_us());
        if (mtp_requested && !s.qpool) {
            server_log(P36_LOG_DEFAULT,
                       "p36-server: MTP is disabled while multi-session batching is active");
        }
    }
    if (s.qpool P36X(&& !p36x_pool_runs(&s))) {
        p36_pool_status ps;
        char lt[160];
        p36_mtp_load_format(&s.qpool_mtp_load, lt, sizeof(lt));
        if (p36_pool_get_status(engine, &ps)) {
            const uint32_t nl = ps.n_layers ? ps.n_layers : 40u;
            if (ps.nw == 1) {
                server_log(P36_LOG_DEFAULT,
                           "p36-server: qpool topology: S0(local,%s) [0,%u) -> W0(%s) [%u,%u)+head | sessions=%d ctx=%d chunk=%u",
                           p36_backend_name(cfg.engine.backend), ps.cuts[0], ps.addr[0], ps.cuts[0], nl,
                           slot_count, cfg.ctx_size, p36_engine_prefill_chunk(engine));
            } else {
                server_log(P36_LOG_DEFAULT,
                           "p36-server: qpool topology: S0(local,%s) [0,%u) -> W0(%s) [%u,%u) -> W1(%s) [%u,%u)+head | sessions=%d ctx=%d chunk=%u",
                           p36_backend_name(cfg.engine.backend), ps.cuts[0], ps.addr[0], ps.cuts[0], ps.cuts[1],
                           ps.addr[1], ps.cuts[1], nl, slot_count, cfg.ctx_size, p36_engine_prefill_chunk(engine));
            }
            const uint32_t lc = ps.w_caps[ps.nw - 1];
            server_log(P36_LOG_DEFAULT,
                       "p36-server: qpool config: mtp=%s (draft=%d, load=%s, fill=%s%s) | batch=%s (max=%u, mtp-fill=%s) | caps=%s%s | parity=%s",
                       s.qpool_mtp_default ? "on" : "off",
                       p36_pool_mtp_draft_tokens(engine), lt,
                       s.qpool_mtp_fill_always ? "always" : "request",
                       s.qpool_mtp_force.n ? ", forced" : "",
                       ps.batch_on ? "on" : "off", ps.batch_max,
                       p36_pool_batch_mtp(engine) ? "yes" : "no",
                       (lc & 8u) ? "json" : "no-json",
                       (lc & 16u) ? ",pos3" : ",no-pos3",
                       s.qpool_parity ? "on" : "off");
        } else {
            server_log(P36_LOG_DEFAULT, "p36-server: qpool workers=%s cuts=%s sessions=%d mtp=%s (load=%s, fill=%s) parity=%s",
                       cfg.engine.qpool_addr, cfg.engine.qpool_cuts ? cfg.engine.qpool_cuts : "default", slot_count,
                       s.qpool_mtp_default ? "on" : "off", lt,
                       s.qpool_mtp_fill_always ? "always" : "request",
                       s.qpool_parity ? "on" : "off");
        }
    }
    if (cfg.trace_path) {
        s.trace = fopen(cfg.trace_path, "w");
        if (!s.trace) {
            server_log(P36_LOG_DEFAULT, "p36-server: failed to open trace file %s: %s",
                       cfg.trace_path, strerror(errno));
            server_close_resources(&s);
            return 1;
        }
        setvbuf(s.trace, NULL, _IONBF, 0);
        server_log(P36_LOG_DEFAULT, "p36-server: tracing session to %s", cfg.trace_path);
    } else if (g_log_level >= 2) {
        s.trace = stderr;   /* --debug alone: the full trace goes to the console */
    }
    if (g_log_level >= 2)
        server_log(P36_LOG_DEFAULT, "p36-server: debug logging: per-token lines%s",
                   s.trace == stderr ? ", full request trace on stderr" : "");

    pthread_t worker = (pthread_t){0};
    int slot_threads_started = 0;
    bool decode_thread_started = false;
    /* Worker threads run the KV save/open paths, which have 64 KiB stack frames. musl (Alpine) defaults a
     * created thread's stack to 128 KiB, so those frames overflow and land as a segfault right after prefill;
     * glibc's 8 MiB default hides it. Ask for 8 MiB explicitly on every libc. */
    pthread_attr_t thattr;
    pthread_attr_init(&thattr);
    pthread_attr_setstacksize(&thattr, (size_t)8u * 1024u * 1024u);
    if (s.batched_mode) {
        if (pthread_create(&s.decode_thread, &thattr, decode_worker_main, &s) != 0)
            die("failed to start decode coordinator");
        decode_thread_started = true;
        for (int i = 0; i < slot_count; i++) {
            if (pthread_create(&s.slot_threads[i], &thattr, slot_worker_main,
                               &s.slots[i]) != 0)
                die("failed to start session worker");
            slot_threads_started++;
        }
    } else if (pthread_create(&worker, &thattr, worker_main, &s) != 0) {
        die("failed to start worker");
    }

    pthread_attr_destroy(&thattr);
    int lfd = listen_on(cfg.host, cfg.port);
    if (lfd < 0) {
        server_log(P36_LOG_DEFAULT, "p36-server: failed to listen on %s:%d: %s", cfg.host, cfg.port, strerror(errno));
        pthread_mutex_lock(&s.mu);
        s.stopping = true;
        pthread_cond_broadcast(&s.cv);
        pthread_mutex_unlock(&s.mu);
        if (s.batched_mode) {
            for (int i = 0; i < slot_threads_started; i++) pthread_join(s.slot_threads[i], NULL);
            pthread_mutex_lock(&s.model_mu);
            s.model_stopping = true;
            pthread_cond_broadcast(&s.model_cv);
            pthread_mutex_unlock(&s.model_mu);
            if (decode_thread_started) pthread_join(s.decode_thread, NULL);
        } else {
            pthread_join(worker, NULL);
        }
        server_close_resources(&s);
        return 1;
    }
    int stop_pipe[2] = {-1, -1};
    if (pipe(stop_pipe) == 0) {
        for (int pi = 0; pi < 2; pi++) {
            int fl = fcntl(stop_pipe[pi], F_GETFL, 0);
            if (fl >= 0) fcntl(stop_pipe[pi], F_SETFL, fl | O_NONBLOCK);
            fcntl(stop_pipe[pi], F_SETFD, FD_CLOEXEC);
        }
        g_stop_pipe_wr = stop_pipe[1];
    }
    const int max_clients = 64;
    p36_power_hint_init("p36-server");
    server_log(P36_LOG_DEFAULT, "p36-server: listening on http://%s:%d", cfg.host, cfg.port);
    if (lp_main_t0) p36_load_prof_log("server_ready_total", p36_load_prof_elapsed_ms(lp_main_t0), 0);

    while (!g_stop_requested) {
        server_check_device_loss_exit();
        if (g_stop_requested) break;
        pthread_mutex_lock(&s.mu);
        bool srv_busy = s.clients > 0 || s.model_busy || s.decode_pending > 0;
        pthread_mutex_unlock(&s.mu);
        p36_power_hint_busy(srv_busy);
        if (stop_pipe[0] >= 0) {
            struct pollfd pfds[2] = {
                {.fd = lfd, .events = POLLIN},
                {.fd = stop_pipe[0], .events = POLLIN},
            };
            int prc = poll(pfds, 2, 1000);
            if (prc < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (prc == 0) continue;
            if (pfds[1].revents & POLLIN) break;
            if (!(pfds[0].revents & POLLIN)) continue;
        }
        int fd = accept(lfd, NULL, NULL);
        if (fd < 0) {
            if (g_stop_requested) break;
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
            server_log(P36_LOG_DEFAULT, "p36-server: accept failed: %s", strerror(errno));
            if (errno == EMFILE || errno == ENFILE) usleep(50000);
            continue;
        }
        if (g_stop_requested) {
            close(fd);
            break;
        }

        configure_client_socket(fd);
        pthread_mutex_lock(&s.mu);
        bool full = s.clients >= max_clients;
        if (!full) s.clients++;
        pthread_mutex_unlock(&s.mu);
        if (full) {
            http_error(fd, 503, "server busy: too many concurrent connections");
            close(fd);
            continue;
        }
        client_arg *ca = xmalloc(sizeof(*ca));
        ca->srv = &s;
        ca->fd = fd;
        pthread_t th;
        if (pthread_create(&th, NULL, client_main, ca) != 0) {
            pthread_mutex_lock(&s.mu);
            s.clients--;
            pthread_cond_broadcast(&s.clients_cv);
            pthread_mutex_unlock(&s.mu);
            free(ca);
            close(fd);
            continue;
        }
        pthread_detach(th);
    }
    g_stop_pipe_wr = -1;
    if (stop_pipe[0] >= 0) close(stop_pipe[0]);
    if (stop_pipe[1] >= 0) close(stop_pipe[1]);
    close(lfd);

    server_log(P36_LOG_DEFAULT, "p36-server: shutdown requested, cancelling in-flight requests and stopping workers");
    pthread_mutex_lock(&s.mu);
    s.stopping = true;
    pthread_cond_broadcast(&s.cv);
    pthread_mutex_unlock(&s.mu);
    pthread_mutex_lock(&s.model_mu);
    server_cancel_decode_waiters_locked(&s);
    pthread_cond_broadcast(&s.model_cv);
    pthread_mutex_unlock(&s.model_mu);
    if (s.batched_mode) {
        for (int i = 0; i < slot_threads_started; i++) pthread_join(s.slot_threads[i], NULL);
        pthread_mutex_lock(&s.model_mu);
        s.model_stopping = true;
        pthread_cond_broadcast(&s.model_cv);
        pthread_mutex_unlock(&s.model_mu);
        if (decode_thread_started) pthread_join(s.decode_thread, NULL);
    } else {
        pthread_join(worker, NULL);
    }
    pthread_mutex_lock(&s.mu);
    while (s.clients > 0) pthread_cond_wait(&s.clients_cv, &s.mu);
    pthread_mutex_unlock(&s.mu);

    const bool skip_kv_save = g_device_lost_exit != 0 || server_gpu_device_lost();
    if (skip_kv_save) {
        server_log(P36_LOG_DEFAULT,
                   "p36-server: skipping shutdown KV disk save after Vulkan device loss");
    }
    for (int i = 0; !skip_kv_save && s.kv.enabled && i < s.slot_count; i++) {
        server_slot *slot = &s.slots[i];
        if (!slot->session) continue;
        const p36_tokens *tokens = p36_session_tokens(slot->session);
        if (!tokens || tokens->len < s.kv.opt.min_tokens) continue;
        server_log(P36_LOG_KVCACHE,
                   "p36-server: persisting resident KV cache slot=%d tokens=%d",
                   i, tokens->len);
        server_kv_store_current(&s, slot, "shutdown");
    }
    if (s.qpool && s.engine) {
        p36_pool_status ps;
        if (p36_pool_get_status(s.engine, &ps)) {
            const double mib = 1024.0 * 1024.0;
            if (ps.spec_cycles > 0u) {
                const double pct = ps.spec_draft_tokens > 0u
                    ? 100.0 * (double)ps.spec_accepted_tokens / (double)ps.spec_draft_tokens : 0.0;
                server_log(P36_LOG_DEFAULT,
                           "p36-server: qpool summary: prefill %llu tok | decode %llu steps (1r=%llu 2r=%llu 3r=%llu 4r=%llu) | "
                           "mtp %.1f%% (%llu/%llu, %llu cyc, full=%llu) | tx %.1f MiB rx %.1f MiB",
                           (unsigned long long)ps.prefill_tokens, (unsigned long long)ps.decode_steps,
                           (unsigned long long)ps.n_single, (unsigned long long)ps.n_groups[2],
                           (unsigned long long)ps.n_groups[3], (unsigned long long)ps.n_groups[4],
                           pct, (unsigned long long)ps.spec_accepted_tokens, (unsigned long long)ps.spec_draft_tokens,
                           (unsigned long long)ps.spec_cycles, (unsigned long long)ps.spec_full_accepts,
                           (double)ps.bytes_tx / mib, (double)ps.bytes_rx / mib);
            } else {
                server_log(P36_LOG_DEFAULT,
                           "p36-server: qpool summary: prefill %llu tok | decode %llu steps (1r=%llu 2r=%llu 3r=%llu 4r=%llu) | "
                           "tx %.1f MiB rx %.1f MiB",
                           (unsigned long long)ps.prefill_tokens, (unsigned long long)ps.decode_steps,
                           (unsigned long long)ps.n_single, (unsigned long long)ps.n_groups[2],
                           (unsigned long long)ps.n_groups[3], (unsigned long long)ps.n_groups[4],
                           (double)ps.bytes_tx / mib, (double)ps.bytes_rx / mib);
            }
        }
    }
    const int exit_code =
        (g_device_lost_exit || (cfg.exit_on_device_loss && server_gpu_device_lost())) ? 75 : 0;
    server_close_resources(&s);
    p36_power_hint_shutdown();
    return exit_code;
}
