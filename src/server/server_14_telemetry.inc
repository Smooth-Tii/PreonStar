#include "p36_memguard.h"

/* Telemetry: llama.cpp-compatible /metrics and /slots.
 *
 * Collection is deliberately outside the token loop. Request totals are added
 * once at generation end; decode-step counters are incremented at the existing
 * model-work coordination points; per-stream progress is derived from session
 * positions only while a scrape is being served.
 */

typedef struct {
    /* Last request snapshot, retained while the slot is idle like llama's
     * task_prev behavior. */
    bool has_snapshot;
    bool is_processing;
    bool has_next_token;
    bool has_new_line;
    int id;
    int id_task;
    int n_ctx;
    int n_prompt_tokens;
    int n_prompt_tokens_processed;
    int n_prompt_tokens_cache;
    int n_decoded;
    int n_remain;
    int max_tokens;
    /* Sampling parameters exposed through llama's metrics-only params object. */
    uint64_t seed;
    int top_k;
    float temperature;
    float top_p;
    float min_p;
    float presence_penalty;
    float frequency_penalty;
    float repeat_penalty;
    bool ignore_eos;
    bool stream;
    bool task_pending;
    bool progress_started;
    bool window_rebase;
    bool speculative;
    char speculative_types[32];
    int mtp_state;   /* MTP_STATE_*, --qpool only: what the request on this slot does */
    int qpool_slot;
    uint32_t remote_len;
    uint32_t mtp_kv_end;
    /* Scrape bookkeeping. */
    int counted_processed;
    int counted_generated;
    int last_pos;
} telemetry_slot;

#define TELEMETRY_HIST_MAX_BUCKETS 16

typedef struct {
    bool has_gpu_clock_mhz;
    double gpu_clock_mhz;
    bool has_gpu_temp_celsius;
    double gpu_temp_celsius;
    bool has_cpu_governor_perf;
    int cpu_governor_performance;
    bool has_gpu_gtt_total_bytes;
    uint64_t gpu_gtt_total_bytes;
    bool has_gpu_gtt_used_bytes;
    uint64_t gpu_gtt_used_bytes;
    bool has_gpu_vram_total_bytes;
    uint64_t gpu_vram_total_bytes;
    bool has_gpu_vram_used_bytes;
    uint64_t gpu_vram_used_bytes;
} telemetry_sysfs_info;

typedef struct {
    pthread_mutex_t mu;
    bool initialized;
    double last_refresh;
    telemetry_sysfs_info cached;
    uint64_t refresh_count;
} telemetry_sysfs_cache;

typedef struct {
    size_t n_bounds;
    double bounds[TELEMETRY_HIST_MAX_BUCKETS];
    const char *bound_labels[TELEMETRY_HIST_MAX_BUCKETS];
    uint64_t buckets[TELEMETRY_HIST_MAX_BUCKETS + 1]; /* [n_bounds] = +Inf */
    uint64_t sum_bits;
} telemetry_histogram;

typedef struct {
    size_t n_bounds;
    const char *bound_labels[TELEMETRY_HIST_MAX_BUCKETS];
    uint64_t cum_buckets[TELEMETRY_HIST_MAX_BUCKETS + 1];
    double sum;
    uint64_t count;
} telemetry_histogram_snapshot;

typedef struct server_telemetry {
    pthread_mutex_t mu;
    int slot_count;
    telemetry_slot *slots;
    int next_task_id;
    int64_t t_start;
    uint64_t prompt_tokens_total;
    uint64_t prompt_tokens_cached_total;
    uint64_t prompt_time_us_total;
    uint64_t predict_tokens_total;
    uint64_t predict_time_us_total;
    uint64_t n_decode_total;
    uint64_t n_busy_slots_total;
    uint64_t n_tokens_max;
    uint64_t window_prompt_tokens;
    uint64_t window_predict_tokens;
    double window_start;
    bool speculative;
    char speculative_types[32];
    telemetry_sysfs_cache sysfs;
    telemetry_histogram ttft_hist;
    telemetry_histogram itl_hist;
} server_telemetry;

typedef struct {
    int slot_count;
    telemetry_slot *slots;
    int requests_processing;
    int requests_deferred;
    int idle_slots;
    double prompt_tokens_seconds;
    double predicted_tokens_seconds;
    uint64_t prompt_tokens_total;
    uint64_t prompt_tokens_cached_total;
    double prompt_seconds_total;
    uint64_t tokens_predicted_total;
    double tokens_predicted_seconds_total;
    uint64_t n_decode_total;
    uint64_t n_tokens_max;
    double n_busy_slots_per_decode;
    uint64_t spec_draft_tokens_total;
    uint64_t spec_draft_accepted_total;
    uint64_t spec_draft_verif_steps_total;
    bool qpool;   /* --qpool: /slots shows the per-request MTP state */
    bool qpool_live;
    p36_pool_status qpool_status;
    bool include_p36;
    p36_mem_info mem_info;
    telemetry_sysfs_info sysfs;
    uint64_t kv_disk_hits_total;
    uint64_t kv_disk_misses_total;
    uint64_t kv_disk_stores_total;
    uint64_t kv_disk_evictions_total;
    telemetry_histogram_snapshot ttft;
    telemetry_histogram_snapshot itl;
} telemetry_snapshot;

static const double telemetry_ttft_bounds[] = {
    0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0
};
static const char *const telemetry_ttft_labels[] = {
    "0.05", "0.1", "0.25", "0.5", "1", "2.5", "5", "10", "30", "60"
};

static const double telemetry_itl_bounds[] = {
    0.004, 0.008, 0.012, 0.02, 0.03, 0.05, 0.1, 0.25, 1.0
};
static const char *const telemetry_itl_labels[] = {
    "0.004", "0.008", "0.012", "0.02", "0.03", "0.05", "0.1", "0.25", "1"
};

static void telemetry_histogram_init(telemetry_histogram *h, size_t n_bounds,
                                     const double *bounds,
                                     const char *const *labels) {
    memset(h, 0, sizeof(*h));
    if (n_bounds > TELEMETRY_HIST_MAX_BUCKETS) n_bounds = TELEMETRY_HIST_MAX_BUCKETS;
    h->n_bounds = n_bounds;
    for (size_t i = 0; i < n_bounds; i++) {
        h->bounds[i] = bounds[i];
        h->bound_labels[i] = labels[i];
    }
}

static void telemetry_histogram_observe(telemetry_histogram *h, double value) {
    if (!h || !isfinite(value)) return;
    if (value < 0.0) value = 0.0;
    size_t idx = h->n_bounds;
    for (size_t i = 0; i < h->n_bounds; i++) {
        if (value <= h->bounds[i]) {
            idx = i;
            break;
        }
    }
    __atomic_fetch_add(&h->buckets[idx], 1, __ATOMIC_RELAXED);
    uint64_t old_bits = __atomic_load_n(&h->sum_bits, __ATOMIC_RELAXED);
    for (;;) {
        double old_val = 0.0;
        memcpy(&old_val, &old_bits, sizeof(old_val));
        double new_val = old_val + value;
        uint64_t new_bits = 0;
        memcpy(&new_bits, &new_val, sizeof(new_bits));
        if (__atomic_compare_exchange_n(&h->sum_bits, &old_bits, new_bits,
                                        true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            break;
        }
    }
}

static void telemetry_histogram_snapshot_read(const telemetry_histogram *h,
                                              telemetry_histogram_snapshot *out) {
    memset(out, 0, sizeof(*out));
    if (!h) return;
    out->n_bounds = h->n_bounds;
    uint64_t cum = 0;
    for (size_t i = 0; i < h->n_bounds; i++) {
        out->bound_labels[i] = h->bound_labels[i];
        cum += __atomic_load_n(&h->buckets[i], __ATOMIC_RELAXED);
        out->cum_buckets[i] = cum;
    }
    cum += __atomic_load_n(&h->buckets[h->n_bounds], __ATOMIC_RELAXED);
    out->cum_buckets[h->n_bounds] = cum;
    out->count = cum;
    uint64_t sum_bits = __atomic_load_n(&h->sum_bits, __ATOMIC_RELAXED);
    memcpy(&out->sum, &sum_bits, sizeof(out->sum));
}

static bool telemetry_read_sysfs_file(const char *path, char *dst, size_t cap) {
    if (!path || !dst || cap < 2) return false;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return false;
    size_t total = 0;
    while (total + 1 < cap) {
        ssize_t n = read(fd, dst + total, cap - 1 - total);
        if (n < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return false;
        }
        if (n == 0) break;
        total += (size_t)n;
    }
    close(fd);
    if (total == 0) return false;
    dst[total] = '\0';
    return true;
}

static bool telemetry_parse_sysfs_i64(const char *text, int64_t *out) {
    if (!text || !out) return false;
    const char *p = text;
    while (*p == ' ' || *p == '\t') p++;
    if (!*p) return false;
    errno = 0;
    char *end = NULL;
    long long v = strtoll(p, &end, 10);
    if (errno == ERANGE || end == p) return false;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') end++;
    if (*end != '\0') return false;
    *out = (int64_t)v;
    return true;
}

static bool telemetry_parse_pp_dpm_sclk(const char *text, double *mhz_out) {
    if (!text || !mhz_out) return false;
    const char *p = text;
    while (*p) {
        const char *eol = strchr(p, '\n');
        size_t len = eol ? (size_t)(eol - p) : strlen(p);
        const char *star = memchr(p, '*', len);
        if (star) {
            const char *colon = memchr(p, ':', len);
            const char *s = (colon && colon < star) ? colon + 1 : p;
            while (s < star && (*s == ' ' || *s == '\t')) s++;
            errno = 0;
            char *end = NULL;
            double v = strtod(s, &end);
            if (errno == 0 && end != s && isfinite(v) && v > 0.0) {
                *mhz_out = v;
                return true;
            }
        }
        if (!eol) break;
        p = eol + 1;
    }
    return false;
}

static bool telemetry_parse_cpu_governor(const char *text, int *is_perf_out) {
    if (!text || !is_perf_out) return false;
    const char *s = text;
    while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') s++;
    size_t len = strlen(s);
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t' ||
                       s[len - 1] == '\r' || s[len - 1] == '\n')) {
        len--;
    }
    if (len == 0) return false;
    *is_perf_out = (len == 11 && strncmp(s, "performance", 11) == 0) ? 1 : 0;
    return true;
}

static bool telemetry_is_drm_card_dir(const char *name) {
    if (!name || strncmp(name, "card", 4) != 0 || !isdigit((unsigned char)name[4]))
        return false;
    for (const char *p = name + 4; *p; p++) {
        if (!isdigit((unsigned char)*p)) return false;
    }
    return true;
}

static void telemetry_probe_sysfs_u64_path(const char *path,
                                         bool *has_out, uint64_t *val_out) {
    if (!path || !has_out || !val_out || *has_out) return;
    char buf_[128];
    if (!telemetry_read_sysfs_file(path, buf_, sizeof(buf_))) return;
    int64_t v = 0;
    if (telemetry_parse_sysfs_i64(buf_, &v) && v >= 0) {
        *val_out = (uint64_t)v;
        *has_out = true;
    }
}

static bool telemetry_drm_probe_complete(const telemetry_sysfs_info *out) {
    return out->has_gpu_clock_mhz && out->has_gpu_temp_celsius &&
           out->has_gpu_gtt_total_bytes && out->has_gpu_gtt_used_bytes &&
           out->has_gpu_vram_total_bytes && out->has_gpu_vram_used_bytes;
}

static void telemetry_probe_drm_sysfs(telemetry_sysfs_info *out) {
    DIR *drm = opendir("/sys/class/drm");
    if (!drm) return;
    struct dirent *de;
    char buf_[4096];
    while ((de = readdir(drm)) != NULL && !telemetry_drm_probe_complete(out)) {
        if (!telemetry_is_drm_card_dir(de->d_name)) continue;
        char hwmon_dir[PATH_MAX];
        if ((size_t)snprintf(hwmon_dir, sizeof(hwmon_dir),
                             "/sys/class/drm/%s/device/hwmon", de->d_name) < sizeof(hwmon_dir)) {
            DIR *hw = opendir(hwmon_dir);
            if (hw) {
                struct dirent *he;
                while ((he = readdir(hw)) != NULL &&
                       (!out->has_gpu_clock_mhz || !out->has_gpu_temp_celsius)) {
                    if (strncmp(he->d_name, "hwmon", 5) != 0) continue;
                    char path[PATH_MAX];
                    if (!out->has_gpu_clock_mhz &&
                        (size_t)snprintf(path, sizeof(path), "%s/%s/freq1_input",
                                         hwmon_dir, he->d_name) < sizeof(path) &&
                        telemetry_read_sysfs_file(path, buf_, sizeof(buf_))) {
                        int64_t hz = 0;
                        if (telemetry_parse_sysfs_i64(buf_, &hz) && hz > 0) {
                            out->gpu_clock_mhz = (double)hz / 1.0e6;
                            out->has_gpu_clock_mhz = true;
                        }
                    }
                    if (!out->has_gpu_temp_celsius &&
                        (size_t)snprintf(path, sizeof(path), "%s/%s/temp1_input",
                                         hwmon_dir, he->d_name) < sizeof(path) &&
                        telemetry_read_sysfs_file(path, buf_, sizeof(buf_))) {
                        int64_t mc = 0;
                        if (telemetry_parse_sysfs_i64(buf_, &mc) &&
                            mc > -100000 && mc < 300000) {
                            out->gpu_temp_celsius = (double)mc / 1000.0;
                            out->has_gpu_temp_celsius = true;
                        }
                    }
                }
                closedir(hw);
            }
        }
        if (!out->has_gpu_clock_mhz) {
            char sclk_path[PATH_MAX];
            if ((size_t)snprintf(sclk_path, sizeof(sclk_path),
                                 "/sys/class/drm/%s/device/pp_dpm_sclk",
                                 de->d_name) < sizeof(sclk_path) &&
                telemetry_read_sysfs_file(sclk_path, buf_, sizeof(buf_))) {
                double mhz = 0.0;
                if (telemetry_parse_pp_dpm_sclk(buf_, &mhz)) {
                    out->gpu_clock_mhz = mhz;
                    out->has_gpu_clock_mhz = true;
                }
            }
        }
        struct {
            const char *file;
            bool *has;
            uint64_t *val;
        } mem_probes[4] = {
            { "mem_info_gtt_total", &out->has_gpu_gtt_total_bytes, &out->gpu_gtt_total_bytes },
            { "mem_info_gtt_used", &out->has_gpu_gtt_used_bytes, &out->gpu_gtt_used_bytes },
            { "mem_info_vram_total", &out->has_gpu_vram_total_bytes, &out->gpu_vram_total_bytes },
            { "mem_info_vram_used", &out->has_gpu_vram_used_bytes, &out->gpu_vram_used_bytes },
        };
        for (size_t i = 0; i < 4; i++) {
            char mpath[PATH_MAX];
            if ((size_t)snprintf(mpath, sizeof(mpath), "/sys/class/drm/%s/device/%s",
                                 de->d_name, mem_probes[i].file) < sizeof(mpath)) {
                telemetry_probe_sysfs_u64_path(mpath, mem_probes[i].has, mem_probes[i].val);
            }
        }
    }
    closedir(drm);
}

static void telemetry_probe_sysfs_real(void *ctx, telemetry_sysfs_info *out) {
    (void)ctx;
    memset(out, 0, sizeof(*out));
    char buf_[256];
    if (telemetry_read_sysfs_file("/sys/devices/system/cpu/cpufreq/policy0/scaling_governor",
                                  buf_, sizeof(buf_))) {
        int perf = 0;
        if (telemetry_parse_cpu_governor(buf_, &perf)) {
            out->cpu_governor_performance = perf;
            out->has_cpu_governor_perf = true;
        }
    }
    telemetry_probe_drm_sysfs(out);
}

static void telemetry_sysfs_get(telemetry_sysfs_cache *cache, double now,
                                void (*probe_fn)(void *, telemetry_sysfs_info *),
                                void *ctx, telemetry_sysfs_info *out) {
    if (!cache) {
        if (out) memset(out, 0, sizeof(*out));
        return;
    }
    pthread_mutex_lock(&cache->mu);
    if (!cache->initialized || (now - cache->last_refresh) >= 1.0) {
        telemetry_sysfs_info fresh;
        memset(&fresh, 0, sizeof(fresh));
        if (probe_fn) probe_fn(ctx, &fresh);
        cache->cached = fresh;
        cache->last_refresh = now;
        cache->initialized = true;
        cache->refresh_count++;
    }
    if (out) *out = cache->cached;
    pthread_mutex_unlock(&cache->mu);
}

static int64_t g_process_start_unix;

static server_telemetry *telemetry_create(int slot_count) {
    server_telemetry *t = xmalloc(sizeof(*t));
    memset(t, 0, sizeof(*t));
    pthread_mutex_init(&t->mu, NULL);
    pthread_mutex_init(&t->sysfs.mu, NULL);
    t->slot_count = slot_count > 0 ? slot_count : 1;
    t->slots = xmalloc((size_t)t->slot_count * sizeof(t->slots[0]));
    memset(t->slots, 0, (size_t)t->slot_count * sizeof(t->slots[0]));
    t->t_start = g_process_start_unix ? g_process_start_unix : (int64_t)time(NULL);
    t->window_start = now_sec();
    telemetry_histogram_init(&t->ttft_hist,
                             sizeof(telemetry_ttft_bounds) / sizeof(telemetry_ttft_bounds[0]),
                             telemetry_ttft_bounds, telemetry_ttft_labels);
    telemetry_histogram_init(&t->itl_hist,
                             sizeof(telemetry_itl_bounds) / sizeof(telemetry_itl_bounds[0]),
                             telemetry_itl_bounds, telemetry_itl_labels);
    return t;
}

static void telemetry_free(server_telemetry *t) {
    if (!t) return;
    pthread_mutex_destroy(&t->sysfs.mu);
    pthread_mutex_destroy(&t->mu);
    free(t->slots);
    free(t);
}

static void telemetry_atomic_add(uint64_t *dst, uint64_t value) {
    if (value) __atomic_fetch_add(dst, value, __ATOMIC_RELAXED);
}

static void telemetry_atomic_max(uint64_t *dst, uint64_t value) {
    uint64_t old = __atomic_load_n(dst, __ATOMIC_RELAXED);
    while (value > old &&
           !__atomic_compare_exchange_n(dst, &old, value, false,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
    }
}

static uint64_t telemetry_seconds_to_us(double seconds) {
    return seconds > 0.0 ? (uint64_t)(seconds * 1.0e6 + 0.5) : 0;
}

/* Split a live session position into processed prompt tokens and generated
 * tokens. Cached tokens are excluded from the processed count. */
static void telemetry_progress_values(int pos, int prompt, int cached,
                                      int *processed, int *generated) {
    if (cached < 0) cached = 0;
    if (cached > prompt) cached = prompt;
    int p = pos > prompt ? prompt : pos;
    int proc = p < cached ? 0 : p - cached;
    int gen = pos > prompt ? pos - prompt : 0;
    if (processed) *processed = proc;
    if (generated) *generated = gen;
}

static uint64_t telemetry_positive_delta(int now, int last) {
    return now > last ? (uint64_t)(now - last) : 0;
}

static void telemetry_note_decode(server *s, int busy_slots) {
    if (!s || !s->telemetry_enabled || !s->telemetry) return;
    if (busy_slots <= 0) busy_slots = 1;
    telemetry_atomic_add(&s->telemetry->n_decode_total, 1);
    telemetry_atomic_add(&s->telemetry->n_busy_slots_total, (uint64_t)busy_slots);
}

static void telemetry_observe_ttft(server *s, double seconds) {
    if (!s || !s->telemetry_enabled || !s->telemetry) return;
    telemetry_histogram_observe(&s->telemetry->ttft_hist, seconds);
}

static void telemetry_observe_itl(server *s, double seconds) {
    if (!s || !s->telemetry_enabled || !s->telemetry) return;
    telemetry_histogram_observe(&s->telemetry->itl_hist, seconds);
}

static void telemetry_format_speculative_types(bool mtp, bool lookup, bool block,
                                               char *dst, size_t dst_cap) {
    if (!dst || !dst_cap) return;
    if (mtp && lookup) snprintf(dst, dst_cap, "mtp,lookup");
    else if (mtp) snprintf(dst, dst_cap, "mtp");
    else if (lookup) snprintf(dst, dst_cap, "lookup");
    else if (block) snprintf(dst, dst_cap, "block");
    else snprintf(dst, dst_cap, "none");
}

static void telemetry_engine_speculative_state(p36_engine *e, bool qpool,
                                               bool qpool_mtp_default,
                                               bool batched_mode,
                                               bool *out_speculative,
                                               char *out_types, size_t out_cap) {
    bool spec = false;
    bool mtp = false;
    bool lookup = false;
    bool block = false;
    if (e) {
        if (qpool) {
            mtp = p36_pool_spec_supported(e) && qpool_mtp_default;
            spec = mtp;
        } else if (!batched_mode && getenv("P36_MTP_SPEC_DISABLE") == NULL) {
            mtp = p36_engine_mtp_draft_tokens(e) > 1;
            lookup = p36_engine_lookup_k(e) > 1;
            block = !mtp && !lookup && p36_engine_spec_enabled(e);
            spec = mtp || lookup || block;
        }
    }
    if (out_speculative) *out_speculative = spec;
    telemetry_format_speculative_types(mtp, lookup, block, out_types, out_cap);
}

static void telemetry_set_engine_speculative(server *s) {
    if (!s || !s->telemetry) return;
    bool spec = false;
    char types[32] = "none";
    telemetry_engine_speculative_state(s->engine, s->qpool, s->qpool_mtp_default,
                                       s->batched_mode, &spec, types, sizeof(types));
    pthread_mutex_lock(&s->telemetry->mu);
    s->telemetry->speculative = spec;
    snprintf(s->telemetry->speculative_types, sizeof(s->telemetry->speculative_types),
             "%s", types);
    pthread_mutex_unlock(&s->telemetry->mu);
}

/* --qpool: record what MTP does for the request on this slot (/slots, "mtp"). */
static void telemetry_set_mtp(server *s, server_slot *slot, int mtp_state) {
    if (!s || !s->telemetry || !slot) return;
    server_telemetry *t = s->telemetry;
    if (slot->id < 0 || slot->id >= t->slot_count) return;
    pthread_mutex_lock(&t->mu);
    t->slots[slot->id].mtp_state = mtp_state;
    t->slots[slot->id].speculative = (mtp_state == MTP_STATE_ON);
    snprintf(t->slots[slot->id].speculative_types,
             sizeof(t->slots[slot->id].speculative_types),
             "%s", mtp_state == MTP_STATE_ON ? "mtp" : "none");
    pthread_mutex_unlock(&t->mu);
}

static void telemetry_begin_request(server *s, server_slot *slot,
                                    const request *r, int prompt_tokens,
                                    int cached) {
    if (!s || !s->telemetry || !slot || !r) return;
    server_telemetry *t = s->telemetry;
    if (slot->id < 0 || slot->id >= t->slot_count) return;
    if (cached < 0) cached = 0;
    if (cached > prompt_tokens) cached = prompt_tokens;

    pthread_mutex_lock(&t->mu);
    telemetry_slot *ts = &t->slots[slot->id];
    const bool pending = ts->task_pending;
    const int id_task = pending ? ts->id_task : 0;
    memset(ts, 0, sizeof(*ts));
    ts->has_snapshot = true;
    ts->is_processing = true;
    ts->task_pending = true;
    ts->has_next_token = true;
    ts->has_new_line = false;
    ts->id = slot->id;
    ts->id_task = pending ? id_task : ++t->next_task_id;
    ts->n_ctx = p36_session_ctx(slot->session);
    ts->n_prompt_tokens = prompt_tokens;
    ts->n_prompt_tokens_processed = 0;
    ts->n_prompt_tokens_cache = cached;
    ts->n_decoded = 0;
    ts->n_remain = r->max_tokens;
    ts->max_tokens = r->max_tokens;
    ts->seed = r->seed;
    ts->top_k = r->top_k;
    ts->temperature = r->temperature;
    ts->top_p = r->top_p;
    ts->min_p = r->min_p;
    ts->presence_penalty = r->presence_penalty;
    ts->frequency_penalty = r->frequency_penalty;
    ts->repeat_penalty = r->repeat_penalty;
    ts->ignore_eos = r->ignore_eos;
    ts->stream = r->stream;
    if (s->engine) {
        bool eng_spec = false;
        char eng_types[32] = "none";
        telemetry_engine_speculative_state(s->engine, s->qpool, s->qpool_mtp_default,
                                           s->batched_mode, &eng_spec, eng_types,
                                           sizeof(eng_types));
        t->speculative = eng_spec;
        snprintf(t->speculative_types, sizeof(t->speculative_types), "%s", eng_types);
        if (!s->qpool) {
            const bool plain_greedy = r->temperature <= 0.0f &&
                r->presence_penalty == 0.0f && r->frequency_penalty == 0.0f &&
                r->repeat_penalty == 1.0f && r->n_bias == 0;
            const bool spec_allowed = !s->batched_mode && !r->json_mode &&
                getenv("P36_MTP_SPEC_DISABLE") == NULL;
            const bool mtp = spec_allowed && p36_engine_mtp_draft_tokens(s->engine) > 1;
            const bool lookup = spec_allowed &&
                (plain_greedy || p36_engine_has_mtp(s->engine)) &&
                p36_engine_lookup_k(s->engine) > 1;
            const bool block = spec_allowed && !mtp && !lookup && plain_greedy &&
                p36_engine_spec_enabled(s->engine);
            ts->speculative = mtp || lookup || block;
            telemetry_format_speculative_types(mtp, lookup, block,
                                               ts->speculative_types,
                                               sizeof(ts->speculative_types));
        }
    } else {
        snprintf(ts->speculative_types, sizeof(ts->speculative_types), "none");
    }
    const int pos = p36_session_pos(slot->session);
    ts->counted_processed = 0;
    ts->counted_generated = 0;
    ts->progress_started = false;
    ts->last_pos = pos;
    pthread_mutex_unlock(&t->mu);
}

static void telemetry_mark_processing(server *s, server_slot *slot,
                                      const request *r) {
    telemetry_begin_request(s, slot, r, r ? r->prompt.len : 0, 0);
}

static void telemetry_record_request(server *s, server_slot *slot,
                                     const request *r, int prompt_tokens,
                                     int completion) {
    if (!s || !s->telemetry) return;
    int cached = r ? r->cached_tokens : 0;
    if (cached < 0) cached = 0;
    if (cached > prompt_tokens) cached = prompt_tokens;
    const int processed = prompt_tokens - cached;
    if (completion < 0) completion = 0;

    if (s->telemetry_enabled) {
        server_telemetry *t = s->telemetry;
        telemetry_atomic_add(&t->prompt_tokens_total, (uint64_t)processed);
        telemetry_atomic_add(&t->prompt_tokens_cached_total, (uint64_t)cached);
        telemetry_atomic_add(&t->prompt_time_us_total,
                             telemetry_seconds_to_us(r ? r->prefill_s : 0.0));
        telemetry_atomic_add(&t->predict_tokens_total, (uint64_t)completion);
        telemetry_atomic_add(&t->predict_time_us_total,
                             telemetry_seconds_to_us(r ? r->decode_s : 0.0));
        telemetry_atomic_max(&t->n_tokens_max,
                             (uint64_t)(prompt_tokens + completion));
    }

    if (!slot) return;
    server_telemetry *t = s->telemetry;
    if (slot->id < 0 || slot->id >= t->slot_count) return;
    const int pos = p36_session_pos(slot->session);
    pthread_mutex_lock(&t->mu);
    telemetry_slot *ts = &t->slots[slot->id];
    if (ts->has_snapshot) {
        const bool rebase = ts->window_rebase || pos < ts->last_pos;
        ts->last_pos = pos;
        ts->window_rebase = false;
        if (s->telemetry_enabled) {
            /* Account for work done since the last scrape so a request that
             * finishes between scrapes still contributes to the window rate.
             * A rebase adopts the new sample without re-adding an interval
             * that a previous scrape may already have counted. */
            if (!rebase) {
                const int delta_processed =
                    processed > ts->counted_processed ? processed - ts->counted_processed : 0;
                const int delta_generated =
                    completion > ts->counted_generated ? completion - ts->counted_generated : 0;
                t->window_prompt_tokens += (uint64_t)delta_processed;
                t->window_predict_tokens += (uint64_t)delta_generated;
            }
        }
        ts->is_processing = false;
        ts->has_next_token = false;
        ts->task_pending = false;
        ts->n_prompt_tokens_processed = processed;
        ts->n_decoded = completion;
        ts->n_remain = ts->max_tokens > completion ? ts->max_tokens - completion : 0;
        ts->counted_processed = processed;
        ts->counted_generated = completion;
    }
    pthread_mutex_unlock(&t->mu);
}

static void telemetry_finish_request(server *s, server_slot *slot) {
    if (!s || !s->telemetry || !slot) return;
    server_telemetry *t = s->telemetry;
    if (slot->id < 0 || slot->id >= t->slot_count) return;
    pthread_mutex_lock(&t->mu);
    telemetry_slot *ts = &t->slots[slot->id];
    ts->is_processing = false;
    ts->has_next_token = false;
    ts->task_pending = false;
    pthread_mutex_unlock(&t->mu);
}

static void telemetry_record_interrupted(server *s, server_slot *slot, request *r,
                                         int prompt_tokens, double prefill_start) {
    if (!r) return;
    r->prefill_s = now_sec() - prefill_start;
    r->decode_s = 0.0;
    telemetry_record_request(s, slot, r, prompt_tokens, 0);
}

static bool telemetry_snapshot_build(server *s, telemetry_snapshot *out,
                                     bool advance_window) {
    memset(out, 0, sizeof(*out));
    if (!s || !s->telemetry) return false;
    server_telemetry *t = s->telemetry;

    const int n = t->slot_count;
    out->slot_count = n;
    out->qpool = s->qpool;
    out->slots = xmalloc((size_t)n * sizeof(out->slots[0]));
    memset(out->slots, 0, (size_t)n * sizeof(out->slots[0]));

    pthread_mutex_lock(&s->mu);
    out->requests_processing = s->active_requests;
    for (job *j = s->head; j; j = j->next) out->requests_deferred++;
    bool *slot_busy = xmalloc((size_t)n * sizeof(*slot_busy));
    for (int i = 0; i < n; i++) slot_busy[i] = s->slots[i].busy;
    pthread_mutex_unlock(&s->mu);

    int *pos = xmalloc((size_t)n * sizeof(*pos));
    int *ctx = xmalloc((size_t)n * sizeof(*ctx));
    int *qslot = xmalloc((size_t)n * sizeof(*qslot));
    uint32_t *rlen = xmalloc((size_t)n * sizeof(*rlen));
    uint32_t *mend = xmalloc((size_t)n * sizeof(*mend));
    pthread_mutex_lock(&s->inference_mu);
    for (int i = 0; i < n; i++) {
        pos[i] = p36_session_pos(s->slots[i].session);
        ctx[i] = p36_session_ctx(s->slots[i].session);
        if (s->qpool && s->slots[i].session) {
            p36_pool_slot_info(s->slots[i].session, &qslot[i], &rlen[i], &mend[i]);
        } else {
            qslot[i] = -1; rlen[i] = 0u; mend[i] = 0u;
        }
    }
    pthread_mutex_unlock(&s->inference_mu);
    if (s->qpool && s->engine) {
        out->qpool_live = p36_pool_get_status(s->engine, &out->qpool_status);
    }

    const double now = now_sec();
    pthread_mutex_lock(&t->mu);
    uint64_t window_prompt = 0;
    uint64_t window_predict = 0;
    for (int i = 0; i < n; i++) {
        telemetry_slot *dst = &out->slots[i];
        *dst = t->slots[i];
        dst->id = i;
        dst->n_ctx = ctx[i];
        dst->qpool_slot = qslot[i];
        dst->remote_len = rlen[i];
        dst->mtp_kv_end = mend[i];
        const bool request_active = dst->is_processing;
        dst->is_processing = request_active || slot_busy[i];
        if (!dst->has_snapshot) {
            dst->speculative = t->speculative;
            snprintf(dst->speculative_types, sizeof(dst->speculative_types), "%s",
                     t->speculative_types[0] ? t->speculative_types : "none");
            if (!dst->is_processing) out->idle_slots++;
            continue;
        }
        /* Retain the final counters after record_request while the worker runs
         * post-response canonicalization; a busy slot is still processing. */
        if (!request_active) {
            if (!dst->is_processing) out->idle_slots++;
            continue;
        }

        int prompt = dst->n_prompt_tokens;
        int cached = dst->n_prompt_tokens_cache;
        if (cached < 0) cached = 0;
        if (cached > prompt) cached = prompt;
        const bool position_changed = pos[i] != dst->last_pos;
        if (pos[i] < dst->last_pos) {
            dst->window_rebase = true;
            t->slots[i].window_rebase = true;
        }
        if (!dst->progress_started) {
            if (!position_changed) {
                /* The session still holds the previous request's position
                 * until the first sync; report no progress yet. */
                dst->has_next_token = dst->is_processing;
                dst->has_new_line = false;
                dst->n_prompt_tokens_processed = 0;
                dst->n_decoded = 0;
                dst->n_remain = dst->max_tokens;
                continue;
            }
            dst->progress_started = true;
            t->slots[i].progress_started = true;
        }
        int processed = 0;
        int generated = 0;
        telemetry_progress_values(pos[i], prompt, cached, &processed, &generated);

        dst->has_next_token = dst->is_processing;
        dst->has_new_line = false;
        if (position_changed) {
            dst->n_prompt_tokens_processed = processed;
            dst->n_decoded = generated;
            dst->n_remain = dst->max_tokens > generated ? dst->max_tokens - generated : 0;
            t->slots[i].n_prompt_tokens_processed = dst->n_prompt_tokens_processed;
            t->slots[i].n_decoded = dst->n_decoded;
            t->slots[i].n_remain = dst->n_remain;
            t->slots[i].has_next_token = dst->has_next_token;
            t->slots[i].has_new_line = false;
            t->slots[i].last_pos = pos[i];
        }
        if (advance_window) {
            const bool rebase = dst->window_rebase || pos[i] < dst->last_pos;
            if (!rebase) {
                uint64_t delta = telemetry_positive_delta(processed, dst->counted_processed);
                if (delta) window_prompt += delta;
                delta = telemetry_positive_delta(generated, dst->counted_generated);
                if (delta) window_predict += delta;
            }
            dst->counted_processed = processed;
            dst->counted_generated = generated;
            dst->window_rebase = false;
            t->slots[i].counted_processed = processed;
            t->slots[i].counted_generated = generated;
            t->slots[i].window_rebase = false;
        }
    }

    if (advance_window) {
        t->window_prompt_tokens += window_prompt;
        t->window_predict_tokens += window_predict;
        const double elapsed = now - t->window_start;
        out->prompt_tokens_seconds =
            elapsed > 0.0 ? (double)t->window_prompt_tokens / elapsed : 0.0;
        out->predicted_tokens_seconds =
            elapsed > 0.0 ? (double)t->window_predict_tokens / elapsed : 0.0;
        t->window_prompt_tokens = 0;
        t->window_predict_tokens = 0;
        t->window_start = now;
    }

    out->prompt_tokens_total =
        __atomic_load_n(&t->prompt_tokens_total, __ATOMIC_RELAXED);
    out->prompt_tokens_cached_total =
        __atomic_load_n(&t->prompt_tokens_cached_total, __ATOMIC_RELAXED);
    out->prompt_seconds_total =
        (double)__atomic_load_n(&t->prompt_time_us_total, __ATOMIC_RELAXED) / 1.0e6;
    out->tokens_predicted_total =
        __atomic_load_n(&t->predict_tokens_total, __ATOMIC_RELAXED);
    out->tokens_predicted_seconds_total =
        (double)__atomic_load_n(&t->predict_time_us_total, __ATOMIC_RELAXED) / 1.0e6;
    out->n_decode_total =
        __atomic_load_n(&t->n_decode_total, __ATOMIC_RELAXED);
    out->n_tokens_max =
        __atomic_load_n(&t->n_tokens_max, __ATOMIC_RELAXED);
    const uint64_t busy_slots =
        __atomic_load_n(&t->n_busy_slots_total, __ATOMIC_RELAXED);
    out->n_busy_slots_per_decode =
        out->n_decode_total > 0 ? (double)busy_slots / (double)out->n_decode_total : 0.0;
    p36_spec_stats_get(&out->spec_draft_tokens_total,
                       &out->spec_draft_accepted_total,
                       &out->spec_draft_verif_steps_total);
    out->include_p36 = true;
    (void)p36_mem_read_proc(&out->mem_info);
    telemetry_sysfs_get(&t->sysfs, now, telemetry_probe_sysfs_real, NULL, &out->sysfs);
    kv_disk_stats_get(&out->kv_disk_hits_total, &out->kv_disk_misses_total,
                      &out->kv_disk_stores_total, &out->kv_disk_evictions_total);
    telemetry_histogram_snapshot_read(&t->ttft_hist, &out->ttft);
    telemetry_histogram_snapshot_read(&t->itl_hist, &out->itl);
    pthread_mutex_unlock(&t->mu);

    free(mend);
    free(rlen);
    free(qslot);
    free(ctx);
    free(pos);
    free(slot_busy);
    return true;
}

static void telemetry_snapshot_free(telemetry_snapshot *snap) {
    if (!snap) return;
    free(snap->slots);
    memset(snap, 0, sizeof(*snap));
}

/* 15 digits: %.6g rounds a token counter to 10 at 1M and to 1000 at 100M, so
 * small increases vanish from a long-running server.  0.1 still prints as 0.1. */
static void telemetry_metric(buf *b, const char *type, const char *name,
                             const char *help, double value) {
    buf_printf(b,
               "# HELP llamacpp:%s %s\n"
               "# TYPE llamacpp:%s %s\n"
               "llamacpp:%s %.15g\n",
               name, help, name, type, name, value);
}

static void telemetry_p36_u64(buf *b, const char *type, const char *name,
                              const char *help, uint64_t value) {
    buf_printf(b,
               "# HELP p36:%s %s\n"
               "# TYPE p36:%s %s\n"
               "p36:%s %llu\n",
               name, help, name, type, name, (unsigned long long)value);
}

static void telemetry_p36_gauge(buf *b, const char *name, const char *help,
                                double value) {
    buf_printf(b,
               "# HELP p36:%s %s\n"
               "# TYPE p36:%s gauge\n"
               "p36:%s %.6g\n",
               name, help, name, name, value);
}

static void telemetry_p36_histogram(buf *b, const char *name, const char *help,
                                    const telemetry_histogram_snapshot *h) {
    if (!h || h->n_bounds == 0) return;
    buf_printf(b,
               "# HELP p36:%s %s\n"
               "# TYPE p36:%s histogram\n",
               name, help, name);
    for (size_t i = 0; i < h->n_bounds; i++) {
        buf_printf(b, "p36:%s_bucket{le=\"%s\"} %llu\n",
                   name, h->bound_labels[i],
                   (unsigned long long)h->cum_buckets[i]);
    }
    buf_printf(b,
               "p36:%s_bucket{le=\"+Inf\"} %llu\n"
               "p36:%s_sum %.9g\n"
               "p36:%s_count %llu\n",
               name, (unsigned long long)h->cum_buckets[h->n_bounds],
               name, h->sum,
               name, (unsigned long long)h->count);
}

static void telemetry_append_p36_metrics(buf *b, const telemetry_snapshot *s) {
    if (s->mem_info.has_mem_total) {
        telemetry_p36_u64(b, "gauge", "host_mem_total_bytes",
                          "Total host RAM in bytes from /proc/meminfo",
                          s->mem_info.mem_total_bytes);
    }
    if (s->mem_info.has_mem_available) {
        telemetry_p36_u64(b, "gauge", "host_mem_available_bytes",
                          "Available host RAM in bytes from /proc/meminfo",
                          s->mem_info.mem_available_bytes);
    }
    if (s->mem_info.has_swap_free) {
        telemetry_p36_u64(b, "gauge", "host_swap_free_bytes",
                          "Free host swap space in bytes from /proc/meminfo",
                          s->mem_info.swap_free_bytes);
    }
    if (s->sysfs.has_gpu_clock_mhz) {
        telemetry_p36_gauge(b, "gpu_clock_mhz",
                            "Current GPU shader clock in MHz",
                            s->sysfs.gpu_clock_mhz);
    }
    if (s->sysfs.has_gpu_temp_celsius) {
        telemetry_p36_gauge(b, "gpu_temp_celsius",
                            "Current GPU edge temperature in Celsius",
                            s->sysfs.gpu_temp_celsius);
    }
    if (s->sysfs.has_cpu_governor_perf) {
        telemetry_p36_u64(b, "gauge", "cpu_governor_performance",
                          "1 if cpufreq policy0 scaling_governor is performance, 0 otherwise",
                          (uint64_t)s->sysfs.cpu_governor_performance);
    }
    if (s->sysfs.has_gpu_gtt_total_bytes) {
        telemetry_p36_u64(b, "gauge", "gpu_gtt_total_bytes",
                          "Total GPU GTT memory in bytes from DRM sysfs",
                          s->sysfs.gpu_gtt_total_bytes);
    }
    if (s->sysfs.has_gpu_gtt_used_bytes) {
        telemetry_p36_u64(b, "gauge", "gpu_gtt_used_bytes",
                          "Used GPU GTT memory in bytes from DRM sysfs",
                          s->sysfs.gpu_gtt_used_bytes);
    }
    if (s->sysfs.has_gpu_vram_total_bytes) {
        telemetry_p36_u64(b, "gauge", "gpu_vram_total_bytes",
                          "Total GPU VRAM in bytes from DRM sysfs",
                          s->sysfs.gpu_vram_total_bytes);
    }
    if (s->sysfs.has_gpu_vram_used_bytes) {
        telemetry_p36_u64(b, "gauge", "gpu_vram_used_bytes",
                          "Used GPU VRAM in bytes from DRM sysfs",
                          s->sysfs.gpu_vram_used_bytes);
    }
    telemetry_p36_u64(b, "counter", "kv_disk_hits_total",
                      "Total disk KV cache prefix hits",
                      s->kv_disk_hits_total);
    telemetry_p36_u64(b, "counter", "kv_disk_misses_total",
                      "Total disk KV cache prefix misses",
                      s->kv_disk_misses_total);
    telemetry_p36_u64(b, "counter", "kv_disk_stores_total",
                      "Total disk KV cache entries stored",
                      s->kv_disk_stores_total);
    telemetry_p36_u64(b, "counter", "kv_disk_evictions_total",
                      "Total disk KV cache entries evicted",
                      s->kv_disk_evictions_total);
    telemetry_p36_histogram(b, "ttft_seconds",
                            "Time to first token in seconds",
                            &s->ttft);
    telemetry_p36_histogram(b, "itl_seconds",
                            "Mean inter-token latency per request in seconds",
                            &s->itl);
    if (s->qpool && s->qpool_live) {
        const p36_pool_status *q = &s->qpool_status;
        telemetry_p36_u64(b, "gauge", "qpool_workers",
                          "Number of Qwen4 pool worker stages",
                          (uint64_t)q->nw);
        telemetry_p36_u64(b, "gauge", "qpool_connected",
                          "1 if Qwen4 pool links are connected, 0 if broken",
                          q->broken ? 0u : 1u);
        telemetry_p36_u64(b, "gauge", "qpool_inflight_steps",
                          "Number of in-flight entries in the Qwen4 pool ring",
                          (uint64_t)q->inflight_ring);
        telemetry_p36_u64(b, "counter", "qpool_reconnects_total",
                          "Total Qwen4 pool reconnect attempts that succeeded",
                          q->reconnects);
        telemetry_p36_u64(b, "counter", "qpool_errors_total",
                          "Total Qwen4 pool fatal link/protocol errors",
                          q->errors);
        telemetry_p36_u64(b, "counter", "qpool_decode_single_steps_total",
                          "Total single-row continuous decode steps submitted to the Qwen4 pool",
                          q->n_single);
        buf_puts(b,
                 "# HELP p36:qpool_decode_batch_groups_total Total batched decode groups submitted to the Qwen4 pool by row count\n"
                 "# TYPE p36:qpool_decode_batch_groups_total counter\n");
        for (int r = 2; r <= 4; r++) {
            buf_printf(b, "p36:qpool_decode_batch_groups_total{rows=\"%d\"} %llu\n",
                       r, (unsigned long long)q->n_groups[r]);
        }
        telemetry_p36_u64(b, "counter", "qpool_spec_cycles_total",
                          "Total pooled speculative verify cycles completed",
                          q->spec_cycles);
        telemetry_p36_u64(b, "counter", "qpool_spec_full_accepts_total",
                          "Total pooled speculative cycles with 100% draft acceptance",
                          q->spec_full_accepts);
        telemetry_p36_u64(b, "counter", "qpool_spec_replays_total",
                          "Total pooled speculative cycles that fell back to replay",
                          q->spec_replays);
        telemetry_p36_u64(b, "counter", "qpool_bytes_tx_total",
                          "Total RPC bytes transmitted from coordinator to Qwen4 pool workers",
                          q->bytes_tx);
        telemetry_p36_u64(b, "counter", "qpool_bytes_rx_total",
                          "Total RPC bytes received by coordinator from Qwen4 pool workers",
                          q->bytes_rx);
    }
}

static void telemetry_append_metrics(buf *b, const telemetry_snapshot *s) {
    telemetry_metric(b, "counter", "prompt_tokens_total",
                     "Number of prompt tokens processed, excluding cached tokens",
                     (double)s->prompt_tokens_total);
    telemetry_metric(b, "counter", "prompt_tokens_cached_total",
                     "Number of prompt tokens reused from the cache",
                     (double)s->prompt_tokens_cached_total);
    telemetry_metric(b, "counter", "prompt_seconds_total",
                     "Total time spent processing prompts",
                     s->prompt_seconds_total);
    telemetry_metric(b, "counter", "tokens_predicted_total",
                     "Number of generation tokens processed",
                     (double)s->tokens_predicted_total);
    telemetry_metric(b, "counter", "tokens_predicted_seconds_total",
                     "Total time spent generating tokens",
                     s->tokens_predicted_seconds_total);
    telemetry_metric(b, "counter", "n_decode_total",
                     "Total number of llama_decode() calls, excluding speculative decoding and multimodal decoding",
                     (double)s->n_decode_total);
    telemetry_metric(b, "counter", "n_tokens_max",
                     "Largest observed sequence length (prompt + generation)",
                     (double)s->n_tokens_max);
    telemetry_metric(b, "counter", "spec_decode_num_draft_tokens_total",
                     "Speculative: Total draft tokens generated",
                     (double)s->spec_draft_tokens_total);
    telemetry_metric(b, "counter", "spec_decode_num_accepted_tokens_total",
                     "Speculative: Total draft tokens accepted by the target model",
                     (double)s->spec_draft_accepted_total);
    telemetry_metric(b, "counter", "spec_decode_num_drafts_total",
                     "Total speculative decoding verification steps",
                     (double)s->spec_draft_verif_steps_total);

    telemetry_metric(b, "gauge", "prompt_tokens_seconds",
                     "Average prompt throughput in tokens/s",
                     s->prompt_tokens_seconds);
    telemetry_metric(b, "gauge", "predicted_tokens_seconds",
                     "Average generation throughput in tokens/s",
                     s->predicted_tokens_seconds);
    telemetry_metric(b, "gauge", "requests_processing",
                     "Number of requests processing",
                     (double)s->requests_processing);
    telemetry_metric(b, "gauge", "requests_deferred",
                     "Number of requests deferred",
                     (double)s->requests_deferred);
    telemetry_metric(b, "gauge", "n_busy_slots_per_decode",
                     "Average number of busy slots per llama_decode() call",
                     s->n_busy_slots_per_decode);

    if (s->include_p36) {
        telemetry_append_p36_metrics(b, s);
    }
}

static void telemetry_append_params(buf *b, const telemetry_slot *slot) {
    buf_printf(b,
        "{\"seed\":%llu,"
        "\"temperature\":%.9g,"
        "\"dynatemp_range\":0,"
        "\"dynatemp_exponent\":1,"
        "\"top_k\":%d,"
        "\"top_p\":%.9g,"
        "\"min_p\":%.9g,"
        "\"top_n_sigma\":-1,"
        "\"xtc_probability\":0,"
        "\"xtc_threshold\":0.1,"
        "\"typical_p\":1,"
        "\"repeat_last_n\":-1,"
        "\"repeat_penalty\":%.9g,"
        "\"presence_penalty\":%.9g,"
        "\"frequency_penalty\":%.9g,"
        "\"dry_multiplier\":0,"
        "\"dry_base\":1.75,"
        "\"dry_allowed_length\":2,"
        "\"dry_penalty_last_n\":-1,"
        "\"mirostat\":0,"
        "\"mirostat_tau\":5,"
        "\"mirostat_eta\":0.1,"
        "\"adaptive_target\":-1,"
        "\"adaptive_decay\":0,"
        "\"max_tokens\":%d,"
        "\"n_predict\":%d,"
        "\"n_keep\":0,"
        "\"n_discard\":0,"
        "\"ignore_eos\":%s,"
        "\"stream\":%s,"
        "\"n_probs\":0,"
        "\"min_keep\":0,"
        "\"chat_format\":\"content-only\","
        "\"reasoning_format\":\"none\","
        "\"reasoning_in_content\":false,"
        "\"generation_prompt\":\"\","
        "\"samplers\":[\"penalties\",\"top_k\",\"top_p\",\"min_p\",\"temperature\"],"
        "\"speculative.types\":",
        (unsigned long long)slot->seed,
        slot->temperature,
        slot->top_k,
        slot->top_p,
        slot->min_p,
        slot->repeat_penalty,
        slot->presence_penalty,
        slot->frequency_penalty,
        slot->max_tokens,
        slot->max_tokens,
        slot->ignore_eos ? "true" : "false",
        slot->stream ? "true" : "false");
    json_escape(b, slot->speculative_types[0] ? slot->speculative_types : "none");
    buf_puts(b,
        ",\"timings_per_token\":false,"
        "\"post_sampling_probs\":false,"
        "\"backend_sampling\":false,"
        "\"lora\":[]}");
}

static void telemetry_append_slots(buf *b, const telemetry_snapshot *s) {
    buf_putc(b, '[');
    for (int i = 0; i < s->slot_count; i++) {
        const telemetry_slot *slot = &s->slots[i];
        if (i) buf_putc(b, ',');
        buf_printf(b,
                   "{\"id\":%d,\"n_ctx\":%d,\"speculative\":%s,\"is_processing\":%s",
                   slot->id, slot->n_ctx,
                   slot->speculative ? "true" : "false",
                   slot->is_processing ? "true" : "false");
        if (s->qpool && slot->mtp_state != MTP_STATE_NA)
            buf_printf(b, ",\"mtp\":\"%s\"",
                       slot->mtp_state == MTP_STATE_ON ? "on" :
                       slot->mtp_state == MTP_STATE_OFF_HOLE ? "off (prefix filled without MTP)" : "off");
        if (s->qpool && s->qpool_live && slot->qpool_slot >= 0) {
            buf_printf(b, ",\"qpool_slot\":%d,\"remote_len\":%u,\"mtp_kv_end\":%u",
                       slot->qpool_slot, slot->remote_len, slot->mtp_kv_end);
        }
        if (slot->has_snapshot) {
            buf_printf(b,
                       ",\"id_task\":%d,"
                       "\"n_prompt_tokens\":%d,"
                       "\"n_prompt_tokens_processed\":%d,"
                       "\"n_prompt_tokens_cache\":%d",
                       slot->id_task, slot->n_prompt_tokens,
                       slot->n_prompt_tokens_processed,
                       slot->n_prompt_tokens_cache);
            buf_puts(b, ",\"params\":");
            telemetry_append_params(b, slot);
            buf_printf(b,
                       ",\"next_token\":[{\"has_next_token\":%s,"
                       "\"has_new_line\":%s,\"n_remain\":%d,\"n_decoded\":%d}]",
                       slot->has_next_token ? "true" : "false",
                       slot->has_new_line ? "true" : "false",
                       slot->n_remain, slot->n_decoded);
        }
        buf_putc(b, '}');
    }
    buf_putc(b, ']');
}

static bool send_metrics(server *s, int fd) {
    if (!s || !s->telemetry_enabled) {
        return http_error_not_supported(
            fd, "This server does not support metrics endpoint.");
    }
    if (!s->engine) return http_error(fd, 503, "no model currently loaded");

    telemetry_snapshot snap;
    if (!telemetry_snapshot_build(s, &snap, true))
        return http_error(fd, 500, "metrics snapshot failed");
    buf b = {0};
    telemetry_append_metrics(&b, &snap);
    telemetry_snapshot_free(&snap);
    char header[64];
    snprintf(header, sizeof(header), "Process-Start-Time-Unix: %lld\r\n",
             (long long)s->telemetry->t_start);
    bool ok = http_response_ex(fd, 200, "text/plain; version=0.0.4", b.ptr, header);
    buf_free(&b);
    return ok;
}

/* GET /expert-profile: the opt-in routed-expert histogram (feature-gap #23)
 * as documented JSON (docs/expert-profiling.md).  404-style "not supported"
 * when profiling was not enabled via --expert-profile / P36_EXPERT_PROFILE. */
static bool send_expert_profile(server *s, int fd) {
    size_t need;
    char *json;
    bool ok;
    (void)s;
    if (!p36_expertprof_enabled()) {
        return http_error_not_supported(
            fd, "This server does not support the expert-profile endpoint: "
                "start it with --expert-profile FILE or P36_EXPERT_PROFILE=FILE.");
    }
    need = p36_expertprof_render_json(NULL, 0);
    json = (char *)malloc(need + 1u);
    if (!json) return http_error(fd, 500, "expert profile render failed");
    p36_expertprof_render_json(json, need + 1u);
    ok = http_response(fd, 200, "application/json", json);
    free(json);
    return ok;
}

static bool send_slots(server *s, int fd, bool fail_on_no_slot) {
    if (!s || !s->slots_enabled) {
        return http_error_not_supported(
            fd, "This server does not support slots endpoint.");
    }
    if (!s->engine) return http_error(fd, 503, "no model currently loaded");

    telemetry_snapshot snap;
    if (!telemetry_snapshot_build(s, &snap, false))
        return http_error(fd, 500, "slots snapshot failed");
    if (fail_on_no_slot && snap.idle_slots == 0) {
        telemetry_snapshot_free(&snap);
        return http_error(fd, 503, "no slot available");
    }
    buf b = {0};
    telemetry_append_slots(&b, &snap);
    buf_putc(&b, '\n');
    telemetry_snapshot_free(&snap);
    bool ok = http_response(fd, 200, "application/json", b.ptr);
    buf_free(&b);
    return ok;
}

P36X(static bool p36x_stages_json(buf *b, const server *s, const p36_pool_status *ps);)
static void append_qpool_stages_json(buf *b, const server *s, const p36_pool_status *ps) {
    P36X(if (p36x_stages_json(b, s, ps)) return;)
    const uint32_t nl = ps->n_layers ? ps->n_layers : 40u;
    const uint32_t c0 = ps->nw >= 1 ? ps->cuts[0] : nl;
    const char *be = p36_backend_name(s->engine_opt.backend);
    buf_puts(b, "[{\"id\":0,\"role\":\"coordinator\",\"addr\":\"local\",\"backend\":");
    json_escape(b, be);
    buf_printf(b, ",\"layers\":[0,%u],\"head\":false}", c0);
    for (int k = 0; k < ps->nw && k < 2; k++) {
        const uint32_t lo = ps->cuts[k];
        const uint32_t hi = (k == ps->nw - 1) ? nl : ps->cuts[k + 1];
        const uint32_t wc = ps->w_caps[k];
        const bool head = (k == ps->nw - 1);
        const bool cap_mtp = (wc & 1u) != 0u && ((wc >> 8) & 0xffu) > 1u;
        const int cap_draft = cap_mtp ? (int)((wc >> 8) & 0xffu) : 0;
        const bool cap_batch = (wc & 2u) != 0u;
        const bool cap_batch_mtp = cap_batch && (wc & 4u) != 0u;
        const bool cap_json = (wc & 8u) != 0u;
        const bool cap_pos3 = (wc & 16u) != 0u;
        const bool cap_f16 = (wc & 32u) != 0u;
        const bool cap_ram = (wc & 64u) != 0u;
        buf_printf(b, ",{\"id\":%d,\"role\":\"worker\",\"addr\":", k + 1);
        json_escape(b, ps->addr[k]);
        buf_printf(b,
                   ",\"layers\":[%u,%u],\"head\":%s,"
                   "\"caps\":{\"mtp\":%s,\"mtp_draft\":%d,\"batch\":%s,\"batch_mtp\":%s,\"json\":%s,\"pos3\":%s,\"hidden_f16\":%s,\"ram_ckpt\":%s}}",
                   lo, hi, head ? "true" : "false",
                   cap_mtp ? "true" : "false", cap_draft,
                   cap_batch ? "true" : "false", cap_batch_mtp ? "true" : "false",
                   cap_json ? "true" : "false", cap_pos3 ? "true" : "false", cap_f16 ? "true" : "false",
                   cap_ram ? "true" : "false");
    }
    buf_putc(b, ']');
}

static void append_qpool_props_json(buf *b, const server *s, const p36_pool_status *ps) {
    char lt[160];
    p36_mtp_load_format(&s->qpool_mtp_load, lt, sizeof(lt));
    buf_printf(b,
               "{\"enabled\":true,\"workers\":%d,\"mtp_default\":%s,\"mtp_fill\":\"%s\",\"mtp_load\":",
               ps->nw,
               s->qpool_mtp_default ? "true" : "false",
               s->qpool_mtp_fill_always ? "always" : "request");
    json_escape(b, lt);
    buf_printf(b, ",\"parity\":%s,\"batch_on\":%s,\"batch_max\":%u,\"cuts\":[",
               s->qpool_parity ? "true" : "false",
               ps->batch_on ? "true" : "false",
               ps->batch_max);
    for (int k = 0; k < ps->nw && k < 2; k++) {
        if (k) buf_putc(b, ',');
        buf_printf(b, "%u", ps->cuts[k]);
    }
    buf_puts(b, "],\"stages\":");
    append_qpool_stages_json(b, s, ps);
    buf_putc(b, '}');
}

static void append_qpool_status_json(buf *b, const server *s, const p36_pool_status *ps) {
    char lt[160];
    p36_mtp_load_format(&s->qpool_mtp_load, lt, sizeof(lt));
    buf_printf(b,
               "{\"enabled\":true,\"connected\":%s,\"broken\":%s,\"last_error\":",
               ps->broken ? "false" : "true",
               ps->broken ? "true" : "false");
    json_escape(b, ps->last_err);
    buf_printf(b,
               ",\"workers\":%d,\"mtp_default\":%s,\"mtp_fill\":\"%s\",\"mtp_load\":",
               ps->nw,
               s->qpool_mtp_default ? "true" : "false",
               s->qpool_mtp_fill_always ? "always" : "request");
    json_escape(b, lt);
    buf_printf(b,
               ",\"parity\":%s,\"batch_on\":%s,\"batch_max\":%u,"
               "\"inflight_ring\":%u,\"inflight_cont\":%u,\"active_slots\":%u,"
               "\"reconnects\":%llu,\"errors\":%llu,"
               "\"decode\":{\"singles\":%llu,\"batch_2\":%llu,\"batch_3\":%llu,\"batch_4\":%llu},"
               "\"mtp\":{\"cycles\":%llu,\"drafted\":%llu,\"accepted\":%llu,\"full_accepts\":%llu,\"replays\":%llu},"
               "\"io\":{\"prefill_chunks\":%llu,\"prefill_tokens\":%llu,\"decode_steps\":%llu,"
               "\"bytes_tx\":%llu,\"bytes_rx\":%llu},\"cuts\":[",
               s->qpool_parity ? "true" : "false",
               ps->batch_on ? "true" : "false",
               ps->batch_max,
               ps->inflight_ring, ps->inflight_cont, ps->active_slots,
               (unsigned long long)ps->reconnects, (unsigned long long)ps->errors,
               (unsigned long long)ps->n_single,
               (unsigned long long)ps->n_groups[2],
               (unsigned long long)ps->n_groups[3],
               (unsigned long long)ps->n_groups[4],
               (unsigned long long)ps->spec_cycles,
               (unsigned long long)ps->spec_draft_tokens,
               (unsigned long long)ps->spec_accepted_tokens,
               (unsigned long long)ps->spec_full_accepts,
               (unsigned long long)ps->spec_replays,
               (unsigned long long)ps->prefill_chunks,
               (unsigned long long)ps->prefill_tokens,
               (unsigned long long)ps->decode_steps,
               (unsigned long long)ps->bytes_tx,
               (unsigned long long)ps->bytes_rx);
    for (int k = 0; k < ps->nw && k < 2; k++) {
        if (k) buf_putc(b, ',');
        buf_printf(b, "%u", ps->cuts[k]);
    }
    buf_puts(b, "],\"stages\":");
    append_qpool_stages_json(b, s, ps);
    buf_puts(b, ",\"slots\":[");
    for (int i = 0; i < s->slot_count; i++) {
        if (i) buf_putc(b, ',');
        int qid = -1;
        uint32_t rlen = 0u, mend = 0u;
        if (s->slots && s->slots[i].session) {
            p36_pool_slot_info(s->slots[i].session, &qid, &rlen, &mend);
        }
        const int ms = s->slots ? s->slots[i].mtp_state : MTP_STATE_NA;
        const char *mstr = ms == MTP_STATE_ON ? "on" :
                           ms == MTP_STATE_OFF_HOLE ? "off (hole)" :
                           ms == MTP_STATE_OFF ? "off" : "n/a";
        buf_printf(b, "{\"id\":%d,\"qpool_slot\":%d,\"remote_len\":%u,\"mtp_kv_end\":%u,\"mtp\":\"%s\"}",
                   i, qid, rlen, mend, mstr);
    }
    buf_puts(b, "]}\n");
}

static bool send_qpool(server *s, int fd) {
    if (!s || !s->qpool) {
        return http_error_not_supported(
            fd, "This server is not running in --qpool distributed mode.");
    }
    if (!s->engine) return http_error(fd, 503, "no model currently loaded");
    p36_pool_status ps;
    if (!p36_pool_get_status(s->engine, &ps)) {
        return http_error(fd, 500, "qpool status unavailable");
    }
    buf b = {0};
    append_qpool_status_json(&b, s, &ps);
    bool ok = http_response(fd, 200, "application/json", b.ptr);
    buf_free(&b);
    return ok;
}
