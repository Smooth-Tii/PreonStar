/* p36_memguard.h - Pure-C99 host memory guard, /proc/meminfo parser, and --plan estimator.
 *
 * Header-only with zero GPU or engine-link dependencies so both p36-server and
 * standalone CPU unit tests (tests/test_memguard.c) share one copy. */
#ifndef P36_MEMGUARD_H
#define P36_MEMGUARD_H

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define P36_MEM_GUARD_DEFAULT_MIB      256u
#define P36_MEM_GUARD_MIB_MAX          (1024u * 1024u)
#define P36_MEM_PLAN_SPIKE_CUSHION_MIB 256u
#define P36_MEM_PLAN_SPIKE_CUSHION_BYTES ((uint64_t)P36_MEM_PLAN_SPIKE_CUSHION_MIB << 20)
#define P36_MEM_PLAN_HEADROOM_BYTES    P36_MEM_PLAN_SPIKE_CUSHION_BYTES
#define P36_MEM_PLAN_VISION_ACT_BYTES  (64ULL << 20)
#define P36_MEM_CTX_AUTO_MIN           2048u
#define P36_MEMGUARD_CONTEXT_MAX       1048576u

typedef struct {
    uint64_t mem_total_bytes;
    uint64_t mem_available_bytes;
    uint64_t swap_total_bytes;
    uint64_t swap_free_bytes;
    bool has_mem_total;
    bool has_mem_available;
    bool has_swap_total;
    bool has_swap_free;
} p36_mem_info;

static inline bool p36_mem_parse_kb_line(const char *line, const char *key,
                                         uint64_t *bytes_out, bool *found_out) {
    const size_t klen = strlen(key);
    if (strncmp(line, key, klen) != 0) return false;
    const char *p = line + klen;
    while (*p == ' ' || *p == '\t') p++;
    if (!isdigit((unsigned char)*p)) return false;

    uint64_t val = 0;
    while (isdigit((unsigned char)*p)) {
        uint64_t d = (uint64_t)(*p - '0');
        if (val > (UINT64_MAX - d) / 10ULL) return false;
        val = val * 10ULL + d;
        p++;
    }
    while (*p == ' ' || *p == '\t') p++;

    char unit[16];
    size_t ulen = 0;
    while (*p && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') {
        if (ulen + 1 >= sizeof(unit)) return false;
        unit[ulen++] = *p++;
    }
    unit[ulen] = '\0';
    while (*p == ' ' || *p == '\t') p++;
    if (*p != '\0' && *p != '\r' && *p != '\n') return false;

    uint64_t mult = 1024ULL; /* /proc/meminfo reports kB = 1024 bytes */
    if (ulen == 0 || strcmp(unit, "kB") == 0 || strcmp(unit, "KiB") == 0 ||
        strcmp(unit, "KB") == 0) {
        mult = 1024ULL;
    } else if (strcmp(unit, "B") == 0) {
        mult = 1ULL;
    } else if (strcmp(unit, "mB") == 0 || strcmp(unit, "MiB") == 0 ||
               strcmp(unit, "MB") == 0) {
        mult = 1024ULL * 1024ULL;
    } else if (strcmp(unit, "gB") == 0 || strcmp(unit, "GiB") == 0 ||
               strcmp(unit, "GB") == 0) {
        mult = 1024ULL * 1024ULL * 1024ULL;
    } else {
        return false;
    }
    if (val > UINT64_MAX / mult) return false;
    *bytes_out = val * mult;
    *found_out = true;
    return true;
}

static inline bool p36_mem_parse_meminfo(const char *text, p36_mem_info *out) {
    if (!text || !out) return false;
    memset(out, 0, sizeof(*out));
    const char *p = text;
    while (*p) {
        const char *eol = strchr(p, '\n');
        size_t len = eol ? (size_t)(eol - p) : strlen(p);
        if (len > 0 && len < 256) {
            char line[256];
            memcpy(line, p, len);
            line[len] = '\0';
            (void)(p36_mem_parse_kb_line(line, "MemTotal:", &out->mem_total_bytes, &out->has_mem_total) ||
                   p36_mem_parse_kb_line(line, "MemAvailable:", &out->mem_available_bytes, &out->has_mem_available) ||
                   p36_mem_parse_kb_line(line, "SwapTotal:", &out->swap_total_bytes, &out->has_swap_total) ||
                   p36_mem_parse_kb_line(line, "SwapFree:", &out->swap_free_bytes, &out->has_swap_free));
        }
        if (!eol) break;
        p = eol + 1;
    }
    return out->has_mem_available;
}

static inline bool p36_mem_read_proc(p36_mem_info *out) {
    if (!out) return false;
    memset(out, 0, sizeof(*out));
    FILE *fp = fopen("/proc/meminfo", "r");
    if (!fp) return false;
    char buf[16384];
    size_t total = 0;
    while (total + 1 < sizeof(buf)) {
        size_t n = fread(buf + total, 1, sizeof(buf) - 1 - total, fp);
        if (n == 0) break;
        total += n;
    }
    fclose(fp);
    buf[total] = '\0';
    return p36_mem_parse_meminfo(buf, out);
}

static inline bool p36_mem_parse_guard_mib(const char *s, uint64_t *out_mib) {
    if (!s || !s[0] || !out_mib) return false;
    if (!isdigit((unsigned char)s[0])) return false;
    uint64_t v = 0;
    for (const char *p = s; *p; p++) {
        if (!isdigit((unsigned char)*p)) return false;
        uint64_t d = (uint64_t)(*p - '0');
        if (v > (uint64_t)P36_MEM_GUARD_MIB_MAX || v * 10ULL + d > (uint64_t)P36_MEM_GUARD_MIB_MAX) {
            return false;
        }
        v = v * 10ULL + d;
    }
    *out_mib = v;
    return true;
}

static inline uint64_t p36_mem_guard_mib_from_env(const char *env_val) {
    uint64_t mib = P36_MEM_GUARD_DEFAULT_MIB;
    if (env_val && env_val[0]) {
        uint64_t parsed = 0;
        if (p36_mem_parse_guard_mib(env_val, &parsed)) mib = parsed;
    }
    return mib;
}

static inline uint64_t p36_mem_guard_resolve_mib(int cli_guard_mib) {
    if (cli_guard_mib >= 0) {
        uint64_t v = (uint64_t)cli_guard_mib;
        return v > (uint64_t)P36_MEM_GUARD_MIB_MAX ? (uint64_t)P36_MEM_GUARD_MIB_MAX : v;
    }
    return p36_mem_guard_mib_from_env(getenv("P36_MEM_GUARD_MIB"));
}

static inline uint64_t p36_mem_guard_resolve_bytes(int cli_guard_mib) {
    return p36_mem_guard_resolve_mib(cli_guard_mib) * 1024ULL * 1024ULL;
}

static inline bool p36_mem_guard_ok(const p36_mem_info *info, uint64_t min_avail_bytes) {
    if (min_avail_bytes == 0) return true;
    if (!info || !info->has_mem_available) return false;
    return info->mem_available_bytes >= min_avail_bytes;
}

static inline bool p36_mem_is_inference_route(const char *method, const char *path) {
    if (!method || !path || strcmp(method, "POST") != 0) return false;
    return strcmp(path, "/v1/chat/completions") == 0 ||
           strcmp(path, "/v1/responses") == 0 ||
           strcmp(path, "/v1/completions") == 0 ||
           strcmp(path, "/v1/messages") == 0;
}

static inline bool p36_mem_guard_check_request(const char *method,
                                               const char *path,
                                               const p36_mem_info *info,
                                               uint64_t guard_bytes,
                                               char *err,
                                               size_t errlen) {
    if (!p36_mem_is_inference_route(method, path)) return true;
    if (guard_bytes == 0) return true;
    if (!info || !info->has_mem_available) return true;
    if (p36_mem_guard_ok(info, guard_bytes)) return true;
    if (err && errlen > 0) {
        uint64_t avail_mib = info->mem_available_bytes / (1024ULL * 1024ULL);
        uint64_t guard_mib = guard_bytes / (1024ULL * 1024ULL);
        snprintf(err, errlen,
                 "insufficient free memory (%llu MiB available < %llu MiB guard); retry shortly",
                 (unsigned long long)avail_mib,
                 (unsigned long long)guard_mib);
    }
    return false;
}

typedef bool (*p36_mem_read_fn)(p36_mem_info *out, void *ctx);
typedef bool (*p36_mem_reclaim_fn)(void *ctx);

/* Check the inference MemAvailable guard; when below the floor, invoke
 * reclaim_fn (e.g. trim idle GPU scratch), re-read MemAvailable, and re-check
 * once before rejecting. */
static inline bool p36_mem_guard_check_with_reclaim(const char *method,
                                                    const char *path,
                                                    uint64_t guard_bytes,
                                                    p36_mem_read_fn read_fn,
                                                    void *read_ctx,
                                                    p36_mem_reclaim_fn reclaim_fn,
                                                    void *reclaim_ctx,
                                                    bool *reclaimed_out,
                                                    uint64_t *avail_before_out,
                                                    uint64_t *avail_after_out,
                                                    char *err,
                                                    size_t errlen) {
    if (reclaimed_out) *reclaimed_out = false;
    if (avail_before_out) *avail_before_out = 0;
    if (avail_after_out) *avail_after_out = 0;
    if (!p36_mem_is_inference_route(method, path) || guard_bytes == 0 || !read_fn)
        return true;

    p36_mem_info mi;
    if (!read_fn(&mi, read_ctx) || !mi.has_mem_available) return true;
    if (avail_before_out) *avail_before_out = mi.mem_available_bytes;
    if (avail_after_out) *avail_after_out = mi.mem_available_bytes;

    if (p36_mem_guard_check_request(method, path, &mi, guard_bytes, err, errlen))
        return true;
    if (!reclaim_fn || !reclaim_fn(reclaim_ctx))
        return false;

    if (reclaimed_out) *reclaimed_out = true;
    if (!read_fn(&mi, read_ctx) || !mi.has_mem_available) return true;
    if (avail_after_out) *avail_after_out = mi.mem_available_bytes;
    return p36_mem_guard_check_request(method, path, &mi, guard_bytes, err, errlen);
}

/* ---- Lightweight model & memory plan inspection (no GPU, no engine open) ---- */

typedef enum {
    P36_MEM_MODEL_UNKNOWN = 0,
    P36_MEM_MODEL_GGUF,
    P36_MEM_MODEL_BCQ_DIR
} p36_mem_model_kind;

typedef enum {
    P36_MEM_ARCH_UNKNOWN = 0,
    P36_MEM_ARCH_QWEN35_MOE,
    P36_MEM_ARCH_QWEN27B,
    P36_MEM_ARCH_INKLING2
} p36_mem_arch_kind;

typedef enum {
    P36_MEM_KV_F16 = 0,
    P36_MEM_KV_Q8_0,
    P36_MEM_KV_Q4_0,
    P36_MEM_KV_SEALKV4,
    P36_MEM_KV_SEALKV2
} p36_mem_kv_type;

typedef enum {
    P36_MEM_VERDICT_UNKNOWN = 0,
    P36_MEM_VERDICT_OK,
    P36_MEM_VERDICT_TIGHT,
    P36_MEM_VERDICT_LIKELY_OOM
} p36_mem_verdict;

typedef enum {
    P36_MEM_VISION_AUTO = 0,
    P36_MEM_VISION_STAGED = 1,
    P36_MEM_VISION_RESIDENT = 2
} p36_mem_vision_mode;

typedef struct {
    p36_mem_model_kind kind;
    p36_mem_arch_kind arch;
    char arch_name[64];
    uint64_t gpu_weight_bytes;
    uint64_t host_ple_bytes;
    uint64_t host_embed_bytes;
    uint64_t mtp_shard_bytes;
    uint32_t shard_count;
    uint32_t max_ctx_train;
    bool has_ple_declared;
    bool has_ple_file;
    bool has_mtp_shard;
    char ple_file[64];
} p36_mem_model_stats;

typedef struct {
    uint64_t total_bytes;
    uint64_t raw_bytes;
    uint64_t compressed_bytes;
    uint64_t scratch_bytes;
    uint32_t prefill_cap;
} p36_mem_ctx_est;

typedef struct {
    uint64_t kv_raw_bytes;
    uint64_t qsa_kpool_bytes;
    uint64_t scratch_bytes;
    uint64_t total_bytes;
    p36_mem_kv_type type_k;
    p36_mem_kv_type type_v;
    bool active;
} p36_mem_mtp_est;

typedef p36_mem_ctx_est (*p36_mem_ctx_fn)(int ctx_size, void *ud);

typedef struct {
    const char *model_path;
    const char *vision_path;
    const char *mtp_path;
    const char *backend_name;
    bool is_cpu;
    bool ssd_streaming;
    bool ctx_auto;
    p36_mem_vision_mode vision_mode;
    p36_mem_kv_type cache_type_k;
    p36_mem_kv_type cache_type_v;
    int ctx_size;
    uint32_t prefill_chunk;
    int slot_count;
    int mtp_draft_tokens;
    uint64_t guard_bytes;
    uint64_t spike_cushion_bytes;
    uint64_t safety_headroom_bytes;
    uint64_t ram_kv_pool_bytes;   /* --ram-kv-pool-mib: pinned prefix-KV snapshots */
    uint64_t nvme_kv_ram_bytes;   /* --nvme-kv-ram-mib: paged NVMe KV RAM LRU pool */
    p36_mem_ctx_fn ctx_fn;
    void *ctx_ud;
} p36_mem_plan_input;

typedef struct {
    p36_mem_model_stats model;
    p36_mem_info mem;
    bool has_mem;
    uint64_t vision_bytes;
    uint64_t vision_act_bytes;
    uint64_t vision_budget_bytes;
    p36_mem_vision_mode vision_mode;
    bool vision_found;
    uint64_t mtp_bytes;
    bool mtp_found;
    bool mtp_active;
    p36_mem_ctx_est per_slot_ctx;
    p36_mem_mtp_est mtp_ctx;
    int slot_count;
    uint64_t total_ctx_bytes;
    uint64_t total_estimated_bytes;
    uint64_t ram_kv_pool_bytes;
    uint64_t nvme_kv_ram_bytes;
    uint64_t guard_bytes;
    uint64_t spike_cushion_bytes;
    uint64_t safety_headroom_bytes;
    p36_mem_verdict verdict;
    uint32_t max_safe_ctx;
    uint32_t resolved_ctx;
    bool ctx_auto;
    bool ctx_auto_failed;
} p36_mem_plan;

static inline p36_mem_arch_kind p36_mem_classify_arch(const char *arch) {
    if (!arch || !arch[0]) return P36_MEM_ARCH_UNKNOWN;
    if (strcmp(arch, "inkling2_loop") == 0 || strcmp(arch, "inkling2") == 0) {
        return P36_MEM_ARCH_INKLING2;
    }
    if (strcmp(arch, "qwen35") == 0) {
        return P36_MEM_ARCH_QWEN27B;
    }
    if (strcmp(arch, "qwen35moe") == 0 || strcmp(arch, "qwen4exp") == 0 ||
        strcmp(arch, "qwen4_moe") == 0 || strcmp(arch, "clover_moe") == 0) {
        return P36_MEM_ARCH_QWEN35_MOE;
    }
    return P36_MEM_ARCH_UNKNOWN;
}

static inline char *p36_mem_join_path(const char *dir, const char *name) {
    size_t dlen = strlen(dir);
    size_t nlen = strlen(name);
    char *out = (char *)malloc(dlen + nlen + 2);
    if (!out) return NULL;
    memcpy(out, dir, dlen);
    out[dlen] = '/';
    memcpy(out + dlen + 1, name, nlen + 1);
    return out;
}

static inline bool p36_mem_ends_with(const char *s, const char *suf) {
    size_t sl = strlen(s);
    size_t fl = strlen(suf);
    return sl >= fl && strcmp(s + sl - fl, suf) == 0;
}

/* ---- Minimal streaming JSON cursor for bcq.json ---- */
typedef struct {
    const char *p;
    const char *end;
} p36_mg_jcur;

static inline void p36_mg_jws(p36_mg_jcur *c) {
    while (c->p < c->end) {
        unsigned char ch = (unsigned char)*c->p;
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') c->p++;
        else break;
    }
}

static inline bool p36_mg_jeat(p36_mg_jcur *c, char ch) {
    p36_mg_jws(c);
    if (c->p < c->end && *c->p == ch) {
        c->p++;
        return true;
    }
    return false;
}

static inline bool p36_mg_jnull(p36_mg_jcur *c) {
    p36_mg_jws(c);
    if (c->end - c->p >= 4 && memcmp(c->p, "null", 4) == 0) {
        c->p += 4;
        return true;
    }
    return false;
}

static inline bool p36_mg_jbool(p36_mg_jcur *c, bool *out) {
    p36_mg_jws(c);
    if (c->end - c->p >= 4 && memcmp(c->p, "true", 4) == 0) {
        c->p += 4;
        *out = true;
        return true;
    }
    if (c->end - c->p >= 5 && memcmp(c->p, "false", 5) == 0) {
        c->p += 5;
        *out = false;
        return true;
    }
    return false;
}

static inline bool p36_mg_jstr_fixed(p36_mg_jcur *c, char *dst, size_t cap) {
    p36_mg_jws(c);
    if (c->p >= c->end || *c->p != '"') return false;
    c->p++;
    size_t len = 0;
    while (c->p < c->end) {
        unsigned char ch = (unsigned char)*c->p++;
        if (ch == '"') {
            if (cap > 0) dst[len < cap ? len : cap - 1] = '\0';
            return true;
        }
        if (ch == '\\') {
            if (c->p >= c->end) return false;
            unsigned char esc = (unsigned char)*c->p++;
            if (esc == 'u') {
                if (c->end - c->p < 4) return false;
                c->p += 4;
                ch = '?';
            } else {
                ch = (esc == 'n') ? '\n' : (esc == 'r') ? '\r' : (esc == 't') ? '\t' : esc;
            }
        }
        if (cap > 0 && len + 1 < cap) dst[len++] = (char)ch;
    }
    return false;
}

static inline bool p36_mg_ju64(p36_mg_jcur *c, uint64_t *out) {
    p36_mg_jws(c);
    if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
    uint64_t v = 0;
    while (c->p < c->end && isdigit((unsigned char)*c->p)) {
        uint64_t d = (uint64_t)(*c->p - '0');
        if (v > (UINT64_MAX - d) / 10ULL) return false;
        v = v * 10ULL + d;
        c->p++;
    }
    *out = v;
    return true;
}

static inline bool p36_mg_jskip(p36_mg_jcur *c, int depth) {
    if (depth > 32) return false;
    p36_mg_jws(c);
    if (c->p >= c->end) return false;
    char ch = *c->p;
    if (ch == '"') {
        char tmp[8];
        return p36_mg_jstr_fixed(c, tmp, sizeof(tmp));
    }
    if (ch == '{') {
        c->p++;
        if (p36_mg_jeat(c, '}')) return true;
        char k[8];
        for (;;) {
            if (!p36_mg_jstr_fixed(c, k, sizeof(k)) || !p36_mg_jeat(c, ':') ||
                !p36_mg_jskip(c, depth + 1)) {
                return false;
            }
            if (p36_mg_jeat(c, ',')) continue;
            return p36_mg_jeat(c, '}');
        }
    }
    if (ch == '[') {
        c->p++;
        if (p36_mg_jeat(c, ']')) return true;
        for (;;) {
            if (!p36_mg_jskip(c, depth + 1)) return false;
            if (p36_mg_jeat(c, ',')) continue;
            return p36_mg_jeat(c, ']');
        }
    }
    if (c->end - c->p >= 4 && memcmp(c->p, "true", 4) == 0) { c->p += 4; return true; }
    if (c->end - c->p >= 5 && memcmp(c->p, "false", 5) == 0) { c->p += 5; return true; }
    if (c->end - c->p >= 4 && memcmp(c->p, "null", 4) == 0) { c->p += 4; return true; }
    if (ch == '-' || isdigit((unsigned char)ch)) {
        if (*c->p == '-') c->p++;
        if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
        while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
        if (c->p < c->end && *c->p == '.') {
            c->p++;
            if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
            while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
        }
        if (c->p < c->end && (*c->p == 'e' || *c->p == 'E')) {
            c->p++;
            if (c->p < c->end && (*c->p == '+' || *c->p == '-')) c->p++;
            if (c->p >= c->end || !isdigit((unsigned char)*c->p)) return false;
            while (c->p < c->end && isdigit((unsigned char)*c->p)) c->p++;
        }
        return true;
    }
    return false;
}

typedef struct {
    uint64_t ple_size_bytes;
    uint64_t ple_rows;
    uint64_t ple_row_bytes;
    uint64_t manifest_gpu_tensor_bytes;
    uint64_t manifest_host_head_bytes;
    uint64_t manifest_layer_blob_bytes;
} p36_mg_bcq_parsed;

static inline bool p36_mg_parse_bcq_json(const char *path,
                                         p36_mem_model_stats *stats,
                                         p36_mg_bcq_parsed *parsed) {
    memset(parsed, 0, sizeof(*parsed));
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    if (fseeko(fp, 0, SEEK_END) != 0) { fclose(fp); return false; }
    off_t sz = ftello(fp);
    if (sz <= 0 || sz > (16LL << 20) || fseeko(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return false;
    }
    char *txt = (char *)malloc((size_t)sz + 1);
    if (!txt) { fclose(fp); return false; }
    size_t nr = fread(txt, 1, (size_t)sz, fp);
    fclose(fp);
    if (nr != (size_t)sz) { free(txt); return false; }
    txt[nr] = '\0';

    p36_mg_jcur c = { txt, txt + nr };
    bool ok = p36_mg_jeat(&c, '{');
    if (ok && !p36_mg_jeat(&c, '}')) {
        char k[64], f[64], s[128];
        for (;;) {
            if (!p36_mg_jstr_fixed(&c, k, sizeof(k)) || !p36_mg_jeat(&c, ':')) { ok = false; break; }
            if (strcmp(k, "arch") == 0) {
                ok = p36_mg_jstr_fixed(&c, stats->arch_name, sizeof(stats->arch_name));
                if (ok) stats->arch = p36_mem_classify_arch(stats->arch_name);
            } else if (strcmp(k, "ple_ngram") == 0) {
                if (!p36_mg_jnull(&c)) {
                    ok = p36_mg_jeat(&c, '{');
                    if (ok && !p36_mg_jeat(&c, '}')) {
                        for (;;) {
                            if (!p36_mg_jstr_fixed(&c, f, sizeof(f)) || !p36_mg_jeat(&c, ':')) { ok = false; break; }
                            if (strcmp(f, "file") == 0) {
                                ok = p36_mg_jstr_fixed(&c, stats->ple_file, sizeof(stats->ple_file));
                            } else if (strcmp(f, "size_bytes") == 0) {
                                ok = p36_mg_ju64(&c, &parsed->ple_size_bytes);
                            } else if (strcmp(f, "rows") == 0) {
                                ok = p36_mg_ju64(&c, &parsed->ple_rows);
                            } else if (strcmp(f, "row_bytes") == 0) {
                                ok = p36_mg_ju64(&c, &parsed->ple_row_bytes);
                            } else {
                                ok = p36_mg_jskip(&c, 0);
                            }
                            if (!ok) break;
                            if (p36_mg_jeat(&c, ',')) continue;
                            ok = p36_mg_jeat(&c, '}');
                            break;
                        }
                    }
                    if (ok && stats->ple_file[0] != '\0') stats->has_ple_declared = true;
                }
            } else if (strcmp(k, "tensors") == 0) {
                ok = p36_mg_jeat(&c, '{');
                if (ok && !p36_mg_jeat(&c, '}')) {
                    for (;;) {
                        if (!p36_mg_jstr_fixed(&c, s, sizeof(s)) || !p36_mg_jeat(&c, ':') ||
                            !p36_mg_jeat(&c, '{')) {
                            ok = false; break;
                        }
                        char tfile[64] = {0}, tcodec[32] = {0};
                        uint64_t tnbytes = 0;
                        bool host_only = false;
                        if (!p36_mg_jeat(&c, '}')) {
                            for (;;) {
                                if (!p36_mg_jstr_fixed(&c, f, sizeof(f)) || !p36_mg_jeat(&c, ':')) { ok = false; break; }
                                if (strcmp(f, "file") == 0) ok = p36_mg_jstr_fixed(&c, tfile, sizeof(tfile));
                                else if (strcmp(f, "codec") == 0) ok = p36_mg_jstr_fixed(&c, tcodec, sizeof(tcodec));
                                else if (strcmp(f, "nbytes") == 0) ok = p36_mg_ju64(&c, &tnbytes);
                                else if (strcmp(f, "host_only") == 0) ok = p36_mg_jbool(&c, &host_only);
                                else ok = p36_mg_jskip(&c, 0);
                                if (!ok) break;
                                if (p36_mg_jeat(&c, ',')) continue;
                                ok = p36_mg_jeat(&c, '}');
                                break;
                            }
                        }
                        if (!ok) break;
                        if (host_only || strcmp(tcodec, "bf16_u16") == 0) {
                            if (strcmp(tfile, "head.safetensors") == 0 || tfile[0] == '\0') {
                                parsed->manifest_host_head_bytes += tnbytes;
                            }
                        } else if (strcmp(tcodec, "raw") != 0 ||
                                   strcmp(s, "hyper_connection_mixer.input_mix_weight_down.weight") == 0 ||
                                   strcmp(s, "hyper_connection_mixer.input_mix_weight_up.weight") == 0) {
                            parsed->manifest_gpu_tensor_bytes += tnbytes;
                        }
                        if (p36_mg_jeat(&c, ',')) continue;
                        ok = p36_mg_jeat(&c, '}');
                        break;
                    }
                }
            } else if (strcmp(k, "layers") == 0) {
                ok = p36_mg_jeat(&c, '[');
                if (ok && !p36_mg_jeat(&c, ']')) {
                    for (;;) {
                        if (!p36_mg_jeat(&c, '{')) { ok = false; break; }
                        uint64_t bbytes = 0;
                        if (!p36_mg_jeat(&c, '}')) {
                            for (;;) {
                                if (!p36_mg_jstr_fixed(&c, f, sizeof(f)) || !p36_mg_jeat(&c, ':')) { ok = false; break; }
                                if (strcmp(f, "blob_bytes") == 0) ok = p36_mg_ju64(&c, &bbytes);
                                else ok = p36_mg_jskip(&c, 0);
                                if (!ok) break;
                                if (p36_mg_jeat(&c, ',')) continue;
                                ok = p36_mg_jeat(&c, '}');
                                break;
                            }
                        }
                        if (!ok) break;
                        parsed->manifest_layer_blob_bytes += bbytes;
                        if (p36_mg_jeat(&c, ',')) continue;
                        ok = p36_mg_jeat(&c, ']');
                        break;
                    }
                }
            } else if (strcmp(k, "max_position_embeddings") == 0) {
                uint64_t mpe = 0;
                ok = p36_mg_ju64(&c, &mpe);
                if (ok && mpe > 0) {
                    stats->max_ctx_train = (uint32_t)(mpe > P36_MEMGUARD_CONTEXT_MAX ? P36_MEMGUARD_CONTEXT_MAX : mpe);
                }
            } else if (strcmp(k, "text_config") == 0) {
                if (p36_mg_jnull(&c)) {
                    ok = true;
                } else {
                    ok = p36_mg_jeat(&c, '{');
                    if (ok && !p36_mg_jeat(&c, '}')) {
                        for (;;) {
                            if (!p36_mg_jstr_fixed(&c, f, sizeof(f)) || !p36_mg_jeat(&c, ':')) { ok = false; break; }
                            if (strcmp(f, "max_position_embeddings") == 0) {
                                uint64_t mpe = 0;
                                ok = p36_mg_ju64(&c, &mpe);
                                if (ok && mpe > 0) {
                                    stats->max_ctx_train = (uint32_t)(mpe > P36_MEMGUARD_CONTEXT_MAX ? P36_MEMGUARD_CONTEXT_MAX : mpe);
                                }
                            } else {
                                ok = p36_mg_jskip(&c, 0);
                            }
                            if (!ok) break;
                            if (p36_mg_jeat(&c, ',')) continue;
                            ok = p36_mg_jeat(&c, '}');
                            break;
                        }
                    }
                }
            } else {
                ok = p36_mg_jskip(&c, 0);
            }
            if (!ok) break;
            if (p36_mg_jeat(&c, ',')) continue;
            ok = p36_mg_jeat(&c, '}');
            break;
        }
    }
    free(txt);
    return ok;
}

static inline bool p36_mg_gguf_rd(FILE *f, void *p, size_t n) {
    return fread(p, 1, n, f) == n;
}

static inline bool p36_mg_gguf_skip(FILE *f, uint32_t t, int depth) {
    static const uint8_t sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (t > 12 || depth > 8) return false;
    if (t == 8) {
        uint64_t n = 0;
        if (!p36_mg_gguf_rd(f, &n, 8) || n > (uint64_t)INT64_MAX) return false;
        return fseeko(f, (off_t)n, SEEK_CUR) == 0;
    }
    if (t == 9) {
        uint32_t et = 0;
        uint64_t n = 0;
        if (!p36_mg_gguf_rd(f, &et, 4) || !p36_mg_gguf_rd(f, &n, 8) || et > 12) return false;
        if (et != 8 && et != 9) {
            if (sz[et] == 0 || n > (uint64_t)INT64_MAX / sz[et]) return false;
            return fseeko(f, (off_t)(n * sz[et]), SEEK_CUR) == 0;
        }
        if (n > 1000000u) return false;
        for (uint64_t i = 0; i < n; i++) {
            if (!p36_mg_gguf_skip(f, et, depth + 1)) return false;
        }
        return true;
    }
    return fseeko(f, sz[t], SEEK_CUR) == 0;
}

static inline void p36_mg_peek_gguf_arch(const char *path, p36_mem_model_stats *stats) {
    FILE *f = fopen(path, "rb");
    if (!f) return;
    uint32_t magic = 0, ver = 0;
    uint64_t nt = 0, nk = 0;
    if (!p36_mg_gguf_rd(f, &magic, 4) || magic != 0x46554747u ||
        !p36_mg_gguf_rd(f, &ver, 4) || ver < 2 ||
        !p36_mg_gguf_rd(f, &nt, 8) || !p36_mg_gguf_rd(f, &nk, 8)) {
        fclose(f);
        return;
    }
    uint64_t limit = nk < 128 ? nk : 128;
    char key[128];
    for (uint64_t i = 0; i < limit; i++) {
        uint64_t kl = 0;
        uint32_t t = 0;
        if (!p36_mg_gguf_rd(f, &kl, 8)) break;
        if (kl >= sizeof(key)) {
            if (kl > (uint64_t)INT64_MAX || fseeko(f, (off_t)kl, SEEK_CUR) != 0) break;
            key[0] = '\0';
        } else {
            if (!p36_mg_gguf_rd(f, key, (size_t)kl)) break;
            key[kl] = '\0';
        }
        if (!p36_mg_gguf_rd(f, &t, 4)) break;
        if (strcmp(key, "general.architecture") == 0 && t == 8) {
            uint64_t n = 0;
            if (!p36_mg_gguf_rd(f, &n, 8)) break;
            if (n < sizeof(stats->arch_name)) {
                if (!p36_mg_gguf_rd(f, stats->arch_name, (size_t)n)) break;
                stats->arch_name[n] = '\0';
                stats->arch = p36_mem_classify_arch(stats->arch_name);
            } else {
                if (n > (uint64_t)INT64_MAX || fseeko(f, (off_t)n, SEEK_CUR) != 0) break;
            }
            if (stats->arch_name[0] && stats->max_ctx_train > 0) break;
            continue;
        }
        if (p36_mem_ends_with(key, ".context_length") && (t == 4 || t == 10)) {
            uint64_t v = 0;
            if (!p36_mg_gguf_rd(f, &v, t == 4 ? 4 : 8)) break;
            if (v > 0) {
                stats->max_ctx_train = (uint32_t)(v > P36_MEMGUARD_CONTEXT_MAX ? P36_MEMGUARD_CONTEXT_MAX : v);
            }
            if (stats->arch_name[0] && stats->max_ctx_train > 0) break;
            continue;
        }
        if (!p36_mg_gguf_skip(f, t, 0)) break;
    }
    fclose(f);
}

/* Sum the shards of a BCQ subfolder: experts/ (Qwen4, Inkling-2) or layers/ (Muse-Glimmer). A flat pack has neither. */
static inline uint64_t p36_mg_shard_dir_bytes(const char *path, const char *sub, uint32_t *shard_count) {
    uint64_t total = 0;
    char *dir = p36_mem_join_path(path, sub);
    DIR *d = dir ? opendir(dir) : NULL;
    struct dirent *de;
    while (d && (de = readdir(d)) != NULL) {
        if (!p36_mem_ends_with(de->d_name, ".safetensors")) continue;
        char *fpath = p36_mem_join_path(dir, de->d_name);
        struct stat fst;
        if (fpath && stat(fpath, &fst) == 0 && S_ISREG(fst.st_mode)) {
            total += (uint64_t)fst.st_size;
            (*shard_count)++;
        }
        free(fpath);
    }
    if (d) closedir(d);
    free(dir);
    return total;
}

static inline bool p36_mem_inspect_model(const char *path,
                                         p36_mem_model_stats *out,
                                         char *err, size_t errlen) {
    if (!out) return false;
    memset(out, 0, sizeof(*out));
    if (!path || !path[0]) {
        if (err && errlen) snprintf(err, errlen, "empty model path");
        return false;
    }
    struct stat st;
    if (stat(path, &st) != 0) {
        if (err && errlen) snprintf(err, errlen, "cannot access '%s': %s", path, strerror(errno));
        return false;
    }

    if (S_ISDIR(st.st_mode)) {
        char *manifest = p36_mem_join_path(path, "bcq.json");
        if (!manifest) {
            if (err && errlen) snprintf(err, errlen, "out of memory");
            return false;
        }
        struct stat mst;
        bool has_bcq = (stat(manifest, &mst) == 0 && S_ISREG(mst.st_mode));
        if (!has_bcq) {
            free(manifest);
            if (err && errlen) snprintf(err, errlen, "'%s' is a directory without bcq.json", path);
            return false;
        }
        p36_mg_bcq_parsed parsed;
        if (!p36_mg_parse_bcq_json(manifest, out, &parsed)) {
            free(manifest);
            if (err && errlen) snprintf(err, errlen, "failed to parse '%s/bcq.json'", path);
            return false;
        }
        free(manifest);
        out->kind = P36_MEM_MODEL_BCQ_DIR;

        DIR *d = opendir(path);
        if (!d) {
            if (err && errlen) snprintf(err, errlen, "cannot open directory '%s': %s", path, strerror(errno));
            return false;
        }
        uint64_t head_file_bytes = 0;
        uint64_t other_st_bytes = 0;
        struct dirent *de;
        while ((de = readdir(d)) != NULL) {
            const char *name = de->d_name;
            if (!p36_mem_ends_with(name, ".safetensors")) continue;
            char *fpath = p36_mem_join_path(path, name);
            if (!fpath) continue;
            struct stat fst;
            if (stat(fpath, &fst) == 0 && S_ISREG(fst.st_mode)) {
                uint64_t fsz = (uint64_t)fst.st_size;
                out->shard_count++;
                if (strcmp(name, "mtp.safetensors") == 0) {
                    out->has_mtp_shard = true;
                    out->mtp_shard_bytes = fsz;
                } else if (strcmp(name, "head.safetensors") == 0) {
                    head_file_bytes = fsz;
                } else {
                    other_st_bytes += fsz;
                }
            }
            free(fpath);
        }
        closedir(d);
        other_st_bytes += p36_mg_shard_dir_bytes(path, "experts", &out->shard_count);
        other_st_bytes += p36_mg_shard_dir_bytes(path, "layers", &out->shard_count);

        /* Host-mmap'd PLE n-gram table is NEVER counted as GPU VRAM. */
        const char *ple_name = out->ple_file[0] ? out->ple_file : "ple_ngram.bin";
        char *ple_path = p36_mem_join_path(path, ple_name);
        if (ple_path) {
            struct stat pst;
            if (stat(ple_path, &pst) == 0 && S_ISREG(pst.st_mode)) {
                out->has_ple_file = true;
                out->host_ple_bytes = (uint64_t)pst.st_size;
            }
            free(ple_path);
        }
        if (!out->has_ple_file && out->has_ple_declared) {
            out->host_ple_bytes = parsed.ple_size_bytes
                ? parsed.ple_size_bytes
                : parsed.ple_rows * parsed.ple_row_bytes;
        }

        if (other_st_bytes + head_file_bytes > 0) {
            uint64_t head_gpu = head_file_bytes;
            if (parsed.manifest_host_head_bytes > 0) {
                if (parsed.manifest_host_head_bytes <= head_gpu) {
                    head_gpu -= parsed.manifest_host_head_bytes;
                    out->host_embed_bytes = parsed.manifest_host_head_bytes;
                } else {
                    out->host_embed_bytes = head_file_bytes;
                    head_gpu = 0;
                }
            }
            out->gpu_weight_bytes = other_st_bytes + head_gpu;
        } else {
            out->gpu_weight_bytes = parsed.manifest_gpu_tensor_bytes + parsed.manifest_layer_blob_bytes;
            out->host_embed_bytes = parsed.manifest_host_head_bytes;
        }
        return true;
    }

    if (S_ISREG(st.st_mode)) {
        out->kind = P36_MEM_MODEL_GGUF;
        out->gpu_weight_bytes = (uint64_t)st.st_size;
        out->shard_count = 1;
        p36_mg_peek_gguf_arch(path, out);
        return true;
    }

    if (err && errlen) snprintf(err, errlen, "'%s' is neither a GGUF file nor a BCQ directory", path);
    return false;
}

/* ---- Pure-C99 KV + recurrent + scratch fallback estimator ---- */

static inline uint32_t p36_mg_kv_row_bytes(p36_mem_kv_type t, uint32_t elems) {
    switch (t) {
    case P36_MEM_KV_F16: return elems * 2u;
    case P36_MEM_KV_Q8_0: return ((elems + 31u) / 32u) * 34u;
    case P36_MEM_KV_Q4_0: return ((elems + 31u) / 32u) * 18u;
    case P36_MEM_KV_SEALKV4:
    case P36_MEM_KV_SEALKV2: {
        uint32_t bits = (t == P36_MEM_KV_SEALKV4) ? 4u : 2u;
        return (elems / 128u) * (16u * bits + 4u) * 4u;
    }
    default: return 0;
    }
}

static inline uint64_t p36_mg_sealkv_bytes(p36_mem_kv_type t, uint32_t prefill_cap, uint32_t rows) {
    uint32_t bits = (t == P36_MEM_KV_SEALKV4) ? 4u : 2u;
    uint32_t ring = (256u + 32u + prefill_cap + 15u) & ~15u;
    uint32_t blk_off = 1024u + (128u + ring) * 256u;
    uint32_t blk_words = 16u * (16u * bits + 4u) + 68u;
    uint64_t nblk = rows > 128u ? (rows - 128u + 15u) / 16u : 0u;
    return 4ULL * ((uint64_t)blk_off + nblk * (uint64_t)blk_words);
}

static inline uint64_t p36_mg_ink_kv_row_bytes(void) {
    const char *f16 = getenv("P36_INK_KV_F16");
    const char *q8  = getenv("P36_INK_KV_Q8");
    const char *q4  = getenv("P36_INK_KV_Q4");
    if (f16 && f16[0] && f16[0] != '0') return 1024ULL * sizeof(uint16_t);
    if ((q8 && q8[0] && q8[0] != '0') || (q4 && q4[0] == '0')) return 8ULL * 136ULL;
    return 8ULL * 80ULL;
}

static inline p36_mem_ctx_est p36_mem_estimate_ctx_arch_ex(p36_mem_arch_kind arch,
                                                           bool is_cpu,
                                                           int ctx_size,
                                                           uint32_t prefill_chunk,
                                                           p36_mem_kv_type ctk,
                                                           p36_mem_kv_type ctv,
                                                           uint64_t nvme_kv_ram_bytes) {
    p36_mem_ctx_est m;
    memset(&m, 0, sizeof(m));
    if (ctx_size <= 0) return m;

    uint32_t cap = prefill_chunk ? prefill_chunk : (is_cpu ? 16u : 1024u);
    if (!is_cpu) {
        const char *unsafe = getenv("P36_VK_PREFILL_CHUNK_UNSAFE");
        bool allow_unsafe = (unsafe && unsafe[0] && strcmp(unsafe, "0") != 0);
        if (!allow_unsafe && cap > 1024u) cap = 1024u;
    }
    m.prefill_cap = cap;

    if (is_cpu) {
        uint64_t n_layer = (arch == P36_MEM_ARCH_QWEN27B) ? 64ULL : 40ULL;
        uint64_t n_embd = (arch == P36_MEM_ARCH_QWEN27B) ? 5120ULL : 2048ULL;
        uint64_t n_head = (arch == P36_MEM_ARCH_QWEN27B) ? 24ULL : 16ULL;
        uint64_t n_hkv = (arch == P36_MEM_ARCH_QWEN27B) ? 4ULL : 2ULL;
        uint64_t n_hd = 256ULL;
        uint64_t n_vd = 256ULL;
        uint64_t n_expert = (arch == P36_MEM_ARCH_QWEN27B) ? 1ULL : 256ULL;
        uint64_t n_ff_shared = (arch == P36_MEM_ARCH_QWEN27B) ? 17408ULL : 512ULL;
        uint64_t n_ssm_state = 128ULL, n_ssm_group = 16ULL;
        uint64_t n_ssm_dt_rank = (arch == P36_MEM_ARCH_QWEN27B) ? 48ULL : 32ULL;
        uint64_t n_ssm_inner = (arch == P36_MEM_ARCH_QWEN27B) ? 6144ULL : 4096ULL;
        uint64_t n_ssm_conv_dim = n_ssm_group * n_ssm_state * 2ULL + n_ssm_inner;
        uint64_t cpu_scratch_floats = 4ULL * n_ssm_conv_dim;
        m.raw_bytes = n_layer * n_hkv * n_hd * (uint64_t)ctx_size * sizeof(float);
        m.compressed_bytes = n_layer * n_ssm_state * n_ssm_group * sizeof(float);
        m.scratch_bytes =
            n_embd * 2ULL * sizeof(float) +
            cpu_scratch_floats * 6ULL * sizeof(float) +
            (uint64_t)cap * n_embd * 3ULL * sizeof(float) +
            (uint64_t)cap * (n_head * n_hd * 2ULL) * sizeof(float) +
            (uint64_t)cap * n_ssm_inner * 3ULL * sizeof(float) +
            (uint64_t)cap * n_hkv * (n_hd + n_vd) * sizeof(float) +
            (uint64_t)cap * n_ssm_conv_dim * sizeof(float) +
            (uint64_t)cap * n_ssm_dt_rank * 2ULL * sizeof(float) +
            (uint64_t)cap * n_expert * sizeof(float) +
            (uint64_t)cap * n_ff_shared * 4ULL * sizeof(float) +
            (uint64_t)cap * sizeof(float) +
            (uint64_t)cap * 19856ULL;
        m.total_bytes = m.raw_bytes + m.compressed_bytes + m.scratch_bytes;
        return m;
    }

    if (arch == P36_MEM_ARCH_INKLING2) {
        uint64_t n_log = 48ULL;
        uint64_t full_layers = n_log / 6ULL;
        uint64_t swa_layers = n_log - full_layers;
        uint64_t kv_row = p36_mg_ink_kv_row_bytes();
        uint64_t conv_per_layer = (2ULL * 3ULL * 1024ULL + 2ULL * 3ULL * 2304ULL) * sizeof(float);
        m.raw_bytes = full_layers * (uint64_t)ctx_size * (2ULL * kv_row);
        m.compressed_bytes = swa_layers * 1024ULL * (2ULL * kv_row) + n_log * conv_per_layer;
        m.scratch_bytes = (uint64_t)cap * 240000ULL + 201024ULL * sizeof(float);
        m.total_bytes = m.raw_bytes + m.compressed_bytes + m.scratch_bytes;
        return m;
    }

    /* Qwen35MoE / Qwen4 (default) or Qwen27B dense */
    const bool dense27 = (arch == P36_MEM_ARCH_QWEN27B);
    const uint64_t n_layer = dense27 ? 64ULL : 40ULL;
    const uint64_t full_layers = n_layer / 4ULL;
    const uint64_t recur_layers = n_layer - full_layers;
    const uint64_t n_embd = dense27 ? 5120ULL : 2048ULL;
    const uint64_t n_head = dense27 ? 24ULL : 16ULL;
    const uint64_t n_hkv = dense27 ? 4ULL : 2ULL;
    const uint64_t n_hd = 256ULL;
    const uint64_t n_vd = 256ULL;
    const uint64_t n_vocab = 248320ULL;
    const uint64_t n_ff_shared = dense27 ? 17408ULL : 512ULL;
    const uint64_t n_expert = dense27 ? 1ULL : 256ULL;
    const uint64_t n_expert_used = dense27 ? 1ULL : 8ULL;
    const uint64_t n_ssm_inner = dense27 ? 6144ULL : 4096ULL;
    const uint64_t n_ssm_dt_rank = dense27 ? 48ULL : 32ULL;
    const uint64_t n_ssm_conv_dim = 16ULL * 128ULL * 2ULL + n_ssm_inner;

    const bool sealkv = (ctk == P36_MEM_KV_SEALKV4 || ctk == P36_MEM_KV_SEALKV2) &&
                        (ctv == P36_MEM_KV_SEALKV4 || ctv == P36_MEM_KV_SEALKV2);
    const bool nvme_kv = (nvme_kv_ram_bytes > 0ULL) && !dense27 && !sealkv;
    uint64_t k_row = p36_mg_kv_row_bytes(ctk, (uint32_t)(n_hkv * n_hd));
    uint64_t v_row = p36_mg_kv_row_bytes(ctv, (uint32_t)(n_hkv * n_vd));
    m.raw_bytes = full_layers * (uint64_t)ctx_size * (k_row + v_row);
    if (nvme_kv) {
        m.raw_bytes = nvme_kv_ram_bytes;
    } else if (sealkv) {
        m.raw_bytes = full_layers * (p36_mg_sealkv_bytes(ctk, cap, (uint32_t)ctx_size) +
                                     p36_mg_sealkv_bytes(ctv, cap, (uint32_t)ctx_size));
    }
    m.compressed_bytes = recur_layers *
                         (3ULL * n_ssm_conv_dim * sizeof(float) +
                          128ULL * 128ULL * n_ssm_dt_rank * sizeof(float));

    uint64_t sb = 0;
    sb += (uint64_t)cap * n_embd * 5ULL * sizeof(float);
    sb += n_embd * sizeof(float);
    sb += (uint64_t)cap * ((n_embd + 255ULL) / 256ULL) * 296ULL;
    sb += (uint64_t)cap * (n_head * n_hd * 4ULL + n_hkv * (n_hd + n_vd)) * sizeof(float);
    sb += (uint64_t)cap * n_ssm_inner * (dense27 ? 0ULL : 3ULL) * sizeof(float);
    if (!dense27) {
        sb += (uint64_t)cap * (n_ssm_conv_dim + n_ssm_dt_rank * 4ULL) * sizeof(float);
    }
    sb += (uint64_t)cap * (n_ff_shared * 2ULL + (dense27 ? 0ULL : n_expert + n_expert_used * 2ULL + n_embd + 1ULL)) * sizeof(float);
    sb += n_vocab * sizeof(float);
    if (!dense27 && (ctx_size > 2048 || sealkv || nvme_kv)) {
        /* Fused attention skips the scores matrix; QSA keeps kpool (132 B/block) + qsa_scores. */
        uint64_t max_blk = ((uint64_t)ctx_size + 3ULL) >> 2;
        uint64_t sc_rows = cap < 64ULL ? (uint64_t)cap : 64ULL;
        sb += full_layers * max_blk * (128ULL + sizeof(float)) +
              sc_rows * max_blk * sizeof(float);
        if (nvme_kv) {
            sb += (uint64_t)cap * (k_row + v_row) + (uint64_t)cap * 513ULL * sizeof(uint32_t);
        }
    } else {
        /* Decode split-K partial buffer (bounded by small decode batch, not prefill_cap). */
        sb += n_head * (((uint64_t)ctx_size + 8191ULL) / 8192ULL) * (n_hd + 2ULL) * sizeof(float);
    }
    m.scratch_bytes = sb;
    m.total_bytes = m.raw_bytes + m.compressed_bytes + m.scratch_bytes;
    return m;
}

static inline p36_mem_ctx_est p36_mem_estimate_ctx_arch(p36_mem_arch_kind arch,
                                                        bool is_cpu,
                                                        int ctx_size,
                                                        uint32_t prefill_chunk,
                                                        p36_mem_kv_type ctk,
                                                        p36_mem_kv_type ctv) {
    return p36_mem_estimate_ctx_arch_ex(arch, is_cpu, ctx_size, prefill_chunk, ctk, ctv, 0ULL);
}

static inline const char *p36_mem_ink_kv_name(void) {
    const char *f16 = getenv("P36_INK_KV_F16");
    const char *q8  = getenv("P36_INK_KV_Q8");
    const char *q4  = getenv("P36_INK_KV_Q4");
    if (f16 && f16[0] && f16[0] != '0') return "F16";
    if ((q8 && q8[0] && q8[0] != '0') || (q4 && q4[0] == '0')) return "Q8";
    return "Q4_1";
}

static inline uint64_t p36_mem_kv_bytes_per_tok(p36_mem_arch_kind arch,
                                                bool is_cpu,
                                                p36_mem_kv_type ctk,
                                                p36_mem_kv_type ctv) {
    if (is_cpu) {
        uint64_t n_layer = (arch == P36_MEM_ARCH_QWEN27B) ? 64ULL : 40ULL;
        uint64_t n_hkv = (arch == P36_MEM_ARCH_QWEN27B) ? 4ULL : 2ULL;
        return n_layer * n_hkv * 256ULL * sizeof(float);
    }
    if (arch == P36_MEM_ARCH_INKLING2) {
        return 8ULL * 2ULL * p36_mg_ink_kv_row_bytes();
    }
    const bool dense27 = (arch == P36_MEM_ARCH_QWEN27B);
    const uint64_t full_layers = dense27 ? 16ULL : 10ULL;
    const uint64_t n_hkv = dense27 ? 4ULL : 2ULL;
    if ((ctk == P36_MEM_KV_SEALKV4 || ctk == P36_MEM_KV_SEALKV2) &&
        (ctv == P36_MEM_KV_SEALKV4 || ctv == P36_MEM_KV_SEALKV2)) {
        uint64_t bk = (ctk == P36_MEM_KV_SEALKV4) ? 4ULL : 2ULL;
        uint64_t bv = (ctv == P36_MEM_KV_SEALKV4) ? 4ULL : 2ULL;
        uint64_t wk = 16ULL * (16ULL * bk + 4ULL) + 68ULL;
        uint64_t wv = 16ULL * (16ULL * bv + 4ULL) + 68ULL;
        return full_layers * (((wk + wv) * 4ULL) / 16ULL);
    }
    uint64_t k_row = p36_mg_kv_row_bytes(ctk, (uint32_t)(n_hkv * 256ULL));
    uint64_t v_row = p36_mg_kv_row_bytes(ctv, (uint32_t)(n_hkv * 256ULL));
    return full_layers * (k_row + v_row);
}

static inline p36_mem_mtp_est p36_mem_estimate_mtp_ctx(const p36_mem_plan_input *in,
                                                       const p36_mem_plan *plan,
                                                       int ctx_size) {
    p36_mem_mtp_est m;
    memset(&m, 0, sizeof(m));
    if (!in || !plan || in->is_cpu || ctx_size <= 0 || !plan->mtp_active) return m;
    bool supported = plan->mtp_found || (in->mtp_path && in->mtp_path[0]) ||
                     (in->mtp_draft_tokens > 1 &&
                      plan->model.kind != P36_MEM_MODEL_BCQ_DIR &&
                      plan->model.arch != P36_MEM_ARCH_INKLING2);
    if (!supported) return m;

    const bool sealkv = (in->cache_type_k == P36_MEM_KV_SEALKV4 || in->cache_type_k == P36_MEM_KV_SEALKV2) &&
                        (in->cache_type_v == P36_MEM_KV_SEALKV4 || in->cache_type_v == P36_MEM_KV_SEALKV2);
    const bool nvme_kv = (in->nvme_kv_ram_bytes > 0ULL) && !sealkv &&
                         (plan->model.arch == P36_MEM_ARCH_QWEN35_MOE ||
                          plan->model.arch == P36_MEM_ARCH_UNKNOWN);
    m.type_k = sealkv ? P36_MEM_KV_Q8_0 : in->cache_type_k;
    m.type_v = sealkv ? P36_MEM_KV_Q4_0 : in->cache_type_v;
    const uint64_t n_hkv = (plan->model.arch == P36_MEM_ARCH_QWEN27B) ? 4ULL : 2ULL;
    const uint64_t k_row = p36_mg_kv_row_bytes(m.type_k, (uint32_t)(n_hkv * 256ULL));
    const uint64_t v_row = p36_mg_kv_row_bytes(m.type_v, (uint32_t)(n_hkv * 256ULL));
    m.active = true;
    m.kv_raw_bytes = nvme_kv ? 0ULL : (uint64_t)ctx_size * (k_row + v_row);
    if ((plan->model.arch == P36_MEM_ARCH_QWEN35_MOE || plan->model.arch == P36_MEM_ARCH_UNKNOWN) &&
        (ctx_size > 2048 || sealkv || nvme_kv)) {
        uint64_t max_blk = ((uint64_t)ctx_size + 3ULL) >> 2;
        m.qsa_kpool_bytes = max_blk * (128ULL + sizeof(float));
    }
    m.scratch_bytes = (plan->model.arch == P36_MEM_ARCH_QWEN35_MOE) ? (24ULL << 20) : (16ULL << 20);
    m.total_bytes = m.kv_raw_bytes + m.qsa_kpool_bytes + m.scratch_bytes;
    return m;
}

static inline p36_mem_vision_mode p36_mem_resolve_vision_mode(p36_mem_vision_mode req) {
    if (req != P36_MEM_VISION_AUTO) return req;
    const char *env = getenv("P36_VISION_RESIDENT");
    if (env && strcmp(env, "0") == 0) return P36_MEM_VISION_STAGED;
    if (env && strcmp(env, "1") == 0) return P36_MEM_VISION_RESIDENT;
    return P36_MEM_VISION_AUTO;
}

static inline p36_mem_ctx_est p36_mg_eval_ctx(const p36_mem_plan_input *in,
                                              p36_mem_arch_kind arch,
                                              int ctx_size) {
    if (in->ctx_fn && (arch == P36_MEM_ARCH_UNKNOWN || arch == P36_MEM_ARCH_QWEN35_MOE)) {
        return in->ctx_fn(ctx_size, in->ctx_ud);
    }
    return p36_mem_estimate_ctx_arch_ex(arch, in->is_cpu, ctx_size, in->prefill_chunk,
                                        in->cache_type_k, in->cache_type_v,
                                        in->nvme_kv_ram_bytes);
}

static inline uint64_t p36_mg_eval_slot_total(const p36_mem_plan_input *in,
                                              const p36_mem_plan *plan,
                                              int ctx_size) {
    p36_mem_ctx_est c = p36_mg_eval_ctx(in, plan->model.arch, ctx_size);
    p36_mem_mtp_est m = p36_mem_estimate_mtp_ctx(in, plan, ctx_size);
    return c.total_bytes + m.total_bytes;
}

static inline bool p36_mem_build_plan(const p36_mem_plan_input *in,
                                      const p36_mem_info *mem_override,
                                      p36_mem_plan *out,
                                      char *err, size_t errlen) {
    if (!in || !out) return false;
    memset(out, 0, sizeof(*out));
    if (!p36_mem_inspect_model(in->model_path, &out->model, err, errlen)) {
        return false;
    }

    if (mem_override) {
        out->mem = *mem_override;
        out->has_mem = mem_override->has_mem_available;
    } else {
        out->has_mem = p36_mem_read_proc(&out->mem);
    }

    if (in->vision_path && in->vision_path[0]) {
        struct stat vst;
        if (stat(in->vision_path, &vst) == 0 && S_ISREG(vst.st_mode)) {
            out->vision_found = true;
            out->vision_bytes = (uint64_t)vst.st_size;
        }
        out->vision_act_bytes = P36_MEM_PLAN_VISION_ACT_BYTES;
        out->vision_mode = p36_mem_resolve_vision_mode(in->vision_mode);
        if (!in->is_cpu && out->vision_mode == P36_MEM_VISION_RESIDENT) {
            out->vision_budget_bytes = out->vision_bytes + out->vision_act_bytes;
        } else {
            out->vision_budget_bytes = out->vision_act_bytes;
        }
    }

    out->mtp_active = (in->mtp_path && in->mtp_path[0]) || in->mtp_draft_tokens > 1;
    if (in->mtp_path && in->mtp_path[0]) {
        struct stat mst;
        if (stat(in->mtp_path, &mst) == 0 && S_ISREG(mst.st_mode)) {
            out->mtp_found = true;
            out->mtp_bytes = (uint64_t)mst.st_size;
        }
    } else if (out->model.has_mtp_shard && in->mtp_draft_tokens > 1) {
        out->mtp_found = true;
        out->mtp_bytes = out->model.mtp_shard_bytes;
    }

    out->slot_count = in->slot_count > 0 ? in->slot_count : 1;
    out->guard_bytes = in->guard_bytes;
    if (in->safety_headroom_bytes > 0) {
        out->safety_headroom_bytes = in->safety_headroom_bytes;
        out->spike_cushion_bytes = in->safety_headroom_bytes > in->guard_bytes
            ? (in->safety_headroom_bytes - in->guard_bytes)
            : 0ULL;
    } else {
        out->spike_cushion_bytes = in->spike_cushion_bytes > 0
            ? in->spike_cushion_bytes
            : P36_MEM_PLAN_SPIKE_CUSHION_BYTES;
        out->safety_headroom_bytes = out->guard_bytes + out->spike_cushion_bytes;
    }

    out->ram_kv_pool_bytes = in->ram_kv_pool_bytes;
    out->nvme_kv_ram_bytes = in->nvme_kv_ram_bytes;
    uint64_t non_ctx = out->model.gpu_weight_bytes + out->vision_budget_bytes +
                       out->mtp_bytes + out->ram_kv_pool_bytes;

    if (out->has_mem && out->mem.has_mem_available) {
        uint64_t avail = out->mem.mem_available_bytes;
        uint32_t hi = P36_MEMGUARD_CONTEXT_MAX;
        if (out->model.max_ctx_train >= P36_MEM_CTX_AUTO_MIN && out->model.max_ctx_train < hi) {
            hi = out->model.max_ctx_train;
        }
        if (avail <= out->safety_headroom_bytes + non_ctx) {
            out->max_safe_ctx = 0;
        } else {
            uint64_t ctx_budget = avail - out->safety_headroom_bytes - non_ctx;
            uint64_t slot_budget = ctx_budget / (uint64_t)out->slot_count;
            if (p36_mg_eval_slot_total(in, out, (int)P36_MEM_CTX_AUTO_MIN) > slot_budget) {
                out->max_safe_ctx = 0;
            } else {
                uint32_t lo = P36_MEM_CTX_AUTO_MIN, best = P36_MEM_CTX_AUTO_MIN;
                while (lo <= hi) {
                    uint32_t mid = lo + (hi - lo) / 2u;
                    if (p36_mg_eval_slot_total(in, out, (int)mid) <= slot_budget) {
                        best = mid;
                        lo = mid + 1u;
                    } else {
                        if (mid == 0) break;
                        hi = mid - 1u;
                    }
                }
                uint32_t align = 1024u;
                if (!in->is_cpu && in->prefill_chunk >= 256u && in->prefill_chunk <= 1024u) {
                    align = in->prefill_chunk;
                }
                best = (best / align) * align;
                if (best < P36_MEM_CTX_AUTO_MIN) best = 0u;
                out->max_safe_ctx = best;
            }
        }
    }

    int eval_ctx = in->ctx_size;
    out->ctx_auto = in->ctx_auto;
    if (in->ctx_auto) {
        if (!out->has_mem || !out->mem.has_mem_available || out->max_safe_ctx < P36_MEM_CTX_AUTO_MIN) {
            out->ctx_auto_failed = true;
            out->resolved_ctx = 0;
            eval_ctx = (int)P36_MEM_CTX_AUTO_MIN;
        } else {
            out->ctx_auto_failed = false;
            out->resolved_ctx = out->max_safe_ctx;
            eval_ctx = (int)out->resolved_ctx;
        }
    }

    out->per_slot_ctx = p36_mg_eval_ctx(in, out->model.arch, eval_ctx);
    out->mtp_ctx = p36_mem_estimate_mtp_ctx(in, out, eval_ctx);
    out->total_ctx_bytes = (out->per_slot_ctx.total_bytes + out->mtp_ctx.total_bytes) * (uint64_t)out->slot_count;
    out->total_estimated_bytes = non_ctx + out->total_ctx_bytes;

    if (!out->has_mem || !out->mem.has_mem_available) {
        out->verdict = P36_MEM_VERDICT_UNKNOWN;
        return true;
    }

    uint64_t avail = out->mem.mem_available_bytes;
    if (out->total_estimated_bytes > avail ||
        (avail - out->total_estimated_bytes) < out->guard_bytes) {
        out->verdict = P36_MEM_VERDICT_LIKELY_OOM;
    } else if ((avail - out->total_estimated_bytes) < out->safety_headroom_bytes) {
        out->verdict = P36_MEM_VERDICT_TIGHT;
    } else {
        out->verdict = P36_MEM_VERDICT_OK;
    }
    return true;
}

static inline bool p36_mem_explicit_ctx_warning(const p36_mem_plan_input *in,
                                                const p36_mem_plan *plan,
                                                char *msg, size_t msglen) {
    if (!in || !plan || in->ctx_auto || !plan->has_mem || in->ssd_streaming) return false;
    const double mib = 1024.0 * 1024.0;
    bool over_safe = (uint32_t)in->ctx_size > plan->max_safe_ctx;
    if (plan->verdict == P36_MEM_VERDICT_LIKELY_OOM) {
        if (msg && msglen > 0) {
            snprintf(msg, msglen,
                     "WARNING: explicit --ctx %d is likely to OOM "
                     "(est=%.0f MiB, MemAvailable=%.0f MiB, guard=%.0f MiB, max safe --ctx=%u); "
                     "honoring explicit --ctx %d",
                     in->ctx_size,
                     (double)plan->total_estimated_bytes / mib,
                     (double)plan->mem.mem_available_bytes / mib,
                     (double)plan->guard_bytes / mib,
                     plan->max_safe_ctx,
                     in->ctx_size);
        }
        return true;
    }
    if (over_safe || plan->verdict == P36_MEM_VERDICT_TIGHT) {
        if (msg && msglen > 0) {
            snprintf(msg, msglen,
                     "WARNING: explicit --ctx %d exceeds max safe --ctx %u "
                     "(est=%.0f MiB, MemAvailable=%.0f MiB, headroom=%.0f MiB); "
                     "honoring explicit --ctx %d",
                     in->ctx_size,
                     plan->max_safe_ctx,
                     (double)plan->total_estimated_bytes / mib,
                     (double)plan->mem.mem_available_bytes / mib,
                     (double)plan->safety_headroom_bytes / mib,
                     in->ctx_size);
        }
        return true;
    }
    return false;
}

static inline const char *p36_mem_verdict_name(p36_mem_verdict v) {
    switch (v) {
    case P36_MEM_VERDICT_OK: return "OK";
    case P36_MEM_VERDICT_TIGHT: return "TIGHT";
    case P36_MEM_VERDICT_LIKELY_OOM: return "LIKELY OOM";
    default: return "UNKNOWN";
    }
}

static inline const char *p36_mem_kv_type_name(p36_mem_kv_type t) {
    switch (t) {
    case P36_MEM_KV_F16: return "f16";
    case P36_MEM_KV_Q8_0: return "q8_0";
    case P36_MEM_KV_Q4_0: return "q4_0";
    case P36_MEM_KV_SEALKV4: return "sealkv4";
    case P36_MEM_KV_SEALKV2: return "sealkv2";
    default: return "unknown";
    }
}

static inline void p36_mem_print_plan(FILE *fp, const p36_mem_plan_input *in, const p36_mem_plan *p) {
    if (!fp || !in || !p) return;
    const double mib = 1024.0 * 1024.0;
    const double gib = 1024.0 * 1024.0 * 1024.0;
    const char *kind_str = p->model.kind == P36_MEM_MODEL_BCQ_DIR ? "BCQ dir" : "GGUF";
    const char *arch_str = p->model.arch_name[0] ? p->model.arch_name : "default";

    fprintf(fp, "p36-server memory & config plan\n");
    fprintf(fp, "  model         : %s (%s, arch=%s)\n", in->model_path, kind_str, arch_str);
    fprintf(fp, "  %-14s: %.2f GiB (%.0f MiB, %u shard%s)%s\n",
            in->is_cpu ? "weights (host)" : "weights (GPU)",
            (double)p->model.gpu_weight_bytes / gib,
            (double)p->model.gpu_weight_bytes / mib,
            p->model.shard_count,
            p->model.shard_count == 1 ? "" : "s",
            in->ssd_streaming ? " [ssd-streaming: routed experts streamed]" : "");
    if (p->model.host_ple_bytes > 0 || p->model.has_ple_declared) {
        fprintf(fp, "  weights (PLE) : %.2f MiB host-mmap (%s, NOT counted as GPU VRAM)\n",
                (double)p->model.host_ple_bytes / mib,
                p->model.ple_file[0] ? p->model.ple_file : "ple_ngram.bin");
    }
    if (p->model.host_embed_bytes > 0) {
        fprintf(fp, "  weights (emb) : %.2f MiB host-mmap (head.safetensors embed_tokens)\n",
                (double)p->model.host_embed_bytes / mib);
    }
    fprintf(fp, "  backend       : %s\n", in->backend_name ? in->backend_name : (in->is_cpu ? "cpu" : "vulkan"));
    {
        uint64_t bpt = p36_mem_kv_bytes_per_tok(p->model.arch, in->is_cpu, in->cache_type_k, in->cache_type_v);
        if (!in->is_cpu && p->model.arch == P36_MEM_ARCH_INKLING2) {
            fprintf(fp, "  kv cache      : Inkling %s (%.2f KiB/tok, %llu B/tok across 8 full layers)\n",
                    p36_mem_ink_kv_name(), (double)bpt / 1024.0, (unsigned long long)bpt);
        } else {
            fprintf(fp, "  kv cache      : -ctk %s -ctv %s (%.2f KiB/tok, %llu B/tok trunk)\n",
                    p36_mem_kv_type_name(in->cache_type_k),
                    p36_mem_kv_type_name(in->cache_type_v),
                    (double)bpt / 1024.0,
                    (unsigned long long)bpt);
        }
    }
    if (p->ctx_auto) {
        if (p->ctx_auto_failed) {
            fprintf(fp, "  context       : resolved --ctx auto -> CANNOT FIT (min=%u tokens, prefill_chunk=%u, --batched-session slots=%d)\n",
                    (unsigned)P36_MEM_CTX_AUTO_MIN, p->per_slot_ctx.prefill_cap, p->slot_count);
        } else {
            fprintf(fp, "  context       : resolved --ctx auto -> %u tokens (prefill_chunk=%u, --batched-session slots=%d)\n",
                    p->resolved_ctx, p->per_slot_ctx.prefill_cap, p->slot_count);
        }
    } else {
        fprintf(fp, "  context       : --ctx %d (prefill_chunk=%u, --batched-session slots=%d)\n",
                in->ctx_size, p->per_slot_ctx.prefill_cap, p->slot_count);
    }

    if (in->mtp_path && in->mtp_path[0]) {
        fprintf(fp, "  mtp           : --mtp %s --mtp-draft %d (%s%.2f MiB)\n",
                in->mtp_path, in->mtp_draft_tokens,
                p->mtp_found ? "" : "missing, ",
                (double)p->mtp_bytes / mib);
    } else if (p->model.has_mtp_shard) {
        fprintf(fp, "  mtp           : --mtp-draft %d (%s: %.2f MiB mtp.safetensors)\n",
                in->mtp_draft_tokens,
                in->mtp_draft_tokens > 1 ? "active" : "unused unless --mtp-draft > 1",
                (double)p->model.mtp_shard_bytes / mib);
    } else if (in->mtp_draft_tokens > 1) {
        fprintf(fp, "  mtp           : --mtp-draft %d (embedded/draft overhead active)\n",
                in->mtp_draft_tokens);
    } else {
        fprintf(fp, "  mtp           : --mtp-draft %d (off)\n", in->mtp_draft_tokens);
    }

    if (in->vision_path && in->vision_path[0]) {
        const char *vmode_str = p->vision_mode == P36_MEM_VISION_RESIDENT ? "resident"
                              : p->vision_mode == P36_MEM_VISION_STAGED ? "staged"
                              : "auto";
        if (p->vision_found) {
            fprintf(fp, "  vision        : %s (%.2f MiB sidecar, mode=%s, budgeted=%.2f MiB)\n",
                    in->vision_path, (double)p->vision_bytes / mib, vmode_str,
                    (double)p->vision_budget_bytes / mib);
        } else {
            fprintf(fp, "  vision        : %s (not found; mode=%s, budgeted=%.2f MiB transient act)\n",
                    in->vision_path, vmode_str, (double)p->vision_budget_bytes / mib);
        }
    } else {
        fprintf(fp, "  vision        : none\n");
    }

    fprintf(fp, "  kv + recurr.  : %.2f MiB/slot (trunk KV %.2f MiB + recurrent %.2f MiB)\n",
            (double)(p->per_slot_ctx.raw_bytes + p->per_slot_ctx.compressed_bytes) / mib,
            (double)p->per_slot_ctx.raw_bytes / mib,
            (double)p->per_slot_ctx.compressed_bytes / mib);
    if (p->mtp_ctx.active) {
        fprintf(fp, "  mtp draft kv  : %.2f MiB/slot (KV %.2f MiB [%s/%s] + QSA %.2f MiB + draft scratch %.2f MiB)\n",
                (double)p->mtp_ctx.total_bytes / mib,
                (double)p->mtp_ctx.kv_raw_bytes / mib,
                p36_mem_kv_type_name(p->mtp_ctx.type_k),
                p36_mem_kv_type_name(p->mtp_ctx.type_v),
                (double)p->mtp_ctx.qsa_kpool_bytes / mib,
                (double)p->mtp_ctx.scratch_bytes / mib);
    }
    fprintf(fp, "  scratch       : %.2f MiB/slot\n",
            (double)p->per_slot_ctx.scratch_bytes / mib);
    fprintf(fp, "  total context : %.2f MiB (%d slot%s x %.2f MiB)\n",
            (double)p->total_ctx_bytes / mib,
            p->slot_count, p->slot_count == 1 ? "" : "s",
            (double)(p->per_slot_ctx.total_bytes + p->mtp_ctx.total_bytes) / mib);
    if (p->ram_kv_pool_bytes > 0) {
        fprintf(fp, "  ram kv pool   : %.2f MiB pinned prefix-KV snapshots (--ram-kv-pool-mib, shared across slots)\n",
                (double)p->ram_kv_pool_bytes / mib);
    }
    if (p->nvme_kv_ram_bytes > 0) {
        fprintf(fp, "  nvme kv pool  : %.2f MiB/slot RAM LRU pool (--nvme-kv-ram-mib, paged NVMe backing)\n",
                (double)p->nvme_kv_ram_bytes / mib);
    }
    fprintf(fp, "  total est.    : %.2f GiB (%.0f MiB)\n",
            (double)p->total_estimated_bytes / gib,
            (double)p->total_estimated_bytes / mib);

    if (p->has_mem) {
        fprintf(fp, "  host memory   : MemTotal %.2f GiB | MemAvailable %.2f GiB (%.0f MiB) | SwapFree %.2f GiB\n",
                (double)p->mem.mem_total_bytes / gib,
                (double)p->mem.mem_available_bytes / gib,
                (double)p->mem.mem_available_bytes / mib,
                (double)p->mem.swap_free_bytes / gib);
    } else {
        fprintf(fp, "  host memory   : unavailable (/proc/meminfo not readable)\n");
    }

    if (p->guard_bytes > 0) {
        fprintf(fp, "  mem guard     : %.0f MiB (MemAvailable floor)\n",
                (double)p->guard_bytes / mib);
    } else {
        fprintf(fp, "  mem guard     : disabled (0 MiB)\n");
    }
    fprintf(fp, "  spike cushion : %.0f MiB (compositor/desktop headroom above guard; total headroom = %.0f MiB)\n",
            (double)p->spike_cushion_bytes / mib,
            (double)p->safety_headroom_bytes / mib);

    if (p->has_mem) {
        int64_t diff_mib = ((int64_t)(p->mem.mem_available_bytes / (1024ULL * 1024ULL))) -
                           ((int64_t)(p->total_estimated_bytes / (1024ULL * 1024ULL)));
        if (p->verdict == P36_MEM_VERDICT_OK) {
            fprintf(fp, "  verdict       : OK (%+" PRId64 " MiB remaining vs MemAvailable)\n", diff_mib);
        } else if (p->verdict == P36_MEM_VERDICT_TIGHT) {
            fprintf(fp, "  verdict       : TIGHT (%+" PRId64 " MiB remaining; below %.0f MiB total headroom)\n",
                    diff_mib, (double)p->safety_headroom_bytes / mib);
        } else {
            fprintf(fp, "  verdict       : LIKELY OOM (%+" PRId64 " MiB vs MemAvailable, guard=%.0f MiB)\n",
                    diff_mib, (double)p->guard_bytes / mib);
        }

        fprintf(fp, "  max safe --ctx: %u tokens (with %.0f MiB headroom = %.0f MiB guard + %.0f MiB spike cushion)\n",
                p->max_safe_ctx,
                (double)p->safety_headroom_bytes / mib,
                (double)p->guard_bytes / mib,
                (double)p->spike_cushion_bytes / mib);

        uint32_t cmp_ctx = p->ctx_auto ? (p->ctx_auto_failed ? P36_MEM_CTX_AUTO_MIN : p->resolved_ctx) : (uint32_t)in->ctx_size;
        if (p->verdict == P36_MEM_VERDICT_TIGHT || p->verdict == P36_MEM_VERDICT_LIKELY_OOM) {
            if (in->ssd_streaming) {
                fprintf(fp, "  suggestion    : --ssd-streaming active; reduce --ssd-streaming-cache-experts or --ctx if needed\n");
            } else if (p->max_safe_ctx > 0 && p->max_safe_ctx < cmp_ctx) {
                fprintf(fp, "  suggestion    : lower --ctx to <= %u (or use --ctx auto), or try -ctk q4_0 -ctv q4_0 / -ctk sealkv4 -ctv sealkv2%s\n",
                        p->max_safe_ctx,
                        p->slot_count > 1 ? ", or fewer --batched-session slots" : "");
            } else if (p->max_safe_ctx == 0) {
                fprintf(fp, "  suggestion    : model + fixed buffers exceed MemAvailable headroom (min %u ctx); use --ssd-streaming, disable --mtp-draft, or use a smaller quant\n",
                        (unsigned)P36_MEM_CTX_AUTO_MIN);
            }
        }
    } else {
        fprintf(fp, "  verdict       : UNKNOWN\n");
        fprintf(fp, "  max safe --ctx: unknown\n");
    }
}

#endif
