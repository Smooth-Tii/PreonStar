/* =========================================================================
 * BCQ (BC-250-native XCOAL weight format) container & HF tokenizer loader.
 *
 * Detects a model directory containing bcq.json (no new CLI flags), validates
 * format_version / arch / codec IDs (refusing unknown codec IDs), loads:
 *   - tokenizer.json (+ chat_template.jinja + config.json + generation_config.json)
 *   - raw F32/F16/BF16 trunk tensors into a compact ~11 MiB host arena
 *     (converting A_log -> -exp(A_log) and ple.conv1d F32 -> BF16 on load)
 *   - quantized dense trunk tensors + merged [260, 8192] HC down+inject +
 *     lm_head into vk_16_bcq's DEVICE_LOCAL arena
 *   - 40 x experts_LL.safetensors (one at a time -> VRAM -> munmap)
 *   - host-mmap'd BF16 embed_tokens (head.safetensors) and ple_ngram.bin (q4/q8)
 * ========================================================================= */

/* Forward helper p36_tensor_is_bcq is defined in core_00_f16_to_f32.inc. */

#include "p36_bcq_ple_check.h"
#include "p36_load_prof.h"

typedef struct {
    uint64_t total_t0;
    uint64_t manifest_ns;
    uint64_t manifest_bytes;
    uint64_t vocab_ns;
    uint64_t shard_ns;
    uint64_t shard_bytes;
    uint64_t host_ns;
    uint64_t host_bytes;
    uint64_t vk_ns;
    uint64_t vk_bytes;
    uint64_t ple_ns;
    uint64_t ple_bytes;
    uint64_t mtp_ns;
    uint64_t mtp_bytes;
    uint64_t shaders_ns;
} bcq_load_prof_acc;

static void bcq_load_prof_finish(const bcq_load_prof_acc *a, uint64_t total_bytes) {
    if (!a || !a->total_t0) return;
    double total_ms    = p36_load_prof_elapsed_ms(a->total_t0);
    double manifest_ms = p36_load_prof_ns_to_ms(a->manifest_ns);
    double vocab_ms    = p36_load_prof_ns_to_ms(a->vocab_ns);
    double shard_ms    = p36_load_prof_ns_to_ms(a->shard_ns);
    double host_ms     = p36_load_prof_ns_to_ms(a->host_ns);
    double vk_ms       = p36_load_prof_ns_to_ms(a->vk_ns);
    double ple_ms      = p36_load_prof_ns_to_ms(a->ple_ns);
    double mtp_ms      = p36_load_prof_ns_to_ms(a->mtp_ns);
    double shaders_ms  = p36_load_prof_ns_to_ms(a->shaders_ns);
    p36_load_prof_log("bcq_manifest_parse", manifest_ms, a->manifest_bytes);
    p36_load_prof_log("bcq_vocab_load", vocab_ms, 0u);
    p36_load_prof_log("bcq_shard_read", shard_ms, a->shard_bytes);
    p36_load_prof_log("bcq_host_transform", host_ms, a->host_bytes);
    p36_load_prof_log("bcq_vk_upload", vk_ms, a->vk_bytes);
    p36_load_prof_log("bcq_ple_mmap", ple_ms, a->ple_bytes);
    p36_load_prof_log("bcq_mtp_load", mtp_ms, a->mtp_bytes);
    const p36_load_prof_phase phases[] = {
        { "manifest", manifest_ms, a->manifest_bytes },
        { "vocab", vocab_ms, 0u },
        { "shard_read", shard_ms, a->shard_bytes },
        { "host_xform", host_ms, a->host_bytes },
        { "vk_upload", vk_ms, a->vk_bytes },
        { "ple_mmap", ple_ms, a->ple_bytes },
        { "mtp", mtp_ms, a->mtp_bytes },
        { "vk_shaders", shaders_ms, 0u },
    };
    p36_load_prof_summary("bcq_total", "bcq_unaccounted", total_ms, total_bytes,
                          phases, sizeof(phases) / sizeof(phases[0]));
}

static bool p36_bcq_is_dir(const char *path) {
    struct stat st;
    if (!path || !path[0]) return false;
    if (stat(path, &st) != 0 || !S_ISDIR(st.st_mode)) return false;
    size_t len = strlen(path);
    char *manifest = xmalloc(len + 16);
    snprintf(manifest, len + 16, "%s/bcq.json", path);
    bool ok = (stat(manifest, &st) == 0 && S_ISREG(st.st_mode));
    free(manifest);
    return ok;
}

static uint16_t p36_f32_to_bf16_rne(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u); /* NaN */
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

/* ---- Compact streaming JSON cursor (RFC 8259, full \uXXXX + surrogate UTF-8) ---- */
typedef struct {
    const char *p;
    const char *end;
} bcq_jcur;

static void bcq_j_ws(bcq_jcur *c) {
    while (c->p < c->end) {
        unsigned char ch = (unsigned char)*c->p;
        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') c->p++;
        else break;
    }
}

static bool bcq_j_eat(bcq_jcur *c, char ch) {
    bcq_j_ws(c);
    if (c->p < c->end && *c->p == ch) { c->p++; return true; }
    return false;
}

static bool bcq_j_hex4(const char *p, uint32_t *out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        unsigned char ch = (unsigned char)p[i];
        uint32_t d;
        if (ch >= '0' && ch <= '9') d = ch - '0';
        else if (ch >= 'a' && ch <= 'f') d = 10u + (ch - 'a');
        else if (ch >= 'A' && ch <= 'F') d = 10u + (ch - 'A');
        else return false;
        v = (v << 4) | d;
    }
    *out = v;
    return true;
}

static void bcq_utf8_append(char **buf, size_t *len, size_t *cap, uint32_t cp) {
    if (*len + 5 > *cap) {
        *cap = (*cap ? *cap * 2 : 256);
        while (*len + 5 > *cap) *cap *= 2;
        *buf = xrealloc(*buf, *cap);
    }
    char *o = *buf + *len;
    if (cp <= 0x7Fu) {
        *o++ = (char)cp;
    } else if (cp <= 0x7FFu) {
        *o++ = (char)(0xC0u | (cp >> 6));
        *o++ = (char)(0x80u | (cp & 0x3Fu));
    } else if (cp <= 0xFFFFu) {
        *o++ = (char)(0xE0u | (cp >> 12));
        *o++ = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        *o++ = (char)(0x80u | (cp & 0x3Fu));
    } else {
        *o++ = (char)(0xF0u | (cp >> 18));
        *o++ = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        *o++ = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        *o++ = (char)(0x80u | (cp & 0x3Fu));
    }
    *len = (size_t)(o - *buf);
}

/* Read a JSON string into a reusable growable buffer (*buf / *cap). NUL-terminates. */
static bool bcq_j_str_buf(bcq_jcur *c, char **buf, size_t *cap, size_t *out_len) {
    bcq_j_ws(c);
    if (c->p >= c->end || *c->p != '"') return false;
    c->p++;
    size_t len = 0;
    while (c->p < c->end) {
        unsigned char ch = (unsigned char)*c->p++;
        if (ch == '"') {
            if (len + 1 > *cap) {
                *cap = (*cap ? *cap * 2 : 256);
                while (len + 1 > *cap) *cap *= 2;
                *buf = xrealloc(*buf, *cap);
            }
            (*buf)[len] = '\0';
            if (out_len) *out_len = len;
            return true;
        }
        if (ch == '\\') {
            if (c->p >= c->end) return false;
            unsigned char e = (unsigned char)*c->p++;
            uint32_t cp = 0;
            bool is_u = false;
            switch (e) {
            case '"':  ch = '"';  break;
            case '\\': ch = '\\'; break;
            case '/':  ch = '/';  break;
            case 'b':  ch = '\b'; break;
            case 'f':  ch = '\f'; break;
            case 'n':  ch = '\n'; break;
            case 'r':  ch = '\r'; break;
            case 't':  ch = '\t'; break;
            case 'u': {
                if (c->end - c->p < 4 || !bcq_j_hex4(c->p, &cp)) return false;
                c->p += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu &&
                    c->end - c->p >= 6 && c->p[0] == '\\' && c->p[1] == 'u') {
                    uint32_t lo = 0;
                    if (bcq_j_hex4(c->p + 2, &lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                        c->p += 6;
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    }
                }
                is_u = true;
                break;
            }
            default: return false;
            }
            if (is_u) {
                bcq_utf8_append(buf, &len, cap, cp);
                continue;
            }
        }
        if (len + 2 > *cap) {
            *cap = (*cap ? *cap * 2 : 256);
            while (len + 2 > *cap) *cap *= 2;
            *buf = xrealloc(*buf, *cap);
        }
        (*buf)[len++] = (char)ch;
    }
    return false;
}

static bool bcq_j_str_fixed(bcq_jcur *c, char *out, size_t out_sz) {
    char *tmp = NULL;
    size_t cap = 0, len = 0;
    if (!bcq_j_str_buf(c, &tmp, &cap, &len)) { free(tmp); return false; }
    if (len >= out_sz) { free(tmp); return false; }
    memcpy(out, tmp, len + 1);
    free(tmp);
    return true;
}

static bool bcq_j_i64(bcq_jcur *c, int64_t *out) {
    bcq_j_ws(c);
    if (c->p >= c->end) return false;
    char *endp = NULL;
    long long v = strtoll(c->p, &endp, 10);
    if (endp == c->p) return false;
    c->p = endp;
    *out = (int64_t)v;
    return true;
}

static bool bcq_j_f64(bcq_jcur *c, double *out) {
    bcq_j_ws(c);
    if (c->p >= c->end) return false;
    char *endp = NULL;
    double v = strtod(c->p, &endp);
    if (endp == c->p) return false;
    c->p = endp;
    *out = v;
    return true;
}

static bool bcq_j_bool(bcq_jcur *c, bool *out) {
    bcq_j_ws(c);
    if (c->end - c->p >= 4 && memcmp(c->p, "true", 4) == 0) { c->p += 4; *out = true; return true; }
    if (c->end - c->p >= 5 && memcmp(c->p, "false", 5) == 0) { c->p += 5; *out = false; return true; }
    return false;
}

static bool bcq_j_null(bcq_jcur *c) {
    bcq_j_ws(c);
    if (c->end - c->p >= 4 && memcmp(c->p, "null", 4) == 0) { c->p += 4; return true; }
    return false;
}

static bool bcq_j_skip(bcq_jcur *c) {
    bcq_j_ws(c);
    if (c->p >= c->end) return false;
    char ch = *c->p;
    if (ch == '"') {
        c->p++;
        while (c->p < c->end) {
            char x = *c->p++;
            if (x == '"') return true;
            if (x == '\\') { if (c->p >= c->end) return false; c->p++; }
        }
        return false;
    }
    if (ch == '{') {
        c->p++;
        if (bcq_j_eat(c, '}')) return true;
        for (;;) {
            if (!bcq_j_skip(c) || !bcq_j_eat(c, ':') || !bcq_j_skip(c)) return false;
            if (bcq_j_eat(c, ',')) continue;
            return bcq_j_eat(c, '}');
        }
    }
    if (ch == '[') {
        c->p++;
        if (bcq_j_eat(c, ']')) return true;
        for (;;) {
            if (!bcq_j_skip(c)) return false;
            if (bcq_j_eat(c, ',')) continue;
            return bcq_j_eat(c, ']');
        }
    }
    if (ch == 't') { if (c->end - c->p < 4 || memcmp(c->p, "true", 4) != 0) return false; c->p += 4; return true; }
    if (ch == 'f') { if (c->end - c->p < 5 || memcmp(c->p, "false", 5) != 0) return false; c->p += 5; return true; }
    if (ch == 'n') { if (c->end - c->p < 4 || memcmp(c->p, "null", 4) != 0) return false; c->p += 4; return true; }
    if (ch == '-' || (ch >= '0' && ch <= '9')) {
        char *endp = NULL;
        (void)strtod(c->p, &endp);
        if (endp == c->p) return false;
        c->p = endp;
        return true;
    }
    return false;
}

static char *bcq_read_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return NULL; }
    long sz = ftell(fp);
    if (sz < 0 || fseek(fp, 0, SEEK_SET) != 0) { fclose(fp); return NULL; }
    char *buf = xmalloc((size_t)sz + 1);
    size_t nr = sz ? fread(buf, 1, (size_t)sz, fp) : 0;
    fclose(fp);
    buf[nr] = '\0';
    if (out_len) *out_len = nr;
    return buf;
}

/* ---- Safetensors mmap reader ---- */
typedef struct {
    char *name;
    char dtype[16];
    uint64_t off_start;
    uint64_t off_end;
    uint64_t shape[4];
    uint32_t ndim;
} bcq_st_entry;

typedef struct {
    int fd;
    const uint8_t *map;
    uint64_t file_size;
    uint64_t data_base;
    bcq_st_entry *entries;
    uint32_t n_entries;
    uint32_t cap;
} bcq_st_file;

static void bcq_st_close(bcq_st_file *st, bool drop_cache) {
    if (!st) return;
    if (st->map) {
#ifdef MADV_DONTNEED
        if (drop_cache) madvise((void *)st->map, (size_t)st->file_size, MADV_DONTNEED);
#endif
        munmap((void *)st->map, (size_t)st->file_size);
    }
    if (st->fd >= 0) {
#ifdef POSIX_FADV_DONTNEED
        if (drop_cache) (void)posix_fadvise(st->fd, 0, (off_t)st->file_size, POSIX_FADV_DONTNEED);
#endif
        close(st->fd);
    }
    for (uint32_t i = 0; i < st->n_entries; i++) free(st->entries[i].name);
    free(st->entries);
    memset(st, 0, sizeof(*st));
    st->fd = -1;
}

static bool bcq_st_open(bcq_st_file *st, const char *path) {
    memset(st, 0, sizeof(*st));
    st->fd = -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return false;
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < 16) { close(fd); return false; }
    void *map = mmap(NULL, (size_t)sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { close(fd); return false; }
    st->fd = fd;
    st->map = (const uint8_t *)map;
    st->file_size = (uint64_t)sb.st_size;
    uint64_t hdr_len = 0;
    memcpy(&hdr_len, st->map, 8);
    if (hdr_len == 0 || 8u + hdr_len > st->file_size) { bcq_st_close(st, false); return false; }
    st->data_base = 8u + hdr_len;

    bcq_jcur c = { (const char *)(st->map + 8u), (const char *)(st->map + st->data_base) };
    if (!bcq_j_eat(&c, '{')) { bcq_st_close(st, false); return false; }
    char *kbuf = NULL, *fbuf = NULL;
    size_t kcap = 0, klen = 0, fcap = 0, flen = 0;
    if (!bcq_j_eat(&c, '}')) {
        for (;;) {
            if (!bcq_j_str_buf(&c, &kbuf, &kcap, &klen) || !bcq_j_eat(&c, ':')) {
                free(kbuf); free(fbuf); bcq_st_close(st, false); return false;
            }
            if (strcmp(kbuf, "__metadata__") == 0) {
                if (!bcq_j_skip(&c)) { free(kbuf); free(fbuf); bcq_st_close(st, false); return false; }
            } else {
                bcq_st_entry e;
                memset(&e, 0, sizeof(e));
                e.name = xmalloc(klen + 1);
                memcpy(e.name, kbuf, klen + 1);
                if (!bcq_j_eat(&c, '{')) { free(e.name); free(kbuf); free(fbuf); bcq_st_close(st, false); return false; }
                if (!bcq_j_eat(&c, '}')) {
                    for (;;) {
                        if (!bcq_j_str_buf(&c, &fbuf, &fcap, &flen) || !bcq_j_eat(&c, ':')) {
                            free(e.name); free(kbuf); free(fbuf); bcq_st_close(st, false); return false;
                        }
                        if (strcmp(fbuf, "dtype") == 0) {
                            if (!bcq_j_str_fixed(&c, e.dtype, sizeof(e.dtype))) {
                                free(e.name); free(kbuf); free(fbuf); bcq_st_close(st, false); return false;
                            }
                        } else if (strcmp(fbuf, "shape") == 0) {
                            if (!bcq_j_eat(&c, '[')) { free(e.name); free(kbuf); free(fbuf); bcq_st_close(st, false); return false; }
                            if (!bcq_j_eat(&c, ']')) {
                                for (;;) {
                                    int64_t dv = 0;
                                    if (!bcq_j_i64(&c, &dv)) { free(e.name); free(kbuf); free(fbuf); bcq_st_close(st, false); return false; }
                                    if (e.ndim < 4) e.shape[e.ndim++] = (uint64_t)dv;
                                    if (bcq_j_eat(&c, ',')) continue;
                                    if (!bcq_j_eat(&c, ']')) { free(e.name); free(kbuf); free(fbuf); bcq_st_close(st, false); return false; }
                                    break;
                                }
                            }
                        } else if (strcmp(fbuf, "data_offsets") == 0) {
                            int64_t s0 = 0, s1 = 0;
                            if (!bcq_j_eat(&c, '[') || !bcq_j_i64(&c, &s0) || !bcq_j_eat(&c, ',') ||
                                !bcq_j_i64(&c, &s1) || !bcq_j_eat(&c, ']')) {
                                free(e.name); free(kbuf); free(fbuf); bcq_st_close(st, false); return false;
                            }
                            e.off_start = (uint64_t)s0;
                            e.off_end = (uint64_t)s1;
                        } else {
                            if (!bcq_j_skip(&c)) { free(e.name); free(kbuf); free(fbuf); bcq_st_close(st, false); return false; }
                        }
                        if (bcq_j_eat(&c, ',')) continue;
                        if (!bcq_j_eat(&c, '}')) { free(e.name); free(kbuf); free(fbuf); bcq_st_close(st, false); return false; }
                        break;
                    }
                }
                if (st->data_base + e.off_end > st->file_size || e.off_end < e.off_start) {
                    free(e.name); free(kbuf); free(fbuf); bcq_st_close(st, false); return false;
                }
                if (st->n_entries == st->cap) {
                    st->cap = st->cap ? st->cap * 2u : 64u;
                    st->entries = xrealloc(st->entries, (size_t)st->cap * sizeof(*st->entries));
                }
                st->entries[st->n_entries++] = e;
            }
            if (bcq_j_eat(&c, ',')) continue;
            if (!bcq_j_eat(&c, '}')) { free(kbuf); free(fbuf); bcq_st_close(st, false); return false; }
            break;
        }
    }
    free(kbuf);
    free(fbuf);
    return true;
}

static const bcq_st_entry *bcq_st_find(const bcq_st_file *st, const char *name) {
    for (uint32_t i = 0; i < st->n_entries; i++) {
        if (strcmp(st->entries[i].name, name) == 0) return &st->entries[i];
    }
    return NULL;
}

static const uint8_t *bcq_st_ptr(const bcq_st_file *st, const bcq_st_entry *e, uint64_t *bytes) {
    if (bytes) *bytes = e->off_end - e->off_start;
    return st->map + st->data_base + e->off_start;
}

/* ---- String pool for HF tokenizer ---- */
typedef struct {
    char *data;
    size_t used;
    size_t cap;
} bcq_str_pool;

static const char *bcq_pool_add(bcq_str_pool *p, const char *s, size_t len) {
    if (p->used + len + 1 > p->cap) {
        size_t ncap = p->cap ? p->cap * 2 : (4u << 20);
        while (p->used + len + 1 > ncap) ncap *= 2;
        /* NOTE: caller must not hold raw pointers before pool freezes; we store offsets instead. */
        p->data = xrealloc(p->data, ncap);
        p->cap = ncap;
    }
    char *dst = p->data + p->used;
    memcpy(dst, s, len);
    dst[len] = '\0';
    p->used += len + 1;
    return dst;
}

typedef struct {
    size_t off;
    uint64_t len;
    int id;
    bool special;
} bcq_tok_tmp;

/* Load HuggingFace tokenizer.json into p36_vocab. */
static bool p36_bcq_vocab_load(p36_vocab *vocab, const char *dir, int eos_id_hint) {
    memset(vocab, 0, sizeof(*vocab));
    size_t dlen = strlen(dir);
    char *path = xmalloc(dlen + 32);
    snprintf(path, dlen + 32, "%s/tokenizer.json", dir);
    size_t jlen = 0;
    char *jtxt = bcq_read_file(path, &jlen);
    free(path);
    if (!jtxt) {
        fprintf(stderr, "p36: BCQ: missing %s/tokenizer.json\n", dir);
        return false;
    }

    bcq_str_pool pool = {0};
    pool.cap = 16u << 20;
    pool.data = xmalloc(pool.cap);

    bcq_tok_tmp *toks = NULL;
    size_t n_toks = 0, cap_toks = 0;
    bcq_tok_tmp *merges = NULL;
    size_t n_merges = 0, cap_merges = 0;
    int max_id = -1;

    bcq_jcur c = { jtxt, jtxt + jlen };
    char *kbuf = NULL, *sbuf = NULL, *sbuf2 = NULL;
    size_t kcap = 0, klen = 0, scap = 0, slen = 0, s2cap = 0, s2len = 0;
    bool ok = bcq_j_eat(&c, '{');
    if (ok && !bcq_j_eat(&c, '}')) {
        for (;;) {
            if (!bcq_j_str_buf(&c, &kbuf, &kcap, &klen) || !bcq_j_eat(&c, ':')) { ok = false; break; }
            if (strcmp(kbuf, "added_tokens") == 0) {
                if (!bcq_j_eat(&c, '[')) { ok = false; break; }
                if (!bcq_j_eat(&c, ']')) {
                    for (;;) {
                        int64_t tid = -1;
                        bool is_spec = false;
                        size_t clen = 0;
                        if (!bcq_j_eat(&c, '{')) { ok = false; break; }
                        if (!bcq_j_eat(&c, '}')) {
                            for (;;) {
                                if (!bcq_j_str_buf(&c, &sbuf2, &s2cap, &s2len) || !bcq_j_eat(&c, ':')) { ok = false; break; }
                                if (strcmp(sbuf2, "id") == 0) {
                                    if (!bcq_j_i64(&c, &tid)) { ok = false; break; }
                                } else if (strcmp(sbuf2, "content") == 0) {
                                    if (!bcq_j_str_buf(&c, &sbuf, &scap, &clen)) { ok = false; break; }
                                } else if (strcmp(sbuf2, "special") == 0) {
                                    if (!bcq_j_bool(&c, &is_spec)) { ok = false; break; }
                                } else {
                                    if (!bcq_j_skip(&c)) { ok = false; break; }
                                }
                                if (bcq_j_eat(&c, ',')) continue;
                                if (!bcq_j_eat(&c, '}')) ok = false;
                                break;
                            }
                        }
                        if (!ok) break;
                        if (tid >= 0 && sbuf) {
                            size_t off = pool.used;
                            (void)bcq_pool_add(&pool, sbuf, clen);
                            if (n_toks == cap_toks) {
                                cap_toks = cap_toks ? cap_toks * 2 : 1024;
                                toks = xrealloc(toks, cap_toks * sizeof(*toks));
                            }
                            toks[n_toks++] = (bcq_tok_tmp){ off, clen, (int)tid, true };
                            if ((int)tid > max_id) max_id = (int)tid;
                        }
                        if (bcq_j_eat(&c, ',')) continue;
                        if (!bcq_j_eat(&c, ']')) ok = false;
                        break;
                    }
                }
            } else if (strcmp(kbuf, "model") == 0) {
                if (!bcq_j_eat(&c, '{')) { ok = false; break; }
                if (!bcq_j_eat(&c, '}')) {
                    for (;;) {
                        if (!bcq_j_str_buf(&c, &sbuf2, &s2cap, &s2len) || !bcq_j_eat(&c, ':')) { ok = false; break; }
                        if (strcmp(sbuf2, "vocab") == 0) {
                            if (!bcq_j_eat(&c, '{')) { ok = false; break; }
                            if (!bcq_j_eat(&c, '}')) {
                                for (;;) {
                                    int64_t tid = -1;
                                    if (!bcq_j_str_buf(&c, &sbuf, &scap, &slen) || !bcq_j_eat(&c, ':') ||
                                        !bcq_j_i64(&c, &tid)) { ok = false; break; }
                                    size_t off = pool.used;
                                    (void)bcq_pool_add(&pool, sbuf, slen);
                                    if (n_toks == cap_toks) {
                                        cap_toks = cap_toks ? cap_toks * 2 : 262144;
                                        toks = xrealloc(toks, cap_toks * sizeof(*toks));
                                    }
                                    toks[n_toks++] = (bcq_tok_tmp){ off, slen, (int)tid, false };
                                    if ((int)tid > max_id) max_id = (int)tid;
                                    if (bcq_j_eat(&c, ',')) continue;
                                    if (!bcq_j_eat(&c, '}')) ok = false;
                                    break;
                                }
                            }
                        } else if (strcmp(sbuf2, "merges") == 0) {
                            if (!bcq_j_eat(&c, '[')) { ok = false; break; }
                            if (!bcq_j_eat(&c, ']')) {
                                for (;;) {
                                    bcq_j_ws(&c);
                                    size_t off = pool.used;
                                    size_t mlen = 0;
                                    if (c.p < c.end && *c.p == '"') {
                                        if (!bcq_j_str_buf(&c, &sbuf, &scap, &mlen)) { ok = false; break; }
                                        (void)bcq_pool_add(&pool, sbuf, mlen);
                                    } else if (c.p < c.end && *c.p == '[') {
                                        /* Newer tokenizers format: ["a", "b"] -> "a b" */
                                        size_t al = 0, bl = 0;
                                        if (!bcq_j_eat(&c, '[') || !bcq_j_str_buf(&c, &sbuf, &scap, &al) ||
                                            !bcq_j_eat(&c, ',') || !bcq_j_str_buf(&c, &sbuf2, &s2cap, &bl) ||
                                            !bcq_j_eat(&c, ']')) { ok = false; break; }
                                        mlen = al + 1 + bl;
                                        char *joined = xmalloc(mlen + 1);
                                        memcpy(joined, sbuf, al);
                                        joined[al] = ' ';
                                        memcpy(joined + al + 1, sbuf2, bl);
                                        joined[mlen] = '\0';
                                        (void)bcq_pool_add(&pool, joined, mlen);
                                        free(joined);
                                    } else {
                                        ok = false; break;
                                    }
                                    if (n_merges == cap_merges) {
                                        cap_merges = cap_merges ? cap_merges * 2 : 262144;
                                        merges = xrealloc(merges, cap_merges * sizeof(*merges));
                                    }
                                    merges[n_merges++] = (bcq_tok_tmp){ off, mlen, (int)(n_merges - 1), false };
                                    if (bcq_j_eat(&c, ',')) continue;
                                    if (!bcq_j_eat(&c, ']')) ok = false;
                                    break;
                                }
                            }
                        } else {
                            if (!bcq_j_skip(&c)) { ok = false; break; }
                        }
                        if (!ok) break;
                        if (bcq_j_eat(&c, ',')) continue;
                        if (!bcq_j_eat(&c, '}')) ok = false;
                        break;
                    }
                }
            } else {
                if (!bcq_j_skip(&c)) { ok = false; break; }
            }
            if (!ok) break;
            if (bcq_j_eat(&c, ',')) continue;
            if (!bcq_j_eat(&c, '}')) ok = false;
            break;
        }
    }
    free(kbuf); free(sbuf); free(sbuf2); free(jtxt);
    if (!ok || max_id < 0 || n_toks == 0) {
        free(toks); free(merges); free(pool.data);
        fprintf(stderr, "p36: BCQ: failed to parse %s/tokenizer.json\n", dir);
        return false;
    }

    /* Pad vocab size to model n_vocab (248320) or max_id + 1 */
    int n_vocab = (int)P36_N_VOCAB;
    if (max_id + 1 > n_vocab) n_vocab = max_id + 1;
    vocab->n_vocab = n_vocab;
    vocab->token = xcalloc((size_t)n_vocab, sizeof(vocab->token[0]));
    vocab->bcq_str_pool = pool.data;
    table_init(&vocab->token_to_id, (uint64_t)n_vocab);
    int special_cap = 0;

    /* Fill vocab->token and token_to_id (pool is now frozen, so pointers are stable). */
    for (size_t i = 0; i < n_toks; i++) {
        int id = toks[i].id;
        if (id < 0 || id >= n_vocab) continue;
        p36_str s = { pool.data + toks[i].off, toks[i].len };
        vocab->token[id] = s;
        table_put(&vocab->token_to_id, s, id);
        if (toks[i].special) {
            if (vocab->n_special == special_cap) {
                special_cap = special_cap ? special_cap * 2 : 64;
                vocab->special = xrealloc(vocab->special, (size_t)special_cap * sizeof(vocab->special[0]));
            }
            vocab->special[vocab->n_special++] = (p36_special_token){ .text = s, .id = id };
        }
    }
    for (int i = 0; i < n_vocab; i++) {
        if (!vocab->token[i].ptr) vocab->token[i] = (p36_str){ "", 0 };
    }
    table_init(&vocab->merge_rank, (uint64_t)n_merges);
    for (size_t i = 0; i < n_merges; i++) {
        p36_str ms = { pool.data + merges[i].off, merges[i].len };
        table_put(&vocab->merge_rank, ms, (int)i);
    }
    free(toks);
    free(merges);

    vocab->bos_id = -1;
    vocab->add_bos = false;
    if (g_p36_shape.variant == P36_VARIANT_MUSE_GLIMMER) {
        vocab->bos_id          = vocab_lookup_opt(vocab, "<|begin_of_text|>");
        if (vocab->bos_id < 0) vocab->bos_id = 200000;
        vocab->add_bos         = true;
        vocab->im_start_id     = vocab_lookup_opt(vocab, "<|start|>");
        vocab->im_end_id       = vocab_lookup_opt(vocab, "<|eot|>");
        vocab->think_start_id  = -1;
        vocab->think_end_id    = vocab_lookup_opt(vocab, "<|eom|>");
        vocab->text_start_id   = vocab_lookup_opt(vocab, "<|message|>");
        vocab->vision_start_id = vocab_lookup_opt(vocab, "<|patch|>");
        vocab->vision_end_id   = -1;
        vocab->image_pad_id    = vocab->vision_start_id;
        vocab->video_pad_id    = vocab_lookup_opt(vocab, "<|video|>");
        vocab->eos_id          = eos_id_hint >= 0 ? eos_id_hint
                               : (vocab->im_end_id >= 0 ? vocab->im_end_id : 200001);
    } else if (g_p36_shape.variant == P36_VARIANT_INKLING2_LOOP) {
        vocab->im_start_id     = vocab_lookup_opt(vocab, "<|message_model|>");
        vocab->im_end_id       = vocab_lookup_opt(vocab, "<|end_message|>");
        vocab->think_start_id  = vocab_lookup_opt(vocab, "<|content_thinking|>");
        vocab->think_end_id    = vocab_lookup_opt(vocab, "<|end_message|>");
        vocab->text_start_id   = vocab_lookup_opt(vocab, "<|content_text|>");
        vocab->vision_start_id = vocab_lookup_opt(vocab, "<|content_image|>");
        vocab->vision_end_id   = vocab_lookup_opt(vocab, "<|end_message|>");
        vocab->image_pad_id    = vocab->vision_start_id;
        vocab->video_pad_id    = vocab_lookup_opt(vocab, "<|video_pad|>");
        vocab->eos_id          = eos_id_hint >= 0 ? eos_id_hint
                               : (vocab->im_end_id >= 0 ? vocab->im_end_id : 200006);
    } else {
        vocab->qwen_split      = true;   /* Qwen4 tokenizer.json: exact Qwen regex */
        vocab->im_start_id     = vocab_lookup_opt(vocab, "<|im_start|>");
        vocab->im_end_id       = vocab_lookup_opt(vocab, "<|im_end|>");
        vocab->think_start_id  = vocab_lookup_opt(vocab, "<think>");
        vocab->think_end_id    = vocab_lookup_opt(vocab, "</think>");
        vocab->text_start_id   = -1;
        vocab->vision_start_id = vocab_lookup_opt(vocab, "<|vision_start|>");
        vocab->vision_end_id   = vocab_lookup_opt(vocab, "<|vision_end|>");
        vocab->image_pad_id    = vocab_lookup_opt(vocab, "<|image_pad|>");
        vocab->video_pad_id    = vocab_lookup_opt(vocab, "<|video_pad|>");
        vocab->eos_id          = eos_id_hint >= 0 ? eos_id_hint
                               : (vocab->im_end_id >= 0 ? vocab->im_end_id : vocab_lookup_opt(vocab, "<|endoftext|>"));
    }
    return true;
}

/* ---- BCQ manifest parsing structures ---- */
typedef struct {
    char name[128];
    char file[64];
    char key[160];
    char codec[16];
    char dtype[16];
    char signs_key[64];
    uint32_t codec_id;
    uint32_t hi_off_w;
    uint32_t sc_off_w;
    uint32_t lpr;
    uint64_t nbytes;
    uint64_t shape[4];
    uint32_t ndim;
    bool rotate;
    bool host_only;
} bcq_tmeta;

typedef struct {
    uint32_t layer;
    char experts_file[64];
    char gu_signs_key[64];
    char dn_signs_key[64];
    bool gu_rot;
    bool dn_rot;
    uint64_t blob_bytes;
} bcq_lmeta;

typedef struct {
    int64_t format_version;
    char arch[64];
    char layout[32];
    int64_t scale_group_size;
    int64_t rot_block_size;
    uint32_t n_layers;

    double nf4[16];
    double cb_gu_pv2[16][2];
    double cb_gu_pv25[32][2];
    double cb_dn_pv2[16][2];
    double cb_dn_pv25[32][2];
    double cb_gu_pv3[64][2];  /* v4 (codec 4); stays zero for v3 containers, which use no pv3 experts */
    double cb_dn_pv3[64][2];
    bool has_cb;

    /* format_version 2 (BCQ v4, "spinor_v4"): codebooks and 2x2 matrices per pair codec pv2, pv25, pv3.
     * The v3 codebooks above still serve the MTP head. */
    double v4_cb[3][64][2];
    double v4_m[3][64][2][2];
    double v4_grid[4];
    uint32_t v4_have;   /* bits 0-2 codebooks, 3-5 matrices, 6 grid */

    bool has_ple;
    char ple_file[64];
    char ple_codec[16];
    uint64_t ple_rows;
    uint32_t ple_dim;
    uint32_t ple_row_bytes;
    uint64_t ple_size_bytes;
    uint64_t ple_offset;   /* byte offset of the rows inside ple_file (192 for a GGUF) */

    bool has_fh;
    uint32_t fh_n_clusters;
    uint32_t fh_cluster_size;
    char fh_centroids_key[64];
    char fh_perm_key[64];

    bool has_hb;            /* "head_bucket": lm_head = n_hot q8r rows + nf4b cold sibling + U32 perm */
    uint32_t hb_n_hot;
    char hb_cold[64];
    char hb_perm_key[64];

    bool chat_template_declared;
    char chat_template_file[256];

    bcq_tmeta *tensors;
    uint32_t n_tensors;
    uint32_t cap_tensors;

    bcq_lmeta layers[P36_MAX_LAYER];
    uint32_t n_layer_entries;
    uint64_t json_bytes;
} bcq_manifest;

static bool bcq_parse_f64_1d(bcq_jcur *c, double *out, uint32_t n) {
    if (!bcq_j_eat(c, '[')) return false;
    for (uint32_t i = 0; i < n; i++) {
        if (i && !bcq_j_eat(c, ',')) return false;
        if (!bcq_j_f64(c, &out[i])) return false;
    }
    return bcq_j_eat(c, ']');
}

static bool bcq_parse_f64_2d(bcq_jcur *c, double out[][2], uint32_t n) {
    if (!bcq_j_eat(c, '[')) return false;
    for (uint32_t i = 0; i < n; i++) {
        if (i && !bcq_j_eat(c, ',')) return false;
        if (!bcq_j_eat(c, '[') || !bcq_j_f64(c, &out[i][0]) ||
            !bcq_j_eat(c, ',') || !bcq_j_f64(c, &out[i][1]) || !bcq_j_eat(c, ']'))
            return false;
    }
    return bcq_j_eat(c, ']');
}

static bool bcq_parse_manifest(bcq_manifest *mf, const char *dir) {
    memset(mf, 0, sizeof(*mf));
    size_t dlen = strlen(dir);
    char *path = xmalloc(dlen + 16);
    snprintf(path, dlen + 16, "%s/bcq.json", dir);
    size_t jlen = 0;
    char *jtxt = bcq_read_file(path, &jlen);
    free(path);
    if (!jtxt) return false;
    mf->json_bytes = (uint64_t)jlen;

    bcq_jcur c = { jtxt, jtxt + jlen };
    char *kbuf = NULL, *fbuf = NULL, *sbuf = NULL;
    size_t kcap = 0, klen = 0, fcap = 0, flen = 0, scap = 0, slen = 0;
    bool ok = bcq_j_eat(&c, '{');
    if (ok && !bcq_j_eat(&c, '}')) {
        for (;;) {
            if (!bcq_j_str_buf(&c, &kbuf, &kcap, &klen) || !bcq_j_eat(&c, ':')) { ok = false; break; }
            if (strcmp(kbuf, "format_version") == 0) {
                ok = bcq_j_i64(&c, &mf->format_version);
            } else if (strcmp(kbuf, "arch") == 0) {
                ok = bcq_j_str_fixed(&c, mf->arch, sizeof(mf->arch));
            } else if (strcmp(kbuf, "layout") == 0) {
                ok = bcq_j_str_fixed(&c, mf->layout, sizeof(mf->layout));
            } else if (strcmp(kbuf, "scale_group_size") == 0) {
                ok = bcq_j_i64(&c, &mf->scale_group_size);
            } else if (strcmp(kbuf, "rot_block_size") == 0) {
                ok = bcq_j_i64(&c, &mf->rot_block_size);
            } else if (strcmp(kbuf, "n_layers") == 0) {
                int64_t v = 0; ok = bcq_j_i64(&c, &v); mf->n_layers = (uint32_t)v;
            } else if (strcmp(kbuf, "codebooks") == 0) {
                ok = bcq_j_eat(&c, '{');
                if (ok && !bcq_j_eat(&c, '}')) {
                    for (;;) {
                        if (!bcq_j_str_buf(&c, &fbuf, &fcap, &flen) || !bcq_j_eat(&c, ':')) { ok = false; break; }
                        if (strcmp(fbuf, "nf4") == 0) ok = bcq_parse_f64_1d(&c, mf->nf4, 16);
                        else if (strcmp(fbuf, "cb_gate_up_pv2") == 0) ok = bcq_parse_f64_2d(&c, mf->cb_gu_pv2, 16);
                        else if (strcmp(fbuf, "cb_gate_up_pv25") == 0) ok = bcq_parse_f64_2d(&c, mf->cb_gu_pv25, 32);
                        else if (strcmp(fbuf, "cb_down_pv2") == 0) ok = bcq_parse_f64_2d(&c, mf->cb_dn_pv2, 16);
                        else if (strcmp(fbuf, "cb_down_pv25") == 0) ok = bcq_parse_f64_2d(&c, mf->cb_dn_pv25, 32);
                        else if (strcmp(fbuf, "cb_gate_up_pv3") == 0) ok = bcq_parse_f64_2d(&c, mf->cb_gu_pv3, 64);
                        else if (strcmp(fbuf, "cb_down_pv3") == 0) ok = bcq_parse_f64_2d(&c, mf->cb_dn_pv3, 64);
                        else if (strcmp(fbuf, "cb_pv2") == 0) { ok = bcq_parse_f64_2d(&c, mf->cb_gu_pv2, 16); if (ok) memcpy(mf->cb_dn_pv2, mf->cb_gu_pv2, sizeof(mf->cb_dn_pv2)); }
                        else if (strcmp(fbuf, "cb_pv25") == 0) { ok = bcq_parse_f64_2d(&c, mf->cb_gu_pv25, 32); if (ok) memcpy(mf->cb_dn_pv25, mf->cb_gu_pv25, sizeof(mf->cb_dn_pv25)); }
                        else if (strcmp(fbuf, "cb_pv3") == 0) { ok = bcq_parse_f64_2d(&c, mf->cb_gu_pv3, 64); if (ok) memcpy(mf->cb_dn_pv3, mf->cb_gu_pv3, sizeof(mf->cb_dn_pv3)); }
                        else ok = bcq_j_skip(&c);
                        if (!ok) break;
                        if (bcq_j_eat(&c, ',')) continue;
                        ok = bcq_j_eat(&c, '}');
                        break;
                    }
                }
                mf->has_cb = ok;
            } else if (strcmp(kbuf, "spinor_v4") == 0) {
                static const char *const v4_names[3] = { "pv2", "pv25", "pv3" };
                ok = bcq_j_eat(&c, '{');
                while (ok) {
                    if (!bcq_j_str_buf(&c, &fbuf, &fcap, &flen) || !bcq_j_eat(&c, ':')) { ok = false; break; }
                    int cd = -1;
                    const char *us = strchr(fbuf, '_');
                    for (int i = 0; us && i < 3; i++) if (strcmp(us + 1, v4_names[i]) == 0) cd = i;
                    if (cd >= 0 && strncmp(fbuf, "cb_", 3) == 0) {
                        ok = bcq_parse_f64_2d(&c, mf->v4_cb[cd], 16u << cd);
                        mf->v4_have |= 1u << cd;
                    } else if (cd >= 0 && strncmp(fbuf, "m64_", 4) == 0) {
                        ok = bcq_j_eat(&c, '[');
                        for (int i = 0; ok && i < 64; i++)
                            ok = (i == 0 || bcq_j_eat(&c, ',')) && bcq_parse_f64_2d(&c, mf->v4_m[cd][i], 2);
                        ok = ok && bcq_j_eat(&c, ']');
                        mf->v4_have |= 8u << cd;
                    } else if (strcmp(fbuf, "sc2_grid") == 0) {
                        ok = bcq_parse_f64_1d(&c, mf->v4_grid, 4);
                        mf->v4_have |= 64u;
                    } else ok = false;   /* an unknown v4 table can change the weights */
                    if (!ok || bcq_j_eat(&c, ',')) continue;
                    ok = bcq_j_eat(&c, '}');
                    break;
                }
            } else if (strcmp(kbuf, "chat_template") == 0) {
                if (bcq_j_null(&c)) {
                    mf->chat_template_declared = false;
                    mf->chat_template_file[0] = '\0';
                } else {
                    ok = bcq_j_str_fixed(&c, mf->chat_template_file, sizeof(mf->chat_template_file));
                    mf->chat_template_declared = ok && mf->chat_template_file[0] != '\0';
                }
            } else if (strcmp(kbuf, "ple_ngram") == 0) {
                if (bcq_j_null(&c)) {
                    mf->has_ple = false;
                } else {
                    ok = bcq_j_eat(&c, '{');
                    if (ok && !bcq_j_eat(&c, '}')) {
                        for (;;) {
                            if (!bcq_j_str_buf(&c, &fbuf, &fcap, &flen) || !bcq_j_eat(&c, ':')) { ok = false; break; }
                            int64_t iv = 0;
                            if (strcmp(fbuf, "file") == 0) ok = bcq_j_str_fixed(&c, mf->ple_file, sizeof(mf->ple_file));
                            else if (strcmp(fbuf, "codec") == 0) ok = bcq_j_str_fixed(&c, mf->ple_codec, sizeof(mf->ple_codec));
                            else if (strcmp(fbuf, "rows") == 0) { ok = bcq_j_i64(&c, &iv); mf->ple_rows = (uint64_t)iv; }
                            else if (strcmp(fbuf, "dim") == 0) { ok = bcq_j_i64(&c, &iv); mf->ple_dim = (uint32_t)iv; }
                            else if (strcmp(fbuf, "row_bytes") == 0) { ok = bcq_j_i64(&c, &iv); mf->ple_row_bytes = (uint32_t)iv; }
                            else if (strcmp(fbuf, "offset") == 0) { ok = bcq_j_i64(&c, &iv); mf->ple_offset = (uint64_t)iv; }
                            else if (strcmp(fbuf, "size_bytes") == 0) { ok = bcq_j_i64(&c, &iv); mf->ple_size_bytes = (uint64_t)iv; }
                            else ok = bcq_j_skip(&c);
                            if (!ok) break;
                            if (bcq_j_eat(&c, ',')) continue;
                            ok = bcq_j_eat(&c, '}');
                            break;
                        }
                    }
                    mf->has_ple = ok && mf->ple_file[0] != '\0';
                }
            } else if (strcmp(kbuf, "flashhead") == 0) {
                if (bcq_j_null(&c)) {
                    mf->has_fh = false;
                } else {
                    ok = bcq_j_eat(&c, '{');
                    if (ok && !bcq_j_eat(&c, '}')) {
                        for (;;) {
                            if (!bcq_j_str_buf(&c, &fbuf, &fcap, &flen) || !bcq_j_eat(&c, ':')) { ok = false; break; }
                            int64_t iv = 0;
                            if (strcmp(fbuf, "n_clusters") == 0) { ok = bcq_j_i64(&c, &iv); mf->fh_n_clusters = (uint32_t)iv; }
                            else if (strcmp(fbuf, "cluster_size") == 0) { ok = bcq_j_i64(&c, &iv); mf->fh_cluster_size = (uint32_t)iv; }
                            else if (strcmp(fbuf, "centroids_key") == 0) ok = bcq_j_str_fixed(&c, mf->fh_centroids_key, sizeof(mf->fh_centroids_key));
                            else if (strcmp(fbuf, "perm_key") == 0) ok = bcq_j_str_fixed(&c, mf->fh_perm_key, sizeof(mf->fh_perm_key));
                            else ok = bcq_j_skip(&c);
                            if (!ok) break;
                            if (bcq_j_eat(&c, ',')) continue;
                            ok = bcq_j_eat(&c, '}');
                            break;
                        }
                    }
                    mf->has_fh = ok && mf->fh_n_clusters > 0 && mf->fh_cluster_size > 0 &&
                                 mf->fh_centroids_key[0] != '\0' && mf->fh_perm_key[0] != '\0';
                }
            } else if (strcmp(kbuf, "head_bucket") == 0) {
                ok = bcq_j_eat(&c, '{');
                if (ok && !bcq_j_eat(&c, '}')) {
                    for (;;) {
                        if (!bcq_j_str_buf(&c, &fbuf, &fcap, &flen) || !bcq_j_eat(&c, ':')) { ok = false; break; }
                        int64_t iv = 0;
                        if (strcmp(fbuf, "n_hot") == 0) { ok = bcq_j_i64(&c, &iv); mf->hb_n_hot = (uint32_t)iv; }
                        else if (strcmp(fbuf, "cold") == 0) ok = bcq_j_str_fixed(&c, mf->hb_cold, sizeof(mf->hb_cold));
                        else if (strcmp(fbuf, "perm_key") == 0) ok = bcq_j_str_fixed(&c, mf->hb_perm_key, sizeof(mf->hb_perm_key));
                        else ok = bcq_j_skip(&c);
                        if (!ok) break;
                        if (bcq_j_eat(&c, ',')) continue;
                        ok = bcq_j_eat(&c, '}');
                        break;
                    }
                }
                mf->has_hb = ok && mf->hb_n_hot > 0 && mf->hb_n_hot < P36_N_VOCAB &&
                             mf->hb_cold[0] != '\0' && mf->hb_perm_key[0] != '\0';
            } else if (strcmp(kbuf, "tensors") == 0) {
                ok = bcq_j_eat(&c, '{');
                if (ok && !bcq_j_eat(&c, '}')) {
                    for (;;) {
                        bcq_tmeta tm;
                        memset(&tm, 0, sizeof(tm));
                        if (!bcq_j_str_buf(&c, &sbuf, &scap, &slen) || !bcq_j_eat(&c, ':') || !bcq_j_eat(&c, '{')) {
                            ok = false; break;
                        }
                        if (slen >= sizeof(tm.name)) { ok = false; break; }
                        memcpy(tm.name, sbuf, slen + 1);
                        if (!bcq_j_eat(&c, '}')) {
                            for (;;) {
                                if (!bcq_j_str_buf(&c, &fbuf, &fcap, &flen) || !bcq_j_eat(&c, ':')) { ok = false; break; }
                                int64_t iv = 0;
                                if (strcmp(fbuf, "file") == 0) ok = bcq_j_str_fixed(&c, tm.file, sizeof(tm.file));
                                else if (strcmp(fbuf, "key") == 0) ok = bcq_j_str_fixed(&c, tm.key, sizeof(tm.key));
                                else if (strcmp(fbuf, "codec") == 0) ok = bcq_j_str_fixed(&c, tm.codec, sizeof(tm.codec));
                                else if (strcmp(fbuf, "dtype") == 0) ok = bcq_j_str_fixed(&c, tm.dtype, sizeof(tm.dtype));
                                else if (strcmp(fbuf, "signs_key") == 0) {
                                    if (!bcq_j_null(&c)) ok = bcq_j_str_fixed(&c, tm.signs_key, sizeof(tm.signs_key));
                                } else if (strcmp(fbuf, "codec_id") == 0) { ok = bcq_j_i64(&c, &iv); tm.codec_id = (uint32_t)iv; }
                                else if (strcmp(fbuf, "hi_off_words") == 0) { ok = bcq_j_i64(&c, &iv); tm.hi_off_w = (uint32_t)iv; }
                                else if (strcmp(fbuf, "sc_off_words") == 0) { ok = bcq_j_i64(&c, &iv); tm.sc_off_w = (uint32_t)iv; }
                                else if (strcmp(fbuf, "lpr") == 0) { ok = bcq_j_i64(&c, &iv); tm.lpr = (uint32_t)iv; }
                                else if (strcmp(fbuf, "nbytes") == 0) { ok = bcq_j_i64(&c, &iv); tm.nbytes = (uint64_t)iv; }
                                else if (strcmp(fbuf, "rotate") == 0) ok = bcq_j_bool(&c, &tm.rotate);
                                else if (strcmp(fbuf, "host_only") == 0) ok = bcq_j_bool(&c, &tm.host_only);
                                else if (strcmp(fbuf, "shape") == 0) {
                                    ok = bcq_j_eat(&c, '[');
                                    if (ok && !bcq_j_eat(&c, ']')) {
                                        for (;;) {
                                            if (!bcq_j_i64(&c, &iv)) { ok = false; break; }
                                            if (tm.ndim < 4) tm.shape[tm.ndim++] = (uint64_t)iv;
                                            if (bcq_j_eat(&c, ',')) continue;
                                            ok = bcq_j_eat(&c, ']');
                                            break;
                                        }
                                    }
                                } else ok = bcq_j_skip(&c);
                                if (!ok) break;
                                if (bcq_j_eat(&c, ',')) continue;
                                ok = bcq_j_eat(&c, '}');
                                break;
                            }
                        }
                        if (!ok) break;
                        if (mf->n_tensors == mf->cap_tensors) {
                            mf->cap_tensors = mf->cap_tensors ? mf->cap_tensors * 2u : 1024u;
                            mf->tensors = xrealloc(mf->tensors, (size_t)mf->cap_tensors * sizeof(*mf->tensors));
                        }
                        mf->tensors[mf->n_tensors++] = tm;
                        if (bcq_j_eat(&c, ',')) continue;
                        ok = bcq_j_eat(&c, '}');
                        break;
                    }
                }
            } else if (strcmp(kbuf, "layers") == 0) {
                ok = bcq_j_eat(&c, '[');
                if (ok && !bcq_j_eat(&c, ']')) {
                    for (;;) {
                        bcq_lmeta lm;
                        memset(&lm, 0, sizeof(lm));
                        if (!bcq_j_eat(&c, '{')) { ok = false; break; }
                        if (!bcq_j_eat(&c, '}')) {
                            for (;;) {
                                if (!bcq_j_str_buf(&c, &fbuf, &fcap, &flen) || !bcq_j_eat(&c, ':')) { ok = false; break; }
                                int64_t iv = 0;
                                if (strcmp(fbuf, "layer") == 0) { ok = bcq_j_i64(&c, &iv); lm.layer = (uint32_t)iv; }
                                else if (strcmp(fbuf, "experts_file") == 0) ok = bcq_j_str_fixed(&c, lm.experts_file, sizeof(lm.experts_file));
                                else if (strcmp(fbuf, "blob_bytes") == 0) { ok = bcq_j_i64(&c, &iv); lm.blob_bytes = (uint64_t)iv; }
                                else if (strcmp(fbuf, "gate_up") == 0 || strcmp(fbuf, "down") == 0) {
                                    bool is_gu = (fbuf[0] == 'g');
                                    ok = bcq_j_eat(&c, '{');
                                    if (ok && !bcq_j_eat(&c, '}')) {
                                        for (;;) {
                                            if (!bcq_j_str_buf(&c, &sbuf, &scap, &slen) || !bcq_j_eat(&c, ':')) { ok = false; break; }
                                            if (strcmp(sbuf, "rotate") == 0) ok = bcq_j_bool(&c, is_gu ? &lm.gu_rot : &lm.dn_rot);
                                            else if (strcmp(sbuf, "signs_key") == 0) {
                                                if (!bcq_j_null(&c)) ok = bcq_j_str_fixed(&c, is_gu ? lm.gu_signs_key : lm.dn_signs_key, 64);
                                            } else ok = bcq_j_skip(&c);
                                            if (!ok) break;
                                            if (bcq_j_eat(&c, ',')) continue;
                                            ok = bcq_j_eat(&c, '}');
                                            break;
                                        }
                                    }
                                } else if (strcmp(fbuf, "codebook_overrides") == 0 || strcmp(fbuf, "nf4_levels") == 0) {
                                    /* Runtime uses one global codebook + fixed NF4 table; fail loudly
                                     * rather than silently decoding per-layer overrides wrong (PS-04). */
                                    if (!bcq_j_null(&c)) {
                                        char emsg[160];
                                        snprintf(emsg, sizeof(emsg), "BCQ: per-layer %s in layer %u is not supported by this runtime", fbuf, lm.layer);
                                        p36_die(emsg);
                                    }
                                } else ok = bcq_j_skip(&c);
                                if (!ok) break;
                                if (bcq_j_eat(&c, ',')) continue;
                                ok = bcq_j_eat(&c, '}');
                                break;
                            }
                        }
                        if (!ok) break;
                        if (lm.layer < P36_MAX_LAYER) {
                            mf->layers[lm.layer] = lm;
                            mf->n_layer_entries++;
                        }
                        if (bcq_j_eat(&c, ',')) continue;
                        ok = bcq_j_eat(&c, ']');
                        break;
                    }
                }
            } else {
                ok = bcq_j_skip(&c);
            }
            if (!ok) break;
            if (bcq_j_eat(&c, ',')) continue;
            ok = bcq_j_eat(&c, '}');
            break;
        }
    }
    free(kbuf); free(fbuf); free(sbuf); free(jtxt);
    return ok;
}

static const bcq_tmeta *bcq_mf_find(const bcq_manifest *mf, const char *name) {
    for (uint32_t i = 0; i < mf->n_tensors; i++) {
        if (strcmp(mf->tensors[i].name, name) == 0) return &mf->tensors[i];
    }
    return NULL;
}

typedef struct {
    char key[64];
    uint32_t word_off;
} bcq_sign_entry;

static P36_MAYBE_UNUSED uint32_t bcq_find_signs_off(const bcq_sign_entry *tab, uint32_t n, const char *key, bool required) {
    if (!key || !key[0]) {
        if (required) p36_die("BCQ: missing required signs_key");
        return 0;
    }
    for (uint32_t i = 0; i < n; i++) {
        if (strcmp(tab[i].key, key) == 0) return tab[i].word_off;
    }
    fprintf(stderr, "p36: BCQ: sign mask not found in trunk.safetensors: %s\n", key);
    exit(1);
}

static P36_MAYBE_UNUSED uint32_t bcq_codec_to_p36_type(uint32_t cid) {
    if (cid == 4u) return P36_TENSOR_BCQ_PV3;
    if (cid == 6u) return P36_TENSOR_BCQ_NF4B;
    if (cid == 7u) return P36_TENSOR_BCQ_Q6R;
    if (cid == 8u) return P36_TENSOR_BCQ_Q8R;
    fprintf(stderr, "p36: BCQ: unknown/unsupported dense codec_id %u\n", cid);
    exit(1);
}

typedef struct {
    uint8_t *buf;
    uint64_t used;
    uint64_t cap;
    p36_tensor *tensors;
    uint32_t n_tensors;
    uint32_t cap_tensors;
} bcq_raw_builder;

static p36_tensor *bcq_add_tensor_slot(bcq_raw_builder *rb, const char *name, uint32_t type,
                                       uint32_t ndim, uint64_t d0, uint64_t d1,
                                       uint64_t abs_off, uint64_t bytes, int32_t bcq_id,
                                       bool in_head_map) {
    if (rb->n_tensors >= rb->cap_tensors) p36_die("BCQ: tensor table overflow");
    p36_tensor *t = &rb->tensors[rb->n_tensors++];
    memset(t, 0, sizeof(*t));
    size_t nlen = strlen(name);
    char *nc = xmalloc(nlen + 1);
    memcpy(nc, name, nlen + 1);
    t->name = (p36_str){ nc, nlen };
    t->ndim = ndim;
    t->dim[0] = d0;
    t->dim[1] = d1;
    t->type = type;
    t->rel_offset = abs_off;
    t->abs_offset = abs_off;
    t->elements = ndim == 1 ? d0 : d0 * d1;
    t->bytes = bytes;
    t->bcq_id = bcq_id;
    t->in_head_map = in_head_map;
    return t;
}

static p36_tensor *bcq_copy_raw_tensor(bcq_raw_builder *rb, const bcq_st_file *st,
                                       const bcq_manifest *mf, const char *hf_name,
                                       uint32_t expected_type, uint32_t ndim,
                                       uint64_t d0, uint64_t d1, int transform) {
    /* transform: 0=copy, 1=A_log -> -exp(A_log), 2=F32 -> BF16 */
    const bcq_tmeta *tm = bcq_mf_find(mf, hf_name);
    if (!tm) { fprintf(stderr, "p36: BCQ: missing tensor %s in bcq.json\n", hf_name); exit(1); }
    const bcq_st_entry *se = bcq_st_find(st, tm->key);
    if (!se) { fprintf(stderr, "p36: BCQ: missing key %s in safetensors\n", tm->key); exit(1); }
    uint64_t src_bytes = 0;
    const uint8_t *src = bcq_st_ptr(st, se, &src_bytes);
    uint64_t dst_bytes = (transform == 2) ? (src_bytes / 2u) : src_bytes;
    uint64_t off = (rb->used + 255ull) & ~255ull;
    if (off + dst_bytes > rb->cap) p36_die("BCQ: raw arena overflow");
    if (transform == 0) {
        memcpy(rb->buf + off, src, (size_t)dst_bytes);
    } else if (transform == 1) {
        const float *sf = (const float *)src;
        float *df = (float *)(rb->buf + off);
        uint64_t n = src_bytes / sizeof(float);
        for (uint64_t i = 0; i < n; i++) df[i] = -expf(sf[i]);
    } else if (transform == 2) {
        const float *sf = (const float *)src;
        uint16_t *db = (uint16_t *)(rb->buf + off);
        uint64_t n = src_bytes / sizeof(float);
        for (uint64_t i = 0; i < n; i++) db[i] = p36_f32_to_bf16_rne(sf[i]);
    }
    rb->used = off + dst_bytes;
    return bcq_add_tensor_slot(rb, hf_name, expected_type, ndim, d0, d1, off, dst_bytes, -1, false);
}

#ifndef P36_NO_GPU
static p36_tensor *bcq_upload_dense_tensor(bcq_raw_builder *rb, const bcq_st_file *st,
                                           const bcq_manifest *mf, const char *hf_name,
                                           const bcq_sign_entry *signs, uint32_t n_signs,
                                           uint64_t exp_in, uint64_t exp_out) {
    const bcq_tmeta *tm = bcq_mf_find(mf, hf_name);
    if (!tm) { fprintf(stderr, "p36: BCQ: missing dense tensor %s in bcq.json\n", hf_name); exit(1); }
    uint32_t p36_type = bcq_codec_to_p36_type(tm->codec_id);
    if (tm->ndim != 2 || tm->shape[0] != exp_out || tm->shape[1] != exp_in) {
        fprintf(stderr, "p36: BCQ: shape mismatch for %s: got [%" PRIu64 ", %" PRIu64 "], want [%" PRIu64 ", %" PRIu64 "]\n",
                hf_name, tm->shape[0], tm->shape[1], exp_out, exp_in);
        exit(1);
    }
    const bcq_st_entry *se = bcq_st_find(st, tm->key);
    if (!se) { fprintf(stderr, "p36: BCQ: missing key %s in safetensors\n", tm->key); exit(1); }
    uint64_t nbytes = 0;
    const uint8_t *ptr = bcq_st_ptr(st, se, &nbytes);
    uint32_t soff = tm->rotate ? bcq_find_signs_off(signs, n_signs, tm->signs_key, true) : 0u;
    int32_t id = p36_gpu_bcq_register_dense(ptr, nbytes, tm->codec_id,
                                            (uint32_t)exp_out, (uint32_t)exp_in,
                                            tm->hi_off_w, tm->sc_off_w, tm->lpr, soff, tm->rotate);
    if (id < 0) {
        fprintf(stderr, "p36: BCQ: GPU upload failed for %s\n", hf_name);
        exit(1);
    }
    return bcq_add_tensor_slot(rb, hf_name, p36_type, 2, exp_in, exp_out, 0, nbytes, id, false);
}

static p36_tensor *bcq_upload_merged_hc_down_inject(bcq_raw_builder *rb, const bcq_st_file *st,
                                                    const bcq_manifest *mf,
                                                    const char *down_name, const char *inj_name) {
    const bcq_tmeta *td = bcq_mf_find(mf, down_name);
    const bcq_tmeta *ti = bcq_mf_find(mf, inj_name);
    if (!td || !ti) {
        fprintf(stderr, "p36: BCQ: missing HC tensors %s / %s\n", down_name, inj_name);
        exit(1);
    }
    if (td->codec_id != 8u || ti->codec_id != 8u || td->rotate || ti->rotate ||
        td->shape[0] != P36_Q4_HC_LOW_RANK || ti->shape[0] != P36_Q4_HC ||
        td->shape[1] != P36_Q4_HC * P36_N_EMBD || ti->shape[1] != P36_Q4_HC * P36_N_EMBD) {
        fprintf(stderr, "p36: BCQ: unexpected HC down/inject layout for %s\n", down_name);
        exit(1);
    }
    const bcq_st_entry *sd = bcq_st_find(st, td->key);
    const bcq_st_entry *si = bcq_st_find(st, ti->key);
    if (!sd || !si) p36_die("BCQ: missing HC down/inject keys in trunk.safetensors");
    uint64_t bd = 0, bi = 0;
    const uint8_t *pd = bcq_st_ptr(st, sd, &bd);
    const uint8_t *pi = bcq_st_ptr(st, si, &bi);
    int32_t id = p36_gpu_bcq_register_dense_merged_q8r(
        pd, P36_Q4_HC_LOW_RANK, td->sc_off_w,
        pi, P36_Q4_HC, ti->sc_off_w,
        P36_Q4_HC * P36_N_EMBD);
    if (id < 0) p36_die("BCQ: GPU merged HC upload failed");
    return bcq_add_tensor_slot(rb, down_name, P36_TENSOR_BCQ_Q8R, 2,
                               P36_Q4_HC * P36_N_EMBD, P36_Q4_HC_LOW_RANK + P36_Q4_HC,
                               0, bd + bi, id, false);
}

/* Direct-key helpers for self-contained mtp.safetensors (unrotated q8r / raw F32 / raw F16) */
static p36_tensor *bcq_mtp_copy_f32(bcq_raw_builder *rb, const bcq_st_file *st,
                                    const char *key, uint64_t len) {
    const bcq_st_entry *se = bcq_st_find(st, key);
    if (!se) { fprintf(stderr, "p36: BCQ MTP: missing norm key %s\n", key); exit(1); }
    uint64_t nb = 0;
    const uint8_t *src = bcq_st_ptr(st, se, &nb);
    if (nb != len * sizeof(float)) {
        fprintf(stderr, "p36: BCQ MTP: bad size for %s: got %" PRIu64 ", want %" PRIu64 "\n",
                key, nb, len * sizeof(float));
        exit(1);
    }
    uint64_t off = (rb->used + 63u) & ~63ull;
    if (off + nb > rb->cap) {
        while (off + nb > rb->cap) rb->cap = rb->cap ? rb->cap * 2u : (8ull << 20);
        rb->buf = xrealloc(rb->buf, (size_t)rb->cap);
    }
    memcpy(rb->buf + off, src, (size_t)nb);
    rb->used = off + nb;
    return bcq_add_tensor_slot(rb, key, P36_TENSOR_F32, 1, len, 0, off, nb, -1, false);
}

static p36_tensor *bcq_mtp_upload_dense(bcq_raw_builder *rb, const bcq_st_file *st,
                                        const char *key, uint64_t exp_in, uint64_t exp_out,
                                        uint64_t *gpu_bytes) {
    const bcq_st_entry *se = bcq_st_find(st, key);
    if (!se) { fprintf(stderr, "p36: BCQ MTP: missing dense key %s\n", key); exit(1); }
    uint64_t nb = 0;
    const uint8_t *ptr = bcq_st_ptr(st, se, &nb);
    const uint64_t ng = (exp_in + 127u) / 128u;
    const uint64_t sc_words = (exp_out * ng + 1u) >> 1u;
    const uint64_t q8_cw = (exp_out * exp_in + 3u) >> 2u;
    const uint64_t q8_nb = ((q8_cw + sc_words + 15u) & ~15ull) * 4u;
    const uint64_t lo_cw = (exp_out * exp_in) >> 3u;
    const uint64_t hi_cw = (exp_out * exp_in) >> 4u;
    const uint64_t q6_nb = ((lo_cw + hi_cw + sc_words + 15u) & ~15ull) * 4u;
    const uint64_t nf_nb = ((lo_cw + sc_words + 15u) & ~15ull) * 4u;
    const uint32_t nl32 = (uint32_t)(exp_in / 32u);
    const uint32_t lpr32 = nl32 < 32u ? nl32 : 32u;
    uint32_t cid = 8u, hi_w = (uint32_t)q8_cw, sc_w = (uint32_t)q8_cw, lpr = 1u;
    uint32_t p36_type = P36_TENSOR_BCQ_Q8R;
    if (nb == q8_nb) {
        /* unrotated q8r (default) */
    } else if (nb == q6_nb) {
        cid = 7u; hi_w = (uint32_t)lo_cw; sc_w = (uint32_t)(lo_cw + hi_cw); lpr = lpr32;
        p36_type = P36_TENSOR_BCQ_Q6R;
    } else if (nb == nf_nb) {
        cid = 6u; hi_w = (uint32_t)lo_cw; sc_w = (uint32_t)lo_cw; lpr = lpr32;
        p36_type = P36_TENSOR_BCQ_NF4B;
    } else {
        fprintf(stderr, "p36: BCQ MTP: unexpected dense blob size for %s (%" PRIu64 " B; q8r=%" PRIu64 " q6r=%" PRIu64 " nf4b=%" PRIu64 ")\n",
                key, nb, q8_nb, q6_nb, nf_nb);
        exit(1);
    }
    int32_t id = p36_gpu_bcq_register_dense(ptr, nb, cid, (uint32_t)exp_out, (uint32_t)exp_in,
                                            hi_w, sc_w, lpr, 0u, false);
    if (id < 0) { fprintf(stderr, "p36: BCQ MTP: GPU upload failed for %s\n", key); exit(1); }
    if (gpu_bytes) *gpu_bytes += nb;
    return bcq_add_tensor_slot(rb, key, p36_type, 2, exp_in, exp_out, 0, nb, id, false);
}

static p36_tensor *bcq_mtp_upload_merged_hc(bcq_raw_builder *rb, const bcq_st_file *st,
                                            const char *down_key, const char *inj_key,
                                            uint64_t *gpu_bytes) {
    const bcq_st_entry *sd = bcq_st_find(st, down_key);
    const bcq_st_entry *si = bcq_st_find(st, inj_key);
    if (!sd || !si) p36_die("BCQ MTP: missing HC down/inject keys");
    uint64_t bd = 0, bi = 0;
    const uint8_t *pd = bcq_st_ptr(st, sd, &bd);
    const uint8_t *pi = bcq_st_ptr(st, si, &bi);
    uint32_t K = P36_Q4_HC * P36_N_EMBD;
    int32_t id = p36_gpu_bcq_register_dense_merged_q8r(
        pd, P36_Q4_HC_LOW_RANK, (P36_Q4_HC_LOW_RANK * K) >> 2u,
        pi, P36_Q4_HC, (P36_Q4_HC * K) >> 2u, K);
    if (id < 0) p36_die("BCQ MTP: GPU merged HC upload failed");
    if (gpu_bytes) *gpu_bytes += bd + bi;
    return bcq_add_tensor_slot(rb, down_key, P36_TENSOR_BCQ_Q8R, 2,
                               K, P36_Q4_HC_LOW_RANK + P36_Q4_HC, 0, bd + bi, id, false);
}
#endif

/* BCQ engines alive in this process.  More than one only in in-process stage tests: a second
 * range load then keeps the BCQ GPU registry of the first (no p36_gpu_bcq_reset). */
static uint32_t g_p36_bcq_live;

#ifndef P36_NO_GPU
/* Does the stage [lo, hi) own manifest tensor `name`?  layers.<il>.* by layer (the PLE tensors are
 * layers.1.ple.*), the output mixer and the LM head by the last stage, anything else by every stage. */
static bool bcq_name_in_stage(const char *name, uint32_t lo, uint32_t hi) {
    if (strncmp(name, "layers.", 7) == 0) {
        char *end = NULL;
        unsigned long il = strtoul(name + 7, &end, 10);
        if (end == name + 7 || *end != '.') return true;
        return il >= lo && il < hi;
    }
    if (strncmp(name, "hyper_connection_mixer.", 23) == 0 || strncmp(name, "lm_head", 7) == 0)
        return hi == P36_N_LAYER;
    return true;
}
#endif

/* Range load into a process that already holds another stage: put back the parts of g_p36_qwen4
 * this stage does not own. */
static void bcq_qwen4_merge_other(p36_qwen4_weights *q, const p36_qwen4_weights *keep,
                                  uint32_t lo, uint32_t hi) {
    for (uint32_t il = 0; il < P36_N_LAYER; il++)
        if (il < lo || il >= hi) q->layer[il] = keep->layer[il];
    if (!p36_qwen4_range_has(lo, hi, P36_Q4_PLE_LAYER)) {
        q->ple_model = keep->ple_model;
        q->ple_table = keep->ple_table;
        q->ple_key = keep->ple_key;
        q->ple_value = keep->ple_value;
        q->ple_conv1d = keep->ple_conv1d;
        q->ple_norm_key = keep->ple_norm_key;
        q->ple_norm_query = keep->ple_norm_query;
        q->ple_norm_conv = keep->ple_norm_conv;
        memcpy(q->ple_mult, keep->ple_mult, sizeof(q->ple_mult));
        memcpy(q->ple_offset, keep->ple_offset, sizeof(q->ple_offset));
        memcpy(q->ple_vocab, keep->ple_vocab, sizeof(q->ple_vocab));
        q->ple_eos_id = keep->ple_eos_id;       /* the PLE n-gram context cuts at this id */
        q->ple_image_id = keep->ple_image_id;
    }
    if (hi != P36_N_LAYER) {
        q->output_hc_norm = keep->output_hc_norm;
        q->output_hc_down = keep->output_hc_down;
        q->output_hc_up = keep->output_hc_up;
        q->layer[P36_N_LAYER] = keep->layer[P36_N_LAYER];
        q->mtp_bcq_ready = keep->mtp_bcq_ready;
        q->mtp_pre_fc_norm_emb = keep->mtp_pre_fc_norm_emb;
        q->mtp_pre_fc_norm_h = keep->mtp_pre_fc_norm_h;
        q->mtp_fc_emb = keep->mtp_fc_emb;
        q->mtp_fc_h = keep->mtp_fc_h;
        q->mtp_head_hc_norm = keep->mtp_head_hc_norm;
        q->mtp_head_hc_down = keep->mtp_head_hc_down;
        q->mtp_head_hc_up = keep->mtp_head_hc_up;
        q->mtp_layer = keep->mtp_layer;
    }
}

static bool bcq_rel_path_safe(const char *rel) {
    if (!rel || !rel[0] || rel[0] == '/' || rel[0] == '\\') return false;
    const char *p = rel;
    while (*p) {
        if (p[0] == '.' && p[1] == '.' && (p[2] == '\0' || p[2] == '/' || p[2] == '\\'))
            return false;
        while (*p && *p != '/' && *p != '\\') p++;
        while (*p == '/' || *p == '\\') p++;
    }
    return true;
}

/* Auto-detect and load an optional BCQ-shipped chat template (explicitly logged).
 * Precedence: explicit --chat-template FILE (already loaded in e->chat_template) >
 * explicit opt-out (--chat-template off|none|default|false|0, P36_CHAT_TEMPLATE=off,
 * or --no-jinja) > bcq.json "chat_template" / <dir>/chat_template.jinja > built-in. */
static void bcq_load_chat_template(p36_engine *e, const p36_engine_options *opt,
                                   const bcq_manifest *mf, const char *dir) {
    if (e->chat_template) return;

    const char *tmpl_opt = opt ? opt->chat_template : NULL;
    if (!tmpl_opt || !tmpl_opt[0]) tmpl_opt = getenv("P36_CHAT_TEMPLATE");
    const bool disabled = (opt && opt->disable_model_template) ||
                          p36_chat_template_is_off(tmpl_opt);

    const char *rel = "chat_template.jinja";
    bool declared = false;
    if (mf && mf->chat_template_declared && mf->chat_template_file[0]) {
        if (!bcq_rel_path_safe(mf->chat_template_file)) {
            fprintf(stderr, "p36: BCQ chat template path '%s' in bcq.json rejected; using built-in renderer\n",
                    mf->chat_template_file);
            return;
        }
        rel = mf->chat_template_file;
        declared = true;
    }

    size_t plen = strlen(dir) + strlen(rel) + 4;
    char *tpath = xmalloc(plen);
    snprintf(tpath, plen, "%s/%s", dir, rel);
    size_t tlen = 0;
    char *ttxt = bcq_read_file(tpath, &tlen);
    if (!ttxt || tlen == 0) {
        free(ttxt);
        if (declared && !disabled) {
            fprintf(stderr, "p36: BCQ chat template %s declared in bcq.json not found; using built-in renderer\n",
                    tpath);
        }
        free(tpath);
        return;
    }
    if (disabled) {
        fprintf(stderr, "p36: chat template: disabled (skipping %s; using built-in renderer)\n", tpath);
        free(ttxt);
        free(tpath);
        return;
    }
    char err[256] = {0};
    if (p36_jinja_validate(ttxt, err, sizeof(err))) {
        e->chat_template = ttxt;
        fprintf(stderr, "p36: chat template: %s (BCQ auto-detected; --chat-template off to disable)\n", tpath);
    } else {
        fprintf(stderr, "p36: BCQ chat template %s not usable (%s); using built-in renderer\n",
                tpath, err[0] ? err : "validation failed");
        free(ttxt);
    }
    free(tpath);
}

static bool p36_bcq_engine_load_inkling2(p36_engine *e, const p36_engine_options *opt,
                                         bcq_manifest *mf, const char *dir, double t0,
                                         bcq_load_prof_acc *lp) {
    const bool lp_on = lp && lp->total_t0 != 0;
    uint64_t lp_sub = lp_on ? p36_load_prof_now_ns() : 0;
    if (mf->n_layers != P36_SHAPE_INKLING2_MINI.n_layer || !mf->has_cb) {
        fprintf(stderr, "p36: BCQ Inkling2: invalid n_layers=%u or missing codebooks\n", mf->n_layers);
        return false;
    }
    for (uint32_t i = 0; i < mf->n_tensors; i++) {
        const bcq_tmeta *tm = &mf->tensors[i];
        if (strcmp(tm->codec, "raw") == 0 || strcmp(tm->codec, "bf16_u16") == 0) continue;
        if (tm->codec_id != 6u && tm->codec_id != 7u && tm->codec_id != 8u) {
            fprintf(stderr, "p36: BCQ Inkling2: unknown dense codec '%s' (id=%u) on %s\n",
                    tm->codec, tm->codec_id, tm->name);
            return false;
        }
    }

    g_p36_shape = P36_SHAPE_INKLING2_MINI;
    e->variant = P36_VARIANT_INKLING2_LOOP;
    e->model.is_bcq = true;
    e->model.fd = -1;
    e->model.bcq_head_fd = -1;
    e->model.bcq_dir = p36_strdup(dir);
    e->model.version = (uint32_t)mf->format_version;
    e->model.owned = true;
    {
        const char *base = strrchr(dir, '/');
        e->model.bcq_model_name = p36_strdup(base && base[1] ? base + 1 : dir);
    }

    /* Optional generation_config.json */
    int gen_eos_id = 200006;
    {
        size_t dlen = strlen(dir);
        char *gpath = xmalloc(dlen + 32);
        snprintf(gpath, dlen + 32, "%s/generation_config.json", dir);
        size_t glen = 0;
        char *gtxt = bcq_read_file(gpath, &glen);
        free(gpath);
        if (gtxt) {
            bcq_jcur c = { gtxt, gtxt + glen };
            char *kbuf = NULL; size_t kcap = 0, klen = 0;
            if (bcq_j_eat(&c, '{') && !bcq_j_eat(&c, '}')) {
                for (;;) {
                    if (!bcq_j_str_buf(&c, &kbuf, &kcap, &klen) || !bcq_j_eat(&c, ':')) break;
                    if (strcmp(kbuf, "eos_token_id") == 0) {
                        bcq_j_ws(&c);
                        int64_t iv = -1;
                        if (c.p < c.end && *c.p == '[') {
                            if (bcq_j_eat(&c, '[') && bcq_j_i64(&c, &iv)) gen_eos_id = (int)iv;
                            while (c.p < c.end && *c.p != ']') c.p++;
                            bcq_j_eat(&c, ']');
                        } else if (bcq_j_i64(&c, &iv)) {
                            gen_eos_id = (int)iv;
                        }
                    } else if (strcmp(kbuf, "temperature") == 0) {
                        double v = 0; if (bcq_j_f64(&c, &v)) { e->sampling_temp = (float)v; e->sampling_temp_set = true; }
                    } else if (strcmp(kbuf, "top_k") == 0) {
                        int64_t v = 0; if (bcq_j_i64(&c, &v)) { e->sampling_top_k = (int)v; e->sampling_top_k_set = true; }
                    } else if (strcmp(kbuf, "top_p") == 0) {
                        double v = 0; if (bcq_j_f64(&c, &v)) { e->sampling_top_p = (float)v; e->sampling_top_p_set = true; }
                    } else {
                        if (!bcq_j_skip(&c)) break;
                    }
                    if (!bcq_j_eat(&c, ',')) break;
                }
            }
            free(kbuf); free(gtxt);
        }
    }

    /* Optional chat_template.jinja (or bcq.json "chat_template") */
    bcq_load_chat_template(e, opt, mf, dir);

    if (!p36_bcq_vocab_load(&e->vocab, dir, gen_eos_id)) return false;
    if (lp_on) lp->vocab_ns += p36_load_prof_now_ns() - lp_sub;

    size_t dlen = strlen(dir);
    char *trunk_path = xmalloc(dlen + 32);
    char *head_path = xmalloc(dlen + 32);
    snprintf(trunk_path, dlen + 32, "%s/trunk.safetensors", dir);
    snprintf(head_path, dlen + 32, "%s/head.safetensors", dir);
    bcq_st_file trunk_st, head_st;
    memset(&head_st, 0, sizeof(head_st));
    head_st.fd = -1;
    if (lp_on) lp_sub = p36_load_prof_now_ns();
    if (!bcq_st_open(&trunk_st, trunk_path) || !bcq_st_open(&head_st, head_path)) {
        fprintf(stderr, "p36: BCQ Inkling2: cannot open trunk/head safetensors in %s\n", dir);
        bcq_st_close(&trunk_st, false);
        bcq_st_close(&head_st, false);
        free(trunk_path); free(head_path);
        return false;
    }
    if (lp_on) {
        lp->shard_ns += p36_load_prof_now_ns() - lp_sub;
        lp->shard_bytes += trunk_st.file_size + head_st.file_size;
    }
    free(trunk_path); free(head_path);

    /* Populate Inkling-2-Mini hparams & weights */
    p36_inkling2_hparams *hp = xcalloc(1, sizeof(*hp));
    p36_inkling2_weights *iw = xcalloc(1, sizeof(*iw));
    e->ink_hparams = hp;
    e->ink_weights = iw;

    hp->n_phys_layer = 24u;
    hp->n_logical_layer = 48u;
    hp->n_embd = 2304u;
    hp->n_head = 24u;
    hp->n_head_kv = 8u;
    hp->n_head_dim = 128u;
    hp->n_expert = 128u;
    hp->n_expert_used = 8u;
    hp->n_ff_exp = 1152u;
    hp->n_vocab_padded = 201024u;
    hp->n_vocab_unpadded = 200058u;
    hp->n_swa = 1024u;
    hp->n_relative = 16u;
    hp->n_relative_extent = 1024u;
    hp->n_conv = 4u;
    hp->attn_res_block_size = 6u;
    hp->loop_start = 6u;
    hp->loop_end = 18u;
    hp->loop_count = 3u;
    hp->loop_gate_rank = 64u;
    hp->rms_eps = 1.0e-6f;
    hp->qk_clip = 22.6274166f;
    hp->rel_clip = 8.0f;
    hp->log_scale_floor = 8192.0f;
    hp->log_scale_alpha = 0.1f;
    hp->situ_beta = 4.0f;
    hp->situ_linear_beta = 25.0f;
    hp->expert_weights_scale = 8.0f;
    hp->final_logit_softcapping = 30.0f;
    for (uint32_t ip = 0; ip < 24u; ip++) hp->is_swa[ip] = ((ip % 6u) != 5u);

    /* Raw host arena (~192 MiB: norms + conv + rel_bias + routers + 12 F32 loop controllers) */
    bcq_raw_builder rb;
    memset(&rb, 0, sizeof(rb));
    rb.cap = 220u << 20;
    rb.buf = xcalloc(1, (size_t)rb.cap);
    rb.cap_tensors = 1536u;
    rb.tensors = xcalloc(rb.cap_tensors, sizeof(*rb.tensors));

    e->model.bcq_head_fd = head_st.fd;
    e->model.bcq_head_map = head_st.map;
    e->model.bcq_head_size = head_st.file_size;

    /* Host-mmap'd BF16 embed_tokens */
    {
        const bcq_tmeta *tm = bcq_mf_find(mf, "embed_tokens.weight");
        const bcq_st_entry *se = tm ? bcq_st_find(&head_st, tm->key) : NULL;
        if (!tm || !se) p36_die("BCQ Inkling2: missing embed_tokens.weight in head.safetensors");
        uint64_t abs_off = head_st.data_base + se->off_start;
        uint64_t nbytes = se->off_end - se->off_start;
        iw->token_embd = bcq_add_tensor_slot(&rb, "token_embd.weight", P36_TENSOR_BF16,
                                             2, hp->n_embd, hp->n_vocab_padded, abs_off, nbytes, -1, true);
#ifdef MADV_RANDOM
        madvise((void *)(head_st.map + abs_off), (size_t)nbytes, MADV_RANDOM);
#endif
    }

    /* Global raw F32 tensors */
    if (lp_on) lp_sub = p36_load_prof_now_ns();
    iw->token_embd_norm   = bcq_copy_raw_tensor(&rb, &trunk_st, mf, "embed_tokens.embed_norm.weight", P36_TENSOR_F32, 1, hp->n_embd, 0, 0);
    iw->output_norm       = bcq_copy_raw_tensor(&rb, &trunk_st, mf, "norm.weight", P36_TENSOR_F32, 1, hp->n_embd, 0, 0);
    iw->output_res_query  = bcq_copy_raw_tensor(&rb, &trunk_st, mf, "final_input.query", P36_TENSOR_F32, 1, hp->n_embd, 0, 0);
    iw->loop_res_query    = bcq_copy_raw_tensor(&rb, &trunk_st, mf, "loop_res_query", P36_TENSOR_F32, 2, hp->n_embd, 24u, 0);
    iw->loop_kv_res_query = bcq_copy_raw_tensor(&rb, &trunk_st, mf, "loop_kv_res_query", P36_TENSOR_F32, 2, hp->n_embd, 24u, 0);

    const uint32_t D = hp->n_embd;
    const uint32_t KV = hp->n_head_kv * hp->n_head_dim;
    for (uint32_t ip = 0; ip < hp->n_phys_layer; ip++) {
        p36_inkling2_layer_weights *l = &iw->layer[ip];
        char nm[160];
        if (hp->is_swa[ip]) {
            snprintf(nm, sizeof(nm), "layers.%u.input_layernorm.weight", ip);
            l->attn_norm = bcq_copy_raw_tensor(&rb, &trunk_st, mf, nm, P36_TENSOR_F32, 1, D, 0, 0);
        } else {
            snprintf(nm, sizeof(nm), "layers.%u.q_input_layernorm.weight", ip);
            l->attn_q_inp_norm = bcq_copy_raw_tensor(&rb, &trunk_st, mf, nm, P36_TENSOR_F32, 1, D, 0, 0);
            snprintf(nm, sizeof(nm), "layers.%u.k_input_layernorm.weight", ip);
            l->attn_k_inp_norm = bcq_copy_raw_tensor(&rb, &trunk_st, mf, nm, P36_TENSOR_F32, 1, D, 0, 0);
            snprintf(nm, sizeof(nm), "layers.%u.v_input_layernorm.weight", ip);
            l->attn_v_inp_norm = bcq_copy_raw_tensor(&rb, &trunk_st, mf, nm, P36_TENSOR_F32, 1, D, 0, 0);
            snprintf(nm, sizeof(nm), "layers.%u.self_attn.k_proj.sconv.weight_proj.weight", ip);
            l->attn_k_conv_proj = bcq_copy_raw_tensor(&rb, &trunk_st, mf, nm, P36_TENSOR_F32, 2, D, hp->n_conv * hp->n_head_kv, 0);
            snprintf(nm, sizeof(nm), "layers.%u.self_attn.v_proj.sconv.weight_proj.weight", ip);
            l->attn_v_conv_proj = bcq_copy_raw_tensor(&rb, &trunk_st, mf, nm, P36_TENSOR_F32, 2, D, hp->n_conv * hp->n_head_kv, 0);
        }
        snprintf(nm, sizeof(nm), "layers.%u.self_attn.q_proj.norm.scale", ip);
        l->attn_q_clip = bcq_copy_raw_tensor(&rb, &trunk_st, mf, nm, P36_TENSOR_F32, 2, hp->n_head_dim, hp->n_head, 0);
        snprintf(nm, sizeof(nm), "layers.%u.self_attn.relative_position_bias.norm.scale", ip);
        l->attn_rel_clip = bcq_copy_raw_tensor(&rb, &trunk_st, mf, nm, P36_TENSOR_F32, 2, hp->n_relative, hp->n_head, 0);
        snprintf(nm, sizeof(nm), "layers.%u.self_attn.relative_position_bias.proj", ip);
        l->attn_rel_bias = bcq_copy_raw_tensor(&rb, &trunk_st, mf, nm, P36_TENSOR_F32, 2, hp->n_relative, hp->n_relative_extent, 0);
        snprintf(nm, sizeof(nm), "layers.%u.self_attn.sink_proj.weight", ip);
        l->attn_sink_proj = bcq_copy_raw_tensor(&rb, &trunk_st, mf, nm, P36_TENSOR_F32, 2, D, hp->n_head, 0);
        snprintf(nm, sizeof(nm), "layers.%u.self_attn.k_proj.sconv.conv1d.weight", ip);
        l->attn_k_conv = bcq_copy_raw_tensor(&rb, &trunk_st, mf, nm, P36_TENSOR_F32, 2, hp->n_conv, KV, 0);
        snprintf(nm, sizeof(nm), "layers.%u.self_attn.v_proj.sconv.conv1d.weight", ip);
        l->attn_v_conv = bcq_copy_raw_tensor(&rb, &trunk_st, mf, nm, P36_TENSOR_F32, 2, hp->n_conv, KV, 0);
        snprintf(nm, sizeof(nm), "layers.%u.post_attention_convolution.conv1d.weight", ip);
        l->attn_post_conv = bcq_copy_raw_tensor(&rb, &trunk_st, mf, nm, P36_TENSOR_F32, 2, hp->n_conv, D, 0);
        snprintf(nm, sizeof(nm), "layers.%u.post_mlp_convolution.conv1d.weight", ip);
        l->ffn_post_conv = bcq_copy_raw_tensor(&rb, &trunk_st, mf, nm, P36_TENSOR_F32, 2, hp->n_conv, D, 0);
        if (ip > 0u) {
            snprintf(nm, sizeof(nm), "layers.%u.attention_input.query", ip);
            l->attn_res_query = bcq_copy_raw_tensor(&rb, &trunk_st, mf, nm, P36_TENSOR_F32,
                                                    hp->is_swa[ip] ? 1 : 2, D, hp->is_swa[ip] ? 0 : 3u, 0);
        }
        snprintf(nm, sizeof(nm), "layers.%u.mlp_input.query", ip);
        l->ffn_res_query = bcq_copy_raw_tensor(&rb, &trunk_st, mf, nm, P36_TENSOR_F32, 1, D, 0, 0);
        snprintf(nm, sizeof(nm), "layers.%u.post_attention_layernorm.weight", ip);
        l->ffn_norm = bcq_copy_raw_tensor(&rb, &trunk_st, mf, nm, P36_TENSOR_F32, 1, D, 0, 0);
        snprintf(nm, sizeof(nm), "layers.%u.mlp.gate.weight", ip);
        l->ffn_gate_inp = bcq_copy_raw_tensor(&rb, &trunk_st, mf, nm, P36_TENSOR_F32, 2, D, hp->n_expert, 0);
        snprintf(nm, sizeof(nm), "layers.%u.mlp.gate.e_score_correction_bias", ip);
        l->exp_probs_b = bcq_copy_raw_tensor(&rb, &trunk_st, mf, nm, P36_TENSOR_F32, 1, hp->n_expert, 0, 0);

        if (ip >= hp->loop_start && ip < hp->loop_end) {
            static const char *const mg[4] = { "q", "k", "v", "mlp" };
            for (int k = 0; k < 4; k++) {
                snprintf(nm, sizeof(nm), "layers.%u.%s_message_gate.down_proj.weight", ip, mg[k]);
                l->loop_down[k] = bcq_copy_raw_tensor(&rb, &trunk_st, mf, nm, P36_TENSOR_F32, 2, 2u * D, hp->loop_gate_rank, 0);
                snprintf(nm, sizeof(nm), "layers.%u.%s_message_gate.forget_gate_proj.weight", ip, mg[k]);
                l->loop_forget[k] = bcq_copy_raw_tensor(&rb, &trunk_st, mf, nm, P36_TENSOR_F32, 2, hp->loop_gate_rank, D, 0);
                snprintf(nm, sizeof(nm), "layers.%u.%s_message_gate.message_gate_proj.weight", ip, mg[k]);
                l->loop_gain[k] = bcq_copy_raw_tensor(&rb, &trunk_st, mf, nm, P36_TENSOR_F32, 2, hp->loop_gate_rank, D, 0);
            }
        }
    }

    e->model.bcq_raw_arena = rb.buf;
    e->model.bcq_raw_size = rb.used;
    e->model.map = rb.buf;
    e->model.size = rb.used;
    e->model.file_size = rb.used;
    if (lp_on) {
        lp->host_ns += p36_load_prof_now_ns() - lp_sub;
        lp->host_bytes += rb.used;
    }

    uint64_t total_gpu_bytes = 0;
#ifndef P36_NO_GPU
    if (p36_backend_uses_graph(opt->backend)) {
        const uint32_t Q = hp->n_head * hp->n_head_dim;
        if (!p36_gpu_init()) {
            bcq_st_close(&trunk_st, false);
            return false;
        }
        if (lp_on) lp_sub = p36_load_prof_now_ns();
        p36_gpu_bcq_reset();

        uint32_t n_signs = 0;
        uint64_t signs_words_total = 0;
        for (uint32_t i = 0; i < trunk_st.n_entries; i++) {
            if (strncmp(trunk_st.entries[i].name, "signs__", 7) == 0) {
                n_signs++;
                signs_words_total += (trunk_st.entries[i].off_end - trunk_st.entries[i].off_start) / 4u;
            }
        }
        const bcq_tmeta *cold_tm = mf->has_hb ? bcq_mf_find(mf, "lm_head_cold.weight") : NULL;
        const bcq_st_entry *cold_signs_se = (cold_tm && cold_tm->rotate && cold_tm->signs_key[0])
                                          ? bcq_st_find(&head_st, cold_tm->signs_key) : NULL;
        if (cold_signs_se) {
            n_signs++;
            signs_words_total += (cold_signs_se->off_end - cold_signs_se->off_start) / 4u;
        }

        uint64_t plan_cap = 2048u;
        uint64_t *plan = xmalloc((size_t)plan_cap * sizeof(uint64_t));
        uint32_t plan_n = 0;
        plan[plan_n++] = P36_BCQ_CB_WORDS * sizeof(uint32_t);
        plan[plan_n++] = P36_BCQ_CB_WORDS * sizeof(uint32_t);
        if (signs_words_total) plan[plan_n++] = signs_words_total * sizeof(uint32_t);
        for (uint32_t i = 0; i < mf->n_tensors; i++) {
            const bcq_tmeta *tm = &mf->tensors[i];
            if (strcmp(tm->codec, "raw") == 0 || strcmp(tm->codec, "bf16_u16") == 0) continue;
            const bcq_st_file *sf = strcmp(tm->file, "head.safetensors") == 0 ? &head_st : &trunk_st;
            const bcq_st_entry *se = bcq_st_find(sf, tm->key);
            if (se && plan_n < plan_cap) plan[plan_n++] = se->off_end - se->off_start;
        }
        if (mf->has_hb) {
            const bcq_st_entry *sp = bcq_st_find(&head_st, mf->hb_perm_key);
            if (sp && plan_n < plan_cap) plan[plan_n++] = sp->off_end - sp->off_start;
        }
        for (uint32_t il = 0; il < hp->n_phys_layer; il++) {
            const bcq_lmeta *lm = &mf->layers[il];
            if (lm->blob_bytes && plan_n + 2u <= plan_cap) {
                plan[plan_n++] = lm->blob_bytes;
                plan[plan_n++] = hp->n_expert * 8u * sizeof(uint32_t);
            }
        }
        for (uint32_t i = 0; i < plan_n; i++) total_gpu_bytes += plan[i];
        if (!p36_gpu_bcq_arena_plan(plan, plan_n)) {
            free(plan); bcq_st_close(&trunk_st, false); return false;
        }
        free(plan);
        if (lp_on) {
            lp->vk_ns += p36_load_prof_now_ns() - lp_sub;
            lp_sub = p36_load_prof_now_ns();
        }

        uint32_t cb_gu[P36_BCQ_CB_WORDS] = {0}, cb_dn[P36_BCQ_CB_WORDS] = {0};
        for (int i = 0; i < 16; i++) {
            uint16_t h16 = p36_f32_to_f16((float)mf->nf4[i]);
            cb_gu[i] = (uint32_t)h16;
            cb_dn[i] = (uint32_t)h16;
            cb_gu[32 + i] = (uint32_t)p36_f32_to_f16((float)mf->cb_gu_pv2[i][0]) |
                            ((uint32_t)p36_f32_to_f16((float)mf->cb_gu_pv2[i][1]) << 16);
            cb_dn[32 + i] = (uint32_t)p36_f32_to_f16((float)mf->cb_dn_pv2[i][0]) |
                            ((uint32_t)p36_f32_to_f16((float)mf->cb_dn_pv2[i][1]) << 16);
        }
        for (int i = 0; i < 32; i++) {
            cb_gu[64 + i] = (uint32_t)p36_f32_to_f16((float)mf->cb_gu_pv25[i][0]) |
                            ((uint32_t)p36_f32_to_f16((float)mf->cb_gu_pv25[i][1]) << 16);
            cb_dn[64 + i] = (uint32_t)p36_f32_to_f16((float)mf->cb_dn_pv25[i][0]) |
                            ((uint32_t)p36_f32_to_f16((float)mf->cb_dn_pv25[i][1]) << 16);
        }
        for (int i = 0; i < 64; i++) {
            cb_gu[128 + i] = (uint32_t)p36_f32_to_f16((float)mf->cb_gu_pv3[i][0]) |
                             ((uint32_t)p36_f32_to_f16((float)mf->cb_gu_pv3[i][1]) << 16);
            cb_dn[128 + i] = (uint32_t)p36_f32_to_f16((float)mf->cb_dn_pv3[i][0]) |
                             ((uint32_t)p36_f32_to_f16((float)mf->cb_dn_pv3[i][1]) << 16);
        }
        if (!p36_gpu_bcq_set_codebooks(cb_gu, cb_dn)) {
            bcq_st_close(&trunk_st, false); return false;
        }
        if (lp_on) {
            lp->vk_ns += p36_load_prof_now_ns() - lp_sub;
            lp->vk_bytes += P36_BCQ_CB_WORDS * 2u * sizeof(uint32_t);
            lp_sub = p36_load_prof_now_ns();
        }

        bcq_sign_entry *sign_tab = xcalloc(n_signs ? n_signs : 1u, sizeof(*sign_tab));
        uint32_t *signs_packed = signs_words_total ? xmalloc((size_t)signs_words_total * sizeof(uint32_t)) : NULL;
        uint32_t si_idx = 0, s_off = 0;
        for (uint32_t i = 0; i < trunk_st.n_entries; i++) {
            const bcq_st_entry *se = &trunk_st.entries[i];
            if (strncmp(se->name, "signs__", 7) != 0) continue;
            uint64_t sb = 0;
            const uint8_t *sp = bcq_st_ptr(&trunk_st, se, &sb);
            uint32_t nw = (uint32_t)(sb / 4u);
            snprintf(sign_tab[si_idx].key, sizeof(sign_tab[si_idx].key), "%s", se->name);
            sign_tab[si_idx].word_off = s_off;
            memcpy(signs_packed + s_off, sp, (size_t)sb);
            s_off += nw;
            si_idx++;
        }
        if (cold_signs_se) {
            uint64_t sb = 0;
            const uint8_t *sp = bcq_st_ptr(&head_st, cold_signs_se, &sb);
            uint32_t nw = (uint32_t)(sb / 4u);
            snprintf(sign_tab[si_idx].key, sizeof(sign_tab[si_idx].key), "%s", cold_signs_se->name);
            sign_tab[si_idx].word_off = s_off;
            memcpy(signs_packed + s_off, sp, (size_t)sb);
            s_off += nw;
            si_idx++;
        }
        if (signs_packed) {
            if (lp_on) {
                lp->host_ns += p36_load_prof_now_ns() - lp_sub;
                lp->host_bytes += (uint64_t)s_off * sizeof(uint32_t);
                lp_sub = p36_load_prof_now_ns();
            }
            bool sok = p36_gpu_bcq_set_signs(signs_packed, s_off) != 0;
            free(signs_packed);
            if (!sok) { free(sign_tab); bcq_st_close(&trunk_st, false); return false; }
            if (lp_on) {
                lp->vk_ns += p36_load_prof_now_ns() - lp_sub;
                lp->vk_bytes += (uint64_t)s_off * sizeof(uint32_t);
                lp_sub = p36_load_prof_now_ns();
            }
        } else if (lp_on) {
            lp->host_ns += p36_load_prof_now_ns() - lp_sub;
            lp_sub = p36_load_prof_now_ns();
        }

        for (uint32_t ip = 0; ip < hp->n_phys_layer; ip++) {
            p36_inkling2_layer_weights *l = &iw->layer[ip];
            char nm[160];
            snprintf(nm, sizeof(nm), "layers.%u.self_attn.q_proj.linear.weight", ip);
            l->attn_q = bcq_upload_dense_tensor(&rb, &trunk_st, mf, nm, sign_tab, n_signs, D, Q);
            snprintf(nm, sizeof(nm), "layers.%u.self_attn.k_proj.linear.weight", ip);
            l->attn_k = bcq_upload_dense_tensor(&rb, &trunk_st, mf, nm, sign_tab, n_signs, D, KV);
            snprintf(nm, sizeof(nm), "layers.%u.self_attn.v_proj.linear.weight", ip);
            l->attn_v = bcq_upload_dense_tensor(&rb, &trunk_st, mf, nm, sign_tab, n_signs, D, KV);
            snprintf(nm, sizeof(nm), "layers.%u.self_attn.relative_position_bias.linear.weight", ip);
            l->attn_rel = bcq_upload_dense_tensor(&rb, &trunk_st, mf, nm, sign_tab, n_signs, D, hp->n_head * hp->n_relative);
            snprintf(nm, sizeof(nm), "layers.%u.self_attn.o_proj.gate_proj.weight", ip);
            l->attn_gate = bcq_upload_dense_tensor(&rb, &trunk_st, mf, nm, sign_tab, n_signs, D, Q);
            snprintf(nm, sizeof(nm), "layers.%u.self_attn.o_proj.linear.weight", ip);
            l->attn_output = bcq_upload_dense_tensor(&rb, &trunk_st, mf, nm, sign_tab, n_signs, Q, D);
        }

        /* lm_head (full q8r or bucketed hot q8r + cold nf4b) */
        if (mf->has_hb) {
            const bcq_st_entry *sp = bcq_st_find(&head_st, mf->hb_perm_key);
            if (!sp || !cold_tm) p36_die("BCQ Inkling2: head_bucket missing perm or lm_head_cold");
            iw->output = bcq_upload_dense_tensor(&rb, &head_st, mf, "lm_head.weight", sign_tab, n_signs, D, mf->hb_n_hot);
            uint64_t pbytes = 0;
            const uint32_t *perm = (const uint32_t *)bcq_st_ptr(&head_st, sp, &pbytes);
            if (pbytes != (uint64_t)hp->n_vocab_padded * sizeof(uint32_t))
                p36_die("BCQ Inkling2: head_bucket perm length != vocab_padded");
            const bcq_st_entry *sc = bcq_st_find(&head_st, cold_tm->key);
            if (!sc) p36_die("BCQ Inkling2: head_bucket missing lm_head_cold blob");
            uint64_t cbytes = 0;
            const uint8_t *cdata = bcq_st_ptr(&head_st, sc, &cbytes);
            uint32_t cold_soff = cold_tm->rotate ? bcq_find_signs_off(sign_tab, n_signs, cold_tm->signs_key, true) : 0u;
            int32_t cold_id = p36_gpu_bcq_register_dense(cdata, cbytes, cold_tm->codec_id,
                                                         cold_tm->shape[0], cold_tm->shape[1],
                                                         cold_tm->hi_off_w, cold_tm->sc_off_w,
                                                         cold_tm->lpr, cold_soff, cold_tm->rotate);
            if (cold_id < 0 || !p36_gpu_bcq_register_head_bucket(iw->output->bcq_id, cold_id, perm, hp->n_vocab_padded))
                p36_die("BCQ Inkling2: head_bucket registration failed");
            iw->output->dim[1] = hp->n_vocab_padded;
            iw->output->elements = (uint64_t)D * hp->n_vocab_padded;
            fprintf(stderr, "p36: BCQ Inkling2 bucketed lm_head: %u hot (q8r) + %u cold (nf4b)\n",
                    mf->hb_n_hot, hp->n_vocab_padded - mf->hb_n_hot);
        } else {
            iw->output = bcq_upload_dense_tensor(&rb, &head_st, mf, "lm_head.weight", sign_tab, n_signs, D, hp->n_vocab_padded);
        }
        if (lp_on) {
            lp->vk_ns += p36_load_prof_now_ns() - lp_sub;
            lp_sub = p36_load_prof_now_ns();
        }

        bcq_st_close(&trunk_st, true);
        if (lp_on) lp->shard_ns += p36_load_prof_now_ns() - lp_sub;

        char *epath = xmalloc(dlen + 64);
        for (uint32_t ip = 0; ip < hp->n_phys_layer; ip++) {
            const bcq_lmeta *lm = &mf->layers[ip];
            snprintf(epath, dlen + 64, "%s/%s", dir, lm->experts_file);
            bcq_st_file est;
            if (lp_on) lp_sub = p36_load_prof_now_ns();
            if (!bcq_st_open(&est, epath)) {
                fprintf(stderr, "p36: BCQ Inkling2: cannot open %s\n", epath);
                free(epath); free(sign_tab); return false;
            }
            const bcq_st_entry *sb = bcq_st_find(&est, "blob");
            const bcq_st_entry *se = bcq_st_find(&est, "expert_table");
            if (!sb || !se) {
                bcq_st_close(&est, true); free(epath); free(sign_tab); return false;
            }
            uint64_t bbytes = 0, ebytes = 0;
            const uint8_t *bptr = bcq_st_ptr(&est, sb, &bbytes);
            const uint32_t *eptr = (const uint32_t *)bcq_st_ptr(&est, se, &ebytes);
            if (ebytes != hp->n_expert * 8u * sizeof(uint32_t)) {
                fprintf(stderr, "p36: BCQ Inkling2: bad expert_table size in %s\n", epath);
                bcq_st_close(&est, true); free(epath); free(sign_tab); return false;
            }
            uint64_t gu_bytes = 0, dn_bytes = 0;
            for (uint32_t ex = 0; ex < hp->n_expert; ex++) {
                const uint64_t gu_w = eptr[ex * 8u + 1u];
                const uint64_t dn_w = eptr[ex * 8u + 5u];
                const uint64_t nx_w = (ex + 1u < hp->n_expert) ? eptr[(ex + 1u) * 8u + 1u] : (bbytes >> 2u);
                gu_bytes += (dn_w - gu_w) * 4u;
                dn_bytes += (nx_w - dn_w) * 4u;
                uint32_t c_gu = eptr[ex * 8u + 0u] & 0xffu;
                uint32_t c_dn = eptr[ex * 8u + 4u] & 0xffu;
                /* 2=pv2, 3=pv25, 4=pv3, 6=nf4b, 7=q6r */
                if (((c_gu < 2u || c_gu > 4u) && c_gu != 6u && c_gu != 7u) ||
                    ((c_dn < 2u || c_dn > 4u) && c_dn != 6u && c_dn != 7u)) {
                    fprintf(stderr, "p36: BCQ Inkling2: unknown expert codec in layer %u expert %u (gu=%u dn=%u)\n",
                            ip, ex, c_gu, c_dn);
                    bcq_st_close(&est, true); free(epath); free(sign_tab); return false;
                }
            }
            uint32_t gu_soff = lm->gu_rot ? bcq_find_signs_off(sign_tab, n_signs, lm->gu_signs_key, true) : 0u;
            uint32_t dn_soff = lm->dn_rot ? bcq_find_signs_off(sign_tab, n_signs, lm->dn_signs_key, true) : 0u;
            if (lp_on) {
                lp->shard_ns += p36_load_prof_now_ns() - lp_sub;
                lp->shard_bytes += est.file_size;
                lp_sub = p36_load_prof_now_ns();
            }
            int rok = p36_gpu_bcq_register_moe_layer(ip, bptr, bbytes, eptr, hp->n_expert * 8u,
                                                     D, hp->n_ff_exp, gu_bytes, dn_bytes,
                                                     gu_soff, lm->gu_rot, dn_soff, lm->dn_rot);
            if (lp_on) {
                lp->vk_ns += p36_load_prof_now_ns() - lp_sub;
                lp_sub = p36_load_prof_now_ns();
            }
            bcq_st_close(&est, true);
            if (lp_on) lp->shard_ns += p36_load_prof_now_ns() - lp_sub;
            if (!rok) {
                fprintf(stderr, "p36: BCQ Inkling2: GPU upload failed for layer %u experts\n", ip);
                free(epath); free(sign_tab); return false;
            }
        }
        if (lp_on) lp->vk_bytes += total_gpu_bytes;
        free(epath);
        free(sign_tab);
    } else {
        bcq_st_close(&trunk_st, false);
    }
#else
    (void)t0;
    bcq_st_close(&trunk_st, false);
#endif

    for (uint32_t i = 0; i < head_st.n_entries; i++) free(head_st.entries[i].name);
    free(head_st.entries);

    e->weights.token_embd = iw->token_embd;
    e->weights.output = iw->output;
    e->weights.output_norm = iw->output_norm;
    e->model.tensors = rb.tensors;
    e->model.n_tensors = rb.n_tensors;
    e->routed_quant_bits = 4;
    e->expert_weights_scale = hp->expert_weights_scale;
    e->mtp_expert_weights_scale = hp->expert_weights_scale;

    if (lp_on) lp_sub = p36_load_prof_now_ns();
    if (!p36_inkling2_harmonic_init(e, opt)) return false;
    if (lp_on) lp->host_ns += p36_load_prof_now_ns() - lp_sub;

#ifndef P36_NO_GPU
    if (p36_backend_uses_graph(opt->backend)) {
        p36_gpu_set_quality(opt->quality);
        if (lp_on) lp_sub = p36_load_prof_now_ns();
        p36_gpu_set_dense_model(false);
        if (lp_on) lp->shaders_ns += p36_load_prof_now_ns() - lp_sub;
        p36_gpu_set_ssd_streaming(false);
        if (lp_on) lp_sub = p36_load_prof_now_ns();
        if (!p36_vulkan_set_model_spans(e)) return false;
        p36_vulkan_prewarm_weights(e);
        if (!p36_gpu_finish_model_cache()) return false;
        if (lp_on) {
            lp->vk_ns += p36_load_prof_now_ns() - lp_sub;
            lp->vk_bytes += e->model.bcq_raw_size;
        }
        fprintf(stderr, "p36: BCQ Inkling-2-Mini loaded: %s (%.2f GiB GPU weights + %.1f MiB raw arena in %.2fs)\n",
                e->model.bcq_model_name,
                (double)total_gpu_bytes / 1073741824.0,
                (double)e->model.bcq_raw_size / 1048576.0,
                p36_now_sec() - t0);
    }
#endif
    bcq_load_prof_finish(lp, total_gpu_bytes + e->model.bcq_raw_size);
    g_p36_bcq_live++;
    return true;
}


static bool p36_bcq_engine_load_muse_glimmer(p36_engine *e, const p36_engine_options *opt,
                                             bcq_manifest *mf, const char *dir, double t0,
                                             bcq_load_prof_acc *lp) {
    (void)lp;
    if (mf->n_layers != P36_SHAPE_MUSE_GLIMMER.n_layer || !mf->has_cb) {
        fprintf(stderr, "p36: BCQ MuseGlimmer: invalid n_layers=%u or missing codebooks\n", mf->n_layers);
        return false;
    }
    for (uint32_t i = 0; i < mf->n_tensors; i++) {
        const bcq_tmeta *tm = &mf->tensors[i];
        if (strcmp(tm->codec, "raw") == 0 || strcmp(tm->codec, "bf16_u16") == 0) continue;
        if (tm->codec_id != 4u && tm->codec_id != 6u && tm->codec_id != 7u && tm->codec_id != 8u) {
            fprintf(stderr, "p36: BCQ MuseGlimmer: unsupported dense codec '%s' (id=%u) on %s\n",
                    tm->codec, tm->codec_id, tm->name);
            return false;
        }
    }

#ifndef P36_NO_GPU
    if (opt->backend == P36_BACKEND_VULKAN && p36_gpu_cuda_selected()) {
        fprintf(stderr, "p36: Muse-Glimmer runs on CUDA only as a distributed stage: p36-stage --muse-glimmer --cuda\n");
        return false;
    }
#endif

    g_p36_shape = P36_SHAPE_MUSE_GLIMMER;
    e->variant = P36_VARIANT_MUSE_GLIMMER;
    e->routed_quant_bits = 4;   /* pv3/nf4b mix; 0 would make the KV disk cache refuse every save */
    e->model.is_bcq = true;
    e->model.fd = -1;
    e->model.bcq_head_fd = -1;
    e->model.bcq_dir = p36_strdup(dir);
    e->model.version = (uint32_t)mf->format_version;
    e->model.owned = true;
    {
        const char *base = strrchr(dir, '/');
        e->model.bcq_model_name = p36_strdup(base && base[1] ? base + 1 : dir);
    }

    int gen_eos_id = 200008; /* <|eot|> */
    /* The model's chat_template.jinja needs macros, which p36_jinja does not have. The built-in renderers write its
     * format (server_03a_muse_glimmer.inc, p36_chat_append_message); an explicit --chat-template is loaded elsewhere. */
    if (!p36_bcq_vocab_load(&e->vocab, dir, gen_eos_id)) return false;

    size_t dlen = strlen(dir);
    char *trunk_path = xmalloc(dlen + 64);
    char *head_path = xmalloc(dlen + 64);
    snprintf(trunk_path, dlen + 64, "%s/trunk.safetensors", dir);
    snprintf(head_path, dlen + 64, "%s/head.safetensors", dir);
    bcq_st_file trunk_st, head_st;
    memset(&head_st, 0, sizeof(head_st));
    head_st.fd = -1;
    if (!bcq_st_open(&trunk_st, trunk_path) || !bcq_st_open(&head_st, head_path)) {
        fprintf(stderr, "p36: BCQ MuseGlimmer: cannot open trunk/head safetensors in %s\n", dir);
        bcq_st_close(&trunk_st, false);
        bcq_st_close(&head_st, false);
        free(trunk_path); free(head_path);
        return false;
    }
    free(trunk_path); free(head_path);

    p36_mg_weights *mw = xcalloc(1, sizeof(*mw));
    e->mg_weights = mw;
    mw->n_layer = 52u;
    mw->n_embd = 6656u;
    mw->n_ff = 19968u;
    mw->n_head = 32u;
    mw->n_head_kv = 2u;
    mw->n_head_dim = 128u;
    mw->n_vocab = 202048u;
    mw->swa_win = 2048u;
    mw->stage_lo = 0u;
    mw->stage_hi = mw->n_layer;
    if (opt->stage_il_end > opt->stage_il_start) {
        if (opt->stage_il_end > mw->n_layer) {
            fprintf(stderr, "p36: BCQ MuseGlimmer: bad stage range [%u, %u)\n",
                    opt->stage_il_start, opt->stage_il_end);
            return false;
        }
        mw->stage_lo = opt->stage_il_start;
        mw->stage_hi = opt->stage_il_end;
    }
    g_p36_mg_stage_lo = mw->stage_lo;
    g_p36_mg_stage_hi = mw->stage_hi;
    mw->rms_eps = 1.0e-5f;
    mw->post_norm_eps = 1.0e-8f;
    mw->qk_scale = 3.87f;
    mw->rope_theta = 500000.0f;
    mw->output_multiplier = 0.19611613513818404f;
    mw->softcap = 20.0f;

    const uint32_t H = mw->n_embd;
#ifndef P36_NO_GPU
    const uint32_t Q = mw->n_head * mw->n_head_dim;
    const uint32_t KV = mw->n_head_kv * mw->n_head_dim;
    const uint32_t I = mw->n_ff;
#endif

    bcq_raw_builder rb;
    memset(&rb, 0, sizeof(rb));
    rb.cap = 32u << 20; /* 52*4 + 1 norms of 6656 F32 = ~5.5 MiB */
    rb.buf = xcalloc(1, (size_t)rb.cap);
    rb.cap_tensors = 1024u;
    rb.tensors = xcalloc(rb.cap_tensors, sizeof(*rb.tensors));

    e->model.bcq_head_fd = head_st.fd;
    e->model.bcq_head_map = head_st.map;
    e->model.bcq_head_size = head_st.file_size;

    {
        const bcq_tmeta *tm = bcq_mf_find(mf, "embed_tokens.weight");
        const bcq_st_entry *se = tm ? bcq_st_find(&head_st, tm->key) : NULL;
        if (!tm || !se) p36_die("BCQ MuseGlimmer: missing embed_tokens.weight");
        uint64_t abs_off = head_st.data_base + se->off_start;
        uint64_t nbytes = se->off_end - se->off_start;
        mw->token_embd = bcq_add_tensor_slot(&rb, "token_embd.weight", P36_TENSOR_BF16,
                                             2, H, mw->n_vocab, abs_off, nbytes, -1, true);
#ifdef MADV_RANDOM
        madvise((void *)(head_st.map + abs_off), (size_t)nbytes, MADV_RANDOM);
#endif
    }

    mw->output_norm = bcq_copy_raw_tensor(&rb, &trunk_st, mf, "norm.weight", P36_TENSOR_F32, 1, H, 0, 0);
    bcq_st_close(&trunk_st, true);

    uint64_t total_gpu_bytes = 0;
#ifdef P36_HAVE_CUDA
    if (opt->backend == P36_BACKEND_CUDA) {
        const uint32_t max_ctx = opt->context_size > 0 ? (uint32_t)opt->context_size : 4096u;
        const uint32_t max_chunk = opt->prefill_chunk > 0 ? opt->prefill_chunk : 256u;
        p36_mg_cuda_ctx *cc = p36_mg_cuda_create(
            opt->cuda_device, mw->stage_lo, mw->stage_hi, max_ctx, max_chunk,
            mw->n_layer, H, I, mw->n_head, mw->n_head_kv, mw->n_head_dim,
            mw->n_vocab, mw->swa_win, mw->rms_eps, mw->post_norm_eps,
            mw->qk_scale, mw->rope_theta, mw->output_multiplier, mw->softcap);
        if (!cc) return false;
        mw->cuda_ctx = cc;

        uint32_t max_signs = mw->n_layer * 6u + 4u;
        bcq_sign_entry *sign_tab = xcalloc(max_signs, sizeof(*sign_tab));
        uint32_t n_signs = 0u;
        uint64_t signs_words_cap = (uint64_t)mw->n_layer * (208u + 128u + 208u + 624u) + 512u;
        uint32_t *signs_packed = xmalloc((size_t)signs_words_cap * sizeof(uint32_t));
        uint32_t s_off = 0u;
        const bool has_head = (mw->stage_hi == mw->n_layer);
        const bcq_tmeta *cold_tm = (has_head && mf->has_hb) ? bcq_mf_find(mf, "lm_head_cold.weight") : NULL;
        if (cold_tm && cold_tm->rotate && cold_tm->signs_key[0]) {
            const bcq_st_entry *se = bcq_st_find(&head_st, cold_tm->signs_key);
            if (!se) p36_die("BCQ MuseGlimmer CUDA: missing head signs");
            uint64_t sb = 0;
            const uint8_t *sp = bcq_st_ptr(&head_st, se, &sb);
            uint32_t nw = (uint32_t)(sb / 4u);
            snprintf(sign_tab[n_signs].key, sizeof(sign_tab[n_signs].key), "%s", se->name);
            sign_tab[n_signs].word_off = s_off;
            memcpy(signs_packed + s_off, sp, (size_t)sb);
            s_off += nw;
            n_signs++;
        }

        char *lpath = xmalloc(dlen + 64);
        for (uint32_t il = mw->stage_lo; il < mw->stage_hi; il++) {
            snprintf(lpath, dlen + 64, "%s/layers/layer_%02u.safetensors", dir, il);
            bcq_st_file lst;
            if (!bcq_st_open(&lst, lpath)) { free(lpath); free(sign_tab); free(signs_packed); return false; }
            p36_mg_layer_weights *l = &mw->layer[il];
            l->is_swa = ((il % 4u) != 3u);
            l->rope_theta = l->is_swa ? mw->rope_theta : 0.0f;
            char nm[160];
            snprintf(nm, sizeof(nm), "layers.%u.input_layernorm.weight", il);
            l->in_norm = bcq_copy_raw_tensor(&rb, &lst, mf, nm, P36_TENSOR_F32, 1, H, 0, 0);
            snprintf(nm, sizeof(nm), "layers.%u.post_attention_layernorm.weight", il);
            l->post_attn_norm = bcq_copy_raw_tensor(&rb, &lst, mf, nm, P36_TENSOR_F32, 1, H, 0, 0);
            snprintf(nm, sizeof(nm), "layers.%u.pre_feedforward_layernorm.weight", il);
            l->pre_ffn_norm = bcq_copy_raw_tensor(&rb, &lst, mf, nm, P36_TENSOR_F32, 1, H, 0, 0);
            snprintf(nm, sizeof(nm), "layers.%u.post_feedforward_layernorm.weight", il);
            l->post_ffn_norm = bcq_copy_raw_tensor(&rb, &lst, mf, nm, P36_TENSOR_F32, 1, H, 0, 0);
            if (p36_mg_cuda_set_layer_norms(cc, il,
                    (const float *)(rb.buf + l->in_norm->abs_offset),
                    (const float *)(rb.buf + l->post_attn_norm->abs_offset),
                    (const float *)(rb.buf + l->pre_ffn_norm->abs_offset),
                    (const float *)(rb.buf + l->post_ffn_norm->abs_offset)) != 0) {
                bcq_st_close(&lst, false); free(lpath); free(sign_tab); free(signs_packed); return false;
            }
            for (uint32_t ei = 0; ei < lst.n_entries; ei++) {
                const bcq_st_entry *se = &lst.entries[ei];
                if (strncmp(se->name, "signs__", 7) != 0) continue;
                uint64_t sb = 0;
                const uint8_t *sp = bcq_st_ptr(&lst, se, &sb);
                uint32_t nw = (uint32_t)(sb / 4u);
                if (n_signs >= max_signs || s_off + nw > signs_words_cap) p36_die("BCQ MuseGlimmer CUDA: signs overflow");
                snprintf(sign_tab[n_signs].key, sizeof(sign_tab[n_signs].key), "%s", se->name);
                sign_tab[n_signs].word_off = s_off;
                memcpy(signs_packed + s_off, sp, (size_t)sb);
                s_off += nw;
                n_signs++;
            }
            bcq_st_close(&lst, false);
        }

        uint32_t cb_gu[P36_BCQ_CB_WORDS] = {0};
        for (int i = 0; i < 16; i++) {
            cb_gu[i] = (uint32_t)p36_f32_to_f16((float)mf->nf4[i]);
            cb_gu[32 + i] = (uint32_t)p36_f32_to_f16((float)mf->cb_gu_pv2[i][0]) |
                            ((uint32_t)p36_f32_to_f16((float)mf->cb_gu_pv2[i][1]) << 16);
        }
        for (int i = 0; i < 32; i++) {
            cb_gu[64 + i] = (uint32_t)p36_f32_to_f16((float)mf->cb_gu_pv25[i][0]) |
                            ((uint32_t)p36_f32_to_f16((float)mf->cb_gu_pv25[i][1]) << 16);
        }
        for (int i = 0; i < 64; i++) {
            cb_gu[128 + i] = (uint32_t)p36_f32_to_f16((float)mf->cb_gu_pv3[i][0]) |
                             ((uint32_t)p36_f32_to_f16((float)mf->cb_gu_pv3[i][1]) << 16);
        }
        if (p36_mg_cuda_set_codebooks(cc, cb_gu) != 0 ||
            (s_off > 0u && p36_mg_cuda_set_signs(cc, signs_packed, s_off) != 0) ||
            p36_mg_cuda_set_output_norm(cc, (const float *)(rb.buf + mw->output_norm->abs_offset), H) != 0) {
            free(lpath); free(sign_tab); free(signs_packed); return false;
        }
        free(signs_packed);

        const char *proj_suffix[8] = {
            "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
            "self_attn.gate_proj.weight", "self_attn.o_proj.weight",
            "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"
        };
        for (uint32_t il = mw->stage_lo; il < mw->stage_hi; il++) {
            snprintf(lpath, dlen + 64, "%s/layers/layer_%02u.safetensors", dir, il);
            bcq_st_file lst;
            if (!bcq_st_open(&lst, lpath)) { free(lpath); free(sign_tab); return false; }
            for (int sl = 0; sl < 8; sl++) {
                char nm[160];
                snprintf(nm, sizeof(nm), "layers.%u.%s", il, proj_suffix[sl]);
                const bcq_tmeta *tm = bcq_mf_find(mf, nm);
                const bcq_st_entry *se = tm ? bcq_st_find(&lst, tm->key) : NULL;
                if (!tm || !se) p36_die("BCQ MuseGlimmer CUDA: missing projection tensor");
                uint64_t nb = 0;
                const uint8_t *ptr = bcq_st_ptr(&lst, se, &nb);
                uint32_t soff = tm->rotate ? bcq_find_signs_off(sign_tab, n_signs, tm->signs_key, true) : 0u;
                int32_t did = p36_mg_cuda_register_dense(cc, ptr, nb, tm->codec_id,
                                                         (uint32_t)tm->shape[0], (uint32_t)tm->shape[1],
                                                         tm->hi_off_w, tm->sc_off_w, tm->lpr, soff, tm->rotate ? 1 : 0);
                if (did < 0 || p36_mg_cuda_bind_layer_proj(cc, il, sl, did) != 0) {
                    bcq_st_close(&lst, true); free(lpath); free(sign_tab); return false;
                }
                total_gpu_bytes += nb;
            }
            bcq_st_close(&lst, true);
        }
        free(lpath);

        if (has_head) {
            const bcq_tmeta *htm = bcq_mf_find(mf, "lm_head.weight");
            const bcq_st_entry *hse = htm ? bcq_st_find(&head_st, htm->key) : NULL;
            if (!htm || !hse) p36_die("BCQ MuseGlimmer CUDA: missing lm_head");
            uint64_t hnb = 0;
            const uint8_t *hptr = bcq_st_ptr(&head_st, hse, &hnb);
            uint32_t hsoff = htm->rotate ? bcq_find_signs_off(sign_tab, n_signs, htm->signs_key, true) : 0u;
            int32_t hot_id = p36_mg_cuda_register_dense(cc, hptr, hnb, htm->codec_id,
                                                        (uint32_t)htm->shape[0], (uint32_t)htm->shape[1],
                                                        htm->hi_off_w, htm->sc_off_w, htm->lpr, hsoff, htm->rotate ? 1 : 0);
            total_gpu_bytes += hnb;
            int32_t cold_id = -1;
            const uint32_t *perm = NULL;
            if (mf->has_hb) {
                const bcq_st_entry *sp = bcq_st_find(&head_st, mf->hb_perm_key);
                const bcq_st_entry *sc = cold_tm ? bcq_st_find(&head_st, cold_tm->key) : NULL;
                if (!sp || !sc) p36_die("BCQ MuseGlimmer CUDA: missing head_bucket cold/perm");
                uint64_t pbytes = 0, cnb = 0;
                perm = (const uint32_t *)bcq_st_ptr(&head_st, sp, &pbytes);
                const uint8_t *cptr = bcq_st_ptr(&head_st, sc, &cnb);
                uint32_t csoff = cold_tm->rotate ? bcq_find_signs_off(sign_tab, n_signs, cold_tm->signs_key, true) : 0u;
                cold_id = p36_mg_cuda_register_dense(cc, cptr, cnb, cold_tm->codec_id,
                                                     (uint32_t)cold_tm->shape[0], (uint32_t)cold_tm->shape[1],
                                                     cold_tm->hi_off_w, cold_tm->sc_off_w, cold_tm->lpr, csoff, cold_tm->rotate ? 1 : 0);
                total_gpu_bytes += cnb;
            }
            if (hot_id < 0 || p36_mg_cuda_bind_lm_head(cc, hot_id, cold_id, perm, mw->n_vocab) != 0) {
                free(sign_tab); return false;
            }
        }
        free(sign_tab);
    } else
#endif
#ifndef P36_NO_GPU
    if (p36_backend_uses_graph(opt->backend)) {
        if (!p36_gpu_init()) return false;
        p36_gpu_bcq_reset();

        /* Pre-scan signs across layers + head so we upload one packed signs buffer and exact arena plan! */
        uint32_t max_signs = mw->n_layer * 6u + 4u;
        bcq_sign_entry *sign_tab = xcalloc(max_signs, sizeof(*sign_tab));
        uint32_t n_signs = 0u;
        uint64_t signs_words_cap = (uint64_t)mw->n_layer * (208u + 128u + 208u + 624u) + 512u;
        uint32_t *signs_packed = xmalloc((size_t)signs_words_cap * sizeof(uint32_t));
        uint32_t s_off = 0u;

        /* Plan VRAM arena from manifest tensor sizes */
        uint64_t plan_cap = 1024u;
        uint64_t *plan = xmalloc((size_t)plan_cap * sizeof(uint64_t));
        uint32_t plan_n = 0u;
        plan[plan_n++] = P36_BCQ_CB_WORDS * sizeof(uint32_t);
        plan[plan_n++] = P36_BCQ_CB_WORDS * sizeof(uint32_t);

        /* Collect signs from head (cold lm_head if bucketed, last stage only) and per-layer safetensors */
        const bool has_head = (mw->stage_hi == mw->n_layer);
        const bcq_tmeta *cold_tm = (has_head && mf->has_hb) ? bcq_mf_find(mf, "lm_head_cold.weight") : NULL;
        if (cold_tm && cold_tm->rotate && cold_tm->signs_key[0]) {
            const bcq_st_entry *se = bcq_st_find(&head_st, cold_tm->signs_key);
            if (!se) p36_die("BCQ MuseGlimmer: missing head signs");
            uint64_t sb = 0;
            const uint8_t *sp = bcq_st_ptr(&head_st, se, &sb);
            uint32_t nw = (uint32_t)(sb / 4u);
            snprintf(sign_tab[n_signs].key, sizeof(sign_tab[n_signs].key), "%s", se->name);
            sign_tab[n_signs].word_off = s_off;
            memcpy(signs_packed + s_off, sp, (size_t)sb);
            s_off += nw;
            n_signs++;
        }

        char *lpath = xmalloc(dlen + 64);
        for (uint32_t il = mw->stage_lo; il < mw->stage_hi; il++) {
            snprintf(lpath, dlen + 64, "%s/layers/layer_%02u.safetensors", dir, il);
            bcq_st_file lst;
            if (!bcq_st_open(&lst, lpath)) {
                fprintf(stderr, "p36: BCQ MuseGlimmer: cannot open %s\n", lpath);
                free(lpath); free(plan); free(sign_tab); free(signs_packed);
                return false;
            }
            /* Copy 4 pre-added centered norms into raw host arena */
            p36_mg_layer_weights *l = &mw->layer[il];
            l->is_swa = ((il % 4u) != 3u);
            l->rope_theta = l->is_swa ? mw->rope_theta : 0.0f;
            char nm[160];
            snprintf(nm, sizeof(nm), "layers.%u.input_layernorm.weight", il);
            l->in_norm = bcq_copy_raw_tensor(&rb, &lst, mf, nm, P36_TENSOR_F32, 1, H, 0, 0);
            snprintf(nm, sizeof(nm), "layers.%u.post_attention_layernorm.weight", il);
            l->post_attn_norm = bcq_copy_raw_tensor(&rb, &lst, mf, nm, P36_TENSOR_F32, 1, H, 0, 0);
            snprintf(nm, sizeof(nm), "layers.%u.pre_feedforward_layernorm.weight", il);
            l->pre_ffn_norm = bcq_copy_raw_tensor(&rb, &lst, mf, nm, P36_TENSOR_F32, 1, H, 0, 0);
            snprintf(nm, sizeof(nm), "layers.%u.post_feedforward_layernorm.weight", il);
            l->post_ffn_norm = bcq_copy_raw_tensor(&rb, &lst, mf, nm, P36_TENSOR_F32, 1, H, 0, 0);

            for (uint32_t ei = 0; ei < lst.n_entries; ei++) {
                const bcq_st_entry *se = &lst.entries[ei];
                if (strncmp(se->name, "signs__", 7) != 0) continue;
                uint64_t sb = 0;
                const uint8_t *sp = bcq_st_ptr(&lst, se, &sb);
                uint32_t nw = (uint32_t)(sb / 4u);
                if (n_signs >= max_signs || s_off + nw > signs_words_cap) p36_die("BCQ MuseGlimmer: signs overflow");
                snprintf(sign_tab[n_signs].key, sizeof(sign_tab[n_signs].key), "%s", se->name);
                sign_tab[n_signs].word_off = s_off;
                memcpy(signs_packed + s_off, sp, (size_t)sb);
                s_off += nw;
                n_signs++;
            }
            bcq_st_close(&lst, false);
        }

        if (s_off > 0u) plan[plan_n++] = (uint64_t)s_off * sizeof(uint32_t);
        for (uint32_t i = 0; i < mf->n_tensors; i++) {
            const bcq_tmeta *tm = &mf->tensors[i];
            if (strcmp(tm->codec, "raw") == 0 || strcmp(tm->codec, "bf16_u16") == 0) continue;
            if (strncmp(tm->name, "layers.", 7) == 0) {
                uint32_t il = (uint32_t)atoi(tm->name + 7);
                if (il < mw->stage_lo || il >= mw->stage_hi) continue;
            } else if (strncmp(tm->name, "lm_head", 7) == 0) {
                if (!has_head) continue;
            }
            if (plan_n < plan_cap) plan[plan_n++] = tm->nbytes;
        }
        if (has_head && mf->has_hb) {
            plan[plan_n++] = (uint64_t)mf->hb_n_hot * sizeof(uint32_t);
            plan[plan_n++] = (uint64_t)(mw->n_vocab - mf->hb_n_hot) * sizeof(uint32_t);
        }
        for (uint32_t i = 0; i < plan_n; i++) total_gpu_bytes += plan[i];
        if (!p36_gpu_bcq_arena_plan(plan, plan_n)) {
            free(lpath); free(plan); free(sign_tab); free(signs_packed);
            return false;
        }
        free(plan);

        /* Upload codebooks (NF4 + PV2/25/3) */
        uint32_t cb_gu[P36_BCQ_CB_WORDS] = {0}, cb_dn[P36_BCQ_CB_WORDS] = {0};
        for (int i = 0; i < 16; i++) {
            uint16_t h16 = p36_f32_to_f16((float)mf->nf4[i]);
            cb_gu[i] = cb_dn[i] = (uint32_t)h16;
            cb_gu[32 + i] = cb_dn[32 + i] =
                (uint32_t)p36_f32_to_f16((float)mf->cb_gu_pv2[i][0]) |
                ((uint32_t)p36_f32_to_f16((float)mf->cb_gu_pv2[i][1]) << 16);
        }
        for (int i = 0; i < 32; i++) {
            cb_gu[64 + i] = cb_dn[64 + i] =
                (uint32_t)p36_f32_to_f16((float)mf->cb_gu_pv25[i][0]) |
                ((uint32_t)p36_f32_to_f16((float)mf->cb_gu_pv25[i][1]) << 16);
        }
        for (int i = 0; i < 64; i++) {
            cb_gu[128 + i] = cb_dn[128 + i] =
                (uint32_t)p36_f32_to_f16((float)mf->cb_gu_pv3[i][0]) |
                ((uint32_t)p36_f32_to_f16((float)mf->cb_gu_pv3[i][1]) << 16);
        }
        if (!p36_gpu_bcq_set_codebooks(cb_gu, cb_dn)) {
            free(lpath); free(sign_tab); free(signs_packed);
            return false;
        }
        if (s_off > 0u) {
            if (!p36_gpu_bcq_set_signs(signs_packed, s_off)) {
                free(lpath); free(sign_tab); free(signs_packed);
                return false;
            }
        }
        free(signs_packed);

        /* Upload each layer's 8 dense BCQ projections and drop its page cache immediately */
        for (uint32_t il = mw->stage_lo; il < mw->stage_hi; il++) {
            snprintf(lpath, dlen + 64, "%s/layers/layer_%02u.safetensors", dir, il);
            bcq_st_file lst;
            if (!bcq_st_open(&lst, lpath)) { free(lpath); free(sign_tab); return false; }
            p36_mg_layer_weights *l = &mw->layer[il];
            char nm[160];
            snprintf(nm, sizeof(nm), "layers.%u.self_attn.q_proj.weight", il);
            l->attn_q    = bcq_upload_dense_tensor(&rb, &lst, mf, nm, sign_tab, n_signs, H, Q);
            snprintf(nm, sizeof(nm), "layers.%u.self_attn.k_proj.weight", il);
            l->attn_k    = bcq_upload_dense_tensor(&rb, &lst, mf, nm, sign_tab, n_signs, H, KV);
            snprintf(nm, sizeof(nm), "layers.%u.self_attn.v_proj.weight", il);
            l->attn_v    = bcq_upload_dense_tensor(&rb, &lst, mf, nm, sign_tab, n_signs, H, KV);
            snprintf(nm, sizeof(nm), "layers.%u.self_attn.gate_proj.weight", il);
            l->attn_gate = bcq_upload_dense_tensor(&rb, &lst, mf, nm, sign_tab, n_signs, H, Q);
            snprintf(nm, sizeof(nm), "layers.%u.self_attn.o_proj.weight", il);
            l->attn_o    = bcq_upload_dense_tensor(&rb, &lst, mf, nm, sign_tab, n_signs, Q, H);
            snprintf(nm, sizeof(nm), "layers.%u.mlp.gate_proj.weight", il);
            l->mlp_gate  = bcq_upload_dense_tensor(&rb, &lst, mf, nm, sign_tab, n_signs, H, I);
            snprintf(nm, sizeof(nm), "layers.%u.mlp.up_proj.weight", il);
            l->mlp_up    = bcq_upload_dense_tensor(&rb, &lst, mf, nm, sign_tab, n_signs, H, I);
            snprintf(nm, sizeof(nm), "layers.%u.mlp.down_proj.weight", il);
            l->mlp_down  = bcq_upload_dense_tensor(&rb, &lst, mf, nm, sign_tab, n_signs, I, H);
            bcq_st_close(&lst, true);
        }
        free(lpath);

        /* Upload lm_head (last stage only: bucketed hot q8r + cold nf4b OR full q8r) */
        if (!has_head) {
            mw->output = NULL;
        } else if (mf->has_hb) {
            const bcq_st_entry *sp = bcq_st_find(&head_st, mf->hb_perm_key);
            if (!sp || !cold_tm) p36_die("BCQ MuseGlimmer: head_bucket missing perm or lm_head_cold");
            mw->output = bcq_upload_dense_tensor(&rb, &head_st, mf, "lm_head.weight", sign_tab, n_signs, H, mf->hb_n_hot);
            uint64_t pbytes = 0;
            const uint32_t *perm = (const uint32_t *)bcq_st_ptr(&head_st, sp, &pbytes);
            if (pbytes != (uint64_t)mw->n_vocab * sizeof(uint32_t))
                p36_die("BCQ MuseGlimmer: head_bucket perm length != vocab_size");
            const bcq_st_entry *sc = bcq_st_find(&head_st, cold_tm->key);
            if (!sc) p36_die("BCQ MuseGlimmer: head_bucket missing lm_head_cold blob");
            uint64_t cbytes = 0;
            const uint8_t *cdata = bcq_st_ptr(&head_st, sc, &cbytes);
            uint32_t cold_soff = cold_tm->rotate ? bcq_find_signs_off(sign_tab, n_signs, cold_tm->signs_key, true) : 0u;
            int32_t cold_id = p36_gpu_bcq_register_dense(cdata, cbytes, cold_tm->codec_id,
                                                         cold_tm->shape[0], cold_tm->shape[1],
                                                         cold_tm->hi_off_w, cold_tm->sc_off_w,
                                                         cold_tm->lpr, cold_soff, cold_tm->rotate);
            if (cold_id < 0 || !p36_gpu_bcq_register_head_bucket(mw->output->bcq_id, cold_id, perm, mw->n_vocab))
                p36_die("BCQ MuseGlimmer: head_bucket registration failed");
            mw->output->dim[1] = mw->n_vocab;
            mw->output->elements = (uint64_t)H * mw->n_vocab;
            fprintf(stderr, "p36: BCQ MuseGlimmer bucketed lm_head: %u hot (q8r) + %u cold (nf4b)\n",
                    mf->hb_n_hot, mw->n_vocab - mf->hb_n_hot);
        } else {
            mw->output = bcq_upload_dense_tensor(&rb, &head_st, mf, "lm_head.weight", sign_tab, n_signs, H, mw->n_vocab);
        }
        free(sign_tab);
    }
#endif

    e->model.bcq_raw_arena = rb.buf;
    e->model.bcq_raw_size = rb.used;
    e->model.map = rb.buf;
    e->model.size = rb.used;
    e->model.file_size = rb.used;

    for (uint32_t i = 0; i < head_st.n_entries; i++) free(head_st.entries[i].name);
    free(head_st.entries);

    e->weights.token_embd = mw->token_embd;
    e->weights.output = mw->output;
    e->weights.output_norm = mw->output_norm;
    e->model.tensors = rb.tensors;
    e->model.n_tensors = rb.n_tensors;

#ifndef P36_NO_GPU
    if (p36_backend_uses_graph(opt->backend)) {
        p36_gpu_set_quality(opt->quality);
        p36_gpu_set_dense_model(true);
        p36_gpu_set_ssd_streaming(false);
        if (!p36_vulkan_set_model_spans(e)) return false;
        p36_vulkan_prewarm_weights(e);
        if (!p36_gpu_finish_model_cache()) return false;
        p36_gpu_synchronize();
    }
#endif
    e->backend = opt->backend;
    e->quality = opt->quality;
    e->n_threads = opt->n_threads > 0 ? opt->n_threads : 4;
    fprintf(stderr, "p36: BCQ Muse-Glimmer-1.5-30B loaded: %s [%u..%u) (%.2f GiB GPU + %.1f MiB raw arena in %.2fs)\n",
            e->model.bcq_model_name, mw->stage_lo, mw->stage_hi,
            (double)total_gpu_bytes / 1073741824.0,
            (double)e->model.bcq_raw_size / 1048576.0,
            p36_now_sec() - t0);
    g_p36_bcq_live++;
    return true;
}

static bool p36_bcq_engine_load(p36_engine *e, const p36_engine_options *opt) {
    const char *dir = opt->model_path;
    double t0 = p36_now_sec();
    const bool lp_on = p36_load_prof_enabled();
    bcq_load_prof_acc lp;
    memset(&lp, 0, sizeof(lp));
    if (lp_on) lp.total_t0 = p36_load_prof_now_ns();
    uint64_t lp_sub = lp_on ? lp.total_t0 : 0;
    bcq_manifest mf;
    if (!bcq_parse_manifest(&mf, dir)) {
        fprintf(stderr, "p36: BCQ: failed to parse %s/bcq.json\n", dir);
        return false;
    }
    if (lp_on) {
        lp.manifest_ns = p36_load_prof_now_ns() - lp_sub;
        lp.manifest_bytes = mf.json_bytes;
        lp_sub = p36_load_prof_now_ns();
    }
    const bool v4 = mf.format_version == 2;   /* BCQ v4 experts; everything else is as in version 1 */
    if ((mf.format_version != 1 && !v4) || v4 != (mf.v4_have != 0u) || (v4 && strcmp(mf.arch, "qwen4_moe") != 0)) {
        fprintf(stderr, "p36: BCQ: unsupported format_version %" PRId64 " for arch '%s' (expected 1, or 2 = BCQ v4 with "
                "its spinor_v4 tables on qwen4_moe)\n", mf.format_version, mf.arch);
        free(mf.tensors);
        return false;
    }
    if (strcmp(mf.layout, "XCOAL") != 0 || mf.scale_group_size != 128 || mf.rot_block_size != 32) {
        fprintf(stderr, "p36: BCQ: unsupported layout=%s gs=%" PRId64 " rb=%" PRId64 "\n",
                mf.layout, mf.scale_group_size, mf.rot_block_size);
        free(mf.tensors);
        return false;
    }
    if (strcmp(mf.arch, "muse_glimmer") == 0) {
        bool ok = p36_bcq_engine_load_muse_glimmer(e, opt, &mf, dir, t0, lp_on ? &lp : NULL);
        free(mf.tensors);
        return ok;
    }
    if (strcmp(mf.arch, "inkling2_loop") == 0) {
        bool ok = p36_bcq_engine_load_inkling2(e, opt, &mf, dir, t0, lp_on ? &lp : NULL);
        free(mf.tensors);
        return ok;
    }
    if (strcmp(mf.arch, "qwen4_moe") != 0) {
        fprintf(stderr, "p36: BCQ: unsupported arch '%s' (expected 'qwen4_moe' or 'inkling2_loop')\n", mf.arch);
        free(mf.tensors);
        return false;
    }
    if (mf.n_layers != P36_SHAPE_QWEN4EXP.n_layer || !mf.has_cb) {
        fprintf(stderr, "p36: BCQ: invalid n_layers=%u or missing codebooks\n", mf.n_layers);
        free(mf.tensors);
        return false;
    }
    /* Strict upfront codec validation for all dense tensors */
    for (uint32_t i = 0; i < mf.n_tensors; i++) {
        const bcq_tmeta *tm = &mf.tensors[i];
        if (strcmp(tm->codec, "raw") == 0 || strcmp(tm->codec, "bf16_u16") == 0) continue;
        if (tm->codec_id != 6u && tm->codec_id != 7u && tm->codec_id != 8u) {
            fprintf(stderr, "p36: BCQ: unknown dense codec '%s' (id=%u) on %s\n",
                    tm->codec, tm->codec_id, tm->name);
            free(mf.tensors);
            return false;
        }
    }

    g_p36_shape = P36_SHAPE_QWEN4EXP;
    e->variant = g_p36_shape.variant;
    /* Pipeline stage (opt->stage_il_start/end): load only layers [st_lo, st_hi).  The first stage
     * owns the embedding and (if it holds layer 1) the PLE; the last stage owns the output mixer,
     * the LM head, FlashHead and MTP.  The manifest still describes the whole model. */
    uint32_t st_lo = 0, st_hi = 0;
    p36_qwen4_engine_range(e, &st_lo, &st_hi);
    const bool st_ranged = st_lo != 0u || st_hi != P36_N_LAYER;
    const bool st_first = st_lo == 0u, st_last = st_hi == P36_N_LAYER;
    const bool st_ple = p36_qwen4_range_has(st_lo, st_hi, P36_Q4_PLE_LAYER);
    if (e->stage_il_end > e->stage_il_start && !st_ranged && (e->stage_il_start != 0u || e->stage_il_end != P36_N_LAYER)) {
        fprintf(stderr, "p36: BCQ: stage range [%u,%u) is not inside [0,%u)\n",
                e->stage_il_start, e->stage_il_end, P36_N_LAYER);
        free(mf.tensors);
        return false;
    }
    /* The PLE n-gram table: a declared table that this load needs (full load, or a stage holding layer 1) must be
     * on disk with the declared size.  Without it the model runs with a degraded PLE layer and prints nothing. */
    p36_bcq_ple_verdict ple_verdict = P36_BCQ_PLE_NOT_NEEDED;
    {
        char ple_check_path[4096];
        char ple_msg[4352];
        snprintf(ple_check_path, sizeof(ple_check_path), "%s/%s", dir, mf.ple_file);
        ple_verdict = p36_bcq_ple_check(mf.has_ple, st_ple, ple_check_path, mf.ple_size_bytes, mf.ple_rows,
                                        mf.ple_row_bytes, p36_bcq_ple_allow_missing(), ple_msg, sizeof(ple_msg));
        if (ple_verdict == P36_BCQ_PLE_REFUSED) {
            fprintf(stderr, "p36: BCQ: %s\np36: BCQ: refusing to load without it. Restore the file, or set "
                            "P36_BCQ_ALLOW_MISSING_PLE=1 to load without the table (quality loss).\n", ple_msg);
            free(mf.tensors);
            return false;
        }
        if (ple_verdict == P36_BCQ_PLE_ALLOWED)
            fprintf(stderr, "p36: BCQ: WARNING: %s\np36: BCQ: WARNING: P36_BCQ_ALLOW_MISSING_PLE=1 is set: loading "
                            "WITHOUT the PLE n-gram table. Output quality is degraded.\n", ple_msg);
    }
    if (st_ranged)
        fprintf(stderr, "p36: BCQ stage: layers [%u,%u)%s%s%s\n", st_lo, st_hi, st_first ? ", embedding" : "",
                st_ple ? ", PLE" : "", st_last ? ", output head + FlashHead + MTP" : "");
    g_p36_qwen4_stage_lo = st_ranged ? st_lo : 0u;
    g_p36_qwen4_stage_hi = st_ranged ? st_hi : 0u;
    e->model.is_bcq = true;
    e->model.fd = -1;
    e->model.bcq_head_fd = -1;
    e->model.bcq_dir = p36_strdup(dir);
    e->model.version = (uint32_t)mf.format_version;
    e->model.owned = true;
    {
        const char *base = strrchr(dir, '/');
        e->model.bcq_model_name = p36_strdup(base && base[1] ? base + 1 : dir);
    }

    /* Optional generation_config.json for sampling defaults & eos_token_id */
    int gen_eos_id = -1;
    {
        size_t dlen = strlen(dir);
        char *gpath = xmalloc(dlen + 32);
        snprintf(gpath, dlen + 32, "%s/generation_config.json", dir);
        size_t glen = 0;
        char *gtxt = bcq_read_file(gpath, &glen);
        free(gpath);
        if (gtxt) {
            bcq_jcur c = { gtxt, gtxt + glen };
            char *kbuf = NULL;
            size_t kcap = 0, klen = 0;
            if (bcq_j_eat(&c, '{') && !bcq_j_eat(&c, '}')) {
                for (;;) {
                    if (!bcq_j_str_buf(&c, &kbuf, &kcap, &klen) || !bcq_j_eat(&c, ':')) break;
                    if (strcmp(kbuf, "eos_token_id") == 0) {
                        bcq_j_ws(&c);
                        int64_t iv = -1;
                        if (c.p < c.end && *c.p == '[') {
                            if (bcq_j_eat(&c, '[') && bcq_j_i64(&c, &iv)) gen_eos_id = (int)iv;
                            while (c.p < c.end && *c.p != ']') c.p++;
                            bcq_j_eat(&c, ']');
                        } else if (bcq_j_i64(&c, &iv)) {
                            gen_eos_id = (int)iv;
                        }
                    } else if (strcmp(kbuf, "temperature") == 0) {
                        double v = 0; if (bcq_j_f64(&c, &v)) { e->sampling_temp = (float)v; e->sampling_temp_set = true; }
                    } else if (strcmp(kbuf, "top_k") == 0) {
                        int64_t v = 0; if (bcq_j_i64(&c, &v)) { e->sampling_top_k = (int)v; e->sampling_top_k_set = true; }
                    } else if (strcmp(kbuf, "top_p") == 0) {
                        double v = 0; if (bcq_j_f64(&c, &v)) { e->sampling_top_p = (float)v; e->sampling_top_p_set = true; }
                    } else {
                        if (!bcq_j_skip(&c)) break;
                    }
                    if (!bcq_j_eat(&c, ',')) break;
                }
            }
            free(kbuf);
            free(gtxt);
        }
    }

    /* Optional config.json for ple_eos_id / ple_image_id */
    uint32_t cfg_eos_id = 248044u, cfg_img_id = 248056u;
    {
        size_t dlen = strlen(dir);
        char *cpath = xmalloc(dlen + 24);
        snprintf(cpath, dlen + 24, "%s/config.json", dir);
        size_t clen = 0;
        char *ctxt = bcq_read_file(cpath, &clen);
        free(cpath);
        if (ctxt) {
            bcq_jcur c = { ctxt, ctxt + clen };
            char *kbuf = NULL, *fbuf = NULL;
            size_t kcap = 0, klen = 0, fcap = 0, flen = 0;
            if (bcq_j_eat(&c, '{') && !bcq_j_eat(&c, '}')) {
                for (;;) {
                    if (!bcq_j_str_buf(&c, &kbuf, &kcap, &klen) || !bcq_j_eat(&c, ':')) break;
                    if (strcmp(kbuf, "image_token_id") == 0) {
                        int64_t iv = 0; if (bcq_j_i64(&c, &iv)) cfg_img_id = (uint32_t)iv;
                    } else if (strcmp(kbuf, "text_config") == 0) {
                        if (bcq_j_eat(&c, '{') && !bcq_j_eat(&c, '}')) {
                            for (;;) {
                                if (!bcq_j_str_buf(&c, &fbuf, &fcap, &flen) || !bcq_j_eat(&c, ':')) break;
                                if (strcmp(fbuf, "eos_token_id") == 0) {
                                    int64_t iv = 0; if (bcq_j_i64(&c, &iv)) cfg_eos_id = (uint32_t)iv;
                                } else if (!bcq_j_skip(&c)) break;
                                if (!bcq_j_eat(&c, ',')) break;
                            }
                            bcq_j_eat(&c, '}');
                        }
                    } else if (!bcq_j_skip(&c)) break;
                    if (!bcq_j_eat(&c, ',')) break;
                }
            }
            free(kbuf); free(fbuf); free(ctxt);
        }
    }

    /* Optional chat_template.jinja (or bcq.json "chat_template") */
    bcq_load_chat_template(e, opt, &mf, dir);

    /* Load HF tokenizer.json */
    if (!p36_bcq_vocab_load(&e->vocab, dir, gen_eos_id)) {
        free(mf.tensors);
        return false;
    }
    if (lp_on) lp.vocab_ns += p36_load_prof_now_ns() - lp_sub;

    /* Open trunk.safetensors & head.safetensors */
    size_t dlen = strlen(dir);
    char *trunk_path = xmalloc(dlen + 32);
    char *head_path = xmalloc(dlen + 32);
    snprintf(trunk_path, dlen + 32, "%s/trunk.safetensors", dir);
    snprintf(head_path, dlen + 32, "%s/head.safetensors", dir);
    bcq_st_file trunk_st, head_st;
    /* A middle stage reads nothing from head.safetensors (embedding, LM head, FlashHead). */
    const bool st_head = st_first || st_last;
    memset(&head_st, 0, sizeof(head_st));
    head_st.fd = -1;
    if (lp_on) lp_sub = p36_load_prof_now_ns();
    if (!bcq_st_open(&trunk_st, trunk_path)) {
        fprintf(stderr, "p36: BCQ: cannot open %s\n", trunk_path);
        free(trunk_path); free(head_path); free(mf.tensors);
        return false;
    }
    if (st_head && !bcq_st_open(&head_st, head_path)) {
        fprintf(stderr, "p36: BCQ: cannot open %s\n", head_path);
        bcq_st_close(&trunk_st, false);
        free(trunk_path); free(head_path); free(mf.tensors);
        return false;
    }
    if (lp_on) {
        lp.shard_ns += p36_load_prof_now_ns() - lp_sub;
        lp.shard_bytes += trunk_st.file_size + (st_head ? head_st.file_size : 0u);
    }
    free(trunk_path);
    free(head_path);

    /* Allocate raw host arena (~16 MiB is plenty for ~11 MiB of norms + output_hc F16 + conv1d) */
    bcq_raw_builder rb;
    memset(&rb, 0, sizeof(rb));
    rb.cap = 16u << 20;
    rb.buf = xcalloc(1, (size_t)rb.cap);
    rb.cap_tensors = 1024u;
    rb.tensors = xcalloc(rb.cap_tensors, sizeof(*rb.tensors));

    /* Keep head.safetensors mapped on e->model for host-side embed_tokens_bf16 */
    e->model.bcq_head_fd = head_st.fd;
    e->model.bcq_head_map = head_st.map;
    e->model.bcq_head_size = head_st.file_size;

    p36_weights *w = &e->weights;
    p36_qwen4_weights *q = &g_p36_qwen4;
    /* Another live stage engine in this process (in-process stage tests) owns the parts of
     * g_p36_qwen4 outside this range: keep them and merge them back at the end. */
    const bool st_merge = st_ranged && g_p36_bcq_live > 0u;
    p36_qwen4_weights *q_keep = st_merge ? xmalloc(sizeof(*q_keep)) : NULL;
    if (q_keep) memcpy(q_keep, q, sizeof(*q_keep));
    memset(w, 0, sizeof(*w));
    memset(q, 0, sizeof(*q));
    q->ple_model.fd = -1;

    /* Embed tokens (BF16 in head.safetensors, host-only mmap).  First stage (main embed) and
     * last stage (MTP embedding rows). */
    if (st_head) {
        const bcq_tmeta *tm = bcq_mf_find(&mf, "embed_tokens.weight");
        const bcq_st_entry *se = tm ? bcq_st_find(&head_st, tm->key) : NULL;
        if (!tm || !se) p36_die("BCQ: missing embed_tokens.weight in head.safetensors");
        uint64_t abs_off = head_st.data_base + se->off_start;
        uint64_t nbytes = se->off_end - se->off_start;
        w->token_embd = bcq_add_tensor_slot(&rb, "token_embd.weight", P36_TENSOR_BF16,
                                            2, P36_N_EMBD, P36_N_VOCAB, abs_off, nbytes, -1, true);
#ifdef MADV_RANDOM
        madvise((void *)(head_st.map + abs_off), (size_t)nbytes, MADV_RANDOM);
#endif
    }

    /* Copy raw trunk tensors into host arena */
    if (lp_on) lp_sub = p36_load_prof_now_ns();
    if (st_last) {
    q->output_hc_norm = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, "hyper_connection_mixer.hc_norm.weight",
                                            P36_TENSOR_F32, 1, P36_Q4_HC * P36_N_EMBD, 0, 0);
#ifdef P36_NO_GPU
    q->output_hc_down = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, "hyper_connection_mixer.input_mix_weight_down.weight",
                                            P36_TENSOR_F16, 2, P36_Q4_HC * P36_N_EMBD, P36_Q4_HC_LOW_RANK, 0);
    q->output_hc_up   = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, "hyper_connection_mixer.input_mix_weight_up.weight",
                                            P36_TENSOR_F16, 2, P36_Q4_HC_LOW_RANK, P36_Q4_HC * P36_N_EMBD, 0);
#endif
    }

    if (st_ple) {
    q->ple_norm_key   = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, "layers.1.ple.norm_key.weight",
                                            P36_TENSOR_F32, 1, P36_Q4_HC * P36_N_EMBD, 0, 0);
    q->ple_norm_query = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, "layers.1.ple.norm_query.weight",
                                            P36_TENSOR_F32, 1, P36_Q4_HC * P36_N_EMBD, 0, 0);
    q->ple_norm_conv  = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, "layers.1.ple.norm_conv.weight",
                                            P36_TENSOR_F32, 1, P36_Q4_HC * P36_N_EMBD, 0, 0);
    q->ple_conv1d     = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, "layers.1.ple.conv1d.weight",
                                            P36_TENSOR_BF16, 2, P36_N_SSM_CONV, P36_Q4_HC * P36_N_EMBD, 2);

    /* PLE hash parameters from trunk.safetensors */
    {
        const bcq_tmeta *tm_m = bcq_mf_find(&mf, "layers.1.ple.ple_embedding.layer_multipliers");
        const bcq_tmeta *tm_o = bcq_mf_find(&mf, "layers.1.ple.ple_embedding.ngram_heads_offsets");
        const bcq_tmeta *tm_v = bcq_mf_find(&mf, "layers.1.ple.ple_embedding.ngram_heads_vocab_sizes");
        const bcq_st_entry *sm = tm_m ? bcq_st_find(&trunk_st, tm_m->key) : NULL;
        const bcq_st_entry *so = tm_o ? bcq_st_find(&trunk_st, tm_o->key) : NULL;
        const bcq_st_entry *sv = tm_v ? bcq_st_find(&trunk_st, tm_v->key) : NULL;
        if (!sm || !so || !sv) p36_die("BCQ: missing PLE hash tables in trunk.safetensors");
        memcpy(q->ple_mult,   bcq_st_ptr(&trunk_st, sm, NULL), sizeof(q->ple_mult));
        memcpy(q->ple_offset, bcq_st_ptr(&trunk_st, so, NULL), sizeof(q->ple_offset));
        memcpy(q->ple_vocab,  bcq_st_ptr(&trunk_st, sv, NULL), sizeof(q->ple_vocab));
        for (int h = 0; h < 16; h++) {
            if (q->ple_vocab[h] == 0 ||
                (mf.has_ple && (uint64_t)q->ple_offset[h] + (uint64_t)q->ple_vocab[h] > mf.ple_rows)) {
                char emsg[160];
                snprintf(emsg, sizeof(emsg), "BCQ: invalid PLE hash bounds on head %d (off=%llu vocab=%llu rows=%llu)",
                         h, (unsigned long long)q->ple_offset[h], (unsigned long long)q->ple_vocab[h], (unsigned long long)mf.ple_rows);
                p36_die(emsg);
            }
        }
        q->ple_eos_id = cfg_eos_id;
        q->ple_image_id = cfg_img_id;
    }
    }

    for (uint32_t il = 0; il < P36_N_LAYER; il++) {
        p36_layer_weights *l = &w->layer[il];
        p36_qwen4_layer *ql = &q->layer[il];
        char nm[128];
        l->kind = p36_layer_is_full_attention(il) ? P36_LAYER_FULL_ATTN : P36_LAYER_RECURRENT;
        if (!p36_qwen4_range_has(st_lo, st_hi, il)) continue;   /* another stage's layer */
        snprintf(nm, sizeof(nm), "layers.%u.attn_hyper_connection.hc_norm.weight", il);
        ql->hc_attn_norm = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, nm, P36_TENSOR_F32, 1, P36_Q4_HC * P36_N_EMBD, 0, 0);
        snprintf(nm, sizeof(nm), "layers.%u.mlp_hyper_connection.hc_norm.weight", il);
        ql->hc_ffn_norm  = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, nm, P36_TENSOR_F32, 1, P36_Q4_HC * P36_N_EMBD, 0, 0);
        if (l->kind == P36_LAYER_FULL_ATTN) {
            snprintf(nm, sizeof(nm), "layers.%u.self_attn.q_norm.weight", il);
            l->attn_q_norm = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, nm, P36_TENSOR_F32, 1, P36_N_HEAD_DIM, 0, 0);
            snprintf(nm, sizeof(nm), "layers.%u.self_attn.k_norm.weight", il);
            l->attn_k_norm = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, nm, P36_TENSOR_F32, 1, P36_N_HEAD_DIM, 0, 0);
            snprintf(nm, sizeof(nm), "layers.%u.self_attn.indexer.q_layernorm.weight", il);
            ql->idx_q_norm = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, nm, P36_TENSOR_F32, 1, 128, 0, 0);
            snprintf(nm, sizeof(nm), "layers.%u.self_attn.indexer.k_layernorm.weight", il);
            ql->idx_k_norm = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, nm, P36_TENSOR_F32, 1, 128, 0, 0);
        } else {
            snprintf(nm, sizeof(nm), "layers.%u.linear_attn.A_log", il);
            l->ssm_a = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, nm, P36_TENSOR_F32, 1, P36_N_SSM_DT_RANK, 0, 1);
            snprintf(nm, sizeof(nm), "layers.%u.linear_attn.conv1d.weight", il);
            l->ssm_conv1d = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, nm, P36_TENSOR_F32, 2, P36_N_SSM_CONV, P36_N_SSM_CONV_DIM, 0);
            snprintf(nm, sizeof(nm), "layers.%u.linear_attn.dt_bias", il);
            l->ssm_dt = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, nm, P36_TENSOR_F32, 1, P36_N_SSM_DT_RANK, 0, 0);
            snprintf(nm, sizeof(nm), "layers.%u.linear_attn.norm.weight", il);
            l->ssm_norm = bcq_copy_raw_tensor(&rb, &trunk_st, &mf, nm, P36_TENSOR_F32, 1, P36_N_SSM_STATE, 0, 0);
        }
    }
    if (lp_on) {
        lp.host_ns += p36_load_prof_now_ns() - lp_sub;
        lp.host_bytes += rb.used;
    }

    /* Optional Qwen4 BCQ MTP companion pack (opened before finalizing raw arena so norms prewarm together) */
    bcq_st_file mtp_st;
    memset(&mtp_st, 0, sizeof(mtp_st));
#ifndef P36_NO_GPU
    bool has_mtp_file = false;
    char *mtp_path_buf = NULL;
    if (p36_backend_uses_graph(opt->backend) && st_last) {   /* MTP lives on the last stage */
        if (lp_on) lp_sub = p36_load_prof_now_ns();
        if (opt->mtp_path && opt->mtp_path[0]) {
            mtp_path_buf = p36_strdup(opt->mtp_path);
        } else if (opt->mtp_draft_tokens > 1) {
            mtp_path_buf = xmalloc(dlen + 32);
            snprintf(mtp_path_buf, dlen + 32, "%s/mtp.safetensors", dir);
            struct stat mst;
            if (stat(mtp_path_buf, &mst) != 0) {
                free(mtp_path_buf);
                mtp_path_buf = NULL;
            }
        }
        if (mtp_path_buf) {
            if (!bcq_st_open(&mtp_st, mtp_path_buf)) {
                fprintf(stderr, "p36: BCQ: failed to open MTP pack %s\n", mtp_path_buf);
                free(mtp_path_buf);
                bcq_st_close(&trunk_st, false);
                free(mf.tensors);
                return false;
            }
            has_mtp_file = true;
            /* Copy the 9 tiny F32 MTP norms (~140 KiB) into e->model's raw arena */
            p36_layer_weights *ml = &q->mtp_layer;
            p36_qwen4_layer *mql = &q->layer[P36_N_LAYER];
            memset(ml, 0, sizeof(*ml));
            memset(mql, 0, sizeof(*mql));
            ml->kind = P36_LAYER_FULL_ATTN;
            q->mtp_pre_fc_norm_emb = bcq_mtp_copy_f32(&rb, &mtp_st, "mtp__pre_fc_norm_embedding__weight", P36_N_EMBD);
            q->mtp_pre_fc_norm_h   = bcq_mtp_copy_f32(&rb, &mtp_st, "mtp__pre_fc_norm_hidden__weight", P36_Q4_HC * P36_N_EMBD);
            q->mtp_head_hc_norm    = bcq_mtp_copy_f32(&rb, &mtp_st, "mtp__hyper_connection_mixer__hc_norm__weight", P36_Q4_HC * P36_N_EMBD);
            mql->hc_attn_norm      = bcq_mtp_copy_f32(&rb, &mtp_st, "mtp__layers__0__attn_hyper_connection__hc_norm__weight", P36_Q4_HC * P36_N_EMBD);
            mql->hc_ffn_norm       = bcq_mtp_copy_f32(&rb, &mtp_st, "mtp__layers__0__mlp_hyper_connection__hc_norm__weight", P36_Q4_HC * P36_N_EMBD);
            ml->attn_q_norm        = bcq_mtp_copy_f32(&rb, &mtp_st, "mtp__layers__0__self_attn__q_norm__weight", P36_N_HEAD_DIM);
            ml->attn_k_norm        = bcq_mtp_copy_f32(&rb, &mtp_st, "mtp__layers__0__self_attn__k_norm__weight", P36_N_HEAD_DIM);
            mql->idx_q_norm        = bcq_mtp_copy_f32(&rb, &mtp_st, "mtp__layers__0__self_attn__indexer__q_layernorm__weight", 128u);
            mql->idx_k_norm        = bcq_mtp_copy_f32(&rb, &mtp_st, "mtp__layers__0__self_attn__indexer__k_layernorm__weight", 128u);
            if (lp_on) lp.mtp_bytes = mtp_st.file_size;
        }
        if (lp_on) lp.mtp_ns += p36_load_prof_now_ns() - lp_sub;
    }
#endif

    /* Finalize raw host arena on e->model */
    e->model.bcq_raw_arena = rb.buf;
    e->model.bcq_raw_size = rb.used;
    e->model.map = rb.buf;
    e->model.size = rb.used;
    e->model.file_size = rb.used;

    /* Load report, not a budget: omits the MTP draft row list, which is allocated on first use. */
    uint64_t total_gpu_bytes = 0;
#ifndef P36_NO_GPU
    if (p36_backend_uses_graph(opt->backend)) {
        if (lp_on) lp_sub = p36_load_prof_now_ns();
        /* An in-process second stage keeps the first stage's BCQ registry and arena. */
        if (g_p36_bcq_live == 0u) p36_gpu_bcq_reset();

        /* Collect sign masks from trunk.safetensors and head.safetensors (e.g. rotated lm_head_cold) */
        bcq_sign_entry *sign_tab = NULL;
        uint32_t n_signs = 0, cap_signs = 0;
        uint32_t *sign_words = NULL;
        uint32_t total_sign_words = 0, cap_sign_words = 0;
        const bcq_st_file *sign_files[2] = { &trunk_st, &head_st };
        for (int sf = 0; sf < 2; sf++) {
            const bcq_st_file *cur_st = sign_files[sf];
            for (uint32_t i = 0; i < cur_st->n_entries; i++) {
                const bcq_st_entry *se = &cur_st->entries[i];
                if (strncmp(se->name, "signs__", 7) != 0) continue;
                uint64_t nb = 0;
                const uint8_t *ptr = bcq_st_ptr(cur_st, se, &nb);
                uint32_t nw = (uint32_t)(nb / 4u);
                if (n_signs == cap_signs) {
                    cap_signs = cap_signs ? cap_signs * 2u : 64u;
                    sign_tab = xrealloc(sign_tab, (size_t)cap_signs * sizeof(*sign_tab));
                }
                snprintf(sign_tab[n_signs].key, sizeof(sign_tab[n_signs].key), "%s", se->name);
                sign_tab[n_signs].word_off = total_sign_words;
                n_signs++;
                if (total_sign_words + nw > cap_sign_words) {
                    cap_sign_words = cap_sign_words ? cap_sign_words * 2u : 4096u;
                    while (total_sign_words + nw > cap_sign_words) cap_sign_words *= 2u;
                    sign_words = xrealloc(sign_words, (size_t)cap_sign_words * sizeof(uint32_t));
                }
                memcpy(sign_words + total_sign_words, ptr, (size_t)nb);
                total_sign_words += nw;
            }
        }
        if (lp_on) {
            lp.host_ns += p36_load_prof_now_ns() - lp_sub;
            lp.host_bytes += (uint64_t)total_sign_words * sizeof(uint32_t);
            lp_sub = p36_load_prof_now_ns();
        }

        /* Plan BCQ Vulkan arena blocks (exact sizing, <= 2 GiB per BO) */
        /* Codebooks, signs, both sets of head tables and the optional draft row list. */
        const size_t plan_cap = (size_t)mf.n_tensors + 2u * P36_N_LAYER + mtp_st.n_entries + 9u;
        uint64_t *plan = xmalloc(plan_cap * sizeof(*plan));
        uint32_t n_plan = 0;
        plan[n_plan++] = P36_BCQ_CB_WORDS * 4u; /* cb_gu */
        plan[n_plan++] = P36_BCQ_CB_WORDS * 4u; /* cb_dn */
        if (v4) plan[n_plan++] = P36_BCQ_CB_V4_WORDS * 4u;
        plan[n_plan++] = total_sign_words ? (uint64_t)total_sign_words * 4u : 4u;
        for (uint32_t i = 0; i < mf.n_tensors; i++) {
            const bcq_tmeta *tm = &mf.tensors[i];
            if (strcmp(tm->codec, "bf16_u16") == 0) continue;
            if (strcmp(tm->codec, "raw") == 0) {
                if (strcmp(tm->name, "hyper_connection_mixer.input_mix_weight_down.weight") != 0 &&
                    strcmp(tm->name, "hyper_connection_mixer.input_mix_weight_up.weight") != 0)
                    continue;
            }
            if (strstr(tm->name, ".block_inject_weight.weight")) continue; /* merged into down */
            if (!bcq_name_in_stage(tm->name, st_lo, st_hi)) continue;   /* another stage's tensor */
            uint64_t sz = tm->nbytes;
            if (strstr(tm->name, ".input_mix_weight_down.weight") && strncmp(tm->name, "layers.", 7) == 0)
                sz += 33280u; /* +4 rows q8r inject */
            plan[n_plan++] = sz;
            total_gpu_bytes += sz;
        }
        /* register_head_bucket splits the permutation into two separately aligned
         * views before the expert blobs. Missing even one view can shift every
         * block boundary and force a 256 MiB fallback block. */
        if (mf.has_hb && st_last) {
            plan[n_plan++] = (uint64_t)mf.hb_n_hot * sizeof(uint32_t);
            plan[n_plan++] = (uint64_t)(P36_N_VOCAB - mf.hb_n_hot) * sizeof(uint32_t);
            total_gpu_bytes += (uint64_t)P36_N_VOCAB * sizeof(uint32_t);
        }
        if (mf.has_fh && st_last) {
            plan[n_plan++] = (uint64_t)mf.fh_n_clusters * P36_N_EMBD * sizeof(uint16_t);
            plan[n_plan++] = (uint64_t)P36_N_VOCAB * sizeof(uint32_t);
            total_gpu_bytes += (uint64_t)mf.fh_n_clusters * P36_N_EMBD * sizeof(uint16_t) +
                               (uint64_t)P36_N_VOCAB * sizeof(uint32_t);
        }
        for (uint32_t il = st_lo; il < st_hi; il++) {
            plan[n_plan++] = mf.layers[il].blob_bytes;
            plan[n_plan++] = 256u * 8u * 4u;
            total_gpu_bytes += mf.layers[il].blob_bytes + 8192u;
        }
        if (has_mtp_file) {
            for (uint32_t i = 0; i < mtp_st.n_entries; i++) {
                const bcq_st_entry *se = &mtp_st.entries[i];
                if (strstr(se->name, "norm") && !strstr(se->name, "down") && !strstr(se->name, "up")) continue;
                uint64_t sz = se->off_end - se->off_start;
                if (sz > 0) plan[n_plan++] = sz;
            }
            /* register_draft_scripts allocates the active hot rows on first use. */
            if (mf.has_hb) plan[n_plan++] = (uint64_t)mf.hb_n_hot * sizeof(uint32_t);
        }
        if (!p36_gpu_bcq_arena_plan(plan, n_plan)) {
            free(plan); free(sign_tab); free(sign_words);
            bcq_st_close(&trunk_st, true);
            free(mf.tensors);
            return false;
        }
        free(plan);
        if (lp_on) {
            lp.vk_ns += p36_load_prof_now_ns() - lp_sub;
            lp_sub = p36_load_prof_now_ns();
        }

        /* Upload codebooks */
        uint32_t cb_gu[P36_BCQ_CB_WORDS] = {0}, cb_dn[P36_BCQ_CB_WORDS] = {0};
        for (int i = 0; i < 16; i++) {
            uint16_t h = p36_f32_to_f16((float)mf.nf4[i]);
            cb_gu[i] = (uint32_t)h;
            cb_dn[i] = (uint32_t)h;
            cb_gu[32 + i] = (uint32_t)p36_f32_to_f16((float)mf.cb_gu_pv2[i][0]) |
                            ((uint32_t)p36_f32_to_f16((float)mf.cb_gu_pv2[i][1]) << 16);
            cb_dn[32 + i] = (uint32_t)p36_f32_to_f16((float)mf.cb_dn_pv2[i][0]) |
                            ((uint32_t)p36_f32_to_f16((float)mf.cb_dn_pv2[i][1]) << 16);
        }
        for (int i = 0; i < 32; i++) {
            cb_gu[64 + i] = (uint32_t)p36_f32_to_f16((float)mf.cb_gu_pv25[i][0]) |
                            ((uint32_t)p36_f32_to_f16((float)mf.cb_gu_pv25[i][1]) << 16);
            cb_dn[64 + i] = (uint32_t)p36_f32_to_f16((float)mf.cb_dn_pv25[i][0]) |
                            ((uint32_t)p36_f32_to_f16((float)mf.cb_dn_pv25[i][1]) << 16);
        }
        /* pv3: 64 entries at [128..191]. A wave32 lane holds entry 128+lane in one register and
         * entry 160+lane in a second; the shaders shuffle both and pick by index bit 5. */
        for (int i = 0; i < 64; i++) {
            cb_gu[128 + i] = (uint32_t)p36_f32_to_f16((float)mf.cb_gu_pv3[i][0]) |
                             ((uint32_t)p36_f32_to_f16((float)mf.cb_gu_pv3[i][1]) << 16);
            cb_dn[128 + i] = (uint32_t)p36_f32_to_f16((float)mf.cb_dn_pv3[i][0]) |
                             ((uint32_t)p36_f32_to_f16((float)mf.cb_dn_pv3[i][1]) << 16);
        }
        if (lp_on) {
            lp.host_ns += p36_load_prof_now_ns() - lp_sub;
            lp.host_bytes += P36_BCQ_CB_WORDS * 2u * sizeof(uint32_t);
            lp_sub = p36_load_prof_now_ns();
        }
        uint32_t cb_v4[P36_BCQ_CB_V4_WORDS] = {0};
        if (v4) {
            static const uint32_t cb_off[3] = { 32u, 64u, 128u };
            memcpy(cb_v4, cb_gu, 16u * sizeof(uint32_t));   /* nf4 */
#define BCQ_F16X2(x, y) ((uint32_t)p36_f32_to_f16((float)(x)) | ((uint32_t)p36_f32_to_f16((float)(y)) << 16))
            for (uint32_t cd = 0; cd < 3u; cd++) {
                for (uint32_t i = 0; i < (16u << cd); i++)
                    cb_v4[cb_off[cd] + i] = BCQ_F16X2(mf.v4_cb[cd][i][0], mf.v4_cb[cd][i][1]);
                for (uint32_t b = 0; b < 256u; b++) {   /* bits 0-1 = scale step, 2-7 = matrix */
                    const double g = mf.v4_grid[b & 3u];
                    double (*m)[2] = mf.v4_m[cd][b >> 2];
                    uint32_t *t = cb_v4 + P36_BCQ_CB_WORDS + cd * 512u + b * 2u;
                    t[0] = BCQ_F16X2(g * m[0][0], g * m[1][0]);
                    t[1] = BCQ_F16X2(g * m[0][1], g * m[1][1]);
                }
            }
#undef BCQ_F16X2
        }
        if (!p36_gpu_bcq_set_codebooks(cb_gu, cb_dn) || (v4 && !p36_gpu_bcq_set_codebooks_v4(cb_v4)) ||
            !p36_gpu_bcq_set_signs(sign_words, total_sign_words)) {
            free(sign_tab); free(sign_words);
            bcq_st_close(&trunk_st, true);
            free(mf.tensors);
            return false;
        }
        free(sign_words);
        if (lp_on) {
            lp.vk_bytes += P36_BCQ_CB_WORDS * 2u * sizeof(uint32_t) +
                           (uint64_t)(total_sign_words ? total_sign_words : 1u) * sizeof(uint32_t);
        }

        /* Upload output_hc_{down,up} (raw F16) into BCQ wave32 F16 dense path (last stage) */
        if (st_last) {
            const bcq_tmeta *td = bcq_mf_find(&mf, "hyper_connection_mixer.input_mix_weight_down.weight");
            const bcq_tmeta *tu = bcq_mf_find(&mf, "hyper_connection_mixer.input_mix_weight_up.weight");
            const bcq_st_entry *sd = td ? bcq_st_find(&trunk_st, td->key) : NULL;
            const bcq_st_entry *su = tu ? bcq_st_find(&trunk_st, tu->key) : NULL;
            if (!sd || !su) p36_die("BCQ: missing output_hc down/up in trunk.safetensors");
            uint64_t bd = 0, bu = 0;
            const uint8_t *pd = bcq_st_ptr(&trunk_st, sd, &bd);
            const uint8_t *pu = bcq_st_ptr(&trunk_st, su, &bu);
            int32_t id_d = p36_gpu_bcq_register_dense(pd, bd, 16u, P36_Q4_HC_LOW_RANK, P36_Q4_HC * P36_N_EMBD, 0, 0, 1, 0, false);
            int32_t id_u = p36_gpu_bcq_register_dense(pu, bu, 16u, P36_Q4_HC * P36_N_EMBD, P36_Q4_HC_LOW_RANK, 0, 0, 1, 0, false);
            if (id_d < 0 || id_u < 0) p36_die("BCQ: GPU upload failed for output_hc F16");
            q->output_hc_down = bcq_add_tensor_slot(&rb, td->name, P36_TENSOR_BCQ_F16, 2,
                                                    P36_Q4_HC * P36_N_EMBD, P36_Q4_HC_LOW_RANK, 0, bd, id_d, false);
            q->output_hc_up   = bcq_add_tensor_slot(&rb, tu->name, P36_TENSOR_BCQ_F16, 2,
                                                    P36_Q4_HC_LOW_RANK, P36_Q4_HC * P36_N_EMBD, 0, bu, id_u, false);
        }

        /* Upload dense BCQ tensors from trunk.safetensors */
        if (st_ple) {
            q->ple_key   = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, "layers.1.ple.key_proj.weight",
                                                   sign_tab, n_signs, P36_N_EMBD, P36_Q4_HC * P36_N_EMBD);
            q->ple_value = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, "layers.1.ple.value_proj.weight",
                                                   sign_tab, n_signs, P36_N_EMBD, P36_N_EMBD);
        }
        for (uint32_t il = st_lo; il < st_hi; il++) {
            p36_layer_weights *l = &w->layer[il];
            p36_qwen4_layer *ql = &q->layer[il];
            char nm1[128], nm2[128];
            snprintf(nm1, sizeof(nm1), "layers.%u.attn_hyper_connection.input_mix_weight_down.weight", il);
            snprintf(nm2, sizeof(nm2), "layers.%u.attn_hyper_connection.block_inject_weight.weight", il);
            ql->hc_attn_down_inject = bcq_upload_merged_hc_down_inject(&rb, &trunk_st, &mf, nm1, nm2);
            snprintf(nm1, sizeof(nm1), "layers.%u.attn_hyper_connection.input_mix_weight_up.weight", il);
            ql->hc_attn_up = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                     P36_Q4_HC_LOW_RANK, P36_Q4_HC * P36_N_EMBD);
            snprintf(nm1, sizeof(nm1), "layers.%u.mlp_hyper_connection.input_mix_weight_down.weight", il);
            snprintf(nm2, sizeof(nm2), "layers.%u.mlp_hyper_connection.block_inject_weight.weight", il);
            ql->hc_ffn_down_inject = bcq_upload_merged_hc_down_inject(&rb, &trunk_st, &mf, nm1, nm2);
            snprintf(nm1, sizeof(nm1), "layers.%u.mlp_hyper_connection.input_mix_weight_up.weight", il);
            ql->hc_ffn_up = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                    P36_Q4_HC_LOW_RANK, P36_Q4_HC * P36_N_EMBD);
            if (l->kind == P36_LAYER_FULL_ATTN) {
                snprintf(nm1, sizeof(nm1), "layers.%u.self_attn.q_proj.weight", il);
                l->attn_q = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                    P36_N_EMBD, P36_N_HEAD * P36_N_HEAD_DIM * 2u);
                snprintf(nm1, sizeof(nm1), "layers.%u.self_attn.k_proj.weight", il);
                l->attn_k = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                    P36_N_EMBD, P36_N_HEAD_KV * P36_N_HEAD_DIM);
                snprintf(nm1, sizeof(nm1), "layers.%u.self_attn.v_proj.weight", il);
                l->attn_v = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                    P36_N_EMBD, P36_N_HEAD_KV * P36_N_VALUE_DIM);
                snprintf(nm1, sizeof(nm1), "layers.%u.self_attn.o_proj.weight", il);
                l->attn_output = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                         P36_N_SSM_INNER, P36_N_EMBD);
                snprintf(nm1, sizeof(nm1), "layers.%u.self_attn.indexer.index_qk_proj.weight", il);
                ql->idx_q_proj = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                         P36_N_EMBD, 640u);
            } else {
                snprintf(nm1, sizeof(nm1), "layers.%u.linear_attn.in_proj_qkv.weight", il);
                l->attn_qkv = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                      P36_N_EMBD, P36_N_SSM_CONV_DIM);
                snprintf(nm1, sizeof(nm1), "layers.%u.linear_attn.in_proj_z.weight", il);
                l->attn_gate = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                       P36_N_EMBD, P36_N_SSM_INNER);
                snprintf(nm1, sizeof(nm1), "layers.%u.linear_attn.in_proj_b.weight", il);
                l->ssm_beta = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                      P36_N_EMBD, P36_N_SSM_DT_RANK);
                snprintf(nm1, sizeof(nm1), "layers.%u.linear_attn.in_proj_a.weight", il);
                l->ssm_alpha = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                       P36_N_EMBD, P36_N_SSM_DT_RANK);
                snprintf(nm1, sizeof(nm1), "layers.%u.linear_attn.out_proj.weight", il);
                l->ssm_out = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                     P36_N_SSM_INNER, P36_N_EMBD);
            }
            snprintf(nm1, sizeof(nm1), "layers.%u.mlp.gate.weight", il);
            l->ffn_gate_inp = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                      P36_N_EMBD, P36_N_EXPERT);
            snprintf(nm1, sizeof(nm1), "layers.%u.mlp.shared_expert_gate.weight", il);
            l->ffn_gate_inp_shexp = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                            P36_N_EMBD, 1u);
            snprintf(nm1, sizeof(nm1), "layers.%u.mlp.shared_expert.gate_proj.weight", il);
            l->ffn_gate_shexp = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                        P36_N_EMBD, P36_N_FF_SHARED);
            snprintf(nm1, sizeof(nm1), "layers.%u.mlp.shared_expert.up_proj.weight", il);
            l->ffn_up_shexp = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                      P36_N_EMBD, P36_N_FF_SHARED);
            snprintf(nm1, sizeof(nm1), "layers.%u.mlp.shared_expert.down_proj.weight", il);
            l->ffn_down_shexp = bcq_upload_dense_tensor(&rb, &trunk_st, &mf, nm1, sign_tab, n_signs,
                                                        P36_N_FF_SHARED, P36_N_EMBD);
        }

        /* Upload lm_head from head.safetensors, then drop its pages from OS page cache (last stage) */
        if (st_last) {
        w->output = bcq_upload_dense_tensor(&rb, &head_st, &mf, "lm_head.weight", sign_tab, n_signs,
                                            P36_N_EMBD, mf.has_hb ? mf.hb_n_hot : P36_N_VOCAB);
        if (mf.has_hb) {
            if (mf.has_fh) p36_die("BCQ: head_bucket and flashhead cannot both be set");
            const uint32_t n_cold = P36_N_VOCAB - mf.hb_n_hot;
            const p36_tensor *cold = bcq_upload_dense_tensor(&rb, &head_st, &mf, mf.hb_cold, sign_tab, n_signs,
                                                             P36_N_EMBD, n_cold);
            const bcq_st_entry *sp = bcq_st_find(&head_st, mf.hb_perm_key);
            uint64_t bp = 0;
            const uint32_t *pp = sp ? (const uint32_t *)bcq_st_ptr(&head_st, sp, &bp) : NULL;
            if (!pp || bp != (uint64_t)P36_N_VOCAB * sizeof(uint32_t))
                p36_die("BCQ: head_bucket perm missing or wrong size in head.safetensors");
            if (!p36_gpu_bcq_register_head_bucket(w->output->bcq_id, cold->bcq_id, pp, P36_N_VOCAB))
                p36_die("BCQ: head_bucket GPU registration failed");
            w->output->dim[1] = P36_N_VOCAB; /* callers see one [K, V] head */
            w->output->elements = (uint64_t)P36_N_EMBD * P36_N_VOCAB;
            fprintf(stderr, "p36: BCQ bucketed lm_head: %u hot q8r + %u cold nf4b rows\n", mf.hb_n_hot, n_cold);
        }
        if (mf.has_fh) {
            const bcq_st_entry *sp = bcq_st_find(&head_st, mf.fh_perm_key);
            const bcq_st_entry *sc = bcq_st_find(&head_st, mf.fh_centroids_key);
            if (!sp || !sc) p36_die("BCQ: missing FlashHead perm/centroids in head.safetensors");
            uint64_t bp = 0, bc = 0;
            const uint32_t *pp = (const uint32_t *)bcq_st_ptr(&head_st, sp, &bp);
            const uint8_t  *pc = bcq_st_ptr(&head_st, sc, &bc);
            if (bp != (uint64_t)P36_N_VOCAB * sizeof(uint32_t) ||
                bc != (uint64_t)mf.fh_n_clusters * P36_N_EMBD * sizeof(uint16_t)) {
                p36_die("BCQ: FlashHead perm/centroids size mismatch");
            }
            if (!p36_gpu_bcq_register_flashhead(w->output->bcq_id, pp, P36_N_VOCAB,
                                                pc, mf.fh_n_clusters, P36_N_EMBD)) {
                p36_die("BCQ: FlashHead GPU registration failed");
            }
            fprintf(stderr, "p36: BCQ FlashHead registered (%u clusters x %u rows, %.2f MiB overhead)\n",
                    mf.fh_n_clusters, mf.fh_cluster_size, (double)(bp + bc) / 1048576.0);
        }
        if (lp_on) {
            lp.vk_ns += p36_load_prof_now_ns() - lp_sub;
            lp_sub = p36_load_prof_now_ns();
        }
        {
            const bcq_tmeta *cold_tm = mf.has_hb ? bcq_mf_find(&mf, mf.hb_cold) : NULL;
            const char *drop_keys[6] = { "lm_head", mf.has_fh ? mf.fh_perm_key : NULL,
                                         mf.has_fh ? mf.fh_centroids_key : NULL,
                                         mf.has_hb ? mf.hb_perm_key : NULL, cold_tm ? cold_tm->key : NULL,
                                         (cold_tm && cold_tm->rotate && cold_tm->signs_key[0]) ? cold_tm->signs_key : NULL };
            for (int dk = 0; dk < 6; dk++) {
                if (!drop_keys[dk]) continue;
                const bcq_st_entry *se = bcq_st_find(&head_st, drop_keys[dk]);
                if (se) {
#ifdef MADV_DONTNEED
                    uintptr_t pg = (uintptr_t)sysconf(_SC_PAGESIZE);
                    uintptr_t a0 = ((uintptr_t)(head_st.map + head_st.data_base + se->off_start) + pg - 1u) & ~(pg - 1u);
                    uintptr_t a1 = ((uintptr_t)(head_st.map + head_st.data_base + se->off_end)) & ~(pg - 1u);
                    if (a1 > a0) (void)madvise((void *)a0, (size_t)(a1 - a0), MADV_DONTNEED);
#endif
#ifdef POSIX_FADV_DONTNEED
                    (void)posix_fadvise(head_st.fd, (off_t)(head_st.data_base + se->off_start),
                                        (off_t)(se->off_end - se->off_start), POSIX_FADV_DONTNEED);
#endif
                }
            }
        }
        }

        /* Release trunk.safetensors before streaming experts into VRAM */
        bcq_st_close(&trunk_st, true);
        if (lp_on) lp.shard_ns += p36_load_prof_now_ns() - lp_sub;

        /* Stream this stage's experts_LL.safetensors -> VRAM -> munmap+fadvise (one file per layer) */
        char *epath = xmalloc(dlen + 64);
        for (uint32_t il = st_lo; il < st_hi; il++) {
            const bcq_lmeta *lm = &mf.layers[il];
            snprintf(epath, dlen + 64, "%s/%s", dir, lm->experts_file);
            bcq_st_file est;
            if (lp_on) lp_sub = p36_load_prof_now_ns();
            if (!bcq_st_open(&est, epath)) {
                fprintf(stderr, "p36: BCQ: cannot open %s\n", epath);
                free(epath); free(sign_tab); free(mf.tensors);
                return false;
            }
            const bcq_st_entry *sb = bcq_st_find(&est, "blob");
            const bcq_st_entry *se = bcq_st_find(&est, "expert_table");
            if (!sb || !se) {
                fprintf(stderr, "p36: BCQ: missing blob/expert_table in %s\n", epath);
                bcq_st_close(&est, true); free(epath); free(sign_tab); free(mf.tensors);
                return false;
            }
            uint64_t bbytes = 0, ebytes = 0;
            const uint8_t *bptr = bcq_st_ptr(&est, sb, &bbytes);
            const uint32_t *eptr = (const uint32_t *)bcq_st_ptr(&est, se, &ebytes);
            if (ebytes != P36_N_EXPERT * 8u * sizeof(uint32_t)) {
                fprintf(stderr, "p36: BCQ: bad expert_table size in %s\n", epath);
                bcq_st_close(&est, true); free(epath); free(sign_tab); free(mf.tensors);
                return false;
            }
            /* Per-expert byte spans from the table itself: expert `ex` owns words [gu, dn) for gate_up
             * and [dn, next expert's gu) for down, so the layer totals are exact without a second
             * metadata pass. Profiler accounting only; the dedup gate_up kernel reads fewer. */
            uint64_t gu_bytes = 0, dn_bytes = 0;
            for (uint32_t ex = 0; ex < P36_N_EXPERT; ex++) {
                const uint64_t gu_w = eptr[ex * 8u + 1u];
                const uint64_t dn_w = eptr[ex * 8u + 5u];
                const uint64_t nx_w = (ex + 1u < P36_N_EXPERT) ? eptr[(ex + 1u) * 8u + 1u] : (bbytes >> 2u);
                gu_bytes += (dn_w - gu_w) * 4u;
                dn_bytes += (nx_w - dn_w) * 4u;
            }
            /* Strict expert codec validation. Bit 8 of the codec id is the V5-2A expert-scale flag (u8 group
             * scales + f16 row super-scale); the low byte stays the codec id. */
            for (uint32_t ex = 0; ex < P36_N_EXPERT; ex++) {
                uint32_t c_gu = eptr[ex * 8u + 0u] & 0xffu;
                uint32_t c_dn = eptr[ex * 8u + 4u] & 0xffu;
                /* 2 = pv2, 3 = pv25, 4 = pv3, 6 = nf4b: the codecs bcq_moe_*.comp decode */
                if (((c_gu < 2u || c_gu > 4u) && c_gu != 6u) ||
                    ((c_dn < 2u || c_dn > 4u) && c_dn != 6u)) {
                    fprintf(stderr, "p36: BCQ: unknown expert codec in layer %u expert %u (gu=%u dn=%u)\n",
                            il, ex, c_gu, c_dn);
                    bcq_st_close(&est, true); free(epath); free(sign_tab); free(mf.tensors);
                    return false;
                }
                /* Version 2: u8 scales everywhere, the v4 flag on each pair expert, and its tables present. Version 1: no flag. */
                for (uint32_t p = 0; p < 8u; p += 4u) {
                    const uint32_t raw = eptr[ex * 8u + p], cd = raw & 0xffu;
                    const bool pair = cd != 6u;
                    if (((raw & P36_BCQ_ET_V4) != 0u) == (v4 && pair) &&
                        (!v4 || ((raw & P36_BCQ_ET_U8) && (mf.v4_have & 64u) && (!pair || ((mf.v4_have >> (cd - 2u)) & 9u) == 9u))))
                        continue;
                    fprintf(stderr, "p36: BCQ: expert codec word 0x%x in layer %u expert %u does not fit format_version %" PRId64 "\n",
                            raw, il, ex, mf.format_version);
                    bcq_st_close(&est, true); free(epath); free(sign_tab); free(mf.tensors);
                    return false;
                }
            }
            uint32_t gu_soff = lm->gu_rot ? bcq_find_signs_off(sign_tab, n_signs, lm->gu_signs_key, true) : 0u;
            uint32_t dn_soff = lm->dn_rot ? bcq_find_signs_off(sign_tab, n_signs, lm->dn_signs_key, true) : 0u;
            if (lp_on) {
                lp.shard_ns += p36_load_prof_now_ns() - lp_sub;
                lp.shard_bytes += est.file_size;
                lp_sub = p36_load_prof_now_ns();
            }
            int rok = p36_gpu_bcq_register_moe_layer(il, bptr, bbytes, eptr, P36_N_EXPERT * 8u,
                                                     P36_N_EMBD, P36_N_FF_EXP,
                                                     gu_bytes, dn_bytes,
                                                     gu_soff, lm->gu_rot, dn_soff, lm->dn_rot);
            if (lp_on) {
                lp.vk_ns += p36_load_prof_now_ns() - lp_sub;
                lp_sub = p36_load_prof_now_ns();
            }
            bcq_st_close(&est, true);
            if (lp_on) lp.shard_ns += p36_load_prof_now_ns() - lp_sub;
            if (!rok) {
                fprintf(stderr, "p36: BCQ: GPU upload failed for layer %u experts\n", il);
                free(epath); free(sign_tab); free(mf.tensors);
                return false;
            }
        }
        if (lp_on) {
            lp.vk_bytes += total_gpu_bytes;
            p36_gpu_bcq_upload_prof_dump("bcq_vk_upload");
        }
        free(epath);
        free(sign_tab);

        /* Upload optional Qwen4 BCQ MTP companion pack into VRAM */
        if (has_mtp_file) {
            if (lp_on) lp_sub = p36_load_prof_now_ns();
            uint64_t mtp_gpu_bytes = 0;
            p36_layer_weights *ml = &q->mtp_layer;
            p36_qwen4_layer *mql = &q->layer[P36_N_LAYER];

            /* MTP head HC mixer down/up (raw F16) */
            {
                const bcq_st_entry *sd = bcq_st_find(&mtp_st, "mtp__hyper_connection_mixer__input_mix_weight_down__weight");
                const bcq_st_entry *su = bcq_st_find(&mtp_st, "mtp__hyper_connection_mixer__input_mix_weight_up__weight");
                if (!sd || !su) p36_die("BCQ MTP: missing head HC down/up");
                uint64_t bd = 0, bu = 0;
                const uint8_t *pd = bcq_st_ptr(&mtp_st, sd, &bd);
                const uint8_t *pu = bcq_st_ptr(&mtp_st, su, &bu);
                int32_t id_d = p36_gpu_bcq_register_dense(pd, bd, 16u, P36_Q4_HC_LOW_RANK, P36_Q4_HC * P36_N_EMBD, 0, 0, 1, 0, false);
                int32_t id_u = p36_gpu_bcq_register_dense(pu, bu, 16u, P36_Q4_HC * P36_N_EMBD, P36_Q4_HC_LOW_RANK, 0, 0, 1, 0, false);
                if (id_d < 0 || id_u < 0) p36_die("BCQ MTP: GPU upload failed for head HC F16");
                q->mtp_head_hc_down = bcq_add_tensor_slot(&rb, "mtp.head_hc.down", P36_TENSOR_BCQ_F16, 2,
                                                          P36_Q4_HC * P36_N_EMBD, P36_Q4_HC_LOW_RANK, 0, bd, id_d, false);
                q->mtp_head_hc_up   = bcq_add_tensor_slot(&rb, "mtp.head_hc.up", P36_TENSOR_BCQ_F16, 2,
                                                          P36_Q4_HC_LOW_RANK, P36_Q4_HC * P36_N_EMBD, 0, bu, id_u, false);
                mtp_gpu_bytes += bd + bu;
            }
            q->mtp_fc_emb = bcq_mtp_upload_dense(&rb, &mtp_st, "mtp__fc_embedding__weight", P36_N_EMBD, P36_N_EMBD, &mtp_gpu_bytes);
            q->mtp_fc_h   = bcq_mtp_upload_dense(&rb, &mtp_st, "mtp__fc_hidden__weight", P36_N_EMBD, P36_N_EMBD, &mtp_gpu_bytes);
            mql->hc_attn_down_inject = bcq_mtp_upload_merged_hc(&rb, &mtp_st,
                "mtp__layers__0__attn_hyper_connection__input_mix_weight_down__weight",
                "mtp__layers__0__attn_hyper_connection__block_inject_weight__weight", &mtp_gpu_bytes);
            mql->hc_attn_up = bcq_mtp_upload_dense(&rb, &mtp_st,
                "mtp__layers__0__attn_hyper_connection__input_mix_weight_up__weight",
                P36_Q4_HC_LOW_RANK, P36_Q4_HC * P36_N_EMBD, &mtp_gpu_bytes);
            mql->hc_ffn_down_inject = bcq_mtp_upload_merged_hc(&rb, &mtp_st,
                "mtp__layers__0__mlp_hyper_connection__input_mix_weight_down__weight",
                "mtp__layers__0__mlp_hyper_connection__block_inject_weight__weight", &mtp_gpu_bytes);
            mql->hc_ffn_up = bcq_mtp_upload_dense(&rb, &mtp_st,
                "mtp__layers__0__mlp_hyper_connection__input_mix_weight_up__weight",
                P36_Q4_HC_LOW_RANK, P36_Q4_HC * P36_N_EMBD, &mtp_gpu_bytes);
            ml->attn_q = bcq_mtp_upload_dense(&rb, &mtp_st, "mtp__layers__0__self_attn__q_proj__weight",
                P36_N_EMBD, P36_N_HEAD * P36_N_HEAD_DIM * 2u, &mtp_gpu_bytes);
            ml->attn_k = bcq_mtp_upload_dense(&rb, &mtp_st, "mtp__layers__0__self_attn__k_proj__weight",
                P36_N_EMBD, P36_N_HEAD_KV * P36_N_HEAD_DIM, &mtp_gpu_bytes);
            ml->attn_v = bcq_mtp_upload_dense(&rb, &mtp_st, "mtp__layers__0__self_attn__v_proj__weight",
                P36_N_EMBD, P36_N_HEAD_KV * P36_N_VALUE_DIM, &mtp_gpu_bytes);
            ml->attn_output = bcq_mtp_upload_dense(&rb, &mtp_st, "mtp__layers__0__self_attn__o_proj__weight",
                P36_N_SSM_INNER, P36_N_EMBD, &mtp_gpu_bytes);
            mql->idx_q_proj = bcq_mtp_upload_dense(&rb, &mtp_st, "mtp__layers__0__self_attn__indexer__index_qk_proj__weight",
                P36_N_EMBD, 640u, &mtp_gpu_bytes);
            ml->ffn_gate_inp = bcq_mtp_upload_dense(&rb, &mtp_st, "mtp__layers__0__mlp__gate__weight",
                P36_N_EMBD, P36_N_EXPERT, &mtp_gpu_bytes);
            ml->ffn_gate_inp_shexp = bcq_mtp_upload_dense(&rb, &mtp_st, "mtp__layers__0__mlp__shared_expert_gate__weight",
                P36_N_EMBD, 1u, &mtp_gpu_bytes);
            ml->ffn_gate_shexp = bcq_mtp_upload_dense(&rb, &mtp_st, "mtp__layers__0__mlp__shared_expert__gate_proj__weight",
                P36_N_EMBD, P36_N_FF_SHARED, &mtp_gpu_bytes);
            ml->ffn_up_shexp = bcq_mtp_upload_dense(&rb, &mtp_st, "mtp__layers__0__mlp__shared_expert__up_proj__weight",
                P36_N_EMBD, P36_N_FF_SHARED, &mtp_gpu_bytes);
            ml->ffn_down_shexp = bcq_mtp_upload_dense(&rb, &mtp_st, "mtp__layers__0__mlp__shared_expert__down_proj__weight",
                P36_N_FF_SHARED, P36_N_EMBD, &mtp_gpu_bytes);

            /* MTP routed experts -> layer P36_N_LAYER (40) + dedicated sign buffer */
            const bcq_st_entry *sb = bcq_st_find(&mtp_st, "blob");
            const bcq_st_entry *se = bcq_st_find(&mtp_st, "expert_table");
            const bcq_st_entry *sg = bcq_st_find(&mtp_st, "signs__401001__2048");
            const bcq_st_entry *sd = bcq_st_find(&mtp_st, "signs__401002__512");
            if (!sb || !se || !sg || !sd) p36_die("BCQ MTP: missing blob/expert_table/signs");
            uint64_t bbytes = 0, ebytes = 0, gbytes = 0, dbytes = 0;
            const uint8_t  *bptr = bcq_st_ptr(&mtp_st, sb, &bbytes);
            const uint32_t *eptr = (const uint32_t *)bcq_st_ptr(&mtp_st, se, &ebytes);
            const uint32_t *gptr = (const uint32_t *)bcq_st_ptr(&mtp_st, sg, &gbytes);
            const uint32_t *dptr = (const uint32_t *)bcq_st_ptr(&mtp_st, sd, &dbytes);
            if (ebytes != P36_N_EXPERT * 8u * sizeof(uint32_t) || gbytes != 64u * 4u || dbytes != 16u * 4u)
                p36_die("BCQ MTP: bad expert_table or signs size");
            uint32_t mtp_signs[80];
            memcpy(mtp_signs,      gptr, 64u * sizeof(uint32_t));
            memcpy(mtp_signs + 64, dptr, 16u * sizeof(uint32_t));
            /* The MTP layer's expert blob is split the same way: gate_up [gu, dn), down [dn, next gu). */
            uint64_t mtp_gu_bytes = 0, mtp_dn_bytes = 0;
            for (uint32_t ex = 0; ex < P36_N_EXPERT; ex++) {
                const uint64_t gu_w = eptr[ex * 8u + 1u];
                const uint64_t dn_w = eptr[ex * 8u + 5u];
                const uint64_t nx_w = (ex + 1u < P36_N_EXPERT) ? eptr[(ex + 1u) * 8u + 1u] : (bbytes >> 2u);
                mtp_gu_bytes += (dn_w - gu_w) * 4u;
                mtp_dn_bytes += (nx_w - dn_w) * 4u;
            }
            if (!p36_gpu_bcq_register_moe_layer(P36_N_LAYER, bptr, bbytes, eptr, P36_N_EXPERT * 8u,
                                                P36_N_EMBD, P36_N_FF_EXP,
                                                mtp_gu_bytes, mtp_dn_bytes, 0u, true, 64u, true) ||
                !p36_gpu_bcq_set_moe_signs(P36_N_LAYER, mtp_signs, 80u)) {
                p36_die("BCQ MTP: GPU upload failed for MTP experts");
            }
            mtp_gpu_bytes += bbytes + ebytes + sizeof(mtp_signs);
            total_gpu_bytes += mtp_gpu_bytes;
            bcq_st_close(&mtp_st, true);
            q->mtp_bcq_ready = true;
            e->mtp_ready = true;
            e->mtp_model = e->model;
            e->mtp_model.owned = false;
            fprintf(stderr, "p36: BCQ MTP loaded: %s (%.1f MiB GPU weights, draft=%d, margin=%.2f)\n",
                    mtp_path_buf, (double)mtp_gpu_bytes / 1048576.0, e->mtp_draft_tokens, e->mtp_margin);
            free(mtp_path_buf);
            mtp_path_buf = NULL;
            if (lp_on) {
                lp.mtp_ns += p36_load_prof_now_ns() - lp_sub;
                p36_gpu_bcq_upload_prof_dump("bcq_mtp_load");
            }
        }
    } else {
        if (lp_on) lp_sub = p36_load_prof_now_ns();
        bcq_st_close(&trunk_st, false);
        if (lp_on) lp.shard_ns += p36_load_prof_now_ns() - lp_sub;
        if (has_mtp_file) bcq_st_close(&mtp_st, false);
        free(mtp_path_buf);
    }
#else
    if (lp_on) lp_sub = p36_load_prof_now_ns();
    bcq_st_close(&trunk_st, false);
    if (lp_on) lp.shard_ns += p36_load_prof_now_ns() - lp_sub;
#endif

    /* Free safetensors entry metadata for head_st WITHOUT unmapping head_st.map (owned by e->model) */
    for (uint32_t i = 0; i < head_st.n_entries; i++) free(head_st.entries[i].name);
    free(head_st.entries);

    /* Attach tensor table to e->model */
    e->model.tensors = rb.tensors;
    e->model.n_tensors = rb.n_tensors;
    e->routed_quant_bits = 3;
    e->expert_weights_scale = 1.0f;
    e->mtp_expert_weights_scale = 1.0f;

    /* Map optional ple_ngram.bin (host-only random mmap), stage with the PLE layer only */
    if (mf.has_ple && st_ple && ple_verdict == P36_BCQ_PLE_OK) {
        if (lp_on) lp_sub = p36_load_prof_now_ns();
        char *ppath = xmalloc(dlen + 64);
        snprintf(ppath, dlen + 64, "%s/%s", dir, mf.ple_file);
        int pfd = open(ppath, O_RDONLY);
        if (pfd >= 0) {
            struct stat psb;
            if (fstat(pfd, &psb) == 0 && (uint64_t)psb.st_size >= mf.ple_offset + mf.ple_size_bytes) {
                void *pmap = mmap(NULL, (size_t)psb.st_size, PROT_READ, MAP_PRIVATE, pfd, 0);
                if (pmap != MAP_FAILED) {
                    q->ple_model.fd = pfd;
                    q->ple_model.map = (const uint8_t *)pmap;
                    q->ple_model.map_len = (uint64_t)psb.st_size;
                    q->ple_model.size = (uint64_t)psb.st_size;
                    q->ple_model.file_size = (uint64_t)psb.st_size;
                    q->ple_model.owned = true;
                    q->ple_model.n_tensors = 1;
                    q->ple_model.tensors = xcalloc(1, sizeof(p36_tensor));
                    uint32_t ptype = strcmp(mf.ple_codec, "q8") == 0 ? P36_TENSOR_BCQ_PLE_Q8
                                  : strcmp(mf.ple_codec, "q8_0") == 0 ? P36_TENSOR_Q8_0
                                  : strcmp(mf.ple_codec, "bf16") == 0 ? P36_TENSOR_BCQ_PLE_BF16 : P36_TENSOR_BCQ_PLE_Q4;
                    q->ple_model.tensors[0] = (p36_tensor){
                        .ndim = 2,
                        .dim = { mf.ple_dim, mf.ple_rows },
                        .type = ptype,
                        .abs_offset = mf.ple_offset,
                        .elements = (uint64_t)mf.ple_dim * mf.ple_rows,
                        .bytes = mf.ple_size_bytes,
                    };
                    q->ple_table = &q->ple_model.tensors[0];
#ifdef MADV_RANDOM
                    madvise(pmap, (size_t)psb.st_size, MADV_RANDOM);
#endif
                    fprintf(stderr, "p36: BCQ PLE n-gram table mapped (%s): %" PRIu64 " rows (%.2f GiB, CPU mmap)\n",
                            mf.ple_codec, mf.ple_rows, (double)mf.ple_size_bytes / 1073741824.0);
                    if (lp_on) lp.ple_bytes = mf.ple_size_bytes;
                } else {
                    close(pfd);
                    fprintf(stderr, "p36: BCQ: cannot mmap %s\n", ppath);
                    if (!p36_bcq_ple_allow_missing()) { free(ppath); free(mf.tensors); return false; }
                }
            } else {
                close(pfd);
                fprintf(stderr, "p36: BCQ: %s changed size after the check\n", ppath);
                if (!p36_bcq_ple_allow_missing()) { free(ppath); free(mf.tensors); return false; }
            }
        } else {
            fprintf(stderr, "p36: BCQ: cannot open %s\n", ppath);
            if (!p36_bcq_ple_allow_missing()) { free(ppath); free(mf.tensors); return false; }
        }
        free(ppath);
        if (lp_on) lp.ple_ns += p36_load_prof_now_ns() - lp_sub;
    }

#ifndef P36_NO_GPU
    if (p36_backend_uses_graph(opt->backend)) {
        p36_gpu_set_quality(opt->quality);
        if (lp_on) lp_sub = p36_load_prof_now_ns();
        p36_gpu_set_dense_model(false);
        if (lp_on) lp.shaders_ns += p36_load_prof_now_ns() - lp_sub;
        p36_gpu_set_recurrent_gate_sigmoid(1);
        p36_gpu_set_recurrent_group_interleaved(1);
        p36_gpu_set_attn_span_auto(true);
        p36_gpu_set_ssd_streaming(false);
        /* Prewarm the ~11 MiB raw host arena (norms, conv1d, output_hc F16) into p36_vk.arena */
        if (lp_on) lp_sub = p36_load_prof_now_ns();
        if (!p36_vulkan_set_model_spans(e)) {
            free(mf.tensors);
            return false;
        }
        p36_vulkan_prewarm_weights(e);
        if (!p36_gpu_finish_model_cache()) {
            free(mf.tensors);
            return false;
        }
        if (lp_on) {
            lp.vk_ns += p36_load_prof_now_ns() - lp_sub;
            lp.vk_bytes += e->model.bcq_raw_size;
        }
        fprintf(stderr, "p36: BCQ model loaded: %s (%.2f GiB GPU weights + %.1f MiB raw arena in %.2fs)\n",
                e->model.bcq_model_name,
                (double)total_gpu_bytes / 1073741824.0,
                (double)e->model.bcq_raw_size / 1048576.0,
                p36_now_sec() - t0);
    }
#endif
    bcq_load_prof_finish(&lp, total_gpu_bytes + e->model.bcq_raw_size);
    if (q_keep) {
        bcq_qwen4_merge_other(q, q_keep, st_lo, st_hi);
        free(q_keep);
    }
    g_p36_bcq_live++;
    free(mf.tensors);
    return true;
}

static void p36_bcq_model_close(p36_model *m) {
    if (!m || !m->is_bcq) return;
    if (!m->owned) return;
    if (g_p36_bcq_live > 0u) g_p36_bcq_live--;
    if (g_p36_bcq_live == 0u) g_p36_qwen4.mtp_bcq_ready = false;
    if (m->bcq_head_map) {
        munmap((void *)m->bcq_head_map, (size_t)m->bcq_head_size);
        m->bcq_head_map = NULL;
    }
    if (m->bcq_head_fd >= 0) {
        close(m->bcq_head_fd);
        m->bcq_head_fd = -1;
    }
    for (uint64_t i = 0; i < m->n_tensors; i++) {
        free((void *)m->tensors[i].name.ptr);
    }
    free(m->tensors);
    free(m->bcq_raw_arena);
    free(m->bcq_dir);
    free(m->bcq_model_name);
    memset(m, 0, sizeof(*m));
    m->fd = -1;
    m->bcq_head_fd = -1;
}

/* Open a BCQ-native mmproj safetensors sidecar (produced by scripts/mmproj_to_bcq.py).
 * Keeps e->vision_model.is_bcq = false so model_close() simply frees tensors and
 * unmaps the file; tensor name pointers reference the mapped JSON header directly. */
static bool p36_vision_model_open_bcq(p36_engine *e, const char *path) {
    p36_model *m = &e->vision_model;
    memset(m, 0, sizeof(*m));
    m->fd = -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "p36: cannot open BCQ vision sidecar: %s\n", path);
        return false;
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < 16) {
        close(fd);
        return false;
    }
    uint64_t fsz = (uint64_t)sb.st_size;
    void *map = mmap(NULL, (size_t)fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        close(fd);
        return false;
    }
    const uint8_t *base = (const uint8_t *)map;
    uint64_t hdr_len = 0;
    memcpy(&hdr_len, base, 8);
    if (hdr_len < 2 || 8u + hdr_len > fsz) {
        munmap(map, (size_t)fsz);
        close(fd);
        return false;
    }
    uint64_t data_base = 8u + hdr_len;
    const char *hdr = (const char *)(base + 8);
    const char *hdr_end = hdr + hdr_len;

    bcq_jcur c = { hdr, hdr_end };
    if (!bcq_j_eat(&c, '{')) {
        munmap(map, (size_t)fsz);
        close(fd);
        return false;
    }

    char fmt_ver[16] = {0}, arch[32] = {0}, proj[64] = {0};
    char *specs_json = NULL;
    size_t specs_cap = 0, specs_len = 0;
    uint32_t v_embd = 0, v_ff = 0, v_ff_pad = 0, v_layers = 0, v_heads = 0;
    uint32_t v_patch = 0, v_merge = 0, v_proj_dim = 0;
    float v_eps = 1.0e-6f;

    uint64_t cap = 64, nt = 0;
    p36_tensor *ts = calloc((size_t)cap, sizeof(*ts));
    if (!ts) {
        munmap(map, (size_t)fsz);
        close(fd);
        return false;
    }
    bool ok = true;
    char *kbuf = NULL, *vbuf = NULL;
    size_t kcap = 0, vcap = 0;
    if (!bcq_j_eat(&c, '}')) {
        for (;;) {
            bcq_j_ws(&c);
            if (c.p >= c.end || *c.p != '"') { ok = false; break; }
            const char *kstart = c.p + 1;
            size_t klen = 0;
            if (!bcq_j_str_buf(&c, &kbuf, &kcap, &klen) || !bcq_j_eat(&c, ':')) { ok = false; break; }
            if (strcmp(kbuf, "__metadata__") == 0) {
                if (!bcq_j_eat(&c, '{')) { ok = false; break; }
                if (!bcq_j_eat(&c, '}')) {
                    char *mk = NULL;
                    size_t mkcap = 0;
                    for (;;) {
                        size_t mklen = 0, mvlen = 0;
                        if (!bcq_j_str_buf(&c, &mk, &mkcap, &mklen) || !bcq_j_eat(&c, ':')) { ok = false; break; }
                        if (strcmp(mk, "bcq_specs") == 0) {
                            if (!bcq_j_str_buf(&c, &specs_json, &specs_cap, &specs_len)) { ok = false; break; }
                        } else {
                            if (!bcq_j_str_buf(&c, &vbuf, &vcap, &mvlen)) { ok = false; break; }
                            if (strcmp(mk, "bcq_vision_format") == 0) snprintf(fmt_ver, sizeof(fmt_ver), "%s", vbuf);
                            else if (strcmp(mk, "general.architecture") == 0) snprintf(arch, sizeof(arch), "%s", vbuf);
                            else if (strcmp(mk, "clip.projector_type") == 0) snprintf(proj, sizeof(proj), "%s", vbuf);
                            else if (strcmp(mk, "clip.vision.embedding_length") == 0) v_embd = (uint32_t)strtoul(vbuf, NULL, 10);
                            else if (strcmp(mk, "clip.vision.feed_forward_length") == 0) v_ff = (uint32_t)strtoul(vbuf, NULL, 10);
                            else if (strcmp(mk, "clip.vision.feed_forward_padded") == 0) v_ff_pad = (uint32_t)strtoul(vbuf, NULL, 10);
                            else if (strcmp(mk, "clip.vision.block_count") == 0) v_layers = (uint32_t)strtoul(vbuf, NULL, 10);
                            else if (strcmp(mk, "clip.vision.attention.head_count") == 0) v_heads = (uint32_t)strtoul(vbuf, NULL, 10);
                            else if (strcmp(mk, "clip.vision.patch_size") == 0) v_patch = (uint32_t)strtoul(vbuf, NULL, 10);
                            else if (strcmp(mk, "clip.vision.spatial_merge_size") == 0) v_merge = (uint32_t)strtoul(vbuf, NULL, 10);
                            else if (strcmp(mk, "clip.vision.projection_dim") == 0) v_proj_dim = (uint32_t)strtoul(vbuf, NULL, 10);
                            else if (strcmp(mk, "clip.vision.attention.layer_norm_epsilon") == 0) v_eps = strtof(vbuf, NULL);
                        }
                        if (bcq_j_eat(&c, ',')) continue;
                        if (!bcq_j_eat(&c, '}')) ok = false;
                        break;
                    }
                    free(mk);
                    if (!ok) break;
                }
            } else {
                if (nt == cap) {
                    cap *= 2u;
                    ts = xrealloc(ts, (size_t)cap * sizeof(*ts));
                }
                p36_tensor *t = &ts[nt];
                memset(t, 0, sizeof(*t));
                t->name.ptr = kstart;
                t->name.len = klen;
                char dtype[16] = {0};
                uint64_t rshape[4] = {0};
                uint32_t nd = 0;
                uint64_t o0 = 0, o1 = 0;
                if (!bcq_j_eat(&c, '{')) { ok = false; break; }
                if (!bcq_j_eat(&c, '}')) {
                    char *fk = NULL;
                    size_t fkcap = 0;
                    for (;;) {
                        size_t fklen = 0;
                        if (!bcq_j_str_buf(&c, &fk, &fkcap, &fklen) || !bcq_j_eat(&c, ':')) { ok = false; break; }
                        if (strcmp(fk, "dtype") == 0) {
                            if (!bcq_j_str_fixed(&c, dtype, sizeof(dtype))) { ok = false; break; }
                        } else if (strcmp(fk, "shape") == 0) {
                            if (!bcq_j_eat(&c, '[')) { ok = false; break; }
                            if (!bcq_j_eat(&c, ']')) {
                                for (;;) {
                                    int64_t dv = 0;
                                    if (!bcq_j_i64(&c, &dv) || dv < 0) { ok = false; break; }
                                    if (nd < 4u) rshape[nd++] = (uint64_t)dv;
                                    if (bcq_j_eat(&c, ',')) continue;
                                    if (!bcq_j_eat(&c, ']')) ok = false;
                                    break;
                                }
                                if (!ok) break;
                            }
                        } else if (strcmp(fk, "data_offsets") == 0) {
                            int64_t a = 0, b = 0;
                            if (!bcq_j_eat(&c, '[') || !bcq_j_i64(&c, &a) || !bcq_j_eat(&c, ',') ||
                                !bcq_j_i64(&c, &b) || !bcq_j_eat(&c, ']') || a < 0 || b < a) {
                                ok = false;
                                break;
                            }
                            o0 = (uint64_t)a;
                            o1 = (uint64_t)b;
                        } else if (!bcq_j_skip(&c)) {
                            ok = false;
                            break;
                        }
                        if (bcq_j_eat(&c, ',')) continue;
                        if (!bcq_j_eat(&c, '}')) ok = false;
                        break;
                    }
                    free(fk);
                    if (!ok) break;
                }
                if (data_base + o1 > fsz) { ok = false; break; }
                t->abs_offset = data_base + o0;
                t->bytes = o1 - o0;
                if (strcmp(dtype, "F32") == 0) t->type = P36_TENSOR_F32;
                else if (strcmp(dtype, "F16") == 0) t->type = P36_TENSOR_F16;
                else if (strcmp(dtype, "U8") == 0) t->type = P36_TENSOR_BCQ_Q8R;
                else { ok = false; break; }
                /* Reverse outermost-first safetensors shape -> GGUF dim[0]=in, dim[1]=out. */
                t->ndim = nd;
                uint64_t elems = 1u;
                for (uint32_t i = 0; i < nd; i++) {
                    t->dim[i] = rshape[nd - 1u - i];
                    elems *= t->dim[i];
                }
                t->elements = elems;
                if (t->bytes > m->max_tensor_bytes) m->max_tensor_bytes = t->bytes;
                nt++;
            }
            if (bcq_j_eat(&c, ',')) continue;
            if (!bcq_j_eat(&c, '}')) ok = false;
            break;
        }
    }
    free(kbuf);
    free(vbuf);

    /* Apply bcq_specs: {name: [codec_id, in_dim, out_dim, sc_off_w], ...}. */
    if (ok && specs_json && specs_len > 0) {
        bcq_jcur sc = { specs_json, specs_json + specs_len };
        char *sk = NULL;
        size_t skcap = 0;
        if (!bcq_j_eat(&sc, '{')) ok = false;
        else if (!bcq_j_eat(&sc, '}')) {
            for (;;) {
                size_t sklen = 0;
                int64_t cid = 0, ind = 0, outd = 0, scw = 0, hiw = 0, lpr = 1;
                if (!bcq_j_str_buf(&sc, &sk, &skcap, &sklen) || !bcq_j_eat(&sc, ':') ||
                    !bcq_j_eat(&sc, '[') || !bcq_j_i64(&sc, &cid) || !bcq_j_eat(&sc, ',') ||
                    !bcq_j_i64(&sc, &ind) || !bcq_j_eat(&sc, ',') ||
                    !bcq_j_i64(&sc, &outd) || !bcq_j_eat(&sc, ',') ||
                    !bcq_j_i64(&sc, &scw)) {
                    ok = false;
                    break;
                }
                if (bcq_j_eat(&sc, ',')) {
                    if (!bcq_j_i64(&sc, &hiw) || !bcq_j_eat(&sc, ',') ||
                        !bcq_j_i64(&sc, &lpr) || !bcq_j_eat(&sc, ']')) {
                        ok = false;
                        break;
                    }
                } else if (!bcq_j_eat(&sc, ']')) {
                    ok = false;
                    break;
                }
                if ((cid != 7 && cid != 8) || ind <= 0 || outd <= 0 || (ind & 127) != 0) {
                    fprintf(stderr, "p36: BCQ vision unsupported codec/shape for %s (cid=%lld in=%lld out=%lld)\n",
                            sk, (long long)cid, (long long)ind, (long long)outd);
                    ok = false;
                    break;
                }
                p36_tensor *found = NULL;
                for (uint64_t i = 0; i < nt; i++) {
                    if (ts[i].name.len == sklen && memcmp(ts[i].name.ptr, sk, sklen) == 0) {
                        found = &ts[i];
                        break;
                    }
                }
                uint64_t expect_bytes = (cid == 8)
                    ? ((uint64_t)outd * (uint64_t)ind + (uint64_t)outd * ((uint64_t)ind >> 7u) * 2u)
                    : ((uint64_t)outd * ((uint64_t)ind >> 5u) * 24u + (uint64_t)outd * ((uint64_t)ind >> 7u) * 2u);
                if (!found || found->type != P36_TENSOR_BCQ_Q8R || found->bytes < expect_bytes) {
                    ok = false;
                    break;
                }
                found->type = (cid == 7) ? P36_TENSOR_BCQ_Q6R : P36_TENSOR_BCQ_Q8R;
                found->ndim = 2u;
                found->dim[0] = (uint64_t)ind;
                found->dim[1] = (uint64_t)outd;
                found->elements = (uint64_t)ind * (uint64_t)outd;
                if (bcq_j_eat(&sc, ',')) continue;
                if (!bcq_j_eat(&sc, '}')) ok = false;
                break;
            }
        }
        free(sk);
    }
    free(specs_json);

    if (!ok || strcmp(fmt_ver, "1") != 0 || strcmp(arch, "clip") != 0 || v_proj_dim != P36_N_EMBD) {
        free(ts);
        munmap(map, (size_t)fsz);
        close(fd);
        return false;
    }

    m->fd = fd;
    m->map = (uint8_t *)map;
    m->map_len = fsz;
    m->size = m->file_size = fsz;
    m->owned = true;
    m->is_bcq = false;
    m->tensors = ts;
    m->n_tensors = nt;

    p36_tensor *mm2 = model_find_tensor(m, "mm.2.weight");
    if (!mm2 || mm2->dim[1] != P36_N_EMBD) {
        model_close(m);
        return false;
    }
    if (e->variant == P36_VARIANT_INKLING2_LOOP && strcmp(proj, "inkling2v") == 0) {
        if (v_patch == 0 || v_merge == 0 || v_embd == 0 || v_heads == 0 ||
            (v_embd % v_heads) != 0 || (v_embd / v_heads) > 128u ||
            v_layers == 0 || v_ff == 0 || mm2->dim[0] != v_embd * v_merge * v_merge) {
            model_close(m);
            return false;
        }
        e->vision_kind = 2u;
        e->vision_patch_size = v_patch;
        e->vision_spatial_merge = v_merge;
        e->vision_n_embd = v_embd;
        e->vision_n_ff = v_ff_pad ? v_ff_pad : v_ff;
        e->vision_ff_dim = v_ff_pad ? v_ff_pad : v_ff;
        e->vision_n_layer = v_layers;
        e->vision_n_head = v_heads;
        e->vision_ln_eps = v_eps;
        return true;
    }
    if (e->variant != P36_VARIANT_INKLING2_LOOP && strcmp(proj, "qwen3vl_merger") == 0 &&
        mm2->dim[0] == 4608u) {
        e->vision_kind = 1u;
        e->vision_ff_dim = v_ff_pad ? v_ff_pad : (v_ff ? v_ff : 4304u);
        return true;
    }
    model_close(m);
    return false;
}
