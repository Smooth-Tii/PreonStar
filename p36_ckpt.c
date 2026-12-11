/* On-disk store for per-stage checkpoints, see p36_ckpt.h. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "p36_ckpt.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

struct p36_ckpt_store {
    char dir[512];
    uint32_t slot, il_start, il_end;
    pthread_t thread;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    bool have_job, stop, started;
    /* job */
    uint32_t j_kv_from, j_kv_to, j_rows;
    void *j_kv, *j_tail;
    size_t j_kv_len, j_tail_len;
    uint64_t j_hash;
    /* committed state (under mu) */
    uint32_t c_rows, c_kv_end;
    uint64_t c_hash;
    uint64_t c_bytes, c_tail_len;   /* c_bytes: KV parts on disk */
    char tail_name[64];
    p36_ckpt_kvfile *kv;
    uint32_t n_kv, cap_kv;
    char last_err[720];
    p36_ckpt_commit_cb cb;
    void *cb_user;
    bool last_failed;
    /* test hooks */
    int fault_step, step, delay_ms;
};

uint32_t p36_crc32(uint32_t crc, const void *buf, size_t len) {
    static uint32_t table[256];
    static bool init;
    if (!init) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
        init = true;   /* benign race: every thread computes the same table */
    }
    const uint8_t *p = (const uint8_t *)buf;
    crc = ~crc;
    for (size_t i = 0; i < len; i++) crc = table[(crc ^ p[i]) & 0xffu] ^ (crc >> 8);
    return ~crc;
}

static void set_err(char *err, size_t n, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void set_err(char *err, size_t n, const char *fmt, ...) {
    if (!err || !n) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, n, fmt, ap);
    va_end(ap);
}

static void store_dir(char *out, size_t n, const char *root, uint32_t slot, uint32_t a, uint32_t b) {
    snprintf(out, n, "%s/slot%u_%u_%u", root, slot, a, b);
}

#define FAULT(st) do { if ((st)->fault_step > 0 && ++(st)->step == (st)->fault_step) _exit(9); } while (0)

/* write buf to dir/name.tmp in two halves, fsync, rename to dir/name.  Fault steps: after the first half, after the second half, after fsync, after rename. */
static int write_file(p36_ckpt_store *st, const char *name, const void *buf, size_t len) {
    char tmp[640], fin[640];
    snprintf(tmp, sizeof(tmp), "%s/%s.tmp", st->dir, name);
    snprintf(fin, sizeof(fin), "%s/%s", st->dir, name);
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { snprintf(st->last_err, sizeof(st->last_err), "open %s: %s", tmp, strerror(errno)); return 1; }
    size_t half = len / 2, off = 0;
    for (int pass = 0; pass < 2; pass++) {
        size_t end = pass == 0 ? half : len;
        while (off < end) {
            ssize_t w = write(fd, (const char *)buf + off, end - off);
            if (w < 0) { if (errno == EINTR) continue; snprintf(st->last_err, sizeof(st->last_err), "write %s: %s", tmp, strerror(errno)); close(fd); unlink(tmp); return 1; }
            off += (size_t)w;
        }
        FAULT(st);
    }
    if (fsync(fd) != 0) { snprintf(st->last_err, sizeof(st->last_err), "fsync %s: %s", tmp, strerror(errno)); close(fd); unlink(tmp); return 1; }
    close(fd);
    FAULT(st);
    if (rename(tmp, fin) != 0) { snprintf(st->last_err, sizeof(st->last_err), "rename %s: %s", tmp, strerror(errno)); unlink(tmp); return 1; }
    FAULT(st);
    return 0;
}

static void fsync_dir(const char *dir) {
    int fd = open(dir, O_RDONLY | O_DIRECTORY);
    if (fd >= 0) { fsync(fd); close(fd); }
}

static int build_manifest(char **out, size_t *outlen, uint32_t slot, uint32_t a, uint32_t b, uint32_t rows, uint32_t kv_end, uint64_t hash,
                          const char *tail_name, uint64_t tail_len, uint32_t tail_crc, const p36_ckpt_kvfile *kv, uint32_t n_kv) {
    size_t cap = 512 + (size_t)n_kv * 160;
    char *m = malloc(cap);
    if (!m) return 1;
    int n = snprintf(m, cap, "P36CKPT 1\nstage %u %u slot %u\nrows %u\nkvend %u\ntokhash %016llx\ntail %s %llu %08x\n", a, b, slot, rows, kv_end,
                     (unsigned long long)hash, tail_name, (unsigned long long)tail_len, tail_crc);
    for (uint32_t i = 0; i < n_kv; i++)
        n += snprintf(m + n, cap - (size_t)n, "kv %s %u %u %llu %08x\n", kv[i].name, kv[i].from, kv[i].to, (unsigned long long)kv[i].len, kv[i].crc);
    uint32_t c = p36_crc32(0, m, (size_t)n);
    n += snprintf(m + n, cap - (size_t)n, "check %08x\n", c);
    *out = m;
    *outlen = (size_t)n;
    return 0;
}

static void *writer_main(void *arg) {
    p36_ckpt_store *st = arg;
    pthread_mutex_lock(&st->mu);
    for (;;) {
        while (!st->have_job && !st->stop) pthread_cond_wait(&st->cv, &st->mu);
        if (!st->have_job && st->stop) break;
        const uint32_t kv_from = st->j_kv_from, kv_to = st->j_kv_to, rows = st->j_rows;
        void *kv = st->j_kv, *tail = st->j_tail;
        const size_t kv_len = st->j_kv_len, tail_len = st->j_tail_len;
        const uint64_t hash = st->j_hash;
        uint32_t n_kv = st->n_kv;
        char old_tail[64];
        snprintf(old_tail, sizeof(old_tail), "%s", st->tail_name);
        pthread_mutex_unlock(&st->mu);

        if (st->delay_ms > 0) { struct timespec ts = { st->delay_ms / 1000, (long)(st->delay_ms % 1000) * 1000000L }; nanosleep(&ts, NULL); }
        st->step = 0;
        bool failed = false;
        p36_ckpt_kvfile nk;
        memset(&nk, 0, sizeof(nk));
        if (kv_len > 0) {
            snprintf(nk.name, sizeof(nk.name), "kv.%010u-%010u", kv_from, kv_to);
            nk.from = kv_from; nk.to = kv_to; nk.len = kv_len; nk.crc = p36_crc32(0, kv, kv_len);
            if (write_file(st, nk.name, kv, kv_len) != 0) failed = true;
        }
        char tail_name[64];
        snprintf(tail_name, sizeof(tail_name), "tail.%010u", rows);
        const uint32_t tail_crc = p36_crc32(0, tail, tail_len);
        if (!failed && write_file(st, tail_name, tail, tail_len) != 0) failed = true;
        char *man = NULL;
        size_t man_len = 0;
        if (!failed) {
            pthread_mutex_lock(&st->mu);
            /* manifest content = committed chain plus the new part */
            p36_ckpt_kvfile *all = malloc(((size_t)n_kv + 1u) * sizeof(*all));
            if (!all) failed = true;
            else {
                if (n_kv) memcpy(all, st->kv, (size_t)n_kv * sizeof(*all));
                uint32_t na = n_kv;
                if (kv_len > 0) all[na++] = nk;
                if (build_manifest(&man, &man_len, st->slot, st->il_start, st->il_end, rows, kv_to, hash, tail_name, tail_len, tail_crc, all, na) != 0) failed = true;
                free(all);
            }
            pthread_mutex_unlock(&st->mu);
        }
        if (!failed && write_file(st, "manifest", man, man_len) != 0) failed = true;
        free(man);
        if (!failed) {
            fsync_dir(st->dir);
            FAULT(st);
            if (strcmp(old_tail, tail_name) != 0 && old_tail[0]) {
                char p[640];
                snprintf(p, sizeof(p), "%s/%s", st->dir, old_tail);
                unlink(p);
            }
            FAULT(st);
        }
        free(kv);
        free(tail);
        pthread_mutex_lock(&st->mu);
        if (!failed) {
            if (kv_len > 0) {
                if (st->n_kv == st->cap_kv) {
                    st->cap_kv = st->cap_kv ? st->cap_kv * 2u : 16u;
                    st->kv = realloc(st->kv, (size_t)st->cap_kv * sizeof(*st->kv));
                }
                st->kv[st->n_kv++] = nk;
                st->c_bytes += kv_len;
            }
            st->c_tail_len = tail_len;
            st->c_rows = rows;
            st->c_kv_end = kv_to;
            st->c_hash = hash;
            snprintf(st->tail_name, sizeof(st->tail_name), "%s", tail_name);
            st->last_failed = false;
        } else {
            st->last_failed = true;
            fprintf(stderr, "p36 ckpt: commit of the checkpoint at %u tokens failed (slot %u [%u,%u)): %s\n", rows, st->slot, st->il_start, st->il_end, st->last_err[0] ? st->last_err : "unknown error");
        }
        st->have_job = false;
        pthread_cond_broadcast(&st->cv);
        if (!failed && st->cb) {   /* tell the replicator, outside the lock */
            p36_ckpt_commit_cb cb = st->cb; void *u = st->cb_user;
            const uint32_t sl = st->slot, a = st->il_start, b = st->il_end;
            pthread_mutex_unlock(&st->mu);
            cb(u, sl, a, b);
            pthread_mutex_lock(&st->mu);
        }
    }
    pthread_mutex_unlock(&st->mu);
    return NULL;
}

static uint64_t file_size(const char *path) {
    struct stat sb;
    return stat(path, &sb) == 0 ? (uint64_t)sb.st_size : 0;
}

void p36_ckpt_info_free(p36_ckpt_info *info) {
    if (!info) return;
    free(info->kv);
    memset(info, 0, sizeof(*info));
}

int p36_ckpt_load(const char *root, uint32_t slot, uint32_t il_start, uint32_t il_end, bool verify_crc, p36_ckpt_info *out, char *err, size_t errlen) {
    memset(out, 0, sizeof(*out));
    store_dir(out->dir, sizeof(out->dir), root, slot, il_start, il_end);
    char path[640];
    snprintf(path, sizeof(path), "%s/manifest", out->dir);
    FILE *f = fopen(path, "rb");
    if (!f) { if (errno == ENOENT) return 1; set_err(err, errlen, "open manifest: %s", strerror(errno)); return -1; }
    char *txt = malloc(1u << 20);
    size_t n = txt ? fread(txt, 1, (1u << 20) - 1u, f) : 0;
    fclose(f);
    if (!txt || n == 0) { free(txt); set_err(err, errlen, "empty manifest"); return -1; }
    txt[n] = 0;
    char *chk = strstr(txt, "check ");
    if (!chk) { free(txt); set_err(err, errlen, "manifest has no check line"); return -1; }
    unsigned want = 0;
    if (sscanf(chk, "check %x", &want) != 1 || p36_crc32(0, txt, (size_t)(chk - txt)) != want) { free(txt); set_err(err, errlen, "manifest check failed"); return -1; }
    unsigned a = 0, b = 0, sl = 0, rows = 0, kvend = 0;
    unsigned long long hash = 0;
    char *line = txt, *save = NULL;
    int rc = 0;
    uint32_t cap = 0;
    line = strtok_r(txt, "\n", &save);
    if (!line || strcmp(line, "P36CKPT 1") != 0) rc = -1;
    while (rc == 0 && (line = strtok_r(NULL, "\n", &save))) {
        char name[64];
        unsigned long long len = 0;
        unsigned from = 0, to = 0, crc = 0;
        if (sscanf(line, "stage %u %u slot %u", &a, &b, &sl) == 3) continue;
        if (sscanf(line, "rows %u", &rows) == 1) continue;
        if (sscanf(line, "kvend %u", &kvend) == 1) continue;
        if (sscanf(line, "tokhash %llx", &hash) == 1) continue;
        if (sscanf(line, "tail %63s %llu %x", name, &len, &crc) == 3) { snprintf(out->tail_name, sizeof(out->tail_name), "%s", name); out->tail_len = len; out->tail_crc = crc; continue; }
        if (sscanf(line, "kv %63s %u %u %llu %x", name, &from, &to, &len, &crc) == 5) {
            if (out->n_kv == cap) { cap = cap ? cap * 2u : 16u; out->kv = realloc(out->kv, (size_t)cap * sizeof(*out->kv)); if (!out->kv) { rc = -1; break; } }
            p36_ckpt_kvfile *k = &out->kv[out->n_kv++];
            snprintf(k->name, sizeof(k->name), "%s", name); k->from = from; k->to = to; k->len = len; k->crc = crc;
            continue;
        }
        if (!strncmp(line, "check ", 6)) continue;
        rc = -1;
    }
    free(txt);
    if (rc != 0 || a != il_start || b != il_end || sl != slot || rows == 0 || !out->tail_name[0]) {
        set_err(err, errlen, "manifest does not match this store");
        p36_ckpt_info_free(out);
        return -1;
    }
    out->il_start = a; out->il_end = b; out->slot = sl; out->rows = rows; out->kv_end = kvend; out->tok_hash = hash;
    uint32_t expect = 0;
    for (uint32_t i = 0; i < out->n_kv; i++) {
        if (!(out->kv[i].from == expect || (i > 0 && expect >= 32u && out->kv[i].from == expect - 32u)) || out->kv[i].to <= out->kv[i].from) { set_err(err, errlen, "KV chain is not contiguous at part %u", i); p36_ckpt_info_free(out); return -1; }
        expect = out->kv[i].to;
    }
    if (expect != kvend || kvend != ((rows + 31u) & ~31u)) { set_err(err, errlen, "KV chain ends at %u, position %u needs %u", expect, rows, (rows + 31u) & ~31u); p36_ckpt_info_free(out); return -1; }
    for (uint32_t i = 0; i <= out->n_kv; i++) {
        const char *nm = i < out->n_kv ? out->kv[i].name : out->tail_name;
        const uint64_t want_len = i < out->n_kv ? out->kv[i].len : out->tail_len;
        const uint32_t want_crc = i < out->n_kv ? out->kv[i].crc : out->tail_crc;
        snprintf(path, sizeof(path), "%s/%s", out->dir, nm);
        if (file_size(path) != want_len) { set_err(err, errlen, "%s has the wrong size", nm); p36_ckpt_info_free(out); return -1; }
        if (verify_crc) {
            FILE *g = fopen(path, "rb");
            if (!g) { set_err(err, errlen, "cannot open %s", nm); p36_ckpt_info_free(out); return -1; }
            static __thread unsigned char buf[1 << 16];
            uint32_t c = 0;
            size_t r;
            while ((r = fread(buf, 1, sizeof(buf), g)) > 0) c = p36_crc32(c, buf, r);
            fclose(g);
            if (c != want_crc) { set_err(err, errlen, "%s fails its CRC", nm); p36_ckpt_info_free(out); return -1; }
        }
    }
    return 0;
}

static void remove_unreferenced(const char *dir, const p36_ckpt_info *info) {
    DIR *d = opendir(dir);
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        const char *nm = de->d_name;
        if (!strcmp(nm, ".") || !strcmp(nm, "..") || !strcmp(nm, "manifest")) continue;
        bool keep = false;
        if (info) {
            if (!strcmp(nm, info->tail_name)) keep = true;
            for (uint32_t i = 0; i < info->n_kv && !keep; i++) if (!strcmp(nm, info->kv[i].name)) keep = true;
        }
        if (!keep) { char p[640]; snprintf(p, sizeof(p), "%s/%s", dir, nm); unlink(p); }
    }
    closedir(d);
}

p36_ckpt_store *p36_ckpt_open(const char *root, uint32_t slot, uint32_t il_start, uint32_t il_end, char *err, size_t errlen) {
    p36_ckpt_store *st = calloc(1, sizeof(*st));
    if (!st) return NULL;
    st->slot = slot; st->il_start = il_start; st->il_end = il_end;
    store_dir(st->dir, sizeof(st->dir), root, slot, il_start, il_end);
    mkdir(root, 0755);
    if (mkdir(st->dir, 0755) != 0 && errno != EEXIST) { set_err(err, errlen, "mkdir %s: %s", st->dir, strerror(errno)); free(st); return NULL; }
    p36_ckpt_info info;
    char e2[160] = {0};
    int lr = p36_ckpt_load(root, slot, il_start, il_end, false, &info, e2, sizeof(e2));
    if (lr == 0) {
        st->c_rows = info.rows; st->c_kv_end = info.kv_end; st->c_hash = info.tok_hash;
        snprintf(st->tail_name, sizeof(st->tail_name), "%s", info.tail_name);
        st->kv = info.kv; st->n_kv = st->cap_kv = info.n_kv;
        st->c_tail_len = info.tail_len;
        for (uint32_t i = 0; i < info.n_kv; i++) st->c_bytes += info.kv[i].len;
        info.kv = NULL;   /* moved */
        p36_ckpt_info keep = {0};
        snprintf(keep.tail_name, sizeof(keep.tail_name), "%s", st->tail_name);
        keep.kv = st->kv; keep.n_kv = st->n_kv;
        remove_unreferenced(st->dir, &keep);
    } else {
        /* nothing usable stored (or corrupt): start empty, drop whatever is there */
        remove_unreferenced(st->dir, NULL);
        char p[640];
        snprintf(p, sizeof(p), "%s/manifest", st->dir);
        unlink(p);
    }
    pthread_mutex_init(&st->mu, NULL);
    pthread_cond_init(&st->cv, NULL);
    if (pthread_create(&st->thread, NULL, writer_main, st) != 0) { set_err(err, errlen, "cannot start the checkpoint writer"); free(st->kv); free(st); return NULL; }
    st->started = true;
    return st;
}

int p36_ckpt_submit(p36_ckpt_store *st, uint32_t kv_from, uint32_t kv_to, void *kv_buf, size_t kv_len,
                    void *tail_buf, size_t tail_len, uint32_t rows, uint64_t tok_hash) {
    if (!st || !tail_buf || tail_len == 0 || rows == 0) return -1;
    if ((kv_len == 0) != (kv_from == kv_to) || kv_to < kv_from || (kv_len > 0 && !kv_buf) || kv_to != ((rows + 31u) & ~31u)) return -1;
    pthread_mutex_lock(&st->mu);
    if (st->have_job) { pthread_mutex_unlock(&st->mu); return 1; }
    /* the next part starts at the committed end, or one 32-row block earlier when the committed position was not a multiple of 32 (those padding rows must be rewritten) */
    if (!((kv_from == st->c_kv_end) || (st->c_kv_end >= 32u && kv_from == st->c_kv_end - 32u && (st->c_rows & 31u) != 0u)) || rows <= st->c_rows) { pthread_mutex_unlock(&st->mu); return -1; }
    st->j_kv_from = kv_from; st->j_kv_to = kv_to; st->j_kv = kv_buf; st->j_kv_len = kv_len;
    st->j_tail = tail_buf; st->j_tail_len = tail_len; st->j_rows = rows; st->j_hash = tok_hash;
    st->have_job = true;
    pthread_cond_broadcast(&st->cv);
    pthread_mutex_unlock(&st->mu);
    return 0;
}

int p36_ckpt_wait(p36_ckpt_store *st) {
    pthread_mutex_lock(&st->mu);
    while (st->have_job) pthread_cond_wait(&st->cv, &st->mu);
    int failed = st->last_failed ? 1 : 0;
    pthread_mutex_unlock(&st->mu);
    return failed;
}

void p36_ckpt_committed(p36_ckpt_store *st, uint32_t *rows, uint32_t *kv_end, uint64_t *bytes_on_disk) {
    pthread_mutex_lock(&st->mu);
    if (rows) *rows = st->c_rows;
    if (kv_end) *kv_end = st->c_kv_end;
    if (bytes_on_disk) *bytes_on_disk = st->c_bytes + st->c_tail_len;
    pthread_mutex_unlock(&st->mu);
}

const char *p36_ckpt_last_err(p36_ckpt_store *st) { return st->last_err; }

void p36_ckpt_close(p36_ckpt_store *st) {
    if (!st) return;
    pthread_mutex_lock(&st->mu);
    st->stop = true;
    pthread_cond_broadcast(&st->cv);
    pthread_mutex_unlock(&st->mu);
    if (st->started) pthread_join(st->thread, NULL);
    free(st->kv);
    pthread_mutex_destroy(&st->mu);
    pthread_cond_destroy(&st->cv);
    free(st);
}

static uint64_t dir_bytes(const char *dir) {
    uint64_t total = 0;
    DIR *d = opendir(dir);
    if (!d) return 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
        char p[1024];
        snprintf(p, sizeof(p), "%s/%s", dir, de->d_name);
        struct stat sb;
        if (lstat(p, &sb) != 0) continue;
        total += S_ISDIR(sb.st_mode) ? dir_bytes(p) : (uint64_t)sb.st_size;
    }
    closedir(d);
    return total;
}

uint64_t p36_ckpt_root_bytes(const char *root) { return dir_bytes(root); }

uint64_t p36_ckpt_evict_stale(const char *root, uint32_t live_mask, uint64_t cap_bytes) {
    uint64_t total = dir_bytes(root);
    if (cap_bytes == 0) return total;
    while (total >= cap_bytes) {
        char oldest[1024] = {0};
        time_t oldest_t = 0;
        DIR *d = opendir(root);
        if (!d) break;
        struct dirent *de;
        while ((de = readdir(d)) != NULL) {
            unsigned slot = 0, a = 0, b = 0;
            if (sscanf(de->d_name, "slot%u_%u_%u", &slot, &a, &b) != 3) continue;
            if (slot < 32u && (live_mask >> slot) & 1u) continue;
            char p[1024];
            snprintf(p, sizeof(p), "%s/%s", root, de->d_name);
            struct stat sb;
            if (stat(p, &sb) != 0) continue;
            if (!oldest[0] || sb.st_mtime < oldest_t) { snprintf(oldest, sizeof(oldest), "%s", p); oldest_t = sb.st_mtime; }
        }
        closedir(d);
        if (!oldest[0]) break;   /* nothing stale left to drop */
        remove_unreferenced(oldest, NULL);
        char m[1100];
        snprintf(m, sizeof(m), "%s/manifest", oldest);
        unlink(m);
        rmdir(oldest);
        total = dir_bytes(root);
    }
    return total;
}

void p36_ckpt_set_commit_cb(p36_ckpt_store *st, p36_ckpt_commit_cb cb, void *user) {
    pthread_mutex_lock(&st->mu);
    st->cb = cb; st->cb_user = user;
    pthread_mutex_unlock(&st->mu);
}

void p36_ckpt_prune(const char *root, uint32_t slot, uint32_t il_start, uint32_t il_end) {
    p36_ckpt_info info;
    char err[160] = {0}, dir[512];
    if (p36_ckpt_load(root, slot, il_start, il_end, false, &info, err, sizeof(err)) != 0) return;
    store_dir(dir, sizeof(dir), root, slot, il_start, il_end);
    remove_unreferenced(dir, &info);
    p36_ckpt_info_free(&info);
}

void p36_ckpt_remove(const char *root, uint32_t slot, uint32_t il_start, uint32_t il_end) {
    char dir[512], p[640];
    store_dir(dir, sizeof(dir), root, slot, il_start, il_end);
    remove_unreferenced(dir, NULL);
    snprintf(p, sizeof(p), "%s/manifest", dir);
    unlink(p);
    rmdir(dir);
}

uint64_t p36_ckpt_committed_hash(p36_ckpt_store *st) {
    pthread_mutex_lock(&st->mu);
    uint64_t h = st->c_rows ? st->c_hash : 0;
    pthread_mutex_unlock(&st->mu);
    return h;
}

bool p36_ckpt_failed(p36_ckpt_store *st) {
    pthread_mutex_lock(&st->mu);
    bool f = st->last_failed;
    pthread_mutex_unlock(&st->mu);
    return f;
}

bool p36_ckpt_busy(p36_ckpt_store *st) {
    pthread_mutex_lock(&st->mu);
    bool b = st->have_job;
    pthread_mutex_unlock(&st->mu);
    return b;
}

uint64_t p36_ckpt_hash_tokens(const int32_t *tokens, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) {
        uint32_t t = (uint32_t)tokens[i];
        for (int b = 0; b < 4; b++) { h ^= (t >> (8 * b)) & 0xffu; h *= 1099511628211ull; }
    }
    return h ? h : 1ull;
}

void p36_ckpt_reset(p36_ckpt_store *st) {
    p36_ckpt_wait(st);
    pthread_mutex_lock(&st->mu);
    char p[640];
    remove_unreferenced(st->dir, NULL);
    snprintf(p, sizeof(p), "%s/manifest", st->dir);
    unlink(p);
    st->c_rows = st->c_kv_end = 0;
    st->c_hash = 0;
    st->c_bytes = st->c_tail_len = 0;
    st->n_kv = 0;
    st->tail_name[0] = '\0';
    st->last_failed = false;
    pthread_mutex_unlock(&st->mu);
}

void p36_ckpt_test_fault(p36_ckpt_store *st, int fault_step) { st->fault_step = fault_step; }
void p36_ckpt_test_delay_ms(p36_ckpt_store *st, int ms) { st->delay_ms = ms; }
