/* The n-gram table of a QFN model: 320 million short rows in a file of their own. A token needs 16 of them, one per head: 8 for the
 * last two tokens and 8 for the last three. The table stays on the drive. A read takes only the rows that are asked for, many at a
 * time, and keeps the latest ones.
 *
 * Stands alone with p36_quant.h, so that tests/exp/test_qfn_model.c can use it without an engine. */
#ifndef QFN_TABLE_INC
#define QFN_TABLE_INC

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include "p36_quant.h"

enum { QFN_NGRAM = 3, QFN_HEADS = 16, QFN_ROW = 160, QFN_READERS = 64, QFN_WAYS = 8, QFN_SETS = 8192 };

typedef struct {
    int eos;
    uint64_t mult[QFN_NGRAM], first[QFN_HEADS], size[QFN_HEADS];   /* head h owns the rows first[h] .. first[h] + size[h] - 1 */
} qfn_hash;

/* The rows of n tokens, QFN_HEADS per token. prev: the two tokens in front of them, the older one first, -1 = none. Behind the start
 * of the text or an end-of-text token every older place counts as end of text. */
static void qfn_hash_rows(const qfn_hash *h, const int *tokens, uint32_t n, const int prev[2], uint32_t *rows) {
    for (uint32_t t = 0; t < n; t++) {
        int last[QFN_NGRAM] = { tokens[t], t > 0u ? tokens[t - 1u] : prev[1], t > 1u ? tokens[t - 2u] : prev[t] };
        if (last[1] < 0 || last[1] == h->eos) last[1] = last[2] = h->eos;
        if (last[2] < 0) last[2] = h->eos;
        uint64_t mixed = (uint64_t)last[0] * h->mult[0];
        for (uint32_t g = 0; g < 2u; g++) {
            mixed ^= (uint64_t)last[g + 1u] * h->mult[g + 1u];
            for (uint32_t i = g * (QFN_HEADS / 2u); i < (g + 1u) * (QFN_HEADS / 2u); i++)
                rows[(size_t)t * QFN_HEADS + i] = (uint32_t)(mixed % h->size[i] + h->first[i]);
        }
    }
}

/* ---- the file ---- */

/* Is a part of the file missing? 0 = no, 1 = some of it, 2 = all of it. A copy that was made layer by layer has such holes, and they
 * read as zeros without an error. */
static int qfn_file_holes(int fd, uint64_t off, uint64_t bytes) {
    const off_t a = (off_t)off, b = (off_t)(off + bytes);
    const off_t data = lseek(fd, a, SEEK_DATA);
    if (data < 0) return errno == ENXIO ? 2 : 0;    /* ENXIO: nothing but a hole up to the end. Else the drive cannot tell */
    if (data >= b) return 2;
    const off_t hole = data > a ? data : lseek(fd, a, SEEK_HOLE);
    return data > a || (hole >= 0 && hole < b) ? 1 : 0;
}

/* On which kind of drive is the file? 2 = a rotating disk, 1 = no NVMe drive, 0 = NVMe, or the system does not tell. */
static int qfn_drive(const char *path) {
    char real[PATH_MAX], line[8192], src[PATH_MAX] = "", sys[PATH_MAX + 64], dev[PATH_MAX];
    size_t best = 0;
    FILE *f = realpath(path, real) ? fopen("/proc/self/mountinfo", "r") : NULL;
    while (f && fgets(line, sizeof(line), f)) {     /* the longest mount point in front of the path */
        char at[PATH_MAX], from[PATH_MAX];
        const char *rest = strstr(line, " - ");
        if (!rest || sscanf(line, "%*s %*s %*s %*s %4095s", at) != 1 || sscanf(rest, " - %*s %4095s", from) != 1) continue;
        const size_t n = strcmp(at, "/") ? strlen(at) : 0u;
        if (strncmp(real, at, n) || real[n] != '/' || n < best) continue;
        best = n;
        memcpy(src, from, strlen(from) + 1u);
    }
    if (f) fclose(f);
    struct stat st;
    if (src[0] != '/' || stat(src, &st) != 0 || !S_ISBLK(st.st_mode)) return src[0] ? 1 : 0;   /* a network or memory file system */
    snprintf(sys, sizeof(sys), "/sys/dev/block/%u:%u", major(st.st_rdev), minor(st.st_rdev));
    if (!realpath(sys, dev)) return 0;
    char spins = '0';
    for (int up = 0; up < 2; up++) {                /* a partition has no queue of its own */
        snprintf(sys, sizeof(sys), "%s%s/queue/rotational", dev, up ? "/.." : "");
        if (!(f = fopen(sys, "r"))) continue;
        if (fread(&spins, 1, 1, f) != 1) spins = '0';
        fclose(f);
        break;
    }
    return spins == '1' ? 2 : strstr(dev, "/nvme") || strstr(dev, "/dm-") ? 0 : 1;
}

/* ---- the reader ---- */

typedef struct {
    int fd;
    uint64_t off;
    uint32_t row_bytes, type;
    qfn_hash h;
    /* the rows that are kept. key: row + 1 */
    uint32_t clock, key[QFN_SETS * QFN_WAYS], used[QFN_SETS * QFN_WAYS];
    uint8_t *kept;
    /* one request at a time, its reads are shared by the threads */
    pthread_t th[QFN_READERS];
    pthread_mutex_t mu;
    pthread_cond_t work, done;
    uint32_t n_th, n, next, left;            /* reads of the request: all, not taken yet, not finished yet */
    bool stop, failed;
    uint32_t cap, hash_cap;                  /* room for the rows of a request */
    uint32_t *rows, *uniq, *map, *miss, *hash;
    uint8_t *raw;
} qfn_table;

static bool qfn_pread(const qfn_table *t, uint32_t row, uint8_t *to) {
    for (uint32_t got = 0; got < t->row_bytes; ) {
        const ssize_t k = pread(t->fd, to + got, t->row_bytes - got, (off_t)(t->off + (uint64_t)row * t->row_bytes + got));
        if (k > 0) got += (uint32_t)k;
        else if (k == 0 || errno != EINTR) return false;
    }
    return true;
}

static void *qfn_reader(void *arg) {
    qfn_table *t = arg;
    pthread_mutex_lock(&t->mu);
    for (;;) {
        while (!t->stop && t->next == t->n) pthread_cond_wait(&t->work, &t->mu);
        if (t->stop) break;
        const uint32_t u = t->miss[t->next++];
        pthread_mutex_unlock(&t->mu);
        const bool ok = qfn_pread(t, t->uniq[u], t->raw + (size_t)u * t->row_bytes);
        pthread_mutex_lock(&t->mu);
        if (!ok) t->failed = true;
        if (--t->left == 0u) pthread_cond_signal(&t->done);
    }
    pthread_mutex_unlock(&t->mu);
    return NULL;
}

static bool qfn_table_room(qfn_table *t, uint32_t n) {
    if (n <= t->cap) return true;
    uint32_t h = 16u;
    while (h < 2u * n) h *= 2u;
    free(t->rows); free(t->hash); free(t->raw);
    t->cap = 0u;
    t->rows = malloc((size_t)n * 4u * sizeof(uint32_t));
    t->hash = malloc((size_t)h * sizeof(uint32_t));
    t->raw = malloc((size_t)n * t->row_bytes);
    if (!t->rows || !t->hash || !t->raw) return false;
    t->uniq = t->rows + n; t->map = t->uniq + n; t->miss = t->map + n;
    t->cap = n; t->hash_cap = h;
    return true;
}

static uint32_t qfn_mix(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

/* The place of a row, or the oldest place of its set. */
static uint32_t qfn_kept_at(const qfn_table *t, uint32_t row) {
    const uint32_t set = qfn_mix(row) % QFN_SETS * QFN_WAYS;
    uint32_t old = set;
    for (uint32_t i = set; i < set + QFN_WAYS; i++) {
        if (t->key[i] == row + 1u) return i;
        if ((int32_t)(t->used[i] - t->used[old]) < 0) old = i;
    }
    return old;
}

/* The rows of n tokens as floats: n x QFN_HEADS x QFN_ROW, head by head. For one caller at a time. */
static bool qfn_table_read(qfn_table *t, const int *tokens, uint32_t n, const int prev[2], float *dst) {
    const uint32_t want = n * QFN_HEADS, rb = t->row_bytes;
    uint32_t n_uniq = 0, n_miss = 0;
    if (!qfn_table_room(t, want)) return false;
    qfn_hash_rows(&t->h, tokens, n, prev, t->rows);
    memset(t->hash, 0xff, (size_t)t->hash_cap * sizeof(uint32_t));
    for (uint32_t i = 0; i < want; i++) {    /* every row once */
        uint32_t at = qfn_mix(t->rows[i]) & (t->hash_cap - 1u);
        while (t->hash[at] != UINT32_MAX && t->uniq[t->hash[at]] != t->rows[i]) at = (at + 1u) & (t->hash_cap - 1u);
        if (t->hash[at] == UINT32_MAX) { t->uniq[n_uniq] = t->rows[i]; t->hash[at] = n_uniq++; }
        t->map[i] = t->hash[at];
    }
    for (uint32_t u = 0; u < n_uniq; u++) {
        const uint32_t at = qfn_kept_at(t, t->uniq[u]);
        if (t->key[at] != t->uniq[u] + 1u) { t->miss[n_miss++] = u; continue; }
        t->used[at] = ++t->clock;
        memcpy(t->raw + (size_t)u * rb, t->kept + (size_t)at * rb, rb);
    }
    if (n_miss) {
        pthread_mutex_lock(&t->mu);
        t->failed = false;
        t->n = t->left = n_miss;
        t->next = 0u;
        pthread_cond_broadcast(&t->work);
        while (t->left) pthread_cond_wait(&t->done, &t->mu);
        const bool failed = t->failed;
        pthread_mutex_unlock(&t->mu);
        if (failed) return false;
        for (uint32_t k = 0; k < n_miss; k++) {
            const uint32_t row = t->uniq[t->miss[k]], at = qfn_kept_at(t, row);
            t->key[at] = row + 1u;
            t->used[at] = ++t->clock;
            memcpy(t->kept + (size_t)at * rb, t->raw + (size_t)t->miss[k] * rb, rb);
        }
    }
    for (uint32_t i = 0; i < want; i++)
        if (!p36_quant_dequantize(t->type, t->raw + (size_t)t->map[i] * rb, dst + (size_t)i * QFN_ROW, QFN_ROW)) return false;
    return true;
}

static void qfn_table_close(qfn_table *t) {
    if (!t) return;
    pthread_mutex_lock(&t->mu);
    t->stop = true;
    pthread_cond_broadcast(&t->work);
    pthread_mutex_unlock(&t->mu);
    for (uint32_t i = 0; i < t->n_th; i++) pthread_join(t->th[i], NULL);
    pthread_mutex_destroy(&t->mu);
    pthread_cond_destroy(&t->work);
    pthread_cond_destroy(&t->done);
    if (t->fd >= 0) close(t->fd);
    free(t->rows); free(t->hash); free(t->raw); free(t->kept);
    free(t);
}

/* The table is n_rows rows of row_bytes from byte off of the file. NULL = refused, the reason is in err. */
static qfn_table *qfn_table_open(const char *path, uint64_t off, uint64_t n_rows, uint32_t row_bytes, uint32_t type, const qfn_hash *h,
                                 char *err, size_t errlen) {
    for (uint32_t i = 0; i < QFN_HEADS; i++) if (h->size[i] == 0u || h->first[i] > n_rows || h->size[i] > n_rows - h->first[i]) {
        snprintf(err, errlen, "the table has %llu rows, the model asks for others: it belongs to another model", (unsigned long long)n_rows);
        return NULL;
    }
    qfn_table *t = calloc(1, sizeof(*t));
    if (!t) { snprintf(err, errlen, "no memory"); return NULL; }
    pthread_mutex_init(&t->mu, NULL);
    pthread_cond_init(&t->work, NULL);
    pthread_cond_init(&t->done, NULL);
    t->off = off; t->row_bytes = row_bytes; t->type = type; t->h = *h;
    t->fd = open(path, O_RDONLY | O_CLOEXEC);
    struct stat st;
    const int drive = qfn_drive(path);
    err[0] = 0;
    if (t->fd < 0 || fstat(t->fd, &st) != 0) snprintf(err, errlen, "cannot open it: %s", strerror(errno));
    else if (n_rows >= UINT32_MAX || (uint64_t)st.st_size < off || ((uint64_t)st.st_size - off) / row_bytes < n_rows)
        snprintf(err, errlen, "the file is shorter than its table");
    else if (drive == 2)
        snprintf(err, errlen, "it is on a rotating disk. Every token reads 16 rows from random places: put the table on an NVMe drive");
    else if (qfn_file_holes(t->fd, off, n_rows * row_bytes))
        snprintf(err, errlen, "parts of the table are missing in this copy (the file has holes). Copy the whole file again");
    else {
        (void)posix_fadvise(t->fd, (off_t)off, (off_t)(n_rows * row_bytes), POSIX_FADV_RANDOM);
        t->kept = malloc((size_t)QFN_SETS * QFN_WAYS * row_bytes);
        while (t->kept && t->n_th < QFN_READERS && pthread_create(&t->th[t->n_th], NULL, qfn_reader, t) == 0) t->n_th++;
        if (!t->n_th) snprintf(err, errlen, "no memory or no threads");
        else if (drive) fprintf(stderr, "p36: WARNING: the n-gram table is not on an NVMe drive. Every token reads 16 rows from random places, "
                                        "a prompt step of 512 tokens up to 8192: prompts can be several times slower\n");
    }
    if (!err[0]) return t;
    qfn_table_close(t);
    return NULL;
}

#endif
