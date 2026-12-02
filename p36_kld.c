/* p36_kld.c - KL-divergence math and file format for p36-perplexity.
 *
 * FILE FORMAT "P36KLD01" (all integers little endian):
 *   header, 40 bytes:
 *     8 bytes   magic "P36KLD01"
 *     uint32    n_vocab
 *     uint32    n_ctx
 *     uint32    n_chunks_scored
 *     uint32    bos (0xFFFFFFFF if none)
 *     uint64    fnv1a-64 hash of the full token id array of the text
 *               (ids fed as 4 little-endian bytes each, before BOS replacement)
 *     uint64    n_scored_total
 *   then n_scored_total records, in scoring order:
 *     int32     target token id
 *     n_vocab x IEEE binary16: log-softmax(logits) clamped to [-40, 0]
 * Disk size = 40 + n_scored_total * (4 + 2 * n_vocab).
 * The stored probabilities are rounded to half precision, so exp(lp) sums to
 * 1 only to about 1e-3 and stored target NLL carries a relative error up to
 * 2^-11.  Both are far below normal KLD signal but are not zero.
 */
#include "p36_kld.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/statvfs.h>

/* ---- half conversion ---- */

uint16_t p36_f32_to_half(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t ex = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x7FFFFFu;
    if (ex == 0xFFu) {                       /* inf or nan */
        if (mant) return (uint16_t)(sign | 0x7E00u);
        return (uint16_t)(sign | 0x7C00u);
    }
    const int e = (int)ex - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);   /* overflow */
    if (e <= 0) {                            /* half denormal or zero */
        if (ex == 0) return (uint16_t)sign;  /* float zero or denormal */
        const int shift = 14 - e;            /* 14..; value = m * 2^-shift-ish */
        if (shift > 24) return (uint16_t)sign;
        const uint32_t m = mant | 0x800000u;
        uint32_t q = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (q & 1u))) q++;
        return (uint16_t)(sign | q);
    }
    uint32_t q = ((uint32_t)e << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) q++;   /* carry may reach inf */
    return (uint16_t)(sign | q);
}

float p36_half_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    const uint32_t ex = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t x;
    if (ex == 0) {
        if (mant == 0) {
            x = sign;
        } else {                             /* denormal: mant * 2^-24 */
            float v = (float)mant * (1.0f / 16777216.0f);
            memcpy(&x, &v, 4);
            x |= sign;
        }
    } else if (ex == 31) {
        x = sign | 0x7F800000u | (mant << 13);
    } else {
        x = sign | ((ex - 15u + 127u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &x, 4);
    return f;
}

/* ---- hash ---- */

uint64_t p36_kld_hash_tokens(const int *ids, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) {
        const uint32_t v = (uint32_t)ids[i];
        for (int b = 0; b < 4; b++) {
            h ^= (uint64_t)((v >> (8 * b)) & 0xFFu);
            h *= 0x100000001b3ull;
        }
    }
    return h;
}

/* ---- math ---- */

void p36_log_softmax_d(const float *lg, int n, double *out) {
    double mx = -INFINITY;
    for (int i = 0; i < n; i++) if ((double)lg[i] > mx) mx = (double)lg[i];
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += exp((double)lg[i] - mx);
    const double lse = mx + log(sum);
    for (int i = 0; i < n; i++) out[i] = (double)lg[i] - lse;
}

double p36_kld_logprobs(const double *lp_base, const double *lp_new, int n) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += exp(lp_base[i]) * (lp_base[i] - lp_new[i]);
    return s;
}

/* ---- file IO ---- */

static void put32(uint8_t *p, uint32_t v) {
    for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i));
}
static void put64(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i));
}
static uint32_t get32(const uint8_t *p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) v |= (uint32_t)p[i] << (8 * i);
    return v;
}
static uint64_t get64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= (uint64_t)p[i] << (8 * i);
    return v;
}

int p36_kld_header_write(FILE *f, const p36_kld_header *h) {
    uint8_t b[P36_KLD_HEADER_SIZE];
    memcpy(b, P36_KLD_MAGIC, 8);
    put32(b + 8, h->n_vocab);
    put32(b + 12, h->n_ctx);
    put32(b + 16, h->n_chunks);
    put32(b + 20, h->bos);
    put64(b + 24, h->token_hash);
    put64(b + 32, h->n_scored);
    return fwrite(b, 1, sizeof b, f) == sizeof b ? 0 : 1;
}

int p36_kld_header_read(FILE *f, p36_kld_header *h) {
    uint8_t b[P36_KLD_HEADER_SIZE];
    if (fread(b, 1, sizeof b, f) != sizeof b) return 1;
    if (memcmp(b, P36_KLD_MAGIC, 8) != 0) return 2;
    h->n_vocab = get32(b + 8);
    h->n_ctx = get32(b + 12);
    h->n_chunks = get32(b + 16);
    h->bos = get32(b + 20);
    h->token_hash = get64(b + 24);
    h->n_scored = get64(b + 32);
    return 0;
}

int p36_kld_header_compare(const p36_kld_header *base, const p36_kld_header *cur,
                           char *msg, size_t msglen) {
    if (msg && msglen) msg[0] = 0;
#define MISMATCH(code, fmt, a, b) do { \
        if (msg && msglen) { snprintf(msg, msglen, fmt, a, b); } \
        return code; } while (0)
    if (base->n_vocab != cur->n_vocab)
        MISMATCH(1, "n_vocab differs: base file %u, this run %u", base->n_vocab, cur->n_vocab);
    if (base->n_ctx != cur->n_ctx)
        MISMATCH(2, "n_ctx differs: base file %u, this run %u", base->n_ctx, cur->n_ctx);
    if (base->n_chunks != cur->n_chunks)
        MISMATCH(3, "chunk count differs: base file %u, this run %u", base->n_chunks, cur->n_chunks);
    if (base->bos != cur->bos)
        MISMATCH(4, "bos differs: base file 0x%08x, this run 0x%08x", base->bos, cur->bos);
    if (base->token_hash != cur->token_hash)
        MISMATCH(5, "token hash differs (different text or tokenizer): base file %016llx, this run %016llx",
                 (unsigned long long)base->token_hash, (unsigned long long)cur->token_hash);
    if (base->n_scored != cur->n_scored)
        MISMATCH(6, "scored token count differs: base file %llu, this run %llu",
                 (unsigned long long)base->n_scored, (unsigned long long)cur->n_scored);
#undef MISMATCH
    return 0;
}

uint64_t p36_kld_file_bytes(const p36_kld_header *h) {
    return (uint64_t)P36_KLD_HEADER_SIZE + h->n_scored * (4ull + 2ull * h->n_vocab);
}

int p36_kld_free_bytes(const char *path, uint64_t *avail) {
    char dir[4096];
    size_t n = strlen(path);
    if (n >= sizeof dir) return 1;
    memcpy(dir, path, n + 1);
    char *slash = strrchr(dir, '/');
    if (!slash) { strcpy(dir, "."); }
    else if (slash == dir) { dir[1] = 0; }
    else { *slash = 0; }
    struct statvfs sv;
    if (statvfs(dir, &sv) != 0) return 1;
    *avail = (uint64_t)sv.f_bavail * (uint64_t)sv.f_frsize;
    return 0;
}

int p36_kld_record_write(FILE *f, int32_t target, const double *lp, uint32_t n_vocab,
                         uint8_t *scratch) {
    uint8_t t[4];
    put32(t, (uint32_t)target);
    if (fwrite(t, 1, 4, f) != 4) return 1;
    for (uint32_t i = 0; i < n_vocab; i++) {
        double v = lp[i];
        if (!(v > (double)P36_KLD_LP_MIN)) v = (double)P36_KLD_LP_MIN;   /* also catches NaN */
        if (v > 0.0) v = 0.0;
        const uint16_t h = p36_f32_to_half((float)v);
        scratch[2 * i] = (uint8_t)(h & 0xFFu);
        scratch[2 * i + 1] = (uint8_t)(h >> 8);
    }
    return fwrite(scratch, 1, (size_t)2 * n_vocab, f) == (size_t)2 * n_vocab ? 0 : 1;
}

int p36_kld_record_read(FILE *f, int32_t *target, double *lp, uint32_t n_vocab,
                        uint8_t *scratch) {
    uint8_t t[4];
    if (fread(t, 1, 4, f) != 4) return 1;
    *target = (int32_t)get32(t);
    if (fread(scratch, 1, (size_t)2 * n_vocab, f) != (size_t)2 * n_vocab) return 1;
    for (uint32_t i = 0; i < n_vocab; i++) {
        const uint16_t h = (uint16_t)(scratch[2 * i] | (scratch[2 * i + 1] << 8));
        lp[i] = (double)p36_half_to_f32(h);
    }
    return 0;
}

/* ---- statistics ---- */

static int cmp_float(const void *a, const void *b) {
    const float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

void p36_kld_sort_floats(float *a, size_t n) {
    if (n > 1) qsort(a, n, sizeof(float), cmp_float);
}

float p36_kld_percentile_sorted(const float *sorted, size_t n, double q) {
    if (!n) return 0.0f;
    size_t i = (size_t)(q * (double)n);
    if (i >= n) i = n - 1;
    return sorted[i];
}

int p36_kld_stats_init(p36_kld_stats *st, size_t cap) {
    memset(st, 0, sizeof *st);
    st->kld = malloc((cap ? cap : 1) * sizeof(float));
    if (!st->kld) return 1;
    st->cap = cap;
    return 0;
}

void p36_kld_stats_free(p36_kld_stats *st) {
    free(st->kld);
    memset(st, 0, sizeof *st);
}

double p36_kld_stats_add(p36_kld_stats *st, const double *lp_base, const double *lp_new,
                         int n_vocab, int target) {
    if (st->n >= st->cap) return 0.0;
    const double kld = p36_kld_logprobs(lp_base, lp_new, n_vocab);
    int ab = 0, an = 0;
    for (int i = 1; i < n_vocab; i++) {
        if (lp_base[i] > lp_base[ab]) ab = i;
        if (lp_new[i] > lp_new[an]) an = i;
    }
    if (ab == an) st->same_top++;
    const double dp = exp(lp_base[target]) - exp(lp_new[target]);
    st->dp2_sum += dp * dp;
    const double nb = -lp_base[target], nn = -lp_new[target];
    st->nll_base_sum += nb;
    st->nll_new_sum += nn;
    st->d_sum += nn - nb;
    st->d2_sum += (nn - nb) * (nn - nb);
    st->kld[st->n++] = (float)kld;
    st->kld_sum += kld;
    st->kld2_sum += kld * kld;
    return kld;
}

static double stderr_of(double sum, double sum2, double n) {
    if (n < 2.0) return 0.0;
    const double mean = sum / n;
    double var = sum2 / n - mean * mean;
    if (var < 0.0) var = 0.0;
    return sqrt(var / (n - 1.0));
}

void p36_kld_stats_report(p36_kld_stats *st, FILE *out) {
    const double n = (double)st->n;
    if (!st->n) { fprintf(out, "KLD: no tokens scored\n"); return; }
    p36_kld_sort_floats(st->kld, st->n);
    const double mean = st->kld_sum / n;
    const double nb = st->nll_base_sum / n, nn = st->nll_new_sum / n;
    const double dmean = st->d_sum / n;
    fprintf(out, "\n====== KL divergence statistics (base || new) ======\n");
    fprintf(out, "Number of tokens: %zu\n", st->n);
    fprintf(out, "Mean    KLD: %10.6f +/- %9.6f\n", mean, stderr_of(st->kld_sum, st->kld2_sum, n));
    fprintf(out, "Maximum KLD: %10.6f\n", (double)st->kld[st->n - 1]);
    fprintf(out, "99.9%%   KLD: %10.6f\n", (double)p36_kld_percentile_sorted(st->kld, st->n, 0.999));
    fprintf(out, "99.0%%   KLD: %10.6f\n", (double)p36_kld_percentile_sorted(st->kld, st->n, 0.99));
    fprintf(out, "90.0%%   KLD: %10.6f\n", (double)p36_kld_percentile_sorted(st->kld, st->n, 0.90));
    fprintf(out, "Median  KLD: %10.6f\n", (double)p36_kld_percentile_sorted(st->kld, st->n, 0.50));
    fprintf(out, "Same top p: %6.3f %%\n", 100.0 * (double)st->same_top / n);
    fprintf(out, "RMS Delta p: %6.3f %%  (target token, base vs new)\n", 100.0 * sqrt(st->dp2_sum / n));
    fprintf(out, "PPL base: %.4f\n", exp(nb));
    fprintf(out, "PPL new:  %.4f\n", exp(nn));
    fprintf(out, "PPL ratio (new/base): %.5f\n", exp(dmean));
    fprintf(out, "Mean NLL diff (new - base): %.6f +/- %.6f\n", dmean,
            stderr_of(st->d_sum, st->d2_sum, n));
}
