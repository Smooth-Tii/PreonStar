/* p36_kld.h - KL-divergence math and file format for p36-perplexity.
 * Model independent: plain C99, no p36 engine dependency.  See p36_kld.c for
 * the file format description. */
#ifndef P36_KLD_H
#define P36_KLD_H

#include <stdint.h>
#include <stdio.h>
#include <stddef.h>

#define P36_KLD_MAGIC "P36KLD01"
#define P36_KLD_HEADER_SIZE 40u
#define P36_KLD_LP_MIN (-40.0f)
#define P36_KLD_NO_BOS 0xFFFFFFFFu

typedef struct {
    uint32_t n_vocab;
    uint32_t n_ctx;
    uint32_t n_chunks;
    uint32_t bos;          /* P36_KLD_NO_BOS if none */
    uint64_t token_hash;   /* fnv1a-64 of the full token id array */
    uint64_t n_scored;     /* total scored tokens */
} p36_kld_header;

/* IEEE binary16 conversion, round to nearest even, denormals handled. */
uint16_t p36_f32_to_half(float f);
float p36_half_to_f32(uint16_t h);

/* FNV-1a 64 over the int32 ids, each fed as 4 little-endian bytes. */
uint64_t p36_kld_hash_tokens(const int *ids, size_t n);

/* out[i] = log-softmax(lg)[i], stable, double precision. */
void p36_log_softmax_d(const float *lg, int n, double *out);

/* sum_i exp(lp_base[i]) * (lp_base[i] - lp_new[i]) */
double p36_kld_logprobs(const double *lp_base, const double *lp_new, int n);

/* Header IO.  write/read return 0 on success.  read returns 1 on IO error or
 * short file, 2 on bad magic. */
int p36_kld_header_write(FILE *f, const p36_kld_header *h);
int p36_kld_header_read(FILE *f, p36_kld_header *h);
/* Returns 0 if cur matches base, else nonzero (1..6 = which field) and a
 * message in msg. */
int p36_kld_header_compare(const p36_kld_header *base, const p36_kld_header *cur,
                           char *msg, size_t msglen);
/* 40 + n_scored * (4 + 2 * n_vocab) */
uint64_t p36_kld_file_bytes(const p36_kld_header *h);
/* Free bytes in the directory that would hold path.  Returns 0 and sets
 * *avail on success, nonzero on failure. */
int p36_kld_free_bytes(const char *path, uint64_t *avail);

/* One record: int32 target then n_vocab halves of clamp(lp, -40, 0).
 * scratch must hold 2 * n_vocab bytes.  Return 0 on success. */
int p36_kld_record_write(FILE *f, int32_t target, const double *lp, uint32_t n_vocab,
                         uint8_t *scratch);
int p36_kld_record_read(FILE *f, int32_t *target, double *lp, uint32_t n_vocab,
                        uint8_t *scratch);

/* Value at sorted index min(n-1, (size_t)(q * n)).  Sorts a in place. */
float p36_kld_percentile_sorted(const float *sorted, size_t n, double q);
void p36_kld_sort_floats(float *a, size_t n);

typedef struct {
    float *kld;            /* per-token KLD, capacity cap */
    size_t cap, n;
    double kld_sum, kld2_sum;
    size_t same_top;
    double dp2_sum;        /* sum (p_base[t] - p_new[t])^2 */
    double nll_base_sum, nll_new_sum;
    double d_sum, d2_sum;  /* d = nll_new - nll_base */
} p36_kld_stats;

int p36_kld_stats_init(p36_kld_stats *st, size_t cap);
void p36_kld_stats_free(p36_kld_stats *st);
/* Adds one token; returns its KLD.  Ignores the token when full. */
double p36_kld_stats_add(p36_kld_stats *st, const double *lp_base, const double *lp_new,
                         int n_vocab, int target);
/* Prints the llama.cpp-style summary.  Sorts st->kld. */
void p36_kld_stats_report(p36_kld_stats *st, FILE *out);

#endif
