/* p36-perplexity: llama-perplexity-compatible scorer for any model p36 loads
 * (including inkling2_loop APEX files that upstream llama.cpp cannot open).
 *
 * Semantics match llama.cpp tools/perplexity (non-KL mode): tokenize the
 * whole file, split into n_ctx-token chunks, optionally replace each chunk's
 * first token with BOS, and score tokens [n_ctx/2 + 1, n_ctx) of each chunk.
 *
 * Default mode uses p36_session_score_tokens (one batched prefill with
 * all-row logits).  --decode scores the same tokens with one p36_session_eval
 * per position instead: slow, but an independent cross-check of the
 * batched path against the decode path.
 *
 * --dump FILE writes one record per scored token for paired comparisons:
 *   int32 target, int32 argmax, float nll, float p_argmax
 *
 * --kld-save FILE / --kld-base FILE: KL divergence between two runs (possibly
 * two quantizations) without both models in memory.  Run 1 saves the
 * reference log-probs of every scored token, run 2 compares against them.
 * Batched mode only.  File format and math: p36_kld.c.
 */
#define _POSIX_C_SOURCE 200809L
#include "p36.h"
#include "p36_kld.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static char *read_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { perror(path); return NULL; }
    fseek(fp, 0, SEEK_END);
    long n = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    char *buf = malloc((size_t)n + 1);
    if (!buf || fread(buf, 1, (size_t)n, fp) != (size_t)n) { fclose(fp); free(buf); return NULL; }
    buf[n] = 0;
    fclose(fp);
    return buf;
}

static void score_logits(const float *lg, int nv, int target, float *nll, int *amax, float *pmax) {
    float mx = -INFINITY;
    int am = 0;
    for (int i = 0; i < nv; i++) if (lg[i] > mx) { mx = lg[i]; am = i; }
    double sum = 0.0;
    for (int i = 0; i < nv; i++) sum += exp((double)lg[i] - mx);
    double lse = mx + log(sum);
    *nll = (float)(lse - lg[target]);
    *amax = am;
    *pmax = (float)exp((double)mx - lse);
}


/* ---- eval6 (--tokens / --write-ref / --kl-ref) ---------------------------- */
static int read_i32(FILE *f, int32_t *v) { return fread(v, 4, 1, f) == 1; }

/* Select the K largest logits into ids[] (sorted desc by value, ties by lower index).
 * tmp: scratch float[nv].  Quickselect for the K-th value, then collect + qsort K. */
static const float *g_lg;
static int cmp_top(const void *a, const void *b) {
    int x = *(const int *)a, y = *(const int *)b;
    if (g_lg[x] != g_lg[y]) return g_lg[x] > g_lg[y] ? -1 : 1;
    return x - y;
}
static void top_k(const float *lg, int nv, int K, int *ids, float *tmp) {
    memcpy(tmp, lg, sizeof(float) * (size_t)nv);
    int lo = 0, hi = nv - 1, k = K - 1;           /* find k-th largest (0-based) */
    while (lo < hi) {
        float piv = tmp[(lo + hi) / 2];
        int i = lo, j = hi;
        while (i <= j) {
            while (tmp[i] > piv) i++;
            while (tmp[j] < piv) j--;
            if (i <= j) { float t = tmp[i]; tmp[i] = tmp[j]; tmp[j] = t; i++; j--; }
        }
        if (k <= j) hi = j; else if (k >= i) lo = i; else break;
    }
    const float thr = tmp[k];
    int n = 0;
    for (int i = 0; i < nv; i++) if (lg[i] > thr) ids[n++] = i;
    for (int i = 0; i < nv && n < K; i++) if (lg[i] == thr) ids[n++] = i;
    g_lg = lg;
    qsort(ids, (size_t)K, sizeof(int), cmp_top);
}

static double log_sum_exp(const float *lg, int nv) {
    float mx = -INFINITY;
    for (int i = 0; i < nv; i++) if (lg[i] > mx) mx = lg[i];
    double sum = 0.0;
    for (int i = 0; i < nv; i++) sum += exp((double)lg[i] - mx);
    return mx + log(sum);
}

/* Per-row hook state for --kld-save / --kld-base. */
typedef struct {
    FILE *f;
    bool save;
    uint32_t n_vocab;
    const int *buf;        /* current chunk tokens (targets) */
    int first;
    double *lp_new, *lp_base;
    uint8_t *scratch;
    p36_kld_stats *stats;
    long row;              /* global scored-row counter */
    char msg[256];
} kld_state;

static int kld_row(void *ud, int o, const float *lg, int nv) {
    kld_state *k = ud;
    if ((uint32_t)nv != k->n_vocab) {
        snprintf(k->msg, sizeof k->msg, "n_vocab %d from the engine, expected %u", nv, k->n_vocab);
        return 1;
    }
    const int target = k->buf[k->first + o];
    p36_log_softmax_d(lg, nv, k->lp_new);
    if (k->save) {
        if (p36_kld_record_write(k->f, target, k->lp_new, k->n_vocab, k->scratch) != 0) {
            snprintf(k->msg, sizeof k->msg, "write failed at scored token %ld", k->row);
            return 1;
        }
    } else {
        int32_t bt = 0;
        if (p36_kld_record_read(k->f, &bt, k->lp_base, k->n_vocab, k->scratch) != 0) {
            snprintf(k->msg, sizeof k->msg, "base file ended early at scored token %ld", k->row);
            return 1;
        }
        if (bt != target) {
            snprintf(k->msg, sizeof k->msg, "target mismatch at scored token %ld: base %d, this run %d",
                     k->row, (int)bt, target);
            return 1;
        }
        if (target < 0 || (uint32_t)target >= k->n_vocab) {
            snprintf(k->msg, sizeof k->msg, "target %d out of vocabulary at scored token %ld", target, k->row);
            return 1;
        }
        p36_kld_stats_add(k->stats, k->lp_base, k->lp_new, nv, target);
    }
    k->row++;
    return 0;
}

static void usage(void) {
    fprintf(stderr,
            "usage: p36-perplexity -m MODEL -f TEXT [options]\n"
            "  -c N               chunk size in tokens (default 512)\n"
            "  --chunks N         max chunks (default: all)\n"
            "  --bos ID           replace each chunk's first token with ID (default: none)\n"
            "  --prefill-chunk N  GPU prefill width (default: chunk size)\n"
            "  -ctk/-ctv TYPE     KV cache types (default q8_0 / q4_0)\n"
            "  --decode           score via per-token decode (slow cross-check)\n"
            "  --tokens FILE      eval6 tokens file (BCQTOK1); implies --decode, ctx/first from header\n"
            "  --write-ref FILE --ref-k K   write BCQREF1 teacher reference from this model (needs --tokens)\n"
            "  --kl-ref FILE --kl-out FILE  KL/top-k vs a BCQREF1 file; per-pos f32 kl,nll_q,q_tail,i32 flags\n"
            "  --dump FILE        per-token records: i32 target, i32 argmax, f32 nll, f32 pmax\n"
            "  --kld-save FILE    run 1: save reference log-probs (2*n_vocab+4 bytes per scored token)\n"
            "  --kld-base FILE    run 2: compare against a --kld-save file (KLD, same-top-p, PPL ratio)\n"
            "                     the two are mutually exclusive, batched mode only; both runs need\n"
            "                     identical text, -c, --chunks, --bos and KV cache types\n");
}

int main(int argc, char **argv) {
    const char *model = NULL, *file = NULL, *dump = NULL, *kld_save = NULL, *kld_base = NULL;
    const char *tokfile = NULL, *wref = NULL, *klref = NULL, *klout = NULL;
    int ref_k = 1024, tok_first = 0;
    int n_ctx = 512, chunks = 0, bos = -1, prefill_chunk = 0;
    bool decode = false;
    p36_kv_cache_type ctk = P36_KV_CACHE_Q8_0, ctv = P36_KV_CACHE_Q4_0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const bool has = i + 1 < argc;
        if ((!strcmp(a, "-m") || !strcmp(a, "--model")) && has) model = argv[++i];
        else if (!strcmp(a, "-f") && has) file = argv[++i];
        else if (!strcmp(a, "-c") && has) n_ctx = atoi(argv[++i]);
        else if (!strcmp(a, "--chunks") && has) chunks = atoi(argv[++i]);
        else if (!strcmp(a, "--bos") && has) bos = atoi(argv[++i]);
        else if (!strcmp(a, "--prefill-chunk") && has) prefill_chunk = atoi(argv[++i]);
        else if ((!strcmp(a, "-ctk") || !strcmp(a, "--cache-type-k")) && has) {
            if (!p36_parse_kv_cache_type(argv[++i], &ctk)) { usage(); return 2; }
        } else if ((!strcmp(a, "-ctv") || !strcmp(a, "--cache-type-v")) && has) {
            if (!p36_parse_kv_cache_type(argv[++i], &ctv)) { usage(); return 2; }
        } else if (!strcmp(a, "--decode")) decode = true;
        else if (!strcmp(a, "--dump") && has) dump = argv[++i];
        else if (!strcmp(a, "--tokens") && has) tokfile = argv[++i];
        else if (!strcmp(a, "--write-ref") && has) wref = argv[++i];
        else if (!strcmp(a, "--ref-k") && has) ref_k = atoi(argv[++i]);
        else if (!strcmp(a, "--kl-ref") && has) klref = argv[++i];
        else if (!strcmp(a, "--kl-out") && has) klout = argv[++i];
        else if (!strcmp(a, "--kld-save") && has) kld_save = argv[++i];
        else if (!strcmp(a, "--kld-base") && has) kld_base = argv[++i];
        else { usage(); return 2; }
    }
    int32_t tok_nchunks = 0;
    int *tok_data = NULL;
    if (tokfile) {
        FILE *tf = fopen(tokfile, "rb");
        char mg[8];
        int32_t hc, hx, hf;
        if (!tf) { perror(tokfile); return 1; }
        if (fread(mg, 1, 8, tf) != 8 || memcmp(mg, "BCQTOK1\0", 8) || !read_i32(tf, &hc) ||
            !read_i32(tf, &hx) || !read_i32(tf, &hf) || hc <= 0 || hx < 4 || hf < 1 || hf >= hx) {
            fprintf(stderr, "p36-perplexity: %s: bad BCQTOK1 header\n", tokfile); return 1;
        }
        tok_data = malloc(sizeof(int) * (size_t)hc * (size_t)hx);
        if (!tok_data || fread(tok_data, 4, (size_t)hc * (size_t)hx, tf) != (size_t)hc * (size_t)hx) {
            fprintf(stderr, "p36-perplexity: %s: truncated token data\n", tokfile); return 1;
        }
        fclose(tf);
        tok_nchunks = hc; n_ctx = hx; tok_first = hf; decode = true; bos = -1;
        if (!file) file = tokfile;
    }
    if ((wref || klref) && !tokfile) { fprintf(stderr, "p36-perplexity: --write-ref/--kl-ref need --tokens\n"); return 2; }
    if (wref && klref) { fprintf(stderr, "p36-perplexity: choose one of --write-ref / --kl-ref\n"); return 2; }
    if (klref && !klout) { fprintf(stderr, "p36-perplexity: --kl-ref needs --kl-out\n"); return 2; }
    if (ref_k < 5) { fprintf(stderr, "p36-perplexity: --ref-k must be >= 5\n"); return 2; }
    if (!model || !file || n_ctx < 4) { usage(); return 2; }
    if (kld_save && kld_base) {
        fprintf(stderr, "p36-perplexity: --kld-save and --kld-base are mutually exclusive\n");
        return 2;
    }
    if ((kld_save || kld_base) && decode) {
        fprintf(stderr, "p36-perplexity: --kld-save/--kld-base need the batched path, not --decode\n");
        return 2;
    }
    if (prefill_chunk <= 0) prefill_chunk = n_ctx;

    p36_engine_options opt = {0};
    opt.model_path = model;
    opt.backend = P36_BACKEND_VULKAN;
    opt.n_threads = 16;
    opt.context_size = n_ctx;
    opt.session_count = 1;
    opt.prefill_chunk = (uint32_t)prefill_chunk;
    opt.power_percent = 100;
    opt.cache_type_k = ctk;
    opt.cache_type_v = ctv;
    p36_engine *e = NULL;
    if (p36_engine_open(&e, &opt) != 0) return 1;

    p36_tokens toks = {0};
    int max_chunks;
    if (tokfile) {
        toks.v = tok_data; toks.len = tok_nchunks * n_ctx; toks.cap = toks.len;
        max_chunks = tok_nchunks;
    } else {
        char *text = read_file(file);
        if (!text) return 1;
        p36_tokenize_text(e, text, &toks);
        free(text);
        max_chunks = toks.len / n_ctx;
    }
    if (chunks <= 0 || chunks > max_chunks) chunks = max_chunks;
    const int first = tokfile ? tok_first : n_ctx / 2 + 1;   /* first scored target index */
    const int per_chunk = n_ctx - first;
    fprintf(stderr, "p36-perplexity: %d tokens, %d chunks of %d, %d scored/chunk, bos=%d, mode=%s\n",
            toks.len, chunks, n_ctx, per_chunk, bos, decode ? "decode" : "batched");

    FILE *rf_in = NULL, *rf_out = NULL, *ko = NULL;
    int nvocab_e = 0, ref_nv = 0;
    float *lp_k = NULL, *tmpf = NULL; int *ids_k = NULL; int top_ids[5];
    if (klref) {
        char mg[8]; int32_t rk, rv, rn;
        if (!(rf_in = fopen(klref, "rb"))) { perror(klref); return 1; }
        if (fread(mg, 1, 8, rf_in) != 8 || memcmp(mg, "BCQREF1\0", 8) || !read_i32(rf_in, &rk) ||
            !read_i32(rf_in, &rv) || !read_i32(rf_in, &rn)) {
            fprintf(stderr, "p36-perplexity: %s: bad BCQREF1 header\n", klref); return 1;
        }
        if (rn != tok_nchunks * (n_ctx - first) || rk < 5 || rk > rv) {
            fprintf(stderr, "p36-perplexity: ref mismatch: n_records=%d (want %d), K=%d\n",
                    rn, tok_nchunks * (n_ctx - first), rk);
            return 1;
        }
        ref_k = rk; ref_nv = rv;
        if (!(ko = fopen(klout, "wb"))) { perror(klout); return 1; }
    }
    if (wref && !(rf_out = fopen(wref, "wb"))) { perror(wref); return 1; }
    if (wref || klref) {  /* header/vocab checks happen at the first logits (n_vocab unknown until then) */
        lp_k = malloc(sizeof(float) * (size_t)ref_k); ids_k = malloc(sizeof(int) * (size_t)ref_k);
    }
    double kl_sum = 0, ptail_sum = 0, qtail_sum = 0; long n_t1 = 0, n_t5 = 0, n_s5 = 0;
    kld_state kld = {0};
    p36_kld_stats kstats = {0};
    const bool kld_on = kld_save || kld_base;
    if (kld_on) {
        if (chunks <= 0) { fprintf(stderr, "p36-perplexity: no complete chunk to score\n"); return 1; }
        const int nv = p36_qwen35_n_vocab();
        p36_kld_header cur = {
            .n_vocab = (uint32_t)nv, .n_ctx = (uint32_t)n_ctx, .n_chunks = (uint32_t)chunks,
            .bos = bos >= 0 ? (uint32_t)bos : P36_KLD_NO_BOS,
            .token_hash = p36_kld_hash_tokens(toks.v, (size_t)toks.len),
            .n_scored = (uint64_t)chunks * (uint64_t)per_chunk,
        };
        kld.n_vocab = cur.n_vocab;
        kld.first = first;
        kld.save = kld_save != NULL;
        if (kld_save) {
            const uint64_t need = p36_kld_file_bytes(&cur);
            uint64_t avail = 0;
            fprintf(stderr, "p36-perplexity: kld-save: %llu scored tokens x (4 + 2*%u) bytes = %.2f GiB\n",
                    (unsigned long long)cur.n_scored, cur.n_vocab, (double)need / 1073741824.0);
            if (p36_kld_free_bytes(kld_save, &avail) != 0) {
                fprintf(stderr, "p36-perplexity: cannot stat the filesystem of %s\n", kld_save);
                return 1;
            }
            if (avail < need) {
                fprintf(stderr, "p36-perplexity: refusing: need %.2f GiB, only %.2f GiB free at %s\n",
                        (double)need / 1073741824.0, (double)avail / 1073741824.0, kld_save);
                return 1;
            }
            if (!(kld.f = fopen(kld_save, "wb"))) { perror(kld_save); return 1; }
            if (p36_kld_header_write(kld.f, &cur) != 0) {
                fprintf(stderr, "p36-perplexity: header write failed\n");
                return 1;
            }
        } else {
            p36_kld_header base;
            char msg[256];
            if (!(kld.f = fopen(kld_base, "rb"))) { perror(kld_base); return 1; }
            const int hr = p36_kld_header_read(kld.f, &base);
            if (hr != 0) {
                fprintf(stderr, "p36-perplexity: %s: %s\n", kld_base,
                        hr == 2 ? "bad magic, not a P36KLD01 file" : "short or unreadable header");
                return 1;
            }
            if (p36_kld_header_compare(&base, &cur, msg, sizeof msg) != 0) {
                fprintf(stderr, "p36-perplexity: %s does not match this run: %s\n", kld_base, msg);
                return 1;
            }
            fseek(kld.f, 0, SEEK_END);
            if ((uint64_t)ftell(kld.f) != p36_kld_file_bytes(&base)) {
                fprintf(stderr, "p36-perplexity: %s has the wrong size (expected %llu bytes): truncated?\n",
                        kld_base, (unsigned long long)p36_kld_file_bytes(&base));
                return 1;
            }
            fseek(kld.f, (long)P36_KLD_HEADER_SIZE, SEEK_SET);
            if (p36_kld_stats_init(&kstats, (size_t)cur.n_scored) != 0) {
                fprintf(stderr, "p36-perplexity: out of memory for KLD values\n");
                return 1;
            }
            kld.stats = &kstats;
            kld.lp_base = malloc(sizeof(double) * (size_t)nv);
        }
        kld.lp_new = malloc(sizeof(double) * (size_t)nv);
        kld.scratch = malloc((size_t)2 * (size_t)nv);
        if (!kld.lp_new || !kld.scratch || (kld_base && !kld.lp_base)) {
            fprintf(stderr, "p36-perplexity: out of memory for KLD buffers\n");
            return 1;
        }
    }

    p36_session *s = NULL;
    if (p36_session_create(&s, e, n_ctx) != 0) { fprintf(stderr, "p36-perplexity: session create failed\n"); return 1; }

    FILE *df = NULL;
    if (dump && !(df = fopen(dump, "wb"))) { perror(dump); return 1; }
    int *buf = malloc(sizeof(int) * (size_t)n_ctx);
    float *nll = malloc(sizeof(float) * (size_t)per_chunk);
    float *pmax = malloc(sizeof(float) * (size_t)per_chunk);
    int *amax = malloc(sizeof(int) * (size_t)per_chunk);
    double nll_sum = 0.0, nll2_sum = 0.0;
    long count = 0;
    char err[256];
    const double t0 = now_sec();

    for (int c = 0; c < chunks; c++) {
        memcpy(buf, toks.v + (size_t)c * n_ctx, sizeof(int) * (size_t)n_ctx);
        if (bos >= 0) buf[0] = bos;
        p36_tokens chunk = { .v = buf, .len = n_ctx, .cap = n_ctx };
        if (!decode && kld_on) {
            kld.buf = buf;
            if (p36_session_score_tokens_rows(s, &chunk, first, nll, amax, pmax,
                                              kld_row, &kld, err, sizeof(err)) != 0) {
                fprintf(stderr, "p36-perplexity: chunk %d: %s%s%s\n", c, err,
                        kld.msg[0] ? ": " : "", kld.msg);
                return 1;
            }
        } else if (!decode) {
            if (p36_session_score_tokens(s, &chunk, first, nll, amax, pmax, err, sizeof(err)) != 0) {
                fprintf(stderr, "p36-perplexity: chunk %d: %s\n", c, err);
                return 1;
            }
        } else {
            p36_session_invalidate(s);
            p36_tokens pre = { .v = buf, .len = first, .cap = first };
            if (p36_session_sync(s, &pre, err, sizeof(err)) != 0) {
                fprintf(stderr, "p36-perplexity: sync chunk %d: %s\n", c, err);
                return 1;
            }
            for (int t = first; t < n_ctx; t++) {
                if (t > first && p36_session_eval(s, buf[t - 1], err, sizeof(err)) != 0) {
                    fprintf(stderr, "p36-perplexity: eval chunk %d pos %d: %s\n", c, t - 1, err);
                    return 1;
                }
                int nv = 0;
                const float *lg = p36_session_logits(s, &nv);
                if (!lg || nv <= 0) { fprintf(stderr, "p36-perplexity: no logits\n"); return 1; }
                score_logits(lg, nv, buf[t], &nll[t - first], &amax[t - first], &pmax[t - first]);
                if (wref || klref) {
                    if (!nvocab_e) {
                        nvocab_e = nv;
                        if (klref && ref_nv != nv) {
                            fprintf(stderr, "p36-perplexity: ref n_vocab=%d != model n_vocab=%d\n", ref_nv, nv); return 1;
                        }
                        if (wref) {
                            if (ref_k > nv) { fprintf(stderr, "p36-perplexity: --ref-k > n_vocab\n"); return 1; }
                            int32_t h[3] = { ref_k, nv, tok_nchunks * (n_ctx - first) };
                            fwrite("BCQREF1\0", 1, 8, rf_out); fwrite(h, 4, 3, rf_out);
                        }
                        tmpf = malloc(sizeof(float) * (size_t)nv);
                    }
                    if (nv != nvocab_e) { fprintf(stderr, "p36-perplexity: n_vocab changed\n"); return 1; }
                    const double lse = log_sum_exp(lg, nv);
                    const int tgt = buf[t];
                    if (wref) {
                        top_k(lg, nv, ref_k, ids_k, tmpf);
                        for (int i = 0; i < ref_k; i++) lp_k[i] = (float)((double)lg[ids_k[i]] - lse);
                        float lt = (float)((double)lg[tgt] - lse);
                        fwrite(ids_k, 4, (size_t)ref_k, rf_out);
                        fwrite(lp_k, 4, (size_t)ref_k, rf_out);
                        fwrite(&lt, 4, 1, rf_out);
                    } else {
                        float lt;
                        if (fread(ids_k, 4, (size_t)ref_k, rf_in) != (size_t)ref_k ||
                            fread(lp_k, 4, (size_t)ref_k, rf_in) != (size_t)ref_k || fread(&lt, 4, 1, rf_in) != 1) {
                            fprintf(stderr, "p36-perplexity: ref file truncated\n"); return 1;
                        }
                        double kl = 0, sp = 0, sq = 0;
                        for (int i = 0; i < ref_k; i++) {
                            const double lq = (double)lg[ids_k[i]] - lse, p = exp((double)lp_k[i]);
                            kl += p * ((double)lp_k[i] - lq);
                            sp += p; sq += exp(lq);
                        }
                        const double pt = 1.0 - sp;
                        /* fmax, not `if (qt < 1e-30)`: -ffast-math reassociates that to `sq > 1 - 1e-30` == `sq > 1`,
                         * so sq rounding to exactly 1 left qt = 0 and KL = inf. */
                        const double qt = fmax(1.0 - sq, 1e-30);
                        if (pt > 1e-12) kl += pt * log(pt / qt);
                        /* student top-5 */
                        for (int a = 0; a < 5; a++) top_ids[a] = -1;
                        for (int i = 0; i < nv; i++) {
                            int pos = 5;
                            while (pos > 0 && (top_ids[pos - 1] < 0 || lg[i] > lg[top_ids[pos - 1]])) pos--;
                            if (pos < 5) {
                                for (int a = 4; a > pos; a--) top_ids[a] = top_ids[a - 1];
                                top_ids[pos] = i;
                            }
                        }
                        int fl = 0;
                        if (top_ids[0] == ids_k[0]) fl |= 1;
                        for (int a = 0; a < 5; a++) if (top_ids[a] == ids_k[0]) fl |= 2;
                        for (int a = 0; a < 5; a++) if (ids_k[a] == top_ids[0]) fl |= 4;
                        float out[3] = { (float)kl, (float)(lse - (double)lg[tgt]), (float)qt };
                        int32_t flg = fl;
                        fwrite(out, 4, 3, ko); fwrite(&flg, 4, 1, ko);
                        kl_sum += kl; ptail_sum += pt; qtail_sum += qt;
                        n_t1 += fl & 1; n_t5 += (fl >> 1) & 1; n_s5 += (fl >> 2) & 1;
                    }
                }
            }
        }
        for (int k = 0; k < per_chunk; k++) {
            nll_sum += nll[k];
            nll2_sum += (double)nll[k] * nll[k];
            count++;
            if (df) {
                int32_t ri[2] = { buf[first + k], amax[k] };
                float rf[2] = { nll[k], pmax[k] };
                fwrite(ri, sizeof ri, 1, df);
                fwrite(rf, sizeof rf, 1, df);
            }
        }
        printf("[%d]%.4f,", c + 1, exp(nll_sum / (double)count));
        fflush(stdout);
    }
    const double mean = nll_sum / (double)count;
    const double var = nll2_sum / (double)count - mean * mean;
    const double se = sqrt(var / (double)(count - 1));
    printf("\nFinal estimate: PPL = %.4f +/- %.5f  (tokens=%ld, %.1fs)\n",
           exp(mean), exp(mean) * se, count, now_sec() - t0);
    if (df) fclose(df);
    if (rf_out) fclose(rf_out);
    if (ko) fclose(ko);
    if (klref)
        printf("KL = %.6f  top1 = %.4f%%  teacher-in-student-top5 = %.4f%%  student-in-teacher-top5 = %.4f%%  "
               "mean p_tail = %.3e  mean q_tail = %.3e  (K=%d, n=%ld)\n",
               kl_sum / count, 100.0 * n_t1 / count, 100.0 * n_t5 / count, 100.0 * n_s5 / count,
               ptail_sum / count, qtail_sum / count, ref_k, count);
    if (kld_on) {
        if (kld_save) {
            if (fclose(kld.f) != 0) { fprintf(stderr, "p36-perplexity: kld-save: close failed\n"); return 1; }
            printf("kld-save: wrote %ld scored tokens to %s\n", kld.row, kld_save);
        } else {
            fclose(kld.f);
            p36_kld_stats_report(&kstats, stdout);
            p36_kld_stats_free(&kstats);
        }
        free(kld.lp_new); free(kld.lp_base); free(kld.scratch);
    }
    free(buf); free(nll); free(pmax); free(amax);
    if (!tokfile) p36_tokens_free(&toks);
    p36_session_free(s);
    p36_engine_close(e);
    return 0;
}
