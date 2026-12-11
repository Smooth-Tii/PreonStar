/* Model-independent tests for p36_kld.c (KL-divergence mode of p36-perplexity). */
#include "../p36_kld.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int failures;

/* tmpfile() fails when /tmp is read-only: fall back to $TMPDIR, and let the
 * callers report a clean failure instead of crashing on a NULL stream. */
static FILE *open_tmp(void) {
    FILE *f = tmpfile();
    if (f) return f;
    const char *dir = getenv("TMPDIR");
    if (!dir || !*dir) return NULL;
    char path[512];
    snprintf(path, sizeof path, "%s/p36_kld_test_XXXXXX", dir);
    int fd = mkstemp(path);
    if (fd < 0) return NULL;
    unlink(path);
    f = fdopen(fd, "w+b");
    if (!f) close(fd);
    return f;
}

static void check(const char *name, int ok) {
    printf("%s: %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) failures++;
}

static uint64_t rng_state = 0x123456789abcdefull;
static double urand(void) {
    rng_state = rng_state * 6364136223846793005ull + 1442695040888963407ull;
    return (double)(rng_state >> 11) / 9007199254740992.0;
}

static void rand_logprobs(double *lp, int n) {
    float lg[64];     /* n <= 64 */
    for (int i = 0; i < n; i++) lg[i] = (float)(urand() * 12.0 - 6.0);
    p36_log_softmax_d(lg, n, lp);
}

static void test_self_kld(void) {
    double lp[16];
    rand_logprobs(lp, 16);
    const double k = p36_kld_logprobs(lp, lp, 16);
    check("KLD(p||p) == 0 within 1e-12", fabs(k) < 1e-12);
}

static void test_known(void) {
    /* p = (0.5, 0.5), q = (0.25, 0.75):
     * KLD = 0.5 ln(0.5/0.25) + 0.5 ln(0.5/0.75) = 0.5 ln 2 + 0.5 ln(2/3) = 0.5 ln(4/3) */
    double lp[2] = { log(0.5), log(0.5) }, lq[2] = { log(0.25), log(0.75) };
    const double want = 0.5 * log(4.0 / 3.0);
    check("known two-point KLD", fabs(p36_kld_logprobs(lp, lq, 2) - want) < 1e-12);
    /* and log-softmax of logits (0, ln 3) gives (0.25, 0.75) */
    float lg[2] = { 0.0f, (float)log(3.0) };
    double ls[2];
    p36_log_softmax_d(lg, 2, ls);
    check("log-softmax known values", fabs(exp(ls[0]) - 0.25) < 1e-7 && fabs(exp(ls[1]) - 0.75) < 1e-7);
    /* stability with huge logits */
    float big[3] = { 1000.0f, 1000.0f, 990.0f };
    double lb[3];
    p36_log_softmax_d(big, 3, lb);
    double s = exp(lb[0]) + exp(lb[1]) + exp(lb[2]);
    check("log-softmax stable for large logits", isfinite(lb[0]) && fabs(s - 1.0) < 1e-12);
}

static void test_random(void) {
    int nonneg = 1, asym = 0;
    for (int t = 0; t < 1000; t++) {
        double a[16], b[16];
        rand_logprobs(a, 16);
        rand_logprobs(b, 16);
        const double ab = p36_kld_logprobs(a, b, 16), ba = p36_kld_logprobs(b, a, 16);
        if (ab < -1e-12 || ba < -1e-12) nonneg = 0;
        if (fabs(ab - ba) > 1e-6) asym = 1;
    }
    check("KLD non-negative on 1000 random pairs", nonneg);
    check("KLD asymmetric on random pairs", asym);
}

static void test_half(void) {
    /* every half value survives half->float->half */
    int rt = 1;
    for (uint32_t h = 0; h < 65536; h++) {
        if (((h >> 10) & 0x1F) == 31) continue;   /* inf/nan */
        if (p36_f32_to_half(p36_half_to_f32((uint16_t)h)) != (uint16_t)h) { rt = 0; break; }
    }
    check("half->float->half identity for all finite halves", rt);
    const float vals[] = { 0.0f, -1e-8f, -1e-5f, -1e-3f, -0.5f, -1.0f, -3.14159f, -10.123f, -39.9f, -40.0f };
    int ok = 1;
    for (size_t i = 0; i < sizeof vals / sizeof *vals; i++) {
        const float v = vals[i];
        const float r = p36_half_to_f32(p36_f32_to_half(v));
        /* relative error <= 2^-11, absolute floor 2^-25 for denormals */
        const double tol = fmax(fabs((double)v) * 4.8829e-4, 3.0e-8);
        if (fabs((double)r - (double)v) > tol) { ok = 0; printf("  v=%g r=%g\n", (double)v, (double)r); }
    }
    check("half round trip error bounds (near 0, near -40)", ok);
    /* denormal: 2^-24 is the smallest half; 2^-25 ties to even (0); 1.5*2^-24 ties to 2 */
    check("half denormal exact", p36_f32_to_half(ldexpf(1.0f, -24)) == 1 &&
          p36_half_to_f32(1) == ldexpf(1.0f, -24) &&
          p36_f32_to_half(ldexpf(1.0f, -25)) == 0 &&
          p36_f32_to_half(ldexpf(1.5f, -24)) == 2 &&
          p36_f32_to_half(ldexpf(1.0f, -30)) == 0);
    check("half specials", p36_f32_to_half(1.0f) == 0x3C00 && p36_f32_to_half(-2.0f) == 0xC000 &&
          p36_f32_to_half(65504.0f) == 0x7BFF && p36_f32_to_half(70000.0f) == 0x7C00 &&
          p36_f32_to_half(-0.0f) == 0x8000);
    /* round to nearest even at 1 + 2^-11 (tie between 1.0 and 1+2^-10) */
    check("half ties to even", p36_f32_to_half(1.0f + ldexpf(1.0f, -11)) == 0x3C00 &&
          p36_f32_to_half(1.0f + 3.0f * ldexpf(1.0f, -11)) == 0x3C02);
}

static void test_hash(void) {
    const int a[3] = { 1, 2, 3 }, b[3] = { 1, 2, 4 };
    check("hash: empty is the fnv offset basis", p36_kld_hash_tokens(a, 0) == 0xcbf29ce484222325ull);
    check("hash: deterministic and sensitive",
          p36_kld_hash_tokens(a, 3) == p36_kld_hash_tokens(a, 3) &&
          p36_kld_hash_tokens(a, 3) != p36_kld_hash_tokens(b, 3));
    /* FNV-1a of the single byte 0x61 is af63dc4c8601ec8c; a token id 0x61 feeds 61 00 00 00 */
    const int one[1] = { 0x61 };
    uint64_t h = 0xcbf29ce484222325ull;
    const uint8_t bytes[4] = { 0x61, 0, 0, 0 };
    for (int i = 0; i < 4; i++) { h ^= bytes[i]; h *= 0x100000001b3ull; }
    check("hash: matches byte-wise fnv1a over LE bytes", p36_kld_hash_tokens(one, 1) == h);
}

static p36_kld_header sample_header(void) {
    p36_kld_header h = { 248320, 512, 7, 0xFFFFFFFFu, 0xdeadbeefcafef00dull, 7ull * 255ull };
    return h;
}

static void test_header(void) {
    FILE *f = open_tmp();
    p36_kld_header h = sample_header(), r;
    memset(&r, 0, sizeof r);
    int ok = f && p36_kld_header_write(f, &h) == 0;
    long sz = ok ? ftell(f) : -1;
    if (f) rewind(f);
    ok = ok && p36_kld_header_read(f, &r) == 0;
    check("header size is 40 bytes", sz == 40);
    check("header write/read round trip", ok && !memcmp(&h, &r, sizeof h));
    char m[256];
    check("identical header matches", p36_kld_header_compare(&h, &r, m, sizeof m) == 0);
    p36_kld_header c;
    int all = 1;
    c = h; c.n_vocab++;      all &= p36_kld_header_compare(&h, &c, m, sizeof m) == 1;
    c = h; c.n_ctx++;        all &= p36_kld_header_compare(&h, &c, m, sizeof m) == 2;
    c = h; c.n_chunks++;     all &= p36_kld_header_compare(&h, &c, m, sizeof m) == 3;
    c = h; c.bos = 5;        all &= p36_kld_header_compare(&h, &c, m, sizeof m) == 4;
    c = h; c.token_hash ^= 1; all &= p36_kld_header_compare(&h, &c, m, sizeof m) == 5;
    c = h; c.n_scored++;     all &= p36_kld_header_compare(&h, &c, m, sizeof m) == 6 && m[0] != 0;
    check("each mismatched header field is detected", all);
    /* bad magic and short file */
    FILE *g = open_tmp();
    if (g) {
        fwrite("NOTMAGIC", 1, 8, g);
        for (int i = 0; i < 32; i++) fputc(0, g);
        rewind(g);
    }
    check("bad magic detected", g && p36_kld_header_read(g, &r) == 2);
    FILE *s = open_tmp();
    if (s) {
        fwrite("P36KLD01", 1, 8, s);
        rewind(s);
    }
    check("short header detected", s && p36_kld_header_read(s, &r) == 1);
    check("file size formula", p36_kld_file_bytes(&h) == 40ull + h.n_scored * (4ull + 2ull * h.n_vocab));
    if (f) fclose(f);
    if (g) fclose(g);
    if (s) fclose(s);
}

static void test_record_and_stats(void) {
    enum { NV = 32 };
    FILE *f = open_tmp();
    double lp[NV], back[NV];
    uint8_t scratch[2 * NV];
    rand_logprobs(lp, NV);
    lp[3] = -100.0;                       /* must clamp to -40 */
    int ok = f && p36_kld_record_write(f, 17, lp, NV, scratch) == 0;
    if (f) rewind(f);
    int32_t tgt = 0;
    ok = ok && p36_kld_record_read(f, &tgt, back, NV, scratch) == 0 && tgt == 17;
    int bounded = 1;
    for (int i = 0; ok && i < NV; i++) {
        const double want = lp[i] < -40.0 ? -40.0 : lp[i];
        if (fabs(back[i] - want) > fabs(want) * 4.9e-4 + 1e-6) bounded = 0;
    }
    check("record write/read round trip", ok && bounded && back[3] == -40.0);
    if (f) fclose(f);

    p36_kld_stats st;
    p36_kld_stats_init(&st, 4);
    double a[NV], b[NV];
    rand_logprobs(a, NV);
    const double k0 = p36_kld_stats_add(&st, a, a, NV, 5);
    check("stats: identical distributions give KLD 0 and same top", fabs(k0) < 1e-12 && st.same_top == 1);
    rand_logprobs(b, NV);
    const double k1 = p36_kld_stats_add(&st, a, b, NV, 5);
    check("stats: KLD matches direct computation", fabs(k1 - p36_kld_logprobs(a, b, NV)) < 1e-15 && st.n == 2);
    p36_kld_stats_free(&st);
}

static void test_percentile(void) {
    float a[100];
    for (int i = 0; i < 100; i++) a[i] = (float)(99 - i);   /* 99..0, reversed */
    p36_kld_sort_floats(a, 100);
    check("percentile on known array",
          p36_kld_percentile_sorted(a, 100, 0.5) == 50.0f &&
          p36_kld_percentile_sorted(a, 100, 0.9) == 90.0f &&
          p36_kld_percentile_sorted(a, 100, 0.99) == 99.0f &&
          p36_kld_percentile_sorted(a, 100, 0.999) == 99.0f &&
          p36_kld_percentile_sorted(a, 100, 0.0) == 0.0f &&
          p36_kld_percentile_sorted(a, 1, 0.99) == 0.0f);
}

static void test_free_bytes(void) {
    uint64_t av = 0;
    check("statvfs free bytes on /tmp/x and bare name", p36_kld_free_bytes("/tmp/x.kld", &av) == 0 && av > 0 &&
          p36_kld_free_bytes("x.kld", &av) == 0);
}

int main(void) {
    test_self_kld();
    test_known();
    test_random();
    test_half();
    test_hash();
    test_header();
    test_record_and_stats();
    test_percentile();
    test_free_bytes();
    printf("%s (%d failure%s)\n", failures ? "FAIL" : "PASS", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
