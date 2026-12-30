/* The kernels of a QFN layer (p36_qfn_kernels.h) against plain f64 code on the CPU, with made-up data in the real sizes.
 *
 *   test_qfn_kernels               no GPU: the limits of the comparison find sums in fp16, a state in fp16 and wrong factors
 *   test_qfn_kernels --gpu         every kernel at 1, 2, 16, 17 and 512 tokens, texts of up to 60000 tokens. Some minutes.
 *   test_qfn_kernels --speed       the time of each part of a layer. With --kernels: the GPU time of each kernel
 *
 * The products with K-quant weights read fp16 rows, and those for 2 tokens and more also unpack the weights to fp16, as in the main tree.
 * So does the shared expert (Q8_0) from 32 tokens. The CPU code rounds the same operands and nothing else, all sums are f64. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "exp/qfn/p36_qfn_kernels.h"
#include "exp/qfn/p36_trellis.h"
#include "p36_quant.h"

enum { E = P36X_EMBD, R = P36X_RES, LOW = P36X_LOW, CONV = P36X_CONV, INNER = P36X_INNER, HEADS = P36X_HEADS, B = 19 /* different input rows */,
       TMAX = P36X_MAX_STEP, NE = 12, USED = 10, VOCAB = 1024, ROWS = 61440, F32 = 0, Q8_0 = 8, Q5_K = 13, Q6_K = 14, IQ4_NL = 20, BF16 = 30 };
/* Limits, relative to the largest value. A row that was computed goes through fp16 into the last product of a block: a value near the edge
 * between two fp16 numbers can fall to the other side. Rows that are off by 1e-6 before the rounding move the result by up to 1.2e-4 in the CPU
 * code (512 tokens), so these results have LIMIT_HALF. States are compared with LIMIT. */
#define LIMIT 3e-5
#define LIMIT_HALF 2e-4
/* The attention has a few large values among its 6144, and one of them on the other side moves the result by about 1e-4. Seen up to 2.1e-4 with 512
 * tokens on a BC-250. Looked into at 1.8e-4: the rows in front of the last product were off by 8e-6, the product alone, with these rows, by 5e-6. */
#define LIMIT_ATTN 4e-4

typedef enum { NO_FAULT, SUM_F16, STATE_F16, FACTOR } fault;

static int fails;
#define CHECK(ok, ...) do { const bool ok_ = (ok); printf("%s ", ok_ ? "ok  " : "FAIL"); printf(__VA_ARGS__); puts(""); fflush(stdout); fails += !ok_; } while (0)
#define NEED(e) do { if (!(e)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #e); exit(1); } } while (0)

static uint64_t rng = 1;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)(rng >> 16); }
static double unif(void) { return (rnd() + 0.5) / 4294967296.0; }
static float gauss(void) { return (float)(sqrt(-2.0 * log(unif())) * cos(6.283185307179586 * unif())); }
static float half(float f) { return p36_quant_f16_to_f32(p36_quant_f32_to_f16(f)); }
static void *mem(uint64_t bytes) { void *p = calloc(1, bytes); NEED(p); return p; }
static float *made(uint32_t n, float mean, float dev) { float *p = mem(n * 4ull); for (uint32_t i = 0; i < n; i++) p[i] = mean + dev * gauss(); return p; }

/* largest difference, relative to the largest value of b */
static double diff(const float *a, const double *b, uint64_t n) {
    double d = 0, m = 0;
    for (uint64_t i = 0; i < n; i++) {
        const double e = fabs(a[i] - b[i]);
        if (!(e <= d)) d = e;
        m = fmax(m, fabs(b[i]));
    }
    return m > 0 ? d / m : d;
}
static double diff64(const double *a, const double *b, uint64_t n) {
    double d = 0, m = 0;
    for (uint64_t i = 0; i < n; i++) { d = fmax(d, fabs(a[i] - b[i])); m = fmax(m, fabs(b[i])); }
    return d / m;
}

/* ---- weights ---- */

typedef struct { p36x_weight w; float *f; } mat;

static void put16(uint8_t *p, float v) { const uint16_t h = p36_quant_f32_to_f16(v); memcpy(p, &h, 2); }

/* random bits, with scales that give weights of about 1 / sqrt(in) */
static mat matrix(uint32_t type, uint32_t in, uint32_t out) {
    static const struct { uint32_t type, n, bytes, scale_at; float rms; } fmt[] =
        { { Q5_K, 256, 176, 0, 450 }, { Q6_K, 256, 210, 208, 1370 }, { Q8_0, 32, 34, 0, 74 }, { IQ4_NL, 32, 18, 0, 70 }, { BF16, 1, 2, 0, 0 }, { F32, 1, 4, 0, 0 } };
    uint32_t k = 0;
    while (fmt[k].type != type) k++;
    const uint64_t n = (uint64_t)in * out, blocks = n / fmt[k].n;
    uint8_t *q = mem(blocks * fmt[k].bytes);
    float *f = mem(n * 4u);
    const float dev = 1.0f / sqrtf((float)in);
    for (uint64_t b = 0; b < blocks; b++) {
        uint8_t *p = q + b * fmt[k].bytes;
        if (fmt[k].n == 1u) {
            const float v = dev * gauss();
            memcpy(p, (const uint8_t *)&v + (type == BF16 ? 2 : 0), fmt[k].bytes);
            continue;
        }
        for (uint32_t i = 0; i < fmt[k].bytes; i += 4u) { const uint32_t r = rnd(); memcpy(p + i, &r, fmt[k].bytes - i < 4u ? fmt[k].bytes - i : 4u); }
        const float d = dev / fmt[k].rms * (float)(0.5 + unif());
        put16(p + fmt[k].scale_at, d);
        if (type == Q5_K) put16(p + 2, 15.5f * d);
    }
    for (uint32_t r = 0; r < out; r++) NEED(p36_quant_dequantize(type, q + r * (in / fmt[k].n * (uint64_t)fmt[k].bytes), f + (uint64_t)r * in, in));
    return (mat){ { q, type, in, out }, f };
}

static struct {
    mat down, inject, up, head_down, head_up, output, key, value, qkv, gate, alpha, beta, out, q, k, v, index_q, index_k, router, sh_gate, sh_up, sh_down, scale;
    float *norm4, *norm_k, *norm_q, *norm_c, *conv, *a, *dt, *norm128, *norm_256q, *norm_256k, *norm_iq, *norm_ik, *cur /* B x E */, *res /* TMAX x R */;
    uint16_t *ngram_conv;
} w;

static void make_weights(void) {
    rng = 11;
    w.down = matrix(Q6_K, R, LOW); w.inject = matrix(Q6_K, R, 4); w.up = matrix(Q8_0, LOW, R);
    w.head_down = matrix(IQ4_NL, R, LOW); w.head_up = matrix(IQ4_NL, LOW, R); w.output = matrix(Q6_K, E, VOCAB);
    w.key = matrix(Q6_K, E, R); w.value = matrix(Q6_K, E, E);
    w.qkv = matrix(Q5_K, E, CONV); w.gate = matrix(Q5_K, E, INNER); w.alpha = matrix(Q5_K, E, 48); w.beta = matrix(Q5_K, E, 48); w.out = matrix(Q5_K, INNER, E);
    w.q = matrix(Q5_K, E, 2 * INNER); w.k = matrix(Q5_K, E, 512); w.v = matrix(Q5_K, E, 512);
    w.index_q = matrix(BF16, E, 512); w.index_k = matrix(BF16, E, 128);
    w.router = matrix(BF16, E, NE); w.sh_gate = matrix(Q5_K, E, 640); w.sh_up = matrix(Q5_K, E, 640); w.sh_down = matrix(Q8_0, 640, E); w.scale = matrix(F32, E, 1);
    w.norm4 = made(R, 1, 0.3f); w.norm_k = made(R, 1, 0.3f); w.norm_q = made(R, 1, 0.3f); w.norm_c = made(R, 1, 0.3f);
    w.conv = made(CONV * 4, 0, 0.5f); w.a = made(48, -0.05f, 0.01f); w.dt = made(48, -1, 0.5f); w.norm128 = made(128, 1, 0.3f);
    w.norm_256q = made(256, 1.5f, 0.3f); w.norm_256k = made(256, 1.5f, 0.3f); w.norm_iq = made(128, 1, 0.3f); w.norm_ik = made(128, 1, 0.3f);
    w.cur = made(B * E, 0, 1);
    w.res = made(TMAX * R, 0.1f, 1);
    w.ngram_conv = mem(R * 8);
    for (uint32_t i = 0; i < R * 4u; i++) w.ngram_conv[i] = p36_quant_f32_to_f16(0.5f * gauss());
}

/* ---- the CPU code ---- */

typedef struct { const mat *m; const float *x; double *y; bool f16_sum, f16_w; } job;
static void product_rows(void *ctx, uint64_t r0, uint64_t r1) {          /* a row here is an output row of the matrix, for B or n rows of x */
    const job *j = ctx;
    const uint32_t in = j->m->w.in, out = j->m->w.out;
    for (uint64_t i = r0; i < r1; i++) {
        const float *a = j->m->f + i % out * in, *x = j->x + i / out * in;
        if (j->f16_sum) {
            float s = 0;
            for (uint32_t k = 0; k < in; k++) s = half(s + a[k] * x[k]);
            j->y[i] = s;
            continue;
        }
        double s = 0;
        if (j->f16_w) for (uint32_t k = 0; k < in; k++) s += (double)half(a[k]) * x[k];
        else for (uint32_t k = 0; k < in; k++) s += (double)a[k] * x[k];
        j->y[i] = s;
    }
}
/* y: n x out. step: the tokens of the step, which choose the kernel */
static void product(double *y, const mat *m, const float *x, uint32_t n, uint32_t step, fault f) {
    const uint32_t in = m->w.in;
    const bool kq = m->w.type == Q5_K || m->w.type == Q6_K, down = m->w.type == Q8_0 && in == P36X_SHARED && step >= 32u;
    float *t = mem((uint64_t)n * in * 4u);
    for (uint64_t i = 0; i < (uint64_t)n * in; i++) t[i] = kq || down ? half(x[i]) : x[i];
    job j = { m, t, y, f == SUM_F16, (kq && step > 1u) || down };
    p36_gpu_parallel_for_rows((uint64_t)n * m->w.out, 64, product_rows, &j);
    free(t);
}
static double sig(double x) { return 1.0 / (1.0 + exp(-x)); }
static double norm_scale(const double *x, uint32_t n) { double s = 0; for (uint32_t i = 0; i < n; i++) s += x[i] * x[i]; return 1.0 / sqrt(s / n + 1e-6); }
static void narrow(float *dst, const double *src, uint64_t n) { for (uint64_t i = 0; i < n; i++) dst[i] = (float)src[i]; }
static void widen(double *dst, const float *src, uint64_t n) { for (uint64_t i = 0; i < n; i++) dst[i] = src[i]; }

static void add_ref(double *res, const double *block, const double *inj, uint32_t n) {
    for (uint32_t t = 0; t < n; t++) for (uint32_t i = 0; i < R; i++) res[t * R + i] += block[t * E + i % E] * 2.0 * sig(inj[t * 4u + i / E]);
}
/* cur, inj <- complete residual */
static void mix_ref(double *cur, double *inj, const double *res, const mat *down, const mat *inject, const mat *up, uint32_t n, fault f) {
    double *xn = mem(n * R * 8ull), *lo = mem(n * LOW * 8ull), *g = mem(n * R * 8ull);
    float *x = mem(n * R * 4ull), *lf = mem(n * LOW * 4ull);
    for (uint32_t s = 0; s < n * 4u; s++) {
        const double k = norm_scale(res + s * E, E);
        for (uint32_t i = 0; i < E; i++) xn[s * E + i] = res[s * E + i] * k * w.norm4[s % 4u * E + i];
    }
    narrow(x, xn, n * R);
    product(lo, down, x, n, n, f);
    if (inject) { product(inj, inject, x, n, n, f); for (uint32_t i = 0; i < n * 4u; i++) inj[i] /= 4.0; }
    for (uint32_t i = 0; i < n * LOW; i++) { const double v = f == FACTOR ? lo[i] : lo[i] / 4.0; lf[i] = (float)(v * sig(v)); }
    product(g, up, lf, n, n, f);
    for (uint32_t t = 0; t < n; t++) for (uint32_t i = 0; i < E; i++) {
        double s = 0;
        for (uint32_t k = 0; k < 4u; k++) s += xn[t * R + k * E + i] * sig(g[t * R + k * E + i]);
        cur[t * E + i] = s / 4.0;
    }
    free(xn); free(lo); free(g); free(x); free(lf);
}

/* key, value: products of the rows. back: 9 rows */
static void ngram_ref(double *res, double *back, const double *key, const double *value, uint32_t n) {
    double *z = mem((n + 9ull) * R * 8u);
    memcpy(z, back, 9u * R * 8ull);
    for (uint32_t t = 0; t < n; t++) for (uint32_t s = 0; s < 4u; s++) {
        const double *k = key + t % B * R + s * E, *v = value + t % B * E;
        double *r = res + t * R + s * E, *o = z + (t + 9u) * R + s * E, d = 0;
        const double nk = norm_scale(k, E), nr = norm_scale(r, E);
        for (uint32_t i = 0; i < E; i++) d += k[i] * nk * w.norm_k[s * E + i] * r[i] * nr * w.norm_q[s * E + i];
        d /= sqrt((double)E);
        const double g = sig((d >= 0 ? 1.0 : -1.0) * sqrt(fmax(fabs(d), 1e-6)));
        for (uint32_t i = 0; i < E; i++) { o[i] = v[i] * g; r[i] += o[i]; }
        const double no = norm_scale(o, E);
        for (uint32_t i = 0; i < E; i++) {
            const uint32_t c = s * E + i;
            o[i] = o[i] * no * w.norm_c[c];
            double a = 0;
            for (uint32_t j = 0; j < 4u; j++) a += p36_quant_f16_to_f32(w.ngram_conv[c * 4u + j]) * z[(t + 3u * j) * R + c];
            r[i] += a * sig(a);
        }
    }
    memcpy(back, z + (uint64_t)n * R, 9u * R * 8ull);
    free(z);
}

/* The products of the B input rows, and then the tokens one by one. token t of the step has input row (at + t) % B */
typedef struct { struct { double qkv[B * CONV], gate[B * INNER], alpha[B * 48], beta[B * 48]; } p[2]; /* one token, more */ double state[48 * 128 * 128], back[3 * CONV]; } delta;
static void delta_products(delta *d, fault f) {
    for (uint32_t i = 0; i < 2u; i++) {
        product(d->p[i].qkv, &w.qkv, w.cur, B, i + 1u, f); product(d->p[i].gate, &w.gate, w.cur, B, i + 1u, f);
        product(d->p[i].alpha, &w.alpha, w.cur, B, i + 1u, f); product(d->p[i].beta, &w.beta, w.cur, B, i + 1u, f);
    }
}
static void delta_ref(double *out, delta *d, uint32_t at, uint32_t n, fault f) {
    static double c[CONV], back[4 * CONV];
    float *y = mem((uint64_t)n * INNER * 4u);
    for (uint32_t t = 0; t < n; t++) {
        const uint32_t b = (at + t) % B;
        memcpy(back, d->back, sizeof(d->back));
        memcpy(back + 3 * CONV, d->p[n > 1u].qkv + b * CONV, CONV * 8u);
        for (uint32_t i = 0; i < CONV; i++) {
            double a = 0;
            for (uint32_t j = 0; j < 4u; j++) a += back[j * CONV + i] * w.conv[i * 4u + j];
            c[i] = a * sig(a);
        }
        memcpy(d->back, back + CONV, sizeof(d->back));
        for (uint32_t h = 0; h < 48u; h++) {
            const double *q = c + h % 16u * 128u, *k = c + 2048 + h % 16u * 128u, *v = c + 4096 + h * 128u;
            double *s = d->state + h * 16384u, nq = 0, nk = 0, sk[128] = { 0 }, o[128] = { 0 }, ss = 0;
            for (uint32_t i = 0; i < 128u; i++) { nq += q[i] * q[i]; nk += k[i] * k[i]; }
            nq = 1.0 / fmax(sqrt(nq), 1e-6); nk = 1.0 / fmax(sqrt(nk), 1e-6);
            const double decay = exp(log1p(exp(d->p[n > 1u].alpha[b * 48u + h] + w.dt[h])) * w.a[h]), beta = sig(d->p[n > 1u].beta[b * 48u + h]);
            for (uint32_t r = 0; r < 128u; r++) for (uint32_t j = 0; j < 128u; j++) { s[r * 128u + j] *= decay; sk[j] += s[r * 128u + j] * k[r] * nk; }
            for (uint32_t r = 0; r < 128u; r++) for (uint32_t j = 0; j < 128u; j++) {
                double *p = &s[r * 128u + j];
                *p += k[r] * nk * (v[j] - sk[j]) * beta;
                if (f == STATE_F16) *p = half((float)*p);
                o[j] += *p * q[r] * nq;
            }
            for (uint32_t j = 0; j < 128u; j++) { o[j] /= f == FACTOR ? 1.0 : sqrt(128.0); ss += o[j] * o[j]; }
            const double k2 = 1.0 / sqrt(ss / 128.0 + 1e-6);
            for (uint32_t j = 0; j < 128u; j++) y[(t * 48u + h) * 128u + j] = (float)(o[j] * k2 * w.norm128[j] * sig(d->p[n > 1u].gate[b * INNER + h * 128u + j]));
        }
    }
    product(out, &w.out, y, n, n, f);
    free(y);
}

/* norm, and rope on the first 64 of n values */
static void norm_rope(double *y, const double *x, const float *weight, uint32_t n, uint32_t pos) {
    const double s = norm_scale(x, n);
    for (uint32_t i = 0; i < n; i++) y[i] = x[i] * s * weight[i];
    for (uint32_t i = 0; i < 32u; i++) {
        const double a = pos * pow(1e7, -2.0 * i / 64.0), c = cos(a), z = sin(a), p = y[i], q = y[i + 32u];
        y[i] = p * c - q * z;
        y[i + 32u] = p * z + q * c;
    }
}

/* ---- no GPU: what the limit finds ---- */

static void test_limits(void) {
    static double a[B * CONV], b[B * CONV];
    static double res[4 * R], c1[4 * E], c2[4 * E], i1[16], i2[16];
    product(a, &w.qkv, w.cur, 4, 4, NO_FAULT);
    product(b, &w.qkv, w.cur, 4, 4, SUM_F16);
    CHECK(diff64(b, a, 4 * CONV) > 5 * LIMIT, "sums in fp16 are found: product off by %.1e, limit %.0e", diff64(b, a, 4 * CONV), LIMIT);
    widen(res, w.res, 4 * R);
    mix_ref(c1, i1, res, &w.down, &w.inject, &w.up, 4, NO_FAULT);
    for (fault f = SUM_F16; f <= FACTOR; f++) {
        if (f == STATE_F16) continue;
        mix_ref(c2, i2, res, &w.down, &w.inject, &w.up, 4, f);
        CHECK(diff64(c2, c1, 4 * E) > 5 * LIMIT, "%s: mixer off by %.1e", f == FACTOR ? "a missing factor 1/4 is found" : "sums in fp16 are found", diff64(c2, c1, 4 * E));
    }
    delta *d = mem(sizeof(*d)), *e = mem(sizeof(*e));
    double *o1 = mem(17 * E * 8), *o2 = mem(17 * E * 8);
    delta_products(d, NO_FAULT);
    memcpy(e, d, sizeof(*d));
    delta_ref(o1, d, 0, 17, NO_FAULT);
    delta_ref(o2, e, 0, 17, STATE_F16);
    CHECK(diff64(o2, o1, 17 * E) > 5 * LIMIT && diff64(e->state, d->state, 48 * 16384) > 5 * LIMIT, "a state in fp16 is found: delta net off by %.1e, state by %.1e",
          diff64(o2, o1, 17 * E), diff64(e->state, d->state, 48 * 16384));
    memcpy(e, d, sizeof(*d));
    memset(e->state, 0, sizeof(e->state)); memset(e->back, 0, sizeof(e->back));
    delta_products(e, SUM_F16);
    delta_ref(o2, e, 0, 17, SUM_F16);
    CHECK(diff64(o2, o1, 17 * E) > 5 * LIMIT, "sums in fp16 are found: delta net off by %.1e", diff64(o2, o1, 17 * E));
    free(d); free(e); free(o1); free(o2);
}

/* ---- GPU ---- */

static struct { p36x_vec cur, res; p36_gpu_tensor *out, *inj, *block, *big; } dev;
static float *got;          /* TMAX x 2 INNER */

static p36_gpu_tensor *buf(uint64_t floats) { p36_gpu_tensor *t = p36_gpu_tensor_alloc(floats * 4u); NEED(t); return t; }
static void put(p36_gpu_tensor *t, const float *x, uint64_t n) { NEED(p36_gpu_tensor_write(t, 0, x, n * 4u)); }
static const float *get(const p36_gpu_tensor *t, uint64_t n) { NEED(p36_gpu_tensor_read(t, 0, got, n * 4u)); return got; }

static void put_vec(const p36x_vec *v, const float *x, uint64_t n) {
    uint16_t *h = mem(n * 2u);
    for (uint64_t i = 0; i < n; i++) h[i] = p36_quant_f32_to_f16(x[i]);
    put(v->f32, x, n);
    NEED(p36_gpu_tensor_write(v->f16, 0, h, n * 2u));
    free(h);
}
/* cur: input rows (at + t) % B */
static void put_cur(uint32_t at, uint32_t n) {
    float *x = mem((uint64_t)n * E * 4u);
    for (uint32_t t = 0; t < n; t++) memcpy(x + t * E, w.cur + (at + t) % B * E, E * 4u);
    put_vec(&dev.cur, x, (uint64_t)n * E);
    free(x);
}
static void gpu_open(void) {
    NEED(p36_gpu_init() && p36x_qfn_ready());
    dev.cur = (p36x_vec){ buf(TMAX * E), buf(TMAX * E / 2) };
    dev.res = (p36x_vec){ buf(TMAX * R), buf(TMAX * R / 2) };
    dev.out = buf(TMAX * 2 * INNER); dev.inj = buf(TMAX * 4); dev.block = buf(TMAX * E); dev.big = buf(TMAX * E);
    got = mem(TMAX * 2ull * INNER * 4u);
}
static const uint32_t sizes[] = { 1, 2, 16, 17, 33, 512 };
enum { N_SIZE = sizeof(sizes) / sizeof(*sizes) };

static void gpu_products(void) {
    static double ref[B * 2 * INNER];
    const struct { const mat *m; const char *name; } all[] = {
        { &w.qkv, "Q5_K 2560 to 10240" }, { &w.q, "Q5_K 2560 to 12288" }, { &w.k, "Q5_K 2560 to 512" }, { &w.sh_up, "Q5_K 2560 to 640" }, { &w.alpha, "Q5_K 2560 to 48" },
        { &w.out, "Q5_K 6144 to 2560" }, { &w.down, "Q6_K 10240 to 320" }, { &w.inject, "Q6_K 10240 to 4" }, { &w.key, "Q6_K 2560 to 10240" },
        { &w.value, "Q6_K 2560 to 2560" }, { &w.up, "Q8_0 320 to 10240" }, { &w.sh_down, "Q8_0 640 to 2560" }, { &w.index_q, "BF16 2560 to 512" }, { &w.scale, "F32 2560 to 1" } };
    for (uint32_t i = 0; i < sizeof(all) / sizeof(*all); i++) {
        const p36x_weight *m = &all[i].m->w;
        float *x = mem((uint64_t)TMAX * m->in * 4u);
        rng = 100 + i;
        for (uint32_t k = 0; k < B * m->in; k++) x[k] = gauss();
        for (uint32_t t = B; t < TMAX; t++) memcpy(x + (uint64_t)t * m->in, x + t % B * m->in, m->in * 4u);
        put_vec(&dev.res, x, (uint64_t)TMAX * m->in);
        printf("     %-20s", all[i].name);
        double worst = 0;
        for (uint32_t k = 0; k < N_SIZE; k++) {
            double d = 0;
            product(ref, all[i].m, x, B, sizes[k], NO_FAULT);
            memset(got, 0x7f, TMAX * 4ull * m->out);
            put(dev.out, got, (uint64_t)TMAX * m->out);
            NEED(p36x_qfn_matmul(dev.out, m, &dev.res, sizes[k]));
            const float *y = get(dev.out, (uint64_t)sizes[k] * m->out);
            for (uint32_t t = 0; t < sizes[k]; t += B) {
                const uint32_t rows = sizes[k] - t < B ? sizes[k] - t : B;
                d = fmax(d, diff(y + (uint64_t)t * m->out, ref, (uint64_t)rows * m->out));
            }
            printf(" %u: %.1e", sizes[k], d);
            worst = fmax(worst, d);
        }
        puts("");
        CHECK(worst <= LIMIT, "product %s", all[i].name);
        free(x);
    }
}

static void gpu_mixer(void) {
    const p36x_mixer m = { w.norm4, w.down.w, w.inject.w, w.up.w };
    double *res = mem(TMAX * R * 8ull), *block = mem(TMAX * E * 8ull), *inj = mem(TMAX * 4 * 8), *cur = mem(TMAX * E * 8ull);
    float *bf = made(TMAX * E, 0, 0.5f), *jf = made(TMAX * 4, 0, 1);
    const mat head[2][2] = { { w.head_down, w.head_up }, { matrix(IQ4_NL, R, LOW), matrix(IQ4_NL, LOW, R) } };     /* two models in turn */
    for (uint32_t k = 0; k < N_SIZE; k++) for (uint32_t with = 0; with < 2u; with++) {
        const uint32_t n = sizes[k];
        widen(res, w.res, (uint64_t)n * R); widen(block, bf, (uint64_t)n * E); widen(inj, jf, n * 4u);
        if (with) add_ref(res, block, inj, n);
        mix_ref(cur, inj, res, &w.down, &w.inject, &w.up, n, NO_FAULT);
        put(dev.res.f32, w.res, (uint64_t)n * R); put(dev.block, bf, (uint64_t)n * E); put(dev.inj, jf, n * 4u);
        NEED(p36x_qfn_mix(&dev.cur, dev.inj, dev.res.f32, with ? dev.block : NULL, with ? dev.inj : NULL, &m, n));
        const double dr = diff(get(dev.res.f32, (uint64_t)n * R), res, (uint64_t)n * R), di = diff(get(dev.inj, n * 4u), inj, n * 4u);
        const double dc = diff(get(dev.cur.f32, (uint64_t)n * E), cur, (uint64_t)n * E);
        uint16_t *h = mem(n * E * 2ull);
        uint64_t bad = 0;
        NEED(p36_gpu_tensor_read(dev.cur.f16, 0, h, n * E * 2ull));
        for (uint32_t i = 0; i < n * E; i++) bad += h[i] != p36_quant_f32_to_f16(got[i]);
        free(h);
        CHECK(dr <= LIMIT && di <= LIMIT && dc <= LIMIT && !bad, "mixer, %3u tokens%s: cur off by %.1e, inject %.1e, residual %.1e, fp16 copy: %llu wrong", n,
              with ? " and the block before" : "", dc, di, dr, (unsigned long long)bad);
        if (!with) continue;
        const p36x_head hd = { w.norm4, head[k & 1u][0].w, head[k & 1u][1].w, w.output.w };
        static double logits[VOCAB];
        put(dev.res.f32, w.res, (uint64_t)n * R); put(dev.inj, jf, n * 4u);
        mix_ref(cur, NULL, res + (n - 1ull) * R, &head[k & 1u][0], NULL, &head[k & 1u][1], 1, NO_FAULT);
        float last[E];
        narrow(last, cur, E);
        product(logits, &w.output, last, 1, 1, NO_FAULT);
        NEED(p36x_qfn_head(dev.out, dev.res.f32, dev.block, dev.inj, &hd, n));
        const double dl = diff(get(dev.out, VOCAB), logits, VOCAB);
        put(dev.res.f32, w.res, (uint64_t)n * R);
        NEED(p36x_qfn_add(dev.res.f32, dev.block, dev.inj, n));
        const double da = diff(get(dev.res.f32, (uint64_t)n * R), res, (uint64_t)n * R);
        CHECK(dl <= LIMIT && da <= LIMIT, "head,  %3u tokens: off by %.1e. Only the residual: %.1e", n, dl, da);
    }
    free(res); free(block); free(inj); free(cur); free(bf); free(jf);
}

static const uint32_t steps[] = { 1, 2, 16, 17, 512, 1, 5, 1 };          /* one text */
enum { N_STEP = sizeof(steps) / sizeof(*steps) };

static void gpu_ngram(void) {
    const p36x_ngram m = { w.key.w, w.value.w, w.norm_k, w.norm_q, w.norm_c, w.ngram_conv };
    double *key = mem(2 * B * R * 8ull), *value = mem(2 * B * E * 8ull), *back = mem(9 * R * 8ull), *res = mem(TMAX * R * 8ull);
    float *zero = mem(9 * R * 4ull);
    p36_gpu_tensor *gb = buf(9 * R);
    put(gb, zero, 9 * R);
    for (uint32_t i = 0; i < 2u; i++) {          /* one token, more */
        product(key + i * B * R, &w.key, w.cur, B, i + 1u, NO_FAULT);
        product(value + i * B * E, &w.value, w.cur, B, i + 1u, NO_FAULT);
    }
    for (uint32_t k = 0; k < N_STEP; k++) {
        const uint32_t n = steps[k];
        put_cur(0, n);
        put(dev.res.f32, w.res, (uint64_t)n * R);
        widen(res, w.res, (uint64_t)n * R);
        ngram_ref(res, back, key + (n > 1u) * B * R, value + (n > 1u) * B * E, n);
        NEED(p36x_qfn_ngram(dev.res.f32, gb, dev.cur.f32, &m, n));
        const double d = diff(get(dev.res.f32, (uint64_t)n * R), res, (uint64_t)n * R), db = diff(get(gb, 9 * R), back, 9 * R);
        CHECK(d <= LIMIT && db <= LIMIT, "n-gram block, step of %3u: residual off by %.1e, rows for the next step %.1e", n, d, db);
    }
    p36_gpu_tensor_free(gb);
    free(key); free(value); free(back); free(res); free(zero);
}

static p36x_delta delta_weights(void) { return (p36x_delta){ w.qkv.w, w.gate.w, w.alpha.w, w.beta.w, w.out.w, w.conv, w.a, w.dt, w.norm128 }; }
static void gpu_delta(void) {
    const p36x_delta m = delta_weights();
    delta *d = mem(sizeof(*d));
    double *out = mem(TMAX * E * 8ull);
    p36_gpu_tensor *state = buf(P36X_DELTA_STATE_BYTES / 4), *back = buf(P36X_DELTA_BACK_BYTES / 4);
    float *zero = mem(P36X_DELTA_STATE_BYTES);
    put(state, zero, P36X_DELTA_STATE_BYTES / 4); put(back, zero, P36X_DELTA_BACK_BYTES / 4);
    delta_products(d, NO_FAULT);
    for (uint32_t k = 0, at = 0; k < N_STEP; at += steps[k++]) {
        const uint32_t n = steps[k];
        put_cur(at, n);
        delta_ref(out, d, at, n, NO_FAULT);
        NEED(p36x_qfn_delta(dev.out, state, back, &dev.cur, &m, n));
        const double o = diff(get(dev.out, (uint64_t)n * E), out, (uint64_t)n * E), s = diff(get(state, 48 * 16384), d->state, 48 * 16384);
        const double b = diff(get(back, 3 * CONV), d->back, 3 * CONV);
        CHECK(o <= LIMIT_HALF && s <= LIMIT && b <= LIMIT, "delta net, step of %3u: output off by %.1e, state %.1e, rows for the next step %.1e", n, o, s, b);
    }
    p36_gpu_tensor_free(state); p36_gpu_tensor_free(back);
    free(d); free(out); free(zero);
}

/* The attention of the text so far. The GPU has its own sine and cosine, and f32 angles, which are off by more the later the position. So the
 * rotated queries (a call of the main tree) and the index are checked with a limit of their own, and the CPU code goes on with those of the GPU.
 * K, V and the raw index keys are read back from the GPU after each step, checked, and used by the CPU code:
 * a value close to the middle of two 8-bit steps may round to either side.
 * The limit of the rotation, relative to the largest value of the row, is what Vulkan allows a correct driver:
 *   sine and cosine: off by 2^-11 up to an angle of pi. A pair of values turns by that much, times sqrt(2) = 7e-4.
 *   angle: position x pow(1e7, -i / 32). pow may be off by 6.5e-7 of its value (exp2: 3 + 2 |x| ulp, log2: 3 ulp), and value i has it i times.
 *          The worst i gives 5.3e-7 x position, times sqrt(2) = 7.5e-7. Vulkan has no limit for angles above pi: 1.5e-7 is added for the
 *          rounding when the driver takes off the full turns.
 * A position that is wrong by one turns the first pair by 1, which is far more. */
#define ROPE_LIMIT(pos) (7e-4 + 9e-7 * (pos))
static struct {
    double q[2][B * 2 * INNER], k[2][B * 512], v[2][B * 512] /* one token, more */, iq[2][B * 512] /* near, far */, ik[B * 128];
    mat far_q;
    uint32_t found, sparse;
    float (*kc)[512], (*vc)[512], (*raw)[128];
    float (*index)[128], (*qr)[HEADS][256];
    uint64_t odd, cells;
} at;

/* a value is off by half a step at most, and by 0.06 more because the step is an fp16 number */
static void kv_check(float (*dst)[512], const p36_gpu_tensor *cache, const double (*rows)[512], uint32_t pos0, uint32_t n, double rope) {
    uint8_t *have = mem(n * 544ull), want[544];
    NEED(p36_gpu_tensor_read(cache, pos0 * 544ull, have, n * 544ull));
    for (uint32_t t = 0; t < n; t++) {
        float x[512];
        double top = 0;
        narrow(x, rows[t], 512);
        for (uint32_t i = 0; i < 512u; i++) top = fmax(top, fabs(rows[t][i]));
        p36_quant_q8_0(x, want, 512);
        for (uint32_t i = 0; i < 544u; i++) if (i % 34u >= 2u && !(rope > 0 && i / 34u % 8u < 2u) /* rotated */) at.odd += have[t * 544u + i] != want[i];
        at.cells += 512u;
        NEED(p36_quant_dequantize(Q8_0, have + t * 544u, dst[pos0 + t], 512));
        for (uint32_t i = 0; i < 512u; i++) if (!(fabsf(dst[pos0 + t][i] - x[i]) <= 0.57 * p36_quant_f16_to_f32((uint16_t)(want[i / 32u * 34u] | want[i / 32u * 34u + 1u] << 8)) + rope * top)) at.odd += 1000000u;
    }
    free(have);
}
static void raw_check(const p36_gpu_tensor *cache, uint32_t pos0, uint32_t n) {
    uint32_t *have = mem(n * 144ull);
    NEED(p36_gpu_tensor_read(cache, pos0 * 144ull, have, n * 144ull));
    for (uint32_t t = 0; t < n; t++) for (uint32_t i = 0; i < 128u; i++) {
        float d, top = 0;
        memcpy(&d, &have[t * 36u + i / 32u], 4);
        for (uint32_t j = 0; j < 32u; j++) top = fmaxf(top, (float)fabs(at.ik[(pos0 + t) % B * 128u + i / 32u * 32u + j]));
        const int8_t q = (int8_t)(have[t * 36u + 4u + i / 4u] >> (i % 4u * 8u));
        at.raw[pos0 + t][i] = q == -128 ? -0.0f : d * (float)q;
        if (!(fabs(at.raw[pos0 + t][i] - at.ik[(pos0 + t) % B * 128u + i]) <= 0.65 * top / 127.0) || !(fabsf(d - top / 127.0f) <= 1e-3f * d)) at.odd += 1000000u;
    }
    free(have);
}
static int down(const void *a, const void *b) {        /* the best score first, the first group first if two are equal */
    const double *x = *(const double *const *)a, *y = *(const double *const *)b;
    return *x > *y ? -1 : *x < *y ? 1 : x < y ? -1 : 1;
}

/* the queries of a step, rotated by the GPU -> at.qr */
static double rotate_queries(uint32_t pos0, uint32_t n) {
    float *x = mem((uint64_t)n * 2u * INNER * 4u);
    for (uint32_t t = 0; t < n; t++) narrow(x + t * 2u * INNER, at.q[n > 1u] + (pos0 + t) % B * 2u * INNER, 2u * INNER);
    put(dev.out, x, (uint64_t)n * 2u * INNER);
    free(x);
    NEED(p36_gpu_rms_norm_rope_qwen_rows_tensor(dev.res.f32, dev.out, w.norm_256q, 1024, 0, 512, HEADS, pos0, n, 1e-6f));
    NEED(p36_gpu_tensor_read(dev.res.f32, 0, at.qr, n * sizeof(*at.qr)));
    double d = 0;
    for (uint32_t t = 0; t < n; t++) for (uint32_t h = 0; h < HEADS; h++) {
        double q[256];
        norm_rope(q, at.q[n > 1u] + (pos0 + t) % B * 2u * INNER + h * 512u, w.norm_256q, 256, pos0 + t);
        d = fmax(d, diff(at.qr[t][h], q, 256));
    }
    return d;
}
/* Far in a text the scores of thousands of groups lie closer together than the error of the rotation. There the index queries have zeros in
 * the 64 values that rotate, so both sides choose the same groups. */
enum { FAR = 16000 };
typedef struct { uint32_t pos0, n; double *y; bool *close; fault f; } attn_job;
static void attn_rows(void *ctx, uint64_t t0, uint64_t t1) {
    const attn_job *j = ctx;
    double *score = mem(ROWS / 4 * 8), **order = mem(ROWS / 4 * sizeof(double *));
    uint32_t *sel = mem(ROWS * 4);
    for (uint64_t t = t0; t < t1; t++) {
        const uint32_t pos = j->pos0 + (uint32_t)t, groups = (pos + 1u) / 4u;
        uint32_t n = 0;
        if (groups > 512u) {
            double q[4][128];
            for (uint32_t h = 0; h < 4u; h++) norm_rope(q[h], at.iq[pos >= FAR] + pos % B * 512u + h * 128u, w.norm_iq, 128, pos);
            for (uint32_t g = 0; g < groups; g++) {
                score[g] = 0;
                for (uint32_t h = 0; h < 4u; h++) { double s = 0; for (uint32_t i = 0; i < 128u; i++) s += q[h][i] * (double)at.index[g][i]; score[g] += fmax(s, 0) / sqrt(128.0); }
                order[g] = &score[g];
            }
            qsort(order, groups, sizeof(*order), down);
            const double gap = *order[511] - *order[512];
            j->close[t] = gap > 0 && gap < 2e-5 * *order[0];
            const uint32_t from = j->f == FACTOR ? 1u : 0u;          /* fault: the best group is not read, the one behind the limit is */
            for (uint32_t g = from; g < 512u + from; g++) for (uint32_t i = 0; i < 4u; i++) sel[n++] = (uint32_t)(order[g] - score) * 4u + i;
            for (uint32_t i = groups * 4u; i <= pos; i++) sel[n++] = i;
        } else for (uint32_t i = 0; i <= pos; i++) sel[n++] = i;
        for (uint32_t h = 0; h < HEADS; h++) {
            const double *qg = at.q[j->n > 1u] + pos % B * 2u * INNER + h * 512u;
            const float *q = at.qr[t][h];
            double p[2051], m = -1e300, sum = 0, y[256] = { 0 };
            const uint32_t kv = h / 12u * 256u;
            for (uint32_t i = 0; i < n; i++) { p[i] = 0; for (uint32_t d = 0; d < 256u; d++) p[i] += (double)q[d] * at.kc[sel[i]][kv + d]; p[i] /= 16.0; m = fmax(m, p[i]); }
            for (uint32_t i = 0; i < n; i++) { const double e = exp(p[i] - m); sum += e; for (uint32_t d = 0; d < 256u; d++) y[d] += e * at.vc[sel[i]][kv + d]; }
            for (uint32_t d = 0; d < 256u; d++) j->y[(t * HEADS + h) * 256u + d] = y[d] / sum * sig(qg[256u + d]);
        }
    }
    free(score); free(order); free(sel);
}

static p36x_attention attention_weights(bool far) {
    return (p36x_attention){ w.q.w, w.k.w, w.v.w, w.out.w, far ? at.far_q.w : w.index_q.w, w.index_k.w, w.norm_256q, w.norm_256k, w.norm_iq, w.norm_ik };
}
static void attn_step(p36x_attention_cache *c, uint32_t pos0, uint32_t n) {
    const p36x_attention m = attention_weights(pos0 >= FAR);
    put_cur(pos0 % B, n);
    NEED(p36x_qfn_attention(dev.out, c, &dev.cur, &m, pos0, n));
    get(dev.out, (uint64_t)n * E);
    double (*rows)[512] = mem(n * sizeof(*rows));
    for (uint32_t t = 0; t < n; t++) for (uint32_t h = 0; h < 2u; h++) norm_rope(rows[t] + h * 256u, at.k[n > 1u] + (pos0 + t) % B * 512u + h * 256u, w.norm_256k, 256, pos0 + t);
    kv_check(at.kc, c->k, (const double (*)[512])rows, pos0, n, ROPE_LIMIT(pos0 + n));
    for (uint32_t t = 0; t < n; t++) memcpy(rows[t], at.v[n > 1u] + (pos0 + t) % B * 512u, 512u * 8u);
    kv_check(at.vc, c->v, (const double (*)[512])rows, pos0, n, 0);
    raw_check(c->index_raw, pos0, n);
    free(rows);
    double ix = 0;
    for (uint32_t g = pos0 / 4u; g < (pos0 + n) / 4u; g++) {
        double mean[128] = { 0 }, want[128];
        for (uint32_t i = 0; i < 512u; i++) mean[i % 128u] += at.raw[g * 4u + i / 128u][i % 128u] / 4.0;
        norm_rope(want, mean, w.norm_ik, 128, g * 4u);
        NEED(p36_gpu_tensor_read(c->index, g * 512ull, at.index[g], 512));
        ix = fmax(ix, diff(at.index[g], want, 128));
    }
    double *y = mem((uint64_t)n * INNER * 8u), *out = mem((uint64_t)n * E * 8u), worst = 0, fault_off = 0;
    float *yf = mem((uint64_t)n * INNER * 4u);
    bool *close = mem(n);
    const bool sparse = (pos0 + n) / 4u > 512u;
    const double rope = rotate_queries(pos0, n);
    uint32_t skipped = 0;
    for (fault f = NO_FAULT; f <= FACTOR; f += FACTOR) {
        attn_job j = { pos0, n, y, close, f };
        p36_gpu_parallel_for_rows(n, 1, attn_rows, &j);
        narrow(yf, y, (uint64_t)n * INNER);
        product(out, &w.out, yf, n, n, NO_FAULT);
        for (uint32_t t = 0; t < n; t++) {
            const double d = diff(got + t * E, out + t * E, E);
            if (f == FACTOR) fault_off = fmax(fault_off, d);
            else if (close[t]) skipped++;
            else worst = fmax(worst, d);
        }
        if (!sparse) break;
    }
    CHECK(worst <= LIMIT_ATTN && ix <= ROPE_LIMIT(pos0 + n) && rope <= ROPE_LIMIT(pos0 + n) && skipped <= n / 4u + 1u, "attention, %3u tokens at %5u, %s: off by %.1e, rotation %.1e, index %.1e, %u tokens with a tie not compared", n, pos0,
          sparse ? "sparse" : "all cells", worst, rope, ix, skipped);
    if (sparse) { at.sparse++; at.found += fault_off > 3 * LIMIT_ATTN; }
    free(y); free(out); free(yf); free(close);
}
static void attn_products(void) {
    for (uint32_t i = 0; i < 2u; i++) {
        product(at.q[i], &w.q, w.cur, B, i + 1u, NO_FAULT); product(at.k[i], &w.k, w.cur, B, i + 1u, NO_FAULT); product(at.v[i], &w.v, w.cur, B, i + 1u, NO_FAULT);
    }
    product(at.iq[0], &w.index_q, w.cur, B, 1, NO_FAULT);
    at.far_q = matrix(BF16, E, 512);
    for (uint32_t i = 0; i < 512u; i++) if (i % 128u < 64u) { memset(at.far_q.f + i * E, 0, E * 4u); memset((uint8_t *)(uintptr_t)at.far_q.w.data + i * E * 2u, 0, E * 2u); }
    product(at.iq[1], &at.far_q, w.cur, B, 1, NO_FAULT);
    product(at.ik, &w.index_k, w.cur, B, 1, NO_FAULT);
    at.kc = mem(ROWS * sizeof(*at.kc)); at.vc = mem(ROWS * sizeof(*at.vc)); at.raw = mem(ROWS * sizeof(*at.raw)); at.index = mem(ROWS / 4 * sizeof(*at.index)); at.qr = mem(TMAX * sizeof(*at.qr));
}
/* a cache with made-up rows, so a test can start anywhere in a text */
static void made_cache(p36x_attention_cache *c) {
    NEED(p36x_qfn_cache_alloc(c, ROWS));
    float (*to[2])[512] = { at.kc, at.vc };
    p36_gpu_tensor *t[2] = { c->k, c->v };
    for (uint32_t i = 0; i < 2u; i++) {
        const mat m = matrix(Q8_0, 512, ROWS);
        memcpy(to[i], m.f, ROWS * 2048ull);
        NEED(p36_gpu_tensor_write(t[i], 0, m.w.data, ROWS * 544ull));
        free((void *)m.w.data);
        free(m.f);
    }
    uint32_t *raw = mem(ROWS * 144ull);
    for (uint32_t r = 0; r < ROWS; r++) for (uint32_t i = 0; i < 128u; i++) {
        const float d = 0.02f;
        const int q = (int)(rnd() % 255u) - 127;
        memcpy(&raw[r * 36u + i / 32u], &d, 4);
        raw[r * 36u + 4u + i / 4u] |= (uint32_t)(q & 255) << (i % 4u * 8u);
        at.raw[r][i] = d * (float)q;
    }
    for (uint32_t i = 0; i < ROWS / 4 * 128u; i++) at.index[i / 128u][i % 128u] = gauss();
    NEED(p36_gpu_tensor_write(c->index_raw, 0, raw, ROWS * 144ull) && p36_gpu_tensor_write(c->index, 0, at.index, ROWS / 4 * 512ull));
    free(raw);
}
static void gpu_attention(void) {
    static const uint32_t text[][14] = {         /* first position, steps */
        { 0, 1, 2, 5, 16, 17, 33 }, { 1535, 512 /* the last that reads all cells */, 1, 5, 1, 2, 4, 16, 17, 512 },
        { 2048, 3 /* the same, 3 cells behind the last group */ }, { 2050, 2 /* the change inside a step */ }, { 2048, 17 }, { 16377, 5 /* more than 4096 groups */, 1, 17, 512 },
        { 60001, 1, 2, 16, 17 } };
    p36x_attention_cache c;
    attn_products();
    made_cache(&c);
    for (uint32_t i = 0; i < sizeof(text) / sizeof(*text); i++) for (uint32_t k = 1, pos = text[i][0]; k < 14u && text[i][k]; pos += text[i][k++]) {
        attn_step(&c, pos, text[i][k]);
        if (pos > 2100u && text[i][k] == 17u) { attn_step(&c, pos + 14u, 1); attn_step(&c, pos + 15u, 2); }      /* back by 3 tokens */
    }
    CHECK(at.found * 2u >= at.sparse, "one wrong group of 512 is found in %u of %u steps", at.found, at.sparse);
    CHECK(at.odd * 100u <= at.cells, "K, V and raw keys in 8 bits: %llu of %llu values rounded to the other side", (unsigned long long)at.odd, (unsigned long long)at.cells);
    const p36x_attention m = attention_weights(false);
    puts("two messages must follow");
    CHECK(!p36x_qfn_attention(dev.out, &c, &dev.cur, &m, ROWS, 1) && !p36x_qfn_attention(dev.out, &c, &dev.cur, &m, ROWS - 16, 17), "refused: behind the end of the cache");
    p36x_qfn_cache_free(&c);
}

/* The routed experts have their own test. Here: which experts and weights they get, and the shared expert. */
static p36x_experts bank;
static p36_gpu_tensor *signs;
static void make_experts(uint32_t n) {
    const uint64_t gb = n * 640ull * 20u * P36X_TQK6_BYTES, db = n * 2560ull * 5u * P36X_TQK7_BYTES;
    uint8_t *g = mem(gb), *u = mem(gb), *d = mem(db);
    float s[640 + E];
    for (uint64_t i = 0; i < gb; i++) { g[i] = (uint8_t)rnd(); u[i] = (uint8_t)rnd(); }
    for (uint64_t i = 0; i < db; i++) d[i] = (uint8_t)rnd();
    for (uint64_t i = 0; i < gb; i += P36X_TQK6_BYTES) { put16(g + i, 0.02f); put16(u + i, 0.02f); }
    for (uint64_t i = 0; i < db; i += P36X_TQK7_BYTES) put16(d + i, 0.04f);
    for (uint32_t i = 0; i < 640u + E; i++) s[i] = rnd() & 1u ? 1.0f : -1.0f;
    const p36x_experts_file f = { g, u, d, P36X_TENSOR_TQK6, P36X_TENSOR_TQK6, P36X_TENSOR_TQK7, E, 640, E, n };
    NEED(p36x_experts_load(&bank, &f));
    signs = buf(640 + E);
    put(signs, s, 640 + E);
    free(g); free(u); free(d);
}
static p36x_ffn ffn_weights(const mat *router) { return (p36x_ffn){ router->w, w.sh_gate.w, w.sh_up.w, w.sh_down.w, w.scale.w, &bank, { signs, 640, 0 } }; }
static void gpu_ffn(void) {
    static double lo[B * NE], g[B * 640], u[B * 640], sh[B * E], sc[B];
    static float mid[B * 640];
    make_experts(NE);
    const p36x_ffn m = ffn_weights(&w.router);
    product(lo, &w.router, w.cur, B, 1, NO_FAULT); product(sc, &w.scale, w.cur, B, 1, NO_FAULT);
    p36_gpu_tensor *sel = buf(TMAX * USED), *wt = buf(TMAX * USED);
    double *ref = mem(TMAX * E * 8ull);
    for (uint32_t k = 0; k < N_SIZE; k++) {
        const uint32_t n = sizes[k];
        product(g, &w.sh_gate, w.cur, B, n, NO_FAULT); product(u, &w.sh_up, w.cur, B, n, NO_FAULT);
        for (uint32_t i = 0; i < B * 640u; i++) mid[i] = (float)(g[i] * sig(g[i]) * u[i]);
        product(sh, &w.sh_down, mid, B, n, NO_FAULT);
        uint32_t *s = mem(n * USED * 4ull);
        float *p = mem(n * USED * 4ull);
        for (uint32_t t = 0; t < n; t++) {
            const double *l = lo + t % B * NE;
            double sum = 0;
            for (uint32_t i = 0; i < NE; i++) {
                uint32_t better = 0;
                for (uint32_t j = 0; j < NE; j++) better += l[j] > l[i] || (l[j] == l[i] && j < i);
                if (better < USED) { s[t * USED + better] = i; sum += exp(l[i]); }
            }
            for (uint32_t i = 0; i < USED; i++) p[t * USED + i] = (float)(exp(l[s[t * USED + i]]) / sum);
        }
        NEED(p36_gpu_tensor_write(sel, 0, s, n * USED * 4ull));
        put(wt, p, n * USED);
        put_cur(0, n);
        NEED(p36x_experts_ffn(dev.out, &bank, &m.rotation, sel, wt, dev.cur.f32, n, USED));
        widen(ref, get(dev.out, (uint64_t)n * E), (uint64_t)n * E);
        for (uint32_t t = 0; t < n; t++) for (uint32_t i = 0; i < E; i++) ref[t * E + i] += sh[t % B * E + i] * sig(sc[t % B]);
        NEED(p36x_qfn_ffn(dev.out, &dev.cur, &m, n));
        const double d = diff(get(dev.out, (uint64_t)n * E), ref, (uint64_t)n * E);
        CHECK(d <= LIMIT_HALF, "experts, %3u tokens: off by %.1e", n, d);
        free(s); free(p);
    }
    p36_gpu_tensor_free(sel); p36_gpu_tensor_free(wt); p36_gpu_tensor_free(signs);
    p36x_experts_free(&bank);
    free(ref);
}

static void gpu_refused(void) {
    p36x_weight type = w.k.w, size = w.k.w;
    type.type = 12;      /* Q4_K */
    size.in = 2500;
    puts("four messages must follow");
    CHECK(!p36x_qfn_matmul(dev.out, &type, &dev.cur, 1) && !p36x_qfn_matmul(dev.out, &size, &dev.cur, 1) && !p36x_qfn_matmul(dev.out, &w.k.w, &dev.cur, 513) &&
          !p36x_qfn_matmul(dev.inj, &w.q.w, &dev.cur, 512), "refused: type, size, 513 tokens, small buffer");
}

/* ---- time ---- */

typedef enum { MIX, DELTA, ATTN, FFN, NGRAM, HEAD, N_PART } part;
static struct { p36_gpu_tensor *state, *back, *nback; p36x_attention_cache c; mat router; } sp;
static void call(part p, uint32_t n, uint32_t depth) {
    const p36x_mixer mx = { w.norm4, w.down.w, w.inject.w, w.up.w };
    const p36x_head hd = { w.norm4, w.head_down.w, w.head_up.w, w.output.w };
    const p36x_ngram ng = { w.key.w, w.value.w, w.norm_k, w.norm_q, w.norm_c, w.ngram_conv };
    const p36x_delta dl = delta_weights();
    const p36x_attention am = attention_weights(false);
    const p36x_ffn ff = ffn_weights(&sp.router);
    switch (p) {
    case MIX: NEED(p36x_qfn_mix(&(p36x_vec){ dev.big, dev.block }, dev.inj, dev.res.f32, dev.out, dev.inj, &mx, n)); break;
    case DELTA: NEED(p36x_qfn_delta(dev.out, sp.state, sp.back, &dev.cur, &dl, n)); break;
    case ATTN: NEED(p36x_qfn_attention(dev.out, &sp.c, &dev.cur, &am, depth, n)); break;
    case FFN: NEED(p36x_qfn_ffn(dev.out, &dev.cur, &ff, n)); break;
    case NGRAM: NEED(p36x_qfn_ngram(dev.res.f32, sp.nback, dev.cur.f32, &ng, n)); break;
    default: NEED(p36x_qfn_head(dev.big, dev.res.f32, dev.out, dev.inj, &hd, n)); break;
    }
}
static double timed(part p, uint32_t n, uint32_t depth, uint32_t calls) {       /* ms per call */
    struct timespec a, b;
    NEED(p36_gpu_synchronize());
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (uint32_t i = 0; i < calls; i++) call(p, n, depth);
    NEED(p36_gpu_synchronize());
    clock_gettime(CLOCK_MONOTONIC, &b);
    return ((double)(b.tv_sec - a.tv_sec) * 1e3 + (double)(b.tv_nsec - a.tv_nsec) * 1e-6) / calls;
}
static int by_value(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static void speed(bool kernels) {
    enum { REPS = 9, DEPTH = 65536 };
    static const struct { part p; const char *name; uint32_t depth; } parts[] = {
        { MIX, "mixer", 0 }, { DELTA, "delta net", 0 }, { FFN, "experts", 0 }, { NGRAM, "n-gram block", 0 }, { HEAD, "head without a real vocabulary", 0 },
        { ATTN, "attention at 1024", 1024 }, { ATTN, "attention at 16384", 16384 }, { ATTN, "attention at 65024", 65024 } };
    make_experts(512);
    sp.router = matrix(BF16, E, 512);
    sp.state = buf(P36X_DELTA_STATE_BYTES / 4); sp.back = buf(P36X_DELTA_BACK_BYTES / 4); sp.nback = buf(9 * R);
    NEED(p36x_qfn_cache_alloc(&sp.c, DEPTH));
    put_cur(0, TMAX);
    put(dev.res.f32, w.res, TMAX * R);
    for (uint32_t t = 0; t < DEPTH; t += TMAX) { call(ATTN, TMAX, t); NEED(p36_gpu_synchronize()); }
    for (double ms = 0; ms < 2500.0; ) ms += 8.0 * timed(FFN, TMAX, 0, 8);          /* until the clock is up */
    for (uint32_t i = 0; i < sizeof(parts) / sizeof(*parts); i++) for (uint32_t n = 1; n <= TMAX; n += TMAX - 1u) {
        double t[REPS];
        char label[80];
        const uint32_t calls = n == 1u ? 200u : 10u;
        if (kernels) p36_gpu_prof_reset();
        for (int r = 0; r < REPS; r++) t[r] = timed(parts[i].p, n, parts[i].depth, calls);
        qsort(t, REPS, sizeof(*t), by_value);
        printf("%-32s %3u tokens: median %.4f ms, %.4f to %.4f, %d x %u calls\n", parts[i].name, n, t[REPS / 2], t[0], t[REPS - 1], REPS, calls);
        fflush(stdout);
        snprintf(label, sizeof(label), "%s, %u tokens, %u calls", parts[i].name, n, REPS * calls);
        if (kernels) p36_gpu_prof_report(label);
    }
}

int main(int argc, char **argv) {
    bool gpu = false, time_it = false, kernels = false;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--gpu")) gpu = true;
        else if (!strcmp(argv[i], "--speed")) time_it = true;
        else if (!strcmp(argv[i], "--kernels")) kernels = true;
        else { fprintf(stderr, "unknown argument %s, see the first lines of tests/exp/test_qfn_kernels.c\n", argv[i]); return 2; }
    }
    make_weights();
    if (!gpu && !time_it) test_limits();
    else {
        if (kernels) setenv("P36_VK_PROF_KERNEL", "1", 1);
        gpu_open();
        if (gpu) { gpu_products(); gpu_mixer(); gpu_ngram(); gpu_delta(); gpu_ffn(); gpu_attention(); gpu_refused(); }
        if (time_it) speed(kernels);
        p36_gpu_cleanup();
    }
    printf("test_qfn_kernels: %s\n", fails ? "FAILED" : "ok");
    return fails != 0;
}
