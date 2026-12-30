/* The trellis formats, the repacking and the kernels of the Gyro experts against known numbers. Start it in the folder of the build.
 *
 *   test_qfn_experts               no GPU: the formats, one expert FFN in every step, the repacking, and faults that must be found
 *   test_qfn_experts --gpu         the kernels for each size of a step, with the same known numbers and with a full layer
 *   test_qfn_experts --speed       the time of a full layer. With --kernels: the GPU time of each kernel
 *   ... --file GGUF G U D          --gpu and --speed with a real layer of 512 experts: file offsets of its gate, up and down tensors
 *
 * Known numbers: tests/exp/vectors/README.md. A full layer without --file is made of the known blocks and of random bits: 537 MB. */
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "exp/qfn/p36_qfn_experts.h"
#include "exp/qfn/p36_trellis.h"
#include "p36_rpc.h"

#define uint uint32_t
#include "vulkan/exp/qfn_pf_rows_index.glsl"
#undef uint

enum { K = 2560, MID = 640, NE = 512, TMAX = 512, UMAX = 10, BASE = 40, GB = MID * 20 * P36X_TQK6_BYTES, DB = K * 5 * P36X_TQK7_BYTES,
       SIGNS = MID + K, POOL = 512, SPARE = 64 };
#define TOL_DECODE 1e-5      /* up to 16 tokens, relative to the largest value */
#define TOL_BATCH 1e-3       /* more tokens: x goes through fp16 */

static int fails;
#define CHECK(ok, ...) do { const bool ok_ = (ok); printf("%s ", ok_ ? "ok  " : "FAIL"); printf(__VA_ARGS__); puts(""); fails += !ok_; } while (0)
#define NEED(e) do { if (!(e)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #e); exit(1); } } while (0)

static uint64_t rng = 1;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)(rng >> 16); }
static double unif(void) { return (rnd() + 0.5) / 4294967296.0; }
static float gauss(void) { return (float)(sqrt(-2.0 * log(unif())) * cos(6.283185307179586 * unif())); }

static void *mem(uint64_t bytes) {
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    NEED(p != MAP_FAILED);
    return p;
}

static void read_file(const char *path, void *dst, size_t bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    NEED(fread(dst, 1, bytes, f) == bytes && fgetc(f) == EOF);
    fclose(f);
}

static bool sha_is(const void *data, size_t bytes, const char *want) {
    uint8_t h[32];
    char hex[65];
    p36_rpc_sha256(data, bytes, h);
    for (int i = 0; i < 32; i++) snprintf(hex + 2 * i, 3, "%02x", h[i]);
    if (strcmp(hex, want) == 0) return true;
    printf("     sha256 %s\n     wanted %s\n", hex, want);
    return false;
}

/* largest difference, relative to the largest value of b */
static double diff(const float *a, const float *b, uint64_t n) {
    double d = 0, m = 0;
    for (uint64_t i = 0; i < n; i++) {
        const double e = fabs((double)a[i] - b[i]);
        if (!(e <= d)) d = e;
        m = fmax(m, fabs((double)b[i]));
    }
    return m > 0 ? d / m : d;
}

/* ---- a step on the CPU, straight from the formats ---- */

typedef struct { const uint8_t *gate, *up, *down; uint32_t n_expert; } layer;
typedef enum { NO_FAULT, NO_MID_ROTATION, SIGNS_SWAPPED, WRONG_STRIDE, WRONG_ENTRY, N_FAULT } fault;
static const char *const fault_name[N_FAULT] = { "none", "input of down not rotated", "sign vectors swapped", "rows one block too close",
                                                 "one wrong codebook entry" };
typedef struct {
    float signs[SIGNS];              /* as in the file: 640 first */
    uint32_t n_tok, n_used;
    uint32_t sel[BASE * UMAX];
    float w[BASE * UMAX], x[BASE * K];
    float mid[BASE * UMAX * MID], rot[BASE * UMAX * MID], part[BASE * UMAX * K], out[BASE * K];
} step;

static void rotate(float *v, const float *signs, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) v[i] *= signs[i] * 0.08838834764831845f;
    for (uint32_t h = 1; h < 128u; h *= 2u)
        for (uint32_t i = 0; i < n; i++) if (!(i & h)) { const float a = v[i], b = v[i + h]; v[i] = a + b; v[i + h] = a - b; }
}

static float dotp(const float *a, const float *b, uint32_t n) {
    double s = 0;
    for (uint32_t i = 0; i < n; i++) s += (double)a[i] * b[i];
    return (float)s;
}

static void matrix(uint32_t type, const uint8_t *src, float *dst, uint32_t rows, uint32_t cols, fault f) {
    static uint32_t book[2048];
    memcpy(book, p36x_tq_codebook, sizeof(book));
    if (f == WRONG_ENTRY) book[1000] = 0x3c003c00u;
    const uint32_t block = type == P36X_TENSOR_TQK6 ? P36X_TQK6_BYTES : P36X_TQK7_BYTES, nb = cols / 128u;
    for (uint32_t r = 0; r < rows; r++)
        NEED(p36x_tq_decode(type, book, src + (uint64_t)r * (nb - (f == WRONG_STRIDE)) * block, dst + (uint64_t)r * cols, cols));
}

static void cpu_step(const layer *l, step *s, fault f) {
    float *g = malloc(MID * K * 4u), *u = malloc(MID * K * 4u), *d = malloc(MID * K * 4u), *xr = malloc(s->n_tok * K * 4u);
    const float *in = s->signs + (f == SIGNS_SWAPPED ? 0 : MID), *mid = s->signs + (f == SIGNS_SWAPPED ? K : 0);
    NEED(g && u && d && xr);
    memcpy(xr, s->x, s->n_tok * K * 4u);
    memset(s->out, 0, sizeof(s->out));
    for (uint32_t t = 0; t < s->n_tok; t++) rotate(xr + t * K, in, K);
    for (uint32_t e = 0; e < l->n_expert; e++) {
        bool here = false;
        for (uint32_t i = 0; i < s->n_tok * s->n_used; i++) {
            if (s->sel[i] != e) continue;
            if (!here) {
                matrix(P36X_TENSOR_TQK6, l->gate + (uint64_t)e * GB, g, MID, K, f);
                matrix(P36X_TENSOR_TQK6, l->up + (uint64_t)e * GB, u, MID, K, f);
                matrix(P36X_TENSOR_TQK7, l->down + (uint64_t)e * DB, d, K, MID, f);
                here = true;
            }
            const float *x = xr + i / s->n_used * K;
            float *m = s->mid + i * MID, *r = s->rot + i * MID, *p = s->part + i * K;
            for (uint32_t j = 0; j < MID; j++) {
                const float a = dotp(g + j * K, x, K);
                m[j] = a / (1.0f + expf(-a)) * dotp(u + j * K, x, K);
            }
            memcpy(r, m, MID * 4u);
            if (f != NO_MID_ROTATION) rotate(r, mid, MID);
            for (uint32_t j = 0; j < K; j++) p[j] = dotp(d + j * MID, r, MID);
        }
    }
    for (uint32_t i = 0; i < s->n_tok * s->n_used; i++)
        for (uint32_t j = 0; j < K; j++) s->out[i / s->n_used * K + j] += s->w[i] * s->part[i * K + j];
    free(g); free(u); free(d); free(xr);
}

/* ---- the known expert FFN, 256 x 128 x 128, inside experts of full size ---- */

static struct {
    uint8_t gate[2][128][2 * 26], up[2][128][2 * 26], down[2][128][30];
    int8_t signs_in[256], signs_mid[128];
    int32_t sel[3][2];
    float w[3][2], x[3][256], xr[3][256], mid[3][2][128], rot[3][2][128], part[3][2][128], out[3][128];
} known;
typedef struct { uint32_t n_expert, e0, e1, in, mid, out; } place;     /* in: block of 128 inputs, mid: block of 128 inner rows, out: row */

/* Everything around it: weights 0, other signs, x = 1. So the output must be 0 there, and nothing else may change. */
static layer put_known(const place *p, step *s) {
    uint8_t *g = mem((uint64_t)p->n_expert * GB + SPARE), *u = mem((uint64_t)p->n_expert * GB + SPARE), *d = mem((uint64_t)p->n_expert * DB + SPARE);
    for (uint32_t i = 0; i < 2u; i++) {
        const uint64_t e = i ? p->e1 : p->e0;
        for (uint32_t r = 0; r < 128u; r++) {
            const uint64_t at = e * GB + ((p->mid * 128u + r) * 20u + p->in) * 26u;
            memcpy(g + at, known.gate[i][r], 52);
            memcpy(u + at, known.up[i][r], 52);
            memcpy(d + e * DB + ((p->out + r) * 5u + p->mid) * 30u, known.down[i][r], 30);
        }
    }
    memset(s, 0, sizeof(*s));
    s->n_tok = 3; s->n_used = 2;
    for (uint32_t i = 0; i < SIGNS; i++) s->signs[i] = i % 3u ? 1.0f : -1.0f;
    for (uint32_t i = 0; i < 128u; i++) s->signs[p->mid * 128u + i] = known.signs_mid[i];
    for (uint32_t i = 0; i < 256u; i++) s->signs[MID + p->in * 128u + i] = known.signs_in[i];
    for (uint32_t i = 0; i < 3u * K; i++) s->x[i] = 1.0f;
    for (uint32_t t = 0; t < 3u; t++) {
        memcpy(s->x + t * K + p->in * 128u, known.x[t], sizeof(known.x[t]));
        for (uint32_t i = 0; i < 2u; i++) { s->sel[t * 2u + i] = known.sel[t][i] ? p->e1 : p->e0; s->w[t * 2u + i] = known.w[t][i]; }
    }
    return (layer){ g, u, d, p->n_expert };
}
static void drop(layer *l) {
    munmap((void *)l->gate, (uint64_t)l->n_expert * GB + SPARE);
    munmap((void *)l->up, (uint64_t)l->n_expert * GB + SPARE);
    munmap((void *)l->down, (uint64_t)l->n_expert * DB + SPARE);
}

/* n rows of a result against the known part, and 0 outside of it */
static double known_diff(const float *rows, uint32_t width, uint32_t at, const float *want, uint32_t n) {
    double d = 0;
    for (uint32_t r = 0; r < n; r++) {
        d = fmax(d, diff(rows + r * width + at, want + r * 128u, 128));
        for (uint32_t i = 0; i < width; i++) if ((i < at || i >= at + 128u) && rows[r * width + i] != 0.0f) return INFINITY;
    }
    return d;
}

/* ---- a full layer: known blocks and random bits ---- */

static uint8_t pool6[POOL][26], pool7[POOL][30];
static void made_pools(const uint8_t *blocks) {          /* 64 known blocks, then random bits with their scales */
    rng = 5;
    for (uint32_t i = 0; i < POOL; i++) {
        for (uint32_t j = 0; j < 26u; j++) pool6[i][j] = (uint8_t)rnd();
        for (uint32_t j = 0; j < 30u; j++) pool7[i][j] = (uint8_t)rnd();
        memcpy(pool6[i], blocks + 2176 + i % 64u * 26u, i < 64u ? 26 : 2);
        memcpy(pool7[i], blocks + 3840 + i % 64u * 30u, i < 64u ? 30 : 2);
    }
}
static uint32_t pick(uint32_t e, uint32_t r, uint32_t b, uint32_t m) {
    uint32_t h = (e * 640u + r) * 100u + b * 4u + m;
    h = (h ^ h >> 15) * 0x85ebca6bu;
    return (h ^ h >> 13) % POOL;
}
static void made_expert(uint32_t e, uint8_t *g, uint8_t *u, uint8_t *d) {
    for (uint32_t r = 0; r < MID; r++) for (uint32_t b = 0; b < 20u; b++, g += 26, u += 26) {
        memcpy(g, pool6[pick(e, r, b, 0)], 26);
        memcpy(u, pool6[pick(e, r, b, 1)], 26);
    }
    for (uint32_t r = 0; r < K; r++) for (uint32_t b = 0; b < 5u; b++, d += 30) memcpy(d, pool7[pick(e, r, b, 2)], 30);
}
static layer made_layer(void) {
    uint8_t *g = mem((uint64_t)NE * GB + SPARE), *u = mem((uint64_t)NE * GB + SPARE), *d = mem((uint64_t)NE * DB + SPARE);
    for (uint32_t e = 0; e < NE; e++) made_expert(e, g + (uint64_t)e * GB, u + (uint64_t)e * GB, d + (uint64_t)e * DB);
    return (layer){ g, u, d, NE };
}
static layer file_layer(char **a) {
    const int fd = open(a[0], O_RDONLY);
    if (fd < 0) { perror(a[0]); exit(1); }
    const off_t size = lseek(fd, 0, SEEK_END);
    const uint8_t *m = mmap(NULL, (size_t)size, PROT_READ, MAP_PRIVATE, fd, 0);
    NEED(m != MAP_FAILED);
    close(fd);
    uint64_t at[3];
    for (int i = 0; i < 3; i++) { at[i] = strtoull(a[1 + i], NULL, 10); NEED(at[i] && at[i] + (uint64_t)NE * (i < 2 ? GB : DB) <= (uint64_t)size); }
    return (layer){ m + at[0], m + at[1], m + at[2], NE };
}

/* ---- no GPU ---- */

static void test_formats(const uint8_t *blocks) {
    static float w[64 * 128];
    CHECK(sha_is(p36x_tq_codebook, sizeof(p36x_tq_codebook), "ee481f151d8947ce8b08817fdf89d0a56d647b6435ceb3df0f079ea748e0e588"), "codebook");
    NEED(p36_quant_dequantize(P36X_TENSOR_TQK6, blocks + 2176, w, 64 * 128));
    CHECK(sha_is(w, sizeof(w), "543f72268d8ba6430b7825e458a78b47d5b8cf762ff9db53e2708c2436b5485d"), "TQK6: 64 blocks, all bits");
    NEED(p36_quant_dequantize(P36X_TENSOR_TQK7, blocks + 3840, w, 64 * 128));
    CHECK(sha_is(w, sizeof(w), "39873fb45f34729f785ae60c8dc84ee210fb8a5c3e3faf3c2ec422eb5180836e"), "TQK7: 64 blocks, all bits");
    CHECK(!p36x_tq_decode(P36X_TENSOR_TQK6, p36x_tq_codebook, blocks, w, 64) && !p36x_tq_decode(144, p36x_tq_codebook, blocks, w, 128),
          "refused: half a block, and TQ2_T");
}

static void test_known(step *s) {
    static const place at[] = { { 2, 0, 1, 0, 0, 0 }, { 2, 0, 1, 18, 4, 2432 } };
    for (int i = 0; i < 2; i++) {
        layer l = put_known(&at[i], s);
        cpu_step(&l, s, NO_FAULT);
        const uint32_t m = at[i].mid * 128u;
        const double d[4] = { known_diff(s->mid, MID, m, known.mid[0][0], 6), known_diff(s->rot, MID, m, known.rot[0][0], 6),
                              known_diff(s->part, K, at[i].out, known.part[0][0], 6), known_diff(s->out, K, at[i].out, known.out[0], 3) };
        CHECK(d[0] < 1e-6 && d[1] < 1e-6 && d[2] < 1e-6 && d[3] < 1e-6,
              "known FFN on the CPU at %u %u %u: inner %.1e, rotated %.1e, down %.1e, output %.1e", at[i].in, at[i].mid, at[i].out, d[0], d[1], d[2], d[3]);
        for (fault f = 1; i && f < N_FAULT; f++) {
            cpu_step(&l, s, f);
            double e = 0;
            for (uint32_t t = 0; t < 3u; t++) e = fmax(e, diff(s->out + t * K + at[i].out, known.out[t], 128));
            CHECK(e > 10 * TOL_BATCH, "fault is found: %s, off by %.1e", fault_name[f], e);
        }
        drop(&l);
    }
}

/* Unpack with the index functions of the shader. The hash is the one of tools for the same expert, made before with other code. */
static void test_repack(void) {
    enum { E = 511 };
    uint8_t *g = malloc(GB), *u = malloc(GB), *d = malloc(DB);
    const size_t gu_b = (size_t)p36x_repack_gate_up_bytes(MID, 20), dn_b = (size_t)p36x_repack_down_bytes(K);
    uint32_t *gu = malloc(gu_b), *dn = malloc(dn_b);
    uint64_t bad = 0, states = 0;
    NEED(g && u && d && gu && dn);
    made_expert(E, g, u, d);
    p36x_repack_gate_up((uint8_t *)gu, g, u, MID, 20);
    p36x_repack_down((uint8_t *)dn, d, K);
    for (uint32_t kb = 6; kb <= 7u; kb++) {
        const uint32_t rows = kb == 6u ? 2u * MID : K, nb = kb == 6u ? 20u : 5u;
        for (uint32_t row = 0; row < rows; row++) for (uint32_t b = 0; b < nb; b++) {
            const bool is_up = kb == 6u && row >= MID;
            const uint32_t r = is_up ? row - MID : row, tile = r >> 6, lane = r & 63u;
            const uint8_t *src = (kb == 7u ? d : is_up ? u : g) + (r * nb + b) * (2u + 4u * kb);
            uint32_t w[7], bits[8] = { 0 };
            for (uint32_t i = 0; i < kb; i++) {
                const uint32_t k = kb == 6u ? i + (is_up ? 6u : 0u) : i + (7u * b & 3u);
                w[i] = kb == 6u ? gu[qr_gu_q(0, tile, b, k >> 2, lane) * 4u + (k & 3u)] : dn[qr_dn_q(0, tile, qr_dn_chunk(b, k >> 2), lane) * 4u + (k & 3u)];
            }
            const uint32_t sc = kb == 6u ? gu[qr_gu_sc(0, tile, b, lane)] >> (is_up ? 16 : 0) : dn[qr_dn_sc(0, tile, b, lane)] >> (b & 1u ? 16 : 0);
            bad += (sc & 0xffffu) != (src[0] | (uint32_t)src[1] << 8) || memcmp(w, src + 2, 4u * kb) != 0;
            memcpy(bits, src + 2, 4u * kb);
            for (uint32_t t = 0; t < 32u; t++) {           /* the 15 bits one by one against the windows of the shader */
                const uint32_t ks = t >> 3, sh = qr_win_sh(kb, ks);
                const uint32_t w0 = w[qr_win_dw(kb, ks, 0)], w1 = w[qr_win_dw(kb, ks, 1)], w2 = w[qr_win_dw(kb, ks, 2)];
                uint32_t want = 0;
                for (uint32_t i = 0; i < 15u; i++) { const uint32_t at = ((31u - t) * kb + i) % (32u * kb); want |= (bits[at >> 5] >> (at & 31u) & 1u) << i; }
                states += qr_state(kb, qr_fsh(w0, w1, sh), qr_fsh(w1, w2, sh), t & 7u) != want;
            }
        }
    }
    CHECK(!bad && !states, "repacking: every block is found again, %llu wrong blocks, %llu wrong states", (unsigned long long)bad, (unsigned long long)states);
    CHECK(sha_is(gu, gu_b, "444b38df65f05112d3266ca951f9da25e50bb1d47d3fd8bf5943f15d73ac80f0") && sha_is(dn, dn_b, "c41e3bc60024bb0ec7967eb45a95362bda9b637083e97122b77d437b507269f2"), "repacking: the bytes of the Python tool that made our earlier files");
    free(g); free(u); free(d); free(gu); free(dn);
}

static void test_pool(void) {          /* the full layer uses the whole codebook */
    static bool seen[2048];
    uint32_t n = 0;
    for (uint32_t i = 0; i < POOL; i++) for (uint32_t t = 0; t < 32u; t++) {
        uint32_t w[7], s = 0;
        memcpy(w, pool6[i] + 2, 24);
        for (uint32_t j = 0; j < 15u; j++) { const uint32_t at = ((31u - t) * 6u + j) % 192u; s |= (w[at >> 5] >> (at & 31u) & 1u) << j; }
        const uint32_t h = s * 0x9e3779b1u;
        seen[h >> 21] = seen[(h >> 10) & 2047u] = true;
    }
    for (uint32_t i = 0; i < 2048u; i++) n += seen[i];
    CHECK(n == 2048u, "the full layer uses %u of 2048 codebook entries", n);
}

/* ---- GPU ---- */

static struct { p36_gpu_tensor *signs, *sel, *w, *x, *out; } dev;
static p36x_experts bank;
static float *got;

static p36x_experts_file as_file(const layer *l) {
    return (p36x_experts_file){ l->gate, l->up, l->down, P36X_TENSOR_TQK6, P36X_TENSOR_TQK6, P36X_TENSOR_TQK7, K, MID, K, l->n_expert };
}
static double load(const layer *l) {
    const p36x_experts_file f = as_file(l);
    struct timespec a, b;
    p36x_experts_free(&bank);
    clock_gettime(CLOCK_MONOTONIC, &a);
    NEED(p36x_experts_load(&bank, &f));
    clock_gettime(CLOCK_MONOTONIC, &b);
    return (double)(b.tv_sec - a.tv_sec) + (double)(b.tv_nsec - a.tv_nsec) * 1e-9;
}
static void gpu_open(void) {
    NEED(p36_gpu_init());
    dev.signs = p36_gpu_tensor_alloc(SIGNS * 4u);
    dev.sel = p36_gpu_tensor_alloc(TMAX * UMAX * 4u);
    dev.w = p36_gpu_tensor_alloc(TMAX * UMAX * 4u);
    dev.x = p36_gpu_tensor_alloc(TMAX * K * 4u);
    dev.out = p36_gpu_tensor_alloc(TMAX * K * 4u);
    got = malloc(TMAX * K * 4u);
    NEED(dev.signs && dev.sel && dev.w && dev.x && dev.out && got);
}
/* token t of the step is token t % s->n_tok of s, so one CPU step is the reference of every size */
static double gpu_step(const step *s, uint32_t n_tok, bool swap_signs, double *known_d, uint32_t at) {
    static uint32_t sel[TMAX * UMAX];
    static float w[TMAX * UMAX], x[TMAX * K];
    const uint32_t u = s->n_used;
    for (uint32_t t = 0; t < n_tok; t++) {
        const uint32_t b = t % s->n_tok;
        memcpy(sel + t * u, s->sel + b * u, u * 4u);
        memcpy(w + t * u, s->w + b * u, u * 4u);
        memcpy(x + t * K, s->x + b * K, K * 4u);
    }
    const p36x_rotation rot = { dev.signs, swap_signs ? 0u : MID, swap_signs ? K : 0u };
    NEED(p36_gpu_tensor_write(dev.signs, 0, s->signs, sizeof(s->signs)) && p36_gpu_tensor_write(dev.sel, 0, sel, n_tok * u * 4u) &&
         p36_gpu_tensor_write(dev.w, 0, w, n_tok * u * 4u) && p36_gpu_tensor_write(dev.x, 0, x, n_tok * K * 4u));
    NEED(p36x_experts_ffn(dev.out, &bank, &rot, dev.sel, dev.w, dev.x, n_tok, u) && p36_gpu_tensor_read(dev.out, 0, got, n_tok * K * 4u));
    double d = 0;
    if (known_d) *known_d = 0;
    for (uint32_t t = 0; t < n_tok; t++) {
        d = fmax(d, diff(got + t * K, s->out + t % s->n_tok * K, K));
        if (known_d) *known_d = fmax(*known_d, known_diff(got + t * K, K, at, known.out[t % 3u], 1));
    }
    return d;
}
static const uint32_t sizes[] = { 1, 2, 3, 8, 9, 16, 17, 33, 64, 65, 70, 512 };
enum { N_SIZE = sizeof(sizes) / sizeof(*sizes) };
static double limit(uint32_t n_tok) { return n_tok <= 16u ? TOL_DECODE : TOL_BATCH; }

static void gpu_known(step *s) {
    static const place at[] = { { 512, 0, 511, 0, 0, 0 }, { 300, 256, 255, 18, 4, 2432 }, { 2, 1, 0, 7, 2, 1000 } };
    for (int i = 0; i < 3; i++) {
        layer l = put_known(&at[i], s);
        cpu_step(&l, s, NO_FAULT);
        load(&l);
        printf("known FFN, experts %u and %u of %u, position %u %u %u\n", at[i].e0, at[i].e1, at[i].n_expert, at[i].in, at[i].mid, at[i].out);
        for (uint32_t k = 0; k < N_SIZE; k++) {
            double d;
            gpu_step(s, sizes[k], false, &d, at[i].out);
            CHECK(d <= limit(sizes[k]), "%3u tokens: off by %.1e", sizes[k], d);
        }
        for (uint32_t k = 0; i == 1 && k < N_SIZE; k += 3u) {
            double d;
            gpu_step(s, sizes[k], true, &d, at[i].out);
            CHECK(d > 10 * TOL_BATCH, "%3u tokens, fault is found: %s, off by %.1e", sizes[k], fault_name[SIGNS_SWAPPED], d);
        }
        if (i == 1) {
            const layer shifted = { l.gate + P36X_TQK6_BYTES, l.up + P36X_TQK6_BYTES, l.down, l.n_expert };
            double d;
            load(&shifted);
            gpu_step(s, 3, false, &d, at[i].out);
            CHECK(d > 10 * TOL_BATCH, "  3 tokens, fault is found: gate and up one block off, by %.1e", d);
        }
        drop(&l);
    }
}

static void random_step(step *s) {     /* expert 511 is in every token: a full list of tiles for one expert */
    memset(s, 0, sizeof(*s));
    s->n_tok = BASE; s->n_used = UMAX;
    rng = 77;
    for (uint32_t i = 0; i < SIGNS; i++) s->signs[i] = rnd() & 1u ? 1.0f : -1.0f;
    for (uint32_t i = 0; i < BASE * K; i++) s->x[i] = gauss();
    for (uint32_t i = 0; i < BASE * UMAX; i++) {
        bool dup = i % UMAX != 0;
        s->w[i] = (float)(0.02 + 0.16 * unif());
        s->sel[i] = NE - 1u;
        while (dup) {
            s->sel[i] = rnd() % (NE - 1u);
            dup = false;
            for (uint32_t j = i - i % UMAX; j < i; j++) dup = dup || s->sel[j] == s->sel[i];
        }
    }
}

static void gpu_layer(const layer *l, step *s) {
    random_step(s);
    const double sec = load(l);
    printf("full layer, 512 experts, 10 per token. Repacked and loaded in %.2f s\n", sec);
    cpu_step(l, s, NO_FAULT);
    double big = 0;
    for (uint32_t i = 0; i < BASE * UMAX * MID; i++) big = fmax(big, fabs((double)s->rot[i]));
    CHECK(big < 65504.0, "largest inner value %.3g fits fp16", big);
    for (uint32_t k = 0; k < N_SIZE; k++) {
        const double d = gpu_step(s, sizes[k], false, NULL, 0);
        CHECK(d <= limit(sizes[k]), "%3u tokens: off by %.1e", sizes[k], d);
    }
    for (fault f = 1; f < N_FAULT; f++) {
        cpu_step(l, s, f);
        const double one = gpu_step(s, 1, false, NULL, 0), many = gpu_step(s, 512, false, NULL, 0);
        CHECK(one > 10 * TOL_BATCH && many > 10 * TOL_BATCH, "fault in the CPU step is found: %s, off by %.1e and %.1e", fault_name[f], one, many);
    }
}

static void gpu_refused(const layer *l) {
    p36x_experts none = { 0 };
    p36x_experts_file t = as_file(l), d = t;
    t.down_type = P36X_TENSOR_TQK6;
    d.in_dim = 2048;
    const p36x_rotation ok = { dev.signs, MID, 0 }, off = { dev.signs, MID + 1, 0 }, no = { NULL, MID, 0 };
    puts("eight messages must follow");
    CHECK(!p36x_experts_load(&none, &t) && !p36x_experts_load(&none, &d) &&
          !p36x_experts_ffn(dev.out, &none, &ok, dev.sel, dev.w, dev.x, 1, 10) && !p36x_experts_ffn(dev.out, &bank, &no, dev.sel, dev.w, dev.x, 1, 10) &&
          !p36x_experts_ffn(dev.out, &bank, &off, dev.sel, dev.w, dev.x, 1, 10) && !p36x_experts_ffn(dev.out, &bank, &ok, dev.sel, dev.w, dev.x, 1, 17) &&
          !p36x_experts_ffn(dev.out, &bank, &ok, dev.sel, dev.w, dev.x, 1639, 10) && !p36x_experts_ffn(dev.out, &bank, &ok, dev.sel, dev.w, dev.x, 513, 10),
          "refused: wrong type, wrong size, no weights, no signs (2), too many experts, too many rows, small buffer");
}

/* 10 of 512 experts per token without repeats. Popular ones as in a real prompt: 300 in use, about 360 tiles for 512 tokens. */
static void routes(uint32_t *sel, uint32_t n_tok) {
    enum { LIVE = 300 };
    double cdf[LIVE], sum = 0;
    uint32_t perm[NE];
    rng = 900;
    for (uint32_t e = 0; e < LIVE; e++) cdf[e] = sum += pow(e + 1.0, -0.8);
    for (uint32_t e = 0; e < NE; e++) perm[e] = e;
    for (uint32_t e = NE - 1u; e > 0u; e--) { const uint32_t j = rnd() % (e + 1u), t = perm[e]; perm[e] = perm[j]; perm[j] = t; }
    for (uint32_t i = 0; i < n_tok * UMAX; i++) {
        bool dup = true;
        while (dup) {
            const double r = unif() * sum;
            uint32_t k = 0;
            while (k + 1u < LIVE && cdf[k] < r) k++;
            sel[i] = perm[k];
            dup = false;
            for (uint32_t j = i - i % UMAX; j < i; j++) dup = dup || sel[j] == sel[i];
        }
    }
}
static int by_value(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double timed(const p36x_rotation *rot, uint32_t n_tok, uint32_t calls) {       /* ms per call */
    struct timespec a, b;
    NEED(p36_gpu_synchronize());
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (uint32_t i = 0; i < calls; i++) NEED(p36x_experts_ffn(dev.out, &bank, rot, dev.sel, dev.w, dev.x, n_tok, UMAX));
    NEED(p36_gpu_synchronize());
    clock_gettime(CLOCK_MONOTONIC, &b);
    return ((double)(b.tv_sec - a.tv_sec) * 1e3 + (double)(b.tv_nsec - a.tv_nsec) * 1e-6) / calls;
}
static void speed(const layer *l, step *s, bool kernels) {
    enum { REPS = 15 };
    static uint32_t sel[TMAX * UMAX];
    static const uint32_t toks[] = { 1, 4, 8, 16, 32, 64, 128, 512 };
    const p36x_rotation rot = { dev.signs, MID, 0 };
    random_step(s);
    printf("repacked and loaded in %.2f s\n", load(l));
    gpu_step(s, TMAX, false, NULL, 0);              /* signs, weights and x of 512 tokens stay in the buffers */
    routes(sel, TMAX);
    NEED(p36_gpu_tensor_write(dev.sel, 0, sel, sizeof(sel)));
    uint32_t cnt[NE] = { 0 }, tiles = 0;
    for (uint32_t i = 0; i < TMAX * UMAX; i++) cnt[sel[i]]++;
    for (uint32_t e = 0; e < NE; e++) tiles += (cnt[e] + 31u) / 32u;
    for (double ms = 0; ms < 2500.0; ) ms += 8.0 * timed(&rot, TMAX, 8);          /* until the clock is up */
    printf("one routed layer, time of a call with everything in it, %u tiles for 512 tokens\n", tiles);
    for (uint32_t i = 0; i < sizeof(toks) / sizeof(*toks); i++) {
        double t[REPS];
        char label[40];
        const uint32_t calls = toks[i] <= 16u ? 200u : 20u;
        if (kernels) p36_gpu_prof_reset();
        for (int r = 0; r < REPS; r++) t[r] = timed(&rot, toks[i], calls);
        qsort(t, REPS, sizeof(*t), by_value);
        printf("%3u tokens: median %.4f ms, %.4f to %.4f, %d x %u calls\n", toks[i], t[REPS / 2], t[0], t[REPS - 1], REPS, calls);
        fflush(stdout);
        snprintf(label, sizeof(label), "%u tokens, %u calls", toks[i], REPS * calls);
        if (kernels) p36_gpu_prof_report(label);
    }
}

int main(int argc, char **argv) {
    static uint8_t blocks[5760];
    bool gpu = false, time_it = false, kernels = false;
    char **file = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--gpu")) gpu = true;
        else if (!strcmp(argv[i], "--speed")) time_it = true;
        else if (!strcmp(argv[i], "--kernels")) kernels = true;
        else if (!strcmp(argv[i], "--file") && i + 4 < argc) { file = argv + i + 1; i += 4; }
        else { fprintf(stderr, "unknown argument %s, see the first lines of tests/exp/test_qfn_experts.c\n", argv[i]); return 2; }
    }
    read_file("tests/exp/vectors/tq_blocks.bin", blocks, sizeof(blocks));
    read_file("tests/exp/vectors/gyro_ffn.bin", &known, sizeof(known));
    made_pools(blocks);
    step *s = malloc(sizeof(*s));
    NEED(s);
    if (!gpu && !time_it) {
        test_formats(blocks);
        test_known(s);
        test_repack();
        test_pool();
    } else {
        if (kernels) setenv("P36_VK_PROF_KERNEL", "1", 1);
        gpu_open();
        if (gpu) gpu_known(s);
        const layer l = file ? file_layer(file) : made_layer();
        if (gpu) { gpu_layer(&l, s); gpu_refused(&l); }
        if (time_it) speed(&l, s, kernels);
        p36x_experts_free(&bank);
        p36_gpu_cleanup();
    }
    free(s);
    printf("test_qfn_experts: %s\n", fails ? "FAILED" : "ok");
    return fails != 0;
}
