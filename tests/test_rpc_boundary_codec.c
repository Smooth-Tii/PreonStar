/* Pure codec tests for the boundary wire format (no sockets). */
#include "p36_rpc_boundary.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;
#define CHECK(name, cond) do { \
    if (cond) printf("PASS %s\n", name); \
    else { printf("FAIL %s (line %d)\n", name, __LINE__); failures++; } } while (0)

static uint32_t rng = 12345u;
static float rnd(void) { /* [-4, 4), some small magnitudes */
    rng = rng * 1664525u + 1013904223u;
    float v = ((float)(rng >> 8) / 16777216.0f) * 8.0f - 4.0f;
    rng = rng * 1664525u + 1013904223u;
    if ((rng >> 28) == 0u) v *= 0.001f;
    return v;
}
static void fillf(float *p, size_t n) { for (size_t i = 0; i < n; i++) p[i] = rnd(); }

static p36_rpc_boundary_hdr mk(uint32_t n_rows, uint32_t n_tok, uint32_t n_blocks,
                               uint8_t dtype, uint32_t flags) {
    p36_rpc_boundary_hdr h;
    memset(&h, 0, sizeof(h));
    h.il = 6; h.pass = -1; h.n_rows = (uint8_t)n_rows; h.n_blocks = (uint8_t)n_blocks;
    h.prelude_n_blocks = (uint8_t)n_blocks; h.dtype = dtype; h.flags = flags;
    h.seq_id = 99; h.n_tok = (uint16_t)n_tok;
    return h;
}

/* Round trip. extra = additional stride (in floats) beyond the compact size.
 * exact: FP32 bit-exact; otherwise FP16 bound. Returns 1 on success. */
static int roundtrip(const p36_rpc_boundary_hdr *h, uint32_t dim, uint32_t extra) {
    size_t vrows = p36_rpc_boundary_vec_rows(h);
    size_t vec = vrows * dim;
    uint32_t stride = (uint32_t)(vec + extra);
    size_t nb = h->n_blocks ? h->n_blocks : 1;
    float *cur = malloc(sizeof(float) * vec);
    float *blk = malloc(sizeof(float) * nb * stride);
    float *ocur = calloc(vec, sizeof(float));
    float *oblk = malloc(sizeof(float) * nb * stride);
    fillf(cur, vec);
    fillf(blk, nb * stride);
    for (size_t i = 0; i < nb * stride; i++) oblk[i] = 12345.0f; /* sentinel */
    p36_rpc_row_desc rows[4], orows[4];
    for (uint32_t i = 0; i < h->n_rows; i++) { rows[i].slot_id = 10 + i; rows[i].pos = 1000 + 7 * i; }
    size_t need = p36_rpc_boundary_bytes_v2(h, dim);
    uint8_t *wire = malloc(need);
    size_t got = 0;
    int ok = p36_rpc_boundary_pack(wire, need, &got, h, rows, cur, blk, stride, dim) == 0 && got == need;
    p36_rpc_boundary_hdr oh;
    ok = ok && p36_rpc_boundary_unpack(wire, got, &oh, orows, ocur, oblk, stride, dim) == 0;
    ok = ok && oh.n_rows == h->n_rows && oh.n_tok == h->n_tok && oh.n_blocks == h->n_blocks &&
         oh.flags == h->flags && oh.seq_id == h->seq_id && oh.il == h->il && oh.pass == h->pass &&
         oh.reserved == 0 && memcmp(rows, orows, h->n_rows * sizeof(rows[0])) == 0;
    if (ok) {
        if (h->dtype == P36_RPC_DTYPE_FP32) {
            ok = memcmp(cur, ocur, sizeof(float) * vec) == 0;
            for (uint32_t b = 0; b < h->n_blocks && ok; b++) {
                const float *s = blk + (size_t)b * stride, *d = oblk + (size_t)b * stride;
                ok = memcmp(s, d, sizeof(float) * vec) == 0;
                for (uint32_t k = 0; k < extra && ok; k++) ok = d[vec + k] == 12345.0f; /* gap untouched */
            }
        } else {
            for (size_t i = 0; i < vec && ok; i++)
                ok = fabsf(cur[i] - ocur[i]) <= fabsf(cur[i]) * (1.0f / 2048.0f) * 1.0001f + 3.0e-8f;
            for (uint32_t b = 0; b < h->n_blocks && ok; b++) {
                const float *s = blk + (size_t)b * stride, *d = oblk + (size_t)b * stride;
                for (size_t i = 0; i < vec && ok; i++)
                    ok = fabsf(s[i] - d[i]) <= fabsf(s[i]) * (1.0f / 2048.0f) * 1.0001f + 3.0e-8f;
            }
        }
    }
    free(cur); free(blk); free(ocur); free(oblk); free(wire);
    return ok;
}

static void test_layout(void) {
    CHECK("sizeof(hdr) == 24", sizeof(p36_rpc_boundary_hdr) == 24);
    CHECK("offsets magic0 il4 pass6 n_rows8 n_blocks9 prelude10 dtype11 flags12 seq16 n_tok20 reserved22",
          offsetof(p36_rpc_boundary_hdr, magic) == 0 && offsetof(p36_rpc_boundary_hdr, il) == 4 &&
          offsetof(p36_rpc_boundary_hdr, pass) == 6 && offsetof(p36_rpc_boundary_hdr, n_rows) == 8 &&
          offsetof(p36_rpc_boundary_hdr, n_blocks) == 9 &&
          offsetof(p36_rpc_boundary_hdr, prelude_n_blocks) == 10 &&
          offsetof(p36_rpc_boundary_hdr, dtype) == 11 && offsetof(p36_rpc_boundary_hdr, flags) == 12 &&
          offsetof(p36_rpc_boundary_hdr, seq_id) == 16 && offsetof(p36_rpc_boundary_hdr, n_tok) == 20 &&
          offsetof(p36_rpc_boundary_hdr, reserved) == 22);
    CHECK("P36_RPC_F_PREFILL == 16 and MAX_TOK == 4096", P36_RPC_F_PREFILL == 16u && P36_RPC_MAX_TOK == 4096u);
    p36_rpc_boundary_hdr d = mk(3, 3, 0, 0, 0), p = mk(1, 64, 0, 0, P36_RPC_F_PREFILL);
    CHECK("vec_rows: decode=n_rows, prefill=n_tok", p36_rpc_boundary_vec_rows(&d) == 3 && p36_rpc_boundary_vec_rows(&p) == 64);
    CHECK("old bytes() equals bytes_v2 for decode",
          p36_rpc_boundary_bytes(3, 2, 2304, P36_RPC_DTYPE_FP32) ==
          p36_rpc_boundary_bytes_v2(&(p36_rpc_boundary_hdr){ .n_rows = 3, .n_blocks = 2, .dtype = 0, .n_tok = 3 }, 2304));
}

static void test_decode(void) {
    int all = 1;
    for (uint32_t r = 1; r <= 4; r++)
        for (uint32_t b = 0; b <= 4; b++) {
            p36_rpc_boundary_hdr h = mk(r, r, b, P36_RPC_DTYPE_FP32, P36_RPC_F_ROWS);
            all &= roundtrip(&h, 2304, 0);
            all &= roundtrip(&h, 2304, 2304 * 3 + 5); /* nonzero extra stride */
        }
    CHECK("decode round trip rows 1..4 x blocks 0..4 FP32 bit-exact, compact and strided", all);
}

static void test_prefill(void) {
    static const uint32_t toks[] = { 1, 7, 64, 512, 1024 };
    for (size_t t = 0; t < sizeof(toks) / sizeof(toks[0]); t++) {
        int all = 1;
        for (uint32_t b = 0; b <= 4; b++) {
            p36_rpc_boundary_hdr h = mk(1, toks[t], b, P36_RPC_DTYPE_FP32, P36_RPC_F_PREFILL);
            all &= roundtrip(&h, 2304, 0);
            all &= roundtrip(&h, 2304, 4096); /* gap between blocks */
        }
        char n[96];
        snprintf(n, sizeof(n), "prefill round trip n_tok=%u x blocks 0..4 FP32 bit-exact", toks[t]);
        CHECK(n, all);
    }
}

static void test_fp16(void) {
    int all = 1;
    for (uint32_t b = 0; b <= 4; b += 2) {
        p36_rpc_boundary_hdr d = mk(4, 4, b, P36_RPC_DTYPE_FP16, 0);
        p36_rpc_boundary_hdr p = mk(1, 64, b, P36_RPC_DTYPE_FP16, P36_RPC_F_PREFILL);
        all &= roundtrip(&d, 2304, 17);
        all &= roundtrip(&p, 2304, 0);
    }
    CHECK("FP16 round trip decode and prefill within |err| <= |x|*2^-11 + 3e-8", all);
    p36_rpc_boundary_hdr p = mk(1, 64, 4, P36_RPC_DTYPE_FP16, P36_RPC_F_PREFILL);
    CHECK("FP16 prefill is half the FP32 vector bytes",
          (p36_rpc_boundary_bytes_v2(&p, 2304) - 24 - 8) * 2 ==
          (p36_rpc_boundary_bytes_v2(&(p36_rpc_boundary_hdr){ .n_rows = 1, .n_blocks = 4, .n_tok = 64,
                                                               .flags = P36_RPC_F_PREFILL, .dtype = 0 }, 2304) - 24 - 8));
}

/* Pack with a header; returns pack rc. */
static int try_pack(const p36_rpc_boundary_hdr *h, uint32_t dim, uint32_t stride, size_t cap_delta) {
    static float cur[8 * 16], blk[4 * 8 * 16];
    p36_rpc_row_desc rows[4] = { {0, 0}, {1, 1}, {2, 2}, {3, 3} };
    size_t need = p36_rpc_boundary_bytes_v2(h, dim);
    size_t cap = need - cap_delta;
    uint8_t *w = malloc(need + 64);
    int rc = p36_rpc_boundary_pack(w, cap, NULL, h, rows, cur, blk, stride, dim);
    free(w);
    return rc;
}

/* Build a valid decode/prefill wire message, patch the header, try to unpack. */
static int try_unpack_patched(p36_rpc_boundary_hdr patch, int fix_magic, size_t trim) {
    enum { DIM = 16 };
    float cur[8 * DIM] = {0}, blk[4 * 8 * DIM] = {0};
    p36_rpc_row_desc rows[4] = { {0, 0}, {1, 1}, {2, 2}, {3, 3} };
    p36_rpc_boundary_hdr good = mk(2, 2, 2, 0, 0);
    uint8_t wire[4096];
    size_t got = 0;
    if (p36_rpc_boundary_pack(wire, sizeof(wire), &got, &good, rows, cur, blk, 8 * DIM, DIM) != 0) return 99;
    if (fix_magic) patch.magic = P36_RPC_MAGIC;
    memcpy(wire, &patch, sizeof(patch)); /* wire now carries the (possibly bad) header */
    p36_rpc_boundary_hdr oh; p36_rpc_row_desc orows[4];
    float ocur[8 * DIM], oblk[4 * 8 * DIM];
    return p36_rpc_boundary_unpack(wire, got - trim, &oh, orows, ocur, oblk, 8 * DIM, DIM);
}

static void test_validation(void) {
    enum { DIM = 16, ST = 8 * DIM };
    p36_rpc_boundary_hdr h;
    h = mk(2, 2, 1, 0, P36_RPC_F_PREFILL);
    CHECK("pack rejects prefill with n_rows != 1", try_pack(&h, DIM, ST, 0) == -1);
    h = mk(1, 1, 1, 0, P36_RPC_F_PREFILL); h.n_rows = 0;
    CHECK("pack rejects prefill with n_rows == 0", try_pack(&h, DIM, ST, 0) == -1);
    h = mk(2, 3, 1, 0, 0);
    CHECK("pack rejects decode with n_tok != n_rows", try_pack(&h, DIM, ST, 0) == -1);
    h = mk(5, 5, 1, 0, 0);
    CHECK("pack rejects decode with n_rows > 4", try_pack(&h, DIM, ST, 0) == -1);
    h = mk(1, 0, 1, 0, P36_RPC_F_PREFILL);
    CHECK("pack rejects prefill n_tok == 0", try_pack(&h, DIM, ST, 0) == -1);
    h = mk(1, 1, 1, 0, 0); h.n_tok = 0; h.n_rows = 1;
    CHECK("pack rejects decode n_tok == 0", try_pack(&h, DIM, ST, 0) == -1);
    h = mk(1, 1, 1, 0, P36_RPC_F_PREFILL); h.n_tok = (uint16_t)(P36_RPC_MAX_TOK + 1u);
    CHECK("pack rejects prefill n_tok > MAX_TOK", try_pack(&h, DIM, ST, 0) == -1);
    h = mk(1, 1, 5, 0, P36_RPC_F_PREFILL);
    CHECK("pack rejects n_blocks > 4", try_pack(&h, DIM, ST, 0) == -1);
    h = mk(1, 1, 1, 2, P36_RPC_F_PREFILL);
    CHECK("pack rejects dtype 2", try_pack(&h, DIM, ST, 0) == -1);
    h = mk(1, 8, 1, 0, P36_RPC_F_PREFILL);
    CHECK("pack rejects state_stride < vec_rows*dim", try_pack(&h, DIM, 8 * DIM - 1, 0) == -1);
    CHECK("pack rejects destination buffer shorter than declared size", try_pack(&h, DIM, ST, 1) == -1);
    CHECK("pack accepts the valid prefill control", try_pack(&h, DIM, ST, 0) == 0);

    CHECK("unpack control (valid decode) succeeds", try_unpack_patched(mk(2, 2, 2, 0, 0), 1, 0) == 0);
    CHECK("unpack rejects bad magic", try_unpack_patched((p36_rpc_boundary_hdr){ .magic = 0xDEADBEEFu, .n_rows = 2, .n_blocks = 2, .n_tok = 2 }, 0, 0) == -1);
    CHECK("unpack rejects prefill with n_rows != 1", try_unpack_patched(mk(2, 2, 2, 0, P36_RPC_F_PREFILL), 1, 0) == -1);
    CHECK("unpack rejects decode with n_tok != n_rows", try_unpack_patched(mk(2, 3, 2, 0, 0), 1, 0) == -1);
    CHECK("unpack rejects n_tok == 0", try_unpack_patched(mk(2, 0, 2, 0, 0), 1, 0) == -1);
    p36_rpc_boundary_hdr big = mk(1, 1, 2, 0, P36_RPC_F_PREFILL); big.n_tok = (uint16_t)(P36_RPC_MAX_TOK + 1u);
    CHECK("unpack rejects PREFILL with n_tok > MAX_TOK", try_unpack_patched(big, 1, 0) == -1);
    CHECK("unpack rejects n_blocks > 4", try_unpack_patched(mk(2, 2, 5, 0, 0), 1, 0) == -1);
    CHECK("unpack rejects dtype 7", try_unpack_patched(mk(2, 2, 2, 7, 0), 1, 0) == -1);
    CHECK("unpack rejects buffer shorter than declared size", try_unpack_patched(mk(2, 2, 2, 0, 0), 1, 4) == -1);
    CHECK("unpack rejects buffer shorter than the header", p36_rpc_boundary_unpack("abc", 3, &(p36_rpc_boundary_hdr){0}, &(p36_rpc_row_desc){0}, &(float){0}, NULL, 0, DIM) == -1);
    p36_rpc_boundary_hdr rz = mk(2, 2, 2, 0, 0); rz.reserved = 0xBEEF;
    CHECK("unpack ignores a nonzero reserved field", try_unpack_patched(rz, 1, 0) == 0);
    /* pack always sends reserved = 0 */
    {
        p36_rpc_boundary_hdr in = mk(1, 1, 0, 0, P36_RPC_F_PREFILL); in.reserved = 0xBEEF;
        float c[16] = {0}, bl[16] = {0}; p36_rpc_row_desc r = {0, 0}; uint8_t w[256]; size_t n = 0;
        p36_rpc_boundary_hdr o;
        int ok = p36_rpc_boundary_pack(w, sizeof(w), &n, &in, &r, c, bl, 16, 16) == 0;
        memcpy(&o, w, sizeof(o));
        CHECK("pack zeroes reserved on send", ok && o.reserved == 0 && o.magic == P36_RPC_MAGIC);
    }
}

/* Regression tests for review finding C1 (remote heap overflow): the receiver's buffers are sized from ITS OWN row
 * or token count, the header comes off the network. p36_rpc_boundary_unpack_cap must refuse every header that
 * claims more than the buffers hold, before writing anything. Buffers are exactly sized heap blocks so an
 * overflow is caught by AddressSanitizer (build with -fsanitize=address). */
static int cap_case(p36_rpc_boundary_hdr h, uint32_t caller_rows, uint32_t caller_prefill_tok, uint32_t rows_cap) {
    const uint32_t dim = 2304u;
    const size_t vrows = p36_rpc_boundary_vec_rows(&h);
    const size_t bytes = p36_rpc_boundary_bytes_v2(&h, dim);
    uint8_t *wire = (uint8_t *)calloc(1, bytes);
    float *src_cur = (float *)calloc(vrows * dim, sizeof(float));
    float *src_blk = (float *)calloc((size_t)(h.n_blocks ? h.n_blocks : 1) * vrows * dim, sizeof(float));
    p36_rpc_row_desc rows[4] = {{0, 0}, {1, 0}, {2, 0}, {3, 0}};
    size_t n = 0;
    int ok = wire && src_cur && src_blk && p36_rpc_boundary_pack(wire, bytes, &n, &h, rows, src_cur, src_blk,
                                                                 (uint32_t)(vrows * dim), dim) == 0;
    /* the stage's buffers: cur for caller_rows (decode) or caller_prefill_tok (prefill) rows, 4 block slots */
    const size_t my_rows = caller_prefill_tok ? caller_prefill_tok : caller_rows;
    const size_t cur_floats = my_rows * dim, stride = my_rows * dim;
    float *cur = (float *)malloc(cur_floats * sizeof(float));
    float *blk = (float *)malloc(4u * stride * sizeof(float));
    p36_rpc_boundary_hdr oh;
    p36_rpc_row_desc orows[4];
    int rc = ok ? p36_rpc_boundary_unpack_cap(wire, n, &oh, orows, rows_cap, cur, cur_floats, blk, 4u * stride,
                                              (uint32_t)stride, dim) : 99;
    free(wire); free(src_cur); free(src_blk); free(cur); free(blk);
    return rc;
}

static void test_unpack_cap(void) {
    /* the four reproductions of the review, each of which wrote past a 9 KiB or 576 KiB block before the fix */
    CHECK("cap: decode 4 rows into a 1-row stage is refused", cap_case(mk(4, 4, 1, 0, 0), 1, 0, 4) == -1);
    CHECK("cap: prefill n_tok=2 header into a 1-row stage is refused", cap_case(mk(1, 2, 0, 0, P36_RPC_F_PREFILL), 1, 0, 4) == -1);
    CHECK("cap: decode 4 rows into a 1-token prefill stage is refused", cap_case(mk(4, 4, 1, 0, 0), 0, 1, 1) == -1);
    CHECK("cap: prefill n_tok=2700 into a 64-token stage is refused", cap_case(mk(1, 2700, 2, 0, P36_RPC_F_PREFILL), 0, 64, 1) == -1);
    CHECK("cap: header with more rows than the descriptor array is refused", cap_case(mk(4, 4, 0, 0, 0), 4, 0, 2) == -1);
    /* controls: consistent headers are accepted */
    CHECK("cap control: decode 1 row into a 1-row stage", cap_case(mk(1, 1, 1, 0, 0), 1, 0, 4) == 0);
    CHECK("cap control: decode 4 rows into a 4-row stage", cap_case(mk(4, 4, 3, 0, 0), 4, 0, 4) == 0);
    CHECK("cap control: prefill 64 tokens into a 64-token stage", cap_case(mk(1, 64, 2, 0, P36_RPC_F_PREFILL), 0, 64, 1) == 0);
    CHECK("cap control: a smaller prefill chunk fits a larger stage buffer", cap_case(mk(1, 10, 1, 0, P36_RPC_F_PREFILL), 0, 64, 1) == 0);
    /* FP16 overflow (review L1): a finite value above the FP16 range must become Inf, never NaN */
    CHECK("fp16: 70000.0f encodes to +Inf", p36_rpc_f32_to_f16(70000.0f) == 0x7C00u);
    CHECK("fp16: -123456.0f encodes to -Inf", p36_rpc_f32_to_f16(-123456.0f) == 0xFC00u);
    CHECK("fp16: a real NaN stays NaN", (p36_rpc_f32_to_f16(NAN) & 0x7C00u) == 0x7C00u && (p36_rpc_f32_to_f16(NAN) & 0x03FFu) != 0u);
}

int main(void) {
    test_unpack_cap();
    test_layout();
    test_decode();
    test_prefill();
    test_fp16();
    test_validation();
    printf("%s (%d failure%s)\n", failures ? "RESULT FAIL" : "RESULT OK", failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
}
