/* BCQ expert layer against the NumPy decoder, through p36_gpu_bcq_moe_tensor: M=1 (plain), M=3 (dedup) and
 * M=24 (grouped prefill), with real weights of a v3 or v4 pack.
 *   tests/bcq_moe_path_parity_gen.py PACK DIR && ./tests/test_bcq_moe_path_parity DIR */
#include "p36_gpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

enum { M_MAX = 24, TOP_K = 8, K = 2048, I = 512 };

static void *rd(const char *dir, const char *name, size_t *n) {
    char p[4096];
    snprintf(p, sizeof(p), "%s/%s.bin", dir, name);
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(2); }
    fseek(f, 0, SEEK_END);
    *n = (size_t)ftell(f);
    rewind(f);
    void *b = malloc(*n + 1);
    if (!b || fread(b, 1, *n, f) != *n) { fprintf(stderr, "read %s failed\n", p); exit(2); }
    fclose(f);
    return b;
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s FIXTURE_DIR\n", argv[0]); return 2; }
    size_t n, nv4, nblob, net;
    uint32_t *cb_gu = rd(argv[1], "cb_gu", &n), *cb_dn = rd(argv[1], "cb_dn", &n), *cb_v4 = rd(argv[1], "cb_v4", &nv4);
    void *blob = rd(argv[1], "blob", &nblob);
    uint32_t *et = rd(argv[1], "et", &net), *signs = rd(argv[1], "signs", &n);
    float *x = rd(argv[1], "x", &n), *wts = rd(argv[1], "wts", &n), *y = rd(argv[1], "y", &n);
    uint32_t *ids = rd(argv[1], "ids", &n);
    if (!p36_gpu_init() || !p36_gpu_bcq_set_codebooks(cb_gu, cb_dn) || (nv4 && !p36_gpu_bcq_set_codebooks_v4(cb_v4)) ||
        !p36_gpu_bcq_set_signs(signs, (K + I) / 32) ||
        !p36_gpu_bcq_register_moe_layer(0, blob, nblob, et, (uint32_t)(net / 4), K, I, nblob / 2, nblob / 2, 0, true, K / 32, true)) {
        fprintf(stderr, "setup failed\n");
        return 2;
    }
    static const uint32_t ms[] = { 1, 3, M_MAX };
    static float got[M_MAX * K];
    int fail = 0;
    for (int t = 0; t < 3; t++) {
        const uint32_t M = ms[t];
        p36_gpu_tensor *tx = p36_gpu_tensor_alloc(M * K * 4u), *to = p36_gpu_tensor_alloc(M * K * 4u);
        p36_gpu_tensor *ti = p36_gpu_tensor_alloc(M * TOP_K * 4u), *tw = p36_gpu_tensor_alloc(M * TOP_K * 4u);
        const bool ok = p36_gpu_tensor_write(tx, 0, x, M * K * 4u) && p36_gpu_tensor_write(ti, 0, ids, M * TOP_K * 4u) &&
                        p36_gpu_tensor_write(tw, 0, wts, M * TOP_K * 4u) &&
                        p36_gpu_bcq_moe_tensor(to, tx, ti, tw, NULL, NULL, 0, TOP_K, M) &&
                        p36_gpu_tensor_read(to, 0, got, M * K * 4u);
        double e2 = 0, r2 = 0;
        for (uint32_t i = 0; i < M * K; i++) { const double d = got[i] - y[i]; e2 += d * d; r2 += (double)y[i] * y[i]; }
        const double rel = sqrt(e2 / r2);
        /* f16 rounding only: v3 packs measure 1.3e-3, and 9.1e-3 on the f16 grouped path */
        const bool pass = ok && rel < (M >= 16 ? 2e-2 : 5e-3);
        printf("%s M=%-2u rel_rms=%.2e %s\n", nv4 ? "v4" : "v3", M, rel, pass ? "PASS" : "FAIL");
        fail |= !pass;
        p36_gpu_tensor_free(tx); p36_gpu_tensor_free(to); p36_gpu_tensor_free(ti); p36_gpu_tensor_free(tw);
    }
    p36_gpu_cleanup();
    return fail;
}
