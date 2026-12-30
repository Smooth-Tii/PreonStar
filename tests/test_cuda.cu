/* CUDA assist check without Vulkan or a model: random BCQ matrices, CUDA result against a plain CPU decode.
 * `tests/test_cuda` checks every codec. `tests/test_cuda bench` also prints the time of one 512-token MoE layer. */
#include "../src/p36_cuda.cu"
#include <vector>
#include <cmath>

typedef std::vector<uint32_t> Words;
static uint32_t rng_s = 1u;
static uint32_t rnd(void) { rng_s ^= rng_s << 13; rng_s ^= rng_s >> 17; rng_s ^= rng_s << 5; return rng_s; }
static float rndf(void) { return (float)(rnd() % 20001u) / 10000.0f - 1.0f; }
static uint16_t h16(float f) { __half h = __float2half(f); uint16_t u; memcpy(&u, &h, 2); return u; }
static float f16(uint32_t u) { uint16_t s = (uint16_t)u; __half h; memcpy((void *)&h, &s, 2); return __half2float(h); }

/* one matrix: codes, then high-bit planes, then u8 group scales and f16 row scales (rows x K weights) */
struct Mat { uint32_t cid, base, hi, sc, rows, K; };
static Mat add_mat(Words &b, uint32_t cid, uint32_t rows, uint32_t K) {
    const uint32_t nl = K >> (cid == 6u ? 5u : 6u), ng = K >> 7u;
    while (b.size() & 3u) b.push_back(0u);
    Mat m = { cid, (uint32_t)b.size(), rows * nl * 4u, 0u, rows, K };
    const uint32_t planes = cid == 4u ? 2u : cid == 3u ? 1u : 0u;
    m.sc = m.hi + planes * rows * nl;
    for (uint32_t i = 0; i < m.sc; i++) b.push_back(rnd());
    for (uint32_t i = 0; i < rows * ng / 4u; i++) b.push_back(rnd());
    for (uint32_t i = 0; i < rows / 2u; i++) { uint32_t s = h16(1e-4f + 1e-6f * (rnd() % 64u)); b.push_back(s | s << 16); }
    return m;
}
static void decode_row(const Words &b, const Mat &m, const uint32_t *cb, uint32_t row, float *w) {
    const bool nf4 = m.cid == 6u;
    const uint32_t nl = m.K >> (nf4 ? 5u : 6u), ng = m.K >> 7u, lpr = nl < 32u ? nl : 32u;
    const uint8_t *q8 = (const uint8_t *)&b[m.base + m.sc];
    const uint16_t *sr = (const uint16_t *)(q8 + m.rows * ng);
    for (uint32_t li = 0; li < nl; li++) {
        const uint32_t *c = &b[m.base + (row * nl + li) * 4u];
        const float d = f16(h16(q8[row * ng + (li >> (nf4 ? 2u : 1u))] * f16(sr[row])));
        for (uint32_t q = 0; q < (nf4 ? 4u : 8u); q++) for (uint32_t s = 0; s < 4u; s++) {
            const uint32_t k = ((nf4 ? li / lpr * 4u : 0u) + q) * lpr * 8u + li % lpr * 8u + 2u * s;
            float a, z;
            if (nf4) { a = f16(cb[(c[q] >> (4 * s)) & 15u]); z = f16(cb[(c[q] >> (16 + 4 * s)) & 15u]); }
            else {
                uint32_t e = (c[q >> 1] >> ((q & 1u) * 16u + 4u * s)) & 15u;
                const uint32_t *hi = &b[m.base] + m.hi + row * nl + li;
                if (m.cid >= 3u) e |= ((hi[0] >> (q * 4u + s)) & 1u) << 4u;
                if (m.cid == 4u) e |= ((hi[m.rows * nl] >> (q * 4u + s)) & 1u) << 5u;
                const uint32_t p = cb[(m.cid == 4u ? 128u : m.cid == 3u ? 64u : 32u) + e];
                a = f16(p); z = f16(p >> 16);
            }
            w[k] = a * d; w[k + 1u] = z * d;
        }
    }
}
static void wht(float *v, uint32_t K, const uint32_t *sg) {
    for (uint32_t b = 0; b < K; b += 32u) {
        for (uint32_t i = 0; i < 32u; i++) if (!((sg[b / 32u] >> i) & 1u)) v[b + i] = -v[b + i];
        for (uint32_t h = 1; h < 32u; h <<= 1) for (uint32_t i = 0; i < 32u; i++) if (!(i & h)) {
            const float x = v[b + i], y = v[b + i + h]; v[b + i] = x + y; v[b + i + h] = x - y; }
        for (uint32_t i = 0; i < 32u; i++) v[b + i] *= 0.1767766952966369f;
    }
}
template <class T> static T *up(const std::vector<T> &v) {
    T *d = NULL;
    if (cudaMalloc(&d, v.size() * sizeof(T)) != cudaSuccess || cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) exit(1);
    cudaDeviceSynchronize();   /* the engine stream is non-blocking: it does not wait for the default stream */
    return d;
}

static std::vector<float> down(const float *d, size_t n) {
    std::vector<float> v(n);
    cudaDeviceSynchronize();
    if (cudaMemcpy(v.data(), d, n * 4u, cudaMemcpyDeviceToHost) != cudaSuccess) exit(1);
    return v;
}
static bool near(const char *name, const std::vector<float> &a, const std::vector<float> &r, double tol) {
    double err = 0, ref2 = 0;
    for (size_t i = 0; i < r.size(); i++) { const double d = a[i] - r[i]; err += d * d; ref2 += (double)r[i] * r[i]; }
    const double rel = sqrt(err / ref2);
    printf("test_cuda: vision %s relative error %.2e\n", name, rel);
    return rel < tol;
}
/* Vision tower operations against the CPU math of src/core/core_08_model_open.inc. */
static bool test_vision(void) {
    bool ok = true;
    /* 156 rows: not a multiple of the 128 query / 64 key tiles. 16 x 72 = Tensor Core kernel, 4 x 64 = cuBLAS path. */
    const uint32_t shapes[2][2] = { { 16u, 72u }, { 4u, 64u } };
    for (int si = 0; si < 2; si++) {
        const uint32_t R = 156u, H = shapes[si][0], hd = shapes[si][1], E = H * hd;
        std::vector<float> qkv(R * 3u * E), ref(R * E);
        for (auto &v : qkv) v = 2.0f * rndf();
        for (uint32_t r = 0; r < R; r++) for (uint32_t h = 0; h < H; h++) {
            std::vector<double> s(R);
            double mx = -1e30, tot = 0;
            for (uint32_t k = 0; k < R; k++) {
                for (uint32_t d = 0; d < hd; d++) s[k] += (double)qkv[r * 3u * E + h * hd + d] * qkv[k * 3u * E + E + h * hd + d];
                s[k] /= sqrt((double)hd); mx = fmax(mx, s[k]);
            }
            for (auto &v : s) { v = exp(v - mx); tot += v; }
            for (uint32_t d = 0; d < hd; d++) {
                double t = 0;
                for (uint32_t k = 0; k < R; k++) t += s[k] * qkv[k * 3u * E + 2u * E + h * hd + d];
                ref[r * E + h * hd + d] = (float)(t / tot);
            }
        }
        float *out = up(ref);
        cudaMemset(out, 0, ref.size() * 4u);
        if (!p36_cu_vision_attention(out, up(qkv), R, H, hd) || !p36_cu_sync()) return false;
        ok &= near(si ? "attention 4x64" : "attention 16x72", down(out, ref.size()), ref, 2e-3);
    }
    const uint32_t R = 48u, W = 1152u, GW = 6u, NP = 48u;   /* grid 6 wide x 8 high */
    std::vector<float> x(R * W * 3u), c(3u * W), d(R * W), tab(NP * NP * W), ref(R * W);
    for (auto &v : x) v = 3.0f * rndf();
    for (auto &v : c) v = rndf();
    for (auto &v : d) v = rndf();
    for (auto &v : tab) v = rndf();
    float *dx = up(x), *dc = up(c), *dd = up(d), *dt = up(tab), *y = up(ref);
    for (uint32_t r = 0; r < R; r++) {
        double m = 0, var = 0;
        for (uint32_t i = 0; i < W; i++) m += x[r * W + i] / W;
        for (uint32_t i = 0; i < W; i++) var += (x[r * W + i] - m) * (x[r * W + i] - m) / W;
        for (uint32_t i = 0; i < W; i++) ref[r * W + i] = (float)((x[r * W + i] - m) / sqrt(var + 1e-6) * c[i] + d[i]);
    }
    if (!p36_cu_vision_op(0u, y, dx, dc, dd, R, W, 0u, 0u, 1e-6f)) return false;
    ok &= near("layer norm", down(y, R * W), ref, 1e-5);
    for (uint32_t i = 0; i < R * W; i++) ref[i] = x[i] + c[i % W] + d[i];
    if (!p36_cu_vision_op(7u, y, dx, dc, dd, R, W, 3u, 0u, 0.0f)) return false;
    ok &= near("bias + residual", down(y, R * W), ref, 1e-6);
    for (int g_op = 0; g_op < 2; g_op++) {
        float *a = up(x);
        for (uint32_t i = 0; i < R * W; i++) {
            const double v = x[i] + c[i % W];
            ref[i] = (float)(0.5 * v * (1.0 + (g_op ? tanh(0.7978845608028654 * v * (1.0 + 0.044715 * v * v)) : erf(v * 0.7071067811865475))));
        }
        if (!p36_cu_vision_op(g_op ? 10u : 3u, a, a, dc, a, R, W, 1u, 0u, 0.0f)) return false;
        ok &= near(g_op ? "gelu tanh" : "gelu erf", down(a, R * W), ref, 1e-5);
    }
    std::vector<float> rope(x);
    for (uint32_t r = 0; r < R; r++) {
        const uint32_t gy = r / 4u / (GW / 2u) * 2u + r % 4u / 2u, gx = r / 4u % (GW / 2u) * 2u + r % 2u;
        for (uint32_t i = 0; i < 3u * W; i++) rope[r * 3u * W + i] += c[i];
        for (uint32_t h = 0; h < 32u; h++) for (uint32_t p = 0; p < 36u; p++) {
            float *v = &rope[r * 3u * W + h * 72u + p];
            const double an = (p < 18u ? gy : gx) * pow(10000.0, -(double)(p % 18u) / 18.0), a = v[0], b = v[36];
            v[0] = (float)(a * cos(an) - b * sin(an)); v[36] = (float)(b * cos(an) + a * sin(an));
        }
        const double sy = gy * 47.0 / (R / GW - 1u), sx = gx * 47.0 / (GW - 1u);
        const uint32_t y0 = (uint32_t)sy, x0 = (uint32_t)sx, y1 = y0 < 47u ? y0 + 1u : y0, x1 = x0 < 47u ? x0 + 1u : x0;
        for (uint32_t i = 0; i < W; i++) {
            const double t0 = tab[(y0 * NP + x0) * W + i] * (1 - (sx - x0)) + tab[(y0 * NP + x1) * W + i] * (sx - x0);
            const double t1 = tab[(y1 * NP + x0) * W + i] * (1 - (sx - x0)) + tab[(y1 * NP + x1) * W + i] * (sx - x0);
            ref[r * W + i] = (float)(x[r * W + i] + t0 * (1 - (sy - y0)) + t1 * (sy - y0) + d[i]);
        }
    }
    if (!p36_cu_vision_op(9u, y, dx, dt, dd, R, W, NP, GW, 0.0f)) return false;
    ok &= near("position table", down(y, R * W), ref, 1e-4);
    if (!p36_cu_vision_op(6u, dx, dx, dc, dx, R, W, 0u, GW, 0.0f)) return false;
    ok &= near("qkv bias + rope", down(dx, R * W * 3u), rope, 1e-5);
    /* GGUF Q8_0 weights (34-byte blocks) and the scratch release */
    const uint32_t N = 96u, K = 64u;
    std::vector<uint8_t> q(N * K / 32u * 34u);
    std::vector<float> xq(R * K), yq(R * N);
    for (auto &v : xq) v = rndf();
    for (uint32_t b = 0; b < N * K / 32u; b++) {
        const uint16_t s = h16(1e-2f * (1.5f + rndf()));
        memcpy(&q[b * 34u], &s, 2);
        for (uint32_t i = 0; i < 32u; i++) q[b * 34u + 2u + i] = (uint8_t)rnd();
    }
    for (uint32_t r = 0; r < R; r++) for (uint32_t o = 0; o < N; o++) {
        double t = 0;
        for (uint32_t k = 0; k < K; k++) {
            const uint8_t *b = &q[(o * K + k) / 32u * 34u];
            uint16_t s; memcpy(&s, b, 2);
            t += (double)f16(s) * (int8_t)b[2u + k % 32u] * xq[r * K + k];
        }
        yq[r * N + o] = (float)t;
    }
    float *dy = up(yq);
    if (!p36_cu_vision_matmul(dy, up(q), up(xq), R, N, K, 1)) return false;
    ok &= near("q8_0 matmul", down(dy, R * N), yq, 2e-3);
    p36_cu_trim_scratch();
    return ok && !g.x16 && !g.w16 && !g.attn_part;
}

int main(int argc, char **argv) {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd == 0) { printf("test_cuda: skipped, no CUDA device\n"); return 0; }
    if (!p36_cu_init()) return 1;
    const bool bench = argc > 1;
    const uint32_t K = 2048u, I = 512u, TK = 8u;
    static const uint32_t cids[4] = { 4u, 3u, 2u, 6u };
    const uint32_t NE = bench ? 256u : 8u;
    Words blob, et, cb(256), signs(K / 32u + I / 32u);
    for (auto &c : cb) c = h16(rndf()) | (uint32_t)h16(rndf()) << 16;
    for (auto &c : signs) c = rnd();
    std::vector<Mat> gu, dn;
    for (uint32_t e = 0; e < NE; e++) {   /* the bench uses the codec mix of the BCQ-M pack: half pv3, quarter pv25, fifth pv2 */
        const uint32_t p = rnd() % 20u, cg = bench ? (p < 10u ? 4u : p < 15u ? 3u : p < 19u ? 2u : 6u) : cids[e & 3u];
        const uint32_t r = rnd() % 20u, cd = bench ? (r < 7u ? 4u : r < 10u ? 3u : r < 16u ? 2u : 6u) : cids[(e >> 1) & 3u];
        gu.push_back(add_mat(blob, cg, 2u * I, K)); dn.push_back(add_mat(blob, cd, K, I));
        const Mat &a = gu.back(), &b = dn.back();
        const uint32_t w[8] = { a.cid | 0x100u, a.base, a.hi, a.sc, b.cid | 0x100u, b.base, b.hi, b.sc };
        et.insert(et.end(), w, w + 8);
    }
    void *d_blob = up(blob), *d_et = up(et), *d_cb = up(cb), *d_signs = up(signs);
    if (bench) {
        const uint32_t M_list[3] = { 1u, 4u, 512u };
        for (int mi = 0; mi < 3; mi++) {
            const uint32_t M = M_list[mi];
            std::vector<float> x(M * K), wt(M * TK), sh(M * K), sc(M), out(M * K);
            Words ids;
            for (auto &v : x) v = rndf();
            for (auto &v : wt) v = 0.125f + 0.05f * rndf();
            for (auto &v : sh) v = 0.01f * rndf();
            for (auto &v : sc) v = rndf();
            for (uint32_t i = 0; i < M * TK; i++) ids.push_back((rnd() % 256u * (rnd() % 256u)) >> 8);
            p36_cu_moe_args a = {};
            a.blob = d_blob; a.et = d_et; a.cb_gu = a.cb_dn = d_cb; a.signs = d_signs;
            a.x = up(x); a.ids = up(ids); a.wts = up(wt);
            a.shared_out = up(sh); a.shared_scalar = up(sc); a.out = up(out);
            a.M = M; a.K = K; a.I = I; a.top_k = TK; a.gu_rot = a.dn_rot = 1u; a.dn_signs_off = K / 32u;
            const int iters = (M <= 4u) ? 200 : 20;
            for (int i = 0; i < 3; i++) if (!p36_cu_bcq_moe(&a)) return 1;
            p36_cu_sync();
            const double t0 = now_ms();
            for (int i = 0; i < iters; i++) if (!p36_cu_bcq_moe(&a)) return 1;
            p36_cu_sync();
            printf("MoE layer M=%3u: %.3f ms/layer\n", M, (now_ms() - t0) / iters);
        }
        p36_cu_close();
        return 0;
    }

    /* Verify MoE across decode (M=1, M=4) and prefill (M=40) */
    std::vector<std::vector<float>> WG(NE), WD(NE);
    for (uint32_t e = 0; e < NE; e++) {
        WG[e].resize(2u * I * K); WD[e].resize(K * I);
        for (uint32_t r = 0; r < 2u * I; r++) decode_row(blob, gu[e], cb.data(), r, &WG[e][r * K]);
        for (uint32_t r = 0; r < K; r++) decode_row(blob, dn[e], cb.data(), r, &WD[e][r * I]);
    }
    const uint32_t moe_ms[3] = { 1u, 4u, 40u };
    for (int mi = 0; mi < 3; mi++) {
        const uint32_t M = moe_ms[mi];
        std::vector<float> x(M * K), wt(M * TK), sh(M * K), sc(M), out(M * K);
        Words ids;
        for (auto &v : x) v = rndf();
        for (auto &v : wt) v = 0.125f + 0.05f * rndf();
        for (auto &v : sh) v = 0.01f * rndf();
        for (auto &v : sc) v = rndf();
        for (uint32_t i = 0; i < M * TK; i++) ids.push_back(rnd() % (i % 3u ? NE : 2u));
        p36_cu_moe_args a = {};
        a.blob = d_blob; a.et = d_et; a.cb_gu = a.cb_dn = d_cb; a.signs = d_signs;
        a.x = up(x); a.ids = up(ids); a.wts = up(wt);
        a.shared_out = up(sh); a.shared_scalar = up(sc); a.out = up(out);
        a.M = M; a.K = K; a.I = I; a.top_k = TK; a.gu_rot = a.dn_rot = 1u; a.dn_signs_off = K / 32u;
        if (!p36_cu_bcq_moe(&a) || !p36_cu_sync()) return 1;
        cudaMemcpy(out.data(), a.out, out.size() * 4u, cudaMemcpyDeviceToHost);
        double err = 0, ref2 = 0;
        for (uint32_t m = 0; m < M; m++) {
            std::vector<float> xr(&x[m * K], &x[m * K] + K), y(K);
            wht(xr.data(), K, signs.data());
            for (uint32_t c = 0; c < K; c++) y[c] = sh[m * K + c] / (1.0f + expf(-sc[m]));
            for (uint32_t s = 0; s < TK; s++) {
                const uint32_t e = ids[m * TK + s];
                std::vector<float> act(I);
                for (uint32_t r = 0; r < I; r++) {
                    double ga = 0, u = 0;
                    for (uint32_t k = 0; k < K; k++) { ga += WG[e][r * K + k] * xr[k]; u += WG[e][(r + I) * K + k] * xr[k]; }
                    act[r] = (float)(ga / (1.0 + exp(-ga)) * u);
                }
                wht(act.data(), I, signs.data() + K / 32u);
                for (uint32_t r = 0; r < K; r++) {
                    double d = 0;
                    for (uint32_t k = 0; k < I; k++) d += WD[e][r * I + k] * act[k];
                    y[r] += (float)d * wt[m * TK + s];
                }
            }
            for (uint32_t c = 0; c < K; c++) { const double d = out[m * K + c] - y[c]; err += d * d; ref2 += (double)y[c] * y[c]; }
        }
        const double rel = sqrt(err / ref2);
        printf("test_cuda: MoE M=%u relative error %.2e (all codecs)\n", M, rel);
        if (!(rel < 5e-3)) { printf("test_cuda: FAILED\n"); return 1; }
    }

    /* dense: q8r and q6r with f16 group scales, verify decode (M=1, M=4) and prefill (M=33) */
    const uint32_t dense_ms[3] = { 1u, 4u, 33u };
    for (uint32_t codec = 7u; codec <= 8u; codec++) {
        const uint32_t N = 2304u, KD = 2048u, nl = KD / 32u, ng = KD / 128u;
        Words w;
        const uint32_t codes = codec == 8u ? N * KD / 4u : N * nl * 4u, hi = codec == 8u ? 0u : N * nl * 2u;
        for (uint32_t i = 0; i < codes + hi; i++) w.push_back(rnd());
        for (uint32_t i = 0; i < N * ng / 2u; i++) { uint32_t s = h16(1e-3f * (1.0f + rndf() * 0.5f)); w.push_back(s | s << 16); }
        void *d_w = up(w);
        std::vector<std::vector<float>> WR(N, std::vector<float>(KD));
        for (uint32_t r = 0; r < N; r++) {
            for (uint32_t k = 0; k < KD; k++) {
                float q;
                if (codec == 8u) q = (float)((const int8_t *)w.data())[r * KD + k];
                else {
                    const uint32_t qq = k / 256u, j = k % 256u / 8u, v = k % 8u, li = qq / 4u * 32u + j, wq = qq % 4u;
                    const uint32_t c = w[(r * nl + li) * 4u + wq], hw = w[codes + (r * nl + li) * 2u + wq / 2u];
                    const uint32_t h8 = (wq & 1u) ? hw >> 8 : hw, s = v / 2u, up16 = (v & 1u) * 16u;
                    q = (float)(((c >> (4u * s + up16)) & 15u) | ((h8 >> (2u * s + up16)) & 3u) << 4) - 32.0f;
                }
                const uint32_t gi = codec == 8u ? k / 128u : (k / 256u / 4u * 32u + k % 256u / 8u) / 4u;
                WR[r][k] = q * f16(w[codes + hi + (r * ng + gi) / 2u] >> (((r * ng + gi) & 1u) * 16u));
            }
        }
        for (int mi = 0; mi < 3; mi++) {
            const uint32_t MD = dense_ms[mi];
            std::vector<float> xd(MD * KD), yd(MD * N);
            for (auto &v : xd) v = rndf();
            p36_cu_dense_args d = {};
            d.w = d_w; d.cb = d_cb; d.signs = d_signs; d.x = up(xd); d.out = up(yd);
            d.codec = codec; d.N = N; d.K = KD; d.M = MD; d.hi_off_w = codes; d.sc_off_w = codes + hi; d.lpr = 32u; d.rotate = codec == 7u;
            if (!p36_cu_bcq_dense(&d) || !p36_cu_sync()) return 1;
            cudaMemcpy(yd.data(), d.out, yd.size() * 4u, cudaMemcpyDeviceToHost);
            double err = 0, ref2 = 0;
            for (uint32_t m = 0; m < MD; m++) if (d.rotate) wht(&xd[m * KD], KD, signs.data());
            for (uint32_t r = 0; r < N; r++) {
                for (uint32_t m = 0; m < MD; m++) {
                    double t = 0;
                    for (uint32_t k = 0; k < KD; k++) t += (double)WR[r][k] * xd[m * KD + k];
                    const double e2 = yd[m * N + r] - t; err += e2 * e2; ref2 += t * t;
                }
            }
            const double rd = sqrt(err / ref2);
            printf("test_cuda: dense codec %u M=%u relative error %.2e\n", codec, MD, rd);
            if (!(rd < 5e-3)) { printf("test_cuda: FAILED\n"); return 1; }
        }
    }
    if (!test_vision()) { printf("test_cuda: FAILED\n"); return 1; }
    p36_cu_close();
    printf("test_cuda: ok\n");
    return 0;
}
