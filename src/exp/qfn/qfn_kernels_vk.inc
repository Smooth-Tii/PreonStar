/* Part of src/p36_vulkan.c, only with make P36_EXPERIMENTAL_POOL=1: the parts of a QFN layer of p36_qfn_kernels.h.
 * One token and many tokens have kernels of their own. Steps of a few tokens use the ones for many. Where a kernel of the main tree does
 * the work it is called. A size, a type or a GPU that does not fit is refused, there is no slow path. */

#include "exp/qfn/p36_qfn_kernels.h"

enum { P36X_BF16 = 30, P36X_STATE = 128, P36X_INDEX_HEADS = 4, P36X_INDEX_DIM = 128, P36X_SEL_ROW = P36X_TOP_K + 3,
       P36X_PIECES = 32, P36X_WIDE_WORDS = 5384 /* SCR in qfn_select_wide.comp */ };

typedef enum {
    P36XK_DENSE_Q5_4, P36XK_DENSE_Q5_1, P36XK_DENSE_Q5_PAIR, P36XK_DENSE_Q5_SWIGLU, P36XK_DENSE_Q6_4, P36XK_DENSE_Q6_1, P36XK_DENSE_Q8,
    P36XK_ROWS_Q5, P36XK_ROWS_Q6_SMALL, P36XK_ROWS_Q6, P36XK_ROWS_Q8, P36XK_ROWS_Q8_DOWN,
    P36XK_HC, P36XK_COLLAPSE, P36XK_NGRAM,
    P36XK_DELTA_STEP, P36XK_NORM_GATE,
    P36XK_INDEX, P36XK_SCORE_1, P36XK_SCORE, P36XK_SELECT, P36XK_SELECT_RADIX, P36XK_SELECT_WIDE, P36XK_KV_STORE,
    P36XK_ATTN_SPLIT, P36XK_ATTN_JOIN, P36XK_ATTN_ROWS,
    P36XK_ROUTER_PAIR, P36XK_TOPK,
    P36XK_COUNT
} p36x_kernel;

/* wave32: 1 = the kernel is wrong or slow with other subgroups, 2 = it needs 32 or 64, and main leaves the choice to the driver */
#define P36X_EXP(name_) "vulkan/exp/" name_ ".spv", name_
static const struct { const char *path, *op; uint8_t bindings, push; uint16_t writes; uint8_t wave32; } p36x_kernels[P36XK_COUNT] = {
    [P36XK_DENSE_Q5_4]      = { P36X_EXP("qfn_dense_decode_q5k_r4"),     3, 20, 1u << 2, 0 },
    [P36XK_DENSE_Q5_1]      = { P36X_EXP("qfn_dense_decode_q5k_r1"),     3, 20, 1u << 2, 0 },
    [P36XK_DENSE_Q5_PAIR]   = { P36X_EXP("qfn_dense_decode_q5k_pair"),   4, 20, 1u << 2, 0 },
    [P36XK_DENSE_Q5_SWIGLU] = { P36X_EXP("qfn_dense_decode_q5k_swiglu"), 4, 20, 1u << 2, 0 },
    [P36XK_DENSE_Q6_4]      = { P36X_EXP("qfn_dense_decode_q6k_r4"),     3, 20, 1u << 2, 0 },
    [P36XK_DENSE_Q6_1]      = { P36X_EXP("qfn_dense_decode_q6k_r1"),     3, 20, 1u << 2, 0 },
    [P36XK_DENSE_Q8]        = { P36X_EXP("matmul_q8_0_r4"),              3, 20, 1u << 2, 0 },
    [P36XK_ROWS_Q5]         = { P36X_EXP("dense_q5k_mmq_t8"),            4, 28, 1u << 2, 1 },
    [P36XK_ROWS_Q6_SMALL]   = { P36X_EXP("dense_q6k_mmq_t32"),           4, 28, 1u << 2, 1 },
    [P36XK_ROWS_Q6]         = { "vulkan/dense_q6k_mmq_f32acc.spv", "dense_q6k_mmq_f32acc", 4, 28, 1u << 2, 1 },
    [P36XK_ROWS_Q8]         = { P36X_EXP("matmul_q8_0_mm_t8"),           3, 20, 1u << 2, 1 },
    [P36XK_ROWS_Q8_DOWN]    = { "vulkan/matmul_q8_0_mm_f16_f32acc.spv", "matmul_q8_0_mm_f16_f32acc", 3, 20, 1u << 2, 1 },
    [P36XK_HC]              = { P36X_EXP("qfn_hc"),                      6, 20, 1u << 0 | 1u << 3 | 1u << 5, 0 },
    [P36XK_COLLAPSE]        = { P36X_EXP("qfn_hc_collapse"),             4, 12, 1u << 2 | 1u << 3, 1 },
    [P36XK_NGRAM]           = { P36X_EXP("qfn_ngram"),                  10, 24, 1u << 0 | 1u << 6 | 1u << 7 | 1u << 9, 0 },
    [P36XK_DELTA_STEP]      = { P36X_EXP("qfn_delta_step"),              8,  8, 1u << 0 | 1u << 5, 1 },
    [P36XK_NORM_GATE]       = { P36X_EXP("qfn_norm_gate"),               4,  4, 1u << 0 | 1u << 3, 0 },
    [P36XK_INDEX]           = { P36X_EXP("qfn_index"),                   6, 16, 1u << 0 | 1u << 1 | 1u << 2 | 1u << 3, 0 },
    [P36XK_SCORE_1]         = { P36X_EXP("qfn_index_score_1"),           3, 20, 1u << 2, 2 },
    [P36XK_SCORE]           = { P36X_EXP("qfn_index_score"),             3, 20, 1u << 2, 0 },
    [P36XK_SELECT]          = { P36X_EXP("qfn_select"),                  3, 12, 1u << 1 | 1u << 2, 0 },
    [P36XK_SELECT_RADIX]    = { P36X_EXP("qfn_select_radix"),            3, 12, 1u << 1 | 1u << 2, 0 },
    [P36XK_SELECT_WIDE]     = { P36X_EXP("qfn_select_wide"),             4, 24, 1u << 1 | 1u << 2 | 1u << 3, 0 },
    [P36XK_KV_STORE]        = { P36X_EXP("kv_store_q8"),                 2, 20, 1u << 0, 1 },
    [P36XK_ATTN_SPLIT]      = { P36X_EXP("qfn_attn_split"),              6, 32, 1u << 5, 2 },
    [P36XK_ATTN_JOIN]       = { P36X_EXP("qfn_attn_join"),               3, 16, 1u << 2, 0 },
    [P36XK_ATTN_ROWS]       = { P36X_EXP("qfn_attn_rows"),               7, 32, 1u << 5, 1 },
    [P36XK_ROUTER_PAIR]     = { P36X_EXP("qfn_router_pair"),             6,  8, 1u << 2 | 1u << 4, 0 },
    [P36XK_TOPK]            = { P36X_EXP("router_topk_512"),             3, 12, 1u << 1 | 1u << 2, 0 },
};

static struct {
    bool ready, wide_used;                          /* wide_used: wide holds zeros where the next step wants them */
    p36_vk_kernel k[P36XK_COUNT];
    p36_gpu_tensor *rows, *scores, *part, *wide;    /* scratch that stays: rows for all calls in turn, the others for the attention */
    p36_gpu_tensor *head[2];                        /* down and up of the head in f32 */
    const uint8_t *head_from[2];
} p36x_layer;

static bool p36x_layer_wave32(const char *path) {
    for (int i = 0; i < P36XK_COUNT; i++)
        if (strcmp(path, p36x_kernels[i].path) == 0) return p36x_kernels[i].wave32 == 1 || (p36x_kernels[i].wave32 == 2 && p36_vk.subgroup_size < 64u);
    return false;
}

static void p36x_layer_cleanup_unlocked(void) {
    p36_gpu_tensor *t[] = { p36x_layer.rows, p36x_layer.scores, p36x_layer.part, p36x_layer.wide, p36x_layer.head[0], p36x_layer.head[1] };
    if (!p36x_layer.ready) return;
    for (int i = 0; i < P36XK_COUNT; i++) p36_vk_kernel_destroy(&p36x_layer.k[i]);
    for (size_t i = 0; i < sizeof(t) / sizeof(*t); i++) p36_vk_tensor_free_unlocked(t[i]);
    memset(&p36x_layer, 0, sizeof(p36x_layer));
}

static int p36x_no(const char *part, const char *why) {
    fprintf(stderr, "p36: QFN %s: %s\n", part, why);
    return 0;
}

int p36x_qfn_ready(void) {
    if (p36x_layer.ready) return 1;
    if (!p36x_qfn_init()) return 0;
    VkPhysicalDeviceSubgroupProperties sub = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };
    VkPhysicalDeviceProperties2 props = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &sub };
    vkGetPhysicalDeviceProperties2(p36_vk.physical, &props);
    const VkSubgroupFeatureFlags want = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
        VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
        VK_SUBGROUP_FEATURE_CLUSTERED_BIT | VK_SUBGROUP_FEATURE_QUAD_BIT;
    if ((sub.supportedOperations & want) != want) return p36x_no("layers", "the GPU does not have all subgroup operations");
    if (!p36_vk.have_storage8) return p36x_no("layers", "the GPU needs 8-bit storage");
    if (p36_gpu_quality) return p36x_no("layers", "there is no --quality for this model");
    if (!p36_gpu_attn_fused_enabled()) return p36x_no("layers", "this model does not run with P36_VK_ATTN_FUSED=0");
    if (p36_vk_group_interleaved) return p36x_no("layers", "another model is loaded that groups the heads of the delta net differently");
    pthread_mutex_lock(&p36_vk_mu);
    for (int i = 0; i < P36XK_COUNT; i++)
        p36x_layer.k[i] = P36_VK_KERNEL(p36x_kernels[i].path, p36x_kernels[i].bindings, p36x_kernels[i].push, p36x_kernels[i].writes);
    p36x_layer.ready = true;
    pthread_mutex_unlock(&p36_vk_mu);
    return 1;
}

/* ---- helpers ---- */

static int p36x_run(p36x_kernel k, const p36_gpu_tensor *const *bindings, const void *push, uint32_t gx, uint32_t gy, uint32_t gz) {
    for (uint32_t i = 0; i < p36x_kernels[k].bindings; i++) if (!bindings[i]) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    const int ok = p36_vk_run_unlocked(p36x_kernels[k].op, &p36x_layer.k[k], bindings, push, p36x_kernels[k].push, gx, gy, gz);
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}
#define P36X_B(...) (const p36_gpu_tensor *const[]){ __VA_ARGS__ }

static p36_gpu_tensor *p36x_const(const void *data, uint64_t bytes) {
    pthread_mutex_lock(&p36_vk_mu);
    p36_gpu_tensor *t = p36_vk_weight_get_unlocked(data, bytes);
    pthread_mutex_unlock(&p36_vk_mu);
    return t;
}

static uint64_t p36x_weight_bytes(const p36x_weight *w) {
    const uint64_t in = w->in, out = w->out;
    switch (w->type) {
    case P36_VK_TENSOR_Q5_K: return in % 256u ? 0 : in / 256u * 176u * out;
    case P36_VK_TENSOR_Q6_K: return in % 256u ? 0 : in / 256u * 210u * out;
    case P36_VK_TENSOR_Q8_0: return in % 32u ? 0 : in / 32u * 34u * out;
    case P36_VK_TENSOR_IQ4_NL: return in % 32u ? 0 : in / 32u * 18u * out;
    case P36X_BF16: return in * out * 2u;
    case P36_VK_TENSOR_F32: return in * out * 4u;
    default: return 0;
    }
}
static p36_gpu_tensor *p36x_w(const p36x_weight *w) { return p36x_const(w->data, p36x_weight_bytes(w)); }

static bool p36x_is(const p36x_weight *w, uint32_t type, uint32_t in, uint32_t out) {
    return w->data && w->type == type && w->in == in && w->out == out;
}
/* n_tok rows of width floats */
static bool p36x_has(const p36_gpu_tensor *t, uint32_t n_tok, uint64_t width) { return t && p36_gpu_tensor_range_ok(t, 0, n_tok * width * 4u); }
static bool p36x_has_vec(const p36x_vec *v, uint32_t n_tok, uint32_t width) {
    return v && p36x_has(v->f32, n_tok, width) && v->f16 && p36_gpu_tensor_range_ok(v->f16, 0, (uint64_t)n_tok * width * 2u);
}
static int p36x_step(const char *part, bool fits, uint32_t n_tok) {
    if (!p36x_qfn_ready()) return 0;
    if (!n_tok || n_tok > P36X_MAX_STEP) return p36x_no(part, "a step has 1 to 512 tokens");
    return fits ? 1 : p36x_no(part, "a weight has another size or type, or a buffer is too small");
}

/* Scratch of a call: views into one buffer, floats[i] per token. The calls run one behind the other, so all can use the same memory. */
enum { P36X_MAX_VIEWS = 12 };
static bool p36x_take(p36_gpu_tensor **v, const uint32_t *floats, uint32_t n, uint32_t n_tok) {
    uint64_t bytes = 0, at = 0;
    for (uint32_t i = 0; i < n; i++) bytes += p36_round_up_u64((uint64_t)floats[i] * n_tok * 4u, 256u);
    memset(v, 0, n * sizeof(*v));
    if (!p36x_scratch(&p36x_layer.rows, bytes)) return false;
    for (uint32_t i = 0; i < n; i++) {
        const uint64_t b = (uint64_t)floats[i] * n_tok * 4u;
        if (!(v[i] = p36_gpu_tensor_view(p36x_layer.rows, at, b))) return false;
        at += p36_round_up_u64(b, 256u);
    }
    return true;
}
static int p36x_done(const char *part, p36_gpu_tensor **v, uint32_t n, int ok) {
    for (uint32_t i = 0; i < n; i++) p36_gpu_tensor_free(v[i]);
    return ok ? 1 : p36x_no(part, "a step failed");
}

static int p36x_to_f16(p36_gpu_tensor *dst, const p36_gpu_tensor *src, uint64_t n) {
    const uint32_t n4 = (uint32_t)(n / 4u);
    pthread_mutex_lock(&p36_vk_mu);
    const int ok = p36_vk_run_unlocked("qfn_pf_x16", &p36x_qfn.x16, P36X_B(src, dst), &n4, sizeof(n4), (n4 + 511u) / 512u, 1u, 1u);
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

/* ---- products ---- */

/* one token, Q5_K or Q6_K. b: the second matrix of a pair. */
static int p36x_dense_one(p36x_kernel k, p36_gpu_tensor *out, const p36x_weight *a, const p36x_weight *b, const p36_gpu_tensor *x16,
                          uint32_t groups, float scale, bool silu) {
    const struct { uint32_t out, blocks, row_bytes, silu; float scale; } push =
        { a->out, a->in / 256u, a->in / 256u * (a->type == P36_VK_TENSOR_Q5_K ? 176u : 210u), silu, scale };
    return p36x_run(k, P36X_B(p36x_w(a), x16, out, b ? p36x_w(b) : out), &push, groups, 1u, 1u);
}

static int p36x_kquant(p36_gpu_tensor *out, const p36x_weight *w, const p36_gpu_tensor *x16, uint32_t n_tok, float scale) {
    const bool q5 = w->type == P36_VK_TENSOR_Q5_K;
    if (n_tok == 1u) {
        const bool four = w->out % 4u == 0u && (q5 ? w->out >= 1024u : w->out > 512u);
        return p36x_dense_one(four ? (q5 ? P36XK_DENSE_Q5_4 : P36XK_DENSE_Q6_4) : (q5 ? P36XK_DENSE_Q5_1 : P36XK_DENSE_Q6_1), out, w, NULL, x16,
                              four ? w->out / 4u : w->out, scale, false);
    }
    const struct { uint32_t in, out, n_tok, blocks, row_bytes, type; float scale; } push =
        { w->in, w->out, n_tok, w->in / 256u, w->in / 256u * (q5 ? 176u : 210u), w->type, scale };
    const uint32_t gx = (w->out + 63u) / 64u, gy = (n_tok + 127u) / 128u;
    const p36_gpu_tensor *b[4] = { p36x_w(w), x16, out, x16 };
    if (q5) return p36x_run(P36XK_ROWS_Q5, b, &push, gx, gy, 1u);
    /* tiles of 64 x 128 only when that makes 4 workgroups for each of 40 CUs */
    if (gx * gy >= 160u) return p36x_run(P36XK_ROWS_Q6, b, &push, gx, gy, 1u);
    return p36x_run(P36XK_ROWS_Q6_SMALL, b, &push, (w->out + 31u) / 32u, (n_tok + 63u) / 64u, 1u);
}

static int p36x_q8(p36_gpu_tensor *out, const p36x_weight *w, const p36_gpu_tensor *x, uint32_t n_tok) {
    const uint32_t blocks = w->in / 32u;
    const struct { uint32_t out, n_tok, blocks, row_bytes; float scale; } push = { w->out, n_tok, blocks, blocks * 34u, 1.0f };
    const p36_gpu_tensor *b[3] = { p36x_w(w), x, out };
    const bool narrow = blocks <= 16u;
    if (n_tok == 1u && narrow && w->out % 4u == 0u) return p36x_run(P36XK_DENSE_Q8, b, &push, w->out / 4u, 1u, 1u);
    if (n_tok == 1u) return p36_vk_matmul_q8_0_f32b(out, w->data, p36x_weight_bytes(w), x, blocks * 34u, w->out, blocks, 1.0f);
    if (n_tok < 32u) return p36_vk_matmul_q8_0_mm(out, w->data, p36x_weight_bytes(w), x, blocks * 34u, w->out, n_tok, blocks, 1.0f);
    return p36x_run(narrow ? P36XK_ROWS_Q8 : P36XK_ROWS_Q8_DOWN, b, &push, (w->out + (narrow ? 63u : 127u)) / (narrow ? 64u : 128u), (n_tok + 63u) / 64u, 1u);
}

static int p36x_product(p36_gpu_tensor *out, const p36x_weight *w, const p36x_vec *x, uint32_t n_tok) {
    const uint64_t bytes = p36x_weight_bytes(w);
    switch (w->type) {
    case P36_VK_TENSOR_Q5_K:
    case P36_VK_TENSOR_Q6_K: return p36x_kquant(out, w, x->f16, n_tok, 1.0f);
    case P36_VK_TENSOR_Q8_0: return p36x_q8(out, w, x->f32, n_tok);
    case P36X_BF16: return p36_gpu_matmul_bf16_scaled_tensor(out, w->data, bytes, 0, w->in, w->out, x->f32, n_tok, 1.0f);
    case P36_VK_TENSOR_F32: return p36_gpu_matmul_f32_scaled_tensor(out, w->data, bytes, 0, w->in, w->out, x->f32, n_tok, 1.0f);
    default: return 0;
    }
}

int p36x_qfn_matmul(p36_gpu_tensor *out, const p36x_weight *w, const p36x_vec *x, uint32_t n_tok) {
    const bool kq = w->type == P36_VK_TENSOR_Q5_K || w->type == P36_VK_TENSOR_Q6_K;
    const p36_gpu_tensor *in = kq ? x->f16 : x->f32;
    if (!p36x_step("product", w->data && w->type != P36_VK_TENSOR_IQ4_NL && p36x_weight_bytes(w) && in &&
                   p36_gpu_tensor_range_ok(in, 0, (uint64_t)n_tok * w->in * (kq ? 2u : 4u)) && p36x_has(out, n_tok, w->out), n_tok)) return 0;
    return p36x_product(out, w, x, n_tok) ? 1 : p36x_no("product", "a step failed");
}

/* ---- four streams ---- */

enum { P36X_HC_NORM, P36X_HC_ADD_NORM, P36X_HC_ADD, P36X_HC_SILU };
static int p36x_hc(uint32_t mode, p36_gpu_tensor *res, const p36_gpu_tensor *block, const p36_gpu_tensor *inject, p36_gpu_tensor *xn,
                   const p36_gpu_tensor *norm, p36_gpu_tensor *x16, uint32_t n_tok) {
    const uint32_t push[5] = { n_tok, P36X_STREAMS, P36X_LOW, P36X_EMBD, mode };
    const uint32_t gx = mode == P36X_HC_ADD ? n_tok * P36X_RES / 256u : mode == P36X_HC_SILU ? (n_tok * P36X_LOW + 255u) / 256u : n_tok * P36X_STREAMS;
    return p36x_run(P36XK_HC, P36X_B(res, block, inject, xn, norm, x16), push, gx, 1u, 1u);
}
static int p36x_hc_norm(p36_gpu_tensor *xn, p36_gpu_tensor *x16, p36_gpu_tensor *res, const p36_gpu_tensor *block, const p36_gpu_tensor *inject,
                        const float *norm, uint32_t n_tok) {
    return p36x_hc(block ? P36X_HC_ADD_NORM : P36X_HC_NORM, res, block ? block : res, inject ? inject : res, xn, p36x_const(norm, P36X_RES * 4u), x16, n_tok);
}
static int p36x_hc_collapse(const p36x_vec *cur, const p36_gpu_tensor *xn, const p36_gpu_tensor *gate, uint32_t n_tok) {
    const uint32_t push[3] = { n_tok, P36X_STREAMS, P36X_EMBD };
    return p36x_run(P36XK_COLLAPSE, P36X_B(xn, gate, cur->f32, cur->f16), push, n_tok * P36X_EMBD / 32u, 1u, 1u);
}
static bool p36x_has_block(const p36_gpu_tensor *block, const p36_gpu_tensor *inject, uint32_t n_tok) {
    return (!block && !inject) || (p36x_has(block, n_tok, P36X_EMBD) && p36x_has(inject, n_tok, P36X_STREAMS));
}

int p36x_qfn_mix(const p36x_vec *cur, p36_gpu_tensor *inject, p36_gpu_tensor *residual, const p36_gpu_tensor *block,
                 const p36_gpu_tensor *block_inject, const p36x_mixer *w, uint32_t n_tok) {
    enum { XN, X16, LOW, LOW2, GATE, N };
    static const uint32_t floats[N] = { P36X_RES, P36X_RES / 2, P36X_LOW, P36X_LOW, P36X_RES };
    p36_gpu_tensor *v[N];
    if (!p36x_step("mixer", p36x_is(&w->down, P36_VK_TENSOR_Q6_K, P36X_RES, P36X_LOW) && p36x_is(&w->inject, P36_VK_TENSOR_Q6_K, P36X_RES, P36X_STREAMS) &&
                   p36x_is(&w->up, P36_VK_TENSOR_Q8_0, P36X_LOW, P36X_RES) && w->norm && p36x_has_vec(cur, n_tok, P36X_EMBD) &&
                   p36x_has(inject, n_tok, P36X_STREAMS) && p36x_has(residual, n_tok, P36X_RES) && p36x_has_block(block, block_inject, n_tok), n_tok)) return 0;
    int ok = p36x_take(v, floats, N, n_tok) && p36x_hc_norm(v[XN], v[X16], residual, block, block_inject, w->norm, n_tok);
    const float quarter = 1.0f / P36X_STREAMS;
    if (n_tok == 1u) {
        ok = ok && p36x_dense_one(P36XK_DENSE_Q6_1, v[LOW2], &w->down, NULL, v[X16], P36X_LOW, quarter, true) &&
             p36x_kquant(inject, &w->inject, v[X16], 1u, quarter);
    } else {
        ok = ok && p36x_kquant(inject, &w->inject, v[X16], n_tok, quarter) && p36x_kquant(v[LOW], &w->down, v[X16], n_tok, 1.0f) &&
             p36x_hc(P36X_HC_SILU, v[LOW2], v[LOW], v[LOW], v[LOW2], v[LOW], v[LOW2], n_tok);
    }
    ok = ok && p36x_q8(v[GATE], &w->up, v[LOW2], n_tok) && p36x_hc_collapse(cur, v[XN], v[GATE], n_tok);
    return p36x_done("mixer", v, N, ok);
}

int p36x_qfn_add(p36_gpu_tensor *residual, const p36_gpu_tensor *block, const p36_gpu_tensor *block_inject, uint32_t n_tok) {
    if (!p36x_step("residual", block && p36x_has(residual, n_tok, P36X_RES) && p36x_has_block(block, block_inject, n_tok), n_tok)) return 0;
    return p36x_hc(P36X_HC_ADD, residual, block, block_inject, residual, block, residual, n_tok) ? 1 : p36x_no("residual", "a step failed");
}

/* IQ4_NL: the kernels of the main tree want rows of a multiple of 256 values and one matrix has 320. Both are small and run once per
 * step, so they are unpacked to f32 at the first use, 26 MB. Not through p36x_const: it knows weights by their address, and that of
 * unpacked ones comes again when another model is loaded. */
static int p36x_head_product(p36_gpu_tensor *out, uint32_t i, const p36x_weight *w, const p36_gpu_tensor *x) {
    const uint64_t n = (uint64_t)w->in * w->out;
    if (p36x_layer.head_from[i] != w->data) {
        float *f = malloc(n * 4u);
        p36_gpu_tensor_free(p36x_layer.head[i]);
        p36x_layer.head_from[i] = NULL;
        p36x_layer.head[i] = p36_gpu_tensor_alloc(n * 4u);
        for (uint32_t r = 0; f && r < w->out; r++) p36_quant_dequantize(w->type, w->data + r * (w->in / 32u * 18ull), f + (uint64_t)r * w->in, w->in);
        const int ok = f && p36x_layer.head[i] && p36_gpu_tensor_write(p36x_layer.head[i], 0, f, n * 4u);
        free(f);
        if (!ok) return 0;
        p36x_layer.head_from[i] = w->data;
    }
    const struct { uint32_t in, out, n_tok; float scale; } push = { w->in, w->out, 1u, 1.0f };
    pthread_mutex_lock(&p36_vk_mu);
    const int ok = p36_vk_run_unlocked("dense_f32", &p36_vk.matmul_f32_fast, P36X_B(p36x_layer.head[i], x, out), &push, sizeof(push), w->out, 1u, 1u);
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36x_qfn_head(p36_gpu_tensor *logits, p36_gpu_tensor *residual, const p36_gpu_tensor *block, const p36_gpu_tensor *block_inject,
                  const p36x_head *w, uint32_t n_tok) {
    enum { XN, X16, LOW, LOW2, GATE, CUR, CUR16, INJECT, RES, BLOCK, N };
    static const uint32_t floats[RES] = { P36X_RES, P36X_RES / 2, P36X_LOW, P36X_LOW, P36X_RES, P36X_EMBD, P36X_EMBD / 2, P36X_STREAMS };
    p36_gpu_tensor *v[N] = { 0 };
    if (!p36x_step("head", p36x_is(&w->down, P36_VK_TENSOR_IQ4_NL, P36X_RES, P36X_LOW) && p36x_is(&w->up, P36_VK_TENSOR_IQ4_NL, P36X_LOW, P36X_RES) &&
                   p36x_is(&w->output, P36_VK_TENSOR_Q6_K, P36X_EMBD, w->output.out) && w->output.out && w->norm && p36x_has(logits, 1u, w->output.out) &&
                   p36x_has(residual, n_tok, P36X_RES) && p36x_has_block(block, block_inject, n_tok), n_tok)) return 0;
    const uint64_t last = n_tok - 1u;
    int ok = p36x_take(v, floats, RES, 1u) && (v[RES] = p36_gpu_tensor_view(residual, last * P36X_RES * 4u, P36X_RES * 4u)) != NULL;
    if (ok && block)      /* the inject row is copied: 16 bytes are too few for the alignment of a view */
        ok = (v[BLOCK] = p36_gpu_tensor_view(block, last * P36X_EMBD * 4u, P36X_EMBD * 4u)) != NULL &&
             p36_gpu_tensor_copy(v[INJECT], 0, block_inject, last * P36X_STREAMS * 4u, P36X_STREAMS * 4u);
    const p36x_vec cur = { v[CUR], v[CUR16] };
    ok = ok && p36x_hc_norm(v[XN], v[X16], v[RES], v[BLOCK], block ? v[INJECT] : NULL, w->norm, 1u) && p36x_head_product(v[LOW], 0, &w->down, v[XN]) &&
         p36x_hc(P36X_HC_SILU, v[LOW2], v[LOW], v[LOW], v[LOW2], v[LOW], v[LOW2], 1u) && p36x_head_product(v[GATE], 1, &w->up, v[LOW2]) &&
         p36x_hc_collapse(&cur, v[XN], v[GATE], 1u) && p36x_product(logits, &w->output, &cur, 1u);
    return p36x_done("head", v, N, ok);
}

int p36x_qfn_ngram(p36_gpu_tensor *residual, p36_gpu_tensor *back, const p36_gpu_tensor *rows, const p36x_ngram *w, uint32_t n_tok) {
    enum { ROWS16, KEY, VALUE, GATED, NORMED, N };
    static const uint32_t floats[N] = { P36X_EMBD / 2, P36X_RES, P36X_EMBD, P36X_RES, P36X_RES };
    p36_gpu_tensor *v[N];
    if (!p36x_step("n-gram block", p36x_is(&w->key, P36_VK_TENSOR_Q6_K, P36X_EMBD, P36X_RES) && p36x_is(&w->value, P36_VK_TENSOR_Q6_K, P36X_EMBD, P36X_EMBD) &&
                   w->norm_key && w->norm_query && w->norm_conv && w->conv && p36x_has(residual, n_tok, P36X_RES) &&
                   p36x_has(back, P36X_NGRAM_BACK, P36X_RES) && p36x_has(rows, n_tok, P36X_EMBD), n_tok)) return 0;
    int ok = p36x_take(v, floats, N, n_tok) && p36x_to_f16(v[ROWS16], rows, (uint64_t)n_tok * P36X_EMBD) &&
             p36x_kquant(v[KEY], &w->key, v[ROWS16], n_tok, 1.0f) && p36x_kquant(v[VALUE], &w->value, v[ROWS16], n_tok, 1.0f);
    uint32_t push[6] = { n_tok, P36X_STREAMS, P36X_EMBD, 4u, 3u, 0u };
    const p36_gpu_tensor *b[10] = { residual, v[KEY], v[VALUE], p36x_const(w->norm_key, P36X_RES * 4u), p36x_const(w->norm_query, P36X_RES * 4u),
                                    p36x_const(w->norm_conv, P36X_RES * 4u), v[GATED], v[NORMED], p36x_const(w->conv, P36X_RES * 8u), back };
    ok = ok && p36x_run(P36XK_NGRAM, b, push, n_tok * P36X_STREAMS, 1u, 1u);
    push[5] = 1u;
    ok = ok && p36x_run(P36XK_NGRAM, b, push, P36X_RES / 256u, 1u, 1u);
    return p36x_done("n-gram block", v, N, ok);
}

/* ---- delta net ---- */

/* The call of the main tree wants dt and a in one map of the model file. */
static int p36x_delta_gates(p36_gpu_tensor *gb, const p36_gpu_tensor *alpha, const p36_gpu_tensor *beta, const p36_gpu_tensor *dt, const p36_gpu_tensor *a, uint32_t n_tok) {
    const uint32_t push[2] = { P36X_DELTA_HEADS, n_tok };
    if (!dt || !a) return 0;
    pthread_mutex_lock(&p36_vk_mu);
    const int ok = p36_vk_run_unlocked("delta_gates", &p36_vk.delta_gates, P36X_B(alpha, beta, dt, a, gb), push, sizeof(push), 1u, n_tok, 1u);
    pthread_mutex_unlock(&p36_vk_mu);
    return ok;
}

int p36x_qfn_delta(p36_gpu_tensor *out, p36_gpu_tensor *state, p36_gpu_tensor *back, const p36x_vec *cur, const p36x_delta *w, uint32_t n_tok) {
    enum { QKV, GATE, ALPHA, BETA, CONV, Q, KEY, V, GB, N };          /* QKV is used again, for the output of the state */
    static const uint32_t floats[N] = { P36X_CONV, P36X_INNER, P36X_DELTA_HEADS, P36X_DELTA_HEADS, P36X_CONV, P36X_INNER, P36X_INNER, P36X_INNER, 2 * P36X_DELTA_HEADS };
    p36_gpu_tensor *v[N], *y = NULL, *y16 = NULL;
    if (!p36x_step("delta net", p36x_is(&w->qkv, P36_VK_TENSOR_Q5_K, P36X_EMBD, P36X_CONV) && p36x_is(&w->gate, P36_VK_TENSOR_Q5_K, P36X_EMBD, P36X_INNER) &&
                   p36x_is(&w->alpha, P36_VK_TENSOR_Q5_K, P36X_EMBD, P36X_DELTA_HEADS) && p36x_is(&w->beta, P36_VK_TENSOR_Q5_K, P36X_EMBD, P36X_DELTA_HEADS) &&
                   p36x_is(&w->out, P36_VK_TENSOR_Q5_K, P36X_INNER, P36X_EMBD) && w->conv && w->a && w->dt && w->norm && p36x_has(out, n_tok, P36X_EMBD) &&
                   p36x_has(state, 1u, P36X_DELTA_STATE_BYTES / 4) && p36x_has(back, 1u, P36X_DELTA_BACK_BYTES / 4) && p36x_has_vec(cur, n_tok, P36X_EMBD), n_tok)) return 0;
    const uint64_t yb = (uint64_t)n_tok * P36X_INNER * 4u, vec = P36X_DELTA_HEADS * 4u;
    int ok = p36x_take(v, floats, N, n_tok) && (y = p36_gpu_tensor_view(v[QKV], 0, yb)) && (y16 = p36_gpu_tensor_view(v[QKV], yb, yb / 2u)) &&
             p36x_kquant(v[QKV], &w->qkv, cur->f16, n_tok, 1.0f) && p36x_kquant(v[GATE], &w->gate, cur->f16, n_tok, 1.0f) &&
             p36_gpu_recurrent_conv_silu_tensor(back, v[QKV], v[CONV], w->conv, P36X_CONV * 16u, 0, P36X_CONV, 4u, n_tok) &&
             p36_gpu_delta_qkv_l2_norm_tensor(v[Q], v[KEY], v[V], v[CONV], P36X_DELTA_HEADS, 16u, P36X_STATE, P36X_CONV, n_tok, 1e-6f);
    if (n_tok == 1u) {
        const uint32_t push[2] = { P36X_DELTA_HEADS, P36X_STATE };
        ok = ok && p36x_dense_one(P36XK_DENSE_Q5_PAIR, v[GB], &w->beta, &w->alpha, cur->f16, 2u * P36X_DELTA_HEADS, 1.0f, false) &&
             p36x_run(P36XK_DELTA_STEP, P36X_B(state, v[Q], v[KEY], v[V], v[GB], y, p36x_const(w->dt, vec), p36x_const(w->a, vec)), push, P36X_DELTA_HEADS, 4u, 1u);
    } else {
        ok = ok && p36x_kquant(v[ALPHA], &w->alpha, cur->f16, n_tok, 1.0f) && p36x_kquant(v[BETA], &w->beta, cur->f16, n_tok, 1.0f) &&
             p36x_delta_gates(v[GB], v[ALPHA], v[BETA], p36x_const(w->dt, vec), p36x_const(w->a, vec), n_tok) &&
             p36_gpu_delta_net_decode_tensor(state, v[Q], v[KEY], v[V], v[GB], y, P36X_DELTA_HEADS, P36X_STATE, n_tok);
    }
    const float eps = 1e-6f;
    ok = ok && p36x_run(P36XK_NORM_GATE, P36X_B(y, v[GATE], p36x_const(w->norm, P36X_STATE * 4u), y16), &eps, n_tok * P36X_DELTA_HEADS, 1u, 1u) &&
         p36x_kquant(out, &w->out, y16, n_tok, 1.0f);
    p36_gpu_tensor_free(y);
    p36_gpu_tensor_free(y16);
    return p36x_done("delta net", v, N, ok);
}

/* ---- sparse attention ---- */

int p36x_qfn_cache_alloc(p36x_attention_cache *c, uint32_t rows) {
    memset(c, 0, sizeof(*c));
    if (!p36x_qfn_ready()) return 0;
    if (!rows || rows % 4u) return p36x_no("cache", "the rows must be a multiple of 4");
    c->rows = rows;
    c->k = p36_gpu_tensor_alloc((uint64_t)rows * P36X_KV_ROW_Q8);
    c->v = p36_gpu_tensor_alloc((uint64_t)rows * P36X_KV_ROW_Q8);
    c->index_raw = p36_gpu_tensor_alloc((uint64_t)rows * P36X_INDEX_RAW_ROW);
    c->index = p36_gpu_tensor_alloc((uint64_t)rows / 4u * P36X_INDEX_ROW);
    if (c->k && c->v && c->index_raw && c->index) return 1;
    p36x_qfn_cache_free(c);
    return p36x_no("cache", "out of memory");
}

void p36x_qfn_cache_free(p36x_attention_cache *c) {
    p36_gpu_tensor_free(c->k);
    p36_gpu_tensor_free(c->v);
    p36_gpu_tensor_free(c->index_raw);
    p36_gpu_tensor_free(c->index);
    memset(c, 0, sizeof(*c));
}

/* sel, count: the cells each token reads */
static int p36x_index_select(p36_gpu_tensor *sel, p36_gpu_tensor *count, const p36_gpu_tensor *query, const p36_gpu_tensor *index, uint32_t pos0, uint32_t n_tok) {
    const uint32_t groups = (pos0 + n_tok) / 4u, stride = (groups + 4095u) & ~4095u;
    if (!p36x_scratch(&p36x_layer.scores, (uint64_t)n_tok * stride * 4u)) return 0;
    const uint32_t score_push[5] = { n_tok, pos0, P36X_INDEX_HEADS, P36X_INDEX_DIM, stride };
    const p36_gpu_tensor *sb[3] = { query, index, p36x_layer.scores };
    const bool few = n_tok < 4u;
    if (!p36x_run(few ? P36XK_SCORE_1 : P36XK_SCORE, sb, score_push, few ? (groups + 7u) / 8u : (n_tok + 15u) / 16u, few ? n_tok : (groups + 31u) / 32u, 1u)) return 0;
    if (n_tok > 16u) {
        const uint32_t push[3] = { n_tok, pos0, stride };
        return p36x_run(groups > 4096u ? P36XK_SELECT_RADIX : P36XK_SELECT, P36X_B(p36x_layer.scores, sel, count), push, n_tok, 1u, 1u);
    }
    /* up to 64 workgroups of at least 256 groups for each token */
    const uint32_t chunk = ((groups + 63u) / 64u + 255u) & ~255u, n_wg = (groups + chunk - 1u) / chunk;
    uint32_t push[6] = { n_tok, pos0, stride, 0u, n_wg, chunk };
    if (!p36x_scratch(&p36x_layer.wide, 16u * P36X_WIDE_WORDS * 4u)) return 0;
    if (!p36x_layer.wide_used && !p36_gpu_tensor_fill_zero(p36x_layer.wide, 0, 16u * P36X_WIDE_WORDS * 4u)) return 0;
    p36x_layer.wide_used = false;
    for (; push[3] < 5u; push[3]++)
        if (!p36x_run(P36XK_SELECT_WIDE, P36X_B(p36x_layer.scores, sel, count, p36x_layer.wide), push, n_wg, n_tok, 1u)) return 0;
    p36x_layer.wide_used = true;
    return 1;
}

int p36x_qfn_attention(p36_gpu_tensor *out, const p36x_attention_cache *c, const p36x_vec *cur, const p36x_attention *w, uint32_t pos0, uint32_t n_tok) {
    enum { QG, K, V, IQ, IK, Q, KR, Y, Y16, SEL, COUNT, N };          /* QG: 24 heads of query and gate, 256 each */
    static const uint32_t floats[N] = { 2 * P36X_INNER, P36X_KV_ROW, P36X_KV_ROW, P36X_INDEX_HEADS * P36X_INDEX_DIM, P36X_INDEX_DIM, P36X_INNER, P36X_KV_ROW,
                                        P36X_INNER, P36X_INNER / 2, P36X_SEL_ROW, 1 };
    enum { HEAD = 256, KV_HEADS = P36X_KV_ROW / HEAD };
    p36_gpu_tensor *v[N];
    if (!p36x_step("attention", p36x_is(&w->q, P36_VK_TENSOR_Q5_K, P36X_EMBD, 2 * P36X_INNER) && p36x_is(&w->k, P36_VK_TENSOR_Q5_K, P36X_EMBD, P36X_KV_ROW) &&
                   p36x_is(&w->v, P36_VK_TENSOR_Q5_K, P36X_EMBD, P36X_KV_ROW) && p36x_is(&w->out, P36_VK_TENSOR_Q5_K, P36X_INNER, P36X_EMBD) &&
                   p36x_is(&w->index_q, P36X_BF16, P36X_EMBD, P36X_INDEX_HEADS * P36X_INDEX_DIM) && p36x_is(&w->index_k, P36X_BF16, P36X_EMBD, P36X_INDEX_DIM) &&
                   w->norm_q && w->norm_k && w->norm_index_q && w->norm_index_k && p36x_has(out, n_tok, P36X_EMBD) && p36x_has_vec(cur, n_tok, P36X_EMBD), n_tok)) return 0;
    if (!c->k || !c->v || !c->index_raw || !c->index) return p36x_no("attention", "no cache");
    if (pos0 > c->rows || n_tok > c->rows - pos0) return p36x_no("attention", "the text does not fit the cache");

    int ok = p36x_take(v, floats, N, n_tok) && p36x_product(v[IQ], &w->index_q, cur, n_tok) && p36x_product(v[IK], &w->index_k, cur, n_tok) &&
             p36x_kquant(v[QG], &w->q, cur->f16, n_tok, 1.0f) && p36x_kquant(v[K], &w->k, cur->f16, n_tok, 1.0f) && p36x_kquant(v[V], &w->v, cur->f16, n_tok, 1.0f);

    /* the index: one token in one go, or first the raw keys of all tokens and then the groups */
    const uint64_t in = P36X_INDEX_DIM * 4u, hn = HEAD * 4u;
    uint32_t ip[4] = { pos0, P36X_INDEX_HEADS, P36X_INDEX_DIM, n_tok == 1u ? 2u : 0u };
    const p36_gpu_tensor *ib[6] = { c->index_raw, c->index, v[IQ], v[IK], p36x_const(w->norm_index_q, in), p36x_const(w->norm_index_k, in) };
    ok = ok && p36x_run(P36XK_INDEX, ib, ip, n_tok, 1u, 1u);
    ip[3] = 1u;
    ok = ok && (n_tok == 1u || p36x_run(P36XK_INDEX, ib, ip, n_tok, 1u, 1u));

    /* the new rows of K and V. V has no norm and no rope. */
    const uint32_t kv[5] = { P36X_KV_ROW, P36X_KV_ROW_Q8, pos0, n_tok, 1u /* Q8_0 */ };
    ok = ok && p36_gpu_rms_norm_rope_qwen_rows_tensor(v[Q], v[QG], w->norm_q, hn, 0, 2u * HEAD, P36X_HEADS, pos0, n_tok, 1e-6f) &&
         p36_gpu_rms_norm_rope_qwen_rows_tensor(v[KR], v[K], w->norm_k, hn, 0, HEAD, KV_HEADS, pos0, n_tok, 1e-6f) &&
         p36x_run(P36XK_KV_STORE, P36X_B(c->k, v[KR]), kv, 1u, n_tok, 1u) && p36x_run(P36XK_KV_STORE, P36X_B(c->v, v[V]), kv, 1u, n_tok, 1u);

    if ((pos0 + n_tok) / 4u <= P36X_TOP_K / 4u) {      /* every token reads everything: the attention of the main tree */
        ok = ok && p36_gpu_attn_decode_tensor(v[Y], v[Q], v[QG], c->k, c->v, NULL, NULL, 0, 0, false, pos0, n_tok, P36X_HEADS, KV_HEADS, HEAD,
                                              1u, 1u, P36X_KV_ROW_Q8, P36X_KV_ROW_Q8);
    } else {
        ok = ok && p36x_index_select(v[SEL], v[COUNT], v[IQ], c->index, pos0, n_tok);
        if (n_tok <= 4u) {
            const struct { uint32_t n_tok, heads, kv_heads, sel_row, pieces; float scale; uint32_t k_row, v_row; } push =
                { n_tok, P36X_HEADS, KV_HEADS, P36X_SEL_ROW, P36X_PIECES, 1.0f / 16.0f, P36X_KV_ROW_Q8, P36X_KV_ROW_Q8 };
            const uint32_t join[4] = { n_tok, P36X_HEADS, KV_HEADS, P36X_PIECES };
            ok = ok && p36x_scratch(&p36x_layer.part, 4u * P36X_HEADS * P36X_PIECES * (HEAD + 2u) * 4u) &&
                 p36x_run(P36XK_ATTN_SPLIT, P36X_B(v[Q], c->k, c->v, v[SEL], v[COUNT], p36x_layer.part), &push, P36X_PIECES, KV_HEADS, n_tok) &&
                 p36x_run(P36XK_ATTN_JOIN, P36X_B(p36x_layer.part, v[QG], v[Y]), join, P36X_HEADS, n_tok, 1u);
        } else {
            const struct { uint32_t n_tok, heads, kv_heads, head, sel_row; float scale; uint32_t k_row, v_row; } push =
                { n_tok, P36X_HEADS, KV_HEADS, HEAD, P36X_SEL_ROW, 1.0f / 16.0f, P36X_KV_ROW_Q8, P36X_KV_ROW_Q8 };
            ok = ok && p36x_run(P36XK_ATTN_ROWS, P36X_B(v[Q], c->k, c->v, v[SEL], v[COUNT], v[Y], v[QG]), &push, KV_HEADS, n_tok, 1u);
        }
    }
    ok = ok && p36x_to_f16(v[Y16], v[Y], (uint64_t)n_tok * P36X_INNER) && p36x_kquant(out, &w->out, v[Y16], n_tok, 1.0f);
    return p36x_done("attention", v, N, ok);
}

/* ---- experts ---- */

int p36x_qfn_ffn(p36_gpu_tensor *out, const p36x_vec *cur, const p36x_ffn *w, uint32_t n_tok) {
    enum { USED = 10, LOGITS = 0, SCALAR, SEL, WEIGHTS, MID, GATE, UP, SHARED, N };
    static const uint32_t floats[N] = { P36X_MAX_EXPERT, 1, USED, USED, P36X_SHARED, P36X_SHARED, P36X_SHARED, P36X_EMBD };
    p36_gpu_tensor *v[N];
    const uint32_t n_expert = w->experts ? w->experts->n_expert : 0u;
    if (!p36x_step("experts", n_expert >= USED && p36x_is(&w->router, P36X_BF16, P36X_EMBD, n_expert) && p36x_is(&w->gate, P36_VK_TENSOR_Q5_K, P36X_EMBD, P36X_SHARED) &&
                   p36x_is(&w->up, P36_VK_TENSOR_Q5_K, P36X_EMBD, P36X_SHARED) && p36x_is(&w->down, P36_VK_TENSOR_Q8_0, P36X_SHARED, P36X_EMBD) &&
                   p36x_is(&w->scale, P36_VK_TENSOR_F32, P36X_EMBD, 1u) && p36x_has(out, n_tok, P36X_EMBD) && p36x_has_vec(cur, n_tok, P36X_EMBD), n_tok)) return 0;
    int ok = p36x_take(v, floats, N, n_tok);
    if (n_tok == 1u) {
        const uint32_t push[2] = { P36X_EMBD, n_expert };
        ok = ok && p36x_run(P36XK_ROUTER_PAIR, P36X_B(p36x_w(&w->router), cur->f32, v[LOGITS], p36x_w(&w->scale), v[SCALAR], cur->f32), push, n_expert + 1u, 1u, 1u) &&
             p36x_dense_one(P36XK_DENSE_Q5_SWIGLU, v[MID], &w->gate, &w->up, cur->f16, P36X_SHARED, 1.0f, false);
    } else {
        ok = ok && p36x_product(v[LOGITS], &w->router, cur, n_tok) && p36x_product(v[SCALAR], &w->scale, cur, n_tok) &&
             p36x_kquant(v[GATE], &w->gate, cur->f16, n_tok, 1.0f) && p36x_kquant(v[UP], &w->up, cur->f16, n_tok, 1.0f) &&
             p36_gpu_swiglu_tensor(v[MID], v[GATE], v[UP], n_tok * P36X_SHARED, 0.0f, 1.0f);
    }
    const uint32_t topk[3] = { n_expert, USED, n_tok };
    ok = ok && p36x_run(P36XK_TOPK, P36X_B(v[LOGITS], v[SEL], v[WEIGHTS]), topk, n_tok, 1u, 1u) && p36x_q8(v[SHARED], &w->down, v[MID], n_tok) &&
         p36x_experts_run(out, w->experts, &w->rotation, v[SEL], v[WEIGHTS], cur->f32, n_tok, USED, v[SHARED], v[SCALAR]);
    return p36x_done("experts", v, N, ok);
}
