/* Part of src/p36_vulkan.c, only with make P36_EXPERIMENTAL_POOL=1: the routed experts of p36_qfn_experts.h.
 * The kernels read only the repacked layout, and there is one kernel pair for each size of a step. A file, a size or a GPU that they do
 * not fit is refused: there is no slow path behind them. */

#include "exp/qfn/p36_qfn_experts.h"
#include "exp/qfn/p36_trellis.h"

enum { P36X_IN = 2560, P36X_MID = 640, P36X_OUT = 2560, P36X_MAX_EXPERT = 512, P36X_MAX_USED = 16, P36X_MAX_SLOT = 16384,
       P36X_SMALL_STEP = 16 /* tokens. Up to here a row reads its weights itself, above the rows of one expert share them. */ };

static struct {
    bool ready;
    p36_vk_kernel hadamard, tiles, x16;
    p36_vk_kernel gate_up_h32, gate_up_rows, down_dec, down_rows;
    p36_gpu_tensor *mid, *part;        /* scratch that stays: a step needs the same sizes as the one before */
} p36x_qfn;

/* main lets the driver choose the subgroup size. This kernel is wrong with any other than 32. */
static bool p36x_vk_wave32(const char *path) { return strstr(path, "moe_gate_up_tqk6_rp_decode_h32.spv") != NULL || p36x_layer_wave32(path); }

static void p36x_vk_cleanup_unlocked(void) {
    p36_vk_kernel *k[] = { &p36x_qfn.hadamard, &p36x_qfn.tiles, &p36x_qfn.x16, &p36x_qfn.gate_up_h32, &p36x_qfn.gate_up_rows,
                           &p36x_qfn.down_dec, &p36x_qfn.down_rows };
    p36x_layer_cleanup_unlocked();
    if (!p36x_qfn.ready) return;
    for (size_t i = 0; i < sizeof(k) / sizeof(*k); i++) p36_vk_kernel_destroy(k[i]);
    p36_vk_tensor_free_unlocked(p36x_qfn.mid);
    p36_vk_tensor_free_unlocked(p36x_qfn.part);
    memset(&p36x_qfn, 0, sizeof(p36x_qfn));
}

static int p36x_refused(const char *why) {
    fprintf(stderr, "p36: Gyro experts: %s\n", why);
    return 0;
}

static int p36x_qfn_init(void) {
    if (!p36_gpu_init()) return p36x_refused("no Vulkan device");
    if (p36_cu_on()) return p36x_refused("only with Vulkan");
    if (!p36_vk.have_f16 || !p36_vk.subgroup_size_control || p36_vk.props.limits.maxComputeWorkGroupInvocations < 512u)
        return p36x_refused("the GPU needs fp16, 16-bit storage, a selectable subgroup size of 32 and workgroups of 512");
    pthread_mutex_lock(&p36_vk_mu);
    if (!p36x_qfn.ready) {
        p36x_qfn.hadamard     = P36_VK_KERNEL("vulkan/exp/hadamard_f32.spv", 3, 12, 1u << 2);
        p36x_qfn.tiles        = P36_VK_KERNEL("vulkan/exp/moe_tiles_512.spv", 2, 12, 1u << 1);
        p36x_qfn.x16          = P36_VK_KERNEL("vulkan/exp/pf_x16.spv", 2, 4, 1u << 1);
        p36x_qfn.gate_up_h32  = P36_VK_KERNEL("vulkan/exp/moe_gate_up_tqk6_rp_decode_h32.spv", 5, 12, 1u << 4);
        p36x_qfn.gate_up_rows = P36_VK_KERNEL("vulkan/exp/qfn_pf_expert_rows_gate_up.spv", 5, 4, 1u << 4);
        p36x_qfn.down_dec     = P36_VK_KERNEL("vulkan/exp/moe_down_tqk7_rp_decode.spv", 5, 8, 1u << 3);
        p36x_qfn.down_rows    = P36_VK_KERNEL("vulkan/exp/qfn_pf_expert_rows_down.spv", 5, 4, 1u << 4);
        p36x_qfn.ready = true;
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return 1;
}

/* ---- load ---- */

typedef struct {
    const p36x_experts_file *f;
    uint8_t *gate_up, *down;
} p36x_repack_job;

/* Each tile is put together in normal memory and copied once: the memory of the GPU is write-combined. */
static void p36x_repack_rows(void *ctx, uint64_t e0, uint64_t e1) {
    enum { NB = P36X_IN / 128, GU = NB * 3328, DN = 9984, GU_FILE = 64 * NB * P36X_TQK6_BYTES, DN_FILE = 64 * (P36X_MID / 128) * P36X_TQK7_BYTES };
    const p36x_repack_job *j = ctx;
    uint8_t one[GU];
    for (uint64_t t = e0 * (P36X_MID / 64u); t < e1 * (P36X_MID / 64u); t++) {
        p36x_repack_gate_up(one, j->f->gate + t * GU_FILE, j->f->up + t * GU_FILE, 64u, NB);
        memcpy(j->gate_up + t * GU, one, GU);
    }
    for (uint64_t t = e0 * (P36X_OUT / 64u); t < e1 * (P36X_OUT / 64u); t++) {
        p36x_repack_down(one, j->f->down + t * DN_FILE, 64u);
        memcpy(j->down + t * DN, one, DN);
    }
}

int p36x_experts_load(p36x_experts *e, const p36x_experts_file *f) {
    memset(e, 0, sizeof(*e));
    if (!f->gate || !f->up || !f->down) return p36x_refused("weights are missing");
    if (f->gate_type != P36X_TENSOR_TQK6 || f->up_type != P36X_TENSOR_TQK6 || f->down_type != P36X_TENSOR_TQK7)
        return p36x_refused("gate and up must be TQK6, and down TQK7");
    if (f->in_dim != P36X_IN || f->mid_dim != P36X_MID || f->out_dim != P36X_OUT || !f->n_expert || f->n_expert > P36X_MAX_EXPERT)
        return p36x_refused("the size must be 2560, 640, 2560, with 1 to 512 experts");
    if (!p36x_qfn_init()) return 0;
    const uint64_t gu = f->n_expert * p36x_repack_gate_up_bytes(P36X_MID, P36X_IN / 128u), dn = f->n_expert * p36x_repack_down_bytes(P36X_OUT);
    if (gu > p36_vk.props.limits.maxStorageBufferRange) return p36x_refused("the weights of a layer do not fit one buffer of this GPU");
    pthread_mutex_lock(&p36_vk_mu);
    e->gate_up = p36_vk_tensor_alloc_kind_unlocked(gu, true, false);
    e->down = p36_vk_tensor_alloc_kind_unlocked(dn, true, false);
    pthread_mutex_unlock(&p36_vk_mu);
    e->n_expert = f->n_expert;
    if (!e->gate_up || !e->down) {
        p36x_experts_free(e);
        return p36x_refused("out of memory");
    }
    p36x_repack_job j = { f, e->gate_up->data, e->down->data };
    p36_gpu_parallel_for_rows(f->n_expert, 2, p36x_repack_rows, &j);
    e->gate_up->weight_only = e->down->weight_only = true;
    return 1;
}

void p36x_experts_free(p36x_experts *e) {
    if (e->gate_up || e->down) p36_gpu_synchronize();      /* a step in flight can still read them */
    p36_gpu_tensor_free(e->gate_up);
    p36_gpu_tensor_free(e->down);
    memset(e, 0, sizeof(*e));
}

/* ---- run ---- */

static bool p36x_scratch(p36_gpu_tensor **t, uint64_t bytes) {
    if (*t && (*t)->bytes >= bytes) return true;
    p36_gpu_tensor_free(*t);
    *t = p36_gpu_tensor_alloc_scratch(bytes);
    return *t != NULL;
}

static int p36x_hadamard_unlocked(p36_gpu_tensor *dst, const p36_gpu_tensor *src, const p36_gpu_tensor *signs, uint32_t at,
                                  uint32_t width, uint32_t rows) {
    const struct { uint32_t width, sign_offset; float scale; } push = { width, at, 0.08838834764831845f };   /* 1 / sqrt(128) */
    const p36_gpu_tensor *b[3] = { src, signs, dst };
    return p36_vk_run_unlocked("hadamard_f32", &p36x_qfn.hadamard, b, &push, sizeof(push), width / 128u, rows, 1u);
}

/* One matrix pair of a step. x: n_x floats. sched: the experts of each row, or the tile list. count: rows, or tiles. x16: room for x as fp16. */
static int p36x_matrix_unlocked(bool down, const p36_gpu_tensor *bank, const p36_gpu_tensor *x, uint64_t n_x, p36_gpu_tensor *x16,
                                const p36_gpu_tensor *sched, uint32_t count, uint32_t n_tok, uint32_t n_used, p36_gpu_tensor *y) {
    if (n_tok <= P36X_SMALL_STEP) {
        const uint32_t gu_push[3] = { P36X_MID, P36X_IN / 128u, n_used }, dn_push[2] = { P36X_OUT, P36X_MID };
        const p36_gpu_tensor *gb[5] = { bank, bank, x, sched, y }, *db[5] = { bank, x, sched, y, bank };
        if (down) return p36_vk_run_unlocked("moe_tqk7_down_decode", &p36x_qfn.down_dec, db, dn_push, sizeof(dn_push), P36X_OUT / 128u, count, 1u);
        return p36_vk_run_unlocked("moe_tqk6_gate_up_h32", &p36x_qfn.gate_up_h32, gb, gu_push, sizeof(gu_push), P36X_MID / 32u, count, 1u);
    }
    const uint32_t n4 = (uint32_t)(n_x / 4u);
    const p36_gpu_tensor *cb[2] = { x, x16 }, *b[5] = { bank, bank, x16, sched, y };
    return p36_vk_run_unlocked("qfn_pf_x16", &p36x_qfn.x16, cb, &n4, sizeof(n4), (n4 + 511u) / 512u, 1u, 1u) &&
           p36_vk_run_unlocked(down ? "qfn_pf_rows_down" : "qfn_pf_rows_gate_up", down ? &p36x_qfn.down_rows : &p36x_qfn.gate_up_rows,
                               b, &n_used, sizeof(n_used), down ? P36X_OUT / 256u : P36X_MID / 128u, count, 1u);
}

/* shared, scalar: output of a shared expert that is added with the factor sigmoid(scalar), or NULL */
static int p36x_experts_run(p36_gpu_tensor *out, const p36x_experts *e, const p36x_rotation *rot, const p36_gpu_tensor *selected,
                            const p36_gpu_tensor *weights, const p36_gpu_tensor *x, uint32_t n_tok, uint32_t n_used,
                            const p36_gpu_tensor *shared, const p36_gpu_tensor *scalar) {
    const uint64_t n_slot = (uint64_t)n_tok * n_used, io = (uint64_t)n_tok * P36X_IN * sizeof(float);
    if (!e || !e->gate_up || !e->down || !p36x_qfn.ready) return p36x_refused("no weights are loaded");
    if (!rot || !rot->signs || !p36_gpu_tensor_range_ok(rot->signs, (uint64_t)rot->in * 4u, P36X_IN * 4u) ||
        !p36_gpu_tensor_range_ok(rot->signs, (uint64_t)rot->mid * 4u, P36X_MID * 4u))
        return p36x_refused("the signs of the rotation are missing");
    if (!n_tok || !n_used || n_used > P36X_MAX_USED || n_slot > P36X_MAX_SLOT) return p36x_refused("a step has 1 to 16384 rows, 1 to 16 per token");
    if (!p36_gpu_tensor_range_ok(out, 0, io) || !p36_gpu_tensor_range_ok(x, 0, io) ||
        !p36_gpu_tensor_range_ok(selected, 0, n_slot * 4u) || !p36_gpu_tensor_range_ok(weights, 0, n_slot * 4u))
        return p36x_refused("a buffer of the step is too small");

    const bool tiled = n_tok > P36X_SMALL_STEP;
    const uint32_t pair_tile = 32u, slots = (uint32_t)n_slot;
    const uint32_t count = tiled ? p36_vk_moe_tile_bound(slots, e->n_expert, pair_tile) : slots;
    const uint64_t mid_bytes = n_slot * P36X_MID * sizeof(float);
    const p36_gpu_tensor *sched = selected;
    p36_gpu_tensor *tiles = NULL, *in16 = NULL, *mid16 = NULL, *xr = p36_gpu_tensor_alloc_scratch(io);
    int ok = 0;
    if (!xr || !p36x_scratch(&p36x_qfn.mid, mid_bytes + (tiled ? mid_bytes / 2u : 0u)) ||
        !p36x_scratch(&p36x_qfn.part, n_slot * P36X_OUT * sizeof(float))) goto done;
    if (tiled && !(sched = tiles = p36_gpu_tensor_alloc_scratch((uint64_t)count * (1u + pair_tile) * 4u))) goto done;
    /* fp16 copies: of x in the front of part, which is empty until down writes it, and of mid behind mid */
    if (tiled && (!(in16 = p36_gpu_tensor_view(p36x_qfn.part, 0, io / 2u)) ||
                  !(mid16 = p36_gpu_tensor_view(p36x_qfn.mid, mid_bytes, mid_bytes / 2u)))) goto done;

    pthread_mutex_lock(&p36_vk_mu);
    ok = p36x_hadamard_unlocked(xr, x, rot->signs, rot->in, P36X_IN, n_tok);
    if (ok && tiled) {
        const uint32_t push[3] = { slots, pair_tile, count };
        const p36_gpu_tensor *b[2] = { selected, tiles };
        ok = p36_vk_run_unlocked("moe_tiles", &p36x_qfn.tiles, b, push, sizeof(push), 1u, 1u, 1u);
    }
    ok = ok && p36x_matrix_unlocked(false, e->gate_up, xr, (uint64_t)n_tok * P36X_IN, in16, sched, count, n_tok, n_used, p36x_qfn.mid);
    ok = ok && p36x_hadamard_unlocked(p36x_qfn.mid, p36x_qfn.mid, rot->signs, rot->mid, P36X_MID, slots);
    ok = ok && p36x_matrix_unlocked(true, e->down, p36x_qfn.mid, n_slot * P36X_MID, mid16, sched, count, n_tok, n_used, p36x_qfn.part);
    if (ok) {      /* the kernels of main: 64 lanes for the small steps, 256 for the others */
        const uint32_t push[2] = { P36X_OUT, n_used };
        const p36_gpu_tensor *b[5] = { p36x_qfn.part, weights, out, shared, scalar };
        ok = p36_vk_run_unlocked("moe_reduce", tiled ? &p36_vk.moe_reduce : shared ? &p36_vk.moe_down_route_reduce_tail : &p36_vk.moe_down_route_reduce,
                                 b, push, sizeof(push), P36X_OUT / (tiled ? 256u : 64u), n_tok, 1u);
    }
    pthread_mutex_unlock(&p36_vk_mu);
    if (ok && tiled && shared) ok = p36_gpu_ffn_tail_tensor(out, shared, scalar, P36X_OUT, n_tok);
done:
    p36_gpu_tensor_free(in16);
    p36_gpu_tensor_free(mid16);
    p36_gpu_tensor_free(tiles);
    p36_gpu_tensor_free(xr);
    return ok ? 1 : p36x_refused("a step failed");
}

int p36x_experts_ffn(p36_gpu_tensor *out, const p36x_experts *e, const p36x_rotation *rot, const p36_gpu_tensor *selected,
                     const p36_gpu_tensor *weights, const p36_gpu_tensor *x, uint32_t n_tok, uint32_t n_used) {
    return p36x_experts_run(out, e, rot, selected, weights, x, n_tok, n_used, NULL, NULL);
}
