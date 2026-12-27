/* Model-free Qwen4 KV regression. Run the real session sync, reset and
 * reserve paths with byte-counting tensors. Cancel after the reservation,
 * before prefill would touch any weights or submit work to a GPU. */
#define p36_gpu_tensor_alloc_uninitialized kv_alloc
#define p36_gpu_tensor_free kv_free
#define p36_gpu_tensor_bytes kv_bytes
#define p36_gpu_tensor_fill_zero kv_zero
#define p36_gpu_tensor_copy kv_copy
#define p36_gpu_synchronize kv_sync
#define p36_gpu_trim_scratch kv_trim
#define p36_gpu_stream_expert_cache_reset_route_hotness kv_reset_routes
#include "../src/p36.c"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)
struct p36_gpu_tensor { uint64_t bytes; };
static uint64_t live, copied;
static int fail_alloc;
static bool fail_sync;

p36_gpu_tensor *kv_alloc(uint64_t bytes) {
    if (fail_alloc && --fail_alloc == 0) return NULL;
    p36_gpu_tensor *t = malloc(sizeof(*t));
    CHECK(t && bytes);
    t->bytes = bytes;
    live += bytes;
    return t;
}

void kv_free(p36_gpu_tensor *t) {
    if (t) live -= t->bytes;
    free(t);
}

uint64_t kv_bytes(const p36_gpu_tensor *t) { return t->bytes; }
int kv_zero(p36_gpu_tensor *t, uint64_t off, uint64_t n) { return off + n <= t->bytes; }
int kv_copy(p36_gpu_tensor *dst, uint64_t d, const p36_gpu_tensor *src, uint64_t s, uint64_t n) {
    CHECK(src != dst && s + n <= src->bytes && d + n <= dst->bytes);
    copied += n;
    return 1;
}
int kv_sync(void) { return !fail_sync; }
void kv_trim(void) {}
void kv_reset_routes(void) {}
static bool cancel(void *ud) { (void)ud; return true; }

static void seed(p36_vulkan_full_attn_cache *c, bool seal) {
    c->cap = P36_KV_INITIAL_CAP;
    c->type_k = seal ? P36_KV_CACHE_SEALKV4 : P36_KV_CACHE_Q8_0;
    c->type_v = seal ? P36_KV_CACHE_SEALKV2 : P36_KV_CACHE_Q4_0;
    c->k_row_bytes = 544;
    c->v_row_bytes = 288;
    c->ring = seal ? p36_sealkv_ring(1024) : 0;
    c->k = kv_alloc(seal ? p36_sealkv_bytes(c->type_k, c->ring, c->cap) : c->cap * c->k_row_bytes);
    c->v = kv_alloc(seal ? p36_sealkv_bytes(c->type_v, c->ring, c->cap) : c->cap * c->v_row_bytes);
}

static int start_new(p36_session *s, const p36_tokens *text, bool vision) {
    if (!vision) return p36_session_sync(s, text, NULL, 0);
    float pixel = 0;
    int ids[] = { 41, 42, 43, 44 };
    p36_tokens p = { .v = ids, .len = 4, .cap = 4 };
    p36_vision_span span = { .token_start = 1,
        .embedding = { .token_count = 1, .grid_width = 1, .grid_height = 1, .data = &pixel } };
    s->engine->vision_ready = true;
    s->engine->vocab.vision_start_id = 41;
    s->engine->vocab.image_pad_id = 42;
    s->engine->vocab.vision_end_id = 43;
    return p36_session_sync_vision(s, &p, &span, 1, NULL, 0);
}

static void exercise(bool mtp, bool seal, bool vision, int failure) {
    const uint32_t limit = 114688;
    p36_engine e = { .backend = P36_BACKEND_VULKAN, .variant = P36_VARIANT_QWEN4EXP };
    p36_vulkan_runtime rt = { .layer_hi = P36_N_LAYER, .mtp_enabled = mtp, .prefill_cap = 1024 };
    p36_session s = { .engine = &e, .runtime = &rt, .ctx_size = limit, .cancel = cancel };
    e.vocab.image_pad_id = -1;
    rt.hidden = kv_alloc(4);
    rt.next_hidden = kv_alloc(4);
    for (unsigned i = 3; i < P36_N_LAYER; i += 4) seed(&rt.full[i], seal);
    if (mtp) seed(&rt.mtp_full, false);
    const uint64_t initial = live;
    CHECK(p36_session_reserve_kv(&s, limit, 0));
    const uint64_t grown = live;
    CHECK(grown > initial && rt.full[3].cap == limit);
    if (!seal) CHECK(grown - initial == (uint64_t)(10 + mtp) * 832 * (limit - P36_KV_INITIAL_CAP));

    /* A reset for another large prompt should not shrink, then grow. */
    p36_tokens large = { .len = P36_KV_INITIAL_CAP / 2 + 1 };
    large.v = calloc(large.len, sizeof(*large.v));
    CHECK(large.v && p36_session_sync(&s, &large, NULL, 0) == P36_SESSION_SYNC_INTERRUPTED);
    CHECK(live == grown);
    p36_tokens_free(&large);

    int ids[] = { 17, 23, 42 };
    p36_tokens prompt = { .v = ids, .len = 3, .cap = 3 };
    p36_tokens_push(&s.checkpoint, ids[0]);
    s.checkpoint_valid = true;
    rt.q4_snap[0].valid = true;
    rt.q4_snap[0].gen = rt.q4_snap_gen;
    CHECK(p36_session_sync(&s, &prompt, NULL, 0) == P36_SESSION_SYNC_INTERRUPTED);
    CHECK(grown == live && rt.q4_snap_gen == rt.q4_snap[0].gen);

    /* A different prefix forces a reset. Fail K, V or the final wait. */
    ids[0]++;
    if (failure) {
        p36_gpu_tensor *k = rt.full[3].k, *v = rt.full[3].v;
        fail_alloc = failure == 3 ? 0 : failure;
        fail_sync = failure == 3;
        CHECK(start_new(&s, &prompt, vision) == P36_SESSION_SYNC_INTERRUPTED);
        fail_sync = false;
        CHECK(fail_alloc == 0 && live == grown && rt.full[3].cap == limit);
        CHECK(rt.full[3].k == k && rt.full[3].v == v);
    }
    copied = 0;
    CHECK(start_new(&s, &prompt, vision) == P36_SESSION_SYNC_INTERRUPTED);
    CHECK(rt.q4_snap_gen != rt.q4_snap[0].gen && live == initial);
    CHECK((copied != 0) == seal);
    for (unsigned i = 3; i < P36_N_LAYER; i += 4) CHECK(rt.full[i].cap == P36_KV_INITIAL_CAP);
    if (mtp) CHECK(rt.mtp_full.cap == P36_KV_INITIAL_CAP);

    /* A subsequent long prompt must grow again and copy the live prefix. */
    copied = 0;
    CHECK(p36_session_reserve_kv(&s, limit, 300));
    CHECK(live == grown && copied > 0);
    if (!seal) CHECK(copied == (uint64_t)(10 + mtp) * 300 * 832);
    for (unsigned i = 3; i < P36_N_LAYER; i += 4) {
        kv_free(rt.full[i].k);
        kv_free(rt.full[i].v);
    }
    kv_free(rt.mtp_full.k);
    kv_free(rt.mtp_full.v);
    kv_free(rt.hidden);
    kv_free(rt.next_hidden);
    free(s.vision_spans);
    p36_tokens_free(&s.checkpoint);
    CHECK(!live);
}

int main(void) {
    g_p36_shape = P36_SHAPE_QWEN4EXP;
    for (int mtp = 0; mtp <= 1; mtp++)
        for (int seal = 0; seal <= 1; seal++)
            for (int vis = 0; vis <= 1; vis++)
                for (int f = 0; f < 4; f++) exercise(mtp, seal, vis, f);
    puts("test_qwen4_kv_reclaim: ok");
    return 0;
}
