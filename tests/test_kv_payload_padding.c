/* Model-free checkpoint test. No device is opened. The production payload writer
 * sees a one-layer Qwen4 session with host-backed tensors. Every unused slot
 * contains a marker from a longer, earlier request. */
#include <assert.h>
#define p36_gpu_tensor_read padding_tensor_read
#define p36_gpu_tensor_write padding_tensor_write
#define p36_gpu_tensor_bytes padding_tensor_bytes
#include "../src/p36.c"

struct p36_gpu_tensor {
    unsigned char *data;
    size_t bytes;
};

int p36_gpu_tensor_read(const p36_gpu_tensor *t, uint64_t off, void *data, uint64_t n) {
    if (!t || off > t->bytes || n > t->bytes - off) return 0;
    memcpy(data, t->data + off, n);
    return 1;
}

int p36_gpu_tensor_write(p36_gpu_tensor *t, uint64_t off, const void *data, uint64_t n) {
    if (!t || off > t->bytes || n > t->bytes - off) return 0;
    memcpy(t->data + off, data, n);
    return 1;
}

uint64_t p36_gpu_tensor_bytes(const p36_gpu_tensor *t) {
    return t ? t->bytes : 0;
}

static p36_gpu_tensor filled(size_t n, unsigned char value) {
    p36_gpu_tensor t = {malloc(n), n};
    assert(t.data);
    memset(t.data, value, n);
    return t;
}

static bool check_span(const unsigned char *out, const p36_gpu_tensor *t,
                       size_t start, size_t live, size_t total) {
    assert(live <= total && start + total <= t->bytes);
    if (memcmp(out + start, t->data + start, live)) return false;
    for (size_t i = live; i < total; i++)
        if (out[start + i] != 0) return false;
    return true;
}

static int run_case(uint32_t rows, uint32_t cap) {
    p36_engine e = {.backend = P36_BACKEND_VULKAN, .variant = P36_VARIANT_QWEN4EXP,
                    .cache_type_k = P36_KV_CACHE_SEALKV4, .cache_type_v = P36_KV_CACHE_SEALKV2};
    p36_vulkan_runtime rt = {.layer_hi = 1};
    p36_session s = {.engine = &e, .runtime = &rt, .ctx_size = 16384, .checkpoint_valid = true};
    s.checkpoint.len = s.checkpoint.cap = (int)rows;
    s.checkpoint.v = calloc(rows, sizeof(int));
    assert(s.checkpoint.v);
    const uint32_t ring = p36_sealkv_ring(cap);
    const size_t block_off = 4ull * p36_sealkv_blk_off(ring);
    const size_t written = 4ull * P36_SEALKV_HDR_WORDS + 1024ull * rows;
    const size_t live_ring = written < block_off ? written : block_off;
    const uint32_t bound = p36_sealkv_bound(rows);
    p36_kv_cache_type types[2] = {e.cache_type_k, e.cache_type_v};
    p36_gpu_tensor kv[2];
    for (int i = 0; i < 2; i++) {
        kv[i] = filled(p36_sealkv_bytes(types[i], ring, rows), 0xab);
        memset(kv[i].data, 0x51 + i, live_ring);
        memset(kv[i].data + block_off, 0x61 + i, p36_sealkv_bytes(types[i], ring, bound) - block_off);
    }
    rt.full[0] = (p36_vulkan_full_attn_cache){
        .type_k = types[0], .type_v = types[1], .k = kv, .v = kv + 1, .cap = rows, .ring = ring
    };
    p36_gpu_tensor logits = filled(P36_N_VOCAB * sizeof(float), 0x19);
    p36_gpu_tensor h = filled(P36_N_EMBD * sizeof(float), 0x29);
    rt.logits = &logits;
    rt.q4_ple_state = rt.q4_last_h = rt.last_h = &h;
    rt.qsa_max_blocks = (rows + 3u) / 4u;
    p36_gpu_tensor q8 = filled(rt.qsa_max_blocks * 128u, 0xab);
    p36_gpu_tensor sc = filled(rt.qsa_max_blocks * sizeof(float), 0xab);
    p36_gpu_tensor tail = filled(4u * 128u * sizeof(float), 0x39);
    memset(q8.data, 0x71, (rows / 4u) * 128u);
    memset(sc.data, 0x72, (rows / 4u) * sizeof(float));
    rt.qsa_kpool_q8[0] = &q8;
    rt.qsa_kpool_sc[0] = &sc;
    rt.qsa_kraw_tail[0] = &tail;

    char *buf = NULL;
    size_t bytes = 0;
    FILE *fp = open_memstream(&buf, &bytes);
    assert(fp);
    char err[160] = {0};
    assert(p36_session_save_payload_body(&s, fp, err, sizeof(err)) == 0);
    assert(fclose(fp) == 0);
    assert(bytes == p36_session_payload_bytes_body(&s));

    const unsigned char *at = (unsigned char *)buf +
        (P36_PAYLOAD_U32_FIELDS_TYPED_KV + rows + 2u) * sizeof(uint32_t) + logits.bytes;
    bool seal_ok = true;
    for (int i = 0; i < 2; i++) {
        seal_ok &= check_span(at, &kv[i], 0, live_ring, block_off);
        const size_t end = p36_sealkv_bytes(types[i], ring, bound);
        seal_ok &= check_span(at, &kv[i], block_off, end - block_off, kv[i].bytes - block_off);
        at += kv[i].bytes;
    }
    at += 3u * sizeof(uint32_t) + 3u * h.bytes;
    assert(at + q8.bytes + sc.bytes + tail.bytes == (unsigned char *)buf + bytes);
    const bool qsa_ok = check_span(at, &q8, 0, (rows / 4u) * 128u, q8.bytes) &&
        check_span(at + q8.bytes, &sc, 0, (rows / 4u) * sizeof(float), sc.bytes) &&
        !memcmp(at + q8.bytes + sc.bytes, tail.data, tail.bytes);
    if (!seal_ok || !qsa_ok)
        fprintf(stderr, "rows=%u cap=%u SealKV=%s QSA=%s\n", rows, cap,
                seal_ok ? "ok" : "failed", qsa_ok ? "ok" : "failed");

    free(buf);
    free(s.checkpoint.v);
    free(kv[0].data);
    free(kv[1].data);
    free(logits.data);
    free(h.data);
    free(q8.data);
    free(sc.data);
    free(tail.data);
    return !seal_ok || !qsa_ok;
}

int main(void) {
    g_p36_shape = P36_SHAPE_QWEN4EXP;
    g_p36_shape.n_layer = g_p36_shape.full_attention_interval = 1;
    const uint32_t rows[] = {1, 127, 128, 129, 383, 384, 399, 400, 401, 1024, 1025,
                             1026, 1027, 1439, 1440, 1441, 2049, 8200};
    int failures = 0;
    for (size_t i = 0; i < sizeof(rows) / sizeof(*rows); i++) {
        failures += run_case(rows[i], 16);
        failures += run_case(rows[i], 1024);
    }
    printf("KV payload padding: %d failures\n", failures);
    return failures != 0;
}
