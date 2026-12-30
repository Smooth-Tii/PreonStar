/* A Qwen4 GGUF with the draft head inside: block 40 with 30 tensors. The loader accepts it and does not load that block.
 * It also converts an F16 ple_conv1d to BF16, and refuses a value that would be rounded.
 * The converted tensor stays in host memory when the prewarm drops the pages of the file.
 * The files are made up here: a full header, small tensors. No model and no GPU. */
#include <sys/wait.h>

#include "../src/p36.c"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

#define CONV 8192u   /* values of the conv, more than one page */

static char path[] = "/tmp/p36-qwen4-mtp-XXXXXX";
static FILE *out;

static void u32(uint32_t v) { CHECK(fwrite(&v, sizeof(v), 1, out) == 1); }
static void u64(uint64_t v) { CHECK(fwrite(&v, sizeof(v), 1, out) == 1); }
static void str(const char *s) { u64(strlen(s)); CHECK(fputs(s, out) >= 0); }
static void kv_str(const char *k, const char *v) { str(k); u32(GGUF_VALUE_STRING); str(v); }
static void kv_f32(const char *k, float v) { str(k); u32(GGUF_VALUE_FLOAT32); CHECK(fwrite(&v, sizeof(v), 1, out) == 1); }

static void tensor(const char *name, uint32_t type, uint64_t n, uint64_t off) { str(name); u32(1); u64(n); u32(type); u64(off); }

/* 881 tensors in 40 blocks and outside of them, then `head` more in block 40. */
static void write_model(uint32_t head, bool announced, uint32_t conv) {
    const struct { const char *key; uint32_t v; } ints[] = {
        { "block_count", announced ? 41 : 40 }, { "nextn_predict_layers", announced }, { "context_length", 1048576 },
        { "embedding_length", 2048 }, { "attention.head_count", 16 }, { "attention.head_count_kv", 2 },
        { "attention.key_length", 256 }, { "attention.value_length", 256 }, { "rope.dimension_count", 64 },
        { "expert_count", 256 }, { "expert_used_count", 8 }, { "expert_feed_forward_length", 512 },
        { "expert_shared_feed_forward_length", 512 }, { "ssm.conv_kernel", 4 }, { "ssm.state_size", 128 },
        { "ssm.group_count", 16 }, { "ssm.time_step_rank", 32 }, { "ssm.inner_size", 4096 }, { "full_attention_interval", 4 },
    };
    const uint32_t n_int = sizeof(ints) / sizeof(ints[0]), sections[4] = { 11, 11, 10, 0 };
    char name[96];
    CHECK((out = fopen(path, "wb")) != NULL);
    CHECK(fputs("GGUF", out) >= 0);
    u32(3); u64(881 + head); u64(n_int + 6);
    kv_str("general.architecture", "qwen4exp");
    kv_str("tokenizer.ggml.model", "gpt2");
    kv_str("tokenizer.ggml.pre", "qwen35");
    kv_f32("qwen4exp.rope.freq_base", 10000000.0f);
    kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    str("qwen4exp.rope.dimension_sections"); u32(GGUF_VALUE_ARRAY); u32(GGUF_VALUE_UINT32); u64(4);
    for (int i = 0; i < 4; i++) u32(sections[i]);
    for (uint32_t i = 0; i < n_int; i++) {
        snprintf(name, sizeof(name), "qwen4exp.%s", ints[i].key);
        str(name); u32(GGUF_VALUE_UINT32); u32(ints[i].v);
    }
    tensor("blk.1.ple_conv1d.weight", P36_TENSOR_F16, CONV, 32);
    for (uint32_t i = 0; i < 880; i++) { snprintf(name, sizeof(name), "blk.%u.t%u.weight", i % 40, i / 40); tensor(name, P36_TENSOR_F32, 1, 0); }
    for (uint32_t i = 0; i < head; i++) { snprintf(name, sizeof(name), "blk.40.t%u.weight", i); tensor(name, P36_TENSOR_F32, 1, 0); }
    while (ftell(out) % 32) CHECK(fputc(0, out) == 0);
    for (int i = 0; i < 8; i++) u32(0);
    for (uint32_t i = 0; i < CONV / 2; i++) u32(conv);
    CHECK(fflush(out) == 0 && ftruncate(fileno(out), 4 << 20) == 0);   /* the loader reserves room by file size */
    CHECK(fclose(out) == 0);
}

/* The loader exits when it refuses a file, so it runs in a child. */
static bool accepted(uint32_t head, bool announced, uint32_t conv) {
    int status = 0;
    write_model(head, announced, conv);
    const pid_t pid = fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        static p36_engine e;
        model_open(&e.model, path, false);
        config_validate_model(&e.model);
        const p36_tensor *conv = model_find_tensor(&e.model, "blk.1.ple_conv1d.weight");
        const uint16_t *v = (const uint16_t *)(const void *)(e.model.map + conv->abs_offset);
        CHECK(conv->type == P36_TENSOR_BF16 && conv->bytes == CONV * 2);
        p36_prewarm_drop_tensor(&e.model, conv);
        for (uint32_t i = 0; i < CONV; i += 2) CHECK(v[i] == 0xBEA3 && v[i + 1] == 0x3380);
        for (uint64_t i = 0; i < e.model.n_tensors; i++) {
            const p36_tensor *t = &e.model.tensors[i];
            CHECK(p36_vulkan_prewarm_skip_tensor(&e, t) == (t->name.len > 7 && !memcmp(t->name.ptr, "blk.40.", 7)));
        }
        _exit(0);
    }
    CHECK(waitpid(pid, &status, 0) == pid && WIFEXITED(status));
    return WEXITSTATUS(status) == 0;
}

int main(void) {
    const int fd = mkstemp(path);
    CHECK(fd >= 0 && close(fd) == 0);
    const uint32_t exact = 0x0001B518u, rounded = 0x3C01B518u;   /* two F16: -0.318359375, then 2^-24 or 1 + 2^-10 */
    const bool plain = accepted(0, false, exact), inner = accepted(30, true, exact);
    const bool short_head = accepted(20, true, exact), unannounced = accepted(30, false, exact);
    const bool inexact = accepted(0, false, rounded);
    unlink(path);
    CHECK(plain);
    CHECK(inner);
    CHECK(!short_head);
    CHECK(!unannounced);
    CHECK(!inexact);
    printf("test_qwen4_gguf_mtp: ok\n");
    return 0;
}
