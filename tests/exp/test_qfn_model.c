/* The file of a QFN model without a GPU and without the model: header, list of tensors, which board loads what, refusals, and the reader
 * of the n-gram table. The files are made up here: a full header, and holes in place of the weights.
 * --gpu: only the marks of a chat, on a GPU. No model either. */
#include <sys/wait.h>

#include "../../src/p36.c"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

enum { ROWS = 50, TABLE_ROWS = ROWS * QFN_HEADS, ROW_BYTES = QFN_ROW / 32 * 18 };

static char path[] = "/tmp/p36-qfn-model-XXXXXX", table_path[] = "/tmp/p36-qfn-table-XXXXXX";
static FILE *out;

static void u32(uint32_t v) { CHECK(fwrite(&v, sizeof(v), 1, out) == 1); }
static void u64(uint64_t v) { CHECK(fwrite(&v, sizeof(v), 1, out) == 1); }
static void str(const char *s) { u64(strlen(s)); CHECK(fputs(s, out) >= 0); }
static void kv_str(const char *k, const char *v) { str(k); u32(GGUF_VALUE_STRING); str(v); }
static void kv_u32(const char *k, uint32_t v) { str(k); u32(GGUF_VALUE_UINT32); u32(v); }
static void kv_f32(const char *k, float v) { str(k); u32(GGUF_VALUE_FLOAT32); CHECK(fwrite(&v, sizeof(v), 1, out) == 1); }
static void kv_array(const char *k, uint32_t type, uint64_t n) { str(k); u32(GGUF_VALUE_ARRAY); u32(type); u64(n); }

/* ---- a model file ---- */

typedef enum { GOOD, LAYERS_3, TWO_PARTS, EXPERTS_256, OTHER_INDEX, NO_ROTATION, OTHER_ROTATION, ROTATE_LESS, WRONG_TYPE, WRONG_SIZE, NAME_GONE, N_FAULT } fault;
static uint64_t at, n_tensor;
static bool dry;

static void tensor(const char *name, uint32_t type, uint64_t a, uint64_t b, uint64_t c) {
    uint32_t block = 1, bytes = 0;
    switch (type) {
    case P36_TENSOR_F32: bytes = 4; break;
    case P36_TENSOR_F16: case P36_TENSOR_BF16: bytes = 2; break;
    case P36_TENSOR_Q8_0: block = 32; bytes = 34; break;
    case P36_TENSOR_IQ4_NL: block = 32; bytes = 18; break;
    case P36_TENSOR_Q5_K: block = 256; bytes = 176; break;
    case P36_TENSOR_Q6_K: block = 256; bytes = 210; break;
    case P36X_TENSOR_TQK6: block = 128; bytes = 26; break;
    case P36X_TENSOR_TQK7: block = 128; bytes = 30; break;
    }
    CHECK(bytes);
    n_tensor++;
    if (!dry) {
        str(name); u32(c ? 3 : b ? 2 : 1); u64(a);
        if (b) u64(b);
        if (c) u64(c);
        u32(type); u64(at);
    }
    at += (a * (b ? b : 1) * (c ? c : 1) / block * bytes + 31u) / 32u * 32u;
}

static void tensors(uint32_t layers, fault f, bool table) {
    char name[96];
    at = n_tensor = 0;
    tensor("token_embd.weight", P36_TENSOR_Q6_K, P36X_EMBD, 248320, 0);
    tensor("output.weight", P36_TENSOR_Q6_K, P36X_EMBD, 248320, 0);
    if (table) tensor("per_layer_token_embd.weight", P36_TENSOR_IQ4_NL, QFN_ROW, TABLE_ROWS, 0);
    for (uint32_t il = 0; il < layers; il++) for (int k = 0; k < 3; k++) {
        snprintf(name, sizeof(name), "blk.%u.ffn_%s_exps.weight", il, k == 0 ? "gate" : k == 1 ? "up" : "down");
        tensor(name, k == 2 ? P36X_TENSOR_TQK7 : P36X_TENSOR_TQK6, k == 2 ? P36X_SHARED : P36X_EMBD, k == 2 ? P36X_EMBD : P36X_SHARED, QFN_EXPERTS);
    }
    for (size_t i = 0; i < sizeof(qfn_tensors) / sizeof(qfn_tensors[0]); i++) {
        const qfn_tensor *x = &qfn_tensors[i];
        for (uint32_t il = 0; il < (x->where == IN_FILE ? 1u : layers); il++) {
            if ((x->where == IN_NGRAM && il != 1u) || (x->where == IN_DELTA && il % 4u == 3u) || (x->where == IN_ATTENTION && il % 4u != 3u)) continue;
            if (x->where == IN_FILE) snprintf(name, sizeof(name), "%s", x->name); else snprintf(name, sizeof(name), "blk.%u.%s", il, x->name);
            const bool hit = il == 2u && !strcmp(x->name, "attn_qkv.weight");
            if (hit && f == NAME_GONE) strcpy(name, "blk.2.attn_other.weight");
            tensor(name, hit && f == WRONG_TYPE ? P36_TENSOR_Q6_K : x->type, x->in, x->out > 1u ? x->out + (hit && f == WRONG_SIZE ? 256u : 0u) : 0u, 0);
        }
    }
}

static void write_model(uint32_t layers, fault f, bool table) {
    const struct { const char *key; uint32_t v; } ints[] = {
        { "block_count", layers }, { "context_length", 262144 }, { "embedding_length", 2560 }, { "attention.head_count", 24 },
        { "attention.head_count_kv", 2 }, { "attention.key_length", 256 }, { "attention.value_length", 256 }, { "rope.dimension_count", 64 },
        { "expert_count", f == EXPERTS_256 ? 256 : 512 }, { "expert_used_count", 10 }, { "expert_feed_forward_length", 640 },
        { "expert_shared_feed_forward_length", 640 }, { "ssm.conv_kernel", 4 }, { "ssm.state_size", 128 }, { "ssm.group_count", 16 },
        { "ssm.time_step_rank", 48 }, { "ssm.inner_size", 6144 }, { "full_attention_interval", 4 }, { "hyper_connection.count", 4 },
        { "hyper_connection.low_rank", 320 }, { "attention.indexer.head_count", 4 }, { "attention.indexer.key_length", 128 },
        { "attention.indexer.top_k", f == OTHER_INDEX ? 1024 : 2048 }, { "ple.ngram_size", 3 }, { "ple.heads_per_ngram", 8 },
        { "ple.conv_kernel", 4 }, { "ple.eos_token_id", 248044 }, { "embedding_length_per_layer_input", 160 },
    };
    const uint32_t n_int = sizeof(ints) / sizeof(ints[0]), sections[4] = { 11, 11, 10, 0 }, widths[2] = { 640, 2560 };
    static const char *const part[3] = { "gate", "up", "down" };
    char name[96];
    dry = true;
    tensors(layers, f, table);
    dry = false;
    CHECK((out = fopen(path, "wb")) != NULL);
    CHECK(fputs("GGUF", out) >= 0);
    u32(3); u64(n_tensor); u64(n_int + 11u + (f == TWO_PARTS) + (f == NO_ROTATION ? 0u : 8u));
    kv_str("general.architecture", "qwen4exp");
    kv_str("tokenizer.ggml.model", "gpt2");
    kv_str("tokenizer.ggml.pre", "qwen35");
    kv_u32("agention.trellis.state_bits", 15);
    kv_f32("qwen4exp.rope.freq_base", 10000000.0f);
    kv_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    kv_array("qwen4exp.rope.dimension_sections", GGUF_VALUE_INT32, 4); for (int i = 0; i < 4; i++) u32(sections[i]);
    kv_array("qwen4exp.ple.layers", GGUF_VALUE_INT32, 1); u32(1);
    kv_array("qwen4exp.ple.layer_multipliers", GGUF_VALUE_UINT64, 3); u64(23703573157769u); u64(20109073645365u); u64(8052911324071u);
    kv_array("qwen4exp.ple.head_offsets", GGUF_VALUE_UINT64, 16); for (uint32_t i = 0; i < 16; i++) u64(i * ROWS);
    kv_array("qwen4exp.ple.head_vocab_sizes", GGUF_VALUE_UINT64, 16); for (uint32_t i = 0; i < 16; i++) u64(ROWS);
    for (uint32_t i = 0; i < n_int; i++) { snprintf(name, sizeof(name), "qwen4exp.%s", ints[i].key); kv_u32(name, ints[i].v); }
    if (f == TWO_PARTS) { str("split.count"); u32(GGUF_VALUE_UINT16); const uint16_t two = 2; CHECK(fwrite(&two, 2, 1, out) == 1); }
    if (f != NO_ROTATION) {
        kv_u32("prism.hadamard.version", f == OTHER_ROTATION ? 2 : 1);
        kv_u32("prism.hadamard.block_size", 128);
        kv_str("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard");
        kv_str("prism.hadamard.axis", "input-last-dimension");
        kv_str("prism.hadamard.sign_mode", "explicit");
        kv_array("prism.hadamard.sign_widths", GGUF_VALUE_INT32, 2); u32(widths[0]); u32(widths[1]);
        kv_array("prism.hadamard.sign_values", GGUF_VALUE_INT32, 3200); for (uint32_t i = 0; i < 3200; i++) u32(i % 3u ? 1u : UINT32_MAX);
        const uint32_t n = 3u * layers - (f == ROTATE_LESS);
        kv_array("prism.hadamard.weight_names", GGUF_VALUE_STRING, n);
        for (uint32_t i = 0; i < n; i++) { snprintf(name, sizeof(name), "blk.%u.ffn_%s_exps.weight", i / 3u, part[i % 3u]); str(name); }
    }
    tensors(layers, f, table);
    while (ftell(out) % 32) CHECK(fputc(0, out) == 0);
    const long data = ftell(out);
    CHECK(fflush(out) == 0 && ftruncate(fileno(out), data + (off_t)at) == 0);
    CHECK(fclose(out) == 0);
}

static void load(p36_engine *e) {
    memset(e, 0, sizeof(*e));
    model_open(&e->model, path, false);
    config_validate_model(&e->model);
    hadamard_parse(&e->model);
    e->variant = g_p36_shape.variant;
    weights_bind(&e->weights, &e->model);
}

/* The loader exits when it refuses a file, so it runs in a child. True = the child ended well. Its messages go to said. */
static char said[8192];
static bool child(void (*run)(void)) {
    int p[2], st = 0;
    CHECK(fflush(NULL) == 0 && pipe(p) == 0);
    const pid_t pid = fork();
    CHECK(pid >= 0);
    if (pid == 0) { dup2(p[1], 2); close(p[0]); close(p[1]); run(); exit(0); }
    close(p[1]);
    size_t n = 0;
    for (ssize_t k; (k = read(p[0], said + n, sizeof(said) - 1u - n)) > 0; ) n += (size_t)k;
    said[n] = 0;
    close(p[0]);
    CHECK(waitpid(pid, &st, 0) == pid);
    if (WIFSIGNALED(st)) { fprintf(stderr, "killed by signal %d: %s\n", WTERMSIG(st), said); exit(1); }
    return WEXITSTATUS(st) == 0;
}
static void only_load(void) { static p36_engine e; load(&e); }

static void test_refused(void) {
    static const struct { fault f; uint32_t layers; const char *says; } t[] = {
        { LAYERS_3, 3, "number of layers" }, { TWO_PARTS, 4, "several parts" }, { EXPERTS_256, 4, "expert_count" }, { OTHER_INDEX, 4, "indexer.top_k" },
        { NO_ROTATION, 4, "rotation" }, { OTHER_ROTATION, 4, "hadamard.version" }, { ROTATE_LESS, 4, "as rotated" }, { WRONG_TYPE, 4, "blk.2.attn_qkv.weight" }, { WRONG_SIZE, 4, "blk.2.attn_qkv.weight" },
        { NAME_GONE, 4, "blk.2.attn_qkv.weight" },
    };
    for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) {
        write_model(t[i].layers, t[i].f, false);
        const bool ok = child(only_load);
        if (ok || !strstr(said, t[i].says)) { fprintf(stderr, "fault %d: %s, it says: %s\n", (int)t[i].f, ok ? "loaded" : "refused", said); exit(1); }
    }
}

/* ---- a good file: what is where, and which board loads what ---- */

static void good_file(void) {
    static p36_engine e;
    static const uint32_t cuts[][5] = { { 0, 8 }, { 0, 3, 8 }, { 0, 2, 6, 8 }, { 0, 1, 2, 7, 8 } };
    load(&e);
    CHECK(qfn.on && p36x_is_pool_model(&e) && P36_N_LAYER == 8u && e.model.n_tensors == n_tensor);
    for (uint32_t il = 0; il < 8u; il++) {
        const qfn_layer *l = &qfn.layer[il];
        CHECK(l->ffn.router.data && l->mix[0].norm && l->mix[1].up.data && (il % 4u == 3u ? l->attention.q.data && !l->delta.qkv.data : l->delta.qkv.data && !l->attention.q.data));
    }
    /* one to four boards: each tensor is on one of them, and main uploads all of them but the experts */
    for (size_t c = 0; c < sizeof(cuts) / sizeof(cuts[0]); c++) {
        for (uint64_t i = 0; i < e.model.n_tensors; i++) {
            const p36_tensor *t = &e.model.tensors[i];
            const bool expert = t->type == P36X_TENSOR_TQK6 || t->type == P36X_TENSOR_TQK7;
            uint32_t mine = 0, main_loads = 0;
            for (uint32_t b = 0; b < 4u && (b == 0u || cuts[c][b]); b++) {
                if (cuts[c][b] == 8u) break;
                e.stage_il_start = cuts[c][b]; e.stage_il_end = cuts[c][b + 1u];
                e.stage_keep_head = b == 0u; e.stage_drop_head = b > 0u;
                mine += qfn_in_stage(&e, t);
                main_loads += !p36x_not_in_stage(&e, t);
            }
            const bool table = p36_streq(t->name, "per_layer_token_embd.weight");
            CHECK(mine == (table ? 0u : 1u) && main_loads == (table || expert ? 0u : 1u));
        }
    }
    e.stage_il_start = 0u; e.stage_il_end = 4u; e.stage_keep_head = true; e.stage_drop_head = false;
    CHECK(!qfn_file_complete(&e));                                      /* the weights are holes */

    /* the options */
    p36_engine_options o;
    memset(&o, 0, sizeof(o));
    e.backend = P36_BACKEND_VULKAN;
    o.pool_connect = "127.0.0.1:1";
    CHECK(!qfn_options_refused(&e, &o) && e.cache_type_k == P36_KV_CACHE_Q8_0 && e.cache_type_v == P36_KV_CACHE_Q8_0);
    p36_engine_kv_types_given(true, false);
    o.cache_type_k = P36_KV_CACHE_F16;
    CHECK(qfn_options_refused(&e, &o));
    o.cache_type_k = P36_KV_CACHE_Q8_0;
    CHECK(!qfn_options_refused(&e, &o));
    o.pool_connect = NULL; e.stage_il_end = 0u;
    CHECK(qfn_options_refused(&e, &o));                                 /* neither a coordinator nor a worker */
    e.stage_il_end = 4u; e.backend = P36_BACKEND_CPU;
    CHECK(qfn_options_refused(&e, &o));
}

/* ---- the n-gram table ---- */

static qfn_hash small_hash(uint64_t rows) {
    qfn_hash h = { .eos = 248044, .mult = { 23703573157769u, 20109073645365u, 8052911324071u } };
    for (uint32_t i = 0; i < QFN_HEADS; i++) { h.first[i] = i * rows; h.size[i] = rows; }
    return h;
}

static void test_hash(void) {
    /* rows of heads 0 and 8, worked out by hand from the formula of the original: xor of token * multiplier, then modulo */
    const qfn_hash h = small_hash(1000003u);
    static const int tok[7] = { 11, 12, 13, 248044, 14, 15, 16 };
    static const int none[2] = { -1, -1 };
    uint32_t all[7 * QFN_HEADS], part[7 * QFN_HEADS];
    qfn_hash_rows(&h, tok, 7, none, all);
    static const int seen[7][3] = { { 11, 248044, 248044 }, { 12, 11, 248044 }, { 13, 12, 11 }, { 248044, 13, 12 }, { 14, 248044, 248044 }, { 15, 14, 248044 }, { 16, 15, 14 } };
    for (int t = 0; t < 7; t++) {
        const uint64_t two = (uint64_t)seen[t][0] * h.mult[0] ^ (uint64_t)seen[t][1] * h.mult[1], three = two ^ (uint64_t)seen[t][2] * h.mult[2];
        for (uint32_t i = 0; i < QFN_HEADS; i++) CHECK(all[t * QFN_HEADS + i] == (i < 8u ? two : three) % 1000003u + i * 1000003u);
    }
    for (uint32_t cut = 1; cut < 7u; cut++) {                           /* the same rows in two steps */
        const int prev[2] = { cut > 1u ? tok[cut - 2u] : -1, tok[cut - 1u] };
        qfn_hash_rows(&h, tok, cut, none, part);
        qfn_hash_rows(&h, tok + cut, 7u - cut, prev, part + cut * QFN_HEADS);
        CHECK(!memcmp(all, part, sizeof(all)));
    }
}

/* Row r starts with a scale that names it. */
static void write_table(bool hole) {
    static uint8_t row[ROW_BYTES];
    static const uint8_t pad[4096];
    CHECK((out = fopen(table_path, "wb")) != NULL && fwrite(pad, 1, sizeof(pad), out) == sizeof(pad));
    for (uint32_t r = 0; r < TABLE_ROWS; r++) {
        for (uint32_t b = 0; b < QFN_ROW / 32u; b++) {
            const uint16_t scale = p36_quant_f32_to_f16((float)(r + 1u));
            memcpy(row + b * 18u, &scale, 2);
            memset(row + b * 18u + 2u, (int)(0x11u * (r % 16u)), 16);
        }
        CHECK(fwrite(row, 1, sizeof(row), out) == sizeof(row));
    }
    CHECK(fflush(out) == 0);
    if (hole) CHECK(ftruncate(fileno(out), 4096) == 0 && ftruncate(fileno(out), 4096 + TABLE_ROWS * ROW_BYTES) == 0);
    CHECK(fclose(out) == 0);
}

static void test_table(void) {
    static const int8_t codes[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };    /* of IQ4_NL */
    static int tok[600];
    static float got[600 * QFN_HEADS * QFN_ROW];
    static uint32_t rows[600 * QFN_HEADS];
    const qfn_hash h = small_hash(ROWS), more = small_hash(ROWS + 1u);
    const int none[2] = { -1, -1 };
    char err[256];
    for (uint32_t i = 0; i < 600u; i++) tok[i] = (int)(i * 7919u % 1000u);
    write_table(false);
    CHECK(!qfn_table_open(table_path, 4096, TABLE_ROWS, ROW_BYTES, P36_TENSOR_IQ4_NL, &more, err, sizeof(err)) && strstr(err, "another model"));
    CHECK(!qfn_table_open(table_path, 8192, TABLE_ROWS, ROW_BYTES, P36_TENSOR_IQ4_NL, &h, err, sizeof(err)) && strstr(err, "shorter"));
    qfn_table *t = qfn_table_open(table_path, 4096, TABLE_ROWS, ROW_BYTES, P36_TENSOR_IQ4_NL, &h, err, sizeof(err));
    if (!t) { fprintf(stderr, "%s\n", err); exit(1); }
    qfn_hash_rows(&h, tok, 600, none, rows);
    static const uint32_t steps[] = { 1, 1, 2, 84, 512 };               /* cold, from the kept rows, and many at once */
    for (uint32_t s = 0, a = 0; s < 5u; a += steps[s++]) {
        const int prev[2] = { a > 1u ? tok[a - 2u] : -1, a ? tok[a - 1u] : -1 };
        CHECK(qfn_table_read(t, tok + a, steps[s], prev, got));
        for (uint32_t i = 0; i < steps[s] * QFN_HEADS; i++) {
            const uint32_t r = rows[a * QFN_HEADS + i];
            for (uint32_t k = 0; k < QFN_ROW; k++) CHECK(got[i * QFN_ROW + k] == (float)(r + 1u) * (float)codes[r % 16u]);
        }
    }
    CHECK(ftruncate(t->fd, 0) != 0 && truncate(table_path, 4096) == 0);  /* the file is gone under it: an error, no made-up rows */
    memset(t->key, 0, sizeof(t->key));
    CHECK(!qfn_table_read(t, tok, 1, none, got));
    qfn_table_close(t);
    write_table(true);
    CHECK(!qfn_table_open(table_path, 4096, TABLE_ROWS, ROW_BYTES, P36_TENSOR_IQ4_NL, &h, err, sizeof(err)) && strstr(err, "holes"));
}

/* --ple-file wins, then the model file, else a message */
static void table_choice(void) {
    static p36_engine e;
    load(&e);
    CHECK(!qfn_open_table(&e, path));
}

/* ---- marks, on a GPU ---- */

static uint32_t mark_value(uint32_t tensor, uint32_t i, uint32_t seed) { return (tensor * 1000003u + i) * 2654435761u + seed; }

/* 12 layers have 9 states, more than one piece of the transfer buffer. The bytes of all of them after a way back, with the rows of the next
 * step written right behind it. */
static void test_marks(void) {
    static p36_engine e;
    static p36_session s;
    load(&e);
    CHECK(p36_gpu_init());
    p36_vulkan_runtime *rt = p36x_qfn_runtime_create(64, 0u, 12u);
    CHECK(rt);
    const qfn_chat *c = rt->x;
    p36_gpu_tensor *t[2 * QFN_LAYERS + 1];
    uint32_t n = 0;
    for (uint32_t il = 0; il < 12u; il++) if (c->state[il]) { t[n++] = c->state[il]; t[n++] = c->back[il]; }
    t[n++] = c->ngram;
    CHECK(n == 19u && qfn_state_copy(rt, NULL, true) > QFN_IO_BYTES);
    s.engine = &e; s.runtime = rt; s.checkpoint_valid = true;
    uint32_t *const x = malloc(P36X_DELTA_STATE_BYTES);
    float *const rows = calloc(P36X_MAX_STEP, P36X_RES * sizeof(float));
    CHECK(x && rows);
    for (uint32_t id = 0; id < 2u; id++) {
        for (uint32_t k = 0; k < n; k++) {
            const uint64_t bytes = p36_gpu_tensor_bytes(t[k]);
            for (uint32_t i = 0; i < bytes / 4u; i++) x[i] = mark_value(k, i, id);
            CHECK(p36_gpu_tensor_write(t[k], 0, x, bytes));
        }
        s.checkpoint.len = 5 + (int)id;
        CHECK(qfn_mark_set(&s, id));
    }
    uint32_t bad = 0;
    for (uint32_t id = 2; id-- > 0u; ) {
        CHECK(qfn_mark_back(&s, id, 5u + id) && qfn_input(&e, NULL, rows, P36X_MAX_STEP));
        for (uint32_t k = 0; k < n; k++) {
            const uint64_t bytes = p36_gpu_tensor_bytes(t[k]);
            uint64_t wrong = 0;
            CHECK(p36_gpu_tensor_read(t[k], 0, x, bytes));
            for (uint32_t i = 0; i < bytes / 4u; i++) wrong += x[i] != mark_value(k, i, id);
            if (wrong) { fprintf(stderr, "mark %u, tensor %u of %u: %llu of %llu values are wrong\n", id, k, n, (unsigned long long)wrong, (unsigned long long)(bytes / 4u)); bad++; }
        }
    }
    free(x); free(rows);
    p36x_qfn_runtime_free(rt);
    qfn_runtime_close();
    CHECK(!bad);
}

int main(int argc, char **argv) {
    const bool gpu = argc == 2 && !strcmp(argv[1], "--gpu");
    if (argc > 1 && !gpu) { fprintf(stderr, "usage: test_qfn_model [--gpu]\n"); return 2; }
    int fd = mkstemp(path), fd2 = mkstemp(table_path);
    CHECK(fd >= 0 && fd2 >= 0 && close(fd) == 0 && close(fd2) == 0);
    if (gpu) {
        write_model(12, GOOD, false);
        const bool ok = child(test_marks);
        fputs(said, stderr);
        unlink(path); unlink(table_path);
        if (ok) puts("test_qfn_model --gpu: OK");
        return ok ? 0 : 1;
    }
    test_hash();
    test_table();
    write_model(8, GOOD, true);
    if (!child(good_file)) { fprintf(stderr, "a good file: %s\n", said); return 1; }
    CHECK(child(table_choice) && strstr(said, "holes"));                 /* found in the model file */
    write_model(4, GOOD, false);
    CHECK(child(table_choice) && strstr(said, "--ple-file"));
    char other[sizeof(path)];
    memcpy(other, path, sizeof(path));
    p36_engine_ple_file(other);
    CHECK(child(table_choice) && strstr(said, "has no tensor"));
    test_refused();
    unlink(path); unlink(table_path);
    puts("test_qfn_model: OK");
    return 0;
}
