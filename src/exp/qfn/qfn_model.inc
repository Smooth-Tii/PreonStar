/* Part of src/p36.c, only with make P36_EXPERIMENTAL_POOL=1: the file of a QFN model (Qwen3.8-Flash-Next, Gyro-S).
 *
 * It has the architecture name of Qwen4-35B-A3B (qwen4exp) and other sizes, and 512 experts per layer in TQK6 and TQK7. It does not fit one
 * board, so it runs on the pool only (src/exp/pool), and each board loads the layers it runs. The weights stay in the file format, but for
 * the experts: they are moved into the layout of their kernels while they are read, and only that copy is kept. */

#include "exp/p36x.h"
#include "exp/qfn/p36_qfn_kernels.h"
#include "exp/qfn/qfn_table.inc"

enum { QFN_LAYERS = 48, QFN_NGRAM_LAYER = 1, QFN_EXPERTS = 512 };

typedef struct {
    p36x_mixer mix[2];                      /* in front of the attention or the delta net, and of the experts */
    p36x_delta delta;
    p36x_attention attention;
    p36x_ffn ffn;
    p36x_experts experts;
} qfn_layer;

/* One model per process, as g_p36_qwen4. */
static struct qfn_model {
    bool on;
    qfn_layer layer[QFN_LAYERS];
    p36x_ngram ngram;
    p36x_head head;
    qfn_hash hash;
    qfn_table *table;                       /* only on the board with layer QFN_NGRAM_LAYER */
    p36_gpu_tensor *signs;
} qfn;

static const char *g_qfn_table_file;        /* --ple-file */
static bool g_qfn_ctk_given, g_qfn_ctv_given;
void p36_engine_ple_file(const char *path) { g_qfn_table_file = path; }
void p36_engine_kv_types_given(bool k, bool v) { g_qfn_ctk_given = k; g_qfn_ctv_given = v; }

/* ---- the header ---- */

static bool p36x_qfn_file(const p36_model *m) {
    uint32_t width = 0;
    return model_get_u32(m, "qwen4exp.embedding_length", &width) && width == P36X_EMBD;
}

/* Called for every qwen4exp file, in front of the checks of main. Those then compare the file with this shape. */
static void p36x_qfn_shape(const p36_model *m) {
    static const uint32_t ngram_layer = QFN_NGRAM_LAYER;
    static const struct { const char *key; uint32_t want; } keys[] = {
        { "qwen4exp.hyper_connection.count", P36X_STREAMS }, { "qwen4exp.hyper_connection.low_rank", P36X_LOW },
        { "qwen4exp.attention.indexer.head_count", 4u }, { "qwen4exp.attention.indexer.key_length", 128u },
        { "qwen4exp.attention.indexer.top_k", P36X_TOP_K }, { "qwen4exp.ple.ngram_size", QFN_NGRAM },
        { "qwen4exp.ple.heads_per_ngram", QFN_HEADS / (QFN_NGRAM - 1) }, { "qwen4exp.ple.conv_kernel", 4u },
        { "qwen4exp.embedding_length_per_layer_input", QFN_ROW },
    };
    uint32_t parts = 0;
    qfn.on = p36x_qfn_file(m);
    if (!qfn.on) return;
    if (model_get_u16(m, "split.count", &parts) && parts > 1u)
        p36_die("Qwen3.8-Flash-Next: a file in several parts is not supported. Use one model file, and --ple-file for the n-gram table");
    const uint32_t n = required_u32(m, "qwen4exp.block_count");
    if (n == 0u || n > QFN_LAYERS || n % 4u) p36_die("Qwen3.8-Flash-Next: the number of layers must be 48. Shorter test files: a multiple of 4");
    p36_shape s = P36_SHAPE_QWEN4EXP;
    s.name = "Qwen3.8-Flash-Next";
    s.n_layer = n;
    s.n_tensor = 25u * n + n / 4u + 11u + (model_find_tensor(m, "per_layer_token_embd.weight") ? 1u : 0u);
    s.n_embd = P36X_EMBD; s.ctx_train = 262144u;
    s.n_head = P36X_HEADS;
    s.n_expert = QFN_EXPERTS; s.n_expert_used = 10u; s.n_ff_exp = s.n_ff_shared = P36X_SHARED;
    s.n_ssm_dt_rank = P36X_DELTA_HEADS; s.n_ssm_inner = P36X_INNER;
    g_p36_shape = s;
    for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); i++) config_expect_u32(keys[i].key, required_u32(m, keys[i].key), keys[i].want);
    config_expect_u32_array(m, "qwen4exp.ple.layers", &ngram_layer, 1);
    qfn.hash.eos = (int)required_u32(m, "qwen4exp.ple.eos_token_id");
    qwen4_u64_array(m, "qwen4exp.ple.layer_multipliers", qfn.hash.mult, QFN_NGRAM);
    qwen4_u64_array(m, "qwen4exp.ple.head_offsets", qfn.hash.first, QFN_HEADS);
    qwen4_u64_array(m, "qwen4exp.ple.head_vocab_sizes", qfn.hash.size, QFN_HEADS);
}

/* ---- the list of tensors ---- */

enum { IN_FILE, IN_ALL, IN_DELTA, IN_ATTENTION, IN_NGRAM };
/* at: a p36x_weight in struct qfn_model (IN_FILE, IN_NGRAM) or in qfn_layer. F32 and F16 tensors but the row of the shared expert are read
 * through a plain pointer. out 0: a vector. */
typedef struct { const char *name; uint8_t where, plain; uint32_t type, in, out; size_t at; } qfn_tensor;
#define QM(field) offsetof(struct qfn_model, field)
#define QL(field) offsetof(qfn_layer, field)
static const qfn_tensor qfn_tensors[] = {
    { "output_hc_norm.weight", IN_FILE, 1, P36_TENSOR_F32, P36X_RES, 0, QM(head.norm) },
    { "output_hc_down.weight", IN_FILE, 0, P36_TENSOR_IQ4_NL, P36X_RES, P36X_LOW, QM(head.down) },
    { "output_hc_up.weight", IN_FILE, 0, P36_TENSOR_IQ4_NL, P36X_LOW, P36X_RES, QM(head.up) },
    { "hc_attn_norm.weight", IN_ALL, 1, P36_TENSOR_F32, P36X_RES, 0, QL(mix[0].norm) },
    { "hc_attn_down.weight", IN_ALL, 0, P36_TENSOR_Q6_K, P36X_RES, P36X_LOW, QL(mix[0].down) },
    { "hc_attn_inject.weight", IN_ALL, 0, P36_TENSOR_Q6_K, P36X_RES, P36X_STREAMS, QL(mix[0].inject) },
    { "hc_attn_up.weight", IN_ALL, 0, P36_TENSOR_Q8_0, P36X_LOW, P36X_RES, QL(mix[0].up) },
    { "hc_ffn_norm.weight", IN_ALL, 1, P36_TENSOR_F32, P36X_RES, 0, QL(mix[1].norm) },
    { "hc_ffn_down.weight", IN_ALL, 0, P36_TENSOR_Q6_K, P36X_RES, P36X_LOW, QL(mix[1].down) },
    { "hc_ffn_inject.weight", IN_ALL, 0, P36_TENSOR_Q6_K, P36X_RES, P36X_STREAMS, QL(mix[1].inject) },
    { "hc_ffn_up.weight", IN_ALL, 0, P36_TENSOR_Q8_0, P36X_LOW, P36X_RES, QL(mix[1].up) },
    { "ffn_gate_inp.weight", IN_ALL, 0, P36_TENSOR_BF16, P36X_EMBD, QFN_EXPERTS, QL(ffn.router) },
    { "ffn_gate_inp_shexp.weight", IN_ALL, 0, P36_TENSOR_F32, P36X_EMBD, 1, QL(ffn.scale) },
    { "ffn_gate_shexp.weight", IN_ALL, 0, P36_TENSOR_Q5_K, P36X_EMBD, P36X_SHARED, QL(ffn.gate) },
    { "ffn_up_shexp.weight", IN_ALL, 0, P36_TENSOR_Q5_K, P36X_EMBD, P36X_SHARED, QL(ffn.up) },
    { "ffn_down_shexp.weight", IN_ALL, 0, P36_TENSOR_Q8_0, P36X_SHARED, P36X_EMBD, QL(ffn.down) },
    { "attn_qkv.weight", IN_DELTA, 0, P36_TENSOR_Q5_K, P36X_EMBD, P36X_CONV, QL(delta.qkv) },
    { "attn_gate.weight", IN_DELTA, 0, P36_TENSOR_Q5_K, P36X_EMBD, P36X_INNER, QL(delta.gate) },
    { "ssm_alpha.weight", IN_DELTA, 0, P36_TENSOR_Q5_K, P36X_EMBD, P36X_DELTA_HEADS, QL(delta.alpha) },
    { "ssm_beta.weight", IN_DELTA, 0, P36_TENSOR_Q5_K, P36X_EMBD, P36X_DELTA_HEADS, QL(delta.beta) },
    { "ssm_out.weight", IN_DELTA, 0, P36_TENSOR_Q5_K, P36X_INNER, P36X_EMBD, QL(delta.out) },
    { "ssm_conv1d.weight", IN_DELTA, 1, P36_TENSOR_F32, 4, P36X_CONV, QL(delta.conv) },
    { "ssm_a", IN_DELTA, 1, P36_TENSOR_F32, P36X_DELTA_HEADS, 0, QL(delta.a) },
    { "ssm_dt.bias", IN_DELTA, 1, P36_TENSOR_F32, P36X_DELTA_HEADS, 0, QL(delta.dt) },
    { "ssm_norm.weight", IN_DELTA, 1, P36_TENSOR_F32, 128, 0, QL(delta.norm) },
    { "attn_q.weight", IN_ATTENTION, 0, P36_TENSOR_Q5_K, P36X_EMBD, 2 * P36X_INNER, QL(attention.q) },
    { "attn_k.weight", IN_ATTENTION, 0, P36_TENSOR_Q5_K, P36X_EMBD, P36X_KV_ROW, QL(attention.k) },
    { "attn_v.weight", IN_ATTENTION, 0, P36_TENSOR_Q5_K, P36X_EMBD, P36X_KV_ROW, QL(attention.v) },
    { "attn_output.weight", IN_ATTENTION, 0, P36_TENSOR_Q5_K, P36X_INNER, P36X_EMBD, QL(attention.out) },
    { "attn_q_norm.weight", IN_ATTENTION, 1, P36_TENSOR_F32, 256, 0, QL(attention.norm_q) },
    { "attn_k_norm.weight", IN_ATTENTION, 1, P36_TENSOR_F32, 256, 0, QL(attention.norm_k) },
    { "indexer.q_proj.weight", IN_ATTENTION, 0, P36_TENSOR_BF16, P36X_EMBD, 512, QL(attention.index_q) },
    { "indexer.k_proj.weight", IN_ATTENTION, 0, P36_TENSOR_BF16, P36X_EMBD, 128, QL(attention.index_k) },
    { "indexer.q_norm.weight", IN_ATTENTION, 1, P36_TENSOR_F32, 128, 0, QL(attention.norm_index_q) },
    { "indexer.k_norm.weight", IN_ATTENTION, 1, P36_TENSOR_F32, 128, 0, QL(attention.norm_index_k) },
    { "ple_key.weight", IN_NGRAM, 0, P36_TENSOR_Q6_K, P36X_EMBD, P36X_RES, QM(ngram.key) },
    { "ple_value.weight", IN_NGRAM, 0, P36_TENSOR_Q6_K, P36X_EMBD, P36X_EMBD, QM(ngram.value) },
    { "ple_norm_key.weight", IN_NGRAM, 1, P36_TENSOR_F32, P36X_RES, 0, QM(ngram.norm_key) },
    { "ple_norm_query.weight", IN_NGRAM, 1, P36_TENSOR_F32, P36X_RES, 0, QM(ngram.norm_query) },
    { "ple_norm_conv.weight", IN_NGRAM, 1, P36_TENSOR_F32, P36X_RES, 0, QM(ngram.norm_conv) },
    { "ple_conv1d.weight", IN_NGRAM, 1, P36_TENSOR_F16, 4, P36X_RES, QM(ngram.conv) },
};
#undef QM
#undef QL

static p36_tensor *qfn_find(const p36_model *m, const char *name, int il) {
    char full[96];
    if (il < 0) snprintf(full, sizeof(full), "%s", name);
    else snprintf(full, sizeof(full), "blk.%d.%s", il, name);
    return required_tensor(m, full);
}

static void qfn_bind(const p36_model *m, const qfn_tensor *x, int il) {
    const p36_tensor *t = qfn_find(m, x->name, il);
    tensor_expect_layout(t, x->type, x->out > 1u ? 2u : 1u, x->in, x->out, 0);
    const uint8_t *data = m->map + t->abs_offset;
    char *to = (x->where == IN_FILE || x->where == IN_NGRAM ? (char *)&qfn : (char *)&qfn.layer[il]) + x->at;
    const p36x_weight w = { data, x->type, x->in, x->out };
    if (x->plain) memcpy(to, &data, sizeof(data)); else memcpy(to, &w, sizeof(w));
}

/* True = this is a QFN file, and all of its tensors are found and have the right type and size. The first one that has not ends the program,
 * as in main. The token and expert tensors go to the places where main looks for them. */
static bool p36x_qfn_bind(p36_weights *w, const p36_model *m) {
    static const char *const experts[3] = { "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight" };
    if (!qfn.on) return false;
    w->token_embd = required_tensor(m, "token_embd.weight");
    w->output = required_tensor(m, "output.weight");
    tensor_expect_layout(w->token_embd, P36_TENSOR_Q6_K, 2, P36X_EMBD, P36_N_VOCAB, 0);
    tensor_expect_layout(w->output, P36_TENSOR_Q6_K, 2, P36X_EMBD, P36_N_VOCAB, 0);
    qfn.head.output = (p36x_weight){ m->map + w->output->abs_offset, P36_TENSOR_Q6_K, P36X_EMBD, P36_N_VOCAB };
    const size_t n = sizeof(qfn_tensors) / sizeof(qfn_tensors[0]);
    uint32_t in = 0, mid = 0, rotated = 0, version = 0;
    if (!p36_hadamard_sign_offset(P36X_EMBD, &in) || !p36_hadamard_sign_offset(P36X_SHARED, &mid) || g_p36_hadamard.block_size != 128u)
        p36_die("Qwen3.8-Flash-Next: the rotation of the experts (prism.hadamard) is missing or another one. Only the Gyro-S file is supported");
    if (!model_get_u32(m, "prism.hadamard.version", &version) || version != 1u) p36_die("Qwen3.8-Flash-Next: prism.hadamard.version of this file is not 1, the only one this build knows");
    for (size_t i = 0; i < n; i++) if (qfn_tensors[i].where == IN_FILE) qfn_bind(m, &qfn_tensors[i], -1);
    for (int il = 0; il < (int)P36_N_LAYER; il++) {
        const bool attention = p36_layer_is_full_attention((uint32_t)il);
        p36_layer_weights *l = &w->layer[il];
        l->kind = attention ? P36_LAYER_FULL_ATTN : P36_LAYER_RECURRENT;
        for (size_t i = 0; i < n; i++) {
            const uint8_t where = qfn_tensors[i].where;
            if (where == IN_ALL || where == (attention ? IN_ATTENTION : IN_DELTA) || (where == IN_NGRAM && il == QFN_NGRAM_LAYER)) qfn_bind(m, &qfn_tensors[i], il);
        }
        p36_tensor **const at[3] = { &l->ffn_gate_exps, &l->ffn_up_exps, &l->ffn_down_exps };
        for (int k = 0; k < 3; k++) {
            p36_tensor *t = *at[k] = qfn_find(m, experts[k], il);
            tensor_expect_layout(t, k == 2 ? P36X_TENSOR_TQK7 : P36X_TENSOR_TQK6, 3, k == 2 ? P36X_SHARED : P36X_EMBD, k == 2 ? P36X_EMBD : P36X_SHARED, QFN_EXPERTS);
            rotated += t->hadamard_rotate;
        }
        qfn.layer[il].ffn.experts = &qfn.layer[il].experts;
        qfn.layer[il].ffn.rotation = (p36x_rotation){ NULL, in, mid };
    }
    uint32_t all = 0;
    for (uint64_t i = 0; i < m->n_tensors; i++) all += m->tensors[i].hadamard_rotate || m->tensors[i].hadamard_inverse;
    if (rotated != 3u * P36_N_LAYER || all != rotated)
        p36_die("Qwen3.8-Flash-Next: the file must name the gate, up and down experts of all layers as rotated, and nothing else");
    return true;
}

/* ---- open ---- */

/* blk.N.* belongs to layer N, the head to the coordinator, the tokens to the board with layer 0. The table is read from the drive. */
static bool qfn_in_stage(const p36_engine *e, const p36_tensor *t) {
    const char *n = t->name.ptr;
    const size_t len = (size_t)t->name.len;
    if (len > 6u && !memcmp(n, "output", 6)) return e->stage_keep_head && !e->stage_drop_head;
    if (len < 5u || memcmp(n, "blk.", 4)) return t == e->weights.token_embd && e->stage_il_start == 0u;
    uint32_t il = 0u;
    for (size_t i = 4u; i < len && n[i] >= '0' && n[i] <= '9'; i++) il = il * 10u + (uint32_t)(n[i] - '0');
    return il >= e->stage_il_start && il < e->stage_il_end;
}
/* What main must not upload: all but the own layers, and the experts, which qfn_load_experts loads. */
static bool p36x_not_in_stage(const p36_engine *e, const p36_tensor *t) {
    return qfn.on && (!qfn_in_stage(e, t) || p36_weights_tensor_routed_layer(&e->weights, t) >= 0);
}

/* The parts of the file that this board reads are there? A copy that was made for one board has holes in place of the other layers. */
static bool qfn_file_complete(const p36_engine *e) {
    for (uint64_t i = 0; i < e->model.n_tensors; i++) {
        const p36_tensor *t = &e->model.tensors[i];
        if (!qfn_in_stage(e, t) || !qfn_file_holes(e->model.fd, t->abs_offset, t->bytes)) continue;
        fprintf(stderr, "p36: %.*s is missing in this copy of the model (the file has holes), but this board needs it for layers [%u,%u)\n",
                (int)t->name.len, t->name.ptr, e->stage_il_start, e->stage_il_end);
        return false;
    }
    return true;
}

/* The table is in the file of --ple-file, or in the model file. Of another file only the header is read here, and nothing of it stays mapped. */
static bool qfn_open_table(const p36_engine *e, const char *model_path) {
    const char *path = g_qfn_table_file && g_qfn_table_file[0] ? g_qfn_table_file : model_path;
    p36_model other;
    const bool own = path == model_path;
    if (!own) model_open(&other, path, false);
    const p36_tensor *t = model_find_tensor(own ? &e->model : &other, "per_layer_token_embd.weight");
    char err[256] = "";
    if (!t) snprintf(err, sizeof(err), own ? "it has no n-gram table. Give the file of the table with --ple-file" : "it has no tensor per_layer_token_embd.weight");
    else if (t->type != P36_TENSOR_IQ4_NL || t->ndim != 2u || t->dim[0] != QFN_ROW) snprintf(err, sizeof(err), "the n-gram table must be IQ4_NL with %d numbers per row", QFN_ROW);
    else qfn.table = qfn_table_open(path, t->abs_offset, t->dim[1], (uint32_t)(t->bytes / t->dim[1]), t->type, &qfn.hash, err, sizeof(err));
    if (!own) model_close(&other);
    if (!qfn.table) fprintf(stderr, "p36: n-gram table %s: %s\n", path, err);
    else fprintf(stderr, "p36: n-gram table %s: read from the drive, %d threads\n", path, QFN_READERS);
    return qfn.table != NULL;
}

/* The header is checked, the weights are not bound yet. True = refused, the reason is printed. */
static bool qfn_options_refused(p36_engine *e, const p36_engine_options *o) {
    const char *no = !p36_engine_uses_vulkan_runtime(e) ? "it needs --vulkan" :
                     !o->pool_connect && e->stage_il_end == 0u ? "it runs on several boards only, see --pool-connect in docs/exp/README.md" :
                     o->ssd_streaming ? "--ssd-streaming does not work with it" : o->quality ? "--quality does not work with it" :
                     (g_qfn_ctk_given && o->cache_type_k != P36_KV_CACHE_Q8_0) || (g_qfn_ctv_given && o->cache_type_v != P36_KV_CACHE_Q8_0) ?
                     "its KV cache is q8_0. Leave out -ctk and -ctv, or set both to q8_0" : NULL;
    if (no) { fprintf(stderr, "p36: Qwen3.8-Flash-Next: %s\n", no); return true; }
    e->cache_type_k = e->cache_type_v = P36_KV_CACHE_Q8_0;
    e->warm_weights = true;
    /* The template of the file is the format the model knows. --chat-template and --jinja were handled in front of this. */
    p36_str t = {0};
    if (e->chat_template || o->disable_model_template || !model_get_string(&e->model, "tokenizer.chat_template", &t) || t.len > 1024u * 1024u) return false;
    char *text = xmalloc((size_t)t.len + 1u), err[256] = "";
    memcpy(text, t.ptr, (size_t)t.len);
    text[t.len] = 0;
    if (p36_jinja_validate(text, err, sizeof(err))) { e->chat_template = text; return false; }
    fprintf(stderr, "p36: the chat template of the file does not work (%s), the one for Qwen4 is used\n", err);
    free(text);
    return false;
}

/* The tensors are known, nothing is uploaded yet. True = refused, the engine is closed. */
static bool p36x_qfn_files_refused(p36_engine *e, const p36_engine_options *o) {
    if (!qfn.on) return false;
    const bool ngram = e->stage_il_start <= QFN_NGRAM_LAYER && QFN_NGRAM_LAYER < e->stage_il_end;
    if (p36x_qfn_ready() && qfn_file_complete(e) && (!ngram || qfn_open_table(e, o->model_path))) return false;
    p36_engine_close(e);
    return true;
}

/* The experts of the own layers, two layers read ahead. The pages of the file are given back after each layer. */
static bool qfn_load_experts(const p36_engine *e) {
    const p36_model *m = &e->model;
    const uint32_t n = p36_hadamard_total_signs();
    float *signs = xmalloc((size_t)n * sizeof(float));
    for (uint32_t i = 0, at = 0; i < g_p36_hadamard.n_widths; at += g_p36_hadamard.widths[i++]) memcpy(signs + at, g_p36_hadamard.signs[i], (size_t)g_p36_hadamard.widths[i] * sizeof(float));
    qfn.signs = p36_gpu_tensor_alloc((uint64_t)n * sizeof(float));
    bool ok = qfn.signs && p36_gpu_tensor_write(qfn.signs, 0, signs, (uint64_t)n * sizeof(float));
    free(signs);
    for (uint32_t il = e->stage_il_start; ok && il < e->stage_il_end; il++) {
        const p36_layer_weights *l = &e->weights.layer[il];
        for (uint32_t k = il; k < il + 3u && k < e->stage_il_end; k++) {
            const p36_layer_weights *a = &e->weights.layer[k];
            const p36_tensor *next[3] = { a->ffn_gate_exps, a->ffn_up_exps, a->ffn_down_exps };
            for (int i = 0; i < 3; i++) (void)posix_fadvise(m->fd, (off_t)next[i]->abs_offset, (off_t)next[i]->bytes, POSIX_FADV_WILLNEED);
        }
        const p36x_experts_file f = { m->map + l->ffn_gate_exps->abs_offset, m->map + l->ffn_up_exps->abs_offset, m->map + l->ffn_down_exps->abs_offset,
                                      l->ffn_gate_exps->type, l->ffn_up_exps->type, l->ffn_down_exps->type, P36X_EMBD, P36X_SHARED, P36X_EMBD, QFN_EXPERTS };
        ok = p36x_experts_load(&qfn.layer[il].experts, &f);
        qfn.layer[il].ffn.rotation.signs = qfn.signs;
        const p36_tensor *done[3] = { l->ffn_gate_exps, l->ffn_up_exps, l->ffn_down_exps };
        for (int i = 0; i < 3; i++) {
            p36_prewarm_drop_tensor(m, done[i]);
            (void)posix_fadvise(m->fd, (off_t)done[i]->abs_offset, (off_t)done[i]->bytes, POSIX_FADV_DONTNEED);
        }
        if (!ok) fprintf(stderr, "p36: cannot load the experts of layer %u\n", il);
    }
    return ok;
}

static void qfn_runtime_close(void);
static void qfn_close(void) {
    qfn_runtime_close();
    for (uint32_t il = 0; il < QFN_LAYERS; il++) p36x_experts_free(&qfn.layer[il].experts);
    p36_gpu_tensor_free(qfn.signs);
    qfn_table_close(qfn.table);
    memset(&qfn, 0, sizeof(qfn));
}
