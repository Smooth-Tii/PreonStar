/* Makes tq_blocks.bin and gyro_ffn.bin. Every number is calculated by the ggml library of the authors of the format,
 * https://github.com/agentionai/llama.cpp at dc255f2a4b6e4211b555b0c05260b2523281f314. This program contains no code of PreonStar and does not
 * know the block layout. How to build and run it: README.md.
 *
 * usage: make_tq_vectors <folder with tq2t_ref.bin, tqk6_ref.bin, tqk7_ref.bin> <folder written by fetch_gyro.sh> <output folder>
 *
 * The FFN is build_moe_ffn() and build_lora_mm_id() of src/llama-graph.cpp, step by step, with a small cut of layer 0. The matrix products
 * run on the decoded f32 weights: with the packed weights the CPU backend of ggml would round the input to Q8_0. */
#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

typedef std::vector<uint8_t> bytes;

[[noreturn]] static void die(const std::string & what) { fprintf(stderr, "make_tq_vectors: %s\n", what.c_str()); exit(1); }

static bytes load(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) die("cannot open " + path);
    bytes b; uint8_t buf[65536]; size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) b.insert(b.end(), buf, buf + n);
    fclose(f);
    return b;
}

static void put(bytes & out, const void * p, size_t n) { out.insert(out.end(), (const uint8_t *) p, (const uint8_t *) p + n); }

static void save(const std::string & path, const bytes & b) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f || fwrite(b.data(), 1, b.size(), f) != b.size() || fclose(f) != 0) die("cannot write " + path);
    printf("%s: %zu bytes\n", path.c_str(), b.size());
}

static std::vector<float> decode(ggml_type type, const uint8_t * p, int64_t n) {
    std::vector<float> w((size_t) n);
    ggml_get_type_traits(type)->to_float(p, w.data(), n);
    return w;
}

/* tq_blocks.bin: the blocks of the three reference files, without their expected values */
static void make_blocks(const std::string & dir, const std::string & out) {
    static const struct { const char * file; ggml_type type; } sets[] = {
        { "/tq2t_ref.bin", GGML_TYPE_TQ2_T }, { "/tqk6_ref.bin", GGML_TYPE_TQK6 }, { "/tqk7_ref.bin", GGML_TYPE_TQK7 } };
    bytes all;
    for (const auto & s : sets) {
        const bytes f = load(dir + s.file);
        const size_t packed = 64 * ggml_type_size(s.type), values = 64 * 128 * sizeof(float);
        if (f.size() != 4 + packed + values) die(std::string("unexpected size of ") + s.file);
        const std::vector<float> w = decode(s.type, f.data() + 4, 64 * 128);
        if (memcmp(w.data(), f.data() + 4 + packed, values) != 0) die(std::string("ggml does not decode its own file ") + s.file);
        put(all, f.data() + 4, packed);
    }
    save(out + "/tq_blocks.bin", all);
}

/* The cut: 256 of 2560 inputs, 128 of 640 inner rows, 128 of 2560 outputs, experts 0 and 511. A cut starts at the first value, so the blocks and
 * the groups of 128 values of the rotation stay whole. */
enum { IN = 256, MID = 128, OUT = 128, EXPERTS = 2, USED = 2, TOKENS = 3, BLOCK = 128 };

static bytes cut(const std::string & dir, const char * name, ggml_type type, int64_t full_width, int64_t width, int64_t rows) {
    const size_t full = ggml_row_size(type, full_width), part = ggml_row_size(type, width);
    bytes b;
    for (const char * e : { "0", "511" }) {
        const bytes f = load(dir + "/" + name + "." + e);
        if (f.size() < full * (size_t) rows) die(std::string("short file ") + name);
        for (int64_t r = 0; r < rows; r++) put(b, f.data() + (size_t) r * full, part);
    }
    return b;
}

static ggml_tensor * constant(ggml_context * c, const std::vector<float> & v, int64_t a, int64_t b, int64_t d) {
    ggml_tensor * t = ggml_new_tensor_3d(c, GGML_TYPE_F32, a, b, d);
    if (ggml_nbytes(t) != v.size() * sizeof(float)) die("wrong shape");
    memcpy(t->data, v.data(), ggml_nbytes(t));
    return t;
}

/* llama_model::load_tensors(): natural Sylvester order, divided by the square root of the size */
static ggml_tensor * hadamard(ggml_context * c) {
    std::vector<float> h(BLOCK * BLOCK);
    for (uint32_t r = 0; r < BLOCK; r++) {
        for (uint32_t k = 0; k < BLOCK; k++) h[r * BLOCK + k] = (__builtin_parity(r & k) ? -1.0f : 1.0f) / sqrtf((float) BLOCK);
    }
    return constant(c, h, BLOCK, BLOCK, 1);
}

/* build_lora_mm_id(): signs, then llama_mul_mat_hadamard() */
static ggml_tensor * rotate(ggml_context * c, ggml_tensor * x, ggml_tensor * signs, ggml_tensor * h) {
    x = ggml_mul(c, x, signs);
    ggml_tensor * r = ggml_mul_mat(c, h, ggml_reshape_2d(c, x, BLOCK, ggml_nelements(x) / BLOCK));
    return ggml_reshape_3d(c, r, x->ne[0], x->ne[1], x->ne[2]);
}

static void make_ffn(const std::string & dir, const std::string & out) {
    const bytes gate = cut(dir, "gate", GGML_TYPE_TQK6, 2560, IN, MID), up = cut(dir, "up", GGML_TYPE_TQK6, 2560, IN, MID),
                down = cut(dir, "down", GGML_TYPE_TQK7, 640, MID, OUT);
    const bytes sg = load(dir + "/signs");                       /* i32, first the 640 of the down input, then the 2560 of gate and up */
    if (sg.size() != 3200 * sizeof(int32_t)) die("wrong size of the signs");
    std::vector<int32_t> sv(3200);
    memcpy(sv.data(), sg.data(), sg.size());
    std::vector<int8_t> s8; std::vector<float> s_in, s_mid;
    for (int i = 0; i < IN; i++)  { s8.push_back((int8_t) sv[640 + i]); s_in.push_back((float) sv[640 + i]); }
    for (int i = 0; i < MID; i++) { s8.push_back((int8_t) sv[i]); s_mid.push_back((float) sv[i]); }

    const int32_t sel[TOKENS * USED] = { 0, 1, 1, 0, 0, 1 };
    const float route[TOKENS * USED] = { 0.625f, 0.375f, 0.75f, 0.25f, 0.5f, 0.5f };
    std::vector<float> xv;
    uint32_t seed = 1;
    for (int i = 0; i < TOKENS * IN; i++) {                      /* made up: -16 to 15.875 in steps of 1/8 */
        seed = seed * 1103515245u + 12345u;
        xv.push_back((float) ((int) ((seed >> 16) & 255u) - 128) / 8.0f);
    }

    ggml_init_params ip = { 64u << 20, NULL, false };
    ggml_context * c = ggml_init(ip);
    ggml_tensor * h = hadamard(c);
    ggml_tensor * x = constant(c, xv, IN, 1, TOKENS);
    ggml_tensor * ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, USED, TOKENS);
    memcpy(ids->data, sel, sizeof(sel));
    ggml_tensor * w = constant(c, std::vector<float>(route, route + TOKENS * USED), 1, USED, TOKENS);
    ggml_tensor * gate_w = constant(c, decode(GGML_TYPE_TQK6, gate.data(), (int64_t) IN * MID * EXPERTS), IN, MID, EXPERTS);
    ggml_tensor * up_w = constant(c, decode(GGML_TYPE_TQK6, up.data(), (int64_t) IN * MID * EXPERTS), IN, MID, EXPERTS);
    ggml_tensor * down_w = constant(c, decode(GGML_TYPE_TQK7, down.data(), (int64_t) MID * OUT * EXPERTS), MID, OUT, EXPERTS);

    ggml_tensor * x_rot = rotate(c, x, constant(c, s_in, IN, 1, 1), h);
    ggml_tensor * mid = ggml_swiglu_split(c, ggml_mul_mat_id(c, gate_w, x_rot, ids), ggml_mul_mat_id(c, up_w, x_rot, ids));
    ggml_tensor * mid_rot = rotate(c, mid, constant(c, s_mid, MID, 1, 1), h);
    ggml_tensor * each = ggml_mul_mat_id(c, down_w, mid_rot, ids);
    ggml_tensor * weighted = ggml_mul(c, each, w);
    ggml_tensor * sum = ggml_view_2d(c, weighted, OUT, TOKENS, weighted->nb[2], 0);
    for (size_t u = 1; u < USED; u++) sum = ggml_add(c, sum, ggml_view_2d(c, weighted, OUT, TOKENS, weighted->nb[2], u * weighted->nb[1]));

    ggml_cgraph * g = ggml_new_graph(c);
    ggml_build_forward_expand(g, sum);
    if (ggml_graph_compute_with_ctx(c, g, 1) != GGML_STATUS_SUCCESS) die("ggml could not compute the graph");

    bytes b;
    put(b, gate.data(), gate.size()); put(b, up.data(), up.size()); put(b, down.data(), down.size());
    put(b, s8.data(), s8.size()); put(b, sel, sizeof(sel)); put(b, route, sizeof(route));
    for (ggml_tensor * t : { x, x_rot, mid, mid_rot, each, sum }) put(b, t->data, ggml_nbytes(t));
    save(out + "/gyro_ffn.bin", b);
    ggml_free(c);
}

int main(int argc, char ** argv) {
    if (argc != 4) die("usage: make_tq_vectors <reference files> <fetched files> <output folder>");
    ggml_cpu_init();
    make_blocks(argv[1], argv[3]);
    make_ffn(argv[2], argv[3]);
    return 0;
}
