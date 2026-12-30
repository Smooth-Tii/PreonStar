/* The numbers for tests/exp/qfn_layers.c, made by the original program on the CPU: https://github.com/agentionai/llama.cpp at
 * dc255f2a4b6e4211b555b0c05260b2523281f314. No line of this project is in the calculation. The CPU code of the original rounds the inputs of
 * its products to 8 bits, and behind the first layers that alone is an error of 3 to 7 percent. qfn_reference.patch makes the products of
 * the same rows in f32, and changes nothing else. Build it there, not here:
 *
 *   patch -p1 < qfn_reference.patch
 *   cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS=-DEXACT_DOTS -DGGML_CPU_REPACK=OFF -DGGML_LLAMAFILE=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF && cmake --build build -j
 *   g++ -O2 -std=c++17 qfn_reference.cpp -Iinclude -Iggml/include -Lbuild/bin -lllama -lggml -lggml-base -Wl,-rpath,build/bin -o qfn_reference
 *   export GGML_CPU_TILED_MM=0          another way through the products, with 8-bit inputs only
 *   ./qfn_reference CUT.gguf short.ref 40 && ./qfn_reference CUT.gguf long.ref 2300
 *
 * CUT.gguf comes from scripts/exp/qfn_cut.py. One prompt of N tokens in one step, then 4 tokens one by one. File: int32 magic, N, single
 * steps, kept rows, layers, floats per row, vocabulary, then the N + 4 tokens, then for each kept row (the last 8 of the prompt and the
 * single steps) the 4 streams behind every layer, and the logits. All f32. */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "ggml-backend.h"
#include "llama.h"

static const int KEEP = 8, SINGLE = 4;
static int n_layer;
static std::vector<std::vector<float>> behind;                      // per layer: the kept rows of the last step
static int keep_now;

static bool on_tensor(ggml_tensor *t, bool ask, void *) {
    int il = -1;
    if (sscanf(t->name, "l_last-%d", &il) != 1 || strchr(t->name, ' ')) return !ask;
    if (ask) return true;
    const size_t row = (size_t)(t->ne[0] * t->ne[1]);               // 2560 x 4 streams x tokens. The last layer has the kept rows only
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) { fprintf(stderr, "%s: unexpected layout\n", t->name); exit(1); }
    std::vector<float> &v = behind[(size_t)il];
    v.resize(row * (size_t)keep_now);
    ggml_backend_tensor_get(t, v.data(), ((size_t)t->ne[2] - (size_t)keep_now) * row * 4, v.size() * 4);
    return true;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: qfn_reference MODEL OUT TOKENS\n"); return 2; }
    const int n = atoi(argv[3]);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model *m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 1;
    n_layer = llama_model_n_layer(m);
    behind.resize((size_t)n_layer);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = cp.n_ubatch = 4096;
    cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
    cp.cb_eval = on_tensor;
    llama_context *c = llama_init_from_model(m, cp);
    if (!c) return 1;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(m));

    std::vector<llama_token> tok;                                    // no text: every row of the table and every expert can come up
    uint32_t x = 12345;
    for (int i = 0; i < n + SINGLE; i++) { x = x * 1664525u + 1013904223u; tok.push_back((llama_token)((x >> 8) % 100000u)); }
    tok[(size_t)n - 5] = 248044;                                     // end of text: cuts the n-grams behind it

    FILE *f = fopen(argv[2], "wb");
    if (!f) return 1;
    const int32_t width = 4 * llama_model_n_embd(m), head[7] = { 0x524e4651, n, SINGLE, KEEP + SINGLE, n_layer, width, n_vocab };
    fwrite(head, 4, 7, f);
    fwrite(tok.data(), 4, tok.size(), f);
    llama_batch b = llama_batch_init(n, 0, 1);
    for (int at = 0, k = n; at < n + SINGLE; at += k, k = 1) {
        keep_now = at ? 1 : KEEP;
        b.n_tokens = k;
        for (int i = 0; i < k; i++) {
            b.token[i] = tok[(size_t)(at + i)]; b.pos[i] = at + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0;
            b.logits[i] = i >= k - keep_now;
        }
        if (llama_decode(c, b) != 0) { fprintf(stderr, "decode failed at %d\n", at); return 1; }
        for (int r = 0; r < keep_now; r++) {
            for (int il = 0; il < n_layer; il++) fwrite(behind[(size_t)il].data() + (size_t)r * (size_t)width, 4, (size_t)width, f);
            const float *l = llama_get_logits_ith(c, k - keep_now + r);
            int best = 0;
            for (int i = 1; i < n_vocab; i++) if (l[i] > l[best]) best = i;
            fwrite(l, 4, (size_t)n_vocab, f);
            printf("row %d: best token %d, %.4f\n", at + k - keep_now + r, best, l[best]);
        }
    }
    return fclose(f) != 0;
}
