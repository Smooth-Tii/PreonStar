/* The routed experts of a Gyro layer on Vulkan: gate and up in TQK6, down in TQK7, 2560 -> 640 -> 2560, up to 512 experts.
 * src/exp/qfn/qfn_experts_vk.inc. Only with make P36_EXPERIMENTAL_POOL=1. All calls return 1, or 0 with a message on stderr. */
#ifndef P36_QFN_EXPERTS_H
#define P36_QFN_EXPERTS_H

#include <stdbool.h>
#include <stdint.h>

#include "p36_gpu.h"

/* A layer as it is in the file. gate, up: n_expert x mid_dim rows of in_dim weights. down: n_expert x out_dim rows of mid_dim weights. */
typedef struct {
    const uint8_t *gate, *up, *down;
    uint32_t gate_type, up_type, down_type;
    uint32_t in_dim, mid_dim, out_dim, n_expert;
} p36x_experts_file;

/* The same weights in the layout of the kernels. The file is not needed any more after p36x_experts_load. */
typedef struct {
    p36_gpu_tensor *gate_up, *down;
    uint32_t n_expert;
} p36x_experts;

int p36x_experts_load(p36x_experts *e, const p36x_experts_file *f);
void p36x_experts_free(p36x_experts *e);

/* The weights of a Gyro file are rotated, so the input of each matrix must be rotated too: signs, then the 128-wide Hadamard matrix.
 * signs: all sign vectors of the file as f32, one behind the other. in, mid: where the ones for 2560 and for 640 start. */
typedef struct {
    const p36_gpu_tensor *signs;
    uint32_t in, mid;
} p36x_rotation;

/* out[t] = sum over the n_used experts u of token t:  weights[t, u] * down(silu(gate(x[t])) * up(x[t]))
 * out, x: n_tok x 2560 f32, not rotated. selected (u32, below n_expert) and weights (f32): n_tok x n_used. n_used up to 16. */
int p36x_experts_ffn(p36_gpu_tensor *out, const p36x_experts *e, const p36x_rotation *rot, const p36_gpu_tensor *selected,
                     const p36_gpu_tensor *weights, const p36_gpu_tensor *x, uint32_t n_tok, uint32_t n_used);

#endif
