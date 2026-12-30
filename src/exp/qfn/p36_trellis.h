/* The trellis formats TQK6 and TQK7 of Gyro GGUFs: decoding on the CPU, and the repacking for the GPU kernels. No engine, no GPU.
 *
 * A block holds 128 weights: an fp16 scale, then 32 * KB bits (KB = 6 or 7) as little-endian dwords. State t (0..31) is the 15 bits at bit
 * (31 - t) * KB of that string, which wraps around. A hash of the state picks two pairs of fp16 values out of the codebook of 2048 pairs.
 * Steps and tables were traced in https://github.com/agentionai/llama.cpp at dc255f2a4b6e4211b555b0c05260b2523281f314. */
#ifndef P36_TRELLIS_H
#define P36_TRELLIS_H

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "p36_quant.h"

enum {
    P36X_TENSOR_TQK6 = 145,
    P36X_TENSOR_TQK7 = 146,
    P36X_TQ_BLOCK = 128,               /* weights per block */
    P36X_TQK6_BYTES = 2 + 4 * 6,
    P36X_TQK7_BYTES = 2 + 4 * 7,
    P36X_TQ_STATE_BITS = 15,
};

/* the same lines as in the shaders */
static const uint32_t p36x_tq_codebook[2048] = {
#include "vulkan/exp/trellis_codebook.inc"
};

/* n weights, a multiple of 128. codebook = p36x_tq_codebook. False: not one of the two types, or another length. */
static inline bool p36x_tq_decode(uint32_t type, const uint32_t *codebook, const uint8_t *src, float *dst, uint64_t n) {
    const uint32_t kb = type == P36X_TENSOR_TQK6 ? 6u : 7u;
    if ((type != P36X_TENSOR_TQK6 && type != P36X_TENSOR_TQK7) || n % P36X_TQ_BLOCK != 0) return false;
    for (uint64_t i = 0; i < n / P36X_TQ_BLOCK; i++, src += 2u + 4u * kb) {
        uint16_t d16;
        uint32_t w[8];                 /* one dword more, for the wrap */
        memcpy(&d16, src, 2);
        memcpy(w, src + 2, 4u * kb);
        w[kb] = w[0];
        const float d = p36_quant_f16_to_f32(d16);
        for (uint32_t t = 0; t < 32u; t++) {
            const uint32_t at = (31u - t) * kb;
            const uint64_t two = w[at >> 5] | (uint64_t)w[(at >> 5) + 1u] << 32;
            const uint32_t h = (uint32_t)(two >> (at & 31u) & ((1u << P36X_TQ_STATE_BITS) - 1u)) * 0x9e3779b1u;
            const uint32_t pair[2] = { codebook[h >> 21], codebook[(h >> 10) & 2047u] };
            for (uint32_t p = 0; p < 2u; p++) {
                *dst++ = d * p36_quant_f16_to_f32((uint16_t)pair[p]);
                *dst++ = d * p36_quant_f16_to_f32((uint16_t)(pair[p] >> 16));
            }
        }
    }
    return true;
}

/* ---- The layout of the kernels, docs/exp/TQK_REPACK_LAYOUT.md. Bits are moved, never changed. One expert: rows in tiles of 64. ---- */

static inline uint64_t p36x_repack_gate_up_bytes(uint32_t rows, uint32_t nb) { return (uint64_t)(rows / 64u) * nb * 3328u; }
static inline uint64_t p36x_repack_down_bytes(uint32_t rows) { return (uint64_t)(rows / 64u) * 9984u; }

/* gate and up of one expert: rows (a multiple of 64) x nb blocks of TQK6 each */
static inline void p36x_repack_gate_up(uint8_t *dst, const uint8_t *gate, const uint8_t *up, uint32_t rows, uint32_t nb) {
    for (uint32_t row = 0; row < rows; row++) {
        const uint32_t lane = row & 63u;
        uint8_t *tile = dst + (uint64_t)(row >> 6) * nb * 3328u;
        for (uint32_t b = 0; b < nb; b++, gate += P36X_TQK6_BYTES, up += P36X_TQK6_BYTES) {
            uint8_t rec[48], *to = tile + b * 3328u;
            memcpy(rec, gate + 2, 24);
            memcpy(rec + 24, up + 2, 24);
            for (uint32_t c = 0; c < 3u; c++) memcpy(to + c * 1024u + lane * 16u, rec + c * 16u, 16);
            memcpy(to + 3072u + lane * 4u, gate, 2);
            memcpy(to + 3072u + lane * 4u + 2u, up, 2);
        }
    }
}

/* down of one expert: rows (a multiple of 64) x 5 blocks of TQK7 */
static inline void p36x_repack_down(uint8_t *dst, const uint8_t *down, uint32_t rows) {
    for (uint32_t row = 0; row < rows; row++) {
        const uint32_t lane = row & 63u;
        uint8_t *tile = dst + (uint64_t)(row >> 6) * 9984u;
        uint8_t bits[9 * 16] = { 0 }, scales[3 * 4] = { 0 };
        for (uint32_t b = 0; b < 5u; b++, down += P36X_TQK7_BYTES) {
            memcpy(scales + b * 2u, down, 2);
            memcpy(bits + b * 28u, down + 2, 28);
        }
        for (uint32_t c = 0; c < 9u; c++) memcpy(tile + c * 1024u + lane * 16u, bits + c * 16u, 16);
        for (uint32_t c = 0; c < 3u; c++) memcpy(tile + 9216u + c * 256u + lane * 4u, scales + c * 4u, 4);
    }
}

#endif
