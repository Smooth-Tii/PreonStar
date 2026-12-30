/* The trellis of TQ2_T, TQK6 and TQK7 for a shader: a 15-bit state gives four weights, before the scale of the block.
 * Include this file after the layout of the workgroup and call trellis_init() first. */
#ifndef TRELLIS_GLSL
#define TRELLIS_GLSL

const uint trellis_codebook[2048] = {
#include "trellis_codebook.inc"
};

/* 8 KiB in shared memory: one 32-bit load gives two weights */
shared uint trellis_lut[2048];

void trellis_init(void) {
    [[unroll]] for (uint i = 0u; i < 2048u; i += gl_WorkGroupSize.x) {
        const uint idx = i + gl_LocalInvocationIndex.x;
        trellis_lut[idx] = trellis_codebook[idx];
    }
    barrier();
}

const uint TRELLIS_STATE = 0x7fffu;
const uint TRELLIS_HASH = 0x9e3779b1u;

vec4 trellis_step(uint s) {
    const uint h = (s & TRELLIS_STATE) * TRELLIS_HASH;
    return vec4(unpackHalf2x16(trellis_lut[h >> 21u]), unpackHalf2x16(trellis_lut[(h >> 10u) & 2047u]));
}

/* State t of a block: 15 bits at bit (31 - t) * KB of the cyclic 32 * KB bit string in its KB dwords. */
#define TRELLIS_OFF(KB, t) ((31u - (t)) * (KB))
#define TRELLIS_DW(KB, t) (TRELLIS_OFF(KB, t) >> 5u)
#define TRELLIS_SH(KB, t) (TRELLIS_OFF(KB, t) & 31u)
/* lo, hi: dwords TRELLIS_DW and (TRELLIS_DW + 1) % KB */
#define TRELLIS_CUT(KB, t, lo, hi) \
    ((TRELLIS_SH(KB, t) > 17u ? (((lo) >> TRELLIS_SH(KB, t)) | ((hi) << ((32u - TRELLIS_SH(KB, t)) & 31u))) \
                              : ((lo) >> TRELLIS_SH(KB, t))) & TRELLIS_STATE)

#endif
