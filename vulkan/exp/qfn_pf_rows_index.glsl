/* Where qfn_pf_expert_rows.comp finds a block in the repacked banks (docs/exp/TQK_REPACK_LAYOUT.md), and how it cuts out the states.
 * Valid GLSL and valid C: tests/exp/test_qfn_experts.c checks the repacking of src/exp/qfn/p36_trellis.h with these functions. */
#ifndef QFN_PF_ROWS_INDEX_GLSL
#define QFN_PF_ROWS_INDEX_GLSL

/* gate and up: 10 tiles per expert, 20 blocks of 208 uvec4 per tile. chunk 0..2. Index of a uvec4. */
uint qr_gu_q(uint expert, uint tile, uint b, uint chunk, uint lane) {
    return ((expert * 10u + tile) * 20u + b) * 208u + chunk * 64u + lane;
}
/* index of the dword gate scale | up scale << 16 */
uint qr_gu_sc(uint expert, uint tile, uint b, uint lane) {
    return (((expert * 10u + tile) * 20u + b) * 208u + 192u) * 4u + lane;
}
/* down: 40 tiles per expert, 624 uvec4 per tile: 9 chunks of 64 uvec4, then 3 x 64 dwords with the scales. Block b holds the dwords
 * 7b .. 7b + 6, which lie in at most three chunks: qr_dn_chunk(b, 0..2), the first dword at position 7b & 3. Block 4 needs two. */
uint qr_dn_chunk(uint b, uint i) {
    const uint u = ((7u * b) >> 2u) + i;
    return u < 8u ? u : 8u;
}
uint qr_dn_q(uint expert, uint tile, uint chunk, uint lane) {
    return (expert * 40u + tile) * 624u + chunk * 64u + lane;
}
uint qr_dn_sc(uint expert, uint tile, uint b, uint lane) {
    return (expert * 40u + tile) * 2496u + 2304u + (b >> 1u) * 64u + lane;
}

/* The 8 states of slice ks (t = 8 ks .. 8 ks + 7) lie in 64 bits that start at bit (24 - 8 ks) * kb of the cyclic 32 kb-bit string in
 * the dwords 0 .. kb - 1. Part 0 is the low half of that window, part 1 the high half. */
uint qr_win_dw(uint kb, uint ks, uint i) { return ((((24u - 8u * ks) * kb) >> 5u) + i) % kb; }
uint qr_win_sh(uint kb, uint ks) { return ((24u - 8u * ks) * kb) & 31u; }
uint qr_fsh(uint lo, uint hi, uint sh) { return sh == 0u ? lo : ((lo >> sh) | (hi << ((32u - sh) & 31u))); }
/* state kk of a slice, 15 bits */
uint qr_state(uint kb, uint lo, uint hi, uint kk) {
    const uint sh = (7u - kk) * kb;
    return (sh >= 32u ? hi >> (sh & 31u) :
            sh <= 17u ? lo >> (sh & 31u) :
                        ((lo >> (sh & 31u)) | (hi << ((32u - sh) & 31u)))) & 0x7fffu;
}
#endif
