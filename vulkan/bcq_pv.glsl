/* BCQ v4 (-DSPINOR, "spinor_v4_2s_gl2_64"): the PV_* scale step of the bcq_moe_* shaders for pv2, pv25 and pv3.
 * v3 has one scalar scale per group of 128 weights, and its PV_* macros are in each shader. In v4 the group byte picks a 2x2 matrix, and pair = srow * M[byte] * codebook[code].
 * cb[192 + (cid - 2) * 512 + 2 * byte] holds the f16 columns (M00,M10),(M01,M11), scale step included.
 * v4 pair experts always have u8 group bytes and f16 row scales. Include it after read_scale_sel. */
vec4 read_spinor(uint base_sc, uint row, uint g, uint ng, uint rows, uint cid) {
    const uint qb = (base_sc << 2u) + row * ng + g;
    const uint q = (w1[qb >> 2u] >> ((qb & 3u) << 3u)) & 0xffu;
    const uint sb = (base_sc << 2u) + rows * ng + row * 2u;
    const f16vec2 sp = unpackFloat2x16(w1[sb >> 2u]);
    const float srow = float((row & 1u) == 0u ? sp.x : sp.y);
    const uint t = 192u + ((cid - 2u) << 9u) + (q << 1u);
    return srow * vec4(unpackHalf2x16(cb[t]), unpackHalf2x16(cb[t + 1u]));
}

#ifdef PV_GRP   /* prefill: scale the decoded pair */
#define PV_S f16vec4
#define PV_SCALE(row, g) f16vec4(read_spinor(base_sc, row, g, ng, srows, cid))
f16vec2 sp_mul(f16vec4 m, f16vec2 v) { return fma(m.xy, v.xx, m.zw * v.yy); }
#define PV_MUL(v, s) sp_mul(s, v)
#else           /* decode: scale the finished dot product; v4 needs sum(v * x) and sum(v * x.yx) */
#define PV_S vec4
#define PV_SCALE(row, g) read_spinor(base_sc, row, g, ng, srows, cid).xwyz
#define PV_MUL(s, d) dot(s, d)
#define PV_B f16vec2 b[4] = f16vec2[4](f16vec2(0.0hf), f16vec2(0.0hf), f16vec2(0.0hf), f16vec2(0.0hf));
#define PV_ACC(v, x) { const f16vec2 v_ = v, x_ = x; a[s] = fma(v_, x_, a[s]); b[s] = fma(v_, x_.yx, b[s]); }
#define PV_SUM vec4((a[0] + a[1]) + (a[2] + a[3]), (b[0] + b[1]) + (b[2] + b[3]))
#endif
