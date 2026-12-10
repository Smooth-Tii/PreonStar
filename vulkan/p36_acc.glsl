/* f32 accumulation for the packed-f16 GEMMs (run time: P36_VK_ACC_*).
 *
 * A shader includes this file only when it is built with -DP36_ACC_F32 (the
 * <name>_f32acc.spv set). The default build defines the f16 forms of the two
 * macros in the shader itself, under #else, so its SPIR-V is byte-identical
 * to the build before the switch existed:
 *     #define P36_ACC2 f16vec2
 *     #define P36_ACC_FMA(a, b, c) fma(a, b, c)
 *
 * P36_ACC2             type of a packed partial sum.
 * P36_ACC_FMA(a, b, c) c + a * b. The operands a and b stay f16. The product
 *                      of two f16 values is exact in f32 (11 + 11 significand
 *                      bits <= 24), so each fma rounds once, in f32
 *                      (v_fma_mix_f32 on ACO).
 * The k order and the operand rounding do not change. Only the rounding of
 * the running sum changes. */
#define P36_ACC2 vec2
#define P36_ACC_FMA(a, b, c) fma(vec2(a), vec2(b), c)
