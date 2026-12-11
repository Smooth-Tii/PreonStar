/* Wave-agnostic workgroup reductions, for the -DP36_WAVE32 SPIR-V set only.
 *
 * The wave64 kernels reduce a 64-lane workgroup with ONE subgroup op. That
 * is correct only when the workgroup is one subgroup. On a 32-lane device
 * (NVIDIA, gl_SubgroupSize 32) the same op gives one partial result per
 * subgroup, with no error. These helpers do the subgroup op, then combine
 * the per-subgroup results through shared memory.
 *
 * Requirements at the call site:
 *   - GL_KHR_shader_subgroup_basic and _arithmetic are enabled.
 *   - Every invocation of the workgroup calls the helper (uniform control
 *     flow), because the helpers contain barrier().
 *   - local_size_x <= P36_WG_MAX_LANES and local_size_y == local_size_z == 1.
 *
 * When gl_NumSubgroups == 1 the helpers return the plain subgroup result,
 * with no barrier. The leading barrier protects the scratch slots against a
 * reader of the previous call. */

#ifndef P36_WG_MAX_LANES
#define P36_WG_MAX_LANES 64u
#endif

shared float p36_wg_red_f[P36_WG_MAX_LANES];
shared uint p36_wg_red_u[P36_WG_MAX_LANES];

float p36_wg_add(float v) {
    float s = subgroupAdd(v);
    if (gl_NumSubgroups == 1u) return s;
    barrier();
    if (subgroupElect()) p36_wg_red_f[gl_SubgroupID] = s;
    barrier();
    float t = 0.0;
    for (uint i = 0u; i < gl_NumSubgroups; i++) t += p36_wg_red_f[i];
    return t;
}

float p36_wg_max(float v) {
    float s = subgroupMax(v);
    if (gl_NumSubgroups == 1u) return s;
    barrier();
    if (subgroupElect()) p36_wg_red_f[gl_SubgroupID] = s;
    barrier();
    float t = p36_wg_red_f[0];
    for (uint i = 1u; i < gl_NumSubgroups; i++) t = max(t, p36_wg_red_f[i]);
    return t;
}

uint p36_wg_min(uint v) {
    uint s = subgroupMin(v);
    if (gl_NumSubgroups == 1u) return s;
    barrier();
    if (subgroupElect()) p36_wg_red_u[gl_SubgroupID] = s;
    barrier();
    uint t = p36_wg_red_u[0];
    for (uint i = 1u; i < gl_NumSubgroups; i++) t = min(t, p36_wg_red_u[i]);
    return t;
}

/* Value of v held by local invocation src_lid, for every invocation.
 * Replaces subgroupShuffle(v, src_lid) when src_lid can be in another
 * subgroup. */
float p36_wg_bcast(float v, uint src_lid) {
    barrier();
    if (gl_LocalInvocationID.x == src_lid) p36_wg_red_f[0] = v;
    barrier();
    return p36_wg_red_f[0];
}
