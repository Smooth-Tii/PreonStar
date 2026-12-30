/* What the two shaders share that take the best groups of 4 tokens: the TOP groups with the largest scores, the smaller index wins a tie.
 * The result is always in the order of the text. All in integers, so it is the same for every subgroup size. */
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer Scores { float scores[]; };
layout(std430, binding = 1) writeonly buffer Sel { uint sel[]; };               /* 4 TOP + 3 cells per token */
layout(std430, binding = 2) writeonly buffer SelCount { uint sel_count[]; };

const uint TOP = 512u;

shared uint s_a[64];
shared uint s_b[64];
shared uint s_hist[2048];
shared uint s_digit;
shared uint s_need;
shared uint s_out_strict;
shared uint s_out_tie;

uint thread(void) { return gl_SubgroupID * gl_SubgroupSize + gl_SubgroupInvocationID; }

/* a score as an integer with the same order */
uint key_of(uint at) {
    const float f = scores[at];
    const uint u = floatBitsToUint(f == 0.0 ? 0.0 : f);
    return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}

/* sum over the workgroup */
uint wg_sum(uint v) {
    const uint s = subgroupAdd(v);
    if (subgroupElect()) s_a[gl_SubgroupID] = s;
    barrier();
    uint tot = 0u;
    for (uint i = 0u; i < gl_NumSubgroups; i++) tot += s_a[i];
    barrier();
    return tot;
}

/* The largest digit with count(digits >= it) >= need goes to s_digit, need - count(digits > it) to s_need. Thread i has the counts
 * hv[0 .. n) of the digits (255 - i) * n and up. All counts together must be >= need. */
void find_digit(uint hv[8], uint n, uint need) {
    const uint b0 = (255u - thread()) * n;
    uint sum = 0u;
    for (uint j = 0u; j < n; j++) sum += hv[j];
    uint incl = subgroupInclusiveAdd(sum);
    const uint all = subgroupAdd(sum);
    if (subgroupElect()) s_a[gl_SubgroupID] = all;
    barrier();
    for (uint s = 0u; s < gl_SubgroupID; s++) incl += s_a[s];
    uint acc = incl - sum;
    if (acc < need && need <= incl) {
        for (int j = int(n) - 1; j >= 0; j--) {
            if (acc + hv[j] >= need) {
                s_digit = b0 + uint(j);
                s_need = need - acc;
                break;
            }
            acc += hv[j];
        }
    }
    barrier();
}

void put(uint sel_at, uint group) {
    for (uint i = 0u; i < 4u; i++) sel[sel_at + i] = group * 4u + i;
}

/* Up to 256 groups in ascending order, thread() = place of the group. Better than thresh: from s_out_strict on. Equal: behind all better
 * ones, from s_out_tie on, as long as there is room. */
void write_groups(uint sel_base, uint group, bool strict, bool tie, uint n_strict) {
    const uint a = subgroupExclusiveAdd(strict ? 1u : 0u), b = subgroupExclusiveAdd(tie ? 1u : 0u);
    const uint na = subgroupAdd(strict ? 1u : 0u), nb = subgroupAdd(tie ? 1u : 0u);
    if (subgroupElect()) {
        s_a[gl_SubgroupID] = na;
        s_b[gl_SubgroupID] = nb;
    }
    barrier();
    uint at_strict = s_out_strict + a, at_tie = s_out_tie + b;
    for (uint s = 0u; s < gl_SubgroupID; s++) {
        at_strict += s_a[s];
        at_tie += s_b[s];
    }
    if (strict) put(sel_base + at_strict * 4u, group);
    else if (tie && at_tie < TOP - n_strict) put(sel_base + (n_strict + at_tie) * 4u, group);
    barrier();
    if (gl_LocalInvocationID.x == 0u) {
        for (uint s = 0u; s < gl_NumSubgroups; s++) {
            s_out_strict += s_a[s];
            s_out_tie += s_b[s];
        }
    }
    barrier();
}

/* the open group at the end is always read */
void write_tail(uint t, uint sel_base, uint pos, uint n_groups) {
    const uint tid = gl_LocalInvocationID.x, start = n_groups * 4u, len = pos + 1u - start;
    if (tid < len) sel[sel_base + TOP * 4u + tid] = start + tid;
    if (tid == 0u) sel_count[t] = TOP * 4u + len;
}

/* no more groups than TOP: all cells */
void write_all(uint t, uint sel_base, uint pos) {
    for (uint c = gl_LocalInvocationID.x; c <= pos; c += 256u) sel[sel_base + c] = c;
    if (gl_LocalInvocationID.x == 0u) sel_count[t] = pos + 1u;
}
