/* CPU-only test of the q8_K host-fallback staging decision
 * (src/vulkan/p36_q8k_stage.h).  It feeds memory-type flag tables, picks
 * the memory type the way the p36 allocators do, and checks which tensors
 * the host fallback must stage.
 *
 * Flag tables:
 *   V100 (NVIDIA 580, measured with vulkaninfo on orch2, 2026-12-04):
 *     types 7..10 = DL, HV|HC, HV|HC|HCACHED, DL|HV|HC.
 *   BC-250 (RADV, split heap, unified heap off): DL, DL|HV|HC, HV|HC,
 *     HV|HC|HCACHED.  From RADV radv_physical_device_init_mem_types, not
 *     measured in this test.
 *   UMA-only: every type is host-visible (no DL-only type).
 *
 * Allocator models (src/vulkan/vk_02, vk_03):
 *   host tensor (activations, staging): first HV|HC|HCACHED, else HV|HC.
 *   private scratch (q8_K output): first DL type WITHOUT HV, else the host
 *     tensor rule.  With --quality, scratch uses the host tensor rule. */
#include <stdio.h>
#include "p36_q8k_stage.h"

#define DL 0x1u
#define HV P36_MEM_HOST_VISIBLE_BIT
#define HC 0x4u
#define HCACHED 0x8u

typedef struct {
    const char *name;
    unsigned n;
    unsigned flags[8];
} mem_table;

static int pick(const mem_table *t, unsigned want, unsigned avoid) {
    for (unsigned i = 0; i < t->n; i++)
        if ((t->flags[i] & want) == want && (t->flags[i] & avoid) == 0) return (int)i;
    return -1;
}

static int pick_host(const mem_table *t) {
    int i = pick(t, HV | HC | HCACHED, 0);
    return i >= 0 ? i : pick(t, HV | HC, 0);
}

static int pick_scratch(const mem_table *t, int quality) {
    if (quality) return pick_host(t);
    int i = pick(t, DL, HV);
    return i >= 0 ? i : pick_host(t);
}

static int failures;

static void check(const mem_table *t, int quality, unsigned want_mask) {
    int xi = pick_host(t);
    int oi = pick_scratch(t, quality);
    unsigned got = p36_q8k_stage_mask(p36_mem_flags_host_mapped(t->flags[xi]),
                                      p36_mem_flags_host_mapped(t->flags[oi]));
    int ok = got == want_mask;
    if (!ok) failures++;
    printf("%-8s quality=%d x_type=%d out_type=%d stage_mask=%u want=%u %s\n",
           t->name, quality, xi, oi, got, want_mask, ok ? "ok" : "FAIL");
}

int main(void) {
    static const mem_table v100 = {"V100", 4, {DL, HV | HC, HV | HC | HCACHED, DL | HV | HC}};
    static const mem_table bc250 = {"BC-250", 4, {DL, DL | HV | HC, HV | HC, HV | HC | HCACHED}};
    static const mem_table uma = {"UMA-only", 2, {DL | HV | HC, DL | HV | HC | HCACHED}};

    /* Direct mask cases. */
    if (p36_q8k_stage_mask(1, 1) != 0u) failures++;
    if (p36_q8k_stage_mask(0, 1) != P36_Q8K_STAGE_X) failures++;
    if (p36_q8k_stage_mask(1, 0) != P36_Q8K_STAGE_OUT) failures++;
    if (p36_q8k_stage_mask(0, 0) != (P36_Q8K_STAGE_X | P36_Q8K_STAGE_OUT)) failures++;

    /* V100: q8 scratch lands in DL-only type 0 here (type 7 on the card):
     * the WA arm failure of stage 3.  The new path stages out. */
    check(&v100, 0, P36_Q8K_STAGE_OUT);
    check(&v100, 1, 0u);
    /* BC-250: the scratch also lands in a DL-only type, so IF the host
     * fallback runs (GPU quantizer env off), it stages too.  In the default
     * config the GPU quantizer returns first and the fallback never runs. */
    check(&bc250, 0, P36_Q8K_STAGE_OUT);
    check(&bc250, 1, 0u);
    /* A device with only host-visible types never stages. */
    check(&uma, 0, 0u);
    check(&uma, 1, 0u);

    printf("test_q8k_stage: %s (%d failures)\n", failures ? "FAIL" : "ok", failures);
    return failures ? 1 : 0;
}
