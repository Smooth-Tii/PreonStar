#ifndef P36_Q8K_STAGE_H
#define P36_Q8K_STAGE_H

/* Staging decision for the host q8_K quantizer fallback in
 * p36_gpu_quantize_q8_k_tensor().  Pure functions with no Vulkan types, so
 * a CPU-only test (tests/test_q8k_stage.c) can check them.
 *
 * The host fallback reads x and writes the q8_K output through the host
 * mapping of each tensor's root buffer.  p36 maps a buffer (tensor->data)
 * exactly when its memory type has VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
 * (p36_vk_tensor_alloc_kind_unlocked).  Private scratch from
 * p36_vk_tensor_alloc_dl_unlocked takes a DEVICE_LOCAL type that is NOT
 * host-visible, so it has no mapping.  Such a tensor goes through a
 * host-visible staging buffer and a GPU buffer copy. */

#define P36_MEM_HOST_VISIBLE_BIT 0x00000002u /* == VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT */

#define P36_Q8K_STAGE_X   1u /* copy x to a host-visible buffer before the host quantizer */
#define P36_Q8K_STAGE_OUT 2u /* quantize into a host-visible buffer, then copy it to out */

static inline int p36_mem_flags_host_mapped(unsigned mem_flags) {
    return (mem_flags & P36_MEM_HOST_VISIBLE_BIT) != 0u;
}

/* x_mapped, out_mapped: the root buffer of the tensor has a host mapping.
 * 0 means the old direct path: no staging buffer, no copy. */
static inline unsigned p36_q8k_stage_mask(int x_mapped, int out_mapped) {
    return (x_mapped ? 0u : P36_Q8K_STAGE_X) | (out_mapped ? 0u : P36_Q8K_STAGE_OUT);
}

#endif
