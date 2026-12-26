/* Vulkan half of test_qwen4_scratch. Only the roots are fake. The device
 * handles are unique sentinels, never passed to a Vulkan function. */
#include "../src/p36_vulkan.c"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)
static uint64_t live;

p36_gpu_tensor *scratch_alloc(uint64_t bytes) {
    p36_gpu_tensor *t = calloc(1, sizeof(*t));
    CHECK(t && bytes);
    t->bytes = t->alloc_bytes = bytes;
    t->buffer = (VkBuffer)(uintptr_t)t;
    live += bytes;
    return t;
}

p36_gpu_tensor *scratch_private(uint64_t bytes) {
    p36_gpu_tensor *t = scratch_alloc(bytes);
    t->private_scratch = true;
    return t;
}

void scratch_free(p36_gpu_tensor *t) {
    if (t && !t->owner) live -= t->bytes;
    free(t);
}

int scratch_write(p36_gpu_tensor *t, uint64_t off, const void *data, uint64_t n) {
    return data && p36_gpu_tensor_range_ok(t, off, n);
}

int scratch_zero(p36_gpu_tensor *t, uint64_t off, uint64_t n) {
    return p36_gpu_tensor_range_ok(t, off, n);
}

void check_released(void) { CHECK(!live); }

void check_view(p36_gpu_tensor *view, p36_gpu_tensor *root, uint64_t off, uint64_t bytes) {
    uint64_t offset;
    VkDescriptorBufferInfo info;
    CHECK(root && !root->owner && view && view != root);
    CHECK(p36_gpu_tensor_root(view, &offset) == root && offset == off);
    CHECK(view->bytes == bytes && p36_gpu_tensor_range_ok(root, off, bytes));
    CHECK(p36_vk_descriptor_for_tensor(view, &info));
    CHECK(info.buffer == root->buffer && info.offset == off && info.range == bytes);
    /* A later read or write of the root must see the view, but an adjacent
     * interval must not conflict. Use the actual descriptor boundaries. */
    p36_vk_hazard_reset();
    const uint64_t end = info.offset + info.range;
    p36_vk_hazard_add(p36_vk_hazard_written, &p36_vk_hazard_written_n, root, offset, end);
    p36_vk_hazard_add(p36_vk_hazard_read, &p36_vk_hazard_read_n, root, offset, end);
    CHECK(p36_vk_hazard_in(p36_vk_hazard_written, p36_vk_hazard_written_n, root, 0, root->bytes));
    CHECK(p36_vk_hazard_in(p36_vk_hazard_read, p36_vk_hazard_read_n, root, end - 1, end));
    CHECK(!p36_vk_hazard_in(p36_vk_hazard_read, p36_vk_hazard_read_n, root, end, end + 1));
    if (off) CHECK(!p36_vk_hazard_in(p36_vk_hazard_written, p36_vk_hazard_written_n, root, 0, off));
    p36_vk_hazard_reset();
}

void check_separate(p36_gpu_tensor **t, size_t count) {
    for (size_t i = 0; i < count; i++)
        for (size_t j = 0; j < i; j++)
            if (t[i] && t[j]) CHECK(p36_gpu_tensor_root(t[i], NULL) != p36_gpu_tensor_root(t[j], NULL));
}

void check_masks(void) {
    p36_vk_qwen4_init_kernels_unlocked();
    CHECK(p36_vk_q4_ple_gate.write_mask == ((1u << 6) | (1u << 7)));
    CHECK(p36_vk_q4_ple_conv.write_mask == (1u << 3));
    CHECK(p36_vk_q4_hc_mean.write_mask == (1u << 2));
    CHECK(p36_vk_qsa_attn_sparse.write_mask == (1u << 5));
}
