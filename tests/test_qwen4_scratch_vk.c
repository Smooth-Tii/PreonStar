/* Vulkan half of test_qwen4_scratch. Only the roots are fake. The device
 * handles are unique sentinels, never passed to a Vulkan function. */
#define vkCreateBuffer scratch_create_buffer
#define vkDestroyBuffer scratch_destroy_buffer
#define vkUnmapMemory scratch_unmap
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

void check_mapped_root(p36_gpu_tensor *t) {
    CHECK(t && !t->owner && !t->private_scratch);
}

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

/* Seed the x16 allocation and fail the first new allocation, before the
 * dispatcher can reach a device. The grouped path should go straight to
 * half scratch when the float output fits in the down destination. */
static VkDeviceSize requested;

VKAPI_ATTR VkResult VKAPI_CALL scratch_create_buffer(VkDevice device, const VkBufferCreateInfo *info,
        const VkAllocationCallbacks *allocator, VkBuffer *buffer) {
    (void)device; (void)allocator; (void)buffer;
    CHECK(requested == 0);
    requested = info->size;
    return VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

static void check_moe(uint32_t rows, uint32_t slots, uint32_t width, bool reuse) {
    p36_gpu_tensor tensor = { .bytes = 1ull << 32 };
    p36_vk.ready = true;
    p36_vk_bcq.moe[0] = (p36_vk_bcq_moe_entry){ .ready = true, .K = 2048, .I = width };
    p36_vk_bcq.cb_gu = p36_vk_bcq.cb_dn = p36_vk_bcq.x16_buf = &tensor;
    p36_vk_bcq.x16_bytes = tensor.bytes;
    requested = 0;
    CHECK(!p36_gpu_bcq_moe_tensor(&tensor, &tensor, &tensor, &tensor, NULL, NULL, 0, slots, rows));
    CHECK(requested == (uint64_t)rows * slots * width * (reuse ? sizeof(uint16_t) : sizeof(float)));
    p36_vk.ready = false;
    p36_vk_bcq.cb_gu = p36_vk_bcq.cb_dn = p36_vk_bcq.x16_buf = NULL;
    p36_vk_bcq.x16_bytes = 0;
    p36_vk_bcq.moe[0] = (p36_vk_bcq_moe_entry){0};
}

VKAPI_ATTR void VKAPI_CALL scratch_destroy_buffer(VkDevice device, VkBuffer buffer, const VkAllocationCallbacks *allocator) {
    (void)device; (void)buffer; (void)allocator;
}

VKAPI_ATTR void VKAPI_CALL scratch_unmap(VkDevice device, VkDeviceMemory memory) {
    (void)device; (void)memory;
}

/* The live byte count drops once per pooled tensor: when it enters the pool, not when it is evicted or drained. */
static void check_pool_bytes(void) {
    static unsigned char mapped;
    for (int private_scratch = 0; private_scratch <= 1; private_scratch++) {
        const uint32_t n = 3 + (private_scratch ? P36_VK_PRIVATE_POOL_CAP : P36_VK_POOL_CAP);
        p36_gpu_live_bytes = 1000;
        for (uint32_t i = 0; i < n; i++) {
            p36_gpu_tensor *t = scratch_alloc(64);
            t->private_scratch = private_scratch;
            t->data = &mapped;
            p36_gpu_live_bytes += t->bytes;
            p36_vk_tensor_retire_unlocked(t);
            CHECK(p36_gpu_live_bytes == 1000);
        }
        CHECK(p36_vk_pools_drain_unlocked() && p36_gpu_live_bytes == 1000);
    }
    p36_gpu_live_bytes = live = 0;
}

void check_masks(void) {
    check_pool_bytes();
    p36_vk_bcq_init_kernels_unlocked();
    CHECK(p36_vk_bcq.moe_gu_grp.write_mask == (1u << 6));
    CHECK(p36_vk_bcq.wht32.write_mask == (1u << 2));
    CHECK(p36_vk_bcq.moe_dn_grp.write_mask == (1u << 7));
    CHECK(p36_vk_bcq.moe_reduce.write_mask == (1u << 1));
    CHECK(p36_vk_bcq.moe_reduce_tail.write_mask == (1u << 1));
    check_moe(1024, 8, 512, true);
    check_moe(16, 16, 2048, true);
    check_moe(15, 8, 512, false);
    check_moe(16, 17, 512, false);
    check_moe(16, 8, 4096, false);

    p36_vk_qwen4_init_kernels_unlocked();
    CHECK(p36_vk_q4_ple_gate.write_mask == ((1u << 6) | (1u << 7)));
    CHECK(p36_vk_q4_ple_conv.write_mask == (1u << 3));
    CHECK(p36_vk_q4_hc_mean.write_mask == (1u << 2));
    CHECK(p36_vk_qsa_attn_sparse.write_mask == (1u << 5));
}
