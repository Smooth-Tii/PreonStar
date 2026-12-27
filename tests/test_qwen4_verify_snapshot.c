/* CPU-only test of the real speculative snapshot code. Discard the unused
 * engine entry points so only the two tensor operations below are needed.
 * cc -O1 -D_GNU_SOURCE -std=c99 -ffunction-sections -fdata-sections -I. -Isrc \
 *    -Isrc/core -Isrc/server -Isrc/agent -Isrc/vulkan -Ithird_party \
 *    tests/test_qwen4_verify_snapshot.c -Wl,--gc-sections -lm -pthread -o /tmp/snapshot
 */
#include "../src/p36.c"

struct p36_gpu_tensor { unsigned char row[P36_QWEN4_BOUNDARY_DIM * sizeof(float)]; };

uint64_t p36_gpu_tensor_bytes(const p36_gpu_tensor *t) { return sizeof(t->row); }

int p36_gpu_tensor_copy(p36_gpu_tensor *dst, uint64_t to, const p36_gpu_tensor *src,
                        uint64_t from, uint64_t n) {
    if (!dst || !src || to || from || n != sizeof(src->row)) return 0;
    memcpy(dst->row, src->row, n);
    return 1;
}

int main(void) {
    p36_vulkan_runtime rt = {0};
    p36_gpu_tensor last, scratch, before;
    const uint32_t hi = P36_N_LAYER;
    rt.mtp_enabled = true;
    rt.q4_last_h = &last;
    rt.q4_mtp_h_in = &scratch;
    memset(&before, 0x12, sizeof(before));
    last = before;
    /* Last attention layer only. No QSA or other snapshots are needed. */
    if (!p36_vulkan_spec_frontier_snapshot_range(&rt, hi - 1, hi)) return 1;
    memset(&last, 0x34, sizeof(last));  /* adopt a committed verify row */
    if (!p36_vulkan_spec_frontier_restore_range(&rt, hi - 1, hi)) return 1;
    if (memcmp(&before, &last, sizeof(last))) {
        fputs("zero-row rewind kept the discarded MTP hidden state\n", stderr);
        return 1;
    }
    return 0;
}
