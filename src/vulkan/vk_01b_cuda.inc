/* Standalone native CUDA backend glue (WITH_CUDA=1, --cuda or P36_CUDA_BACKEND=1).
 * Zero Vulkan initialization or Vulkan<->CUDA semaphore switching when active;
 * zero overhead or export flags on Generic Vulkan when inactive. */
#ifdef P36_HAVE_CUDA
#include "p36_cuda.h"

static struct {
    bool selected; /* set by --cuda before p36_gpu_init() */
    bool active;   /* true after p36_gpu_init() opened standalone CUDA */
    struct {
        const p36_gpu_tensor *root;
        uint64_t off, gen;
        uint32_t M, K, rot, signs_off;
    } x;
} p36_cu_state;

static p36_gpu_tensor *p36_gpu_tensor_root(const p36_gpu_tensor *tensor, uint64_t *offset);

void p36_gpu_select_cuda(bool on) {
    p36_cu_state.selected = on;
}

bool p36_gpu_cuda_selected(void) {
    if (p36_cu_state.selected) return true;
    const char *env = getenv("P36_CUDA_BACKEND");
    return env && env[0] && env[0] != '0';
}

static inline bool p36_cu_on(void) {
    return p36_cu_state.active;
}

static inline void *p36_cu_ptr(const p36_gpu_tensor *t) {
    uint64_t off = 0;
    p36_gpu_tensor *root = p36_gpu_tensor_root(t, &off);
    return (root && root->cuda_ptr) ? (unsigned char *)root->cuda_ptr + off : NULL;
}

static inline void p36_cu_mark_written(const p36_gpu_tensor *t) {
    p36_gpu_tensor *root = p36_gpu_tensor_root(t, NULL);
    if (!root) return;
    root->gpu_written = true;
    root->write_gen = ++p36_vk_write_gen_next;
    if (p36_cu_state.x.root == root) p36_cu_state.x.root = NULL;
}

static p36_gpu_tensor *p36_cu_tensor_alloc_unlocked(uint64_t bytes, bool clear, bool host_read) {
    p36_gpu_tensor *tensor = calloc(1, sizeof(*tensor));
    if (!tensor) return NULL;
    tensor->bytes = bytes;
    tensor->alloc_bytes = bytes ? p36_round_up_u64(bytes, 4) : 4;
    tensor->memory_bytes = tensor->alloc_bytes;
    if (host_read) {
        void *hptr = NULL, *dptr = NULL;
        if (!p36_cu_alloc_mapped(tensor->alloc_bytes, clear ? 1 : 0, &hptr, &dptr)) {
            free(tensor);
            return NULL;
        }
        tensor->data = (unsigned char *)hptr;
        tensor->cuda_ptr = dptr;
        tensor->device_local = false;
    } else {
        void *dptr = p36_cu_alloc_vram(tensor->alloc_bytes, clear ? 1 : 0);
        if (!dptr) {
            free(tensor);
            return NULL;
        }
        tensor->data = NULL;
        tensor->cuda_ptr = dptr;
        tensor->device_local = true;
    }
    p36_gpu_live_bytes += bytes;
    if (p36_gpu_live_bytes > p36_gpu_peak_bytes) p36_gpu_peak_bytes = p36_gpu_live_bytes;
    return tensor;
}

static void p36_cu_tensor_free_unlocked(p36_gpu_tensor *root) {
    if (p36_cu_state.x.root == root) p36_cu_state.x.root = NULL;
    if (root->data) {
        p36_cu_free_mapped(root->data);
        root->data = NULL;
        root->cuda_ptr = NULL;
    } else if (root->cuda_ptr) {
        p36_cu_free_vram(root->cuda_ptr);
        root->cuda_ptr = NULL;
    }
}
#else
void p36_gpu_select_cuda(bool on) { (void)on; }
bool p36_gpu_cuda_selected(void) { return false; }
static inline bool p36_cu_on(void) { return false; }
#endif
