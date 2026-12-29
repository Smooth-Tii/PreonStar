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

/* The last uses of host-written weight buffers, so p36_gpu_tensor_wait() can wait for one buffer, not for the stream. */
static struct {
    const p36_gpu_tensor *root[P36_CU_FENCES];
    uint32_t n;
} p36_cu_uses;

static int p36_cu_mark_used(const p36_gpu_tensor *t) {
    const uint32_t i = p36_cu_uses.n++ % P36_CU_FENCES;
    p36_cu_uses.root[i] = p36_gpu_tensor_root(t, NULL);
    return p36_cu_fence_record(i);
}

static int p36_cu_wait_used(const p36_gpu_tensor *t) {
    const p36_gpu_tensor *root = p36_gpu_tensor_root(t, NULL);
    for (uint32_t k = 1; k <= P36_CU_FENCES; k++) { /* newest first */
        const uint32_t i = (p36_cu_uses.n - k) % P36_CU_FENCES;
        if (root && p36_cu_uses.root[i] == root) return p36_cu_fence_wait(i);
    }
    return p36_cu_sync(); /* the use is older than the ring */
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

static void p36_cu_fill_step_args(p36_cu_step_args *st, uint32_t pos0, uint32_t rope_pos0, uint32_t n_tok) {
    memset(st, 0, sizeof(*st));
    const uint32_t kv_max = pos0 + n_tok;
    const uint32_t p_last = kv_max - 1u;
    const uint32_t n_full = (p_last + 1u) >> 2u;
    const uint32_t n_sel = n_full < 512u ? n_full : 512u;
    const uint32_t n_spans = kv_max >= 512u ? 16u : 8u;
    st->pos0 = pos0;
    st->rope_pos0 = rope_pos0;
    st->kv_max = kv_max;
    st->qsa_n_sel_tok = (n_sel << 2u) + ((p_last + 1u) & 3u);
    st->dense_span_keys = (((kv_max + n_spans - 1u) / n_spans) + 3u) & ~3u;
}

bool p36_gpu_cuda_graphs_active(void) {
    return p36_cu_on() && p36_cu_graphs_enabled() != 0;
}

int p36_gpu_cuda_graph_try_launch(uint64_t key_hi, uint64_t key_lo,
                                  uint32_t pos0, uint32_t rope_pos0, uint32_t n_tok,
                                  p36_gpu_tensor *out_a, p36_gpu_tensor *out_b, p36_gpu_tensor *out_c) {
    if (!p36_cu_on()) return 0;
    p36_cu_graph_key key = { key_hi, key_lo };
    p36_cu_step_args st;
    p36_cu_fill_step_args(&st, pos0, rope_pos0, n_tok);
    pthread_mutex_lock(&p36_vk_mu);
    p36_cu_state.x.root = NULL;
    int rc = p36_cu_graph_try_launch(&key, &st);
    if (rc == 1) {
        if (out_a) p36_cu_mark_written(out_a);
        if (out_b) p36_cu_mark_written(out_b);
        if (out_c) p36_cu_mark_written(out_c);
        p36_cu_state.x.root = NULL;
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return rc;
}

int p36_gpu_cuda_graph_begin_capture(uint32_t pos0, uint32_t rope_pos0, uint32_t n_tok) {
    if (!p36_cu_on()) return 0;
    p36_cu_step_args st;
    p36_cu_fill_step_args(&st, pos0, rope_pos0, n_tok);
    pthread_mutex_lock(&p36_vk_mu);
    p36_cu_state.x.root = NULL;
    int rc = p36_cu_graph_begin_capture(&st, n_tok);
    pthread_mutex_unlock(&p36_vk_mu);
    return rc;
}

int p36_gpu_cuda_graph_end_capture(uint64_t key_hi, uint64_t key_lo, int abort_capture,
                                   p36_gpu_tensor *out_a, p36_gpu_tensor *out_b, p36_gpu_tensor *out_c) {
    if (!p36_cu_on()) return 0;
    p36_cu_graph_key key = { key_hi, key_lo };
    pthread_mutex_lock(&p36_vk_mu);
    p36_cu_state.x.root = NULL;
    int rc = p36_cu_graph_end_capture(&key, abort_capture);
    if (rc == 1 && !abort_capture) {
        if (out_a) p36_cu_mark_written(out_a);
        if (out_b) p36_cu_mark_written(out_b);
        if (out_c) p36_cu_mark_written(out_c);
        p36_cu_state.x.root = NULL;
    }
    pthread_mutex_unlock(&p36_vk_mu);
    return rc;
}
#else
void p36_gpu_select_cuda(bool on) { (void)on; }
bool p36_gpu_cuda_selected(void) { return false; }
static inline bool p36_cu_on(void) { return false; }
bool p36_gpu_cuda_graphs_active(void) { return false; }
int p36_gpu_cuda_graph_try_launch(uint64_t key_hi, uint64_t key_lo,
                                  uint32_t pos0, uint32_t rope_pos0, uint32_t n_tok,
                                  p36_gpu_tensor *out_a, p36_gpu_tensor *out_b, p36_gpu_tensor *out_c) {
    (void)key_hi; (void)key_lo; (void)pos0; (void)rope_pos0; (void)n_tok;
    (void)out_a; (void)out_b; (void)out_c;
    return 0;
}
int p36_gpu_cuda_graph_begin_capture(uint32_t pos0, uint32_t rope_pos0, uint32_t n_tok) {
    (void)pos0; (void)rope_pos0; (void)n_tok;
    return 0;
}
int p36_gpu_cuda_graph_end_capture(uint64_t key_hi, uint64_t key_lo, int abort_capture,
                                   p36_gpu_tensor *out_a, p36_gpu_tensor *out_b, p36_gpu_tensor *out_c) {
    (void)key_hi; (void)key_lo; (void)abort_capture; (void)out_a; (void)out_b; (void)out_c;
    return 0;
}
#endif
