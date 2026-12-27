/* Run the real runtime constructor and destructor without model data or a
 * device. The companion translation unit supplies byte-counting roots and
 * checks views with the Vulkan descriptor and hazard code. */
#define p36_gpu_init scratch_init
#define p36_gpu_attn_fused_enabled scratch_fused
#define p36_gpu_tensor_alloc scratch_alloc
#define p36_gpu_tensor_alloc_scratch scratch_private
#define p36_gpu_tensor_alloc_uninitialized scratch_alloc
#define p36_gpu_tensor_alloc_readback scratch_alloc
#define p36_gpu_tensor_free scratch_free
#define p36_gpu_tensor_write scratch_write
#define p36_gpu_tensor_fill_zero scratch_zero
#include "../src/p36.c"

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)
int scratch_init(void) { return 1; }
bool scratch_fused(void) { return true; }
void check_view(p36_gpu_tensor *view, p36_gpu_tensor *root, uint64_t off, uint64_t bytes);
void check_separate(p36_gpu_tensor **t, size_t count);
void check_released(void);
void check_mapped_root(p36_gpu_tensor *t);
void check_masks(void);

static void exercise(uint32_t cap, uint32_t lo, uint32_t hi, bool draft, bool quality, bool seal) {
    p36_vulkan_runtime *rt = p36_vulkan_runtime_create(79872, cap, draft, false, quality, false,
        seal ? P36_KV_CACHE_SEALKV4 : P36_KV_CACHE_Q8_0,
        seal ? P36_KV_CACHE_SEALKV2 : P36_KV_CACHE_Q4_0, lo, hi, 0, NULL);
    CHECK(rt);
    const uint64_t hc = (uint64_t)P36_Q4_HC * P36_N_EMBD * sizeof(float);
    check_view(rt->q4_gate, rt->attn_qg, 0, cap * hc);
    check_view(rt->recur_qkv, rt->attn_qg, 0, cap * hc);
    check_view(rt->q4_v, rt->recur_v, 0, (uint64_t)cap * P36_N_EMBD * sizeof(float));
    if (lo <= P36_Q4_PLE_LAYER && hi > P36_Q4_PLE_LAYER) {
        CHECK(p36_gpu_tensor_bytes(rt->q4_seq) == (cap + 9) * hc);
        check_view(rt->recur_conv, rt->q4_seq, 0, cap * hc);
    } else {
        CHECK(!rt->q4_seq && p36_gpu_tensor_bytes(rt->recur_conv) == cap * hc);
    }
    const uint64_t qk = (uint64_t)cap * P36_N_SSM_INNER * sizeof(float);
    const char *env = getenv("P36_VK_GPU_RECURRENT");
    if (quality || (env && env[0] == '0')) {
        check_mapped_root(rt->recur_q);
        check_mapped_root(rt->recur_k);
        CHECK(rt->recur_q != rt->recur_k);
    } else {
        CHECK(p36_gpu_tensor_bytes(rt->q4_xn) == 2 * qk);
        check_view(rt->recur_q, rt->q4_xn, 0, qk);
        check_view(rt->recur_k, rt->q4_xn, qk, qk);
    }
    /* Keep live values and persistent history out of the shared intervals. */
    p36_gpu_tensor *distinct[] = {
        rt->q4_gate, rt->q4_xn, rt->q4_x, rt->q4_v, rt->recur_conv,
        rt->q4_ple_state, rt->q4_ple_spec_seq, rt->q4_ple_spec_state, rt->q4_mtp_x,
        rt->q4_last_h, rt->norm, rt->hidden, rt->next_hidden
    };
    check_separate(distinct, sizeof(distinct) / sizeof(*distinct));
    p36_vulkan_runtime_free(rt);
    check_released();
}

int main(void) {
    g_p36_shape = P36_SHAPE_QWEN4EXP;
    check_masks();
    CHECK(unsetenv("P36_VK_GPU_RECURRENT") == 0);
    const unsigned caps[] = {1, 4, 16, 64, 512, 1024};
    const unsigned stages[][2] = {{0, 40}, {0, 1}, {1, 21}, {21, 40}};
    for (size_t i = 0; i < sizeof(caps) / sizeof(*caps); i++)
        for (size_t j = 0; j < sizeof(stages) / sizeof(*stages); j++)
            for (int mode = 0; mode < 3; mode++)
                for (int draft = 0; draft <= 1; draft++)
                    exercise(caps[i], stages[j][0], stages[j][1], draft, mode == 1, mode == 2);
    CHECK(setenv("P36_VK_GPU_RECURRENT", "0", 1) == 0);
    exercise(1024, 0, 40, true, false, false);
    puts("test_qwen4_scratch: ok");
    return 0;
}
