/* CPU-only test of the accumulation switches (src/vulkan/p36_vk_acc.h):
 * the startup line for the default, the master, a per-kernel override,
 * the precedence, and the .spv path swap. With a
 * directory argument (the vulkan/ shader dir) it also checks that, with
 * every family on f32, a default .spv maps to an existing <stem>_f32acc.spv
 * exactly when that file is in the directory. */
#include <dirent.h>
#include <sys/stat.h>
#include "p36_vk_acc.h"

static int fails;

static void clear_env(void) {
    unsetenv("P36_VK_ACC_ALL");
    for (size_t i = 0; i < P36_VK_ACC_N; i++) {
        char name[48];
        snprintf(name, sizeof(name), "P36_VK_ACC_%s", p36_vk_acc_tab[i].key);
        unsetenv(name);
    }
}

/* env: "NAME=value;NAME=value" */
static void check_line(const char *env, const char *want) {
    char buf[512], line[512];
    int mode[P36_VK_ACC_N];
    clear_env();
    snprintf(buf, sizeof(buf), "%s", env);
    for (char *t = strtok(buf, ";"); t; t = strtok(NULL, ";")) {
        char *eq = strchr(t, '=');
        *eq = 0;
        setenv(t, eq + 1, 1);
    }
    p36_vk_acc_resolve_env(mode);
    p36_vk_acc_format(mode, line, sizeof(line));
    int ok = !strcmp(line, want);
    fails += !ok;
    printf("%s [%s]\n  %s\n", ok ? "ok  " : "FAIL", env[0] ? env : "defaults", line);
    if (!ok) printf("  want %s\n", want);
}

static void check_path(const int *mode, const char *path, const char *want) {
    char *got = p36_vk_acc_path_for(mode, path);
    int ok = want ? (got && !strcmp(got, want)) : !got;
    fails += !ok;
    printf("%s %s -> %s\n", ok ? "ok  " : "FAIL", path, got ? got : "(default)");
    free(got);
}

#define L_HEAD "p36: accumulate:"
#define L_ALL(m) " q6k=" m " q8mm=" m " moe_gu=" m " moe_down=" m " kquant=" m " iq3xxs=" m \
    " iq3s=" m " iq4xs=" m " extra=" m " q8out32=" m " ink_gemm=" m " ink_gate=" m

int main(int argc, char **argv) {
    /* every family defaults to f16 (the existing kernels) */
    check_line("", L_HEAD L_ALL("f16"));
    check_line("P36_VK_ACC_ALL=f32", L_HEAD L_ALL("f32"));
    check_line("P36_VK_ACC_ALL=f16", L_HEAD L_ALL("f16"));
    check_line("P36_VK_ACC_MOE_GU=f32",
               L_HEAD " q6k=f16 q8mm=f16 moe_gu=f32 moe_down=f16 kquant=f16 iq3xxs=f16"
               " iq3s=f16 iq4xs=f16 extra=f16 q8out32=f16 ink_gemm=f16 ink_gate=f16");
    /* precedence: per-kernel > master > default */
    check_line("P36_VK_ACC_ALL=f32;P36_VK_ACC_IQ3S=f16",
               L_HEAD " q6k=f32 q8mm=f32 moe_gu=f32 moe_down=f32 kquant=f32 iq3xxs=f32"
               " iq3s=f16 iq4xs=f32 extra=f32 q8out32=f32 ink_gemm=f32 ink_gate=f32");
    check_line("P36_VK_ACC_Q8MM=block",
               L_HEAD " q6k=f16 q8mm=block moe_gu=f16 moe_down=f16 kquant=f16 iq3xxs=f16"
               " iq3s=f16 iq4xs=f16 extra=f16 q8out32=f16 ink_gemm=f16 ink_gate=f16");
    check_line("P36_VK_ACC_ALL=f32;P36_VK_ACC_Q8MM=block",
               L_HEAD " q6k=f32 q8mm=block moe_gu=f32 moe_down=f32 kquant=f32 iq3xxs=f32"
               " iq3s=f32 iq4xs=f32 extra=f32 q8out32=f32 ink_gemm=f32 ink_gate=f32");
    /* invalid values are ignored (a warning goes to stderr); block is Q8MM only */
    check_line("P36_VK_ACC_ALL=fp32;P36_VK_ACC_KQUANT=block;P36_VK_ACC_Q6K=fast",
               L_HEAD L_ALL("f16"));

    int all32[P36_VK_ACC_N], def[P36_VK_ACC_N];
    for (size_t i = 0; i < P36_VK_ACC_N; i++) { all32[i] = P36_ACC_F32; def[i] = p36_vk_acc_tab[i].def; }
    check_path(all32, "vulkan/moe_gate_up_gemm_iq3s_t16.spv", "vulkan/moe_gate_up_gemm_iq3s_t16_f32acc.spv");
    check_path(all32, "vulkan/moe_down_gemm.spv", "vulkan/moe_down_gemm_f32acc.spv");
    check_path(all32, "vulkan/dense_iq3_s_mmq_r4.spv", "vulkan/dense_iq3_s_mmq_r4_f32acc.spv");
    check_path(all32, "vulkan/inkling2_control_gate.spv", "vulkan/inkling2_control_gate_f32acc.spv");
    check_path(all32, "vulkan/dense_q6k_mmq.spv", "vulkan/dense_q6k_mmq_f32acc.spv");
    check_path(all32, "vulkan/matmul_q8_0_mm_f16.spv", "vulkan/matmul_q8_0_mm_f16_f32acc.spv");
    check_path(all32, "vulkan/matmul_q8_0_mm_f16_block.spv", NULL);
    check_path(all32, "vulkan/dense_extra_mmq_ptq1_0.spv", NULL);
    check_path(all32, "vulkan/inkling2_f32_gemm_exact.spv", NULL);
    check_path(all32, "vulkan/inkling2_control_gate_decode.spv", NULL);
    check_path(all32, "vulkan/inkling2_moe_down_gemm_q5_0.spv", NULL);
    check_path(all32, "vulkan/dense_kquant_mmq_f32acc.spv", NULL);
    check_path(def, "vulkan/dense_kquant_mmq.spv", NULL);
    check_path(def, "vulkan/matmul_q8_0_mm_f16.spv", NULL);

    if (argc > 1) {
        DIR *d = opendir(argv[1]);
        if (!d) { printf("FAIL cannot open %s\n", argv[1]); return 1; }
        int mapped = 0, variants = 0, bad = 0;
        struct dirent *e;
        while ((e = readdir(d))) {
            size_t n = strlen(e->d_name);
            if (n < 5 || strcmp(e->d_name + n - 4, ".spv")) continue;
            char path[1024], want[1024];
            struct stat st;
            snprintf(path, sizeof(path), "%s/%s", argv[1], e->d_name);
            if (strstr(e->d_name, "_f32acc.spv")) { variants++; continue; }
            snprintf(want, sizeof(want), "%s/%.*s_f32acc.spv", argv[1], (int)(n - 4), e->d_name);
            char *got = p36_vk_acc_path_for(all32, path);
            int has = stat(want, &st) == 0;
            if ((got != NULL) != has || (got && strcmp(got, want))) {
                bad++;
                printf("FAIL %s maps to %s, variant file %s\n", path, got ? got : "(default)", has ? "exists" : "missing");
            }
            mapped += got != NULL;
            free(got);
        }
        closedir(d);
        fails += bad || mapped != variants;
        printf("%s %s: %d default .spv map to f32acc, %d _f32acc.spv files, %d mismatches\n",
               (bad || mapped != variants) ? "FAIL" : "ok  ", argv[1], mapped, variants, bad);
    }
    printf("test_vk_acc: %s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
