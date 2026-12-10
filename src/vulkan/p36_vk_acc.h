#ifndef P36_VK_ACC_H
#define P36_VK_ACC_H

/* Accumulation switches for the packed-f16 GEMMs. Pure C with no Vulkan
 * types, so a CPU-only test (tests/test_vk_acc.c) can check it.
 *
 * Per kernel family:  P36_VK_ACC_<KEY>=f16|f32   (Q8MM also takes "block")
 * Master:             P36_VK_ACC_ALL=f16|f32
 * Precedence: P36_VK_ACC_<KEY>, then P36_VK_ACC_ALL, then the default.
 * Every family defaults to f16, the existing kernels. An invalid value is
 * reported and ignored.
 *
 * When a family is f32, the loader swaps each listed default .spv to
 * <stem>_f32acc.spv (p36_vk_acc_path_for). A stem that ends in '*' is a
 * prefix. Q8MM=block has its own kernel slot (matmul_q8_0_mm_f16_block). */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { P36_ACC_F16 = 0, P36_ACC_F32 = 1, P36_ACC_BLOCK = 2 };
enum { P36_ACC_Q6K = 0, P36_ACC_Q8MM = 1 };

typedef struct {
    const char *key;
    int def;
    const char *spv[5];
} p36_vk_acc_family;

static const p36_vk_acc_family p36_vk_acc_tab[] = {
    {"Q6K",      P36_ACC_F16, {"dense_q6k_mmq"}},
    {"Q8MM",     P36_ACC_F16, {"matmul_q8_0_mm_f16"}},
    {"MOE_GU",   P36_ACC_F16, {"moe_gate_up_gemm*"}},
    {"MOE_DOWN", P36_ACC_F16, {"moe_down_gemm*"}},
    {"KQUANT",   P36_ACC_F16, {"dense_kquant_mmq"}},
    {"IQ3XXS",   P36_ACC_F16, {"dense_iq3_xxs_mmq", "dense_iq3_xxs_mmq_pair"}},
    {"IQ3S",     P36_ACC_F16, {"dense_iq3_s_mmq", "dense_iq3_s_bm64_mmq", "dense_iq3_s_mmq_r4"}},
    {"IQ4XS",    P36_ACC_F16, {"dense_iq4_xs_mmq"}},
    {"EXTRA",    P36_ACC_F16, {"dense_extra_mmq", "dense_extra_mmq_q2_0",
                               "dense_extra_mmq_pq2_0", "dense_extra_mmq_iq2s"}},
    {"Q8OUT32",  P36_ACC_F16, {"matmul_q8_0_mm_f16_out32"}},
    {"INK_GEMM", P36_ACC_F16, {"inkling2_f32_gemm"}},
    {"INK_GATE", P36_ACC_F16, {"inkling2_control_gate"}},
};
#define P36_VK_ACC_N (sizeof(p36_vk_acc_tab) / sizeof(p36_vk_acc_tab[0]))

static const char *const p36_vk_acc_names[] = {"f16", "f32", "block"};

/* -1 unset, -2 invalid, else the mode */
static int p36_vk_acc_parse(const char *v, int allow_block) {
    if (!v || !v[0]) return -1;
    if (!strcmp(v, "f16")) return P36_ACC_F16;
    if (!strcmp(v, "f32")) return P36_ACC_F32;
    if (allow_block && !strcmp(v, "block")) return P36_ACC_BLOCK;
    return -2;
}

/* Resolve every family from the environment into mode[P36_VK_ACC_N]. */
static void p36_vk_acc_resolve_env(int *mode) {
    const char *all = getenv("P36_VK_ACC_ALL");
    int m_all = p36_vk_acc_parse(all, 0);
    if (m_all == -2) fprintf(stderr, "p36: ignoring P36_VK_ACC_ALL=%s (f16|f32)\n", all);
    for (size_t i = 0; i < P36_VK_ACC_N; i++) {
        char name[48];
        snprintf(name, sizeof(name), "P36_VK_ACC_%s", p36_vk_acc_tab[i].key);
        const char *v = getenv(name);
        int m = p36_vk_acc_parse(v, i == P36_ACC_Q8MM);
        if (m == -2) fprintf(stderr, "p36: ignoring %s=%s\n", name, v);
        if (m < 0 && m_all >= 0) m = m_all;
        if (m < 0) m = p36_vk_acc_tab[i].def;
        mode[i] = m;
    }
}

/* The one startup line: "p36: accumulate: q6k=f32 q8mm=f32 moe_gu=f16 ..." */
static void p36_vk_acc_format(const int *mode, char *buf, size_t n) {
    size_t at = (size_t)snprintf(buf, n, "p36: accumulate:");
    for (size_t i = 0; i < P36_VK_ACC_N && at < n; i++) {
        at += (size_t)snprintf(buf + at, n - at, " ");
        for (const char *k = p36_vk_acc_tab[i].key; *k && at + 1 < n; k++)
            buf[at++] = (char)(*k >= 'A' && *k <= 'Z' ? *k + 32 : *k);
        if (at < n) at += (size_t)snprintf(buf + at, n - at, "=%s", p36_vk_acc_names[mode[i]]);
    }
}

/* For a default .spv path whose family is f32: malloc'd ".../<stem>_f32acc.spv".
 * Otherwise NULL. */
static char *p36_vk_acc_path_for(const int *mode, const char *path) {
    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    size_t bl = strlen(base);
    if (bl < 5 || strcmp(base + bl - 4, ".spv") || strstr(base, "_f32acc.spv")) return NULL;
    for (size_t i = 0; i < P36_VK_ACC_N; i++) {
        if (mode[i] != P36_ACC_F32) continue;
        for (size_t j = 0; j < 5 && p36_vk_acc_tab[i].spv[j]; j++) {
            const char *s = p36_vk_acc_tab[i].spv[j];
            size_t sl = strlen(s);
            int hit = s[sl - 1] == '*' ? !strncmp(base, s, sl - 1)
                                       : (bl - 4 == sl && !strncmp(base, s, sl));
            if (!hit) continue;
            size_t pl = strlen(path);
            char *out = malloc(pl + 8);
            if (!out) return NULL;
            memcpy(out, path, pl - 4);
            memcpy(out + pl - 4, "_f32acc.spv", 12);
            return out;
        }
    }
    return NULL;
}

#endif
