/* The hooks in src/vulkan (p36x_hook.h) and the helpers they call. */
#ifndef P36X_VK_H
#define P36X_VK_H

#include "p36x_hook.h"

#ifdef P36X_ON
#include <stdbool.h>
/* src/exp/qfn/qfn_experts_vk.inc */
static bool p36x_vk_wave32(const char *path);
static void p36x_vk_cleanup_unlocked(void);
/* src/exp/qfn/qfn_kernels_vk.inc */
static bool p36x_layer_wave32(const char *path);
static void p36x_layer_cleanup_unlocked(void);
#endif

#endif
