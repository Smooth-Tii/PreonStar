#ifndef P36_VISION_RESIDENT_H
#define P36_VISION_RESIDENT_H
/* Pure helpers for choosing between the GPU-resident vision encoder path and
 * the staged path (P36_VISION_RESIDENT=0|1|auto).  No Vulkan or engine deps;
 * unit-tested by tests/test_vision_resident.c (make check). */
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Leave headroom above the resident sidecar and activation buffers so the
 * upload does not push UMA systems (e.g. BC-250) into reclaim stalls or OOM. */
#define P36_VISION_RESIDENT_MARGIN_BYTES (512ull << 20)

/* Minimum free headroom required above the staged GPU buffers (activations +
 * g1d) so Linux UMA does not trip the global OOM killer during vision encode. */
#define P36_VISION_STAGED_MARGIN_BYTES (128ull << 20)

/* Returns 0 = force staged, 1 = force resident, -1 = auto (default). */
static inline int p36_vision_resident_mode_parse(const char *v) {
    if (!v || !v[0]) return -1;
    if (strcmp(v, "0") == 0) return 0;
    if (strcmp(v, "1") == 0) return 1;
    return -1;
}

/* Overflow-safe sum of sidecar + activations + headroom margin. */
static inline uint64_t p36_vision_resident_need_bytes(uint64_t sidecar_bytes,
                                                      uint64_t act_bytes,
                                                      uint64_t margin_bytes) {
    uint64_t need = sidecar_bytes;
    if (act_bytes > UINT64_MAX - need) return UINT64_MAX;
    need += act_bytes;
    if (margin_bytes > UINT64_MAX - need) return UINT64_MAX;
    return need + margin_bytes;
}

/* Returns 1 to attempt the resident GPU path, 0 to use the staged path.
 * In auto mode with unknown availability, keeps the existing resident-first
 * behavior (allocation failure still falls back to staged). */
static inline int p36_vision_resident_decide(int mode,
                                             uint64_t sidecar_bytes,
                                             uint64_t act_bytes,
                                             int have_avail,
                                             uint64_t avail_bytes,
                                             uint64_t *need_out) {
    uint64_t need = p36_vision_resident_need_bytes(
        sidecar_bytes, act_bytes, P36_VISION_RESIDENT_MARGIN_BYTES);
    if (need_out) *need_out = need;
    if (mode == 0) return 0;
    if (mode == 1) return 1;
    if (!have_avail) return 1;
    return avail_bytes >= need ? 1 : 0;
}

/* Floats of the first work buffer of the Qwen3-VL encoder. It holds the patch rows (1152 wide) and at the end the merged
 * rows in the width of the text model: one for four patches, so more than the patches need when that is over 4608. */
static inline uint64_t p36_vision_qwen_gx_floats(uint64_t rows, uint64_t text_embd) {
    const uint64_t patches = rows * 1152u, merged = rows / 4u * text_embd;
    return merged > patches ? merged : patches;
}

/* Pre-flight guard before allocating staged GPU vision buffers. Returns 1 if
 * the allocation fits (or availability is unknown), 0 to refuse cleanly. */
static inline int p36_vision_staged_fits(uint64_t act_bytes,
                                         uint64_t extra_bytes,
                                         int have_avail,
                                         uint64_t avail_bytes,
                                         uint64_t *need_out) {
    uint64_t need = p36_vision_resident_need_bytes(
        act_bytes, extra_bytes, P36_VISION_STAGED_MARGIN_BYTES);
    if (need_out) *need_out = need;
    if (!have_avail) return 1;
    return avail_bytes >= need ? 1 : 0;
}

/* VRAM that stays free during a CUDA encode: other programs on the GPU can grow. */
#define P36_VISION_CUDA_MARGIN_BYTES (32ull << 20)

/* CUDA: which of the 3 work buffers go to VRAM (bit i = act_bytes[i])? The others go to mapped host memory, which is
 * slower but works. scratch_bytes always needs VRAM. Returns -1 to refuse: not even the scratch fits. */
static inline int p36_vision_cuda_vram_mask(const uint64_t act_bytes[3], uint64_t scratch_bytes,
                                            int have_avail, uint64_t avail_bytes, uint64_t *need_out) {
    const uint64_t need = scratch_bytes + P36_VISION_CUDA_MARGIN_BYTES;
    if (need_out) *need_out = need;
    if (!have_avail) return 7;
    if (avail_bytes < need) return -1;
    uint64_t left = avail_bytes - need;
    int mask = 0;
    for (int i = 0; i < 3; i++)
        if (act_bytes[i] <= left) { left -= act_bytes[i]; mask |= 1 << i; }
    return mask;
}

/* Parse "MemAvailable: <n> kB" from /proc/meminfo text. Returns 1 on success. */
static inline int p36_vision_resident_parse_meminfo_avail(const char *buf,
                                                          uint64_t *avail_bytes_out) {
    if (!buf || !avail_bytes_out) return 0;
    const char *line = buf;
    while (*line) {
        if (strncmp(line, "MemAvailable:", 13) == 0) {
            const char *p = line + 13;
            while (*p == ' ' || *p == '\t') p++;
            if (!isdigit((unsigned char)*p)) return 0;
            uint64_t kb = 0;
            while (isdigit((unsigned char)*p)) {
                uint64_t d = (uint64_t)(*p - '0');
                if (kb > (UINT64_MAX - d) / 10u) return 0;
                kb = kb * 10u + d;
                p++;
            }
            if (kb > UINT64_MAX / 1024u) return 0;
            *avail_bytes_out = kb * 1024u;
            return 1;
        }
        const char *nl = strchr(line, '\n');
        if (!nl) break;
        line = nl + 1;
    }
    return 0;
}

static inline int p36_vision_resident_read_mem_avail(uint64_t *avail_bytes_out) {
    if (!avail_bytes_out) return 0;
#ifdef __linux__
    FILE *fp = fopen("/proc/meminfo", "r");
    if (!fp) return 0;
    char buf[4096];
    size_t n = fread(buf, 1, sizeof(buf) - 1, fp);
    fclose(fp);
    buf[n] = '\0';
    return p36_vision_resident_parse_meminfo_avail(buf, avail_bytes_out);
#else
    (void)avail_bytes_out;
    return 0;
#endif
}

#endif
