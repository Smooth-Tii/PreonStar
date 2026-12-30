/* Vision resident vs staged auto-selection and P36_VISION_RESIDENT override.
 * Pure helpers only: no model, no GPU. */
#include <stdint.h>
#include <stdio.h>
#include "../src/p36_vision_resident.h"

static int fails, total;
#define CHECK(c, msg) do { total++; if (!(c)) { fprintf(stderr, "FAIL: %s\n", msg); fails++; } } while (0)

int main(void) {
    /* Env parsing */
    CHECK(p36_vision_resident_mode_parse(NULL) == -1, "NULL -> auto");
    CHECK(p36_vision_resident_mode_parse("") == -1, "empty -> auto");
    CHECK(p36_vision_resident_mode_parse("auto") == -1, "auto -> auto");
    CHECK(p36_vision_resident_mode_parse("0") == 0, "0 -> force staged");
    CHECK(p36_vision_resident_mode_parse("1") == 1, "1 -> force resident");
    CHECK(p36_vision_resident_mode_parse("2") == -1, "unknown -> auto");

    const uint64_t mib = 1024ull * 1024ull;
    const uint64_t sidecar = 586ull * mib;
    const uint64_t act = 100ull * mib;
    uint64_t need = 0;

    /* Exact boundary in auto mode */
    const uint64_t want_need = sidecar + act + P36_VISION_RESIDENT_MARGIN_BYTES;
    CHECK(p36_vision_resident_decide(-1, sidecar, act, 1, want_need - 1u, &need) == 0 && need == want_need,
          "auto: 1 byte short -> staged");
    CHECK(p36_vision_resident_decide(-1, sidecar, act, 1, want_need, &need) == 1 && need == want_need,
          "auto: exact fit -> resident");
    CHECK(p36_vision_resident_decide(-1, sidecar, act, 1, want_need + 256ull * mib, NULL) == 1,
          "auto: ample headroom -> resident");

    /* BC-250 scenarios: 64K ctx (~1.2 GiB avail) vs tight 90K ctx (~0.85 GiB avail) */
    CHECK(p36_vision_resident_decide(-1, sidecar, 90ull * mib, 1, 1208ull * mib, NULL) == 1,
          "auto: BC-250 64K headroom -> resident");
    CHECK(p36_vision_resident_decide(-1, sidecar, 90ull * mib, 1, 870ull * mib, NULL) == 0,
          "auto: BC-250 90K tight headroom -> staged");
    /* Huge A4 page pushes activations past headroom */
    CHECK(p36_vision_resident_decide(-1, sidecar, 700ull * mib, 1, 1208ull * mib, NULL) == 0,
          "auto: huge A4 activations on tight UMA -> staged");

    /* Explicit overrides ignore headroom */
    CHECK(p36_vision_resident_decide(0, sidecar, act, 1, 64ull * 1024ull * mib, NULL) == 0,
          "force 0 with 64 GiB avail -> staged");
    CHECK(p36_vision_resident_decide(1, sidecar, act, 1, 128ull * mib, NULL) == 1,
          "force 1 with 128 MiB avail -> resident");

    /* Unknown availability preserves resident-first default */
    CHECK(p36_vision_resident_decide(-1, sidecar, act, 0, 0, NULL) == 1,
          "auto with unknown avail -> resident");

    /* Overflow safety */
    CHECK(p36_vision_resident_need_bytes(UINT64_MAX - 10u, 100u, 1u) == UINT64_MAX,
          "need_bytes saturates on sidecar+act overflow");
    CHECK(p36_vision_resident_need_bytes(10u, 10u, UINT64_MAX) == UINT64_MAX,
          "need_bytes saturates on margin overflow");
    CHECK(p36_vision_resident_decide(-1, UINT64_MAX, 1u, 1, 1024ull * mib, &need) == 0 && need == UINT64_MAX,
          "auto with overflow need -> staged");

    /* Staged pre-flight guard */
    const uint64_t g1d = 12ull * mib;
    const uint64_t s_need = 125ull * mib + g1d + P36_VISION_STAGED_MARGIN_BYTES;
    CHECK(p36_vision_staged_fits(125ull * mib, g1d, 1, 12ull * mib, &need) == 0 && need == s_need,
          "staged: 12 MiB avail (17:04 OOM repro) -> refuse");
    CHECK(p36_vision_staged_fits(125ull * mib, g1d, 1, s_need - 1u, NULL) == 0,
          "staged: 1 byte short -> refuse");
    CHECK(p36_vision_staged_fits(125ull * mib, g1d, 1, s_need, NULL) == 1,
          "staged: exact fit -> allow");
    CHECK(p36_vision_staged_fits(125ull * mib, g1d, 0, 0, NULL) == 1,
          "staged: unknown avail -> allow");
    CHECK(p36_vision_staged_fits(UINT64_MAX, g1d, 1, 1024ull * mib, &need) == 0 && need == UINT64_MAX,
          "staged: overflow need -> refuse");

    /* CUDA: 1400 tokens with 216 MiB free (needed 282 before) keeps two buffers in VRAM and moves the widest one to the host */
    const uint64_t work[3] = { 25ull * mib, 25ull * mib, 92ull * mib }, scr = 87ull * mib;
    CHECK(p36_vision_cuda_vram_mask(work, scr, 1, 216ull * mib, &need) == 3 && need == scr + P36_VISION_CUDA_MARGIN_BYTES,
          "cuda: 216 MiB -> the wide buffer in host memory");
    CHECK(p36_vision_cuda_vram_mask(work, scr, 1, need + 142ull * mib, NULL) == 7, "cuda: exact fit -> all in VRAM");
    CHECK(p36_vision_cuda_vram_mask(work, scr, 1, need, NULL) == 0, "cuda: scratch only -> all in host memory");
    CHECK(p36_vision_cuda_vram_mask(work, scr, 1, need - 1u, NULL) == -1, "cuda: scratch does not fit -> refuse");
    CHECK(p36_vision_cuda_vram_mask(work, scr, 0, 0, NULL) == 7, "cuda: unknown avail -> all in VRAM");

    /* First work buffer: 1024 patches, 256 merged rows. The 27B text model is 5120 wide, more than 4 * 1152. */
    CHECK(p36_vision_qwen_gx_floats(1024u, 5120u) >= 256u * 5120u, "work buffer holds the merged rows of the 27B");
    CHECK(p36_vision_qwen_gx_floats(1024u, 2048u) == 1024u * 1152u, "work buffer holds the patch rows");

    /* /proc/meminfo parser */
    uint64_t avail = 0;
    const char *sample =
        "MemTotal:       15564800 kB\n"
        "MemFree:         2048000 kB\n"
        "MemAvailable:    1234567 kB\n"
        "Buffers:          123456 kB\n";
    CHECK(p36_vision_resident_parse_meminfo_avail(sample, &avail) == 1 && avail == 1234567ull * 1024ull,
          "parse MemAvailable kB -> bytes");
    CHECK(p36_vision_resident_parse_meminfo_avail("MemTotal: 100 kB\n", &avail) == 0,
          "missing MemAvailable -> 0");
    CHECK(p36_vision_resident_parse_meminfo_avail("MemAvailable: bad\n", &avail) == 0,
          "malformed MemAvailable -> 0");
    CHECK(p36_vision_resident_parse_meminfo_avail("MemAvailable: 999999999999999999999 kB\n", &avail) == 0,
          "overflow MemAvailable -> 0");

    printf("test_vision_resident: %d/%d passed\n", total - fails, total);
    return fails ? 1 : 0;
}
