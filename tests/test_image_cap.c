/* Image token cap: pins the smart_resize size computation at the default and at a raised cap, the cap resolver (server
 * option, per-request clamp, min clamp), the option setter and the context-budget error.  No model, no GPU.
 * Expected sizes come from an independent float64 re-implementation of smart_resize (factor 32, round half to even). */
#include <stdio.h>
#include <string.h>
#include "../p36_image.h"

static int fails, total;
#define CHECK(c, msg) do { total++; if (!(c)) { fprintf(stderr, "FAIL: %s\n", msg); fails++; } } while (0)

static void size_case(const char *name, uint32_t w, uint32_t h, uint32_t min_tok, uint32_t max_tok,
                      uint32_t want_w, uint32_t want_h, uint32_t want_tokens) {
    uint32_t ow = 0, oh = 0;
    char msg[160];
    int ok = p36_image_qwen_target_size(w, h, min_tok, max_tok, &ow, &oh);
    snprintf(msg, sizeof(msg), "%s: %ux%u -> got %ux%u (%u tok), want %ux%u (%u tok)", name, w, h, ow, oh,
             (ow / 32u) * (oh / 32u), want_w, want_h, want_tokens);
    CHECK(ok && ow == want_w && oh == want_h && (ow / 32u) * (oh / 32u) == want_tokens, msg);
}

int main(void) {
    /* the defaults are unchanged: 8..4096 tokens */
    CHECK(P36_IMAGE_MIN_TOKENS_DEFAULT == 8u, "default min = 8 tokens");
    CHECK(P36_IMAGE_MAX_TOKENS_DEFAULT == 4096u, "default max = 4096 tokens");
    {
        uint32_t mn = 0, mx = 0;
        p36_image_cap_effective(&mn, &mx);
        CHECK(mn == 8u && mx == 4096u, "effective cap before any option is 8..4096");
    }

    /* A4 page 2480x3508: downscaled at the default cap, kept whole at a raised cap */
    size_case("A4 at default 4096 cap", 2480, 3508, 8, 4096, 1696, 2432, 4028);
    size_case("A4 at 16384 cap", 2480, 3508, 8, 16384, 2496, 3520, 8580);
    size_case("A4 at 1000 cap", 2480, 3508, 8, 1000, 832, 1184, 962);
    /* below the cap nothing changes */
    size_case("1024x768 at default cap", 1024, 768, 8, 4096, 1024, 768, 768);
    /* small image scaled up to the minimum */
    size_case("10x10 at min 8", 10, 10, 8, 4096, 96, 96, 9);
    size_case("10x10 at min 64", 10, 10, 64, 4096, 256, 256, 64);
    size_case("213x301 at min 64", 213, 301, 64, 16384, 224, 320, 70);
    /* huge image clamps to the cap */
    size_case("8000x8000 at default cap", 8000, 8000, 8, 4096, 2048, 2048, 4096);
    {
        uint32_t ow = 0, oh = 0;
        CHECK(p36_image_qwen_target_size(8000, 8000, 8, 16384, &ow, &oh) &&
              (ow / 32u) * (oh / 32u) <= 16384u && (ow / 32u) * (oh / 32u) > 16000u &&
              ow % 32u == 0 && oh % 32u == 0, "8000x8000 at 16384 cap: multiple of 32, near the cap, not above");
        /* extreme aspect keeps at least one 32 block per side */
        CHECK(p36_image_qwen_target_size(16384, 8, 0, 16384, &ow, &oh) && ow >= 32u && oh >= 32u &&
              (ow / 32u) * (oh / 32u) <= 16384u, "16384x8 stays valid");
    }
    /* invalid parameters */
    {
        uint32_t ow, oh;
        CHECK(!p36_image_qwen_target_size(0, 10, 0, 16, &ow, &oh), "zero width rejected");
        CHECK(!p36_image_qwen_target_size(10, 10, 100, 16, &ow, &oh), "min > max rejected");
        CHECK(!p36_image_qwen_target_size(10, 10, 0, 0, &ow, &oh), "max 0 rejected");
        CHECK(!p36_image_qwen_target_size(10, 10, 0, 16385, &ow, &oh), "cap above the limit rejected");
    }

    /* resolution: a request lowers the cap, never raises it above the server value */
    {
        uint32_t mn, mx;
        p36_image_cap_resolve(8, 4096, 0, &mn, &mx);
        CHECK(mn == 8 && mx == 4096, "no request field: server cap");
        p36_image_cap_resolve(8, 16384, 4096, &mn, &mx);
        CHECK(mn == 8 && mx == 4096, "request lowers the cap");
        p36_image_cap_resolve(8, 4096, 16384, &mn, &mx);
        CHECK(mn == 8 && mx == 4096, "request above the server option is clamped to it");
        p36_image_cap_resolve(64, 16384, 16, &mn, &mx);
        CHECK(mn == 16 && mx == 16, "min follows a request max below it");
    }
    /* server option setter: validation and effect */
    {
        uint32_t mn, mx;
        CHECK(!p36_image_cap_set_server(8, 0), "server max 0 rejected");
        CHECK(!p36_image_cap_set_server(8, 16385), "server max above 16384 rejected");
        CHECK(!p36_image_cap_set_server(100, 50), "server min > max rejected");
        p36_image_cap_effective(&mn, &mx);
        CHECK(mn == P36_IMAGE_MIN_TOKENS_DEFAULT && mx == P36_IMAGE_MAX_TOKENS_DEFAULT,
              "defaults survive rejected settings");
        CHECK(p36_image_cap_set_server(64, 16384), "server 64..16384 accepted");
        p36_image_cap_effective(&mn, &mx);
        CHECK(mn == 64 && mx == 16384, "server option takes effect");
        p36_image_cap_set_request(32768);
        p36_image_cap_effective(&mn, &mx);
        CHECK(mx == 16384, "request above the server value is clamped");
        p36_image_cap_set_request(1000);
        p36_image_cap_effective(&mn, &mx);
        CHECK(mx == 1000 && mn == 64, "request 1000 lowers");
        p36_image_cap_set_request(0);
        p36_image_cap_set_server(P36_IMAGE_MIN_TOKENS_DEFAULT, P36_IMAGE_MAX_TOKENS_DEFAULT);
    }
    /* context budget: clear error, no silent shrink */
    {
        char err[160] = {0};
        CHECK(p36_image_ctx_check(8580, 32768, 1000, err, sizeof(err)) && !err[0], "image fits: ok, no error");
        CHECK(!p36_image_ctx_check(8580, 8192, 100, err, sizeof(err)), "image does not fit: refused");
        CHECK(!strcmp(err, "image needs 8580 tokens, context has 8092 left"), err);
        CHECK(!p36_image_ctx_check(64, 100, 500, err, sizeof(err)) &&
              !strcmp(err, "image needs 64 tokens, context has 0 left"), "prompt already over the context: 0 left");
        CHECK(p36_image_ctx_check(100, 200, 100, err, sizeof(err)), "exact fit passes");
    }

    printf("image cap tests: %d/%d passed\n", total - fails, total);
    return fails ? 1 : 0;
}
