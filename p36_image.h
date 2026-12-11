#ifndef P36_IMAGE_H
#define P36_IMAGE_H

#include <stddef.h>
#include <stdint.h>

#define P36_IMAGE_MAX_ENCODED_BYTES (64u * 1024u * 1024u)
#define P36_IMAGE_MAX_DIMENSION 16384u
#define P36_IMAGE_MAX_PIXELS (64u * 1024u * 1024u)

/* Image token cap for the Qwen-VL preprocessor, in merged image tokens (one token = 32x32 px). The defaults are the
 * values this file always used (8..4096, as llama.cpp for Qwen-VL projectors); the server option and the per-request
 * field move them inside 1..P36_IMAGE_MAX_TOKENS_LIMIT. */
#define P36_IMAGE_MIN_TOKENS_DEFAULT 8u
#define P36_IMAGE_MAX_TOKENS_DEFAULT 4096u
#define P36_IMAGE_MAX_TOKENS_LIMIT   16384u

typedef struct {
    uint32_t width;
    uint32_t height;
    uint8_t *rgb;
    uint8_t fingerprint[32];
} p36_image;

typedef struct {
    uint32_t src_width;   /* decoded size before the resize (qwen3vl path), for the per-image log line */
    uint32_t src_height;
    uint32_t content_width;
    uint32_t content_height;
    uint32_t padded_width;
    uint32_t padded_height;
    uint32_t grid_width;
    uint32_t grid_height;
    uint32_t patch_count;
    uint32_t image_token_count;
    float *patches;
} p36_image_patches;

int p36_image_decode_memory(p36_image *out, const uint8_t *encoded,
                            size_t encoded_len, char *error, size_t error_cap);
int p36_image_decode_file(p36_image *out, const char *path,
                          char *error, size_t error_cap);
void p36_image_free(p36_image *image);

int p36_image_preprocess_qwen3vl(p36_image_patches *out,
                                 const p36_image *image,
                                 uint32_t max_tokens,
                                 char *error, size_t error_cap);
/* Same, with an explicit lower bound: an image below min_tokens is scaled up. */
int p36_image_preprocess_qwen3vl_ex(p36_image_patches *out,
                                    const p36_image *image,
                                    uint32_t min_tokens,
                                    uint32_t max_tokens,
                                    char *error, size_t error_cap);
/* The size computation alone (smart_resize), so a test can pin it without an image. */
int p36_image_qwen_target_size(uint32_t src_w, uint32_t src_h,
                               uint32_t min_tokens, uint32_t max_tokens,
                               uint32_t *out_w, uint32_t *out_h);
/* Cap configuration, in tokens. A request value of 0 means "not given". A request may lower the cap but is clamped to
 * the server value. */
int p36_image_cap_set_server(uint32_t min_tokens, uint32_t max_tokens);
void p36_image_cap_set_request(uint32_t request_max_tokens);
void p36_image_cap_resolve(uint32_t server_min, uint32_t server_max, uint32_t request_max,
                           uint32_t *min_out, uint32_t *max_out);
void p36_image_cap_effective(uint32_t *min_out, uint32_t *max_out);
/* An image is never shrunk further to fit the context: the request fails with a clear message instead. */
int p36_image_ctx_check(uint32_t image_tokens, int ctx_size, size_t used_tokens, char *error, size_t error_cap);
int p36_image_preprocess_inkling2v(p36_image_patches *out,
                                   const p36_image *image,
                                   uint32_t patch_size,
                                   uint32_t spatial_merge,
                                   uint32_t max_patches,
                                   char *error, size_t error_cap);
void p36_image_patches_free(p36_image_patches *patches);

#endif
