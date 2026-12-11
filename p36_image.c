#include "p36_image.h"

#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define JPEG_IMPLEMENTATION
#define PNG_IMPLEMENTATION
#include "third_party/iris/jpeg.h"
#include "third_party/iris/png.h"

typedef struct {
    uint32_t state[8];
    uint64_t bytes;
    uint8_t block[64];
    size_t used;
} p36_sha256;

static const uint32_t p36_sha256_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

static uint32_t p36_rotr32(uint32_t value, unsigned bits) {
    return (value >> bits) | (value << (32u - bits));
}

static void p36_sha256_block(p36_sha256 *sha, const uint8_t block[64]) {
    uint32_t w[64];
    for (unsigned i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               (uint32_t)block[i * 4 + 3];
    }
    for (unsigned i = 16; i < 64; i++) {
        uint32_t s0 = p36_rotr32(w[i - 15], 7) ^ p36_rotr32(w[i - 15], 18) ^
                      (w[i - 15] >> 3);
        uint32_t s1 = p36_rotr32(w[i - 2], 17) ^ p36_rotr32(w[i - 2], 19) ^
                      (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = sha->state[0], b = sha->state[1];
    uint32_t c = sha->state[2], d = sha->state[3];
    uint32_t e = sha->state[4], f = sha->state[5];
    uint32_t g = sha->state[6], h = sha->state[7];
    for (unsigned i = 0; i < 64; i++) {
        uint32_t s1 = p36_rotr32(e, 6) ^ p36_rotr32(e, 11) ^ p36_rotr32(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t t1 = h + s1 + ch + p36_sha256_k[i] + w[i];
        uint32_t s0 = p36_rotr32(a, 2) ^ p36_rotr32(a, 13) ^ p36_rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = s0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    sha->state[0] += a; sha->state[1] += b;
    sha->state[2] += c; sha->state[3] += d;
    sha->state[4] += e; sha->state[5] += f;
    sha->state[6] += g; sha->state[7] += h;
}

static void p36_sha256_init(p36_sha256 *sha) {
    static const uint32_t initial[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    memcpy(sha->state, initial, sizeof(initial));
    sha->bytes = 0;
    sha->used = 0;
}

static void p36_sha256_update(p36_sha256 *sha, const void *data, size_t len) {
    const uint8_t *p = data;
    sha->bytes += len;
    while (len) {
        size_t take = 64 - sha->used;
        if (take > len) take = len;
        memcpy(sha->block + sha->used, p, take);
        sha->used += take;
        p += take;
        len -= take;
        if (sha->used == 64) {
            p36_sha256_block(sha, sha->block);
            sha->used = 0;
        }
    }
}

static void p36_sha256_final(p36_sha256 *sha, uint8_t out[32]) {
    uint64_t bits = sha->bytes * 8u;
    sha->block[sha->used++] = 0x80;
    if (sha->used > 56) {
        memset(sha->block + sha->used, 0, 64 - sha->used);
        p36_sha256_block(sha, sha->block);
        sha->used = 0;
    }
    memset(sha->block + sha->used, 0, 56 - sha->used);
    for (unsigned i = 0; i < 8; i++) {
        sha->block[63 - i] = (uint8_t)(bits >> (i * 8));
    }
    p36_sha256_block(sha, sha->block);
    for (unsigned i = 0; i < 8; i++) {
        out[i * 4] = (uint8_t)(sha->state[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(sha->state[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(sha->state[i] >> 8);
        out[i * 4 + 3] = (uint8_t)sha->state[i];
    }
}

static void p36_image_error(char *error, size_t cap, const char *message) {
    if (!error || cap == 0) return;
    snprintf(error, cap, "%s", message);
}

static uint16_t p36_exif_u16(const uint8_t *p, int little) {
    return little ? (uint16_t)(p[0] | (p[1] << 8))
                  : (uint16_t)((p[0] << 8) | p[1]);
}

static uint32_t p36_exif_u32(const uint8_t *p, int little) {
    if (little) {
        return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
               ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    }
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static int p36_jpeg_orientation(const uint8_t *data, size_t len) {
    size_t pos = 2;
    while (pos + 4 <= len && data[pos] == 0xff) {
        uint8_t marker = data[pos + 1];
        pos += 2;
        if (marker == 0xd8 || (marker >= 0xd0 && marker <= 0xd9)) continue;
        if (pos + 2 > len) break;
        size_t segment = ((size_t)data[pos] << 8) | data[pos + 1];
        if (segment < 2 || segment > len - pos) break;
        if (marker == 0xe1 && segment >= 14 &&
            memcmp(data + pos + 2, "Exif\0\0", 6) == 0) {
            const uint8_t *tiff = data + pos + 8;
            size_t tiff_len = segment - 8;
            if (tiff_len < 8) break;
            int little = tiff[0] == 'I' && tiff[1] == 'I';
            int big = tiff[0] == 'M' && tiff[1] == 'M';
            if ((!little && !big) || p36_exif_u16(tiff + 2, little) != 42) break;
            uint32_t ifd = p36_exif_u32(tiff + 4, little);
            if (ifd > tiff_len || tiff_len - ifd < 2) break;
            uint16_t count = p36_exif_u16(tiff + ifd, little);
            size_t entries = (size_t)count * 12;
            if (entries > tiff_len - ifd - 2) break;
            for (uint16_t i = 0; i < count; i++) {
                const uint8_t *entry = tiff + ifd + 2 + (size_t)i * 12;
                if (p36_exif_u16(entry, little) == 0x0112 &&
                    p36_exif_u16(entry + 2, little) == 3 &&
                    p36_exif_u32(entry + 4, little) == 1) {
                    int orientation = p36_exif_u16(entry + 8, little);
                    return orientation >= 1 && orientation <= 8 ? orientation : 1;
                }
            }
        }
        if (marker == 0xda) break;
        pos += segment;
    }
    return 1;
}

static int p36_oriented_rgb(
        p36_image *out,
        const uint8_t *pixels,
        uint32_t width,
        uint32_t height,
        uint32_t channels,
        int orientation) {
    uint32_t out_width = orientation >= 5 ? height : width;
    uint32_t out_height = orientation >= 5 ? width : height;
    size_t bytes = (size_t)out_width * out_height * 3;
    uint8_t *rgb = malloc(bytes);
    if (!rgb) return 0;

    for (uint32_t y = 0; y < height; y++) {
        for (uint32_t x = 0; x < width; x++) {
            uint32_t ox = x, oy = y;
            switch (orientation) {
                case 2: ox = width - 1 - x; break;
                case 3: ox = width - 1 - x; oy = height - 1 - y; break;
                case 4: oy = height - 1 - y; break;
                case 5: ox = y; oy = x; break;
                case 6: ox = height - 1 - y; oy = x; break;
                case 7: ox = height - 1 - y; oy = width - 1 - x; break;
                case 8: ox = y; oy = width - 1 - x; break;
                default: break;
            }
            const uint8_t *src = pixels + ((size_t)y * width + x) * channels;
            uint8_t *dst = rgb + ((size_t)oy * out_width + ox) * 3;
            if (channels < 3) {
                dst[0] = dst[1] = dst[2] = src[0];
            } else {
                dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2];
            }
        }
    }

    out->width = out_width;
    out->height = out_height;
    out->rgb = rgb;
    p36_sha256 sha;
    p36_sha256_init(&sha);
    p36_sha256_update(&sha, &out_width, sizeof(out_width));
    p36_sha256_update(&sha, &out_height, sizeof(out_height));
    p36_sha256_update(&sha, rgb, bytes);
    p36_sha256_final(&sha, out->fingerprint);
    return 1;
}

int p36_image_decode_memory(
        p36_image *out,
        const uint8_t *encoded,
        size_t encoded_len,
        char *error,
        size_t error_cap) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    if (!encoded || encoded_len == 0 || encoded_len > P36_IMAGE_MAX_ENCODED_BYTES) {
        p36_image_error(error, error_cap, "image is empty or exceeds the 64 MiB encoded limit");
        return 0;
    }

    if (encoded_len >= 8 &&
        memcmp(encoded, "\x89PNG\r\n\x1a\n", 8) == 0) {
        png_image *decoded = png_load_mem(encoded, encoded_len);
        if (!decoded) {
            p36_image_error(error, error_cap, "invalid or unsupported PNG image");
            return 0;
        }
        int ok = p36_oriented_rgb(out, decoded->data,
                                  (uint32_t)decoded->width,
                                  (uint32_t)decoded->height,
                                  (uint32_t)decoded->channels, 1);
        png_free(decoded);
        if (!ok) p36_image_error(error, error_cap, "unable to allocate decoded PNG pixels");
        return ok;
    }
    if (encoded_len >= 2 && encoded[0] == 0xff && encoded[1] == 0xd8) {
        jpeg_image *decoded = jpeg_load_mem(encoded, encoded_len);
        if (!decoded) {
            p36_image_error(error, error_cap, "invalid or unsupported JPEG image");
            return 0;
        }
        int orientation = p36_jpeg_orientation(encoded, encoded_len);
        int ok = p36_oriented_rgb(out, decoded->data,
                                  (uint32_t)decoded->width,
                                  (uint32_t)decoded->height,
                                  (uint32_t)decoded->channels, orientation);
        jpeg_free(decoded);
        if (!ok) p36_image_error(error, error_cap, "unable to allocate decoded JPEG pixels");
        return ok;
    }

    p36_image_error(error, error_cap, "image must be JPEG or PNG");
    return 0;
}

int p36_image_decode_file(
        p36_image *out,
        const char *path,
        char *error,
        size_t error_cap) {
    if (!out || !path || !path[0]) {
        p36_image_error(error, error_cap, "image path is empty");
        return 0;
    }
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        if (error && error_cap) snprintf(error, error_cap, "%s: %s", path, strerror(errno));
        return 0;
    }
    if (fseek(fp, 0, SEEK_END) != 0) goto io_error;
    long end = ftell(fp);
    if (end <= 0 || (unsigned long)end > P36_IMAGE_MAX_ENCODED_BYTES) {
        fclose(fp);
        p36_image_error(error, error_cap, "image is empty or exceeds the 64 MiB encoded limit");
        return 0;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) goto io_error;
    size_t len = (size_t)end;
    uint8_t *data = malloc(len);
    if (!data) {
        fclose(fp);
        p36_image_error(error, error_cap, "unable to allocate encoded image buffer");
        return 0;
    }
    if (fread(data, 1, len, fp) != len) {
        free(data);
        goto io_error;
    }
    fclose(fp);
    int ok = p36_image_decode_memory(out, data, len, error, error_cap);
    free(data);
    return ok;

io_error:
    if (error && error_cap) snprintf(error, error_cap, "%s: %s", path, strerror(errno));
    fclose(fp);
    return 0;
}

void p36_image_free(p36_image *image) {
    if (!image) return;
    free(image->rgb);
    memset(image, 0, sizeof(*image));
}

static double p36_cubic(double x, double a) {
    x = fabs(x);
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a;
    return 0.0;
}

static void p36_resize_rgb_bicubic(
        const uint8_t *src,
        uint32_t src_width,
        uint32_t src_height,
        float *dst,
        uint32_t dst_width,
        uint32_t dst_height,
        uint32_t dst_stride) {
    double scale_x = (double)src_width / dst_width;
    double scale_y = (double)src_height / dst_height;
    double filter_x = scale_x >= 1.0 ? 1.0 / scale_x : 1.0;
    double filter_y = scale_y >= 1.0 ? 1.0 / scale_y : 1.0;
    double support_x = scale_x >= 1.0 ? 2.0 * scale_x : 2.0;
    double support_y = scale_y >= 1.0 ? 2.0 * scale_y : 2.0;

    for (uint32_t dy = 0; dy < dst_height; dy++) {
        double center_y = scale_y * ((double)dy + 0.5);
        int y0 = (int)(center_y - support_y + 0.5);
        int y1 = (int)(center_y + support_y + 0.5);
        if (y0 < 0) y0 = 0;
        if (y1 > (int)src_height) y1 = (int)src_height;
        for (uint32_t dx = 0; dx < dst_width; dx++) {
            double center_x = scale_x * ((double)dx + 0.5);
            int x0 = (int)(center_x - support_x + 0.5);
            int x1 = (int)(center_x + support_x + 0.5);
            if (x0 < 0) x0 = 0;
            if (x1 > (int)src_width) x1 = (int)src_width;
            double sum[3] = {0, 0, 0};
            double weight_sum = 0;
            for (int iy = y0; iy < y1; iy++) {
                double wy = p36_cubic(((double)iy + 0.5 - center_y) * filter_y,
                                      -0.5);
                for (int ix = x0; ix < x1; ix++) {
                    double wx = p36_cubic(((double)ix + 0.5 - center_x) * filter_x,
                                          -0.5);
                    double weight = wx * wy;
                    const uint8_t *pixel = src +
                        ((size_t)iy * src_width + (uint32_t)ix) * 3;
                    sum[0] += pixel[0] * weight;
                    sum[1] += pixel[1] * weight;
                    sum[2] += pixel[2] * weight;
                    weight_sum += weight;
                }
            }
            float *pixel = dst + ((size_t)dy * dst_stride + dx) * 3;
            for (unsigned c = 0; c < 3; c++) {
                double value = round(sum[c] / weight_sum);
                if (value < 0.0) value = 0.0;
                if (value > 255.0) value = 255.0;
                pixel[c] = (float)value;
            }
        }
    }
}

void p36_image_patches_free(p36_image_patches *patches) {
    if (!patches) return;
    free(patches->patches);
    memset(patches, 0, sizeof(*patches));
}

/* Qwen-VL images are resized with a port of llama.cpp img_tool::resize_pillow
 * (tools/mtmd/mtmd-image.cpp): the Pillow separable bicubic (a = -0.5, filter
 * widened when downscaling, 22-bit fixed point, horizontal pass first, u8
 * between and after the passes). HF Qwen2VLImageProcessor resizes with Pillow
 * too, so a bit-exact port gives the same u8 pixels as both references. The
 * image is stretched to the smart_resize size, no letterbox (the official
 * Qwen-VL processors and llama.cpp PAD_NONE do the same). */
static double p36_pillow_bicubic(double x) {
    const double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

static int p36_pillow_weights(int in_size, int out_size, int **bounds_out, int32_t **weights_out) {
    const int precision_bits = 32 - 8 - 2;
    double scale = (double)in_size / out_size, filterscale = scale;
    if (filterscale < 1.0) filterscale = 1.0;
    const double support = 2.0 * filterscale;
    const int ksize = (int)ceil(support) * 2 + 1;
    double *pre = calloc((size_t)out_size * ksize, sizeof(*pre));
    int *bounds = malloc((size_t)out_size * 2 * sizeof(*bounds));
    int32_t *weights = malloc((size_t)out_size * ksize * sizeof(*weights));
    if (!pre || !bounds || !weights) { free(pre); free(bounds); free(weights); return 0; }
    for (int xx = 0; xx < out_size; xx++) {
        const double center = (xx + 0.5) * scale, ss = 1.0 / filterscale;
        double ww = 0.0;
        int xmin = (int)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int)(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        int x;
        for (x = 0; x < xmax; x++) {
            double w = p36_pillow_bicubic((x + xmin - center + 0.5) * ss);
            pre[(size_t)xx * ksize + x] = w;
            ww += w;
        }
        for (x = 0; x < xmax; x++) if (ww != 0.0) pre[(size_t)xx * ksize + x] /= ww;
        bounds[xx * 2] = xmin;
        bounds[xx * 2 + 1] = xmax;
    }
    const double fxp = ldexp(1.0, precision_bits);
    for (size_t i = 0; i < (size_t)out_size * ksize; i++) {
        const double r = pre[i] * fxp + (pre[i] < 0 ? -0.5 : 0.5);
        weights[i] = (int32_t)r;
    }
    free(pre);
    *bounds_out = bounds;
    *weights_out = weights;
    return ksize;
}

static uint8_t p36_clip8(int v) { return v < 0 ? 0 : (v > 255 ? 255 : (uint8_t)v); }

/* dst (tw x th x 3 u8) = src (sw x sh) resized; returns 0 on allocation failure */
static int p36_resize_pillow_u8(const uint8_t *src, int sw, int sh, uint8_t *dst, int tw, int th) {
    const int pb = 32 - 8 - 2;
    if (tw == sw && th == sh) { memcpy(dst, src, (size_t)sw * sh * 3u); return 1; }
    int *bh = NULL, *bv = NULL; int32_t *kh = NULL, *kv = NULL;
    int ksh = 0, ksv = 0;
    if (tw != sw && !(ksh = p36_pillow_weights(sw, tw, &bh, &kh))) return 0;
    if (th != sh && !(ksv = p36_pillow_weights(sh, th, &bv, &kv))) { free(bh); free(kh); return 0; }
    const uint8_t *cur = src;
    uint8_t *tmp = NULL;
    int cw = sw;
    if (tw != sw) {   /* horizontal pass first, as Pillow */
        uint8_t *o = (th != sh) ? (tmp = malloc((size_t)tw * sh * 3u)) : dst;
        if (!o) { free(bh); free(kh); free(bv); free(kv); return 0; }
        for (int yy = 0; yy < sh; yy++) {
            const uint8_t *row = src + (size_t)yy * sw * 3u;
            for (int xx = 0; xx < tw; xx++) {
                const int xmin = bh[xx * 2], xcnt = bh[xx * 2 + 1];
                const int32_t *k = kh + (size_t)xx * ksh;
                const uint8_t *q = row + (size_t)xmin * 3u;
                int32_t s0 = 1 << (pb - 1), s1 = 1 << (pb - 1), s2 = 1 << (pb - 1);
                for (int x = 0; x < xcnt; x++) { s0 += q[0] * k[x]; s1 += q[1] * k[x]; s2 += q[2] * k[x]; q += 3; }
                uint8_t *d = o + ((size_t)yy * tw + xx) * 3u;
                d[0] = p36_clip8(s0 >> pb); d[1] = p36_clip8(s1 >> pb); d[2] = p36_clip8(s2 >> pb);
            }
        }
        cur = o; cw = tw;
    }
    if (th != sh) {
        const size_t re = (size_t)cw * 3u;
        int32_t *acc = malloc(re * sizeof(*acc));
        if (!acc) { free(tmp); free(bh); free(kh); free(bv); free(kv); return 0; }
        for (int yy = 0; yy < th; yy++) {
            const int ymin = bv[yy * 2], ycnt = bv[yy * 2 + 1];
            const int32_t *k = kv + (size_t)yy * ksv;
            for (size_t i = 0; i < re; i++) acc[i] = 1 << (pb - 1);
            for (int y = 0; y < ycnt; y++) {
                const uint8_t *row = cur + (size_t)(ymin + y) * re;
                for (size_t i = 0; i < re; i++) acc[i] += row[i] * k[y];
            }
            uint8_t *d = dst + (size_t)yy * re;
            for (size_t i = 0; i < re; i++) d[i] = p36_clip8(acc[i] >> pb);
        }
        free(acc);
    }
    free(tmp); free(bh); free(kh); free(bv); free(kv);
    return 1;
}

/* Image token cap.  Image tokens = (H/32)*(W/32) after smart_resize (factor 32, a token is 2x2 patches of 16 px).
 * The defaults are the original 8..4096.  A server option sets the cap for the process and a per-request field can lower
 * it for one request, never raise it above the server value. */
static uint32_t p36_cap_server_min = P36_IMAGE_MIN_TOKENS_DEFAULT;
static uint32_t p36_cap_server_max = P36_IMAGE_MAX_TOKENS_DEFAULT;
/* Process global, not per request: the server sets, uses and clears it only while it holds
 * server_inference_lock (server_03, the one encode path), so two requests never see each other's cap. */
static uint32_t p36_cap_request_max = 0;

int p36_image_cap_set_server(uint32_t min_tokens, uint32_t max_tokens) {
    if (max_tokens < 1u || max_tokens > P36_IMAGE_MAX_TOKENS_LIMIT || min_tokens > max_tokens) return 0;
    p36_cap_server_min = min_tokens;
    p36_cap_server_max = max_tokens;
    return 1;
}

void p36_image_cap_set_request(uint32_t request_max_tokens) {
    p36_cap_request_max = request_max_tokens;
}

/* Request value 0 = not given.  The minimum never exceeds the resolved maximum. */
void p36_image_cap_resolve(uint32_t server_min, uint32_t server_max, uint32_t request_max,
                           uint32_t *min_out, uint32_t *max_out) {
    uint32_t mx = server_max;
    if (request_max && request_max < mx) mx = request_max;
    if (mx < 1u) mx = 1u;
    uint32_t mn = server_min > mx ? mx : server_min;
    if (min_out) *min_out = mn;
    if (max_out) *max_out = mx;
}

void p36_image_cap_effective(uint32_t *min_out, uint32_t *max_out) {
    p36_image_cap_resolve(p36_cap_server_min, p36_cap_server_max, p36_cap_request_max, min_out, max_out);
}

int p36_image_ctx_check(uint32_t image_tokens, int ctx_size, size_t used_tokens, char *error, size_t error_cap) {
    int64_t left = (int64_t)ctx_size - (int64_t)used_tokens;
    if (left < 0) left = 0;
    if ((int64_t)image_tokens <= left) return 1;
    if (error && error_cap)
        snprintf(error, error_cap, "image needs %u tokens, context has %lld left", image_tokens, (long long)left);
    return 0;
}

/* Matches the mtmd qwen3vl preprocessor (smart_resize) so both engines see
 * the same patch grid: factor-32 alignment with round-half-even, a
 * min_tokens*1024 pixel floor that upscales tiny images, and a max_tokens*1024
 * pixel ceiling that downscales large ones.  Budgets are in merged image
 * tokens: one token is a 2x2 group of 16px patches = 1024 pixels. */
int p36_image_qwen_target_size(uint32_t src_w, uint32_t src_h,
                               uint32_t min_tokens, uint32_t max_tokens,
                               uint32_t *out_w, uint32_t *out_h) {
    const uint32_t factor = 32;
    if (!src_w || !src_h || !out_w || !out_h ||
        max_tokens < 1u || max_tokens > P36_IMAGE_MAX_TOKENS_LIMIT || min_tokens > max_tokens) return 0;
    const uint64_t min_pixels = (uint64_t)min_tokens * factor * factor;
    const uint64_t max_pixels = (uint64_t)max_tokens * factor * factor;

    /* Float arithmetic in the order of mtmd img_tool::calc_size_preserved_ratio,
     * so the grid is the reference grid also where float and double round
     * differently.  nearbyintf rounds half to even, as Python round() and the
     * reference (round_half_even) do. */
    const float ff = (float)factor;
    const float iw = (float)src_w, ih = (float)src_h;
    uint32_t width = (uint32_t)nearbyintf(iw / ff) * factor;
    uint32_t height = (uint32_t)nearbyintf(ih / ff) * factor;
    if (width < factor) width = factor;
    if (height < factor) height = factor;
    if ((uint64_t)width * height > max_pixels) {
        const float beta = sqrtf(ih * iw / (float)max_pixels);
        height = (uint32_t)floorf(ih / beta / ff) * factor;
        width = (uint32_t)floorf(iw / beta / ff) * factor;
        if (width < factor) width = factor;
        if (height < factor) height = factor;
    } else if ((uint64_t)width * height < min_pixels) {
        const float beta = sqrtf((float)min_pixels / (ih * iw));
        height = (uint32_t)ceilf(ih * beta / ff) * factor;
        width = (uint32_t)ceilf(iw * beta / ff) * factor;
    }
    *out_w = width;
    *out_h = height;
    return 1;
}

int p36_image_preprocess_qwen3vl(
        p36_image_patches *out,
        const p36_image *image,
        uint32_t max_tokens,
        char *error,
        size_t error_cap) {
    const uint32_t min_tokens = max_tokens < P36_IMAGE_MIN_TOKENS_DEFAULT ? max_tokens : P36_IMAGE_MIN_TOKENS_DEFAULT;
    return p36_image_preprocess_qwen3vl_ex(out, image, min_tokens, max_tokens, error, error_cap);
}

int p36_image_preprocess_qwen3vl_ex(
        p36_image_patches *out,
        const p36_image *image,
        uint32_t min_tokens,
        uint32_t max_tokens,
        char *error,
        size_t error_cap) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    uint32_t width = 0, height = 0;
    if (!image || !image->rgb || !image->width || !image->height ||
        !p36_image_qwen_target_size(image->width, image->height, min_tokens, max_tokens, &width, &height)) {
        p36_image_error(error, error_cap, "invalid Qwen3-VL image parameters");
        return 0;
    }
    out->src_width = image->width;
    out->src_height = image->height;

    size_t canvas_values = (size_t)width * height * 3u;
    float *canvas = malloc(canvas_values * sizeof(*canvas));
    uint8_t *resized = malloc(canvas_values);
    if (!canvas || !resized ||
        !p36_resize_pillow_u8(image->rgb, (int)image->width, (int)image->height,
                              resized, (int)width, (int)height)) {
        free(canvas);
        free(resized);
        p36_image_error(error, error_cap, "unable to allocate resized image");
        return 0;
    }
    /* (x / 255 - mean) / std with mean = std = 0.5, the preprocessor_config.json
     * values, in the reference's operation order. */
    for (size_t i = 0; i < canvas_values; i++)
        canvas[i] = ((float)resized[i] / 255.0f - 0.5f) / 0.5f;
    free(resized);

    uint32_t grid_width = width / 16u;
    uint32_t grid_height = height / 16u;
    uint32_t patch_count = grid_width * grid_height;
    size_t patch_values = (size_t)patch_count * 3u * 16u * 16u;
    float *patches = malloc(patch_values * sizeof(*patches));
    if (!patches) {
        free(canvas);
        p36_image_error(error, error_cap, "unable to allocate vision patches");
        return 0;
    }

    size_t index = 0;
    for (uint32_t by = 0; by < grid_height / 2u; by++) {
        for (uint32_t bx = 0; bx < grid_width / 2u; bx++) {
            for (uint32_t my = 0; my < 2u; my++) {
                for (uint32_t mx = 0; mx < 2u; mx++) {
                    uint32_t py = by * 2u + my, px = bx * 2u + mx;
                    for (uint32_t c = 0; c < 3u; c++) {
                        for (uint32_t y = 0; y < 16u; y++) {
                            for (uint32_t x = 0; x < 16u; x++) {
                                patches[index++] = canvas[
                                    ((size_t)(py * 16u + y) * width +
                                     px * 16u + x) * 3u + c];
                            }
                        }
                    }
                }
            }
        }
    }
    free(canvas);
    out->content_width = width;
    out->content_height = height;
    out->padded_width = width;
    out->padded_height = height;
    out->grid_width = grid_width;
    out->grid_height = grid_height;
    out->patch_count = patch_count;
    out->image_token_count = patch_count / 4u;
    out->patches = patches;
    return 1;
}

int p36_image_preprocess_inkling2v(
        p36_image_patches *out,
        const p36_image *image,
        uint32_t patch_size,
        uint32_t spatial_merge,
        uint32_t max_patches,
        char *error,
        size_t error_cap) {
    if (!out) return 0;
    memset(out, 0, sizeof(*out));
    if (!image || !image->rgb || !image->width || !image->height ||
        !patch_size || !spatial_merge || max_patches < spatial_merge * spatial_merge ||
        max_patches > 16384u) {
        p36_image_error(error, error_cap, "invalid Inkling-2 vision image parameters");
        return 0;
    }

    const uint32_t align = patch_size * spatial_merge;
    const uint64_t max_pixels = (uint64_t)max_patches * patch_size * patch_size;
    uint32_t content_w = image->width;
    uint32_t content_h = image->height;
    uint32_t padded_w = ((content_w + align - 1u) / align) * align;
    uint32_t padded_h = ((content_h + align - 1u) / align) * align;
    bool resized = false;

    if ((uint64_t)padded_w * padded_h > max_pixels) {
        double scale = sqrt((double)max_pixels / ((double)content_w * content_h));
        content_w = (uint32_t)floor((double)content_w * scale / align) * align;
        content_h = (uint32_t)floor((double)content_h * scale / align) * align;
        if (content_w < align) content_w = align;
        if (content_h < align) content_h = align;
        while ((uint64_t)content_w * content_h > max_pixels) {
            if (content_w >= content_h && content_w > align) content_w -= align;
            else if (content_h > align) content_h -= align;
            else break;
        }
        padded_w = content_w;
        padded_h = content_h;
        resized = true;
    }

    size_t canvas_values = (size_t)padded_w * padded_h * 3u;
    float *canvas = malloc(canvas_values * sizeof(*canvas));
    if (!canvas) {
        p36_image_error(error, error_cap, "unable to allocate Inkling-2 image canvas");
        return 0;
    }
    /* Reference pads with raw -1.0f before normalizing with mean=127.5, std=127.5. */
    for (size_t i = 0; i < canvas_values; i++) canvas[i] = -1.0f;

    if (resized) {
        p36_resize_rgb_bicubic(image->rgb, image->width, image->height,
                               canvas, content_w, content_h, padded_w);
    } else {
        for (uint32_t y = 0; y < content_h; y++) {
            const uint8_t *src = image->rgb + (size_t)y * content_w * 3u;
            float *dst = canvas + (size_t)y * padded_w * 3u;
            for (uint32_t x = 0; x < content_w * 3u; x++) dst[x] = (float)src[x];
        }
    }

    for (size_t i = 0; i < canvas_values; i++)
        canvas[i] = (canvas[i] - 127.5f) / 127.5f;

    uint32_t grid_w = padded_w / patch_size;
    uint32_t grid_h = padded_h / patch_size;
    uint32_t patch_count = grid_w * grid_h;
    size_t patch_dim = (size_t)3u * patch_size * patch_size;
    float *patches = malloc((size_t)patch_count * patch_dim * sizeof(*patches));
    if (!patches) {
        free(canvas);
        p36_image_error(error, error_cap, "unable to allocate Inkling-2 vision patches");
        return 0;
    }

    /* Row-major (py, px) patches; each patch stored in (c, y, x) order to match
     * v.patch_embd.weight dims=(patch_size, patch_size, 3, n_embd). */
    size_t idx = 0;
    for (uint32_t py = 0; py < grid_h; py++) {
        for (uint32_t px = 0; px < grid_w; px++) {
            for (uint32_t c = 0; c < 3u; c++) {
                for (uint32_t y = 0; y < patch_size; y++) {
                    for (uint32_t x = 0; x < patch_size; x++) {
                        patches[idx++] = canvas[
                            ((size_t)(py * patch_size + y) * padded_w +
                             px * patch_size + x) * 3u + c];
                    }
                }
            }
        }
    }
    free(canvas);
    out->content_width = content_w;
    out->content_height = content_h;
    out->padded_width = padded_w;
    out->padded_height = padded_h;
    out->grid_width = grid_w;
    out->grid_height = grid_h;
    out->patch_count = patch_count;
    out->image_token_count = patch_count / (spatial_merge * spatial_merge);
    out->patches = patches;
    return 1;
}
