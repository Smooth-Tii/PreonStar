/* Run p36's Qwen-VL image preprocessing on an image file and write the
 * normalized patches, for an offline comparison with Pillow
 * (tests/vision_preproc_check_pillow.py) or with llama.cpp mtmd.
 *
 * usage: vision_preproc_dump IMG OUT.f32 [max_tokens]   (default 4096)
 * OUT.f32 = patch_count x (3 x 16 x 16) f32 in p36 patch order (2x2 merge
 * groups, row major within the group).
 * stdout: "width height grid_w grid_h patches".
 * build:  cc -O2 -I. -o vision_preproc_dump tests/vision_preproc_dump.c p36_image.c -lm */
#include <stdio.h>
#include <stdlib.h>
#include "p36_image.h"

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s IMG OUT.f32 [max_tokens]\n", argv[0]);
        return 2;
    }
    const unsigned max_tokens = argc > 3 ? (unsigned)atoi(argv[3]) : 4096u;
    p36_image img = {0};
    char err[256] = {0};
    if (!p36_image_decode_file(&img, argv[1], err, sizeof(err))) {
        fprintf(stderr, "decode: %s\n", err);
        return 1;
    }
    p36_image_patches pt = {0};
    if (!p36_image_preprocess_qwen3vl(&pt, &img, max_tokens, err, sizeof(err))) {
        fprintf(stderr, "preprocess: %s\n", err);
        return 1;
    }
    FILE *o = fopen(argv[2], "wb");
    if (!o || fwrite(pt.patches, sizeof(float), (size_t)pt.patch_count * 768u, o) !=
                  (size_t)pt.patch_count * 768u) {
        fprintf(stderr, "write %s failed\n", argv[2]);
        return 1;
    }
    fclose(o);
    printf("%u %u %u %u %u\n", pt.content_width, pt.content_height, pt.grid_width,
           pt.grid_height, pt.patch_count);
    p36_image_patches_free(&pt);
    p36_image_free(&img);
    return 0;
}
