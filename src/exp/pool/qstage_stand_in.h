/* The arithmetic of the stand-in model, shared by qstage_stand_in.c and tests/exp/test_qstage_worker.c.
 *
 * One 64-bit state per position: state[p + 1] = mix(state[p], token, p, hash of the input row). The output row is made from
 * state[p + 1]. So a row that is lost, repeated, damaged or out of order changes every later row of the session on every later
 * stage, and the result does not depend on how the rows are cut into frames. */
#ifndef P36_QSTAGE_STAND_IN_H
#define P36_QSTAGE_STAND_IN_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define STAND_IN_LAYERS 8u
#define STAND_IN_WIDTH 64u
#define STAND_IN_CTX 4096u
#define STAND_IN_SLOW 9999      /* a STEP that starts with this token takes 300 ms: the test queues frames behind it */

/* The whole model file: a GGUF header with one key, general.architecture = p36-qstage-stand-in. */
static const unsigned char stand_in_file[] =
    "GGUF\3\0\0\0" "\0\0\0\0\0\0\0\0" "\1\0\0\0\0\0\0\0"
    "\24\0\0\0\0\0\0\0" "general.architecture" "\10\0\0\0"
    "\23\0\0\0\0\0\0\0" "p36-qstage-stand-in";
#define STAND_IN_FILE_BYTES (sizeof(stand_in_file) - 1u)

static inline uint64_t stand_in_mix(uint64_t a, uint64_t b) {
    uint64_t x = a ^ (b + 0x9e3779b97f4a7c15ull + (a << 6) + (a >> 2));
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

/* One row: the new state from the old one, the token and the input row, then the output row. The values are k / 1024 with
 * k in [0, 1024), so fp16 holds them exactly. */
static inline uint64_t stand_in_row(uint64_t state, int32_t token, uint32_t pos, const float *in, float *out) {
    uint64_t h = 0x1234567ull;
    for (uint32_t j = 0; j < STAND_IN_WIDTH; j++) { uint32_t w; memcpy(&w, in + j, sizeof(w)); h = h * 0x100000001b3ull + w; }
    state = stand_in_mix(stand_in_mix(state, (uint64_t)(uint32_t)token << 32 | pos), h);
    uint64_t r = state | 1u;
    for (uint32_t j = 0; j < STAND_IN_WIDTH; j++) {
        r = r * 6364136223846793005ull + 1442695040888963407ull;
        const float v = (float)(r >> 54) / 1024.0f;
        memcpy(out + j, &v, sizeof(v));
    }
    return state;
}

static inline uint64_t stand_in_start(uint32_t first_layer) { return stand_in_mix(777u, first_layer); }

#endif
