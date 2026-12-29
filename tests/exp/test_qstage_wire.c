/* The frame code of the experimental pool (src/exp/pool/p36_qstage_proto_v3.h): what the checks take and what they refuse. */
#include <stdio.h>
#include <string.h>
#include "../../src/exp/pool/p36_qstage_proto_v3.h"

static int fails;
#define CHECK(c, msg) do { if (!(c)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, msg); fails++; } } while (0)

static void test_step(void) {
    enum { EMBD = 4 };
    const int32_t toks[2] = { 11, 12 };
    const float hid[2 * EMBD] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    uint8_t b[sizeof(qs3_step) + sizeof(toks) + sizeof(hid) + 1u] = { 0 };
    qs3_step h = { 3u, 40u, 2u, QS3_F_NEED_HIDDEN | QS3_F_PRIO };
    qs3_step_view v;
    const size_t len = sizeof(b) - 1u;
    memcpy(b, &h, sizeof(h)); memcpy(b + sizeof(h), toks, sizeof(toks)); memcpy(b + sizeof(h) + sizeof(toks), hid, sizeof(hid));
    CHECK(qs3_step_parse(b, len, EMBD, &v) == 0 && !memcmp(&v.h, &h, sizeof(h)), "a good frame");
    CHECK(!memcmp(v.toks, toks, sizeof(toks)) && v.hid_bytes == sizeof(hid) && !memcmp(v.hid, hid, sizeof(hid)), "tokens and rows");
    CHECK(qs3_step_parse(b, len - 1u, EMBD, &v) != 0, "one byte short");
    CHECK(qs3_step_parse(b, len + 1u, EMBD, &v) != 0, "one byte long");
    CHECK(qs3_step_parse(b, sizeof(h) - 1u, EMBD, &v) != 0, "shorter than its header");
    h.flags |= QS3_F_HIDDEN_F16; memcpy(b, &h, sizeof(h));
    CHECK(qs3_step_parse(b, len - sizeof(hid) / 2u, EMBD, &v) == 0, "fp16 rows");
    CHECK(qs3_step_parse(b, len, EMBD, &v) != 0, "fp16 flag with f32 rows");
    for (uint32_t bit = 0; bit < 32u; bit++) {
        if (QS3_F_KNOWN & (1u << bit)) continue;
        h.flags = 1u << bit; memcpy(b, &h, sizeof(h));
        CHECK(qs3_step_parse(b, len, EMBD, &v) != 0, "an unknown flag");
    }
    h.flags = 0u; h.n_tok = 0u; memcpy(b, &h, sizeof(h));
    CHECK(qs3_step_parse(b, sizeof(h), EMBD, &v) != 0, "no rows");
    h.n_tok = QS3_MAX_CHUNK + 1u; memcpy(b, &h, sizeof(h));
    CHECK(qs3_step_parse(b, sizeof(h) + (size_t)h.n_tok * 4u * (EMBD + 1u), EMBD, &v) != 0, "too many rows");
}

static void test_hello(void) {
    const qs3_hello c = qs3_make_hello(0x100000002ull, 40u, 2048u, 0u, 16u, 0u), w = qs3_make_hello(0x100000002ull, 40u, 2048u, 16u, 32u, 0u);
    CHECK(qs3_hello_check(&c, &w) == 0, "a pair that fits");
    qs3_hello x;
#define BAD(field, value, code) do { x = w; x.field = value; CHECK(qs3_hello_check(&c, &x) == code, #field); } while (0)
    BAD(magic, 1u, -1); BAD(version, 1u, -1);
    BAD(n_layer, 48u, -2); BAD(n_embd, 4096u, -2); BAD(fp_lo, 3u, -2); BAD(fp_hi, 3u, -2);
    BAD(il_start, 17u, -3); BAD(il_end, 16u, -3); BAD(il_end, 41u, -3);
#undef BAD
    qs3_hello a = c, b = w; a.fp_hi = a.fp_lo = b.fp_hi = b.fp_lo = 0u;
    CHECK(qs3_hello_check(&a, &b) == -2, "a file that could not be read");
    a = c; a.il_start = 1u; CHECK(qs3_hello_check(&a, &w) == -3, "the coordinator does not start at layer 0");
    CHECK(qs3_worker_version(1u) == 1u && qs3_worker_version(2u) == 2u, "known versions");
    CHECK(qs3_worker_version(0u) == QS3_VERSION && qs3_worker_version(3u) == QS3_VERSION, "other versions: our own, the check then refuses");
}

static void test_f16(void) {
    /* 1 + 1/2048 is half way between two fp16 values: it goes to the even one, 1 + 3/2048 as well */
    float v[6] = { 0.0f, -2.5f, 1.0f + 1.0f / 2048.0f, 1.0f + 3.0f / 2048.0f, 65504.0f, 0.25f };
    const float want[6] = { 0.0f, -2.5f, 1.0f, 1.0f + 4.0f / 2048.0f, 65504.0f, 0.25f };
    float back[6];
    qs3_pack_f16(v, v, 6u);
    qs3_unpack_f16(back, v, 6u);
    CHECK(!memcmp(back, want, sizeof(want)), "fp16 there and back, in place");
}

int main(void) {
    test_step();
    test_hello();
    test_f16();
    if (fails) { fprintf(stderr, "test_qstage_wire: %d failures\n", fails); return 1; }
    printf("test_qstage_wire: ok\n");
    return 0;
}
