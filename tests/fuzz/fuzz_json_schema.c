/* Fuzz harness for p36_json_schema.h: the strict JSON Schema subset compiler,
 * the byte-level schema FSM and the rollback snapshots. Model-free.
 *
 * The input is split in half: the first half is tried as schema text, the
 * second half is fed through the FSM of any schema that compiled (and vice
 * versa with the halves swapped), checking the invariants the server relies
 * on: bad latches, try == byte-by-byte feed, split-try consistency, and
 * snapshot restore round-trips. */
#include <assert.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../src/p36_json_schema.h"

static void check_output(const p36_js_schema *sch, const uint8_t *data, size_t size) {
    p36_js_state st;
    p36_js_init(&st, sch);

    bool ok = true;
    for (size_t i = 0; i < size; i++) {
        p36_js_state snap_state;
        p36_js_snapshot snap;
        p36_js_snapshot_take(&snap, &st, (int)i);
        snap_state = st;
        const bool step = p36_js_feed(&st, data[i]);
        if (!step) {
            ok = false;
            assert(st.bad);
            assert(!p36_js_complete(&st));
            p36_js_state restored;
            assert(p36_js_snapshot_restore(&restored, &snap));
            assert(memcmp(&restored, &snap_state, sizeof(restored)) == 0);
            assert(snap.pos == (int)i);
        } else if (!ok) {
            /* once bad, p36_js_feed must never return true again */
            abort();
        }
        if (ok && i + 1 < size) {
            /* try == byte-by-byte feed for the remaining suffix */
            p36_js_state a, out;
            a = st;
            bool step_ok = true;
            for (size_t k = i + 1; k < size; k++)
                if (!p36_js_feed(&a, data[k])) { step_ok = false; break; }
            p36_js_state b;
            b = st;
            const bool try_ok = p36_js_try(&b, (const char *)data + i + 1, size - i - 1, &out);
            assert(try_ok == step_ok);
            if (try_ok) assert(memcmp(&out, &a, sizeof(out)) == 0);
            /* split-try consistency at the midpoint of the suffix */
            const size_t rem = size - i - 1;
            if (rem > 1) {
                const size_t mid = rem / 2;
                p36_js_state c, o1, o2;
                c = st;
                const bool k1 = p36_js_try(&c, (const char *)data + i + 1, mid, &o1);
                const bool k2 = k1 && p36_js_try(&o1, (const char *)data + i + 1 + mid, rem - mid, &o2);
                assert(k2 == try_ok);
                if (k2) assert(memcmp(&o2, &out, sizeof(o2)) == 0);
            }
        }
    }
    /* a bogus snapshot is always refused */
    p36_js_snapshot bogus;
    memset(&bogus, 0, sizeof(bogus));
    p36_js_state dummy;
    assert(!p36_js_snapshot_restore(&dummy, &bogus));
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    const size_t half = size / 2;
    /* first half as schema, second half as output */
    {
        p36_js_schema sch;
        if (p36_js_compile((const char *)data, half, &sch)) {
            check_output(&sch, data + half, size - half);
            /* and the whole input as output too */
            check_output(&sch, data, size);
            p36_js_schema_free(&sch);
        } else {
            assert(sch.err[0] != '\0');
            p36_js_schema_free(&sch);
        }
    }
    /* second half as schema, first half as output */
    if (half > 0) {
        p36_js_schema sch;
        if (p36_js_compile((const char *)data + half, size - half, &sch)) {
            check_output(&sch, data, half);
            p36_js_schema_free(&sch);
        } else {
            assert(sch.err[0] != '\0');
            p36_js_schema_free(&sch);
        }
    }
    return 0;
}

#ifdef FUZZ_STANDALONE
static int run_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { perror(path); return 1; }
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return 1; }
    long len = ftell(fp);
    if (len < 0) { fclose(fp); return 1; }
    rewind(fp);
    uint8_t *buf = len > 0 ? malloc((size_t)len) : NULL;
    if (len > 0 && !buf) { fclose(fp); return 1; }
    if (len > 0 && fread(buf, 1, (size_t)len, fp) != (size_t)len) {
        free(buf); fclose(fp); return 1;
    }
    fclose(fp);
    LLVMFuzzerTestOneInput(buf, (size_t)len);
    free(buf);
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1) {
        for (int i = 1; i < argc; i++)
            if (run_file(argv[i]) != 0) return 1;
        return 0;
    }

    static const char *const seeds[] = {
        "",
        "{}",
        "{\"type\":\"object\"}",
        "{\"type\":\"object\"}{\"a\":1}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},\"required\":[\"a\"]}"
        "{\"a\":1}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},\"required\":[\"a\"]}"
        "{\"a\":\"x\"}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\",\"enum\":[\"x\",\"y\"]}},"
        "\"additionalProperties\":false}{\"a\":\"y\"}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\",\"enum\":[\"x\",\"y\"]}},"
        "\"additionalProperties\":false}{\"a\":\"z\"}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"array\",\"items\":{\"type\":\"boolean\"}}}}"
        "{\"a\":[true,false]}",
        "{\"type\":\"object\",\"$ref\":\"#/x\"}{\"a\":1}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"enum\":[1,2]}}}{\"a\":1}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"object\",\"properties\":"
        "{\"b\":{\"type\":\"object\",\"properties\":{\"c\":{\"type\":\"string\"}}}}}}}"
        "{\"a\":{\"b\":{\"c\":\"s\"}}}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}}}\"\xe2\x82\xac\"",
        "{\"type\":[\"object\",\"null\"]}{\"a\":[1,{\"b\":null}]}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"const\":true}}}{\"a\":true}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"const\":true}}}{\"a\":false}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}}}{\"a\":1.5}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}}}{\"a\":1e3}",
        "{\"type\":\"object\",\"additionalProperties\":false}{\"zz\":1}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}},\"required\":[\"b\"]}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}}}{\"a\":\"x\\u00e9\"}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\",\"enum\":[\"x\"]}}}{\"a\":\"x\\u0079\"}",
        "{\"type\":\"object\"}{\"a\":\"\\\"\"}",
        "{\"type\":\"object\"}{\"a\":01}",
        "{\"type\":\"object\"}{\"a\":1}",
        "{\"type\":\"object\"}{\"a\":1} trailing",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}}}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}}}{",
        "{\"type\":\"object\"}{\"a\":{\"b\":{\"c\":{\"d\":{\"e\":{\"f\":{\"g\":{\"h\":{\"i\":{\"j\":{\"k\":{\"l\":{\"m\":{\"n\":{\"o\":{\"p\":{\"q\":1}}}}}}}}}}}}}}}}}",
    };
    for (size_t i = 0; i < sizeof(seeds) / sizeof(seeds[0]); i++)
        LLVMFuzzerTestOneInput((const uint8_t *)seeds[i], strlen(seeds[i]));

    /* structured random phase: a schema template in one half (whitespace
     * padded, trailing ws is allowed after a schema), random JSON-ish output
     * bytes in the other half. The harness tries both halves as the schema. */
    static const char *const schema_pool[] = {
        "{\"type\":\"object\"}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}}}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},\"required\":[\"a\"]}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\",\"enum\":[\"x\",\"y\"]}},\"additionalProperties\":false}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"array\",\"items\":{\"type\":\"boolean\"}}}}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"object\",\"properties\":{\"b\":{\"type\":\"string\"}},\"required\":[\"b\"]}}}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"const\":true},\"b\":{\"type\":[\"string\",\"null\"]}}}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"number\"}},\"additionalProperties\":false}",
        "{\"type\":\"object\",\"$ref\":\"#/nope\"}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"enum\":[1,2]}}}",
        "{\"type\":\"array\"}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},\"required\":[\"b\"]}",
    };
    static const char alphabet[] = "{}[]\",:0123456789.truefalsn \\abcdefgxyz$/";
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    uint8_t buf[192];
    for (int iter = 0; iter < 20000; iter++) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        const char *schema = schema_pool[rng % (sizeof(schema_pool) / sizeof(schema_pool[0]))];
        const size_t slen = strlen(schema);
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        size_t total = slen + 1 + (size_t)(rng % (sizeof(buf) - slen - 1));
        if (total > sizeof(buf)) total = sizeof(buf);
        const size_t half = total / 2;
        if (slen > half) continue;   /* schema must fit its half */
        /* layout: [schema][ws pad to half][output bytes] */
        memcpy(buf, schema, slen);
        memset(buf + slen, ' ', half - slen);
        for (size_t i = half; i < total; i++) {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            buf[i] = (rng % 4 == 0) ? (uint8_t)(rng & 0xFF)
                                    : (uint8_t)alphabet[rng % (sizeof(alphabet) - 1)];
        }
        LLVMFuzzerTestOneInput(buf, total);
        /* and the mirrored layout: output first, schema second */
        if (slen <= total - half) {
            uint8_t buf2[192];
            const size_t out_len = total - half;
            for (size_t i = 0; i < out_len; i++) {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                buf2[i] = (rng % 4 == 0) ? (uint8_t)(rng & 0xFF)
                                         : (uint8_t)alphabet[rng % (sizeof(alphabet) - 1)];
            }
            memcpy(buf2 + out_len, schema, slen);
            memset(buf2 + out_len + slen, ' ', total - out_len - slen);
            LLVMFuzzerTestOneInput(buf2, total);
        }
    }

    /* mutate the seeds: schemas that still compile exercise the FSM hard */
    for (size_t s = 0; s < sizeof(seeds) / sizeof(seeds[0]); s++) {
        const size_t slen = strlen(seeds[s]);
        if (slen == 0 || slen >= sizeof(buf)) continue;
        for (int iter = 0; iter < 400; iter++) {
            memcpy(buf, seeds[s], slen);
            const int muts = 1 + (int)(rng % 3);
            for (int m = 0; m < muts; m++) {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                buf[rng % slen] = (uint8_t)(rng & 0xFF);
            }
            LLVMFuzzerTestOneInput(buf, slen);
        }
    }

    puts("fuzz_json_schema: smoke ok");
    return 0;
}
#endif
