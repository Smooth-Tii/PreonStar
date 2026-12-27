/* Unit test of the response_format JSON prefix validator and the constrained pick (p36_json_mode.h). */
#include <stdio.h>
#include <string.h>
#include "../src/p36_json_mode.h"

static int fails, total;
#define CHECK(c, msg) do { total++; if (!(c)) { fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); fails++; } } while (0)

static bool prefix_ok(const char *s) {
    p36_json_state j;
    p36_json_init(&j);
    for (; *s; s++)
        if (!p36_json_feed(&j, (unsigned char)*s)) return false;
    return true;
}
static bool complete(const char *s) {
    p36_json_state j;
    p36_json_init(&j);
    for (; *s; s++)
        if (!p36_json_feed(&j, (unsigned char)*s)) return false;
    return p36_json_complete(&j);
}

/* fake vocabulary */
static const char *VOC[] = {
    "```json", "{", "\n", "Sure", "\"a\"", ":", "1", "}", "<|im_end|>", "", " {", "}\n", "\"", "x", "tru", "e", "\\", "n",
    "\xe2\x82", "\xac", "[", "]"
};
#define NV ((uint32_t)(sizeof(VOC) / sizeof(VOC[0])))
static char *fake_text(void *ctx, int t, size_t *len) {
    (void)ctx;
    if (t == 8) return NULL;   /* special token */
    char *s = strdup(VOC[t]);
    *len = strlen(s);
    return s;
}
static char *prose_text(void *ctx, int t, size_t *len) {
    (void)ctx; (void)t;
    *len = 4;
    return strdup("Sure");
}
static int idx(const char *s) {
    for (uint32_t i = 0; i < NV; i++) if (!strcmp(VOC[i], s)) return (int)i;
    return -1;
}

int main(void) {
    /* valid prefixes */
    CHECK(prefix_ok(""), "empty");
    CHECK(prefix_ok("  \n{"), "leading ws then {");
    CHECK(prefix_ok("{\"a\""), "key");
    CHECK(prefix_ok("{\"a\":"), "after colon");
    CHECK(prefix_ok("{\"a\": [1, 2.5e+3, -0.1E-2, true, false, null, {\"b\": {}}], \"c\": \"x\\n\\\"\\u00e9\\\\\\/\"}"), "mixed");
    CHECK(complete("{\"a\":[1,{\"b\":null}]}  \n"), "complete with trailing ws");
    CHECK(complete("{}"), "empty object");
    /* whitespace runs: room for pretty printing, but no endless newlines */
    CHECK(prefix_ok("\n\n\n\n{") && !prefix_ok("\n\n\n\n\n"), "at most 4 before the object");
    CHECK(prefix_ok("{\n           \"a\"") && !prefix_ok("{\n\n\n\n\n\n\n\n\n\n\n\n\n"), "at most 12 in one container");
    CHECK(prefix_ok("{\"a\":[\n\n                  1") && !prefix_ok("{\"a\":[1                     "), "8 more per container");
    CHECK(prefix_ok("{\"a\":\"                                        ") && prefix_ok("{ \"a\" : 1 , \"b\" : 2 , \"c\" : 3 , \"d\" : 4 }"),
          "strings have no limit, and every other byte starts a new run");
    CHECK(complete("{\"a\":1}                    \n\n"), "no limit after the object: the token that closes it may carry more");
    {
        p36_json_state j;
        p36_json_init(&j);
        bool ok = true;
        for (int d = 0; d < P36_JSON_MAX_DEPTH; d++) {
            for (int i = 0; ok && i <= 8 * d; i++) ok = p36_json_feed(&j, i ? ' ' : '\n');
            const char *open = d ? "\"k\": {" : "{";
            for (const char *p = open; ok && *p; p++) ok = p36_json_feed(&j, (unsigned char)*p);
        }
        CHECK(ok && j.depth == P36_JSON_MAX_DEPTH, "an indent of 8 at every depth");
    }
    CHECK(!complete("{\"a\":1"), "open object is not complete");
    CHECK(prefix_ok("{\"a\":\"\xe2\x82\xac"), "raw utf-8 in a string");
    CHECK(prefix_ok("{\"a\":\"\xe2\x82"), "utf-8 split mid character");
    CHECK(prefix_ok("{\"a\":\"\\u00"), "partial \\u escape");
    CHECK(prefix_ok("{\"a\":-"), "bare minus");
    CHECK(prefix_ok("{\"a\":1e"), "exponent start");
    CHECK(prefix_ok("{\"a\":tr"), "partial literal");
    /* invalid prefixes */
    CHECK(!prefix_ok("```json"), "fence");
    CHECK(!prefix_ok("["), "top level array");
    CHECK(!prefix_ok("\"s\""), "top level string");
    CHECK(!prefix_ok("1"), "top level number");
    CHECK(!prefix_ok("Sure"), "prose");
    CHECK(!prefix_ok("{a"), "unquoted key");
    CHECK(!prefix_ok("{'a'"), "single quote");
    CHECK(!prefix_ok("{\"a\" 1"), "missing colon");
    CHECK(!prefix_ok("{\"a\":1,}"), "trailing comma");
    CHECK(!prefix_ok("{\"a\":1}}"), "extra closer");
    CHECK(!prefix_ok("{\"a\":1} x"), "text after the object");
    CHECK(!prefix_ok("{\"a\":[1}"), "mismatched closer");
    CHECK(!prefix_ok("{\"a\":{]"), "mismatched closer 2");
    CHECK(!prefix_ok("{\"a\":01"), "leading zero");
    CHECK(prefix_ok("{\"a\":1."), "dot is still a prefix");
    CHECK(!prefix_ok("{\"a\":1.}"), "dot then closer");
    CHECK(!prefix_ok("{\"a\":+1"), "plus sign");
    CHECK(!prefix_ok("{\"a\":.5"), "leading dot");
    CHECK(!prefix_ok("{\"a\":1e}"), "empty exponent");
    CHECK(!prefix_ok("{\"a\":\"\\x\""), "bad escape");
    CHECK(!prefix_ok("{\"a\":\"\\u12g4\""), "bad hex");
    CHECK(!prefix_ok("{\"a\":\"line\nbreak\""), "raw newline in a string");
    CHECK(!prefix_ok("{\"a\":trux"), "bad literal");
    CHECK(!prefix_ok("{\"a\":nul1"), "bad literal 2");
    CHECK(!prefix_ok("{\"a\":1 2"), "two values");
    CHECK(!prefix_ok("{1:2}"), "number key");
    /* nesting depth */
    {
        char deep[200];
        int n = 0;
        memcpy(deep, "{\"k\":", 5);
        n = 5;
        for (int i = 1; i < P36_JSON_MAX_DEPTH; i++) { deep[n++] = '['; }
        deep[n] = 0;
        CHECK(prefix_ok(deep), "depth at the cap");
        deep[n++] = '[';
        deep[n] = 0;
        CHECK(!prefix_ok(deep), "depth over the cap");
        char ok[200];
        n = 0;
        for (int i = 0; i < 20; i++) ok[n++] = '{', ok[n++] = '"', ok[n++] = 'k', ok[n++] = '"', ok[n++] = ':';
        ok[n++] = '1';
        for (int i = 0; i < 20; i++) ok[n++] = '}';
        ok[n] = 0;
        CHECK(complete(ok), "20 nested objects");
    }
    /* try-on-copy leaves the state alone */
    {
        p36_json_state j, out;
        p36_json_init(&j);
        CHECK(p36_json_try(&j, "{", 1, &out) && out.st == P36_JS_OBJ_FIRST && j.st == P36_JS_START, "try copies");
        CHECK(!p36_json_try(&j, "", 0, &out), "empty piece rejected");
    }

    /* constrained pick: the fence is the top logit, "{" must win */
    {
        float lg[NV];
        for (uint32_t i = 0; i < NV; i++) lg[i] = -10.0f - (float)i * 0.01f;
        lg[idx("```json")] = 9.0f;
        lg[idx("Sure")] = 8.0f;
        lg[idx("<|im_end|>")] = 7.5f;
        lg[idx("{")] = 5.0f;
        lg[idx(" {")] = 4.0f;
        p36_json_state j, nx;
        p36_json_init(&j);
        int how = -1;
        int t = p36_json_pick(lg, NV, idx("```json"), &j, fake_text, NULL, 99, &nx, &how);
        CHECK(t == idx("{") && how == 1 && nx.st == P36_JS_OBJ_FIRST, "fence rejected in favour of {");
        /* sampler token valid: kept */
        t = p36_json_pick(lg, NV, idx(" {"), &j, fake_text, NULL, 99, &nx, &how);
        CHECK(t == idx(" {") && how == 0, "valid sampler token kept");
        /* mid-object: after {"a": the best of the rest */
        p36_json_try(&j, "{\"a\":", 5, &j);
        lg[idx("1")] = 6.0f;
        t = p36_json_pick(lg, NV, idx("Sure"), &j, fake_text, NULL, 99, &nx, &how);
        CHECK(t == idx("1"), "digit chosen after a colon");
        /* closing token: "}\n" completes */
        p36_json_try(&j, "1", 1, &j);
        lg[idx("}\n")] = 6.5f;
        t = p36_json_pick(lg, NV, idx("Sure"), &j, fake_text, NULL, 99, &nx, &how);
        CHECK(t == idx("}\n") && p36_json_complete(&nx), "closer completes the object");
        /* only a deep-ranked token is valid: found by the full scan */
        p36_json_init(&j);
        float lg2[NV];
        for (uint32_t i = 0; i < NV; i++) lg2[i] = 1.0f;
        /* make 64+ better candidates impossible with a small vocab: emulate with the scan by blocking top64 */
        lg2[idx("```json")] = 9.0f;
        t = p36_json_pick(lg2, NV, idx("```json"), &j, fake_text, NULL, 99, &nx, &how);
        CHECK(t != idx("```json") && (t == idx("{") || t == idx(" {") || t == idx("\n")), "any valid token beats the fence");
        /* nothing valid: end the answer */
        p36_json_try(&j, "{\"a\":1}", 7, &j);
        for (uint32_t i = 0; i < NV; i++) lg2[i] = (float)i;
        t = p36_json_pick(lg2, NV, idx("Sure"), &j, fake_text, NULL, 99, &nx, &how);
        CHECK(t == idx("\n") || t == 99, "after completion only whitespace");
        p36_json_init(&j);
        p36_json_try(&j, "{\"a\":\"", 6, &j);
        /* in a string, a special token must not count as content */
        float lg3[NV];
        for (uint32_t i = 0; i < NV; i++) lg3[i] = 0.0f;
        lg3[8] = 50.0f;
        t = p36_json_pick(lg3, NV, 8, &j, fake_text, NULL, 99, &nx, &how);
        CHECK(t != 8, "special token never picked");
        /* no valid token at all: EOS */
        p36_json_init(&j);
        t = p36_json_pick(lg3, NV, -1, &j, prose_text, NULL, 99, &nx, &how);
        CHECK(t == 99 && how == 3, "no valid token anywhere: end the answer");
    }
    fprintf(stderr, "test_json_mode: %d/%d passed\n", total - fails, total);
    return fails ? 1 : 0;
}
