/* Unit test of the strict JSON Schema constrained decoding machinery
 * (src/p36_json_schema.h): the schema subset compiler (accept/reject matrix),
 * the byte-level schema FSM (valid/invalid sequences), the constrained pick,
 * and the compact per-draft-step rollback snapshots paired with a simulated
 * p36_session_rewind. Model-free: no engine, no GPU. */
#include <stdio.h>
#include <string.h>
#include "../src/p36_json_schema.h"

static int fails, total;
#define CHECK(c, msg) do { total++; if (!(c)) { fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); fails++; } } while (0)

/* ---------------------------------------------------------------- */
/* helpers                                                           */
/* ---------------------------------------------------------------- */

static bool compiles(const char *schema) {
    p36_js_schema sch;
    const bool ok = p36_js_compile(schema, strlen(schema), &sch);
    if (ok) p36_js_schema_free(&sch);
    else CHECK(sch.err[0] != '\0', "rejected schema carries an error message");
    return ok;
}

static bool feed_str(p36_js_state *st, const char *s) {
    for (; *s; s++)
        if (!p36_js_feed(st, (unsigned char)*s)) return false;
    return true;
}

/* Feed s against schema; *done (when non-NULL) receives p36_js_complete. */
static bool run(const char *schema, const char *s, bool *done) {
    p36_js_schema sch;
    if (!p36_js_compile(schema, strlen(schema), &sch)) {
        fprintf(stderr, "test schema does not compile: %s\n", sch.err);
        fails++; total++;
        return false;
    }
    p36_js_state st;
    p36_js_init(&st, &sch);
    const bool ok = feed_str(&st, s);
    if (done) *done = ok && p36_js_complete(&st);
    p36_js_schema_free(&sch);
    return ok;
}

static bool run_done(const char *schema, const char *s) {
    bool done = false;
    const bool ok = run(schema, s, &done);
    return ok && done;
}

/* ---------------------------------------------------------------- */
/* fake vocabulary for the constrained pick                          */
/* ---------------------------------------------------------------- */

static const char *VOC[] = {
    "{", "\"a\"", ":", "1", "\"x\"", "\"y\"", "\"z\"", "}", ",", "[", "]",
    "true", "false", "null", "1.5", "\"ab\"", "Sure", "", " ", "{\"a\"", ":1", "\"b\"",
};
#define NV ((uint32_t)(sizeof(VOC) / sizeof(VOC[0])))

static char *fake_text(void *ctx, int t, size_t *len) {
    (void)ctx;
    if (t < 0 || (uint32_t)t >= NV) return NULL;
    char *s = strdup(VOC[t]);
    *len = strlen(s);
    return s;
}

static int idx(const char *s) {
    for (uint32_t i = 0; i < NV; i++) if (!strcmp(VOC[i], s)) return (int)i;
    return -1;
}

/* ---------------------------------------------------------------- */
/* tests                                                             */
/* ---------------------------------------------------------------- */

static void test_compile_accept(void) {
    CHECK(compiles("{\"type\":\"object\"}"), "bare object");
    CHECK(compiles("{}"), "empty schema (unconstrained object)");
    CHECK(compiles("{\"properties\":{\"a\":{\"type\":\"string\"}}}"), "properties imply object");
    CHECK(compiles("{\"type\":[\"object\",\"null\"],\"properties\":{\"a\":{}}}"), "multi-type with properties");
    CHECK(compiles("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},\"required\":[\"a\"]}"), "required");
    CHECK(compiles("{\"type\":\"object\",\"additionalProperties\":false}"), "additionalProperties false");
    CHECK(compiles("{\"type\":\"object\",\"additionalProperties\":true}"), "additionalProperties true");
    CHECK(compiles("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"array\",\"items\":{\"type\":\"boolean\"}}}}"), "items");
    CHECK(compiles("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\",\"enum\":[\"x\",\"y\"]}}}"), "string enum");
    CHECK(compiles("{\"type\":\"object\",\"properties\":{\"a\":{\"const\":\"x\"}}}"), "const string");
    CHECK(compiles("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"boolean\",\"enum\":[true]}}}"), "bool enum");
    CHECK(compiles("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"null\",\"const\":null}}}"), "null const");
    CHECK(compiles("{\"type\":\"object\",\"properties\":{\"a\":{\"enum\":[\"x\"]}}}"), "enum implies string type");
    CHECK(compiles("{\"type\":\"object\",\"title\":\"t\",\"description\":\"d\",\"$schema\":\"http://x\",\"default\":{},\"examples\":[1],\"name\":\"n\",\"strict\":true}"), "annotations ignored");
    CHECK(compiles("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"object\",\"properties\":{\"b\":{\"type\":\"object\",\"properties\":{\"c\":{\"type\":\"string\"}}}}}}}"), "nested objects");
    CHECK(compiles("{\"type\":\"object\",\"properties\":{\"\":{\"type\":\"string\"}}}"), "empty property name");
    CHECK(compiles("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\",\"enum\":[\"\"]}}}"), "empty enum string");
    CHECK(compiles("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":[\"string\",\"null\"]}}}"), "nullable string");
    CHECK(compiles("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"number\"}}}"), "number");
    CHECK(compiles("{\"type\":\"object\",\"properties\":{\"a\":{}}}"), "empty subschema unconstrained");
    CHECK(compiles("{\"type\":\"object\",\"properties\":{\"a\":{\"items\":{}}}}"), "items without type implies array");
}

static void test_compile_reject(void) {
    const char *bad[] = {
        "{\"type\":\"string\"}",                                    /* top level not object or array */
        "{\"type\":\"object\",\"pattern\":\"^x\"}",                 /* unsupported keyword */
        "{\"type\":\"object\",\"format\":\"email\"}",
        "{\"type\":\"object\",\"minimum\":1}",
        "{\"type\":\"object\",\"minLength\":2}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"$ref\":\"#/d\"}}}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"anyOf\":[{}]}}}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"allOf\":[{}]}}}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"not\":{}}}}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"array\",\"items\":[{\"type\":\"string\"}]}}}", /* tuple items */
        "{\"type\":\"object\",\"additionalProperties\":{\"type\":\"string\"}}",  /* schema form */
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}},\"required\":[\"b\"]}", /* unknown required */
        "{\"type\":\"object\",\"required\":[\"a\"]}",               /* required without properties */
        "{\"type\":\"object\",\"properties\":{\"a\":{\"enum\":[1,2]}}}",          /* number enum */
        "{\"type\":\"object\",\"properties\":{\"a\":{\"const\":1.5}}}",           /* number const */
        "{\"type\":\"object\",\"properties\":{\"a\":{\"enum\":[\"x\",true]}}}",   /* mixed enum */
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":[\"string\",\"null\"],\"enum\":[\"x\"]}}}", /* enum + multi type */
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\",\"enum\":[\"x\"]}}}",   /* enum vs type */
        "{\"type\":\"object\",\"properties\":{\"a\":{\"enum\":[]}}}",             /* empty enum */
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\",\"enum\":[\"x\"],\"const\":\"y\"}}}", /* enum+const */
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"strin\"}}}",       /* bad type name */
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":3}}}",              /* bad type value */
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":[]}}}",             /* empty type array */
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}},\"properties\":{\"b\":{}}}", /* dup keyword */
        "{\"type\":\"object\",\"properties\":{\"a\":{},\"a\":{}}}",               /* dup property */
        "{\"type\":\"object\\u0000extra\"}",
        "{\"type\\u0000extra\":\"object\"}",
        "{\"properties\":{\"한\":{},\"\\ud55c\":{}}}",                          /* same decoded name */
        "{\"title\":\"\\ud800\"}",
        "{\"title\":\"\\udc00\"}",
        "{\"title\":\"\xc0\x80\"}",                                             /* overlong UTF-8 */
        "{\"title\":\"\xed\xa0\x80\"}",                                         /* encoded surrogate */
        "{\"title\":\"\xf4\x90\x80\x80\"}",                                     /* above U+10FFFF */
        "{\"title\":\"\xe2\x82\"}",                                             /* truncated UTF-8 */
        "{\"type\":\"object\", }",
        "{\"properties\":{\"x\":{}, }}",
        "{\"properties\":{\"x\":{}},\"required\":[\"x\", ]}",
        "{\"properties\":{\"x\":{\"enum\":[\"x\", ]}}}",
        "{\"default\": [true, ]}",
        "{\"examples\": [1e+, 2]}",
        "{\"type\":\"object\",\"properties\":{\"a\\nb\":{}}}",                    /* name needing escape */
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\",\"enum\":[\"x\\ny\"]}}}", /* enum string needing escape */
        "{\"type\":\"object\",\"properties\":{\"a\":{}},\"items\":{}}",          /* items on object type */
        "true",                                                /* boolean schema form */
        "{\"type\":\"object\"} trailing",
        "{\"type\":\"object\"",
        "",
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++)
        CHECK(!compiles(bad[i]), "unsupported schema rejected");
    /* The caller supplies a byte span, with no sentinel after the last digit. */
    const char partial[] = "{\"title\":\"\\ud800\\udc0";
    char truncated[sizeof(partial) - 1];
    memcpy(truncated, partial, sizeof(truncated));
    p36_js_schema sch;
    CHECK(!p36_js_compile(truncated, sizeof(truncated), &sch), "truncated low surrogate");
    p36_js_schema_free(&sch);
    const char *missing = "{\"required\":[\"x\"],\"properties\":{\"other\":{}}}";
    CHECK(!p36_js_compile(missing, strlen(missing), &sch) && strstr(sch.err, "\"x\""),
          "missing property diagnostic stops at the end of the name");
    p36_js_schema_free(&sch);
    /* cap: 65 properties */
    {
        char big[4096];
        strcpy(big, "{\"type\":\"object\",\"properties\":{");
        for (int i = 0; i < 65; i++) {
            char kv[32];
            snprintf(kv, sizeof(kv), "\"k%d\":{}", i);
            strcat(big, kv);
            if (i < 64) strcat(big, ",");
        }
        strcat(big, "}}");
        CHECK(!compiles(big), "65 properties rejected");
    }
    /* cap: schema nesting deeper than P36_JS_MAX_DEPTH */
    {
        char deep[2048];
        deep[0] = '\0';
        strcat(deep, "{\"type\":\"object\",\"properties\":{\"a\":");
        for (int i = 0; i < P36_JS_MAX_DEPTH + 1; i++)
            strcat(deep, "{\"type\":\"object\",\"properties\":{\"a\":");
        strcat(deep, "{}");
        for (int i = 0; i < P36_JS_MAX_DEPTH + 1; i++) strcat(deep, "}}");
        strcat(deep, "}}");
        CHECK(strlen(deep) < sizeof(deep), "deep schema builder fits");
        CHECK(!compiles(deep), "over-deep schema rejected");
    }
    /* cap: enum string longer than P36_JS_MAX_STRLEN */
    {
        char lng[256];
        strcpy(lng, "{\"type\":\"object\",\"properties\":{\"a\":{\"enum\":[\"");
        for (int i = 0; i < P36_JS_MAX_STRLEN + 1; i++) strcat(lng, "x");
        strcat(lng, "\"]}}}");
        CHECK(!compiles(lng), "over-long enum string rejected");
    }
}

static void test_schema_strings(void) {
    const char *S = "{\"required\":[\"\\uc774\\ub984\"],\"properties\":{"
        "\"이름\":{\"enum\":[\"한\", \"한국\", \"\\ud83c\\udf19\"]}},\"additionalProperties\":false}";
    CHECK(run_done(S, "{\"이름\":\"한\"}"), "raw UTF-8 matches escaped required name and short enum");
    CHECK(run_done(S, "{\"이름\":\"한국\"}"), "longer UTF-8 enum with the same prefix");
    CHECK(run_done(S, "{\"이름\":\"🌙\"}"), "schema surrogate pair matches raw UTF-8");
    CHECK(!run(S, "{\"이름\":\"한국어\"}", NULL), "UTF-8 enum suffix rejected");
    CHECK(run_done("{\"properties\":{\"🌙\":{\"const\":\"값\"}},\"required\":[\"🌙\"]}",
                   "{\"🌙\":\"값\"}"), "four-byte name and raw UTF-8 const");
    CHECK(run_done("{\"properties\":{\"k\":{\"type\":[\"string\", \"null\"]}}}",
                   "{\"k\":null}"), "space after comma in type");
    CHECK(compiles("{\"examples\":[{\"x\":true, \n \"y\":[1, -2.5e+1, null]}]}"),
          "space after comma in an annotation object");
    CHECK(run_done(" \n { \"type\" : [ \"object\" ,\t\r\n \"null\" ], "
                   "\"properties\" : { \"a\" : { \"enum\" : [ \"x\" , \"y\" ] }, "
                   "\"b\" : { \"items\" : { \"type\" : [ \"null\", \"string\" ] } } }, "
                   "\"required\" : [ \"b\" , \"a\" ], \"additionalProperties\" : false } \t",
                   "{\"b\":[null,\"\"],\"a\":\"y\"}"), "whitespace across schema delimiters");
}

static void test_fsm_valid(void) {
    const char *S = "{\"type\":\"object\",\"properties\":{"
        "\"a\":{\"type\":\"integer\"},"
        "\"b\":{\"type\":\"string\",\"enum\":[\"x\",\"y\"]},"
        "\"c\":{\"type\":\"array\",\"items\":{\"type\":\"boolean\"}},"
        "\"d\":{\"type\":\"object\",\"properties\":{\"e\":{\"type\":\"number\"}},\"required\":[\"e\"]},"
        "\"f\":{\"type\":[\"string\",\"null\"]},"
        "\"g\":{\"type\":\"string\"}"
        "},\"required\":[\"a\"],\"additionalProperties\":false}";
    bool done;
    CHECK(run_done(S, "{\"a\":1}"), "minimal valid");
    CHECK(run_done(S, "{\"a\":1,\"b\":\"x\",\"c\":[true,false],\"d\":{\"e\":1.5},\"f\":null,\"g\":\"s\"}"), "full valid");
    CHECK(run_done(S, "{\"a\":-3,\"b\":\"y\"}"), "negative integer, enum y");
    CHECK(run_done(S, "{\"a\":0,\"c\":[]}"), "empty array");
    CHECK(run_done(S, "{\"a\":1,\"f\":\"txt\"}"), "multi-type string branch");
    CHECK(!run(S, "{\"a\":1,\"a\":2}", &done) && !done, "duplicate declared key rejected");
    CHECK(!run(S, "{\"a\":1,\"\\", NULL), "a key of a closed object cannot start an escape");
    CHECK(!run(S, "{\"a\":1,\"b\":\"\\", NULL), "an enum string cannot start an escape");
    CHECK(run(S, "  {\"a\":1}  \n", &done) && done, "leading/trailing ws");
    CHECK(run(S, "{\"a\":1,\"g\":\"x\\n\\u00e9\\\\\\\"\"}", NULL), "escapes in unconstrained string");
    CHECK(run(S, "{\"a\":1,\"g\":\"\xe2\x82\xac\"}", &done) && done, "raw utf-8 in string");
    CHECK(run(S, "{\"a\":1,\"d\":{\"e\":2e+3}}", &done) && done, "exponent number");
    /* unconstrained positions accept anything */
    const char *U = "{\"type\":\"object\"}";
    CHECK(run_done(U, "{\"any\":[1,{\"x\":null}],\"b\":\"s\"}"), "unconstrained object");
    const char *U2 = "{\"type\":\"object\",\"properties\":{\"a\":{}}}";
    CHECK(run_done(U2, "{\"a\":[1,{\"x\":[true]}],\"b\":2}"), "empty subschema unconstrained");
    const char *U3 = "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}}}";
    CHECK(run_done(U3, "{\"a\":\"s\",\"extra\":{\"deep\":[1,2]}}"), "additional props default allowed");
    /* prefix-valid but incomplete */
    CHECK(run(S, "{\"a\":1,\"b\":\"", &done) && !done, "open string is a valid prefix");
    CHECK(run(S, "{\"a\":", &done) && !done, "after colon is a valid prefix");
    CHECK(run(S, "{\"a\":1,\"c\":[tr", &done) && !done, "partial literal is a valid prefix");
}

static void test_fsm_invalid(void) {
    const char *S = "{\"type\":\"object\",\"properties\":{"
        "\"a\":{\"type\":\"integer\"},"
        "\"b\":{\"type\":\"string\",\"enum\":[\"x\",\"y\"]},"
        "\"c\":{\"type\":\"array\",\"items\":{\"type\":\"boolean\"}},"
        "\"d\":{\"type\":\"object\",\"properties\":{\"e\":{\"type\":\"number\"}},\"required\":[\"e\"]}"
        "},\"required\":[\"a\"],\"additionalProperties\":false}";
    bool done;
    CHECK(!run(S, "{\"b\":\"x\"}", NULL), "missing required");
    CHECK(!run(S, "{\"a\":1.5}", NULL), "float for integer");
    CHECK(!run(S, "{\"a\":1e3}", NULL), "exponent for integer");
    CHECK(!run(S, "{\"a\":\"s\"}", NULL), "string for integer");
    CHECK(!run(S, "{\"a\":1,\"b\":\"z\"}", &done), "enum mismatch");
    CHECK(!run(S, "{\"a\":1,\"b\":\"xy\"}", &done), "enum prefix too long");
    CHECK(!run(S, "{\"a\":1,\"b\":\"x\\u0079\"}", &done), "escaped enum string cannot byte-match");
    CHECK(!run(S, "{\"a\":1,\"b\":1}", NULL), "number for string enum");
    CHECK(!run(S, "{\"a\":1,\"c\":[1]}", &done), "items type violated");
    CHECK(!run(S, "{\"a\":1,\"c\":[true,1]}", &done), "items type violated later");
    CHECK(!run(S, "{\"a\":1,\"d\":{}}", NULL), "nested required missing");
    CHECK(!run(S, "{\"a\":1,\"d\":{\"e\":\"s\"}}", NULL), "nested type violated");
    CHECK(!run(S, "{\"a\":1,\"zz\":1}", NULL), "additionalProperties false");
    CHECK(!run(S, "{\"a\":1,\"zz\"", NULL), "additionalProperties false mid-key");
    CHECK(!run(S, "{\"aa\":1}", NULL), "key that is a prop prefix but not a prop");
    CHECK(!run(S, "{\"a\":1}{\"a\":2}", NULL), "text after the object");
    CHECK(!run(S, "[{\"a\":1}]", NULL), "top-level array");
    CHECK(!run(S, "{\"a\":01}", NULL), "bad number (generic oracle)");
    CHECK(!run(S, "{\"a\":1,}", NULL), "trailing comma (generic oracle)");
    /* output nesting deeper than the cursor stack */
    {
        char deep[256];
        strcpy(deep, "{\"a\":");
        for (int i = 0; i < P36_JS_MAX_DEPTH + 1; i++) strcat(deep, "{\"x\":");
        strcat(deep, "1");
        for (int i = 0; i < P36_JS_MAX_DEPTH + 1; i++) strcat(deep, "}");
        strcat(deep, "}");
        const char *U = "{\"type\":\"object\",\"properties\":{\"a\":{}}}";
        CHECK(!run(U, deep, NULL), "over-deep output rejected");
    }
    /* additionalProperties default: unlisted key value is unconstrained */
    const char *U = "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}}}";
    CHECK(run_done(U, "{\"a\":1,\"zz\":{\"any\":[true,null]}}"), "unlisted key unconstrained");
    CHECK(!run(U, "{\"a\":\"s\"}", NULL), "listed key still constrained");
}

static void test_object_keys(void) {
    const char *S = "{\"properties\":{\"name\":{},\"name2\":{},\"age\":{}},"
                    "\"required\":[\"age\",\"name\"],\"additionalProperties\":false}";
    CHECK(!run(S, "{\"age\":37,\"a", NULL), "remove a used name at its first unique byte");
    CHECK(!run(S, "{\"name\":1,\"name\"", NULL), "cannot close a repeated prefix");
    CHECK(!run(S, "{\"name2\":1,\"name2", NULL), "remove a used longer name");
    CHECK(run_done(S, "{\"name\":1,\"name2\":2,\"age\":37}"), "longer key still available");
    CHECK(run_done(S, "{\"name2\":2,\"name\":1,\"age\":37}"), "shorter key still available");
    CHECK(!run(S, "{\"name\":1,\"name2\":2,\"age\":37 ,", NULL), "no comma after last key");
    CHECK(!run("{\"additionalProperties\":false}", "{\"", NULL), "no first key in a closed empty object");
    CHECK(run_done("{\"additionalProperties\":false}", "{ }"), "empty closed object");
    CHECK(!run("{\"properties\":{\"\":{}}}", "{\"\":1,\"\"", NULL), "duplicate empty key");

    const char *open = "{\"properties\":{\"age\":{\"type\":\"integer\"}},\"additionalProperties\":true}";
    CHECK(!run(open, "{\"age\":37,\"age\"", NULL), "open object still rejects listed duplicates");
    CHECK(!run(open, "{\"age\":37,\"\\u0061ge\"", NULL), "an escape cannot hide a listed name");
    CHECK(run(open, "{\"age\":37,\"zip\\u0061\":1", NULL), "an unlisted key can still use escapes");
    CHECK(run_done(open, "{\"age\":37,\"ages\":true,\"extra\":1,\"extra\":2}"),
          "unlisted keys may extend a listed name and repeat");
    CHECK(!run("{\"properties\":{\"x\":{}}}", "{\"x\":1,\"x\"", NULL), "default-open duplicate");
    const char *nested = "{\"properties\":{\"x\":{\"items\":{\"properties\":{\"x\":{}},"
                         "\"required\":[\"x\"],\"additionalProperties\":false}}}}";
    CHECK(run_done(nested, "{\"x\":[{\"x\":1},{\"x\":2}]}"), "independent keys in sibling objects");
    CHECK(!run(nested, "{\"x\":[{\"x\":1},{}]}", NULL), "required bits reset between siblings");

    p36_js_schema sch;
    CHECK(p36_js_compile(S, strlen(S), &sch), "required schema compiles");
    p36_js_state st;
    p36_js_init(&st, &sch);
    CHECK(!feed_str(&st, "{\"age\":37}") && st.bad && !p36_js_complete(&st),
          "a rejected root close cannot signal completion");
    p36_js_schema_free(&sch);

    char schema[2048] = "{\"additionalProperties\":false,\"required\":[\"k63\"],\"properties\":{";
    char output[2048] = "{";
    for (int i = 0; i < 64; ++i) {
        char part[32];
        snprintf(part, sizeof(part), "%s\"k%d\":{}", i ? "," : "", i);
        strcat(schema, part);
        strcat(output, part);
    }
    strcat(schema, "}}");
    CHECK(!run(schema, "{\"k63\":1,\"k63\"", NULL), "duplicate at bit 63");
    CHECK(!run_done(schema, "{\"k0\":1}"), "required bit 63");
    strcat(output, ",");
    CHECK(!run(schema, output, NULL), "all 64 bits used");
    output[strlen(output) - 1] = '}';
    CHECK(run_done(schema, output), "all 64 keys accepted once");
}

static void test_fixed_text(void) {
    const char *s = "{\"properties\":{\"a\":{\"items\":{\"enum\":[\"yes\",\"no\"]}},"
        "\"b\":{\"const\":\"ok\"},\"c\":{\"type\":\"integer\"},\"d\":{\"const\":true},"
        "\"e\":{\"type\":\"object\"}},\"additionalProperties\":false}";
    p36_js_schema sch;
    CHECK(p36_js_compile(s, strlen(s), &sch), "fixed text schema");
    p36_js_state st;
    p36_js_init(&st, &sch);
    CHECK(feed_str(&st, "{") && p36_js_text_fixed(&st), "closed key can open");
    CHECK(feed_str(&st, "\"a") && p36_js_text_fixed(&st), "closed key can continue");
    CHECK(feed_str(&st, "\":") && !p36_js_text_fixed(&st), "array value");
    CHECK(feed_str(&st, "[") && p36_js_text_fixed(&st), "first enum item");
    CHECK(feed_str(&st, "\"yes\",") && p36_js_text_fixed(&st), "next enum item");
    CHECK(feed_str(&st, "\"n") && p36_js_text_fixed(&st), "inside enum");
    CHECK(feed_str(&st, "o\"],") && p36_js_text_fixed(&st), "next closed key");
    CHECK(feed_str(&st, "\"b\":\"") && p36_js_text_fixed(&st), "string const");
    CHECK(feed_str(&st, "ok\",\"c\":") && !p36_js_text_fixed(&st), "integer");
    CHECK(feed_str(&st, "1,\"d\":") && !p36_js_text_fixed(&st), "boolean const");
    CHECK(feed_str(&st, "true,\"e\":{\"") && !p36_js_text_fixed(&st), "open key");
    CHECK(feed_str(&st, "x\":\"") && !p36_js_text_fixed(&st), "free string");
    CHECK(feed_str(&st, "\"}}") && !p36_js_text_fixed(&st), "complete object");
    p36_js_schema_free(&sch);
}

static void test_pick(void) {
    const char *S = "{\"type\":\"object\",\"properties\":{"
        "\"a\":{\"type\":\"integer\"},\"b\":{\"type\":\"string\",\"enum\":[\"x\",\"y\"]}"
        "},\"required\":[\"a\",\"b\"],\"additionalProperties\":false}";
    p36_js_schema sch;
    CHECK(p36_js_compile(S, strlen(S), &sch), "pick schema compiles");
    float logits[NV];
    for (uint32_t i = 0; i < NV; i++) logits[i] = (float)(NV - i);   /* VOC[0] best */
    p36_js_state st, next;
    int how = -1;
    p36_js_init(&st, &sch);

    /* preferred token kept when valid */
    int t = p36_js_pick(logits, NV, idx("{"), &st, fake_text, NULL, -1, &next, &how);
    CHECK(t == idx("{") && how == 0, "preferred kept");
    st = next;
    /* sampler wants "Sure" (invalid): fall back to the best valid token */
    t = p36_js_pick(logits, NV, idx("Sure"), &st, fake_text, NULL, -1, &next, &how);
    CHECK(t == idx("\"a\"") && how == 1, "top64 fallback picks the key");
    st = next;
    t = p36_js_pick(logits, NV, idx(":"), &st, fake_text, NULL, -1, &next, &how);
    CHECK(t == idx(":") && how == 0, "colon kept");
    st = next;
    /* value must be an integer: "1" valid, "\"x\"" invalid, "1.5" invalid */
    t = p36_js_pick(logits, NV, idx("\"x\""), &st, fake_text, NULL, -1, &next, &how);
    CHECK(t == idx("1") && how != 0, "integer constraint forces \"1\"");
    st = next;
    t = p36_js_pick(logits, NV, idx(","), &st, fake_text, NULL, -1, &next, &how);
    CHECK(t == idx(",") && how == 0, "comma kept");
    st = next;
    logits[idx("\"b\"")] = logits[idx("\"a\"")] - 0.5f;  /* ahead of whitespace */
    t = p36_js_pick(logits, NV, idx("\"a\""), &st, fake_text, NULL, -1, &next, &how);
    CHECK(t == idx("\"b\"") && how == 1, "repeated preferred key replaced by remaining key");
    st = next;
    t = p36_js_pick(logits, NV, idx(":"), &st, fake_text, NULL, -1, &next, &how);
    CHECK(t == idx(":"), "colon 2 kept");
    st = next;
    /* enum string: only \"x\" or \"y\" continue */
    t = p36_js_pick(logits, NV, idx("\"z\""), &st, fake_text, NULL, -1, &next, &how);
    CHECK((t == idx("\"x\"") || t == idx("\"y\"")) && how != 0, "enum constraint on pick");
    st = next;
    t = p36_js_pick(logits, NV, idx(","), &st, fake_text, NULL, -1, &next, &how);
    CHECK(t == idx("}") && how == 1, "comma replaced by closer when keys are exhausted");
    st = next;
    CHECK(p36_js_complete(&st), "pick sequence completes the object");
    p36_js_schema_free(&sch);

    /* nothing in the vocabulary continues: eos with how 3. State: inside the
     * enum string of "b" after "x" is complete but the closing quote is owed;
     * every VOC token either breaks the enum match or the JSON syntax. */
    CHECK(p36_js_compile(S, strlen(S), &sch), "pick schema compiles (2)");
    p36_js_init(&st, &sch);
    {
        p36_js_state n2;
        const char *prefix = "{\"a\":1,\"b\":\"x";
        CHECK(p36_js_try(&st, prefix, strlen(prefix), &n2), "eos prefix feeds");
        st = n2;
        t = p36_js_pick(logits, NV, idx("1"), &st, fake_text, NULL, 99, &n2, &how);
        CHECK(t == 99 && how == 3, "no valid continuation: eos");
    }
    p36_js_schema_free(&sch);
}

/* Per-draft-step rollback snapshots paired with a simulated session rewind.
 * The fake session is a token buffer + position; "rewind" truncates it to the
 * snapshot's pos, exactly what p36_session_rewind(session, snap.pos) does to
 * the real session. Draft depths 1..5 are exercised. */
static void test_snapshot_rewind_pairing(void) {
    const char *S = "{\"type\":\"object\",\"properties\":{"
        "\"a\":{\"type\":\"integer\"},\"b\":{\"type\":\"string\",\"enum\":[\"x\",\"y\"]},"
        "\"c\":{\"type\":\"boolean\"}"
        "},\"required\":[\"a\",\"b\",\"c\"],\"additionalProperties\":false}";
    p36_js_schema sch;
    CHECK(p36_js_compile(S, strlen(S), &sch), "snapshot schema compiles");

    /* A verify batch [t0, d1..d5] as token TEXTS (what the server walks). */
    const char *batch[6] = {"{\"a\"", ":", "1", ",\"b\"", ":\"x\"", ",\"c\":true}"};
    /*                      t0       d1  d2   d3      d4     d5 (violates: key order fine but... see below) */
    p36_js_state fsm;
    p36_js_init(&fsm, &sch);
    p36_js_snapshot snaps[6];
    int fake_pos = 100;               /* fake session position before the batch */
    int fake_len = 0;                 /* tokens committed to the fake session */
    char fake_tok[6][32];
    int n_tok = 0;

    /* t0 was already fed by the constrained pick before the cycle (server contract). */
    CHECK(p36_js_try(&fsm, batch[0], strlen(batch[0]), &fsm), "t0 feeds");
    fake_tok[n_tok][0] = '\0';
    strcpy(fake_tok[n_tok], batch[0]);
    n_tok++; fake_len++; fake_pos++;

    int cut_depth = -1;
    for (int d = 1; d <= 5; d++) {
        /* snapshot BEFORE feeding depth d, paired with the session position */
        p36_js_snapshot_take(&snaps[d], &fsm, fake_pos);
        p36_js_state next;
        if (!p36_js_try(&fsm, batch[d], strlen(batch[d]), &next)) {
            cut_depth = d;
            break;
        }
        fsm = next;
        strcpy(fake_tok[n_tok], batch[d]);
        n_tok++; fake_len++; fake_pos++;
    }
    CHECK(cut_depth == -1, "batch feeds cleanly when valid");

    /* Now a batch whose depth-3 draft violates the schema (\"c\" must be boolean). */
    const char *bad_batch[6] = {"{\"a\"", ":", "1", ",\"b\"", ":\"x\"", ",\"c\":\"no\"}"};
    p36_js_init(&fsm, &sch);
    fake_pos = 100; fake_len = 0; n_tok = 0;
    CHECK(p36_js_try(&fsm, bad_batch[0], strlen(bad_batch[0]), &fsm), "bad t0 feeds");
    strcpy(fake_tok[n_tok], bad_batch[0]); n_tok++; fake_len++; fake_pos++;
    p36_js_state state_at_depth[6];
    cut_depth = -1;
    for (int d = 1; d <= 5; d++) {
        p36_js_snapshot_take(&snaps[d], &fsm, fake_pos);
        state_at_depth[d] = fsm;
        p36_js_state next;
        if (!p36_js_try(&fsm, bad_batch[d], strlen(bad_batch[d]), &next)) {
            cut_depth = d;
            break;
        }
        fsm = next;
        strcpy(fake_tok[n_tok], bad_batch[d]); n_tok++; fake_len++; fake_pos++;
    }
    CHECK(cut_depth == 5, "violation detected at draft depth 5");
    if (cut_depth > 0) {
        /* The pairing: rewind the session to snap.pos, restore the FSM. */
        const int rewind_to = snaps[cut_depth].pos;
        /* snap[d] was taken before depth d was fed, at session position
         * 100 + d (t0 advanced the fake session to 101): the rewind target. */
        CHECK(rewind_to == 100 + cut_depth, "snapshot pos is the pre-depth position");
        /* simulate p36_session_rewind(session, rewind_to): truncate the fake session */
        fake_len = rewind_to - 100;
        fake_pos = rewind_to;
        CHECK(p36_js_snapshot_restore(&fsm, &snaps[cut_depth]), "snapshot restore ok");
        CHECK(memcmp(&fsm, &state_at_depth[cut_depth], sizeof(fsm)) == 0,
              "restored FSM equals the pre-depth state");
        /* kept tokens: t0 plus depths 1..cut_depth-1 == cut_depth tokens */
        CHECK(fake_len == cut_depth, "fake session cut to the last valid depth");
        /* decoding continues from the restored state: a valid token is accepted */
        p36_js_state next;
        memset(&next, 0, sizeof(next));
        const bool cont_ok = p36_js_try(&fsm, ",\"c\":true}", strlen(",\"c\":true}"), &next);
        CHECK(cont_ok, "valid continuation accepted after rollback");
        if (cont_ok) CHECK(p36_js_complete(&next), "continuation completes the object");
        /* and an invalid one is still rejected */
        p36_js_state next2;
        CHECK(!p36_js_try(&fsm, ",\"c\":\"no\"}", strlen(",\"c\":\"no\"}"), &next2),
              "invalid continuation still rejected after rollback");
        CHECK(!p36_js_try(&fsm, ",\"a\":1", strlen(",\"a\":1"), &next2),
              "rollback preserves the set of used keys");
        /* a bogus snapshot is refused */
        p36_js_snapshot bogus;
        memset(&bogus, 0, sizeof(bogus));
        CHECK(!p36_js_snapshot_restore(&fsm, &bogus), "untagged snapshot refused");
    }
    p36_js_schema_free(&sch);
}

/* try/split consistency, mirroring the fuzz harness invariants. */
static void test_try_consistency(void) {
    const char *S = "{\"type\":\"object\",\"properties\":{"
        "\"a\":{\"type\":\"integer\"},\"b\":{\"type\":\"array\",\"items\":{\"type\":\"string\",\"enum\":[\"p\",\"q\"]}}"
        "},\"required\":[\"a\"]}";
    p36_js_schema sch;
    CHECK(p36_js_compile(S, strlen(S), &sch), "consistency schema compiles");
    const char *cases[] = {
        "{\"a\":1,\"b\":[\"p\",\"q\"]}",
        "{\"a\":1,\"b\":[\"p\",\"r\"]}",
        "{\"a\":1,\"b\":[\"p\"",
        "{\"a\":\"x\"}",
        "{\"a\":1}",
        "",
        "{",
    };
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        const char *s = cases[c];
        const size_t n = strlen(s);
        p36_js_state st, out;
        p36_js_init(&st, &sch);
        bool step_ok = true;
        for (size_t i = 0; i < n; i++)
            if (!p36_js_feed(&st, (unsigned char)s[i])) { step_ok = false; break; }
        p36_js_state st2;
        p36_js_init(&st2, &sch);
        const bool try_ok = p36_js_try(&st2, s, n, &out);
        /* n == 0 makes no progress: try is false while the feed loop is
         * trivially true, mirroring p36_json_try's contract */
        CHECK(try_ok == (step_ok && n > 0), "try matches byte-by-byte feed");
        if (try_ok && n) {
            /* split at every point: two chained tries must agree */
            for (size_t mid = 1; mid < n; mid++) {
                p36_js_state a, o1, o2;
                p36_js_init(&a, &sch);
                const bool k1 = p36_js_try(&a, s, mid, &o1);
                const bool k2 = k1 && p36_js_try(&o1, s + mid, n - mid, &o2);
                CHECK(k2, "split try accepts what the whole try accepts");
                if (k2) CHECK(memcmp(&o2, &out, sizeof(out)) == 0, "split try reaches the same state");
            }
        }
        if (!step_ok) CHECK(st.bad, "failed feed latches bad");
    }
    p36_js_schema_free(&sch);
}

static void test_item_counts(void) {
    /* want: 0 refused, 1 accepted prefix, 2 complete */
    static const struct { const char *schema, *text; int want; } t[] = {
        {"{\"properties\":{\"a\":{\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"minItems\":1,\"maxItems\":3}}}", "{\"a\":[]", 0},
        {"{\"properties\":{\"a\":{\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"minItems\":1,\"maxItems\":3}}}", "{\"a\":[1]}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"minItems\":1,\"maxItems\":3}}}", "{\"a\":[1,2,3]}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"minItems\":1,\"maxItems\":3}}}", "{\"a\":[1,2,3,", 0},
        {"{\"properties\":{\"a\":{\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"minItems\":1,\"maxItems\":3}}}", "{\"a\":[1,2,", 1},
        {"{\"properties\":{\"a\":{\"type\":\"array\",\"maxItems\":0}}}", "{\"a\":[]}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"array\",\"maxItems\":0}}}", "{\"a\":[1", 0},
        {"{\"properties\":{\"a\":{\"type\":\"array\",\"minItems\":1,\"maxItems\":1,\"items\":{\"type\":\"array\",\"minItems\":2,\"maxItems\":2}}}}", "{\"a\":[[1,2]]}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"array\",\"minItems\":1,\"maxItems\":1,\"items\":{\"type\":\"array\",\"minItems\":2,\"maxItems\":2}}}}", "{\"a\":[[1]", 0},
        {"{\"properties\":{\"a\":{\"type\":\"array\",\"minItems\":1,\"maxItems\":1,\"items\":{\"type\":\"array\",\"minItems\":2,\"maxItems\":2}}}}", "{\"a\":[[1,2],", 0},
        {"{\"properties\":{\"a\":{\"type\":[\"array\",\"string\"],\"minItems\":2}}}", "{\"a\":\"x\"}", 2},
        {"{\"properties\":{\"a\":{\"type\":[\"array\",\"string\"],\"minItems\":2}}}", "{\"a\":[\"x\"]", 0},
        {"{\"properties\":{\"a\":{\"minItems\":2}}}", "{\"a\":1}", 2},
        {"{\"properties\":{\"a\":{\"minItems\":2}}}", "{\"a\":[1]", 0},
        {"{\"properties\":{\"a\":{\"type\":\"array\",\"maxItems\":9999999999}}}", "{\"a\":[1,2]}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"array\",\"maxItems\":1.0}}}", "{\"a\":[1,", 0},
        {"{\"properties\":{\"a\":{\"type\":[\"array\",\"null\"],\"minItems\":3,\"maxItems\":2}}}", "{\"a\":null}", 2},
        {"{\"properties\":{\"a\":{\"type\":[\"array\",\"null\"],\"minItems\":3,\"maxItems\":2}}}", "{\"a\":[", 0},
    };
    for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) {
        bool done = false;
        const bool ok = run(t[i].schema, t[i].text, &done);
        CHECK((ok ? done ? 2 : 1 : 0) == t[i].want, t[i].text);
    }
    CHECK(!compiles("{\"type\":\"object\",\"minItems\":1}"), "minItems on an object");
    CHECK(!compiles("{\"minItems\":-1}") && !compiles("{\"minItems\":1.5}") && !compiles("{\"minItems\":01}"), "bad count");
    CHECK(!compiles("{\"minItems\":\"1\"}") && !compiles("{\"minItems\":}"), "count of another type");
    CHECK(!compiles("{\"properties\":{\"a\":{\"type\":\"array\",\"minItems\":3,\"maxItems\":2}}}"), "empty count range");
    CHECK(!compiles("{\"minItems\":99999999999999999999}") && !compiles("{\"minItems\":1e}") &&
          !compiles("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"array\",\"minItems\":4294967295}}}"), "count out of range");
    CHECK(!compiles("{\"properties\":{\"a\":{\"minItems\":1,\"minItems\":1}}}"), "duplicate minItems");
}

static void test_string_length(void) {
    /* want: 0 refused, 1 accepted prefix, 2 complete */
    static const struct { const char *schema, *text; int want; } t[] = {
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"minLength\":2,\"maxLength\":3}}}", "{\"a\":\"x\"", 0},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"minLength\":2,\"maxLength\":3}}}", "{\"a\":\"xy\"}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"minLength\":2,\"maxLength\":3}}}", "{\"a\":\"xyz\"}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"minLength\":2,\"maxLength\":3}}}", "{\"a\":\"xyzw", 0},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"minLength\":2,\"maxLength\":3}}}", "{\"a\":\"한국어\"}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"minLength\":2,\"maxLength\":3}}}", "{\"a\":\"한국어요", 0},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"minLength\":2,\"maxLength\":3}}}", "{\"a\":\"한\"", 0},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"minLength\":2,\"maxLength\":3}}}", "{\"a\":\"\\n\\u0041\"}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"minLength\":2,\"maxLength\":3}}}", "{\"a\":\"\\n\"", 0},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"minLength\":2,\"maxLength\":3}}}", "{\"a\":\"abc\\", 0},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"maxLength\":1}}}", "{\"a\":\"\\ud83d\\ude00\"}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"maxLength\":1}}}", "{\"a\":\"\\ud83d\\n", 0},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"maxLength\":1}}}", "{\"a\":\"\\ud83d\\u0", 0},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"maxLength\":1}}}", "{\"a\":\"\\ud83d\\ud8", 0},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"maxLength\":1}}}", "{\"a\":\"\\ud83d\\uDC", 1},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"maxLength\":1}}}", "{\"a\":\"\\ud83d\\ude00x", 0},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"maxLength\":1}}}", "{\"a\":\"😀\"}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"maxLength\":1}}}", "{\"a\":\"😀\\", 0},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"minLength\":2}}}", "{\"a\":\"\\ud83d\\ude00\"", 0},
        {"{\"properties\":{\"a\":{\"enum\":[\"a\",\"한국\",\"abcd\"],\"minLength\":2,\"maxLength\":3}}}", "{\"a\":\"한국\"}", 2},
        {"{\"properties\":{\"a\":{\"enum\":[\"a\",\"한국\",\"abcd\"],\"minLength\":2,\"maxLength\":3}}}", "{\"a\":\"a", 0},
        {"{\"properties\":{\"a\":{\"type\":[\"string\",\"null\"],\"minLength\":1}}}", "{\"a\":null}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"maxLength\":0}}}", "{\"a\":\"\"}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"maxLength\":1}}}", "{\"a\":\"\\ud83d\\ude00\\", 0},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"maxLength\":1}}}", "{\"a\":\"\\ud800\\udc00\"}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"maxLength\":2}}}", "{\"a\":\"\\ud83dx\\", 0},
        {"{\"properties\":{\"a\":{\"enum\":[\"abc\"],\"maxLength\":3}}}", "{\"a\":\"abc\"}", 2},
        {"{\"properties\":{\"a\":{\"enum\":[\"abc\",\"abcd\"],\"maxLength\":3}}}", "{\"a\":\"abcd", 0},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"maxLength\":1}}}", "{\"a\":\"\\ud83d\"}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"maxLength\":1}}}", "{\"a\":\"\\ude00\"}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"maxLength\":1}}}", "{\"a\":\"\\ud83d\\ud83d", 0},
        {"{\"properties\":{\"a\":{\"type\":\"string\",\"maxLength\":2}}}", "{\"a\":\"\\ud83d\\ud83d\\ude00\"}", 2},
    };
    for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) {
        bool done = false;
        const bool ok = run(t[i].schema, t[i].text, &done);
        CHECK((ok ? done ? 2 : 1 : 0) == t[i].want, t[i].text);
    }
    CHECK(!run(t[0].schema, "{\"a\":\"\x80", NULL) && !run(t[0].schema, "{\"a\":\"\xed\x95\"", NULL),
          "a counted string must be UTF-8");
    CHECK(!compiles("{\"properties\":{\"a\":{\"type\":\"integer\",\"minLength\":1}}}"), "minLength on an integer");
    CHECK(!compiles("{\"properties\":{\"a\":{\"enum\":[\"a\"],\"minLength\":2}}}"), "no enum value left");
}

static void test_number_bounds(void) {
    /* want: 0 refused, 1 accepted prefix, 2 complete */
    static const struct { const char *schema, *text; int want; } t[] = {
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"minimum\":10,\"maximum\":25}}}", "{\"a\":1", 1},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"minimum\":10,\"maximum\":25}}}", "{\"a\":1}", 0},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"minimum\":10,\"maximum\":25}}}", "{\"a\":3", 0},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"minimum\":10,\"maximum\":25}}}", "{\"a\":25}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"minimum\":10,\"maximum\":25}}}", "{\"a\":26", 0},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"minimum\":10,\"maximum\":25}}}", "{\"a\":100", 0},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"minimum\":10,\"maximum\":25}}}", "{\"a\":-", 0},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"minimum\":10,\"maximum\":25}}}", "{\"a\":10.", 0},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"minimum\":10,\"maximum\":25}}}", "{\"a\":1e", 0},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"minimum\":0.5,\"exclusiveMaximum\":2}}}", "{\"a\":0", 1},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"minimum\":0.5,\"exclusiveMaximum\":2}}}", "{\"a\":0}", 0},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"minimum\":0.5,\"exclusiveMaximum\":2}}}", "{\"a\":0.4", 0},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"minimum\":0.5,\"exclusiveMaximum\":2}}}", "{\"a\":0.5}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"minimum\":0.5,\"exclusiveMaximum\":2}}}", "{\"a\":0.50}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"minimum\":0.5,\"exclusiveMaximum\":2}}}", "{\"a\":0.51}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"minimum\":0.5,\"exclusiveMaximum\":2}}}", "{\"a\":1.999}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"minimum\":0.5,\"exclusiveMaximum\":2}}}", "{\"a\":2", 0},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"minimum\":0.5,\"exclusiveMaximum\":2}}}", "{\"a\":1e", 0},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"exclusiveMinimum\":-1.5,\"maximum\":-1}}}", "{\"a\":1", 0},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"exclusiveMinimum\":-1.5,\"maximum\":-1}}}", "{\"a\":-1}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"exclusiveMinimum\":-1.5,\"maximum\":-1}}}", "{\"a\":-1.4999}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"exclusiveMinimum\":-1.5,\"maximum\":-1}}}", "{\"a\":-1.5}", 0},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"exclusiveMinimum\":-1.5,\"maximum\":-1}}}", "{\"a\":-1.51", 0},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"exclusiveMinimum\":-1.5,\"maximum\":-1}}}", "{\"a\":-0", 0},
        {"{\"properties\":{\"a\":{\"minimum\":3}}}", "{\"a\":3}", 2},
        {"{\"properties\":{\"a\":{\"minimum\":3}}}", "{\"a\":2}", 0},
        {"{\"properties\":{\"a\":{\"minimum\":3}}}", "{\"a\":25}", 2},
        {"{\"properties\":{\"a\":{\"minimum\":3}}}", "{\"a\":\"x\"}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"exclusiveMinimum\":1.2,\"exclusiveMaximum\":3}}}", "{\"a\":2}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"exclusiveMinimum\":1.2,\"exclusiveMaximum\":3}}}", "{\"a\":3", 0},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"minimum\":0}}}", "{\"a\":-", 0},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"minimum\":0}}}", "{\"a\":99999999999999999999999}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"maximum\":9223372036854775807}}}", "{\"a\":9223372036854775807}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"maximum\":9223372036854775807}}}", "{\"a\":9223372036854775808", 0},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"minimum\":-1.5e2,\"maximum\":1E+2}}}", "{\"a\":-150}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"minimum\":-1.5e2,\"maximum\":1E+2}}}", "{\"a\":101", 0},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"minimum\":1,\"exclusiveMinimum\":1}}}", "{\"a\":1}", 0},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"maximum\":1e-18}}}", "{\"a\":0.000000000000000001}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"minimum\":-9223372036854775808}}}", "{\"a\":-9223372036854775808}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"minimum\":-9223372036854775808}}}", "{\"a\":-9223372036854775809", 0},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"maximum\":18446744073709551615}}}", "{\"a\":18446744073709551615}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"maximum\":18446744073709551615}}}", "{\"a\":18446744073709551616", 0},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"exclusiveMinimum\":9223372036854775807}}}", "{\"a\":9223372036854775807}", 0},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"exclusiveMinimum\":9223372036854775807}}}", "{\"a\":9223372036854775808}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"minimum\":0.1,\"maximum\":1000000000000000000}}}", "{\"a\":0", 0},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"minimum\":0.1,\"maximum\":1000000000000000000}}}", "{\"a\":1000000000000000000}", 2},
        {"{\"properties\":{\"a\":{\"type\":[\"integer\",\"null\"],\"minimum\":2,\"maximum\":1}}}", "{\"a\":null}", 2},
        {"{\"properties\":{\"a\":{\"type\":[\"integer\",\"null\"],\"minimum\":2,\"maximum\":1}}}", "{\"a\":1", 0},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"exclusiveMinimum\":0}}}", "{\"a\":0.000000000000000000", 1},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"exclusiveMinimum\":0}}}", "{\"a\":0.0000000000000000000", 0},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"exclusiveMinimum\":0}}}", "{\"a\":0.000000000000000001}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"exclusiveMinimum\":1}}}", "{\"a\":1.0000001}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"exclusiveMinimum\":1}}}", "{\"a\":1.0000000", 0},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"minimum\":1}}}", "{\"a\":1.00000000000000000000000}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"exclusiveMaximum\":-0.5}}}", "{\"a\":-0.5000000", 1},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"exclusiveMaximum\":-0.5}}}", "{\"a\":-0.50000000", 0},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"exclusiveMaximum\":0}}}", "{\"a\":0", 0},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"exclusiveMaximum\":0}}}", "{\"a\":-1}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"minimum\":5,\"exclusiveMinimum\":3}}}", "{\"a\":4}", 0},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"exclusiveMinimum\":3,\"minimum\":2}}}", "{\"a\":3}", 0},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"maximum\":1}}}", "{\"a\":1.01", 0},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"minimum\":1.5}}}", "{\"a\":1.4", 0},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"minimum\":-1.5}}}", "{\"a\":-2}", 0},
        {"{\"properties\":{\"a\":{\"type\":\"integer\",\"minimum\":-1.5}}}", "{\"a\":-1}", 2},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"exclusiveMaximum\":0}}}", "{\"a\":-0}", 0},
        {"{\"properties\":{\"a\":{\"type\":\"number\",\"exclusiveMaximum\":0}}}", "{\"a\":-0.1}", 2},
    };
    for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) {
        bool done = false;
        const bool ok = run(t[i].schema, t[i].text, &done);
        CHECK((ok ? done ? 2 : 1 : 0) == t[i].want, t[i].text);
    }
    /* A prefix is accepted when a number in the range starts with it, and only then. */
    for (int lo = -12; lo <= 105; lo += lo < 12 ? 1 : 31) {
        for (int hi = lo; hi <= lo + 115; hi += 5) {
            char schema[160];
            snprintf(schema, sizeof(schema),
                     "{\"properties\":{\"a\":{\"type\":\"integer\",\"minimum\":%d,\"maximum\":%d}}}", lo, hi);
            for (int n = -30; n <= 230; n++) {
                char prefix[16], text[40], number[16];
                snprintf(prefix, sizeof(prefix), "%d", n);
                bool want = false;
                for (int k = lo; k <= hi && !want; k++) {
                    snprintf(number, sizeof(number), "%d", k);
                    want = !strncmp(number, prefix, strlen(prefix));
                }
                snprintf(text, sizeof(text), "{\"a\":%s", prefix);
                CHECK(run(schema, text, NULL) == want, text);
                strcat(text, "}");
                CHECK(run_done(schema, text) == (n >= lo && n <= hi), text);
            }
        }
    }
    /* Zeros that only the exponent takes back: the bound is 10, then 1.5. */
    static char zeros[10002], longer[10200];
    memset(zeros, '0', sizeof(zeros) - 1);
    snprintf(longer, sizeof(longer), "{\"properties\":{\"a\":{\"type\":\"integer\",\"minimum\":1%se-10000}}}", zeros);
    CHECK(!run_done(longer, "{\"a\":9}") && run_done(longer, "{\"a\":10}"), "long mantissa and exponent");
    snprintf(longer, sizeof(longer), "{\"properties\":{\"a\":{\"type\":\"integer\",\"maximum\":1.5%s}}}", zeros);
    CHECK(!run_done(longer, "{\"a\":14}") && run_done(longer, "{\"a\":1}"), "long fraction");
    static const char *const bad[] = {
        "\"type\":\"integer\",\"minimum\":1.2,\"maximum\":1.8", "\"type\":\"number\",\"minimum\":2,\"maximum\":1",
        "\"type\":\"number\",\"minimum\":1,\"exclusiveMaximum\":1", "\"minimum\":18446744073709551616", "\"minimum\":1e-19",
        "\"minimum\":0.1,\"maximum\":9223372036854775807", "\"minimum\":1e99999999999", "\"minimum\":true",
        "\"exclusiveMinimum\":true", "\"minimum\":\"1\"", "\"minimum\":1,\"minimum\":1", "\"minimum\":-",
        "\"type\":\"string\",\"minimum\":1", "\"multipleOf\":2",
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        char schema[160];
        snprintf(schema, sizeof(schema), "{\"properties\":{\"a\":{%s}}}", bad[i]);
        CHECK(!compiles(schema), bad[i]);
    }
}

static void test_root_array(void) {
    /* want: 0 refused, 1 accepted prefix, 2 complete */
    static const struct { const char *schema, *text; int want; } t[] = {
        {"{\"type\":\"array\",\"items\":{\"type\":\"string\"},\"minItems\":1,\"maxItems\":2}", " [ \"a\", \"b\" ] ", 2},
        {"{\"type\":\"array\",\"items\":{\"type\":\"string\"},\"minItems\":1,\"maxItems\":2}", "[\"a\",\"b\",", 0},
        {"{\"type\":\"array\",\"items\":{\"type\":\"string\"},\"minItems\":1,\"maxItems\":2}", "[]", 0},
        {"{\"type\":\"array\",\"items\":{\"type\":\"string\"},\"minItems\":1,\"maxItems\":2}", "{", 0},
        {"{\"type\":\"array\",\"items\":{\"type\":\"string\"},\"minItems\":1,\"maxItems\":2}", "[1", 0},
        {"{\"items\":{\"type\":\"object\",\"properties\":{\"a\":{}},\"required\":[\"a\"]}}", "[{\"a\":[1]},{\"a\":2}]", 2},
        {"{\"items\":{\"type\":\"object\",\"properties\":{\"a\":{}},\"required\":[\"a\"]}}", "[{}", 0},
        {"{\"type\":[\"array\",\"object\"]}", "{\"a\":1}", 2},
        {"{\"type\":[\"array\",\"object\"]}", "[1]", 2},
        {"{\"type\":[\"object\",\"null\"]}", "[", 0},
        {"{\"type\":[\"array\",\"object\",\"string\",\"number\",\"integer\",\"boolean\",\"null\"]}", "[1]", 2},
        {"{\"properties\":{\"a\":{}},\"items\":{}}", "[1]", 2},
        {"{}", "[", 0},
        {"{\"type\":\"array\"}", "[1][", 0},
        {"{\"type\":\"array\"}", "\"a\"", 0},
        {"{\"type\":\"array\"}", "    [            1]", 2},
    };
    for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) {
        bool done = false;
        const bool ok = run(t[i].schema, t[i].text, &done);
        CHECK((ok ? done ? 2 : 1 : 0) == t[i].want, t[i].text);
    }
    /* A snapshot before the bracket restores the start of the answer. */
    p36_js_schema sch;
    CHECK(p36_js_compile("{\"type\":\"array\"}", 16, &sch), "array schema");
    p36_js_state st;
    p36_js_snapshot snap;
    p36_js_init(&st, &sch);
    p36_js_snapshot_take(&snap, &st, 7);
    CHECK(p36_js_try(&st, "[true", 5, &st) && p36_js_snapshot_restore(&st, &snap), "restore a root array");
    bool done = p36_js_try(&st, "[1]", 3, &st) && p36_js_complete(&st);
    CHECK(done, "the start state is back");
    p36_js_schema_free(&sch);
}

/* n subschemas below the root, 64 properties for each of up to 64 objects in each of three branches. */
static bool compiles_nodes(int n) {
    static char big[400000];
    size_t at = (size_t)snprintf(big, sizeof(big), "{\"properties\":{");
    for (int b = 0; n > 0; b++) {
        n--;
        at += (size_t)snprintf(big + at, sizeof(big) - at, "%s\"b%d\":{\"properties\":{", b ? "," : "", b);
        for (int o = 0; o < 64 && n > 0; o++) {
            n--;
            at += (size_t)snprintf(big + at, sizeof(big) - at, "%s\"o%d\":{\"properties\":{", o ? "," : "", o);
            for (int k = 0; k < 64 && n > 0; k++, n--)
                at += (size_t)snprintf(big + at, sizeof(big) - at, "%s\"p%d\":{}", k ? "," : "", k);
            at += (size_t)snprintf(big + at, sizeof(big) - at, "}}");
        }
        at += (size_t)snprintf(big + at, sizeof(big) - at, "}}");
    }
    snprintf(big + at, sizeof(big) - at, "}}");
    return compiles(big);
}

static void test_schema_size(void) {
    CHECK(compiles_nodes(P36_JS_MAX_NODES - 1), "the largest schema");
    CHECK(!compiles_nodes(P36_JS_MAX_NODES), "one subschema too many");
    const char *name = "{\"properties\":{\"a\":{}},\"required\":[\"0123456789012345678901234567890123456789012345678901234567890123\"]}";
    p36_js_schema sch;
    CHECK(!p36_js_compile(name, strlen(name), &sch) && strstr(sch.err, "too long"), "a long name in required");
    p36_js_schema_free(&sch);
}

/* Values of different kinds one after the other: nothing of the last one may count for the next. */
static void test_value_sequence(void) {
    static const struct { const char *items, *text; int want; } t[] = {
        {"\"type\":[\"boolean\",\"string\"],\"maxLength\":3", "[true,\"abc\",false,\"\"]", 2},
        {"\"type\":\"string\",\"maxLength\":1", "[\"\\ud83d\",\"\\ude00x", 0},
        {"\"type\":\"integer\",\"minimum\":-1,\"maximum\":5", "[-1,5]", 2},
        {"\"type\":\"number\",\"minimum\":0,\"maximum\":20", "[0.5,30", 0},
        {"\"type\":\"integer\",\"minimum\":10", "[99999999999999999999999,5]", 0},
        {"\"type\":\"number\",\"exclusiveMinimum\":0", "[0.5,0]", 0},
        {"\"type\":[\"number\",\"string\",\"array\",\"boolean\"],\"minimum\":-2,\"maximum\":2,\"maxLength\":1",
         "[\"\\u0041\",-1.21,\"\",false,\"한\",[0,1],[2],\"\",2]", 2},
        {"\"type\":[\"number\",\"array\"],\"minimum\":1,\"maxItems\":1", "[[7],[7,", 0},
    };
    for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) {
        char schema[256];
        bool done = false;
        snprintf(schema, sizeof(schema), "{\"type\":\"array\",\"items\":{%s}}", t[i].items);
        const bool ok = run(schema, t[i].text, &done);
        CHECK((ok ? done ? 2 : 1 : 0) == t[i].want, t[i].text);
    }
}

int main(void) {
    test_compile_accept();
    test_compile_reject();
    test_schema_strings();
    test_fsm_valid();
    test_fsm_invalid();
    test_object_keys();
    test_fixed_text();
    test_pick();
    test_snapshot_rewind_pairing();
    test_try_consistency();
    test_item_counts();
    test_string_length();
    test_number_bounds();
    test_root_array();
    test_schema_size();
    test_value_sequence();
    printf("test_json_schema: %d checks, %d failures\n", total, fails);
    return fails ? 1 : 0;
}
