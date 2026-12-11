/* ---- tolerant tool-call recovery ------------------------------
 * Included by p36_test.c.  Unit tests for toolfix_repair_json() and
 * tool_repair_apply() (src/server/server_06_json_escape.inc). */
static int fix_run(const char *text, bool thinking, char **content,
                   char **reasoning, tool_calls *calls) {
    /* Strict parse only (no recovery), then the repair helper on its own. */
    *content = NULL; *reasoning = NULL;
    memset(calls, 0, sizeof(*calls));
    if (!parse_generated_message_with_orders(text, thinking, NULL, content, reasoning, calls)) {
        free(*content); free(*reasoning);
        *content = xstrdup(text); *reasoning = NULL;
        tool_calls_free(calls);
    }
    return tool_repair_apply(text, thinking, NULL, content, reasoning, calls);
}

/* End to end through the server's response parser, which calls the repair. */
static void fix_expect_response(const char *text, bool thinking, const char *finish_in,
                                const char *finish_out, int ncalls, const char *name0,
                                const char *args0, const char *content) {
    const char *fin = finish_in;
    char err[160] = {0};
    bool rec = false, inc = false;
    char *c = NULL, *r = NULL;
    tool_calls k = {0};
    bool ok = parse_generated_message_for_response(text, thinking, true, true, &fin, err,
                                                   sizeof(err), &c, &r, &k, &rec, &inc);
    if (k.len != ncalls || strcmp(fin, finish_out) || strcmp(c ? c : "", content))
        fprintf(stderr, "response case failed: %s\n ok=%d len=%d finish=%s content=[%s]\n", text,
                ok, k.len, fin, c ? c : "");
    (void)ok;
    TEST_ASSERT(k.len == ncalls);
    TEST_ASSERT(!strcmp(fin, finish_out));
    TEST_ASSERT(!strcmp(c ? c : "", content));
    if (ncalls > 0 && k.len == ncalls) {
        TEST_ASSERT(!strcmp(k.v[0].name, name0));
        TEST_ASSERT(!strcmp(k.v[0].arguments, args0));
    }
    free(c); free(r); tool_calls_free(&k);
}

static void fix_expect_json(const char *in, const char *want) {
    char *out = toolfix_repair_json(in);
    if (!want) { TEST_ASSERT(out == NULL); free(out); return; }
    TEST_ASSERT(out != NULL);
    if (out) {
        char *m = json_minify_raw_value(out);
        if (strcmp(m, want)) fprintf(stderr, "repair mismatch: in=%s got=%s want=%s\n", in, m, want);
        TEST_ASSERT(!strcmp(m, want));
        free(m);
    }
    free(out);
}

#define FIX_CASE_BEGIN(text, think) \
    { char *c_ = NULL, *r_ = NULL; tool_calls k_ = {0}; \
      int kinds_ = fix_run((text), (think), &c_, &r_, &k_); (void)kinds_;
#define FIX_CASE_END() free(c_); free(r_); tool_calls_free(&k_); }

static void fix_expect_call(const char *text, bool think, int kinds, const char *name,
                            const char *args, const char *content) {
    FIX_CASE_BEGIN(text, think)
    if (kinds_ != kinds || k_.len != 1 || strcmp(k_.v[0].name, name) ||
        strcmp(k_.v[0].arguments, args) || strcmp(c_ ? c_ : "", content))
        fprintf(stderr, "case failed: %s\n kinds=%d len=%d name=%s args=%s content=[%s]\n", text, kinds_,
                k_.len, k_.len ? k_.v[0].name : "", k_.len ? k_.v[0].arguments : "", c_ ? c_ : "");
    TEST_ASSERT(kinds_ == kinds);
    TEST_ASSERT(k_.len == 1);
    if (k_.len == 1) {
        TEST_ASSERT(!strcmp(k_.v[0].name, name));
        TEST_ASSERT(!strcmp(k_.v[0].arguments, args));
    }
    TEST_ASSERT(!strcmp(c_ ? c_ : "", content));
    FIX_CASE_END()
}

static void fix_expect_untouched(const char *text, bool think) {
    FIX_CASE_BEGIN(text, think)
    TEST_ASSERT(kinds_ == 0);
    FIX_CASE_END()
}

static void test_tool_repair(void) {
    /* --- JSON repair table --- */
    fix_expect_json("{'a': True, 'b': None, 'c': False}", "{\"a\":true,\"b\":null,\"c\":false}");
    fix_expect_json("{\"a\": True, \"b\": [None, False,],}", "{\"a\":true,\"b\":[null,false]}");
    fix_expect_json("{'s': 'it\\'s \"q\"'}", "{\"s\":\"it's \\\"q\\\"\"}");
    fix_expect_json("{'s': \"it's\"}", "{\"s\":\"it's\"}");
    fix_expect_json("{'s': 'line1\\nline2\\ttab\\\\back'}", "{\"s\":\"line1\\nline2\\ttab\\\\back\"}");
    fix_expect_json("{'s': '\xc3\xa9\xe2\x82\xac \\x41'}", "{\"s\":\"\xc3\xa9\xe2\x82\xac \\u0041\"}");
    fix_expect_json("{'msg': 'True story', 'ok': True}", "{\"msg\":\"True story\",\"ok\":true}");
    fix_expect_json("{\"msg\": \"None of False\", 'ok': None}", "{\"msg\":\"None of False\",\"ok\":null}");
    fix_expect_json("{'a': {'b': [1, 2.5, {'c': None,}],},}", "{\"a\":{\"b\":[1,2.5,{\"c\":null}]}}");
    fix_expect_json("{'k': 'a,}'}", "{\"k\":\"a,}\"}");
    fix_expect_json("{'a': }", NULL);
    fix_expect_json("{'a': 'unterminated}", NULL);
    fix_expect_json("{'a': Truee}", NULL);
    fix_expect_json("{'a': 1} trailing", NULL);

    /* --- dialect (a): block left in content / rejected by strict --- */
    fix_expect_call("Let me look.\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>",
                    false, TOOLFIX_A, "bash", "{\"command\":\"ls -la\"}", "Let me look.");
    fix_expect_call("<tool_call>\n<function=read>\n<parameter=path>\n/a\n</parameter>\n</tool_call>",
                    false, TOOLFIX_A, "read", "{\"path\":\"/a\"}", "");
    fix_expect_call("<function=write>\n<parameter=code>\nif a < b && c > d &amp; &lt;x\n</parameter>\n</function>",
                    false, TOOLFIX_A, "write", "{\"code\":\"if a < b && c > d &amp; &lt;x\"}", "");
    fix_expect_call("x\n<function=write>\n<parameter=code>\n<div class=\"a\">&nbsp;1 < 2</div>\n</parameter>\n</function>",
                    false, TOOLFIX_A, "write", "{\"code\":\"<div class=\\\"a\\\">&nbsp;1 < 2</div>\"}", "x");
    fix_expect_call("<function=run>\n<parameter=opts>\n{\"a\": [1, 2, {\"b\": null}], \"c\": \"x\"}\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>",
                    false, TOOLFIX_A, "run", "{\"opts\":{\"a\":[1,2,{\"b\":null}],\"c\":\"x\"},\"n\":3}", "");
    fix_expect_call("<function=say>\n<parameter=t>\nh\xc3\xa9llo \"q\" back\\slash\n2nd line \xe2\x82\xac\n</parameter>\n</function>",
                    false, TOOLFIX_A, "say", "{\"t\":\"h\xc3\xa9llo \\\"q\\\" back\\\\slash\\n2nd line \xe2\x82\xac\"}", "");
    fix_expect_call("<think>plan it</think>\n\nOk.\n<function=bash>\n<parameter=command>\npwd\n</parameter>\n</function>",
                    true, TOOLFIX_A, "bash", "{\"command\":\"pwd\"}", "Ok.");
    {
        FIX_CASE_BEGIN("<function=a>\n<parameter=x>\n1\n</parameter>\n</function>\n<function=b>\n<parameter=y>\n2\n</parameter>\n</function>", false)
        TEST_ASSERT(kinds_ == TOOLFIX_A);
        TEST_ASSERT(k_.len == 2);
        if (k_.len == 2) {
            TEST_ASSERT(!strcmp(k_.v[0].name, "a") && !strcmp(k_.v[1].name, "b"));
            TEST_ASSERT(!strcmp(k_.v[1].arguments, "{\"y\":2}"));
        }
        TEST_ASSERT(!strcmp(c_ ? c_ : "", ""));
        FIX_CASE_END()
    }
    {   /* reasoning survives */
        FIX_CASE_BEGIN("<think>why</think>\n\n<function=a>\n<parameter=x>\n1\n</parameter>\n</function>", true)
        TEST_ASSERT(k_.len == 1);
        TEST_ASSERT(r_ && !strcmp(r_, "why"));
        FIX_CASE_END()
    }

    /* --- dialect (b): Python-style literals in arguments --- */
    fix_expect_call("<tool_call>{\"name\": \"f\", \"arguments\": {\"a\": True, \"b\": None, \"c\": False,}}</tool_call>",
                    false, TOOLFIX_A | TOOLFIX_B, "f", "{\"a\":true,\"b\":null,\"c\":false}", "");
    fix_expect_call("ok\n<tool_call>{'name': 'read', 'arguments': {'path': '/a', 'n': 3, 'q': 'it\\'s \"x\"'}}</tool_call>",
                    false, TOOLFIX_A | TOOLFIX_B, "read", "{\"path\":\"/a\",\"n\":3,\"q\":\"it's \\\"x\\\"\"}", "ok");
    fix_expect_call("<tool_call>{'name': 'f', 'arguments': {'msg': 'True story', 'ok': True, 'nest': {'l': [None, 'None']}}}</tool_call>",
                    false, TOOLFIX_A | TOOLFIX_B, "f", "{\"msg\":\"True story\",\"ok\":true,\"nest\":{\"l\":[null,\"None\"]}}", "");
    fix_expect_call("<tool_call>{'name': 'f', 'arguments': {'t': '\xc3\xa9\\n\xe2\x82\xac'}}</tool_call>",
                    false, TOOLFIX_A | TOOLFIX_B, "f", "{\"t\":\"\xc3\xa9\\n\xe2\x82\xac\"}", "");
    fix_expect_call("<function=f>\n<parameter=flag>\nTrue\n</parameter>\n<parameter=opts>\n{'a': None, 'b': 'x',}\n</parameter>\n<parameter=msg>\nTrue story\n</parameter>\n</function>",
                    false, TOOLFIX_A | TOOLFIX_B, "f", "{\"flag\":true,\"opts\":{\"a\":null,\"b\":\"x\"},\"msg\":\"True story\"}", "");
    /* strict accepts the call but the arguments are a non-JSON string */
    fix_expect_call("<tool_call>{\"name\": \"f\", \"arguments\": \"{'a': True, 'b': 'x',}\"}</tool_call>",
                    false, TOOLFIX_B, "f", "{\"a\":true,\"b\":\"x\"}", "");

    /* --- still not valid JSON: original left untouched --- */
    fix_expect_untouched("<tool_call>{'name': 'f', 'arguments': {'a': }}</tool_call>", false);
    {
        FIX_CASE_BEGIN("<tool_call>{\"name\": \"f\", \"arguments\": \"{'a': oops\"}</tool_call>", false)
        TEST_ASSERT(kinds_ == 0);
        TEST_ASSERT(k_.len == 1 && !strcmp(k_.v[0].arguments, "{'a': oops"));
        FIX_CASE_END()
    }

    /* --- valid input is unchanged: strict path wins, repair reports nothing --- */
    {
        const char *valid[] = {
            "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>",
            "<tool_call>{\"name\": \"f\", \"arguments\": {\"a\": true, \"s\": \"True\"}}</tool_call>",
            "Plain answer with True and None and 'quotes'.",
            "",
        };
        for (size_t i = 0; i < sizeof(valid) / sizeof(valid[0]); i++) {
            const char *fin = "stop";
            char err[160] = {0};
            bool rec = false, inc = false;
            char *c1 = NULL, *r1 = NULL, *c2 = NULL, *r2 = NULL;
            tool_calls k1 = {0}, k2 = {0};
            (void)parse_generated_message_for_response(valid[i], false, true, true, &fin, err, sizeof(err),
                                                       &c1, &r1, &k1, &rec, &inc);
            fin = "stop";
            (void)parse_generated_message_for_response(valid[i], false, true, true, &fin, err, sizeof(err),
                                                       &c2, &r2, &k2, &rec, &inc);
            int kinds = tool_repair_apply(valid[i], false, NULL, &c2, &r2, &k2);
            TEST_ASSERT(kinds == 0);
            TEST_ASSERT(k1.len == k2.len);
            TEST_ASSERT(!strcmp(c1 ? c1 : "", c2 ? c2 : ""));
            for (int j = 0; j < k1.len && j < k2.len; j++)
                TEST_ASSERT(!strcmp(k1.v[j].arguments, k2.v[j].arguments));
            free(c1); free(r1); free(c2); free(r2);
            tool_calls_free(&k1); tool_calls_free(&k2);
        }
    }

    /* --- through the server response parser (recovery is wired in there) --- */
    fix_expect_response("Let me look.\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>",
                        false, "stop", "stop", 1, "bash", "{\"command\":\"ls\"}", "Let me look.");
    /* block closed by </tool_call> without </function>: strict rejects it, repair recovers
     * it and a "length" finish becomes "stop" because the call is complete */
    fix_expect_response("<tool_call>\n<function=read>\n<parameter=path>\n/a\n</parameter>\n</tool_call>",
                        false, "length", "stop", 1, "read", "{\"path\":\"/a\"}", "");
    fix_expect_response("<tool_call>{'name': 'f', 'arguments': {'a': True,}}</tool_call>",
                        false, "stop", "stop", 1, "f", "{\"a\":true}", "");
    /* cut-off call with no complete block keeps the truncation path, not repair */
    fix_expect_response("ok <tool_call>\n<function=bash>\n<parameter=command>\nls", false,
                        "length", "length", 0, NULL, NULL, "ok");

    /* --- samples captured from real failing runs: all four are failures
     * that are NOT recoverable blocks; they must stay untouched --- */
    fix_expect_untouched("<tool_call>\n<function=MP78ATL\n</function>\n</tool_call>", false);
    fix_expect_untouched("Image 1 shows a printed code: \"02JT9H\". Image 2 shows colored circles: one red circle and one blue circle, totaling 2 circles. The format requires TEXT_IMAGE=1, CODE=02JT9H, CIRCLES=2. </parameter> </invoke>", false);
    fix_expect_untouched("mode=tool_call code=J6UHPV json_object refused (HTTP 400: {'error': {'message': 'image encode failed on work); tool_call args=", false);
    fix_expect_untouched("tool_calls=1 json_ok=False", false);
    fix_expect_untouched("<think>unterminated <function=a>\n<parameter=x>\n1\n</parameter>\n</function>", true);
}
