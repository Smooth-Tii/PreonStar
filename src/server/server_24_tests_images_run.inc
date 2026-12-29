/* unit tests: inline images, response_language, and the p36_server_unit_tests_run() driver.
 * Split out of server_18_parse_options.inc (textual include, order matters: see MAP.md). */
static void test_anthropic_inline_image_content(void) {
    buf json = {0};
    buf_puts(&json,
        "[{\"role\":\"user\",\"content\":[{\"type\":\"image\","
        "\"source\":{\"type\":\"base64\",\"media_type\":\"image/png\","
        "\"data\":\"");
    buf_puts(&json, test_inline_png_base64);
    buf_puts(&json, "\"}},{\"type\":\"text\",\"text\":\"describe\"}]}]");
    const char *p = json.ptr;
    chat_msgs msgs = {0};
    TEST_ASSERT(parse_anthropic_messages(&p, &msgs));
    TEST_ASSERT(msgs.len == 1);
    TEST_ASSERT(msgs.v[0].images.len == 1);
    TEST_ASSERT(strstr(msgs.v[0].content, "describe") != NULL);
    chat_msgs_free(&msgs);
    buf_free(&json);
}

static void test_responses_inline_image_content(void) {
    buf json = {0};
    buf_puts(&json, "[{\"type\":\"input_text\",\"text\":\"describe \"},"
                   "{\"type\":\"input_image\",\"image_url\":\"data:image/png;base64,");
    buf_puts(&json, test_inline_png_base64);
    buf_puts(&json, "\"}]");
    const char *p = json.ptr;
    chat_msg msg = {0};
    TEST_ASSERT(parse_openai_content(&p, &msg));
    TEST_ASSERT(msg.images.len == 1);
    TEST_ASSERT(strstr(msg.content, "describe ") == msg.content);
    chat_msg_free(&msg);
    buf_free(&json);
}

static void test_anthropic_tool_image_output(void) {
    buf json = {0};
    buf_puts(&json, "[{\"content\":[{\"type\":\"tool_result\","
                    "\"tool_use_id\":\"tool_test\",\"content\":["
                    "{\"type\":\"text\",\"text\":\"read image\"},"
                    "{\"type\":\"image\",\"source\":{\"type\":\"base64\","
                    "\"media_type\":\"image/png\",\"data\":\"");
    buf_puts(&json, test_inline_png_base64);
    buf_puts(&json, "\"}}]}],\"role\":\"user\"}]");
    const char *p = json.ptr;
    chat_msgs msgs = {0};
    TEST_ASSERT(parse_anthropic_messages(&p, &msgs));
    TEST_ASSERT(msgs.len == 1 && msgs.v[0].images.len == 1);
    TEST_ASSERT(strstr(msgs.v[0].content, "<tool_response>\nread image") != NULL);
    TEST_ASSERT(strstr(msgs.v[0].content, msgs.v[0].images.v[0].marker) != NULL);
    chat_msgs_free(&msgs);
    buf_free(&json);
    const char *invalid[] = {
        "[{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"content\":["
        "{\"type\":\"tool_use\",\"name\":\"bash\",\"input\":{}}]}]}]",
        "[{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"content\":["
        "{\"type\":\"tool_result\",\"content\":\"nested\"}]}]}]",
    };
    for (size_t i = 0; i < 2; i++) {
        p = invalid[i];
        TEST_ASSERT(!parse_anthropic_messages(&p, &msgs));
        chat_msgs_free(&msgs);
    }
}

static void test_responses_tool_image_output(void) {
    const char *types[] = {"function_call_output", "custom_tool_call_output", "reasoning"};
    for (size_t i = 0; i < 3; i++) {
        buf json = {0};
        buf_puts(&json, "[{\"type\":\"");
        buf_puts(&json, types[i]);
        buf_puts(&json, "\",\"call_id\":\"call_test\",\"output\":["
                       "{\"type\":\"input_text\",\"text\":\"read image\"},"
                       "{\"type\":\"input_image\",\"image_url\":\"data:image/png;base64,");
        buf_puts(&json, test_inline_png_base64);
        buf_puts(&json, "\"}]}]");
        const char *p = json.ptr;
        chat_msgs msgs = {0};
        bool ok = parse_responses_input(&p, &msgs);
        TEST_ASSERT(ok == (i < 2));
        if (ok) {
            TEST_ASSERT(msgs.len == 1 && !strcmp(msgs.v[0].role, "tool"));
            TEST_ASSERT(msgs.v[0].images.len == 1);
            TEST_ASSERT(strstr(msgs.v[0].content, msgs.v[0].images.v[0].marker) != NULL);
        }
        chat_msgs_free(&msgs);
        buf_free(&json);
    }
}

static void test_tool_only_continuation_binding(void) {
    const char *p = "[{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"call-secret\",\"content\":\"done\"}]}]";
    chat_msgs msgs = {0};
    TEST_ASSERT(parse_anthropic_messages(&p, &msgs));
    request r = {.api = API_ANTHROPIC};
    request_note_tool_continuation(&r, &msgs, "tools");
    TEST_ASSERT(r.continuation_count == 1);
    TEST_ASSERT(!strcmp(r.continuation_ids[0], "call-secret"));
    char *ids[] = {"call-secret"};
    server_slot slot = {.pending_ids = ids, .pending_count = 1,
                        .pending_api = API_ANTHROPIC, .pending_tools = "tools"};
    TEST_ASSERT(slot_pending_matches(&slot, &r));
    slot.pending_pos = 1;
    TEST_ASSERT(!slot_pending_matches(&slot, &r));
    slot.pending_pos = 0;
    slot.pending_tools = "different tools";
    TEST_ASSERT(!slot_pending_matches(&slot, &r));
    slot.pending_tools = "tools";
    const char *lang = "\"ko\"";
    TEST_ASSERT(parse_response_language(&lang, &r) && !slot_pending_matches(&slot, &r));
    slot.pending_language = r.response_language;
    TEST_ASSERT(slot_pending_matches(&slot, &r));
    lang = "\"fr\"";
    TEST_ASSERT(parse_response_language(&lang, &r) && !slot_pending_matches(&slot, &r));
    r.json_mode = 1;
    TEST_ASSERT(slot_pending_matches(&slot, &r));
    r.json_mode = 0;
    r.response_language = NULL;   /* no field: the live context goes on in its language */
    TEST_ASSERT(slot_pending_matches(&slot, &r));
    ids[0] = "other-call";
    TEST_ASSERT(!slot_pending_matches(&slot, &r));
    request_free(&r);
    chat_msgs_free(&msgs);

    p = "[{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"call-secret\",\"content\":\"done\"},\"new user instruction\"]}]";
    TEST_ASSERT(parse_anthropic_messages(&p, &msgs));
    r.api = API_ANTHROPIC;
    request_note_tool_continuation(&r, &msgs, "tools");
    TEST_ASSERT(r.continuation_count == 0);
    request_free(&r);
    chat_msgs_free(&msgs);

    p = "[{\"role\":\"user\",\"content\":\"<tool_response>call-secret</tool_response>\"}]";
    TEST_ASSERT(parse_anthropic_messages(&p, &msgs));
    r.api = API_ANTHROPIC;
    request_note_tool_continuation(&r, &msgs, "tools");
    TEST_ASSERT(r.continuation_count == 0);
    request_free(&r);
    chat_msgs_free(&msgs);
}

/* option parsing, per-request override parsing, cache key and the 400 message. */
static void test_server_image_cache_budget_env(void) {
    size_t mib = 0;
    /* parser: unset/invalid/out-of-range all refuse (caller falls back to default) */
    TEST_ASSERT(!server_image_cache_parse_mib(NULL, &mib));
    TEST_ASSERT(!server_image_cache_parse_mib("", &mib));
    TEST_ASSERT(!server_image_cache_parse_mib("0", &mib));
    TEST_ASSERT(!server_image_cache_parse_mib("4097", &mib));
    TEST_ASSERT(!server_image_cache_parse_mib("-1", &mib));
    TEST_ASSERT(!server_image_cache_parse_mib("abc", &mib));
    TEST_ASSERT(!server_image_cache_parse_mib("12x", &mib));
    TEST_ASSERT(!server_image_cache_parse_mib(" 32", &mib));
    TEST_ASSERT(server_image_cache_parse_mib("1", &mib) && mib == 1);
    TEST_ASSERT(server_image_cache_parse_mib("32", &mib) && mib == 32);
    TEST_ASSERT(server_image_cache_parse_mib("192", &mib) && mib == 192);
    TEST_ASSERT(server_image_cache_parse_mib("4096", &mib) && mib == 4096);
    /* resolver: default 192 MiB without the env, override with it, default again after unset */
    unsetenv("P36_VISION_CACHE_MAX_MIB");
    TEST_ASSERT(server_image_cache_budget_bytes() == (size_t)192 * 1024 * 1024);
    setenv("P36_VISION_CACHE_MAX_MIB", "8", 1);
    TEST_ASSERT(server_image_cache_budget_bytes() == (size_t)8 * 1024 * 1024);
    setenv("P36_VISION_CACHE_MAX_MIB", "bogus", 1);
    TEST_ASSERT(server_image_cache_budget_bytes() == (size_t)192 * 1024 * 1024);
    setenv("P36_VISION_CACHE_MAX_MIB", "4096", 1);
    TEST_ASSERT(server_image_cache_budget_bytes() == (size_t)4096 * 1024 * 1024);
    unsetenv("P36_VISION_CACHE_MAX_MIB");
    TEST_ASSERT(server_image_cache_budget_bytes() == (size_t)192 * 1024 * 1024);
}

static void test_server_image_cap_options(void) {
    uint32_t v = 0;
    TEST_ASSERT(server_parse_image_tokens_arg("16384", &v) && v == 16384u);
    TEST_ASSERT(server_parse_image_tokens_arg("1", &v) && v == 1u);
    TEST_ASSERT(!server_parse_image_tokens_arg("0", &v));
    TEST_ASSERT(!server_parse_image_tokens_arg("16385", &v));
    TEST_ASSERT(!server_parse_image_tokens_arg("-4", &v));
    TEST_ASSERT(!server_parse_image_tokens_arg("12x", &v));
    TEST_ASSERT(!server_parse_image_tokens_arg("", &v));
    TEST_ASSERT(!server_parse_image_tokens_arg(NULL, &v));

    const char *p = "4096";
    TEST_ASSERT(json_image_max_tokens(&p, &v) && v == 4096u);
    p = "16384";
    TEST_ASSERT(json_image_max_tokens(&p, &v) && v == 16384u);
    p = "0";
    TEST_ASSERT(!json_image_max_tokens(&p, &v));
    p = "-5";
    TEST_ASSERT(!json_image_max_tokens(&p, &v));
    p = "1.5";
    TEST_ASSERT(!json_image_max_tokens(&p, &v));
    p = "99999";
    TEST_ASSERT(!json_image_max_tokens(&p, &v));
    p = "\"big\"";
    TEST_ASSERT(!json_image_max_tokens(&p, &v));

    /* a bad request field is a 400 through every parser, not a silent default */
    request r;
    char err[160];
    TEST_ASSERT(!parse_chat_request(NULL, NULL, "{\"messages\":[],\"image_max_tokens\":0}", 128, 4096, &r, err, sizeof(err)));
    TEST_ASSERT(!parse_chat_request(NULL, NULL, "{\"messages\":[],\"image_max_tokens\":\"x\"}", 128, 4096, &r, err, sizeof(err)));
    TEST_ASSERT(!parse_responses_request(NULL, NULL, "{\"input\":[],\"image_max_tokens\":-1}", 128, 4096, &r, err, sizeof(err)));
    TEST_ASSERT(!parse_anthropic_request(NULL, NULL, "{\"messages\":[],\"image_max_tokens\":99999}", 128, 4096, &r, err, sizeof(err)));

    /* the embedding cache keys on the effective cap: same bytes under another cap is a miss */
    server_image_cache cache = {0};
    uint8_t key = 9;
    float data[2] = {1.0f, 2.0f};
    server_image_input a = {.encoded = &key, .encoded_len = 1, .cap_tokens = 16384};
    server_image_input b = {.encoded = &key, .encoded_len = 1, .cap_tokens = 4096};
    p36_vision_embedding src = {.data = data, .token_count = 1, .width = 8};
    p36_vision_embedding out = {0};
    server_image_cache_put(&cache, &a, &src, 2, 4096);
    TEST_ASSERT(!server_image_cache_get(&cache, &b, &out));
    TEST_ASSERT(server_image_cache_get(&cache, &a, &out));
    p36_vision_embedding_free(&out);
    server_image_cache_clear(&cache);

    /* the 400 text when the context cannot hold the image */
    TEST_ASSERT(!p36_image_ctx_check(8580, 8192, 100, err, sizeof(err)));
    TEST_ASSERT(!strcmp(err, "image needs 8580 tokens, context has 8092 left"));
}

static void test_server_image_embedding_cache(void) {
    server_image_cache cache = {0};
    uint8_t key = 1;
    float data[2] = {1.25f, -2.5f};
    server_image_input input = {.encoded = &key, .encoded_len = 1};
    p36_vision_embedding src = {.data = data, .token_count = 1,
                               .width = 42, .fingerprint = {7}};
    p36_vision_embedding out = {0};
    const size_t budget = 2 * (sizeof(data) + 1);
    TEST_ASSERT(!server_image_cache_get(&cache, &input, &out));
    server_image_cache_put(&cache, &input, &src, 2, budget);
    TEST_ASSERT(server_image_cache_get(&cache, &input, &out));
    TEST_ASSERT(out.data != data && !memcmp(out.data, data, sizeof(data)));
    TEST_ASSERT(out.width == 42 && out.fingerprint[0] == 7);
    out.data[0] = 99;
    p36_vision_embedding_free(&out);
    key = 2;
    TEST_ASSERT(!server_image_cache_get(&cache, &input, &out));
    server_image_cache_put(&cache, &input, &src, 2, budget);
    key = 1;
    TEST_ASSERT(server_image_cache_get(&cache, &input, &out));
    TEST_ASSERT(out.data[0] == data[0]);
    p36_vision_embedding_free(&out);
    key = 3;
    server_image_cache_put(&cache, &input, &src, 2, budget);
    TEST_ASSERT(cache.bytes == budget);
    key = 2;
    TEST_ASSERT(!server_image_cache_get(&cache, &input, &out));
    key = 1;
    TEST_ASSERT(server_image_cache_get(&cache, &input, &out));
    p36_vision_embedding_free(&out);
    server_image_cache_clear(&cache);
    TEST_ASSERT(cache.bytes == 0 && cache.clock == 0);
    for (key = 1; key <= SERVER_IMAGE_CACHE_ENTRIES + 1; key++)
        server_image_cache_put(&cache, &input, &src, 2, 4096);
    TEST_ASSERT(cache.bytes == SERVER_IMAGE_CACHE_ENTRIES * (sizeof(data) + 1));
    key = 1;
    TEST_ASSERT(!server_image_cache_get(&cache, &input, &out));
    server_image_cache_clear(&cache);
    src.token_count = UINT32_MAX;
    server_image_cache_put(&cache, &input, &src, UINT32_MAX, SIZE_MAX);
    TEST_ASSERT(cache.bytes == 0);
    src.token_count = 1;
    server_image_cache_put(&cache, &input, &src, 2, sizeof(data));
    TEST_ASSERT(cache.bytes == 0);
}

static void test_jinja_chat_template_and_json_tool_call(void) {
    chat_msgs msgs = {0};
    chat_msg sys = {.role = xstrdup("system"), .content = xstrdup("Be helpful.")};
    chat_msg u1 = {.role = xstrdup("user"), .content = xstrdup("Check files")};
    chat_msg a1 = {.role = xstrdup("assistant"), .content = xstrdup("Running ls.")};
    tool_call tc1 = {
        .id = xstrdup("call_1"),
        .name = xstrdup("bash"),
        .arguments = xstrdup("{\"command\":\"ls\"}"),
    };
    tool_calls_push(&a1.calls, tc1);
    chat_msg t1 = {
        .role = xstrdup("tool"),
        .content = xstrdup("README.md"),
        .tool_call_id = xstrdup("call_1"),
    };
    chat_msg u2 = {.role = xstrdup("user"), .content = xstrdup("What did it find?")};
    chat_msgs_push(&msgs, sys);
    chat_msgs_push(&msgs, u1);
    chat_msgs_push(&msgs, a1);
    chat_msgs_push(&msgs, t1);
    chat_msgs_push(&msgs, u2);

    const char *sample_jinja =
        "{%- for m in messages %}\n"
        "{{- '<|im_start|>' + m.role + '\n' + m.content }}\n"
        "{%- if m.tool_calls is defined %}\n"
        "{%- for tc in m.tool_calls %}\n"
        "{{- '\n<tool_call>\n{\"name\": \"' + tc.name + '\", \"arguments\": ' + (tc.arguments | tojson) + '}\n</tool_call>' }}\n"
        "{%- endfor %}\n"
        "{%- endif %}\n"
        "{{- '<|im_end|>\n' }}\n"
        "{%- endfor %}\n"
        "{%- if add_generation_prompt %}\n"
        "{{- '<|im_start|>assistant\n' }}\n"
        "{%- if enable_thinking is defined and enable_thinking is false %}\n"
        "{{- '<think>\n\n</think>\n\n' }}\n"
        "{%- else %}\n"
        "{{- '<think>\n' }}\n"
        "{%- endif %}\n"
        "{%- endif %}";

    const char *tools_json = "{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"parameters\":{\"type\":\"object\"}}}";
    char *prompt_high = render_jinja_chat_prompt_text(sample_jinja, &msgs, tools_json, P36_THINK_HIGH, true, NULL, 0, NULL, 0);
    TEST_ASSERT(strstr(prompt_high, "<|im_start|>system\nBe helpful.<|im_end|>\n") != NULL);
    TEST_ASSERT(strstr(prompt_high, "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\":\"ls\"}}\n</tool_call>") != NULL);
    const char *tail_high = "<|im_start|>assistant\n<think>\n";
    TEST_ASSERT(strlen(prompt_high) >= strlen(tail_high) &&
                strcmp(prompt_high + strlen(prompt_high) - strlen(tail_high), tail_high) == 0);
    free(prompt_high);

    char *prompt_none = render_jinja_chat_prompt_text(sample_jinja, &msgs, NULL, P36_THINK_NONE, true, NULL, 0, NULL, 0);
    const char *tail_none = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    TEST_ASSERT(strlen(prompt_none) >= strlen(tail_none) &&
                strcmp(prompt_none + strlen(prompt_none) - strlen(tail_none), tail_none) == 0);
    free(prompt_none);

    /* Unknown chat_template_kwargs reach the template as typed globals; a kwarg
     * cannot replace a built-in global such as messages. */
    request kr;
    request_init(&kr, REQ_CHAT, 128);
    const char *kp = "{\"verification\":true,\"mode\":\"str\\u0069ct\",\"n\":-3,"
                     "\"x\":1.5,\"o\":{\"a\":[1]},\"z\":null,\"messages\":0,\"enable_thinking\":true}";
    bool kthink = false, kgot = false, kpres = false;
    p36_think_mode keff = P36_THINK_NONE;
    TEST_ASSERT(parse_chat_template_kwargs_ex(&kp, &kthink, &kgot, &kpres, &keff, &kr));
    TEST_ASSERT(kthink && kgot && kr.tmpl_kwarg_count == 7);
    const char *kw_jinja =
        "{%- if verification %}V{% endif %}|{{ mode }}|{{ n + 1 }}|{{ x }}|{{ o | tojson }}|"
        "{{ z is none }}|{{ messages | length }}|{{ missing is defined }}";
    char *kw_out = render_jinja_chat_prompt_text(kw_jinja, &msgs, NULL, P36_THINK_HIGH, true,
                                                 kr.tmpl_kwargs, kr.tmpl_kwarg_count, NULL, 0);
    TEST_ASSERT(kw_out && !strcmp(kw_out, "V|strict|-2|1.5|{\"a\":[1]}|True|5|False"));
    free(kw_out);
    /* With kwargs present a template error is reported, not replaced by the
     * built-in prompt (which would silently drop the requested switch). */
    char kerr[128] = {0};
    TEST_ASSERT(!render_jinja_chat_prompt_text("{{ raise_exception('bad kwarg') }}", &msgs, NULL,
                                               P36_THINK_HIGH, true, kr.tmpl_kwargs,
                                               kr.tmpl_kwarg_count, kerr, sizeof(kerr)));
    TEST_ASSERT(strstr(kerr, "bad kwarg") != NULL);
    request_free(&kr);
    chat_msgs_free(&msgs);

    char *content = NULL;
    char *reasoning = NULL;
    tool_calls parsed_calls = {0};
    const char *gen = "Thought step</think>\n\nLet me run bash.\n<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"command\": \"pwd\"}}\n</tool_call>";
    bool ok = parse_generated_message_ex(gen, true, &content, &reasoning, &parsed_calls);
    TEST_ASSERT(ok);
    TEST_ASSERT(reasoning && strcmp(reasoning, "Thought step") == 0);
    TEST_ASSERT(content && strstr(content, "Let me run bash.") != NULL);
    TEST_ASSERT(parsed_calls.len == 1);
    TEST_ASSERT(strcmp(parsed_calls.v[0].name, "bash") == 0);
    TEST_ASSERT(strstr(parsed_calls.v[0].arguments, "\"command\"") != NULL);

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.chat_template = sample_jinja;
    r.think_mode = P36_THINK_HIGH;
    char *suffix = build_tool_checkpoint_suffix(&r, content, reasoning, &parsed_calls);
    TEST_ASSERT(strstr(suffix, "<tool_call>\n{\"name\": \"bash\", \"arguments\": ") != NULL);
    free(suffix);
    request_free(&r);
    free(content);
    free(reasoning);
    tool_calls_free(&parsed_calls);
}

/* With --chat-template the tool checkpoint must be a byte prefix of the next
 * request's prompt whatever tool-call syntax the template uses (here XML
 * <function=...>, which no built-in builder emits); otherwise every tool step
 * misses the live slot and replays from an older disk checkpoint. */
static void test_jinja_tool_checkpoint_is_prefix_of_next_request(void) {
    const char *xml_jinja =
        "{%- for m in messages %}{%- if m.role == 'system' or m.role == 'user' %}"
        "{{- '<|im_start|>' + m.role + '\n' + m.content + '<|im_end|>\n' }}"
        "{%- elif m.role == 'assistant' %}"
        "{{- '<|im_start|>assistant\n<think>\n' + (m.reasoning_content or '')|trim + '\n</think>\n\n' + m.content|trim }}"
        "{%- for tc in m.tool_calls %}{{- '<tool_call>\n<function=' + tc.name + '>\n' }}"
        "{%- for k, v in tc.arguments|items %}{{- '<parameter=' + k + '>\n' + (v if v is string else v|tojson) + '\n</parameter>\n' }}{%- endfor %}"
        "{{- '</function>\n</tool_call>' }}{%- endfor %}{{- '<|im_end|>\n' }}"
        "{%- elif m.role == 'tool' %}{{- '<|im_start|>user\n<tool_response>\n' + m.content + '\n</tool_response><|im_end|>\n' }}"
        "{%- endif %}{%- endfor %}"
        "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n<think>\n' }}{%- endif %}";

    chat_msgs msgs = {0};
    chat_msgs_push(&msgs, (chat_msg){.role = xstrdup("system"), .content = xstrdup("Be helpful.")});
    chat_msgs_push(&msgs, (chat_msg){.role = xstrdup("user"), .content = xstrdup("Check files")});
    request r1;
    request_init(&r1, REQ_CHAT, 128);
    r1.chat_template = xml_jinja;
    r1.think_mode = P36_THINK_HIGH;
    r1.prompt_text = render_request_chat_prompt_text(&r1, &msgs, NULL, NULL, 0);
    TEST_ASSERT(r1.prompt_text && r1.tmpl_conv.v);

    tool_calls calls = {0};
    tool_calls_push(&calls, (tool_call){.id = xstrdup("c1"), .name = xstrdup("bash"),
                                        .arguments = xstrdup("{\"command\":\"ls\",\"n\":2}")});
    char *checkpoint = render_template_tool_turn(&r1, "", "Need a listing.", &calls);
    TEST_ASSERT(checkpoint && strstr(checkpoint, "<function=bash>\n<parameter=command>\nls\n</parameter>\n"
                                                 "<parameter=n>\n2\n</parameter>") != NULL);
    TEST_ASSERT(!strncmp(checkpoint, r1.prompt_text, strlen(r1.prompt_text)));

    chat_msg a1 = {.role = xstrdup("assistant"), .content = xstrdup(""), .reasoning = xstrdup("Need a listing.")};
    tool_calls_push(&a1.calls, (tool_call){.id = xstrdup("c1"), .name = xstrdup("bash"),
                                           .arguments = xstrdup("{\"command\":\"ls\",\"n\":2}")});
    chat_msgs_push(&msgs, a1);
    chat_msgs_push(&msgs, (chat_msg){.role = xstrdup("tool"), .content = xstrdup("README.md"),
                                     .tool_call_id = xstrdup("c1")});
    request r2;
    request_init(&r2, REQ_CHAT, 128);
    r2.chat_template = xml_jinja;
    r2.think_mode = P36_THINK_HIGH;
    r2.prompt_text = render_request_chat_prompt_text(&r2, &msgs, NULL, NULL, 0);
    TEST_ASSERT(r2.prompt_text && strlen(r2.prompt_text) > strlen(checkpoint) &&
                !strncmp(r2.prompt_text, checkpoint, strlen(checkpoint)));

    free(checkpoint);
    tool_calls_free(&calls);
    chat_msgs_free(&msgs);
    r1.chat_template = r2.chat_template = NULL;
    request_free(&r1);
    request_free(&r2);
}

static void test_inkling2_prompt_and_tool_round(void) {
    chat_msgs msgs = {0};
    chat_msgs_push(&msgs, (chat_msg){.role = xstrdup("system"),
                                     .content = xstrdup("You are a coding agent.")});
    chat_msgs_push(&msgs, (chat_msg){.role = xstrdup("user"),
                                     .content = xstrdup("List files")});
    const char *tools_json =
        "[{\"type\":\"function\",\"function\":{\"name\":\"bash\","
        "\"description\":\"Run shell\",\"parameters\":{\"type\":\"object\"}}}]";
    const char *tp = tools_json;
    char *tool_schemas = NULL;
    tool_schema_orders orders = {0};
    TEST_ASSERT(parse_tools_value(&tp, &tool_schemas, &orders));

    request r1;
    request_init(&r1, REQ_CHAT, 128);
    r1.inkling2 = true;
    r1.think_mode = P36_THINK_HIGH;
    r1.prompt_text = render_request_chat_prompt_text(&r1, &msgs, tool_schemas, NULL, 0);
    const char *want_turn1 =
        "<|message_system|>tool_declare<|content_xml|>"
        "[{\"description\":\"Run shell\",\"name\":\"bash\","
        "\"parameters\":{\"type\":\"object\"},\"type\":\"function\"}]"
        "<|end_message|>"
        "<|message_system|><|content_text|>You are a coding agent.<|end_message|>"
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>"
        "<|message_user|><|content_text|>List files<|end_message|>";
    TEST_ASSERT(r1.prompt_text && !strcmp(r1.prompt_text, want_turn1));

    /* Parse translated Inkling-2 tool call output with "args" key */
    char *parsed_content = NULL;
    char *parsed_reasoning = NULL;
    tool_calls parsed_calls = {0};
    const char *translated =
        "I should run ls.</think>\n\n\n<tool_call>\n"
        "{\"name\":\"bash\",\"args\":{\"command\":\"ls -la\"}}\n</tool_call>";
    TEST_ASSERT(parse_generated_message_ex(translated, true,
                                           &parsed_content, &parsed_reasoning,
                                           &parsed_calls));
    TEST_ASSERT(parsed_reasoning && !strcmp(parsed_reasoning, "I should run ls."));
    TEST_ASSERT(parsed_content && !strcmp(parsed_content, ""));
    TEST_ASSERT(parsed_calls.len == 1);
    TEST_ASSERT(parsed_calls.v[0].name && !strcmp(parsed_calls.v[0].name, "bash"));
    TEST_ASSERT(parsed_calls.v[0].arguments && !strcmp(parsed_calls.v[0].arguments, "{\"command\":\"ls -la\"}"));

    free(parsed_calls.raw_tool_text);
    parsed_calls.raw_tool_text = NULL;
    buf ink_raw = {0};
    append_inkling2_tool_calls_text(&ink_raw, &parsed_calls);
    parsed_calls.raw_tool_text = buf_take(&ink_raw);

    char *suffix = build_tool_checkpoint_suffix(&r1, parsed_content, parsed_reasoning, &parsed_calls);
    buf ckpt = {0};
    buf_puts(&ckpt, r1.prompt_text);
    buf_puts(&ckpt, suffix);

    /* Turn 2: assistant turn + tool response must have ckpt as exact byte prefix */
    chat_msg a1 = {.role = xstrdup("assistant"),
                   .content = xstrdup(""),
                   .reasoning = xstrdup("I should run ls.")};
    tool_calls_push(&a1.calls, (tool_call){.id = xstrdup("call_1"),
                                           .name = xstrdup("bash"),
                                           .arguments = xstrdup("{\"command\":\"ls -la\"}")});
    chat_msgs_push(&msgs, a1);
    chat_msgs_push(&msgs, (chat_msg){.role = xstrdup("tool"),
                                     .content = xstrdup("Makefile\np36.c"),
                                     .tool_call_id = xstrdup("call_1")});
    request r2;
    request_init(&r2, REQ_CHAT, 128);
    r2.inkling2 = true;
    r2.think_mode = P36_THINK_HIGH;
    r2.prompt_text = render_request_chat_prompt_text(&r2, &msgs, tool_schemas, NULL, 0);
    TEST_ASSERT(r2.prompt_text && strlen(r2.prompt_text) > ckpt.len &&
                !strncmp(r2.prompt_text, ckpt.ptr, ckpt.len));
    TEST_ASSERT(strstr(r2.prompt_text + ckpt.len,
                       "<|message_tool|>bash<|content_text|>Makefile\np36.c<|end_message|>") != NULL);

    /* Stripping reasoning blocks also works on Inkling-2 format */
    buf stripped = {0};
    strip_assistant_reasoning_blocks(&stripped, ckpt.ptr, ckpt.len);
    TEST_ASSERT(strstr(stripped.ptr, "<|content_thinking|>") == NULL);
    TEST_ASSERT(strstr(stripped.ptr, "<|content_invoke_tool_json|>") != NULL);

    /* A cancelled or max_tokens-cut Inkling-2 turn (no <|end_message|>) is
     * kept, so the live text no longer matches a prompt without that turn.
     * A closed reasoning block before it is still stripped. */
    {
        static const char head[] = "<|message_user|><|content_text|>hi<|end_message|>";
        static const char done[] = "<|message_model|><|content_thinking|>ok<|end_message|>"
                                   "<|message_model|><|content_text|>hello<|end_message|>"
                                   "<|message_user|><|content_text|>again<|end_message|>";
        static const char cut[] = "<|message_model|><|content_thinking|>The user asks";
        buf in = {0};
        buf_append(&in, head, strlen(head));
        buf_append(&in, cut, strlen(cut));
        buf kept = {0};
        strip_assistant_reasoning_blocks(&kept, in.ptr, in.len);
        TEST_ASSERT(kept.ptr && kept.len == in.len && !memcmp(kept.ptr, in.ptr, in.len));
        buf_free(&kept);

        in.len = 0;
        buf_append(&in, head, strlen(head));
        buf_append(&in, done, strlen(done));
        buf_append(&in, cut, strlen(cut));
        buf mixed = {0};
        strip_assistant_reasoning_blocks(&mixed, in.ptr, in.len);
        TEST_ASSERT(mixed.ptr && strstr(mixed.ptr, "<|content_thinking|>ok") == NULL);
        TEST_ASSERT(mixed.ptr && strstr(mixed.ptr, "<|content_text|>hello") != NULL);
        TEST_ASSERT(mixed.ptr && mixed.len >= strlen(cut) &&
                    !memcmp(mixed.ptr + mixed.len - strlen(cut), cut, strlen(cut)));
        buf_free(&mixed);
        buf_free(&in);
    }

    /* Default server thinking_budget reserve scales with max_tokens and caps reserve at 4096 */
    TEST_ASSERT(server_default_thinking_budget(16) == 0);
    TEST_ASSERT(server_default_thinking_budget(64) == 43);
    TEST_ASSERT(server_default_thinking_budget(4096) == 2731);
    TEST_ASSERT(server_default_thinking_budget(8192) == 5462);
    TEST_ASSERT(server_default_thinking_budget(16384) == 12288);
    TEST_ASSERT(server_default_thinking_budget(65536) == 61440);

    buf_free(&stripped);
    buf_free(&ckpt);
    free(suffix);
    free(parsed_content);
    free(parsed_reasoning);
    tool_calls_free(&parsed_calls);
    free(tool_schemas);
    tool_schema_orders_free(&orders);
    chat_msgs_free(&msgs);
    request_free(&r1);
    request_free(&r2);
}

static void test_server_audit_regressions(void) {
    /* 1. --nothink cannot be bypassed by in-band <|think_on|>, and both tags are stripped. */
    g_force_nothink = true;
    bool thinking = false;
    char *clean = chat_content_text("hi <|think_on|> there <|think_off|>", true, &thinking);
    TEST_ASSERT(!thinking);
    TEST_ASSERT(strstr(clean, "<|think_on|>") == NULL);
    TEST_ASSERT(strstr(clean, "<|think_off|>") == NULL);
    free(clean);
    g_force_nothink = false;

    /* 2. json_string rejects trailing backslash without advancing past NUL. */
    const char *bad_esc = "\"abc\\";
    char *out_str = NULL;
    TEST_ASSERT(!json_string(&bad_esc, &out_str));
    TEST_ASSERT(out_str == NULL);

    /* 3. HTTP header_end picks earliest terminator; content_length rejects bad/conflicting values. */
    const char *lf_hdr = "POST /v1/chat/completions HTTP/1.1\nContent-Length: 10\n\nbody\r\n\r\n";
    TEST_ASSERT(header_end(lf_hdr, strlen(lf_hdr)) == 55);
    const char *bad_cl = "Content-Length: abc\r\n";
    TEST_ASSERT(content_length(bad_cl, strlen(bad_cl)) < 0);
    const char *dup_cl = "Content-Length: 5\r\nContent-Length: 9\r\n";
    TEST_ASSERT(content_length(dup_cl, strlen(dup_cl)) < 0);
    const char *same_cl = "Content-Length: 42\r\nContent-Length: 42\r\n";
    TEST_ASSERT(content_length(same_cl, strlen(same_cl)) == 42);

    /* 4. Decode tracker enters structural mode on even-numbered (2nd) tool call. */
    qwen_tool_decode_tracker dt;
    qwen_tool_decode_tracker_init(&dt);
    const char *two_calls =
        "<tool_call>\n<function=a>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=b>\n<parameter=x>\nval";
    qwen_tool_decode_tracker_update(&dt, two_calls, strlen(two_calls));
    TEST_ASSERT(dt.decode == QWEN_TOOL_DECODE_PAYLOAD);

    /* 5. find_tool_structural_text does not abort on unclosed <parameter=...> before </think>. */
    const char *unclosed_param = "discussing <parameter=foo> in thinking</think>answer";
    const char *end_think = find_tool_structural_text(unclosed_param, "</think>", false);
    TEST_ASSERT(end_think != NULL && !strncmp(end_think, "</think>", 8));

    /* 6. Base64 decoder accepts MIME-style whitespace-wrapped payloads. */
    uint8_t *decoded = NULL;
    size_t decoded_len = 0;
    TEST_ASSERT(server_decode_base64("SGVs\nbG8=\r\n", &decoded, &decoded_len));
    TEST_ASSERT(decoded_len == 5 && memcmp(decoded, "Hello", 5) == 0);
    free(decoded);

    /* 7. json_seed preserves 64-bit seeds beyond 2^53. */
    const char *big_seed = "9007199254740993";
    uint64_t seed_v = 0;
    TEST_ASSERT(json_seed(&big_seed, &seed_v));
    TEST_ASSERT(seed_v == 9007199254740993ULL);

    /* 8. Schema-aware XML tool parameter coercion preserves "type":"string" values. */
    tool_schema_orders orders = {0};
    tool_schema_orders_add_json(&orders,
        "{\"name\":\"write_file\",\"parameters\":{\"type\":\"object\",\"properties\":{"
        "\"content\":{\"type\":\"string\"},\"count\":{\"type\":\"integer\"}}}}");
    TEST_ASSERT(tool_schema_param_is_string(&orders, "write_file", "content"));
    TEST_ASSERT(!tool_schema_param_is_string(&orders, "write_file", "count"));
    const char *xml_call =
        "<tool_call>\n<function=write_file>\n"
        "<parameter=content>\n{\"a\":1}\n</parameter>\n"
        "<parameter=count>\n42\n</parameter>\n"
        "</function>\n</tool_call>";
    char *pc = NULL, *pr = NULL;
    tool_calls tcs = {0};
    TEST_ASSERT(parse_generated_message_with_orders(xml_call, false, &orders, &pc, &pr, &tcs));
    TEST_ASSERT(tcs.len == 1);
    TEST_ASSERT(strcmp(tcs.v[0].arguments, "{\"content\":\"{\\\"a\\\":1}\",\"count\":42}") == 0);
    free(pc);
    free(pr);
    tool_calls_free(&tcs);
    tool_schema_orders_free(&orders);

    /* 9. Inkling-2 Anthropic tool_result: unescaped content, image marker split, and mixed user text. */
    const char *anth_msgs_json =
        "[{\"role\":\"assistant\",\"content\":[{\"type\":\"tool_use\",\"id\":\"t1\","
        "\"name\":\"snap\",\"input\":{}}]},"
        "{\"role\":\"user\",\"content\":["
        "{\"type\":\"tool_result\",\"tool_use_id\":\"t1\",\"content\":["
        "{\"type\":\"text\",\"text\":\"a < b & c\"},"
        "{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/png\",\"data\":\"iVBORw0K\"}}]},"
        "{\"type\":\"text\",\"text\":\"follow up\"}]}]";
    chat_msgs amsgs = {0};
    TEST_ASSERT(parse_anthropic_messages(&anth_msgs_json, &amsgs));
    TEST_ASSERT(amsgs.len == 2);
    TEST_ASSERT(amsgs.v[1].result_count == 1);
    TEST_ASSERT(amsgs.v[1].images.len == 1);
    char *ink_prompt = render_inkling2_chat_prompt_text(&amsgs, NULL, P36_THINK_NONE, true);
    TEST_ASSERT(ink_prompt != NULL);
    TEST_ASSERT(strstr(ink_prompt, "<|message_tool|>snap<|content_text|>a < b & c<|end_message|>") != NULL);
    TEST_ASSERT(strstr(ink_prompt, "&lt;") == NULL);
    TEST_ASSERT(strstr(ink_prompt, "<|message_tool|>snap\036P36_IMAGE_") != NULL);
    TEST_ASSERT(strstr(ink_prompt, "<|message_user|><|content_text|>follow up<|end_message|>") != NULL);
    free(ink_prompt);
    chat_msgs_free(&amsgs);
}

static void test_draft_eos(void) {
    request r = {.json_mode = P36_JSON_MODE_STRICT_SCHEMA};
    p36_js_schema sch;
    p36_js_state st;
    TEST_ASSERT(p36_js_compile("{}", 2, &sch));
    p36_js_init(&st, &sch);
    TEST_ASSERT(p36_js_try(&st, "{\"a\":{}", 7, &st));
    TEST_ASSERT(server_retry_draft_eos(&r, false, &st));
    TEST_ASSERT(p36_js_feed(&st, '}'));
    TEST_ASSERT(!server_retry_draft_eos(&r, false, &st));
    p36_js_schema_free(&sch);
    r.json_mode = 0;
    TEST_ASSERT(!server_retry_draft_eos(&r, false, NULL));
    TEST_ASSERT(server_retry_draft_eos(&r, true, NULL));
    r.ignore_eos = true;
    TEST_ASSERT(server_retry_draft_eos(&r, false, NULL));
}

/* Draft depth under a hard thinking budget (server_spec_limit): only a hard budget, while thinking, with the
 * think close known, and with budget left, cuts the draft below the rest of max_tokens. */
static void test_spec_limit_hard_budget(void) {
    TEST_ASSERT(server_spec_limit(100, true, true, false, 10, 50) == 100);   /* budget not hard */
    TEST_ASSERT(server_spec_limit(100, false, true, true, 10, 50) == 100);   /* not thinking */
    TEST_ASSERT(server_spec_limit(100, true, false, true, 10, 50) == 100);   /* no think close token */
    TEST_ASSERT(server_spec_limit(1, true, true, true, 10, 50) == 1);        /* one row left */
    TEST_ASSERT(server_spec_limit(100, true, true, true, 10, 50) == 40);     /* cut to the budget left */
    TEST_ASSERT(server_spec_limit(40, true, true, true, 10, 50) == 40);      /* budget left equals the rest */
    TEST_ASSERT(server_spec_limit(100, true, true, true, 50, 50) == 100);    /* budget reached: close comes next cycle */
    TEST_ASSERT(server_spec_limit(100, true, true, true, 60, 50) == 100);
}

static void test_reply_json_prefix(struct reply_language *lang, p36_json_state *st, const char *prefix) {
    p36_json_init(st);
    TEST_ASSERT(p36_json_try(st, prefix, strlen(prefix), st));
    reply_note_output(lang, prefix, strlen(prefix));
}

static void test_response_language_speculative(void) {
    request r = {0};
    const char *p = "\"ko\"";
    TEST_ASSERT(parse_response_language(&p, &r) && r.response_language);
    struct reply_language own;
    struct reply_language *lang = reply_sampling_language(&r, false, NULL, &own);
    TEST_ASSERT(lang == &own && !lang->json);
    TEST_ASSERT(!reply_sampling_language(&r, true, NULL, &own));
    r.repeat_penalty = 1.0f;
    TEST_ASSERT(!reply_sampler_changed(&r, true, false, 1.0f));
    r.temperature = 0.35f;
    TEST_ASSERT(reply_sampler_changed(&r, true, false, 1.0f));
    TEST_ASSERT(!reply_sampler_changed(&r, false, false, 1.0f));
    TEST_ASSERT(reply_sampler_changed(&r, false, true, 1.0f));
    TEST_ASSERT(!reply_sampler_changed(&r, false, true, SERVER_THINK_LOOP_REPEAT_PENALTY));
    r.n_bias = 1;
    TEST_ASSERT(!reply_sampling_language(&r, false, NULL, &own));
    r.n_bias = 0;
    /* JSON: a word counts only inside a string and when the prompt does not have it. */
    struct reply_code none = {0};
    r.json_mode = P36_JSON_MODE_STRICT_SCHEMA;
    r.prompt_text = "요약: Service nginx restarted. unknown {\"severity\": \"\\talpha \\\\nbeta\"}";
    struct reply_language json;
    p36_json_state syntax = {0};
    struct reply_language *strings = reply_sampling_language(&r, false, &syntax, &json);
    TEST_ASSERT(strings == &json && strings->json);
    reply_note_output(strings, NULL, 0);
    TEST_ASSERT(!strings->in_string && !strings->word[0]);
    test_reply_json_prefix(strings, &syntax, "{\"a\":\"b\\\"ngi");
    TEST_ASSERT(strings->in_string && !strcmp(strings->word, "ngi"));
    TEST_ASSERT(!reply_piece_mismatch(strings, none, "", 0, "nxx", 2));      /* the rest of nginx */
    TEST_ASSERT(reply_piece_mismatch(strings, none, "", 0, "nger", 4));      /* not a word of the prompt */
    test_reply_json_prefix(strings, &syntax, "{\"a\":");
    TEST_ASSERT(!strings->in_string);
    TEST_ASSERT(reply_piece_mismatch(strings, none, "", 0, "漢字", 6));
    TEST_ASSERT(!reply_piece_mismatch(strings, none, "", 0, "한글", 6));
    TEST_ASSERT(!reply_piece_mismatch(strings, none, "", 0, "true", 4));
    /* A quote in the reasoning cannot turn a literal into a word, even in a draft. */
    buf answer = {0};
    buf_puts(&answer, "27\"</think>\n{\"a\":");
    TEST_ASSERT(reply_keep_piece(strings, &none, false, QWEN_TOOL_DECODE_OUTSIDE, 1, &answer, " true", 5));
    buf_free(&answer);
    /* The escape is not part of the next prompt word. A literal backslash is different. */
    test_reply_json_prefix(strings, &syntax, "{\"a\":\"\\n");
    TEST_ASSERT(!reply_piece_mismatch(strings, none, "", 0, "nginx", 5));
    test_reply_json_prefix(strings, &syntax, "{\"a\":\"\\tng");
    TEST_ASSERT(!reply_piece_mismatch(strings, none, "", 0, "inx", 3));
    test_reply_json_prefix(strings, &syntax, "{\"a\":\"\\");
    TEST_ASSERT(!reply_piece_mismatch(strings, none, "", 0, "nnginx", 6));
    test_reply_json_prefix(strings, &syntax, "{\"a\":\"\\\\n");
    TEST_ASSERT(reply_piece_mismatch(strings, none, "", 0, "nginx", 5));
    test_reply_json_prefix(strings, &syntax, "{\"a\":\"");
    TEST_ASSERT(!reply_piece_mismatch(strings, none, "", 0, "alpha", 5));
    TEST_ASSERT(reply_piece_mismatch(strings, none, "", 0, "beta", 4));
    TEST_ASSERT(!reply_piece_mismatch(strings, none, "", 0, "severity", 8)); /* a schema key */
    TEST_ASSERT(reply_piece_mismatch(strings, none, "", 0, " occurs", 7));
    TEST_ASSERT(!reply_piece_mismatch(strings, none, "", 0, " nginx", 6));   /* in the prompt */
    TEST_ASSERT(!reply_piece_mismatch(strings, none, "", 0, " ngin", 5));    /* its first piece */
    TEST_ASSERT(reply_piece_mismatch(strings, none, "", 0, " known", 6));    /* only inside a word */
    /* A prompt without the selected script: English words pass until the answer itself uses the script. */
    {
        request en = r;
        en.prompt_text = "Describe tea.";
        struct reply_language held;
        struct reply_language *h = reply_sampling_language(&en, false, &syntax, &held);
        p36_json_init(&syntax);
        const char *hidden = "한\"</think>";
        reply_note_output(h, hidden, strlen(hidden));
        TEST_ASSERT(h->hold_words && h->from == strlen(hidden));
        TEST_ASSERT(p36_json_try(&syntax, "{\"a\":\"", 6, &syntax));
        reply_note_output(h, "한\"</think>{\"a\":\"", strlen(hidden) + 6);
        TEST_ASSERT(h->hold_words && h->in_string);
        TEST_ASSERT(!reply_piece_mismatch(h, none, "", 0, " occurs", 7));
        TEST_ASSERT(reply_piece_mismatch(h, none, "", 0, "漢字", 6));       /* scripts are always checked */
        reply_note_output(h, "한\"</think>{\"a\":\"한", strlen(hidden) + 9);
        TEST_ASSERT(!h->hold_words);
        TEST_ASSERT(reply_piece_mismatch(h, none, "", 0, " occurs", 7));
    }
    /* A token that opens a string is checked like string text (in_string is only known at token start). */
    test_reply_json_prefix(strings, &syntax, "{\"a\":");
    TEST_ASSERT(reply_piece_mismatch(strings, none, "", 0, "\"blue", 5));
    /* JSON validity has priority: a retried candidate must also keep the JSON state valid. */
    p36_json_state jst, next;
    p36_json_init(&jst);
    p36_json_init(&next); /* TEST_ASSERT records a failed parse and continues. */
    TEST_ASSERT(p36_json_try(&jst, "{\"a\":", 5, &next));
    jst = next;
    TEST_ASSERT(reply_retry_json_ok(true, &jst, false, NULL, "\"한글", 4));    /* a string opens: valid */
    TEST_ASSERT(!reply_retry_json_ok(true, &jst, false, NULL, "한글", 6));     /* a value cannot start so */
    TEST_ASSERT(reply_retry_json_ok(false, &jst, false, NULL, "한글", 6));     /* JSON off: nothing to keep */
    TEST_ASSERT(!reply_retry_json_ok(true, &jst, false, NULL, NULL, 0));       /* no end before the object */
    TEST_ASSERT(p36_json_try(&jst, "1}", 2, &next));
    TEST_ASSERT(reply_retry_json_ok(true, &next, false, NULL, NULL, 0));       /* complete: the end is valid */
    r.prompt_text = NULL;
    /* Prose: a prompt word passes once the answer has begun in the selected language. */
    r.json_mode = 0;
    r.prompt_text = "Say that the keyword is nginx. \\talpha";
    lang = reply_sampling_language(&r, false, NULL, &own);
    reply_note_output(lang, "", 0);
    TEST_ASSERT(reply_piece_mismatch(lang, none, "", 0, "keyword", 7));
    reply_note_output(lang, "이름은 ", 10);
    TEST_ASSERT(lang->begun && !reply_piece_mismatch(lang, none, "", 0, "nginx", 5));
    TEST_ASSERT(reply_piece_mismatch(lang, none, "", 0, "alpha", 5));
    r.prompt_text = NULL;
    /* Words glued to the text before them count in prose. */
    lang = reply_sampling_language(&r, false, NULL, &own);
    TEST_ASSERT(reply_piece_mismatch(lang, none, "", 0, "-rich", 5));
    TEST_ASSERT(reply_piece_mismatch(lang, none, "", 0, ".action", 7));
    TEST_ASSERT(!reply_piece_mismatch(lang, none, "", 0, ".com", 4));
    TEST_ASSERT(!reply_piece_mismatch(lang, none, "", 0, "-12", 3));

    struct reply_code code = {0};
    buf text = {0};
    const qwen_tool_decode_state prose = QWEN_TOOL_DECODE_OUTSIDE;
    /* Markers in hidden reasoning and tool arguments cannot open a code span. */
    TEST_ASSERT(reply_keep_piece(lang, &code, true, prose, 1, &text, "`漢", 4));
    TEST_ASSERT(reply_keep_piece(lang, &code, false, QWEN_TOOL_DECODE_PAYLOAD, 2, &text, "`漢", 4));
    TEST_ASSERT(!code.run && !code.open);
    TEST_ASSERT(!reply_keep_piece(lang, &code, false, prose, 3, &text, " blue", 5));

    /* A cut must not leak bytes or advance the delimiter state. Even if the
     * same draft comes back as the retry fallback, depth zero always wins. */
    TEST_ASSERT(reply_keep_piece(lang, &code, false, prose, 0, &text, "`", 1));
    TEST_ASSERT(reply_keep_piece(lang, &code, false, prose, 1, &text, "漢", 3));
    TEST_ASSERT(!reply_keep_piece(lang, &code, false, prose, 2, &text, "`漢", 4));
    TEST_ASSERT(code.open && !code.run);
    TEST_ASSERT(reply_keep_piece(lang, &code, false, prose, 0, &text, "`漢", 4));
    TEST_ASSERT(!code.open && !code.run);

    /* A split character is checked against the kept prefix, including
     * when that prefix came from an earlier draft in this block. */
    TEST_ASSERT(reply_keep_piece(lang, &code, false, prose, 1, &text, "漢", 2));
    buf_append(&text, "漢", 2);
    TEST_ASSERT(!reply_keep_piece(lang, &code, false, prose, 2, &text, "漢" + 2, 1));
    TEST_ASSERT(reply_keep_piece(NULL, &code, false, prose, 2, &text, "漢" + 2, 1));
    buf_free(&text);
}

/* Qwen4 renders the official encoder's prompt (encoding_qwen4.py). */
static void test_qwen4_official_prompt(void) {
    chat_msgs msgs = {0};
    chat_msgs_push(&msgs, (chat_msg){.role = xstrdup("system"), .content = xstrdup("Be precise.")});
    chat_msgs_push(&msgs, (chat_msg){.role = xstrdup("user"), .content = xstrdup("Hello")});
    request r = {.qwen4 = true, .think_mode = P36_THINK_HIGH, .preserve_thinking = true};
    char *on = render_request_chat_prompt_text(&r, &msgs, NULL, NULL, 0);
    TEST_ASSERT(on && !strcmp(on,
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
        "<|im_start|>system\nBe precise.<|im_end|>\n"
        "<|im_start|>user\nHello<|im_end|>\n"
        "<|im_start|>assistant\n<think>"));
    r.think_mode = P36_THINK_MEDIUM;
    char *medium = render_request_chat_prompt_text(&r, &msgs, NULL, NULL, 0);
    TEST_ASSERT(medium && !strcmp(medium, on));
    r.think_mode = P36_THINK_NONE;
    char *off = render_request_chat_prompt_text(&r, &msgs, NULL, NULL, 0);
    TEST_ASSERT(off && strstr(off, "Reasoning effort is set to off.<|im_end|>") &&
                strstr(off, "<|im_start|>assistant\n<think></think>") &&
                off[strlen(off) - 1] == '>');
    r.qwen4 = false;   /* other archs keep the built-in Qwen prompt */
    r.think_mode = P36_THINK_HIGH;
    char *qwen = render_request_chat_prompt_text(&r, &msgs, NULL, NULL, 0);
    TEST_ASSERT(qwen && !strstr(qwen, "Reasoning effort") && strstr(qwen, "<think>\n"));
    free(on);
    free(medium);
    free(off);
    free(qwen);
    chat_msgs_free(&msgs);
}

static void test_response_language(void) {
    const char *codes[] = {"ar", "de", "el", "en", "es", "fr", "hi", "it", "ja",
                           "ko", "pt", "ru", "uk", "vi", "zh", NULL};
    const char *native[] = {"سلام", "Straße", "φως", "Hello", "año", "été", "भारत", "città", "東京です",
                            "한글", "ação", "дом", "Київ", "đó", "汉字"};
    const char *other[] = {"ส", "ປ", "ក", "က", "ש", "ক", "த", "Ա", "ა", "�", NULL};
    for (int i = 0; codes[i]; i++) {
        char name[8];
        snprintf(name, sizeof(name), "\"%s\"", codes[i]);
        const char *value = name;
        request selected = {0};
        TEST_ASSERT(parse_response_language(&value, &selected) && selected.response_language);
        const struct reply_language *lang = selected.response_language;
        TEST_ASSERT(!lang->reminder || (lang->code_hint && *lang->code_hint));
        TEST_ASSERT(!reply_script_mismatch(lang, native[i], strlen(native[i])));
        TEST_ASSERT(!reply_script_mismatch(lang, "฿120 € ١٢ 30°C API 🙂", strlen("฿120 € ١٢ 30°C API 🙂")));
        for (int j = 0; other[j]; j++) {
            const char *str = other[j];
            size_t len = strlen(str);
            for (size_t k = 0; k < len; k++)
                TEST_ASSERT(reply_candidate_mismatch(lang, str, k, str + k, len - k));
        }
    }
    int ids[3];
    TEST_ASSERT(reply_reject_once(ids, 0, 3, 11));
    TEST_ASSERT(!reply_reject_once(ids, 1, 3, 11));
    TEST_ASSERT(reply_reject_once(ids, 1, 3, 23));
    TEST_ASSERT(!reply_reject_once(ids, 2, 3, 11));
    TEST_ASSERT(reply_reject_once(ids, 2, 3, 37));
    TEST_ASSERT(!reply_reject_once(ids, 3, 3, 47));
    TEST_ASSERT(ids[0] == 11 && ids[1] == 23 && ids[2] == 37);
    request r = {0};
    const char *p = "\"JA\"";
    TEST_ASSERT(parse_response_language(&p, &r) && r.response_language);
    TEST_ASSERT(!reply_script_mismatch(r.response_language, "東京です", strlen("東京です")));
    TEST_ASSERT(reply_script_mismatch(r.response_language, "A한", strlen("A한")));
    p = "\"ko\"";
    TEST_ASSERT(parse_response_language(&p, &r));
    TEST_ASSERT(reply_script_mismatch(r.response_language, "加速화", strlen("加速화")));
    TEST_ASSERT(reply_script_mismatch(r.response_language, "かな", strlen("かな")));
    TEST_ASSERT(!reply_script_mismatch(r.response_language, "한글 API 2× 🙂", strlen("한글 API 2× 🙂")));
    TEST_ASSERT(!reply_script_mismatch(r.response_language, "漢", 2));
    const char *mixed[] = {"ส", "ປ", "ក", "က", "đ", "ệ", "�", NULL};
    const char *keep[] = {"한", "฿", "€", "🙂", NULL};
    for (int group = 0; group < 2; group++) {
        const char **cases = group ? keep : mixed;
        for (int j = 0; cases[j]; j++) {
            const char *str = cases[j];
            size_t len = strlen(str);
            for (size_t k = 0; k < len; k++) {
                TEST_ASSERT(reply_candidate_mismatch(r.response_language, str, k, str + k, len - k) == !group);
            }
        }
    }
    TEST_ASSERT(!reply_candidate_mismatch(r.response_language, "ส", 1, "ส" + 1, 1));
    TEST_ASSERT(reply_candidate_mismatch(r.response_language, "ส", 2, "X", 1));
    TEST_ASSERT(!reply_candidate_mismatch(r.response_language, "฿", 2, "฿" + 2, 1));
    TEST_ASSERT(reply_script_mismatch(r.response_language, " blue", 5));
    TEST_ASSERT(reply_script_mismatch(r.response_language, "Good", 4));
    TEST_ASSERT(!reply_script_mismatch(r.response_language, " https", 6));
    TEST_ASSERT(!reply_script_mismatch(r.response_language, "http", 4));
    TEST_ASSERT(!reply_code_spans("escaped \\` only \\`"));
    TEST_ASSERT(reply_code_spans("~~~py\nprint('`')\n~~~~") == 1);
    TEST_ASSERT(reply_code_spans("``a ` b`` and `c`") == 2);
    /* Keep the same spans for every split, including splits in UTF-8. A
     * rejected candidate must not change the state used for the next draw. */
    const char *literal[] = {"`漢字`", "``a ` 漢字``", "```js\n`漢字`\n```\n",
                             "~~~py\nprint('`漢字')\n~~~~\n", "````\n```漢字\n````\n",
                             "~~~py\n# ~~~\n漢字\n~~~ more\n漢字\n   ~~~ \t\r\n",
                             "  ```js\nconst t = '```';\n漢字\n    ```\n漢字\n ````\n", NULL};
    for (int j = 0; literal[j]; j++) {
        const char *s = literal[j];
        size_t n = strlen(s);
        struct reply_code code = {0};
        for (size_t k = 0; k <= n; k++) {
            size_t safe = utf8_stream_safe_len(s, 0, k, false);
            TEST_ASSERT(!reply_piece_mismatch(r.response_language, code, s + safe, k - safe, s + k, n - k));
            if (k < n) reply_code_byte(&code, s[k]);
        }
        TEST_ASSERT(reply_piece_mismatch(r.response_language, code, "", 0, "漢", strlen("漢")));
        TEST_ASSERT(!reply_piece_mismatch(r.response_language, code, "", 0, "한", strlen("한")));
    }
    struct reply_code plain = {0};
    TEST_ASSERT(reply_piece_mismatch(r.response_language, plain, "", 0, "좋아요~~~ 漢", strlen("좋아요~~~ 漢")));
    TEST_ASSERT(reply_piece_mismatch(r.response_language, plain, "", 0, "/x~~~ 漢", strlen("/x~~~ 漢")));
    TEST_ASSERT(reply_piece_mismatch(r.response_language, plain, "", 0, "\xe6`", 2));
    TEST_ASSERT(reply_piece_mismatch(r.response_language, plain, "", 0, "\xe6\xbc~", 3));
    TEST_ASSERT(!reply_piece_mismatch(r.response_language, plain, "한", 1, "한`" + 1, 3));
    TEST_ASSERT(!reply_code_spans("문장~~~ 중간~~~"));
    TEST_ASSERT(reply_piece_mismatch(r.response_language, plain, "", 0, "漢`a`", strlen("漢`a`")));
    TEST_ASSERT(reply_piece_mismatch(r.response_language, plain, "", 0, "`a`漢", strlen("`a`漢")));
    TEST_ASSERT(!reply_piece_mismatch(r.response_language, plain, "", 0, "`漢`한", strlen("`漢`한")));
    TEST_ASSERT(reply_piece_mismatch(r.response_language, plain, "", 0, "\\`漢", strlen("\\`漢")));
    TEST_ASSERT(reply_piece_mismatch(r.response_language, plain, "한", 1, "`", 1));
    TEST_ASSERT(!reply_piece_mismatch(r.response_language, plain, "한", 1, "한" + 1, 1));
    TEST_ASSERT(reply_piece_mismatch(r.response_language, plain, "한", 1, "\x95`", 2));
    TEST_ASSERT(!reply_code_spans(NULL) && !reply_code_spans("a ` b"));
    TEST_ASSERT(!reply_code_spans("```python\nprint(1)"));
    TEST_ASSERT(reply_code_spans("```python\nprint('`')\n```"));
    TEST_ASSERT(reply_code_spans("copy `สวัสดี`") == 1);
    TEST_ASSERT(reply_code_spans("compare `one` and `two`") == 2);
    TEST_ASSERT(reply_code_spans("```a ` b``` and `open") == 1);
    TEST_ASSERT(!reply_script_mismatch(r.response_language, " API", 4));
    TEST_ASSERT(!reply_script_mismatch(r.response_language, " GitHub", 7));
    chat_msgs msgs = {0};
    chat_msgs_push(&msgs, (chat_msg){.role = xstrdup("user"), .content = xstrdup("Hello")});
    r.json_mode = true;
    apply_response_language(&msgs, &r);
    TEST_ASSERT(msgs.len == 1);
    r.json_mode = false;
    apply_response_language(&msgs, &r);
    TEST_ASSERT(msgs.len == 2 && role_is_system(msgs.v[0].role));
    TEST_ASSERT(strstr(msgs.v[0].content, "자연스러운 한국어") && !strcmp(msgs.v[1].content, "Hello"));
    chat_msgs_free(&msgs);
    msgs = (chat_msgs){0};
    chat_msgs_push(&msgs, (chat_msg){.role = xstrdup("system"), .content = xstrdup("Be brief.")});
    p = "\"fr\"";
    TEST_ASSERT(parse_response_language(&p, &r));
    apply_response_language(&msgs, &r);
    TEST_ASSERT(msgs.len == 1 && !strncmp(msgs.v[0].content, "Be brief.\n\n", 11));
    TEST_ASSERT(strstr(msgs.v[0].content, "français naturel"));
    TEST_ASSERT(!reply_script_mismatch(r.response_language, "été", strlen("été")));
    TEST_ASSERT(reply_script_mismatch(r.response_language, "Ж", strlen("Ж")));
    TEST_ASSERT(!reply_script_mismatch(r.response_language, " bleu", 5));
    for (int i = 0; i < 3; i++) {
        const char *roles[] = {"user", "tool", "assistant"};
        chat_msgs history = {0};
        chat_msgs_push(&history, (chat_msg){.role = xstrdup(roles[i]), .content = xstrdup("source")});
        r.json_mode = true;
        apply_response_language(&history, &r);
        TEST_ASSERT(history.len == 1);
        r.json_mode = false;
        apply_response_language(&history, &r);
        TEST_ASSERT(history.len == (i == 2 ? 2 : 3));
        TEST_ASSERT(!strcmp(history.v[1].content, "source"));
        if (i != 2) {
            TEST_ASSERT(role_is_system(history.v[2].role));
            TEST_ASSERT(strstr(history.v[2].content, "français"));
            TEST_ASSERT((strstr(history.v[2].content, "Traduis") != NULL) == (i == 1));
            TEST_ASSERT((strstr(history.v[2].content, "Omit") != NULL) == (i == 0));
        }
        chat_msgs_free(&history);
    }
    chat_msgs comparison = {0};
    chat_msgs_push(&comparison, (chat_msg){.role = xstrdup("user"), .content = xstrdup("`x` or `y`")});
    apply_response_language(&comparison, &r);
    TEST_ASSERT(comparison.len == 3 && strstr(comparison.v[2].content, "output format"));
    TEST_ASSERT(strstr(comparison.v[2].content, "français") && !strstr(comparison.v[2].content, "Conserve"));
    chat_msgs_free(&comparison);
    for (int tool = 0; tool < 2; tool++) {
        chat_msgs sample = {0};
        chat_msgs_push(&sample, (chat_msg){.role = xstrdup(tool ? "tool" : "user"),
                                          .content = xstrdup("copy `สวัสดี`")});
        apply_response_language(&sample, &r);
        TEST_ASSERT(sample.len == 3 && !strcmp(sample.v[1].content, "copy `สวัสดี`"));
        const char *hint = sample.v[2].content;
        TEST_ASSERT((strstr(hint, "Conserve le code") != NULL) == !tool);
        TEST_ASSERT((strstr(hint, "Traduis") != NULL) == tool);
        TEST_ASSERT(!strstr(hint, "Omit") && !strstr(hint, "สวัสดี"));
        chat_msgs_free(&sample);
    }
    p = "\"auto\"";
    TEST_ASSERT(parse_response_language(&p, &r) && !r.response_language);
    size_t before = strlen(msgs.v[0].content);
    apply_response_language(&msgs, &r);
    TEST_ASSERT(strlen(msgs.v[0].content) == before);
    chat_msgs_free(&msgs);
    p = "null";
    TEST_ASSERT(parse_response_language(&p, &r) && !r.response_language);
    p = "\"unknown\"";
    TEST_ASSERT(!parse_response_language(&p, &r));
    p = "123";
    TEST_ASSERT(!parse_response_language(&p, &r));
}

/* response_language on /v1/messages and /v1/responses: the same instruction, reminder and sampler setting
 * as on /v1/chat/completions. */
static void test_response_language_apis(void) {
    typedef bool (*parser)(p36_engine *, server *, const char *, int, int, request *, char *, size_t);
    static const struct { parser parse; const char *user, *tool, *mixed[2]; } api[] = {
        {parse_chat_request,
         "\"messages\":[{\"role\":\"system\",\"content\":\"Be brief.\"},{\"role\":\"user\",\"content\":\"Hello\"}]",
         "\"messages\":[{\"role\":\"tool\",\"tool_call_id\":\"call-1\",\"content\":\"copy `x`\"}]", {NULL, NULL}},
        {parse_anthropic_request,
         "\"system\":\"Be brief.\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]",
         "\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"call-1\","
         "\"content\":\"copy `x`\"}]}]",
         {"\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"call-1\","
          "\"content\":\"copy `x`\"},{\"type\":\"text\",\"text\":\"Go on\"}]}]",
          "\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"call-1\","
          "\"content\":\"copy `x`\"},\"Go on\"]}]"}},
        {parse_responses_request,
         "\"instructions\":\"Be brief.\",\"input\":\"Hello\"",
         "\"input\":[{\"type\":\"function_call_output\",\"call_id\":\"call-1\",\"output\":\"copy `x`\"}]", {NULL, NULL}},
    };
    for (size_t i = 0; i < sizeof(api) / sizeof(api[0]); i++) {
        char err[160], body[512];
        request r;
#define LANG_PARSE(fields, lang) \
        (snprintf(body, sizeof(body), "{%s,\"response_language\":%s}", fields, lang), \
         api[i].parse(NULL, NULL, body, 64, 4096, &r, err, sizeof(err)))
        /* The field can also come before the messages. */
        snprintf(body, sizeof(body), "{\"response_language\":\"ko\",%s}", api[i].user);
        TEST_ASSERT(api[i].parse(NULL, NULL, body, 64, 4096, &r, err, sizeof(err)));
        TEST_ASSERT(r.response_language && !strcmp(r.response_language->code, "ko"));
        TEST_ASSERT(r.context_language == r.response_language);
        TEST_ASSERT(strstr(r.prompt_text, "Be brief.\n\n") && strstr(r.prompt_text, "자연스러운 한국어"));
        request_free(&r);
        TEST_ASSERT(LANG_PARSE(api[i].user, "\"fr\""));
        TEST_ASSERT(strstr(r.prompt_text, "français naturel") && strstr(r.prompt_text, "Omit them silently"));
        request_free(&r);
        /* A tool result gets the tool reminder, and a tool-only request keeps its call IDs. */
        TEST_ASSERT(LANG_PARSE(api[i].tool, "\"fr\""));
        TEST_ASSERT(strstr(r.prompt_text, "Traduis") && !strstr(r.prompt_text, "Omit them silently"));
        TEST_ASSERT(!strstr(r.prompt_text, "Conserve le code"));
        TEST_ASSERT(r.continuation_count == 1 && !strcmp(r.continuation_ids[0], "call-1"));
        request_free(&r);
        /* Text next to a tool result is from the user; the code span is not. */
        for (int k = 0; k < 2 && api[i].mixed[k]; k++) {
            TEST_ASSERT(LANG_PARSE(api[i].mixed[k], "\"fr\""));
            TEST_ASSERT(strstr(r.prompt_text, "Omit them silently") && !strstr(r.prompt_text, "Traduis"));
            TEST_ASSERT(!strstr(r.prompt_text, "Conserve le code") && r.continuation_count == 0);
            request_free(&r);
        }
        /* "auto" and null are the same as no field. */
        snprintf(body, sizeof(body), "{%s}", api[i].user);
        TEST_ASSERT(api[i].parse(NULL, NULL, body, 64, 4096, &r, err, sizeof(err)) && !r.response_language);
        char *plain = xstrdup(r.prompt_text);
        request_free(&r);
        static const char *const off[] = {"\"auto\"", "null"};
        for (size_t k = 0; k < sizeof(off) / sizeof(off[0]); k++) {
            TEST_ASSERT(LANG_PARSE(api[i].user, off[k]));
            TEST_ASSERT(!r.response_language && !strcmp(r.prompt_text, plain));
            request_free(&r);
        }
        free(plain);
        TEST_ASSERT(!LANG_PARSE(api[i].user, "\"unknown\"") && strstr(err, "unsupported response_language"));
        TEST_ASSERT(!LANG_PARSE(api[i].user, "123") && strstr(err, "unsupported response_language"));
#undef LANG_PARSE
    }
}

/* The renderers that split tool results from the user's text keep a plain string, once, and skip blanks. */
static void test_tool_result_with_string(void) {
    for (int blank = 0; blank < 2; blank++) {
        char body[256];
        snprintf(body, sizeof(body), "[{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"c\","
                 "\"content\":\"done\"},\"%s\"]}]", blank ? " " : "Go on");
        const char *p = body;
        chat_msgs msgs = {0};
        TEST_ASSERT(parse_anthropic_messages(&p, &msgs));
        char *text[] = {
            render_qwen4_chat_prompt_text(&msgs, NULL, NULL, P36_THINK_NONE, false, true),
            render_inkling2_chat_prompt_text(&msgs, NULL, P36_THINK_NONE, false),
            render_mg_chat_prompt_text(&msgs, NULL, P36_THINK_NONE, false, true),
        };
        static const char *const user[] = {"<|im_start|>user\n", "<|message_user|>", NULL};
        for (size_t i = 0; i < sizeof(text) / sizeof(text[0]); i++) {
            const char *at = strstr(text[i], "Go on");
            TEST_ASSERT(strstr(text[i], "done") && (at != NULL) == !blank);
            TEST_ASSERT(!at || !strstr(at + 1, "Go on"));
            if (user[i]) TEST_ASSERT((strstr(text[i], user[i]) != NULL) == !blank);
            free(text[i]);
        }
        chat_msgs_free(&msgs);
    }
}

static void test_request_disk_cache(void) {
    char err[160];
    request r;
    TEST_ASSERT(parse_chat_request(NULL, NULL,
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"disk_cache\":false}", 64, 4096, &r, err, sizeof(err)));
    TEST_ASSERT(r.disk_cache_off && !r.cache_prompt_off);
    request_free(&r);
    TEST_ASSERT(!parse_chat_request(NULL, NULL,
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"disk_cache\":\"no\"}", 64, 4096, &r, err, sizeof(err)));
}

/* Sampled Muse-Glimmer pieces, one string per token, through the output translator. */
static char *mg_test_feed(bool thinking, bool tools, const char *const *pieces) {
    request r;
    request_init(&r, REQ_CHAT, 64);
    r.muse = true;
    r.think_mode = thinking ? P36_THINK_HIGH : P36_THINK_NONE;
    r.has_tools = tools;
    mg_output o;
    buf out = {0};
    mg_output_init(&o, &r);
    for (; *pieces; pieces++) mg_output_feed(&o, *pieces, strlen(*pieces), &out);
    mg_atem_translate(&o.pend, &out, NULL, 0, true);
    mg_output_free(&o);
    request_free(&r);
    return out.ptr ? buf_take(&out) : xstrdup("");
}

/* The full prompt text is compared with the model's template by tests/muse_glimmer_render.py. */
static void test_muse_glimmer_prompt_and_output(void) {
    chat_msgs msgs = {0};
    chat_msgs_push(&msgs, (chat_msg){.role = xstrdup("user"), .content = xstrdup("hi <|eot|>")});
    request r;
    request_init(&r, REQ_CHAT, 64);
    r.muse = true;
    const struct { p36_think_mode mode; const char *tools, *tail; } tails[] = {
        {P36_THINK_HIGH, NULL, "hi < |eot|><|eot|><|start|>assistant"},
        {P36_THINK_NONE, NULL, "hi < |eot|><|eot|><|start|>assistant to=user<|message|>"},
        {P36_THINK_NONE, "{\"name\":\"f\"}\n", "<|start|>assistant to=self<|message|><|eom|><|start|>assistant"},
    };
    for (size_t i = 0; i < 3; i++) {
        r.think_mode = tails[i].mode;
        char *text = render_request_chat_prompt_text(&r, &msgs, tails[i].tools, NULL, 0);
        const size_t n = text ? strlen(text) : 0, t = strlen(tails[i].tail);
        TEST_ASSERT(n > t && !strcmp(text + n - t, tails[i].tail));
        TEST_ASSERT(text && strstr(text, i ? "Reasoning strength: 8." : "Reasoning strength: 256."));
        free(text);
    }
    chat_msgs_free(&msgs);

    const char *const answer[] = {" to", "=self", "<|message|>", "think", "<|eom|>", "<|start|>", "assistant", " to",
                                  "=user", "<|message|>", "a <b", "> c", NULL};
    char *got = mg_test_feed(true, false, answer);
    TEST_ASSERT(!strcmp(got, "think</think>\n\na <b> c"));
    free(got);
    const char *const direct[] = {"Paris", ".", NULL};
    got = mg_test_feed(false, false, direct);
    TEST_ASSERT(!strcmp(got, "Paris."));
    free(got);

    /* reasoning, a commentary message, and two calls whose tags are split across tokens */
    const char *const calls[] = {
        " to", "=self", "<|message|>", "r", "<|eom|>", "<|start|>", "assistant", " to", "=com", "mentary", "<|message|>",
        "wait", "<|eom|>", "<|start|>", "assistant", " to", "=f", "<|message|>", "<at", "em:function_calls", ">\n<atem:invoke",
        " name=\"f\">\n<atem:parameter name=\"", "a\"", ">x <", " y</atem:par", "ameter>\n</atem:invoke>\n</atem:function_calls>",
        "<|eom|>", "<|start|>", "assistant", " to", "=g", "<|message|>",
        "<atem:function_calls>\n<atem:invoke name=\"g\">\n</atem:invoke>\n</atem:function_calls>", NULL};
    got = mg_test_feed(true, true, calls);
    char *content = NULL, *reasoning = NULL;
    tool_calls parsed = {0};
    TEST_ASSERT(parse_generated_message_ex(got, true, &content, &reasoning, &parsed));
    TEST_ASSERT(reasoning && !strcmp(reasoning, "r"));
    TEST_ASSERT(content && !strcmp(content, "wait"));
    TEST_ASSERT(parsed.len == 2 && !strcmp(parsed.v[0].name, "f") && !strcmp(parsed.v[1].name, "g"));
    TEST_ASSERT(parsed.len == 2 && !strcmp(parsed.v[0].arguments, "{\"a\":\"x < y\"}"));
    free(content);
    free(reasoning);
    tool_calls_free(&parsed);
    free(got);

    /* thinking off: a reasoning message never reaches the client */
    const char *const hidden[] = {" to", "=self", "<|message|>", "secret", "<|eom|>", "<|start|>", "assistant", " to",
                                  "=user", "<|message|>", "ok", NULL};
    got = mg_test_feed(false, true, hidden);
    TEST_ASSERT(!strcmp(got, "ok"));
    free(got);
    request_free(&r);
}

static void p36_server_unit_tests_run(void) {
    test_request_disk_cache();
    test_response_language();
    test_response_language_apis();
    test_tool_result_with_string();
    test_response_format_parse();
    test_qwen4_official_prompt();
    test_inkling2_prompt_and_tool_round();
    test_muse_glimmer_prompt_and_output();
    test_anthropic_live_stream_normal_golden();
    test_anthropic_live_stream_incomplete_tool_in_thinking_terminates();
    test_jinja_chat_template_and_json_tool_call();
    test_jinja_tool_checkpoint_is_prefix_of_next_request();
    test_openai_inline_image_content();
    test_http_image_paths_and_urls_are_rejected();
    test_anthropic_inline_image_content();
    test_responses_inline_image_content();
    test_anthropic_tool_image_output();
    test_responses_tool_image_output();
    test_server_image_embedding_cache();
    test_server_image_cache_budget_env();
    test_server_image_cap_options();
    test_tool_only_continuation_binding();
    test_batched_prefill_round_robin();
    test_qpool_options();
    test_qpool_slicing_and_globals();
    test_qpool_slots_mtp_json();
    test_bcq_catalog_list_and_unload();
    test_batched_slot_scoring();
    test_batched_wait_for_finishing_slot();
    test_batched_decode_cancellation();
    test_batched_eval_stop_withdraws_pending_decode();
    test_read_http_request_rejects_chunked_body();
    test_http_query_parsing();
    test_kv_cache_open_sweeps_dead_writer_tmp_files();
    test_request_defaults_match_qwen_api();
    test_request_thinking_budget_names();
    test_explicit_sampling_wins_in_thinking_mode();
    test_response_language_speculative();
    test_spec_limit_hard_budget();
    test_draft_eos();
    test_request_peek_model();
    test_reasoning_effort_mapping();
    test_qwen38_effort_prompt();
    test_api_thinking_controls_parse();
    test_answer_loop();
    test_chat_agent_budget_fields_parse();
    test_truncated_generation_semantics();
    test_truncated_stream_never_leaks_markup();
    test_render_think_max_prompt_prefix();
    test_render_non_thinking_prompt_closes_think();
    test_render_drops_old_reasoning_without_tools();
    test_render_preserves_reasoning_with_tools();
    test_tool_schema_order_from_anthropic_schema();
    test_tool_schema_order_from_openai_tools();
    test_tool_schemas_minified_and_sorted();
    test_responses_input_parses_qwen_tool_continuation();
    test_responses_output_is_protocol_native();
    test_responses_stream_uses_responses_events();
    test_responses_stream_item_lifecycle();
    test_context_length_error_uses_protocol_standard_shape();
    test_cors_headers_are_opt_in();
    test_http_response_ex_extra_headers();
    test_api_key_auth();
    test_llama_flag_spellings();
    test_llama_timings_json();
    test_http_error_not_supported_shape();
    test_telemetry_progress_values();
    test_telemetry_metrics_golden();
    test_telemetry_slots_json();
    test_telemetry_slots_speculative();
    test_decode_rewind_exclusion();
    test_telemetry_routes();
    test_telemetry_record_and_begin();
    test_telemetry_spec_stats();
    test_telemetry_flags_parse();
    test_ramkv_flag_parse();
    test_server_streaming_options();
    test_tool_prompt_args_preserve_call_order();
    test_openai_tool_args_preserve_call_order();
    test_anthropic_thinking_and_tool_args_preserve_call_order();
    test_anthropic_live_stream_sends_incremental_blocks();
    test_anthropic_qwen_tool_stream_sends_answer_before_finish();
    test_openai_tool_stream_sends_incremental_text();
    test_openai_stream_bare_function_block();
    test_openai_chat_stream_splits_reasoning_without_tools();
    test_openai_qwen_tool_stream_sends_answer_before_finish();
    test_openai_tool_stream_sends_partial_arguments();
    test_openai_tool_stream_waits_for_incomplete_tool_tags();
    test_openai_tool_stream_sends_partial_raw_arguments();
    test_openai_tool_stream_preserves_ampersands();
    test_openai_tool_stream_holds_partial_utf8_arguments();
    test_openai_tool_stream_handles_multiple_calls();
    test_kv_bypass_skips_disk_lookup();
    test_kv_bypass_transition_clears_slot();
    test_streaming_holds_partial_utf8();
    test_stop_hit_holds_partial_utf8();
    test_json_escape_keeps_utf8_valid();
    test_prompt_progress_parse_and_sse();
    test_parse_short_qwen_tool_and_canonical_suffix();
    test_qwen_tool_parser_preserves_multiline_parameters();
    test_tool_arguments_preserve_schema_strings();
    test_tool_parse_failure_returns_recoverable_finish();
    test_thinking_tool_markers_are_not_executable();
    test_tool_checkpoint_suffix_is_future_prompt_canonical();
    test_tool_checkpoint_minifies_json_parameters();
    test_tool_memory_replays_sampled_qwen_tool();
    test_tool_memory_preserves_empty_think_per_id();
    test_exact_tool_replay_can_be_disabled();
    test_qwen_tool_decode_state_separates_structure_and_payload();
    test_tool_memory_max_ids_prunes_oldest();
    test_kv_quant_bits();
    test_kv_tool_map_filters_by_qwen_tool_text();
    test_kv_tool_map_restores_before_prompt_render();
    test_thinking_checkpoint_canonical_matches_future_prompt();
    test_thinking_canonical_empty_content();
    test_thinking_canonical_multi_turn();
    test_thinking_canonical_with_tools_preserves_reasoning();
    test_thinking_canonical_non_thinking_mode_noop();
    test_kat_template_thinking_controls();
    test_kat_template_preserve_thinking();
    test_kat_template_tool_round();
    test_fixed_template_inline_controls();
    test_fixed_template_chronological_system_messages();
    test_fixed_template_tool_error_recovery();
    test_fixed_template_reasoning_extraction();
    test_reasoning_message_aliases();
    test_chat_template_kwargs_parse();
    test_qwen_tool_call_rendering();
    test_tool_separator_whitespace_is_not_content();
    test_qwen_tool_prompt_preserves_tool_supplied_text();
    test_stop_list_parses_all_sequences();
    test_stop_list_streaming_holds_and_trims_stop_text();
    test_json_skip_has_nesting_limit();
    test_json_string_handles_surrogates();
    test_json_owned_replacement_is_atomic();
    test_api_parsers_reject_nonfinite_numbers();
    test_api_parsers_reject_malformed_duplicate_strings();
    test_model_metadata_clamps_completion_to_context();
    test_gguf_counts_are_rejected_before_allocation();
    test_client_socket_nonblocking_flag();
    test_thinking_state_tracks_prompt_and_generated_tags();
    test_strip_assistant_reasoning_blocks();
    test_thinking_checkpoint_canonicalization_gate();
    test_tool_marker_state_ignores_orphan_end();
    test_tool_tracker_follows_think_gate();
    test_canonical_rewrite_rebuilds_when_live_tail_changes();
    test_kv_cache_store_len_uses_configured_boundary();
    test_kv_cache_continued_uses_aligned_frontiers();
    test_sha1_bytes_hex_matches_known_vector();
    test_kv_key_includes_identity();
    test_kv_model_fingerprint_detects_changes();
    test_system_boundary_tokens();
    test_text_marks();
    test_tool_id_set_handles_large_history();
    test_kv_cache_lookup_uses_longest_text_prefix();
    test_kv_cache_lookup_matches_stripped_reasoning();
    test_kv_cache_stripped_lookup_rejects_open_generation_prompt();
    test_kv_cache_entry_can_be_touched_twice();
    test_kv_cache_eviction_values_fresh_snapshots();
    test_kv_cache_eviction_keeps_aligned_continued_frontiers();
    test_kv_cache_eviction_keeps_newest_continued_frontier();
    test_server_audit_regressions();
}
