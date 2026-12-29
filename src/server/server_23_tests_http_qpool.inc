/* unit tests: chat templates, HTTP errors, --qpool options.
 * Split out of server_18_parse_options.inc (textual include, order matters: see MAP.md). */
static void test_fixed_template_chronological_system_messages(void) {
    chat_msgs msgs = {0};
    chat_msg user1 = {.role = xstrdup("user"), .content = xstrdup("first")};
    chat_msg developer = {.role = xstrdup("developer"), .content = xstrdup("middle")};
    chat_msg user2 = {.role = xstrdup("user"), .content = xstrdup("last")};
    chat_msgs_push(&msgs, user1);
    chat_msgs_push(&msgs, developer);
    chat_msgs_push(&msgs, user2);

    char *prompt = render_chat_prompt_text(&msgs, NULL, NULL, P36_THINK_HIGH);
    const char *first = strstr(prompt, "<|im_start|>user\nfirst");
    const char *middle = strstr(prompt, "<|im_start|>system\nmiddle");
    const char *last = strstr(prompt, "<|im_start|>user\nlast");
    TEST_ASSERT(first && middle && last && first < middle && middle < last);
    TEST_ASSERT(!strncmp(prompt, "<|im_start|>user\n", strlen("<|im_start|>user\n")));
    free(prompt);

    chat_msg_free(&msgs.v[1]);
    msgs.v[1].role = xstrdup("system");
    msgs.v[1].content = xstrdup("CLIENT_SYSTEM");
    prompt = render_chat_prompt_text(&msgs, "TOOL_SCHEMA", NULL, P36_THINK_HIGH);
    const char *tools = strstr(prompt, "TOOL_SCHEMA");
    const char *client = strstr(prompt, "CLIENT_SYSTEM");
    first = strstr(prompt, "<|im_start|>user\nfirst");
    TEST_ASSERT(tools && client && first && tools < first && first < client);
    free(prompt);
    chat_msgs_free(&msgs);

    msgs = (chat_msgs){0};
    chat_msg system = {.role = xstrdup("system"), .content = xstrdup("first system")};
    developer = (chat_msg){
        .role = xstrdup("developer"),
        .content = xstrdup("second system"),
    };
    user1 = (chat_msg){.role = xstrdup("user"), .content = xstrdup("question")};
    chat_msgs_push(&msgs, system);
    chat_msgs_push(&msgs, developer);
    chat_msgs_push(&msgs, user1);
    prompt = render_chat_prompt_text(&msgs, "TOOL_SCHEMA", NULL, P36_THINK_HIGH);
    TEST_ASSERT(strstr(prompt,
        "</IMPORTANT>\n\nfirst system\n\nsecond system<|im_end|>") != NULL);
    TEST_ASSERT(strstr(prompt, "<|im_start|>system\nsecond system") == NULL);
    free(prompt);
    chat_msgs_free(&msgs);
}

static void test_fixed_template_tool_error_recovery(void) {
    for (int kat = 0; kat < 2; kat++) {
        chat_msgs msgs = {0};
        chat_msg user = {.role = xstrdup("user"), .content = xstrdup("run")};
        chat_msg tool1 = {.role = xstrdup("tool"), .content = xstrdup("Error: bad argument")};
        chat_msg tool2 = {.role = xstrdup("tool"), .content = xstrdup("failed to open")};
        chat_msgs_push(&msgs, user);
        chat_msgs_push(&msgs, tool1);
        chat_msgs_push(&msgs, tool2);

        char *prompt = render_chat_prompt_text_profile(
            &msgs, NULL, NULL, P36_THINK_HIGH, kat, true);
        TEST_ASSERT(strstr(prompt,
            "⚠️ SYSTEM WARNING: The previous tool call returned an error. "
            "Diagnose the failure and retry with completely corrected arguments.") != NULL);
        TEST_ASSERT(strstr(prompt,
            "⚠️ SYSTEM WARNING: 2 consecutive tool errors detected. "
            "Your previous approach is incorrect. You MUST use a fundamentally "
            "different approach or corrected arguments.") != NULL);
        TEST_ASSERT(strstr(prompt,
            "<|im_start|>assistant\n<think>\n") != NULL);
        TEST_ASSERT(strstr(prompt,
            "<|im_start|>assistant\n<think>\n\n</think>\n\n") == NULL);
        TEST_ASSERT(strstr(prompt,
            "</tool_response>\n<tool_response>") != NULL);
        free(prompt);
        chat_msgs_free(&msgs);
    }

    TEST_ASSERT(!tool_response_is_error("{\"error_count\": 0, \"result\": \"ok\"}"));
    TEST_ASSERT(!tool_response_is_error("{\"error\": null, \"result\": \"ok\"}"));
    TEST_ASSERT(!tool_response_is_error("Process exited with code 0"));
    TEST_ASSERT(!tool_response_is_error("throw new Error('example')"));
    TEST_ASSERT(!tool_response_is_error("$ printf 'error: example'"));
    TEST_ASSERT(!tool_response_is_error("error: appears in output; command took 1.2s"));
    char traceback[900];
    memset(traceback, 'x', sizeof(traceback));
    memcpy(traceback, "Traceback (most recent call last):", 34);
    traceback[sizeof(traceback) - 1] = '\0';
    TEST_ASSERT(tool_response_is_error(traceback));
}

static void test_fixed_template_reasoning_extraction(void) {
    chat_msgs msgs = {0};
    chat_msg user = {.role = xstrdup("user"), .content = xstrdup("question")};
    chat_msg assistant = {
        .role = xstrdup("assistant"),
        .content = xstrdup("<think>\nold thought\n</ think>\nanswer"),
    };
    chat_msg user2 = {.role = xstrdup("user"), .content = xstrdup("next")};
    chat_msgs_push(&msgs, user);
    chat_msgs_push(&msgs, assistant);
    chat_msgs_push(&msgs, user2);

    char *prompt = render_chat_prompt_text(&msgs, NULL, NULL, P36_THINK_HIGH);
    TEST_ASSERT(strstr(prompt, "<think>\nold thought\n</think>\n\nanswer") != NULL);
    free(prompt);

    free(msgs.v[1].content);
    msgs.v[1].content = xstrdup("The literal string </think> is documentation.");
    prompt = render_chat_prompt_text(&msgs, NULL, NULL, P36_THINK_HIGH);
    TEST_ASSERT(strstr(prompt, "The literal string </think> is documentation.") != NULL);
    free(prompt);

    free(msgs.v[1].content);
    msgs.v[1].content = xstrdup("<think>single line thought</think>answer");
    prompt = render_chat_prompt_text(&msgs, NULL, NULL, P36_THINK_HIGH);
    TEST_ASSERT(strstr(prompt,
        "<think>\nsingle line thought\n</think>\n\nanswer") != NULL);
    free(prompt);

    msgs.v[1].reasoning = xstrdup("explicit thought");
    prompt = render_chat_prompt_text(&msgs, NULL, NULL, P36_THINK_HIGH);
    TEST_ASSERT(strstr(prompt,
        "<think>\nexplicit thought\n</think>\n\nanswer") != NULL);
    TEST_ASSERT(strstr(prompt, "single line thought") == NULL);
    free(prompt);
    chat_msgs_free(&msgs);
}

static void test_reasoning_message_aliases(void) {
    const char *p =
        "[{\"role\":\"assistant\",\"reasoning_content\":\"openai\","
        "\"thinking\":\"anthropic\",\"reasoning\":\"responses\","
        "\"content\":\"answer\"}]";
    chat_msgs msgs = {0};
    TEST_ASSERT(parse_messages(&p, &msgs));
    TEST_ASSERT(msgs.len == 1);
    TEST_ASSERT(msgs.v[0].reasoning && !strcmp(msgs.v[0].reasoning, "openai"));
    chat_msgs_free(&msgs);

    p = "[{\"role\":\"assistant\",\"reasoning\":\"vllm\",\"content\":\"answer\"}]";
    TEST_ASSERT(parse_messages(&p, &msgs));
    TEST_ASSERT(msgs.len == 1);
    TEST_ASSERT(msgs.v[0].reasoning && !strcmp(msgs.v[0].reasoning, "vllm"));
    chat_msgs_free(&msgs);
}

static void test_chat_template_kwargs_parse(void) {
    const char *p = "{\"enable_thinking\":false,\"preserve_thinking\":true,\"future\":1}";
    bool thinking = true;
    bool got_thinking = false;
    bool preserve = false;
    TEST_ASSERT(parse_chat_template_kwargs(&p, &thinking, &got_thinking, &preserve));
    TEST_ASSERT(!thinking);
    TEST_ASSERT(got_thinking);
    TEST_ASSERT(preserve);
}

static void test_responses_input_parses_qwen_tool_continuation(void) {
    const char *json =
        "[{\"type\":\"message\",\"role\":\"user\","
        "\"content\":[{\"type\":\"input_text\",\"text\":\"inspect\"}]},"
        "{\"type\":\"function_call\",\"call_id\":\"call_1\","
        "\"name\":\"read\",\"arguments\":\"{\\\"path\\\":\\\"a.c\\\"}\"},"
        "{\"type\":\"function_call_output\",\"call_id\":\"call_1\","
        "\"output\":\"contents\"}]";
    const char *p = json;
    chat_msgs msgs = {0};
    TEST_ASSERT(parse_responses_input(&p, &msgs));
    TEST_ASSERT(msgs.len == 3);
    TEST_ASSERT(msgs.len > 0 && !strcmp(msgs.v[0].role, "user"));
    TEST_ASSERT(msgs.len > 0 && !strcmp(msgs.v[0].content, "inspect"));
    TEST_ASSERT(msgs.len > 1 && msgs.v[1].calls.len == 1);
    TEST_ASSERT(msgs.len > 1 && !strcmp(msgs.v[1].calls.v[0].name, "read"));
    TEST_ASSERT(msgs.len > 2 && !strcmp(msgs.v[2].role, "tool"));
    TEST_ASSERT(msgs.len > 2 && !strcmp(msgs.v[2].tool_call_id, "call_1"));
    TEST_ASSERT(msgs.len > 2 && !strcmp(msgs.v[2].content, "contents"));
    chat_msgs_free(&msgs);

    p = "[{\"role\":\"assistant\",\"content\":\"Reading both files.\"},"
        "{\"type\":\"function_call\",\"call_id\":\"call_a\",\"name\":\"read\",\"arguments\":\"{}\"},"
        "{\"type\":\"function_call\",\"call_id\":\"call_b\",\"name\":\"read\",\"arguments\":\"{}\"},"
        "{\"type\":\"function_call_output\",\"call_id\":\"call_a\",\"output\":\"a\"},"
        "{\"type\":\"function_call_output\",\"call_id\":\"call_b\",\"output\":\"b\"}]";
    TEST_ASSERT(parse_responses_input(&p, &msgs));
    TEST_ASSERT(msgs.len == 3);
    TEST_ASSERT(msgs.v[0].calls.len == 2);
    TEST_ASSERT(!strcmp(msgs.v[0].content, "Reading both files."));
    TEST_ASSERT(!strcmp(msgs.v[0].calls.v[0].id, "call_a"));
    TEST_ASSERT(!strcmp(msgs.v[0].calls.v[1].id, "call_b"));
    chat_msgs_free(&msgs);
}

static void test_responses_output_is_protocol_native(void) {
    int sv[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_RESPONSES;
    tool_calls calls = {0};
    tool_call tc = {
        .id = xstrdup("call_native"),
        .name = xstrdup("read"),
        .arguments = xstrdup("{\"path\":\"a.c\"}"),
    };
    tool_calls_push(&calls, tc);
    TEST_ASSERT(responses_final_response(sv[0], &r, "resp_test", "done", "why",
                                         &calls, "tool_calls", 12, 3));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(out, "\"object\":\"response\"") != NULL);
    TEST_ASSERT(strstr(out, "\"type\":\"reasoning\"") != NULL);
    TEST_ASSERT(strstr(out, "\"type\":\"message\"") != NULL);
    TEST_ASSERT(strstr(out, "\"type\":\"function_call\"") != NULL);
    TEST_ASSERT(strstr(out, "\"call_id\":\"call_native\"") != NULL);
    TEST_ASSERT(strstr(out, "chat.completion") == NULL);
    free(out);
    tool_calls_free(&calls);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_responses_stream_uses_responses_events(void) {
    int sv[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_RESPONSES;
    r.stream = true;
    TEST_ASSERT(request_uses_structured_stream(&r));
    TEST_ASSERT(responses_sse_finish(sv[0], &r, "resp_stream", "hello", NULL,
                                     NULL, "stop", 4, 1));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(out, "event: response.created") != NULL);
    TEST_ASSERT(strstr(out, "event: response.output_text.delta") != NULL);
    TEST_ASSERT(strstr(out, "event: response.completed") != NULL);
    TEST_ASSERT(strstr(out, "chat.completion") == NULL);
    free(out);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_responses_stream_item_lifecycle(void) {
    int sv[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;
    request r;
    request_init(&r, REQ_CHAT, 128);
    tool_calls calls = {0};
    for (int i = 0; i < 2; i++) {
        tool_call call = {.id = xstrdup(i ? "call_second" : "call_first"),
                          .name = xstrdup("read"),
                          .arguments = xstrdup("{\"path\":\"text.png\"}")};
        tool_calls_push(&calls, call);
    }
    TEST_ASSERT(responses_sse_finish(sv[0], &r, "resp_items", "hello", "why",
                                     &calls, "tool_calls", 4, 1));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    const char *cursor = out;
    for (int i = 0; i < 4; i++) {
        const char *added = strstr(cursor, "event: response.output_item.added\n");
        TEST_ASSERT(added != NULL);
        if (!added) break;
        const char *done = strstr(added, "event: response.output_item.done\n");
        TEST_ASSERT(done != NULL);
        if (!done) break;
        const char *payload = strstr(added, i < 2 ? "text.delta\"" : "arguments.done\"");
        TEST_ASSERT(payload && payload < done);
        char index[40];
        snprintf(index, sizeof(index), "\"output_index\":%d,", i);
        const char *position = strstr(added, index);
        TEST_ASSERT(position && position < done);
        cursor = done + 1;
    }
    TEST_ASSERT(strstr(cursor, "event: response.completed\n") != NULL);
    TEST_ASSERT(strstr(out, "\"call_id\":\"call_first\"") != NULL);
    TEST_ASSERT(strstr(out, "\"call_id\":\"call_second\"") != NULL);
    for (const char *p = out; (p = strstr(p, "\ndata: ")); ) {
        p += 7;
        TEST_ASSERT(json_skip_value(&p));
    }
    free(out);
    tool_calls_free(&calls);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_cors_wildcard_and_auth_headers(void) {
    int sv[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;
    bool old_cors = g_enable_cors;
    int old_n = g_n_cors_origins;
    g_enable_cors = true;
    g_n_cors_origins = 0;
    TEST_ASSERT(http_response(sv[0], 200, "text/plain", ""));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(out, "Access-Control-Allow-Origin: *") != NULL);
    TEST_ASSERT(strstr(out, "Access-Control-Allow-Methods: GET, POST, OPTIONS") != NULL);
    TEST_ASSERT(strstr(out, "Access-Control-Allow-Headers: Authorization, X-Api-Key, Content-Type, Accept") != NULL);
    TEST_ASSERT(strstr(out, "Access-Control-Allow-Headers: *") == NULL);
    g_enable_cors = old_cors;
    g_n_cors_origins = old_n;
    free(out);
    close(sv[0]);
    close(sv[1]);

    /* SSE streaming headers share the same CORS policy. */
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;
    g_enable_cors = true;
    g_n_cors_origins = 0;
    TEST_ASSERT(sse_headers(sv[0]));
    shutdown(sv[0], SHUT_WR);
    out = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(out, "Access-Control-Allow-Origin: *") != NULL);
    TEST_ASSERT(strstr(out, "Access-Control-Allow-Headers: Authorization, X-Api-Key, Content-Type, Accept") != NULL);
    g_enable_cors = old_cors;
    g_n_cors_origins = old_n;
    free(out);
    close(sv[0]);
    close(sv[1]);
}

static char *run_cors_response_with_origin(const char *origin_header, bool sse) {
    int sv[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return xstrdup("");
    if (origin_header) cors_set_fd_origin(sv[0], origin_header);
    else cors_clear_fd_origin(sv[0]);
    TEST_ASSERT(sse ? sse_headers(sv[0]) : http_response(sv[0], 200, "text/plain", ""));
    cors_clear_fd_origin(sv[0]);
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    close(sv[0]);
    close(sv[1]);
    return out;
}

static void test_cors_origin_allowlist(void) {
    bool old_cors = g_enable_cors;
    int old_n = g_n_cors_origins;
    cors_origin_entry saved[P36_MAX_CORS_ORIGINS];
    if (old_n > 0) memcpy(saved, g_cors_origins, (size_t)old_n * sizeof(saved[0]));

    g_n_cors_origins = 0;
    g_enable_cors = true;
    TEST_ASSERT(server_add_cors_origin("https://app.example.com"));
    TEST_ASSERT(server_add_cors_origin("http://localhost:3000"));
    TEST_ASSERT(server_add_cors_origin("http://[::1]:5173"));
    TEST_ASSERT(!server_add_cors_origin("https://app.example.com/path"));
    TEST_ASSERT(!server_add_cors_origin("https://user@app.example.com"));
    TEST_ASSERT(!server_add_cors_origin("*"));

    /* Exact matches echo Origin and Vary: Origin (both regular and SSE). */
    char *out = run_cors_response_with_origin("https://app.example.com", false);
    TEST_ASSERT(strstr(out, "Access-Control-Allow-Origin: https://app.example.com\r\n") != NULL);
    TEST_ASSERT(strstr(out, "Vary: Origin\r\n") != NULL);
    TEST_ASSERT(strstr(out, "Access-Control-Allow-Headers: Authorization, X-Api-Key, Content-Type, Accept\r\n") != NULL);
    free(out);

    out = run_cors_response_with_origin("http://localhost:3000", true);
    TEST_ASSERT(strstr(out, "Access-Control-Allow-Origin: http://localhost:3000\r\n") != NULL);
    TEST_ASSERT(strstr(out, "Vary: Origin\r\n") != NULL);
    free(out);

    out = run_cors_response_with_origin("http://[::1]:5173", false);
    TEST_ASSERT(strstr(out, "Access-Control-Allow-Origin: http://[::1]:5173\r\n") != NULL);
    free(out);

    /* Mismatches (wrong port, scheme, substring/prefix/suffix, invalid path) and absent Origin omit ACAO and never fall back to *. */
    const char *bad_origins[] = {
        NULL,
        "",
        "http://app.example.com",
        "https://app.example.com:8443",
        "https://app.example.com.evil.com",
        "https://evilapp.example.com",
        "http://localhost:30000",
        "http://localhost:300",
        "http://localhost",
        "https://app.example.com/sub",
    };
    for (size_t i = 0; i < sizeof(bad_origins) / sizeof(bad_origins[0]); i++) {
        out = run_cors_response_with_origin(bad_origins[i], false);
        TEST_ASSERT(strstr(out, "Access-Control-Allow-Origin:") == NULL);
        TEST_ASSERT(strstr(out, "Access-Control-Allow-Origin: *") == NULL);
        free(out);
    }

    /* Full HTTP request header parsing via read_http_request extracts Origin for the fd. */
    int sv[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] >= 0 && sv[1] >= 0) {
        const char req_txt[] =
            "OPTIONS /v1/chat/completions HTTP/1.1\r\n"
            "Host: 127.0.0.1:8000\r\n"
            "Origin: http://localhost:3000\r\n\r\n";
        TEST_ASSERT(send_all(sv[0], req_txt, sizeof(req_txt) - 1));
        shutdown(sv[0], SHUT_WR);
        http_request hr = {0};
        TEST_ASSERT(read_http_request(sv[1], &hr));
        TEST_ASSERT(http_response(sv[1], 200, "text/plain", ""));
        cors_clear_fd_origin(sv[1]);
        http_request_free(&hr);
        shutdown(sv[1], SHUT_WR);
        out = read_socket_text(sv[0]);
        TEST_ASSERT(strstr(out, "Access-Control-Allow-Origin: http://localhost:3000\r\n") != NULL);
        TEST_ASSERT(strstr(out, "Vary: Origin\r\n") != NULL);
        free(out);
        close(sv[0]);
        close(sv[1]);
    }

    g_enable_cors = old_cors;
    g_n_cors_origins = old_n;
    if (old_n > 0) memcpy(g_cors_origins, saved, (size_t)old_n * sizeof(saved[0]));
}

static void test_cors_headers_are_opt_in(void) {
    int sv[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;
    bool old = g_enable_cors;
    int old_n = g_n_cors_origins;
    g_enable_cors = false;
    g_n_cors_origins = 0;
    TEST_ASSERT(http_response(sv[0], 200, "text/plain", ""));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(out, "Access-Control-") == NULL);
    g_enable_cors = old;
    g_n_cors_origins = old_n;
    free(out);
    close(sv[0]);
    close(sv[1]);

    test_cors_wildcard_and_auth_headers();
    test_cors_origin_allowlist();
}

static void test_api_key_auth(void) {
    char k[256];
    const char h1[] = "GET /v1/models HTTP/1.1\r\nHost: x\r\nauthorization: Bearer  sek,ret \r\n\r\n";
    header_api_key(h1, sizeof(h1) - 1, k, sizeof(k));
    TEST_ASSERT(!strcmp(k, "sek,ret"));
    const char h2[] = "GET / HTTP/1.1\r\nX-Api-Key: abc\r\n\r\n";
    header_api_key(h2, sizeof(h2) - 1, k, sizeof(k));
    TEST_ASSERT(!strcmp(k, "abc"));
    const char h3[] = "GET / HTTP/1.1\r\nHost: x\r\n\r\n";
    header_api_key(h3, sizeof(h3) - 1, k, sizeof(k));
    TEST_ASSERT(k[0] == '\0');

    int old_n = g_n_api_keys;
    TEST_ASSERT(old_n == 0);
    TEST_ASSERT(api_key_ok(""));          /* no keys configured: open */
    g_api_keys[0] = "abc"; g_api_keys[1] = "xyz"; g_n_api_keys = 2;
    TEST_ASSERT(api_key_ok("abc") && api_key_ok("xyz"));
    TEST_ASSERT(!api_key_ok("") && !api_key_ok("ab") && !api_key_ok("abcd") && !api_key_ok("abd"));
    g_n_api_keys = old_n;
}

static void test_http_response_ex_extra_headers(void) {
    int sv[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;
    bool old = g_enable_cors;
    g_enable_cors = false;
    TEST_ASSERT(http_response_ex(sv[0], 200, "text/plain; version=0.0.4",
                                 "x", "Process-Start-Time-Unix: 12345\r\n"));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(out, "HTTP/1.1 200 OK") != NULL);
    TEST_ASSERT(strstr(out, "Content-Type: text/plain; version=0.0.4") != NULL);
    TEST_ASSERT(strstr(out, "Process-Start-Time-Unix: 12345\r\n") != NULL);
    g_enable_cors = old;
    free(out);
    close(sv[0]);
    close(sv[1]);
}

static void test_http_error_not_supported_shape(void) {
    int sv[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;
    bool old = g_enable_cors;
    g_enable_cors = false;
    TEST_ASSERT(http_error_not_supported(sv[0], "This server does not support metrics endpoint."));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(out, "HTTP/1.1 501 Not Implemented") != NULL);
    TEST_ASSERT(strstr(out, "\"code\":501") != NULL);
    TEST_ASSERT(strstr(out, "\"type\":\"not_supported_error\"") != NULL);
    g_enable_cors = old;
    free(out);
    close(sv[0]);
    close(sv[1]);
}

static void test_telemetry_progress_values(void) {
    int processed = -1, generated = -1;

    telemetry_progress_values(100, 400, 0, &processed, &generated);
    TEST_ASSERT(processed == 100 && generated == 0);

    telemetry_progress_values(100, 400, 200, &processed, &generated);
    TEST_ASSERT(processed == 0 && generated == 0);

    telemetry_progress_values(350, 400, 200, &processed, &generated);
    TEST_ASSERT(processed == 150 && generated == 0);

    telemetry_progress_values(450, 400, 100, &processed, &generated);
    TEST_ASSERT(processed == 300 && generated == 50);

    TEST_ASSERT(telemetry_positive_delta(50, 100) == 0);
    TEST_ASSERT(telemetry_positive_delta(100, 100) == 0);
    TEST_ASSERT(telemetry_positive_delta(200, 0) == 200);
    TEST_ASSERT(telemetry_positive_delta(0, 300) == 0);
}

static void test_telemetry_metrics_golden(void) {
    telemetry_snapshot snap = {
        .prompt_tokens_seconds = 50.0,
        .predicted_tokens_seconds = 25.0,
        .requests_processing = 3,
        .requests_deferred = 4,
        .prompt_tokens_total = 12,
        .prompt_tokens_cached_total = 3,
        .prompt_seconds_total = 0.5,
        .tokens_predicted_total = 7,
        .tokens_predicted_seconds_total = 0.25,
        .n_decode_total = 9,
        .n_tokens_max = 100,
        .n_busy_slots_per_decode = 1.5,
    };
    static const char expected[] =
        "# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed, excluding cached tokens\n"
        "# TYPE llamacpp:prompt_tokens_total counter\n"
        "llamacpp:prompt_tokens_total 12\n"
        "# HELP llamacpp:prompt_tokens_cached_total Number of prompt tokens reused from the cache\n"
        "# TYPE llamacpp:prompt_tokens_cached_total counter\n"
        "llamacpp:prompt_tokens_cached_total 3\n"
        "# HELP llamacpp:prompt_seconds_total Total time spent processing prompts\n"
        "# TYPE llamacpp:prompt_seconds_total counter\n"
        "llamacpp:prompt_seconds_total 0.5\n"
        "# HELP llamacpp:tokens_predicted_total Number of generation tokens processed\n"
        "# TYPE llamacpp:tokens_predicted_total counter\n"
        "llamacpp:tokens_predicted_total 7\n"
        "# HELP llamacpp:tokens_predicted_seconds_total Total time spent generating tokens\n"
        "# TYPE llamacpp:tokens_predicted_seconds_total counter\n"
        "llamacpp:tokens_predicted_seconds_total 0.25\n"
        "# HELP llamacpp:n_decode_total Total number of llama_decode() calls, excluding speculative decoding and multimodal decoding\n"
        "# TYPE llamacpp:n_decode_total counter\n"
        "llamacpp:n_decode_total 9\n"
        "# HELP llamacpp:n_tokens_max Largest observed sequence length (prompt + generation)\n"
        "# TYPE llamacpp:n_tokens_max counter\n"
        "llamacpp:n_tokens_max 100\n"
        "# HELP llamacpp:spec_decode_num_draft_tokens_total Speculative: Total draft tokens generated\n"
        "# TYPE llamacpp:spec_decode_num_draft_tokens_total counter\n"
        "llamacpp:spec_decode_num_draft_tokens_total 0\n"
        "# HELP llamacpp:spec_decode_num_accepted_tokens_total Speculative: Total draft tokens accepted by the target model\n"
        "# TYPE llamacpp:spec_decode_num_accepted_tokens_total counter\n"
        "llamacpp:spec_decode_num_accepted_tokens_total 0\n"
        "# HELP llamacpp:spec_decode_num_drafts_total Total speculative decoding verification steps\n"
        "# TYPE llamacpp:spec_decode_num_drafts_total counter\n"
        "llamacpp:spec_decode_num_drafts_total 0\n"
        "# HELP llamacpp:prompt_tokens_seconds Average prompt throughput in tokens/s\n"
        "# TYPE llamacpp:prompt_tokens_seconds gauge\n"
        "llamacpp:prompt_tokens_seconds 50\n"
        "# HELP llamacpp:predicted_tokens_seconds Average generation throughput in tokens/s\n"
        "# TYPE llamacpp:predicted_tokens_seconds gauge\n"
        "llamacpp:predicted_tokens_seconds 25\n"
        "# HELP llamacpp:requests_processing Number of requests processing\n"
        "# TYPE llamacpp:requests_processing gauge\n"
        "llamacpp:requests_processing 3\n"
        "# HELP llamacpp:requests_deferred Number of requests deferred\n"
        "# TYPE llamacpp:requests_deferred gauge\n"
        "llamacpp:requests_deferred 4\n"
        "# HELP llamacpp:n_busy_slots_per_decode Average number of busy slots per llama_decode() call\n"
        "# TYPE llamacpp:n_busy_slots_per_decode gauge\n"
        "llamacpp:n_busy_slots_per_decode 1.5\n";
    buf b = {0};
    telemetry_append_metrics(&b, &snap);
    TEST_ASSERT(!strcmp(b.ptr ? b.ptr : "", expected));
    buf_free(&b);

    /* Counters of a long-running server keep every token and millisecond. */
    snap.prompt_tokens_total = 123456789;
    snap.tokens_predicted_total = 9007199254;
    snap.prompt_seconds_total = 1234567.891;
    snap.predicted_tokens_seconds = 0.1;
    telemetry_append_metrics(&b, &snap);
    TEST_ASSERT(strstr(b.ptr, "\nllamacpp:prompt_tokens_total 123456789\n") != NULL);
    TEST_ASSERT(strstr(b.ptr, "\nllamacpp:tokens_predicted_total 9007199254\n") != NULL);
    TEST_ASSERT(strstr(b.ptr, "\nllamacpp:prompt_seconds_total 1234567.891\n") != NULL);
    TEST_ASSERT(strstr(b.ptr, "\nllamacpp:predicted_tokens_seconds 0.1\n") != NULL);
    buf_free(&b);
}

static void test_telemetry_slots_json(void) {
    telemetry_slot slots[2] = {0};
    slots[0].has_snapshot = true;
    slots[0].is_processing = true;
    slots[0].has_next_token = true;
    slots[0].id = 0;
    slots[0].id_task = 5;
    slots[0].n_ctx = 4096;
    slots[0].n_prompt_tokens = 100;
    slots[0].n_prompt_tokens_processed = 40;
    slots[0].n_prompt_tokens_cache = 10;
    slots[0].n_decoded = 3;
    slots[0].n_remain = 97;
    slots[0].max_tokens = 100;
    slots[0].seed = 42;
    slots[0].top_k = 40;
    slots[0].temperature = 0.7f;
    slots[0].top_p = 0.9f;
    slots[0].min_p = 0.05f;
    slots[0].repeat_penalty = 1.1f;
    slots[0].stream = true;
    slots[1].id = 1;
    slots[1].n_ctx = 4096;
    telemetry_snapshot snap = {.slot_count = 2, .slots = slots, .idle_slots = 1};

    buf b = {0};
    telemetry_append_slots(&b, &snap);
    const char *out = b.ptr ? b.ptr : "";
    TEST_ASSERT(strstr(out, "\"id\":0") != NULL);
    TEST_ASSERT(strstr(out, "\"id_task\":5") != NULL);
    TEST_ASSERT(strstr(out, "\"n_ctx\":4096") != NULL);
    TEST_ASSERT(strstr(out, "\"is_processing\":true") != NULL);
    TEST_ASSERT(strstr(out, "\"n_prompt_tokens\":100") != NULL);
    TEST_ASSERT(strstr(out, "\"n_prompt_tokens_processed\":40") != NULL);
    TEST_ASSERT(strstr(out, "\"n_prompt_tokens_cache\":10") != NULL);
    TEST_ASSERT(strstr(out, "\"seed\":42") != NULL);
    TEST_ASSERT(strstr(out, "\"next_token\":[{") != NULL);
    TEST_ASSERT(strstr(out, "\"n_decoded\":3") != NULL);
    TEST_ASSERT(strstr(out, "{\"id\":1,\"n_ctx\":4096,\"speculative\":false,\"is_processing\":false}") != NULL);
    TEST_ASSERT(strstr(out, "\"prompt\"") == NULL);
    TEST_ASSERT(strstr(out, "\"generated\"") == NULL);

    static const char *keys[] = {
        "seed", "temperature", "dynatemp_range", "dynatemp_exponent",
        "top_k", "top_p", "min_p", "top_n_sigma", "xtc_probability",
        "xtc_threshold", "typical_p", "repeat_last_n", "repeat_penalty",
        "presence_penalty", "frequency_penalty", "dry_multiplier", "dry_base",
        "dry_allowed_length", "dry_penalty_last_n", "mirostat", "mirostat_tau",
        "mirostat_eta", "adaptive_target", "adaptive_decay", "max_tokens",
        "n_predict", "n_keep", "n_discard", "ignore_eos", "stream", "n_probs",
        "min_keep", "chat_format", "reasoning_format", "reasoning_in_content",
        "generation_prompt", "samplers", "speculative.types",
        "timings_per_token", "post_sampling_probs", "backend_sampling", "lora",
    };
    for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); i++) {
        char needle[64];
        snprintf(needle, sizeof(needle), "\"%s\":", keys[i]);
        TEST_ASSERT(strstr(out, needle) != NULL);
    }
    buf_free(&b);
}

static char *telemetry_socket_response(int sv[2], bool ok) {
    char *out = NULL;
    if (ok) {
        shutdown(sv[0], SHUT_WR);
        out = read_socket_text(sv[1]);
    }
    close(sv[0]);
    close(sv[1]);
    return out;
}

static void test_sysfs_mock_probe(void *ctx, telemetry_sysfs_info *out) {
    telemetry_sysfs_info *src = (telemetry_sysfs_info *)ctx;
    *out = *src;
}

static void test_telemetry_p36_metrics_suite(void) {
    /* 1. Sysfs parser unit checks + graceful degradation when missing */
    double mhz = 0.0;
    TEST_ASSERT(telemetry_parse_pp_dpm_sclk("0: 1000Mhz \n1: 54Mhz *\n2: 2000Mhz \n", &mhz));
    TEST_ASSERT(mhz > 53.9 && mhz < 54.1);
    TEST_ASSERT(telemetry_parse_pp_dpm_sclk("2: 2000Mhz *\n", &mhz));
    TEST_ASSERT(mhz > 1999.9 && mhz < 2000.1);
    TEST_ASSERT(!telemetry_parse_pp_dpm_sclk("0: 1000Mhz\n1: 2000Mhz\n", &mhz));
    TEST_ASSERT(!telemetry_parse_pp_dpm_sclk("", &mhz));

    int64_t val = 0;
    TEST_ASSERT(telemetry_parse_sysfs_i64("51000\n", &val) && val == 51000);
    TEST_ASSERT(telemetry_parse_sysfs_i64("500000000\n", &val) && val == 500000000);
    TEST_ASSERT(!telemetry_parse_sysfs_i64("abc\n", &val));
    TEST_ASSERT(!telemetry_parse_sysfs_i64("", &val));

    int perf = -1;
    TEST_ASSERT(telemetry_parse_cpu_governor("performance\n", &perf) && perf == 1);
    TEST_ASSERT(telemetry_parse_cpu_governor("schedutil\n", &perf) && perf == 0);
    TEST_ASSERT(!telemetry_parse_cpu_governor("   \n", &perf));

    /* 1b. DRM sysfs GTT/VRAM u64 path probe: valid, zero, negative, and missing files */
    {
        char gtt_tmp[] = "/tmp/p36-sysfs-u64-XXXXXX";
        int fd = mkstemp(gtt_tmp);
        TEST_ASSERT(fd >= 0);
        if (fd >= 0) {
            const char *txt = "15939125248\n";
            TEST_ASSERT(write(fd, txt, strlen(txt)) == (ssize_t)strlen(txt));
            close(fd);
            bool has_u64 = false;
            uint64_t u64_val = 0;
            telemetry_probe_sysfs_u64_path(gtt_tmp, &has_u64, &u64_val);
            TEST_ASSERT(has_u64 && u64_val == 15939125248ULL);

            /* Negative values are ignored cleanly */
            FILE *fp = fopen(gtt_tmp, "w");
            TEST_ASSERT(fp != NULL);
            if (fp) { fputs("-5\n", fp); fclose(fp); }
            has_u64 = false;
            u64_val = 99;
            telemetry_probe_sysfs_u64_path(gtt_tmp, &has_u64, &u64_val);
            TEST_ASSERT(!has_u64 && u64_val == 99);
            unlink(gtt_tmp);
        }
        bool has_missing = false;
        uint64_t missing_val = 0;
        telemetry_probe_sysfs_u64_path("/nonexistent/p36/mem_info_gtt_total",
                                       &has_missing, &missing_val);
        TEST_ASSERT(!has_missing);
    }

    /* 2. 1s TTL sysfs cache: does not re-read within 1s, refreshes at >= 1s */
    telemetry_sysfs_cache cache;
    memset(&cache, 0, sizeof(cache));
    pthread_mutex_init(&cache.mu, NULL);
    telemetry_sysfs_info mock_src = {
        .has_gpu_clock_mhz = true,
        .gpu_clock_mhz = 500.0,
        .has_gpu_temp_celsius = true,
        .gpu_temp_celsius = 51.0,
        .has_cpu_governor_perf = true,
        .cpu_governor_performance = 0,
        .has_gpu_gtt_total_bytes = true,
        .gpu_gtt_total_bytes = 15939125248ULL,
        .has_gpu_gtt_used_bytes = true,
        .gpu_gtt_used_bytes = 11743232ULL,
        .has_gpu_vram_total_bytes = true,
        .gpu_vram_total_bytes = 536870912ULL,
        .has_gpu_vram_used_bytes = true,
        .gpu_vram_used_bytes = 5410816ULL,
    };
    telemetry_sysfs_info got = {0};
    telemetry_sysfs_get(&cache, 100.0, test_sysfs_mock_probe, &mock_src, &got);
    TEST_ASSERT(cache.refresh_count == 1);
    TEST_ASSERT(got.has_gpu_clock_mhz && got.gpu_clock_mhz == 500.0);

    mock_src.gpu_clock_mhz = 2000.0;
    mock_src.cpu_governor_performance = 1;
    mock_src.gpu_gtt_used_bytes = 20971520ULL;
    mock_src.gpu_vram_used_bytes = 8388608ULL;
    telemetry_sysfs_get(&cache, 100.5, test_sysfs_mock_probe, &mock_src, &got);
    TEST_ASSERT(cache.refresh_count == 1);
    TEST_ASSERT(got.gpu_clock_mhz == 500.0);
    TEST_ASSERT(got.cpu_governor_performance == 0);
    TEST_ASSERT(got.gpu_gtt_used_bytes == 11743232ULL);
    TEST_ASSERT(got.gpu_vram_used_bytes == 5410816ULL);

    telemetry_sysfs_get(&cache, 100.999, test_sysfs_mock_probe, &mock_src, &got);
    TEST_ASSERT(cache.refresh_count == 1);
    TEST_ASSERT(got.gpu_clock_mhz == 500.0);

    telemetry_sysfs_get(&cache, 101.0, test_sysfs_mock_probe, &mock_src, &got);
    TEST_ASSERT(cache.refresh_count == 2);
    TEST_ASSERT(got.gpu_clock_mhz == 2000.0);
    TEST_ASSERT(got.cpu_governor_performance == 1);
    TEST_ASSERT(got.gpu_gtt_used_bytes == 20971520ULL);
    TEST_ASSERT(got.gpu_vram_used_bytes == 8388608ULL);
    pthread_mutex_destroy(&cache.mu);

    /* 3. Silent omission when /proc/meminfo or sysfs unavailable, plus emission when present */
    telemetry_snapshot empty_p36 = {
        .include_p36 = true,
    };
    buf b = {0};
    telemetry_append_metrics(&b, &empty_p36);
    TEST_ASSERT(strstr(b.ptr, "llamacpp:prompt_tokens_total 0") != NULL);
    TEST_ASSERT(strstr(b.ptr, "p36:host_mem_total_bytes") == NULL);
    TEST_ASSERT(strstr(b.ptr, "p36:host_mem_available_bytes") == NULL);
    TEST_ASSERT(strstr(b.ptr, "p36:host_swap_free_bytes") == NULL);
    TEST_ASSERT(strstr(b.ptr, "p36:gpu_clock_mhz") == NULL);
    TEST_ASSERT(strstr(b.ptr, "p36:gpu_temp_celsius") == NULL);
    TEST_ASSERT(strstr(b.ptr, "p36:cpu_governor_performance") == NULL);
    TEST_ASSERT(strstr(b.ptr, "p36:gpu_gtt_total_bytes") == NULL);
    TEST_ASSERT(strstr(b.ptr, "p36:gpu_gtt_used_bytes") == NULL);
    TEST_ASSERT(strstr(b.ptr, "p36:gpu_vram_total_bytes") == NULL);
    TEST_ASSERT(strstr(b.ptr, "p36:gpu_vram_used_bytes") == NULL);
    TEST_ASSERT(strstr(b.ptr, "p36:kv_disk_hits_total 0") != NULL);
    buf_free(&b);

    telemetry_snapshot full_p36 = {
        .include_p36 = true,
        .mem_info = {
            .has_mem_total = true, .mem_total_bytes = 34359738368ULL,
            .has_mem_available = true, .mem_available_bytes = 17179869184ULL,
            .has_swap_free = true, .swap_free_bytes = 4294967296ULL,
        },
        .sysfs = got,
    };
    telemetry_append_metrics(&b, &full_p36);
    TEST_ASSERT(strstr(b.ptr, "p36:host_mem_total_bytes 34359738368\n") != NULL);
    TEST_ASSERT(strstr(b.ptr, "p36:host_mem_available_bytes 17179869184\n") != NULL);
    TEST_ASSERT(strstr(b.ptr, "p36:host_swap_free_bytes 4294967296\n") != NULL);
    TEST_ASSERT(strstr(b.ptr, "p36:gpu_clock_mhz 2000\n") != NULL);
    TEST_ASSERT(strstr(b.ptr, "p36:gpu_temp_celsius 51\n") != NULL);
    TEST_ASSERT(strstr(b.ptr, "p36:cpu_governor_performance 1\n") != NULL);
    TEST_ASSERT(strstr(b.ptr, "# TYPE p36:gpu_gtt_total_bytes gauge\np36:gpu_gtt_total_bytes 15939125248\n") != NULL);
    TEST_ASSERT(strstr(b.ptr, "# TYPE p36:gpu_gtt_used_bytes gauge\np36:gpu_gtt_used_bytes 20971520\n") != NULL);
    TEST_ASSERT(strstr(b.ptr, "# TYPE p36:gpu_vram_total_bytes gauge\np36:gpu_vram_total_bytes 536870912\n") != NULL);
    TEST_ASSERT(strstr(b.ptr, "# TYPE p36:gpu_vram_used_bytes gauge\np36:gpu_vram_used_bytes 8388608\n") != NULL);
    buf_free(&b);

    /* 4. KV disk counters (hit/miss/store/eviction) via real kv_cache_open eviction */
    uint64_t h0 = 0, m0 = 0, st0 = 0, ev0 = 0;
    uint64_t h1 = 0, m1 = 0, st1 = 0, ev1 = 0;
    kv_disk_stats_get(&h0, &m0, &st0, &ev0);
    {
        char dir[] = "/tmp/p36-kvmetrics-XXXXXX";
        if (!mkdtemp(dir)) { TEST_ASSERT(false); return; }
        const char *sha1 = "1111111111111111111111111111111111111111";
        const char *sha2 = "2222222222222222222222222222222222222222";
        char p1[256], p2[256];
        snprintf(p1, sizeof(p1), "%s/%s.kv", dir, sha1);
        snprintf(p2, sizeof(p2), "%s/%s.kv", dir, sha2);
        const char *files[2] = {p1, p2};
        uint8_t *big = xmalloc(600u * 1024u);
        memset(big, 0, 600u * 1024u);
        for (int i = 0; i < 2; i++) {
            uint8_t hdr[KV_CACHE_FIXED_HEADER];
            kv_fill_header(hdr, 4, KV_REASON_COLD, 0, (uint32_t)(100 + i),
                           0, 4096, 1000 + (uint64_t)i, 1000 + (uint64_t)i,
                           600u * 1024u);
            uint8_t tb[4];
            le_put32(tb, 0);
            FILE *fp = fopen(files[i], "wb");
            TEST_ASSERT(fp != NULL);
            if (fp) {
                fwrite(hdr, 1, sizeof(hdr), fp);
                fwrite(tb, 1, sizeof(tb), fp);
                fwrite(big, 1, 600u * 1024u, fp);
                fclose(fp);
            }
        }
        free(big);
        kv_disk_cache kc;
        TEST_ASSERT(kv_cache_open(&kc, dir, 1, false, kv_cache_default_options()));
        kv_disk_stats_get(&h1, &m1, &st1, &ev1);
        TEST_ASSERT(ev1 - ev0 == 1);
        kv_cache_close(&kc);
        unlink(p1);
        unlink(p2);
        rmdir(dir);
    }
    kv_disk_stats_note_hit();
    kv_disk_stats_note_miss();
    kv_disk_stats_note_store();
    kv_disk_stats_get(&h1, &m1, &st1, &ev1);
    TEST_ASSERT(h1 - h0 == 1);
    TEST_ASSERT(m1 - m0 == 1);
    TEST_ASSERT(st1 - st0 == 1);
    TEST_ASSERT(ev1 - ev0 == 1);

    /* 5. Live /metrics route with host mem, KV counters, TTFT & ITL histograms */
    server s;
    memset(&s, 0, sizeof(s));
    pthread_mutex_init(&s.mu, NULL);
    pthread_mutex_init(&s.inference_mu, NULL);
    s.slot_count = 1;
    s.slots = xmalloc(sizeof(*s.slots));
    memset(s.slots, 0, sizeof(*s.slots));
    s.telemetry = telemetry_create(1);
    s.telemetry_enabled = true;
    s.engine = (p36_engine *)0x1;

    telemetry_observe_ttft(&s, 0.02);
    telemetry_observe_ttft(&s, 0.25);
    telemetry_observe_ttft(&s, 1.5);
    telemetry_observe_ttft(&s, 120.0);

    telemetry_observe_itl(&s, 0.003);
    telemetry_observe_itl(&s, 0.015);
    telemetry_observe_itl(&s, 2.0);

    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    char *out = telemetry_socket_response(sv, send_metrics(&s, sv[0]));
    TEST_ASSERT(out != NULL);

    /* Existing llamacpp: metrics intact */
    TEST_ASSERT(strstr(out, "llamacpp:prompt_tokens_total 0\n") != NULL);
    TEST_ASSERT(strstr(out, "llamacpp:n_busy_slots_per_decode 0\n") != NULL);

    /* Host memory gauges when /proc/meminfo is readable */
    p36_mem_info mi;
    if (p36_mem_read_proc(&mi)) {
        if (mi.has_mem_total)
            TEST_ASSERT(strstr(out, "p36:host_mem_total_bytes ") != NULL);
        if (mi.has_mem_available)
            TEST_ASSERT(strstr(out, "p36:host_mem_available_bytes ") != NULL);
        if (mi.has_swap_free)
            TEST_ASSERT(strstr(out, "p36:host_swap_free_bytes ") != NULL);
    }

    /* DRM GTT/VRAM gauges when /sys/class/drm exposes them */
    {
        telemetry_sysfs_info probe = {0};
        telemetry_probe_drm_sysfs(&probe);
        if (probe.has_gpu_gtt_total_bytes)
            TEST_ASSERT(strstr(out, "p36:gpu_gtt_total_bytes ") != NULL);
        if (probe.has_gpu_gtt_used_bytes)
            TEST_ASSERT(strstr(out, "p36:gpu_gtt_used_bytes ") != NULL);
        if (probe.has_gpu_vram_total_bytes)
            TEST_ASSERT(strstr(out, "p36:gpu_vram_total_bytes ") != NULL);
        if (probe.has_gpu_vram_used_bytes)
            TEST_ASSERT(strstr(out, "p36:gpu_vram_used_bytes ") != NULL);
    }

    /* KV counters rendered */
    char kv_line[96];
    snprintf(kv_line, sizeof(kv_line), "p36:kv_disk_hits_total %llu\n", (unsigned long long)h1);
    TEST_ASSERT(strstr(out, kv_line) != NULL);
    snprintf(kv_line, sizeof(kv_line), "p36:kv_disk_misses_total %llu\n", (unsigned long long)m1);
    TEST_ASSERT(strstr(out, kv_line) != NULL);
    snprintf(kv_line, sizeof(kv_line), "p36:kv_disk_stores_total %llu\n", (unsigned long long)st1);
    TEST_ASSERT(strstr(out, kv_line) != NULL);
    snprintf(kv_line, sizeof(kv_line), "p36:kv_disk_evictions_total %llu\n", (unsigned long long)ev1);
    TEST_ASSERT(strstr(out, kv_line) != NULL);

    /* TTFT histogram buckets, cumulative monotonicity, +Inf, _sum, _count */
    TEST_ASSERT(strstr(out, "# TYPE p36:ttft_seconds histogram\n") != NULL);
    TEST_ASSERT(strstr(out, "p36:ttft_seconds_bucket{le=\"0.05\"} 1\n") != NULL);
    TEST_ASSERT(strstr(out, "p36:ttft_seconds_bucket{le=\"0.1\"} 1\n") != NULL);
    TEST_ASSERT(strstr(out, "p36:ttft_seconds_bucket{le=\"0.25\"} 2\n") != NULL);
    TEST_ASSERT(strstr(out, "p36:ttft_seconds_bucket{le=\"2.5\"} 3\n") != NULL);
    TEST_ASSERT(strstr(out, "p36:ttft_seconds_bucket{le=\"60\"} 3\n") != NULL);
    TEST_ASSERT(strstr(out, "p36:ttft_seconds_bucket{le=\"+Inf\"} 4\n") != NULL);
    TEST_ASSERT(strstr(out, "p36:ttft_seconds_sum 121.77\n") != NULL);
    TEST_ASSERT(strstr(out, "p36:ttft_seconds_count 4\n") != NULL);

    /* ITL histogram buckets, cumulative monotonicity, +Inf, _sum, _count */
    TEST_ASSERT(strstr(out, "# TYPE p36:itl_seconds histogram\n") != NULL);
    TEST_ASSERT(strstr(out, "p36:itl_seconds_bucket{le=\"0.004\"} 1\n") != NULL);
    TEST_ASSERT(strstr(out, "p36:itl_seconds_bucket{le=\"0.02\"} 2\n") != NULL);
    TEST_ASSERT(strstr(out, "p36:itl_seconds_bucket{le=\"1\"} 2\n") != NULL);
    TEST_ASSERT(strstr(out, "p36:itl_seconds_bucket{le=\"+Inf\"} 3\n") != NULL);
    TEST_ASSERT(strstr(out, "p36:itl_seconds_sum 2.018\n") != NULL);
    TEST_ASSERT(strstr(out, "p36:itl_seconds_count 3\n") != NULL);

    /* Verify cumulative monotonicity across all TTFT and ITL buckets */
    {
        const char *prefixes[2] = {
            "p36:ttft_seconds_bucket{le=\"",
            "p36:itl_seconds_bucket{le=\"",
        };
        for (int hi = 0; hi < 2; hi++) {
            const char *cur = out;
            uint64_t prev_b = 0;
            int n_seen = 0;
            bool saw_inf = false;
            while ((cur = strstr(cur, prefixes[hi])) != NULL) {
                const char *q1 = cur + strlen(prefixes[hi]);
                const char *q2 = strchr(q1, '"');
                TEST_ASSERT(q2 != NULL);
                if (!q2) break;
                if ((size_t)(q2 - q1) == 4 && memcmp(q1, "+Inf", 4) == 0) saw_inf = true;
                const char *sp = strstr(q2, "} ");
                TEST_ASSERT(sp != NULL);
                if (!sp) break;
                uint64_t bv = strtoull(sp + 2, NULL, 10);
                TEST_ASSERT(bv >= prev_b);
                prev_b = bv;
                n_seen++;
                cur = sp + 2;
            }
            TEST_ASSERT(saw_inf && n_seen == (hi == 0 ? 11 : 10));
        }
    }

    free(out);
    telemetry_free(s.telemetry);
    free(s.slots);
    pthread_mutex_destroy(&s.inference_mu);
    pthread_mutex_destroy(&s.mu);
}

static int test_mock_vocab_size(p36_engine *e) {
    (void)e;
    return 100;
}

static void test_mock_chat_begin(p36_engine *e, p36_tokens *out) {
    (void)e;
    p36_tokens_push(out, 1);
}

static void test_mock_tokenize_text(p36_engine *e, const char *text, p36_tokens *out) {
    (void)e;
    if (!text || !text[0]) return;
    p36_tokens_push(out, 10);
    if (strlen(text) > 2) p36_tokens_push(out, 11);
}

static void test_mock_tokenize_rendered(p36_engine *e, const char *text, p36_tokens *out) {
    (void)e;
    if (!text) return;
    if (strstr(text, "<|im_start|>")) p36_tokens_push(out, 99);
    else if (text[0]) p36_tokens_push(out, 10);
}

static char *test_mock_token_text(p36_engine *e, int token, size_t *len) {
    (void)e;
    if (token == 10) {
        const char *s = "hi\n\"x\"\\";
        if (len) *len = strlen(s);
        return xstrdup(s);
    }
    if (token == 11) {
        char *s = xmalloc(3);
        s[0] = '\t';
        s[1] = '\0';
        s[2] = '\x01';
        if (len) *len = 2;
        return s;
    }
    if (token == 12) {
        char *s = xmalloc(3);
        s[0] = 'a';
        s[1] = '\0';
        s[2] = 'b';
        if (len) *len = 3;
        return s;
    }
    if (token == 99) {
        const char *s = "<|im_start|>";
        if (len) *len = strlen(s);
        return xstrdup(s);
    }
    if (len) *len = 0;
    return xstrdup("");
}

static const server_tok_ops test_mock_tok_ops = {
    .vocab_size = test_mock_vocab_size,
    .chat_begin = test_mock_chat_begin,
    .tokenize_text = test_mock_tokenize_text,
    .tokenize_rendered = test_mock_tokenize_rendered,
    .token_text = test_mock_token_text,
};

static char *test_run_tok_endpoint(int (*fn)(p36_engine *, const server_tok_ops *,
                                             int, const http_request *),
                                   p36_engine *e, const char *body) {
    int sv[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return xstrdup("");
    http_request hr = {0};
    hr.body = body ? xstrdup(body) : NULL;
    hr.body_len = body ? strlen(body) : 0;
    TEST_ASSERT(fn(e, &test_mock_tok_ops, sv[0], &hr));
    http_request_free(&hr);
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    close(sv[0]);
    close(sv[1]);
    return out;
}

static int test_call_tokenize(p36_engine *e, const server_tok_ops *ops,
                              int fd, const http_request *hr) {
    return handle_tokenize_ex(e, ops, fd, hr) ? 1 : 0;
}

static int test_call_detokenize(p36_engine *e, const server_tok_ops *ops,
                                int fd, const http_request *hr) {
    return handle_detokenize_ex(e, ops, fd, hr) ? 1 : 0;
}

static void test_tokenize_detokenize_apply_template_endpoints(void) {
    char *content = NULL;
    bool add_special = false, parse_special = false, with_pieces = false;
    int status = 0;
    char err[160];

    /* 1. /tokenize request parsing & validation */
    const char *tok_ok = "{\"content\":\"hello\",\"model\":\"ignored\"}";
    TEST_ASSERT(parse_tokenize_request(tok_ok, strlen(tok_ok), &content,
                                       &add_special, &parse_special,
                                       &with_pieces, &status, err, sizeof(err)));
    TEST_ASSERT(content && !strcmp(content, "hello"));
    TEST_ASSERT(!add_special && !parse_special && !with_pieces);
    free(content);

    const char *tok_bad[] = {
        "{}",
        "[]",
        "{\"content\":123}",
        "{\"content\":null}",
        "{\"content\":\"a\",\"add_special\":\"true\"}",
        "{\"content\":\"a\",\"parse_special\":1}",
        "{\"content\":\"a\",\"with_pieces\":[]}",
        "{\"content\":\"a\",}",
        "{\"content\":\"a\"} extra",
    };
    for (size_t i = 0; i < sizeof(tok_bad) / sizeof(tok_bad[0]); i++) {
        TEST_ASSERT(!parse_tokenize_request(tok_bad[i], strlen(tok_bad[i]),
                                            &content, &add_special, &parse_special,
                                            &with_pieces, &status, err, sizeof(err)));
        TEST_ASSERT(status == 400);
        TEST_ASSERT(content == NULL);
    }

    /* Exact 1 MiB content allowed; 1 MiB + 1 rejected with HTTP 413 */
    size_t one_mib = P36_TOKENIZE_MAX_CONTENT;
    buf big = {0};
    buf_puts(&big, "{\"content\":\"");
    for (size_t i = 0; i < one_mib; i++) buf_putc(&big, 'a');
    buf_puts(&big, "\"}");
    TEST_ASSERT(parse_tokenize_request(big.ptr, big.len, &content,
                                       &add_special, &parse_special,
                                       &with_pieces, &status, err, sizeof(err)));
    TEST_ASSERT(content && strlen(content) == one_mib);
    free(content);
    buf_free(&big);

    buf too_big = {0};
    buf_puts(&too_big, "{\"content\":\"");
    for (size_t i = 0; i < one_mib + 1; i++) buf_putc(&too_big, 'a');
    buf_puts(&too_big, "\"}");
    TEST_ASSERT(!parse_tokenize_request(too_big.ptr, too_big.len, &content,
                                        &add_special, &parse_special,
                                        &with_pieces, &status, err, sizeof(err)));
    TEST_ASSERT(status == 413);
    buf_free(&too_big);

    TEST_ASSERT(!parse_tokenize_request("{}", P36_TOKENIZE_MAX_BODY + 1, &content,
                                        &add_special, &parse_special,
                                        &with_pieces, &status, err, sizeof(err)));
    TEST_ASSERT(status == 413);

    /* 2. /tokenize HTTP responses & JSON escaping */
    p36_engine *fake_eng = (p36_engine *)0x1;
    char *out = test_run_tok_endpoint(test_call_tokenize, fake_eng,
                                      "{\"content\":\"hi\"}");
    TEST_ASSERT(strstr(out, "HTTP/1.1 200 OK") != NULL);
    TEST_ASSERT(strstr(out, "{\"tokens\":[10]}") != NULL);
    free(out);

    out = test_run_tok_endpoint(test_call_tokenize, fake_eng,
                                "{\"content\":\"<|im_start|>\",\"add_special\":true,"
                                "\"parse_special\":true,\"with_pieces\":true}");
    TEST_ASSERT(strstr(out, "HTTP/1.1 200 OK") != NULL);
    TEST_ASSERT(strstr(out, "{\"id\":1,\"piece\":\"\"}") != NULL);
    TEST_ASSERT(strstr(out, "{\"id\":99,\"piece\":\"<|im_start|>\"}") != NULL);
    free(out);

    out = test_run_tok_endpoint(test_call_tokenize, fake_eng,
                                "{\"content\":\"abcd\",\"with_pieces\":true}");
    TEST_ASSERT(strstr(out, "HTTP/1.1 200 OK") != NULL);
    TEST_ASSERT(strstr(out, "\"piece\":\"hi\\n\\\"x\\\"\\\\\"") != NULL);
    TEST_ASSERT(strstr(out, "\"piece\":\"\\t\\u0000\"") != NULL);
    free(out);

    out = test_run_tok_endpoint(test_call_tokenize, fake_eng, "{}");
    TEST_ASSERT(strstr(out, "HTTP/1.1 400 Bad Request") != NULL);
    free(out);

    /* 3. /detokenize validation & responses */
    p36_tokens toks = {0};
    TEST_ASSERT(parse_detokenize_request("{\"tokens\":[]}", 13, 100, &toks,
                                         &status, err, sizeof(err)));
    TEST_ASSERT(toks.len == 0);
    p36_tokens_free(&toks);

    const char *detok_bad[] = {
        "{}",
        "{\"tokens\":\"12\"}",
        "{\"tokens\":null}",
        "{\"tokens\":[\"1\"]}",
        "{\"tokens\":[1.5]}",
        "{\"tokens\":[true]}",
        "{\"tokens\":[null]}",
        "{\"tokens\":[999999999999]}",
        "{\"tokens\":[1,-1]}",
        "{\"tokens\":[100]}",
        "{\"tokens\":[1,]}",
        "{\"tokens\":[1]} trailing",
    };
    for (size_t i = 0; i < sizeof(detok_bad) / sizeof(detok_bad[0]); i++) {
        TEST_ASSERT(!parse_detokenize_request(detok_bad[i], strlen(detok_bad[i]),
                                              100, &toks, &status, err, sizeof(err)));
        TEST_ASSERT(status == 400);
        TEST_ASSERT(toks.len == 0);
    }

    /* Detokenize array cap > 131072 */
    buf many = {0};
    buf_puts(&many, "{\"tokens\":[");
    for (int i = 0; i <= P36_DETOKENIZE_MAX_TOKENS; i++) {
        if (i) buf_putc(&many, ',');
        buf_putc(&many, '1');
    }
    buf_puts(&many, "]}");
    TEST_ASSERT(!parse_detokenize_request(many.ptr, many.len, 100, &toks,
                                          &status, err, sizeof(err)));
    TEST_ASSERT(status == 400);
    buf_free(&many);

    TEST_ASSERT(!parse_detokenize_request("{}", P36_DETOKENIZE_MAX_BODY + 1, 100,
                                          &toks, &status, err, sizeof(err)));
    TEST_ASSERT(status == 413);

    out = test_run_tok_endpoint(test_call_detokenize, fake_eng, "{\"tokens\":[]}");
    TEST_ASSERT(strstr(out, "HTTP/1.1 200 OK") != NULL);
    TEST_ASSERT(strstr(out, "{\"content\":\"\"}") != NULL);
    free(out);

    out = test_run_tok_endpoint(test_call_detokenize, fake_eng, "{\"tokens\":[10,12]}");
    TEST_ASSERT(strstr(out, "HTTP/1.1 200 OK") != NULL);
    TEST_ASSERT(strstr(out, "{\"content\":\"hi\\n\\\"x\\\"\\\\a\\u0000b\"}") != NULL);
    free(out);

    out = test_run_tok_endpoint(test_call_detokenize, fake_eng, "{\"tokens\":[-5]}");
    TEST_ASSERT(strstr(out, "HTTP/1.1 400 Bad Request") != NULL);
    free(out);

    /* 4. /apply-template reuse, validation, and /v1/chat/completions parity */
    {
        server s0;
        memset(&s0, 0, sizeof(s0));
        int sv[2] = {-1, -1};
        http_request hr = {0};
        hr.body = xstrdup("{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
        hr.body_len = strlen(hr.body);

        /* NULL s->engine returns 503 for all 3 route handlers */
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        out = telemetry_socket_response(sv, handle_tokenize(&s0, sv[0], &hr));
        TEST_ASSERT(strstr(out, "HTTP/1.1 503") != NULL);
        free(out);

        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        out = telemetry_socket_response(sv, handle_detokenize(&s0, sv[0], &hr));
        TEST_ASSERT(strstr(out, "HTTP/1.1 503") != NULL);
        free(out);

        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        out = telemetry_socket_response(sv, handle_apply_template(&s0, sv[0], &hr));
        TEST_ASSERT(strstr(out, "HTTP/1.1 503") != NULL);
        free(out);
        http_request_free(&hr);

        /* /apply-template validation errors */
        const char *at_bad[] = {
            "{}",
            "{\"messages\":\"not-array\"}",
            "{\"messages\":[],\"add_generation_prompt\":\"true\"}",
            "{\"messages\":[],\"tools\":\"not-array\"}",
            "{\"messages\":[],\"chat_template_kwargs\":123}",
            "{\"messages\":[]} trailing",
        };
        for (size_t i = 0; i < sizeof(at_bad) / sizeof(at_bad[0]); i++) {
            TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
            hr.body = xstrdup(at_bad[i]);
            hr.body_len = strlen(hr.body);
            out = telemetry_socket_response(sv, handle_apply_template_ex(NULL, &s0, sv[0], &hr));
            TEST_ASSERT(strstr(out, "HTTP/1.1 400 Bad Request") != NULL);
            free(out);
            http_request_free(&hr);
        }

        /* Exact parity with /v1/chat/completions across tools, chat_template_kwargs, thinking */
        const char *parity_cases[] = {
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hello \\\"world\\\"\\nline2\"}]}",
            "{\"messages\":[{\"role\":\"system\",\"content\":\"Be concise.\"},"
                "{\"role\":\"user\",\"content\":\"run\"}],"
                "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"read\","
                "\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}}}],"
                "\"chat_template_kwargs\":{\"enable_thinking\":false}}",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"think less\"}],"
                "\"thinking\":{\"type\":\"disabled\"}}",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"low\"}],"
                "\"reasoning_effort\":\"low\",\"think\":true}",
        };
        for (size_t i = 0; i < sizeof(parity_cases) / sizeof(parity_cases[0]); i++) {
            request chat_req;
            TEST_ASSERT(parse_chat_request(NULL, &s0, parity_cases[i], 1024, 0,
                                           &chat_req, err, sizeof(err)));

            TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
            hr.body = xstrdup(parity_cases[i]);
            hr.body_len = strlen(hr.body);
            out = telemetry_socket_response(sv, handle_apply_template_ex(NULL, &s0, sv[0], &hr));
            TEST_ASSERT(strstr(out, "HTTP/1.1 200 OK") != NULL);

            buf expected = {0};
            buf_puts(&expected, "{\"prompt\":");
            json_escape(&expected, chat_req.prompt_text);
            buf_puts(&expected, "}\n");
            TEST_ASSERT(strstr(out, expected.ptr) != NULL);

            buf_free(&expected);
            free(out);
            http_request_free(&hr);
            request_free(&chat_req);
        }

        /* add_generation_prompt: false omits assistant generation prefix */
        const char *no_gen =
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],"
            "\"add_generation_prompt\":false}";
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        hr.body = xstrdup(no_gen);
        hr.body_len = strlen(hr.body);
        out = telemetry_socket_response(sv, handle_apply_template_ex(NULL, &s0, sv[0], &hr));
        TEST_ASSERT(strstr(out, "HTTP/1.1 200 OK") != NULL);
        TEST_ASSERT(strstr(out, "{\"prompt\":\"<|im_start|>user\\nhi<|im_end|>\\n\"}") != NULL);
        free(out);
        http_request_free(&hr);

        /* Jinja, Qwen4, and KAT-Coder honor add_generation_prompt=false */
        chat_msgs jmsgs = {0};
        chat_msgs_push(&jmsgs, (chat_msg){.role = xstrdup("user"), .content = xstrdup("hi")});
        request jr = {.think_mode = P36_THINK_HIGH, .preserve_thinking = true};
        jr.chat_template =
            "{% for m in messages %}{{ m.role }}:{{ m.content }};{% endfor %}"
            "{% if add_generation_prompt %}GEN{% endif %}";
        char *j_on = render_request_chat_prompt_text_ex(&jr, &jmsgs, NULL, true, err, sizeof(err));
        char *j_off = render_request_chat_prompt_text_ex(&jr, &jmsgs, NULL, false, err, sizeof(err));
        TEST_ASSERT(j_on && !strcmp(j_on, "user:hi;GEN"));
        TEST_ASSERT(j_off && !strcmp(j_off, "user:hi;"));
        free(j_on);
        free(j_off);
        jinja_conv_free(&jr.tmpl_conv);

        request q4r = {.qwen4 = true, .think_mode = P36_THINK_HIGH, .preserve_thinking = true};
        char *q4_off = render_request_chat_prompt_text_ex(&q4r, &jmsgs, NULL, false, err, sizeof(err));
        TEST_ASSERT(q4_off && !strcmp(q4_off,
            "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
            "<|im_start|>user\nhi<|im_end|>\n"));
        free(q4_off);

        request katr = {.kat_coder = true, .think_mode = P36_THINK_NONE, .preserve_thinking = true};
        char *kat_off = render_request_chat_prompt_text_ex(&katr, &jmsgs, NULL, false, err, sizeof(err));
        TEST_ASSERT(kat_off && !strcmp(kat_off, "<|im_start|>user\nhi<|im_end|>\n"));
        free(kat_off);
        chat_msgs_free(&jmsgs);
    }

    /* 5. Auth + CORS enforcement through client_main for new routes */
    {
        int old_n = g_n_api_keys;
        char *old_k0 = g_api_keys[0];
        bool old_cors = g_enable_cors;
        int old_cors_n = g_n_cors_origins;

        g_api_keys[0] = "toksecret";
        g_n_api_keys = 1;
        g_enable_cors = true;
        g_n_cors_origins = 0;

        server s_auth;
        memset(&s_auth, 0, sizeof(s_auth));
        pthread_mutex_init(&s_auth.mu, NULL);
        pthread_cond_init(&s_auth.clients_cv, NULL);

        int sv[2] = {-1, -1};
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        static const char unauth_req[] =
            "POST /tokenize HTTP/1.1\r\nHost: x\r\nContent-Length: 16\r\n\r\n{\"content\":\"hi\"}";
        TEST_ASSERT(send_all(sv[1], unauth_req, sizeof(unauth_req) - 1));
        client_arg *ca = xmalloc(sizeof(*ca));
        ca->srv = &s_auth;
        ca->fd = sv[0];
        s_auth.clients = 1;
        client_main(ca);
        char *resp = read_socket_text(sv[1]);
        TEST_ASSERT(strstr(resp, "HTTP/1.1 401") != NULL);
        TEST_ASSERT(strstr(resp, "Access-Control-Allow-Origin: *") != NULL);
        free(resp);
        close(sv[1]);

        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        static const char auth_req[] =
            "POST /apply-template HTTP/1.1\r\nHost: x\r\n"
            "Authorization: Bearer toksecret\r\n"
            "Content-Length: 15\r\n\r\n{\"messages\":[]}";
        TEST_ASSERT(send_all(sv[1], auth_req, sizeof(auth_req) - 1));
        ca = xmalloc(sizeof(*ca));
        ca->srv = &s_auth;
        ca->fd = sv[0];
        s_auth.clients = 1;
        client_main(ca);
        resp = read_socket_text(sv[1]);
        TEST_ASSERT(strstr(resp, "HTTP/1.1 503") != NULL);
        TEST_ASSERT(strstr(resp, "Access-Control-Allow-Origin: *") != NULL);
        free(resp);
        close(sv[1]);

        pthread_cond_destroy(&s_auth.clients_cv);
        pthread_mutex_destroy(&s_auth.mu);

        g_api_keys[0] = old_k0;
        g_n_api_keys = old_n;
        g_enable_cors = old_cors;
        g_n_cors_origins = old_cors_n;
    }
}

static void test_hud_routes_and_assets(void) {
    /* 1. Static XSS/CSP/auth hygiene checks on embedded HUD assets */
    TEST_ASSERT(strstr(P36_HUD_CSP, "'unsafe-inline'") == NULL);
    TEST_ASSERT(strstr(P36_HUD_CSP, "'unsafe-eval'") == NULL);
    TEST_ASSERT(strstr(P36_HUD_CSP, "script-src 'self'") != NULL);
    TEST_ASSERT(strstr(P36_HUD_CSP, "style-src 'self'") != NULL);
    TEST_ASSERT(strstr(P36_HUD_CSP, "img-src 'none'") != NULL);
    TEST_ASSERT(strstr(P36_HUD_CSP, "frame-ancestors 'none'") != NULL);

    TEST_ASSERT(strstr(P36_HUD_HTML, "<style") == NULL);
    TEST_ASSERT(strstr(P36_HUD_HTML, "http://") == NULL);
    TEST_ASSERT(strstr(P36_HUD_HTML, "https://") == NULL);
    TEST_ASSERT(strstr(P36_HUD_HTML, "type=\"password\"") != NULL);

    static const char *const js_forbidden[] = {
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "localStorage",
        "sessionStorage",
        "eval(",
    };
    for (size_t i = 0; i < sizeof(js_forbidden) / sizeof(js_forbidden[0]); i++) {
        TEST_ASSERT(strstr(P36_HUD_JS, js_forbidden[i]) == NULL);
    }
    TEST_ASSERT(strstr(P36_HUD_JS, "createElement") != NULL);
    TEST_ASSERT(strstr(P36_HUD_JS, "textContent") != NULL);
    TEST_ASSERT(strstr(P36_HUD_JS, "Authorization") != NULL);
    TEST_ASSERT(strstr(P36_HUD_JS, "Auth required (401)") != NULL);

    /* 2. Live HTTP route tests with --api-key enabled:
     *    /hud, /hud.css, /hud.js work unauthenticated with keep-alive + CSP;
     *    /metrics, /slots, /props still enforce 401 without key and succeed with key. */
    int old_n = g_n_api_keys;
    char *old_k0 = g_api_keys[0];
    bool old_cors = g_enable_cors;
    int old_cors_n = g_n_cors_origins;

    g_api_keys[0] = "hudsecret";
    g_n_api_keys = 1;
    g_enable_cors = false;
    g_n_cors_origins = 0;

    server s_hud;
    memset(&s_hud, 0, sizeof(s_hud));
    pthread_mutex_init(&s_hud.mu, NULL);
    pthread_mutex_init(&s_hud.inference_mu, NULL);
    pthread_cond_init(&s_hud.clients_cv, NULL);
    s_hud.slot_count = 1;
    s_hud.slots = xmalloc(sizeof(*s_hud.slots));
    memset(s_hud.slots, 0, sizeof(*s_hud.slots));
    s_hud.telemetry = telemetry_create(1);
    s_hud.telemetry_enabled = true;
    s_hud.slots_enabled = true;
    s_hud.engine = (p36_engine *)0x1;

    /* 2a. Keep-alive pipeline for /hud -> /hud.css -> /hud.js without API key */
    int sv[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    static const char hud_reqs[] =
        "GET /hud HTTP/1.1\r\nHost: x\r\n\r\n"
        "GET /hud.css HTTP/1.1\r\nHost: x\r\n\r\n"
        "GET /hud.js HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n";
    TEST_ASSERT(send_all(sv[1], hud_reqs, sizeof(hud_reqs) - 1));
    shutdown(sv[1], SHUT_WR);

    client_arg *ca = xmalloc(sizeof(*ca));
    ca->srv = &s_hud;
    ca->fd = sv[0];
    s_hud.clients = 1;
    client_main(ca);

    char *resp = read_socket_text(sv[1]);
    const char *p_html = strstr(resp, "Content-Type: text/html; charset=utf-8\r\n");
    const char *p_css = strstr(resp, "Content-Type: text/css; charset=utf-8\r\n");
    const char *p_js = strstr(resp, "Content-Type: application/javascript; charset=utf-8\r\n");
    TEST_ASSERT(p_html != NULL && p_css != NULL && p_js != NULL);
    TEST_ASSERT(p_html < p_css && p_css < p_js);
    TEST_ASSERT(strncmp(resp, "HTTP/1.1 200 OK\r\n", 17) == 0);
    TEST_ASSERT(strstr(p_html, "HTTP/1.1 200 OK\r\n") != NULL);
    TEST_ASSERT(strstr(p_css, "HTTP/1.1 200 OK\r\n") != NULL);
    TEST_ASSERT(strstr(resp, "Content-Security-Policy: " P36_HUD_CSP "\r\n") != NULL);
    TEST_ASSERT(strstr(resp, "X-Content-Type-Options: nosniff\r\n") != NULL);
    TEST_ASSERT(strstr(resp, "Referrer-Policy: no-referrer\r\n") != NULL);
    TEST_ASSERT(strstr(p_css, "Content-Security-Policy: " P36_HUD_CSP "\r\n") != NULL);
    TEST_ASSERT(strstr(p_js, "Content-Security-Policy: " P36_HUD_CSP "\r\n") != NULL);
    TEST_ASSERT(strstr(p_html, "Connection: keep-alive\r\n") != NULL);
    TEST_ASSERT(strstr(resp, "<title>p36 // live hud</title>") != NULL);
    TEST_ASSERT(strstr(resp, ".topbar") != NULL);
    TEST_ASSERT(strstr(resp, "pollOnce") != NULL);
    free(resp);
    close(sv[1]);

    /* 2b. Unauthenticated /metrics, /slots, /props MUST still return 401 */
    static const char *const protected_reqs[] = {
        "GET /metrics HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n",
        "GET /slots HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n",
        "GET /props HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n",
    };
    for (size_t i = 0; i < sizeof(protected_reqs) / sizeof(protected_reqs[0]); i++) {
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        TEST_ASSERT(send_all(sv[1], protected_reqs[i], strlen(protected_reqs[i])));
        shutdown(sv[1], SHUT_WR);
        ca = xmalloc(sizeof(*ca));
        ca->srv = &s_hud;
        ca->fd = sv[0];
        s_hud.clients = 1;
        client_main(ca);
        resp = read_socket_text(sv[1]);
        TEST_ASSERT(strstr(resp, "HTTP/1.1 401 Unauthorized") != NULL);
        free(resp);
        close(sv[1]);
    }

    /* 2c. Authenticated /metrics and /slots succeed with 200 */
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    static const char authed_reqs[] =
        "GET /metrics HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer hudsecret\r\n\r\n"
        "GET /slots HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer hudsecret\r\nConnection: close\r\n\r\n";
    TEST_ASSERT(send_all(sv[1], authed_reqs, sizeof(authed_reqs) - 1));
    shutdown(sv[1], SHUT_WR);
    ca = xmalloc(sizeof(*ca));
    ca->srv = &s_hud;
    ca->fd = sv[0];
    s_hud.clients = 1;
    client_main(ca);
    resp = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(resp, "HTTP/1.1 200 OK") != NULL);
    TEST_ASSERT(strstr(resp, "llamacpp:prompt_tokens_total") != NULL);
    TEST_ASSERT(strstr(resp, "[{\"id\":0") != NULL);
    free(resp);
    close(sv[1]);

    telemetry_free(s_hud.telemetry);
    free(s_hud.slots);
    pthread_cond_destroy(&s_hud.clients_cv);
    pthread_mutex_destroy(&s_hud.inference_mu);
    pthread_mutex_destroy(&s_hud.mu);

    g_api_keys[0] = old_k0;
    g_n_api_keys = old_n;
    g_enable_cors = old_cors;
    g_n_cors_origins = old_cors_n;
}

static void test_qpool_telemetry_and_routes(void) {
    /* 1. send_qpool: 501 when !s->qpool, 503 when s->qpool && !s->engine */
    server s;
    memset(&s, 0, sizeof(s));
    pthread_mutex_init(&s.mu, NULL);
    pthread_mutex_init(&s.inference_mu, NULL);
    s.slot_count = 2;
    s.slots = xmalloc(2 * sizeof(*s.slots));
    memset(s.slots, 0, 2 * sizeof(*s.slots));
    s.slots[0].id = 0;
    s.slots[1].id = 1;
    s.slots[0].mtp_state = MTP_STATE_ON;
    s.slots[1].mtp_state = MTP_STATE_OFF;

    int sv[2];
    char *out = NULL;
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    s.qpool = false;
    out = telemetry_socket_response(sv, send_qpool(&s, sv[0]));
    TEST_ASSERT(strstr(out, "HTTP/1.1 501") != NULL);
    TEST_ASSERT(strstr(out, "\"type\":\"not_supported_error\"") != NULL);
    free(out);

    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    s.qpool = true;
    s.engine = NULL;
    out = telemetry_socket_response(sv, send_qpool(&s, sv[0]));
    TEST_ASSERT(strstr(out, "HTTP/1.1 503") != NULL);
    free(out);

    /* 2. JSON formatters & Prometheus metrics with populated p36_pool_status */
    s.qpool_mtp_default = true;
    s.qpool_mtp_fill_always = false;
    p36_mtp_load_parse("1:d,2:0", &s.qpool_mtp_load, NULL, 0);
    s.engine_opt.backend = P36_BACKEND_VULKAN;

    p36_pool_status ps;
    memset(&ps, 0, sizeof(ps));
    ps.nw = 1;
    ps.n_layers = 48u;
    ps.cuts[0] = 20u;
    snprintf(ps.addr[0], sizeof(ps.addr[0]), "192.168.3.50:9921");
    ps.w_caps[0] = 1u | (5u << 8) | 2u | 4u | 8u | 16u;
    ps.batch_on = true;
    ps.batch_max = 4u;
    ps.inflight_ring = 2u;
    ps.reconnects = 1u;
    ps.n_single = 42u;
    ps.n_groups[2] = 10u;
    ps.prefill_chunks = 5u;
    ps.prefill_tokens = 2560u;
    ps.decode_steps = 300u;
    ps.spec_cycles = 50u;
    ps.spec_draft_tokens = 200u;
    ps.spec_accepted_tokens = 150u;
    ps.spec_full_accepts = 20u;
    ps.spec_replays = 1u;
    ps.bytes_tx = 4096u;
    ps.bytes_rx = 1024u;

    buf jb = {0};
    append_qpool_props_json(&jb, &s, &ps);
    TEST_ASSERT(jb.ptr && strstr(jb.ptr, "\"enabled\":true") != NULL);
    TEST_ASSERT(strstr(jb.ptr, "\"mtp_load\":\"1:d,2:0\"") != NULL);
    TEST_ASSERT(strstr(jb.ptr, "\"addr\":\"192.168.3.50:9921\"") != NULL);
    TEST_ASSERT(strstr(jb.ptr, "\"layers\":[20,48]") != NULL);
    TEST_ASSERT(strstr(jb.ptr, "\"mtp_draft\":5") != NULL);
    TEST_ASSERT(strstr(jb.ptr, "\"batch_mtp\":true") != NULL);
    buf_free(&jb);

    append_qpool_status_json(&jb, &s, &ps);
    TEST_ASSERT(jb.ptr && strstr(jb.ptr, "\"connected\":true") != NULL);
    TEST_ASSERT(strstr(jb.ptr, "\"singles\":42,\"batch_2\":10") != NULL);
    TEST_ASSERT(strstr(jb.ptr, "\"cycles\":50,\"drafted\":200,\"accepted\":150") != NULL);
    TEST_ASSERT(strstr(jb.ptr, "\"bytes_tx\":4096,\"bytes_rx\":1024") != NULL);
    buf_free(&jb);

    telemetry_snapshot snap;
    memset(&snap, 0, sizeof(snap));
    snap.qpool = true;
    snap.qpool_live = true;
    snap.qpool_status = ps;
    snap.include_p36 = true;
    telemetry_append_metrics(&jb, &snap);
    TEST_ASSERT(jb.ptr && strstr(jb.ptr, "p36:qpool_workers 1") != NULL);
    TEST_ASSERT(strstr(jb.ptr, "p36:qpool_connected 1") != NULL);
    TEST_ASSERT(strstr(jb.ptr, "p36:qpool_decode_single_steps_total 42") != NULL);
    TEST_ASSERT(strstr(jb.ptr, "p36:qpool_decode_batch_groups_total{rows=\"2\"} 10") != NULL);
    TEST_ASSERT(strstr(jb.ptr, "p36:qpool_spec_cycles_total 50") != NULL);
    TEST_ASSERT(strstr(jb.ptr, "p36:qpool_bytes_tx_total 4096") != NULL);
    buf_free(&jb);

    free(s.slots);
    pthread_mutex_destroy(&s.inference_mu);
    pthread_mutex_destroy(&s.mu);
}

static void test_telemetry_routes(void) {
    server s;
    memset(&s, 0, sizeof(s));
    pthread_mutex_init(&s.mu, NULL);
    pthread_mutex_init(&s.inference_mu, NULL);
    s.slot_count = 1;
    s.slots = xmalloc(sizeof(*s.slots));
    memset(s.slots, 0, sizeof(*s.slots));
    s.telemetry = telemetry_create(1);

    int sv[2];
    char *out = NULL;

    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    s.telemetry_enabled = false;
    out = telemetry_socket_response(sv, send_metrics(&s, sv[0]));
    TEST_ASSERT(strstr(out, "HTTP/1.1 501") != NULL);
    TEST_ASSERT(strstr(out, "\"type\":\"not_supported_error\"") != NULL);
    TEST_ASSERT(strstr(out, "\"code\":501") != NULL);
    free(out);

    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    s.telemetry_enabled = true;
    s.engine = NULL;
    out = telemetry_socket_response(sv, send_metrics(&s, sv[0]));
    TEST_ASSERT(strstr(out, "HTTP/1.1 503") != NULL);
    free(out);

    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    s.engine = (p36_engine *)0x1;
    out = telemetry_socket_response(sv, send_metrics(&s, sv[0]));
    TEST_ASSERT(strstr(out, "HTTP/1.1 200") != NULL);
    TEST_ASSERT(strstr(out, "Content-Type: text/plain; version=0.0.4") != NULL);
    TEST_ASSERT(strstr(out, "Process-Start-Time-Unix: ") != NULL);
    TEST_ASSERT(strstr(out, "llamacpp:prompt_tokens_total 0") != NULL);
    free(out);

    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    s.slots_enabled = true;
    out = telemetry_socket_response(sv, send_slots(&s, sv[0], false));
    TEST_ASSERT(strstr(out, "HTTP/1.1 200") != NULL);
    TEST_ASSERT(strstr(out, "Content-Type: application/json") != NULL);
    TEST_ASSERT(out[0] != '\0' && strstr(out, "[{\"id\":0") != NULL);
    free(out);

    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    s.slots_enabled = false;
    out = telemetry_socket_response(sv, send_slots(&s, sv[0], false));
    TEST_ASSERT(strstr(out, "HTTP/1.1 501") != NULL);
    TEST_ASSERT(strstr(out, "\"type\":\"not_supported_error\"") != NULL);
    free(out);

    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    s.slots_enabled = true;
    out = telemetry_socket_response(sv, send_slots(&s, sv[0], true));
    TEST_ASSERT(strstr(out, "HTTP/1.1 200") != NULL);
    free(out);

    s.telemetry->slots[0].has_snapshot = true;
    s.telemetry->slots[0].is_processing = true;
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    out = telemetry_socket_response(sv, send_slots(&s, sv[0], true));
    TEST_ASSERT(strstr(out, "HTTP/1.1 503") != NULL);
    free(out);

    telemetry_free(s.telemetry);
    free(s.slots);
    pthread_mutex_destroy(&s.inference_mu);
    pthread_mutex_destroy(&s.mu);

    test_telemetry_p36_metrics_suite();
    test_tokenize_detokenize_apply_template_endpoints();
    test_hud_routes_and_assets();
    test_qpool_telemetry_and_routes();
}

static void test_telemetry_record_and_begin(void) {
    server s;
    memset(&s, 0, sizeof(s));
    s.telemetry = telemetry_create(1);
    s.telemetry_enabled = true;
    server_slot slot;
    memset(&slot, 0, sizeof(slot));
    slot.id = 0;

    request r;
    memset(&r, 0, sizeof(r));
    r.cached_tokens = 10;
    r.prefill_s = 1.5;
    r.decode_s = 0.5;
    r.max_tokens = 50;
    r.seed = 7;
    r.top_k = 40;
    r.temperature = 0.7f;
    r.top_p = 0.9f;
    r.min_p = 0.05f;
    r.repeat_penalty = 1.1f;
    r.stream = true;

    telemetry_begin_request(&s, &slot, &r, 100, 10);
    TEST_ASSERT(s.telemetry->slots[0].has_snapshot);
    TEST_ASSERT(s.telemetry->slots[0].is_processing);
    TEST_ASSERT(s.telemetry->slots[0].n_prompt_tokens == 100);
    TEST_ASSERT(s.telemetry->slots[0].n_prompt_tokens_cache == 10);
    TEST_ASSERT(s.telemetry->slots[0].n_prompt_tokens_processed == 0);
    TEST_ASSERT(s.telemetry->slots[0].id_task == 1);
    TEST_ASSERT(s.telemetry->slots[0].seed == 7);
    TEST_ASSERT(s.telemetry->slots[0].top_k == 40);

    telemetry_record_request(&s, &slot, &r, 100, 20);
    TEST_ASSERT(s.telemetry->prompt_tokens_total == 90);
    TEST_ASSERT(s.telemetry->prompt_tokens_cached_total == 10);
    TEST_ASSERT(s.telemetry->prompt_time_us_total == 1500000);
    TEST_ASSERT(s.telemetry->predict_tokens_total == 20);
    TEST_ASSERT(s.telemetry->predict_time_us_total == 500000);
    TEST_ASSERT(s.telemetry->n_tokens_max == 120);
    TEST_ASSERT(!s.telemetry->slots[0].is_processing);
    TEST_ASSERT(s.telemetry->slots[0].n_prompt_tokens_processed == 90);
    TEST_ASSERT(s.telemetry->slots[0].n_decoded == 20);
    TEST_ASSERT(s.telemetry->slots[0].n_remain == 30);

    telemetry_begin_request(&s, &slot, &r, 100, 10);
    TEST_ASSERT(s.telemetry->slots[0].id_task == 2);
    TEST_ASSERT(s.telemetry->slots[0].n_prompt_tokens_processed == 0);
    TEST_ASSERT(s.telemetry->slots[0].n_decoded == 0);

    telemetry_free(s.telemetry);
}

static void test_telemetry_spec_stats(void) {
    uint64_t d0 = 0, a0 = 0, v0 = 0;
    uint64_t d1 = 0, a1 = 0, v1 = 0;
    p36_spec_stats_get(&d0, &a0, &v0);

    p36_spec_stats_set_enabled(true);
    p36_spec_stats_note(3, 2);
    p36_spec_stats_note(1, 0);

    p36_spec_stats_get(&d1, &a1, &v1);
    TEST_ASSERT(d1 - d0 == 4);
    TEST_ASSERT(a1 - a0 == 2);
    TEST_ASSERT(v1 - v0 == 2);

    /* The snapshot the /metrics handler renders must surface the live core
     * counters, not stale per-telemetry copies. */
    server s;
    memset(&s, 0, sizeof(s));
    pthread_mutex_init(&s.mu, NULL);
    pthread_mutex_init(&s.inference_mu, NULL);
    s.slot_count = 1;
    s.slots = xmalloc(sizeof(*s.slots));
    memset(s.slots, 0, sizeof(*s.slots));
    s.telemetry = telemetry_create(1);
    telemetry_snapshot snap;
    TEST_ASSERT(telemetry_snapshot_build(&s, &snap, false));
    TEST_ASSERT(snap.spec_draft_tokens_total == d1);
    TEST_ASSERT(snap.spec_draft_accepted_total == a1);
    TEST_ASSERT(snap.spec_draft_verif_steps_total == v1);
    telemetry_snapshot_free(&snap);
    telemetry_free(s.telemetry);
    free(s.slots);
    pthread_mutex_destroy(&s.inference_mu);
    pthread_mutex_destroy(&s.mu);
    p36_spec_stats_set_enabled(false);
}

static void test_telemetry_flags_parse(void) {
    char *default_argv[] = {"p36-server"};
    server_config c = parse_options(1, default_argv);
    TEST_ASSERT(!c.enable_metrics);
    TEST_ASSERT(c.enable_slots);

    char *metrics_argv[] = {"p36-server", "--metrics"};
    c = parse_options(2, metrics_argv);
    TEST_ASSERT(c.enable_metrics);
    TEST_ASSERT(c.enable_slots);

    char *slots_argv[] = {"p36-server", "--slots"};
    c = parse_options(2, slots_argv);
    TEST_ASSERT(!c.enable_metrics);
    TEST_ASSERT(c.enable_slots);

    char *no_slots_argv[] = {"p36-server", "--no-slots"};
    c = parse_options(2, no_slots_argv);
    TEST_ASSERT(!c.enable_slots);
}

static void test_ramkv_flag_parse(void) {
    char *default_argv[] = {"p36-server"};
    server_config c = parse_options(1, default_argv);
    TEST_ASSERT(c.ram_kv_pool_mib == 0);

    char *pool_argv[] = {"p36-server", "--ram-kv-pool-mib", "2048"};
    c = parse_options(3, pool_argv);
    TEST_ASSERT(c.ram_kv_pool_mib == 2048);

    char *zero_argv[] = {"p36-server", "--ram-kv-pool-mib", "0"};
    c = parse_options(3, zero_argv);
    TEST_ASSERT(c.ram_kv_pool_mib == 0);

    /* TOML loses to an explicit CLI flag. */
    p36_config_data t = {0}, cli = {0};
    t.has_ram_kv_pool_mib = true;
    t.ram_kv_pool_mib = 512;
    cli.has_ram_kv_pool_mib = true;
    server_config cc = {0};
    cc.ram_kv_pool_mib = 2048;
    server_apply_toml_config(&cc, &t, &cli, &(bool){false}, &(bool){false});
    TEST_ASSERT(cc.ram_kv_pool_mib == 2048);
    server_config ct = {0};
    server_apply_toml_config(&ct, &t, &(p36_config_data){0}, &(bool){false}, &(bool){false});
    TEST_ASSERT(ct.ram_kv_pool_mib == 512);
}

static void test_llama_flag_spellings(void) {
    char *argv[] = {"p36-server", "-m", "x.gguf", "--ctx-size", "8192", "--mmproj", "mm.gguf",
                    "--chat-template-file", "t.jinja", "--n-predict", "-1", "-ngl", "99",
                    "-fa", "on", "--jinja", "-fa", "--alias", "foo,bar", "--no-mmap", "-np", "4",
                    "--seed", "1234", "--reasoning-budget", "0",
                    "--chat-template-kwargs", "{\"enable_thinking\":true,\"custom\":\"x\"}"};
    server_config c = parse_options((int)(sizeof(argv) / sizeof(argv[0])), argv);
    TEST_ASSERT(c.engine.use_model_template);
    TEST_ASSERT(c.default_seed == 1234);
    TEST_ASSERT(c.batched_sessions == 4);
    TEST_ASSERT(g_model_alias && !strcmp(g_model_alias, "foo"));
    TEST_ASSERT(g_default_thinking_off);
    TEST_ASSERT(g_default_tmpl_kwargs != NULL);
    {
        /* defaults apply first; the kwargs re-enable thinking and add "custom" */
        request r = {0};
        bool te = true, gt = false;
        p36_think_mode eff = P36_THINK_HIGH;
        apply_server_template_defaults(&r, &te, &gt, &eff);
        TEST_ASSERT(te && gt);
        TEST_ASSERT(r.tmpl_kwarg_count == 1 && !strcmp(r.tmpl_kwargs[0].name, "custom"));
        request_free(&r);
    }
    g_model_alias = NULL;
    g_default_thinking_off = false;
    g_default_tmpl_kwargs = NULL;
    char *seed_argv[] = {"p36-server", "--seed", "-1", "--reasoning-budget", "256", "-np", "1"};
    server_config sd = parse_options(7, seed_argv);
    TEST_ASSERT(sd.default_seed == 0 && sd.batched_sessions == 0);
    TEST_ASSERT(g_default_thinking_budget == 256);
    g_default_thinking_budget = 0;
    TEST_ASSERT(c.ctx_size == 2048);   /* 8192 split across -np 4, as llama.cpp does */
    TEST_ASSERT(c.engine.vision_path && !strcmp(c.engine.vision_path, "mm.gguf"));
    TEST_ASSERT(c.engine.chat_template && !strcmp(c.engine.chat_template, "t.jinja"));
    char *def_argv[] = {"p36-server"};
    server_config d = parse_options(1, def_argv);
    TEST_ASSERT(c.default_tokens == d.default_tokens);   /* -1 keeps the default */
    char *zero_argv[] = {"p36-server", "-c", "0"};
    server_config z = parse_options(3, zero_argv);
    TEST_ASSERT(z.ctx_size == d.ctx_size);               /* 0 keeps the default */
}

static void test_llama_timings_json(void) {
    request r = {0};
    r.api = API_OPENAI;
    r.cached_tokens = 100;
    r.timing_prompt_tokens = 300;
    r.timing_completion_tokens = 50;
    r.prefill_s = 0.5;
    r.decode_s = 1.0;
    buf b = {0};
    append_llama_timings(&b, &r);
    TEST_ASSERT(b.ptr && strstr(b.ptr, "\"cache_n\":100,\"prompt_n\":200,\"prompt_ms\":500.000"));
    TEST_ASSERT(strstr(b.ptr, "\"prompt_per_second\":400.000"));
    TEST_ASSERT(strstr(b.ptr, "\"predicted_n\":50,\"predicted_ms\":1000.000"));
    TEST_ASSERT(strstr(b.ptr, "\"predicted_per_second\":50.000"));
    buf_free(&b);
    r.api = API_ANTHROPIC;                               /* OpenAI shapes only */
    append_llama_timings(&b, &r);
    TEST_ASSERT(b.len == 0);
    buf_free(&b);
}

static void test_server_streaming_options(void) {
    char *argv[] = {
        "p36-server",
        "--ssd-streaming-full-layers", "0",
        "--ssd-streaming-cache-experts", "512",
        "--ssd-streaming-cold",
    };
    server_config c = parse_options((int)(sizeof(argv) / sizeof(argv[0])), argv);
    TEST_ASSERT(c.engine.ssd_streaming);
    TEST_ASSERT(c.engine.ssd_streaming_cold);
    TEST_ASSERT(c.engine.ssd_streaming_full_layers == 0);
    TEST_ASSERT(c.engine.ssd_streaming_full_layers_set);
    TEST_ASSERT(c.engine.ssd_streaming_cache_experts == 512);
    TEST_ASSERT(c.engine.cache_type_k == P36_KV_CACHE_F16);
    TEST_ASSERT(c.engine.cache_type_v == P36_KV_CACHE_F16);

    char *resident_argv[] = {"p36-server", "--vulkan"};
    c = parse_options(2, resident_argv);
    TEST_ASSERT(c.engine.cache_type_k == P36_KV_CACHE_Q8_0);
    TEST_ASSERT(c.engine.cache_type_v == P36_KV_CACHE_Q4_0);

    char *cpu_argv[] = {"p36-server", "--cpu"};
    c = parse_options(2, cpu_argv);
    TEST_ASSERT(c.engine.cache_type_k == P36_KV_CACHE_F16);
    TEST_ASSERT(c.engine.cache_type_v == P36_KV_CACHE_F16);

    char *explicit_argv[] = {
        "p36-server", "--ssd-streaming", "-ctk", "q8_0", "-ctv", "q4_0",
    };
    c = parse_options(6, explicit_argv);
    TEST_ASSERT(c.engine.cache_type_k == P36_KV_CACHE_Q8_0);
    TEST_ASSERT(c.engine.cache_type_v == P36_KV_CACHE_Q4_0);

    char *nothink_argv[] = {"p36-server", "--nothink"};
    c = parse_options(2, nothink_argv);
    TEST_ASSERT(g_force_nothink);
    g_force_nothink = false;

    char *nothink_dash_argv[] = {"p36-server", "--no-think"};
    c = parse_options(2, nothink_dash_argv);
    TEST_ASSERT(g_force_nothink);
    g_force_nothink = false;

    char *batched_argv[] = {
        "p36-server", "--batched-session", "4",
        "--mixed-prefill-quantum", "64",
    };
    c = parse_options(5, batched_argv);
    TEST_ASSERT(c.batched_sessions == 4);
    TEST_ASSERT(c.mixed_prefill_quantum == 64);
    server s = {.mixed_prefill_quantum = c.mixed_prefill_quantum};
    TEST_ASSERT(server_prefill_quantum_for(&s, true) == 64);
}

static void test_batched_prefill_round_robin(void) {
    server s = {0};
    server_slot slots[4] = {0};
    s.slots = slots;
    s.slot_count = 4;
    s.last_prefill_slot = 0;
    slots[0].prefill_waiting = true;
    slots[2].prefill_waiting = true;
    slots[3].prefill_waiting = true;
    TEST_ASSERT(server_next_prefill_slot_locked(&s) == 2);
    s.last_prefill_slot = 2;
    TEST_ASSERT(server_next_prefill_slot_locked(&s) == 3);
    slots[3].prefill_waiting = false;
    TEST_ASSERT(server_next_prefill_slot_locked(&s) == 0);
    slots[0].prefill_waiting = false;
    slots[2].prefill_waiting = false;
    TEST_ASSERT(server_next_prefill_slot_locked(&s) == -1);
}

/* --qpool, --qpool-cuts, --qpool-mtp, --qpool-mtp-fill, --parity and their refusals. */
static void test_qpool_options(void) {
    /* a server without the flags is unchanged */
    char *plain_argv[] = {"p36-server", "--vulkan"};
    server_config c = parse_options(2, plain_argv);
    TEST_ASSERT(!c.engine.qpool_addr && !c.engine.qpool_cuts);
    TEST_ASSERT(c.engine.qpool_mtp == 0 && c.engine.qpool_mtp_fill == 0 && !c.engine.qpool_parity);

    /* all flags, two workers */
    char *full_argv[] = {"p36-server", "--vulkan", "--qpool", "192.0.2.2:9000,192.0.2.3:9001", "--qpool-cuts", "14,28",
                         "--qpool-mtp", "on", "--qpool-mtp-fill", "always", "--parity", "--batched-session", "4"};
    c = parse_options((int)(sizeof(full_argv) / sizeof(full_argv[0])), full_argv);
    TEST_ASSERT(c.engine.qpool_addr && !strcmp(c.engine.qpool_addr, "192.0.2.2:9000,192.0.2.3:9001"));
    TEST_ASSERT(c.engine.qpool_cuts && !strcmp(c.engine.qpool_cuts, "14,28"));
    TEST_ASSERT(c.engine.qpool_mtp == 2 && c.engine.qpool_mtp_fill == 2 && c.engine.qpool_parity);
    TEST_ASSERT(c.batched_sessions == 4);

    /* one worker, the other spellings of the values */
    char *one_argv[] = {"p36-server", "--vulkan", "--qpool", "192.0.2.2:9000", "--qpool-cuts", "21", "--qpool-mtp", "off",
                        "--qpool-mtp-fill", "request"};
    c = parse_options((int)(sizeof(one_argv) / sizeof(one_argv[0])), one_argv);
    TEST_ASSERT(c.engine.qpool_addr && !strcmp(c.engine.qpool_addr, "192.0.2.2:9000"));
    TEST_ASSERT(c.engine.qpool_mtp == 1 && c.engine.qpool_mtp_fill == 1);

    /* syntax helpers */
    uint32_t cuts[2] = {0, 0};
    TEST_ASSERT(server_qpool_count_workers("h:1") == 1);
    TEST_ASSERT(server_qpool_count_workers("h:1,g:65535") == 2);
    TEST_ASSERT(server_qpool_count_workers("h:1,g:2,k:3") == 0);
    TEST_ASSERT(server_qpool_count_workers("h") == 0);
    TEST_ASSERT(server_qpool_count_workers("h:") == 0);
    TEST_ASSERT(server_qpool_count_workers(":9") == 0);
    TEST_ASSERT(server_qpool_count_workers("h:0") == 0);
    TEST_ASSERT(server_qpool_count_workers("h:65536") == 0);
    TEST_ASSERT(server_qpool_count_workers("h:1,") == 0);
    TEST_ASSERT(server_qpool_count_workers(NULL) == 0 && server_qpool_count_workers("") == 0);
    TEST_ASSERT(server_qpool_parse_cuts("21", cuts) == 1 && cuts[0] == 21);
    TEST_ASSERT(server_qpool_parse_cuts("14,28", cuts) == 2 && cuts[0] == 14 && cuts[1] == 28);
    TEST_ASSERT(server_qpool_parse_cuts("28,14", cuts) == 0);
    TEST_ASSERT(server_qpool_parse_cuts("14,14", cuts) == 0);
    TEST_ASSERT(server_qpool_parse_cuts("0", cuts) == 0);
    TEST_ASSERT(server_qpool_parse_cuts("1,2,3", cuts) == 0);
    TEST_ASSERT(server_qpool_parse_cuts("a", cuts) == 0 && server_qpool_parse_cuts("1,", cuts) == 0);

    /* refusals */
    char err[256];
    server_config ok = {0};
    ok.engine.backend = P36_BACKEND_VULKAN;
    ok.engine.qpool_addr = "h:1";
    TEST_ASSERT(server_qpool_check(&ok, NULL, NULL, err, sizeof(err)));
    server_config r = ok;
    r.engine.qpool_addr = "h";
    TEST_ASSERT(!server_qpool_check(&r, NULL, NULL, err, sizeof(err)) && strstr(err, "--qpool takes"));
    r = ok; r.kv_disk_dir = "/tmp/x";
    TEST_ASSERT(server_qpool_check(&r, NULL, NULL, err, sizeof(err)));   /* --kv-disk-dir is allowed with --qpool */
    r = ok; r.n_models_dirs = 1;
    TEST_ASSERT(!server_qpool_check(&r, NULL, NULL, err, sizeof(err)) && strstr(err, "--models-dir"));
    r = ok; r.engine.vision_path = "/tmp/v.gguf";
    TEST_ASSERT(server_qpool_check(&r, NULL, NULL, err, sizeof(err)));   /* --vision is allowed with --qpool (QS_F_POS3) */
    r = ok; r.n_vision_dirs = 1;
    TEST_ASSERT(server_qpool_check(&r, NULL, NULL, err, sizeof(err)));   /* --vision-dir is allowed with --qpool */
    r = ok; r.engine.backend = P36_BACKEND_CPU;
    TEST_ASSERT(!server_qpool_check(&r, NULL, NULL, err, sizeof(err)) && strstr(err, "Vulkan"));
    r = ok; r.engine.pool_connect = "h:2";
    TEST_ASSERT(!server_qpool_check(&r, NULL, NULL, err, sizeof(err)) && strstr(err, "--pool-connect"));
    r = ok; r.batched_sessions = 9;
    TEST_ASSERT(!server_qpool_check(&r, NULL, NULL, err, sizeof(err)) && strstr(err, "at most 8"));
    r = ok; r.batched_sessions = 8;
    TEST_ASSERT(server_qpool_check(&r, NULL, NULL, err, sizeof(err)));
    TEST_ASSERT(!server_qpool_check(&r, "0", NULL, err, sizeof(err)) && strstr(err, "P36_SERVER_CONTINUOUS"));
    r = ok;   /* one slot does not use the batched worker: the switch is harmless there */
    TEST_ASSERT(server_qpool_check(&r, "0", NULL, err, sizeof(err)));
    r = ok; r.engine.qpool_cuts = "14,28";
    TEST_ASSERT(!server_qpool_check(&r, NULL, NULL, err, sizeof(err)) && strstr(err, "one cut per worker"));
    r = ok; r.engine.qpool_cuts = "x";
    TEST_ASSERT(!server_qpool_check(&r, NULL, NULL, err, sizeof(err)) && strstr(err, "--qpool-cuts takes"));
    r = ok; r.engine.qpool_cuts = "21";
    TEST_ASSERT(server_qpool_check(&r, NULL, NULL, err, sizeof(err)));
    r = ok; r.engine.qpool_parity = true;
    TEST_ASSERT(server_qpool_check(&r, NULL, "0", err, sizeof(err)));
    TEST_ASSERT(!server_qpool_check(&r, NULL, "1", err, sizeof(err)) && strstr(err, "P36_QPOOL_HOP_F16"));
    r = ok; r.engine.qpool_addr = NULL;   /* the dependent flags without --qpool */
    r.engine.qpool_cuts = "21";
    TEST_ASSERT(!server_qpool_check(&r, NULL, NULL, err, sizeof(err)) && strstr(err, "--qpool-cuts needs --qpool"));
    r.engine.qpool_cuts = NULL; r.engine.qpool_mtp = 2;
    TEST_ASSERT(!server_qpool_check(&r, NULL, NULL, err, sizeof(err)) && strstr(err, "--qpool-mtp needs --qpool"));
    r.engine.qpool_mtp = 0; r.engine.qpool_mtp_fill = 1;
    TEST_ASSERT(!server_qpool_check(&r, NULL, NULL, err, sizeof(err)) && strstr(err, "--qpool-mtp-fill needs --qpool"));
    r.engine.qpool_mtp_fill = 0; r.engine.qpool_parity = true;
    TEST_ASSERT(!server_qpool_check(&r, NULL, NULL, err, sizeof(err)) && strstr(err, "--parity needs --qpool"));
    r.engine.qpool_parity = false; r.qpool_mtp_load = "default";
    TEST_ASSERT(!server_qpool_check(&r, NULL, NULL, err, sizeof(err)) && strstr(err, "--qpool-mtp-load needs --qpool"));
    r.qpool_mtp_load = NULL;
    TEST_ASSERT(server_qpool_check(&r, NULL, NULL, err, sizeof(err)));   /* no flags at all: nothing to refuse */
    {   /* MTP by load: the table is parsed and checked with --qpool */
        char *ml_argv[] = {"p36-server", "--vulkan", "--qpool", "10.2.0.2:9000", "--qpool-mtp-load", "1:d,2:0"};
        server_config m = parse_options((int)(sizeof(ml_argv) / sizeof(ml_argv[0])), ml_argv);
        TEST_ASSERT(m.qpool_mtp_load && !strcmp(m.qpool_mtp_load, "1:d,2:0"));
        TEST_ASSERT(server_qpool_check(&m, NULL, NULL, err, sizeof(err)));
        m.qpool_mtp_load = "2:0";
        TEST_ASSERT(!server_qpool_check(&m, NULL, NULL, err, sizeof(err)) && strstr(err, "--qpool-mtp-load"));
        m.qpool_mtp_load = "default";
        TEST_ASSERT(server_qpool_check(&m, NULL, NULL, err, sizeof(err)));
        char *pl_argv[] = {"p36-server", "--vulkan"};
        server_config p = parse_options(2, pl_argv);
        TEST_ASSERT(p.qpool_mtp_load == NULL);   /* fixed mode unless asked */
    }
    r.kv_disk_dir = "/tmp/x"; r.n_models_dirs = 1; r.engine.backend = P36_BACKEND_CPU;
    TEST_ASSERT(server_qpool_check(&r, "0", "1", err, sizeof(err)));     /* every refusal is gated on --qpool */
}

/* The interleave slicing rule, the final-slice switch (0 = no split) and the globals of a server with and
 * without --qpool. */
static void test_qpool_slicing_and_globals(void) {
    /* chunk 1024, final 64, fold 16 (the O rule) */
    TEST_ASSERT(server_il_next_target(0, 5000, 1024, 64, 16) == 1024);
    TEST_ASSERT(server_il_next_target(1024, 5000, 1024, 64, 16) == 2048);
    TEST_ASSERT(server_il_next_target(4096, 5000, 1024, 64, 16) == 4936);   /* 904 left: the last 64 split off */
    TEST_ASSERT(server_il_next_target(4936, 5000, 1024, 64, 16) == 5000);
    TEST_ASSERT(server_il_next_target(4096, 4150, 1024, 64, 16) == 4150);   /* 54 left: nothing to split */
    TEST_ASSERT(server_il_next_target(4096, 4170, 1024, 64, 16) == 4170);   /* 74 left, 10 before the final: folded */
    TEST_ASSERT(server_il_next_target(4096, 4200, 1024, 64, 16) == 4136);   /* 104 left, 40 before the final: split */
    /* fin = 0: the final slice is the whole remainder */
    TEST_ASSERT(server_il_next_target(4096, 5000, 1024, 0, 16) == 5000);
    TEST_ASSERT(server_il_next_target(4096, 4200, 1024, 0, 16) == 4200);
    TEST_ASSERT(server_il_next_target(0, 5000, 1024, 0, 16) == 1024);       /* full chunks still stand */
    TEST_ASSERT(server_il_next_target(7, 7, 1024, 64, 16) == 7);

    const char *old_env = getenv("P36_SERVER_CONT_FINAL");
    char *saved = old_env ? xstrdup(old_env) : NULL;
    unsetenv("P36_SERVER_CONT_FINAL");
    TEST_ASSERT(server_cont_final_tokens() == 64);
    setenv("P36_SERVER_CONT_FINAL", "", 1);
    TEST_ASSERT(server_cont_final_tokens() == 64);
    setenv("P36_SERVER_CONT_FINAL", "0", 1);
    TEST_ASSERT(server_cont_final_tokens() == 0);
    setenv("P36_SERVER_CONT_FINAL", "128", 1);
    TEST_ASSERT(server_cont_final_tokens() == 128);
    setenv("P36_SERVER_CONT_FINAL", "-3", 1);
    TEST_ASSERT(server_cont_final_tokens() == 64);
    setenv("P36_SERVER_CONT_FINAL", "x", 1);
    TEST_ASSERT(server_cont_final_tokens() == 64);
    if (saved) setenv("P36_SERVER_CONT_FINAL", saved, 1); else unsetenv("P36_SERVER_CONT_FINAL");
    free(saved);

    /* Without --qpool the interleave switches never act, even if a global were set: the server keeps its own quantum. */
    server plain = {0};
    plain.mixed_prefill_quantum = 128;
    g_cont_interleave = true;
    g_cont_chunk = 1024;
    TEST_ASSERT(!server_il_active(&plain));
    TEST_ASSERT(server_prefill_quantum_for(&plain, true) == 128);
    server pool = {0};
    pool.qpool = true;
    pool.mixed_prefill_quantum = 128;
    TEST_ASSERT(server_il_active(&pool));
    TEST_ASSERT(server_prefill_quantum_for(&pool, true) == 1024);
    TEST_ASSERT(server_prefill_quantum_for(&pool, false) == 1024);
    g_cont_interleave = false;
    TEST_ASSERT(server_prefill_quantum_for(&pool, true) == 128);
    TEST_ASSERT(!server_il_active(NULL));

    /* init_globals: default on, the env switches turn parts off */
    const char *old_il = getenv("P36_SERVER_CONT_INTERLEAVE");
    char *saved_il = old_il ? xstrdup(old_il) : NULL;
    unsetenv("P36_SERVER_CONT_INTERLEAVE");
    server_qpool_init_globals();
    TEST_ASSERT(g_server_continuous && g_cont_interleave && g_cont_chunk == 1024);
    setenv("P36_SERVER_CONT_INTERLEAVE", "0", 1);
    server_qpool_init_globals();
    TEST_ASSERT(g_server_continuous && !g_cont_interleave);
    if (saved_il) setenv("P36_SERVER_CONT_INTERLEAVE", saved_il, 1); else unsetenv("P36_SERVER_CONT_INTERLEAVE");
    free(saved_il);
    g_server_continuous = false;
    g_cont_interleave = false;
    g_cont_turn = 0;
    g_cont_chunk = 1024;
}

/* /slots shows the MTP state of a --qpool server and nothing on any other server. */
static void test_qpool_slots_mtp_json(void) {
    telemetry_slot slots[3] = {0};
    for (int i = 0; i < 3; i++) { slots[i].id = i; slots[i].n_ctx = 4096; }
    slots[0].mtp_state = MTP_STATE_ON;
    slots[1].mtp_state = MTP_STATE_OFF_HOLE;
    slots[2].mtp_state = MTP_STATE_OFF;
    telemetry_snapshot snap = {.slot_count = 3, .slots = slots, .qpool = true};
    buf b = {0};
    telemetry_append_slots(&b, &snap);
    TEST_ASSERT(strstr(b.ptr ? b.ptr : "", "\"mtp\":\"on\"") != NULL);
    TEST_ASSERT(strstr(b.ptr ? b.ptr : "", "\"mtp\":\"off (prefix filled without MTP)\"") != NULL);
    TEST_ASSERT(strstr(b.ptr ? b.ptr : "", "\"mtp\":\"off\"") != NULL);
    buf_free(&b);
    snap.qpool = false;
    telemetry_append_slots(&b, &snap);
    TEST_ASSERT(strstr(b.ptr ? b.ptr : "", "\"mtp\"") == NULL);
    buf_free(&b);
}

static void test_batched_slot_scoring(void) {
    TEST_ASSERT(job_slot_score_values(false, false, 80, 80) >
                job_slot_score_values(false, false, 79, 80));
    TEST_ASSERT(job_slot_score_values(false, false, 80, 80) >
                job_slot_score_values(false, false, 40, 40));
    TEST_ASSERT(job_slot_score_values(false, false, 40, 80) >
                job_slot_score_values(false, false, 10, 80));
    TEST_ASSERT(job_slot_score_values(true, false, 80, 80) == INT_MIN);
    TEST_ASSERT(job_slot_score_values(false, true, 80, 80) == INT_MIN);
    TEST_ASSERT(job_slot_score_values(false, false, 0, 0) == 0);
    /* An empty slot is taken before a live slot is evicted ... */
    TEST_ASSERT(job_slot_score_values(false, false, 0, 0) >
                job_slot_score_values(false, false, 0, 80));
    /* ... also when the live slot shares only a template header */
    TEST_ASSERT(job_slot_score_values(false, false, 0, 0) >
                job_slot_score_values(false, false, 15, 80));
    /* A real shared prefix still beats an empty slot */
    TEST_ASSERT(job_slot_score_values(false, false, 16, 80) >
                job_slot_score_values(false, false, 0, 0));
    /* A short live slot that the prompt fully extends still wins */
    TEST_ASSERT(job_slot_score_values(false, false, 8, 8) >
                job_slot_score_values(false, false, 0, 0));
    /* With no empty slot, the live slot with the least state is evicted */
    TEST_ASSERT(job_slot_score_values(false, false, 0, 50) >
                job_slot_score_values(false, false, 0, 800));
    TEST_ASSERT(job_slot_score_values(false, false, 4, 50) >
                job_slot_score_values(false, false, 4, 800));
}

static void test_batched_wait_for_finishing_slot(void) {
    int prev_v[40], next_v[60], other_v[60];
    for (int i = 0; i < 40; i++) prev_v[i] = 1000 + i;
    for (int i = 0; i < 60; i++) {
        next_v[i] = 1000 + i;                  /* extends prev_v */
        other_v[i] = i < 4 ? 1000 + i : 7;     /* shares a 4-token header */
    }
    p36_tokens prev = {.v = prev_v, .len = 40, .cap = 40};
    p36_tokens next = {.v = next_v, .len = 60, .cap = 60};
    p36_tokens other = {.v = other_v, .len = 60, .cap = 60};
    TEST_ASSERT(tokens_common_prefix(&prev, &next) == 40);
    TEST_ASSERT(tokens_common_prefix(&prev, &other) == 4);
    TEST_ASSERT(tokens_common_prefix(NULL, &next) == 0);

    TEST_ASSERT(job_wait_for_finishing_slot(40, 0));
    TEST_ASSERT(!job_wait_for_finishing_slot(40, 30));
    TEST_ASSERT(!job_wait_for_finishing_slot(4, 0));
    TEST_ASSERT(!job_wait_for_finishing_slot(40, INT_MAX));
    /* A free slot that the prompt fully extends is never passed over */
    TEST_ASSERT(!job_wait_for_finishing_slot(1 << 20, INT_MAX / 2 + 40));
    TEST_ASSERT(job_wait_for_finishing_slot(40, INT_MIN));

    server s = {0};
    server_slot slots[2] = {0};
    s.slots = slots;
    s.slot_count = 2;
    job j = {0};
    j.req.prompt = next;
    slots[0].busy = true;
    slots[0].active_prompt = &prev;
    /* Still generating: do not wait, it may run for a long time */
    TEST_ASSERT(!job_finishing_slot_holds_locked(&s, &j, 0));
    /* Answer sent, canonicalizing: wait instead of taking the empty slot */
    slots[0].finishing = true;
    TEST_ASSERT(job_finishing_slot_holds_locked(&s, &j, 0));
    /* A free slot that already shares as much: no wait */
    TEST_ASSERT(!job_finishing_slot_holds_locked(&s, &j, 40));
    /* An unrelated conversation does not wait */
    j.req.prompt = other;
    TEST_ASSERT(!job_finishing_slot_holds_locked(&s, &j, 0));
    slots[0].active_prompt = NULL;
    j.req.prompt = next;
    TEST_ASSERT(!job_finishing_slot_holds_locked(&s, &j, 0));
}

static void test_batched_decode_cancellation(void) {
    server s = {0};
    server_slot slots[2] = {0};
    s.slots = slots;
    s.slot_count = 2;
    s.decode_pending = 2;
    slots[0].decode_pending = true;
    slots[1].decode_pending = true;
    pthread_cond_init(&s.model_cv, NULL);
    server_cancel_decode_waiters_locked(&s);
    TEST_ASSERT(s.decode_pending == 0);
    TEST_ASSERT(!slots[0].decode_pending && slots[0].decode_done);
    TEST_ASSERT(!slots[1].decode_pending && slots[1].decode_done);
    TEST_ASSERT(slots[0].decode_rc != 0 && slots[1].decode_rc != 0);
    pthread_cond_destroy(&s.model_cv);
}

/* SRV-11: an eval woken by shutdown must withdraw its pending decode, or the
 * slot stays "pending" and the server counter stays incremented. */
static void test_batched_eval_stop_withdraws_pending_decode(void) {
    server s = {0};
    server_slot slot = {0};
    s.slots = &slot;
    s.slot_count = 1;
    s.batched_mode = true;
    pthread_mutex_init(&s.model_mu, NULL);
    pthread_cond_init(&s.model_cv, NULL);
    char err[64];
    g_stop_requested = 1;
    TEST_ASSERT(server_eval_token(&s, &slot, 1, err, sizeof(err)) != 0);
    g_stop_requested = 0;
    TEST_ASSERT(!slot.decode_pending);
    TEST_ASSERT(s.decode_pending == 0);
    pthread_cond_destroy(&s.model_cv);
    pthread_mutex_destroy(&s.model_mu);
}

static void assert_chunked_err(const char *raw, int want_code) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;
    TEST_ASSERT(send_all(sv[0], raw, strlen(raw)));
    shutdown(sv[0], SHUT_WR);
    http_request hr = {0};
    http_conn_state conn = {0};
    TEST_ASSERT(!read_http_request_conn(sv[1], &hr, &conn, 2));
    TEST_ASSERT(conn.err_code == want_code);
    buf_free(&conn.carry);
    http_request_free(&hr);
    http_clear_fd_state(sv[1]);
    close(sv[0]);
    close(sv[1]);
}

/* SRV-13: strict Transfer-Encoding: chunked decoding, HTTP smuggling rejections,
 * and bounded HTTP/1.1 keep-alive framing. */
static void test_read_http_request_rejects_chunked_body(void) {
    static const char chunked[] =
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
        "Transfer-Encoding: chunked\r\n\r\n"
        "5\r\nhello\r\n"
        "1;ext=1\r\n \r\n"
        "5\r\nworld\r\n"
        "0\r\nX-Trailer: ok\r\n\r\n";
    static const char chunked_empty[] =
        "GET /health HTTP/1.1\r\nHost: x\r\n"
        "Transfer-Encoding: Chunked\r\n\r\n0\r\n\r\n";
    static const char plain[] =
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
        "Content-Length: 5\r\n\r\nhello";
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;
    TEST_ASSERT(send_all(sv[0], chunked, sizeof(chunked) - 1));
    http_request hr = {0};
    TEST_ASSERT(read_http_request(sv[1], &hr));
    TEST_ASSERT(hr.chunked && hr.body_len == 11 && !strcmp(hr.body, "hello world"));
    http_request_free(&hr);

    TEST_ASSERT(send_all(sv[0], chunked_empty, sizeof(chunked_empty) - 1));
    TEST_ASSERT(read_http_request(sv[1], &hr));
    TEST_ASSERT(hr.chunked && hr.body_len == 0 && !strcmp(hr.body, ""));
    http_request_free(&hr);

    TEST_ASSERT(send_all(sv[0], plain, sizeof(plain) - 1));
    TEST_ASSERT(read_http_request(sv[1], &hr));
    TEST_ASSERT(!hr.chunked && hr.body_len == 5 && !strcmp(hr.body, "hello"));
    http_request_free(&hr);
    http_clear_fd_state(sv[1]);
    close(sv[0]);
    close(sv[1]);

    /* Smuggling & strict chunked syntax rejections. */
    assert_chunked_err(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
        "Transfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n5\r\nhello\r\n0\r\n\r\n",
        400);
    assert_chunked_err(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
        "Transfer-Encoding: gzip\r\n\r\n0\r\n\r\n",
        501);
    assert_chunked_err(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
        "Transfer-Encoding: deflate\r\n\r\n0\r\n\r\n",
        501);
    assert_chunked_err(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
        "Transfer-Encoding: chunked, chunked\r\n\r\n0\r\n\r\n",
        501);
    assert_chunked_err(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
        "Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
        501);
    assert_chunked_err(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
        "Transfer-Encoding: chunked\r\n\r\n+5\r\nhello\r\n0\r\n\r\n",
        400);
    assert_chunked_err(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
        "Transfer-Encoding: chunked\r\n\r\n0x5\r\nhello\r\n0\r\n\r\n",
        400);
    assert_chunked_err(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
        "Transfer-Encoding: chunked\r\n\r\n 5\r\nhello\r\n0\r\n\r\n",
        400);
    assert_chunked_err(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
        "Transfer-Encoding: chunked\r\n\r\nfffffffffffffffff\r\n\r\n",
        400);
    assert_chunked_err(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
        "Transfer-Encoding: chunked\r\n\r\n4000001\r\nhello\r\n0\r\n\r\n",
        413);
    assert_chunked_err(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
        "Transfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\nGET /smuggled HTTP/1.1\r\n\r\n",
        400);
    assert_chunked_err(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
        "Transfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\nContent-Length: 5\r\n\r\n",
        400);
    {
        char big_ext[400];
        memset(big_ext, 'a', 300);
        big_ext[300] = '\0';
        char req[640];
        snprintf(req, sizeof(req),
                 "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                 "Transfer-Encoding: chunked\r\n\r\n5;%s\r\nhello\r\n0\r\n\r\n",
                 big_ext);
        assert_chunked_err(req, 400);
    }

    /* Keep-alive negotiation, pipelining carry-over, and Connection header rules. */
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] >= 0 && sv[1] >= 0) {
        static const char pipe_reqs[] =
            "GET /health HTTP/1.1\r\nHost: x\r\n\r\n"
            "GET /props HTTP/1.0\r\nHost: x\r\nConnection: keep-alive\r\n\r\n"
            "GET /health HTTP/1.0\r\nHost: x\r\n\r\n"
            "GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n";
        TEST_ASSERT(send_all(sv[0], pipe_reqs, sizeof(pipe_reqs) - 1));
        http_conn_state conn = {0};
        TEST_ASSERT(read_http_request_conn(sv[1], &hr, &conn, 2) && conn.keep_alive &&
                    !strcmp(hr.path, "/health"));
        http_request_free(&hr);
        TEST_ASSERT(read_http_request_conn(sv[1], &hr, &conn, 2) && conn.keep_alive &&
                    !strcmp(hr.path, "/props"));
        http_request_free(&hr);
        TEST_ASSERT(read_http_request_conn(sv[1], &hr, &conn, 2) && !conn.keep_alive &&
                    !strcmp(hr.path, "/health"));
        http_request_free(&hr);
        TEST_ASSERT(read_http_request_conn(sv[1], &hr, &conn, 2) && !conn.keep_alive &&
                    !strcmp(hr.path, "/health"));
        http_request_free(&hr);
        buf_free(&conn.carry);
        http_clear_fd_state(sv[1]);
        close(sv[0]);
        close(sv[1]);
    }

    /* Response Connection header and tainted-error/SSE clearing + CORS isolation. */
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] >= 0 && sv[1] >= 0) {
        http_set_fd_keepalive(sv[0], true);
        cors_set_fd_origin(sv[0], "http://localhost:3000");
        TEST_ASSERT(http_response(sv[0], 200, "application/json", "{}"));
        cors_clear_fd_origin(sv[0]);
        TEST_ASSERT(http_fd_keepalive(sv[0]));
        TEST_ASSERT(http_response(sv[0], 200, "application/json", "{}"));
        TEST_ASSERT(http_error(sv[0], 400, "bad"));
        TEST_ASSERT(!http_fd_keepalive(sv[0]));
        http_set_fd_keepalive(sv[0], true);
        TEST_ASSERT(sse_headers(sv[0]));
        TEST_ASSERT(!http_fd_keepalive(sv[0]));
        shutdown(sv[0], SHUT_WR);
        char *out = read_socket_text(sv[1]);
        TEST_ASSERT(strstr(out, "Connection: keep-alive\r\n\r\n{}") != NULL);
        TEST_ASSERT(strstr(out, "HTTP/1.1 400 Bad Request") != NULL);
        TEST_ASSERT(strstr(out, "Connection: close\r\n\r\n{\"error\"") != NULL);
        TEST_ASSERT(strstr(out, "Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n") != NULL);
        free(out);
        http_clear_fd_state(sv[0]);
        close(sv[0]);
        close(sv[1]);
    }

    /* End-to-end client_main() keep-alive loop + active-worker cap (s->clients >= 32). */
    for (int busy = 0; busy < 2; busy++) {
        TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        if (sv[0] < 0 || sv[1] < 0) continue;
        server s = {0};
        pthread_mutex_init(&s.mu, NULL);
        pthread_cond_init(&s.clients_cv, NULL);
        s.clients = busy ? P36_HTTP_KEEPALIVE_CLIENT_LIMIT : 1;

        bool old_cors = g_enable_cors;
        int old_n = g_n_cors_origins;
        cors_origin_entry saved[P36_MAX_CORS_ORIGINS];
        if (old_n > 0) memcpy(saved, g_cors_origins, (size_t)old_n * sizeof(saved[0]));
        g_enable_cors = true;
        g_n_cors_origins = 0;
        TEST_ASSERT(server_add_cors_origin("http://localhost:3000"));

        static const char reqs[] =
            "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: x\r\nOrigin: http://localhost:3000\r\n\r\n"
            "GET /health HTTP/1.1\r\nHost: x\r\n\r\n";
        TEST_ASSERT(send_all(sv[0], reqs, sizeof(reqs) - 1));
        shutdown(sv[0], SHUT_WR);

        client_arg *ca = xmalloc(sizeof(*ca));
        ca->srv = &s;
        ca->fd = sv[1];
        client_main(ca);

        char *out = read_socket_text(sv[0]);
        if (busy) {
            TEST_ASSERT(strstr(out, "Connection: close\r\n\r\n") != NULL);
            TEST_ASSERT(strstr(out, "Connection: keep-alive") == NULL);
            TEST_ASSERT(strstr(out, "{\"status\":\"ok\"}") == NULL);
        } else {
            const char *second = strstr(out, "{\"status\":\"ok\"}");
            TEST_ASSERT(second != NULL);
            TEST_ASSERT(strstr(out, "Access-Control-Allow-Origin: http://localhost:3000\r\n") != NULL);
            TEST_ASSERT(strstr(second - 128 < out ? out : second - 128,
                               "Access-Control-Allow-Origin:") == NULL);
        }
        TEST_ASSERT(s.clients == (busy ? P36_HTTP_KEEPALIVE_CLIENT_LIMIT - 1 : 0));
        free(out);
        close(sv[0]);
        pthread_cond_destroy(&s.clients_cv);
        pthread_mutex_destroy(&s.mu);
        g_enable_cors = old_cors;
        g_n_cors_origins = old_n;
        if (old_n > 0) memcpy(g_cors_origins, saved, (size_t)old_n * sizeof(saved[0]));
    }
}

static void test_http_query_parsing(void) {
    static const char with_query[] =
        "GET /slots?fail_on_no_slot=1&model=x HTTP/1.1\r\nHost: x\r\n\r\n";
    static const char plain[] =
        "GET /props HTTP/1.1\r\nHost: x\r\n\r\n";
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;
    TEST_ASSERT(send_all(sv[0], with_query, sizeof(with_query) - 1));
    http_request hr = {0};
    TEST_ASSERT(read_http_request(sv[1], &hr));
    TEST_ASSERT(!strcmp(hr.path, "/slots"));
    TEST_ASSERT(!strcmp(hr.query, "fail_on_no_slot=1&model=x"));
    TEST_ASSERT(http_query_equals(&hr, "fail_on_no_slot", "1"));
    TEST_ASSERT(http_query_equals(&hr, "model", "x"));
    TEST_ASSERT(!http_query_equals(&hr, "fail_on_no_slot", "0"));
    http_request_free(&hr);

    TEST_ASSERT(send_all(sv[0], plain, sizeof(plain) - 1));
    TEST_ASSERT(read_http_request(sv[1], &hr));
    TEST_ASSERT(!strcmp(hr.path, "/props"));
    TEST_ASSERT(hr.query[0] == '\0');
    http_request_free(&hr);
    close(sv[0]);
    close(sv[1]);
}

/* SRV-9: opening the disk cache sweeps <sha>.kv.tmp.<pid> orphans of dead
 * writers, but keeps a live writer's temp file and real checkpoints. */
static void test_kv_cache_open_sweeps_dead_writer_tmp_files(void) {
    char dir[] = "/tmp/p36-kvsweep-XXXXXX";
    if (!mkdtemp(dir)) { TEST_ASSERT(false); return; }
    pid_t child = fork();
    if (child == 0) _exit(0);
    int wst = 0;
    TEST_ASSERT(waitpid(child, &wst, 0) == child);

    const char *sha = "0123456789abcdef0123456789abcdef01234567";
    char dead[256], live[256], keep[256];
    snprintf(dead, sizeof(dead), "%s/%s.kv.tmp.%ld", dir, sha, (long)child);
    snprintf(live, sizeof(live), "%s/%s.kv.tmp.%ld", dir, sha, (long)getpid());
    snprintf(keep, sizeof(keep), "%s/%s.kv", dir, sha);
    const char *paths[3] = {dead, live, keep};
    for (int i = 0; i < 3; i++) {
        FILE *fp = fopen(paths[i], "wb");
        TEST_ASSERT(fp != NULL);
        if (fp) { fputs("x", fp); fclose(fp); }
    }
    kv_disk_cache kc;
    TEST_ASSERT(kv_cache_open(&kc, dir, 64, false, kv_cache_default_options()));
    TEST_ASSERT(access(dead, F_OK) != 0);
    TEST_ASSERT(access(live, F_OK) == 0);
    TEST_ASSERT(access(keep, F_OK) == 0);
    kv_cache_close(&kc);
    for (int i = 0; i < 3; i++) unlink(paths[i]);
    rmdir(dir);
}

static const char test_inline_png_base64[] =
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAYAAABytg0kAAAAFUlEQVR4nGP8z8DQwMDAwMAEIkAYABglAYOd/VRoAAAAAElFTkSuQmCC";

static void test_openai_inline_image_content(void) {
    buf json = {0};
    buf_puts(&json,
        "[{\"role\":\"user\",\"content\":[{\"type\":\"input_text\","
        "\"text\":\"describe \"},{\"type\":\"image_url\","
        "\"image_url\":{\"url\":\"data:image/png;base64,");
    buf_puts(&json, test_inline_png_base64);
    buf_puts(&json, "\"}},{\"type\":\"text\",\"text\":\" please\"}]}]");
    const char *p = json.ptr;
    chat_msgs msgs = {0};
    TEST_ASSERT(parse_messages(&p, &msgs));
    TEST_ASSERT(msgs.len == 1);
    TEST_ASSERT(msgs.v[0].images.len == 1);
    TEST_ASSERT(strstr(msgs.v[0].content, "describe ") == msgs.v[0].content);
    TEST_ASSERT(strstr(msgs.v[0].content, " please") != NULL);
    TEST_ASSERT(msgs.v[0].images.v[0].encoded_len >= 8);
    TEST_ASSERT(!memcmp(msgs.v[0].images.v[0].encoded, "\x89PNG\r\n\x1a\n", 8));
    chat_msgs_free(&msgs);
    buf_free(&json);
}

static void test_http_image_paths_and_urls_are_rejected(void) {
    const char *cases[] = {
        "[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\","
        "\"image_url\":{\"url\":\"https://example.com/a.png\"}}]}]",
        "[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\","
        "\"image_url\":{\"url\":\"/tmp/a.png\"}}]}]",
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        const char *p = cases[i];
        chat_msgs msgs = {0};
        TEST_ASSERT(!parse_messages(&p, &msgs));
        chat_msgs_free(&msgs);
    }
}

static void test_telemetry_slots_speculative(void) {
    char types[32];
    telemetry_format_speculative_types(false, false, false, types, sizeof(types));
    TEST_ASSERT(!strcmp(types, "none"));
    telemetry_format_speculative_types(true, false, false, types, sizeof(types));
    TEST_ASSERT(!strcmp(types, "mtp"));
    telemetry_format_speculative_types(false, true, false, types, sizeof(types));
    TEST_ASSERT(!strcmp(types, "lookup"));
    telemetry_format_speculative_types(true, true, false, types, sizeof(types));
    TEST_ASSERT(!strcmp(types, "mtp,lookup"));
    telemetry_format_speculative_types(false, false, true, types, sizeof(types));
    TEST_ASSERT(!strcmp(types, "block"));

    telemetry_slot slots[2] = {0};
    slots[0].has_snapshot = true;
    slots[0].is_processing = true;
    slots[0].speculative = true;
    snprintf(slots[0].speculative_types, sizeof(slots[0].speculative_types), "mtp,lookup");
    slots[0].id = 0;
    slots[0].id_task = 1;
    slots[0].n_ctx = 4096;
    slots[1].id = 1;
    slots[1].n_ctx = 4096;
    slots[1].speculative = false;

    telemetry_snapshot snap = {.slot_count = 2, .slots = slots, .idle_slots = 1};
    buf b = {0};
    telemetry_append_slots(&b, &snap);
    const char *out = b.ptr ? b.ptr : "";
    TEST_ASSERT(strstr(out, "{\"id\":0,\"n_ctx\":4096,\"speculative\":true,\"is_processing\":true") != NULL);
    TEST_ASSERT(strstr(out, "\"speculative.types\":\"mtp,lookup\"") != NULL);
    TEST_ASSERT(strstr(out, "{\"id\":1,\"n_ctx\":4096,\"speculative\":false,\"is_processing\":false}") != NULL);
    buf_free(&b);

    /* telemetry_set_mtp and idle snapshot fallback */
    server s;
    memset(&s, 0, sizeof(s));
    pthread_mutex_init(&s.mu, NULL);
    pthread_mutex_init(&s.inference_mu, NULL);
    s.slot_count = 2;
    s.slots = xmalloc(2 * sizeof(*s.slots));
    memset(s.slots, 0, 2 * sizeof(*s.slots));
    s.slots[0].id = 0;
    s.slots[1].id = 1;
    s.qpool = true;
    s.telemetry = telemetry_create(2);
    s.telemetry->speculative = true;
    snprintf(s.telemetry->speculative_types, sizeof(s.telemetry->speculative_types), "mtp");

    telemetry_set_mtp(&s, &s.slots[0], MTP_STATE_ON);
    TEST_ASSERT(s.telemetry->slots[0].speculative);
    TEST_ASSERT(!strcmp(s.telemetry->slots[0].speculative_types, "mtp"));

    telemetry_snapshot live_snap;
    TEST_ASSERT(telemetry_snapshot_build(&s, &live_snap, false));
    TEST_ASSERT(live_snap.slots[1].speculative);
    TEST_ASSERT(!strcmp(live_snap.slots[1].speculative_types, "mtp"));
    telemetry_snapshot_free(&live_snap);

    telemetry_set_mtp(&s, &s.slots[0], MTP_STATE_OFF_HOLE);
    TEST_ASSERT(!s.telemetry->slots[0].speculative);
    TEST_ASSERT(!strcmp(s.telemetry->slots[0].speculative_types, "none"));

    telemetry_free(s.telemetry);
    free(s.slots);
    pthread_mutex_destroy(&s.inference_mu);
    pthread_mutex_destroy(&s.mu);
}

static void test_decode_rewind_exclusion(void) {
    double d = server_decode_elapsed_excluding_rewind(10.0, 15.0, 0.0);
    TEST_ASSERT(d > 4.999999 && d < 5.000001);

    d = server_decode_elapsed_excluding_rewind(10.0, 15.0, 3.5);
    TEST_ASSERT(d > 1.499999 && d < 1.500001);

    d = server_decode_elapsed_excluding_rewind(10.0, 15.0, 8.0);
    TEST_ASSERT(d == 0.0);

    d = server_decode_elapsed_excluding_rewind(10.0, 9.0, 0.0);
    TEST_ASSERT(d == 0.0);
}

static char *read_sock_all(int fd) {
    buf b = {0};
    char tmp[1024];
    ssize_t n;
    while ((n = read(fd, tmp, sizeof(tmp))) > 0) buf_append(&b, tmp, (size_t)n);
    return buf_take(&b);
}

static void test_bcq_catalog_list_and_unload(void) {
    char root[] = "/tmp/p36-bcq-cat-XXXXXX";
    TEST_ASSERT(mkdtemp(root) != NULL);

    char bcq1[256], bcq2[256], ple[256], shared[256], linkp[256], jpath[512];
    snprintf(bcq1, sizeof(bcq1), "%s/deckard20-bcq-m", root);
    snprintf(bcq2, sizeof(bcq2), "%s/muse-glimmer-1.5-30b-bcq", root);
    snprintf(ple, sizeof(ple), "%s/ple", root);
    snprintf(shared, sizeof(shared), "%s/shared", root);
    snprintf(linkp, sizeof(linkp), "%s/ft-deckard20-bcq-m", root);
    TEST_ASSERT(mkdir(bcq1, 0700) == 0);
    TEST_ASSERT(mkdir(bcq2, 0700) == 0);
    TEST_ASSERT(mkdir(ple, 0700) == 0);
    TEST_ASSERT(mkdir(shared, 0700) == 0);
    TEST_ASSERT(symlink(bcq1, linkp) == 0);

    snprintf(jpath, sizeof(jpath), "%s/bcq.json", bcq1);
    FILE *f = fopen(jpath, "wb");
    TEST_ASSERT(f != NULL);
    fputs("{\"format_version\":1,\"arch\":\"qwen4_moe\",\"model_config\":{\"hidden_size\":2048}}", f);
    fclose(f);

    snprintf(jpath, sizeof(jpath), "%s/bcq.json", bcq2);
    f = fopen(jpath, "wb");
    TEST_ASSERT(f != NULL);
    fputs("{\"format_version\":1,\"arch\":\"muse_glimmer\",\"model_config\":{\"hidden_size\":6656}}", f);
    fclose(f);

    TEST_ASSERT(server_is_dir(root) && !server_is_bcq_dir(root));
    TEST_ASSERT(server_is_bcq_dir(bcq1) && server_is_bcq_dir(bcq2) && server_is_bcq_dir(linkp));
    TEST_ASSERT(!server_is_bcq_dir(ple) && !server_is_bcq_dir(shared));

    gguf_ident bid;
    TEST_ASSERT(bcq_read_ident(bcq1, &bid) && !strcmp(bid.arch, "qwen4_moe") && bid.width == 2048);
    TEST_ASSERT(bcq_read_ident(bcq2, &bid) && !strcmp(bid.arch, "muse_glimmer") && bid.width == 6656);

    /* CLI option handling: -m <folder-of-BCQ-models> converts to --models-dir (unloaded start);
     * -m <single-BCQ-dir> stays a single model; --models-dir without -m starts unloaded. */
    {
        char *a1[] = {"p36-server", "-m", root};
        server_config c1 = parse_options(3, a1);
        TEST_ASSERT(c1.n_models_dirs == 1 && !strcmp(c1.models_dirs[0], root));
        TEST_ASSERT(c1.engine.model_path == NULL);

        char *a2[] = {"p36-server", "-m", bcq1};
        server_config c2 = parse_options(3, a2);
        TEST_ASSERT(c2.n_models_dirs == 0 && c2.engine.model_path && !strcmp(c2.engine.model_path, bcq1));

        char *a3[] = {"p36-server", "--models-dir", root};
        server_config c3 = parse_options(3, a3);
        TEST_ASSERT(c3.n_models_dirs == 1 && !strcmp(c3.models_dirs[0], root));
        TEST_ASSERT(c3.engine.model_path == NULL);

        char *a4[] = {"p36-server", "--models-dir", root, "-m", bcq1};
        server_config c4 = parse_options(5, a4);
        TEST_ASSERT(c4.n_models_dirs == 1 && c4.engine.model_path && !strcmp(c4.engine.model_path, bcq1));
    }

    /* Catalog HTTP responses: unloaded /v1/models, loading status, single-model GET,
     * unloaded /props, /models/unload (idempotent, unknown -> 404), /models/load errors. */
    server s;
    memset(&s, 0, sizeof(s));
    pthread_mutex_init(&s.mu, NULL);
    pthread_rwlock_init(&s.swap_lock, NULL);
    s.base_ctx_size = 32768;
    s.ctx_size = 32768;
    s.active_ctx_size = 32768;
    s.default_tokens = 32768;
    s.slot_count = 1;
    s.model_initial = -1;
    s.model_current = -1;
    s.model_loading = -1;
    s.model_count = 2;
    s.models = xmalloc(2 * sizeof(*s.models));
    memset(s.models, 0, 2 * sizeof(*s.models));
    s.models[0].id = xstrdup("deckard20-bcq-m");
    s.models[0].path = xstrdup(bcq1);
    s.models[1].id = xstrdup("muse-glimmer-1.5-30b-bcq");
    s.models[1].path = xstrdup(bcq2);

    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    TEST_ASSERT(send_models(&s, sv[0]));
    close(sv[0]);
    char *resp = read_sock_all(sv[1]);
    close(sv[1]);
    TEST_ASSERT(strstr(resp, "200 OK") != NULL);
    TEST_ASSERT(strstr(resp, "\"id\":\"deckard20-bcq-m\"") != NULL);
    TEST_ASSERT(strstr(resp, "\"id\":\"muse-glimmer-1.5-30b-bcq\"") != NULL);
    TEST_ASSERT(strstr(resp, "\"status\":{\"value\":\"unloaded\"}") != NULL);
    free(resp);

    /* Loading state reported on the model being loaded. */
    s.model_loading = 1;
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    TEST_ASSERT(send_catalog_model(&s, sv[0], "muse-glimmer-1.5-30b-bcq"));
    close(sv[0]);
    resp = read_sock_all(sv[1]);
    close(sv[1]);
    TEST_ASSERT(strstr(resp, "200 OK") != NULL);
    TEST_ASSERT(strstr(resp, "\"status\":{\"value\":\"loading\"}") != NULL);
    free(resp);
    s.model_loading = -1;

    /* Unloaded /props succeeds without dereferencing s->engine. */
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    TEST_ASSERT(send_props(&s, sv[0]));
    close(sv[0]);
    resp = read_sock_all(sv[1]);
    close(sv[1]);
    TEST_ASSERT(strstr(resp, "200 OK") != NULL);
    TEST_ASSERT(strstr(resp, "\"n_ctx\":32768") != NULL);
    TEST_ASSERT(strstr(resp, "\"model_alias\":\"\"") != NULL);
    free(resp);

    /* POST /models/unload: empty body or matching unloaded id -> 200 success; unknown -> 404. */
    http_request hr;
    memset(&hr, 0, sizeof(hr));
    hr.body = "{}";
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    TEST_ASSERT(handle_model_unload(&s, sv[0], &hr));
    close(sv[0]);
    resp = read_sock_all(sv[1]);
    close(sv[1]);
    TEST_ASSERT(strstr(resp, "200 OK") != NULL && strstr(resp, "\"success\":true") != NULL);
    free(resp);

    hr.body = "{\"model\":\"deckard20-bcq-m\"}";
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    TEST_ASSERT(handle_model_unload(&s, sv[0], &hr));
    close(sv[0]);
    resp = read_sock_all(sv[1]);
    close(sv[1]);
    TEST_ASSERT(strstr(resp, "200 OK") != NULL && strstr(resp, "\"unloaded\"") != NULL);
    free(resp);

    hr.body = "{\"model\":\"does-not-exist\"}";
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    TEST_ASSERT(handle_model_unload(&s, sv[0], &hr));
    close(sv[0]);
    resp = read_sock_all(sv[1]);
    close(sv[1]);
    TEST_ASSERT(strstr(resp, "404") != NULL);
    free(resp);

    /* POST /models/load: missing model -> 400; unknown model -> 404. */
    hr.body = "{}";
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    TEST_ASSERT(handle_model_load(&s, sv[0], &hr));
    close(sv[0]);
    resp = read_sock_all(sv[1]);
    close(sv[1]);
    TEST_ASSERT(strstr(resp, "400") != NULL);
    free(resp);

    hr.body = "{\"model\":\"does-not-exist\"}";
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    TEST_ASSERT(handle_model_load(&s, sv[0], &hr));
    close(sv[0]);
    resp = read_sock_all(sv[1]);
    close(sv[1]);
    TEST_ASSERT(strstr(resp, "404") != NULL);
    free(resp);

    server_models_free(&s);
    pthread_rwlock_destroy(&s.swap_lock);
    pthread_mutex_destroy(&s.mu);

    unlink(linkp);
    snprintf(jpath, sizeof(jpath), "%s/bcq.json", bcq1); unlink(jpath);
    snprintf(jpath, sizeof(jpath), "%s/bcq.json", bcq2); unlink(jpath);
    rmdir(bcq1); rmdir(bcq2); rmdir(ple); rmdir(shared); rmdir(root);
}
