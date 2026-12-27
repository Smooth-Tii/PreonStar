/* unit tests: tool-schema order, context-length error shape, Anthropic/OpenAI streaming.
 * Split out of server_18_parse_options.inc (textual include, order matters: see MAP.md). */
static int test_failures = 0;

static void test_assert(bool cond, const char *file, int line, const char *expr) {
    if (cond) return;
    fprintf(stderr, "%s:%d: assertion failed: %s\n", file, line, expr);
    test_failures++;
}

#define TEST_ASSERT(expr) test_assert((expr), __FILE__, __LINE__, #expr)

static void test_tool_schema_order_from_anthropic_schema(void) {
    tool_schema_orders orders = {0};
    tool_schema_orders_add_json(&orders,
        "{\"name\":\"bash\",\"input_schema\":{\"type\":\"object\",\"properties\":{"
        "\"command\":{\"type\":\"string\"},"
        "\"description\":{\"type\":\"string\"}}}}");
    const tool_schema_order *order = tool_schema_orders_find(&orders, "bash");
    TEST_ASSERT(order != NULL);
    TEST_ASSERT(order && order->len == 2);
    TEST_ASSERT(order && !strcmp(order->prop[0], "command"));
    TEST_ASSERT(order && !strcmp(order->prop[1], "description"));
    tool_schema_orders_free(&orders);
}

static void test_tool_schema_order_from_openai_tools(void) {
    const char *json =
        "[{\"type\":\"function\",\"function\":{\"name\":\"edit\",\"parameters\":{"
        "\"type\":\"object\",\"properties\":{"
        "\"filePath\":{\"type\":\"string\"},"
        "\"oldString\":{\"type\":\"string\"},"
        "\"newString\":{\"type\":\"string\"}}}}}]";
    const char *p = json;
    char *schemas = NULL;
    tool_schema_orders orders = {0};
    TEST_ASSERT(parse_tools_value(&p, &schemas, &orders));
    TEST_ASSERT(schemas && strstr(schemas, "\"name\":\"edit\""));
    const tool_schema_order *order = tool_schema_orders_find(&orders, "edit");
    TEST_ASSERT(order != NULL);
    TEST_ASSERT(order && order->len == 3);
    TEST_ASSERT(order && !strcmp(order->prop[0], "filePath"));
    TEST_ASSERT(order && !strcmp(order->prop[1], "oldString"));
    TEST_ASSERT(order && !strcmp(order->prop[2], "newString"));
    free(schemas);
    tool_schema_orders_free(&orders);
}

static void test_tool_schemas_minified_and_sorted(void) {
    const char *json =
        "[\n"
        "  {\n"
        "    \"type\": \"function\",\n"
        "    \"function\": {\n"
        "      \"name\": \"write\",\n"
        "      \"description\": \"Write file\",\n"
        "      \"parameters\": {\n"
        "        \"type\": \"object\",\n"
        "        \"properties\": {\n"
        "          \"path\": {\"type\": \"string\"}\n"
        "        }\n"
        "      }\n"
        "    }\n"
        "  },\n"
        "  {\n"
        "    \"name\": \"bash\",\n"
        "    \"input_schema\": {\n"
        "      \"type\": \"object\",\n"
        "      \"properties\": {\n"
        "        \"command\": {\"type\": \"string\"}\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "]";
    const char *p = json;
    char *schemas = NULL;
    tool_schema_orders orders = {0};
    TEST_ASSERT(parse_tools_value(&p, &schemas, &orders));
    TEST_ASSERT(schemas != NULL);
    char *bash_pos = strstr(schemas, "\"name\":\"bash\"");
    char *write_pos = strstr(schemas, "\"name\":\"write\"");
    TEST_ASSERT(bash_pos != NULL);
    TEST_ASSERT(write_pos != NULL);
    TEST_ASSERT(bash_pos < write_pos);
    TEST_ASSERT(strstr(schemas, "    ") == NULL);
    TEST_ASSERT(strstr(schemas, "  ") == NULL);
    free(schemas);
    tool_schema_orders_free(&orders);
}

static tool_calls make_swapped_bash_call(void) {
    tool_calls calls = {0};
    tool_call tc = {0};
    tc.name = xstrdup("bash");
    tc.arguments = xstrdup("{\"description\":\"list files\",\"command\":\"ls -la\",\"timeout\":10}");
    tool_calls_push(&calls, tc);
    return calls;
}

static tool_schema_orders make_bash_order(void) {
    tool_schema_orders orders = {0};
    tool_schema_orders_add_json(&orders,
        "{\"name\":\"bash\",\"input_schema\":{\"type\":\"object\",\"properties\":{"
        "\"command\":{\"type\":\"string\"},"
        "\"description\":{\"type\":\"string\"}}}}");
    return orders;
}

static char *read_socket_text(int fd) {
    buf b = {0};
    char tmp[1024];
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags >= 0) fcntl(fd, F_SETFL, flags | O_NONBLOCK);
    for (;;) {
        ssize_t n = read(fd, tmp, sizeof(tmp));
        if (n > 0) {
            buf_append(&b, tmp, (size_t)n);
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    return buf_take(&b);
}

static void test_context_length_error_uses_protocol_standard_shape(void) {
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.prompt.len = 16;
    TEST_ASSERT(request_exceeds_context(&r, 16));
    TEST_ASSERT(!request_exceeds_context(&r, 17));

    int sv[2] = {-1, -1};
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] >= 0 && sv[1] >= 0) {
        TEST_ASSERT(http_error_context_length_exceeded(sv[0], &r, 16, 16));
        shutdown(sv[0], SHUT_WR);
        char *out = read_socket_text(sv[1]);
        TEST_ASSERT(strstr(out, "HTTP/1.1 400") != NULL);
        TEST_ASSERT(strstr(out, "\"type\":\"invalid_request_error\"") != NULL);
        TEST_ASSERT(strstr(out, "\"code\":\"context_length_exceeded\"") != NULL);
        TEST_ASSERT(strstr(out, "\"param\":\"messages\"") != NULL);
        TEST_ASSERT(strstr(out, "\"n_prompt_tokens\":16") != NULL);
        TEST_ASSERT(strstr(out, "\"n_ctx\":16") != NULL);
        free(out);
        close(sv[0]);
        close(sv[1]);
    }
    request_free(&r);

    request a;
    request_init(&a, REQ_CHAT, 128);
    a.api = API_ANTHROPIC;

    sv[0] = sv[1] = -1;
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] >= 0 && sv[1] >= 0) {
        TEST_ASSERT(http_error_context_length_exceeded(sv[0], &a, 20, 20));
        shutdown(sv[0], SHUT_WR);
        char *out = read_socket_text(sv[1]);
        TEST_ASSERT(strstr(out, "{\"type\":\"error\",\"error\"") != NULL);
        TEST_ASSERT(strstr(out, "\"type\":\"invalid_request_error\"") != NULL);
        TEST_ASSERT(strstr(out, "\"n_prompt_tokens\":20") != NULL);
        free(out);
        close(sv[0]);
        close(sv[1]);
    }
    request_free(&a);
}

static void test_anthropic_live_stream_sends_incremental_blocks(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_ANTHROPIC;
    r.stream = true;
    r.think_mode = P36_THINK_HIGH;
    r.has_tools = true;
    r.tool_orders = make_bash_order();

    anthropic_stream st;
    TEST_ASSERT(anthropic_sse_start_live(sv[0], &r, "msg_test", 10, &st));
    const char *raw1 = "need a tool</think>Hello.\n\n";
    TEST_ASSERT(anthropic_sse_stream_update(sv[0], &r, "msg_test", &st,
                                            raw1, strlen(raw1), false));

    const char *raw =
        "need a tool</think>Hello.\n\n"
        P36_TOOL_CALLS_START "\n";
    TEST_ASSERT(anthropic_sse_stream_update(sv[0], &r, "msg_test", &st,
                                            raw, strlen(raw), false));

    tool_calls calls = make_swapped_bash_call();
    TEST_ASSERT(anthropic_sse_finish_live(sv[0], &r, "msg_test", &st,
                                          raw, strlen(raw), &calls,
                                          "tool_calls", 8));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);

    const char *msg_start = strstr(out, "event: message_start");
    const char *thinking = strstr(out, "\"thinking\":\"need a tool\"");
    const char *signature = strstr(out, "\"type\":\"signature_delta\"");
    const char *text = strstr(out, "\"text\":\"Hello.\"");
    const char *tool = strstr(out, "\"type\":\"tool_use\"");
    const char *stop = strstr(out, "event: message_stop");
    TEST_ASSERT(msg_start != NULL);
    TEST_ASSERT(thinking != NULL);
    TEST_ASSERT(signature != NULL);
    TEST_ASSERT(text != NULL);
    TEST_ASSERT(tool != NULL);
    TEST_ASSERT(stop != NULL);
    TEST_ASSERT(msg_start < thinking);
    TEST_ASSERT(thinking < signature);
    TEST_ASSERT(signature < text);
    TEST_ASSERT(text < tool);
    TEST_ASSERT(tool < stop);
    TEST_ASSERT(strstr(out, P36_TOOL_CALLS_START) == NULL);

    free(out);
    tool_calls_free(&calls);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

/* Print a mismatching capture as a C literal so a golden can be pasted back
 * when the wire format is changed on purpose. */
static bool golden_equal(const char *name, const char *got, const char *want) {
    if (!strcmp(got, want)) return true;
    fprintf(stderr, "golden %s differs; got:\n", name);
    for (const char *p = got; *p; p++) {
        if (*p == '\n') fputs("\\n\"\n\"", stderr);
        else if (*p == '"' || *p == '\\') fprintf(stderr, "\\%c", *p);
        else fputc(*p, stderr);
    }
    fputc('\n', stderr);
    return false;
}

/* Golden: a normal (non-failing) thinking -> text -> tool_use stream must stay
 * byte-identical.  Any SSE termination fix may only change the failure path. */
static void test_anthropic_live_stream_normal_golden(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_ANTHROPIC;
    r.stream = true;
    r.think_mode = P36_THINK_HIGH;
    r.has_tools = true;
    r.tool_orders = make_bash_order();

    anthropic_stream st;
    TEST_ASSERT(anthropic_sse_start_live(sv[0], &r, "msg_g", 10, &st));
    const char *p1 = "need a";
    const char *p2 = "need a tool</think>Hello.\n\n";
    const char *p3 = "need a tool</think>Hello.\n\n" P36_TOOL_CALLS_START "\n";
    TEST_ASSERT(anthropic_sse_stream_update(sv[0], &r, "msg_g", &st, p1, strlen(p1), false));
    TEST_ASSERT(anthropic_sse_stream_update(sv[0], &r, "msg_g", &st, p2, strlen(p2), false));
    TEST_ASSERT(anthropic_sse_stream_update(sv[0], &r, "msg_g", &st, p3, strlen(p3), false));
    tool_calls calls = make_swapped_bash_call();
    TEST_ASSERT(anthropic_sse_finish_live(sv[0], &r, "msg_g", &st, p3, strlen(p3),
                                          &calls, "tool_calls", 8));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    static const char golden[] =
    "event: message_start\n"
    "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_g\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"qwen3.6-35b-a3b\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":10,\"output_tokens\":0,\"cache_read_input_tokens\":0}}}\n"
    "\n"
    "event: content_block_start\n"
    "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}\n"
    "\n"
    "event: content_block_delta\n"
    "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"need a tool\"}}\n"
    "\n"
    "event: content_block_delta\n"
    "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"msg_g\"}}\n"
    "\n"
    "event: content_block_stop\n"
    "data: {\"type\":\"content_block_stop\",\"index\":0}\n"
    "\n"
    "event: content_block_start\n"
    "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n"
    "\n"
    "event: content_block_delta\n"
    "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hello.\"}}\n"
    "\n"
    "event: content_block_stop\n"
    "data: {\"type\":\"content_block_stop\",\"index\":1}\n"
    "\n"
    "event: content_block_start\n"
    "data: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_msg_g_0\",\"name\":\"bash\",\"input\":{}}}\n"
    "\n"
    "event: content_block_delta\n"
    "data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"description\\\":\\\"list files\\\",\\\"command\\\":\\\"ls -la\\\",\\\"timeout\\\":10}\"}}\n"
    "\n"
    "event: content_block_stop\n"
    "data: {\"type\":\"content_block_stop\",\"index\":2}\n"
    "\n"
    "event: message_delta\n"
    "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":8}}\n"
    "\n"
    "event: message_stop\n"
    "data: {\"type\":\"message_stop\"}\n"
    "\n";
    TEST_ASSERT(golden_equal("anthropic_normal", out, golden));
    free(out);
    tool_calls_free(&calls);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

/* SRV-1: a tool call that starts inside <think> and is cut before it is
 * complete must still end the stream: close the thinking block, then send
 * message_delta + message_stop (finish_live used to fail open_block(TEXT)). */
static void test_anthropic_live_stream_incomplete_tool_in_thinking_terminates(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_ANTHROPIC;
    r.stream = true;
    r.think_mode = P36_THINK_HIGH;
    r.has_tools = true;
    r.tool_orders = make_bash_order();

    anthropic_stream st;
    TEST_ASSERT(anthropic_sse_start_live(sv[0], &r, "msg_i", 10, &st));
    const char *raw = "<think>plan it\n" P36_TOOL_CALLS_START "\n"
                      P36_INVOKE_START "bash>\n";
    TEST_ASSERT(anthropic_sse_stream_update(sv[0], &r, "msg_i", &st, raw, strlen(raw), false));
    TEST_ASSERT(anthropic_sse_finish_live(sv[0], &r, "msg_i", &st, raw, strlen(raw),
                                          NULL, "length", 7));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    const char *thinking = strstr(out, "\"thinking\":\"plan it\"");
    const char *sig = strstr(out, "\"type\":\"signature_delta\"");
    const char *stop = strstr(out, "event: message_stop");
    TEST_ASSERT(thinking != NULL);
    TEST_ASSERT(sig != NULL);
    TEST_ASSERT(stop != NULL);
    TEST_ASSERT(strstr(out, "event: message_delta") != NULL);
    TEST_ASSERT(thinking && sig && stop && thinking < sig && sig < stop);
    TEST_ASSERT(strstr(out, P36_TOOL_CALLS_START) == NULL);
    free(out);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

/* A bare <function=NAME> block (no <tool_call> wrapper) becomes a call in the
 * final parse; the live stream must not also send it as content.  When the final
 * parse finds no call, the same text is prose and must reach the client. */
static void openai_bare_function_case(bool is_call) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.think_mode = P36_THINK_HIGH;
    r.has_tools = true;
    r.tool_orders = make_bash_order();
    openai_stream st;
    openai_stream_start(&r, &st);
    const char *raw1 = "<think>t</think>Run it.\n<func";
    const char *raw = "<think>t</think>Run it.\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>";
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "c", &st, raw1, strlen(raw1), false));
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "c", &st, raw, strlen(raw), false));
    tool_calls calls = is_call ? make_swapped_bash_call() : (tool_calls){0};
    TEST_ASSERT(openai_sse_finish_live(sv[0], NULL, &r, "c", &st, raw, strlen(raw), &calls,
                                       is_call ? "tool_calls" : "stop", 10, 8));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(out, "\"content\":\"Run it.\"") != NULL);
    TEST_ASSERT(strstr(out, "<func") == NULL || !is_call);
    TEST_ASSERT(is_call ? strstr(out, "\"tool_calls\"") != NULL : strstr(out, "<function=bash>") != NULL);
    free(out);
    tool_calls_free(&calls);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_openai_stream_bare_function_block(void) {
    openai_bare_function_case(true);
    openai_bare_function_case(false);
}

static void test_openai_tool_stream_sends_incremental_text(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.think_mode = P36_THINK_HIGH;
    r.has_tools = true;
    r.tool_orders = make_bash_order();

    TEST_ASSERT(sse_chunk(sv[0], &r, "chatcmpl_test", NULL, NULL));

    openai_stream st;
    openai_stream_start(&r, &st);
    const char *raw1 = "<think>need a tool</think>Hello.\n\n";
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_test", &st,
                                         raw1, strlen(raw1), false));

    const char *raw =
        "<think>need a tool</think>Hello.\n\n"
        P36_TOOL_CALLS_START "\n";
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_test", &st,
                                         raw, strlen(raw), false));

    tool_calls calls = make_swapped_bash_call();
    TEST_ASSERT(openai_sse_finish_live(sv[0], NULL, &r, "chatcmpl_test", &st,
                                       raw, strlen(raw), &calls,
                                       "tool_calls", 10, 8));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);

    const char *role = strstr(out, "\"role\":\"assistant\"");
    const char *thinking = strstr(out, "\"reasoning_content\":\"need a tool\"");
    const char *text = strstr(out, "\"content\":\"Hello.\"");
    const char *tool = strstr(out, "\"tool_calls\"");
    const char *done = strstr(out, "data: [DONE]");
    TEST_ASSERT(role != NULL);
    TEST_ASSERT(thinking != NULL);
    TEST_ASSERT(text != NULL);
    TEST_ASSERT(tool != NULL);
    TEST_ASSERT(done != NULL);
    TEST_ASSERT(role < thinking);
    TEST_ASSERT(thinking < text);
    TEST_ASSERT(text < tool);
    TEST_ASSERT(tool < done);
    TEST_ASSERT(strstr(out, P36_TOOL_CALLS_START) == NULL);
    TEST_ASSERT(strstr(out, "<think>") == NULL);

    free(out);
    tool_calls_free(&calls);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_openai_chat_stream_splits_reasoning_without_tools(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.think_mode = P36_THINK_HIGH;
    r.has_tools = false;

    TEST_ASSERT(request_uses_structured_stream(&r));
    TEST_ASSERT(request_uses_openai_live_stream(&r));
    TEST_ASSERT(sse_chunk(sv[0], &r, "chatcmpl_title", NULL, NULL));

    openai_stream st;
    openai_stream_start(&r, &st);
    const char *raw1 = "We need to generate a title";
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_title", &st,
                                         raw1, strlen(raw1), false));

    const char *raw2 =
        "We need to generate a title</think>Free disk space check";
    TEST_ASSERT(openai_sse_finish_live(sv[0], NULL, &r, "chatcmpl_title", &st,
                                       raw2, strlen(raw2), NULL,
                                       "stop", 12, 8));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);

    const char *role = strstr(out, "\"role\":\"assistant\"");
    const char *reasoning1 = strstr(out, "\"reasoning_content\":\"We need to generate \"");
    const char *reasoning2 = strstr(out, "\"reasoning_content\":\"a title\"");
    const char *content = strstr(out, "\"content\":\"Free disk space check\"");
    const char *done = strstr(out, "data: [DONE]");
    TEST_ASSERT(role != NULL);
    TEST_ASSERT(reasoning1 != NULL);
    TEST_ASSERT(reasoning2 != NULL);
    TEST_ASSERT(content != NULL);
    TEST_ASSERT(done != NULL);
    TEST_ASSERT(role < reasoning1);
    TEST_ASSERT(reasoning1 < reasoning2);
    TEST_ASSERT(reasoning2 < content);
    TEST_ASSERT(content < done);
    TEST_ASSERT(strstr(out, "\"content\":\"We need to generate a title") == NULL);
    TEST_ASSERT(strstr(out, "</think>") == NULL);

    free(out);
    openai_stream_free(&st);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_openai_qwen_tool_stream_sends_answer_before_finish(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.think_mode = P36_THINK_HIGH;
    r.has_tools = true;

    openai_stream st;
    openai_stream_start(&r, &st);
    const char *partial = "<think>first pass</thi";
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_second_think",
                                         &st, partial, strlen(partial), false));
    const char *complete = "<think>first pass</think>first answer chunk";
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_second_think",
                                         &st, complete, strlen(complete), false));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(out, "\"reasoning_content\":") != NULL);
    TEST_ASSERT(strstr(out, "\"content\":\"first answer chunk\"") != NULL);
    TEST_ASSERT(strstr(out, "</thi") == NULL);
    TEST_ASSERT(strstr(out, "[DONE]") == NULL);
    free(out);
    openai_stream_free(&st);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_anthropic_qwen_tool_stream_sends_answer_before_finish(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_ANTHROPIC;
    r.stream = true;
    r.think_mode = P36_THINK_HIGH;
    r.has_tools = true;

    anthropic_stream st;
    TEST_ASSERT(anthropic_sse_start_live(sv[0], &r, "msg_second_think", 5, &st));
    const char *partial = "first pass</thi";
    TEST_ASSERT(anthropic_sse_stream_update(sv[0], &r, "msg_second_think",
                                            &st, partial, strlen(partial), false));
    const char *complete = "first pass</think>first answer chunk";
    TEST_ASSERT(anthropic_sse_stream_update(sv[0], &r, "msg_second_think",
                                            &st, complete, strlen(complete), false));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(out, "\"thinking\":") != NULL);
    TEST_ASSERT(strstr(out, "\"text\":\"first answer chunk\"") != NULL);
    TEST_ASSERT(strstr(out, "</thi") == NULL);
    TEST_ASSERT(strstr(out, "message_stop") == NULL);
    free(out);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_openai_tool_stream_sends_partial_arguments(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.think_mode = P36_THINK_NONE;
    r.has_tools = true;
    r.tool_orders = make_bash_order();

    TEST_ASSERT(sse_chunk(sv[0], &r, "chatcmpl_partial_tool", NULL, NULL));

    openai_stream st;
    openai_stream_start(&r, &st);
    const char *raw =
        "Before.\n\n"
        P36_TOOL_CALLS_START "\n"
        P36_INVOKE_START "bash>\n"
        P36_PARAM_START "command>\necho partial";
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_partial_tool", &st,
                                         raw, strlen(raw), false));

    const char *raw_complete =
        "Before.\n\n"
        P36_TOOL_CALLS_START "\n"
        P36_INVOKE_START "bash>\n"
        P36_PARAM_START "command>\necho partial done" P36_PARAM_END "\n"
        P36_INVOKE_END "\n"
        P36_TOOL_CALLS_END;
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_partial_tool", &st,
                                         raw_complete, strlen(raw_complete), false));

    char *parsed_content = NULL;
    char *parsed_reasoning = NULL;
    tool_calls calls = {0};
    TEST_ASSERT(parse_generated_message(raw_complete, &parsed_content, &parsed_reasoning, &calls));
    TEST_ASSERT(calls.len == 1);
    apply_openai_stream_tool_ids(&calls, &st);
    TEST_ASSERT(calls.v[0].id != NULL);
    TEST_ASSERT(!strncmp(calls.v[0].id, "call_", 5));
    TEST_ASSERT(openai_sse_finish_live(sv[0], NULL, &r, "chatcmpl_partial_tool", &st,
                                       raw_complete, strlen(raw_complete), &calls,
                                       "tool_calls", 10, 4));

    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);

    const char *text = strstr(out, "\"content\":\"Before.\"");
    const char *tool = strstr(out, "\"tool_calls\"");
    const char *key = strstr(out, "\\\"command\\\":\\\"");
    const char *arguments = strstr(out, "\"arguments\":\"echo partial done\"");
    int tool_id_count = 0;
    for (const char *p = out; (p = strstr(p, "\"id\":\"call_")) != NULL; p++) tool_id_count++;
    TEST_ASSERT(text != NULL);
    TEST_ASSERT(tool != NULL);
    TEST_ASSERT(key != NULL);
    TEST_ASSERT(arguments != NULL);
    TEST_ASSERT(strstr(out, calls.v[0].id) != NULL);
    TEST_ASSERT(text < tool);
    TEST_ASSERT(tool < arguments);
    TEST_ASSERT(tool_id_count == 1);
    TEST_ASSERT(strstr(out, P36_TOOL_CALLS_START) == NULL);
    TEST_ASSERT(strstr(out, P36_PARAM_START) == NULL);

    free(out);
    free(parsed_content);
    free(parsed_reasoning);
    tool_calls_free(&calls);
    openai_stream_free(&st);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_openai_tool_stream_waits_for_incomplete_tool_tags(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.think_mode = P36_THINK_NONE;
    r.has_tools = true;

    openai_stream st;
    openai_stream_start(&r, &st);
    const char *raw_invoke = P36_TOOL_CALLS_START "\n" P36_INVOKE_START;
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_incomplete_tool", &st,
                                         raw_invoke, strlen(raw_invoke), false));
    TEST_ASSERT(st.mode == OPENAI_STREAM_TOOL);
    TEST_ASSERT(st.tool.state == OPENAI_TOOL_BETWEEN_INVOKES);

    const char *raw_param =
        P36_TOOL_CALLS_START "\n"
        P36_INVOKE_START "bash>\n"
        P36_PARAM_START;
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_incomplete_tool", &st,
                                         raw_param, strlen(raw_param), false));
    TEST_ASSERT(st.mode == OPENAI_STREAM_TOOL);
    TEST_ASSERT(st.tool.state == OPENAI_TOOL_BETWEEN_PARAMS);

    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(out, "\"name\":\"bash\"") != NULL);
    TEST_ASSERT(strstr(out, P36_PARAM_START) == NULL);

    free(out);
    openai_stream_free(&st);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_openai_tool_stream_sends_partial_raw_arguments(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.think_mode = P36_THINK_NONE;
    r.has_tools = true;

    openai_stream st;
    openai_stream_start(&r, &st);
    const char *raw =
        P36_TOOL_CALLS_START "\n"
        P36_INVOKE_START "edit>\n"
        P36_PARAM_START "edits>\n[1,2,3]\n" P36_PARAM_END "\n"
        P36_INVOKE_END "\n"
        P36_TOOL_CALLS_END;
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_raw_tool", &st,
                                         raw, strlen(raw), false));

    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);

    TEST_ASSERT(strstr(out, "\"name\":\"edit\"") != NULL);
    TEST_ASSERT(strstr(out, "\\\"edits\\\":") != NULL);
    TEST_ASSERT(strstr(out, "\"arguments\":\"[1,2,3]\"") != NULL);
    TEST_ASSERT(strstr(out, P36_TOOL_CALLS_START) == NULL);

    free(out);
    openai_stream_free(&st);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_openai_tool_stream_preserves_ampersands(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.think_mode = P36_THINK_NONE;
    r.has_tools = true;

    openai_stream st;
    openai_stream_start(&r, &st);
    const char *raw_partial =
        P36_TOOL_CALLS_START "\n"
        P36_INVOKE_START "bash>\n"
        P36_PARAM_START "command>\necho &";
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_entity_tool", &st,
                                         raw_partial, strlen(raw_partial), false));

    const char *raw_complete =
        P36_TOOL_CALLS_START "\n"
        P36_INVOKE_START "bash>\n"
        P36_PARAM_START "command>\necho & done\n" P36_PARAM_END "\n"
        P36_INVOKE_END "\n"
        P36_TOOL_CALLS_END;
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_entity_tool", &st,
                                         raw_complete, strlen(raw_complete), false));

    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);

    TEST_ASSERT(strstr(out, "\"arguments\":\"echo & done\"") != NULL);

    free(out);
    openai_stream_free(&st);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_openai_tool_stream_holds_partial_utf8_arguments(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.think_mode = P36_THINK_NONE;
    r.has_tools = true;

    openai_stream st;
    openai_stream_start(&r, &st);
    const char prefix[] =
        P36_TOOL_CALLS_START "\n"
        P36_INVOKE_START "write>\n"
        P36_PARAM_START "content>\nflag ";
    const char suffix[] =
        " done" P36_PARAM_END "\n"
        P36_INVOKE_END "\n"
        P36_TOOL_CALLS_END;
    const char flag_utf8[] = {(char)0xf0, (char)0x9f, (char)0x9a, (char)0xa9, 0};
    const char replacement[] = {(char)0xef, (char)0xbf, (char)0xbd, 0};

    buf partial = {0};
    buf_append(&partial, prefix, strlen(prefix));
    buf_putc(&partial, (char)0xf0);
    buf_putc(&partial, (char)0x9f);
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_utf8_tool", &st,
                                         partial.ptr, partial.len, false));

    buf complete = {0};
    buf_append(&complete, prefix, strlen(prefix));
    buf_append(&complete, flag_utf8, 4);
    buf_append(&complete, suffix, strlen(suffix));
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_utf8_tool", &st,
                                         complete.ptr, complete.len, false));

    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);

    TEST_ASSERT(strstr(out, flag_utf8) != NULL);
    TEST_ASSERT(strstr(out, replacement) == NULL);

    free(out);
    buf_free(&partial);
    buf_free(&complete);
    openai_stream_free(&st);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_openai_tool_stream_handles_multiple_calls(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.think_mode = P36_THINK_NONE;
    r.has_tools = true;

    openai_stream st;
    openai_stream_start(&r, &st);
    const char *raw =
        P36_TOOL_CALLS_START "\n"
        P36_INVOKE_START "read>\n"
        P36_PARAM_START "path>\na.c\n" P36_PARAM_END "\n"
        P36_INVOKE_END "\n"
        P36_TOOL_CALLS_END "\n"
        P36_TOOL_CALLS_START "\n"
        P36_INVOKE_START "bash>\n"
        P36_PARAM_START "command>\nwc -l a.c\n" P36_PARAM_END "\n"
        P36_INVOKE_END "\n"
        P36_TOOL_CALLS_END;
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_multi_tool", &st,
                                         raw, strlen(raw), false));

    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);

    int tool_id_count = 0;
    for (const char *p = out; (p = strstr(p, "\"id\":\"call_")) != NULL; p++) tool_id_count++;
    TEST_ASSERT(tool_id_count == 2);
    TEST_ASSERT(strstr(out, "\"name\":\"read\"") != NULL);
    TEST_ASSERT(strstr(out, "\"name\":\"bash\"") != NULL);
    TEST_ASSERT(strstr(out, "\\\"path\\\":") != NULL);
    TEST_ASSERT(strstr(out, "\\\"command\\\":") != NULL);

    free(out);
    openai_stream_free(&st);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

/* A stop hit ends the reply, but a character cut right before the stop string
 * must still be held, or the stream sends U+FFFD that the non-stream reply drops. */
static void test_stop_hit_holds_partial_utf8(void) {
    stop_list stops = {0};
    const char *json = "[\"STOP\"]";
    TEST_ASSERT(parse_stop(&json, &stops));

    const char cut[] = {'h', 'i', ' ', (char)0xe4, (char)0xb8, 'S', 'T', 'O', 'P', 0};
    const char done[] = {'h', 'i', ' ', (char)0xc3, (char)0xa9, 'S', 'T', 'O', 'P', 0};
    bool hit = false;
    size_t stop_pos = 0;

    size_t n = stream_send_len(&stops, cut, strlen(cut), 0, 0, &hit, &stop_pos);
    TEST_ASSERT(hit && stop_pos == strlen("hi \xe4\xb8"));
    TEST_ASSERT(n == strlen("hi "));

    n = stream_send_len(&stops, done, strlen(done), 0, 0, &hit, &stop_pos);
    TEST_ASSERT(hit && stop_pos == strlen("hi \xc3\xa9"));
    TEST_ASSERT(n == strlen("hi \xc3\xa9"));

    stop_list_clear(&stops);
    free(stops.v);
}

static void test_streaming_holds_partial_utf8(void) {
    const char partial[] = {'A', ' ', (char)0xf0, (char)0x9f, 0};
    const char complete[] = {'A', ' ', (char)0xf0, (char)0x9f,
                             (char)0x9a, (char)0xa9, ' ', 'd', 'o', 'n', 'e', 0};
    const char flag_done[] = {(char)0xf0, (char)0x9f,
                              (char)0x9a, (char)0xa9, ' ', 'd', 'o', 'n', 'e', 0};
    const char replacement[] = {(char)0xef, (char)0xbf, (char)0xbd, 0};

    TEST_ASSERT(utf8_stream_safe_len(partial, 0, strlen(partial), false) == 2);
    TEST_ASSERT(utf8_stream_safe_len(complete, 0, strlen(complete), false) == strlen(complete));

    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;

    request r;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.think_mode = P36_THINK_NONE;

    openai_stream st;
    openai_stream_start(&r, &st);
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_utf8", &st,
                                         partial, strlen(partial), false));
    TEST_ASSERT(openai_sse_stream_update(sv[0], NULL, &r, "chatcmpl_utf8", &st,
                                         complete, strlen(complete), false));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);

    TEST_ASSERT(strstr(out, "\"content\":\"A \"") != NULL);
    TEST_ASSERT(strstr(out, flag_done) != NULL);
    TEST_ASSERT(strstr(out, replacement) == NULL);

    free(out);
    openai_stream_free(&st);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}

static void test_json_escape_keeps_utf8_valid(void) {
#define FFFD "\xef\xbf\xbd"
    static const struct { const char *in, *out; } cases[] = {
        {"a\"\n\x01", "\"a\\\"\\n\\u0001\""},
        /* Valid text of every length passes unchanged, including the limits. */
        {"\xc2\x80\xed\x95\x9c\xed\x9f\xbf\xee\x80\x80\xf0\x9f\x98\x80\xf4\x8f\xbf\xbf",
         "\"\xc2\x80\xed\x95\x9c\xed\x9f\xbf\xee\x80\x80\xf0\x9f\x98\x80\xf4\x8f\xbf\xbf\""},
        /* Cut characters: one replacement each. */
        {"\xed\x95\x9c\xed\x95", "\"\xed\x95\x9c" FFFD "\""},
        {"\xf0\x9f\x98", "\"" FFFD "\""},
        {"\xf0\x9f" "A", "\"" FFFD "A\""},
        {"\xed\x95\xed\x95\x9c", "\"" FFFD "\xed\x95\x9c\""},
        {"\xed\"", "\"" FFFD "\\\"\""},
        /* Stray continuation, overlong, surrogate, above U+10FFFF, never valid. */
        {"\x9c", "\"" FFFD "\""},
        {"\xc0\xaf", "\"" FFFD FFFD "\""},
        {"\xe0\x9f\xbf", "\"" FFFD FFFD FFFD "\""},
        {"\xed\xa0\x80", "\"" FFFD FFFD FFFD "\""},
        {"\xf4\x90\x80\x80", "\"" FFFD FFFD FFFD FFFD "\""},
        {"\xff", "\"" FFFD "\""},
    };
#undef FFFD
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        buf a = {0}, b = {0};
        json_escape(&a, cases[i].in);
        json_escape_n(&b, cases[i].in, strlen(cases[i].in));
        TEST_ASSERT(!strcmp(a.ptr, cases[i].out));
        TEST_ASSERT(!strcmp(b.ptr, cases[i].out));
        buf_free(&a);
        buf_free(&b);
    }
    /* The length bounds the read: the third byte is outside the fragment. */
    buf c = {0};
    json_escape_fragment_n(&c, "\xed\x95\x9c", 2);
    TEST_ASSERT(!strcmp(c.ptr, "\xef\xbf\xbd"));
    buf_free(&c);
}

static void test_prompt_progress_parse_and_sse(void) {
    request r;
    char err[160];

    TEST_ASSERT(parse_chat_request(NULL, NULL,
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,\"return_progress\":true}",
        128, 4096, &r, err, sizeof(err)));
    TEST_ASSERT(r.stream && r.return_progress);
    request_free(&r);

    TEST_ASSERT(parse_chat_request(NULL, NULL,
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true}",
        128, 4096, &r, err, sizeof(err)));
    TEST_ASSERT(r.stream && !r.return_progress);
    request_free(&r);

    TEST_ASSERT(!parse_chat_request(NULL, NULL,
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"return_progress\":\"yes\"}",
        128, 4096, &r, err, sizeof(err)));

    TEST_ASSERT(parse_completion_request(NULL, NULL,
        "{\"prompt\":\"hi\",\"stream\":true,\"return_progress\":true}",
        128, 4096, &r, err, sizeof(err)));
    TEST_ASSERT(r.stream && r.return_progress);
    request_free(&r);

    TEST_ASSERT(!parse_completion_request(NULL, NULL,
        "{\"prompt\":\"hi\",\"return_progress\":123}",
        128, 4096, &r, err, sizeof(err)));

    TEST_ASSERT(parse_responses_request(NULL, NULL,
        "{\"input\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true,\"return_progress\":true}",
        128, 4096, &r, err, sizeof(err)));
    TEST_ASSERT(r.stream && r.return_progress);
    request_free(&r);

    TEST_ASSERT(!parse_responses_request(NULL, NULL,
        "{\"input\":[{\"role\":\"user\",\"content\":\"hi\"}],\"return_progress\":0}",
        128, 4096, &r, err, sizeof(err)));

    /* Chat SSE with return_progress=true emits llama.cpp prompt_progress JSON */
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.return_progress = true;
    TEST_ASSERT(sse_prompt_progress_chunk(sv[0], &r, "chatcmpl_prog", 100, 20, 60, 12.5));
    TEST_ASSERT(sse_prompt_progress_chunk(sv[0], &r, "chatcmpl_prog", 100, 20, 150, 25.0));
    shutdown(sv[0], SHUT_WR);
    char *out = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(out, "\"object\":\"chat.completion.chunk\"") != NULL);
    TEST_ASSERT(strstr(out, "\"prompt_progress\":{\"total\":100,\"cache\":20,\"processed\":60,\"time_ms\":12.5}") != NULL);
    TEST_ASSERT(strstr(out, "\"prompt_progress\":{\"total\":100,\"cache\":20,\"processed\":100,\"time_ms\":25.0}") != NULL);
    free(out);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);

    /* Completion SSE with return_progress=true emits text_completion prompt_progress */
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;
    request_init(&r, REQ_COMPLETION, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.return_progress = true;
    TEST_ASSERT(sse_prompt_progress_chunk(sv[0], &r, "cmpl_prog", 80, 0, 80, 5.0));
    shutdown(sv[0], SHUT_WR);
    out = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(out, "\"object\":\"text_completion\"") != NULL);
    TEST_ASSERT(strstr(out, "\"prompt_progress\":{\"total\":80,\"cache\":0,\"processed\":80,\"time_ms\":5.0}") != NULL);
    free(out);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);

    /* Gated off when return_progress=false or non-OpenAI API */
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;
    request_init(&r, REQ_CHAT, 128);
    r.api = API_OPENAI;
    r.stream = true;
    r.return_progress = false;
    TEST_ASSERT(sse_prompt_progress_chunk(sv[0], &r, "chatcmpl_off", 100, 0, 50, 10.0));
    r.api = API_ANTHROPIC;
    r.return_progress = true;
    TEST_ASSERT(sse_prompt_progress_chunk(sv[0], &r, "msg_off", 100, 0, 50, 10.0));
    r.api = API_OPENAI;
    r.return_progress = false;
    TEST_ASSERT(sse_chunk(sv[0], &r, "chatcmpl_off", "ok", NULL));
    TEST_ASSERT(sse_done(sv[0], &r, "chatcmpl_off", 10, 1));
    shutdown(sv[0], SHUT_WR);
    out = read_socket_text(sv[1]);
    TEST_ASSERT(strstr(out, "prompt_progress") == NULL);
    TEST_ASSERT(strstr(out, "\"content\":\"ok\"") != NULL);
    free(out);
    request_free(&r);
    close(sv[0]);
    close(sv[1]);
}
