/* desk harness: render one OpenAI chat body the way p36-server does and print the prompt text.
 * Usage: qwen4_render_dump qwen4|qwen|muse BODY.json
 *   qwen4 : request profile of a Qwen4 engine (render_qwen4_chat_prompt_text)
 *   muse  : Muse-Glimmer (render_mg_chat_prompt_text; tests/muse_glimmer_render.py)
 *   qwen  : profile of any other engine (the built-in Qwen renderer, unchanged)
 * Image markers are replaced by "<|vision_start|><|image_pad|><|vision_end|>" (the server expands each to the
 * image's token span at tokenization).  Parses the fields parse_chat_request() reads for rendering: messages,
 * tools, tool_choice, reasoning_effort, chat_template_kwargs, think. */
#define P36_SERVER_TEST
#define P36_SERVER_TEST_NO_MAIN
#include "../src/p36_server.c"

static char *slurp(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    buf b = {0};
    char tmp[65536];
    size_t n;
    while ((n = fread(tmp, 1, sizeof(tmp), f)) > 0) buf_append(&b, tmp, n);
    fclose(f);
    return buf_take(&b);
}

int main(int argc, char **argv) {
    if (argc != 3 || (strcmp(argv[1], "qwen4") && strcmp(argv[1], "qwen") && strcmp(argv[1], "muse"))) {
        fprintf(stderr, "usage: %s qwen4|qwen|muse BODY.json\n", argv[0]);
        return 2;
    }
    char *body = slurp(argv[2]);
    if (!body) { fprintf(stderr, "cannot read %s\n", argv[2]); return 2; }
    request r;
    request_init(&r, REQ_CHAT, 64);
    r.qwen4 = !strcmp(argv[1], "qwen4");
    r.muse = !strcmp(argv[1], "muse");
    chat_msgs msgs = {0};
    char *tool_schemas = NULL;
    bool tool_choice_none = false, got_thinking = false, thinking_enabled = true;
    p36_think_mode effort = P36_THINK_HIGH;
    const char *p = body;
    json_ws(&p);
    if (*p != '{') goto bad;
    p++;
    json_ws(&p);
    while (*p && *p != '}') {
        char *key = NULL;
        if (!json_string(&p, &key)) goto bad;
        json_ws(&p);
        if (*p != ':') goto bad;
        p++;
        bool ok = true;
        if (!strcmp(key, "messages")) {
            ok = parse_messages(&p, &msgs);
        } else if (!strcmp(key, "tools")) {
            json_ws(&p);
            const char *start = p;
            ok = parse_tools_value(&p, &tool_schemas, &r.tool_orders);
            if (ok) r.tools_raw = xstrndup(start, (size_t)(p - start));
        } else if (!strcmp(key, "tool_choice")) {
            json_ws(&p);
            if (*p == '"') {
                char *c = NULL;
                ok = json_string(&p, &c);
                tool_choice_none = ok && !strcmp(c, "none");
                free(c);
            } else ok = json_skip_value(&p);
        } else if (!strcmp(key, "reasoning_effort")) {
            ok = parse_reasoning_effort_value(&p, &effort);
        } else if (!strcmp(key, "chat_template_kwargs")) {
            ok = parse_chat_template_kwargs_ex(&p, &thinking_enabled, &got_thinking,
                                               &r.preserve_thinking, &effort, &r);
        } else if (!strcmp(key, "think")) {
            ok = json_bool(&p, &thinking_enabled);
        } else {
            ok = json_skip_value(&p);
        }
        free(key);
        if (!ok) goto bad;
        json_ws(&p);
        if (*p == ',') p++;
        json_ws(&p);
    }
    r.has_tools = tool_schemas && tool_schemas[0] && !tool_choice_none;
    apply_chat_thinking_controls(&msgs, &thinking_enabled);
    r.think_mode = think_mode_from_enabled(thinking_enabled, think_mode_from_budget(&r, effort));
    char err[256] = {0};
    char *text = render_request_chat_prompt_text(&r, &msgs, r.has_tools ? tool_schemas : NULL,
                                                 err, sizeof(err));
    if (!text) { fprintf(stderr, "render failed: %s\n", err); return 1; }
    /* image markers -> the vision span placeholder, in message order */
    buf out = {0};
    const char *cur = text;
    for (int i = 0; i < msgs.len; i++) {
        for (size_t k = 0; k < msgs.v[i].images.len; k++) {
            const char *mk = strstr(cur, msgs.v[i].images.v[k].marker);
            if (!mk) { fprintf(stderr, "image marker lost\n"); return 1; }
            buf_append(&out, cur, (size_t)(mk - cur));
            buf_puts(&out, "<|vision_start|><|image_pad|><|vision_end|>");
            cur = mk + strlen(msgs.v[i].images.v[k].marker);
        }
    }
    buf_puts(&out, cur);
    fwrite(out.ptr, 1, out.len, stdout);
    buf_free(&out);
    free(text);
    free(tool_schemas);
    chat_msgs_free(&msgs);
    request_free(&r);
    free(body);
    return 0;
bad:
    fprintf(stderr, "invalid body\n");
    return 1;
}
