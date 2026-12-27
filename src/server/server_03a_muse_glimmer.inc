/* ---- Muse-Glimmer: prompt renderer and output translator ----
 * Reference: chat_template.jinja of meta-models/Muse-Glimmer-1.5-30B. The template needs macros, which p36_jinja does
 * not have. Every message is "<|start|>ROLE[ to=RECIPIENT]<|message|>BODY<|eom|>" (the turn continues) or "...<|eot|>"
 * (the turn ends). Recipients of the assistant: self (reasoning), commentary, user, or a tool name. */

/* esc(): caller text can never become a control token or a media placeholder. */
static void mg_esc(buf *b, const char *s) {
    for (s = s ? s : ""; *s; s++) {
        buf_putc(b, *s);
        if (*s == '<' && (s[1] == '|' || !strncmp(s, "<image>", 7) || !strncmp(s, "<video>", 7))) buf_putc(b, ' ');
    }
}

static void mg_esc_header(buf *b, const char *s) {
    buf t = {0};
    mg_esc(&t, s);
    for (size_t i = 0; i < t.len; i++) buf_putc(b, t.ptr[i] == '\r' || t.ptr[i] == '\n' ? ' ' : t.ptr[i]);
    buf_free(&t);
}

static void mg_esc_attr(buf *b, const char *s) {
    buf t = {0};
    mg_esc_header(&t, s);
    for (size_t i = 0; i < t.len; i++) {
        switch (t.ptr[i]) {
        case '&': buf_puts(b, "&amp;"); break;
        case '"': buf_puts(b, "&quot;"); break;
        case '\'': buf_puts(b, "&#39;"); break;
        case '<': buf_puts(b, "&lt;"); break;
        case '>': buf_puts(b, "&gt;"); break;
        default: buf_putc(b, t.ptr[i]);
        }
    }
    buf_free(&t);
}

/* Instructions: "reasoning effort" becomes "reasoning strength", as in the template. */
static char *mg_instructions(const char *s) {
    static const char *const from[] = {"Reasoning effort", "Reasoning Effort", "reasoning effort", "REASONING EFFORT"};
    static const char *const to[] = {"Reasoning strength", "Reasoning Strength", "reasoning strength", "REASONING STRENGTH"};
    buf out = {0};
    while (*s) {
        size_t k = 0;
        while (k < 4 && strncmp(s, from[k], 16)) k++;
        if (k < 4) {
            buf_puts(&out, to[k]);
            s += 16;
        } else {
            buf_putc(&out, *s++);
        }
    }
    return buf_take(&out);
}

static void mg_put_tool_arguments(buf *b, const char *arguments) {
    const char *p = arguments ? arguments : "";
    json_ws(&p);
    if (*p != '{') return;
    p++;
    json_ws(&p);
    while (*p && *p != '}') {
        char *key = NULL, *val = NULL;
        bool ok = json_string(&p, &key);
        if (ok) json_ws(&p);
        ok = ok && *p == ':';
        if (ok) p++;
        ok = ok && json_raw_value(&p, &val);
        if (ok) {
            const char *v = val;
            char *s = NULL;
            buf dumped = {0};
            json_ws(&v);
            if (*v == '"') json_string(&v, &s);
            else py_json_dump_raw(&dumped, v);
            buf_puts(b, "<atem:parameter name=\"");
            mg_esc_attr(b, key);
            buf_puts(b, "\">");
            mg_esc(b, s ? s : dumped.ptr);
            buf_puts(b, "</atem:parameter>\n");
            free(s);
            buf_free(&dumped);
        }
        free(key);
        free(val);
        if (!ok) return;
        json_ws(&p);
        if (*p == ',') p++;
        json_ws(&p);
    }
}

static void mg_put_tool_calls(buf *b, const tool_calls *calls, const char *end_token) {
    for (int i = 0; i < calls->len; i++) {
        const char *name = calls->v[i].name ? calls->v[i].name : "";
        buf_puts(b, "<|start|>assistant to=");
        mg_esc_header(b, name);
        buf_puts(b, "<|message|><atem:function_calls>\n<atem:invoke name=\"");
        mg_esc_attr(b, name);
        buf_puts(b, "\">\n");
        mg_put_tool_arguments(b, calls->v[i].arguments);
        buf_puts(b, "</atem:invoke>\n</atem:function_calls>");
        buf_puts(b, i + 1 == calls->len ? end_token : "<|eom|>");
    }
}

static bool mg_json_has_key(const char *object, const char *want) {
    const char *p = object;
    json_ws(&p);
    if (*p != '{') return false;
    p++;
    json_ws(&p);
    while (*p && *p != '}') {
        char *key = NULL;
        bool ok = json_string(&p, &key);
        const bool hit = ok && !strcmp(key, want);
        free(key);
        if (hit) return true;
        if (ok) json_ws(&p);
        if (!ok || *p != ':') return false;
        p++;
        if (!json_skip_value(&p)) return false;
        json_ws(&p);
        if (*p == ',') p++;
        json_ws(&p);
    }
    return false;
}

/* render_tool_defs(): tool_schemas holds one function schema per line. first_name receives the first tool's name. */
static void mg_put_tools(buf *b, const char *tool_schemas, char **first_name) {
    buf_puts(b,
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
        "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n"
        "</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
        "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed "
        "with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n"
        "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas");
    for (const char *line = tool_schemas; *line;) {
        const char *nl = strchr(line, '\n');
        const size_t len = nl ? (size_t)(nl - line) : strlen(line);
        char *name = NULL, *desc = NULL, *params = NULL;
        if (len) tool_schema_fields(line, len, &name, &desc, &params);
        if (name) {
            buf fn = {0}, schema = {0};
            const char *p = params ? params : "";
            if (!py_json_dump_raw(&schema, p) || schema.len < 2 || schema.ptr[0] != '{' || !strcmp(schema.ptr, "{}")) {
                buf_free(&schema);
                schema = (buf){0};
                buf_puts(&schema, "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
            } else if (!mg_json_has_key(p, "additionalProperties")) {
                schema.ptr[--schema.len] = '\0';
                buf_puts(&schema, ", \"additionalProperties\": false}");
            }
            buf_puts(&fn, "\n{\"name\": ");
            py_json_put_string(&fn, name);
            buf_puts(&fn, ", \"description\": ");
            py_json_put_string(&fn, desc);
            buf_puts(&fn, ", \"parameters\": ");
            buf_puts(&fn, schema.ptr);
            buf_putc(&fn, '}');
            mg_esc(b, fn.ptr);
            buf_free(&fn);
            buf_free(&schema);
            if (!*first_name) *first_name = xstrdup(name);
        }
        free(name);
        free(desc);
        free(params);
        if (!nl) break;
        line = nl + 1;
    }
    buf_puts(b,
        "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as "
        "its own message (one tool call per message) in consecutive messages, as shown below:\n"
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than "
        "`example_tool_name_1.example_function_name_1`)\n\n"
        "to=example_tool_name_1.example_function_name_1\n\n"
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
        "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "to=example_tool_name_2.example_function_name_2\n\n"
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
        "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n"
        "\"multiple\" lines\n</atem:parameter>\n"
        "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "Tool Use Constraints:\n"
        "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across "
        "separate messages in the same assistant turn, one per message.");
}

static const char *mg_reasoning_strength(p36_think_mode mode) {
    switch (mode) {
    case P36_THINK_NONE:
    case P36_THINK_LOW: return "8";
    case P36_THINK_MEDIUM: return "32";
    case P36_THINK_XHIGH:
    case P36_THINK_MAX: return "512";
    default: return "256";
    }
}

static void mg_put_tool_result(buf *b, const char *name, const char *content) {
    buf_puts(b, "<|start|>tool ");
    mg_esc_header(b, name);
    buf_puts(b, "<|message|><tool_output name=\"");
    mg_esc_attr(b, name);
    buf_puts(b, "\">\n");
    mg_esc(b, content);
    buf_puts(b, "\n</tool_output><|eot|>");
}

static void mg_put_message(buf *b, const char *header, const char *content, const char *end_token) {
    buf_puts(b, "<|start|>");
    buf_puts(b, header);
    buf_puts(b, "<|message|>");
    mg_esc(b, content);
    buf_puts(b, end_token);
}

static char *render_mg_chat_prompt_text(const chat_msgs *msgs, const char *tool_schemas, p36_think_mode think_mode,
                                        bool preserve_thinking, bool add_generation_prompt) {
    const bool tools = tool_schemas && tool_schemas[0];
    const int last_query = last_chat_query(msgs);
    buf out = {0};
    char *first_tool = NULL;
    int first = 0;

    char date[32] = "";
    const time_t now = time(NULL);
    struct tm tm;
    if (localtime_r(&now, &tm)) strftime(date, sizeof(date), "%Y-%m-%d", &tm);
    buf_puts(&out, "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by "
                   "Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: ");
    buf_puts(&out, date);
    buf_puts(&out, ".\n\n");
    bool strength_given = false;
    if (msgs->len > 0 && role_is_system(msgs->v[0].role)) {
        char *raw = qwen4_content_text(msgs->v[0].content, true);
        char *text = mg_instructions(raw);
        first = 1;
        if (text[0]) {
            mg_esc(&out, text);
            buf_puts(&out, "\n\n");
            strength_given = strcasestr(text, "reasoning strength:") != NULL;
        }
        free(text);
        free(raw);
    }
    if (tools) {
        mg_put_tools(&out, tool_schemas, &first_tool);
        buf_puts(&out, "\n\n");
    }
    if (!strength_given) {
        buf_puts(&out, "Reasoning strength: ");
        buf_puts(&out, mg_reasoning_strength(think_mode));
        buf_puts(&out, ".\n\n");
    }
    buf_puts(&out,
        "Use the appropriate recipient for each message:\n\n"
        "- \"self\": private reasoning and tool planning.\n"
        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including "
        "messages sent to the user before or between tool calls.\n");
    if (tools) buf_puts(&out, "- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    buf_puts(&out,
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that "
        "waits for the user's reply; do not use for pre-tool updates or partial responses.\n"
        "\n# Valid recipients: \"self\", \"commentary\", ");
    if (tools) {
        buf_puts(&out, "\"[func_name] (e.g., ");
        mg_esc_header(&out, first_tool);
        buf_puts(&out, ")\", ");
    }
    buf_puts(&out, "\"user\".<|eot|>");
    free(first_tool);

    int *order = qwen4_message_order(msgs);
    for (int oi = first; oi < msgs->len; oi++) {
        const int i = order[oi];
        const chat_msg *m = &msgs->v[i];
        if (role_is_system(m->role)) {
            char *content = qwen4_content_text(m->content, true);
            mg_put_message(&out, "system", content, "<|eot|>");
            free(content);
        } else if (!strcmp(m->role, "user")) {
            for (size_t k = 0; k < m->result_count; k++)   /* Anthropic tool_result blocks */
                mg_put_tool_result(&out, find_inkling2_tool_name_by_id(msgs, i, m->result_ids[k]),
                                   m->result_texts ? m->result_texts[k] : "");
            if (m->result_count > 0 && !text_has_trimmed_content(m->other_text)) continue;
            char *content = qwen4_content_text(m->result_count > 0 ? m->other_text : m->content, true);
            mg_put_message(&out, "user", content, "<|eot|>");
            free(content);
        } else if (qwen4_is_tool_role(m->role)) {
            mg_put_tool_result(&out, find_inkling2_tool_name_by_id(msgs, i, m->tool_call_id), m->content);
        } else if (!strcmp(m->role, "assistant")) {
            const char *end = oi + 1 < msgs->len && !strcmp(msgs->v[order[oi + 1]].role, "assistant") ? "<|eom|>" : "<|eot|>";
            char *reasoning = NULL;
            char *content = assistant_message_parts(m, &reasoning);
            const bool think = (preserve_thinking || i > last_query) && text_has_trimmed_content(reasoning);
            const bool body = text_has_trimmed_content(content);
            if (think) mg_put_message(&out, "assistant to=self", reasoning, "<|eom|>");
            if (m->calls.len > 0) {
                if (body) mg_put_message(&out, "assistant to=commentary", content, "<|eom|>");
                mg_put_tool_calls(&out, &m->calls, end);
            } else if (body || !think) {
                mg_put_message(&out, "assistant to=user", content, "<|eot|>");
            }
            free(reasoning);
            free(content);
        } else {
            buf named = {0};
            buf_printf(&named, "[%s]: ", m->role);
            buf_puts(&named, m->content ? m->content : "");
            mg_put_message(&out, "user", named.ptr, "<|eot|>");
            buf_free(&named);
        }
    }
    free(order);

    if (add_generation_prompt) {
        /* Thinking off: open the answer directly. With tools the model must still choose the recipient, so an empty
         * reasoning message comes first. */
        if (think_mode == P36_THINK_NONE)
            buf_puts(&out, tools ? "<|start|>assistant to=self<|message|><|eom|><|start|>assistant"
                                 : "<|start|>assistant to=user<|message|>");
        else
            buf_puts(&out, "<|start|>assistant");
    }
    return buf_take(&out);
}

/* The rest of the server reads "<think>" and Qwen XML tool calls. This rewrites the <atem:...> tags piece by piece, so
 * tool arguments still stream; pend holds a tag that is not complete yet. */
static void mg_atem_translate(buf *pend, buf *out, const char *p, size_t n, bool flush) {
    static const struct { const char *tag, *end, *to, *to_end; } T[] = {
        {"<atem:function_calls>", "", "<tool_call>", ""},
        {"</atem:function_calls>", "", "</tool_call>", ""},
        {"<atem:invoke name=\"", "\">", "<function=", ">"},
        {"</atem:invoke>", "", "</function>", ""},
        {"<atem:parameter name=\"", "\">", "<parameter=", ">\n"},
        {"</atem:parameter>", "", "\n</parameter>", ""},
    };
    if (n) buf_append(pend, p, n);
    size_t i = 0;
    while (i < pend->len) {
        const char *s = pend->ptr + i;
        const size_t left = pend->len - i;
        bool wait = false, hit = false;
        for (size_t k = 0; *s == '<' && k < sizeof(T) / sizeof(T[0]) && !wait && !hit; k++) {
            const size_t tl = strlen(T[k].tag);
            if (strncmp(s, T[k].tag, left < tl ? left : tl)) continue;
            const char *e = left < tl ? NULL : strstr(s + tl, T[k].end);
            if (!e) {
                wait = true;
                continue;
            }
            buf_puts(out, T[k].to);
            buf_append(out, s + tl, (size_t)(e - s) - tl);
            buf_puts(out, T[k].to_end);
            i += (size_t)(e - s) + strlen(T[k].end);
            hit = true;
        }
        if (hit) continue;
        if (wait && !flush) break;
        buf_putc(out, *s);
        i++;
    }
    if (pend->len) {
        memmove(pend->ptr, pend->ptr + i, pend->len - i);
        pend->len -= i;
        pend->ptr[pend->len] = '\0';
    }
}

typedef struct {
    enum { MG_IDLE = 0, MG_HEADER, MG_SELF, MG_HIDDEN, MG_COMMENTARY, MG_USER, MG_TOOL } st;
    bool think_open;   /* the client still reads reasoning */
    bool had_self, had_text;
    buf hdr, pend;
} mg_output;

static void mg_output_init(mg_output *o, const request *r) {
    memset(o, 0, sizeof(*o));
    o->think_open = p36_think_mode_enabled(r->think_mode);
    o->st = o->think_open || r->has_tools ? MG_HEADER : MG_USER;   /* the tail of render_mg_chat_prompt_text() */
}

static bool mg_piece_is(const char *piece, size_t len, const char *want) {
    return len == strlen(want) && !memcmp(piece, want, len);
}

/* One sampled token's text in, the client text out. */
static void mg_output_feed(mg_output *o, const char *piece, size_t len, buf *out) {
    if (mg_piece_is(piece, len, "<|start|>")) {
        o->st = MG_HEADER;
        o->hdr.len = 0;
        return;
    }
    if (mg_piece_is(piece, len, "<|eom|>")) {
        if (o->st == MG_TOOL) mg_atem_translate(&o->pend, out, NULL, 0, true);
        o->st = MG_IDLE;
        return;
    }
    if (o->st == MG_HEADER) {
        if (!mg_piece_is(piece, len, "<|message|>")) {
            buf_append(&o->hdr, piece, len);
            return;
        }
        const char *to = o->hdr.len ? strstr(o->hdr.ptr, "to=") : NULL;
        to = to ? to + 3 : "user";
        const size_t tl = strcspn(to, " \r\n");
        if (mg_piece_is(to, tl, "self")) {
            /* Reasoning after the answer started (or with thinking off) has no place in the reply. */
            o->st = o->think_open ? MG_SELF : MG_HIDDEN;
            if (o->think_open && o->had_self) buf_puts(out, "\n\n");
            o->had_self = true;
            return;
        }
        o->st = mg_piece_is(to, tl, "user") ? MG_USER : mg_piece_is(to, tl, "commentary") ? MG_COMMENTARY : MG_TOOL;
        if (o->think_open) buf_puts(out, "</think>\n\n");
        else if (o->had_text) buf_puts(out, o->st == MG_TOOL ? "\n" : "\n\n");
        o->think_open = false;
        return;
    }
    if (o->st == MG_TOOL) {
        o->had_text = true;
        mg_atem_translate(&o->pend, out, piece, len, false);
    } else if (o->st == MG_SELF || o->st == MG_COMMENTARY || o->st == MG_USER) {
        if (o->st != MG_SELF) o->had_text = true;
        buf_append(out, piece, len);
    }
}

static void mg_output_free(mg_output *o) {
    buf_free(&o->hdr);
    buf_free(&o->pend);
}
