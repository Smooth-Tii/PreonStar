static char *render_qwen_chat_prompt_text_ex(const chat_msgs *msgs, const char *tool_schemas,
                                             const tool_schema_orders *tool_orders,
                                             p36_think_mode think_mode,
                                             bool preserve_thinking,
                                             const char *reasoning_instruction,
                                             bool add_generation_prompt) {
    bool thinking = p36_think_mode_enabled(think_mode);
    int last_query = last_chat_query(msgs);
    int failures = 0;

    buf out = {0};
    if (think_mode == P36_THINK_MAX) buf_puts(&out, p36_think_max_prefix());
    int system_head = 0;
    char *first_content = leading_system_content(msgs, &system_head, &thinking);
    bool has_tools = tool_schemas && tool_schemas[0];
    bool has_content = text_has_trimmed_content(first_content);
    if (has_tools || has_content || reasoning_instruction) {
        buf_puts(&out, "<|im_start|>system\n");
        if (reasoning_instruction) {
            buf_puts(&out, reasoning_instruction);
            if (has_tools || has_content) buf_puts(&out, "\n\n");
        }
        if (has_tools) {
            append_tools_prompt_text(&out, tool_schemas);
            if (has_content) buf_puts(&out, "\n\n");
        }
        if (has_content) buf_puts(&out, first_content);
        buf_puts(&out, "<|im_end|>\n");
    }
    free(first_content);

    for (int i = 0; i < msgs->len; i++) {
        const chat_msg *m = &msgs->v[i];
        if (role_is_system(m->role)) {
            if (i < system_head) continue;
            char *content = chat_content_text(m->content, true, &thinking);
            buf_puts(&out, "<|im_start|>system\n");
            buf_puts(&out, content);
            buf_puts(&out, "<|im_end|>\n");
            free(content);
        } else if (!strcmp(m->role, "user")) {
            char *content = chat_content_text(m->content, true, &thinking);
            failures = 0;
            buf_puts(&out, "<|im_start|>user\n");
            buf_puts(&out, content);
            buf_puts(&out, "<|im_end|>\n");
            free(content);
        } else if (!strcmp(m->role, "tool") || !strcmp(m->role, "function")) {
            bool first = i == 0 || (strcmp(msgs->v[i - 1].role, "tool") &&
                                    strcmp(msgs->v[i - 1].role, "function"));
            bool last = i + 1 == msgs->len ||
                        (strcmp(msgs->v[i + 1].role, "tool") &&
                         strcmp(msgs->v[i + 1].role, "function"));
            char *content = chat_content_text(m->content, false, NULL);
            failures = tool_response_is_error(content) ? failures + 1 : 0;
            if (first) buf_puts(&out, "<|im_start|>user");
            buf_puts(&out, "\n<tool_response>\n");
            buf_puts(&out, content);
            append_tool_error_warning(&out, failures);
            buf_puts(&out, "\n</tool_response>");
            if (last) buf_puts(&out, "<|im_end|>\n");
            free(content);
        } else if (!strcmp(m->role, "assistant")) {
            char *reasoning = NULL;
            char *content = assistant_message_parts(m, &reasoning);
            bool keep_reasoning = (preserve_thinking || i > last_query) &&
                                  text_has_trimmed_content(reasoning);
            bool content_nonempty = text_has_trimmed_content(content);
            buf_puts(&out, "<|im_start|>assistant\n");
            if (keep_reasoning) {
                buf_puts(&out, "<think>\n");
                buf_puts(&out, reasoning);
                buf_puts(&out, "\n</think>\n\n");
            }
            /* With thinking off the generation prompt writes a closed empty
             * think block.  When reasoning is preserved, history must keep that
             * same block: it is in the live KV graph, and dropping it makes the
             * next prompt stop being a token/byte prefix, which forces a
             * full-context re-prefill in canonicalize_thinking_checkpoint(). */
            if (!keep_reasoning && (m->calls.replay_empty_think ||
                                    (!thinking && preserve_thinking &&
                                     !text_has_trimmed_content(reasoning))))
                buf_puts(&out, "<think>\n\n</think>\n\n");
            buf_puts(&out, content);
            append_qwen_tool_calls_text(&out, &m->calls, tool_orders,
                                        content_nonempty);
            buf_puts(&out, "<|im_end|>\n");
            free(reasoning);
            free(content);
        } else {
            char *content = chat_content_text(m->content, false, NULL);
            buf_puts(&out, "<|im_start|>user\n[");
            buf_puts(&out, m->role);
            buf_puts(&out, "]: ");
            buf_puts(&out, content);
            buf_puts(&out, "<|im_end|>\n");
            free(content);
        }
    }

    if (add_generation_prompt) {
        buf_puts(&out, "<|im_start|>assistant\n");
        if (!thinking) buf_puts(&out, "<think>\n\n</think>\n\n");
        else buf_puts(&out, "<think>\n");
    }
    return buf_take(&out);
}

static void append_json_tool_calls_text(buf *b, const tool_calls *calls,
                                        bool content_nonempty) {
    if (!calls || calls->len == 0) return;
    if (calls->raw_tool_text && calls->raw_tool_text[0]) {
        if (content_nonempty) buf_puts(b, "\n");
        buf_puts(b, calls->raw_tool_text);
        return;
    }
    for (int i = 0; i < calls->len; i++) {
        const tool_call *tc = &calls->v[i];
        if (i || content_nonempty) buf_putc(b, '\n');
        buf_puts(b, "<tool_call>\n{\"name\": ");
        json_escape(b, tc->name ? tc->name : "");
        buf_puts(b, ", \"arguments\": ");
        append_json_object_or_empty(b, tc->arguments);
        buf_puts(b, "}\n</tool_call>");
    }
}

/* Convert chat messages into the template's message list.  Owned strings stay
 * in c->owned; c->thinking carries any in-band /think switch the messages set. */
static void jinja_conv_build(jinja_conv *c, const chat_msgs *msgs,
                             const char *tool_schemas, p36_think_mode think_mode,
                             bool preserve_thinking) {
    memset(c, 0, sizeof(*c));
    bool thinking = p36_think_mode_enabled(think_mode);
    int last_query = last_chat_query(msgs);
    int failures = 0;

    int system_head = 0;
    char *first_content = leading_system_content(msgs, &system_head, &thinking);
    bool has_first_sys = text_has_trimmed_content(first_content);

    c->cap = (size_t)msgs->len + 2;
    c->v = calloc(c->cap, sizeof(*c->v));
    c->owned = calloc((size_t)msgs->len * 3 + 2, sizeof(*c->owned));
    if (!c->v || !c->owned) die("out of memory");
    c->tools = tool_schemas ? xstrdup(tool_schemas) : NULL;

    if (has_first_sys) {
        c->v[c->len].role = "system";
        c->v[c->len].content = first_content;
        c->owned[c->n_owned++] = first_content;
        c->len++;
    } else {
        free(first_content);
    }

    for (int i = 0; i < msgs->len; i++) {
        const chat_msg *m = &msgs->v[i];
        p36_jinja_message *jm = &c->v[c->len];
        if (role_is_system(m->role)) {
            if (i < system_head) continue;
            char *content = chat_content_text(m->content, true, &thinking);
            c->owned[c->n_owned++] = content;
            jm->role = "system";
            jm->content = content;
        } else if (!strcmp(m->role, "user")) {
            char *content = chat_content_text(m->content, true, &thinking);
            c->owned[c->n_owned++] = content;
            failures = 0;
            jm->role = "user";
            jm->content = content;
        } else if (!strcmp(m->role, "tool") || !strcmp(m->role, "function")) {
            char *raw_content = chat_content_text(m->content, false, NULL);
            failures = tool_response_is_error(raw_content) ? failures + 1 : 0;
            buf tb = {0};
            buf_puts(&tb, raw_content);
            append_tool_error_warning(&tb, failures);
            free(raw_content);
            char *content = buf_take(&tb);
            c->owned[c->n_owned++] = content;
            jm->role = "tool";
            jm->content = content;
        } else if (!strcmp(m->role, "assistant")) {
            char *reasoning = NULL;
            char *content = assistant_message_parts(m, &reasoning);
            c->owned[c->n_owned++] = content;
            c->owned[c->n_owned++] = reasoning;
            bool keep_reasoning = (preserve_thinking || i > last_query) &&
                                  text_has_trimmed_content(reasoning);
            jm->role = "assistant";
            jm->content = content;
            jm->reasoning_content = keep_reasoning ? reasoning : NULL;
            if (m->calls.len > 0) {
                p36_jinja_tool_call *tcs = calloc((size_t)m->calls.len, sizeof(*tcs));
                if (!tcs) die("out of memory");
                for (int tc_i = 0; tc_i < m->calls.len; tc_i++) {
                    /* Own copies because parse_* frees msgs right after rendering,
                     * while r->tmpl_conv lives until render_template_tool_turn(). */
                    tcs[tc_i].name = xstrdup(m->calls.v[tc_i].name ? m->calls.v[tc_i].name : "");
                    tcs[tc_i].arguments_json = xstrdup(
                        m->calls.v[tc_i].arguments && m->calls.v[tc_i].arguments[0]
                            ? m->calls.v[tc_i].arguments : "{}");
                }
                jm->tool_calls = tcs;
                jm->tool_call_count = (size_t)m->calls.len;
            }
        } else {
            char *raw_content = chat_content_text(m->content, false, NULL);
            buf ub = {0};
            buf_printf(&ub, "[%s]: %s", m->role, raw_content);
            free(raw_content);
            char *content = buf_take(&ub);
            c->owned[c->n_owned++] = content;
            jm->role = "user";
            jm->content = content;
        }
        c->len++;
    }
    c->thinking = thinking;
}

static char *jinja_conv_render(const char *chat_template, const jinja_conv *c,
                               const p36_jinja_message *msgs, size_t n_msgs,
                               bool add_generation_prompt, p36_think_mode think_mode,
                               bool preserve_thinking, const p36_jinja_kwarg *kwargs,
                               size_t kwarg_count, char *jerr, size_t jerrlen) {
    p36_jinja_render_params jp = {
        .messages = msgs,
        .message_count = n_msgs,
        .tools_json_lines = c->tools,
        .add_generation_prompt = add_generation_prompt,
        .enable_thinking_set = true,
        .enable_thinking = c->thinking,
        .preserve_thinking_set = true,
        .preserve_thinking = preserve_thinking,
        .reasoning_effort = c->thinking ? p36_jinja_effort_name(think_mode) : NULL,
        .extra_kwargs = kwargs,
        .extra_kwarg_count = kwarg_count,
    };
    return p36_jinja_render(chat_template, &jp, jerr, jerrlen);
}

/* keep (optional) receives the converted conversation on success. */
static char *render_jinja_chat_prompt_text_keep_ex(const char *chat_template,
                                                   const chat_msgs *msgs,
                                                   const char *tool_schemas,
                                                   bool add_generation_prompt,
                                                   p36_think_mode think_mode,
                                                   bool preserve_thinking,
                                                   const p36_jinja_kwarg *kwargs,
                                                   size_t kwarg_count,
                                                   jinja_conv *keep,
                                                   char *err, size_t errlen) {
    jinja_conv c;
    jinja_conv_build(&c, msgs, tool_schemas, think_mode, preserve_thinking);
    char jerr[256] = {0};
    char *rendered = jinja_conv_render(chat_template, &c, c.v, c.len,
                                       add_generation_prompt, think_mode,
                                       preserve_thinking, kwargs, kwarg_count,
                                       jerr, sizeof(jerr));
    if (rendered && keep) *keep = c;
    else jinja_conv_free(&c);

    if (!rendered && kwarg_count) {
        /* The client sent template kwargs, so a template error (often a
         * raise_exception validating them) must reach it: falling back to the
         * built-in prompt would silently drop the switch it asked for. */
        if (err && errlen) snprintf(err, errlen, "chat template error: %s", jerr[0] ? jerr : "render failed");
        return NULL;
    }
    if (!rendered) {
        return render_qwen_chat_prompt_text_ex(msgs, tool_schemas, NULL, think_mode,
                                               preserve_thinking, NULL,
                                               add_generation_prompt);
    }
    return rendered;
}

static char *render_jinja_chat_prompt_text_keep(const char *chat_template,
                                                const chat_msgs *msgs,
                                                const char *tool_schemas,
                                                p36_think_mode think_mode,
                                                bool preserve_thinking,
                                                const p36_jinja_kwarg *kwargs,
                                                size_t kwarg_count,
                                                jinja_conv *keep,
                                                char *err, size_t errlen) {
    return render_jinja_chat_prompt_text_keep_ex(chat_template, msgs, tool_schemas,
                                                 true, think_mode, preserve_thinking,
                                                 kwargs, kwarg_count, keep, err, errlen);
}

static __attribute__((unused)) char *render_jinja_chat_prompt_text(
                                           const char *chat_template,
                                           const chat_msgs *msgs,
                                           const char *tool_schemas,
                                           p36_think_mode think_mode,
                                           bool preserve_thinking,
                                           const p36_jinja_kwarg *kwargs,
                                           size_t kwarg_count,
                                           char *err, size_t errlen) {
    return render_jinja_chat_prompt_text_keep(chat_template, msgs, tool_schemas, think_mode,
                                              preserve_thinking, kwargs, kwarg_count,
                                              NULL, err, errlen);
}

static const char *inkling2_effort_level_str(p36_think_mode think_mode, bool thinking) {
    if (!thinking || think_mode == P36_THINK_NONE) return "0";
    switch (think_mode) {
    case P36_THINK_LOW: return "0.2";
    case P36_THINK_MEDIUM: return "0.7";
    case P36_THINK_HIGH: return "0.9";
    case P36_THINK_XHIGH:
    case P36_THINK_MAX: return "0.99";
    default: return "0.9";
    }
}

/* name, description and parameters of one function schema line; NULL when absent. The caller frees all three. */
static void tool_schema_fields(const char *line, size_t len, char **name, char **desc, char **params) {
    char *copy = xstrndup(line, len);
    const char *p = copy;
    json_ws(&p);
    if (*p == '{') {
        p++;
        json_ws(&p);
        while (*p && *p != '}') {
            char *key = NULL;
            if (!json_string(&p, &key)) { free(key); break; }
            json_ws(&p);
            if (*p != ':') { free(key); break; }
            p++;
            if (!strcmp(key, "name")) {
                if (!json_string_replace(&p, name)) { free(key); break; }
            } else if (!strcmp(key, "description")) {
                if (!json_string_replace(&p, desc)) { free(key); break; }
            } else if (!strcmp(key, "parameters") || !strcmp(key, "input_schema")) {
                if (!json_raw_value_replace(&p, params)) { free(key); break; }
            } else if (!json_skip_value(&p)) {
                free(key);
                break;
            }
            free(key);
            json_ws(&p);
            if (*p == ',') p++;
            json_ws(&p);
        }
    }
    free(copy);
}

static void append_inkling2_one_tool_schema(buf *out, const char *line, size_t len) {
    char *name = NULL;
    char *desc = NULL;
    char *params = NULL;
    tool_schema_fields(line, len, &name, &desc, &params);
    if (name) {
        buf_putc(out, '{');
        bool wrote = false;
        if (desc) {
            buf_puts(out, "\"description\":");
            json_escape(out, desc);
            wrote = true;
        }
        if (wrote) buf_putc(out, ',');
        buf_puts(out, "\"name\":");
        json_escape(out, name);
        if (params && params[0]) {
            char *minified = json_minify(params);
            buf_puts(out, ",\"parameters\":");
            buf_puts(out, minified ? minified : params);
            free(minified);
        }
        buf_puts(out, ",\"type\":\"function\"}");
    } else {
        buf_append(out, line, len);
    }
    free(name);
    free(desc);
    free(params);
}

static void append_inkling2_tools_prompt_text(buf *b, const char *tool_schemas) {
    if (!tool_schemas || !tool_schemas[0]) return;
    buf_puts(b, "<|message_system|>tool_declare<|content_xml|>[");
    const char *p = tool_schemas;
    bool first = true;
    while (*p) {
        const char *nl = strchr(p, '\n');
        size_t len = nl ? (size_t)(nl - p) : strlen(p);
        if (len > 0) {
            if (!first) buf_putc(b, ',');
            append_inkling2_one_tool_schema(b, p, len);
            first = false;
        }
        if (!nl) break;
        p = nl + 1;
    }
    buf_puts(b, "]<|end_message|>");
}

static void append_inkling2_tool_calls_text(buf *b, const tool_calls *calls) {
    if (!calls || calls->len == 0) return;
    if (calls->raw_tool_text &&
        !strncmp(calls->raw_tool_text, "<|message_model|>", 17)) {
        buf_puts(b, calls->raw_tool_text);
        return;
    }
    for (int i = 0; i < calls->len; i++) {
        const tool_call *tc = &calls->v[i];
        const char *name = tc->name ? tc->name : "";
        buf_puts(b, "<|message_model|>");
        buf_puts(b, name);
        buf_puts(b, "<|content_invoke_tool_json|>{\"name\":");
        json_escape(b, name);
        buf_puts(b, ",\"args\":");
        append_json_object_or_empty(b, tc->arguments);
        buf_puts(b, "}<|end_message|>");
    }
}

static const char *find_inkling2_tool_name_by_id(const chat_msgs *msgs, int upto,
                                                 const char *tool_call_id) {
    if (!msgs || !tool_call_id || !tool_call_id[0]) return "unknown";
    if (upto > msgs->len) upto = msgs->len;
    for (int i = upto - 1; i >= 0; i--) {
        const chat_msg *m = &msgs->v[i];
        if (strcmp(m->role, "assistant")) continue;
        for (int k = 0; k < m->calls.len; k++) {
            const tool_call *tc = &m->calls.v[k];
            if (tc->id && !strcmp(tc->id, tool_call_id) &&
                tc->name && tc->name[0]) {
                return tc->name;
            }
        }
    }
    return "unknown";
}

/* Emit an Inkling-2 message (either "<|message_user|>" or "<|message_tool|>{fn}"),
 * splitting around any embedded image markers so each image gets its own
 * "<prefix><|content_image|>...<|end_message|>" block. */
static void append_inkling2_multimodal_msg(buf *out, const char *prefix,
                                           const char *text,
                                           const server_image_inputs *images,
                                           int failures) {
    text = text ? text : "";
    if (!images || images->len == 0) {
        buf_puts(out, prefix);
        buf_puts(out, "<|content_text|>");
        buf_puts(out, text);
        if (failures > 0) append_tool_error_warning(out, failures);
        buf_puts(out, "<|end_message|>");
        return;
    }
    const char *cur = text;
    bool emitted_any = false;
    for (size_t img_i = 0; img_i < images->len; img_i++) {
        const char *mk = strstr(cur, images->v[img_i].marker);
        if (!mk) continue;
        size_t pre_len = (size_t)(mk - cur);
        if (pre_len > 0) {
            buf_puts(out, prefix);
            buf_puts(out, "<|content_text|>");
            buf_append(out, cur, pre_len);
            buf_puts(out, "<|end_message|>");
            emitted_any = true;
        }
        buf_puts(out, prefix);
        buf_puts(out, images->v[img_i].marker);
        emitted_any = true;
        cur = mk + strlen(images->v[img_i].marker);
    }
    if (*cur || !emitted_any) {
        buf_puts(out, prefix);
        buf_puts(out, "<|content_text|>");
        buf_puts(out, cur);
        if (failures > 0) append_tool_error_warning(out, failures);
        buf_puts(out, "<|end_message|>");
    } else if (failures > 0) {
        buf_puts(out, prefix);
        buf_puts(out, "<|content_text|>");
        append_tool_error_warning(out, failures);
        buf_puts(out, "<|end_message|>");
    }
}

static char *render_inkling2_chat_prompt_text(const chat_msgs *msgs,
                                              const char *tool_schemas,
                                              p36_think_mode think_mode,
                                              bool preserve_thinking) {
    bool thinking = p36_think_mode_enabled(think_mode);
    apply_chat_thinking_controls(msgs, &thinking);
    const char *effort = inkling2_effort_level_str(think_mode, thinking);
    int last_query = last_chat_query(msgs);
    int failures = 0;
    bool effort_emitted = false;

    buf out = {0};
    if (tool_schemas && tool_schemas[0]) {
        append_inkling2_tools_prompt_text(&out, tool_schemas);
    }

    for (int i = 0; i < msgs->len; i++) {
        const chat_msg *m = &msgs->v[i];
        if (role_is_system(m->role)) {
            char *content = chat_content_text(m->content, true, &thinking);
            if (text_has_trimmed_content(content)) {
                buf_puts(&out, "<|message_system|><|content_text|>");
                buf_puts(&out, content);
                buf_puts(&out, "<|end_message|>");
            }
            free(content);
            continue;
        }
        if (!effort_emitted) {
            buf_puts(&out, "<|message_system|><|content_text|>Thinking effort level: ");
            buf_puts(&out, effort);
            buf_puts(&out, "<|end_message|>");
            effort_emitted = true;
        }
        if (!strcmp(m->role, "user")) {
            if (m->result_count > 0) {
                for (size_t k = 0; k < m->result_count; k++) {
                    const char *raw = (m->result_texts && m->result_texts[k])
                        ? m->result_texts[k] : "";
                    failures = tool_response_is_error(raw) ? failures + 1 : 0;
                    const char *fn_name = find_inkling2_tool_name_by_id(msgs, i, m->result_ids[k]);
                    buf pfx = {0};
                    buf_printf(&pfx, "<|message_tool|>%s", fn_name);
                    append_inkling2_multimodal_msg(&out, pfx.ptr, raw, &m->images, failures);
                    buf_free(&pfx);
                }
                if (text_has_trimmed_content(m->other_text)) {
                    char *content = chat_content_text(m->other_text, true, &thinking);
                    failures = 0;
                    append_inkling2_multimodal_msg(&out, "<|message_user|>", content,
                                                   &m->images, 0);
                    free(content);
                }
            } else {
                char *content = chat_content_text(m->content, true, &thinking);
                failures = 0;
                append_inkling2_multimodal_msg(&out, "<|message_user|>", content,
                                               &m->images, 0);
                free(content);
            }
        } else if (!strcmp(m->role, "tool") || !strcmp(m->role, "function")) {
            char *content = chat_content_text(m->content, false, NULL);
            failures = tool_response_is_error(content) ? failures + 1 : 0;
            const char *fn_name = find_inkling2_tool_name_by_id(msgs, i, m->tool_call_id);
            buf pfx = {0};
            buf_printf(&pfx, "<|message_tool|>%s", fn_name);
            append_inkling2_multimodal_msg(&out, pfx.ptr, content, &m->images, failures);
            buf_free(&pfx);
            free(content);
        } else if (!strcmp(m->role, "assistant")) {
            char *reasoning = NULL;
            char *content = assistant_message_parts(m, &reasoning);
            bool keep_reasoning = (preserve_thinking || i > last_query) &&
                                  text_has_trimmed_content(reasoning);
            bool content_nonempty = text_has_trimmed_content(content);
            if (keep_reasoning) {
                buf_puts(&out, "<|message_model|><|content_thinking|>");
                buf_puts(&out, reasoning);
                buf_puts(&out, "<|end_message|>");
            }
            if (content_nonempty || (!keep_reasoning && m->calls.len == 0)) {
                buf_puts(&out, "<|message_model|><|content_text|>");
                buf_puts(&out, content);
                buf_puts(&out, "<|end_message|>");
            }
            append_inkling2_tool_calls_text(&out, &m->calls);
            buf_puts(&out, "<|content_model_end_sampling|>");
            free(reasoning);
            free(content);
        } else {
            char *content = chat_content_text(m->content, false, NULL);
            buf_puts(&out, "<|message_user|><|content_text|>[");
            buf_puts(&out, m->role);
            buf_puts(&out, "]: ");
            buf_puts(&out, content);
            buf_puts(&out, "<|end_message|>");
            free(content);
        }
    }
    if (!effort_emitted) {
        buf_puts(&out, "<|message_system|><|content_text|>Thinking effort level: ");
        buf_puts(&out, effort);
        buf_puts(&out, "<|end_message|>");
    }
    return buf_take(&out);
}

/* ---- Qwen4 (P36_VARIANT_QWEN4EXP): the official encoder's prompt ----
 * Reference: Qwen4-35B-A3B encoding_qwen4.py, Qwen4ChatEncoder.encode() :255-318.
 *  - effort system turn first, "Reasoning effort is set to <e>." (:275-278), tools appended to that
 *    turn after "\n\n" (:280-287, :369-380); every system/developer message is its own turn, untrimmed;
 *  - user / tool turns untrimmed, tool as "<|im_start|>tool\n<content>\n<|im_end|>\n" (:387-391),
 *    runs of tool results reordered by tool_call_id (:512-561);
 *  - assistant "<think>{reasoning.strip()}</think>{content.strip()}{calls}<|im_end|>\n" (:393-453),
 *    reasoning dropped before the last user turn only with preserve_thinking=false (:236-249);
 *  - generation prompt "<|im_start|>assistant\n<think>" with no newline, "</think>" added when off (:309-317).
 * JSON in the tools block and in non-string tool arguments is json.dumps(ensure_ascii=False) form. */

static void py_json_put_string(buf *b, const char *s) {
    buf_putc(b, '"');
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; p++) {
        switch (*p) {
        case '"': buf_puts(b, "\\\""); break;
        case '\\': buf_puts(b, "\\\\"); break;
        case '\n': buf_puts(b, "\\n"); break;
        case '\r': buf_puts(b, "\\r"); break;
        case '\t': buf_puts(b, "\\t"); break;
        case '\b': buf_puts(b, "\\b"); break;
        case '\f': buf_puts(b, "\\f"); break;
        default:
            if (*p < 0x20) buf_printf(b, "\\u%04x", *p);
            else buf_putc(b, (char)*p);
        }
    }
    buf_putc(b, '"');
}

/* Python repr() of a float (json.dumps of a JSON number with '.', 'e' or 'E'). */
static void py_json_put_float(buf *b, double v) {
    if (v == 0.0) {
        buf_puts(b, signbit(v) ? "-0.0" : "0.0");
        return;
    }
    char tmp[64];
    int prec = 0;
    for (; prec < 17; prec++) {
        snprintf(tmp, sizeof(tmp), "%.*e", prec, v);
        if (strtod(tmp, NULL) == v) break;
    }
    snprintf(tmp, sizeof(tmp), "%.*e", prec, v);
    char digits[40];
    int nd = 0;
    const char *q = tmp;
    bool neg = *q == '-';
    if (neg) q++;
    for (; *q && *q != 'e'; q++)
        if (*q >= '0' && *q <= '9' && nd < (int)sizeof(digits) - 1) digits[nd++] = *q;
    digits[nd] = '\0';
    int exp10 = *q == 'e' ? atoi(q + 1) : 0;
    while (nd > 1 && digits[nd - 1] == '0') digits[--nd] = '\0';
    int decpt = exp10 + 1;
    if (neg) buf_putc(b, '-');
    if (decpt <= -4 || decpt > 16) {
        buf_putc(b, digits[0]);
        if (nd > 1) {
            buf_putc(b, '.');
            buf_puts(b, digits + 1);
        }
        buf_printf(b, "e%c%02d", exp10 < 0 ? '-' : '+', exp10 < 0 ? -exp10 : exp10);
    } else if (decpt <= 0) {
        buf_puts(b, "0.");
        for (int i = 0; i < -decpt; i++) buf_putc(b, '0');
        buf_puts(b, digits);
    } else if (decpt >= nd) {
        buf_puts(b, digits);
        for (int i = nd; i < decpt; i++) buf_putc(b, '0');
        buf_puts(b, ".0");
    } else {
        buf_append(b, digits, (size_t)decpt);
        buf_putc(b, '.');
        buf_puts(b, digits + decpt);
    }
}

/* Re-serialize one raw JSON value the way json.dumps(json.loads(raw), ensure_ascii=False) does. */
static bool py_json_dump_value(buf *b, const char **p, int depth) {
    json_ws(p);
    if (depth > JSON_MAX_NESTING) return false;
    char c = **p;
    if (c == '"') {
        char *s = NULL;
        if (!json_string(p, &s)) return false;
        py_json_put_string(b, s);
        free(s);
        return true;
    }
    if (c == '{' || c == '[') {
        char close = c == '{' ? '}' : ']';
        (*p)++;
        buf_putc(b, c);
        json_ws(p);
        bool first = true;
        while (**p && **p != close) {
            if (!first) buf_puts(b, ", ");
            first = false;
            if (c == '{') {
                char *key = NULL;
                if (!json_string(p, &key)) return false;
                py_json_put_string(b, key);
                free(key);
                json_ws(p);
                if (**p != ':') return false;
                (*p)++;
                buf_puts(b, ": ");
            }
            if (!py_json_dump_value(b, p, depth + 1)) return false;
            json_ws(p);
            if (**p == ',') (*p)++;
            json_ws(p);
        }
        if (**p != close) return false;
        (*p)++;
        buf_putc(b, close);
        return true;
    }
    if (json_lit(p, "true")) { buf_puts(b, "true"); return true; }
    if (json_lit(p, "false")) { buf_puts(b, "false"); return true; }
    if (json_lit(p, "null")) { buf_puts(b, "null"); return true; }
    const char *start = *p;
    bool is_float = false;
    while (**p && strchr("+-0123456789.eE", **p)) {
        if (**p == '.' || **p == 'e' || **p == 'E') is_float = true;
        (*p)++;
    }
    if (*p == start) return false;
    if (is_float) {
        py_json_put_float(b, strtod(start, NULL));
    } else {
        const char *d = start;
        bool neg = *d == '-';
        if (neg) d++;
        while (*d == '0' && d + 1 < *p) d++;
        if (neg && !(*d == '0' && d + 1 == *p)) buf_putc(b, '-');
        buf_append(b, d, (size_t)(*p - d));
    }
    return true;
}

static bool py_json_dump_raw(buf *b, const char *raw) {
    const char *p = raw ? raw : "";
    size_t mark = b->len;
    if (py_json_dump_value(b, &p, 0)) return true;
    b->len = mark;
    if (b->ptr) b->ptr[mark] = '\0';
    return false;
}

/* _normalize_tools() (:672-685) for one raw tool entry, then json.dumps. */
static void append_qwen4_one_tool(buf *b, const char *raw) {
    const char *p = raw;
    json_ws(&p);
    bool is_object = *p == '{';
    bool type_function = false;
    char *function_raw = NULL;
    if (is_object) {
        p++;
        json_ws(&p);
        while (*p && *p != '}') {
            char *key = NULL;
            if (!json_string(&p, &key)) break;
            json_ws(&p);
            if (*p != ':') { free(key); break; }
            p++;
            json_ws(&p);
            if (!strcmp(key, "type") && *p == '"') {
                char *type = NULL;
                if (json_string(&p, &type)) type_function = !strcmp(type, "function");
                free(type);
            } else if (!strcmp(key, "function")) {
                free(function_raw);
                function_raw = NULL;
                if (!json_raw_value(&p, &function_raw)) { free(key); break; }
            } else if (!json_skip_value(&p)) {
                free(key);
                break;
            }
            free(key);
            json_ws(&p);
            if (*p == ',') p++;
            json_ws(&p);
        }
    }
    if (is_object && type_function && function_raw) {
        py_json_dump_raw(b, raw);
    } else {
        buf_puts(b, "{\"type\": \"function\", \"function\": ");
        if (!py_json_dump_raw(b, function_raw ? function_raw : raw))
            buf_puts(b, function_raw ? function_raw : raw);
        buf_putc(b, '}');
    }
    free(function_raw);
}

/* tools_raw: the request's "tools" array as sent (client order).  Without it
 * (Anthropic requests) the minified function schemas, one per line, are used. */
static void append_qwen4_tools_block(buf *b, const char *tools_raw, const char *tool_schemas) {
    buf_puts(b, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
    const char *p = tools_raw;
    if (p) json_ws(&p);
    if (p && *p == '[') {
        p++;
        json_ws(&p);
        while (*p && *p != ']') {
            char *raw = NULL;
            if (!json_raw_value(&p, &raw)) break;
            append_qwen4_one_tool(b, raw);
            buf_putc(b, '\n');
            free(raw);
            json_ws(&p);
            if (*p == ',') p++;
            json_ws(&p);
        }
    } else {
        for (const char *s = tool_schemas ? tool_schemas : ""; *s;) {
            const char *nl = strchr(s, '\n');
            size_t len = nl ? (size_t)(nl - s) : strlen(s);
            if (len) {
                char *line = xstrndup(s, len);
                append_qwen4_one_tool(b, line);
                buf_putc(b, '\n');
                free(line);
            }
            if (!nl) break;
            s = nl + 1;
        }
    }
    buf_puts(b, "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
                "{parameter-value}\n</parameter>\n</function>\n</tool_call>");
}

static void append_qwen4_parameter(buf *b, const char *key, const char *raw_value) {
    buf_puts(b, "<parameter=");
    buf_puts(b, key ? key : "");
    buf_puts(b, ">\n");
    const char *v = raw_value ? raw_value : "";
    json_ws(&v);
    if (*v == '"') {
        char *s = NULL;
        if (json_string(&v, &s)) buf_puts(b, s);
        free(s);
    } else if (!py_json_dump_raw(b, v)) {
        buf_puts(b, v);
    }
    buf_puts(b, "\n</parameter>\n");
}

/* _normalize_arguments() (:570-605, non-strict fallback): an object's items in order, a list of
 * objects expanded, anything else one parameter with an empty name. */
static void append_qwen4_object_params(buf *b, const char **p) {
    (*p)++;
    json_ws(p);
    while (**p && **p != '}') {
        char *key = NULL;
        char *val = NULL;
        if (!json_string(p, &key)) { free(key); return; }
        json_ws(p);
        if (**p != ':') { free(key); return; }
        (*p)++;
        if (!json_raw_value(p, &val)) { free(key); return; }
        append_qwen4_parameter(b, key, val);
        free(key);
        free(val);
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p == '}') (*p)++;
}

static void append_qwen4_arguments(buf *b, const char *arguments) {
    const char *start = arguments ? arguments : "";
    const char *end = start + strlen(start);
    while (start < end && isspace((unsigned char)*start)) start++;
    while (end > start && isspace((unsigned char)end[-1])) end--;
    if (start == end) return;
    char *args = xstrndup(start, (size_t)(end - start));
    const char *p = args;
    if (!json_raw_value_is_complete(args)) {   /* json.loads failed: the raw string is the value */
        buf_puts(b, "<parameter=>\n");
        buf_puts(b, args);
        buf_puts(b, "\n</parameter>\n");
    } else if (*p == '{') {
        append_qwen4_object_params(b, &p);
    } else if (*p == '[') {
        p++;
        json_ws(&p);
        while (*p && *p != ']') {
            if (*p == '{') append_qwen4_object_params(b, &p);
            else if (!json_skip_value(&p)) break;
            json_ws(&p);
            if (*p == ',') p++;
            json_ws(&p);
        }
    } else {
        append_qwen4_parameter(b, "", args);
    }
    free(args);
}

static void append_qwen4_tool_calls_text(buf *b, const tool_calls *calls) {
    if (!calls) return;
    if (calls->raw_tool_text && calls->raw_tool_text[0]) {
        buf_puts(b, calls->raw_tool_text);
        return;
    }
    for (int i = 0; i < calls->len; i++) {
        const tool_call *tc = &calls->v[i];
        buf_puts(b, "<tool_call>\n<function=");
        buf_puts(b, tc->name ? tc->name : "");
        buf_puts(b, ">\n");
        append_qwen4_arguments(b, tc->arguments);
        buf_puts(b, "</function>\n</tool_call>");
    }
}

static const char *qwen4_effort_name(p36_think_mode mode) {
    switch (mode) {
    case P36_THINK_NONE: return "off";
    case P36_THINK_LOW: return "low";
    case P36_THINK_XHIGH:
    case P36_THINK_MAX: return "xhigh";
    case P36_THINK_MEDIUM:   /* the Qwen4 protocol has no medium (xhigh/high/low/off) */
    case P36_THINK_HIGH:
    default: return "high";
    }
}

/* chat_content_text() without the trim: the encoder renders system/user/tool content as is. */
static char *qwen4_content_text(const char *s, bool controls) {
    static const char *marks[] = {"<|think_off|>", "<|think_on|>"};
    buf out = {0};
    s = s ? s : "";
    if (!controls) {
        buf_puts(&out, s);
        return buf_take(&out);
    }
    while (*s) {
        const char *hit = NULL;
        size_t hit_len = 0;
        for (size_t k = 0; k < 2; k++) {
            const char *h = strstr(s, marks[k]);
            if (h && (!hit || h < hit)) { hit = h; hit_len = strlen(marks[k]); }
        }
        if (!hit) break;
        buf_append(&out, s, (size_t)(hit - s));
        s = hit + hit_len;
    }
    buf_puts(&out, s);
    return buf_take(&out);
}

static bool qwen4_is_user_turn(const chat_msg *m) {
    if (strcmp(m->role, "user")) return false;
    return m->result_count == 0 || text_has_trimmed_content(m->other_text);
}

static void qwen4_put_tool_turn(buf *out, const char *content) {
    buf_puts(out, "<|im_start|>tool\n");
    buf_puts(out, content ? content : "");
    buf_puts(out, "\n<|im_end|>\n");
}

static bool qwen4_is_tool_role(const char *role) {
    return !strcmp(role, "tool") || !strcmp(role, "function");
}

/* _reorder_tool_results() (:512-561): render order of the message list. */
static int *qwen4_message_order(const chat_msgs *msgs) {
    int *order = xmalloc((size_t)(msgs->len > 0 ? msgs->len : 1) * sizeof(int));
    const tool_calls *ids = NULL;
    int i = 0;
    while (i < msgs->len) {
        const chat_msg *m = &msgs->v[i];
        if (!qwen4_is_tool_role(m->role)) {
            if (!strcmp(m->role, "assistant")) ids = &m->calls;
            order[i] = i;
            i++;
            continue;
        }
        int run_start = i;
        while (i < msgs->len && qwen4_is_tool_role(msgs->v[i].role)) i++;
        int n = i - run_start;
        int *pos = xmalloc((size_t)n * sizeof(int));
        bool resolved = true;
        for (int k = 0; k < n && resolved; k++) {
            const char *cid = msgs->v[run_start + k].tool_call_id;
            pos[k] = -1;
            for (int c = 0; cid && ids && c < ids->len; c++) {
                if (ids->v[c].id && !strcmp(ids->v[c].id, cid)) { pos[k] = c; break; }
            }
            if (pos[k] < 0) resolved = false;
        }
        for (int k = 0; k < n; k++) order[run_start + k] = run_start + k;
        if (resolved) {   /* stable insertion sort by call position */
            for (int a = 1; a < n; a++) {
                int key_pos = pos[a], key_idx = order[run_start + a], b2 = a - 1;
                while (b2 >= 0 && pos[b2] > key_pos) {
                    pos[b2 + 1] = pos[b2];
                    order[run_start + b2 + 1] = order[run_start + b2];
                    b2--;
                }
                pos[b2 + 1] = key_pos;
                order[run_start + b2 + 1] = key_idx;
            }
        }
        free(pos);
    }
    return order;
}

static char *render_qwen4_chat_prompt_text(const chat_msgs *msgs, const char *tools_raw,
                                           const char *tool_schemas, p36_think_mode think_mode,
                                           bool preserve_thinking, bool add_generation_prompt) {
    const char *effort = qwen4_effort_name(think_mode);
    bool off = !strcmp(effort, "off");
    int last_user = -1;
    if (!preserve_thinking)
        for (int i = 0; i < msgs->len; i++)
            if (qwen4_is_user_turn(&msgs->v[i])) last_user = i;

    buf out = {0};
    buf_puts(&out, "<|im_start|>system\nReasoning effort is set to ");
    buf_puts(&out, effort);
    buf_putc(&out, '.');
    if ((tools_raw && tools_raw[0]) || (tool_schemas && tool_schemas[0])) {
        buf_puts(&out, "\n\n");
        append_qwen4_tools_block(&out, tools_raw, tool_schemas);
    }
    buf_puts(&out, "<|im_end|>\n");

    int *order = qwen4_message_order(msgs);
    for (int oi = 0; oi < msgs->len; oi++) {
        int i = order[oi];
        const chat_msg *m = &msgs->v[i];
        if (role_is_system(m->role)) {
            char *content = qwen4_content_text(m->content, true);
            buf_puts(&out, "<|im_start|>system\n");
            buf_puts(&out, content);
            buf_puts(&out, "<|im_end|>\n");
            free(content);
        } else if (!strcmp(m->role, "user")) {
            if (m->result_count > 0) {   /* Anthropic tool_result blocks are tool turns */
                for (size_t k = 0; k < m->result_count; k++)
                    qwen4_put_tool_turn(&out, m->result_texts ? m->result_texts[k] : "");
                if (!text_has_trimmed_content(m->other_text)) continue;
            }
            char *content = qwen4_content_text(m->result_count > 0 ? m->other_text : m->content, true);
            buf_puts(&out, "<|im_start|>user\n");
            buf_puts(&out, content);
            buf_puts(&out, "<|im_end|>\n");
            free(content);
        } else if (qwen4_is_tool_role(m->role)) {
            qwen4_put_tool_turn(&out, m->content);
        } else if (!strcmp(m->role, "assistant")) {
            char *reasoning = NULL;
            char *content = assistant_message_parts(m, &reasoning);
            buf_puts(&out, "<|im_start|>assistant\n<think>");
            if (preserve_thinking || i > last_user) buf_puts(&out, reasoning);
            buf_puts(&out, "</think>");
            buf_puts(&out, content);
            append_qwen4_tool_calls_text(&out, &m->calls);
            buf_puts(&out, "<|im_end|>\n");
            free(reasoning);
            free(content);
        } else {
            char *content = chat_content_text(m->content, false, NULL);
            buf_puts(&out, "<|im_start|>user\n[");
            buf_puts(&out, m->role);
            buf_puts(&out, "]: ");
            buf_puts(&out, content);
            buf_puts(&out, "<|im_end|>\n");
            free(content);
        }
    }
    free(order);

    if (add_generation_prompt) {
        buf_puts(&out, "<|im_start|>assistant\n<think>");
        if (off) buf_puts(&out, "</think>");
    }
    return buf_take(&out);
}

static void strip_kat_generation_prompt(char *s) {
    if (!s) return;
    size_t len = strlen(s);
    const char *max_pfx = p36_think_max_prefix();
    size_t max_len = max_pfx ? strlen(max_pfx) : 0;
    static const char off_suffix[] = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    static const char on_suffix[] = "<|im_start|>assistant\n<think>\n";
    const size_t off_len = sizeof(off_suffix) - 1;
    const size_t on_len = sizeof(on_suffix) - 1;
    if (len >= off_len && !strcmp(s + len - off_len, off_suffix)) {
        s[len - off_len] = '\0';
        return;
    }
    if (max_len && len >= on_len + max_len &&
        !strcmp(s + len - max_len, max_pfx) &&
        !strncmp(s + len - max_len - on_len, on_suffix, on_len)) {
        s[len - max_len - on_len] = '\0';
        return;
    }
    if (len >= on_len && !strcmp(s + len - on_len, on_suffix)) {
        s[len - on_len] = '\0';
    }
}

static char *render_chat_prompt_text_profile_ex(const chat_msgs *msgs,
                                                const char *tool_schemas,
                                                const tool_schema_orders *tool_orders,
                                                p36_think_mode think_mode,
                                                bool kat_coder,
                                                bool preserve_thinking,
                                                bool add_generation_prompt) {
    if (kat_coder) {
        char *out = render_kat_chat_prompt_text(msgs, tool_schemas, tool_orders,
                                                think_mode, preserve_thinking);
        if (!add_generation_prompt) strip_kat_generation_prompt(out);
        return out;
    }
    return render_qwen_chat_prompt_text_ex(msgs, tool_schemas, tool_orders, think_mode,
                                           preserve_thinking, NULL, add_generation_prompt);
}

#ifdef P36_SERVER_TEST
static char *render_chat_prompt_text_profile(const chat_msgs *msgs,
                                             const char *tool_schemas,
                                             const tool_schema_orders *tool_orders,
                                             p36_think_mode think_mode,
                                             bool kat_coder,
                                             bool preserve_thinking) {
    return render_chat_prompt_text_profile_ex(msgs, tool_schemas, tool_orders,
                                              think_mode, kat_coder,
                                              preserve_thinking, true);
}
#endif

static char *render_chat_prompt_text_model_ex(const chat_msgs *msgs,
                                              const char *tool_schemas,
                                              const tool_schema_orders *tool_orders,
                                              p36_think_mode think_mode,
                                              bool kat_coder, bool qwen38,
                                              bool preserve_thinking,
                                              bool add_generation_prompt) {
    if (!qwen38) return render_chat_prompt_text_profile_ex(
        msgs, tool_schemas, tool_orders, think_mode, kat_coder,
        preserve_thinking, add_generation_prompt);
    return render_qwen_chat_prompt_text_ex(
        msgs, tool_schemas, tool_orders, think_mode, preserve_thinking,
        p36_qwen38_effort_instruction(think_mode), add_generation_prompt);
}

#ifdef P36_SERVER_TEST
static char *render_chat_prompt_text_model(const chat_msgs *msgs,
                                           const char *tool_schemas,
                                           const tool_schema_orders *tool_orders,
                                           p36_think_mode think_mode,
                                           bool kat_coder, bool qwen38,
                                           bool preserve_thinking) {
    return render_chat_prompt_text_model_ex(msgs, tool_schemas, tool_orders,
                                            think_mode, kat_coder, qwen38,
                                            preserve_thinking, true);
}
#endif

#include "server_03a_muse_glimmer.inc"

/* NULL (with err set) only when a --chat-template render fails on a request
 * that supplied extra chat_template_kwargs. */
static char *render_request_chat_prompt_text_ex(request *r,
                                                const chat_msgs *msgs,
                                                const char *tool_schemas,
                                                bool add_generation_prompt,
                                                char *err, size_t errlen) {
    if (r->chat_template) {
        jinja_conv_free(&r->tmpl_conv);
        return render_jinja_chat_prompt_text_keep_ex(r->chat_template, msgs, tool_schemas,
                                                     add_generation_prompt,
                                                     r->think_mode, r->preserve_thinking,
                                                     r->tmpl_kwargs, r->tmpl_kwarg_count,
                                                     &r->tmpl_conv, err, errlen);
    }
    if (r->inkling2) {
        return render_inkling2_chat_prompt_text(msgs, tool_schemas,
                                                r->think_mode, r->preserve_thinking);
    }
    if (r->muse) {
        return render_mg_chat_prompt_text(msgs, tool_schemas, r->think_mode,
                                          r->preserve_thinking, add_generation_prompt);
    }
    if (r->qwen4) {
        return render_qwen4_chat_prompt_text(msgs, tool_schemas ? r->tools_raw : NULL,
                                             tool_schemas, r->think_mode,
                                             r->preserve_thinking, add_generation_prompt);
    }
    return render_chat_prompt_text_model_ex(msgs, tool_schemas, &r->tool_orders,
                                            r->think_mode, r->kat_coder, r->qwen38,
                                            r->preserve_thinking, add_generation_prompt);
}

static char *render_request_chat_prompt_text(request *r,
                                             const chat_msgs *msgs,
                                             const char *tool_schemas,
                                             char *err, size_t errlen) {
    return render_request_chat_prompt_text_ex(r, msgs, tool_schemas, true, err, errlen);
}

#ifdef P36_SERVER_TEST
static char *render_chat_prompt_text(const chat_msgs *msgs, const char *tool_schemas,
                                     const tool_schema_orders *tool_orders,
                                     p36_think_mode think_mode) {
    return render_qwen_chat_prompt_text_ex(msgs, tool_schemas, tool_orders,
                                           think_mode, true, NULL, true);
}
#endif

static bool chat_prompt_preserves_reasoning(const chat_msgs *msgs,
                                            bool preserve_thinking) {
    if (preserve_thinking) return true;
    int last_query = last_chat_query(msgs);
    for (int i = last_query + 1; i < msgs->len; i++) {
        if (!strcmp(msgs->v[i].role, "assistant")) return true;
    }
    return false;
}

/* The API parsers are intentionally selective JSON parsers: they keep only
 * fields that affect model semantics, rendering, streaming, or cache keys, and
 * skip extension fields.  The output is always a rendered P36 chat/completion
 * prompt plus the small amount of protocol state needed to translate the reply. */
static char *render_tokens_text(p36_engine *engine, const p36_tokens *tokens, size_t *out_len);

static void request_note_tool_continuation(request *r, const chat_msgs *msgs,
                                           const char *schemas) {
    r->tool_schema_key = xstrdup(schemas ? schemas : "");
    size_t count = 0;
    for (int i = 0; i < msgs->len; i++) {
        const chat_msg *m = &msgs->v[i];
        if (!strcmp(m->role, "tool") && m->tool_call_id && m->tool_call_id[0]) count++;
        else if (r->api == API_ANTHROPIC && !strcmp(m->role, "user") &&
                 m->result_count && !m->other_content) count += m->result_count;
        else return;
    }
    if (!count || count > 16) return;
    r->continuation_ids = xmalloc(count * sizeof(char *));
    for (int i = 0; i < msgs->len; i++) {
        const chat_msg *m = &msgs->v[i];
        if (!strcmp(m->role, "tool"))
            r->continuation_ids[r->continuation_count++] = xstrdup(m->tool_call_id);
        else for (size_t k = 0; k < m->result_count; k++)
            r->continuation_ids[r->continuation_count++] = xstrdup(m->result_ids[k]);
    }
}

static bool request_tokenize_multimodal_prompt(p36_engine *e, server *s,
                                               request *r,
                                               const chat_msgs *msgs, int ctx_size,
                                               char *err, size_t errlen) {
    size_t count = 0;
    for (int i = 0; msgs && i < msgs->len; i++) count += msgs->v[i].images.len;
    if (count == 0) {
        p36_tokenize_rendered_chat(e, r->prompt_text, &r->prompt);
        return true;
    }
    if (count > 16) {
        snprintf(err, errlen, "too many images; at most 16 are allowed");
        return false;
    }
    if (!e || !s || !p36_engine_has_vision(e)) {
        snprintf(err, errlen, "image input requires starting p36-server with --vision FILE");
        return false;
    }

    server_image_input **inputs = xmalloc(count * sizeof(inputs[0]));
    p36_vision_embedding *embeddings = xmalloc(count * sizeof(embeddings[0]));
    memset(embeddings, 0, count * sizeof(embeddings[0]));
    size_t next = 0;
    for (int i = 0; i < msgs->len; i++) {
        for (size_t j = 0; j < msgs->v[i].images.len; j++)
            inputs[next++] = &msgs->v[i].images.v[j];
    }

    bool ok = true;
    server_inference_lock(s);
    /* the request's image_max_tokens (0 = absent) is clamped to the server option inside the cap resolver;
     * the effective value is part of the embedding cache key. */
    p36_image_cap_set_request(r->image_max_tokens);
    {
        uint32_t cap_min = 0, cap_max = 0;
        p36_image_cap_effective(&cap_min, &cap_max);
        for (size_t i = 0; i < count; i++) inputs[i]->cap_tokens = cap_max;
    }
    for (size_t i = 0; i < count; i++) {
        if (!server_encode_image(s, inputs[i], &embeddings[i], err, errlen)) {
            ok = false;
            break;
        }
    }
    p36_image_cap_set_request(0);
    server_inference_unlock(s);
    if (!ok) goto done;

    r->images = xmalloc(count * sizeof(r->images[0]));
    r->image_markers = xmalloc(count * sizeof(r->image_markers[0]));
    memset(r->images, 0, count * sizeof(r->images[0]));
    const char *cursor = r->prompt_text;
    for (size_t i = 0; i < count; i++) {
        const char *marker = strstr(cursor, inputs[i]->marker);
        if (!marker) {
            snprintf(err, errlen, "image marker was lost while rendering the request");
            ok = false;
            break;
        }
        char *prefix = xstrndup(cursor, (size_t)(marker - cursor));
        p36_tokenize_rendered_chat(e, prefix, &r->prompt);
        free(prefix);
        /* never shrink an image further to fit; refuse with a clear 400 instead */
        if (!p36_image_ctx_check(embeddings[i].token_count, ctx_size, r->prompt.len, err, errlen)) {
            ok = false;
            break;
        }
        if (!p36_prompt_append_vision(e, &r->prompt, &r->images[i],
                                      &embeddings[i], err, errlen)) {
            ok = false;
            break;
        }
        r->image_count++;
        memcpy(r->image_markers[i], inputs[i]->marker, sizeof(r->image_markers[i]));
        cursor = marker + strlen(inputs[i]->marker);
    }
    if (ok) {
        p36_tokenize_rendered_chat(e, cursor, &r->prompt);
        char *rendered = render_tokens_text(e, &r->prompt, NULL);
        free(r->prompt_text);
        r->prompt_text = rendered;
    }

done:
    for (size_t i = 0; i < count; i++)
        p36_vision_embedding_free(&embeddings[i]);
    free(embeddings);
    free(inputs);
    if (!ok) {
        p36_tokens_free(&r->prompt);
        for (size_t i = 0; i < r->image_count; i++)
            p36_vision_embedding_free(&r->images[i].embedding);
        free(r->images);
        free(r->image_markers);
        r->image_markers = NULL;
        r->images = NULL;
        r->image_count = 0;
    }
    return ok;
}

