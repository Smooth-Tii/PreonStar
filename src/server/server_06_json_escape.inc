static void json_escape_fragment_n(buf *b, const char *s, size_t n);

static void json_escape_n(buf *b, const char *s, size_t n) {
    buf_putc(b, '"');
    if (s && n) json_escape_fragment_n(b, s, n);
    buf_putc(b, '"');
}

static void json_escape(buf *b, const char *s) {
    json_escape_n(b, s, strlen(s));
}

/* Bytes of the UTF-8 sequence at s, n > 0.  *valid is false when it is
 * malformed or cut; the result is then the part to replace (at least 1). */
static size_t utf8_sequence_len(const char *s, size_t n, bool *valid) {
    const unsigned char *u = (const unsigned char *)s;
    const size_t need = (size_t)utf8_expected_len(u[0]);
    size_t i = 1;
    for (; i < need && i < n; i++) {
        unsigned char lo = 0x80, hi = 0xbf;
        if (i == 1) {
            /* No overlong forms, no surrogates, nothing above U+10FFFF. */
            if (u[0] == 0xe0) lo = 0xa0;
            else if (u[0] == 0xed) hi = 0x9f;
            else if (u[0] == 0xf0) lo = 0x90;
            else if (u[0] == 0xf4) hi = 0x8f;
        }
        if (u[i] < lo || u[i] > hi) break;
    }
    *valid = i == need && (need > 1 || u[0] < 0x80);
    return i;
}

/* JSON must be valid UTF-8, but model text need not be: one token can hold
 * part of a character.  Replace what is not UTF-8 with U+FFFD, or strict
 * clients reject the whole response.  Stream callers pass whole characters
 * (utf8_stream_safe_len), so a character split over tokens is not replaced. */
static void json_escape_fragment_n(buf *b, const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c == '"' || c == '\\') {
            buf_putc(b, '\\');
            buf_putc(b, (char)c);
        } else if (c == '\n') {
            buf_puts(b, "\\n");
        } else if (c == '\r') {
            buf_puts(b, "\\r");
        } else if (c == '\t') {
            buf_puts(b, "\\t");
        } else if (c < 0x20) {
            buf_printf(b, "\\u%04x", (unsigned)c);
        } else if (c < 0x80) {
            buf_putc(b, (char)c);
        } else {
            bool valid;
            const size_t len = utf8_sequence_len(s + i, n - i, &valid);
            if (valid) buf_append(b, s + i, len);
            else buf_puts(b, "\xef\xbf\xbd");
            i += len - 1;
        }
    }
}

static const char *find_any_tool_start(const char *s) {
    return s ? strstr(s, P36_TOOL_CALLS_START) : NULL;
}

static const char *find_any_tool_end(const char *s) {
    return s ? strstr(s, P36_TOOL_CALLS_END) : NULL;
}


static size_t trim_tool_separator_ws(const char *raw, size_t start, size_t limit) {
    while (limit > start && isspace((unsigned char)raw[limit - 1])) limit--;
    return limit;
}

static char *qwen_tool_tag_value(const char *tag, const char *prefix) {
    size_t prefix_len = strlen(prefix);
    size_t tag_len = strlen(tag);
    if (tag_len <= prefix_len || strncmp(tag, prefix, prefix_len) != 0 ||
        tag[tag_len - 1] != '>') return NULL;
    size_t len = tag_len - prefix_len - 1;
    while (len && isspace((unsigned char)tag[prefix_len + len - 1])) len--;
    return len ? xstrndup(tag + prefix_len, len) : NULL;
}

typedef struct qwen_tool_syntax {
    const char *tool_calls_start;
    const char *tool_calls_end;
    const char *invoke_start;
    const char *invoke_end;
    const char *param_start;
    const char *param_end;
} qwen_tool_syntax;

static bool raw_full_lit(const char *raw, size_t raw_len, size_t pos, const char *lit);
static const char *find_lit_bounded(const char *s, size_t n, const char *lit);
static bool qwen_tool_find_tool_start(const char *raw, size_t raw_len,
                                 size_t *pos_out,
                                 const qwen_tool_syntax **syn_out);

static const char *find_tool_structural_text(const char *s, const char *needle, bool last);

static void split_reasoning_content(const char *text, size_t n, char **content_out, char **reasoning_out) {
    char *s = xstrndup(text ? text : "", n);
    char *body = s;
    if (!strncmp(body, "<think>", 7)) body += 7;

    char *think_end = (char *)find_tool_structural_text(body, "</think>", false);
    if (think_end) {
        *think_end = '\0';
        *reasoning_out = xstrdup(body);
        /* Qwen-family models emit "</think>\n\n" before the answer; drop those
         * newlines like the chat templates' lstrip('\n') does on history. */
        const char *c = think_end + 8;
        while (*c == '\n') c++;
        *content_out = xstrdup(c);
    } else {
        *reasoning_out = NULL;
        *content_out = xstrdup(s);
    }
    free(s);
}

static void unterminated_reasoning(const char *text,
                                   char **content_out,
                                   char **reasoning_out) {
    const char *body = text ? text : "";
    if (!strncmp(body, "<think>", 7)) body += 7;
    *reasoning_out = xstrdup(body);
    *content_out = xstrdup("");
}

static void unterminated_reasoning_before_tool(const char *text,
                                               size_t prefix_len,
                                               char **content_out,
                                               char **reasoning_out) {
    const char *body = text ? text : "";
    size_t body_len = strlen(body);
    if (prefix_len > body_len) prefix_len = body_len;
    if (prefix_len >= 7 && !strncmp(body, "<think>", 7)) {
        body += 7;
        prefix_len -= 7;
    }
    *reasoning_out = xstrndup(body, prefix_len);
    *content_out = xstrdup("");
}

static size_t raw_skip_ascii_ws(const char *raw, size_t raw_len, size_t pos) {
    while (pos < raw_len && isspace((unsigned char)raw[pos])) pos++;
    return pos;
}

/* Parameter bodies are literal data, even when they contain thinking or tool tags. */
static const char *find_tool_structural_text(const char *s, const char *needle,
                                            bool last) {
    const char *found = NULL;
    if (!s) return NULL;
    while (*s) {
        if (!strncmp(s, needle, strlen(needle))) {
            found = s;
            if (!last) return found;
        }
        if (!strncmp(s, P36_PARAM_START, strlen(P36_PARAM_START))) {
            const char *tag = strchr(s, '>');
            const char *end = tag ? strstr(tag + 1, P36_PARAM_END) : NULL;
            if (!end) {
                /* Unclosed <parameter=...> (e.g. mentioned in prose/thinking):
                 * do not abort the search for structural markers like </think>. */
                s++;
                continue;
            }
            s = end + strlen(P36_PARAM_END);
        } else if (!strncmp(s, P36_TOOL_CALLS_START, strlen(P36_TOOL_CALLS_START))) {
            const char *p = s + strlen(P36_TOOL_CALLS_START);
            while (*p && isspace((unsigned char)*p)) p++;
            if (*p == '{' && json_skip_value(&p)) {
                s = p;
            } else {
                s++;
            }
        } else s++;
    }
    return found;
}


static bool qwen_tool_read_tag(const char *raw, size_t raw_len, size_t pos,
                          char **tag_out, size_t *after_out) {
    if (!raw || pos >= raw_len) return false;
    const char *tag_end = memchr(raw + pos, '>', raw_len - pos);
    if (!tag_end) return false;
    *tag_out = xstrndup(raw + pos, (size_t)(tag_end - (raw + pos) + 1));
    *after_out = (size_t)(tag_end - raw) + 1;
    return true;
}

static void qwen_tool_append_json_value(buf *out, const char *value, size_t len,
                                        bool force_string) {
    if (len && value[0] == '\n') {
        value++;
        len--;
    }
    if (len && value[len - 1] == '\n') len--;
    char *raw = xstrndup(value, len);
    p36_tool_text_unescape(raw, P36_PARAM_END);
    if (!force_string && json_raw_value_is_complete(raw)) {
        char *minified = json_minify_raw_value(raw);
        buf_puts(out, minified);
        free(minified);
    } else {
        json_escape(out, raw);
    }
    free(raw);
}

static bool parse_json_tool_call(const char **p, tool_call *tc) {
    if (!parse_function_call(p, tc)) {
        tool_call_free(tc);
        return false;
    }
    if (!tc->name || !tc->name[0]) {
        tool_call_free(tc);
        return false;
    }
    if (!tc->arguments || !tc->arguments[0]) {
        free(tc->arguments);
        tc->arguments = xstrdup("{}");
    } else {
        char *minified = json_minify_raw_value(tc->arguments);
        free(tc->arguments);
        tc->arguments = minified;
    }
    return true;
}

static bool parse_generated_message_with_orders(const char *text, bool thinking,
                                                const tool_schema_orders *orders,
                                                char **content_out,
                                                char **reasoning_out,
                                                tool_calls *calls) {
    text = text ? text : "";
    size_t raw_len = strlen(text);
    const char *tool_search = text;
    bool recovered_unclosed_tool = false;
    if (thinking) {
        const char *think_end = find_tool_structural_text(text, "</think>", true);
        if (!think_end) {
            const char *candidate = find_any_tool_start(text);
            if (!candidate || !find_any_tool_end(candidate)) {
                unterminated_reasoning(text, content_out, reasoning_out);
                return true;
            }
            tool_search = candidate;
            recovered_unclosed_tool = true;
        } else {
            tool_search = think_end + strlen("</think>");
        }
    }
    const char *start = strstr(tool_search, P36_TOOL_CALLS_START);
    if (!start) {
        split_reasoning_content(text, raw_len, content_out, reasoning_out);
        return true;
    }

    size_t content_len = trim_tool_separator_ws(text, 0, (size_t)(start - text));
    size_t pos = (size_t)(start - text);
    size_t raw_end = pos;
    while (pos < raw_len && raw_full_lit(text, raw_len, pos, P36_TOOL_CALLS_START)) {
        pos += strlen(P36_TOOL_CALLS_START);
        pos = raw_skip_ascii_ws(text, raw_len, pos);
        if (pos < raw_len && text[pos] == '{') {
            const char *p = text + pos;
            tool_call tc = {0};
            if (!parse_json_tool_call(&p, &tc)) return false;
            pos = raw_skip_ascii_ws(text, raw_len, (size_t)(p - text));
            if (!raw_full_lit(text, raw_len, pos, P36_TOOL_CALLS_END)) {
                tool_call_free(&tc);
                return false;
            }
            pos += strlen(P36_TOOL_CALLS_END);
            raw_end = pos;
            tool_calls_push(calls, tc);
            pos = raw_skip_ascii_ws(text, raw_len, pos);
            continue;
        }
        if (!raw_full_lit(text, raw_len, pos, P36_INVOKE_START)) return false;

        char *tag = NULL;
        size_t after = 0;
        if (!qwen_tool_read_tag(text, raw_len, pos, &tag, &after)) return false;
        tool_call tc = {0};
        tc.name = qwen_tool_tag_value(tag, P36_INVOKE_START);
        free(tag);
        if (!tc.name) return false;
        pos = after;

        buf args = {0};
        buf_putc(&args, '{');
        bool wrote = false;
        for (;;) {
            pos = raw_skip_ascii_ws(text, raw_len, pos);
            if (raw_full_lit(text, raw_len, pos, P36_INVOKE_END)) break;
            if (!raw_full_lit(text, raw_len, pos, P36_PARAM_START)) goto bad_call;
            tag = NULL;
            if (!qwen_tool_read_tag(text, raw_len, pos, &tag, &after)) goto bad_call;
            char *name = qwen_tool_tag_value(tag, P36_PARAM_START);
            free(tag);
            if (!name) goto bad_call;
            const char *end = find_lit_bounded(text + after, raw_len - after,
                                               P36_PARAM_END);
            if (!end) {
                free(name);
                goto bad_call;
            }
            if (wrote) buf_putc(&args, ',');
            json_escape(&args, name);
            buf_putc(&args, ':');
            qwen_tool_append_json_value(&args, text + after,
                                        (size_t)(end - (text + after)),
                                        tool_schema_param_is_string(orders, tc.name, name));
            free(name);
            wrote = true;
            pos = (size_t)(end - text) + strlen(P36_PARAM_END);
        }
        buf_putc(&args, '}');
        tc.arguments = buf_take(&args);
        pos += strlen(P36_INVOKE_END);
        pos = raw_skip_ascii_ws(text, raw_len, pos);
        if (!raw_full_lit(text, raw_len, pos, P36_TOOL_CALLS_END)) goto bad_call;
        pos += strlen(P36_TOOL_CALLS_END);
        raw_end = pos;
        tool_calls_push(calls, tc);
        pos = raw_skip_ascii_ws(text, raw_len, pos);
        continue;

bad_call:
        buf_free(&args);
        tool_call_free(&tc);
        return false;
    }

    if (calls->len == 0) return false;
    if (pos < raw_len) return false;
    calls->raw_tool_text = xstrndup(start, raw_end - (size_t)(start - text));
    if (recovered_unclosed_tool) {
        unterminated_reasoning_before_tool(text, content_len,
                                           content_out, reasoning_out);
    } else {
        split_reasoning_content(text, content_len, content_out, reasoning_out);
    }
    return true;
}

static bool parse_generated_message_ex(const char *text, bool thinking,
                                       char **content_out,
                                       char **reasoning_out, tool_calls *calls) {
    return parse_generated_message_with_orders(text, thinking, NULL,
                                               content_out, reasoning_out, calls);
}

static bool parse_generated_message(const char *text, char **content_out,
                                    char **reasoning_out, tool_calls *calls) {
    return parse_generated_message_ex(text, false, content_out, reasoning_out, calls);
}

static const char *tool_parse_failure_recovery_finish(const char *finish) {
    /* Once Qwen parsing failed there is no executable tool call to report.
     * Preserve a true length stop, because callers can distinguish truncation
     * from a completed turn.  Every other non-error tool-parse failure becomes
     * a normal assistant stop with the raw model text returned as content. */
    if (finish && !strcmp(finish, "length")) return "length";
    return "stop";
}

/* Drop a trailing partial delimiter ("</thi", "<tool_ca") left by a cut-off. */
static void strip_partial_suffix(char *s, const char *marker) {
    if (!s || !marker) return;
    size_t n = strlen(s), m = strlen(marker);
    if (m < 2) return;
    for (size_t k = m - 1; k >= 2; k--) {
        if (n >= k && !strncmp(s + n - k, marker, k)) { s[n - k] = '\0'; return; }
    }
}

static void blank_if_whitespace(char *s) {
    if (!s) return;
    for (char *p = s; *p; p++) if (!isspace((unsigned char)*p)) return;
    *s = '\0';
}

/* The generation ended inside, or just after, a tool call.  Keep every complete
 * call, discard the unfinished tail and any prose after the last complete call,
 * and split the text before the first call into reasoning and content.  Returns
 * false when this is not a truncation (no tool start, or a closed but malformed
 * call, which the caller returns as text for the model to see). */
static bool recover_truncated_tool_with_orders(const char *text, bool thinking,
                                               const tool_schema_orders *orders,
                                               char **content_out, char **reasoning_out,
                                               tool_calls *calls, bool *tail_was_partial) {
    const char *think_end = thinking ? find_tool_structural_text(text, "</think>", true) : NULL;
    if (thinking && !think_end) return false;
    const char *first = find_any_tool_start(think_end ? think_end + 8 : text);
    if (!first) return false;

    size_t best_end = 0;
    for (const char *e = find_any_tool_end(first); e; e = find_any_tool_end(e + 1)) {
        size_t end = (size_t)(e - text) + strlen(P36_TOOL_CALLS_END);
        char *sub = xstrndup(first, end - (size_t)(first - text));
        tool_calls tmp = {0};
        char *c = NULL, *r = NULL;
        bool ok = parse_generated_message_with_orders(sub, false, orders, &c, &r, &tmp) && tmp.len > 0;
        free(sub); free(c); free(r);
        if (ok) { best_end = end; tool_calls_free(calls); *calls = tmp; }
        else tool_calls_free(&tmp);
    }
    if (!best_end && find_any_tool_end(first)) return false;   /* closed but malformed */

    const char *tail = text + best_end;
    if (best_end) {
        while (*tail && isspace((unsigned char)*tail)) tail++;
        if (!*tail) { tool_calls_free(calls); return false; }  /* complete: normal path */
    }
    *tail_was_partial = !best_end || find_any_tool_start(tail) != NULL;
    size_t content_len = trim_tool_separator_ws(text, 0, (size_t)(first - text));
    split_reasoning_content(text, content_len, content_out, reasoning_out);
    return true;
}

/* ---- Dialect repair for malformed tool calls ----------------
 * Models sometimes emit a tool call the strict parser rejects:
 *   (a) a well-formed <tool_call>/<function=> block the strict path did not
 *       turn into a call (missing </function>, bare <function=> with no
 *       <tool_call> wrapper), left in the content field,
 *   (b) Python-style literals in the arguments (True/False/None, 'single'
 *       quoted strings, trailing commas).
 * This extends the recovery in parse_generated_message_for_response_with_orders.
 * It runs ONLY after the strict parser found no call, or a call whose
 * arguments are not valid JSON.  Output the strict path accepts is never
 * touched.  If a repair does not yield valid JSON the original is kept. */
#define TOOLFIX_A 1
#define TOOLFIX_B 2

static void server_log(p36_log_type type, const char *fmt, ...);

static bool toolfix_valid_json(const char *s) {
    return json_raw_value_is_complete(s) && s && *s;
}

static void toolfix_put_ctl(buf *o, unsigned char d) {
    if (d == '\n') buf_puts(o, "\\n");
    else if (d == '\r') buf_puts(o, "\\r");
    else if (d == '\t') buf_puts(o, "\\t");
    else buf_printf(o, "\\u%04x", (unsigned)d);
}

/* Returns a malloc'd VALID JSON text, or NULL when repair is not possible. */
static char *toolfix_repair_json(const char *s) {
    if (!s) return NULL;
    buf o = {0};
    const char *p = s;
    bool bad = false;
    while (*p && !bad) {
        unsigned char c = (unsigned char)*p;
        if (c == '"') {
            buf_putc(&o, '"');
            p++;
            while (*p && *p != '"') {
                unsigned char d = (unsigned char)*p;
                if (d == '\\' && p[1]) { buf_putc(&o, '\\'); buf_putc(&o, p[1]); p += 2; continue; }
                if (d < 0x20) toolfix_put_ctl(&o, d); else buf_putc(&o, (char)d);
                p++;
            }
            if (!*p) { bad = true; break; }
            buf_putc(&o, '"');
            p++;
        } else if (c == '\'') {
            buf_putc(&o, '"');
            p++;
            while (*p && *p != '\'') {
                unsigned char d = (unsigned char)*p;
                if (d == '\\' && p[1]) {
                    char e = p[1];
                    p += 2;
                    if (e == '\'') buf_putc(&o, '\'');
                    else if (e == '"') buf_puts(&o, "\\\"");
                    else if (e == '\\' || e == 'n' || e == 'r' || e == 't' ||
                             e == 'b' || e == 'f' || e == '/') { buf_putc(&o, '\\'); buf_putc(&o, e); }
                    else if (e == 'u') buf_puts(&o, "\\u");
                    else if (e == 'x' && isxdigit((unsigned char)p[0]) && isxdigit((unsigned char)p[1])) {
                        buf_puts(&o, "\\u00"); buf_putc(&o, p[0]); buf_putc(&o, p[1]); p += 2;
                    } else { buf_puts(&o, "\\\\"); buf_putc(&o, e); }
                    continue;
                }
                if (d == '"') buf_puts(&o, "\\\"");
                else if (d < 0x20) toolfix_put_ctl(&o, d);
                else buf_putc(&o, (char)d);
                p++;
            }
            if (!*p) { bad = true; break; }
            buf_putc(&o, '"');
            p++;
        } else if (isalpha(c) || c == '_') {
            const char *q = p;
            while (isalnum((unsigned char)*q) || *q == '_') q++;
            size_t n = (size_t)(q - p);
            if (n == 4 && !strncmp(p, "True", 4)) buf_puts(&o, "true");
            else if (n == 5 && !strncmp(p, "False", 5)) buf_puts(&o, "false");
            else if (n == 4 && !strncmp(p, "None", 4)) buf_puts(&o, "null");
            else buf_append(&o, p, n);
            p = q;
        } else if (c == ',') {
            const char *q = p + 1;
            while (*q && isspace((unsigned char)*q)) q++;
            if (*q != '}' && *q != ']') buf_putc(&o, ',');
            p++;
        } else {
            buf_putc(&o, (char)c);
            p++;
        }
    }
    char *out = bad ? NULL : buf_take(&o);
    if (bad) buf_free(&o);
    if (out && !toolfix_valid_json(out)) { free(out); out = NULL; }
    return out;
}

/* Repair the arguments of one call in place.  True when changed. */
static bool toolfix_repair_call_args(tool_call *tc) {
    if (!tc || !tc->arguments || toolfix_valid_json(tc->arguments)) return false;
    const char *a = tc->arguments;
    while (*a && isspace((unsigned char)*a)) a++;
    if (*a != '{') return false;
    char *fixed = toolfix_repair_json(tc->arguments);
    if (!fixed) return false;
    char *min = json_minify_raw_value(fixed);
    free(fixed);
    free(tc->arguments);
    tc->arguments = min;
    return true;
}

static bool toolfix_name_ok(const char *s, size_t n) {
    if (!n) return false;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        if (!(isalnum(c) || c == '_' || c == '.' || c == ':' || c == '-')) return false;
    }
    return true;
}

/* Reads "NAME>" at text+pos (after a "<function=" or "<parameter=" prefix).
 * NAME is a restricted identifier; a missing '>' rejects the block. */
static char *toolfix_read_name(const char *text, size_t len, size_t pos, size_t *after) {
    size_t i = pos;
    while (i < len && text[i] != '>' && text[i] != '<' && text[i] != '\n') i++;
    if (i >= len || text[i] != '>') return NULL;
    size_t e = i;
    while (e > pos && isspace((unsigned char)text[e - 1])) e--;
    if (!toolfix_name_ok(text + pos, e - pos)) return NULL;
    *after = i + 1;
    return xstrndup(text + pos, e - pos);
}

static void toolfix_append_value(buf *out, const char *value, size_t len,
                                 bool force_string, bool *argfix) {
    if (len && value[0] == '\n') { value++; len--; }
    if (len && value[len - 1] == '\n') len--;
    char *raw = xstrndup(value, len);
    p36_tool_text_unescape(raw, P36_PARAM_END);
    if (!force_string && json_raw_value_is_complete(raw)) {
        char *minified = json_minify_raw_value(raw);
        buf_puts(out, minified);
        free(minified);
        free(raw);
        return;
    }
    if (!force_string) {
        const char *t = raw;
        while (*t && isspace((unsigned char)*t)) t++;
        size_t tl = strlen(t);
        while (tl && isspace((unsigned char)t[tl - 1])) tl--;
        bool lit = (tl == 4 && (!strncmp(t, "True", 4) || !strncmp(t, "None", 4))) ||
                   (tl == 5 && !strncmp(t, "False", 5));
        if (lit || *t == '{' || *t == '[') {
            char *fixed = toolfix_repair_json(raw);
            if (fixed) {
                char *minified = json_minify_raw_value(fixed);
                buf_puts(out, minified);
                free(minified);
                free(fixed);
                free(raw);
                *argfix = true;
                return;
            }
        }
    }
    json_escape(out, raw);
    free(raw);
}

/* <function=NAME> params </function>; pos is at "<function=".  The closing
 * tag may be replaced by the enclosing </tool_call>. */
static bool toolfix_parse_function(const char *text, size_t len, size_t pos,
                                   const tool_schema_orders *orders,
                                   tool_call *tc, size_t *end, bool *argfix) {
    size_t after = 0;
    char *name = toolfix_read_name(text, len, pos + strlen(P36_INVOKE_START), &after);
    if (!name) return false;
    tc->name = name;
    pos = after;
    buf args = {0};
    buf_putc(&args, '{');
    bool wrote = false;
    for (;;) {
        pos = raw_skip_ascii_ws(text, len, pos);
        if (raw_full_lit(text, len, pos, P36_INVOKE_END)) { pos += strlen(P36_INVOKE_END); break; }
        if (raw_full_lit(text, len, pos, P36_TOOL_CALLS_END) || pos >= len) {
            if (!wrote) goto bad;      /* a bare name with no close is not a block */
            break;
        }
        if (!raw_full_lit(text, len, pos, P36_PARAM_START)) goto bad;
        char *pname = toolfix_read_name(text, len, pos + strlen(P36_PARAM_START), &after);
        if (!pname) goto bad;
        const char *pend = find_lit_bounded(text + after, len - after, P36_PARAM_END);
        if (!pend) { free(pname); goto bad; }
        if (wrote) buf_putc(&args, ',');
        json_escape(&args, pname);
        buf_putc(&args, ':');
        toolfix_append_value(&args, text + after, (size_t)(pend - (text + after)),
                             tool_schema_param_is_string(orders, name, pname), argfix);
        free(pname);
        wrote = true;
        pos = (size_t)(pend - text) + strlen(P36_PARAM_END);
    }
    buf_putc(&args, '}');
    tc->arguments = buf_take(&args);
    *end = pos;
    return true;
bad:
    buf_free(&args);
    return false;
}

/* <tool_call>{json-ish}</tool_call>; pos is just after "<tool_call>". */
static bool toolfix_parse_json_body(const char *text, size_t len, size_t pos,
                                    tool_call *tc, size_t *end, bool *argfix) {
    const char *close = find_lit_bounded(text + pos, len - pos, P36_TOOL_CALLS_END);
    if (!close) return false;
    char *body = xstrndup(text + pos, (size_t)(close - (text + pos)));
    char *fixed = NULL;
    const char *src = body;
    if (!toolfix_valid_json(body)) {
        fixed = toolfix_repair_json(body);
        if (!fixed) { free(body); return false; }
        src = fixed;
        *argfix = true;
    }
    const char *p = src;
    bool ok = parse_json_tool_call(&p, tc);
    free(body);
    free(fixed);
    if (!ok) return false;
    *end = (size_t)(close - text) + strlen(P36_TOOL_CALLS_END);
    return true;
}

/* Scan BODY for recoverable blocks.  Everything that is not a recovered block
 * goes to RESIDUE.  Returns the number of calls recovered. */
static int toolfix_recover_blocks(const char *body, const tool_schema_orders *orders,
                                  tool_calls *calls, buf *residue, buf *fixed_flags) {
    size_t len = strlen(body);
    size_t pos = 0;
    while (pos < len) {
        const char *tc_at = find_lit_bounded(body + pos, len - pos, P36_TOOL_CALLS_START);
        const char *fn_at = find_lit_bounded(body + pos, len - pos, P36_INVOKE_START);
        const char *at = tc_at && fn_at ? (tc_at < fn_at ? tc_at : fn_at) : (tc_at ? tc_at : fn_at);
        if (!at) break;
        size_t apos = (size_t)(at - body);
        buf_append(residue, body + pos, apos - pos);
        tool_call tc = {0};
        size_t end = 0;
        bool argfix = false, ok = false;
        if (at == tc_at) {
            size_t q = raw_skip_ascii_ws(body, len, apos + strlen(P36_TOOL_CALLS_START));
            if (raw_full_lit(body, len, q, P36_INVOKE_START)) {
                ok = toolfix_parse_function(body, len, q, orders, &tc, &end, &argfix);
                if (ok) {
                    end = raw_skip_ascii_ws(body, len, end);
                    if (raw_full_lit(body, len, end, P36_TOOL_CALLS_END)) end += strlen(P36_TOOL_CALLS_END);
                }
            } else if (q < len && body[q] == '{') {
                ok = toolfix_parse_json_body(body, len, q, &tc, &end, &argfix);
            }
        } else {
            ok = toolfix_parse_function(body, len, apos, orders, &tc, &end, &argfix);
        }
        if (ok && tc.name && tc.name[0]) {
            if (!tc.arguments || !tc.arguments[0]) { free(tc.arguments); tc.arguments = xstrdup("{}"); }
            tool_calls_push(calls, tc);
            buf_putc(fixed_flags, argfix ? 1 : 0);   /* per call: were the arguments repaired */
            pos = end;
        } else {
            tool_call_free(&tc);
            buf_putc(residue, '<');
            pos = apos + 1;
        }
    }
    if (pos < len) buf_append(residue, body + pos, len - pos);
    return calls->len;
}

/* Entry point.  Returns TOOLFIX_A / TOOLFIX_B bits (0 = nothing changed).
 * TEXT is the full generated text.  CONTENT/REASONING/CALLS are the strict
 * parser's results and are replaced only when a repair succeeds. */
static int tool_repair_apply(const char *text, bool thinking,
                             const tool_schema_orders *orders,
                             char **content_out, char **reasoning_out,
                             tool_calls *calls) {
    int kinds = 0;
    text = text ? text : "";
    if (calls->len == 0 &&
        (strstr(text, P36_TOOL_CALLS_START) || strstr(text, P36_INVOKE_START))) {
        const char *body = text;
        bool usable = true;
        if (thinking) {
            const char *te = find_tool_structural_text(text, "</think>", true);
            if (te) body = te + strlen("</think>"); else usable = false;
        }
        if (usable) {
            tool_calls got = {0};
            buf residue = {0};
            buf flags = {0};
            if (toolfix_recover_blocks(body, orders, &got, &residue, &flags) > 0) {
                char *head = xstrndup(text, (size_t)(body - text));
                buf nt = {0};
                buf_puts(&nt, head);
                free(head);
                buf_puts(&nt, residue.ptr ? residue.ptr : "");
                size_t n = nt.len;
                while (n && isspace((unsigned char)nt.ptr[n - 1])) n--;
                char *c = NULL, *r = NULL;
                split_reasoning_content(nt.ptr, n, &c, &r);
                free(*content_out); free(*reasoning_out);
                *content_out = c; *reasoning_out = r;
                blank_if_whitespace(*content_out);
                buf_free(&nt);
                tool_calls_free(calls);
                *calls = got;
                kinds |= TOOLFIX_A;
                for (int i = 0; i < calls->len; i++) {
                    bool fixed = flags.ptr && flags.ptr[i] != 0;
                    server_log(P36_LOG_TOOL, "p36-server: tool-call repair kind=a tool=%s",
                               calls->v[i].name);
                    if (fixed) {
                        kinds |= TOOLFIX_B;
                        server_log(P36_LOG_TOOL, "p36-server: tool-call repair kind=b tool=%s",
                                   calls->v[i].name);
                    }
                }
            }
            buf_free(&residue);
            buf_free(&flags);
        }
    } else {
        for (int i = 0; i < calls->len; i++) {
            if (toolfix_repair_call_args(&calls->v[i])) {
                kinds |= TOOLFIX_B;
                server_log(P36_LOG_TOOL, "p36-server: tool-call repair kind=b tool=%s",
                           calls->v[i].name ? calls->v[i].name : "");
            }
        }
    }
    return kinds;
}

static bool parse_generated_message_for_response_with_orders(const char *text,
                                                             bool thinking,
                                                             bool has_tools,
                                                             bool saw_tool_start,
                                                             const tool_schema_orders *orders,
                                                             const char **finish_io,
                                                             char *err,
                                                             size_t errlen,
                                                             char **content_out,
                                                             char **reasoning_out,
                                                             tool_calls *calls,
                                                             bool *recovered_out,
                                                             bool *incomplete_tool_out) {
    if (recovered_out) *recovered_out = false;
    if (incomplete_tool_out) *incomplete_tool_out = false;
    const char *fin = finish_io && *finish_io ? *finish_io : "stop";
    const bool cut = !strcmp(fin, "length") || !strcmp(fin, "action_budget") ||
                     !strcmp(fin, "repetition");

    bool parsed_ok = parse_generated_message_with_orders(text ? text : "", thinking, orders,
                                                         content_out, reasoning_out, calls);
    if (!parsed_ok && has_tools && strcmp(fin, "error") != 0) {
        free(*content_out); free(*reasoning_out);
        *content_out = NULL; *reasoning_out = NULL;
        tool_calls_free(calls);
        bool partial = false;
        if (recover_truncated_tool_with_orders(text ? text : "", thinking, orders,
                                               content_out, reasoning_out, calls, &partial)) {
            if (incomplete_tool_out) *incomplete_tool_out = partial;
            parsed_ok = true;
        } else {
            *content_out = NULL; *reasoning_out = NULL;
        }
    }
    if (has_tools && strcmp(fin, "error") != 0) {
        /* Dialect repair.  After a successful strict parse it only
         * fixes non-JSON arguments of the calls already found.  After a failed
         * parse it runs only when the truncation recovery found nothing to keep
         * (no <tool_call> start, or a closed but malformed block); a cut-off
         * call with a partial tail stays on the truncation path. */
        bool partial_tail = incomplete_tool_out && *incomplete_tool_out;
        if (parsed_ok && !partial_tail) {
            tool_repair_apply(text ? text : "", thinking, orders, content_out, reasoning_out, calls);
        } else if (!parsed_ok) {
            char *c = xstrdup(text ? text : ""), *r = NULL;
            tool_calls got = {0};
            if (tool_repair_apply(text ? text : "", thinking, orders, &c, &r, &got) & TOOLFIX_A) {
                *content_out = c; *reasoning_out = r; *calls = got;
                parsed_ok = true;
                if (cut) *finish_io = "stop";
            } else {
                free(c); free(r); tool_calls_free(&got);
            }
        }
    }
    if (parsed_ok) {
        if (cut) {
            if (has_tools) strip_partial_suffix(*content_out, P36_TOOL_CALLS_START);
            strip_partial_suffix(*reasoning_out, "</think>");
        }
        blank_if_whitespace(*content_out);
        return true;
    }

    free(*content_out);
    free(*reasoning_out);
    *content_out = xstrdup(text ? text : "");
    *reasoning_out = NULL;
    tool_calls_free(calls);

    /* A malformed tool block is model output, not a server failure.  Returning
     * the sampled text as a regular assistant message keeps the API response
     * valid and gives the caller enough transcript context to retry or recover
     * on a later turn, instead of terminating the whole session on
     * finish_reason="error". */
    const char *finish = fin;
    if (has_tools && saw_tool_start && strcmp(finish, "error") != 0) {
        if (finish_io) *finish_io = tool_parse_failure_recovery_finish(finish);
        if (err && errlen) snprintf(err, errlen, "invalid tool call");
        if (recovered_out) *recovered_out = true;
    }
    return false;
}

#ifdef P36_SERVER_TEST
static bool parse_generated_message_for_response(const char *text,
                                                 bool thinking,
                                                 bool has_tools,
                                                 bool saw_tool_start,
                                                 const char **finish_io,
                                                 char *err,
                                                 size_t errlen,
                                                 char **content_out,
                                                 char **reasoning_out,
                                                 tool_calls *calls,
                                                 bool *recovered_out,
                                                 bool *incomplete_tool_out) {
    return parse_generated_message_for_response_with_orders(
        text, thinking, has_tools, saw_tool_start, NULL, finish_io, err, errlen,
        content_out, reasoning_out, calls, recovered_out, incomplete_tool_out);
}
#endif

static void append_json_object_string(buf *b, const char *json) {
    buf tmp = {0};
    append_json_object_or_empty(&tmp, json);
    json_escape(b, tmp.ptr ? tmp.ptr : "{}");
    buf_free(&tmp);
}

static void append_tool_calls_json(buf *b, const tool_calls *calls, const char *id_prefix,
                                   const tool_schema_orders *orders) {
    (void)orders;
    buf_putc(b, '[');
    for (int i = 0; i < calls->len; i++) {
        const tool_call *tc = &calls->v[i];
        if (i) buf_putc(b, ',');
        char idbuf[128];
        snprintf(idbuf, sizeof(idbuf), "%s_tool_%d", id_prefix, i);
        buf_puts(b, "{\"id\":");
        json_escape(b, tc->id ? tc->id : idbuf);
        buf_puts(b, ",\"type\":\"function\",\"function\":{\"name\":");
        json_escape(b, tc->name ? tc->name : "");
        buf_puts(b, ",\"arguments\":");
        append_json_object_string(b, tc->arguments);
        buf_puts(b, "}}");
    }
    buf_putc(b, ']');
}

static void append_tool_call_deltas_json(buf *b, const tool_calls *calls, const char *id_prefix,
                                         const tool_schema_orders *orders) {
    (void)orders;
    buf_putc(b, '[');
    for (int i = 0; i < calls->len; i++) {
        const tool_call *tc = &calls->v[i];
        if (i) buf_putc(b, ',');
        char idbuf[128];
        snprintf(idbuf, sizeof(idbuf), "%s_tool_%d", id_prefix, i);
        buf_puts(b, "{\"index\":");
        buf_printf(b, "%d", i);
        buf_puts(b, ",\"id\":");
        json_escape(b, tc->id ? tc->id : idbuf);
        buf_puts(b, ",\"type\":\"function\",\"function\":{\"name\":");
        json_escape(b, tc->name ? tc->name : "");
        buf_puts(b, ",\"arguments\":");
        append_json_object_string(b, tc->arguments);
        buf_puts(b, "}}");
    }
    buf_putc(b, ']');
}

#define P36_MAX_CORS_ORIGINS 32
#define P36_CORS_FD_CAP 256
#define P36_CORS_ALLOW_HEADERS "Authorization, X-Api-Key, Content-Type, Accept"

typedef struct {
    char scheme[16];
    char host[256];
    uint16_t port;
    char raw[512];
} cors_origin_entry;

static cors_origin_entry g_cors_origins[P36_MAX_CORS_ORIGINS];
static int g_n_cors_origins = 0;

typedef struct {
    bool active;
    int fd;
    char origin[512];
    bool keep_alive;
} cors_fd_entry;

static pthread_mutex_t g_cors_fd_mu = PTHREAD_MUTEX_INITIALIZER;
static cors_fd_entry g_cors_fds[P36_CORS_FD_CAP];

static uint16_t cors_default_port(const char *scheme) {
    if (!strcmp(scheme, "http")) return 80;
    if (!strcmp(scheme, "https")) return 443;
    return 0;
}

static bool cors_parse_port(const char *s, uint16_t *out) {
    if (!s || !s[0]) return false;
    unsigned long v = 0;
    for (const char *p = s; *p; p++) {
        if (*p < '0' || *p > '9') return false;
        v = v * 10ul + (unsigned long)(*p - '0');
        if (v > 65535ul) return false;
    }
    if (v == 0) return false;
    *out = (uint16_t)v;
    return true;
}

static bool cors_origin_parse(const char *s, cors_origin_entry *out) {
    if (!s || !s[0]) return false;
    size_t slen_total = strlen(s);
    if (slen_total >= sizeof(out->raw)) return false;
    for (size_t i = 0; i < slen_total; i++) {
        unsigned char c = (unsigned char)s[i];
        if (c <= 0x20 || c == 0x7f) return false;
    }
    const char *sep = strstr(s, "://");
    if (!sep || sep == s) return false;
    size_t sch_len = (size_t)(sep - s);
    if (sch_len >= sizeof(out->scheme)) return false;
    if (!isalpha((unsigned char)s[0])) return false;
    for (size_t i = 0; i < sch_len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (!isalnum(c) && c != '+' && c != '-' && c != '.') return false;
        out->scheme[i] = (char)tolower(c);
    }
    out->scheme[sch_len] = '\0';

    const char *auth = sep + 3;
    if (!auth[0]) return false;
    if (strcspn(auth, "/\\?#@") != strlen(auth)) return false;

    if (auth[0] == '[') {
        const char *rb = strchr(auth + 1, ']');
        if (!rb || rb == auth + 1) return false;
        size_t hlen = (size_t)(rb - (auth + 1));
        if (hlen >= sizeof(out->host)) return false;
        char tmp[256];
        memcpy(tmp, auth + 1, hlen);
        tmp[hlen] = '\0';
        if (strchr(tmp, '%')) return false;
        struct in6_addr in6;
        if (inet_pton(AF_INET6, tmp, &in6) != 1) return false;
        if (!inet_ntop(AF_INET6, &in6, out->host, sizeof(out->host))) return false;
        const char *rest = rb + 1;
        if (*rest == '\0') {
            out->port = cors_default_port(out->scheme);
        } else if (*rest == ':') {
            if (!cors_parse_port(rest + 1, &out->port)) return false;
        } else {
            return false;
        }
    } else {
        const char *colon = strchr(auth, ':');
        size_t hlen = colon ? (size_t)(colon - auth) : strlen(auth);
        if (colon) {
            if (strchr(colon + 1, ':')) return false;
            if (!cors_parse_port(colon + 1, &out->port)) return false;
        } else {
            out->port = cors_default_port(out->scheme);
        }
        if (hlen == 0 || hlen >= sizeof(out->host)) return false;
        for (size_t i = 0; i < hlen; i++) {
            out->host[i] = (char)tolower((unsigned char)auth[i]);
        }
        out->host[hlen] = '\0';
    }
    memcpy(out->raw, s, slen_total + 1);
    return true;
}

static bool server_add_cors_origin(const char *raw) {
    if (!raw) return false;
    while (*raw == ' ' || *raw == '\t') raw++;
    size_t len = strlen(raw);
    while (len > 0 && (raw[len - 1] == ' ' || raw[len - 1] == '\t')) len--;
    if (len == 0 || len >= sizeof(g_cors_origins[0].raw)) return false;
    char trimmed[512];
    memcpy(trimmed, raw, len);
    trimmed[len] = '\0';

    cors_origin_entry entry;
    if (!cors_origin_parse(trimmed, &entry)) return false;
    for (int i = 0; i < g_n_cors_origins; i++) {
        if (!strcmp(g_cors_origins[i].scheme, entry.scheme) &&
            !strcmp(g_cors_origins[i].host, entry.host) &&
            g_cors_origins[i].port == entry.port) {
            return true;
        }
    }
    if (g_n_cors_origins >= P36_MAX_CORS_ORIGINS) return false;
    g_cors_origins[g_n_cors_origins++] = entry;
    return true;
}

static void header_origin(const char *h, size_t n, char *out, size_t outlen) {
    if (!out || outlen == 0) return;
    out[0] = '\0';
    const char *p = h, *end = h + n;
    bool seen = false;
    while (p < end) {
        const char *line = p;
        while (p < end && *p != '\n') p++;
        size_t len = (size_t)(p - line);
        if (len && line[len - 1] == '\r') len--;
        if (len >= 7 && strncasecmp(line, "Origin:", 7) == 0) {
            if (seen) {
                out[0] = '\0';
                return;
            }
            seen = true;
            const char *v = line + 7;
            const char *lend = line + len;
            while (v < lend && (*v == ' ' || *v == '\t')) v++;
            while (lend > v && (lend[-1] == ' ' || lend[-1] == '\t')) lend--;
            size_t vl = (size_t)(lend - v);
            if (vl > 0 && vl < outlen) {
                memcpy(out, v, vl);
                out[vl] = '\0';
            }
        }
        if (p < end) p++;
    }
}

static void cors_set_fd_origin(int fd, const char *origin) {
    if (fd < 0) return;
    pthread_mutex_lock(&g_cors_fd_mu);
    int empty = -1;
    for (int i = 0; i < P36_CORS_FD_CAP; i++) {
        if (g_cors_fds[i].active && g_cors_fds[i].fd == fd) {
            if (!origin || !origin[0]) {
                g_cors_fds[i].origin[0] = '\0';
                if (!g_cors_fds[i].keep_alive) g_cors_fds[i].active = false;
            } else {
                snprintf(g_cors_fds[i].origin, sizeof(g_cors_fds[i].origin), "%s", origin);
            }
            pthread_mutex_unlock(&g_cors_fd_mu);
            return;
        }
        if (!g_cors_fds[i].active && empty < 0) empty = i;
    }
    if (origin && origin[0] && empty >= 0) {
        g_cors_fds[empty].active = true;
        g_cors_fds[empty].fd = fd;
        g_cors_fds[empty].keep_alive = false;
        snprintf(g_cors_fds[empty].origin, sizeof(g_cors_fds[empty].origin), "%s", origin);
    }
    pthread_mutex_unlock(&g_cors_fd_mu);
}

static void cors_clear_fd_origin(int fd) {
    cors_set_fd_origin(fd, NULL);
}

static void http_set_fd_keepalive(int fd, bool keep_alive) {
    if (fd < 0) return;
    pthread_mutex_lock(&g_cors_fd_mu);
    int empty = -1;
    for (int i = 0; i < P36_CORS_FD_CAP; i++) {
        if (g_cors_fds[i].active && g_cors_fds[i].fd == fd) {
            g_cors_fds[i].keep_alive = keep_alive;
            if (!keep_alive && !g_cors_fds[i].origin[0]) {
                g_cors_fds[i].active = false;
            }
            pthread_mutex_unlock(&g_cors_fd_mu);
            return;
        }
        if (!g_cors_fds[i].active && empty < 0) empty = i;
    }
    if (keep_alive && empty >= 0) {
        g_cors_fds[empty].active = true;
        g_cors_fds[empty].fd = fd;
        g_cors_fds[empty].origin[0] = '\0';
        g_cors_fds[empty].keep_alive = true;
    }
    pthread_mutex_unlock(&g_cors_fd_mu);
}

static bool http_fd_keepalive(int fd) {
    if (fd < 0) return false;
    bool keep = false;
    pthread_mutex_lock(&g_cors_fd_mu);
    for (int i = 0; i < P36_CORS_FD_CAP; i++) {
        if (g_cors_fds[i].active && g_cors_fds[i].fd == fd) {
            keep = g_cors_fds[i].keep_alive;
            break;
        }
    }
    pthread_mutex_unlock(&g_cors_fd_mu);
    return keep;
}

static void http_clear_fd_state(int fd) {
    if (fd < 0) return;
    pthread_mutex_lock(&g_cors_fd_mu);
    for (int i = 0; i < P36_CORS_FD_CAP; i++) {
        if (g_cors_fds[i].active && g_cors_fds[i].fd == fd) {
            g_cors_fds[i].active = false;
            g_cors_fds[i].origin[0] = '\0';
            g_cors_fds[i].keep_alive = false;
            break;
        }
    }
    pthread_mutex_unlock(&g_cors_fd_mu);
}

static void cors_lookup_fd_origin(int fd, char *out, size_t outlen) {
    if (!out || outlen == 0) return;
    out[0] = '\0';
    if (fd < 0) return;
    pthread_mutex_lock(&g_cors_fd_mu);
    for (int i = 0; i < P36_CORS_FD_CAP; i++) {
        if (g_cors_fds[i].active && g_cors_fds[i].fd == fd) {
            snprintf(out, outlen, "%s", g_cors_fds[i].origin);
            break;
        }
    }
    pthread_mutex_unlock(&g_cors_fd_mu);
}

static bool cors_match_origin(const char *origin, char *matched, size_t matched_len) {
    if (!origin || !origin[0]) return false;
    cors_origin_entry req;
    if (!cors_origin_parse(origin, &req)) return false;
    for (int i = 0; i < g_n_cors_origins; i++) {
        if (!strcmp(req.scheme, g_cors_origins[i].scheme) &&
            !strcmp(req.host, g_cors_origins[i].host) &&
            req.port == g_cors_origins[i].port) {
            snprintf(matched, matched_len, "%s", req.raw);
            return true;
        }
    }
    return false;
}

static void append_cors_headers(buf *h, int fd) {
    if (!g_enable_cors && g_n_cors_origins == 0) return;
    if (g_n_cors_origins == 0) {
        buf_puts(h,
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: " P36_CORS_ALLOW_HEADERS "\r\n");
        return;
    }
    char origin[512];
    char matched[512];
    cors_lookup_fd_origin(fd, origin, sizeof(origin));
    if (cors_match_origin(origin, matched, sizeof(matched))) {
        buf_printf(h,
            "Access-Control-Allow-Origin: %s\r\n"
            "Vary: Origin\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: " P36_CORS_ALLOW_HEADERS "\r\n",
            matched);
    } else {
        buf_puts(h,
            "Vary: Origin\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: " P36_CORS_ALLOW_HEADERS "\r\n");
    }
}

static bool http_response_ex(int fd, int code, const char *type,
                             const char *body, const char *extra_headers) {
    const char *reason = code == 200 ? "OK" :
                         code == 400 ? "Bad Request" :
                         code == 401 ? "Unauthorized" :
                         code == 404 ? "Not Found" :
                         code == 413 ? "Payload Too Large" :
                         code == 414 ? "URI Too Long" :
                         code == 500 ? "Internal Server Error" :
                         code == 501 ? "Not Implemented" :
                         code == 503 ? "Service Unavailable" : "Error";
    bool keep_alive = http_fd_keepalive(fd) &&
                      code != 400 && code != 413 && code != 414 && code != 501;
    buf h = {0};
    buf_printf(&h,
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n",
        code, reason, type, strlen(body));
    append_cors_headers(&h, fd);
    if (extra_headers && extra_headers[0]) buf_puts(&h, extra_headers);
    buf_puts(&h, keep_alive ? "Connection: keep-alive\r\n\r\n"
                            : "Connection: close\r\n\r\n");
    bool ok = send_all(fd, h.ptr, h.len) && send_all(fd, body, strlen(body));
    buf_free(&h);
    if (!keep_alive || !ok) http_set_fd_keepalive(fd, false);
    return ok;
}

static bool http_response(int fd, int code, const char *type, const char *body) {
    return http_response_ex(fd, code, type, body, NULL);
}

static bool http_error(int fd, int code, const char *msg) {
    const char *err_type = code == 404 ? "not_found_error" :
                           code >= 500 ? "server_error" : "invalid_request_error";
    buf b = {0};
    buf_puts(&b, "{\"error\":{\"message\":");
    json_escape(&b, msg);
    buf_puts(&b, ",\"type\":");
    json_escape(&b, err_type);
    buf_puts(&b, "}}\n");
    bool ok = http_response(fd, code, "application/json", b.ptr);
    buf_free(&b);
    return ok;
}

/* llama.cpp telemetry errors carry an explicit code and type. Keep this
 * separate from http_error so existing endpoint error shapes are unchanged. */
static bool http_error_typed(int fd, int code, const char *type, const char *msg) {
    buf b = {0};
    buf_printf(&b, "{\"error\":{\"code\":%d,\"message\":", code);
    json_escape(&b, msg);
    buf_puts(&b, ",\"type\":");
    json_escape(&b, type ? type : "server_error");
    buf_puts(&b, "}}\n");
    bool ok = http_response(fd, code, "application/json", b.ptr);
    buf_free(&b);
    return ok;
}

static bool http_error_not_supported(int fd, const char *msg) {
    return http_error_typed(fd, 501, "not_supported_error", msg);
}

