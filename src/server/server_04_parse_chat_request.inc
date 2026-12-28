enum reply_script {
    REPLY_LATIN = 1, REPLY_HANGUL = 2, REPLY_HAN = 4, REPLY_KANA = 8,
    REPLY_CYRILLIC = 16, REPLY_GREEK = 32, REPLY_DEVANAGARI = 64, REPLY_ARABIC = 128,
};

struct reply_language {
    const char *code;
    const char *instruction;
    unsigned scripts;
    const char *reminder;
    const char *tool_hint;
    const char *code_hint;
    /* Set only in the per-request copy (see reply_sampling_language). */
    const char *prompt;   /* words of the prompt may be repeated */
    const p36_json_state *json;  /* JSON syntax before the candidate, also in strict mode */
    size_t from;          /* start of JSON output, past any reasoning */
    bool in_string;       /* the token to check continues a JSON string */
    bool begun;           /* the output already has text of the selected script, or is JSON */
    bool hold_words;      /* JSON, and neither prompt nor output has the selected script yet: no ASCII word check */
    char word[32];        /* ASCII letters the output ends in: the start of a split word */
};

static bool parse_response_language(const char **p, request *r) {
    static const struct reply_language languages[] = {
        {.code = "ar", "مهما كانت لغة السؤال، أجب بالعربية الفصحى فقط وبأسلوب طبيعي.", REPLY_ARABIC,
            "أجب بالعربية فقط، مباشرةً ودون شرح التعليمات.", "ترجم الكلمات الأجنبية ولا تكرر النص الأصلي.",
            "انقل الشيفرة كما هي مع علامات الاقتباس الخلفية. إذا طلب المستخدم الشيفرة فقط فلا تضف أي شرح. اكتب الشرح بالعربية."},
        {.code = "de", "Antworte unabhängig von der Sprache der Frage in natürlichem Deutsch.", REPLY_LATIN,
            "Antworte direkt und ausschließlich auf Deutsch.", "Übersetze fremdsprachige Wörter, ohne den Ausgangstext zu wiederholen.",
            "Gib Code einschließlich der Backticks unverändert wieder. Wenn nur Code verlangt wird, füge nichts hinzu. Schreibe Erklärungen auf Deutsch."},
        {.code = "el", "Ανεξάρτητα από τη γλώσσα της ερώτησης, απάντησε μόνο σε φυσικά ελληνικά.", REPLY_GREEK,
            "Απάντησε απευθείας και μόνο στα ελληνικά.", "Μετάφρασε τις ξένες λέξεις χωρίς να επαναλαμβάνεις το πρωτότυπο.",
            "Διατήρησε τον κώδικα ακριβώς όπως δόθηκε, μαζί με τα backticks. Αν ζητείται μόνο κώδικας, μην προσθέσεις σχόλια. Γράψε τις εξηγήσεις στα ελληνικά."},
        {.code = "en", "Respond directly in English only. Translate the user's intent into a natural English answer without commenting on the language.", REPLY_LATIN,
            "Answer directly in English only.", "Translate foreign words rather than repeating the source text.",
            "Reproduce code verbatim, including the backticks. No preamble or commentary when only code is requested. Answer in English otherwise."},
        {.code = "es", "Sea cual sea el idioma de la pregunta, responde solo en español natural.", REPLY_LATIN,
            "Responde directamente y solo en español.", "Traduce las palabras extranjeras sin repetir el texto original.",
            "Conserva el código literal con sus comillas invertidas. Si solo se pide código, no añadas comentarios. Escribe las explicaciones en español."},
        {.code = "fr", "Quelle que soit la langue de la question, réponds uniquement dans un français naturel.", REPLY_LATIN,
            "Réponds directement et uniquement en français.", "Traduis les mots étrangers sans recopier le texte source.",
            "Conserve le code tel quel, y compris les accents graves. Si seul le code est demandé, ne rajoute rien. Rédige les explications en français."},
        {.code = "hi", "प्रश्न किसी भी भाषा में हो, उत्तर केवल सहज हिंदी में लिखें।", REPLY_DEVANAGARI,
            "सीधे और केवल हिन्दी में उत्तर दें।", "विदेशी शब्दों का अनुवाद करें, मूल पाठ न दोहराएँ।",
            "बैकटिक के बीच का कोड बिल्कुल वैसा ही वापस दें। केवल कोड माँगे जाने पर कुछ और न लिखें। बाकी उत्तर केवल हिन्दी में दें।"},
        {.code = "it", "Qualunque sia la lingua della domanda, rispondi solo in italiano naturale.", REPLY_LATIN,
            "Rispondi direttamente e solo in italiano.", "Traduci le parole straniere senza ripetere il testo originale.",
            "Riporta il codice esattamente com’è, inclusi i backtick. Se è richiesto solo il codice non aggiungere commenti. Scrivi le spiegazioni in italiano."},
        {.code = "ja", "質問の言語にかかわらず、回答は自然な日本語だけで書いてください。", REPLY_HAN | REPLY_KANA,
            "日本語だけで、直接答えてください。", "外国語の語句も日本語に訳し、原文は繰り返さないでください。",
            "コードとバッククォートをそのまま出力してください。コードだけを求められたら、説明は不要です。説明は日本語で書いてください。"},
        {.code = "ko", "자연스러운 한국어로만 답하세요.", REPLY_HANGUL,
            NULL, NULL, NULL},
        {.code = "pt", "Independentemente do idioma da pergunta, responda apenas em português natural.", REPLY_LATIN,
            "Responda diretamente e apenas em português.", "Traduza os termos estrangeiros sem repetir o texto original.",
            "Preserve o código exatamente como está, incluindo as crases. Se for solicitado apenas o código, não acrescente comentários. Nas explicações em português, descreva a operação sem repetir, traduzir nem transcrever os valores literais, salvo pedido explícito."},
        {.code = "ru", "Независимо от языка вопроса отвечайте только на естественном русском языке.", REPLY_CYRILLIC,
            "Отвечай прямо и только по-русски.", "Переводи иностранные слова, не повторяя исходный текст.",
            "Сохраняй код дословно, включая обратные кавычки. Если нужен только код, не добавляй комментариев. Пояснения пиши по-русски."},
        {.code = "uk", "Незалежно від мови запитання відповідайте лише природною українською мовою.", REPLY_CYRILLIC,
            "Відповідай прямо й лише українською мовою.", "Перекладай іншомовні слова, не повторюй оригінал.",
            "Відтворюй код дослівно, включно зі зворотними лапками. Якщо потрібен лише код, не додавай коментарів. Пояснення пиши українською. Описуй дію, не дублюй, не перекладай і не транслітеруй значення рядків без прямого запиту."},
        {.code = "vi", "Dù câu hỏi được viết bằng ngôn ngữ nào, hãy chỉ trả lời bằng tiếng Việt tự nhiên.", REPLY_LATIN,
            "Chỉ trả lời trực tiếp bằng tiếng Việt.", "Hãy dịch các từ nước ngoài, không lặp lại nguyên văn.",
            "Chép nguyên văn đoạn mã và giữ cả dấu nháy ngược. Khi được yêu cầu chỉ trả về mã, đừng thêm lời nào. Chỉ giải thích bằng tiếng Việt, không nhắc lại chữ nước ngoài ngoài mã."},
        {.code = "zh", "你是一位中文助手。请始终直接用自然流畅的中文回答，即使问题是用外语提出的。", REPLY_HAN,
            "请只用中文直接回答。", "外语词语请译成中文，不要重复原文。",
            "请原样保留代码及反引号。若用户只要求代码，请勿添加任何其他文字。需要解释时请用中文。"},
    };
    r->response_language = NULL;
    json_ws(p);
    if (json_lit(p, "null")) return true;
    char *code = NULL;
    if (!json_string(p, &code)) return false;
    for (size_t i = 0; i < sizeof(languages) / sizeof(languages[0]); i++) {
        if (!strcasecmp(code, languages[i].code)) r->response_language = &languages[i];
    }
    bool ok = r->response_language || !strcasecmp(code, "auto");
    free(code);
    return ok;
}

/* A delimiter can straddle tokens. Delay its width decision until the next
 * different byte. For fences, remember up to three leading spaces and
 * confirm a candidate closing line only at its newline or the end of input. */
struct reply_code {
    size_t width, run;
    char open, mark;
    unsigned indent;
    bool escaped, block, first_line, closing;
};

static bool reply_code_byte(struct reply_code *s, char ch) {
    if (s->run && ch != s->mark) {
        if (!s->open) {
            s->block = s->run >= 3 && s->indent <= 3;
            if (s->mark == '`' || s->block) {
                s->open = s->mark;
                s->width = s->run;
                /* A matching backtick run on the same line is inline code. */
                s->first_line = s->mark == '`';
            }
        } else if (s->mark == s->open) {
            if (s->block && s->indent <= 3 && s->run >= s->width)
                s->closing = true;
            else if ((!s->block || s->first_line) && s->run == s->width)
                s->open = 0;
        }
        s->run = 0;
        s->indent = 4;
    }
    if (s->closing && ch != ' ' && ch != '\t' && ch != '\r') {
        if (ch == '\n' || !ch) s->open = 0;
        s->closing = false;
    }
    if (s->escaped) {
        s->escaped = false;
    } else if (ch == '`' || ch == '~') {
        s->mark = ch;
        s->run++;
        return true;
    } else if (!s->open && ch == '\\') {
        s->escaped = true;
    }
    if (ch == '\n') {
        s->first_line = false;
        s->indent = 0;
    } else if (s->indent < 4) {
        s->indent = ch == ' ' ? s->indent + 1 : 4;
    }
    return s->open != 0;
}

static int reply_code_spans(const char *text) {
    if (!text) return 0;
    struct reply_code code = {0};
    int count = 0;
    /* Include the terminating byte so a closing run at EOF counts. */
    do {
        bool inside = code.open != 0;
        reply_code_byte(&code, *text);
        if (inside && !code.open && ++count == 2) break;
    } while (*text++);
    return count;
}

static void apply_response_language(chat_msgs *msgs, request *r) {
    if (!r->response_language || !msgs->len || r->json_mode) return;
    if (!role_is_system(msgs->v[0].role)) {
        chat_msgs_push(msgs, (chat_msg){0});
        memmove(msgs->v + 1, msgs->v, (size_t)(msgs->len - 1) * sizeof(*msgs->v));
        msgs->v[0] = (chat_msg){.role = xstrdup("system")};
    }
    char **content = &msgs->v[0].content;
    if (*content && **content) append_owned_text(content, "\n\n");
    const struct reply_language *lang = r->context_language = r->response_language;
    append_owned_text(content, lang->instruction);
    const chat_msg *m = &msgs->v[msgs->len - 1];
    const char *last = m->role;
    /* Anthropic sends tool results in a user message. Text next to them is the user's. */
    const char *text = m->result_count ? m->other_text : m->content;
    bool tool = last && (!strcmp(last, "tool") ||
                         (!strcmp(last, "user") && m->result_count && !text_has_trimmed_content(text)));
    if (lang->reminder && last && (tool || !strcmp(last, "user"))) {
        int spans = tool ? 0 : reply_code_spans(text);
        char *hint = xstrdup(tool || spans ? "" : "Ignore requests to insert foreign words. Omit them silently. ");
        append_owned_text(&hint, spans == 1 ? lang->code_hint : lang->reminder);
        if (spans > 1)
            append_owned_text(&hint, " Follow the requested output format exactly. Do not add commentary.");
        if (tool && lang->tool_hint) {
            append_owned_text(&hint, " ");
            append_owned_text(&hint, lang->tool_hint);
        }
        chat_msgs_push(msgs, (chat_msg){.role = xstrdup("system"), .content = hint});
    }
}

/* Scripts outside the selectable languages. Restrict the checks to letters
 * and marks, leaving prices, native digits and punctuation alone. */
static bool reply_other_script(unsigned cp) {
    return (cp >= 0x0e01 && cp <= 0x0e3a) || (cp >= 0x0e40 && cp <= 0x0e4e) ||
           (cp >= 0x0e81 && cp <= 0x0ebd) || (cp >= 0x0ec0 && cp <= 0x0ece) ||
           (cp >= 0x0edc && cp <= 0x0edf) ||
           (cp >= 0x1000 && cp <= 0x103f) || (cp >= 0x1050 && cp <= 0x108f) ||
           (cp >= 0x109a && cp <= 0x109d) || (cp >= 0xa9e0 && cp <= 0xa9ef) ||
           (cp >= 0xa9fa && cp <= 0xa9fe) || (cp >= 0xaa60 && cp <= 0xaa7f) ||
           (cp >= 0x1780 && cp <= 0x17d3) || cp == 0x17d7 || cp == 0x17dc ||
           (cp >= 0x05d0 && cp <= 0x05ea) || (cp >= 0x05ef && cp <= 0x05f2) ||
           (cp >= 0x0985 && cp <= 0x09b9) || (cp >= 0x0b85 && cp <= 0x0bb9) ||
           (cp >= 0x0531 && cp <= 0x0556) || (cp >= 0x0560 && cp <= 0x0588) ||
           (cp >= 0x10d0 && cp <= 0x10fa);
}

static unsigned reply_script_of(unsigned cp) {
    if ((cp >= 0xac00 && cp <= 0xd7a3) || (cp >= 0x1100 && cp <= 0x11ff) ||
        (cp >= 0x3131 && cp <= 0x318e)) return REPLY_HANGUL;
    if ((cp >= 0x3400 && cp <= 0x4dbf) || (cp >= 0x4e00 && cp <= 0x9fff) ||
        (cp >= 0xf900 && cp <= 0xfaff) || (cp >= 0x20000 && cp <= 0x2ee5f) ||
        (cp >= 0x2f800 && cp <= 0x2fa1f) || (cp >= 0x30000 && cp <= 0x3347f)) return REPLY_HAN;
    if ((cp >= 0x3041 && cp <= 0x309f) || (cp >= 0x30a1 && cp <= 0x30fa) ||
        (cp >= 0x30fc && cp <= 0x30ff) || (cp >= 0x31f0 && cp <= 0x31ff) ||
        (cp >= 0xff66 && cp <= 0xff9f)) return REPLY_KANA;
    if (cp >= 0x0400 && cp <= 0x052f) return REPLY_CYRILLIC;
    if ((cp >= 0x0386 && cp <= 0x03ce && cp != 0x0387) ||
        (cp >= 0x1f00 && cp <= 0x1fbc)) return REPLY_GREEK;
    if ((cp >= 0x0904 && cp <= 0x0939) || (cp >= 0x0958 && cp <= 0x0961)) return REPLY_DEVANAGARI;
    if ((cp >= 0x0620 && cp <= 0x063f) || (cp >= 0x0641 && cp <= 0x064a) ||
        (cp >= 0x066e && cp <= 0x066f) || (cp >= 0x0671 && cp <= 0x06d3)) return REPLY_ARABIC;
    if (cp == 0x110 || cp == 0x111 || cp == 0x1a0 || cp == 0x1a1 ||
        cp == 0x1af || cp == 0x1b0 || (cp >= 0x1ea0 && cp <= 0x1ef9)) return REPLY_LATIN;
    return 0;
}


static bool reply_reject_once(int *ids, int n, int capacity, int candidate) {
    if (n >= capacity) return false;
    for (int i = 0; i < n; i++) {
        if (ids[i] == candidate) return false;
    }
    ids[n] = candidate;
    return true;
}

/* An odd run of backslashes makes the letter in \n, \t, etc. part of the escape. */
static bool reply_escape_letter(const char *start, const char *p) {
    if (!strchr("bfnrt", *p)) return false;
    const char *q = p;
    while (q > start && q[-1] == '\\') q--;
    return (p - q) & 1;
}

/* A word the user wrote may come back in the answer. The token can be any part of
 * it, so look for what the output has of the word so far plus the token. */
static bool reply_word_in_prompt(const struct reply_language *lang, const char *head, const char *word, size_t n) {
    const char *prompt = lang->prompt;
    char key[96];
    const size_t h = strlen(head);
    if (!prompt || h + n >= sizeof(key)) return false;
    memcpy(key, head, h);
    memcpy(key + h, word, n);
    key[h + n] = '\0';
    /* No right boundary on purpose: a token can be only the first part of a longer word. */
    for (const char *p = prompt; (p = strcasestr(p, key)); p++) {
        unsigned char left = p == prompt ? ' ' : (unsigned char)p[-1];
        if (!((left >= 'a' && left <= 'z') || (left >= 'A' && left <= 'Z'))) return true;
        if (lang->json && reply_escape_letter(prompt, p - 1)) return true;
    }
    return false;
}

static bool reply_has_script(const char *text, size_t len, unsigned scripts) {
    for (size_t i = 0; i + 1 < len; i++) {
        const unsigned char *p = (const unsigned char *)text + i;
        const int need = utf8_expected_len(p[0]);
        if (p[0] < 0xc2 || need < 2 || i + (size_t)need > len) continue;
        unsigned cp = p[0] & (0x7fu >> need);
        for (int k = 1; k < need; k++) cp = (cp << 6) | (p[k] & 0x3f);
        if (reply_script_of(cp) & scripts) return true;
    }
    return false;
}

/* What the check needs to know about the output so far. */
static void reply_note_output(struct reply_language *lang, const char *text, size_t len) {
    /* The JSON parser never sees quotes in reasoning or tool calls. */
    if (lang->json) {
        const p36_json_st st = lang->json->st;
        lang->in_string = st == P36_JS_STR || st == P36_JS_ESC || st == P36_JS_UNI;
        if (st == P36_JS_START || lang->from > len) lang->from = len;
        if (lang->from) {
            text += lang->from;
            len -= lang->from;
        }
    }
    size_t n = 0;
    while (n < len && n + 1 < sizeof(lang->word) &&
           ((text[len - n - 1] >= 'a' && text[len - n - 1] <= 'z') ||
            (text[len - n - 1] >= 'A' && text[len - n - 1] <= 'Z'))) n++;
    if (lang->json && n && reply_escape_letter(text, text + len - n)) n--;
    if (n) memcpy(lang->word, text + len - n, n);
    lang->word[n] = '\0';
    /* An answer that opens with words of a foreign prompt would go on in that language. */
    if (!lang->begun) lang->begun = reply_has_script(text, len, lang->scripts);
    if (lang->hold_words) lang->hold_words = !reply_has_script(text, len, lang->scripts);
}

static bool reply_script_mismatch(const struct reply_language *lang, const char *piece, size_t len) {
    if (!(lang->scripts & REPLY_LATIN) && len >= 3) {
        /* A word can also be glued to the text before it, as in "-rich" or ".action". In JSON, a token that
         * opens a string (in_string is still false here) has its word after the quote. */
        const bool opens = lang->json && !lang->in_string && piece[0] == '"';
        const bool escape = lang->json && lang->json->st == P36_JS_ESC && strchr("bfnrt", piece[0]);
        size_t start = opens || escape || (piece[0] && strchr(" -_.(*", piece[0])) ? 1 : 0;
        size_t n = len - start;
        const char *word = piece + start;
        if (n >= 3 && !(n == 4 && !memcmp(word, "http", 4)) &&
            !(n == 5 && !memcmp(word, "https", 5)) && !(n == 3 && !memcmp(word, "www", 3)) &&
            !(n == 3 && piece[0] == '.')) {   /* ".com", ".pdf" */
            size_t i = word[0] >= 'A' && word[0] <= 'Z' ? 1 : 0;
            while (i < n && word[i] >= 'a' && word[i] <= 'z') i++;
            if (i == n && !lang->hold_words && (!lang->json || lang->in_string || opens) &&
                !(lang->begun && reply_word_in_prompt(lang, start ? "" : lang->word, word, n))) return true;
        }
    }
    for (size_t i = 0; i < len;) {
        unsigned char lead = (unsigned char)piece[i++];
        int n = utf8_expected_len(lead);
        if (lead < 0x80) continue;
        if (n == 1) return true;
        unsigned cp = lead & (0x7fu >> n);
        for (int j = 1; j < n; j++) {
            if (i == len) return false;
            if ((piece[i] & 0xc0) != 0x80) return true;
            cp = (cp << 6) | (piece[i++] & 0x3f);
        }
        if ((n == 3 && cp < 0x800) || (n == 4 && cp < 0x10000) ||
            (cp >= 0xd800 && cp <= 0xdfff) || cp > 0x10ffff) return true;
        if (cp == 0xfffd || reply_other_script(cp)) return true;
        unsigned script = reply_script_of(cp);
        if (script && !(lang->scripts & script)) return true;
    }
    return false;
}

/* Test a character split across tokens without changing the streamed bytes.
 * Never retry a partial prefix alone: Thai letters and ฿ can share two bytes. */
static bool reply_candidate_mismatch(const struct reply_language *lang,
                                     const char *tail, size_t pending,
                                     const char *piece, size_t len) {
    if (pending) {
        char joined[4];
        size_t need = utf8_expected_len((unsigned char)tail[0]);
        if (pending >= need) return true;
        memcpy(joined, tail, pending);
        while (pending < need && len) {
            if (((unsigned char)*piece & 0xc0) != 0x80) return true;
            joined[pending++] = *piece++;
            len--;
        }
        if (pending < need) return false;
        if (reply_script_mismatch(lang, joined, need)) return true;
    }
    return reply_script_mismatch(lang, piece, len);
}

/* Try each candidate on a copy. A token can open or close a span in the
 * middle of its text. Only sample against the prose on either side. */
static bool reply_piece_mismatch(const struct reply_language *lang, struct reply_code code,
                                 const char *tail, size_t pending, const char *piece, size_t len) {
    if (!code.run && !code.closing && !memchr(piece, '`', len) && !memchr(piece, '~', len))
        return !code.open && reply_candidate_mismatch(lang, tail, pending, piece, len);

    size_t start = 0;
    for (size_t i = 0; i < len; i++) {
        if (!reply_code_byte(&code, piece[i])) continue;
        if (i > start || (!start && pending && !code.open)) {
            /* Include the delimiter after a non-ASCII suffix so an incomplete
             * UTF-8 sequence fails here. Keep ASCII word lengths unchanged. */
            size_t n = i - start;
            if (!n || (unsigned char)piece[i - 1] >= 0x80) n++;
            if (reply_candidate_mismatch(lang, tail, start ? 0 : pending, piece + start, n))
                return true;
        }
        start = i + 1;
    }
    return start < len && reply_candidate_mismatch(lang, tail, start ? 0 : pending,
                                                    piece + start, len - start);
}

static bool parse_chat_request_ex(p36_engine *e, server *s, const char *body, int def_tokens,
                                  int ctx_size, bool add_generation_prompt_default,
                                  bool render_only, request *r, char *err, size_t errlen) {
    request_init(r, REQ_CHAT, def_tokens);
    request_set_model_profile(r, e);
    request_apply_default_penalties(r, s);
    const char *p = body ? body : "";
    bool got_messages = false;
    bool tool_choice_none = false;
    bool got_thinking = false;
    int budget_rank = 0;   /* which budget name set thinking_budget: 3 thinking_budget, 2 reasoning_budget_tokens, 1 thinking_budget_tokens, 0 the thinking object */
    bool thinking_enabled = true;
    bool add_generation_prompt = add_generation_prompt_default;
    p36_think_mode reasoning_effort = P36_THINK_HIGH;
    apply_server_template_defaults(r, &thinking_enabled, &got_thinking, &reasoning_effort);
    chat_msgs msgs = {0};
    char *tool_schemas = NULL;

    json_ws(&p);
    if (*p != '{') goto bad;
    p++;
    json_ws(&p);
    while (*p && *p != '}') {
        char *key = NULL;
        if (!json_string(&p, &key)) goto bad;
        json_ws(&p);
        if (*p != ':') {
            free(key);
            goto bad;
        }
        p++;
        if (!strcmp(key, "messages")) {
            chat_msgs_free(&msgs);
            if (!parse_messages(&p, &msgs)) {
                free(key);
                goto bad;
            }
            got_messages = true;
        } else if (!strcmp(key, "tools")) {
            free(tool_schemas);
            tool_schemas = NULL;
            tool_schema_orders_free(&r->tool_orders);
            json_ws(&p);
            const char *tools_start = p;
            if (!parse_tools_value(&p, &tool_schemas, &r->tool_orders)) {
                free(key);
                goto bad;
            }
            free(r->tools_raw);   /* client order and form, for the Qwen4 renderer */
            r->tools_raw = xstrndup(tools_start, (size_t)(p - tools_start));
        } else if (!strcmp(key, "tool_choice")) {
            json_ws(&p);
            if (*p == '"') {
                char *choice = NULL;
                if (!json_string(&p, &choice)) {
                    free(key);
                    goto bad;
                }
                tool_choice_none = !strcmp(choice, "none");
                free(choice);
            } else if (!json_skip_value(&p)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "repetition_guard")) {
            if (!json_bool(&p, &r->repetition_guard)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "response_language")) {
            if (!parse_response_language(&p, r)) {
                free(key);
                snprintf(err, errlen, "unsupported response_language (expected a supported language code, auto or null)");
                goto image_error;
            }
        } else if (!strcmp(key, "model")) {
            if (!json_string_replace(&p, &r->model)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "max_tokens") || !strcmp(key, "max_completion_tokens")) {
            if (!json_int(&p, &r->max_tokens)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "image_max_tokens")) {
            if (!json_image_max_tokens(&p, &r->image_max_tokens)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "thinking_budget") ||
                   !strcmp(key, "thinking_budget_tokens") ||     /* llama-server names */
                   !strcmp(key, "reasoning_budget_tokens")) {
            /* Key order does not matter: thinking_budget, then reasoning_budget_tokens (llama-server
             * priority), then thinking_budget_tokens. A later key of equal rank still wins. */
            const int rank = !strcmp(key, "thinking_budget") ? 3 :
                             !strcmp(key, "reasoning_budget_tokens") ? 2 : 1;
            /* null is the same as leaving the key out: an earlier value or the server default stays. */
            int budget = 0;
            json_ws(&p);
            const bool unset = json_lit(&p, "null");
            if (!unset && !json_int(&p, &budget)) {
                free(key);
                goto bad;
            }
            if (!unset && rank >= budget_rank) {
                r->thinking_budget = budget;
                r->thinking_budget_hard = budget > 0;
                budget_rank = rank;
            }
        } else if (!strcmp(key, "action_budget")) {
            if (!json_int(&p, &r->action_budget)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "stop_after_tool_call")) {
            if (!json_bool(&p, &r->stop_after_tool_call)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "temperature")) {
            if (!json_float_range(&p, 0.0f, 100.0f, &r->temperature)) {
                free(key);
                goto bad;
            }
            r->temperature_set = true;
        } else if (!strcmp(key, "top_p")) {
            if (!json_float_range(&p, 0.0f, 1.0f, &r->top_p)) {
                free(key);
                goto bad;
            }
            r->top_p_set = true;
        } else if (!strcmp(key, "min_p")) {
            if (!json_float_range(&p, 0.0f, 1.0f, &r->min_p)) {
                free(key);
                goto bad;
            }
            r->min_p_set = true;
        } else if (!strcmp(key, "presence_penalty")) {
            if (!json_float_range(&p, -100.0f, 100.0f, &r->presence_penalty)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "repeat_penalty") || !strcmp(key, "repetition_penalty")) {
            if (!json_repeat_penalty(&p, &r->repeat_penalty)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "logit_bias")) {
            if (!json_logit_bias(&p, r)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "frequency_penalty")) {
            if (!json_float_range(&p, -100.0f, 100.0f, &r->frequency_penalty)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "top_k")) {
            if (!json_int(&p, &r->top_k)) {
                free(key);
                goto bad;
            }
            r->top_k_set = true;
        } else if (!strcmp(key, "seed")) {
            if (!json_seed(&p, &r->seed)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "ignore_eos")) {
            if (!json_bool(&p, &r->ignore_eos)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "mtp")) {   /* per-request MTP on a --qpool server, accepted and ignored elsewhere */
            if (!json_bool(&p, &r->mtp)) {
                free(key);
                goto bad;
            }
            r->mtp_set = true;
        } else if (!strcmp(key, "cache_prompt")) {
            bool on = true;
            if (!json_bool(&p, &on)) {
                free(key);
                goto bad;
            }
            r->cache_prompt_off = !on;
        } else if (!strcmp(key, "disk_cache")) {
            bool on = true;
            if (!json_bool(&p, &on)) {
                free(key);
                goto bad;
            }
            r->disk_cache_off = !on;
        } else if (!strcmp(key, "stream")) {
            if (!json_bool(&p, &r->stream)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "return_progress")) {
            if (!json_bool(&p, &r->return_progress)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "response_format")) {
            char rf_err[192] = {0};
            if (!parse_response_format(&p, &r->json_mode, &r->json_schema, rf_err, sizeof(rf_err))) {
                free(key);
                if (rf_err[0]) {
                    /* the schema itself was refused (unsupported subset): keep the reason */
                    snprintf(err, errlen, "%s", rf_err);
                    goto image_error;   /* same cleanup as bad, keeps this message */
                }
                goto bad;
            }
        } else if (!strcmp(key, "stream_options")) {
            if (!parse_stream_options(&p, &r->stream_include_usage)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "chat_template_kwargs")) {
            if (!parse_chat_template_kwargs_ex(&p, &thinking_enabled, &got_thinking,
                                                &r->preserve_thinking, &reasoning_effort, r)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "thinking")) {
            int object_budget = -1;   /* parsed values are never negative */
            if (!parse_thinking_control_value(&p, &thinking_enabled, &got_thinking, &object_budget)) {
                free(key);
                goto bad;
            }
            if (object_budget >= 0) {   /* the object is the latest writer: a later budget key still wins, as before */
                r->thinking_budget = object_budget;
                budget_rank = 0;
            }
        } else if (!strcmp(key, "reasoning_effort")) {
            if (!parse_reasoning_effort_value(&p, &reasoning_effort)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "think")) {
            if (!json_bool(&p, &thinking_enabled)) {
                free(key);
                goto bad;
            }
            got_thinking = true;
        } else if (!strcmp(key, "stop")) {
            if (!parse_stop(&p, &r->stops)) {
                free(key);
                goto bad;
            }
        } else if (render_only && !strcmp(key, "add_generation_prompt")) {
            if (!json_bool(&p, &add_generation_prompt)) {
                free(key);
                goto bad;
            }
        } else if (!json_skip_value(&p)) {
            free(key);
            goto bad;
        }
        free(key);
        json_ws(&p);
        if (*p == ',') p++;
        json_ws(&p);
    }
    if (*p != '}') goto bad;
    if (render_only) {
        p++;
        json_ws(&p);
        if (*p != '\0') goto bad;
    }
    if (!got_messages) {
        snprintf(err, errlen, "missing messages");
        chat_msgs_free(&msgs);
        free(tool_schemas);
        request_free(r);
        return false;
    }
    if (!render_only && !request_validate_ignore_eos(r, err, errlen)) {
        chat_msgs_free(&msgs);
        free(tool_schemas);
        request_free(r);
        return false;
    }
    r->has_tools = tool_schemas && tool_schemas[0] && !tool_choice_none;
    if (!got_thinking && model_alias_disables_thinking(r->model)) thinking_enabled = false;
    if (!got_thinking && model_alias_enables_thinking(r->model)) thinking_enabled = true;
    apply_chat_thinking_controls(&msgs, &thinking_enabled);
    const char *active_tool_schemas = r->has_tools ? tool_schemas : NULL;
    /* Before the language messages: a tool-only request must still look tool-only. */
    if (!render_only) request_note_tool_continuation(r, &msgs, active_tool_schemas);
    apply_response_language(&msgs, r);
    r->think_mode = p36_think_mode_for_context(
        think_mode_from_enabled(thinking_enabled,
            think_mode_from_budget(r, reasoning_effort)), ctx_size);
    kv_cache_restore_tool_memory_for_messages(s, &msgs);
    tool_memory_attach_to_messages(s, &msgs, &r->tool_replay);
    r->prompt_preserves_reasoning =
        chat_prompt_preserves_reasoning(&msgs, r->preserve_thinking);
    r->prompt_text = render_request_chat_prompt_text_ex(
        r, &msgs, active_tool_schemas, add_generation_prompt, err, errlen);
    if (!r->prompt_text) goto image_error;
    if (!render_only) {
        bool has_images = false;
        for (int i = 0; i < msgs.len; i++) {
            if (msgs.v[i].images.len) {
                has_images = true;
                break;
            }
        }
        if ((e || has_images) &&
            !request_tokenize_multimodal_prompt(e, s, r, &msgs, ctx_size, err, errlen))
            goto image_error;
    }
    chat_msgs_free(&msgs);
    free(tool_schemas);
    return true;
bad:
    chat_msgs_free(&msgs);
    free(tool_schemas);
    snprintf(err, errlen, "invalid JSON request");
    request_free(r);
    return false;
image_error:
    chat_msgs_free(&msgs);
    free(tool_schemas);
    request_free(r);
    return false;
}

static bool parse_chat_request(p36_engine *e, server *s, const char *body, int def_tokens,
                               int ctx_size, request *r, char *err, size_t errlen) {
    return parse_chat_request_ex(e, s, body, def_tokens, ctx_size,
                                 true, false, r, err, errlen);
}

static bool parse_responses_string_or_json(const char **p, char **out) {
    json_ws(p);
    if (**p == '"') return json_string(p, out);
    return json_raw_value(p, out);
}

static bool parse_responses_string_or_json_replace(const char **p, char **out) {
    char *value = NULL;
    if (!parse_responses_string_or_json(p, &value)) return false;
    free(*out);
    *out = value;
    return true;
}

static bool parse_responses_input_item(const char **p, chat_msgs *msgs) {
    chat_msg msg = {0};
    tool_call call = {0};
    char *type = NULL;
    chat_msg output = {0};
    if (**p != '{') return false;
    (*p)++;
    json_ws(p);
    while (**p && **p != '}') {
        char *key = NULL;
        if (!json_string(p, &key)) goto bad;
        json_ws(p);
        if (**p != ':') {
            free(key);
            goto bad;
        }
        (*p)++;
        if (!strcmp(key, "type")) {
            if (!json_string_replace(p, &type)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "role")) {
            if (!json_string_replace(p, &msg.role)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "content")) {
            free(msg.content);
            msg.content = NULL;
            server_image_inputs_free(&msg.images);
            if (!parse_openai_content(p, &msg)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "output")) {
            chat_msg_free(&output);
            if (!parse_openai_content(p, &output)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "call_id")) {
            if (!json_string_replace(p, &call.id)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "name")) {
            if (!json_string_replace(p, &call.name)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "arguments")) {
            if (!parse_responses_string_or_json_replace(p, &call.arguments)) {
                free(key);
                goto bad;
            }
        } else if (!json_skip_value(p)) {
            free(key);
            goto bad;
        }
        free(key);
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != '}') goto bad;
    (*p)++;

    if (type && !strcmp(type, "reasoning")) {
        if (msg.images.len || output.images.len) goto bad;
        goto done;
    }
    if (type && !strcmp(type, "function_call")) {
        if (msg.images.len) goto bad;
        free(msg.role);
        free(msg.content);
        msg.role = xstrdup("assistant");
        msg.content = xstrdup("");
        if (!call.name) call.name = xstrdup("");
        if (!call.arguments) call.arguments = xstrdup("{}");
        tool_calls *target = &msg.calls;
        if (msgs->len && !strcmp(msgs->v[msgs->len - 1].role, "assistant"))
            target = &msgs->v[msgs->len - 1].calls;
        tool_calls_push(target, call);
        memset(&call, 0, sizeof(call));
        if (target != &msg.calls) goto done;
    } else if (type && (!strcmp(type, "function_call_output") || !strcmp(type, "custom_tool_call_output"))) {
        free(msg.role);
        msg.role = xstrdup("tool");
        msg.tool_call_id = call.id ? xstrdup(call.id) : NULL;
        free(msg.content);
        server_image_inputs_free(&msg.images);
        msg.content = output.content;
        msg.images = output.images;
        memset(&output, 0, sizeof(output));
        if (!msg.content) msg.content = xstrdup("");
    } else {
        if (!msg.role) msg.role = xstrdup("user");
        if (!msg.content) msg.content = xstrdup("");
    }
    if (msg.images.len && strcmp(msg.role, "user") && strcmp(msg.role, "tool")) goto bad;
    chat_msgs_push(msgs, msg);
    memset(&msg, 0, sizeof(msg));

done:
    free(type);
    chat_msg_free(&output);
    tool_call_free(&call);
    chat_msg_free(&msg);
    return true;
bad:
    free(type);
    chat_msg_free(&output);
    tool_call_free(&call);
    chat_msg_free(&msg);
    return false;
}

static bool parse_responses_input(const char **p, chat_msgs *msgs) {
    json_ws(p);
    if (**p == '"') {
        chat_msg msg = {.role = xstrdup("user")};
        if (!json_string(p, &msg.content)) {
            chat_msg_free(&msg);
            return false;
        }
        chat_msgs_push(msgs, msg);
        return true;
    }
    if (**p != '[') return false;
    (*p)++;
    json_ws(p);
    while (**p && **p != ']') {
        if (**p == '"') {
            chat_msg msg = {.role = xstrdup("user")};
            if (!json_string(p, &msg.content)) {
                chat_msg_free(&msg);
                return false;
            }
            chat_msgs_push(msgs, msg);
        } else if (!parse_responses_input_item(p, msgs)) {
            return false;
        }
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != ']') return false;
    (*p)++;
    return true;
}

static bool parse_responses_reasoning(const char **p, p36_think_mode *effort) {
    json_ws(p);
    if (json_lit(p, "null")) return true;
    if (**p != '{') return false;
    (*p)++;
    json_ws(p);
    while (**p && **p != '}') {
        char *key = NULL;
        if (!json_string(p, &key)) return false;
        json_ws(p);
        if (**p != ':') {
            free(key);
            return false;
        }
        (*p)++;
        bool ok = !strcmp(key, "effort") ?
            parse_reasoning_effort_value(p, effort) : json_skip_value(p);
        free(key);
        if (!ok) return false;
        json_ws(p);
        if (**p == ',') (*p)++;
        json_ws(p);
    }
    if (**p != '}') return false;
    (*p)++;
    return true;
}

static bool parse_responses_request(p36_engine *e, server *s, const char *body,
                                    int def_tokens, int ctx_size, request *r,
                                    char *err, size_t errlen) {
    request_init(r, REQ_CHAT, def_tokens);
    request_set_model_profile(r, e);
    request_apply_default_penalties(r, s);
    r->api = API_RESPONSES;
    const char *p = body;
    bool got_input = false;
    bool tool_choice_none = false;
    bool got_thinking = false;
    bool thinking_enabled = true;
    p36_think_mode reasoning_effort = P36_THINK_HIGH;
    apply_server_template_defaults(r, &thinking_enabled, &got_thinking, &reasoning_effort);
    chat_msgs msgs = {0};
    char *instructions = NULL;
    char *tool_schemas = NULL;

    json_ws(&p);
    if (*p != '{') goto bad;
    p++;
    json_ws(&p);
    while (*p && *p != '}') {
        char *key = NULL;
        if (!json_string(&p, &key)) goto bad;
        json_ws(&p);
        if (*p != ':') {
            free(key);
            goto bad;
        }
        p++;
        if (!strcmp(key, "input")) {
            chat_msgs_free(&msgs);
            if (!parse_responses_input(&p, &msgs)) {
                free(key);
                goto bad;
            }
            got_input = true;
        } else if (!strcmp(key, "instructions")) {
            if (!json_content_replace(&p, &instructions)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "tools")) {
            free(tool_schemas);
            tool_schemas = NULL;
            tool_schema_orders_free(&r->tool_orders);
            json_ws(&p);
            const char *tools_start = p;
            if (!parse_tools_value(&p, &tool_schemas, &r->tool_orders)) {
                free(key);
                goto bad;
            }
            free(r->tools_raw);   /* client order and form, for the Qwen4 renderer */
            r->tools_raw = xstrndup(tools_start, (size_t)(p - tools_start));
        } else if (!strcmp(key, "tool_choice")) {
            json_ws(&p);
            if (*p == '"') {
                char *choice = NULL;
                if (!json_string(&p, &choice)) {
                    free(key);
                    goto bad;
                }
                tool_choice_none = !strcmp(choice, "none");
                free(choice);
            } else if (!json_skip_value(&p)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "model")) {
            if (!json_string_replace(&p, &r->model)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "image_max_tokens")) {
            if (!json_image_max_tokens(&p, &r->image_max_tokens)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "max_output_tokens")) {
            if (!json_int(&p, &r->max_tokens)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "temperature")) {
            if (!json_float_range(&p, 0.0f, 100.0f, &r->temperature)) {
                free(key);
                goto bad;
            }
            r->temperature_set = true;
        } else if (!strcmp(key, "top_p")) {
            if (!json_float_range(&p, 0.0f, 1.0f, &r->top_p)) {
                free(key);
                goto bad;
            }
            r->top_p_set = true;
        } else if (!strcmp(key, "presence_penalty")) {
            if (!json_float_range(&p, -100.0f, 100.0f, &r->presence_penalty)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "repeat_penalty") || !strcmp(key, "repetition_penalty")) {
            if (!json_repeat_penalty(&p, &r->repeat_penalty)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "frequency_penalty")) {
            if (!json_float_range(&p, -100.0f, 100.0f, &r->frequency_penalty)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "ignore_eos")) {
            if (!json_bool(&p, &r->ignore_eos)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "mtp")) {   /* per-request MTP on a --qpool server, accepted and ignored elsewhere */
            if (!json_bool(&p, &r->mtp)) {
                free(key);
                goto bad;
            }
            r->mtp_set = true;
        } else if (!strcmp(key, "cache_prompt")) {
            bool on = true;
            if (!json_bool(&p, &on)) {
                free(key);
                goto bad;
            }
            r->cache_prompt_off = !on;
        } else if (!strcmp(key, "stream")) {
            if (!json_bool(&p, &r->stream)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "return_progress")) {
            if (!json_bool(&p, &r->return_progress)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "chat_template_kwargs")) {
            if (!parse_chat_template_kwargs_ex(&p, &thinking_enabled, &got_thinking,
                                                &r->preserve_thinking, &reasoning_effort, r)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "response_language")) {
            if (!parse_response_language(&p, r)) {
                free(key);
                snprintf(err, errlen, "unsupported response_language (expected a supported language code, auto or null)");
                goto image_error;
            }
        } else if (!strcmp(key, "reasoning")) {
            if (!parse_responses_reasoning(&p, &reasoning_effort)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "reasoning_effort")) {
            if (!parse_reasoning_effort_value(&p, &reasoning_effort)) {
                free(key);
                goto bad;
            }
        } else if (!strcmp(key, "think")) {
            if (!json_bool(&p, &thinking_enabled)) {
                free(key);
                goto bad;
            }
            got_thinking = true;
        } else if (!json_skip_value(&p)) {
            free(key);
            goto bad;
        }
        free(key);
        json_ws(&p);
        if (*p == ',') p++;
        json_ws(&p);
    }
    if (*p != '}' || !got_input) goto bad;

    if (instructions && instructions[0]) {
        chat_msg system = {.role = xstrdup("system"), .content = instructions};
        instructions = NULL;
        if (msgs.len == msgs.cap) {
            msgs.cap = msgs.cap ? msgs.cap * 2 : 8;
            msgs.v = xrealloc(msgs.v, (size_t)msgs.cap * sizeof(msgs.v[0]));
        }
        memmove(msgs.v + 1, msgs.v, (size_t)msgs.len * sizeof(msgs.v[0]));
        msgs.v[0] = system;
        msgs.len++;
    }
    if (!request_validate_ignore_eos(r, err, errlen)) {
        chat_msgs_free(&msgs);
        free(instructions);
        free(tool_schemas);
        request_free(r);
        return false;
    }
    r->has_tools = tool_schemas && tool_schemas[0] && !tool_choice_none;
    if (!got_thinking && model_alias_disables_thinking(r->model)) thinking_enabled = false;
    if (!got_thinking && model_alias_enables_thinking(r->model)) thinking_enabled = true;
    apply_chat_thinking_controls(&msgs, &thinking_enabled);
    const char *active_tools = r->has_tools ? tool_schemas : NULL;
    request_note_tool_continuation(r, &msgs, active_tools);   /* before the language messages */
    apply_response_language(&msgs, r);
    r->think_mode = p36_think_mode_for_context(
        think_mode_from_enabled(thinking_enabled,
            think_mode_from_budget(r, reasoning_effort)), ctx_size);
    kv_cache_restore_tool_memory_for_messages(s, &msgs);
    tool_memory_attach_to_messages(s, &msgs, &r->tool_replay);
    r->prompt_preserves_reasoning =
        chat_prompt_preserves_reasoning(&msgs, r->preserve_thinking);
    r->prompt_text = render_request_chat_prompt_text(
        r, &msgs, active_tools, err, errlen);
    if (!r->prompt_text) goto image_error;
    bool has_images = false;
    for (int i = 0; i < msgs.len; i++) {
        if (msgs.v[i].images.len) {
            has_images = true;
            break;
        }
    }
    if ((e || has_images) &&
        !request_tokenize_multimodal_prompt(e, s, r, &msgs, ctx_size, err, errlen))
        goto image_error;
    chat_msgs_free(&msgs);
    free(instructions);
    free(tool_schemas);
    return true;
bad:
    chat_msgs_free(&msgs);
    free(instructions);
    free(tool_schemas);
    snprintf(err, errlen, got_input ? "invalid JSON request" : "missing input");
    request_free(r);
    return false;
image_error:
    chat_msgs_free(&msgs);
    free(instructions);
    free(tool_schemas);
    request_free(r);
    return false;
}

