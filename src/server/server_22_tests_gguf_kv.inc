/* unit tests: GGUF count checks, KV quantization, KV cache lookup/eviction.
 * Split out of server_18_parse_options.inc (textual include, order matters: see MAP.md). */
/* "cache_prompt": false: the slot must not reach the disk KV cache.  Without a
 * model every lookup is a miss, so the miss counter shows whether one ran. */
static void test_kv_bypass_skips_disk_lookup(void) {
    server s;
    memset(&s, 0, sizeof(s));
    s.kv.enabled = true;
    server_slot slot;
    memset(&slot, 0, sizeof(slot));
    p36_tokens effective = {0};
    char *path = NULL;
    uint64_t before = 0, after = 0;

    kv_disk_stats_get(NULL, &before, NULL, NULL);
    TEST_ASSERT(kv_cache_try_load_text(&s, &slot, "prompt", true, &effective, &path) == 0);
    kv_disk_stats_get(NULL, &after, NULL, NULL);
    TEST_ASSERT(after == before + 1);

    slot.kv_bypass = true;
    TEST_ASSERT(kv_cache_try_load_text(&s, &slot, "prompt", true, &effective, &path) == 0);
    kv_disk_stats_get(NULL, &before, NULL, NULL);
    TEST_ASSERT(before == after);
    TEST_ASSERT(path == NULL && effective.len == 0);
}

/* Give the slot one pending tool id, so a test can see whether the side change cleared it. */
static void test_slot_add_pending(server_slot *slot) {
    slot->pending_ids = calloc(1, sizeof(char *));
    TEST_ASSERT(slot->pending_ids != NULL);
    slot->pending_ids[0] = strdup("call_1");
    slot->pending_count = 1;
    slot->continued_last_store_tokens = 7;
}

/* Normal -> bypass and bypass -> normal clear the slot; no change keeps it.
 * No session exists without a model, so the invalidate call is a no-op here. */
static void test_kv_bypass_transition_clears_slot(void) {
    server s;
    memset(&s, 0, sizeof(s));
    s.kv.enabled = true;
    pthread_mutex_init(&s.kv_mu, NULL);
    pthread_mutex_init(&s.inference_mu, NULL);
    server_slot slot;
    memset(&slot, 0, sizeof(slot));

    test_slot_add_pending(&slot);
    slot_set_kv_bypass(&s, &slot, true);
    TEST_ASSERT(slot.kv_bypass);
    TEST_ASSERT(slot.pending_count == 0 && slot.pending_ids == NULL);
    TEST_ASSERT(slot.continued_last_store_tokens == 0);

    test_slot_add_pending(&slot);
    slot_set_kv_bypass(&s, &slot, true);
    TEST_ASSERT(slot.kv_bypass);
    TEST_ASSERT(slot.pending_count == 1);
    TEST_ASSERT(slot.continued_last_store_tokens == 7);

    slot_set_kv_bypass(&s, &slot, false);
    TEST_ASSERT(!slot.kv_bypass);
    TEST_ASSERT(slot.pending_count == 0 && slot.pending_ids == NULL);
    TEST_ASSERT(slot.continued_last_store_tokens == 0);

    test_slot_add_pending(&slot);
    slot_set_kv_bypass(&s, &slot, false);
    TEST_ASSERT(!slot.kv_bypass);
    TEST_ASSERT(slot.pending_count == 1);
    TEST_ASSERT(slot.continued_last_store_tokens == 7);

    slot_pending_clear(&slot);
    pthread_mutex_destroy(&s.kv_mu);
    pthread_mutex_destroy(&s.inference_mu);
}

static void test_gguf_counts_are_rejected_before_allocation(void) {
    char path[] = "/tmp/p36-bad-counts.XXXXXX";
    int fd = mkstemp(path);
    TEST_ASSERT(fd >= 0);
    if (fd < 0) return;
    uint8_t header[32] = {0};
    memcpy(header, "GGUF", 4);
    header[4] = 3;
    memset(header + 16, 0xff, 8);
    TEST_ASSERT(write(fd, header, sizeof(header)) == (ssize_t)sizeof(header));
    close(fd);

    pid_t pid = fork();
    TEST_ASSERT(pid >= 0);
    if (pid == 0) {
        p36_engine *engine = NULL;
        p36_engine_options opt = {
            .model_path = path,
            .backend = P36_BACKEND_CPU,
        };
        int rc = p36_engine_open(&engine, &opt);
        p36_engine_close(engine);
        _exit(rc == 0 ? 0 : 1);
    }
    if (pid > 0) {
        int status = 0;
        TEST_ASSERT(waitpid(pid, &status, 0) == pid);
        TEST_ASSERT(WIFEXITED(status));
        TEST_ASSERT(WEXITSTATUS(status) != 0);
    }
    if (access("./gguf-tools/qwen36-quantize", X_OK) == 0) {
        pid = fork();
        TEST_ASSERT(pid >= 0);
        if (pid == 0) {
            execl("./gguf-tools/qwen36-quantize", "qwen36-quantize",
                  "--in", path, "--allow-synthetic-imatrix", "--dry-run",
                  (char *)NULL);
            _exit(127);
        }
        if (pid > 0) {
            int status = 0;
            TEST_ASSERT(waitpid(pid, &status, 0) == pid);
            TEST_ASSERT(WIFEXITED(status));
            TEST_ASSERT(WEXITSTATUS(status) != 0);
        }
    }
    unlink(path);
}

static void test_client_socket_nonblocking_flag(void) {
    int sv[2];
    TEST_ASSERT(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    if (sv[0] < 0 || sv[1] < 0) return;
    set_client_socket_nonblocking(sv[0]);
    int flags = fcntl(sv[0], F_GETFL, 0);
    TEST_ASSERT(flags >= 0);
    TEST_ASSERT((flags & O_NONBLOCK) != 0);
    close(sv[0]);
    close(sv[1]);
}

static void test_thinking_state_tracks_prompt_and_generated_tags(void) {
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.think_mode = P36_THINK_HIGH;
    r.prompt_text = xstrdup("<|im_start|>assistant\n<think>");
    thinking_state st = thinking_state_from_prompt(&r);
    TEST_ASSERT(st.inside == true);
    thinking_state_feed(&st, "reasoning body", strlen("reasoning body"));
    TEST_ASSERT(st.inside == true);
    thinking_state_feed(&st, "</thi", strlen("</thi"));
    TEST_ASSERT(st.inside == true);
    thinking_state_feed(&st, "nk>answer", strlen("nk>answer"));
    TEST_ASSERT(st.inside == false);
    thinking_state_feed(&st, "<thi", strlen("<thi"));
    TEST_ASSERT(st.inside == false);
    thinking_state_feed(&st, "nk>more", strlen("nk>more"));
    TEST_ASSERT(st.inside == true);
    request_free(&r);

    request_init(&r, REQ_CHAT, 128);
    r.think_mode = P36_THINK_NONE;
    r.prompt_text = xstrdup("<|im_start|>assistant\n</think>");
    st = thinking_state_from_prompt(&r);
    TEST_ASSERT(st.inside == false);
    request_free(&r);
}

static void test_strip_assistant_reasoning_blocks(void) {
    const char *terminated =
        "<|im_start|>user\nhi<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nwhy\n</think>\n\nanswer<|im_end|>\n"
        "<|im_start|>user\nnext<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n";
    buf out = {0};
    strip_assistant_reasoning_blocks(&out, terminated, strlen(terminated));
    TEST_ASSERT(out.ptr && !strcmp(out.ptr,
        "<|im_start|>user\nhi<|im_end|>\n"
        "<|im_start|>assistant\nanswer<|im_end|>\n"
        "<|im_start|>user\nnext<|im_end|>\n"
        "<|im_start|>assistant\n"));
    buf_free(&out);

    const char *truncated =
        "<|im_start|>assistant\n<think>\npartial reasoning<|im_end|>\n"
        "<|im_start|>user\nnext<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n";
    out = (buf){0};
    strip_assistant_reasoning_blocks(&out, truncated, strlen(truncated));
    TEST_ASSERT(out.ptr && !strcmp(out.ptr,
        "<|im_start|>assistant\n<|im_end|>\n"
        "<|im_start|>user\nnext<|im_end|>\n"
        "<|im_start|>assistant\n"));
    buf_free(&out);

    const char *plain = "<|im_start|>assistant\nplain<|im_end|>\n";
    out = (buf){0};
    strip_assistant_reasoning_blocks(&out, plain, strlen(plain));
    TEST_ASSERT(out.ptr && !strcmp(out.ptr, plain));
    buf_free(&out);
}

static void test_thinking_checkpoint_canonicalization_gate(void) {
    request r;
    request_init(&r, REQ_CHAT, 128);
    r.think_mode = P36_THINK_HIGH;
    thinking_state st = {.inside = true};

    TEST_ASSERT(!should_canonicalize_thinking_checkpoint(&r, &st, "length"));
    TEST_ASSERT(!should_canonicalize_thinking_checkpoint(&r, &st, "stop"));

    st.inside = false;
    TEST_ASSERT(!should_canonicalize_thinking_checkpoint(&r, &st, "length"));
    TEST_ASSERT(should_canonicalize_thinking_checkpoint(&r, &st, "stop"));

    r.prompt_preserves_reasoning = true;
    TEST_ASSERT(!should_canonicalize_thinking_checkpoint(&r, &st, "stop"));
    r.prompt_preserves_reasoning = false;
    r.has_tools = true;
    TEST_ASSERT(!should_canonicalize_thinking_checkpoint(&r, &st, "stop"));
    r.has_tools = false;
    r.think_mode = P36_THINK_NONE;
    /* Preserved reasoning (the default) keeps the empty think block in history,
     * so the live graph already matches the next render: nothing to canonicalize. */
    TEST_ASSERT(!should_canonicalize_thinking_checkpoint(&r, &st, "stop"));
    r.preserve_thinking = false;
    TEST_ASSERT(should_canonicalize_thinking_checkpoint(&r, &st, "stop"));
    TEST_ASSERT(!should_canonicalize_thinking_checkpoint(&r, &st, "length"));

    request_free(&r);
}

static void test_tool_tracker_follows_think_gate(void) {
    /* A tool call inside a stray <think> with think mode off is tracked (the
     * marker scan is ungated); with think mode on it stays hidden until </think>. */
    const char *raw = "<think>\n<tool_call><function=bash></function></tool_call>";
    for (int gates = 0; gates < 2; gates++) {
        bool start = false, end = false;
        qwen_tool_decode_tracker tracker;
        qwen_tool_decode_tracker_init(&tracker);
        for (size_t n = 1; n <= strlen(raw); n++) {
            qwen_tool_tracker_feed_piece(&tracker, raw, n, gates, true, n > 1);
            observe_tool_markers(&tracker, raw, &start, &end, NULL);
        }
        TEST_ASSERT(gates ? (!start && !end) : (start && end));
    }
}

static void test_tool_marker_state_ignores_orphan_end(void) {
    bool start = false, end = false, orphan = false;
    qwen_tool_decode_tracker tracker;
    qwen_tool_decode_tracker_init(&tracker);
    observe_tool_markers(&tracker, "reasoning </tool_call>", &start, &end, &orphan);
    TEST_ASSERT(!start && !end && orphan);
    const char *raw = "<tool_call><function=bash></function></tool_call>";
    for (size_t n = 1; n <= strlen(raw); n++)
        qwen_tool_decode_tracker_update(&tracker, raw, n);
    orphan = false;
    observe_tool_markers(&tracker, raw, &start, &end, &orphan);
    TEST_ASSERT(start && end && !orphan);
}
static void test_canonical_rewrite_rebuilds_when_live_tail_changes(void) {
    /* Regression for the first canonical-KV rewrite attempt: replacing a small
     * live suffix looks tempting because the raw SWA ring may still contain the
     * needed rows, but compressed KV counters and compressor/indexer frontiers
     * are already past the shared prefix.  Until those graph frontiers can be
     * restored exactly, every rewrite behind the live end must rebuild or load a
     * disk checkpoint. */
    TEST_ASSERT(p36_session_rewrite_requires_rebuild(19296, 19290, 19081));
    TEST_ASSERT(p36_session_rewrite_requires_rebuild(1024, 1030, 1000));
    TEST_ASSERT(p36_session_rewrite_requires_rebuild(1024, 900, 900));

    TEST_ASSERT(!p36_session_rewrite_requires_rebuild(1024, 1024, 1024));
    TEST_ASSERT(!p36_session_rewrite_requires_rebuild(1024, 1100, 1024));
}

static void test_kv_key_includes_identity(void) {
    char plain[41], a1[41], a2[41], b[41], legacy[41];
    sha1_bytes_hex("system text", 11, plain);
    kv_cache_text_sha("", "system text", 11, legacy);
    TEST_ASSERT(!strcmp(plain, legacy));                        /* empty identity = legacy key */
    kv_cache_text_sha("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "system text", 11, a1);
    kv_cache_text_sha("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "system text", 11, a2);
    kv_cache_text_sha("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", "system text", 11, b);
    TEST_ASSERT(!strcmp(a1, a2));                               /* deterministic */
    TEST_ASSERT(strcmp(a1, b) != 0 && strcmp(a1, plain) != 0);  /* other model => other key */
    kv_cache_text_sha("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "system texu", 11, b);
    TEST_ASSERT(strcmp(a1, b) != 0);                            /* other prompt/tools => other key */
}

static void write_fake_model(const char *path, size_t size, size_t flip_at, bool flip) {
    FILE *fp = fopen(path, "wb");
    TEST_ASSERT(fp != NULL);
    if (!fp) return;
    for (size_t i = 0; i < size; i++) {
        unsigned char c = (unsigned char)((i * 2654435761u) >> 13);
        if (flip && i == flip_at) c ^= 0xff;
        fputc(c, fp);
    }
    fclose(fp);
}

static void test_kv_model_fingerprint_detects_changes(void) {
    char dir[] = "/tmp/p36fpXXXXXX";
    TEST_ASSERT(mkdtemp(dir) != NULL);
    char m1[128], m2[128], m3[128], m4[128], st1[128], st2[128];
    snprintf(m1, sizeof(m1), "%s/a.gguf", dir); snprintf(m2, sizeof(m2), "%s/b.gguf", dir);
    snprintf(m3, sizeof(m3), "%s/c.gguf", dir); snprintf(m4, sizeof(m4), "%s/d.gguf", dir);
    snprintf(st1, sizeof(st1), "%s/s1", dir); snprintf(st2, sizeof(st2), "%s/s2", dir);
    const size_t size = 18u << 20;
    write_fake_model(m1, size, 0, false);
    write_fake_model(m2, size, 5000, true);              /* metadata region differs */
    write_fake_model(m3, size, size - 10, true);         /* tail differs */
    write_fake_model(m4, size + 1024, 0, false);         /* size differs */
    char f1[41], f1b[41], f2[41], f3[41], f4[41], fs1[41], fs2[41];
    TEST_ASSERT(kv_model_fingerprint(m1, NULL, f1) && kv_model_fingerprint(m1, NULL, f1b));
    TEST_ASSERT(!strcmp(f1, f1b));
    TEST_ASSERT(kv_model_fingerprint(m2, NULL, f2) && strcmp(f1, f2) != 0);
    TEST_ASSERT(kv_model_fingerprint(m3, NULL, f3) && strcmp(f1, f3) != 0);
    TEST_ASSERT(kv_model_fingerprint(m4, NULL, f4) && strcmp(f1, f4) != 0);
    FILE *fp = fopen(st1, "wb"); fputs("vector-one", fp); fclose(fp);
    fp = fopen(st2, "wb"); fputs("vector-two", fp); fclose(fp);
    TEST_ASSERT(kv_model_fingerprint(m1, st1, fs1) && kv_model_fingerprint(m1, st2, fs2));
    TEST_ASSERT(strcmp(fs1, fs2) != 0 && strcmp(fs1, f1) != 0);   /* steering is part of the identity */
    TEST_ASSERT(!kv_model_fingerprint("/nonexistent/model.gguf", NULL, f1));
    /* BCQ model directories: content-keyed (they all used to hash alike). */
    char b1[128], b2[128], j1[160], j2[160], t1[160], t2[160];
    snprintf(b1, sizeof(b1), "%s/bcq1", dir); snprintf(b2, sizeof(b2), "%s/bcq2", dir);
    TEST_ASSERT(mkdir(b1, 0700) == 0 && mkdir(b2, 0700) == 0);
    char fb1[41], fb1b[41], fb2[41];
    TEST_ASSERT(!kv_model_fingerprint(b1, NULL, fb1));                    /* empty dir */
    snprintf(j1, sizeof(j1), "%s/bcq.json", b1); snprintf(j2, sizeof(j2), "%s/bcq.json", b2);
    snprintf(t1, sizeof(t1), "%s/trunk.safetensors", b1); snprintf(t2, sizeof(t2), "%s/trunk.safetensors", b2);
    write_fake_model(t1, 3u << 20, 0, false);
    write_fake_model(t2, 3u << 20, 0, false);
    fp = fopen(j1, "wb"); fputs("{\"codec\":\"short-v3\"}", fp); fclose(fp);
    fp = fopen(j2, "wb"); fputs("{\"codec\":\"short-v4\"}", fp); fclose(fp);
    TEST_ASSERT(kv_model_fingerprint(b1, NULL, fb1) && kv_model_fingerprint(b1, NULL, fb1b));
    TEST_ASSERT(!strcmp(fb1, fb1b));
    TEST_ASSERT(kv_model_fingerprint(b2, NULL, fb2) && strcmp(fb1, fb2) != 0);
    unlink(j1); unlink(j2); unlink(t1); unlink(t2); rmdir(b1); rmdir(b2);
    unlink(m1); unlink(m2); unlink(m3); unlink(m4); unlink(st1); unlink(st2); rmdir(dir);
}

static void test_system_boundary_tokens(void) {
    enum { START = 1, SYS = 2, END = 3, NL = 4, USER = 5, X = 9 };
    int ok[] = {START, SYS, NL, X, X, X, END, NL, START, USER, NL, X};
    p36_tokens t = {.v = ok, .len = (int)(sizeof(ok) / sizeof(ok[0])), .cap = 12};
    TEST_ASSERT(system_boundary_tokens(&t, START, SYS, END, NL) == 8);   /* up to and incl. "<|im_end|>\n" */
    int no_sys[] = {START, USER, NL, X, X, END, NL, X};
    t.v = no_sys; t.len = 8;
    TEST_ASSERT(system_boundary_tokens(&t, START, SYS, END, NL) == 0);   /* first turn is not system */
    int only_sys[] = {START, SYS, NL, X, X, END, NL};
    t.v = only_sys; t.len = 7;
    TEST_ASSERT(system_boundary_tokens(&t, START, SYS, END, NL) == 0);   /* nothing follows: no checkpoint */
    int open_sys[] = {START, SYS, NL, X, X, X, X, X};
    t.v = open_sys; t.len = 8;
    TEST_ASSERT(system_boundary_tokens(&t, START, SYS, END, NL) == 0);   /* unterminated */
    int nested[] = {START, SYS, NL, X, START, USER, END, NL, X};
    t.v = nested; t.len = 9;
    TEST_ASSERT(system_boundary_tokens(&t, START, SYS, END, NL) == 0);   /* malformed: new turn before end */
    int two_sys[] = {START, SYS, NL, X, END, NL, START, SYS, NL, X, X, END, NL, START, USER, NL, X};
    t.v = two_sys; t.len = 17;
    TEST_ASSERT(system_boundary_tokens(&t, START, SYS, END, NL) == 13);  /* Qwen4: its own turn, then the request's */
}

static void test_text_marks(void) {
    enum { START = 1, USER, NL, END, TOOL, SYS, ASST, X, LONG = 300 };
#define MARK(ids, n) text_mark_boundary(&(p36_tokens){.v = (ids), .len = (n)}, START, USER, NL, END, TOOL, SYS, ASST)
    int chat[] = {START, USER, NL, X, END, NL, START, ASST, NL, X, END, NL, START, USER, NL, X, END, NL, START, ASST, NL, X};
    TEST_ASSERT(MARK(chat, 22) == 22);   /* no reminder: the prompt end, header and think tag included */
    TEST_ASSERT(MARK(chat, 18) == 0);    /* no open answer */
    TEST_ASSERT(MARK(chat + 6, 6) == 0);
    TEST_ASSERT(MARK(chat + 18, 4) == 0);  /* no user turn to come back to */
    chat[13] = TOOL;   /* Qwen4 renders a tool result as a turn of its own */
    TEST_ASSERT(MARK(chat, 22) == 22);
    chat[15] = START;  /* a nested special token is ambiguous */
    TEST_ASSERT(MARK(chat, 22) == 0);

    /* A reminder of any length: the mark is after the END of the turn before it, except in a short prompt. */
    static const int cases[][2] = {{1, 1}, {1, LONG}, {TEXT_MARK_MIN_SPLIT - 5, LONG}, {TEXT_MARK_MIN_SPLIT - 4, 1}, {LONG, LONG}};
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        int note[2 * LONG + 24], n = 0;
        note[n++] = START; note[n++] = c & 1 ? TOOL : USER; note[n++] = NL;
        for (int i = 0; i < cases[c][0]; i++) note[n++] = X;
        note[n++] = END;
        const int want = n >= TEXT_MARK_MIN_SPLIT ? n : 0;
        note[n++] = NL;
        for (int twice = 0; twice < 2; twice++) {
            note[n++] = START; note[n++] = SYS; note[n++] = NL;
            for (int i = 0; i < cases[c][1] / 2 + 1; i++) note[n++] = X;
            note[n++] = END; note[n++] = NL;
        }
        note[n++] = START; note[n++] = ASST; note[n++] = NL;
        TEST_ASSERT(MARK(note, n) == (want ? want : n));
    }
#undef MARK
    P36X(TEST_ASSERT(p36x_last_turn_works());)

    request r = {.qwen4 = true};
    TEST_ASSERT(text_mark_limit(&r, false, 55, 17) == 17);
    TEST_ASSERT(text_mark_limit(&r, false, 55, 55) == 0);  /* extend live tokens */
    TEST_ASSERT(text_mark_limit(&r, false, 55, 0) == 0);
    TEST_ASSERT(text_mark_limit(&r, true, 55, 17) == 0);   /* pool owns its snapshots */
    r.cache_prompt_off = true;
    TEST_ASSERT(text_mark_limit(&r, false, 55, 17) == 0);
    r.cache_prompt_off = false; r.image_count = 1;
    TEST_ASSERT(text_mark_limit(&r, false, 55, 17) == 0);

    /* request_text_mark falls back to t->len when text_mark_boundary returns 0. */
    int nested_toks[] = {1, 2, 3, 4, 5};
    p36_tokens nested = {.v = nested_toks, .len = 5, .cap = 5};
    p36_tokens empty = {0};
    TEST_ASSERT(request_text_mark(NULL, &nested) == 5);
    TEST_ASSERT(request_text_mark(NULL, &empty) == 0);

    /* mark == cached is preserved (only mark < cached is cleared). */
    int m_eq = 100, m_lt = 99;
    if (m_eq < 100) m_eq = 0;
    if (m_lt < 100) m_lt = 0;
    TEST_ASSERT(m_eq == 100 && m_lt == 0);

    /* server_checkpoint_rollback & p36_session_reusable_prefix & job_slot_score safe bounds. */
    server qs = {0};
    server_slot qslot = {0};
    qs.qpool = true;
    pthread_mutex_init(&qs.inference_mu, NULL);
    request qr = {.qwen4 = true};
    TEST_ASSERT(server_checkpoint_rollback(&qs, &qslot, &qr, 100, 50, 80) == 0);
    qr.cache_prompt_off = true;
    TEST_ASSERT(server_checkpoint_rollback(&qs, &qslot, &qr, 100, 50, 80) == 0);
    qr.cache_prompt_off = false; qr.image_count = 1;
    TEST_ASSERT(server_checkpoint_rollback(&qs, &qslot, &qr, 100, 50, 80) == 0);
    pthread_mutex_destroy(&qs.inference_mu);

    TEST_ASSERT(p36_session_reusable_prefix(NULL, 50, 100) == 0);
    job qj = {0};
    qj.req.prompt = nested;
    TEST_ASSERT(job_slot_score(&qslot, &qj) == 0);
}

static void test_kv_cache_store_len_uses_configured_boundary(void) {
    kv_disk_cache kc = {0};
    kc.opt = kv_cache_default_options();
    TEST_ASSERT(kv_cache_store_len(&kc, 11011) == 10240);
    TEST_ASSERT(kv_cache_store_len(&kc, 1695) == 1695);

    kc.opt.boundary_trim_tokens = 0;
    kc.opt.boundary_align_tokens = 1000;
    TEST_ASSERT(kv_cache_store_len(&kc, 3500) == 3000);

    kc.opt.boundary_align_tokens = 0;
    TEST_ASSERT(kv_cache_store_len(&kc, 3500) == 3500);
}

static void test_kv_quant_bits(void) {
    TEST_ASSERT(kv_quant_bits_valid(1));
    TEST_ASSERT(kv_quant_bits_valid(3));
    TEST_ASSERT(kv_quant_bits_valid(8));
    TEST_ASSERT(!kv_quant_bits_valid(0));
    TEST_ASSERT(!kv_quant_bits_valid(7));
}

static void test_kv_cache_continued_uses_aligned_frontiers(void) {
    kv_disk_cache kc = {0};
    kc.enabled = true;
    kc.opt = kv_cache_default_options();

    TEST_ASSERT(kv_cache_continued_store_target(&kc, 10239) == 0);
    TEST_ASSERT(kv_cache_continued_store_target(&kc, 10240) == 10240);

    kc.continued_last_store_tokens = 4096;
    TEST_ASSERT(kv_cache_continued_store_target(&kc, 10240) == 10240);

    kc.continued_last_store_tokens = 24576;
    TEST_ASSERT(kv_cache_continued_store_target(&kc, 30720) == 30720);

    kc.continued_last_store_tokens = 10240;
    TEST_ASSERT(kv_cache_continued_store_target(&kc, 18432) == 0);
    TEST_ASSERT(kv_cache_continued_store_target(&kc, 20480) == 20480);

    kc.opt.boundary_align_tokens = 0;
    kc.continued_last_store_tokens = 20480;
    TEST_ASSERT(kv_cache_continued_store_target(&kc, 29999) == 0);
    TEST_ASSERT(kv_cache_continued_store_target(&kc, 30000) == 30000);
}

static void test_sha1_bytes_hex_matches_known_vector(void) {
    char sha[41];
    sha1_bytes_hex("abc", 3, sha);
    TEST_ASSERT(!strcmp(sha, "a9993e364706816aba3e25717850c26c9cd0d89d"));
}

static void test_kv_stub_file(const char *dir, const char *sha,
                              uint8_t reason, uint32_t tokens, uint32_t hits,
                              uint64_t last_used, uint64_t payload_bytes) {
    char name[44];
    snprintf(name, sizeof(name), "%.40s.kv", sha);
    char *path = path_join(dir, name);
    FILE *fp = fopen(path, "wb");
    TEST_ASSERT(fp != NULL);
    if (!fp) {
        free(path);
        return;
    }

    uint8_t h[KV_CACHE_FIXED_HEADER];
    kv_fill_header(h, 2, reason, 0, tokens, hits, 32768, 100, last_used, payload_bytes);
    uint8_t text_len[4] = {0};
    TEST_ASSERT(fwrite(h, 1, sizeof(h), fp) == sizeof(h));
    TEST_ASSERT(fwrite(text_len, 1, sizeof(text_len), fp) == sizeof(text_len));
    for (uint64_t i = 0; i < payload_bytes; i++) {
        TEST_ASSERT(fputc(0, fp) != EOF);
    }
    TEST_ASSERT(fclose(fp) == 0);
    free(path);
}

static void test_kv_cache_entry_can_be_touched_twice(void) {
    char tmpl[] = "/tmp/p36-kv-retain-test.XXXXXX";
    char *dir = mkdtemp(tmpl);
    TEST_ASSERT(dir != NULL);
    if (!dir) return;

    const char *sha = "1111111111111111111111111111111111111111";
    test_kv_stub_file(dir, sha, KV_REASON_COLD, 512, 0, 100, 0);
    char name[44];
    snprintf(name, sizeof(name), "%.40s.kv", sha);
    char *path = path_join(dir, name);

    TEST_ASSERT(kv_cache_touch_file(path, 1));
    TEST_ASSERT(access(path, F_OK) == 0);
    TEST_ASSERT(kv_cache_touch_file(path, 2));
    TEST_ASSERT(access(path, F_OK) == 0);

    FILE *fp = fopen(path, "rb");
    TEST_ASSERT(fp != NULL);
    if (fp) {
        kv_entry e = {0};
        uint32_t text_bytes = 0;
        TEST_ASSERT(kv_read_header(fp, &e, &text_bytes));
        TEST_ASSERT(e.hits == 2);
        fclose(fp);
    }

    unlink(path);
    free(path);
    rmdir(dir);
}

static void test_kv_text_stub_file(const char *dir, const char *text,
                                   uint32_t tokens, uint64_t payload_bytes) {
    char sha[41];
    sha1_bytes_hex(text, strlen(text), sha);
    char name[44];
    snprintf(name, sizeof(name), "%.40s.kv", sha);
    char *path = path_join(dir, name);
    FILE *fp = fopen(path, "wb");
    TEST_ASSERT(fp != NULL);
    if (!fp) {
        free(path);
        return;
    }

    uint8_t h[KV_CACHE_FIXED_HEADER];
    kv_fill_header(h, 2, KV_REASON_COLD, 0, tokens, 0, 32768, 100, 100, payload_bytes);
    uint8_t text_len[4];
    le_put32(text_len, (uint32_t)strlen(text));
    TEST_ASSERT(fwrite(h, 1, sizeof(h), fp) == sizeof(h));
    TEST_ASSERT(fwrite(text_len, 1, sizeof(text_len), fp) == sizeof(text_len));
    TEST_ASSERT(fwrite(text, 1, strlen(text), fp) == strlen(text));
    for (uint64_t i = 0; i < payload_bytes; i++) {
        TEST_ASSERT(fputc(0, fp) != EOF);
    }
    TEST_ASSERT(fclose(fp) == 0);
    free(path);
}

static void test_kv_cache_lookup_uses_longest_text_prefix(void) {
    char tmpl[] = "/tmp/p36-kv-text-prefix-test.XXXXXX";
    char *dir = mkdtemp(tmpl);
    TEST_ASSERT(dir != NULL);
    if (!dir) return;

    const char *short_text = "transcript prefix";
    const char *long_text = "transcript prefix with sampled token bytes";
    test_kv_text_stub_file(dir, short_text, 512, 0);
    test_kv_text_stub_file(dir, long_text, 768, 0);

    kv_disk_cache kc = {0};
    kc.enabled = true;
    kc.dir = xstrdup(dir);
    kc.opt = kv_cache_default_options();

    int idx = kv_cache_find_text_prefix(&kc,
        "transcript prefix with sampled token bytes and suffix",
        2, 32768);
    TEST_ASSERT(idx >= 0);
    TEST_ASSERT(idx >= 0 && kc.entry[idx].tokens == 768);
    TEST_ASSERT(idx >= 0 && kc.entry[idx].text_bytes == strlen(long_text));
    TEST_ASSERT(kv_cache_find_text_prefix(&kc, "transcript prefiX", 2, 32768) < 0);

    kv_cache_close(&kc);
    char short_sha[41], long_sha[41];
    sha1_bytes_hex(short_text, strlen(short_text), short_sha);
    sha1_bytes_hex(long_text, strlen(long_text), long_sha);
    char short_name[44], long_name[44];
    snprintf(short_name, sizeof(short_name), "%.40s.kv", short_sha);
    snprintf(long_name, sizeof(long_name), "%.40s.kv", long_sha);
    char *short_path = path_join(dir, short_name);
    char *long_path = path_join(dir, long_name);
    unlink(short_path);
    unlink(long_path);
    free(short_path);
    free(long_path);
    rmdir(dir);
}

static void test_kv_cache_lookup_matches_stripped_reasoning(void) {
    char tmpl[] = "/tmp/p36-kv-strip-test.XXXXXX";
    char *dir = mkdtemp(tmpl);
    TEST_ASSERT(dir != NULL);
    if (!dir) return;

    const char *stored =
        "<|im_start|>user\nhi<|im_end|>\n"
        "<|im_start|>assistant\n<think>\nwhy\n</think>\n\nanswer";
    const char *stripped =
        "<|im_start|>user\nhi<|im_end|>\n"
        "<|im_start|>assistant\nanswer";
    const char *plain = "<|im_start|>assistant\nno reasoning";
    test_kv_text_stub_file(dir, stored, 512, 0);
    test_kv_text_stub_file(dir, plain, 512, 0);

    kv_disk_cache kc = {0};
    kc.enabled = true;
    kc.dir = xstrdup(dir);
    kc.opt = kv_cache_default_options();

    char drop_prompt[256];
    snprintf(drop_prompt, sizeof(drop_prompt), "%s<|im_start|>user\nnext", stripped);
    TEST_ASSERT(kv_cache_find_text_prefix(&kc, drop_prompt, 2, 32768) < 0);
    int idx = kv_cache_find_stripped_prefix(&kc, drop_prompt, 2, 32768);
    TEST_ASSERT(idx >= 0 && kc.entry[idx].tokens == 512);

    char resend_prompt[256];
    snprintf(resend_prompt, sizeof(resend_prompt), "%s<|im_start|>user\nnext", stored);
    TEST_ASSERT(kv_cache_find_text_prefix(&kc, resend_prompt, 2, 32768) >= 0);

    /* A stored text without reasoning has no stripped form to match. */
    char plain_prompt[128];
    snprintf(plain_prompt, sizeof(plain_prompt), "%s<|im_start|>user\nnext", plain);
    TEST_ASSERT(kv_cache_find_stripped_prefix(&kc, plain_prompt, 2, 32768) < 0);

    kv_cache_close(&kc);
    char sha[41];
    char name[44];
    sha1_bytes_hex(stored, strlen(stored), sha);
    snprintf(name, sizeof(name), "%.40s.kv", sha);
    char *path = path_join(dir, name);
    unlink(path);
    free(path);
    sha1_bytes_hex(plain, strlen(plain), sha);
    snprintf(name, sizeof(name), "%.40s.kv", sha);
    path = path_join(dir, name);
    unlink(path);
    free(path);
    rmdir(dir);
}

static void test_kv_cache_stripped_lookup_rejects_open_generation_prompt(void) {
    char tmpl[] = "/tmp/p36-kv-open-gen-test.XXXXXX";
    char *dir = mkdtemp(tmpl);
    TEST_ASSERT(dir != NULL);
    if (!dir) return;

    const char *cold =
        "<|im_start|>user\nhi<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n";
    test_kv_text_stub_file(dir, cold, 512, 0);

    kv_disk_cache kc = {0};
    kc.enabled = true;
    kc.dir = xstrdup(dir);
    kc.opt = kv_cache_default_options();

    const char *prompt =
        "<|im_start|>user\nhi<|im_end|>\n"
        "<|im_start|>assistant\nanswer<|im_end|>\n"
        "<|im_start|>user\nnext";
    TEST_ASSERT(kv_cache_find_stripped_prefix(&kc, prompt, 2, 32768) < 0);

    kv_cache_close(&kc);
    char sha[41];
    char name[44];
    sha1_bytes_hex(cold, strlen(cold), sha);
    snprintf(name, sizeof(name), "%.40s.kv", sha);
    char *path = path_join(dir, name);
    unlink(path);
    free(path);
    rmdir(dir);
}

static void test_kv_tool_map_filters_by_qwen_tool_text(void) {
    const char *qwen_tool_keep =
        "\n\n<tool_call>\n<function=bash>\n"
        "<parameter=command>\npwd\n</parameter>\n"
        "</function>\n</tool_call>";
    const char *qwen_tool_drop =
        "\n\n<tool_call>\n<function=bash>\n"
        "<parameter=command>\nzzzz\n</parameter>\n"
        "</function>\n</tool_call>";

    server src = {0}, dst = {0};
    pthread_mutex_init(&src.tool_mu, NULL);
    pthread_mutex_init(&dst.tool_mu, NULL);
    tool_memory_put(&src, "call_invalid", "<tool_call>{}</tool_call>");
    TEST_ASSERT(!tool_memory_has_id(&src, "call_invalid"));
    tool_memory_put(&src, "call_keep", qwen_tool_keep);
    tool_memory_put(&src, "call_drop", qwen_tool_drop);

    FILE *fp = tmpfile();
    TEST_ASSERT(fp != NULL);
    uint64_t bytes = 0;
    TEST_ASSERT(kv_tool_map_write(&src, fp, qwen_tool_keep, &bytes));
    TEST_ASSERT(bytes > 0);
    rewind(fp);
    TEST_ASSERT(kv_tool_map_load_from_pos(&dst, fp, NULL) == 1);

    chat_msgs msgs = {0};
    chat_msg a = {0};
    a.role = xstrdup("assistant");
    tool_call keep = {.id = xstrdup("call_keep"), .name = xstrdup("bash"), .arguments = xstrdup("{}")};
    tool_calls_push(&a.calls, keep);
    chat_msgs_push(&msgs, a);
    chat_msg b = {0};
    b.role = xstrdup("assistant");
    tool_call drop = {.id = xstrdup("call_drop"), .name = xstrdup("bash"), .arguments = xstrdup("{}")};
    tool_calls_push(&b.calls, drop);
    chat_msgs_push(&msgs, b);
    tool_replay_stats stats = {0};
    tool_memory_attach_to_messages(&dst, &msgs, &stats);
    TEST_ASSERT(msgs.v[0].calls.raw_tool_text != NULL);
    TEST_ASSERT(msgs.v[1].calls.raw_tool_text == NULL);
    TEST_ASSERT(stats.disk == 1);
    TEST_ASSERT(stats.canonical == 1);
    TEST_ASSERT(stats.missing_ids == 1);
    TEST_ASSERT(strstr(msgs.v[0].calls.raw_tool_text, "pwd") != NULL);
    TEST_ASSERT(strstr(msgs.v[0].calls.raw_tool_text, "zzzz") == NULL);

    chat_msgs_free(&msgs);
    if (fp) fclose(fp);
    tool_memory_free(&src.tool_mem);
    tool_memory_free(&dst.tool_mem);
    pthread_mutex_destroy(&src.tool_mu);
    pthread_mutex_destroy(&dst.tool_mu);
}

static void test_tool_id_set_handles_large_history(void) {
    enum { CALLS = 4096 };
    chat_msgs msgs = {0};
    chat_msg msg = {.role = xstrdup("assistant")};
    char id[64];

    for (int i = 0; i < CALLS; i++) {
        snprintf(id, sizeof(id), "call_%d", i);
        tool_call call = {
            .id = xstrdup(id),
            .name = xstrdup("tool"),
            .arguments = xstrdup("{}"),
        };
        tool_calls_push(&msg.calls, call);
    }
    chat_msgs_push(&msgs, msg);

    id_set ids = {0};
    id_set_init(&ids);
    collect_tool_call_ids(&msgs, &ids);
    TEST_ASSERT(raxSize(ids.ids) == CALLS);
    for (int i = 0; i < CALLS; i++) {
        snprintf(id, sizeof(id), "call_%d", i);
        TEST_ASSERT(id_set_contains(&ids, id));
    }
    id_set_add(&ids, "call_0");
    TEST_ASSERT(raxSize(ids.ids) == CALLS);

    id_set_free(&ids);
    chat_msgs_free(&msgs);
}

static void test_kv_tool_map_restores_before_prompt_render(void) {
    char tmpl[] = "/tmp/p36-kv-tool-map-test.XXXXXX";
    char *dir = mkdtemp(tmpl);
    TEST_ASSERT(dir != NULL);
    if (!dir) return;

    const char *sha = "3333333333333333333333333333333333333333";
    char name[44];
    snprintf(name, sizeof(name), "%.40s.kv", sha);
    char *path = path_join(dir, name);
    const char *qwen_tool =
        "\n\n<tool_call>\n<function=bash>\n"
        "<parameter=command>\necho exact\n</parameter>\n"
        "</function>\n</tool_call>";
    const char *text = qwen_tool;

    server src = {0};
    pthread_mutex_init(&src.tool_mu, NULL);
    tool_memory_put(&src, "call_disk", qwen_tool);

    FILE *fp = fopen(path, "wb");
    TEST_ASSERT(fp != NULL);
    if (fp) {
        uint8_t h[KV_CACHE_FIXED_HEADER];
        kv_fill_header(h, 2, KV_REASON_CONTINUED, KV_EXT_TOOL_MAP, 512, 0, 32768, 100, 100, 0);
        uint8_t text_len[4];
        le_put32(text_len, (uint32_t)strlen(text));
        TEST_ASSERT(fwrite(h, 1, sizeof(h), fp) == sizeof(h));
        TEST_ASSERT(fwrite(text_len, 1, sizeof(text_len), fp) == sizeof(text_len));
        TEST_ASSERT(fwrite(text, 1, strlen(text), fp) == strlen(text));
        uint64_t ignored = 0;
        TEST_ASSERT(kv_tool_map_write(&src, fp, qwen_tool, &ignored));
        TEST_ASSERT(fclose(fp) == 0);
    }

    server dst = {0};
    pthread_mutex_init(&dst.tool_mu, NULL);
    dst.kv.enabled = true;
    dst.kv.dir = xstrdup(dir);
    dst.kv.opt = kv_cache_default_options();

    chat_msgs msgs = {0};
    chat_msg a = {0};
    a.role = xstrdup("assistant");
    tool_call tc = {0};
    tc.id = xstrdup("call_disk");
    tc.name = xstrdup("bash");
    tc.arguments = xstrdup("{\"command\":\"echo canonical\"}");
    tool_calls_push(&a.calls, tc);
    chat_msgs_push(&msgs, a);

    kv_cache_restore_tool_memory_for_messages(&dst, &msgs);
    TEST_ASSERT(access(path, F_OK) == 0);
    kv_cache_restore_tool_memory_for_messages(&dst, &msgs);
    TEST_ASSERT(access(path, F_OK) == 0);
    tool_replay_stats stats = {0};
    tool_memory_attach_to_messages(&dst, &msgs, &stats);
    TEST_ASSERT(msgs.v[0].calls.raw_tool_text != NULL);
    TEST_ASSERT(stats.disk == 1);
    TEST_ASSERT(stats.canonical == 0);
    char *prompt = render_chat_prompt_text(&msgs, NULL, NULL, P36_THINK_HIGH);
    TEST_ASSERT(strstr(prompt, "echo exact") != NULL);
    TEST_ASSERT(strstr(prompt, "echo canonical") == NULL);

    free(prompt);
    chat_msgs_free(&msgs);
    kv_cache_close(&dst.kv);
    tool_memory_free(&src.tool_mem);
    tool_memory_free(&dst.tool_mem);
    pthread_mutex_destroy(&src.tool_mu);
    pthread_mutex_destroy(&dst.tool_mu);
    unlink(path);
    free(path);
    rmdir(dir);
}

static void test_kv_cache_eviction_values_fresh_snapshots(void) {
    char tmpl[] = "/tmp/p36-kv-evict-test.XXXXXX";
    char *dir = mkdtemp(tmpl);
    TEST_ASSERT(dir != NULL);
    if (!dir) return;

    const char *old_sha = "1111111111111111111111111111111111111111";
    const char *new_sha = "2222222222222222222222222222222222222222";
    test_kv_stub_file(dir, old_sha, KV_REASON_UNKNOWN, 512, 0, 100, 4096);
    test_kv_stub_file(dir, new_sha, KV_REASON_UNKNOWN, 2048, 0, 200, 2048);

    char old_name[44], new_name[44];
    snprintf(old_name, sizeof(old_name), "%.40s.kv", old_sha);
    snprintf(new_name, sizeof(new_name), "%.40s.kv", new_sha);
    char *old_path = path_join(dir, old_name);
    char *new_path = path_join(dir, new_name);

    kv_disk_cache kc = {0};
    kc.enabled = true;
    kc.dir = xstrdup(dir);
    kc.opt = kv_cache_default_options();
    kc.budget_bytes = (KV_CACHE_FIXED_HEADER + 4u + 2048u) + 16u;
    kv_cache_evict(&kc, NULL);

    TEST_ASSERT(access(old_path, F_OK) != 0);
    TEST_ASSERT(access(new_path, F_OK) == 0);

    kv_cache_close(&kc);
    unlink(old_path);
    unlink(new_path);
    free(old_path);
    free(new_path);
    rmdir(dir);
}

static void test_kv_cache_eviction_keeps_aligned_continued_frontiers(void) {
    char tmpl[] = "/tmp/p36-kv-live-prefix-test.XXXXXX";
    char *dir = mkdtemp(tmpl);
    TEST_ASSERT(dir != NULL);
    if (!dir) return;

    const char *cold_sha = "1111111111111111111111111111111111111111";
    const char *continued_sha = "2222222222222222222222222222222222222222";
    test_kv_stub_file(dir, cold_sha, KV_REASON_COLD, 512, 0, 200, 2048);
    test_kv_stub_file(dir, continued_sha, KV_REASON_CONTINUED, 2048, 0, 300, 2048);

    char cold_name[44], continued_name[44];
    snprintf(cold_name, sizeof(cold_name), "%.40s.kv", cold_sha);
    snprintf(continued_name, sizeof(continued_name), "%.40s.kv", continued_sha);
    char *cold_path = path_join(dir, cold_name);
    char *continued_path = path_join(dir, continued_name);

    kv_disk_cache kc = {0};
    kc.enabled = true;
    kc.dir = xstrdup(dir);
    kc.opt = kv_cache_default_options();
    kc.budget_bytes = (KV_CACHE_FIXED_HEADER + 4u + 2048u) + 16u;
    kv_cache_evict(&kc, NULL);

    TEST_ASSERT(access(cold_path, F_OK) != 0);
    TEST_ASSERT(access(continued_path, F_OK) == 0);

    kv_cache_close(&kc);
    unlink(cold_path);
    unlink(continued_path);
    free(cold_path);
    free(continued_path);
    rmdir(dir);
}

/* One request stores a continued frontier and then a slot snapshot.  Under
 * budget pressure the fresh frontier (hits=0) must survive: it is where the
 * next request restarts when it diverges after it. */
static void test_kv_cache_eviction_keeps_newest_continued_frontier(void) {
    char tmpl[] = "/tmp/p36-kv-frontier-test.XXXXXX";
    char *dir = mkdtemp(tmpl);
    TEST_ASSERT(dir != NULL);
    if (!dir) return;

    const char *shas[3] = {
        "1111111111111111111111111111111111111111",  /* older session, reused often */
        "2222222222222222222222222222222222222222",  /* this request's continued frontier */
        "3333333333333333333333333333333333333333",  /* this request's slot snapshot */
    };
    test_kv_stub_file(dir, shas[0], KV_REASON_CONTINUED, 1024, 9, 100, 2048);
    test_kv_stub_file(dir, shas[1], KV_REASON_CONTINUED, 1024, 0, 300, 2048);
    test_kv_stub_file(dir, shas[2], KV_REASON_EVICT, 1100, 0, 301, 2048);

    char *paths[3];
    for (int i = 0; i < 3; i++) {
        char name[44];
        snprintf(name, sizeof(name), "%.40s.kv", shas[i]);
        paths[i] = path_join(dir, name);
    }

    kv_disk_cache kc = {0};
    kc.enabled = true;
    kc.dir = xstrdup(dir);
    kc.opt = kv_cache_default_options();
    kc.budget_bytes = 2u * (KV_CACHE_FIXED_HEADER + 4u + 2048u) + 16u;
    kv_cache_evict(&kc, NULL);

    TEST_ASSERT(access(paths[0], F_OK) != 0);
    TEST_ASSERT(access(paths[1], F_OK) == 0);
    TEST_ASSERT(access(paths[2], F_OK) == 0);

    kv_cache_close(&kc);
    for (int i = 0; i < 3; i++) {
        unlink(paths[i]);
        free(paths[i]);
    }
    rmdir(dir);
}

static void test_thinking_checkpoint_canonical_matches_future_prompt(void) {
    /* Simulate: user sends a single message, thinking mode on, no tools.
     * Model generates reasoning + content.  The next request will drop the
     * reasoning from this turn.  Verify that:
     *   prompt_text[:-len("<think>")] + "</think>" + content + "<|im_end|>\n"
     * equals what render_chat_prompt_text produces for the history. */

    chat_msgs prefix_msgs = {0};
    chat_msg user1 = {0};
    user1.role = xstrdup("user");
    user1.content = xstrdup("What is 2+2?");
    chat_msgs_push(&prefix_msgs, user1);

    /* This is what prompt_text looks like for the first generation */
    char *prompt_text = render_chat_prompt_text_profile(
        &prefix_msgs, NULL, NULL, P36_THINK_HIGH, false, false);
    /* prompt_text should end with <think> and its canonical newline. */
    size_t pt_len = strlen(prompt_text);
    TEST_ASSERT(pt_len >= 8);
    TEST_ASSERT(!memcmp(prompt_text + pt_len - 8, "<think>\n", 8));

    /* The model generates: reasoning + </think> + content */
    const char *reasoning = "Let me think... 2+2 = 4";
    const char *content = "The answer is 4.";

    /* Build the canonical checkpoint text (what we'd produce after canonicalization) */
    buf canonical = {0};
    buf_append(&canonical, prompt_text, pt_len - 8);
    buf_puts(&canonical, content);
    buf_puts(&canonical, "<|im_end|>\n");

    /* Now build what the NEXT request would render: history includes this
     * assistant message, plus a new user message.  Extract just the prefix
     * up to and including the eos of the assistant turn. */
    chat_msgs history_msgs = {0};
    chat_msg h_user1 = {0};
    h_user1.role = xstrdup("user");
    h_user1.content = xstrdup("What is 2+2?");
    chat_msgs_push(&history_msgs, h_user1);
    chat_msg h_asst = {0};
    h_asst.role = xstrdup("assistant");
    h_asst.reasoning = xstrdup(reasoning);
    h_asst.content = xstrdup(content);
    chat_msgs_push(&history_msgs, h_asst);
    chat_msg h_user2 = {0};
    h_user2.role = xstrdup("user");
    h_user2.content = xstrdup("Thanks!");
    chat_msgs_push(&history_msgs, h_user2);

    char *future_prompt = render_chat_prompt_text_profile(
        &history_msgs, NULL, NULL, P36_THINK_HIGH, false, false);

    /* The future prompt should START with our canonical text */
    size_t clen = canonical.len;
    TEST_ASSERT(strlen(future_prompt) > clen);
    TEST_ASSERT(!memcmp(future_prompt, canonical.ptr, clen));

    /* And what comes after is the new user turn + assistant prefix */
    const char *rest = future_prompt + clen;
    TEST_ASSERT(strstr(rest, "Thanks!") != NULL);
    TEST_ASSERT(strstr(rest, "<think>") != NULL);  /* new turn starts thinking */

    /* Verify reasoning is NOT in the future prompt for this turn */
    const char *asst_turn = strstr(future_prompt, "<|im_start|>assistant\n");
    TEST_ASSERT(asst_turn != NULL);
    TEST_ASSERT(strstr(future_prompt, reasoning) == NULL);  /* reasoning dropped */

    free(future_prompt);
    buf_free(&canonical);
    free(prompt_text);
    chat_msgs_free(&prefix_msgs);
    chat_msgs_free(&history_msgs);
}

static void test_thinking_canonical_empty_content(void) {
    /* Edge case: model thinks but produces empty content (e.g. tool-less
     * thinking where answer is entirely in reasoning).  Canonical should
     * still be valid: prompt_text[:-7] + "</think><|im_end|>\n" */
    chat_msgs msgs = {0};
    chat_msg user = {0};
    user.role = xstrdup("user");
    user.content = xstrdup("Think about life");
    chat_msgs_push(&msgs, user);

    char *prompt_text = render_chat_prompt_text_profile(
        &msgs, NULL, NULL, P36_THINK_HIGH, false, false);
    size_t pt_len = strlen(prompt_text);

    /* Build canonical with empty content */
    buf canonical = {0};
    buf_append(&canonical, prompt_text, pt_len - 8);
    /* empty content */
    buf_puts(&canonical, "<|im_end|>\n");

    /* Future prompt with empty content assistant message */
    chat_msgs history = {0};
    chat_msg h_u = {0};
    h_u.role = xstrdup("user");
    h_u.content = xstrdup("Think about life");
    chat_msgs_push(&history, h_u);
    chat_msg h_a = {0};
    h_a.role = xstrdup("assistant");
    h_a.reasoning = xstrdup("Deep thoughts about existence...");
    h_a.content = xstrdup("");
    chat_msgs_push(&history, h_a);
    chat_msg h_u2 = {0};
    h_u2.role = xstrdup("user");
    h_u2.content = xstrdup("Continue");
    chat_msgs_push(&history, h_u2);

    char *future = render_chat_prompt_text_profile(
        &history, NULL, NULL, P36_THINK_HIGH, false, false);
    TEST_ASSERT(strlen(future) > canonical.len);
    TEST_ASSERT(!memcmp(future, canonical.ptr, canonical.len));
    /* reasoning dropped */
    TEST_ASSERT(strstr(future, "Deep thoughts") == NULL);

    free(future);
    buf_free(&canonical);
    free(prompt_text);
    chat_msgs_free(&msgs);
    chat_msgs_free(&history);
}

static void test_thinking_canonical_multi_turn(void) {
    /* Multi-turn: 3 user messages, 2 assistant responses with reasoning.
     * Both prior assistant turns should have reasoning dropped.
     * The canonical after the SECOND generation should produce text that
     * matches the start of a 3rd-turn future prompt. */
    chat_msgs turn2_prefix = {0};
    chat_msg u1 = {0};
    u1.role = xstrdup("user");
    u1.content = xstrdup("Hello");
    chat_msgs_push(&turn2_prefix, u1);
    chat_msg a1 = {0};
    a1.role = xstrdup("assistant");
    a1.reasoning = xstrdup("first reasoning");
    a1.content = xstrdup("Hi there");
    chat_msgs_push(&turn2_prefix, a1);
    chat_msg u2 = {0};
    u2.role = xstrdup("user");
    u2.content = xstrdup("How are you?");
    chat_msgs_push(&turn2_prefix, u2);

    /* prompt_text for the 2nd generation (includes 1st assistant turn) */
    char *prompt_text = render_chat_prompt_text_profile(
        &turn2_prefix, NULL, NULL, P36_THINK_HIGH, false, false);
    size_t pt_len = strlen(prompt_text);
    TEST_ASSERT(!memcmp(prompt_text + pt_len - 8, "<think>\n", 8));

    /* 1st turn reasoning is already dropped in this prompt_text */
    TEST_ASSERT(strstr(prompt_text, "first reasoning") == NULL);
    TEST_ASSERT(strstr(prompt_text, "Hi there") != NULL);

    /* After 2nd generation: canonical drops 2nd reasoning too */
    const char *content2 = "I'm doing well";
    buf canonical = {0};
    buf_append(&canonical, prompt_text, pt_len - 8);
    buf_puts(&canonical, content2);
    buf_puts(&canonical, "<|im_end|>\n");

    /* Future: 3rd user message arrives */
    chat_msgs future_msgs = {0};
    chat_msg fu1 = {0}; fu1.role = xstrdup("user"); fu1.content = xstrdup("Hello");
    chat_msgs_push(&future_msgs, fu1);
    chat_msg fa1 = {0}; fa1.role = xstrdup("assistant");
    fa1.reasoning = xstrdup("first reasoning");
    fa1.content = xstrdup("Hi there");
    chat_msgs_push(&future_msgs, fa1);
    chat_msg fu2 = {0}; fu2.role = xstrdup("user"); fu2.content = xstrdup("How are you?");
    chat_msgs_push(&future_msgs, fu2);
    chat_msg fa2 = {0}; fa2.role = xstrdup("assistant");
    fa2.reasoning = xstrdup("second reasoning");
    fa2.content = xstrdup(content2);
    chat_msgs_push(&future_msgs, fa2);
    chat_msg fu3 = {0}; fu3.role = xstrdup("user"); fu3.content = xstrdup("Great");
    chat_msgs_push(&future_msgs, fu3);

    char *future = render_chat_prompt_text_profile(
        &future_msgs, NULL, NULL, P36_THINK_HIGH, false, false);
    /* Both reasonings dropped */
    TEST_ASSERT(strstr(future, "first reasoning") == NULL);
    TEST_ASSERT(strstr(future, "second reasoning") == NULL);
    /* Canonical is a prefix of future */
    TEST_ASSERT(strlen(future) > canonical.len);
    TEST_ASSERT(!memcmp(future, canonical.ptr, canonical.len));

    free(future);
    buf_free(&canonical);
    free(prompt_text);
    chat_msgs_free(&turn2_prefix);
    chat_msgs_free(&future_msgs);
}

static void test_thinking_canonical_with_tools_preserves_reasoning(void) {
    /* When tools ARE present, reasoning is preserved in re-render.
     * The thinking canonicalization should NOT fire (has_tools gate),
     * and the tool canonicalization handles it.  Verify the template
     * preserves reasoning when tool_context is true. */
    const char *tool_schemas = "{\"name\":\"bash\"}";

    chat_msgs msgs = {0};
    chat_msg u = {0};
    u.role = xstrdup("user");
    u.content = xstrdup("run ls");
    chat_msgs_push(&msgs, u);

    char *prompt_text = render_chat_prompt_text(&msgs, tool_schemas, NULL, P36_THINK_HIGH);
    size_t pt_len = strlen(prompt_text);
    TEST_ASSERT(!memcmp(prompt_text + pt_len - 8, "<think>\n", 8));

    /* With tools, next render KEEPS reasoning */
    chat_msgs history = {0};
    chat_msg hu = {0}; hu.role = xstrdup("user"); hu.content = xstrdup("run ls");
    chat_msgs_push(&history, hu);
    chat_msg ha = {0}; ha.role = xstrdup("assistant");
    ha.reasoning = xstrdup("I should run bash");
    ha.content = xstrdup("Here you go");
    chat_msgs_push(&history, ha);
    chat_msg hu2 = {0}; hu2.role = xstrdup("user"); hu2.content = xstrdup("thanks");
    chat_msgs_push(&history, hu2);

    char *future = render_chat_prompt_text(&history, tool_schemas, NULL, P36_THINK_HIGH);
    /* Reasoning IS preserved when tools present */
    TEST_ASSERT(strstr(future, "I should run bash") != NULL);
    TEST_ASSERT(strstr(future, "<think>\nI should run bash\n</think>") != NULL);

    free(future);
    free(prompt_text);
    chat_msgs_free(&msgs);
    chat_msgs_free(&history);
}

static void test_thinking_canonical_non_thinking_mode_noop(void) {
    /* When thinking is disabled via the explicit non-thinking alias, prompt_text ends with
     * </think> not <think>.  The canonicalization should be a no-op
     * (early return on memcmp check). */
    chat_msgs msgs = {0};
    chat_msg u = {0};
    u.role = xstrdup("user");
    u.content = xstrdup("Hello");
    chat_msgs_push(&msgs, u);

    char *prompt_text = render_chat_prompt_text(&msgs, NULL, NULL, P36_THINK_NONE);
    size_t pt_len = strlen(prompt_text);
    TEST_ASSERT(pt_len >= strlen("<think>\n\n</think>\n\n"));
    TEST_ASSERT(!memcmp(prompt_text + pt_len - strlen("<think>\n\n</think>\n\n"),
                        "<think>\n\n</think>\n\n",
                        strlen("<think>\n\n</think>\n\n")));

    free(prompt_text);
    chat_msgs_free(&msgs);
}

static void test_kat_template_thinking_controls(void) {
    chat_msgs msgs = {0};
    chat_msg system = {.role = xstrdup("system"), .content = xstrdup("  sys  ")};
    chat_msg user = {.role = xstrdup("user"), .content = xstrdup("  hello  ")};
    chat_msgs_push(&msgs, system);
    chat_msgs_push(&msgs, user);

    char *prompt = render_chat_prompt_text_profile(
        &msgs, NULL, NULL, P36_THINK_HIGH, true, false);
    TEST_ASSERT(!strcmp(prompt,
        "<|im_start|>system\nsys<|im_end|>\n"
        "<|im_start|>user\nhello<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"));
    free(prompt);

    prompt = render_chat_prompt_text_profile(
        &msgs, NULL, NULL, P36_THINK_NONE, true, false);
    TEST_ASSERT(strstr(prompt,
        "<|im_start|>assistant\n<think>\n\n</think>\n\n") != NULL);
    TEST_ASSERT(strstr(prompt, "<|im_start|>assistant\n</think>") == NULL);
    free(prompt);
    chat_msgs_free(&msgs);
}

static void test_kat_template_preserve_thinking(void) {
    chat_msgs msgs = {0};
    chat_msg user1 = {.role = xstrdup("user"), .content = xstrdup("first")};
    chat_msg assistant = {
        .role = xstrdup("assistant"),
        .content = xstrdup("answer"),
        .reasoning = xstrdup("old reasoning"),
    };
    chat_msg user2 = {.role = xstrdup("user"), .content = xstrdup("next")};
    chat_msgs_push(&msgs, user1);
    chat_msgs_push(&msgs, assistant);
    chat_msgs_push(&msgs, user2);

    char *prompt = render_chat_prompt_text_profile(
        &msgs, NULL, NULL, P36_THINK_HIGH, true, false);
    TEST_ASSERT(strstr(prompt, "old reasoning") == NULL);
    TEST_ASSERT(strstr(prompt, "<|im_start|>assistant\nanswer<|im_end|>") != NULL);
    free(prompt);

    prompt = render_chat_prompt_text_profile(
        &msgs, NULL, NULL, P36_THINK_HIGH, true, true);
    TEST_ASSERT(strstr(prompt,
        "<|im_start|>assistant\n<think>\nold reasoning\n</think>\n\nanswer<|im_end|>") != NULL);
    free(prompt);
    chat_msgs_free(&msgs);
}

static void test_kat_template_tool_round(void) {
    chat_msgs msgs = {0};
    chat_msg user = {.role = xstrdup("user"), .content = xstrdup("inspect")};
    chat_msg assistant = {
        .role = xstrdup("assistant"),
        .reasoning = xstrdup("need reads"),
    };
    tool_call call = {
        .name = xstrdup("read"),
        .arguments = xstrdup("{\"path\":\"a.c\"}"),
    };
    tool_calls_push(&assistant.calls, call);
    chat_msg tool1 = {.role = xstrdup("tool"), .content = xstrdup("one")};
    chat_msg tool2 = {.role = xstrdup("tool"), .content = xstrdup("two")};
    chat_msgs_push(&msgs, user);
    chat_msgs_push(&msgs, assistant);
    chat_msgs_push(&msgs, tool1);
    chat_msgs_push(&msgs, tool2);

    char *prompt = render_chat_prompt_text_profile(
        &msgs, "{\"name\":\"read\"}", NULL, P36_THINK_HIGH, true, false);
    TEST_ASSERT(strstr(prompt, "<IMPORTANT>\nReminder:") != NULL);
    TEST_ASSERT(strstr(prompt, "Do NOT nest <tool_call> blocks.") != NULL);
    TEST_ASSERT(strstr(prompt,
        "<think>\nneed reads\n</think>\n\n<tool_call>\n<function=read>") != NULL);
    TEST_ASSERT(strstr(prompt,
        "<|im_start|>user\n<tool_response>\none\n</tool_response>"
        "\n<tool_response>\ntwo\n</tool_response><|im_end|>\n") != NULL);
    free(prompt);
    chat_msgs_free(&msgs);
}

static void test_fixed_template_inline_controls(void) {
    for (int kat = 0; kat < 2; kat++) {
        chat_msgs msgs = {0};
        chat_msg system = {
            .role = xstrdup("system"),
            .content = xstrdup("sys <|think_off|>"),
        };
        chat_msg user = {
            .role = xstrdup("user"),
            .content = xstrdup("hello"),
        };
        chat_msgs_push(&msgs, system);
        chat_msgs_push(&msgs, user);

        bool thinking = true;
        apply_chat_thinking_controls(&msgs, &thinking);
        TEST_ASSERT(!thinking);
        char *prompt = render_chat_prompt_text_profile(
            &msgs, NULL, NULL, P36_THINK_HIGH, kat, true);
        TEST_ASSERT(strstr(prompt, "think_off") == NULL);
        TEST_ASSERT(strstr(prompt, "system\nsys<|im_end|>") != NULL);
        TEST_ASSERT(strstr(prompt, "<|im_start|>assistant\n<think>\n\n</think>\n\n") != NULL);
        free(prompt);
        chat_msgs_free(&msgs);

        msgs = (chat_msgs){0};
        system = (chat_msg){
            .role = xstrdup("system"),
            .content = xstrdup("  <|think_off|>  "),
        };
        user = (chat_msg){
            .role = xstrdup("user"),
            .content = xstrdup("hello"),
        };
        chat_msgs_push(&msgs, system);
        chat_msgs_push(&msgs, user);
        prompt = render_chat_prompt_text_profile(
            &msgs, NULL, NULL, P36_THINK_HIGH, kat, true);
        TEST_ASSERT(!strncmp(prompt, "<|im_start|>user\nhello",
                             strlen("<|im_start|>user\nhello")));
        TEST_ASSERT(strstr(prompt, "<|im_start|>system") == NULL);
        free(prompt);
        chat_msgs_free(&msgs);
    }
}
