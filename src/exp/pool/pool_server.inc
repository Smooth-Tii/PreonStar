/* Part of src/p36_server.c, only with make P36_EXPERIMENTAL_POOL=1: --pool-connect with Qwen3.8-Flash-Next.
 *
 * The scheduler of --qpool runs this pool too: decode without batches, and a long prompt in slices between the decode steps. It only
 * knows the p36_pool_* calls. The difference: the head runs here, so p36_pool_head_remote is false and tokens are sampled here. */

static const char *g_pool_cuts;             /* --pool-cut with more than one number */

/* The options that src/server does not know. It takes one number after --pool-cut. */
static bool p36x_pool_option(int *i, int argc, char **argv, const char *arg) {
    if (!strcmp(arg, "--pool-cut") && *i + 1 < argc && strchr(argv[*i + 1], ',')) g_pool_cuts = need_arg(i, argc, argv, arg);
    else if (!strcmp(arg, "--ple-file")) p36_engine_ple_file(need_arg(i, argc, argv, arg));
    else return false;
    return true;
}
/* 6 and 42 are the cuts of Inkling. Which model it is, and if the cut fits, is known when the file is open: p36_engine_open. */
static bool p36x_cut_waits_for_model(void) { return true; }

static void p36x_pool_options_done(server_config *c) {
    if (g_pool_cuts && !c->engine.pool_connect) { server_log(P36_LOG_DEFAULT, "p36-server: --pool-cut needs --pool-connect"); exit(2); }
    if (g_pool_cuts) c->engine.pool_cut = (uint32_t)atoi(g_pool_cuts);
    p36_pool_cuts(g_pool_cuts);
    p36_engine_kv_types_given(c->kv_k_explicit, c->kv_v_explicit);
}

/* The engine is open. True = it is the coordinator of this pool, and the scheduler is set up for it. */
static bool p36x_pool_starts(const server_config *cfg, p36_engine *engine) {
    if (cfg->engine.qpool_addr || !p36_pool_decode_supported(engine)) return false;   /* --qpool is another pool */
    server_qpool_init_globals();
    if (!getenv("P36_SERVER_CONT_PREFILL_CHUNK")) g_cont_chunk = p36_engine_stage_rows(engine);   /* one step of the pool per slice */
    return true;
}

static bool p36x_pool_runs(const server *s) { return s->qpool && p36_pool_decode_supported(s->engine) && !p36_pool_head_remote(s->engine); }

/* An answer takes no mark: the ones of the prompt are worth more, see p36x_sync_marked. */
static bool p36x_no_mark(const server *s, const char *ctx_tag) {
    return p36x_pool_runs(s) && (!strcmp(ctx_tag, "midgen") || !strcmp(ctx_tag, "tool"));
}

/* turn: where the last question of the user begins. end: behind the last question or result of a tool, in front of the opening of the
 * answer. The template of this model makes results of tools a message of the user that begins with <tool_response>. 0 = not found. */
static void p36x_last_turn(const p36_tokens *t, int start, int user, int result, int end, int *turn, int *turn_end) {
    *turn = *turn_end = 0;
    for (int i = t->len - 4; i >= 0; i--) {
        if (t->v[i] != start || t->v[i + 1] != user) continue;
        for (int k = i; k < t->len && !*turn_end; k++) if (t->v[k] == end) *turn_end = k + 1;
        if (t->v[i + 3] == result) continue;
        *turn = i;
        return;
    }
}

/* Read the prompt from cur_pos on, with two marks on the way. The next prompt goes back to the one
 * - in front of the opening of the answer, when it leaves out the reasoning. With thinking on, the prompt ends with <think> and a line
 *   break, and "\n\n" is another token.
 * - in front of the last question, when that one was changed. Is less than one step missing there, the mark goes to cur_pos. */
static int p36x_sync_marked(server *s, server_slot *slot, const p36_tokens *prompt, int cur_pos, char *err, size_t errlen) {
    int turn = 0, end = 0;
    p36_tokens ids = {0};
    p36_tokenize_rendered_chat(s->engine, "<|im_start|>user\n<tool_response><|im_end|>", &ids);
    if (ids.len == 5) p36x_last_turn(prompt, ids.v[0], ids.v[1], ids.v[3], ids.v[4], &turn, &end);
    p36_tokens_free(&ids);
    p36_pool_turn(slot->session, turn);
    const int stops[2] = {turn >= cur_pos && turn - cur_pos < (int)p36_engine_prefill_chunk(s->engine) ? cur_pos : turn, end ? end : prompt->len};
    for (int k = 0; k < 2; k++) {
        if (stops[k] < cur_pos || stops[k] == 0) continue;
        const int rc = stops[k] == cur_pos ? 0 : server_sync_span_with_periodic_marks(s, slot, prompt, cur_pos, stops[k], true, err, errlen);
        if (rc) return rc;
        server_mark_session(s, slot, false, "text");
        cur_pos = stops[k];
    }
    return cur_pos == prompt->len ? 0 : server_sync_span_with_periodic_marks(s, slot, prompt, cur_pos, prompt->len, true, err, errlen);
}

#ifdef P36_SERVER_TEST
static bool p36x_last_turn_works(void) {
    enum { START = 1, USER, NL, END, RESULT, SYS, ASST, X };
    int t[] = {START, SYS, NL, X, END, NL, START, USER, NL, X, END, NL, START, ASST, NL, X, END, NL,
               START, USER, NL, RESULT, X, END, NL, START, SYS, NL, X, END, NL, START, ASST, NL, X, NL};
    /* tokens of the prompt, turn, end: an open answer, a closed one, the result of a tool, a reminder behind it, no question */
    static const int want[][3] = {{15, 6, 11}, {18, 6, 11}, {28, 6, 24}, {36, 6, 24}, {6, 0, 0}, {1, 0, 0}, {0, 0, 0}};
    for (size_t k = 0; k < sizeof(want) / sizeof(want[0]); k++) {
        int turn, end;
        p36x_last_turn(&(p36_tokens){.v = t, .len = want[k][0]}, START, USER, RESULT, END, &turn, &end);
        if (turn != want[k][1] || end != want[k][2]) return false;
    }
    return true;
}
#endif

/* Before a request: back to the last mark in front of the place where the prompt leaves the session. Returns the tokens that stay,
 * 0 = none. */
static int p36x_checkpoint_rollback(server *s, server_slot *slot, const request *r, int live, int common, int prompt_len) {
    if (!r->qwen4 || r->cache_prompt_off || common <= 0 || common >= live) return 0;
    const int keep = p36_session_reusable_prefix(slot->session, common, prompt_len);
    if (keep <= 0 || !server_prefill_enter(s, slot)) return 0;
    const int pos = p36_pool_rewind(slot->session, keep);
    server_prefill_leave(s);
    if (pos <= 0) return 0;
    if (slot->continued_last_store_tokens > pos) slot->continued_last_store_tokens = pos;
    server_log(P36_LOG_KVCACHE, "pool: back to the mark at %d (live=%d common=%d)", pos, live, common);
    return pos;
}

/* The boards for /qpool and /props. */
static bool p36x_stages_json(buf *b, const server *s, const p36_pool_status *ps) {
    if (!p36x_pool_runs(s)) return false;
    buf_printf(b, "[{\"id\":0,\"role\":\"coordinator\",\"addr\":\"local\",\"layers\":[0,%u],\"head\":true}", ps->cuts[0]);
    const char *host; int port; uint32_t first, end;
    for (int k = 0; p36_pool_worker(s->engine, k, &host, &port, &first, &end); k++) {
        char addr[128];
        snprintf(addr, sizeof(addr), "%s:%d", host, port);
        buf_printf(b, ",{\"id\":%d,\"role\":\"worker\",\"addr\":", k + 1);
        json_escape(b, addr);
        buf_printf(b, ",\"layers\":[%u,%u],\"head\":false}", first, end);
    }
    buf_putc(b, ']');
    return true;
}
