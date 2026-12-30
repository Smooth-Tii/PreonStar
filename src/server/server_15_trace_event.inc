static void trace_event(server *s, uint64_t id, const char *fmt, ...) {
    if (!s->trace || !id) return;
    trace_lock(s);
    const bool console = s->trace == stderr;
    if (console) {
        log_timestamp_locked();
        fprintf(stderr, "trace %llu: ", (unsigned long long)id);
    } else {
        fputs("\n\n--- trace: ", s->trace);
    }
    va_list ap;
    va_start(ap, fmt);
    vfprintf(s->trace, fmt, ap);
    va_end(ap);
    fputs(console ? "\n" : " ---\n\n", s->trace);
    fflush(s->trace);
    trace_unlock(s);
}

static void trace_finish(
        server *s,
        uint64_t id,
        const request *r,
        const char *final_finish,
        int completion,
        bool saw_tool_start,
        bool saw_tool_end,
        const char *parsed_content,
        const char *parsed_reasoning,
        const tool_calls *parsed_calls,
        double elapsed) {
    if (!s->trace || !id) return;

    trace_lock(s);
    fprintf(s->trace,
            "\n\n--- parsed message ---\nfinish: %s\ngenerated_tokens: %d\nqwen_tool_start: %d\nqwen_tool_end: %d\nelapsed_sec: %.3f\n",
            final_finish,
            completion,
            saw_tool_start ? 1 : 0,
            saw_tool_end ? 1 : 0,
            elapsed);
    if (r->kind == REQ_CHAT) {
        if (parsed_reasoning && parsed_reasoning[0]) {
            fputs("\nreasoning:\n", s->trace);
            fputs(parsed_reasoning, s->trace);
            fputc('\n', s->trace);
        }
        if (parsed_content && parsed_content[0]) {
            fputs("\ncontent:\n", s->trace);
            fputs(parsed_content, s->trace);
            fputc('\n', s->trace);
        }
        for (int i = 0; i < parsed_calls->len; i++) {
            const tool_call *tc = &parsed_calls->v[i];
            fprintf(s->trace, "\ntool_call[%d]:\nid: %s\nname: %s\narguments:\n%s\n",
                    i,
                    tc->id ? tc->id : "",
                    tc->name ? tc->name : "",
                    tc->arguments ? tc->arguments : "");
        }
    }
    fprintf(s->trace, "\n===== end request %llu =====\n", (unsigned long long)id);
    fflush(s->trace);
    trace_unlock(s);
}

typedef struct {
    server *srv;
    server_slot *slot;
    req_kind kind;
    int prompt_tokens;
    int cached_tokens;
    char tag[24];
    double t0;
    double last_t;
    int last_current;
    bool seen;
    bool stream_progress;
    bool sse_failed;
    int sse_fd;
    const request *req;
    const char *id;
} server_prefill_progress;

/* "912", "20.2K": token counts a person reads at a glance. */
static const char *log_tok(char *buf, size_t len, int n) {
    if (n < 10000) snprintf(buf, len, "%d", n);
    else snprintf(buf, len, "%.1fK", (double)n / 1000.0);
    return buf;
}

/* First of the two lines every request gets: what came in. */
static void log_request_start(const char *tag, const request *r, int prompt_tokens, int cached) {
    char a[16], b[16], c[16], extra[256] = "";
    size_t used = 0;
#define EXTRA(...) do { \
    int n_ = snprintf(extra + used, used < sizeof(extra) ? sizeof(extra) - used : 0, __VA_ARGS__); \
    if (n_ > 0) used += (size_t)n_; \
} while (0)
    if (r->image_count) EXTRA(", %zu img%s", r->image_count, r->image_count == 1 ? "" : "s");
    if (r->has_tools) EXTRA(", tools");
    if (p36_think_mode_enabled(r->think_mode)) EXTRA(", think=%s", p36_think_mode_name(r->think_mode));
    if (g_log_level >= 2)
        EXTRA(" | model=%s stream=%d max=%d temp=%.2f top_k=%d top_p=%.2f min_p=%.2f seed=%llu",
              r->model ? r->model : "-", r->stream ? 1 : 0, r->max_tokens, r->temperature,
              r->top_k, r->top_p, r->min_p, (unsigned long long)r->seed);
#undef EXTRA
    server_log(P36_LOG_PREFILL, "%s ← %s %s ctx, +%s new (%s cached)%s",
               tag, r->kind == REQ_CHAT ? "chat" : "completion",
               log_tok(a, sizeof(a), prompt_tokens),
               log_tok(b, sizeof(b), prompt_tokens - cached),
               log_tok(c, sizeof(c), cached), extra);
}

/* Second line: how it ended and where the time went.  Times are request
 * totals, which are exact (per-chunk progress times are submit times). */
static void log_request_done(const char *tag, const char *finish, const char *err,
                             const tool_calls *calls, int new_tokens, double prefill_s,
                             int completion, int thinking_tokens, double decode_s,
                             double total_s, uint32_t spec_cycles, uint32_t spec_drafted,
                             uint32_t spec_accepted, bool spec_hole) {
    const bool failed = !strcmp(finish, "error");
    buf what = {0};
    buf_puts(&what, finish);
    if (calls && calls->len) {
        buf_puts(&what, ": ");
        for (int i = 0; i < calls->len; i++) {
            if (i) buf_putc(&what, ',');
            buf_puts(&what, calls->v[i].name ? calls->v[i].name : "?");
        }
    }
    if (failed && err && err[0]) buf_printf(&what, " \"%s\"", err);
    char think[48] = "";
    if (thinking_tokens > 0) snprintf(think, sizeof(think), ", %d thinking", thinking_tokens);
    char mtp[64] = "";
    if (spec_cycles > 0) {
        const double pct = spec_drafted > 0
            ? 100.0 * (double)spec_accepted / (double)spec_drafted
            : 0.0;
        snprintf(mtp, sizeof(mtp), " | mtp %.1f%% (%u/%u, %u cyc%s)",
                 pct, spec_accepted, spec_drafted, spec_cycles,
                 spec_hole ? ", hole" : "");
    } else if (spec_hole) {
        snprintf(mtp, sizeof(mtp), " | mtp off (hole)");
    }
    server_log(failed ? P36_LOG_ERROR : P36_LOG_OK,
               "%s %s %s | prefill %d tok %.2fs (%.0f t/s) | gen %d tok %.2fs (%.1f t/s%s)%s | %.2fs",
               tag, failed ? "✗" : "→", what.ptr ? what.ptr : finish,
               new_tokens, prefill_s, prefill_s > 0.0 ? new_tokens / prefill_s : 0.0,
               completion, decode_s, decode_s > 0.0 ? completion / decode_s : 0.0, think,
               mtp, total_s);
    buf_free(&what);
}

/* --debug: one line per generated token. */
static void log_debug_token(const char *tag, int n, int token, const char *piece,
                            size_t len, double dt_ms, const char *phase) {
    flockfile(stderr);
    log_status_clear_locked();
    log_timestamp_locked();
    fprintf(stderr, "%s tok %d id=%d +%.1fms %s ", tag, n, token, dt_ms, phase);
    trace_write_escaped_bytes(stderr, piece, len);
    fputc('\n', stderr);
    funlockfile(stderr);
}

static double server_decode_elapsed_excluding_rewind(double decode_t0,
                                                   double now,
                                                   double rewind_s) {
    double elapsed = (now - decode_t0) - (rewind_s > 0.0 ? rewind_s : 0.0);
    return elapsed > 0.0 ? elapsed : 0.0;
}

/* Decode progress.  -v: a line every 50 tokens; default: the TTY status row.
 * The phase says what the model is writing, in words a reader knows. */
static void log_decode_progress(const char *tag, int completion,
                                bool thinking, bool in_tool_call,
                                double decode_t0, double rewind_s,
                                double *last_t, int *last_completion) {
    const double effective_now = now_sec() - (rewind_s > 0.0 ? rewind_s : 0.0);
    const double elapsed = effective_now > decode_t0 ? effective_now - decode_t0 : 0.0;
    const double interval_s = effective_now > *last_t ? effective_now - *last_t : 0.0;
    const int interval_tokens = completion - *last_completion;
    const double chunk_tps = interval_s > 0.0 ? (double)interval_tokens / interval_s : 0.0;
    const double avg_tps = elapsed > 0.0 ? (double)completion / elapsed : 0.0;
    const char *phase = in_tool_call ? "tool call" : thinking ? "thinking" : "text";
    if (g_log_level >= 1)
        server_log(P36_LOG_GENERATION, "%s gen %d tok (%s) %.1f t/s, last %d at %.1f t/s, %.1fs",
                   tag, completion, phase, avg_tps, interval_tokens, chunk_tps, elapsed);
    else
        server_status("%s gen %d tok (%s) %.1f t/s %.1fs", tag, completion, phase, avg_tps, elapsed);
    *last_t = effective_now;
    *last_completion = completion;
}

typedef struct {
    bool inside;
    char tail[8]; /* Long enough for "</think>". */
    int tail_len;
} thinking_state;

static bool thinking_tail_ends_with(const thinking_state *st, const char *s) {
    int n = (int)strlen(s);
    return st->tail_len >= n && !memcmp(st->tail + st->tail_len - n, s, (size_t)n);
}

static void thinking_state_feed(thinking_state *st, const char *p, size_t len) {
    if (!st || !p) return;
    for (size_t i = 0; i < len; i++) {
        if (st->tail_len == (int)sizeof(st->tail)) {
            memmove(st->tail, st->tail + 1, sizeof(st->tail) - 1);
            st->tail_len--;
        }
        st->tail[st->tail_len++] = p[i];
        if (thinking_tail_ends_with(st, "<think>")) st->inside = true;
        else if (thinking_tail_ends_with(st, "</think>")) st->inside = false;
    }
}

static thinking_state thinking_state_from_prompt(const request *r) {
    thinking_state st = {0};
    if (r && (r->inkling2 || r->muse) && r->kind == REQ_CHAT) {
        st.inside = p36_think_mode_enabled(r->think_mode);
        return st;
    }
    if (r && r->prompt_text) {
        thinking_state_feed(&st, r->prompt_text, strlen(r->prompt_text));
    } else if (r && p36_think_mode_enabled(r->think_mode)) {
        st.inside = true;
    }
    return st;
}

static bool complete_tool_call_inside_thinking(const char *text, size_t len,
                                               size_t *scan_from) {
    if (!text || !scan_from) return false;
    if (*scan_from > len) *scan_from = len;
    const char *start = find_any_tool_start(text + *scan_from);
    if (!start) {
        const size_t hold = 80;
        *scan_from = len > hold ? len - hold : 0;
        return false;
    }
    *scan_from = (size_t)(start - text);
    return complete_tool_text(start);
}

static int server_eval_token(server *s, server_slot *slot, int token,
                             char *err, size_t errlen);

static bool should_canonicalize_thinking_checkpoint(const request *r,
                                                    const thinking_state *thinking,
                                                    const char *finish) {
    if (!r || r->kind != REQ_CHAT || r->inkling2 || r->muse) return false;
    if (!r->kat_coder && !p36_think_mode_enabled(r->think_mode)) {
        /* When history keeps the empty think block, the live graph already
         * matches what the next turn will render.  Canonicalizing would strip
         * that block and re-prefill the whole context for nothing. */
        if (r->preserve_thinking) return false;
        return !finish || (!strcmp(finish, "stop") &&
                           (!thinking || !thinking->inside));
    }
    if (r->has_tools && !r->kat_coder) return false;
    if (r->prompt_preserves_reasoning) return false;
    if (!p36_think_mode_enabled(r->think_mode)) return false;
    if (finish && (!strcmp(finish, "error") || !strcmp(finish, "length") ||
                   !strcmp(finish, "action_budget") || !strcmp(finish, "repetition"))) return false;
    if (thinking && thinking->inside) return false;
    return true;
}

/* ---- --qpool scheduler (ported from an earlier pool server) ----
 * Everything below is reached only when `s->qpool` is set. The globals stay false on every other path, so a server
 * without --qpool takes the old branch at each use. */

/* P36_SERVER_CONTINUOUS (qpool only, default ON there, =0 is refused at startup, see server_qpool_check): decode tokens
 * are always pending, so a prefill no longer waits for decode_pending == 0; the decode worker stops submitting and
 * drains for it instead. */
static bool g_server_continuous = false;
/* P36_SERVER_CONT_INTERLEAVE (with continuous decode, default ON, =0 off): prefill in slices that end on multiples of
 * P36_SERVER_CONT_PREFILL_CHUNK tokens (default 1024, server_il_next_target) while streams decode; after each slice the
 * decode worker owes a TURN (g_cont_turn): it finishes the replies that have arrived, lets those streams post their next
 * token, and submits them BEFORE the next slice. The steps travel ahead of the next slice in the stage FIFOs, so S1
 * computes the slice while the other stages run the steps. */
static bool g_cont_interleave = false;
static int g_cont_turn = 0;   /* model_mu: 1 = the decode worker owes a turn before the next prefill slice */
static int g_cont_chunk = 1024;   /* P36_SERVER_CONT_PREFILL_CHUNK; slices sit on multiples of it (server_il_next_target) */

/* A 0/1 switch with a path-dependent default: unset or empty -> dflt, "1..." -> on, anything else ("0") -> off. */
static bool server_switch_on(const char *v, bool dflt) {
    return v && v[0] ? v[0] == '1' : dflt;
}

/* P36_SERVER_CONT_FINAL: tokens of the final slice, the one that needs logits and so drains the pool pipeline. Unset or
 * empty = 64, N > 0 = N, "0" = no split (the final slice is the whole remainder, G-B reference gate). Anything else = 64. */
static int server_cont_final_tokens(void) {
    const char *v = getenv("P36_SERVER_CONT_FINAL");
    if (!v || !v[0]) return 64;
    char *end = NULL;
    long n = strtol(v, &end, 10);
    if (end == v || *end != '\0' || n < 0 || n > 1000000) return 64;
    return (int)n;
}

static bool server_il_active(const server *s) { return s && s->qpool && g_cont_interleave; }

/* --qpool: continuous decode is the only path (the batched eval call never reaches a pool session), and
 * interleaved prefill is on unless P36_SERVER_CONT_INTERLEAVE=0. server_qpool_check refused P36_SERVER_CONTINUOUS=0.
 * Called once from main before any thread starts, never on a server without --qpool. */
static void server_qpool_init_globals(void) {
    g_server_continuous = true;
    g_cont_interleave = server_switch_on(getenv("P36_SERVER_CONT_INTERLEAVE"), true);
    g_cont_chunk = 1024;
    const char *ck = getenv("P36_SERVER_CONT_PREFILL_CHUNK");
    if (ck && atoi(ck) > 0) g_cont_chunk = atoi(ck);
}

static int server_next_prefill_slot_locked(const server *s) {
    if (!s || s->slot_count <= 0) return -1;
    for (int n = 1; n <= s->slot_count; n++) {
        int id = (s->last_prefill_slot + n) % s->slot_count;
        if (s->slots[id].prefill_waiting) return id;
    }
    return -1;
}

static bool server_prefill_enter(server *s, server_slot *slot) {
    if (!s || !slot) return false;
    if (!s->batched_mode) {
        pthread_mutex_lock(&s->inference_mu);
        return true;
    }
    pthread_mutex_lock(&s->model_mu);
    slot->prefill_waiting = true;
    pthread_cond_broadcast(&s->model_cv);
    while (!g_stop_requested &&
           (s->model_busy || (s->decode_pending > 0 && !(s->qpool && g_server_continuous)) ||
            (server_il_active(s) && g_cont_turn) ||
            server_next_prefill_slot_locked(s) != slot->id)) {
        pthread_cond_wait(&s->model_cv, &s->model_mu);
    }
    if (g_stop_requested) {
        slot->prefill_waiting = false;
        pthread_mutex_unlock(&s->model_mu);
        return false;
    }
    slot->prefill_waiting = false;
    s->last_prefill_slot = slot->id;
    s->model_busy = true;
    pthread_mutex_unlock(&s->model_mu);
    pthread_mutex_lock(&s->inference_mu);
    return true;
}

static void server_prefill_leave(server *s) {
    pthread_mutex_unlock(&s->inference_mu);
    if (!s->batched_mode) return;
    pthread_mutex_lock(&s->model_mu);
    s->model_busy = false;
    if (server_il_active(s)) g_cont_turn = 1;   /* the decode worker steps every stream before the next slice */
    pthread_cond_broadcast(&s->model_cv);
    pthread_mutex_unlock(&s->model_mu);
}

static int server_prefill_quantum_default(bool generation_active) {
    int quantum = generation_active ? 128 : 2048;
    const char *env = getenv(generation_active
            ? "P36_SERVER_MIXED_PREFILL_QUANTUM"
            : "P36_SERVER_PREFILL_QUANTUM");
    if (env && env[0]) {
        char *end = NULL;
        long v = strtol(env, &end, 10);
        if (end != env && *end == '\0' && v > 0 && v <= INT_MAX) quantum = (int)v;
    }
    return quantum;
}

/* Interleaved prefill slicing rule, a function of the prompt only, so the text is
 * the same run to run: slices end on multiples of `chunk` counted from position 0 (1024 = the prefill GEMM chunk, so
 * the rows match the unsliced path); the slice that needs logits is the last `fin` tokens (64), split off so the model is
 * held only briefly; a remainder of at most `fold` rows (16) before it is not sent alone but folded into the final slice
 * (a 2-row slice cost a full pass through every stage). fin = 0 splits nothing off.
 * Returns the end of the next slice. */
static int server_il_next_target(int done, int len, int chunk, int fin, int fold) {
    if (chunk <= 0) chunk = 1024;
    if (done >= len) return len;
    long next = ((long)done / chunk + 1) * chunk;
    if (next < len) return (int)next;
    const int rem = len - done;
    if (fin > 0 && rem > fin && rem - fin > fold) return len - fin;
    return len;
}

static int server_prefill_quantum_for(const server *s, bool generation_active) {
    /* Interleaved prefill slices EVERY prompt at the interleave chunk, idle or not. Slicing that followed
     * generation_active depended on request timing (is another stream decoding when this slice is chosen?), and slices
     * that are not multiples of 1024 change the prefill numerics: the same prompt gave different text from
     * run to run. Now the slicing, and so the text, depends only on the prompt. */
    if (server_il_active(s)) return g_cont_chunk;
    if (generation_active && s && s->mixed_prefill_quantum > 0)
        return s->mixed_prefill_quantum;
    return server_prefill_quantum_default(generation_active);
}

static int server_prefill_quantum(server *s) {
    pthread_mutex_lock(&s->model_mu);
    bool generation_active = s->active_generations > 0;
    pthread_mutex_unlock(&s->model_mu);
    return server_prefill_quantum_for(s, generation_active);
}

static int server_session_sync(server *s, server_slot *slot,
                               const p36_tokens *prompt,
                               char *err, size_t errlen) {
    if (!s || !slot || !prompt) return 1;
    if (!s->batched_mode) {
        if (!server_prefill_enter(s, slot)) return P36_SESSION_SYNC_INTERRUPTED;
        int rc = p36_session_sync(slot->session, prompt, err, errlen);
        telemetry_note_decode(s, 1);
        server_prefill_leave(s);
        return rc;
    }

    pthread_mutex_lock(&s->inference_mu);
    int live = p36_session_pos(slot->session);
    int common = p36_session_common_prefix(slot->session, prompt);
    pthread_mutex_unlock(&s->inference_mu);
    int done = common == live && prompt->len >= live ? live : 0;
    if (s->qpool && done == 0 && live > 0 && common > 0) {
        /* --qpool: the prompt leaves the slot's tokens. Roll every stage back to a snapshot inside the common
         * prefix first, with the whole prompt in view (the slices below see only their own prefix of it). */
        if (!server_prefill_enter(s, slot)) return P36_SESSION_SYNC_INTERRUPTED;
        const int at = p36_pool_rewind(slot->session, common < prompt->len ? common : prompt->len - 1);
        server_prefill_leave(s);
        if (at > 0) done = at;
    }
    bool called = false;
    while (!g_stop_requested && (!called || done < prompt->len)) {
        int target = done + server_prefill_quantum(s);
        if (target > prompt->len || target < done) target = prompt->len;
        if (server_il_active(s)) {
            target = server_il_next_target(done, prompt->len, g_cont_chunk, server_cont_final_tokens(), 16);
            /* Interleaved prefill (continuous decode): the slice that needs logits drains the whole pool pipeline while
             * it holds the model, so it must be short and start on a settled pipeline. Split it off
             * (P36_SERVER_CONT_FINAL tokens, default 64, 0 = no split), and before it wait, WITHOUT the model, until no
             * prefill chunk is in flight. */
            if (target == prompt->len) {
                /* The settle only protects decoding streams from a long model hold; with none it only breaks the
                 * overlap of the last chunks (measured on a lone 4k prefill: -15.2% -> -6.5%). It never
                 * changes the slicing, so the text does not depend on it. */
                pthread_mutex_lock(&s->model_mu);
                const bool decoding = s->active_generations > 0;
                pthread_mutex_unlock(&s->model_mu);
                if (decoding) {
                    for (int k = 0; k < 30000 && !g_stop_requested; k++) {   /* at most ~60 s, then go ahead anyway */
                        int left = p36_pool_prefill_settle(s->engine);
                        if (left <= 0) break;
                        usleep(2000);
                    }
                }
            }
        }
        p36_tokens prefix = *prompt;
        prefix.len = target;
        if (!server_prefill_enter(s, slot)) return P36_SESSION_SYNC_INTERRUPTED;
        p36_session_set_prefill_more(slot->session, target < prompt->len);   /* pool: the logits of a slice that is not the last are not needed */
        p36_session_set_prefill_end(slot->session, prompt->len);             /* pool: one rollback snapshot per prompt, not per slice */
        int rc = p36_session_sync(slot->session, &prefix, err, errlen);
        p36_session_set_prefill_more(slot->session, false);
        p36_session_set_prefill_end(slot->session, 0);
        telemetry_note_decode(s, 1);
        if (rc == 0) done = p36_session_pos(slot->session);
        server_prefill_leave(s);
        called = true;
        if (rc != 0) return rc;
        if (done >= prompt->len) return 0;
        if (done < target) {
            if (err && errlen) snprintf(err, errlen, "prefill made no progress");
            return 1;
        }
    }
    return g_stop_requested ? P36_SESSION_SYNC_INTERRUPTED : 0;
}

static bool text_marks_enabled(const request *r, bool qpool) {
    return r->qwen4 && !qpool && !r->image_count && !r->cache_prompt_off;
}

static int text_mark_limit(const request *r, bool qpool, int live, int common) {
    return common > 0 && common < live && text_marks_enabled(r, qpool) ? common : 0;
}

P36X(static bool p36x_no_mark(const server *s, const char *ctx_tag);)
static void server_mark_session(server *s, server_slot *slot, bool pinned, const char *ctx_tag) {
    if (!s || !slot || !slot->session) return;
    P36X(if (p36x_no_mark(s, ctx_tag)) return;)
    if (!server_prefill_enter(s, slot)) return;
    const int mrc = p36_session_mark_pinned(slot->session, pinned);
    server_prefill_leave(s);
    if (mrc && g_log_level >= 2)
        server_log(P36_LOG_KVCACHE, "%s: mark skipped (rc=%d)", ctx_tag, mrc);
}

static int server_text_rollback(server *s, server_slot *slot, const request *r, int live, int common) {
    int limit = text_mark_limit(r, s->qpool, live, common);
    if (!limit) return 0;
    pthread_mutex_lock(&s->inference_mu);
    char rerr[160] = {0};
    int pos = p36_session_rollback_to_mark(slot->session, limit, rerr, sizeof(rerr));
    pthread_mutex_unlock(&s->inference_mu);
    if (pos <= 0) {
        if (g_log_level >= 2) server_log(P36_LOG_KVCACHE, "text: no usable mark (%s)", rerr);
        return 0;
    }
    if (slot->continued_last_store_tokens > pos) slot->continued_last_store_tokens = pos;
    server_log(P36_LOG_KVCACHE, "text: rolled back to the mark at %d (live=%d common=%d)", pos, live, common);
    return pos;
}

P36X(static bool p36x_pool_runs(const server *s);)
P36X(static int p36x_sync_marked(server *s, server_slot *slot, const p36_tokens *prompt, int cur_pos, char *err, size_t errlen);)
P36X(static int p36x_checkpoint_rollback(server *s, server_slot *slot, const request *r, int live, int common, int prompt_len);)

static int server_checkpoint_rollback(server *s, server_slot *slot, const request *r,
                                      int live, int common, int prompt_len) {
    if (!s || !slot || !r) return 0;
    P36X(if (p36x_pool_runs(s)) return p36x_checkpoint_rollback(s, slot, r, live, common, prompt_len);)
    if (!s->qpool) return server_text_rollback(s, slot, r, live, common);
    if (!r->qwen4 || r->image_count || r->cache_prompt_off || common <= 0 || common >= live || prompt_len <= 1)
        return 0;
    const int keep = common < prompt_len ? common : prompt_len - 1;
    if (keep <= 0 || !server_prefill_enter(s, slot)) return 0;
    const int pos = p36_pool_rewind(slot->session, keep);
    server_prefill_leave(s);
    if (pos <= 0) return 0;
    if (slot->continued_last_store_tokens > pos) slot->continued_last_store_tokens = pos;
    server_log(P36_LOG_KVCACHE, "qpool: rolled back to snapshot at %d (live=%d common=%d)",
               pos, live, common);
    return pos;
}

static int server_sync_span_with_periodic_marks(server *s, server_slot *slot, const p36_tokens *prompt,
                                                int start_pos, int end_pos, bool allow_marks,
                                                char *err, size_t errlen) {
    if (allow_marks && end_pos - start_pos > 8192) {
        int cur = start_pos;
        while (end_pos - cur > 8192) {
            int next_pos = ((cur / 8192) + 1) * 8192;
            if (next_pos - cur < 4096) next_pos += 8192;
            if (next_pos >= end_pos - 1024) break;
            p36_tokens mid = *prompt;
            mid.len = next_pos;
            int rc = server_session_sync(s, slot, &mid, err, errlen);
            if (rc) return rc;
            server_mark_session(s, slot, false, "prefill");
            cur = next_pos;
        }
    }
    p36_tokens target = *prompt;
    target.len = end_pos;
    return server_session_sync(s, slot, &target, err, errlen);
}

/* Keep the normal scheduler and cancellation checks on both sides of the pinned system+tools mark,
 * periodic long-prefill marks, and the prompt-end mark. */
static int server_session_sync_marked_ex(server *s, server_slot *slot, const p36_tokens *prompt,
                                         int sys_mark, int mark, bool allow_marks,
                                         char *err, size_t errlen) {
    pthread_mutex_lock(&s->inference_mu);
    int cur_pos = p36_session_pos(slot->session);
    int common = p36_session_common_prefix(slot->session, prompt);
    pthread_mutex_unlock(&s->inference_mu);
    if (common < cur_pos) cur_pos = 0;

    if (allow_marks && sys_mark >= 256 && sys_mark < prompt->len) {
        if (sys_mark > cur_pos) {
            p36_tokens sys_prefix = *prompt;
            sys_prefix.len = sys_mark;
            int rc = server_session_sync(s, slot, &sys_prefix, err, errlen);
            if (rc) return rc;
            cur_pos = sys_mark;
        }
        if (cur_pos == sys_mark)
            server_mark_session(s, slot, true, "system");
    }

    P36X(if (allow_marks && p36x_pool_runs(s)) return p36x_sync_marked(s, slot, prompt, cur_pos, err, errlen);)
    if (mark > 0 && mark <= prompt->len) {
        int rc = server_sync_span_with_periodic_marks(s, slot, prompt, cur_pos, mark,
                                                      allow_marks, err, errlen);
        if (rc) return rc;
        server_mark_session(s, slot, false, "text");
        if (mark == prompt->len) return 0;
        cur_pos = mark;
    }
    return server_sync_span_with_periodic_marks(s, slot, prompt, cur_pos, prompt->len,
                                                allow_marks, err, errlen);
}

/* Yield between text chunks, but never cut a visual token block in half. */
static int server_session_sync_multimodal(server *s, server_slot *slot,
                                          const p36_tokens *prompt,
                                          const p36_vision_span *images, size_t count,
                                          char *err, size_t errlen) {
    if (!count) return server_session_sync(s, slot, prompt, err, errlen);
    pthread_mutex_lock(&s->inference_mu);
    int live = p36_session_pos(slot->session);
    int common = p36_session_common_prefix(slot->session, prompt);
    int done = common == live && prompt->len >= live &&
               p36_session_vision_prefix_matches(slot->session, images, count) ? live : 0;
    /* Recurrent state cannot rewind, so a prompt that leaves the live tokens
     * (a sampled tool reply re-tokenized with another split) used to replay the
     * whole conversation from token 0.  Every vision sync below ends with a mark
     * (Qwen4): roll back to it when the prompt still shares it, and prefill only
     * the rest.  The image check runs after the rollback, because a new image
     * may start below the old live end but above the mark. */
    int rolled_back = 0;
    /* A pool rollback brings no logits back: mark one token before the prompt end, so a repeated prompt can use it. */
    const int mark_at = s->qpool ? prompt->len - 1 : prompt->len;
    if (live > 0 && done == 0 && common > 0) {
        char rerr[160] = {0};
        int pos = p36_session_rollback_to_mark(slot->session, common < mark_at ? common : mark_at, rerr, sizeof(rerr));
        if (pos > 0 && p36_session_vision_prefix_matches(slot->session, images, count))
            done = rolled_back = pos;
        else if (g_log_level >= 2)
            server_log(P36_LOG_KVCACHE, "vision: no usable mark (%s)", pos > 0 ? "images differ" : rerr);
    }
    pthread_mutex_unlock(&s->inference_mu);
    if (rolled_back)
        server_log(P36_LOG_KVCACHE,
                   "vision: rolled back to the mark at %d (live=%d common=%d); prefilling %d of %d tokens",
                   rolled_back, live, common, prompt->len - rolled_back, prompt->len);
    /* Recurrent state cannot rewind: this replays the whole context.  Say so,
     * or a long rebuild after a tool call looks like a frozen server. */
    /* Only a rebuild that throws away a mostly shared prefix is news; a new
     * conversation replacing an unrelated one is an ordinary cold prefill. */
    slot->vision_reused = done;
    const bool rebuild = live > 0 && done == 0 && common * 2 >= prompt->len;
    const double rebuild_t0 = now_sec();
    if (rebuild)
        server_log(P36_LOG_WARNING,
                   "WARN vision: live KV shares %d of %d prompt tokens but cannot be reused (live=%d); "
                   "re-prefilling all %d from 0",
                   common, prompt->len, live, prompt->len);
    else if (live > 0 && done == 0 && g_log_level >= 1)
        server_log(P36_LOG_KVCACHE, "vision: new prompt (shares %d of %d tokens with live=%d); prefilling from 0",
                   common, prompt->len, live);
    bool called = false;
    while (!g_stop_requested && (!called || done < prompt->len)) {
        int quantum = s->batched_mode ? server_prefill_quantum(s) : prompt->len;
        int target = done > prompt->len - quantum ? prompt->len : done + quantum;
        if (done < mark_at && target > mark_at) target = mark_at;
        for (size_t i = 0; i < count; i++) {
            int start = (int)images[i].token_start - 1;
            int end = (int)(images[i].token_start + images[i].embedding.token_count + 1);
            if (target > start && target < end) target = end;
        }
        size_t n = 0;
        while (n < count && (uint64_t)images[n].token_start +
               images[n].embedding.token_count < (uint64_t)target) n++;
        p36_tokens prefix = *prompt;
        prefix.len = target;
        if (!server_prefill_enter(s, slot)) return P36_SESSION_SYNC_INTERRUPTED;
        int rc = n ? p36_session_sync_vision(slot->session, &prefix, images, n, err, errlen) :
                     p36_session_sync(slot->session, &prefix, err, errlen);
        if (!rc) done = p36_session_pos(slot->session);
        server_prefill_leave(s);
        called = true;
        if (rc) return rc;
        if (done < target) {
            if (err && errlen) snprintf(err, errlen, "multimodal prefill made no progress");
            return 1;
        }
        /* The mark for the rollback above.  A GPU copy of the recurrent
         * state recorded into the command stream; other engines refuse it cheaply. */
        if (done == mark_at) {
            char merr[160] = {0};
            pthread_mutex_lock(&s->inference_mu);
            const int mrc = p36_session_mark(slot->session, merr, sizeof(merr));
            pthread_mutex_unlock(&s->inference_mu);
            if (mrc && g_log_level >= 2) server_log(P36_LOG_KVCACHE, "vision: mark skipped (%s)", merr);
        }
    }
    if (rebuild && !g_stop_requested)
        server_log(P36_LOG_WARNING, "WARN vision: rebuild done, %d tokens in %.1fs",
                   prompt->len, now_sec() - rebuild_t0);
    return g_stop_requested ? P36_SESSION_SYNC_INTERRUPTED : 0;
}

static void server_generation_enter(server *s) {
    if (!s || !s->batched_mode) return;
    pthread_mutex_lock(&s->model_mu);
    s->active_generations++;
    pthread_cond_broadcast(&s->model_cv);
    pthread_mutex_unlock(&s->model_mu);
}

static void server_generation_leave(server *s) {
    if (!s || !s->batched_mode) return;
    pthread_mutex_lock(&s->model_mu);
    if (s->active_generations > 0) s->active_generations--;
    pthread_cond_broadcast(&s->model_cv);
    pthread_mutex_unlock(&s->model_mu);
}

static int server_eval_token(server *s, server_slot *slot, int token,
                             char *err, size_t errlen) {
    if (!s || !slot) return 1;
    if (!s->batched_mode) {
        pthread_mutex_lock(&s->inference_mu);
        int rc = p36_session_eval(slot->session, token, err, errlen);
        telemetry_note_decode(s, 1);
        pthread_mutex_unlock(&s->inference_mu);
        return rc;
    }
    pthread_mutex_lock(&s->model_mu);
    if (slot->decode_pending || slot->decode_in_flight) {
        pthread_mutex_unlock(&s->model_mu);
        if (err && errlen) snprintf(err, errlen, "session already has a decode in flight");
        return 1;
    }
    slot->decode_token = token;
    slot->decode_rc = 1;
    slot->decode_err[0] = '\0';
    slot->decode_done = false;
    slot->decode_pending = true;
    s->decode_pending++;
    pthread_cond_broadcast(&s->model_cv);
    P36X(p36_pool_decode_wake(s->engine);)
    while ((!slot->decode_done && !g_stop_requested) || slot->decode_in_flight) {
        pthread_cond_wait(&s->model_cv, &s->model_mu);
    }
    if (!slot->decode_done && slot->decode_pending) {
        /* Woken by shutdown before the decode thread took the request: withdraw it. */
        slot->decode_pending = false;
        if (s->decode_pending > 0) s->decode_pending--;
    }
    int rc = slot->decode_done ? slot->decode_rc : 1;
    if (rc != 0 && err && errlen) {
        snprintf(err, errlen, "%s",
                 slot->decode_err[0] ? slot->decode_err : "decode interrupted");
    }
    slot->decode_done = false;
    pthread_mutex_unlock(&s->model_mu);
    return rc;
}

/* Head on the last stage (--qpool): evaluate the pending token and select the next one in ONE pool step, the last
 * stage samples. pend < 0: sample-only (the first token after the prefill). force_close: the server closes thinking
 * without looking at the logits (the sampler does not run, rng unchanged), so the pending token is evaluated plainly.
 * Returns the token, or -1 with err set. *rq carries the sampler settings, rng in and out. res_out (may be NULL) gets the
 * whole result (the JSON state after the token when rq->json; json_ok false on a forced close). */
static int server_remote_select(server *s, server_slot *slot, int pend, bool force_close, int close_id,
                                p36_remote_sample *rq, int *close_rank, p36_remote_sample_result *res_out,
                                char *err, size_t errlen) {
    p36_remote_sample_result res;
    memset(&res, 0, sizeof(res));
    if (res_out) memset(res_out, 0, sizeof(*res_out));
    *close_rank = 0;
    if (force_close) {
        if (pend >= 0 && server_eval_token(s, slot, pend, err, errlen) != 0) return -1;
        return close_id;
    }
    if (pend >= 0) {
        if (p36_pool_sample_arm(slot->session, rq, err, errlen) != 0) return -1;
        if (server_eval_token(s, slot, pend, err, errlen) != 0) { (void)p36_pool_sample_take(slot->session, &res); return -1; }
        if (p36_pool_sample_take(slot->session, &res) != 0) { snprintf(err, errlen, "the last stage returned no sample"); return -1; }
    } else {
        if (!s->batched_mode) pthread_mutex_lock(&s->inference_mu);
        int rc = p36_pool_sample_now(slot->session, rq, &res, err, errlen);
        if (!s->batched_mode) pthread_mutex_unlock(&s->inference_mu);
        if (rc != 0) return -1;
    }
    rq->rng = res.rng_after;
    *close_rank = res.close_rank;
    if (res_out) *res_out = res;
    return res.token;
}

/* MTP by load (rebase/mtp_by_load/DESIGN.md): active decode streams = generations past their prefill (batched mode
 * counts them in active_generations; a single-slot server has one). */
static int server_active_decode_streams(server *s) {
    if (!s->batched_mode) return 1;
    const int n = __atomic_load_n(&s->active_generations, __ATOMIC_RELAXED);
    return n < 1 ? 1 : n;
}

/* k for this iteration: the table at `streams`, or the forced schedule at `pos` when one is given (gate replay arm). */
static int server_mtp_load_k(const server *s, int streams, uint32_t pos, const p36_mtp_load_force *force) {
    const int k = p36_mtp_load_k(&s->qpool_mtp_load, streams);
    return force && force->n ? p36_mtp_load_force_k(force, pos, k) : k;
}

/* The request's forced schedule: P36_QPOOL_MTP_LOAD_FORCE (whole process), or the file named by
 * P36_QPOOL_MTP_LOAD_FORCE_FILE, read at each request start (the gate rewrites it before each replay request). */
static void server_mtp_load_force_for_request(const server *s, p36_mtp_load_force *out) {
    *out = s->qpool_mtp_force;
    const char *path = getenv("P36_QPOOL_MTP_LOAD_FORCE_FILE");
    if (!path || !path[0]) return;
    char buf[4096];
    FILE *fp = fopen(path, "r");
    if (!fp) { out->n = 0; return; }
    const size_t n = fread(buf, 1, sizeof(buf) - 1u, fp);
    fclose(fp);
    buf[n] = '\0';
    for (size_t i = n; i > 0 && (buf[i - 1] == '\n' || buf[i - 1] == '\r' || buf[i - 1] == ' '); i--) buf[i - 1] = '\0';
    if (p36_mtp_load_force_parse(buf, out) < 0) {
        server_log(P36_LOG_DEFAULT, "p36-server: %s: invalid MTP load schedule, ignored", path);
        out->n = 0;
    }
}

/* Pooled MTP, start of a stream of cycles (design section 2.2 step 1): sample the first token and draft from it on the
 * last stage, synchronously. 0 = ok, -2 = soft refusal (the caller decodes plain), -1 = failed with err set. */
static int server_spec_start(server *s, server_slot *slot, const p36_remote_sample *rq, uint32_t cap,
                             p36_pool_spec_result *out, char *err, size_t errlen) {
    if (!s->batched_mode) pthread_mutex_lock(&s->inference_mu);
    int rc = p36_pool_spec_start(slot->session, rq, cap, out, err, errlen);
    if (!s->batched_mode) pthread_mutex_unlock(&s->inference_mu);
    return rc;
}

/* Pooled MTP: the server replaced the token S_last drafted for; draft for the replacement instead, as a single
 * node does (it drafts for the token it evaluates). Same return codes as server_spec_start. */
static int server_spec_redraft(server *s, server_slot *slot, int token, const p36_remote_sample *rq, uint32_t cap,
                               p36_pool_spec_result *out, char *err, size_t errlen) {
    if (!s->batched_mode) pthread_mutex_lock(&s->inference_mu);
    int rc = p36_pool_spec_redraft(slot->session, token, rq, cap, out, err, errlen);
    if (!s->batched_mode) pthread_mutex_unlock(&s->inference_mu);
    return rc;
}

/* Pooled MTP, one cycle: verify rows [t0, d1..dk] go down the pipeline as ONE step.
 * Batched mode posts the step to the continuous decode worker like server_eval_token does (decode_ntok > 0 marks it a
 * spec cycle); a single slot runs it inline. *res is the finished cycle. 0 = ok, -2 = soft refusal, 1 = failed. */
static int server_spec_step(server *s, server_slot *slot, const int *verify, int n, const p36_remote_sample *rq,
                            uint32_t cap, p36_pool_spec_result *res, char *err, size_t errlen) {
    if (n < 1 || n > P36_POOL_SPEC_MAX_VERIFY) {
        if (err && errlen) snprintf(err, errlen, "spec cycle with %d rows", n);
        return 1;
    }
    if (!s->batched_mode) {
        pthread_mutex_lock(&s->inference_mu);
        int rc = p36_pool_spec_submit(slot->session, verify, n, rq, cap, err, errlen);
        if (rc == 0) {
            p36_session *rd = NULL;
            int w;
            do { w = p36_pool_decode_wait_next(s->engine, 10, &rd); } while (w == 0 && !g_stop_requested);
            if (w != 1 || rd != slot->session) {
                if (err && errlen) snprintf(err, errlen, "the pool returned no reply for the spec cycle");
                p36_session_invalidate(slot->session);
                rc = 1;
            } else if (p36_pool_decode_finish(slot->session, err, errlen) != 0) {
                p36_session_invalidate(slot->session);
                rc = 1;
            } else if (p36_pool_spec_take(slot->session, res) != 0) {
                if (err && errlen) snprintf(err, errlen, "the last stage returned no spec result");
                p36_session_invalidate(slot->session);
                rc = 1;
            }
        }
        telemetry_note_decode(s, 1);
        pthread_mutex_unlock(&s->inference_mu);
        return rc == 0 ? 0 : rc == -2 ? -2 : 1;
    }
    pthread_mutex_lock(&s->model_mu);
    if (slot->decode_pending || slot->decode_in_flight) {
        pthread_mutex_unlock(&s->model_mu);
        if (err && errlen) snprintf(err, errlen, "session already has a decode in flight");
        return 1;
    }
    slot->decode_ntok = n;
    memcpy(slot->decode_tokens, verify, (size_t)n * sizeof(int));
    slot->mtp_rq = *rq;
    slot->mtp_cap = cap;
    slot->decode_rc = 1;
    slot->decode_err[0] = '\0';
    slot->decode_done = false;
    slot->decode_pending = true;
    s->decode_pending++;
    pthread_cond_broadcast(&s->model_cv);
    while ((!slot->decode_done && !g_stop_requested) || slot->decode_in_flight) {
        pthread_cond_wait(&s->model_cv, &s->model_mu);
    }
    if (!slot->decode_done && slot->decode_pending) {
        /* Woken by shutdown before the decode thread took the request: withdraw it. */
        slot->decode_pending = false;
        if (s->decode_pending > 0) s->decode_pending--;
    }
    int rc = slot->decode_done ? slot->decode_rc : 1;
    if (rc == 0) *res = slot->spec_res;
    else if (err && errlen) snprintf(err, errlen, "%s", slot->decode_err[0] ? slot->decode_err : "decode interrupted");
    slot->decode_ntok = 0;
    slot->decode_done = false;
    pthread_mutex_unlock(&s->model_mu);
    return rc == 0 ? 0 : rc == -2 ? -2 : 1;
}

static long server_decode_coalesce_us(void) {
    long us = 2000;
    const char *env = getenv("P36_SERVER_DECODE_COALESCE_US");
    if (env && env[0]) {
        char *end = NULL;
        long v = strtol(env, &end, 10);
        if (end != env && *end == '\0' && v >= 0 && v <= 100000) us = v;
    }
    return us;
}

static void server_cancel_decode_waiters_locked(server *s) {
    if (!s) return;
    for (int i = 0; i < s->slot_count; i++) {
        server_slot *slot = &s->slots[i];
        if (!slot->decode_pending) continue;
        slot->decode_pending = false;
        slot->decode_done = true;
        slot->decode_rc = 1;
        snprintf(slot->decode_err, sizeof(slot->decode_err),
                 "decode cancelled");
        if (s->decode_pending > 0) s->decode_pending--;
    }
    pthread_cond_broadcast(&s->model_cv);
}

static void timespec_add_us(struct timespec *ts, long us) {
    if (!ts || us <= 0) return;
    ts->tv_nsec += (us % 1000000L) * 1000L;
    ts->tv_sec += us / 1000000L + ts->tv_nsec / 1000000000L;
    ts->tv_nsec %= 1000000000L;
}

/* Continuous decode (--qpool): no batch boundary. Each pending slot's token is submitted to the pool as soon as it is
 * posted; each reply is finished (local commit, head state) as soon as it arrives and only that slot is woken, so its
 * generator samples and posts the next token while the other streams are still on the workers. model_busy is held while
 * any step is in flight. A waiting prefill stops new submits; once the in-flight steps are finished, model_busy is
 * released for it. Entered with model_mu held, returns with it held.
 * A posted decode with decode_ntok > 0 is a pooled MTP cycle (server_spec_step): same path, other calls. */
static server_slot *server_slot_of_session(server *s, p36_session *ss) {
    for (int i = 0; i < s->slot_count; i++) if (s->slots[i].session == ss) return &s->slots[i];
    return NULL;
}

static void server_decode_done_locked(server_slot *slot, int rc, const char *err) {
    slot->decode_in_flight = false;
    slot->decode_rc = rc;
    if (rc != 0) snprintf(slot->decode_err, sizeof(slot->decode_err), "%.150s", err && err[0] ? err : "continuous decode failed");
    slot->decode_done = true;
}

/* Submit one posted step (plain token or spec cycle). Called with inference_mu held. A soft refusal (-2) leaves the
 * session valid: the generator decodes plain. Any other failure invalidates it, as the batch path does (the next request
 * restarts at position 0). */
static int server_cont_submit_slot(server_slot *slot, char *err, size_t errlen) {
    int rc = slot->decode_ntok > 0
        ? p36_pool_spec_submit(slot->session, slot->decode_tokens, slot->decode_ntok, &slot->mtp_rq, slot->mtp_cap, err, errlen)
        : p36_pool_decode_submit(slot->session, slot->decode_token, err, errlen);
    if (rc != 0 && rc != -2) p36_session_invalidate(slot->session);
    return rc;
}

/* Submit the posted steps (inference_mu held): pooled MTP cycles one by one, the plain tokens together through
 * p36_pool_decode_submit_many, which sends them in groups (pool batch) or one by one. A
 * failure other than a soft refusal invalidates the session. Returns the number submitted. */
static int server_cont_submit_all(server *s, server_slot **sub, int ns, int *rcs, char (*errs)[96]) {
    p36_session *ps[64];
    int pt[64], pi[64], np = 0, okn = 0;
    for (int i = 0; i < ns && i < 64; i++) {
        errs[i][0] = 0;
        rcs[i] = 1;
        if (sub[i]->decode_ntok > 0) {
            rcs[i] = server_cont_submit_slot(sub[i], errs[i], sizeof(errs[i]));
            if (rcs[i] == 0) okn++;
            continue;
        }
        pi[np] = i; ps[np] = sub[i]->session; pt[np] = sub[i]->decode_token; np++;
    }
    if (np) {
        int prc[64];
        char perr[64][96];
        okn += p36_pool_decode_submit_many(s->engine, ps, pt, np, prc, &perr[0][0], sizeof(perr[0]));
        for (int j = 0; j < np; j++) {
            rcs[pi[j]] = prc[j];
            memcpy(errs[pi[j]], perr[j], sizeof(perr[j]));
            if (prc[j] != 0) p36_session_invalidate(ps[j]);
        }
    }
    return okn;
}

/* Pool batch: hold the posted plain steps a little (P36_QPOOL_BATCH_COALESCE_US, default 12000) while the pool says a
 * partial group is in flight whose sessions will post soon, so they join one group instead of going one by one (desynced
 * streams re-form groups once; full groups never hold). Called with model_mu held and keeps it: the pool call takes
 * op_mu, and no op_mu holder ever waits for model_mu (pool code calls no server code), so the order is safe.
 * true = do not submit now. */
static bool server_batch_hold(server *s, int n_if) {
    static double hold_until;
    static long hold_us = -1;
    if (hold_us < 0) {
        const char *v = getenv("P36_QPOOL_BATCH_COALESCE_US");
        long x = v && v[0] ? strtol(v, NULL, 10) : 12000L;
        hold_us = x >= 0 && x <= 200000 ? x : 12000L;
    }
    /* never while a prefill slice holds the model (its forward may hold op_mu for a whole chunk), and never when a
     * prefill waits (a held decode turn would let the slice run first) */
    if (n_if <= 0 || hold_us == 0 || s->model_busy || server_next_prefill_slot_locked(s) >= 0) { hold_until = 0.0; return false; }
    int pend = 0;
    for (int i = 0; i < s->slot_count; i++) if (s->slots[i].decode_pending && s->slots[i].decode_ntok == 0) pend++;
    if (pend == 0) { hold_until = 0.0; return false; }
    if (!p36_pool_batch_want(s->engine, pend)) { hold_until = 0.0; return false; }
    const double now = now_sec();
    if (hold_until == 0.0) hold_until = now + (double)hold_us * 1e-6;
    if (now < hold_until) return true;
    hold_until = 0.0;
    return false;
}

/* Finish one arrived reply. Called with inference_mu held. */
static int server_cont_finish_session(server *s, p36_session *rd, char *err, size_t errlen) {
    server_slot *slot = server_slot_of_session(s, rd);
    int rc = p36_pool_decode_finish(rd, err, errlen);
    if (rc == 0 && slot && slot->decode_ntok > 0 && p36_pool_spec_take(rd, &slot->spec_res) != 0) {
        snprintf(err, errlen, "the last stage returned no spec result");
        rc = 1;
    }
    if (rc != 0) p36_session_invalidate(rd);
    telemetry_note_decode(s, 1);
    return rc;
}

static void decode_worker_continuous(server *s) {
    int n_if = 0;   /* steps in flight on the workers */
    const bool blog = getenv("P36_SERVER_BATCH_LOG") != NULL;
    for (;;) {
        const bool prefill_wants = server_next_prefill_slot_locked(s) >= 0;
        if (!prefill_wants && (n_if > 0 || !s->model_busy) && s->decode_pending > 0 && !server_batch_hold(s, n_if)) {
            server_slot *sub[64]; int ns = 0;
            for (int i = 0; i < s->slot_count && ns < 64; i++) {
                server_slot *slot = &s->slots[i];
                if (!slot->decode_pending) continue;
                slot->decode_pending = false;
                slot->decode_in_flight = true;
                s->decode_pending--;
                sub[ns++] = slot;
            }
            s->model_busy = true;
            pthread_mutex_unlock(&s->model_mu);
            int okn = 0, rcs[64]; char errs[64][96];
            pthread_mutex_lock(&s->inference_mu);
            okn = server_cont_submit_all(s, sub, ns, rcs, errs);
            pthread_mutex_unlock(&s->inference_mu);
            pthread_mutex_lock(&s->model_mu);
            n_if += okn;
            for (int i = 0; i < ns; i++) if (rcs[i] != 0) server_decode_done_locked(sub[i], rcs[i] == -2 ? -2 : 1, errs[i]);
            if (okn < ns) pthread_cond_broadcast(&s->model_cv);
        }
        if (n_if > 0) {
            pthread_mutex_unlock(&s->model_mu);
            p36_session *ready = NULL;
            int w = p36_pool_decode_wait_next(s->engine, 1, &ready);
            char err[160] = {0};
            int rc = 1;
            double t0 = now_sec();
            if (w == 1) {
                pthread_mutex_lock(&s->inference_mu);
                rc = server_cont_finish_session(s, ready, err, sizeof(err));
                pthread_mutex_unlock(&s->inference_mu);
                /* t_ms = finish time (monotonic ms): with in_flight_before = N for N streams, 1000 / median gap between
                 * consecutive finishes is the steady-state aggregate rate (the analogue of the batch-log median) */
                if (blog) server_log(P36_LOG_DEFAULT, "p36-server: continuous step head elapsed=%.3f ms status=%s in_flight_before=%d t_ms=%.3f",
                                     (now_sec() - t0) * 1000.0, rc == 0 ? "ok" : "error", n_if, now_sec() * 1000.0);
            } else if (w < 0) {   /* only this thread clears decode_in_flight, so reading it here without model_mu is safe */
                pthread_mutex_lock(&s->inference_mu);
                for (int i = 0; i < s->slot_count; i++) if (s->slots[i].decode_in_flight) p36_session_invalidate(s->slots[i].session);
                pthread_mutex_unlock(&s->inference_mu);
            }
            pthread_mutex_lock(&s->model_mu);
            if (w == 1) {
                server_slot *slot = server_slot_of_session(s, ready);
                if (slot) server_decode_done_locked(slot, rc, err);
                n_if--;
            } else if (w < 0) {   /* the pool broke: every step in flight is lost */
                for (int i = 0; i < s->slot_count; i++)
                    if (s->slots[i].decode_in_flight) server_decode_done_locked(&s->slots[i], 1, "qpool broken");
                n_if = 0;
            }
            if (n_if == 0) s->model_busy = false;
            if (w != 0) pthread_cond_broadcast(&s->model_cv);
            continue;
        }
        if (s->model_stopping && s->decode_pending == 0) break;
        pthread_cond_wait(&s->model_cv, &s->model_mu);
    }
}

/* Interleaved variant (P36_SERVER_CONT_INTERLEAVE, default on). model_busy is held only while this thread does GPU work
 * (submit, head) or a prefill slice runs, NOT while steps wait on the workers, so a prefill slice can run with steps in
 * flight (the pool parks their replies). Entered with model_mu held, returns with it held. */
static void server_cont_finish_locked_out(server *s, p36_session *rd, int *n_if, bool blog) {
    /* called with model_mu NOT held; finishes one ready step and wakes its slot */
    char err[160] = {0};
    double t0 = now_sec();
    pthread_mutex_lock(&s->inference_mu);
    int rc = server_cont_finish_session(s, rd, err, sizeof(err));
    pthread_mutex_unlock(&s->inference_mu);
    pthread_mutex_lock(&s->model_mu);
    if (blog) server_log(P36_LOG_DEFAULT, "p36-server: continuous step head elapsed=%.3f ms status=%s in_flight_before=%d t_ms=%.3f",
                         (now_sec() - t0) * 1000.0, rc == 0 ? "ok" : "error", *n_if, now_sec() * 1000.0);
    server_slot *slot = server_slot_of_session(s, rd);
    if (slot) server_decode_done_locked(slot, rc, err);
    (*n_if)--;
    pthread_cond_broadcast(&s->model_cv);
}

static void server_cont_broken_locked_out(server *s, int *n_if) {
    pthread_mutex_lock(&s->inference_mu);
    for (int i = 0; i < s->slot_count; i++) if (s->slots[i].decode_in_flight) p36_session_invalidate(s->slots[i].session);
    pthread_mutex_unlock(&s->inference_mu);
    pthread_mutex_lock(&s->model_mu);
    for (int i = 0; i < s->slot_count; i++)
        if (s->slots[i].decode_in_flight) server_decode_done_locked(&s->slots[i], 1, "qpool broken");
    *n_if = 0;
    pthread_cond_broadcast(&s->model_cv);
}

static void decode_worker_continuous_il(server *s) {
    int n_if = 0;
    const bool blog = getenv("P36_SERVER_BATCH_LOG") != NULL;
    for (;;) {
        /* A. finish every reply that has arrived, unless a prefill slice runs */
        if (n_if > 0 && !s->model_busy) {
            s->model_busy = true;
            pthread_mutex_unlock(&s->model_mu);
            int nd = 0; bool brk = false;
            for (;;) {
                p36_session *rd = NULL;
                int w = p36_pool_decode_wait_next(s->engine, 0, &rd);
                if (w == 1) { server_cont_finish_locked_out(s, rd, &n_if, blog); pthread_mutex_unlock(&s->model_mu); nd++; continue; }
                if (w < 0) brk = true;
                break;
            }
            if (brk) server_cont_broken_locked_out(s, &n_if);   /* returns with model_mu held */
            else pthread_mutex_lock(&s->model_mu);
            s->model_busy = false;
            pthread_cond_broadcast(&s->model_cv);
            (void)nd;
        }
        const bool pf = server_next_prefill_slot_locked(s) >= 0;
        /* B. the decode turn after a prefill slice: give the streams that just got their token up to 2 ms to post the
         * next one, so every running stream takes one step per slice */
        if (g_cont_turn == 1 && !s->model_busy) {
            struct timespec dl; clock_gettime(CLOCK_REALTIME, &dl); timespec_add_us(&dl, 2000);
            /* active_generations does not count the prefilling slot yet (server_generation_enter runs after the
             * session sync), so it is the number of decoding streams */
            while (s->decode_pending + n_if < s->active_generations &&
                   pthread_cond_timedwait(&s->model_cv, &s->model_mu, &dl) != ETIMEDOUT) {}
        }
        /* C. submit the pending tokens: when no prefill slice runs, and no prefill waits or it is the decode turn */
        if (!s->model_busy && s->decode_pending > 0 && (!pf || g_cont_turn) && !server_batch_hold(s, n_if)) {
            server_slot *sub[64]; int ns = 0;
            for (int i = 0; i < s->slot_count && ns < 64; i++) {
                server_slot *slot = &s->slots[i];
                if (!slot->decode_pending) continue;
                slot->decode_pending = false;
                slot->decode_in_flight = true;
                s->decode_pending--;
                sub[ns++] = slot;
            }
            s->model_busy = true;
            pthread_mutex_unlock(&s->model_mu);
            int okn = 0, rcs[64]; char errs[64][96];
            const double ts0 = now_sec();
            pthread_mutex_lock(&s->inference_mu);
            okn = server_cont_submit_all(s, sub, ns, rcs, errs);
            pthread_mutex_unlock(&s->inference_mu);
            if (blog) server_log(P36_LOG_DEFAULT, "p36-server: continuous submit n=%d elapsed=%.3f ms (S1 local layers + send)", ns, (now_sec() - ts0) * 1000.0);
            pthread_mutex_lock(&s->model_mu);
            n_if += okn;
            s->model_busy = false;
            for (int i = 0; i < ns; i++) if (rcs[i] != 0) server_decode_done_locked(sub[i], rcs[i] == -2 ? -2 : 1, errs[i]);
            pthread_cond_broadcast(&s->model_cv);
        }
        /* D. close the turn: the next prefill slice may run (its chunks queue behind the steps just sent) */
        if (g_cont_turn && !s->model_busy) { g_cont_turn = 0; pthread_cond_broadcast(&s->model_cv); }
        if (s->model_stopping && s->decode_pending == 0 && n_if == 0) break;
        /* E. wait: for a reply (1 ms poll, no lock held; a reply found is finished at once) or for the cv */
        if (n_if > 0) {
            pthread_mutex_unlock(&s->model_mu);
            p36_session *rd = NULL;
            int w = p36_pool_decode_wait_next(s->engine, 1, &rd);
            if (w == 1) server_cont_finish_locked_out(s, rd, &n_if, blog);
            else if (w < 0) server_cont_broken_locked_out(s, &n_if);
            else pthread_mutex_lock(&s->model_mu);
            continue;
        }
        if (s->decode_pending > 0 && !s->model_busy && !pf) continue;
        pthread_cond_wait(&s->model_cv, &s->model_mu);
    }
}

static void *decode_worker_main(void *arg) {
    server *s = arg;
    p36_decode_item *items = xmalloc((size_t)s->slot_count * sizeof(*items));
    server_slot **members = xmalloc((size_t)s->slot_count * sizeof(*members));
    const long coalesce_us = server_decode_coalesce_us();
    pthread_mutex_lock(&s->model_mu);
    if (s->qpool) {
        /* --qpool: continuous decode is the only path (the batched eval call never reaches a pool session).
         * The switches were set by server_qpool_init_globals before any thread started. */
        server_log(P36_LOG_DEFAULT, "p36-server: continuous decode on (qpool, %s)",
                   g_cont_interleave ? "interleaved prefill" : "no batch boundary");
        if (g_cont_interleave && g_log_level >= 1) {
            server_log(P36_LOG_DEFAULT, "p36-server: interleaved prefill slice=%d tok final=%d tok",
                       g_cont_chunk, server_cont_final_tokens());
        }
        if (g_cont_interleave) decode_worker_continuous_il(s); else decode_worker_continuous(s);
        pthread_mutex_unlock(&s->model_mu);
        free(members); free(items);
        return NULL;
    }
    for (;;) {
        while (s->decode_pending == 0 && !s->model_stopping)
            pthread_cond_wait(&s->model_cv, &s->model_mu);
        if (s->decode_pending == 0 && s->model_stopping) break;
        if (coalesce_us > 0 && s->decode_pending < s->slot_count) {
            struct timespec deadline;
            clock_gettime(CLOCK_REALTIME, &deadline);
            timespec_add_us(&deadline, coalesce_us);
            while (!s->model_stopping && s->decode_pending < s->slot_count &&
                   s->decode_pending < s->active_generations) {
                if (pthread_cond_timedwait(&s->model_cv, &s->model_mu,
                                           &deadline) == ETIMEDOUT) break;
            }
        }
        while (s->model_busy) pthread_cond_wait(&s->model_cv, &s->model_mu);
        int count = 0;
        for (int i = 0; i < s->slot_count; i++) {
            server_slot *slot = &s->slots[i];
            if (!slot->decode_pending) continue;
            slot->decode_pending = false;
            slot->decode_in_flight = true;
            s->decode_pending--;
            members[count] = slot;
            items[count].session = slot->session;
            items[count].token = slot->decode_token;
            count++;
        }
        if (count == 0) continue;
        s->model_busy = true;
        pthread_mutex_unlock(&s->model_mu);
        char batch_err[160] = {0};
        double t0 = now_sec();
        pthread_mutex_lock(&s->inference_mu);
        int rc = p36_sessions_eval_batch(items, count, batch_err, sizeof(batch_err));
        telemetry_note_decode(s, count);
        pthread_mutex_unlock(&s->inference_mu);
        if (getenv("P36_SERVER_BATCH_LOG")) {
            server_log(P36_LOG_DEFAULT,
                       "p36-server: decode batch count=%d elapsed=%.3f ms status=%s",
                       count, (now_sec() - t0) * 1000.0,
                       rc == 0 ? "ok" : "error");
        }
        pthread_mutex_lock(&s->model_mu);
        s->model_busy = false;
        for (int i = 0; i < count; i++) {
            server_slot *slot = members[i];
            slot->decode_in_flight = false;
            slot->decode_rc = rc;
            if (rc != 0) snprintf(slot->decode_err, sizeof(slot->decode_err),
                                  "%s", batch_err[0] ? batch_err : "batched decode failed");
            slot->decode_done = true;
        }
        pthread_cond_broadcast(&s->model_cv);
    }
    pthread_mutex_unlock(&s->model_mu);
    free(members);
    free(items);
    return NULL;
}

static void server_progress_cb(void *ud, const char *event, int current, int total) {
    server_prefill_progress *p = ud;
    if (!p || !event || strcmp(event, "prefill_chunk")) return;

    double now = now_sec();
    double elapsed = now - p->t0;
    if (p->seen && current == p->last_current) {
        if (p->srv && p->slot && current > p->cached_tokens)
            kv_cache_maybe_store_continued(p->srv, p->slot);
        return;
    }
    int display_start = p->cached_tokens;
    if (display_start < 0 || display_start > p->prompt_tokens) display_start = 0;
    if (current < display_start) display_start = 0; /* rebuild after failure: show absolute */
    int display_total = p->prompt_tokens - display_start;
    if (display_total <= 0) {
        display_start = 0;
        display_total = p->prompt_tokens > total ? p->prompt_tokens : total;
    }
    int display_current = current - display_start;
    if (display_current < 0) display_current = 0;
    if (display_current > display_total) display_current = display_total;
    double pct = display_total > 0 ? 100.0 * (double)display_current / (double)display_total : 100.0;
    double avg_tps = elapsed > 0.0 ? (double)display_current / elapsed : 0.0;
    int interval_tokens = p->seen ? current - p->last_current : 0;
    if (interval_tokens < 0) interval_tokens = 0;
    double interval_s = p->seen ? now - p->last_t : 0.0;
    double chunk_tps = interval_s > 0.0 ? (double)interval_tokens / interval_s : 0.0;
    p->last_current = current;
    p->last_t = now;
    p->seen = true;
    /* The callback fires when a chunk is SUBMITTED.  A chunk without logits
     * (e.g. an image block) returns with GPU work still queued, so its rate
     * reads high and the next chunk, which waits, reads low.  Only the
     * request's total prefill time (on its done line) is exact. */
    if (g_log_level >= 1) {
        char last[64] = "";
        if (interval_tokens > 0)
            snprintf(last, sizeof(last), ", last %d at %.0f t/s (submit)", interval_tokens, chunk_tps);
        server_log(P36_LOG_PREFILL, "%s prefill %d/%d (%.0f%%) %.0f t/s%s, %.2fs",
                   p->tag, display_current, display_total, pct, avg_tps, last, elapsed);
    }
    else
        server_status("%s prefill %d/%d (%.0f%%) %.0f t/s %.1fs",
                      p->tag, display_current, display_total, pct, avg_tps, elapsed);
    if (p->stream_progress && !p->sse_failed && p->req && p->id) {
        int total_tok = p->prompt_tokens > 0 ? p->prompt_tokens : total;
        int cache_tok = p->cached_tokens;
        if (cache_tok < 0) cache_tok = 0;
        if (cache_tok > total_tok) cache_tok = total_tok;
        int proc_tok = current;
        if (proc_tok < cache_tok) proc_tok = cache_tok;
        if (proc_tok > total_tok) proc_tok = total_tok;
        if (!sse_prompt_progress_chunk(p->sse_fd, p->req, p->id,
                                       total_tok, cache_tok, proc_tok,
                                       elapsed * 1000.0)) {
            p->sse_failed = true;
        }
    }
    if (p->srv && p->slot && current > p->cached_tokens)
        kv_cache_maybe_store_continued(p->srv, p->slot);
}

static char *build_tool_checkpoint_suffix(const request *r, const char *content,
                                          const char *reasoning, const tool_calls *calls) {
    buf suffix = {0};
    if (r && r->inkling2) {
        if (p36_think_mode_enabled(r->think_mode) && text_has_trimmed_content(reasoning)) {
            buf_puts(&suffix, "<|message_model|><|content_thinking|>");
            buf_puts_trimmed(&suffix, reasoning);
            buf_puts(&suffix, "<|end_message|>");
        }
        if (text_has_trimmed_content(content)) {
            buf_puts(&suffix, "<|message_model|><|content_text|>");
            buf_puts_trimmed(&suffix, content);
            buf_puts(&suffix, "<|end_message|>");
        }
        append_inkling2_tool_calls_text(&suffix, calls);
        buf_puts(&suffix, "<|content_model_end_sampling|>");
        return buf_take(&suffix);
    }
    if (r && r->kat_coder) {
        if (p36_think_mode_enabled(r->think_mode)) {
            buf_puts_trimmed(&suffix, reasoning);
            buf_puts(&suffix, "\n</think>\n\n");
        }
        buf_puts_trimmed(&suffix, content);
        append_kat_tool_calls_text(&suffix, calls, &r->tool_orders,
                                   text_has_trimmed_content(content));
        buf_puts(&suffix, "<|im_end|>\n");
        return buf_take(&suffix);
    }
    if (r && r->qwen4 && !r->chat_template) {
        /* render_qwen4_chat_prompt_text() history form after the "<think>" (or "<think></think>") prompt tail.
         * Use untrimmed buf_puts for reasoning and content to match render_qwen4_chat_prompt_text() verbatim. */
        if (p36_think_mode_enabled(r->think_mode)) {
            buf_puts(&suffix, reasoning ? reasoning : "");
            buf_puts(&suffix, "</think>");
        }
        buf_puts(&suffix, content ? content : "");
        append_qwen4_tool_calls_text(&suffix, calls);
        buf_puts(&suffix, "<|im_end|>\n");
        return buf_take(&suffix);
    }
    if (r && r->chat_template) {
        if (p36_think_mode_enabled(r->think_mode)) {
            buf_puts_trimmed(&suffix, reasoning);
            buf_puts(&suffix, "\n</think>\n\n");
        }
        buf_puts_trimmed(&suffix, content);
        append_json_tool_calls_text(&suffix, calls, text_has_trimmed_content(content));
        buf_puts(&suffix, "<|im_end|>\n");
        return buf_take(&suffix);
    }
    if (r && p36_think_mode_enabled(r->think_mode)) {
        buf_puts_trimmed(&suffix, reasoning);
        buf_puts(&suffix, "\n</think>\n\n");
    }
    buf_puts_trimmed(&suffix, content);
    append_qwen_tool_calls_text(&suffix, calls, r ? &r->tool_orders : NULL,
                                text_has_trimmed_content(content));
    buf_puts(&suffix, "<|im_end|>\n");
    return buf_take(&suffix);
}

/* In thinking mode without tools, old assistant reasoning is intentionally not
 * rendered back into later prompts.  The sampled live graph still contains the
 * reasoning bytes, so the next request would miss the session cache even though
 * the conversation prefix is logically the same.  Rewrite the finished turn to
 * the exact toolless history form that render_chat_prompt_text() will produce:
 *
 *   prompt-without-final-<think> + visible-content + <|im_end|>\n
 *
 * This is the same policy the prompt renderer already applies.  The only goal
 * here is to make the live checkpoint match that policy before the next turn. */
static void canonicalize_thinking_checkpoint(server *s, server_slot *slot,
                                             const job *j, const char *ctx,
                                             uint64_t trace_id, const char *content) {
    for (size_t i = 0; i < j->req.image_count; i++)
        if (!j->req.images[i].embedding.data) return;

    if (!j->req.prompt_text) return;

    size_t pt_len = strlen(j->req.prompt_text);
    const char *think_tag = p36_think_mode_enabled(j->req.think_mode) ?
        "<think>\n" : "<think>\n\n</think>\n\n";
    size_t tag_len = strlen(think_tag);
    if (pt_len < tag_len ||
        memcmp(j->req.prompt_text + pt_len - tag_len, think_tag, tag_len) != 0) {
        return;
    }

    buf stable_prefix = {0};
    buf_append(&stable_prefix, j->req.prompt_text, pt_len - tag_len);

    buf rendered = {0};
    buf_puts(&rendered, stable_prefix.ptr ? stable_prefix.ptr : "");
    buf_puts_trimmed(&rendered, content);
    buf_puts(&rendered, "<|im_end|>\n");

    p36_tokens stable = {0};
    p36_tokens canonical = {0};
    p36_tokenize_rendered_chat(s->engine, stable_prefix.ptr ? stable_prefix.ptr : "", &stable);
    p36_tokenize_rendered_chat(s->engine, rendered.ptr ? rendered.ptr : "", &canonical);
    pthread_mutex_lock(&s->inference_mu);
    const int live_len = p36_session_pos(slot->session);
    const int common = p36_session_common_prefix(slot->session, &canonical);
    pthread_mutex_unlock(&s->inference_mu);
    const bool mark_canonical_end = j->req.qwen4 && !j->req.image_count && !j->req.cache_prompt_off &&
                                    canonical.len < p36_session_ctx(slot->session);
    if (common == live_len && canonical.len == live_len) {
        if (mark_canonical_end) server_mark_session(s, slot, false, "tool");
        goto done;
    }

    if (common < stable.len) {
        trace_event(s, trace_id,
                    "thinking checkpoint canonicalization skipped: common=%d stable=%d live=%d canonical=%d",
                    common, stable.len, live_len, canonical.len);
        goto done;
    }

    char err[160] = {0};
    if (j->req.image_count ||
        server_checkpoint_rollback(s, slot, &j->req, live_len, common, canonical.len)) {
        if (server_session_sync_multimodal(s, slot, &canonical, j->req.images,
                                            j->req.image_count, err, sizeof(err)) != 0)
            trace_event(s, trace_id, "vision checkpoint rebuild failed: %s", err);
        goto done;
    }
    pthread_mutex_lock(&s->inference_mu);
    p36_session_rewrite_result rr =
        p36_session_rewrite_from_common(slot->session, &canonical, common,
                                        err, sizeof(err));
    pthread_mutex_unlock(&s->inference_mu);
    if (rr == P36_SESSION_REWRITE_OK) {
        if (g_log_level >= 1) server_log(P36_LOG_KVCACHE,
                   "%s thinking checkpoint canonicalized common=%d live=%d canonical=%d",
                   ctx, common, live_len, canonical.len);
        trace_event(s, trace_id,
                    "thinking checkpoint canonicalized: common=%d live=%d canonical=%d",
                    common, live_len, canonical.len);
    } else if (rr == P36_SESSION_REWRITE_REBUILD_NEEDED) {
        server_log(P36_LOG_WARNING,
                   "%s WARN thinking checkpoint canonicalization needs rebuild common=%d live=%d canonical=%d reason=\"%s\"",
                   ctx, common, live_len, canonical.len, err);
        char *path = NULL;
        p36_tokens effective = {0};
        int loaded = server_kv_try_load_text(s, slot, rendered.ptr ? rendered.ptr : "",
                                            false, &effective, &path);

        char sync_err[160] = {0};
        const p36_tokens *sync_prompt = loaded > 0 ? &effective : &canonical;
        if (server_session_sync(s, slot, sync_prompt, sync_err, sizeof(sync_err)) == 0) {
            if (loaded > 0) {
                if (g_log_level >= 1) server_log(P36_LOG_KVCACHE,
                           "%s thinking checkpoint canonicalized common=%d live=%d canonical=%d via=disk cached=%d",
                           ctx, common, live_len, canonical.len, loaded);
                trace_event(s, trace_id,
                            "thinking checkpoint canonicalized via disk: common=%d live=%d canonical=%d cached=%d file=%s",
                            common, live_len, canonical.len, loaded, path ? path : "");
            } else {
                if (g_log_level >= 1) server_log(P36_LOG_KVCACHE,
                           "%s thinking checkpoint canonicalized common=%d live=%d canonical=%d via=rebuild",
                           ctx, common, live_len, canonical.len);
                trace_event(s, trace_id,
                            "thinking checkpoint canonicalized via rebuild: common=%d live=%d canonical=%d reason=%s",
                            common, live_len, canonical.len, err);
            }
        } else {
            if (loaded == 0) {
                pthread_mutex_lock(&s->inference_mu);
                p36_session_invalidate(slot->session);
                pthread_mutex_unlock(&s->inference_mu);
            }
            server_log(P36_LOG_WARNING,
                       "%s WARN thinking checkpoint canonicalization failed common=%d live=%d canonical=%d error=\"%s\"",
                       ctx, common, live_len, canonical.len, sync_err);
            trace_event(s, trace_id, "thinking checkpoint canonicalization failed after rebuild request: %s", sync_err);
        }
        p36_tokens_free(&effective);
        free(path);
    } else {
        server_log(P36_LOG_WARNING,
                   "%s WARN thinking checkpoint canonicalization failed common=%d live=%d canonical=%d error=\"%s\"",
                   ctx, common, live_len, canonical.len, err);
        trace_event(s, trace_id, "thinking checkpoint canonicalization failed: %s", err);
    }

done:
    p36_tokens_free(&stable);
    p36_tokens_free(&canonical);
    buf_free(&stable_prefix);
    buf_free(&rendered);
}

/* The full text the next request renders through --chat-template: this
 * request's conversation plus the finished assistant turn, without a
 * generation prompt.  NULL when no template rendered the prompt or the render
 * fails; the caller then uses the fixed builders. */
static char *render_template_tool_turn(const request *r, const char *content,
                                       const char *reasoning, const tool_calls *calls) {
    const jinja_conv *c = &r->tmpl_conv;
    if (!r->chat_template || !c->v || c->len >= c->cap || !calls || calls->len == 0)
        return NULL;
    p36_jinja_tool_call *tcs = calloc((size_t)calls->len, sizeof(*tcs));
    p36_jinja_message *msgs = calloc(c->len + 1, sizeof(*msgs));
    if (!tcs || !msgs) die("out of memory");
    for (int i = 0; i < calls->len; i++) {
        tcs[i].name = calls->v[i].name ? calls->v[i].name : "";
        tcs[i].arguments_json = calls->v[i].arguments && calls->v[i].arguments[0]
            ? calls->v[i].arguments : "{}";
    }
    memcpy(msgs, c->v, c->len * sizeof(*msgs));
    /* Normalize the turn exactly as jinja_conv_build() will when the client
     * sends it back; it follows the last user query, so reasoning is kept. */
    chat_msg turn = {.content = (char *)(content ? content : ""), .reasoning = (char *)reasoning};
    char *turn_reasoning = NULL;
    char *turn_content = assistant_message_parts(&turn, &turn_reasoning);
    msgs[c->len] = (p36_jinja_message){
        .role = "assistant",
        .content = turn_content,
        .reasoning_content = text_has_trimmed_content(turn_reasoning) ? turn_reasoning : NULL,
        .tool_calls = tcs,
        .tool_call_count = (size_t)calls->len,
    };
    char jerr[256] = {0};
    char *out = jinja_conv_render(r->chat_template, c, msgs, c->len + 1, false,
                                  r->think_mode, r->preserve_thinking,
                                  r->tmpl_kwargs, r->tmpl_kwarg_count, jerr, sizeof(jerr));
    free(msgs);
    free(tcs);
    free(turn_content);
    free(turn_reasoning);
    return out;
}

/* After a successful tool-call finish, make the live checkpoint match what the
 * next request will render.  Usually that is just the exact tool block remembered by
 * tool id.  If a client sends a tool call without an id we know, the fallback
 * renderer still builds valid Qwen tool-call text from JSON, and this function
 * either rewrites the short suffix in place or reloads an older disk checkpoint
 * before replay. */
static void canonicalize_tool_checkpoint(server *s, server_slot *slot,
                                         const job *j, const char *ctx,
                                         uint64_t trace_id, const char *content,
                                         const char *reasoning, const tool_calls *calls) {
    for (size_t i = 0; i < j->req.image_count; i++)
        if (!j->req.images[i].embedding.data) return;

    if (!calls || calls->len == 0 || !j->req.prompt_text) return;
    if (j->req.muse) return;   /* the next request drops the changed tail (p36_session_truncate) */

    /* A --chat-template owns the tool-call syntax (JSON, XML <function=...>,
     * anything), so the template itself renders the finished turn; the fixed
     * builders only know the built-in formats. */
    char *template_text = render_template_tool_turn(&j->req, content, reasoning, calls);
    char *suffix_text = template_text ? NULL
        : build_tool_checkpoint_suffix(&j->req, content, reasoning, calls);

    buf rendered = {0};
    size_t prefix_len = strlen(j->req.prompt_text);
    const char *empty_think = "<think>\n\n</think>\n\n";
    size_t empty_len = strlen(empty_think);
    bool strip_empty = !template_text && !calls->replay_empty_think && !j->req.kat_coder &&
                       !p36_think_mode_enabled(j->req.think_mode) &&
                       prefix_len >= empty_len &&
                       !memcmp(j->req.prompt_text + prefix_len - empty_len,
                               empty_think, empty_len);
    if (strip_empty) prefix_len -= empty_len;
    if (template_text) {
        buf_puts(&rendered, template_text);
        free(template_text);
    } else {
        buf_append(&rendered, j->req.prompt_text, prefix_len);
        buf_puts(&rendered, suffix_text);
    }

    p36_tokens canonical = {0};
    pthread_mutex_lock(&s->inference_mu);
    const int live_len = p36_session_pos(slot->session);
    size_t live_text_len = 0;
    char *live_text = render_tokens_text(s->engine, p36_session_tokens(slot->session), &live_text_len);
    pthread_mutex_unlock(&s->inference_mu);
    /* Qwen4: sampled tokens can spell the same bytes with another token split than the canonical
     * tokenization of the next prompt (R156: 25 sampled tokens for a tool turn whose text tokenizes to 26).  Keeping
     * them makes the reused prefix differ from a cold prefill token for token.  So no byte-level append: the slow path
     * below tokenizes the canonical text and keeps only the true common token prefix. */
    if (!j->req.qwen4 &&
        byte_prefix_match(rendered.ptr ? rendered.ptr : "", rendered.len,
                          live_text, live_text_len))
    {
        /* The live graph already represents the exact canonical bytes up to
         * live_text_len (typically missing only the EOS stop marker such as
         * <|content_model_end_sampling|> or <|im_end|>\n).  Never re-tokenize
         * the prefix or rebuild the KV/vision cache; just append the tiny
         * byte suffix onto the live tokens in place. */
        if (live_text_len < rendered.len) {
            p36_tokens extended = {0};
            pthread_mutex_lock(&s->inference_mu);
            build_prompt_from_exact_prefix_and_text_suffix(
                s->engine, p36_session_tokens(slot->session),
                rendered.ptr + live_text_len, &extended);
            pthread_mutex_unlock(&s->inference_mu);
            char append_err[160] = {0};
            if (extended.len > live_len) {
                int rc = server_session_sync_multimodal(
                    s, slot, &extended, j->req.images, j->req.image_count,
                    append_err, sizeof(append_err));
                if (rc == 0) {
                    if (g_log_level >= 1) server_log(P36_LOG_KVCACHE,
                               "%s tool checkpoint canonicalized common=%d live=%d canonical=%d via=append",
                               ctx, live_len, live_len, extended.len);
                    trace_event(s, trace_id,
                                "tool checkpoint canonicalized via append: live=%d canonical=%d",
                                live_len, extended.len);
                } else {
                    server_log(P36_LOG_WARNING,
                               "%s WARN tool checkpoint canonicalization failed common=%d live=%d canonical=%d error=\"%s\"",
                               ctx, live_len, live_len, extended.len, append_err);
                    trace_event(s, trace_id, "tool checkpoint suffix append failed: %s", append_err);
                }
            }
            p36_tokens_free(&extended);
        }
        free(live_text);
        goto done;
    }
    free(live_text);

    p36_tokenize_rendered_chat(s->engine, rendered.ptr ? rendered.ptr : "", &canonical);
    pthread_mutex_lock(&s->inference_mu);
    const int common = p36_session_common_prefix(slot->session, &canonical);
    pthread_mutex_unlock(&s->inference_mu);
    const bool mark_canonical_end = j->req.qwen4 && !j->req.image_count && !j->req.cache_prompt_off &&
                                    canonical.len < p36_session_ctx(slot->session);
    if (common == live_len && canonical.len == live_len) {
        if (mark_canonical_end) server_mark_session(s, slot, false, "tool");
        goto done;
    }

    int stable_len = j->req.prompt.len;
    if (strip_empty) {
        p36_tokens stable = {0};
        char *prefix = xstrndup(j->req.prompt_text, prefix_len);
        p36_tokenize_rendered_chat(s->engine, prefix, &stable);
        stable_len = stable.len;
        free(prefix);
        p36_tokens_free(&stable);
    }
    if (common < stable_len) {
        trace_event(s, trace_id,
                    "tool checkpoint canonicalization skipped: common=%d prompt=%d live=%d canonical=%d",
                    common, j->req.prompt.len, live_len, canonical.len);
        goto done;
    }

    char err[160] = {0};
    /* A re-tokenized tool call would otherwise force a rebuild and lose the pre-reminder mark. */
    if (j->req.image_count ||
        server_checkpoint_rollback(s, slot, &j->req, live_len, common, canonical.len)) {
        if (server_session_sync_multimodal(s, slot, &canonical, j->req.images,
                                            j->req.image_count, err, sizeof(err)) != 0)
            trace_event(s, trace_id, "tool checkpoint rebuild failed: %s", err);
        else if (mark_canonical_end)
            server_mark_session(s, slot, false, "tool");
        goto done;
    }
    pthread_mutex_lock(&s->inference_mu);
    p36_session_rewrite_result rr =
        p36_session_rewrite_from_common(slot->session, &canonical, common,
                                        err, sizeof(err));
    pthread_mutex_unlock(&s->inference_mu);
    if (rr == P36_SESSION_REWRITE_OK) {
        if (g_log_level >= 1) server_log(P36_LOG_KVCACHE,
                   "%s tool checkpoint canonicalized common=%d live=%d canonical=%d",
                   ctx, common, live_len, canonical.len);
        trace_event(s, trace_id,
                    "tool checkpoint canonicalized: common=%d live=%d canonical=%d",
                    common, live_len, canonical.len);
        if (mark_canonical_end) server_mark_session(s, slot, false, "tool");
    } else if (rr == P36_SESSION_REWRITE_REBUILD_NEEDED) {
        /* The generated QWEN_TOOL suffix and the canonical prompt share a prefix,
         * but the generated tail is too large to overwrite safely inside the
         * live raw-window ring.  Prefer an older disk checkpoint over replaying
         * a very long conversation from token zero. */
        server_log(P36_LOG_WARNING,
                   "%s WARN tool checkpoint canonicalization needs rebuild common=%d live=%d canonical=%d reason=\"%s\"",
                   ctx, common, live_len, canonical.len, err);
        char *path = NULL;
        p36_tokens effective = {0};
        int loaded = server_kv_try_load_text(s, slot, rendered.ptr ? rendered.ptr : "",
                                            false, &effective, &path);

        char sync_err[160] = {0};
        const p36_tokens *sync_prompt = loaded > 0 ? &effective : &canonical;
        if (server_session_sync(s, slot, sync_prompt, sync_err, sizeof(sync_err)) == 0) {
            if (loaded > 0) {
                if (g_log_level >= 1) server_log(P36_LOG_KVCACHE,
                           "%s tool checkpoint canonicalized common=%d live=%d canonical=%d via=disk cached=%d",
                           ctx, common, live_len, canonical.len, loaded);
                trace_event(s, trace_id,
                            "tool checkpoint canonicalized via disk: common=%d live=%d canonical=%d cached=%d file=%s",
                            common, live_len, canonical.len, loaded, path ? path : "");
            } else {
                if (g_log_level >= 1) server_log(P36_LOG_KVCACHE,
                           "%s tool checkpoint canonicalized common=%d live=%d canonical=%d via=rebuild",
                           ctx, common, live_len, canonical.len);
                trace_event(s, trace_id,
                            "tool checkpoint canonicalized via rebuild: common=%d live=%d canonical=%d reason=%s",
                            common, live_len, canonical.len, err);
            }
            if (mark_canonical_end && sync_prompt->len < p36_session_ctx(slot->session))
                server_mark_session(s, slot, false, "tool");
        } else {
            if (loaded == 0) {
                pthread_mutex_lock(&s->inference_mu);
                p36_session_invalidate(slot->session);
                pthread_mutex_unlock(&s->inference_mu);
            }
            server_log(P36_LOG_WARNING,
                       "%s WARN tool checkpoint canonicalization failed common=%d live=%d canonical=%d error=\"%s\"",
                       ctx, common, live_len, canonical.len, sync_err);
            trace_event(s, trace_id, "tool checkpoint canonicalization failed after rebuild request: %s", sync_err);
        }
        p36_tokens_free(&effective);
        free(path);
    } else {
        server_log(P36_LOG_WARNING,
                   "%s WARN tool checkpoint canonicalization failed common=%d live=%d canonical=%d error=\"%s\"",
                   ctx, common, live_len, canonical.len, err);
        trace_event(s, trace_id, "tool checkpoint canonicalization failed: %s", err);
    }

done:
    p36_tokens_free(&canonical);
    buf_free(&rendered);
    free(suffix_text);
}

/* Exact pending call IDs bind a tool-only request to one live image context.
 * Historical spans carry identities only; they cannot rebuild a cold graph. */
static bool request_continue_vision(server *s, server_slot *slot, request *r) {
    if (!slot_pending_matches(slot, r)) return false;
    size_t old_count = 0;
    const p36_vision_span *old = p36_session_vision_spans(slot->session, &old_count);
    if (!old_count || old_count + r->image_count > 16) return false;
    const char *suffix = strstr(r->prompt_text, "<|im_start|>user\n<tool_response>\n");
    if (!suffix) return false;
    const p36_tokens *live = p36_session_tokens(slot->session);
    if (!live) return false;
    p36_tokens next = {0};
    p36_tokens_copy(&next, live);
    p36_tokenize_rendered_chat(s->engine, suffix, &next);
    int delta = next.len - r->prompt.len;
    size_t count = old_count + r->image_count;
    p36_vision_span *images = xmalloc(count * sizeof(*images));
    memcpy(images, old, old_count * sizeof(*images));
    for (size_t i = 0; i < r->image_count; i++) {
        int64_t shifted = (int64_t)r->images[i].token_start + (int64_t)delta;
        if (shifted < 0 || shifted > INT32_MAX) {
            free(images);
            p36_tokens_free(&next);
            return false;
        }
        images[old_count + i] = r->images[i];
        images[old_count + i].token_start = (uint32_t)shifted;
    }
    if (!p36_session_vision_prefix_matches(slot->session, images, count)) {
        free(images);
        p36_tokens_free(&next);
        return false;
    }
    free(r->images);
    r->images = images;
    r->image_count = count;
    free(r->prompt_text);
    r->prompt_text = render_tokens_text(s->engine, &next, NULL);
    p36_tokens_free(&r->prompt);
    r->prompt = next;
    /* The live context keeps its instruction. Without the field, the check goes on with it too. */
    r->context_language = slot->pending_language;
    if (!r->response_language && !r->json_mode) r->response_language = slot->pending_language;
    return true;
}

static void slot_remember_vision_tools(server *s, server_slot *slot,
                                       const request *r, const tool_calls *calls) {
    if (!r->image_count || !calls->len || calls->len > 16) return;
    /* The close below is Qwen's <|im_end|>.  Inkling-2 and --chat-template end a
     * turn with other bytes: a foreign marker breaks the canonical byte prefix
     * and canonicalize_tool_checkpoint then re-prefills the whole vision context. */
    if (r->inkling2 || r->muse || r->chat_template) return;
    p36_tokens closed = {0};
    const p36_tokens *live = p36_session_tokens(slot->session);
    if (!live || !p36_session_vision_prefix_matches(slot->session, r->images, r->image_count)) return;
    p36_tokens_copy(&closed, live);
    char *text = render_tokens_text(s->engine, live, NULL);
    size_t len = strlen(text), end_len = strlen("<|im_end|>\n");
    if (len < end_len || strcmp(text + len - end_len, "<|im_end|>\n"))
        p36_tokenize_rendered_chat(s->engine, "<|im_end|>\n", &closed);
    free(text);
    char err[160] = {0};
    int rc = server_session_sync_multimodal(s, slot, &closed, r->images,
                                           r->image_count, err, sizeof(err));
    p36_tokens_free(&closed);
    if (rc) return;
    slot_pending_clear(slot);
    slot->pending_ids = xmalloc((size_t)calls->len * sizeof(char *));
    for (int i = 0; i < calls->len; i++)
        slot->pending_ids[slot->pending_count++] = xstrdup(calls->v[i].id);
    slot->pending_pos = p36_session_pos(slot->session);
    slot->pending_api = r->api;
    slot->pending_language = r->context_language;
    slot->pending_tools = xstrdup(r->tool_schema_key ? r->tool_schema_key : "");
}

/* Token count of the leading "<|im_start|>system ... <|im_end|>\n" turn, or 0 when
 * the prompt does not begin with a system turn that is followed by more text.
 * Tools are rendered inside this turn, so it is the stable system+tools prefix.
 * Every delimiter is a special token, so the prefix tokenizes identically on
 * its own and inside any longer prompt. */
/* End of the leading system turns, "<|im_end|>\n" included.  Qwen4 renders its own system turn
 * ("Reasoning effort is set to ...", plus the tools) before the request's system messages, so the
 * shared prefix runs to the end of the last consecutive system turn.  0 if a turn is malformed or
 * nothing follows. */
static int system_boundary_tokens(const p36_tokens *t, int im_start, int system_word,
                                  int im_end, int newline) {
    int i = 0;
    if (!t) return 0;
    while (i + 1 < t->len && t->v[i] == im_start && t->v[i + 1] == system_word) {
        for (i += 2; i < t->len && t->v[i] != im_end; i++)
            if (t->v[i] == im_start) return 0;
        if (i + 1 >= t->len || t->v[i + 1] != newline) return 0;
        i += 2;
    }
    return i < t->len ? i : 0;
}

/* Where to mark a text prompt so that the next turn can roll back to it. 0: no mark.
 * Usually the prompt end, as for images: the next turn repeats the prompt, but not always the sampled tokens
 * after it. Clients drop the reasoning, and a reply can be tokenized with another split.
 * System reminders after the last user message or tool result are often gone from the next turn. The mark then
 * goes before them. This splits the prefill, so a short prompt keeps the mark at its end. */
#define TEXT_MARK_MIN_SPLIT 256
static int text_mark_boundary(const p36_tokens *t, int start, int user, int nl, int end,
                              int tool, int system, int assistant) {
    int boundary = 0;
    bool reminder = false;
    for (int i = 0; i + 2 < t->len; ) {
        if (t->v[i] != start || t->v[i + 2] != nl) return 0;
        int role = t->v[i + 1];
        for (i += 3; i < t->len && t->v[i] != end; i++)
            if (t->v[i] == start) return 0;   /* ambiguous delimiter in content */
        if (i == t->len) {
            if (role != assistant || !boundary) return 0;
            return reminder && boundary >= TEXT_MARK_MIN_SPLIT ? boundary : t->len;
        }
        if (i + 1 >= t->len || t->v[i + 1] != nl) return 0;
        if (role == system) reminder = boundary > 0;
        else {
            boundary = role == user || role == tool ? i + 1 : 0;
            reminder = false;
        }
        i += 2;
    }
    return 0;
}

static int request_text_mark(server *s, const p36_tokens *t) {
    if (!t || t->len <= 0) return 0;
    int mark = 0;
    if (s && s->engine) {
        p36_tokens ids = {0};
        p36_tokenize_rendered_chat(s->engine, "<|im_start|>user\n<|im_end|>", &ids);
        p36_tokenize_text(s->engine, "tool", &ids);
        p36_tokenize_text(s->engine, "system", &ids);
        p36_tokenize_text(s->engine, "assistant", &ids);
        const int *v = ids.v;
        mark = ids.len == 7 ? text_mark_boundary(t, v[0], v[1], v[2], v[3], v[4], v[5], v[6]) : 0;
        p36_tokens_free(&ids);
    }
    return mark > 0 ? mark : t->len;
}

static int inkling2_system_boundary_tokens(const p36_tokens *t, int sys_start, int msg_end) {
    if (!t || t->len < 4 || t->v[0] != sys_start) return 0;
    int last_end = 0;
    int i = 0;
    while (i < t->len && t->v[i] == sys_start) {
        i++;
        while (i < t->len && t->v[i] != msg_end) i++;
        if (i >= t->len) break;
        i++; /* include <|end_message|> */
        if (i < t->len) last_end = i;
    }
    return last_end;
}

static int request_system_boundary(server *s, const request *r) {
    int n = 0;
    if (r && r->inkling2) {
        p36_tokens head = {0}, tail = {0};
        p36_tokenize_rendered_chat(s->engine, "<|message_system|>", &head);
        p36_tokenize_rendered_chat(s->engine, "<|end_message|>", &tail);
        if (head.len == 1 && tail.len == 1)
            n = inkling2_system_boundary_tokens(&r->prompt, head.v[0], tail.v[0]);
        p36_tokens_free(&head);
        p36_tokens_free(&tail);
    } else if (r && r->muse) {
        const int eot = p36_token_eos(s->engine);
        while (n < r->prompt.len && r->prompt.v[n] != eot) n++;
        n = n < r->prompt.len ? n + 1 : 0;   /* the first message is always the system message */
    } else {
        p36_tokens head = {0}, tail = {0};
        p36_tokenize_rendered_chat(s->engine, "<|im_start|>system\n", &head);
        p36_tokenize_rendered_chat(s->engine, "<|im_end|>\n", &tail);
        if (head.len == 3 && tail.len == 2)
            n = system_boundary_tokens(&r->prompt, head.v[0], head.v[1], tail.v[0], tail.v[1]);
        p36_tokens_free(&head);
        p36_tokens_free(&tail);
    }
    /* Land on a prefill-chunk multiple.  A cold prompt prefills in fixed chunks
     * from position 0; a checkpoint inside a chunk would split that schedule
     * differently and the restored state would differ in the last bits (greedy
     * replies then diverge).  On a multiple, restored == cold exactly. */
    const uint32_t chunk = p36_engine_prefill_chunk(s->engine);
    if (n > 0 && chunk > 1) n -= n % (int)chunk;
    return n;
}

/* Execute one request on the worker-owned session.
 *
 * Clients resend full prompts as text.  Try the live tokens first, then a
 * rendered-text prefix or Qwen4 mark, then RAM and disk. On text-prefix hits we
 * build a fresh effective prompt from the checkpoint's exact token history plus
 * a newly tokenized string suffix; the canonical full-prompt tokens are not
 * sliced because BPE may merge across the byte boundary.  Cold prompt caching is
 * handled before generation: if the stable checkpoint is shorter than the full
 * prompt, we prefill to that boundary, store it, and immediately continue to the
 * real prompt. */
