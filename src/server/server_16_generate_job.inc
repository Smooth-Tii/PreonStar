/* When a thinking-enabled chat request omits thinking_budget, reserve headroom
 * inside max_tokens for the final answer or tool call so a reasoning loop
 * cannot consume 100% of max_tokens and end with finish_reason=length and
 * empty content.  Pass thinking_budget=-1 to disable the automatic cap. */
static int server_default_thinking_budget(int max_tokens) {
    if (max_tokens < 32) return 0;
    int reserve = max_tokens / 3;
    if (reserve > 4096) reserve = 4096;
    if (reserve < 16) reserve = 16;
    int budget = max_tokens - reserve;
    return budget > 0 ? budget : 0;
}

/* The speculative draft may not run past a hard thinking cap while the think close is still ahead.
 * rest = max_tokens - completion, used = thinking_tokens. Returns the draft depth limit. */
static int server_spec_limit(int rest, bool in_think, bool close_known, bool hard, int used, int budget) {
    if (in_think && close_known && hard && used < budget && budget - used < rest) return budget - used;
    return rest;
}

static bool server_mtp_load_log_enabled(void) {
    if (g_log_level >= 1) return true;
    const char *v = getenv("P36_QPOOL_MTP_LOAD_LOG");
    if (v && v[0] && strcmp(v, "0") != 0) return true;
    const char *f = getenv("P36_QPOOL_MTP_LOAD_FORCE");
    if (f && f[0]) return true;
    const char *ff = getenv("P36_QPOOL_MTP_LOAD_FORCE_FILE");
    if (ff && ff[0]) return true;
    return false;
}

/* Carry an early EOS to the leading-token path without another draw.
 * The schema pick replaces it with a valid continuation or reports an error. */
static bool server_retry_draft_eos(const request *r, bool thinking, const p36_js_state *schema) {
    if (schema) return !p36_js_complete(schema);
    return !r->json_mode && (r->ignore_eos || thinking);
}

/* Repeat penalty applied once a thinking loop is detected. 1.1 is the value
 * measured on the Inkling-2 family to leave a degenerate "#? " cycle while
 * keeping the rest of the reasoning intact. */
#define SERVER_THINK_LOOP_REPEAT_PENALTY 1.1f

/* RAM KV pool (--ram-kv-pool-mib): immutable pinned prefix-KV snapshots
 * shared across --batched-session slots.  A snapshot is captured after a slot
 * prefills a system+tools boundary and is keyed on model fingerprint + quant
 * bits + KV cache types + prefill chunk + prefix token-ID hash; lookup
 * verifies the exact prefix token IDs, so a snapshot can never be loaded
 * under a different model/KV configuration or for different prefix tokens.
 * Every failure mode falls back to a normal prefill.  The pool bytes are
 * accounted in the memguard plan (--ctx auto included).  Not used with
 * --qpool: pool payloads belong to the coordinator protocol. */
#define SERVER_RAMKV_MIN_PREFIX_TOKENS 512

static bool server_ramkv_active(const server *s) {
    return s && s->ramkv.budget_bytes > 0 && s->ramkv_ident[0] != '\0';
}

/* Under --qpool, worker RAM checkpoints vanish if a worker reconnects; clear coordinator RAMKV keys when reconnects bump. */
static void server_ramkv_sync_qpool_epoch(server *s) {
    if (!s || !s->qpool) return;
    p36_pool_status ps;
    if (p36_pool_get_status(s->engine, &ps) && ps.reconnects != s->ramkv_qpool_reconnects) {
        p36_ramkv_pool_clear(&s->ramkv);
        s->ramkv_qpool_reconnects = ps.reconnects;
        server_log(P36_LOG_KVCACHE, "p36-server: cleared ram kv pool after qpool worker reconnect");
    }
}

/* Load a pinned snapshot into the slot when its exact prefix token IDs start
 * this request's prompt.  Returns the reused token count (0 = miss). */
static int server_ramkv_try_load(server *s, server_slot *slot,
                                 const request *req, p36_tokens *effective_prompt) {
    if (effective_prompt) effective_prompt->len = 0;
    if (!server_ramkv_active(s) || !slot || !req || !effective_prompt) return 0;
    if (!req->prompt_text || req->prompt.len <= 0) return 0;
    const int quant_bits = p36_engine_routed_quant_bits(s->engine);
    if (!kv_quant_bits_valid(quant_bits)) return 0;
    server_prefill_enter(s, slot);
    pthread_mutex_lock(&s->inference_mu);
    pthread_mutex_lock(&s->kv_mu);
    server_ramkv_sync_qpool_epoch(s);
    int loaded = 0;
    p36_ramkv_match why = P36_RAMKV_NO_ENTRY;
    const int idx = p36_ramkv_pool_find(&s->ramkv, s->ramkv_ident,
                                        (uint32_t)quant_bits,
                                        (uint32_t)p36_engine_cache_type_k(s->engine),
                                        (uint32_t)p36_engine_cache_type_v(s->engine),
                                        p36_engine_prefill_chunk(s->engine),
                                        req->prompt.v, (uint32_t)req->prompt.len,
                                        &why);
    if (idx >= 0) {
        p36_ramkv_entry *e = &s->ramkv.entry[idx];
        char err[160] = {0};
        FILE *fp = fmemopen(e->payload, (size_t)e->payload_bytes, "rb");
        if (!fp) {
            server_log(P36_LOG_KVCACHE, "p36-server: ram kv pool load failed: cannot open the pinned payload");
        } else if (p36_session_load_payload(slot->session, fp, e->payload_bytes,
                                            err, sizeof(err)) != 0) {
            /* load_payload already rolled back a half-applied load; under --qpool,
             * if the worker evicted its paired RAM record (-ENOENT), drop the stale
             * coordinator entry so subsequent requests can re-capture it cleanly. */
            server_log(P36_LOG_KVCACHE, "p36-server: ram kv pool load failed: %s",
                       err[0] ? err : "payload rejected");
            if (s->qpool) p36_ramkv_pool_remove(&s->ramkv, idx);
        } else {
            const p36_tokens *toks = p36_session_tokens(slot->session);
            if (!toks || toks->len != (int)e->key.n_tokens || !e->tokens ||
                memcmp(toks->v, e->tokens, (size_t)e->key.n_tokens * sizeof(int32_t)) != 0) {
                /* The payload loaded but is not the pinned prefix: drop it. */
                p36_session_invalidate(slot->session);
                server_log(P36_LOG_KVCACHE,
                           "p36-server: ram kv pool rejected: loaded token history mismatch");
            } else {
                /* The lookup keyed on exact token IDs, but the prompt continues
                 * as text: re-tokenize only the suffix after the rendered
                 * prefix bytes (BPE may merge across the boundary), the same
                 * way the disk cache builds its effective prompt. */
                size_t text_len = 0;
                char *text = render_tokens_text(s->engine, toks, &text_len);
                if (text && byte_prefix_match(req->prompt_text, strlen(req->prompt_text),
                                              text, text_len)) {
                    build_prompt_from_exact_prefix_and_text_suffix(
                        s->engine, toks, req->prompt_text + text_len, effective_prompt);
                    loaded = (int)e->key.n_tokens;
                    slot->continued_last_store_tokens = loaded;
                    server_log(P36_LOG_KVCACHE,
                               "p36-server: ram kv pool hit tokens=%d payload=%.2f MiB hits=%llu",
                               loaded, (double)e->payload_bytes / (1024.0 * 1024.0),
                               (unsigned long long)e->hits);
                } else {
                    /* The exact token prefix still matches, so the normal sync
                     * reuses it; only the text-suffix rebuild is skipped. */
                    server_log(P36_LOG_KVCACHE,
                               "p36-server: ram kv pool tokens=%d kept, rendered prefix is not a byte prefix of the prompt",
                               (int)e->key.n_tokens);
                }
                free(text);
            }
        }
        if (fp) fclose(fp);
    } else if (g_log_level >= 2 && why != P36_RAMKV_NO_ENTRY) {
        server_log(P36_LOG_KVCACHE, "p36-server: ram kv pool miss: %s",
                   p36_ramkv_match_name(why));
    }
    pthread_mutex_unlock(&s->kv_mu);
    pthread_mutex_unlock(&s->inference_mu);
    server_prefill_leave(s);
    return loaded;
}

/* Only the local head has the logits needed to retry a candidate. `own` is the
 * request's copy of the language, with the prompt and the output format filled in. */
static struct reply_language *reply_sampling_language(const request *r, bool head_remote,
                                                      const p36_json_state *json,
                                                      struct reply_language *own) {
    if (head_remote || r->n_bias || !r->response_language) return NULL;
    *own = *r->response_language;
    own->prompt = r->prompt_text;
    own->json = r->json_mode ? json : NULL;
    own->begun = own->json != NULL;
    /* JSON gets no language instruction. When the prompt has no text in the selected language, the model
     * may write English, and rejecting it word by word only garbles it. */
    own->hold_words = own->json && !(own->prompt && reply_has_script(own->prompt, strlen(own->prompt), own->scripts));
    return own;
}

/* Decide before the schema consumes the token, for both the pick and the drafts. */
static struct reply_language *reply_token_language(struct reply_language *lang, const p36_js_state *schema) {
    return lang && p36_js_text_fixed(schema) ? NULL : lang;
}

/* JSON validity has priority over the language: a retried candidate must also keep the active JSON state
 * valid. A NULL piece asks about the end of the answer, which needs a complete object. */
static bool reply_retry_json_ok(bool json_active, const p36_json_state *jst, bool js_active,
                                const p36_js_state *sst, const char *piece, size_t len) {
    if (!piece) return (!json_active || p36_json_complete(jst)) && (!js_active || p36_js_complete(sst));
    if (json_active) return p36_json_try(jst, piece, len, NULL);
    if (js_active) return p36_js_try(sst, piece, len, NULL);
    return true;
}

/* A block can leave greedy tool syntax or acquire a repeat penalty before
 * reaching prose. In either case the next row used a different sampler. */
static bool reply_sampler_changed(const request *r, bool greedy_tool_syntax,
                                  bool nudged, float repeat_penalty) {
    return (greedy_tool_syntax && (r->temperature > 0.0f || r->presence_penalty != 0.0f ||
                                   r->frequency_penalty != 0.0f || r->repeat_penalty != 1.0f)) ||
           (nudged && repeat_penalty < SERVER_THINK_LOOP_REPEAT_PENALTY);
}

/* The leading token already went through the bounded retry loop. It must
 * advance even if the loop fell back to the original, mismatching token.
 * A later row may be the first prose after a think or tool boundary. */
static bool reply_keep_piece(struct reply_language *lang, struct reply_code *code,
                             bool in_think, qwen_tool_decode_state tool, int depth,
                             const buf *text, const char *piece, size_t len) {
    if (!lang || in_think || qwen_tool_decode_state_is_tool(tool)) return true;
    if (depth > 0) {
        size_t safe = utf8_stream_safe_len(text->ptr, 0, text->len, false);
        reply_note_output(lang, text->ptr, safe);
        if (!piece || reply_piece_mismatch(lang, *code, text->ptr ? text->ptr + safe : "",
                                           text->len - safe, piece, len)) return false;
    }
    if (piece) {
        for (size_t i = 0; i < len; i++) reply_code_byte(code, piece[i]);
    }
    return true;
}

/* Pin the live checkpoint as a pool snapshot.  The slot must sit exactly on
 * the first `n` tokens of `prompt` (callers prefill to the boundary first,
 * the same forward-only pattern as the disk cache store).  Snapshots are
 * immutable: a full or over-budget pool refuses the capture and the request
 * continues unchanged. */
static void server_ramkv_capture(server *s, server_slot *slot,
                                 const p36_tokens *prompt, int n) {
    if (!server_ramkv_active(s) || !slot || !prompt || n <= 0 || prompt->len < n) return;
    const int quant_bits = p36_engine_routed_quant_bits(s->engine);
    if (!kv_quant_bits_valid(quant_bits)) return;
    server_prefill_enter(s, slot);
    pthread_mutex_lock(&s->inference_mu);
    pthread_mutex_lock(&s->kv_mu);
    server_ramkv_sync_qpool_epoch(s);
    const p36_tokens *live = p36_session_tokens(slot->session);
    if (!live || live->len != n ||
        memcmp(live->v, prompt->v, (size_t)n * sizeof(int)) != 0) {
        server_log(P36_LOG_KVCACHE,
                   "p36-server: ram kv pool capture skipped tokens=%d: live checkpoint is at %d",
                   n, live ? live->len : -1);
    } else {
        p36_ramkv_key key;
        p36_ramkv_key_init(&key, s->ramkv_ident, (uint32_t)quant_bits,
                           (uint32_t)p36_engine_cache_type_k(s->engine),
                           (uint32_t)p36_engine_cache_type_v(s->engine),
                           p36_engine_prefill_chunk(s->engine),
                           prompt->v, (uint32_t)n);
        char *buf = NULL;
        size_t buf_len = 0;
        char err[160] = {0};
        FILE *fp = open_memstream(&buf, &buf_len);
        int rc = fp ? p36_session_save_payload_ram(slot->session, fp, err, sizeof(err)) : 1;
        if (fp && fclose(fp) != 0) rc = 1;
        if (rc != 0 || buf_len == 0) {
            server_log(P36_LOG_KVCACHE, "p36-server: ram kv pool capture failed tokens=%d: %s",
                       n, err[0] ? err : "empty payload");
            free(buf);
        } else {
            /* pool_put takes ownership of buf only on success */
            const p36_ramkv_store_result r =
                p36_ramkv_pool_put(&s->ramkv, &key, prompt->v, (uint8_t *)buf, (uint64_t)buf_len);
            if (r == P36_RAMKV_STORE_OK) {
                server_log(P36_LOG_KVCACHE,
                           "p36-server: ram kv pool stored tokens=%d payload=%.2f MiB used=%.2f/%.2f MiB",
                           n, (double)buf_len / (1024.0 * 1024.0),
                           (double)s->ramkv.used_bytes / (1024.0 * 1024.0),
                           (double)s->ramkv.budget_bytes / (1024.0 * 1024.0));
            } else {
                server_log(P36_LOG_KVCACHE,
                           "p36-server: ram kv pool capture rejected tokens=%d reason=%s",
                           n, p36_ramkv_store_result_name(r));
                free(buf);
            }
        }
    }
    pthread_mutex_unlock(&s->kv_mu);
    pthread_mutex_unlock(&s->inference_mu);
    server_prefill_leave(s);
}

/* Bytes of the reply that may be streamed now.  Text before a stop string is
 * final, but a character cut right before the stop string is still partial:
 * hold it, as the non-stream reply does (trim near the end of generate_job_inner). */
static size_t stream_send_len(const stop_list *stops, const char *text, size_t text_len,
                              size_t plain_pos, size_t scan_from,
                              bool *hit_stop, size_t *stop_pos) {
    size_t stop_len = 0;
    *hit_stop = stop_list_find_from(stops, text, scan_from, stop_pos, &stop_len);
    size_t n = *hit_stop ? *stop_pos : stop_list_stream_safe_len(stops, text_len);
    if (n > text_len) n = text_len;
    return utf8_stream_safe_len(text, plain_pos, n, false);
}

static void generate_job_inner(server *s, server_slot *slot, job *j) {
    char err[160];
    err[0] = '\0';
    bool continued_vision = request_continue_vision(s, slot, &j->req);
    slot_pending_clear(slot);
    if (continued_vision && request_exceeds_context(&j->req, p36_session_ctx(slot->session))) {
        http_error_context_length_exceeded(j->fd, &j->req, j->req.prompt.len,
                                           p36_session_ctx(slot->session));
        return;
    }
    const bool multimodal = j->req.image_count != 0;
    if ((multimodal || p36_session_has_vision_state(slot->session)) &&
        !p36_session_vision_prefix_matches(slot->session, j->req.images, j->req.image_count)) {
        pthread_mutex_lock(&s->inference_mu);
        p36_session_invalidate(slot->session);
        pthread_mutex_unlock(&s->inference_mu);
    }
    /* Reused prefix KV was computed in another batch: its last bits differ, and a long
     * greedy answer can follow another path.  Benchmarks ask for a clean start. */
    if (j->req.cache_prompt_off) {
        pthread_mutex_lock(&s->inference_mu);
        p36_session_invalidate(slot->session);
        pthread_mutex_unlock(&s->inference_mu);
    }
    const bool kv_on = s->kv.enabled && !j->req.cache_prompt_off && !j->req.disk_cache_off;
    const int old_pos = p36_session_pos(slot->session);
    const int common = p36_session_common_prefix(slot->session, &j->req.prompt);
    trace_cache_diag cache_diag = {0};
    if (s->trace) {
        trace_cache_capture(&cache_diag, p36_session_tokens(slot->session),
                            &j->req.prompt, old_pos, common);
    }
    p36_tokens effective_prompt = {0};
    const p36_tokens *prompt_for_sync = &j->req.prompt;
    int cached = common == old_pos && j->req.prompt.len >= old_pos ? common : 0;
    const char *cache_source = cached > 0 ? "memory-token" : "none";
    int disk_cached = 0;
    char *disk_cache_path = NULL;
    /* Text-prefix reuse strips the reasoning block of the last turn and keeps its sampled tokens in the KV.
     * Inkling-2: the reply would read reasoning the prompt does not have (for example after a tool result).
     * Qwen4: a text-prefix match can keep sampled tokens whose split differs from the prompt's canonical
     * tokenization. Both reuse only the exact token prefix or a snapshot rollback to it. */
    const bool text_reuse = !p36_engine_is_inkling2(s->engine) && !j->req.qwen4 && !j->req.muse;
    if (cached == 0 && !j->req.cache_prompt_off && text_reuse) {
        int text_cached = live_text_prefix_prompt(s, slot, &j->req, &effective_prompt);
        if (text_cached > 0) {
            cached = text_cached;
            cache_source = "memory-text";
            int delta = effective_prompt.len - j->req.prompt.len;
            for (size_t i = 0; i < j->req.image_count; i++) {
                if (j->req.images[i].token_start >= (uint32_t)cached) {
                    int64_t shifted = (int64_t)j->req.images[i].token_start + (int64_t)delta;
                    if (shifted >= 0 && shifted <= INT32_MAX)
                        j->req.images[i].token_start = (uint32_t)shifted;
                }
            }
            prompt_for_sync = &effective_prompt;
        }
    }
    /* Muse-Glimmer keeps KV rows only, so a changed tail is dropped in place. A short match is probably another
     * conversation: leave that one to the disk cache, unless it is too short to be stored. */
    if (cached == 0 && !multimodal && !j->req.cache_prompt_off) {
        const int keep = common < j->req.prompt.len ? common : j->req.prompt.len - 1;
        if ((keep >= old_pos / 2 || old_pos < s->kv.opt.min_tokens) && p36_session_truncate(slot->session, keep)) {
            cached = keep;
            cache_source = "memory-token";
            if (slot->continued_last_store_tokens > keep) slot->continued_last_store_tokens = keep;
        }
    }
    /* Prefer a resident mark even over a potentially longer disk hit: no eviction or payload I/O. */
    if (cached == 0) {
        cached = server_checkpoint_rollback(s, slot, &j->req, old_pos, common, j->req.prompt.len);
        if (cached > 0) cache_source = "memory-mark";
    }
    if (cached == 0) slot->continued_last_store_tokens = 0;
    if (!multimodal && kv_on && cached == 0 && old_pos >= s->kv.opt.min_tokens) {
        /* Loading a disk snapshot replaces the resident slot. Persist the
         * current checkpoint first, otherwise a cache hit for an older prefix
         * would silently discard the newer conversation state. */
        server_kv_store_current(s, slot, "evict");
    }
    const int sys_len = (!multimodal && !j->req.cache_prompt_off &&
                         j->req.kind == REQ_CHAT) ? request_system_boundary(s, &j->req) : 0;
    j->req.sys_ckpt.enabled = kv_on && s->kv.opt.system_checkpoint && j->req.kind == REQ_CHAT;
    j->req.sys_ckpt.tokens = j->req.sys_ckpt.enabled ? sys_len : 0;
    /* RAM KV pool: a pinned system+tools prefix snapshot shared across slots
     * beats a disk load.  Keyed on exact token IDs, so it is safe on every
     * architecture (unlike rendered-text prefix reuse).  Under --qpool it
     * activates automatically when every worker advertises QS_CAP_RAM_CKPT. */
    if (!multimodal && cached == 0 && !j->req.cache_prompt_off &&
        (!s->qpool || p36_pool_ramkv_supported(s->engine)) &&
        server_ramkv_active(s)) {
        const int ram_cached = server_ramkv_try_load(s, slot, &j->req, &effective_prompt);
        if (ram_cached > 0) {
            cached = ram_cached;
            cache_source = "ram-pool";
            prompt_for_sync = &effective_prompt;
        }
    }
    if (!multimodal && cached == 0) {
        const double restore_t0 = now_sec();
        disk_cached = server_kv_try_load(s, slot, &j->req, &effective_prompt,
                                        &disk_cache_path);
        if (disk_cached > 0 && sys_len > 0 && disk_cached == sys_len) {
            j->req.sys_ckpt.hit = true;
            j->req.sys_ckpt.restore_ms = (now_sec() - restore_t0) * 1000.0;
        }
        if (disk_cached > 0) {
            cached = disk_cached;
            cache_source = "disk-text";
            prompt_for_sync = &effective_prompt;
        }
    }
    const int prompt_tokens = prompt_for_sync->len;
    j->req.cached_tokens = cached;
    telemetry_begin_request(s, slot, &j->req, prompt_tokens, cached);
    /* --qpool: per-request MTP. The request field wins over --qpool-mtp. The coordinator needs the
     * answer BEFORE the prefill, because every row of an MTP-on request fills the MTP KV on the last stage. */
    bool req_mtp = false;
    if (s->qpool) {
        req_mtp = j->req.mtp_set ? j->req.mtp : s->qpool_mtp_default;
        if (req_mtp && (multimodal || !p36_pool_spec_supported(s->engine))) req_mtp = false;
        /* response_format on a POOLED head still never speculates: the schema/generic constraint is
         * enforced by the head's own pick (single-node path below keeps MTP on for strict schemas),
         * but a remote last stage only serves the generic JSON pick (QS_CAP_JSON), so pooled MTP
         * stays off under any json_mode (deferred: worker-side schema pick). */
        if (req_mtp && j->req.json_mode) req_mtp = false;
        const bool strict_remote = j->req.json_mode == P36_JSON_MODE_STRICT_SCHEMA && p36_pool_head_remote(s->engine);
        if (strict_remote || (j->req.json_mode && p36_pool_head_remote(s->engine) && !p36_pool_json_supported(s->engine))) {
            /* the last stage did not report QS_CAP_JSON (an older worker), or the schema is strict, which only a local head
             * can enforce: refuse before any prefill or stream header, with the reason in the response body (HTTP 400),
             * instead of answering unconstrained */
            const char *msg = strict_remote ?
                "response_format strict json_schema needs a local head (not --qpool remote)" :
                "response_format with --qpool needs a last-stage worker that serves JSON mode (QS_CAP_JSON)";
            server_log(P36_LOG_GENERATION, "p36-server: %s", msg);
            http_error(j->fd, 400, msg);
            p36_tokens_free(&effective_prompt);
            free(disk_cache_path);
            telemetry_record_interrupted(s, slot, &j->req, prompt_tokens, now_sec());
            return;
        }
        p36_pool_session_set_mtp(slot->session, req_mtp);
        p36_pool_session_set_draft_cap(slot->session, 0u);   /* the worker's own depth unless MTP by load lowers it */
        telemetry_set_mtp(s, slot, req_mtp ? MTP_STATE_ON : MTP_STATE_OFF);
    }
    const double t0 = now_sec();
    uint64_t trace_id = trace_begin(s, j, cached, prompt_tokens, &cache_diag,
                                    cache_source, disk_cached, disk_cache_path);
    free(disk_cache_path);
    /* Every console line of this request starts with its tag, "#57" (or "#57/s0" when batched). */
    static unsigned request_seq;
    char ctx_span[24];
    const unsigned req_id = __atomic_add_fetch(&request_seq, 1u, __ATOMIC_RELAXED);
    if (s->batched_mode) {
        snprintf(ctx_span, sizeof(ctx_span), "#%u/s%d", req_id, slot->id);
    } else {
        snprintf(ctx_span, sizeof(ctx_span), "#%u", req_id);
    }
    char id[96];
    if (j->req.api == API_RESPONSES) {
        responses_random_id(id, sizeof(id), "resp_");
    } else {
        responses_random_id(id, sizeof(id),
                            j->req.kind == REQ_CHAT ? "chatcmpl-" : "cmpl-");
    }
    bool sse_started = false;
    if (j->req.stream && j->req.return_progress && j->req.api == API_OPENAI) {
        if (!sse_headers(j->fd)) {
            server_log(P36_LOG_GENERATION, "%s WARN sse headers failed", ctx_span);
            p36_tokens_free(&effective_prompt);
            telemetry_record_interrupted(s, slot, &j->req, prompt_tokens, t0);
            return;
        }
        sse_started = true;
    }
    server_prefill_progress progress = {
        .srv = s,
        .slot = slot,
        .kind = j->req.kind,
        .prompt_tokens = prompt_tokens,
        .cached_tokens = cached,
        .t0 = t0,
        .stream_progress = sse_started,
        .sse_fd = sse_started ? j->fd : -1,
        .req = &j->req,
        .id = id,
    };
    snprintf(progress.tag, sizeof(progress.tag), "%s", ctx_span);
    log_request_start(ctx_span, &j->req, prompt_tokens, cached);
    p36_session_set_progress(slot->session, server_progress_cb, &progress);
    p36_session_set_cancel(slot->session, server_job_cancel_cb, &j->fd);

    /* System+tools checkpoint: prefill to the end of the system turn, store it,
     * then keep going (same forward-only pattern as the cold store below).  A
     * conversation that restored anything from disk or memory skips this. */
    int sys_built_len = 0;
    if (cached == 0 && sys_len > 0 && kv_on && s->kv.opt.system_checkpoint &&
        sys_len >= s->kv.opt.min_tokens &&
        sys_len < prompt_for_sync->len &&
        prompt_for_sync == &j->req.prompt)
    {
        const double build_t0 = now_sec();
        p36_tokens prefix = {0};
        tokens_copy_prefix(&prefix, prompt_for_sync, sys_len);
        if (server_session_sync(s, slot, &prefix, err, sizeof(err)) != 0) {
            p36_tokens_free(&prefix);
            p36_tokens_free(&effective_prompt);
            p36_session_set_progress(slot->session, NULL, NULL);
    p36_session_set_cancel(slot->session, NULL, NULL);
            trace_event(s, trace_id, "prefill failed: %s", err);
            if (sse_started) {
                if (!progress.sse_failed) {
                    buf eb = {0};
                    buf_puts(&eb, "data: {\"error\":{\"message\":");
                    json_escape(&eb, err[0] ? err : "prefill failed");
                    buf_puts(&eb, ",\"type\":\"server_error\",\"code\":500}}\n\ndata: [DONE]\n\n");
                    (void)send_all(j->fd, eb.ptr, eb.len);
                    buf_free(&eb);
                }
            } else {
                http_error(j->fd, 500, err);
            }
            telemetry_record_interrupted(s, slot, &j->req, prompt_tokens, t0);
            return;
        }
        if (server_kv_store_live_prefix(s, slot, prompt_for_sync, sys_len, "system"))
            kv_cache_note_store(slot, sys_len);
        j->req.sys_ckpt.build_ms = (now_sec() - build_t0) * 1000.0;
        sys_built_len = sys_len;
        p36_tokens_free(&prefix);
    }

    /* RAM KV pool capture: pin the system+tools boundary snapshot for the
     * other slots.  Independent of the disk cache; when no disk system
     * checkpoint ran, prefill to the boundary for the pool alone (same
     * forward-only pattern) and continue to the real prompt afterwards. */
    int ram_built_len = 0;
    if (cached == 0 && !multimodal && !j->req.cache_prompt_off &&
        (!s->qpool || p36_pool_ramkv_supported(s->engine)) &&
        server_ramkv_active(s) && j->req.kind == REQ_CHAT &&
        prompt_for_sync == &j->req.prompt) {
        const int ram_sys = request_system_boundary(s, &j->req);
        if (ram_sys >= SERVER_RAMKV_MIN_PREFIX_TOKENS && ram_sys < prompt_for_sync->len) {
            if (sys_built_len == ram_sys) {
                /* The disk system checkpoint already prefilled to the boundary. */
                server_ramkv_capture(s, slot, prompt_for_sync, ram_sys);
                ram_built_len = ram_sys;
            } else if (sys_built_len == 0) {
                p36_tokens prefix = {0};
                tokens_copy_prefix(&prefix, prompt_for_sync, ram_sys);
                /* Under --qpool, fill MTP KV while capturing the shared system+tools prefix
                 * whenever the pool supports MTP so any later MTP request loading it has no hole. */
                const bool temp_mtp = s->qpool && !req_mtp && s->qpool_mtp_default &&
                                      p36_pool_spec_supported(s->engine);
                if (temp_mtp) p36_pool_session_set_mtp(slot->session, true);
                if (server_session_sync(s, slot, &prefix, err, sizeof(err)) == 0) {
                    server_ramkv_capture(s, slot, prompt_for_sync, ram_sys);
                    ram_built_len = ram_sys;
                }
                if (temp_mtp) p36_pool_session_set_mtp(slot->session, req_mtp);
                p36_tokens_free(&prefix);
                /* A sync failure here is reported by the full sync below. */
            }
        }
    }

    int cold_store_len = 0;
    if (!multimodal && cached == 0 &&
        kv_on &&
        prompt_for_sync->len >= s->kv.opt.min_tokens &&
        s->kv.opt.cold_max_tokens > 0 &&
        prompt_for_sync->len <= s->kv.opt.cold_max_tokens)
    {
        cold_store_len = kv_cache_store_len(&s->kv, prompt_for_sync->len);
        /* The live graph only moves forward: a cold prefix shorter than the
         * system checkpoint we just built would force a full re-prefill. */
        const int built_boundary = sys_built_len > 0 ? sys_built_len : ram_built_len;
        if (built_boundary && cold_store_len <= built_boundary) cold_store_len = 0;
    }

    const bool allow_marks = j->req.kind == REQ_CHAT && j->req.qwen4 && !multimodal &&
                             !j->req.cache_prompt_off && prompt_tokens < p36_session_ctx(slot->session);
    const int sys_mark = allow_marks && sys_len >= 256 && sys_len < prompt_for_sync->len ? sys_len : 0;
    int mark = j->req.kind == REQ_CHAT && text_marks_enabled(&j->req, s->qpool) &&
               prompt_tokens < p36_session_ctx(slot->session) ? request_text_mark(s, prompt_for_sync) : 0;
    if (mark < cached) mark = 0;   /* never back up just to take a mark */
    if (kv_on &&
        cold_store_len >= s->kv.opt.min_tokens &&
        cold_store_len < prompt_for_sync->len)
    {
        p36_tokens prefix = {0};
        tokens_copy_prefix(&prefix, prompt_for_sync, cold_store_len);
        if (server_session_sync_marked_ex(s, slot, &prefix, sys_mark, mark, allow_marks, err, sizeof(err)) != 0) {
            p36_tokens_free(&prefix);
            p36_tokens_free(&effective_prompt);
            p36_session_set_progress(slot->session, NULL, NULL);
    p36_session_set_cancel(slot->session, NULL, NULL);
            trace_event(s, trace_id, "prefill failed: %s", err);
            if (sse_started) {
                if (!progress.sse_failed) {
                    buf eb = {0};
                    buf_puts(&eb, "data: {\"error\":{\"message\":");
                    json_escape(&eb, err[0] ? err : "prefill failed");
                    buf_puts(&eb, ",\"type\":\"server_error\",\"code\":500}}\n\ndata: [DONE]\n\n");
                    (void)send_all(j->fd, eb.ptr, eb.len);
                    buf_free(&eb);
                }
            } else {
                http_error(j->fd, 500, err);
            }
            telemetry_record_interrupted(s, slot, &j->req, prompt_tokens, t0);
            return;
        }
        if (mark <= cold_store_len) mark = 0;
        if (server_kv_store_live_prefix(s, slot, prompt_for_sync, cold_store_len, "cold")) {
            kv_cache_note_store(slot, cold_store_len);
        }
        p36_tokens_free(&prefix);
    }

    int sync_rc = multimodal ? server_session_sync_multimodal(s, slot, prompt_for_sync,
                                   j->req.images, j->req.image_count, err, sizeof(err)) :
                               server_session_sync_marked_ex(s, slot, prompt_for_sync, sys_mark, mark,
                                                             allow_marks, err, sizeof(err));
    if (sync_rc != 0) {
        p36_tokens_free(&effective_prompt);
        p36_session_set_progress(slot->session, NULL, NULL);
    p36_session_set_cancel(slot->session, NULL, NULL);
        trace_event(s, trace_id, "prefill failed: %s", err);
        if (sse_started) {
            if (!progress.sse_failed) {
                buf eb = {0};
                buf_puts(&eb, "data: {\"error\":{\"message\":");
                json_escape(&eb, err[0] ? err : "prefill failed");
                buf_puts(&eb, ",\"type\":\"server_error\",\"code\":500}}\n\ndata: [DONE]\n\n");
                (void)send_all(j->fd, eb.ptr, eb.len);
                buf_free(&eb);
            }
        } else {
            http_error(j->fd, 500, err);
        }
        telemetry_record_interrupted(s, slot, &j->req, prompt_tokens, t0);
        return;
    }
    p36_session_set_progress(slot->session, NULL, NULL);
    p36_session_set_cancel(slot->session, NULL, NULL);
    if (allow_marks && (s->qpool || (mark > 0 && mark < prompt_tokens))) {
        if (server_prefill_enter(s, slot)) {
            if (s->qpool) (void)p36_pool_mark_prompt(slot->session, false);
            else (void)p36_session_mark_pinned(slot->session, false);
            server_prefill_leave(s);
        }
    }
    if (sse_started && progress.sse_failed) {
        server_log(P36_LOG_GENERATION, "%s WARN prompt_progress sse write failed", ctx_span);
        p36_tokens_free(&effective_prompt);
        telemetry_record_interrupted(s, slot, &j->req, prompt_tokens, t0);
        return;
    }
    if (sse_started && !progress.seen) {
        if (!sse_prompt_progress_chunk(j->fd, &j->req, id, prompt_tokens, cached,
                                       prompt_tokens, (now_sec() - t0) * 1000.0)) {
            server_log(P36_LOG_GENERATION, "%s WARN prompt_progress sse write failed", ctx_span);
            p36_tokens_free(&effective_prompt);
            telemetry_record_interrupted(s, slot, &j->req, prompt_tokens, t0);
            return;
        }
    }
    /* Read now: decode steps sync this slot again and overwrite it.  A vision
     * mark rollback reuses more than the request's cache lookup saw. */
    const int prompt_reused = multimodal && slot->vision_reused > cached ? slot->vision_reused : cached;
    if (cold_store_len == prompt_for_sync->len) {
        if (server_kv_store_live_prefix(s, slot, prompt_for_sync, cold_store_len, "cold")) {
            kv_cache_note_store(slot, cold_store_len);
        }
    }

    bool structured_stream = request_uses_structured_stream(&j->req);
    anthropic_stream anthropic_live = {0};
    openai_stream openai_live = {0};
    const bool openai_live_chat = request_uses_openai_live_stream(&j->req);
    if (j->req.stream) {
        if (!sse_started && !sse_headers(j->fd)) {
            server_log(P36_LOG_GENERATION, "%s WARN sse headers failed", ctx_span);
            p36_tokens_free(&effective_prompt);
            telemetry_record_interrupted(s, slot, &j->req, prompt_tokens, t0);
            return;
        }
        if (j->req.api == API_ANTHROPIC &&
            !anthropic_sse_start_live(j->fd, &j->req, id,
                                      prompt_tokens, &anthropic_live)) {
            server_log(P36_LOG_GENERATION, "%s WARN anthropic stream start failed", ctx_span);
            p36_tokens_free(&effective_prompt);
            telemetry_record_interrupted(s, slot, &j->req, prompt_tokens, t0);
            return;
        }
        if (j->req.api == API_OPENAI && j->req.kind == REQ_CHAT &&
            !sse_chunk(j->fd, &j->req, id, NULL, NULL)) {
            server_log(P36_LOG_GENERATION, "%s WARN openai role chunk failed", ctx_span);
            p36_tokens_free(&effective_prompt);
            telemetry_record_interrupted(s, slot, &j->req, prompt_tokens, t0);
            return;
        }
        if (openai_live_chat) openai_stream_start(&j->req, &openai_live);
    }

    buf text = {0};
    struct reply_code reply_code = {0};
    const bool guard_answer = answer_guard_enabled(&j->req);
    struct answer_loop answer_loop;
    if (guard_answer) answer_loop = (struct answer_loop){0};
    p36_tokens generated_tokens = {0};
    size_t plain_stream_pos = 0;
    size_t stop_scan_from = 0;
    const char *finish = "length";
    int completion = 0;
    int max_tokens = j->req.max_tokens;
    int room = p36_session_ctx(slot->session) - p36_session_pos(slot->session);
    bool saw_tool_start = false;
    bool saw_tool_end = false;
    bool saw_orphan_tool_end = false;
    size_t tool_scan_from = 0;
    int next_tool_progress = 128;
    int next_decode_log = 50;
    uint64_t rng = j->req.seed;
    if (!rng && !random_bytes(&rng, sizeof(rng)))
        rng = ((uint64_t)time(NULL) << 32) ^ (uint64_t)(uintptr_t)j;
    if (!rng) rng = UINT64_C(0x9e3779b97f4a7c15);
    if (max_tokens < 0) max_tokens = 0;
    if (max_tokens > room) max_tokens = room;
    trace_event(s, trace_id, "prefill done; decode_max=%d ctx_room=%d", max_tokens, room);
    const double decode_t0 = now_sec();
    double first_tok_t = 0.0;
    double rewind_s = 0.0;
    double last_decode_log_t = decode_t0;
    double debug_last_tok_t = decode_t0;
    int last_decode_log_completion = 0;
    thinking_state thinking = thinking_state_from_prompt(&j->req);
    /* Agent controls: independent thinking and action phases, and an
     * execution boundary at the first complete tool call. */
    agent_action_leak *leak = xmalloc(sizeof(*leak));
    memset(leak, 0, sizeof(*leak));
    int thinking_tokens = 0;
    int effective_thinking_budget = j->req.thinking_budget;
    bool effective_thinking_budget_hard = j->req.thinking_budget_hard;
    if (effective_thinking_budget == 0 && j->req.kind == REQ_CHAT &&
        p36_think_mode_enabled(j->req.think_mode)) {
        effective_thinking_budget = server_default_thinking_budget(max_tokens);
        effective_thinking_budget_hard = effective_thinking_budget > 0;
        if (effective_thinking_budget > 0) {
            trace_event(s, trace_id,
                        "auto thinking_budget=%d (reserve=%d of max_tokens=%d)",
                        effective_thinking_budget,
                        max_tokens - effective_thinking_budget,
                        max_tokens);
        }
    }
    int think_close_id = -1;
    /* Resolve the close token even without a budget: the loop guard needs it to
     * end a thinking phase the model cannot leave on its own. */
    if (effective_thinking_budget > 0 ||
        (j->req.kind == REQ_CHAT && p36_think_mode_enabled(j->req.think_mode))) {
        p36_tokens close = {0};
        p36_tokenize_rendered_chat(s->engine,
                                   j->req.inkling2 ? "<|end_message|>" : j->req.muse ? "<|eom|>" : "</think>",
                                   &close);
        if (close.len == 1) think_close_id = close.v[0];
        p36_tokens_free(&close);
    }
    enum {
        INK_OUT_IDLE = 0,
        INK_OUT_AFTER_MSG_MODEL,
        INK_OUT_IN_THINKING,
        INK_OUT_IN_TEXT,
        INK_OUT_IN_TOOL_JSON,
    } ink_state = INK_OUT_IDLE;
    bool ink_think_open = j->req.inkling2 && j->req.kind == REQ_CHAT &&
                          p36_think_mode_enabled(j->req.think_mode);
    mg_output mg;
    mg_output_init(&mg, &j->req);
    buf ink_raw_tools = {0};
    buf ink_pending_msg = {0};
    const bool thinking_gates_tool_markers = p36_think_mode_enabled(j->req.think_mode);
    bool tool_scan_waiting_for_think_close =
        thinking_gates_tool_markers && thinking.inside;
    size_t think_recovery_scan_from = 0;
    /* Thinking self-loop guard. Greedy decode can lock onto a degenerate token
     * cycle ("#? #? #? ...") right after it re-reads a list, and then spends
     * the whole thinking budget on it; the FINAL answer is then built from the
     * unfinished list. The first hit raises repeat_penalty to the value measured
     * to clear the cycle, which keeps thinking open so the work completes. If
     * the cycle survives the nudge, close thinking instead of feeding it. */
    agent_repetition_detector think_loop = {0};
    bool think_loop_nudged = false;
    bool think_loop_close = false;
    int think_loop_bytes_since_nudge = 0;
    qwen_tool_decode_tracker qwen_tool_tracker;
    qwen_tool_decode_tracker_init(&qwen_tool_tracker);

    /* Head on the last stage (--qpool): this engine has no logits. A token is selected and then evaluated together
     * with the selection of the NEXT one (server_remote_select), so it stays pending across the text handling below and
     * the loop decides the next sampler settings before the pending token is in the session. Same selection, same
     * order; the pending token after the loop is evaluated at the end, so the session ends where it would have.
     * head_remote is false on every path without --qpool: pend stays -1 and every line below reads as before. */
    const bool head_remote = s->qpool && p36_pool_head_remote(s->engine);
    int retry_token = -1;   /* first discarded local draft, already sampled */
    int pend = -1;
    bool session_dropped = false;
    bool mid_gen_marked = false;   /* one mid-gen GDN snapshot at </think> or pre-<tool_call> for fast tool canonicalization */
    /* Pooled MTP: a cycle verifies [t0, d1..dk] in one pool step and returns the committed tokens, the
     * next t0 and its drafts. pool_spec is false unless this request runs MTP on a pool that can. In this mode `pend`
     * stays -1 (everything before t0 is evaluated) and spec_have says t0 and the drafts below are already chosen. */
    bool pool_spec = head_remote && req_mtp && !multimodal && p36_pool_spec_supported(s->engine);
    /* MTP by load (--qpool-mtp-load, rebase/mtp_by_load/DESIGN.md section 2): an MTP-eligible request switches between
     * plain steps (k = 0) and spec cycles (k > 0) at the top of each iteration, k from the active decode streams. Its
     * plain steps keep filling the MTP KV (q4p_mtp), so a switch back to spec needs no catch-up. ml_on = false: the
     * request is in fixed mode (the table is off, or a hole ended MTP for it). */
    bool ml_on = pool_spec && s->qpool_mtp_load.on;
    int ml_k = P36_MTP_LOAD_D;
    bool ml_seen = false;
    p36_mtp_load_state mls;
    memset(&mls, 0, sizeof(mls));
    p36_mtp_load_force mlf;
    if (ml_on) server_mtp_load_force_for_request(s, &mlf);
    else memset(&mlf, 0, sizeof(mlf));
    if (ml_on) pool_spec = false;   /* the first decision starts spec mode when k > 0 */
    p36_mtp_adapt_state mta;
    {
        const char *ae = getenv("P36_MTP_ADAPT");
        const int adapt_on = head_remote && req_mtp && !multimodal && p36_pool_spec_supported(s->engine) &&
                             !s->qpool_parity && !getenv("P36_VK_STRICT_PARITY") && mlf.n == 0 &&
                             (ae && ae[0] && ae[0] != '0');
        const int w_draft = p36_pool_mtp_draft_tokens(s->engine);
        p36_mtp_adapt_init(&mta, adapt_on, w_draft > 1 ? w_draft - 1 : 0);
    }
    uint32_t spec_cycles = 0, spec_drafted = 0, spec_accepted = 0;
    bool spec_hole = false;
    bool spec_have = false;
    int spec_t0 = -1, spec_close_rank = 0, spec_n_draft = 0;   /* the cycle's next t0, its think-close rank, its draft count */
    int spec_drafts[P36_POOL_SPEC_MAX_DRAFT];
    uint64_t spec_rng_acc = 0, spec_rng_smp = 0;   /* rng before / after S_last sampled spec_t0 */
    /* response_format. json_mode 0 leaves every line below on its old path. */
    p36_json_state json_st;
    p36_json_init(&json_st);
    bool json_done = false;
    /* Strict JSON Schema (json_mode == P36_JSON_MODE_STRICT_SCHEMA): a byte-level schema FSM
     * (src/p36_json_schema.h) constrains every token, and UNLIKE the generic json_object mode it
     * keeps MTP speculative decoding ENABLED on the single-node path: each committed verify-batch
     * token is walked through the FSM below, with a compact per-draft-depth rollback snapshot
     * (FSM state + session position, NOT a KV copy) paired with p36_session_rewind, so a draft
     * that would violate the schema is cut at the last FSM-valid depth and the session rewound
     * there (see the snapshot contract in p36_json_schema.h). */
    p36_js_state js_st;
    memset(&js_st, 0, sizeof(js_st));
    bool js_done = false, js_cut = false;
    int js_blocked_at = -1;   /* session position of the last schema cut: no spec cycle AT this pos */
    int js_cut_pos = -1;
    p36_js_snapshot js_snaps[P36_POOL_SPEC_MAX_VERIFY];   /* per draft depth, sized like toks[] */
    if (j->req.json_mode == P36_JSON_MODE_STRICT_SCHEMA && j->req.json_schema)
        p36_js_init(&js_st, j->req.json_schema);
    struct reply_language own_lang;
    struct reply_language *reply_lang = reply_sampling_language(&j->req, head_remote,
                                                                js_st.sch ? &js_st.g : &json_st, &own_lang);
    if (j->req.json_mode)
        server_log(P36_LOG_GENERATION, "p36-server: response_format %s%s",
                   j->req.json_mode == P36_JSON_MODE_STRICT_SCHEMA ? "json_schema strict" :
                   j->req.json_mode == 2 ? "json_schema" : "json_object",
                   j->req.json_mode == P36_JSON_MODE_STRICT_SCHEMA ?
                       ": schema enforced (supported subset), MTP stays on" :
                   j->req.json_mode == 2 ? ": schema NOT enforced, constraining to a valid JSON object only" : "");
    server_generation_enter(s);
    while (!g_stop_requested && completion < max_tokens &&
           p36_session_pos(slot->session) + (pend >= 0 ? 1 : 0) < p36_session_ctx(slot->session)) {
        js_cut = false;   /* per-iteration: set by the walk below when a draft violates the schema */
        js_cut_pos = -1;
        if (server_client_gone(j->fd)) {
            finish = "error";
            snprintf(err, sizeof(err), "client disconnected");
            trace_event(s, trace_id, "client disconnected after %d generated tokens", completion);
            break;
        }
        if (head_remote && j->req.json_mode && !p36_pool_json_supported(s->engine)) {
            /* response_format picks each token against the logits. With --qpool the logits stay on the last stage, which
             * runs the pick when it serves JSON mode (QS_CAP_JSON). An older worker cannot: the request is refused
             * instead of answered unconstrained. */
            finish = "error";
            snprintf(err, sizeof(err), "response_format with --qpool needs a last-stage worker that serves JSON mode");
            break;
        }
        if (head_remote && j->req.json_mode == P36_JSON_MODE_STRICT_SCHEMA) {
            /* The schema FSM runs on the head; a remote last stage only serves the generic JSON
             * pick (QS_CAP_JSON), so a strict schema cannot be enforced there. Refuse instead of
             * answering unconstrained (deferred: worker-side schema pick). */
            finish = "error";
            snprintf(err, sizeof(err), "response_format strict json_schema needs a local head (not --qpool remote)");
            break;
        }
        qwen_tool_decode_state qwen_tool_state = j->req.kind == REQ_CHAT && j->req.has_tools ?
            qwen_tool_tracker.decode : QWEN_TOOL_DECODE_OUTSIDE;
        const bool in_tool_call = qwen_tool_decode_state_is_tool(qwen_tool_state);
        if (!(j->req.kind == REQ_CHAT && j->req.has_tools && (saw_tool_start || in_tool_call))) {
            kv_cache_maybe_store_continued(s, slot);
        }
        float temperature, top_p, min_p;
        int top_k;
        request_sampling(&j->req, &temperature, &top_k, &top_p, &min_p);
        const bool greedy_tool_syntax = in_tool_call &&
            !qwen_tool_decode_state_uses_payload_sampling(qwen_tool_state);
        if (greedy_tool_syntax) temperature = 0.0f;
        float presence_penalty = j->req.presence_penalty;
        float frequency_penalty = j->req.frequency_penalty;
        float repeat_penalty = j->req.repeat_penalty;
        if (in_tool_call && !qwen_tool_decode_state_uses_payload_sampling(qwen_tool_state)) {
            presence_penalty = 0.0f;
            frequency_penalty = 0.0f;
            repeat_penalty = 1.0f;
        }
        /* Tool-call syntax stays unbiased. After a thinking loop the penalty is
         * kept for the rest of the turn: the model has just shown it will sit on
         * a cycle, and the answer is written from the same context. */
        if (think_loop_nudged && !in_tool_call && repeat_penalty < SERVER_THINK_LOOP_REPEAT_PENALTY)
            repeat_penalty = SERVER_THINK_LOOP_REPEAT_PENALTY;
        /* Tool-call syntax is decoded greedily and unbiased, like the penalties. */
        const p36_logit_bias bias = {j->req.bias_ids, j->req.bias_vals,
            in_tool_call && !qwen_tool_decode_state_uses_payload_sampling(qwen_tool_state) ?
            0 : j->req.n_bias};
        int close_rank = 0, remote_close_limit = 0;
        const bool in_think_now = pend >= 0 ? p36_session_in_think_with(slot->session, pend) :
                                              p36_session_in_think(slot->session);
        const bool hard_think_close = think_close_id >= 0 && in_think_now &&
            (think_loop_close ||
             (effective_thinking_budget_hard && thinking_tokens >= effective_thinking_budget));
        if (!hard_think_close && think_close_id >= 0 && in_think_now) {
            /* A hard budget (top-level thinking_budget or server auto-reserve) follows
             * the local agent's schedule: soft close bias from 75%, forced at 100%. */
            const int hb = effective_thinking_budget;
            const bool hard = effective_thinking_budget_hard;
            const int soft_start = hard ? (hb <= 1 ? hb : (int)(((int64_t)hb * 3) / 4)) : hb;
            const int basis = hard ? thinking_tokens : completion;
            int limit = p36_think_close_rank_limit(basis, soft_start);
            if (limit > 0 && basis == soft_start)
                trace_event(s, trace_id, "thinking closure ranking starts at token=%d",
                            basis);
            if (limit > 0 && head_remote) remote_close_limit = limit;   /* ranked on the last stage */
            else if (limit > 0)
                close_rank = p36_session_token_rank(slot->session, think_close_id, limit);
        }
        if (ml_on && head_remote) {
            /* MTP by load: k for this iteration. lpos counts the pending token, so it grows every iteration and a
             * forced schedule (P36_QPOOL_MTP_LOAD_FORCE, the gate's replay arm) hits the logged positions exactly. */
            const uint32_t lpos = (uint32_t)(p36_session_pos(slot->session) + (pend >= 0 ? 1 : 0));
            if (!ml_seen) p36_mtp_load_force_anchor(&mlf, lpos);   /* "+N:K" schedules start at the first decision */
            const int streams = server_active_decode_streams(s);
            const int k = server_mtp_load_k(s, streams, lpos, &mlf);
            const int was_spec = mls.spec, prev_k = mls.k;
            const int act = p36_mtp_load_decide(&mls, k, pend >= 0, spec_have, !hard_think_close && remote_close_limit == 0);
            ml_k = k;
            if (k != 0) {
                const int w_draft = p36_pool_mtp_draft_tokens(s->engine);
                const int k_eff = p36_mtp_adapt_effective_k(&mta, k);
                p36_pool_session_set_draft_cap(slot->session, p36_mtp_load_draft_cap(k_eff, w_draft));
            }
            if (act == P36_ML_TO_PLAIN || (act == P36_ML_PLAIN && was_spec)) {
                pool_spec = false;
                telemetry_set_mtp(s, slot, MTP_STATE_OFF);
            } else if (act == P36_ML_TO_SPEC_START) {
                pool_spec = true;
                telemetry_set_mtp(s, slot, MTP_STATE_ON);
            } else if (act == P36_ML_TO_SPEC_STEP) {
                /* The pending plain token goes through ONE 1-row spec step: it is evaluated, the next token is sampled
                 * (as the plain step would: same settings, same rng; n_gen excludes pend, the step adds its row) and
                 * drafted for. The budget counts pend's row, as a cycle's budget counts t0. */
                p36_remote_sample rq1 = {
                    temperature, top_p, min_p, presence_penalty, frequency_penalty, repeat_penalty, top_k,
                    -1, 0, (int)generated_tokens.len - 1, j->req.ignore_eos, bias, rng, false, {0} };
                p36_pool_spec_result sr1;
                const int one = pend;
                const int src1 = server_spec_step(s, slot, &one, 1, &rq1, (uint32_t)(max_tokens - completion + 1), &sr1,
                                                  err, sizeof(err));
                if (src1 == -2) {   /* MTP KV hole (a fill-less step): this request stays plain, fixed mode */
                    telemetry_set_mtp(s, slot, MTP_STATE_OFF_HOLE);
                    trace_event(s, trace_id, "mtp off: prefix filled without MTP");
                    spec_hole = true;
                    req_mtp = false;
                    pool_spec = false;
                    ml_on = false;
                    err[0] = '\0';
                } else if (src1 != 0 || sr1.commit_n != 1) {
                    finish = "error";
                    if (!err[0]) snprintf(err, sizeof(err), "mtp load: switch step failed");
                    break;
                } else {
                    spec_cycles++;
                    pend = -1;
                    rng = sr1.rng_after;
                    spec_have = true;
                    spec_t0 = sr1.next_t0;
                    spec_rng_acc = sr1.rng_accepted;
                    spec_rng_smp = sr1.rng_sampled;
                    spec_close_rank = sr1.close_rank;
                    spec_n_draft = sr1.n_draft > P36_POOL_SPEC_MAX_DRAFT ? P36_POOL_SPEC_MAX_DRAFT : sr1.n_draft;
                    if (spec_n_draft > 0) memcpy(spec_drafts, sr1.drafts, (size_t)spec_n_draft * sizeof(int));
                    pool_spec = true;
                    telemetry_set_mtp(s, slot, MTP_STATE_ON);
                }
            }
            /* every change of k and the first decision: the gate rebuilds a replay schedule from these lines */
            if (k != prev_k || !ml_seen) {
                ml_seen = true;
                trace_event(s, trace_id, "mtp load: pos=%u streams=%d k=%d action=%d", lpos, streams, k, act);
                if (server_mtp_load_log_enabled())
                    server_log(P36_LOG_DEFAULT, "p36-server: mtp-load prompt=%d pos=%u streams=%d k=%d action=%d", prompt_tokens,
                               lpos, streams, k, act);
            }
        } else if (head_remote && pool_spec && mta.on) {
            const int w_draft = p36_pool_mtp_draft_tokens(s->engine);
            p36_pool_session_set_draft_cap(slot->session, p36_mtp_load_draft_cap(mta.cur_k, w_draft));
        }
        int token;
        int blk_n_draft = 0;   /* drafts that go with `token` into this iteration's spec cycle, in spec_drafts */
        int draft_for = -1;    /* the token S_last drafted for this iteration (-1: none) */
        uint64_t rng_acc = 0, rng_smp = 0;
        /* response_format on the last stage: the rule of json_active below, with in_think_now for the session (the
         * pending token is not in it yet); the think-close rank is checked by the last stage. Never with pool_spec. */
        const bool json_remote = head_remote && j->req.json_mode && !in_think_now && !hard_think_close &&
                                 !in_tool_call && !greedy_tool_syntax;
        p36_remote_sample_result jres;
        memset(&jres, 0, sizeof(jres));
        bool json_active = false, js_active = false;   /* set in the local branch: the head has no logits otherwise */
        struct reply_language *token_lang = reply_lang;
        if (head_remote) {
            p36_remote_sample rq = {
                temperature, top_p, min_p, presence_penalty, frequency_penalty, repeat_penalty, top_k,
                remote_close_limit > 0 ? think_close_id : -1, remote_close_limit, (int)generated_tokens.len,
                j->req.ignore_eos, bias, rng, false, {0} };
            rq.json = json_remote;
            if (json_remote) rq.json_st = json_st;
            if (pool_spec && spec_have) {
                /* t0 was sampled by the last cycle, with the settings of that cycle. A forced think close replaces it
                 * (and drops its drafts: they follow the old t0), as it does on the plain path. */
                token = hard_think_close ? think_close_id : spec_close_rank > 0 ? think_close_id : spec_t0;
                close_rank = hard_think_close ? 0 : spec_close_rank;
                blk_n_draft = hard_think_close || spec_close_rank > 0 ? 0 : spec_n_draft;
                draft_for = spec_t0; rng_acc = spec_rng_acc; rng_smp = spec_rng_smp;
                spec_have = false;
            } else if (spec_have) {
                /* MTP by load, spec -> plain: the last cycle sampled t0; it is this iteration's token and goes through a
                 * plain step (batchable). Its drafts are dropped, so the rng is the one right after t0's sample (before
                 * the drafts), or the unsampled one when a hard close replaces t0 (nothing was sampled for it). */
                token = hard_think_close ? think_close_id : spec_close_rank > 0 ? think_close_id : spec_t0;
                close_rank = hard_think_close ? 0 : spec_close_rank;
                rq.rng = hard_think_close ? spec_rng_acc : spec_rng_smp;
                spec_have = false;
            } else if (pool_spec && !hard_think_close) {
                /* first token after the prefill, or after a plain step: sample and draft on the last stage */
                p36_pool_spec_result sr;
                /* the budget (max_tokens - completion, the single-node max_tokens argument) sets the draft depth */
                int src = server_spec_start(s, slot, &rq, (uint32_t)(max_tokens - completion), &sr, err, sizeof(err));
                if (src == -2) {
                    /* soft refusal: the MTP KV has a hole, decode this request plain from here (design 2.4) */
                    telemetry_set_mtp(s, slot, MTP_STATE_OFF_HOLE);
                    trace_event(s, trace_id, "mtp off: prefix filled without MTP");
                    spec_hole = true;
                    req_mtp = false;
                    pool_spec = false;
                    ml_on = false;
                    err[0] = '\0';
                    token = server_remote_select(s, slot, pend, false, think_close_id, &rq, &close_rank, &jres,
                                                 err, sizeof(err));
                } else if (src != 0) {
                    token = -1;
                } else {
                    token = sr.next_t0;
                    close_rank = sr.close_rank;
                    rq.rng = sr.rng_after;
                    blk_n_draft = sr.n_draft;   /* drafted for next_t0, which is the think close when it was ranked */
                    draft_for = sr.next_t0; rng_acc = sr.rng_accepted; rng_smp = sr.rng_sampled;
                    if (blk_n_draft > 0) memcpy(spec_drafts, sr.drafts, (size_t)blk_n_draft * sizeof(int));
                }
                if (token >= 0 && close_rank > 0) token = think_close_id;
            } else {
                token = server_remote_select(s, slot, pend, hard_think_close, think_close_id, &rq, &close_rank, &jres,
                                             err, sizeof(err));
                pend = -1;
            }
            if (token < 0) {
                finish = "error";
                if (!err[0]) snprintf(err, sizeof(err), "failed to select a token");
                break;
            }
            rng = rq.rng;
            if (json_remote && close_rank == 0) {
                /* the last stage ran the json_active pick below: same checks, same order */
                if (!jres.json_ok) {
                    finish = "error";
                    snprintf(err, sizeof(err), "json mode: the last stage returned no JSON state");
                    break;
                }
                if (jres.json_how == 3 && !p36_json_complete(&jres.json_st)) {
                    finish = "error";
                    snprintf(err, sizeof(err), "json mode: no token continues the JSON object");
                    break;
                }
                if (jres.json_how != 0)
                    trace_event(s, trace_id, "json mode: sampler token rejected, picked %d (%s)", token,
                                jres.json_how == 1 ? "top64" : jres.json_how == 2 ? "full scan" : "end of answer");
                /* The server owns the JSON state: it advances its own copy over the returned token's text and checks it
                 * against the worker's. The worker keeps no JSON state (the state rides in every STEP), so a rollback or
                 * a reconnect needs no worker-side restore. EOS (how 3) leaves the state as it was, as on a single node. */
                if (jres.json_how != 3) {
                    p36_json_state mine;
                    size_t tn = 0;
                    json_st.ws = 0;   /* not on the wire: the worker cannot know the length of the whitespace run */
                    char *tt = p36_token_text(s->engine, token, &tn);
                    const bool ok = tt && p36_json_try(&json_st, tt, tn, &mine) && p36_json_state_eq(&mine, &jres.json_st);
                    free(tt);
                    if (!ok) {
                        finish = "error";
                        snprintf(err, sizeof(err), "json mode: the last stage's JSON state disagrees with token %d", token);
                        break;
                    }
                    json_st = mine;
                } else if (!p36_json_state_eq(&json_st, &jres.json_st)) {
                    finish = "error";
                    snprintf(err, sizeof(err), "json mode: the last stage changed the JSON state on EOS");
                    break;
                }
                if (p36_json_complete(&json_st)) json_done = true;
            }
        } else {
            const bool mg_no_json = j->req.muse && mg.st != MG_USER;   /* only the answer itself is JSON */
            json_active = !head_remote && !mg_no_json && j->req.json_mode && j->req.json_mode != P36_JSON_MODE_STRICT_SCHEMA &&
                          !p36_session_in_think(slot->session) && !hard_think_close &&
                          close_rank == 0 && !in_tool_call && !greedy_tool_syntax;
            js_active = !head_remote && !mg_no_json && j->req.json_mode == P36_JSON_MODE_STRICT_SCHEMA && j->req.json_schema &&
                        !p36_session_in_think(slot->session) && !hard_think_close &&
                        close_rank == 0 && !in_tool_call && !greedy_tool_syntax;
            token = close_rank > 0 || hard_think_close ? think_close_id :
                retry_token >= 0 ? retry_token :
                p36_session_sample_penalized(
                    slot->session, temperature, top_k, top_p, min_p,
                    generated_tokens.v, generated_tokens.len,
                    presence_penalty, frequency_penalty, repeat_penalty, &bias, &rng);
            retry_token = -1;
            if (js_active) token_lang = reply_token_language(reply_lang, &js_st);
            if (token_lang && token >= 0 && !in_think_now && !in_tool_call) {
                size_t safe = utf8_stream_safe_len(text.ptr, 0, text.len, false);
                const char *tail = text.ptr ? text.ptr + safe : "";
                size_t pending = text.len - safe;
                reply_note_output(token_lang, text.ptr, safe);
                int candidate = token;
                enum { MAX_RETRIES = 8 };
                int rejected[MAX_RETRIES];
                float penalties[MAX_RETRIES];
                for (int i = 0; candidate >= 0; i++) {
                    if (candidate == p36_token_eos(s->engine)) {
                        if (!pending && (i == 0 || reply_retry_json_ok(json_active, &json_st, js_active, &js_st, NULL, 0)))
                            token = candidate;
                        break;
                    }
                    size_t len = 0;
                    char *piece = p36_token_text(s->engine, candidate, &len);
                    /* A retried candidate must also keep the JSON state valid, or the JSON pick below replaces it unchecked. */
                    bool retry = !piece || reply_piece_mismatch(token_lang, reply_code,
                                                              tail, pending, piece, len) ||
                                 (i > 0 && !reply_retry_json_ok(json_active, &json_st, js_active, &js_st, piece, len));
                    /* A JSON string has no room for a gloss, so words are as firm as scripts. */
                    bool strong = pending || !piece || token_lang->json;
                    bool lower = true;   /* a capital can be the start of a name: try less hard */
                    for (size_t k = 0; retry && !strong && k < len; k++) {
                        strong = (unsigned char)piece[k] >= 0x80;
                        if (piece[k] >= 'A' && piece[k] <= 'Z') lower = false;
                    }
                    free(piece);
                    if (!retry) {
                        token = candidate;
                        break;
                    }
                    if (!reply_reject_once(rejected, i, MAX_RETRIES, candidate)) break;
                    if (!strong && i >= (lower ? 6 : 3)) break;
                    penalties[i] = strong ? -24.0f : lower ? -12.0f : -6.0f;
                    const p36_logit_bias correction = {rejected, penalties, i + 1};
                    candidate = p36_session_sample_penalized(
                        slot->session, temperature, top_k, top_p, min_p,
                        generated_tokens.v, generated_tokens.len,
                        presence_penalty, frequency_penalty, repeat_penalty, &correction, &rng);
                }
            }
        }
        if (json_active) {
            int how = 0;
            const int jt = p36_session_json_pick(slot->session, token, &json_st, &how);
            if (jt < 0) {
                finish = "error";
                snprintf(err, sizeof(err), "json mode: no logits");
                break;
            }
            if (how == 3 && !p36_json_complete(&json_st)) {
                /* No token continues the object: ending here would hand the client a truncated object
                 * with finish "stop", so report it as an error instead. */
                finish = "error";
                snprintf(err, sizeof(err), "json mode: no token continues the JSON object");
                break;
            }
            if (how != 0)
                trace_event(s, trace_id, "json mode: sampler token rejected, picked %d (%s)", jt,
                            how == 1 ? "top64" : how == 2 ? "full scan" : "end of answer");
            token = jt;
            if (p36_json_complete(&json_st)) json_done = true;
        }
        /* Strict schema constraint, same activation rule as json_active. The pick advances js_st
         * over the kept token; js_t0_fed records that toks[0] of a following spec cycle is
         * already fed (cleared if the token is replaced below). */
        bool js_t0_fed = false;
        if (js_active) {
            int how = 0;
            const int jt = p36_session_json_schema_pick(slot->session, token, &js_st, &how);
            if (jt < 0) {
                finish = "error";
                snprintf(err, sizeof(err), "json schema: no logits");
                break;
            }
            if (how == 3 && !p36_js_complete(&js_st)) {
                finish = "error";
                snprintf(err, sizeof(err), "json schema: no token continues the answer");
                break;
            }
            if (how != 0)
                trace_event(s, trace_id, "json schema: sampler token rejected, picked %d (%s)", jt,
                            how == 1 ? "top64" : how == 2 ? "full scan" : "end of answer");
            token = jt;
            js_t0_fed = true;
            if (p36_js_complete(&js_st)) js_done = true;
        }
        const int sel_token = token;   /* the drafts follow this token; a replacement below drops them */
        if (hard_think_close && think_loop_close)
            trace_event(s, trace_id, "thinking loop close at thinking_tokens=%d",
                        thinking_tokens);
        else if (hard_think_close)
            trace_event(s, trace_id, "hard thinking budget close at thinking_tokens=%d",
                        thinking_tokens);
        else if (close_rank > 0)
            trace_event(s, trace_id, "closing thinking at token=%d rank=%d",
                        completion, close_rank);
        if (j->req.ignore_eos && token == p36_token_eos(s->engine) && !head_remote)
            token = p36_session_argmax_penalized_excluding(slot->session, p36_token_eos(s->engine),
                generated_tokens.v, generated_tokens.len, presence_penalty, frequency_penalty,
                repeat_penalty, &bias);
        else token = p36_session_eos_to_think_close(slot->session, token);
        if (effective_thinking_budget_hard && effective_thinking_budget > 0 &&
            thinking_tokens >= effective_thinking_budget) {
            const int t = p36_session_think_reopen_to_text(slot->session, token);
            if (t != token)
                trace_event(s, trace_id, "thinking budget spent: new thinking message turned into text");
            token = t;
        }
        if (token < 0) {
            finish = "error";
            snprintf(err, sizeof(err), "failed to select a token");
            break;
        }
        if (token != sel_token) {
            blk_n_draft = 0;
            js_t0_fed = false;   /* the replacement token's text was never fed to the schema FSM */
        }
        if (pool_spec && draft_for >= 0 && token >= 0 && token != draft_for && token != p36_token_eos(s->engine)) {
            /* The server replaced the token S_last drafted for (hard think close, EOS -> think close). A single
             * node drafts for the token it evaluates, from the rng it holds then: unsampled for a hard close, else after
             * the sample. Ask S_last for that draft instead. */
            rng = hard_think_close ? rng_acc : rng_smp;
            p36_remote_sample rq2 = {
                temperature, top_p, min_p, presence_penalty, frequency_penalty, repeat_penalty, top_k,
                -1, 0, (int)generated_tokens.len, j->req.ignore_eos, bias, rng, false, {0} };
            p36_pool_spec_result rr;
            const int rrc = server_spec_redraft(s, slot, token, &rq2, (uint32_t)(max_tokens - completion), &rr, err,
                                                sizeof(err));
            if (rrc == 0) {
                blk_n_draft = rr.n_draft;
                if (blk_n_draft > 0) memcpy(spec_drafts, rr.drafts, (size_t)blk_n_draft * sizeof(int));
                rng = rr.rng_after;
            } else if (rrc == -2) {
                err[0] = '\0';
                blk_n_draft = 0;
            } else {
                finish = "error";
                if (!err[0]) snprintf(err, sizeof(err), "spec redraft failed");
                break;
            }
        }
        if (token == p36_token_eos(s->engine)) {
            finish = "stop";
            break;
        }

        int toks[17];
        int ntok = 0;
        const int block_start = p36_session_pos(slot->session);
        const int cycle_t0 = token;   /* the token this block evaluates; toks[0] must equal it */
        bool js_spec_ran = false;     /* a spec cycle ran under the strict schema constraint */
        /* Sampling, penalties and logit_bias are verified exactly inside the
         * speculative step (rejection sampling + GPU penalty/bias rows), so MTP
         * no longer needs plain greedy.  Without an MTP head only prompt lookup
         * drafts, and that is greedy-only: sample plainly then.  The generic JSON
         * modes still never speculate; the strict schema mode does (gate below),
         * with the walk feeding every committed draft through the schema FSM. */
        const bool plain_greedy = temperature <= 0.0f &&
            presence_penalty == 0.0f && frequency_penalty == 0.0f &&
            repeat_penalty == 1.0f && bias.n == 0;
        bool spec_cycle_ran = false;
        if (head_remote && pool_spec) {
            /* Pooled MTP cycle: [t0, d1..dk] is one pool step; the reply carries the committed tokens, the
             * next t0 and its drafts. The caps keep the block inside max_tokens and the context. */
            int nd = blk_n_draft;
            const int room_tokens = max_tokens - completion - 1;
            const int room_ctx = p36_session_ctx(slot->session) - block_start - 1;
            if (nd > room_tokens) nd = room_tokens;
            if (nd > room_ctx) nd = room_ctx;
            const int k_cap = p36_mtp_adapt_effective_k(&mta, ml_on ? ml_k : P36_MTP_LOAD_D);
            if (k_cap > 0 && nd > k_cap) nd = k_cap;   /* MTP by load / adaptive cap: trim held drafts from a deeper k */
            if (nd < 0) nd = 0;
            int verify[P36_POOL_SPEC_MAX_VERIFY];
            verify[0] = token;
            for (int di = 0; di < nd; di++) verify[1 + di] = spec_drafts[di];
            p36_remote_sample rq = {
                temperature, top_p, min_p, presence_penalty, frequency_penalty, repeat_penalty, top_k,
                -1, 0, (int)generated_tokens.len, j->req.ignore_eos, bias, rng, false, {0} };
            p36_pool_spec_result sr;
            const int src = server_spec_step(s, slot, verify, 1 + nd, &rq, (uint32_t)(max_tokens - completion), &sr, err,
                                             sizeof(err));
            if (src == -2) {
                /* soft refusal: decode this request plain from here, t0 stays pending (design 2.4) */
                telemetry_set_mtp(s, slot, MTP_STATE_OFF_HOLE);
                trace_event(s, trace_id, "mtp off: prefix filled without MTP");
                spec_hole = true;
                req_mtp = false;
                pool_spec = false;
                ml_on = false;
                err[0] = '\0';
            } else if (src != 0 || sr.commit_n < 1 || sr.commit_n > 1 + nd) {
                finish = "error";
                if (!err[0]) snprintf(err, sizeof(err), "spec cycle failed");
                break;
            } else {
                spec_cycles++;
                spec_drafted += (uint32_t)nd;
                spec_accepted += (uint32_t)(sr.commit_n - 1);
                if (mta.on && nd > 0) (void)p36_mtp_adapt_update(&mta, nd, sr.commit_n - 1);
                ntok = sr.commit_n;
                for (int ci = 0; ci < ntok; ci++) toks[ci] = sr.accepted[ci];
                rng = sr.rng_after;
                spec_have = true;
                spec_t0 = sr.next_t0;
                spec_rng_acc = sr.rng_accepted;
                spec_rng_smp = sr.rng_sampled;
                spec_close_rank = sr.close_rank;
                spec_n_draft = sr.n_draft > P36_POOL_SPEC_MAX_DRAFT ? P36_POOL_SPEC_MAX_DRAFT : sr.n_draft;
                if (spec_n_draft > 0) memcpy(spec_drafts, sr.drafts, (size_t)spec_n_draft * sizeof(int));
                spec_cycle_ran = true;
            }
        }
        if (spec_cycle_ran) {
            /* tokens committed above */
        } else if (head_remote) {   /* evaluated with the next selection (server_remote_select) */
            pend = token;
            toks[0] = token;
            ntok = 1;
        } else if (!s->batched_mode &&
            (!j->req.json_mode ||
             /* Strict schema: MTP STAYS ON. The cycle's drafts are not schema-aware, so the walk
              * below feeds every committed draft token through the FSM and cuts the block at the
              * first violation (rewind + snapshot restore). js_t0_fed + token == sel_token guarantee
              * toks[0] is the token the pick already fed; js_blocked_at refuses a spec cycle at the
              * exact position of the last cut (the plain constrained pick advances past it, so a
              * deterministic draft can never livelock the decode). */
             (j->req.json_mode == P36_JSON_MODE_STRICT_SCHEMA && js_active && js_t0_fed && !js_done &&
              token == sel_token &&
              (js_blocked_at < 0 || p36_session_pos(slot->session) > js_blocked_at))) &&
            (plain_greedy || p36_engine_has_mtp(s->engine)) &&
            p36_engine_spec_enabled(s->engine) &&
            getenv("P36_MTP_SPEC_DISABLE") == NULL)
        {
            const p36_spec_params sp = {
                temperature, top_k, top_p, min_p,
                generated_tokens.v, (int)generated_tokens.len,
                presence_penalty, frequency_penalty, repeat_penalty, &bias, &rng,
            };
            /* The hard close is chosen at the start of the next cycle. */
            const int spec_limit = server_spec_limit(max_tokens - completion, in_think_now, think_close_id >= 0,
                                                     effective_thinking_budget_hard, thinking_tokens,
                                                     effective_thinking_budget);
            pthread_mutex_lock(&s->inference_mu);
            ntok = p36_session_eval_speculative(slot->session,
                                                token,
                                                spec_limit,
                                                p36_token_eos(s->engine),
                                                &sp,
                                                toks,
                                                (int)(sizeof(toks) / sizeof(toks[0])),
                                                err,
                                                sizeof(err));
            pthread_mutex_unlock(&s->inference_mu);
            if (ntok < 0) {
                finish = "error";
                break;
            }
            /* the walk below feeds the committed draft tokens (depth >= 1) through the schema FSM */
            js_spec_ran = j->req.json_mode == P36_JSON_MODE_STRICT_SCHEMA && ntok > 0;
        } else {
            if (server_eval_token(s, slot, token, err, sizeof(err)) != 0) {
                finish = "error";
                break;
            }
            toks[0] = token;
            ntok = 1;
        }

        if (!ntok) {
            finish = "error";
            snprintf(err, sizeof(err), "decode returned no tokens");
            break;
        }
        bool stop_decode = false, text_stop = false;
        bool need_midgen_mark = false;
        int kept = 0;
        for (int ti = 0; ti < ntok && completion < max_tokens; ti++) {
            /* Restart before looking at the candidate if the distribution
             * changed. Only a sample from the same distribution can carry. */
            if (ti > 0 && reply_lang && !thinking.inside &&
                !qwen_tool_decode_state_is_tool(qwen_tool_tracker.decode) &&
                reply_sampler_changed(&j->req, greedy_tool_syntax, think_loop_nudged, repeat_penalty))
                break;
            token = toks[ti];
            if (token == p36_token_eos(s->engine)) {
                if (ti > 0 && !head_remote &&
                    server_retry_draft_eos(&j->req, thinking.inside, js_spec_ran ? &js_st : NULL)) {
                    retry_token = token;
                    break;
                }
                if (j->req.ignore_eos) break;
                finish = "stop";
                stop_decode = true;
                break;
            }

            size_t piece_len = 0;
            char *piece = p36_token_text(s->engine, token, &piece_len);
            const struct reply_code code_before = reply_code;
            if (ti > 0 && js_spec_ran) token_lang = reply_token_language(reply_lang, &js_st);
            if (!reply_keep_piece(token_lang, &reply_code, ti > 0 ? thinking.inside : in_think_now,
                                  qwen_tool_tracker.decode, ti, &text, piece, piece_len)) {
                /* Rewind to this row's prefix before retrying. A fresh unbiased
                 * draw here would lose the penalty on the verified candidate. */
                retry_token = token;
                free(piece);
                break;
            }
            if (js_spec_ran && (ti > 0 || !js_t0_fed || toks[0] != cycle_t0)) {
                /* A committed token of the verify batch that the constrained pick did not
                 * already feed (draft depths >= 1, or a replaced t0). Feed it through the
                 * schema FSM BEFORE keeping it. The snapshot pairs the pre-token FSM state
                 * with the session position block_start + ti, so a violation here rolls back
                 * to the last FSM-valid depth: p36_session_rewind(block_start + kept) below
                 * (kept == ti at this point) + p36_js_snapshot_restore. */
                p36_js_state js_next;
                memset(&js_next, 0, sizeof(js_next));
                p36_js_snapshot_take(&js_snaps[ti], &js_st, block_start + ti);
                size_t js_len = 0;
                char *js_text = p36_engine_json_token_text(s->engine, token, &js_len);
                const bool js_ok = js_text && p36_js_try(&js_st, js_text, js_len, &js_next);
                free(js_text);
                if (!js_ok) {
                    free(piece);
                    if (ti == 0) {
                        /* The token was replaced after the constrained pick (eos/think-close
                         * mapping) and violates the schema: refusing it must not loop, so
                         * fail the request instead of cutting and retrying forever. */
                        finish = "error";
                        snprintf(err, sizeof(err), "json schema: replaced token violates the schema");
                        stop_decode = true;
                        break;
                    }
                    p36_js_snapshot_restore(&js_st, &js_snaps[ti]);
                    reply_code = code_before;   /* the cut token is not part of the answer */
                    js_cut = true;
                    js_cut_pos = js_snaps[ti].pos;
                    js_blocked_at = block_start + ti;
                    trace_event(s, trace_id, "json schema: draft depth %d violates the schema, cut at %d",
                                ti, kept);
                    break;
                }
                js_st = js_next;
                if (p36_js_complete(&js_st)) js_done = true;
            }
            completion++;
            if (completion == 1) {
                first_tok_t = now_sec();
                telemetry_observe_ttft(s, first_tok_t - t0);
            }
            kept++;
            p36_tokens_push(&generated_tokens, token);

            trace_piece(s, trace_id, piece, piece_len);
            if (g_log_level >= 2) {
                const double tnow = now_sec();
                log_debug_token(ctx_span, completion, token, piece, piece_len,
                                (tnow - debug_last_tok_t) * 1000.0,
                                thinking.inside ? "think" : saw_tool_start ? "tool" : "text");
                debug_last_tok_t = tnow;
            }
            if (j->req.inkling2 && j->req.kind == REQ_CHAT) {
                const char *emit_str = NULL;
                if (piece_len == 17 && !memcmp(piece, "<|message_model|>", 17)) {
                    ink_state = INK_OUT_AFTER_MSG_MODEL;
                    ink_pending_msg.len = 0;
                    buf_append(&ink_pending_msg, piece, piece_len);
                    emit_str = "";
                } else if (ink_state == INK_OUT_AFTER_MSG_MODEL) {
                    if (piece_len == 20 && !memcmp(piece, "<|content_thinking|>", 20)) {
                        ink_state = INK_OUT_IN_THINKING;
                        ink_pending_msg.len = 0;
                        if (!ink_think_open) {
                            emit_str = "<think>";
                            ink_think_open = true;
                        } else {
                            emit_str = "";
                        }
                    } else if (piece_len == 16 && !memcmp(piece, "<|content_text|>", 16)) {
                        ink_state = INK_OUT_IN_TEXT;
                        ink_pending_msg.len = 0;
                        if (ink_think_open) {
                            emit_str = "</think>\n\n";
                            ink_think_open = false;
                        } else {
                            emit_str = "";
                        }
                    } else if (piece_len == 28 &&
                               !memcmp(piece, "<|content_invoke_tool_json|>", 28)) {
                        ink_state = INK_OUT_IN_TOOL_JSON;
                        if (ink_pending_msg.len > 0)
                            buf_append(&ink_raw_tools, ink_pending_msg.ptr, ink_pending_msg.len);
                        buf_append(&ink_raw_tools, piece, piece_len);
                        ink_pending_msg.len = 0;
                        if (ink_think_open) {
                            emit_str = "</think>\n\n<tool_call>\n";
                            ink_think_open = false;
                        } else {
                            emit_str = "\n<tool_call>\n";
                        }
                    } else {
                        /* Function name prefix token(s) before <|content_invoke_tool_json|> */
                        buf_append(&ink_pending_msg, piece, piece_len);
                        emit_str = "";
                    }
                } else if (piece_len == 15 && !memcmp(piece, "<|end_message|>", 15)) {
                    if (ink_state == INK_OUT_IN_THINKING || ink_think_open) {
                        emit_str = "</think>\n\n";
                        ink_think_open = false;
                    } else if (ink_state == INK_OUT_IN_TOOL_JSON) {
                        buf_append(&ink_raw_tools, piece, piece_len);
                        emit_str = "\n</tool_call>";
                    } else {
                        emit_str = "";
                    }
                    ink_state = INK_OUT_IDLE;
                } else if (ink_state == INK_OUT_IN_TOOL_JSON) {
                    buf_append(&ink_raw_tools, piece, piece_len);
                }
                if (emit_str) {
                    free(piece);
                    piece = xstrdup(emit_str);
                    piece_len = strlen(emit_str);
                }
            }
            if (j->req.muse && j->req.kind == REQ_CHAT) {
                buf shown = {0};
                mg_output_feed(&mg, piece, piece_len, &shown);
                free(piece);
                piece_len = shown.len;
                piece = shown.ptr ? buf_take(&shown) : xstrdup("");
            }
            buf_append(&text, piece, piece_len);
            bool was_thinking = thinking.inside;
            if (!qwen_tool_decode_state_is_tool(qwen_tool_tracker.decode))
                thinking_state_feed(&thinking, piece, piece_len);
            if (was_thinking && !thinking.inside && !mid_gen_marked &&
                j->req.kind == REQ_CHAT && j->req.qwen4 && !multimodal &&
                !j->req.cache_prompt_off && j->req.has_tools && thinking_tokens >= 64) {
                need_midgen_mark = true;
            }
            if (was_thinking) {
                thinking_tokens++;
                if (!think_loop_close) {
                    think_loop_bytes_since_nudge += (int)piece_len;
                    if (agent_repetition_detector_feed_short(&think_loop, piece, piece_len)) {
                        if (!think_loop_nudged) {
                            think_loop_nudged = true;
                            think_loop_bytes_since_nudge = 0;
                            trace_event(s, trace_id,
                                        "thinking loop at thinking_tokens=%d; repeat_penalty=%.2f",
                                        thinking_tokens,
                                        (double)SERVER_THINK_LOOP_REPEAT_PENALTY);
                        } else if (think_loop_bytes_since_nudge >=
                                   AGENT_REPETITION_SHORT_PERIOD_MIN_RUN) {
                            /* The cycle survived the penalty and kept growing:
                             * stop paying for it. */
                            think_loop_close = true;
                            trace_event(s, trace_id,
                                        "thinking loop persisted; closing thinking at thinking_tokens=%d",
                                        thinking_tokens);
                        }
                    }
                }
            } else if (j->req.action_budget > 0 && j->req.kind == REQ_CHAT &&
                     !thinking.inside && !saw_tool_start &&
                     !qwen_tool_decode_state_is_tool(qwen_tool_tracker.decode) &&
                     agent_action_leak_feed(leak, j->req.action_budget, piece, piece_len)) {
                finish = "action_budget";
                stop_decode = true;
                trace_event(s, trace_id, "action_budget leak abort after %d content tokens",
                            leak->tokens);
            }
            if (j->req.kind == REQ_CHAT && j->req.has_tools) {
                qwen_tool_tracker_feed_piece(&qwen_tool_tracker, text.ptr, text.len,
                                             thinking_gates_tool_markers,
                                             thinking.inside, was_thinking);
            }

            size_t stop_pos = 0;
            bool hit_stop = false;
            const size_t stream_len = stream_send_len(&j->req.stops, text.ptr, text.len,
                                                      plain_stream_pos, stop_scan_from,
                                                      &hit_stop, &stop_pos);
            if (!hit_stop && j->req.stops.max_len > 1) {
                const size_t hold = j->req.stops.max_len - 1;
                stop_scan_from = text.len > hold ? text.len - hold : 0;
            }

            if (j->req.stream && !structured_stream && stream_len > plain_stream_pos) {
                char *delta = xstrndup(text.ptr + plain_stream_pos, stream_len - plain_stream_pos);
                bool ok = sse_chunk(j->fd, &j->req, id, delta, NULL);
                free(delta);
                if (!ok) {
                    finish = "error";
                    snprintf(err, sizeof(err), "client stream write failed");
                    free(piece);
                    stop_decode = true;
                    break;
                }
                plain_stream_pos = stream_len;
            }
            if (j->req.stream && j->req.api == API_ANTHROPIC &&
                !anthropic_sse_stream_update(j->fd, &j->req, id,
                                             &anthropic_live, text.ptr, stream_len,
                                             false)) {
                finish = "error";
                snprintf(err, sizeof(err), "client stream write failed");
                free(piece);
                stop_decode = true;
                break;
            }
            if (openai_live_chat &&
                !openai_sse_stream_update(j->fd, s, &j->req, id,
                                          &openai_live, text.ptr, stream_len,
                                          false)) {
                finish = "error";
                snprintf(err, sizeof(err), "client stream write failed");
                free(piece);
                stop_decode = true;
                break;
            }
            free(piece);

            if (stop_decode) break;
            if (hit_stop) {
                finish = "stop";
                text.len = stop_pos;
                text.ptr[text.len] = '\0';
                pthread_mutex_lock(&s->inference_mu);
                p36_session_invalidate(slot->session);
                pthread_mutex_unlock(&s->inference_mu);
                session_dropped = true;
                text_stop = true;
                stop_decode = true;
                break;
            }

            if (j->req.kind == REQ_CHAT && j->req.has_tools) {
                if (thinking_gates_tool_markers && thinking.inside) {
                    if (complete_tool_call_inside_thinking(
                            text.ptr, text.len, &think_recovery_scan_from)) {
                        saw_tool_start = true;
                        saw_tool_end = true;
                        finish = "tool_calls";
                        stop_decode = true;
                        server_log(P36_LOG_WARNING,
                                   "%s WARN recovered a complete tool call "
                                   "from unclosed reasoning after %d generated tokens",
                                   ctx_span, completion);
                        trace_event(s, trace_id,
                                    "recovered complete tool call from unclosed reasoning "
                                    "after %d generated tokens",
                                    completion);
                        break;
                    }
                    tool_scan_waiting_for_think_close = true;
                    tool_scan_from = text.len;
                } else {
                    if (tool_scan_waiting_for_think_close) {
                        const char *think_end = find_tool_structural_text(text.ptr, "</think>", true);
                        tool_scan_from = think_end ?
                            (size_t)((think_end + strlen("</think>")) - text.ptr) : text.len;
                        if (tool_scan_from > text.len) tool_scan_from = text.len;
                        tool_scan_waiting_for_think_close = false;
                    }
                    if (tool_scan_from > text.len) tool_scan_from = text.len;
                    const char *tool_scan = text.ptr ? text.ptr + tool_scan_from : "";
                    bool orphan_end = false;
                    bool old_start = saw_tool_start;
                    bool old_end = saw_tool_end;
                    observe_tool_markers(&qwen_tool_tracker, tool_scan, &saw_tool_start, &saw_tool_end, &orphan_end);
                    if (orphan_end && !saw_orphan_tool_end) {
                        saw_orphan_tool_end = true;
                        server_log(P36_LOG_WARNING,
                                   "%s WARN ignored orphan tool-call end marker after %d generated tokens",
                                   ctx_span,
                                   completion);
                        trace_event(s, trace_id,
                                    "ignored orphan tool-call end marker after %d generated tokens",
                                    completion);
                    }
                    if (saw_tool_start && !old_start) {
                        trace_event(s, trace_id, "entered tool-call block after %d generated tokens", completion);
                        if (!mid_gen_marked && !need_midgen_mark &&
                            j->req.kind == REQ_CHAT && j->req.qwen4 && !multimodal &&
                            !j->req.cache_prompt_off && j->req.has_tools && completion >= 64) {
                            need_midgen_mark = true;
                        }
                    }
                    if (saw_tool_end && !old_end) {
                        trace_event(s, trace_id, "closed tool-call block after %d generated tokens", completion);
                        if (j->req.stop_after_tool_call) {
                            finish = "stop";
                            stop_decode = true;
                            break;
                        }
                    }
                    const size_t marker_hold = 80;
                    tool_scan_from = text.len > marker_hold ? text.len - marker_hold : 0;
                }
                if (s->trace && completion >= next_tool_progress) {
                    trace_event(s, trace_id,
                                "progress gen=%d qwen_tool_start=%d qwen_tool_end=%d",
                                completion, saw_tool_start ? 1 : 0, saw_tool_end ? 1 : 0);
                    next_tool_progress += 128;
                }
            }

            if (guard_answer && answer_loop_feed(&answer_loop, text.ptr, text.len, piece_len,
                    was_thinking || thinking.inside || saw_tool_start ||
                    qwen_tool_decode_state_is_tool(qwen_tool_tracker.decode))) {
                finish = "repetition";
                if (answer_loop.valid_len < text.len) {
                    /* Cutting a partial UTF-8 tail splits a token: drop the session. */
                    text.len = answer_loop.valid_len;
                    text.ptr[text.len] = '\0';
                    pthread_mutex_lock(&s->inference_mu);
                    p36_session_invalidate(slot->session);
                    pthread_mutex_unlock(&s->inference_mu);
                    session_dropped = true;
                    text_stop = true;
                }
                stop_decode = true;
                trace_event(s, trace_id, "answer loop after %d generated tokens", completion);
                break;
            }

            /* A speculative block that crosses the tool-syntax -> payload boundary is
             * kept whole (the few payload tokens inside it are the verified greedy
             * ones).  Cutting it would need p36_session_rewind, which re-prefills the
             * entire context (the recurrent state cannot be truncated): ~4 s at 3k
             * tokens, 0.3 s/token of tool-call decode in practice. */
            if (js_spec_ran && js_done) break;   /* the object closed inside this block: cut the remaining drafts */
            /* When </think> closed (or <tool_call> started) mid-block in an MTP verify batch, stop here so the
             * cheap spec-tail rewind lands cleanly before any subsequent tool-call tokens for the mid-gen snapshot. */
            if (need_midgen_mark && ntok > 1 && ti + 1 < ntok) break;
        }
        if (head_remote && kept == 0 && !spec_cycle_ran) pend = -1;   /* the token was not kept: nothing to evaluate */
        if ((json_done || js_done) && kept > 0 && strcmp(finish, "error")) {   /* the top-level object closed: end the answer */
            finish = "stop";
            stop_decode = true;
        }
        /* A plain remote step has nothing to rewind (its token is still pending). A spec cycle has committed ntok
         * tokens on every stage, so a cut inside the block rewinds like the local spec path does; the cycle's next t0 and
         * drafts followed the dropped tokens and are void. */
        if (kept < ntok && !text_stop && strcmp(finish, "error") && (!head_remote || spec_cycle_ran)) {
            spec_have = false;
            if (js_cut && js_cut_pos != block_start + kept) {
                /* the FSM rollback snapshot must pair with exactly this rewind target */
                finish = "error";
                snprintf(err, sizeof(err), "json schema: rollback snapshot position mismatch");
                stop_decode = true;
            }
            const double rewind_t0 = now_sec();
            pthread_mutex_lock(&s->inference_mu);
            /* Lookup alone verifies AFTER t0. Keeping zero verified rows
             * restores state but leaves stale logits. Replay t0 in that case
             * so a retry samples from the prefix it actually follows. */
            const bool replay_t0 = !stop_decode && (js_cut || reply_lang || retry_token >= 0) &&
                kept == 1 && completion < max_tokens &&
                p36_engine_lookup_k(s->engine) > 1 && p36_engine_mtp_draft_tokens(s->engine) <= 1;
            const int pos = block_start + kept - (replay_t0 ? 1 : 0);
            p36_session_rewind(slot->session, pos);
            bool ok = p36_session_pos(slot->session) == pos;
            if (ok && replay_t0)
                ok = p36_session_eval(slot->session, cycle_t0, err, sizeof(err)) == 0 &&
                     p36_session_pos(slot->session) == block_start + kept;
            pthread_mutex_unlock(&s->inference_mu);
            const double rewind_dt = now_sec() - rewind_t0;
            rewind_s += rewind_dt;
            debug_last_tok_t += rewind_dt;
            if (!ok) {
                finish = "error";
                snprintf(err, sizeof(err), "failed to restore speculative boundary");
                stop_decode = true;
            }
        }
        if (need_midgen_mark && !mid_gen_marked && !stop_decode && !text_stop &&
            !session_dropped && strcmp(finish, "error") != 0) {
            server_mark_session(s, slot, false, "midgen");
            mid_gen_marked = true;
            trace_event(s, trace_id, "mid-generation GDN snapshot at pos=%d (gen=%d, think=%d)",
                        p36_session_pos(slot->session), completion, thinking_tokens);
        }
        if (completion >= next_decode_log) {
            log_decode_progress(ctx_span, completion, thinking.inside, saw_tool_start,
                                decode_t0, rewind_s,
                                &last_decode_log_t, &last_decode_log_completion);
            while (next_decode_log <= completion) next_decode_log += 50;
        }
        if (stop_decode) break;
    }
    /* head on the last stage: the last kept token is still pending; evaluate it, as the local head path did before its
     * text was handled, so the session (and a later request continuing it) holds the same tokens */
    if (head_remote && pend >= 0 && !session_dropped && strcmp(finish, "error") && !g_stop_requested) {
        char ferr[160] = {0};
        if (server_eval_token(s, slot, pend, ferr, sizeof(ferr)) != 0)
            trace_event(s, trace_id, "head on the last stage: evaluating the last token failed: %s", ferr);
        pend = -1;
    }
    if ((mls.n_on || mls.n_off || mls.n_defer) && server_mtp_load_log_enabled())
        server_log(P36_LOG_DEFAULT, "p36-server: mtp-load done prompt=%d completion=%d on=%u off=%u defer=%u", prompt_tokens,
                   completion, mls.n_on, mls.n_off, mls.n_defer);

    server_generation_leave(s);
    free(leak);
    j->req.reasoning_tokens = thinking_tokens;
    j->req.prefill_s = decode_t0 - t0;
    const double decode_end = now_sec();
    j->req.decode_s = server_decode_elapsed_excluding_rewind(decode_t0, decode_end, rewind_s);
    if (completion > 1 && first_tok_t > 0.0) {
        const double itl_elapsed =
            server_decode_elapsed_excluding_rewind(first_tok_t, decode_end, rewind_s);
        telemetry_observe_itl(s, itl_elapsed / (double)(completion - 1));
    }
    j->req.timing_prompt_tokens = prompt_tokens;
    j->req.timing_completion_tokens = completion;
    telemetry_record_request(s, slot, &j->req, prompt_tokens, completion);
    if (g_stop_requested && strcmp(finish, "error") != 0) {
        finish = "error";
        snprintf(err, sizeof(err), "shutdown requested");
    }

    if (j->req.muse && j->req.kind == REQ_CHAT) mg_atem_translate(&mg.pend, &text, NULL, 0, true);
    if (saw_tool_start && !saw_tool_end && strcmp(finish, "error"))
        trace_event(s, trace_id, "incomplete tool: finish=%s generated=%d limit=%d context_room=%d",
                    finish, completion, j->req.max_tokens, room);

    if (g_log_level >= 1 && completion > last_decode_log_completion) {
        log_decode_progress(ctx_span, completion, thinking.inside, saw_tool_start,
                            decode_t0, rewind_s,
                            &last_decode_log_t, &last_decode_log_completion);
    }

    /* max_tokens can end the answer inside a character.  The streams still hold
     * that tail; drop it so no reply ends in part of a character. */
    if (text.len) {
        text.len = utf8_stream_safe_len(text.ptr, 0, text.len, false);
        text.ptr[text.len] = '\0';
    }

    if (j->req.stream && !structured_stream && text.len > plain_stream_pos) {
        char *tail = xstrndup(text.ptr + plain_stream_pos, text.len - plain_stream_pos);
        if (!sse_chunk(j->fd, &j->req, id, tail, NULL)) finish = "error";
        free(tail);
    }

    tool_calls parsed_calls = {0};
    char *parsed_content = NULL;
    char *parsed_reasoning = NULL;
    const char *final_finish = finish;
    bool recovered_tool_parse_failure = false;
    bool incomplete_tool_call = false;
    if (j->req.kind == REQ_CHAT) {
        bool parsed_ok = parse_generated_message_for_response_with_orders(
            text.ptr ? text.ptr : "",
            p36_think_mode_enabled(j->req.think_mode),
            j->req.has_tools,
            saw_tool_start,
            &j->req.tool_orders,
            &final_finish,
            err,
            sizeof(err),
            &parsed_content,
            &parsed_reasoning,
            &parsed_calls,
            &recovered_tool_parse_failure,
            &incomplete_tool_call);
        j->req.incomplete_tool_call = incomplete_tool_call;
        if (incomplete_tool_call)
            trace_event(s, trace_id, "incomplete tool call quarantined (finish=%s, complete_calls=%d)",
                        final_finish, parsed_calls.len);
        if (!parsed_ok && recovered_tool_parse_failure) {
            server_log(P36_LOG_WARNING,
                       "%s WARN invalid tool call returned as assistant text finish=%s",
                       ctx_span,
                       final_finish);
            trace_event(s, trace_id,
                        "invalid tool call returned as assistant text finish=%s",
                        final_finish);
        }
        if (parsed_calls.len) {
            if (openai_live_chat) apply_openai_stream_tool_ids(&parsed_calls, &openai_live);
            assign_tool_call_ids(s, &parsed_calls, j->req.api);
            if (j->req.inkling2) {
                free(parsed_calls.raw_tool_text);
                parsed_calls.raw_tool_text = NULL;
                if (!incomplete_tool_call && ink_raw_tools.len > 0) {
                    parsed_calls.raw_tool_text = buf_take(&ink_raw_tools);
                } else {
                    buf ink_raw = {0};
                    append_inkling2_tool_calls_text(&ink_raw, &parsed_calls);
                    parsed_calls.raw_tool_text = buf_take(&ink_raw);
                }
            }
            /* Known tool IDs can replay Qwen's empty thinking prelude exactly,
             * preserving recurrent and vision state without a full rebuild. */
            parsed_calls.replay_empty_think = !s->disable_exact_tool_replay &&
                !j->req.kat_coder && !j->req.inkling2 && !j->req.muse && !p36_think_mode_enabled(j->req.think_mode);
            tool_memory_remember(s, &parsed_calls);
            final_finish = "tool_calls";
        }
    }

    trace_finish(s, trace_id, &j->req, final_finish, completion,
                 saw_tool_start, saw_tool_end,
                 parsed_content ? parsed_content : (text.ptr ? text.ptr : ""),
                 parsed_reasoning, &parsed_calls, now_sec() - t0);

    slot_remember_vision_tools(s, slot, &j->req, &parsed_calls);

    /* From here the client has its answer and may send the next turn while
     * this slot still canonicalizes its checkpoint.  dispatch_jobs_locked()
     * waits for a finishing slot that holds that conversation. */
    pthread_mutex_lock(&s->mu);
    slot->finishing = true;
    pthread_mutex_unlock(&s->mu);

    if (j->req.stream) {
        bool response_ok = true;
        if (j->req.api == API_RESPONSES) {
            response_ok = responses_sse_finish(
                j->fd, &j->req, id,
                parsed_content ? parsed_content : (text.ptr ? text.ptr : ""),
                parsed_reasoning, &parsed_calls, final_finish,
                prompt_tokens, completion);
        } else if (j->req.api == API_ANTHROPIC) {
            response_ok = anthropic_sse_finish_live(j->fd, &j->req, id, &anthropic_live,
                                                    text.ptr ? text.ptr : "", text.len,
                                                    &parsed_calls, final_finish, completion);
        } else if (openai_live_chat) {
            response_ok = openai_sse_finish_live(j->fd, s, &j->req, id, &openai_live,
                                                 text.ptr ? text.ptr : "", text.len,
                                                 &parsed_calls, final_finish,
                                                 prompt_tokens, completion);
        } else if (structured_stream) {
            response_ok = sse_chat_finish(j->fd, &j->req, id,
                                          parsed_content ? parsed_content : (text.ptr ? text.ptr : ""),
                                          parsed_reasoning,
                                          &parsed_calls, final_finish,
                                          prompt_tokens, completion);
        } else {
            response_ok = sse_chunk(j->fd, &j->req, id, NULL, final_finish) &&
                          sse_done(j->fd, &j->req, id, prompt_tokens, completion);
        }
        if (!response_ok) {
            if (g_stop_requested) {
                server_log(P36_LOG_WARNING,
                           "%s client stream interrupted (shutdown)",
                           ctx_span);
            } else {
                server_log(P36_LOG_WARNING,
                           "%s WARN final stream failed (client gone?)",
                           ctx_span);
            }
        }
    } else if (j->req.api == API_RESPONSES) {
        responses_final_response(
            j->fd, &j->req, id,
            parsed_content ? parsed_content : (text.ptr ? text.ptr : ""),
            parsed_reasoning, &parsed_calls, final_finish,
            prompt_tokens, completion);
    } else if (j->req.api == API_ANTHROPIC) {
        anthropic_final_response(j->fd, &j->req, id,
                                 parsed_content ? parsed_content : (text.ptr ? text.ptr : ""),
                                 parsed_reasoning,
                                 &parsed_calls, final_finish,
                                 prompt_tokens, completion);
    } else {
        final_response(j->fd, &j->req, id,
                       parsed_content ? parsed_content : (text.ptr ? text.ptr : ""),
                       parsed_reasoning,
                       &parsed_calls, final_finish,
                       prompt_tokens, completion);
    }
    log_request_done(ctx_span, final_finish, err, &parsed_calls,
                     prompt_tokens - prompt_reused, j->req.prefill_s,
                     completion, thinking_tokens, j->req.decode_s, now_sec() - t0,
                     spec_cycles, spec_drafted, spec_accepted, spec_hole);
    /* Deliver TCP FIN immediately for non-keep-alive (e.g. SSE streaming) so
     * the client receives [DONE] and can start running tool calls while
     * checkpoint canonicalization finishes on the slot.  Never half-close a
     * persistent HTTP/1.1 keep-alive connection.  Clear the client-disconnect
     * cancel hook first so the client closing its socket does not abort
     * canonicalization. */
    if (!http_fd_keepalive(j->fd)) shutdown(j->fd, SHUT_WR);
    p36_session_set_cancel(slot->session, NULL, NULL);
    if (!j->req.cache_prompt_off) {
        if (j->req.kind == REQ_CHAT && parsed_calls.len) {
            canonicalize_tool_checkpoint(s, slot, j, ctx_span, trace_id,
                                         parsed_content ? parsed_content : "",
                                         parsed_reasoning, &parsed_calls);
        } else if (!parsed_calls.len &&
                   should_canonicalize_thinking_checkpoint(&j->req, &thinking, final_finish)) {
            canonicalize_thinking_checkpoint(s, slot, j, ctx_span, trace_id,
                                             parsed_content ? parsed_content : "");
        }
    }
    free(parsed_content);
    free(parsed_reasoning);
    tool_calls_free(&parsed_calls);
    openai_stream_free(&openai_live);
    mg_output_free(&mg);
    buf_free(&ink_raw_tools);
    buf_free(&ink_pending_msg);
    buf_free(&text);
    p36_tokens_free(&generated_tokens);
    p36_tokens_free(&effective_prompt);
}

/* A slot that changes sides starts empty, so a conversation kept out of the disk
 * cache never continues one that may be stored, or the other way round. */
static void slot_set_kv_bypass(server *s, server_slot *slot, bool bypass) {
    if (slot->kv_bypass != bypass && s->kv.enabled) {
        server_kv_store_current(s, slot, "evict"); /* refused inside when the slot was kept out */
        pthread_mutex_lock(&s->inference_mu);
        p36_session_invalidate(slot->session);
        pthread_mutex_unlock(&s->inference_mu);
        slot_pending_clear(slot);
        slot->continued_last_store_tokens = 0;
    }
    slot->kv_bypass = bypass;
}

static void generate_job(server *s, server_slot *slot, job *j) {
    slot_set_kv_bypass(s, slot, j->req.cache_prompt_off || j->req.disk_cache_off);
    generate_job_inner(s, slot, j);
}

/* A shared prefix shorter than this is a chat-template header, not shared
 * conversation state: reusing the slot for it would evict a live
 * conversation to save a few tokens of prefill. */
#define SERVER_SLOT_MIN_REUSE 16

static int job_slot_score_values(bool busy, bool assigned,
                                 int common, int live) {
    if (busy || assigned) return INT_MIN;
    if (common == live && live > 0) return INT_MAX / 2 + live;
    if (common >= SERVER_SLOT_MIN_REUSE) return common;
    /* No useful prefix: an empty slot first, then the live slot with the
     * least state, so a new conversation does not evict a long one. */
    return live == 0 ? 0 : common - SERVER_SLOT_MIN_REUSE - live;
}

static int job_slot_score(server_slot *slot, const job *j) {
    if (!slot || !j) return INT_MIN;
    if (slot->busy || slot->assigned) return INT_MIN;
    if (slot_pending_matches(slot, &j->req)) return INT_MAX;
    int live = p36_session_pos(slot->session);
    int common = p36_session_common_prefix(slot->session, &j->req.prompt);
    if (common && !p36_session_vision_prefix_matches(
            slot->session, j->req.images, j->req.image_count)) common = 0;
    if (common > 0 && common < live)
        common = p36_session_reusable_prefix(slot->session, common, j->req.prompt.len);
    return job_slot_score_values(false, false, common, live);
}

static int tokens_common_prefix(const p36_tokens *a, const p36_tokens *b) {
    if (!a || !b) return 0;
    const int n = a->len < b->len ? a->len : b->len;
    int i = 0;
    while (i < n && a->v[i] == b->v[i]) i++;
    return i;
}

/* A busy slot that is finishing (its client has the answer, the slot still
 * canonicalizes its checkpoint) will hold the conversation that the next
 * turn extends.  Wait for it when its prompt shares clearly more with the
 * job than the best free slot does.  Written so that it cannot overflow
 * for the INT_MAX scores of job_slot_score(). */
static bool job_wait_for_finishing_slot(int finishing_common, int best_score) {
    return finishing_common - SERVER_SLOT_MIN_REUSE > best_score;
}

static bool job_finishing_slot_holds_locked(const server *s, const job *j, int best_score) {
    for (int i = 0; i < s->slot_count; i++) {
        const server_slot *o = &s->slots[i];
        if (!o->busy || !o->finishing || !o->active_prompt) continue;
        if (job_wait_for_finishing_slot(tokens_common_prefix(o->active_prompt, &j->req.prompt),
                                        best_score))
            return true;
    }
    return false;
}

static void dispatch_jobs_locked(server *s) {
    if (!s || !s->batched_mode) return;
    for (;;) {
        job *chosen = NULL, *chosen_prev = NULL;
        server_slot *chosen_slot = NULL;
        job *prev = NULL;
        for (job *j = s->head; j; prev = j, j = j->next) {
            int best_score = INT_MIN;
            server_slot *best = NULL;
            for (int i = 0; i < s->slot_count; i++) {
                int score = job_slot_score(&s->slots[i], j);
                if (score > best_score) {
                    best_score = score;
                    best = &s->slots[i];
                }
            }
            /* The job stays queued; the finishing slot dispatches again
             * when it is free. */
            if (best && job_finishing_slot_holds_locked(s, j, best_score)) continue;
            if (best) {
                chosen = j;
                chosen_prev = prev;
                chosen_slot = best;
                break;
            }
        }
        if (!chosen) break;
        if (chosen_prev) chosen_prev->next = chosen->next;
        else s->head = chosen->next;
        if (s->tail == chosen) s->tail = chosen_prev;
        chosen->next = NULL;
        chosen_slot->assigned = chosen;
        chosen_slot->active_prompt = &chosen->req.prompt;
        chosen_slot->finishing = false;
        chosen_slot->busy = true;
        s->active_requests++;
        telemetry_mark_processing(s, chosen_slot, &chosen->req);
        pthread_cond_broadcast(&s->cv);
    }
}

static bool enqueue(server *s, job *j) {
    pthread_mutex_lock(&s->mu);
    if (s->stopping) {
        pthread_mutex_unlock(&s->mu);
        return false;
    }
    if (s->tail) s->tail->next = j; else s->head = j;
    s->tail = j;
    if (s->batched_mode) {
        dispatch_jobs_locked(s);
        pthread_cond_broadcast(&s->cv);
    } else {
        pthread_cond_signal(&s->cv);
    }
    pthread_mutex_unlock(&s->mu);
    return true;
}

static job *dequeue(server *s) {
    pthread_mutex_lock(&s->mu);
    while (!s->head && !s->stopping) pthread_cond_wait(&s->cv, &s->mu);
    if (!s->head) {
        pthread_mutex_unlock(&s->mu);
        return NULL;
    }
    job *j = s->head;
    s->head = j->next;
    if (!s->head) s->tail = NULL;
    pthread_mutex_unlock(&s->mu);
    j->next = NULL;
    return j;
}

#ifndef P36_NO_GPU
void p36_gpu_trim_scratch(void);
#endif

/* Reclaim idle GPU scratch (pooled buffers, BCQ/QSA/attn partials, vision
 * stream buffer) only when no inference or vision encode is active. */
static bool server_trim_idle_scratch(server *s, bool holds_swap_lock) {
#ifdef P36_NO_GPU
    (void)s;
    (void)holds_swap_lock;
    return false;
#else
    if (!s) return false;
    bool locked_swap = false;
    if (!holds_swap_lock && s->model_count > 0) {
        if (pthread_rwlock_tryrdlock(&s->swap_lock) != 0) return false;
        locked_swap = true;
    }
    if (pthread_mutex_trylock(&s->inference_mu) != 0) {
        if (locked_swap) pthread_rwlock_unlock(&s->swap_lock);
        return false;
    }
    pthread_mutex_lock(&s->mu);
    bool idle = (s->active_requests == 0 && !s->head);
    pthread_mutex_unlock(&s->mu);
    bool trimmed = false;
    if (idle && s->engine) {
        p36_gpu_trim_scratch();
        trimmed = true;
    }
    pthread_mutex_unlock(&s->inference_mu);
    if (locked_swap) pthread_rwlock_unlock(&s->swap_lock);
    return trimmed;
#endif
}

static void *worker_main(void *arg) {
    server *s = arg;
    for (;;) {
        job *j = dequeue(s);
        if (!j) break;
        pthread_mutex_lock(&s->mu);
        s->active_requests++;
        s->slots[0].busy = true;
        telemetry_mark_processing(s, &s->slots[0], &j->req);
        pthread_mutex_unlock(&s->mu);
        generate_job(s, &s->slots[0], j);
        telemetry_finish_request(s, &s->slots[0]);
        pthread_mutex_lock(&s->mu);
        s->slots[0].finishing = false;
        s->slots[0].busy = false;
        if (s->active_requests > 0) s->active_requests--;
        bool should_trim = (s->active_requests == 0 && !s->head);
        pthread_mutex_unlock(&s->mu);
        if (should_trim) (void)server_trim_idle_scratch(s, true);
        pthread_mutex_lock(&j->mu);
        j->done = true;
        pthread_cond_signal(&j->cv);
        pthread_mutex_unlock(&j->mu);
    }
    return NULL;
}

static void *slot_worker_main(void *arg) {
    server_slot *slot = arg;
    server *s = slot->srv;
    for (;;) {
        pthread_mutex_lock(&s->mu);
        while (!slot->assigned && (!s->stopping || s->head))
            pthread_cond_wait(&s->cv, &s->mu);
        if (!slot->assigned && s->stopping && !s->head) {
            pthread_mutex_unlock(&s->mu);
            break;
        }
        job *j = slot->assigned;
        slot->assigned = NULL;
        pthread_mutex_unlock(&s->mu);

        generate_job(s, slot, j);
        telemetry_finish_request(s, slot);
        /* Free the slot before the job completes.  Completion lets the HTTP
         * thread close the connection, and a client that sends its next turn
         * at once must find this slot free, or it is given another slot and
         * prefills the whole conversation again. */
        pthread_mutex_lock(&s->mu);
        if (s->active_requests > 0) s->active_requests--;
        slot->active_prompt = NULL;   /* the job's request is freed after j->done */
        slot->finishing = false;
        slot->busy = false;
        dispatch_jobs_locked(s);
        bool should_trim = (s->active_requests == 0 && !s->head);
        pthread_mutex_unlock(&s->mu);
        if (should_trim) (void)server_trim_idle_scratch(s, true);

        pthread_mutex_lock(&j->mu);
        j->done = true;
        pthread_cond_signal(&j->cv);
        pthread_mutex_unlock(&j->mu);
    }
    return NULL;
}

typedef struct {
    char method[8];
    char path[256];
    char query[256];
    char *body;
    size_t body_len;
    bool chunked;   /* Transfer-Encoding: chunked seen; body left unread */
    bool uri_too_long;
    char api_key[256]; /* Authorization: Bearer <k> or X-Api-Key: <k> */
} http_request;

static void http_request_free(http_request *r) {
    free(r->body);
    memset(r, 0, sizeof(*r));
}

static ssize_t header_end(const char *p, size_t n) {
    /* Return the earliest header terminator (\r\n\r\n or \n\n) so a body
     * containing \r\n\r\n after a \n\n header block is never parsed as headers. */
    for (size_t i = 1; i < n; i++) {
        if (p[i - 1] == '\n' && p[i] == '\n') return (ssize_t)(i + 1);
        if (i >= 3 && p[i - 3] == '\r' && p[i - 2] == '\n' &&
            p[i - 1] == '\r' && p[i] == '\n') return (ssize_t)(i + 1);
    }
    return -1;
}

static bool header_expects_continue(const char *h, size_t n) {
    const char *p = h, *end = h + n;
    while (p < end) {
        const char *line = p;
        while (p < end && *p != '\n') p++;
        size_t len = (size_t)(p - line);
        if (len && line[len - 1] == '\r') len--;
        if (len >= 7 && strncasecmp(line, "Expect:", 7) == 0) {
            const char *v = line + 7;
            while (v < line + len && isspace((unsigned char)*v)) v++;
            if ((size_t)(line + len - v) >= 12 && strncasecmp(v, "100-continue", 12) == 0)
                return true;
        }
        if (p < end) p++;
    }
    return false;
}

/* Chunked request bodies are not decoded; a chunked POST has no
 * Content-Length and would otherwise be read as an empty body. */
static bool header_is_chunked(const char *h, size_t n) {
    const char *p = h, *end = h + n;
    while (p < end) {
        const char *line = p;
        while (p < end && *p != '\n') p++;
        size_t len = (size_t)(p - line);
        if (len >= 18 && strncasecmp(line, "Transfer-Encoding:", 18) == 0) {
            for (size_t i = 18; i + 7 <= len; i++)
                if (strncasecmp(line + i, "chunked", 7) == 0) return true;
        }
        if (p < end) p++;
    }
    return false;
}

/* Copy the client's API key from `Authorization: Bearer` or `X-Api-Key`. */
static void header_api_key(const char *h, size_t n, char *out, size_t outlen) {
    const char *p = h, *end = h + n;
    out[0] = '\0';
    while (p < end) {
        const char *line = p;
        while (p < end && *p != '\n') p++;
        size_t len = (size_t)(p - line);
        if (len && line[len - 1] == '\r') len--;
        const char *v = NULL;
        if (len >= 21 && strncasecmp(line, "Authorization: Bearer", 21) == 0) v = line + 21;
        else if (len >= 10 && strncasecmp(line, "X-Api-Key:", 10) == 0) v = line + 10;
        if (v) {
            const char *lend = line + len;
            while (v < lend && (*v == ' ' || *v == '\t')) v++;
            while (lend > v && (lend[-1] == ' ' || lend[-1] == '\t')) lend--;
            size_t vl = (size_t)(lend - v);
            if (vl < outlen) { memcpy(out, v, vl); out[vl] = '\0'; }
            return;
        }
        if (p < end) p++;
    }
}

/* Constant-time over the configured keys so timing does not leak a prefix. */
static bool api_key_ok(const char *got) {
    if (g_n_api_keys == 0) return true;
    size_t gl = strlen(got);
    bool ok = false;
    for (int i = 0; i < g_n_api_keys; i++) {
        const char *k = g_api_keys[i];
        size_t kl = strlen(k);
        unsigned char diff = (unsigned char)(kl != gl);
        for (size_t j = 0; j < kl; j++) diff |= (unsigned char)(k[j] ^ (j < gl ? got[j] : 0));
        ok |= diff == 0;
    }
    return ok;
}

static long content_length(const char *h, size_t n) {
    const char *p = h, *end = h + n;
    bool found = false;
    long value = 0;
    while (p < end) {
        const char *line = p;
        while (p < end && *p != '\n') p++;
        size_t len = (size_t)(p - line);
        if (len && line[len - 1] == '\r') len--;
        if (len >= 15 && strncasecmp(line, "Content-Length:", 15) == 0) {
            const char *v = line + 15;
            const char *lend = line + len;
            while (v < lend && (*v == ' ' || *v == '\t')) v++;
            while (lend > v && (lend[-1] == ' ' || lend[-1] == '\t')) lend--;
            if (v == lend) return -1;
            long parsed = 0;
            for (const char *c = v; c < lend; c++) {
                if (*c < '0' || *c > '9') return -1;
                if (parsed > (LONG_MAX - (*c - '0')) / 10) return -1;
                parsed = parsed * 10 + (*c - '0');
            }
            if (found && parsed != value) return -1;
            found = true;
            value = parsed;
        }
        if (p < end) p++;
    }
    return value;
}

