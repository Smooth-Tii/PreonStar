/* Model-free regressions for the implicit-state-machine audit (core slice).
 * Includes p36.c directly (like the engine build) so it can reach the static
 * session / Jinja / hotlist internals.  No GGUF and no GPU dispatch: sessions
 * are hand-built structs, and the cancel hook keeps prefill off the engine.
 *   make tests/test_state_machine && ./tests/test_state_machine */
#define P36_DEBUG_ASSERT 1
#include "../src/p36.c"
#include <sys/wait.h>

static int failures;
#define CHECK(expr) do { if (!(expr)) { failures++; \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); } } while (0)

static bool cancel_always(void *ud) { (void)ud; return true; }

static void session_init(p36_session *s, int ctx, int live_len, bool valid) {
    memset(s, 0, sizeof(*s));
    s->ctx_size = ctx;
    s->mtp_draft_token = -1;
    for (int i = 0; i < live_len; i++) p36_tokens_push(&s->checkpoint, 100 + i);
    s->checkpoint_valid = valid;
    s->cancel = cancel_always;   /* keeps prefill_range off the engine */
}

static void test_rewrite_from_common(void) {
    p36_tokens prompt = {0};
    char err[128] = {0};
    for (int i = 0; i < 5; i++) p36_tokens_push(&prompt, 100 + i);
    /* A live vision checkpoint must be rebuilt by the vision path, never
     * extended as text by the rewrite helper. */
    p36_session sv;
    session_init(&sv, 16, 3, true);
    sv.vision_state = true;
    CHECK(p36_session_rewrite_from_common(&sv, &prompt, 3, err, sizeof(err)) ==
          P36_SESSION_REWRITE_REBUILD_NEEDED);
    p36_tokens_free(&sv.checkpoint);
    /* A BROKEN session (valid=false, len>0) must not be resurrected. */
    p36_session sb;
    session_init(&sb, 4, 3, false);   /* ctx 4: the rebuild sync refuses early */
    (void)p36_session_rewrite_from_common(&sb, &prompt, 3, err, sizeof(err));
    CHECK(!sb.checkpoint_valid);
    p36_tokens_free(&sb.checkpoint);
    p36_tokens_free(&prompt);
}

static void test_invariants(void) {
    p36_session s;
    session_init(&s, 16, 2, true);
    CHECK(p36_session_check_invariants(&s) == NULL);
    s.mtp_draft_valid = true;                 /* valid draft with token -1 */
    CHECK(p36_session_check_invariants(&s) != NULL);
    s.mtp_draft_valid = false;
    s.rope_delta = 3;                         /* rope_delta without vision */
    CHECK(p36_session_check_invariants(&s) != NULL);
    s.rope_delta = 0;
    s.vision_count = 1;                       /* spans without vision_state */
    CHECK(p36_session_check_invariants(&s) != NULL);
    p36_tokens_free(&s.checkpoint);
}

static void test_payload_load_clears_vision(void) {
    p36_engine e;
    p36_session s;
    memset(&e, 0, sizeof(e));
    e.backend = P36_BACKEND_CPU;
    session_init(&s, 16, 0, false);
    s.cancel = NULL;
    s.engine = &e;                            /* runtime NULL: reserve_kv fails mid-load */
    s.vision_state = true;
    s.vision_count = 1;
    s.vision_spans = calloc(1, sizeof(*s.vision_spans));
    FILE *fp = tmpfile();
    CHECK(fp != NULL);
    if (fp) {
        uint32_t h[16] = {P36_PAYLOAD_MAGIC, P36_PAYLOAD_VERSION_TYPED_KV, 16, 0, 2,
                          P36_N_VOCAB, P36_N_LAYER, P36_N_HEAD_KV, P36_N_HEAD_DIM,
                          P36_N_VALUE_DIM, P36_N_SSM_CONV, P36_N_SSM_CONV_DIM,
                          P36_N_SSM_STATE, P36_N_SSM_DT_RANK,
                          P36_KV_CACHE_F16, P36_KV_CACHE_F16};
        fwrite(h, sizeof(h), 1, fp);
        rewind(fp);
        char err[128] = {0};
        CHECK(p36_session_load_payload(&s, fp, sizeof(h), err, sizeof(err)) != 0);
        fclose(fp);
    }
    CHECK(!s.vision_state && s.vision_count == 0 && s.vision_spans == NULL);
    CHECK(!s.checkpoint_valid && s.checkpoint.len == 0);
    p36_tokens_free(&s.checkpoint);
}

/* A SealKV payload (version 4) loads only into a SealKV cache, and a q8_0/q4_0 payload only into its own
 * types.  The refusal comes before the live state is touched: the session keeps its checkpoint. */
static void test_payload_cache_type_mismatch(void) {
    static const struct { uint32_t version, k, v; p36_kv_cache_type ek, ev; } cases[] = {
        {P36_PAYLOAD_VERSION_SEALKV, P36_KV_CACHE_SEALKV4, P36_KV_CACHE_SEALKV2, P36_KV_CACHE_Q8_0, P36_KV_CACHE_Q4_0},
        {P36_PAYLOAD_VERSION_TYPED_KV, P36_KV_CACHE_Q8_0, P36_KV_CACHE_Q4_0, P36_KV_CACHE_SEALKV4, P36_KV_CACHE_SEALKV2},
        {P36_PAYLOAD_VERSION_TYPED_KV, P36_KV_CACHE_SEALKV4, P36_KV_CACHE_SEALKV2, P36_KV_CACHE_SEALKV4, P36_KV_CACHE_SEALKV2},
        {P36_PAYLOAD_VERSION_SEALKV, P36_KV_CACHE_SEALKV2, P36_KV_CACHE_SEALKV2, P36_KV_CACHE_SEALKV4, P36_KV_CACHE_SEALKV2},
        {P36_PAYLOAD_VERSION_SEALKV, P36_KV_CACHE_Q8_0, P36_KV_CACHE_Q4_0, P36_KV_CACHE_Q8_0, P36_KV_CACHE_Q4_0},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        p36_engine e;
        p36_session s;
        memset(&e, 0, sizeof(e));
        e.backend = P36_BACKEND_CPU;
        e.cache_type_k = cases[i].ek;
        e.cache_type_v = cases[i].ev;
        session_init(&s, 16, 2, true);
        s.cancel = NULL;
        s.engine = &e;
        FILE *fp = tmpfile();
        CHECK(fp != NULL);
        if (!fp) continue;
        uint32_t h[16] = {P36_PAYLOAD_MAGIC, cases[i].version, 16, 0, 2,
                          P36_N_VOCAB, P36_N_LAYER, P36_N_HEAD_KV, P36_N_HEAD_DIM,
                          P36_N_VALUE_DIM, P36_N_SSM_CONV, P36_N_SSM_CONV_DIM,
                          P36_N_SSM_STATE, P36_N_SSM_DT_RANK, cases[i].k, cases[i].v};
        fwrite(h, sizeof(h), 1, fp);
        rewind(fp);
        char err[128] = {0};
        CHECK(p36_session_load_payload(&s, fp, sizeof(h), err, sizeof(err)) != 0);
        CHECK(strstr(err, "different cache type") != NULL);
        CHECK(s.checkpoint_valid && s.checkpoint.len == 2);
        fclose(fp);
        p36_tokens_free(&s.checkpoint);
    }
}

/* Render in a child with an alarm so an infinite loop fails instead of hanging.
 * expect==NULL accepts any output. */
/* CORE-4: logits_stale (cheap speculative rollback to the tail start) must not
 * be serialized: rt->logits is the verifier's, not this position's. */
static void test_payload_refuses_stale_logits(void) {
    p36_engine e;
    p36_session s;
    char err[128] = {0};
    memset(&e, 0, sizeof(e));
    e.backend = P36_BACKEND_CPU;
    session_init(&s, 16, 2, true);
    s.cancel = NULL;
    s.engine = &e;
    s.logits_stale = true;
    FILE *fp = tmpfile();
    CHECK(fp != NULL);
    if (fp) {
        CHECK(p36_session_save_payload(&s, fp, err, sizeof(err)) != 0);
        CHECK(strstr(err, "stale") != NULL);
        fclose(fp);
    }
    p36_tokens_free(&s.checkpoint);
}

static bool jinja_ok(const char *tmpl, const char *expect) {
    fflush(NULL);
    pid_t pid = fork();
    if (pid == 0) {
        alarm(5);
        p36_jinja_render_params params;
        memset(&params, 0, sizeof(params));
        char err[128] = {0};
        char *out = p36_jinja_render(tmpl, &params, err, sizeof(err));
        bool ok = out && (!expect || !strcmp(out, expect));
        if (!ok) fprintf(stderr, "  jinja got '%s' (%s)\n", out ? out : "(null)", err);
        _exit(ok ? 0 : 1);
    }
    int st = 0;
    waitpid(pid, &st, 0);
    return WIFEXITED(st) && WEXITSTATUS(st) == 0;
}

static void test_jinja_state(void) {
    /* break inside a macro that is not inside a loop must not end the caller's loop */
    CHECK(jinja_ok("{% macro m() %}{% break %}{% endmacro %}"
                   "{% for i in [1,2,3] %}{{ i }}{{ m() }}{% endfor %}", "123"));
    /* malformed list / call arguments must terminate */
    CHECK(jinja_ok("{{ [@] }}x", NULL));
    CHECK(jinja_ok("{{ f(@) }}x", NULL));
    /* block set ... endset */
    CHECK(jinja_ok("{%- set msg -%}hello {{ 'world' }}{%- endset -%}{{ msg }}", "hello world"));
    CHECK(jinja_ok("{%- set ns = namespace(v='') -%}{%- set ns.v -%}abc{%- endset -%}{{ ns.v }}", "abc"));
    /* generation ... endgeneration */
    CHECK(jinja_ok("a{%- generation -%}bc{%- endgeneration -%}d", "abcd"));
    /* tuple literals, dict literals, list concatenation */
    CHECK(jinja_ok("{% if 'b' in ('a', 'b', 'c') %}Y{% endif %}{% if 'z' not in ('a', 'b') %}N{% endif %}", "YN"));
    CHECK(jinja_ok("{%- set d = {'k': 'val', 'n': 2,} -%}{{ d['k'] }}:{{ d.n }}", "val:2"));
    CHECK(jinja_ok("{%- set xs = [1, 2] + [3] -%}{% for x in xs %}{{ x }}{% endfor %}", "123"));
    /* string indexing, slicing, and replace */
    CHECK(jinja_ok("{{ 'xhigh'[0] }}|{{ 'xhigh'[1:] }}|{{ 'xhigh'[-2:] }}|{{ 'a-b-a'.replace('a', 'Z') }}",
                   "x|high|gh|Z-b-Z"));
    /* sort filter with attribute */
    CHECK(jinja_ok("{%- set xs = [{'p': 2, 's': 'b'}, {'p': 0, 's': 'a'}, {'p': 1, 's': 'c'}] | sort(attribute='p') -%}"
                   "{% for x in xs %}{{ x.s }}{% endfor %}", "acb"));
    /* loop-local set does not leak across iterations */
    CHECK(jinja_ok("{% for i in [1, 2] %}{% if i == 1 %}{% set x = 'one' %}{% endif %}{{ x | default('none') }}|{% endfor %}",
                   "one|none|"));
    /* float literals, float filter/comparisons, dictsort, tojson sort_keys + separators */
    CHECK(jinja_ok("{%- set m = {'a': 0.0, 'b': 0.99} -%}"
                   "{% if m['a'] == 0.0 and m['b'] > 0.5 and ('0.25' | float) < 0.5 %}{{ m['b'] }}{% endif %}",
                   "0.99"));
    CHECK(jinja_ok("{%- set d = {'b': 2, 'a': 1} -%}"
                   "{% for k, v in d | dictsort(case_sensitive=true) %}{{ k }}={{ v }};{% endfor %}"
                   "|{{ d | tojson(sort_keys=true, separators=(',', ':')) }}",
                   "a=1;b=2;|{\"a\":1,\"b\":2}"));
}

/* A template that raises on medium (Qwen4) gets high; one that accepts medium keeps it; other errors still fail. */
static void test_jinja_medium_effort(void) {
    p36_jinja_render_params params = {.reasoning_effort = "medium"};
    char err[128] = {0};
    char *out = p36_jinja_render("{% if reasoning_effort not in ('xhigh', 'high', 'low') %}{{ raise_exception('bad effort') }}"
                                 "{% endif %}{{ reasoning_effort }}", &params, err, sizeof(err));
    CHECK(out && !strcmp(out, "high") && !err[0]);
    free(out);
    out = p36_jinja_render("{{ reasoning_effort }}", &params, err, sizeof(err));
    CHECK(out && !strcmp(out, "medium"));
    free(out);
    CHECK(!p36_jinja_render("{{ raise_exception('always') }}", &params, err, sizeof(err)) && strstr(err, "always"));
}

static void test_bcq_chat_template_discovery(void) {
    char dir[] = "/tmp/p36_bcq_tpl_XXXXXX";
    CHECK(mkdtemp(dir) != NULL);
    if (!dir[0]) return;
    char p_tpl[256], p_alt[256], p_man[256];
    snprintf(p_tpl, sizeof(p_tpl), "%s/chat_template.jinja", dir);
    snprintf(p_alt, sizeof(p_alt), "%s/custom.jinja", dir);
    snprintf(p_man, sizeof(p_man), "%s/bcq.json", dir);

    p36_engine e;
    p36_engine_options opt;
    bcq_manifest mf;

    /* 1. Optional: directory without any template leaves e.chat_template NULL. */
    memset(&e, 0, sizeof(e));
    memset(&opt, 0, sizeof(opt));
    memset(&mf, 0, sizeof(mf));
    bcq_load_chat_template(&e, &opt, &mf, dir);
    CHECK(e.chat_template == NULL);

    /* 2. Auto-detects chat_template.jinja when present. */
    FILE *fp = fopen(p_tpl, "wb");
    CHECK(fp != NULL);
    if (fp) { fputs("{{ 'auto-bcq' }}", fp); fclose(fp); }
    bcq_load_chat_template(&e, &opt, &mf, dir);
    CHECK(e.chat_template && !strcmp(e.chat_template, "{{ 'auto-bcq' }}"));
    free(e.chat_template);
    e.chat_template = NULL;

    /* 3. Explicit --chat-template off disables auto-loading. */
    opt.chat_template = "off";
    bcq_load_chat_template(&e, &opt, &mf, dir);
    CHECK(e.chat_template == NULL);

    /* 4. Explicit --no-jinja (disable_model_template) disables auto-loading. */
    opt.chat_template = NULL;
    opt.disable_model_template = true;
    bcq_load_chat_template(&e, &opt, &mf, dir);
    CHECK(e.chat_template == NULL);
    opt.disable_model_template = false;

    /* 5. bcq.json "chat_template" manifest field overrides default filename. */
    fp = fopen(p_alt, "wb");
    CHECK(fp != NULL);
    if (fp) { fputs("{{ 'from-manifest' }}", fp); fclose(fp); }
    fp = fopen(p_man, "wb");
    CHECK(fp != NULL);
    if (fp) { fputs("{\"format_version\":1,\"chat_template\":\"custom.jinja\"}", fp); fclose(fp); }
    CHECK(bcq_parse_manifest(&mf, dir));
    CHECK(mf.chat_template_declared && !strcmp(mf.chat_template_file, "custom.jinja"));
    bcq_load_chat_template(&e, &opt, &mf, dir);
    CHECK(e.chat_template && !strcmp(e.chat_template, "{{ 'from-manifest' }}"));
    free(e.chat_template);
    e.chat_template = NULL;
    free(mf.tensors);

    /* 6. Path traversal in bcq.json "chat_template" is rejected. */
    memset(&mf, 0, sizeof(mf));
    mf.chat_template_declared = true;
    snprintf(mf.chat_template_file, sizeof(mf.chat_template_file), "../escape.jinja");
    bcq_load_chat_template(&e, &opt, &mf, dir);
    CHECK(e.chat_template == NULL);

    unlink(p_tpl);
    unlink(p_alt);
    unlink(p_man);
    rmdir(dir);
}

static void test_hotlist_long_line(void) {
    int32_t experts[P36_N_LAYER][P36_N_EXPERT];
    uint32_t priorities[P36_N_LAYER][P36_N_EXPERT];
    uint32_t counts[P36_N_LAYER];
    bool seen[P36_N_LAYER][P36_N_EXPERT];
    uint32_t loaded = 0;
    memset(experts, 0, sizeof(experts));
    memset(priorities, 0, sizeof(priorities));
    memset(counts, 0, sizeof(counts));
    memset(seen, 0, sizeof(seen));
    char path[] = "/tmp/p36_hotlist_XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0);
    if (fd < 0) return;
    FILE *fp = fdopen(fd, "w");
    fprintf(fp, "0 1 5 # ");
    for (int i = 0; i < 400; i++) fputc('x', fp);   /* comment longer than the fgets buffer */
    fprintf(fp, "\n0 2 7\n");
    fclose(fp);
    CHECK(p36_streaming_hotlist_load_file(path, 16, experts, priorities, counts, seen, &loaded));
    CHECK(loaded == 2);
    unlink(path);
}

/* GDN recurrent-state precision selection: f16 by default, f32 on request (Qwen4 included). */
static void test_recur_state_precision(void) {
    p36_variant qwen4 = P36_VARIANT_QWEN4EXP, moe = P36_VARIANT_35B_A3B;
    CHECK(p36_recur_state_f16_select(qwen4, false, false, false, NULL));
    CHECK(p36_recur_state_f16_select(qwen4, false, false, false, ""));
    CHECK(p36_recur_state_f16_select(moe, false, false, false, NULL));
    CHECK(!p36_recur_state_f16_select(qwen4, false, false, false, "0"));
    CHECK(!p36_recur_state_f16_select(moe, false, false, false, "0"));
    CHECK(p36_recur_state_f16_select(qwen4, false, false, false, "1"));
    /* quality, ssd streaming and strict parity win over the env override. */
    CHECK(!p36_recur_state_f16_select(qwen4, true, false, false, "1"));
    CHECK(!p36_recur_state_f16_select(qwen4, false, true, false, NULL));
    CHECK(!p36_recur_state_f16_select(qwen4, false, false, true, "1"));
}

/* A language retry can resume with just one slot left. Lookup must not grow
 * the MTP block past that slot, even when the history would allow a match. */
static void test_spec_last_slot(void) {
    p36_engine e = {.mtp_draft_tokens = 5, .lookup_k = 8};
    p36_vulkan_runtime rt = {0};
    p36_session s = {.engine = &e, .runtime = &rt, .ctx_size = 16};
    p36_spec_cycle cycle;
    s.checkpoint.len = 15;
    /* Non-null sentinels only. A one-row step must return before KV allocation. */
    rt.last_h = rt.logits = (p36_gpu_tensor *)&rt;
    CHECK(p36_spec_draft_rows(&s, 1, 1, 2, NULL, 17, &cycle, NULL, 0) == P36_DR_PLAIN);
}

/* The hard thinking budget cuts the draft to one row (max_tokens = 1) with free context: no draft, no KV growth. */
static void test_spec_one_row_free_ctx(void) {
    p36_engine e = {.mtp_draft_tokens = 5, .lookup_k = 8};
    p36_vulkan_runtime rt = {0};
    p36_session s = {.engine = &e, .runtime = &rt, .ctx_size = 4096};
    p36_spec_cycle cycle;
    s.checkpoint.len = 0;
    /* Non-null sentinels only, as in test_spec_last_slot. */
    rt.last_h = rt.logits = (p36_gpu_tensor *)&rt;
    CHECK(p36_spec_draft_rows(&s, 1, 1, 2, NULL, 17, &cycle, NULL, 0) == P36_DR_PLAIN);
}

int main(void) {
    test_rewrite_from_common();
    test_invariants();
    test_payload_load_clears_vision();
    test_payload_refuses_stale_logits();
    test_payload_cache_type_mismatch();
    test_jinja_state();
    test_jinja_medium_effort();
    test_bcq_chat_template_discovery();
    test_hotlist_long_line();
    test_recur_state_precision();
    test_spec_last_slot();
    test_spec_one_row_free_ctx();
    if (failures) {
        fprintf(stderr, "state-machine tests: %d failure(s)\n", failures);
        return 1;
    }
    puts("state-machine tests: ok");
    return 0;
}
