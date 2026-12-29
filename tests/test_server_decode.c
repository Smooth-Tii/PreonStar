/* The request loop of the server (generate_job_inner) on a scripted engine. No model or device: the test supplies the
 * session calls and a seven token vocabulary, the server code is the real one. */
#define P36_SERVER_TEST_NO_MAIN
#define P36_SERVER_TEST
#include "../src/p36.h"

enum { T_END, T_CTL, T_OPEN, T_X, T_CLOSE, T_TEXT, T_USER, N_TOK };
static const char *const g_text[N_TOK] = {"<|im_end|>", "<|im_start|>", "{\"a\":\"", "x", "\"}", " more", "hi"};

static const int *g_script;     /* what the model says, one token per position after the prompt */
static int g_script_len, g_prompt_len;
static int g_pos, g_sync_calls, g_spec_calls;
static bool g_head_remote;

static int script_at(int pos) {
    const int i = pos - g_prompt_len;
    return i >= 0 && i < g_script_len ? g_script[i] : T_END;
}

static char *fake_token_text(p36_engine *e, int token, size_t *len) {
    (void)e;
    if (len) *len = strlen(g_text[token]);
    return strdup(g_text[token]);
}

/* The rule of the real engine: a control token has no text for the JSON modes. */
static char *fake_json_token_text(void *e, int token, size_t *len) {
    if (token == T_END || token == T_CTL) return NULL;
    return fake_token_text(e, token, len);
}

static int fake_token_eos(p36_engine *e) { (void)e; return T_END; }
static int fake_pos(p36_session *s) { (void)s; return g_pos; }
static int fake_ctx(p36_session *s) { (void)s; return 256; }
static int fake_common_prefix(p36_session *s, const p36_tokens *t) { (void)s; (void)t; return 0; }
static const p36_tokens *fake_tokens(p36_session *s) { static const p36_tokens none; (void)s; return &none; }
static int fake_sync(p36_session *s, const p36_tokens *t, char *err, size_t n) {
    (void)s; (void)err; (void)n;
    g_sync_calls++;
    g_pos = t->len;
    return 0;
}
static int fake_eval(p36_session *s, int token, char *err, size_t n) {
    (void)s; (void)token; (void)err; (void)n;
    g_pos++;
    return 0;
}
static void fake_rewind(p36_session *s, int pos) { (void)s; g_pos = pos; }
static bool fake_truncate(p36_session *s, int pos) { (void)s; (void)pos; return false; }
static void fake_invalidate(p36_session *s) { (void)s; g_pos = 0; }
static bool fake_false_session(p36_session *s) { (void)s; return false; }
static bool fake_false_engine(p36_engine *e) { (void)e; return false; }
static bool fake_true_engine(p36_engine *e) { (void)e; return true; }
static bool fake_head_remote(p36_engine *e) { (void)e; return g_head_remote; }
static int fake_drafts(p36_engine *e) { (void)e; return 4; }
static uint32_t fake_chunk(p36_engine *e) { (void)e; return 1024; }
static int fake_same_token(p36_session *s, int token) { (void)s; return token; }

static int fake_sample(p36_session *s, float t, int k, float p, float m, const int *v, int n, float pp, float fp,
                       float rp, const p36_logit_bias *b, uint64_t *rng) {
    (void)s; (void)t; (void)k; (void)p; (void)m; (void)v; (void)n; (void)pp; (void)fp; (void)rp; (void)b; (void)rng;
    return script_at(g_pos);
}

static int fake_argmax_excluding(p36_session *s, int id, const int *v, int n, float pp, float fp, float rp,
                                 const p36_logit_bias *b) {
    (void)s; (void)id; (void)v; (void)n; (void)pp; (void)fp; (void)rp; (void)b;
    return T_TEXT;
}

static int fake_schema_pick(p36_session *s, int preferred, p36_js_state *st, int *how) {
    (void)s;
    static const float logits[N_TOK] = {0, 6, 1, 3, 2, 1, 1};
    p36_js_state next = *st;
    const int tok = p36_js_pick(logits, N_TOK, preferred, st, fake_json_token_text, NULL, T_END, &next, how);
    if (tok != T_END) *st = next;
    return tok;
}

/* t0 and up to three verified drafts */
static int fake_speculative(p36_session *s, int t0, int max, int eos, const p36_spec_params *sp, int *out, int cap,
                            char *err, size_t n) {
    (void)s; (void)sp; (void)err; (void)n;
    int len = 0;
    g_spec_calls++;
    out[len++] = t0;
    while (len < 4 && len < max && len < cap && out[len - 1] != eos) {
        out[len] = script_at(g_pos + len);
        len++;
    }
    g_pos += len;
    return len;
}

#define p36_token_text fake_token_text
#define p36_engine_json_token_text fake_json_token_text
#define p36_token_eos fake_token_eos
#define p36_session_pos fake_pos
#define p36_session_ctx fake_ctx
#define p36_session_common_prefix fake_common_prefix
#define p36_session_tokens fake_tokens
#define p36_session_sync fake_sync
#define p36_session_eval fake_eval
#define p36_session_rewind fake_rewind
#define p36_session_truncate fake_truncate
#define p36_session_invalidate fake_invalidate
#define p36_session_has_vision_state fake_false_session
#define p36_session_in_think fake_false_session
#define p36_session_eos_to_think_close fake_same_token
#define p36_session_think_reopen_to_text fake_same_token
#define p36_session_sample_penalized fake_sample
#define p36_session_argmax_penalized_excluding fake_argmax_excluding
#define p36_session_json_schema_pick fake_schema_pick
#define p36_session_eval_speculative fake_speculative
#define p36_engine_is_inkling2 fake_false_engine
#define p36_engine_has_mtp fake_true_engine
#define p36_engine_spec_enabled fake_true_engine
#define p36_engine_mtp_draft_tokens fake_drafts
#define p36_engine_prefill_chunk fake_chunk
#define p36_pool_head_remote fake_head_remote
#define p36_pool_json_supported fake_true_engine
#define p36_pool_spec_supported fake_false_engine
#include "../src/p36_server.c"

static int fails;
#define CHECK(c, msg) do { if (!(c)) { fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); fails++; } } while (0)

/* Runs one non-stream chat request, returns the whole HTTP answer. */
static char *run(const int *script, int n, bool remote) {
    static p36_js_schema schema;
    static const char text[] = "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\"}},"
                               "\"required\":[\"a\"],\"additionalProperties\":false}";
    static char out[8192];
    server s;
    server_slot slot;
    job j;
    memset(&s, 0, sizeof(s));
    memset(&slot, 0, sizeof(slot));
    memset(&j, 0, sizeof(j));
    pthread_mutex_init(&s.mu, NULL);
    pthread_mutex_init(&s.inference_mu, NULL);
    pthread_mutex_init(&s.model_mu, NULL);
    pthread_mutex_init(&s.kv_mu, NULL);
    pthread_mutex_init(&s.tool_mu, NULL);
    pthread_mutex_init(&s.trace_mu, NULL);
    pthread_cond_init(&s.cv, NULL);
    pthread_cond_init(&s.model_cv, NULL);
    s.slots = &slot;
    s.slot_count = 1;
    s.qpool = remote;
    slot.srv = &s;
    request_init(&j.req, REQ_CHAT, 16);
    if (!schema.nodes) CHECK(p36_js_compile(text, strlen(text), &schema), "the schema compiles");
    j.req.json_mode = P36_JSON_MODE_STRICT_SCHEMA;
    j.req.json_schema = &schema;
    j.req.think_mode = P36_THINK_NONE;
    j.req.temperature = 0.0f;
    p36_tokens_push(&j.req.prompt, T_USER);
    p36_tokens_push(&j.req.prompt, T_USER);

    g_script = script;
    g_script_len = n;
    g_prompt_len = j.req.prompt.len;
    g_pos = g_sync_calls = g_spec_calls = 0;
    g_head_remote = remote;
    int fd[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, fd)) { perror("socketpair"); exit(1); }
    j.fd = fd[0];
    generate_job_inner(&s, &slot, &j);
    close(fd[0]);
    size_t len = 0;
    for (ssize_t got; (got = read(fd[1], out + len, sizeof(out) - 1 - len)) > 0; ) len += (size_t)got;
    out[len] = '\0';
    close(fd[1]);
    j.req.json_schema = NULL;   /* shared by the runs */
    request_free(&j.req);
    return out;
}

/* Drafts are verified by the model, not by the schema: a control token in one must not get into a string. */
static void test_control_token_in_draft(void) {
    static const int script[] = {T_OPEN, T_CTL, T_X, T_CLOSE};
    const char *r = run(script, 4, false);
    CHECK(g_spec_calls > 0, "drafts ran");
    CHECK(strstr(r, "200 OK") != NULL, "status 200");
    CHECK(strstr(r, "{\\\"a\\\":\\\"x") != NULL, "the answer is the object");
    CHECK(strstr(r, "im_start") == NULL, "no control token in the string");
}

/* A last stage that runs the head on another node cannot enforce a schema: refuse before the prefill, not after it. */
static void test_schema_refused_before_prefill(void) {
    static const int script[] = {T_OPEN, T_X, T_CLOSE};
    const char *r = run(script, 3, true);
    CHECK(strstr(r, "400 Bad Request") != NULL, "status 400");
    CHECK(strstr(r, "needs a local head") != NULL, "the reason is in the answer");
    CHECK(g_sync_calls == 0, "no prefill");
}

int main(void) {
    test_control_token_in_draft();
    test_schema_refused_before_prefill();
    if (fails) return 1;
    puts("test_server_decode: ok");
    return 0;
}
