/* Qwen4 BCQ pool coordinator: STUBS of the p36_pool_* interface.
 *
 * THE COORDINATOR PART REPLACES THIS FILE with src/core/core_qwen4_pool.inc (the coordinator core) and changes the one #include in
 * p36.c. Until then every call reports "not available", so:
 *   - a server started WITHOUT --qpool never calls any of these (every call site sits behind `s->qpool`), and
 *   - a server started WITH --qpool refuses to run (p36_qpool_available() is false, see server_18 main).
 *
 * Declarations and semantics: p36.h, "Qwen4 BCQ pool coordinator, the p36_pool_* interface". Keep every definition here in step
 * with that block; the replacement file must define each of them.
 *
 * Return conventions of the stubs: bool = false, int = -1 (broken / refused), prefill_settle = 0 (nothing in flight). */

#define P36_QPOOL_STUB_MSG "the Qwen4 pool coordinator is not built into this binary"

static void p36_qpool_stub_err(char *err, size_t errlen) {
    if (err && errlen) snprintf(err, errlen, "%s", P36_QPOOL_STUB_MSG);
}

bool p36_qpool_available(void) { return false; }

bool p36_pool_decode_supported(p36_engine *e) { (void)e; return false; }

int p36_pool_decode_submit(p36_session *s, int token, char *err, size_t errlen) {
    (void)s; (void)token;
    p36_qpool_stub_err(err, errlen);
    return -1;
}

int p36_pool_decode_wait_next(p36_engine *e, int timeout_ms, p36_session **out) {
    (void)e; (void)timeout_ms;
    if (out) *out = NULL;
    return -1;
}

int p36_pool_decode_finish(p36_session *s, char *err, size_t errlen) {
    (void)s;
    p36_qpool_stub_err(err, errlen);
    return -1;
}

int p36_pool_prefill_settle(p36_engine *e) { (void)e; return 0; }

bool p36_pool_head_remote(p36_engine *e) { (void)e; return false; }

int p36_pool_sample_arm(p36_session *s, const p36_remote_sample *rq, char *err, size_t errlen) {
    (void)s; (void)rq;
    p36_qpool_stub_err(err, errlen);
    return -1;
}

int p36_pool_sample_take(p36_session *s, p36_remote_sample_result *out) {
    (void)s; (void)out;
    return -1;
}

int p36_pool_sample_now(p36_session *s, const p36_remote_sample *rq, p36_remote_sample_result *out,
                        char *err, size_t errlen) {
    (void)s; (void)rq; (void)out;
    p36_qpool_stub_err(err, errlen);
    return -1;
}

void p36_pool_session_set_mtp(p36_session *s, bool on) { (void)s; (void)on; }

bool p36_pool_spec_supported(p36_engine *e) { (void)e; return false; }

int p36_pool_spec_start(p36_session *s, const p36_remote_sample *rq, uint32_t draft_cap, p36_pool_spec_result *out,
                        char *err, size_t errlen) {
    (void)s; (void)rq; (void)draft_cap; (void)out;
    p36_qpool_stub_err(err, errlen);
    return -1;
}

int p36_pool_spec_submit(p36_session *s, const int *verify, int n, const p36_remote_sample *rq, uint32_t draft_cap,
                         char *err, size_t errlen) {
    (void)s; (void)verify; (void)n; (void)rq; (void)draft_cap;
    p36_qpool_stub_err(err, errlen);
    return -1;
}

int p36_pool_spec_take(p36_session *s, p36_pool_spec_result *out) {
    (void)s; (void)out;
    return -1;
}
