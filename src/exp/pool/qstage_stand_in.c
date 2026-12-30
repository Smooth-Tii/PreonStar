/* A stand-in for the engine, without weights and without a GPU (qstage_stand_in.h). tests/p36-qstage-stand-in is the worker linked
 * with it, so the test runs the real worker over TCP on every host. These are the engine's own function names. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "p36.h"
#include "p36x.h"
#include "p36_qstage_proto_v3.h"
#include "qstage_stand_in.h"

struct p36_engine { int unused; };
struct p36_session {
    uint32_t ctx, pos;
    uint32_t spec_pos, spec_n;               /* the last draft rows */
    int64_t snap_pos[QS3_SNAP_SLOTS];        /* -1 = empty */
    uint64_t *state;                         /* ctx + 1. state[0] is set by the first forward, it depends on the layer range */
};

int p36_engine_open(p36_engine **out, const p36_engine_options *opt) {
    unsigned char b[STAND_IN_FILE_BYTES + 1u];
    *out = NULL;
    FILE *f = fopen(opt->model_path, "rb");
    if (!f) { fprintf(stderr, "p36-qstage: cannot open %s\n", opt->model_path); return 1; }
    const size_t n = fread(b, 1, sizeof(b), f);
    fclose(f);
    if (n != STAND_IN_FILE_BYTES || memcmp(b, stand_in_file, n) != 0) {
        fprintf(stderr, "p36-qstage: this is the test build, it runs only the stand-in model of tests/exp/test_qstage_worker.c\n");
        return 1;
    }
    *out = calloc(1, sizeof(**out));
    return *out ? 0 : 1;
}
void p36_engine_close(p36_engine *e) { free(e); }
p36_kv_cache_type p36_default_kv_cache_type_k(p36_backend b, bool ssd) { (void)b; (void)ssd; return P36_KV_CACHE_F16; }
p36_kv_cache_type p36_default_kv_cache_type_v(p36_backend b, bool ssd) { (void)b; (void)ssd; return P36_KV_CACHE_F16; }
bool p36_parse_kv_cache_type(const char *s, p36_kv_cache_type *out) { (void)s; (void)out; return false; }
void p36_engine_ple_file(const char *path) { (void)path; }
void p36_engine_kv_types_given(bool k, bool v) { (void)k; (void)v; }
int p36_engine_stage_width(p36_engine *e) { (void)e; return (int)STAND_IN_WIDTH; }
int p36_engine_n_layer(p36_engine *e) { (void)e; return (int)STAND_IN_LAYERS; }

int p36_session_create(p36_session **out, p36_engine *e, int ctx_size) {
    (void)e;
    *out = NULL;
    if (ctx_size < 1 || ctx_size > (int)STAND_IN_CTX) return 1;
    p36_session *s = calloc(1, sizeof(*s));
    if (!s) return 1;
    s->ctx = (uint32_t)ctx_size;
    s->state = calloc((size_t)s->ctx + 1u, sizeof(*s->state));
    if (!s->state) { free(s); return 1; }
    for (uint32_t i = 0; i < QS3_SNAP_SLOTS; i++) s->snap_pos[i] = -1;
    *out = s;
    return 0;
}
void p36_session_invalidate(p36_session *s) {
    s->pos = 0u;
    for (uint32_t i = 0; i < QS3_SNAP_SLOTS; i++) s->snap_pos[i] = -1;
}
void p36_session_free(p36_session *s) {
    if (s) free(s->state);
    free(s);
}

int p36_qwen_stage_forward(p36_session *s, const int *tokens, uint32_t n_tok, uint32_t pos0, uint32_t il0, uint32_t il1,
                           const float *in_hidden, float *out_hidden, bool want_logits) {
    static const float none[STAND_IN_WIDTH];     /* the first stage has no input rows */
    (void)il1;
    if (want_logits || pos0 != s->pos || n_tok > s->ctx - s->pos) return -1;
    if (tokens[0] == STAND_IN_SLOW) nanosleep(&(struct timespec){ .tv_nsec = 300000000L }, NULL);
    if (pos0 == 0u) s->state[0] = stand_in_start(il0);
    for (uint32_t i = 0; i < n_tok; i++)
        s->state[pos0 + i + 1u] = stand_in_row(s->state[pos0 + i], tokens[i], pos0 + i, in_hidden ? in_hidden + (size_t)i * STAND_IN_WIDTH : none,
                                               out_hidden + (size_t)i * STAND_IN_WIDTH);
    s->pos = pos0 + n_tok;
    return 0;
}

int p36_session_snapshot_stage(p36_session *s, uint32_t il_lo, uint32_t il_hi, uint32_t snap_id, int pos) {
    (void)il_lo; (void)il_hi;
    if (snap_id >= QS3_SNAP_SLOTS || (uint32_t)pos != s->pos) return -1;
    s->snap_pos[snap_id] = pos;
    return 0;
}
/* The worker has checked that expected_pos is not ahead of the session. */
int p36_session_rollback_stage(p36_session *s, uint32_t il_lo, uint32_t il_hi, uint32_t snap_id, int expected_pos) {
    (void)il_lo; (void)il_hi;
    if (snap_id >= QS3_SNAP_SLOTS || s->snap_pos[snap_id] < 0 || s->snap_pos[snap_id] != expected_pos) return -1;
    s->pos = (uint32_t)expected_pos;
    return 0;
}

int p36_session_spec_snapshot(p36_session *s, uint32_t n_tok) { s->spec_pos = s->pos; s->spec_n = n_tok; return 0; }
void p36_session_spec_capture_end(p36_session *s) { (void)s; }
int p36_session_spec_rollback(p36_session *s, uint32_t keep_n) {
    if (keep_n > s->spec_n || s->pos != s->spec_pos + s->spec_n) return -1;
    s->pos = s->spec_pos + keep_n;
    return 0;
}
