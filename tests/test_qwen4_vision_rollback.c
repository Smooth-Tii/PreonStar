/* Model-backed gate: a Qwen4 vision session rolled back to a stage snapshot
 * continues bit-identically.  Not part of `make check`.
 *
 *   P36_TEST_MODEL=<bcq dir> P36_TEST_VISION=<mmproj.gguf> [P36_TEST_IMAGE=<png>] ./tests/test_qwen4_vision_rollback
 *
 * This is the p36-server tool-turn path: the prompt P (with an image) is
 * prefilled, the model generates X, and the next prompt is P+Y where Y spells
 * the reply with another token split.  Instead of replaying P+Y from token 0,
 * the server rolls back to a snapshot taken at the end of P.
 *   control:  sync P, sync P+Y                                   -> logits, 8 greedy steps
 *   rollback: sync P, MARK, sync P+X, MARK (twice), ROLLBACK (picks the P mark), sync P+Y -> must match bitwise
 * Every logits row is compared with memcmp. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../p36.h"

#define CTX 4096
#define N_STEP 8

static int g_fail;
#define CHECK(cond, ...) do { if (!(cond)) { g_fail++; printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); } } while (0)

static int argmax(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}

static void append_text(p36_engine *e, p36_tokens *dst, const p36_tokens *base, const char *text) {
    p36_tokens t = {0};
    p36_tokenize_text(e, text, &t);
    for (int i = 0; i < base->len; i++) p36_tokens_push(dst, base->v[i]);
    for (int i = 0; i < t.len; i++) p36_tokens_push(dst, t.v[i]);
    p36_tokens_free(&t);
}

static int sync(p36_session *s, const p36_tokens *p, const p36_vision_span *span) {
    char err[256] = {0};
    int rc = p36_session_sync_vision(s, p, span, 1, err, sizeof(err));
    if (rc) printf("sync failed at %d tokens: %s\n", p->len, err);
    return rc;
}

/* Logits after `prompt`, then N_STEP greedy steps; rows[N_STEP + 1][nv]. */
static int run_tail(p36_session *s, p36_tokens *prompt, const p36_vision_span *span, float *rows, int nv) {
    for (int k = 0; k <= N_STEP; k++) {
        int n = 0;
        const float *l = p36_session_logits(s, &n);
        if (!l || n != nv) { printf("no logits at step %d\n", k); return 1; }
        memcpy(rows + (size_t)k * nv, l, (size_t)nv * sizeof(float));
        if (k == N_STEP) break;
        p36_tokens_push(prompt, argmax(l, nv));
        if (sync(s, prompt, span)) return 1;
    }
    return 0;
}

int main(void) {
    const char *model = getenv("P36_TEST_MODEL");
    const char *vision = getenv("P36_TEST_VISION");
    const char *image = getenv("P36_TEST_IMAGE");
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (!model || !vision) { printf("skipped: set P36_TEST_MODEL and P36_TEST_VISION\n"); return 0; }
    if (!image) image = "tests/vision-fixtures/text.png";

    p36_engine_options opt = {0};
    opt.model_path = model;
    opt.vision_path = vision;
    opt.backend = P36_BACKEND_VULKAN;
    opt.context_size = CTX;
    opt.session_count = 2;
    p36_engine *e = NULL;
    if (p36_engine_open(&e, &opt) != 0 || !e) { fprintf(stderr, "engine open failed\n"); return 1; }
    const int nv = p36_engine_vocab_size(e);

    char err[256] = {0};
    p36_vision_embedding emb = {0};
    if (!p36_engine_vision_encode_file(e, image, &emb, err, sizeof(err))) {   /* 1 = ok */
        fprintf(stderr, "vision encode failed: %s\n", err);
        return 1;
    }
    p36_tokens P = {0};
    p36_vision_span span = {0};
    if (!p36_chat_append_vision_message(e, &P, "user", "Read the text in this image, then call a tool.",
                                        &span, &emb, err, sizeof(err))) {   /* 1 = ok */
        fprintf(stderr, "vision prompt failed: %s\n", err);
        return 1;
    }
    p36_chat_append_assistant_prefix(e, &P, P36_THINK_HIGH);

    /* X and Y share a start, then differ, like a sampled reply and its canonical re-tokenization. */
    p36_tokens PX = {0}, PY = {0};
    append_text(e, &PX, &P, "The image shows some text. I will now read the file notes.txt with the read tool and"
                            " compare it, carefully, token by token, with what the picture says.");
    append_text(e, &PY, &P, "The image shows some text. Next: read notes.txt.");
    printf("vision rollback gate: |P|=%d (image %u tokens at %u), |X|=%d, |Y|=%d\n",
           P.len, span.embedding.token_count, span.token_start, PX.len - P.len, PY.len - P.len);

    p36_session *a = NULL, *b = NULL;
    if (p36_session_create(&a, e, CTX) || p36_session_create(&b, e, CTX)) { fprintf(stderr, "session create failed\n"); return 1; }
    float *ra = malloc((size_t)(N_STEP + 1) * nv * sizeof(float));
    float *rb = malloc((size_t)(N_STEP + 1) * nv * sizeof(float));

    /* control */
    p36_tokens ya = {0};
    for (int i = 0; i < PY.len; i++) p36_tokens_push(&ya, PY.v[i]);
    if (sync(a, &P, &span) || sync(a, &ya, &span) || run_tail(a, &ya, &span, ra, nv)) return 1;

    /* rollback */
    p36_tokens yb = {0};
    for (int i = 0; i < PY.len; i++) p36_tokens_push(&yb, PY.v[i]);
    if (sync(b, &P, &span)) return 1;
    int rc = p36_session_mark(b, err, sizeof(err));
    CHECK(rc == 0, "mark of a vision session at %d: %s", P.len, err);
    if (rc) return 1;
    if (sync(b, &PX, &span)) return 1;
    /* the server marks the end of every sync: this newer mark is past what P+Y shares, so the P mark is used */
    rc = p36_session_mark(b, err, sizeof(err));
    CHECK(rc == 0, "second mark at %d: %s", PX.len, err);
    rc = p36_session_mark(b, err, sizeof(err));   /* same position again: must not evict the P mark */
    CHECK(rc == 0, "repeated mark at %d: %s", PX.len, err);
    /* a mark past what the next prompt shares is not used */
    rc = p36_session_rollback_to_mark(b, P.len - 1, err, sizeof(err));
    CHECK(rc < 0, "rollback to a mark past max_pos was accepted (%d)", rc);
    rc = p36_session_rollback_to_mark(b, PY.len, err, sizeof(err));
    CHECK(rc == P.len, "rollback of a vision session: got %d, want %d: %s", rc, P.len, err);
    if (rc != P.len) return 1;
    if (sync(b, &yb, &span) || run_tail(b, &yb, &span, rb, nv)) return 1;

    int equal = 0;
    for (int k = 0; k <= N_STEP; k++) {
        const bool same = !memcmp(ra + (size_t)k * nv, rb + (size_t)k * nv, (size_t)nv * sizeof(float));
        CHECK(same, "logits row %d differ (control argmax %d, rollback argmax %d)", k,
              argmax(ra + (size_t)k * nv, nv), argmax(rb + (size_t)k * nv, nv));
        equal += same;
    }
    printf("rollback vs control: %d of %d logits rows bitwise equal\n", equal, N_STEP + 1);

    /* p36_session_rewind on a vision session (the speculative-cut path): b is at PY+8 greedy tokens.  Rewinding to
     * PY+3 must not drop the session; it rolls back to the P mark and replays Y+3 in one sync.  Control: a session
     * that syncs P, then P+Y+3 in one call (the same row chunks). */
    {
        const int cut = PY.len + 3;
        p36_tokens pc = {0};
        for (int i = 0; i < cut; i++) p36_tokens_push(&pc, yb.v[i]);
        p36_session_rewind(b, cut);
        CHECK(p36_session_pos(b) == cut && p36_session_has_vision_state(b),
              "rewind of a vision session: pos %d (want %d), vision state %d", p36_session_pos(b), cut,
              p36_session_has_vision_state(b));
        p36_session_invalidate(a);
        if (sync(a, &P, &span) || sync(a, &pc, &span)) return 1;
        int na = 0, nb = 0;
        const float *la = p36_session_logits(a, &na);
        const float *lb = p36_session_logits(b, &nb);
        const bool same = la && lb && na == nv && nb == nv && !memcmp(la, lb, (size_t)nv * sizeof(float));
        CHECK(same, "logits after rewind to %d differ from control", cut);
        printf("rewind to %d: session kept, logits %s\n", cut, same ? "bitwise equal" : "DIFFER");
        p36_tokens_free(&pc);
    }

    /* A reset (every image-set change goes through one) voids the mark. */
    p36_session_invalidate(b);
    rc = p36_session_rollback_to_mark(b, PY.len, err, sizeof(err));
    CHECK(rc < 0, "rollback after a session reset was accepted (%d)", rc);

    free(ra); free(rb);
    p36_tokens_free(&P); p36_tokens_free(&PX); p36_tokens_free(&PY);
    p36_tokens_free(&ya); p36_tokens_free(&yb);
    p36_vision_embedding_free(&emb);
    p36_session_free(a); p36_session_free(b);
    p36_engine_close(e);
    printf(g_fail ? "vision rollback gate: %d FAIL\n" : "vision rollback gate: OK\n", g_fail);
    return g_fail ? 1 : 0;
}
