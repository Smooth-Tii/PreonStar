/* Bitwise gate for pipeline stages of the Inkling decode (RPC phase R1).
 *
 * A decode step run as stage_run(0, a) -> boundary -> stage_run(a, n) must give exactly the same logits as the
 * unsplit step.  Reference for 1 row: p36_session_eval (production single decode).  Reference for 4 rows:
 * p36_sessions_eval_batch (production batched decode).  Every stage owns its own session, prefilled with the
 * same prompt, as a stage process does.  Cuts: before the loop core (6) and after it (42) of Inkling-2-Mini
 * (48 logical layers).  Needs a model and a corpus:
 *   P36_TEST_MODEL=<gguf> P36_TEST_CORPUS=<text> ./tests/test_inkling2_stage_split [--quick]
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../p36.h"

#define N_LOGICAL 48u
#define MAX_STAGES 3
#define BND_CAP (512u * 1024u)

static int g_fail;
#define CHECK(cond, ...) do { if (!(cond)) { g_fail++; fprintf(stderr, "FAIL: "); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

typedef struct { const char *name; int n_cuts; uint32_t cuts[2]; } partition;
static const partition parts[] = {
    { "2 stages, cut at 6", 1, { 6, 0 } },
    { "2 stages, cut at 42", 1, { 42, 0 } },
    { "3 stages, cuts at 6 and 42", 2, { 6, 42 } },
};

static p36_session *make_session(p36_engine *e, const p36_tokens *prompt) {
    char err[256] = {0};
    p36_session *s = NULL;
    if (p36_session_create(&s, e, 8192) != 0 || !s) { fprintf(stderr, "session create failed\n"); return NULL; }
    if (p36_session_sync(s, prompt, err, sizeof(err)) != 0) { fprintf(stderr, "sync failed: %s\n", err); p36_session_free(s); return NULL; }
    return s;
}

static p36_tokens slice(const p36_tokens *c, int off, int len) {
    p36_tokens t = {0};
    for (int i = 0; i < len; i++) p36_tokens_push(&t, c->v[off + i]);
    return t;
}

/* Run one split decode step for n_rows rows over `part`.  stage sessions: ss[k][r].  Returns 0 and the logits. */
static int run_split(p36_engine *e, const partition *part, p36_session *ss[MAX_STAGES][4], uint32_t n_rows,
                     const int *tokens, float *logits_out) {
    uint32_t bound[MAX_STAGES + 1];
    int n_stage = part->n_cuts + 1;
    bound[0] = 0;
    for (int k = 0; k < part->n_cuts; k++) bound[k + 1] = part->cuts[k];
    bound[n_stage] = N_LOGICAL;
    uint8_t *buf[2] = { malloc(BND_CAP), malloc(BND_CAP) };
    size_t bytes = 0;
    char err[256] = {0};
    int rc = 0;
    for (int k = 0; k < n_stage && rc == 0; k++) {
        const bool last = k == n_stage - 1;
        size_t out_bytes = 0;
        rc = p36_inkling2_stage_run(e, ss[k], n_rows, tokens, bound[k], bound[k + 1],
                                    k ? buf[(k - 1) & 1] : NULL, k ? bytes : 0,
                                    last ? NULL : buf[k & 1], BND_CAP, last ? NULL : &out_bytes,
                                    last ? logits_out : NULL, err, sizeof(err));
        if (rc != 0) fprintf(stderr, "stage %d [%u,%u) failed rc=%d: %s\n", k, bound[k], bound[k + 1], rc, err);
        bytes = out_bytes;
        if (!last) printf("    boundary after layer %u: %zu bytes for %u row(s)\n", bound[k + 1], bytes, n_rows);
    }
    free(buf[0]);
    free(buf[1]);
    return rc;
}

static int run_gate(const char *model, const char *corpus_path, bool quick) {
    p36_engine_options opt = {0};
    opt.model_path = model;
    opt.backend = P36_BACKEND_VULKAN;
    opt.context_size = 8192;
    opt.session_count = 8;
    opt.prefill_chunk = 512;
    p36_engine *e = NULL;
    if (p36_engine_open(&e, &opt) != 0 || !e) { fprintf(stderr, "engine open failed\n"); return 1; }

    FILE *fp = fopen(corpus_path, "rb");
    if (!fp) { fprintf(stderr, "cannot open corpus\n"); return 1; }
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    rewind(fp);
    char *txt = malloc((size_t)fsz + 1);
    if (!txt || fread(txt, 1, (size_t)fsz, fp) != (size_t)fsz) return 1;
    txt[fsz] = 0;
    fclose(fp);
    p36_tokens corpus = {0};
    p36_tokenize_text(e, txt, &corpus);
    free(txt);
    if (corpus.len < 9000) { fprintf(stderr, "corpus too short (%d)\n", corpus.len); return 1; }
    const int nv = p36_engine_vocab_size(e);
    const size_t vb = (size_t)nv * sizeof(float);

    /* ---- 1 row: stage split against production single decode ---- */
    const int frontiers_full[4] = { 700, 1500, 2600, 4090 };
    const int frontiers_quick[1] = { 700 };
    const int *fr = quick ? frontiers_quick : frontiers_full;
    const int nfr = getenv("P36_TEST_STAGE_ONLY4") ? 0 : (quick ? 1 : 4);
    const char *reps_env = getenv("P36_TEST_STAGE_REPS");
    const int reps = reps_env ? atoi(reps_env) : 1;
    int off = 0;
    for (int fi = 0; fi < nfr; fi++) {
        p36_tokens prompt = slice(&corpus, off, fr[fi]);
        off += fr[fi];
        p36_session *z = make_session(e, &prompt);
        if (!z) return 1;
        int tok = p36_session_argmax(z);
        char err[256] = {0};
        if (p36_session_eval(z, tok, err, sizeof(err)) != 0) { fprintf(stderr, "reference eval failed: %s\n", err); return 1; }
        int n = 0;
        float *ref = malloc(vb);
        memcpy(ref, p36_session_logits(z, &n), vb);
        p36_session_free(z);
        for (size_t pi = 0; pi < sizeof(parts) / sizeof(parts[0]); pi++) {
            p36_session *ss[MAX_STAGES][4] = {{0}};
            int n_stage = parts[pi].n_cuts + 1;
            for (int k = 0; k < n_stage; k++) { ss[k][0] = make_session(e, &prompt); if (!ss[k][0]) return 1; }
            float *got = malloc(vb);
            int rc = run_split(e, &parts[pi], ss, 1, &tok, got);
            bool same = rc == 0 && memcmp(ref, got, vb) == 0;
            printf("%s N=1 frontier=%d %s: %s\n", same ? "PASS" : "FAIL", fr[fi], parts[pi].name,
                   same ? "logits bitwise equal to p36_session_eval" : "logits differ or stage failed");
            CHECK(same, "N=1 frontier %d %s", fr[fi], parts[pi].name);
            free(got);
            for (int k = 0; k < n_stage; k++) p36_session_free(ss[k][0]);
        }
        free(ref);
        p36_tokens_free(&prompt);
    }

    /* ---- 4 rows: stage split against production batched decode ---- */
    for (int rep = 0; rep < reps; rep++) {
        printf("  4-row rep %d of %d\n", rep + 1, reps);
        const int lens[4] = { 300, 600, 900, 1200 };
        p36_tokens pr[4];
        p36_session *r[4];
        p36_decode_item items[4];
        int toks[4];
        for (int i = 0; i < 4; i++) {
            pr[i] = slice(&corpus, 5000 + i * 1300, lens[i]);
            r[i] = make_session(e, &pr[i]);
            if (!r[i]) return 1;
            toks[i] = p36_session_argmax(r[i]);
            items[i].session = r[i];
            items[i].token = toks[i];
        }
        char err[256] = {0};
        if (p36_sessions_eval_batch(items, 4, err, sizeof(err)) != 0) { fprintf(stderr, "reference batch failed: %s\n", err); return 1; }
        float *ref = malloc(4 * vb);
        for (int i = 0; i < 4; i++) { int n = 0; memcpy(ref + (size_t)i * nv, p36_session_logits(r[i], &n), vb); }
        for (int i = 0; i < 4; i++) p36_session_free(r[i]);
        for (size_t pi = 0; pi < sizeof(parts) / sizeof(parts[0]); pi++) {
            if (quick && pi > 0) break;
            p36_session *ss[MAX_STAGES][4] = {{0}};
            int n_stage = parts[pi].n_cuts + 1;
            for (int k = 0; k < n_stage; k++)
                for (int i = 0; i < 4; i++) { ss[k][i] = make_session(e, &pr[i]); if (!ss[k][i]) return 1; }
            float *got = malloc(4 * vb);
            int rc = run_split(e, &parts[pi], ss, 4, toks, got);
            bool same = rc == 0 && memcmp(ref, got, 4 * vb) == 0;
            printf("%s N=4 %s: %s\n", same ? "PASS" : "FAIL", parts[pi].name,
                   same ? "logits bitwise equal to p36_sessions_eval_batch" : "logits differ or stage failed");
            CHECK(same, "N=4 %s", parts[pi].name);
            free(got);
            for (int k = 0; k < n_stage; k++) for (int i = 0; i < 4; i++) p36_session_free(ss[k][i]);
        }
        free(ref);
        for (int i = 0; i < 4; i++) p36_tokens_free(&pr[i]);
    }

    /* ---- chunked prefill across the cuts: logits of the last token, then the next decode step ---- */
    if (!getenv("P36_TEST_STAGE_NO_PREFILL")) {
        const int plen = 1100;                    /* chunks of 512, 512, 76 */
        const uint32_t chunk = 512;
        p36_tokens prompt = slice(&corpus, 3000, plen);
        char err[256] = {0};
        p36_session *z = NULL;
        if (p36_session_create(&z, e, 8192) != 0 || p36_session_sync(z, &prompt, err, sizeof(err)) != 0) { fprintf(stderr, "prefill reference failed: %s\n", err); return 1; }
        int n = 0;
        float *ref_pre = malloc(vb), *ref_dec = malloc(vb);
        memcpy(ref_pre, p36_session_logits(z, &n), vb);
        int dtok = p36_session_argmax(z);
        if (p36_session_eval(z, dtok, err, sizeof(err)) != 0) { fprintf(stderr, "prefill reference decode failed: %s\n", err); return 1; }
        memcpy(ref_dec, p36_session_logits(z, &n), vb);
        p36_session_free(z);
        const size_t cap = 32u * 1024u * 1024u;
        for (size_t pi = 0; pi < sizeof(parts) / sizeof(parts[0]); pi++) {
            const int n_stage = parts[pi].n_cuts + 1;
            uint32_t bound[MAX_STAGES + 1];
            bound[0] = 0;
            for (int k = 0; k < parts[pi].n_cuts; k++) bound[k + 1] = parts[pi].cuts[k];
            bound[n_stage] = N_LOGICAL;
            p36_session *ss[MAX_STAGES] = {0};
            for (int k = 0; k < n_stage; k++) {
                if (p36_session_create(&ss[k], e, 8192) != 0) return 1;
            }
            uint8_t *buf[2] = { malloc(cap), malloc(cap) };
            float *got_pre = malloc(vb), *got_dec = malloc(vb);
            int rc = 0;
            size_t bytes = 0, biggest = 0;
            for (int pos = 0; pos < plen && rc == 0; pos += (int)chunk) {
                const uint32_t nt = (uint32_t)((plen - pos) < (int)chunk ? (plen - pos) : (int)chunk);
                const bool final_chunk = pos + (int)nt >= plen;
                bytes = 0;
                for (int k = 0; k < n_stage && rc == 0; k++) {
                    const bool last = k == n_stage - 1;
                    size_t out_bytes = 0;
                    rc = p36_inkling2_stage_prefill(e, ss[k], prompt.v + pos, nt, bound[k], bound[k + 1],
                                                    k ? buf[(k - 1) & 1] : NULL, k ? bytes : 0,
                                                    last ? NULL : buf[k & 1], cap, last ? NULL : &out_bytes,
                                                    (last && final_chunk) ? got_pre : NULL, err, sizeof(err));
                    if (rc != 0) fprintf(stderr, "prefill stage %d [%u,%u) chunk at %d failed rc=%d: %s\n", k, bound[k], bound[k + 1], pos, rc, err);
                    bytes = out_bytes;
                    if (out_bytes > biggest) biggest = out_bytes;
                }
            }
            bool same_pre = rc == 0 && memcmp(ref_pre, got_pre, vb) == 0;
            bool same_dec = false;
            if (rc == 0) {
                p36_session *sv[MAX_STAGES][4] = {{0}};
                for (int k = 0; k < n_stage; k++) sv[k][0] = ss[k];
                same_dec = run_split(e, &parts[pi], sv, 1, &dtok, got_dec) == 0 && memcmp(ref_dec, got_dec, vb) == 0;
            }
            printf("%s prefill %d tokens in chunks of %u, %s (largest boundary %zu bytes): last-token logits %s, next decode step %s\n",
                   (same_pre && same_dec) ? "PASS" : "FAIL", plen, chunk, parts[pi].name, biggest,
                   same_pre ? "bitwise equal" : "DIFFER", same_dec ? "bitwise equal" : "DIFFER");
            CHECK(same_pre && same_dec, "chunked prefill %s", parts[pi].name);
            free(buf[0]); free(buf[1]); free(got_pre); free(got_dec);
            for (int k = 0; k < n_stage; k++) p36_session_free(ss[k]);
        }
        free(ref_pre); free(ref_dec);
        p36_tokens_free(&prompt);
    }

    /* ---- refusals ---- */
    {
        p36_tokens prompt = slice(&corpus, 0, 300);
        p36_session *s = make_session(e, &prompt);
        int tok = p36_session_argmax(s);
        uint8_t *b = malloc(BND_CAP);
        size_t nb = 0;
        char err[256] = {0};
        int rc = p36_inkling2_stage_run(e, &s, 1, &tok, 0, 10, NULL, 0, b, BND_CAP, &nb, NULL, err, sizeof(err));
        printf("%s cut inside the loop core refused (rc=%d: %s)\n", rc != 0 ? "PASS" : "FAIL", rc, err);
        CHECK(rc != 0, "a cut at layer 10 must be refused");
        rc = p36_inkling2_stage_run(e, &s, 1, &tok, 6, N_LOGICAL, NULL, 0, NULL, 0, NULL, (float *)b, err, sizeof(err));
        printf("%s missing input boundary refused (rc=%d)\n", rc != 0 ? "PASS" : "FAIL", rc);
        CHECK(rc != 0, "il_start>0 without boundary must be refused");
        free(b);
        p36_session_free(s);
        p36_tokens_free(&prompt);
    }

    p36_tokens_free(&corpus);
    p36_engine_close(e);
    printf(g_fail ? "RESULT FAIL (%d)\n" : "RESULT OK (%d failures)\n", g_fail);
    return g_fail ? 1 : 0;
}

int main(int argc, char **argv) {
    const char *model = getenv("P36_TEST_MODEL");
    const char *corpus = getenv("P36_TEST_CORPUS");
    bool quick = false;
    for (int i = 1; i < argc; i++) if (!strcmp(argv[i], "--quick")) quick = true;
    if (!model || !corpus) { printf("skipped: set P36_TEST_MODEL and P36_TEST_CORPUS\n"); return 0; }
    return run_gate(model, corpus, quick);
}
