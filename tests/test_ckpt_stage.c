/* Bitwise gate for the per-stage checkpoint (docs/distributed-inference.md).
 *
 * A session that is restored from snapshots taken at two positions (the second beyond the SWA ring size) must give exactly the same
 * logits for the next decode steps as the session that was never interrupted.  Variants:
 *   whole model [0,48), combined parts (KV and tail in every file): base at N1, delta at N
 *   ring parts [0,6) [6,42) [42,48), combined parts
 *   ring parts, production shape: KV rows [0,N1), KV rows [N1,N), then ONE tail at N (KV part and tail part in separate files)
 * Also: a snapshot for a different range and a truncated snapshot must be refused.  Needs a model and a corpus:
 *   P36_TEST_MODEL=<gguf> P36_TEST_CORPUS=<text> P36_INK_KV_Q8=1 ./tests/test_ckpt_stage
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../p36.h"
#include "../p36_ckpt.h"

#define N_STEPS 8
#define MAX_FILES 3
static int g_fail;
#define CHECK(cond, ...) do { if (!(cond)) { g_fail++; fprintf(stderr, "FAIL: "); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

static p36_tokens slice(const p36_tokens *c, int off, int len) {
    p36_tokens t = {0};
    for (int i = 0; i < len; i++) p36_tokens_push(&t, c->v[off + i]);
    return t;
}

static long snap(p36_session *s, uint32_t a, uint32_t b, uint32_t from, uint32_t parts, FILE **out) {
    char err[256] = {0};
    FILE *f = tmpfile();
    if (!f) return -1;
    if (p36_inkling2_stage_snapshot(s, a, b, from, parts, f, err, sizeof(err)) != 0) { fprintf(stderr, "snapshot [%u,%u) from %u parts %u failed: %s\n", a, b, from, parts, err); fclose(f); return -1; }
    fflush(f);
    long n = ftell(f);
    rewind(f);
    *out = f;
    return n;
}

typedef struct { int at_n1; uint32_t from, parts; uint32_t rows_expect; } step_t;

int main(void) {
    const char *model = getenv("P36_TEST_MODEL"), *corpus_path = getenv("P36_TEST_CORPUS");
    if (!model || !corpus_path) { printf("skipped: set P36_TEST_MODEL and P36_TEST_CORPUS\n"); return 0; }
    p36_engine_options opt = {0};
    opt.model_path = model;
    opt.backend = P36_BACKEND_VULKAN;
    opt.context_size = 8192;
    opt.session_count = 6;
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
    const int N1 = 1500, N = 3000;   /* N1 > 1024: the SWA ring has wrapped at the base already, at N it has wrapped again */
    if (corpus.len < N + 10) { fprintf(stderr, "corpus too short (%d)\n", corpus.len); return 1; }
    const int nv = p36_engine_vocab_size(e);
    const size_t vb = (size_t)nv * sizeof(float);
    char err[256] = {0};

    /* reference: never interrupted, same two-step prefill as the checkpointed session (chunk boundaries change the last bits of the state) */
    p36_tokens full = slice(&corpus, 0, N), part = slice(&corpus, 0, N1);
    p36_session *A = NULL;
    if (p36_session_create(&A, e, 8192) != 0 || p36_session_sync(A, &part, err, sizeof(err)) != 0 ||
        p36_session_sync(A, &full, err, sizeof(err)) != 0) { fprintf(stderr, "reference prefill failed: %s\n", err); return 1; }
    int dt[N_STEPS];
    float *ref = malloc(N_STEPS * vb);
    for (int i = 0; i < N_STEPS; i++) {
        dt[i] = p36_session_argmax(A);
        if (p36_session_eval(A, dt[i], err, sizeof(err)) != 0) { fprintf(stderr, "reference decode failed: %s\n", err); return 1; }
        int n = 0;
        memcpy(ref + (size_t)i * nv, p36_session_logits(A, &n), vb);
    }
    p36_session_free(A);

    static const uint32_t cuts_whole[2] = { 0, 48 };
    static const uint32_t cuts_ring[4] = { 0, 6, 42, 48 };
    static const step_t combined[2] = { { 1, 0, P36_CKPT_KV | P36_CKPT_TAIL, (uint32_t)N1 }, { 0, (uint32_t)N1, P36_CKPT_KV | P36_CKPT_TAIL, (uint32_t)N } };
    static const step_t chain[3] = { { 1, 0, P36_CKPT_KV, (uint32_t)N1 }, { 0, (uint32_t)N1, P36_CKPT_KV, (uint32_t)N }, { 0, 0, P36_CKPT_TAIL, (uint32_t)N } };
    const struct { const char *name; const uint32_t *c; int n; const step_t *st; int ns; } variants[] = {
        { "whole model [0,48), combined parts", cuts_whole, 1, combined, 2 },
        { "ring parts [0,6) [6,42) [42,48), combined parts", cuts_ring, 3, combined, 2 },
        { "ring parts, KV [0,N1) + KV [N1,N) + one tail at N", cuts_ring, 3, chain, 3 },
    };
    for (int vi = 0; vi < 3; vi++) {
        const int np = variants[vi].n, ns = variants[vi].ns;
        const step_t *st = variants[vi].st;
        p36_session *B = NULL;
        if (p36_session_create(&B, e, 8192) != 0 || p36_session_sync(B, &part, err, sizeof(err)) != 0) { fprintf(stderr, "B prefill failed: %s\n", err); return 1; }
        FILE *files[3][MAX_FILES] = {{0}};
        long bytes[3][MAX_FILES] = {{0}}, total = 0;
        for (int si = 0; si < ns; si++)
            if (st[si].at_n1)
                for (int k = 0; k < np; k++) { bytes[k][si] = snap(B, variants[vi].c[k], variants[vi].c[k + 1], st[si].from, st[si].parts, &files[k][si]); total += bytes[k][si]; }
        if (p36_session_sync(B, &full, err, sizeof(err)) != 0) { fprintf(stderr, "B extend failed: %s\n", err); return 1; }
        for (int si = 0; si < ns; si++)
            if (!st[si].at_n1)
                for (int k = 0; k < np; k++) { bytes[k][si] = snap(B, variants[vi].c[k], variants[vi].c[k + 1], st[si].from, st[si].parts, &files[k][si]); total += bytes[k][si]; }
        p36_session_free(B);
        bool ok = true;
        for (int k = 0; k < np; k++) for (int si = 0; si < ns; si++) ok = ok && bytes[k][si] > 0;
        CHECK(ok, "%s: snapshots failed", variants[vi].name);
        if (!ok) continue;

        p36_session *C = NULL;
        if (p36_session_create(&C, e, 8192) != 0) return 1;
        int rc = 0;
        for (int si = 0; si < ns && rc == 0; si++)
            for (int k = 0; k < np && rc == 0; k++) {
                uint32_t rows = 0, got_parts = 0;
                rc = p36_inkling2_stage_restore(C, variants[vi].c[k], variants[vi].c[k + 1], files[k][si], (uint64_t)bytes[k][si], &rows, &got_parts, err, sizeof(err));
                CHECK(rc == 0 && rows == st[si].rows_expect && got_parts == st[si].parts, "%s: restore step %d part %d rc=%d rows=%u parts=%u %s", variants[vi].name, si, k, rc, rows, got_parts, err);
            }
        if (rc == 0) rc = p36_inkling2_stage_restore_finish(C, full.v, (uint32_t)N, err, sizeof(err));
        bool same = rc == 0;
        for (int i = 0; i < N_STEPS && same; i++) {
            if (p36_session_eval(C, dt[i], err, sizeof(err)) != 0) { same = false; break; }
            int n = 0;
            if (memcmp(ref + (size_t)i * nv, p36_session_logits(C, &n), vb) != 0) {
                same = false;
                fprintf(stderr, "%s: logits differ at decode step %d\n", variants[vi].name, i);
            }
        }
        printf("%s %s: %ld bytes in %d files, %d decode steps after restore %s\n", same ? "PASS" : "FAIL", variants[vi].name, total, np * ns, N_STEPS,
               same ? "bitwise equal to the uninterrupted session" : "DIFFER");
        CHECK(same, "%s restore equality", variants[vi].name);

        if (vi == 0) {   /* refusals, using the first whole-model snapshot */
            uint32_t rows = 0, pr = 0;
            rewind(files[0][0]);
            rc = p36_inkling2_stage_restore(C, 6, 42, files[0][0], (uint64_t)bytes[0][0], &rows, &pr, err, sizeof(err));
            printf("%s snapshot of [0,48) refused for range [6,42) (rc=%d: %s)\n", rc != 0 ? "PASS" : "FAIL", rc, err);
            CHECK(rc != 0, "range mismatch must be refused");
            rewind(files[0][0]);
            rc = p36_inkling2_stage_restore(C, 0, 48, files[0][0], (uint64_t)bytes[0][0] - 100, &rows, &pr, err, sizeof(err));
            printf("%s truncated length refused (rc=%d: %s)\n", rc != 0 ? "PASS" : "FAIL", rc, err);
            CHECK(rc != 0, "truncated snapshot must be refused");
        }
        p36_session_free(C);
        for (int k = 0; k < np; k++) for (int si = 0; si < ns; si++) fclose(files[k][si]);
    }
    /* ---- variant 4: through the store (take, writer thread, load with CRC, restore), ring parts, one store per part ---- */
    {
        char root[256];
        const char *tmp = getenv("TMPDIR");
        snprintf(root, sizeof(root), "%.200s/p36_ckpt_gpu_%d", (tmp && *tmp) ? tmp : "/tmp", (int)getpid());
        p36_ckpt_store *stores[3] = {0};
        p36_session *B = NULL;
        bool ok = true;
        if (p36_session_create(&B, e, 8192) != 0 || p36_session_sync(B, &part, err, sizeof(err)) != 0) { fprintf(stderr, "B prefill failed: %s\n", err); return 1; }
        for (int k = 0; k < 3; k++) stores[k] = p36_ckpt_open(root, 7, cuts_ring[k], cuts_ring[k + 1], err, sizeof(err));
        for (int pass = 0; pass < 2 && ok; pass++) {
            if (pass == 1 && p36_session_sync(B, &full, err, sizeof(err)) != 0) { fprintf(stderr, "B extend failed: %s\n", err); return 1; }
            for (int k = 0; k < 3; k++) {
                int rc = p36_inkling2_ckpt_take(B, stores[k], cuts_ring[k], cuts_ring[k + 1], err, sizeof(err));
                CHECK(rc == 0, "variant 4 take part %d pass %d rc=%d %s", k, pass, rc, err);
                ok = ok && rc == 0;
                CHECK(p36_ckpt_wait(stores[k]) == 0, "variant 4 writer failed part %d: %s", k, p36_ckpt_last_err(stores[k]));
            }
        }
        p36_session_free(B);
        uint64_t disk = 0;
        for (int k = 0; k < 3; k++) { uint64_t b = 0; p36_ckpt_committed(stores[k], NULL, NULL, &b); disk += b; p36_ckpt_close(stores[k]); }
        p36_session *C = NULL;
        if (p36_session_create(&C, e, 8192) != 0) return 1;
        int rc = 0;
        uint32_t rows = 0;
        for (int k = 0; k < 3 && rc == 0; k++) {
            rc = p36_inkling2_ckpt_restore(C, root, 7, cuts_ring[k], cuts_ring[k + 1], full.v, (uint32_t)N, (uint32_t)N, k == 0, &rows, err, sizeof(err));
            CHECK(rc == 0 && rows == (uint32_t)N, "variant 4 restore part %d rc=%d rows=%u %s", k, rc, rows, err);
        }
        bool same = rc == 0;
        for (int i = 0; i < N_STEPS && same; i++) {
            if (p36_session_eval(C, dt[i], err, sizeof(err)) != 0) { same = false; break; }
            int n = 0;
            if (memcmp(ref + (size_t)i * nv, p36_session_logits(C, &n), vb) != 0) { same = false; fprintf(stderr, "variant 4: logits differ at decode step %d\n", i); }
        }
        printf("%s through the store (take, writer thread, CRC load, restore), ring parts: %llu bytes on disk, %d decode steps %s\n", same ? "PASS" : "FAIL",
               (unsigned long long)disk, N_STEPS, same ? "bitwise equal to the uninterrupted session" : "DIFFER");
        CHECK(same, "variant 4 equality");
        /* a history that differs in one token must be refused */
        p36_tokens other = slice(&corpus, 0, N);
        other.v[1234] ^= 1;
        p36_session *D = NULL;
        if (p36_session_create(&D, e, 8192) != 0) return 1;
        rc = p36_inkling2_ckpt_restore(D, root, 7, 0, 6, other.v, (uint32_t)N, (uint32_t)N, true, &rows, err, sizeof(err));
        printf("%s restore with a different token history refused (rc=%d: %s)\n", rc == 1 ? "PASS" : "FAIL", rc, err);
        CHECK(rc == 1, "token hash mismatch must be refused with rc 1");
        p36_tokens_free(&other);
        p36_session_free(D);
        p36_session_free(C);
        for (int k = 0; k < 3; k++) p36_ckpt_remove(root, 7, cuts_ring[k], cuts_ring[k + 1]);
        rmdir(root);
    }
    free(ref);
    p36_tokens_free(&full); p36_tokens_free(&part); p36_tokens_free(&corpus);
    p36_engine_close(e);
    printf(g_fail ? "RESULT FAIL (%d)\n" : "RESULT OK (%d failures)\n", g_fail);
    return g_fail ? 1 : 0;
}
