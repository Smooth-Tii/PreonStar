/* Model-backed gate for Qwen4 BCQ stage snapshot / rollback / save / load.  Not part of `make check`.
 *
 *   P36_TEST_MODEL=<bcq dir> [P36_TEST_CORPUS=<text>] [P36_TEST_PREFILL_CHUNK=n] ./tests/test_qwen4_stage_snap [--config K]
 * Run it on a node with the model, one --config per process on 16 GB boards.
 *
 * One full engine; the stages are sessions on it (as tests/test_qwen4_stage_split --mode split).  Partitions:
 *   0: [0,40)   1: [0,20)+[20,40)   2: [0,1)+[1,21)+[21,40)      --config K runs one (16 GB boards: one per process).
 * Script per partition:
 *   prefill 1998 tokens (engine chunks), 8 greedy steps -> pos 2006 (a QSA block is half full).  SNAPSHOT 0.
 *   M_ref = one 60-row chunk (crosses the 2048 sparse threshold) + 8 steps -> L1.  SNAPSHOT 1 at E.  MTP draft d1.
 *   ROLLBACK 1, MTP draft == d1.  8 steps -> Lb.  ROLLBACK 1, the same 8 steps == Lb.
 *   ROLLBACK 0, M_alt (60 other tokens + 8 steps).  ROLLBACK 1 must be refused (other tokens).
 *   ROLLBACK 0, M_ref again == L1, MTP draft == d1.  Refusals: wrong pos, slot 2, pos != session, verify pending.
 *   SAVE/LOAD: ckpt store take at A, 16 steps, take at B (KV delta + tail), 8 steps -> Lz.  Free the sessions.
 *   Restore from the store: logits at B and the 8 steps == Lz.  Then a direct save/load of one KV|TAIL record: same.
 * Every logits row is compared with memcmp. */
#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "../p36.h"
#include "../p36_ckpt.h"

#define CTX 4096
#define PROMPT_LEN 1998
#define N_STEP 8
#define M_LEN 60
#define MAX_ST 3
#define MAX_HIST 2400

static int g_fail;
#define CHECK(cond, ...) do { if (!(cond)) { g_fail++; printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); } } while (0)

static int argmax_row(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}

static bool same_rows(const char *what, const float *ref, const float *got, size_t n) {
    if (memcmp(ref, got, n * sizeof(float)) == 0) return true;
    size_t first = 0;
    double maxd = 0.0;
    bool found = false;
    for (size_t i = 0; i < n; i++) {
        uint32_t a, b;
        memcpy(&a, &ref[i], 4);
        memcpy(&b, &got[i], 4);
        if (a != b && !found) { first = i; found = true; }
        double d = fabs((double)ref[i] - (double)got[i]);
        if (d > maxd || isnan(d)) maxd = d;
    }
    printf("    %s: first mismatch at %zu (ref %.9g got %.9g), max abs diff %.6g over %zu floats\n",
           what, first, (double)ref[first], (double)got[first], maxd, n);
    return false;
}

static char *read_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return NULL;
    fseek(fp, 0, SEEK_END);
    long n = ftell(fp);
    rewind(fp);
    char *t = malloc((size_t)n + 1);
    if (!t || fread(t, 1, (size_t)n, fp) != (size_t)n) { fclose(fp); free(t); return NULL; }
    t[n] = 0;
    fclose(fp);
    return t;
}

typedef struct {
    const char *name;
    int n;
    uint32_t b[MAX_ST + 1];
    p36_engine *e;
    p36_session *s[MAX_ST];
    int32_t hist[MAX_HIST];   /* tokens the sessions hold */
    uint32_t pos;
} chain;

static uint8_t *g_buf[2];
static size_t g_cap;
static int g_nv;

static int chain_open(chain *c) {
    for (int k = 0; k < c->n; k++)
        if (p36_session_create(&c->s[k], c->e, CTX) != 0) { fprintf(stderr, "%s: session %d failed\n", c->name, k); return 1; }
    c->pos = 0;
    return 0;
}

static void chain_close(chain *c) {
    for (int k = 0; k < c->n; k++) { p36_session_free(c->s[k]); c->s[k] = NULL; }
}

/* One pass through every stage (as the stage split gate).  run: 1-token decode, else prefill/verify with flags. */
static int chain_pass(chain *c, const int *toks, uint32_t n_tok, bool run, uint32_t flags, float *logits_out) {
    char err[256] = {0};
    size_t bytes = 0;
    for (int k = 0; k < c->n; k++) {
        const bool last = k == c->n - 1;
        size_t ob = 0;
        int rc = run
            ? p36_qwen4_stage_run_f(c->e, &c->s[k], 1, toks, c->b[k], c->b[k + 1],
                                    k ? g_buf[(k - 1) & 1] : NULL, k ? bytes : 0,
                                    last ? NULL : g_buf[k & 1], g_cap, last ? NULL : &ob,
                                    last ? logits_out : NULL, err, sizeof(err), 0u)
            : p36_qwen4_stage_prefill_f(c->e, c->s[k], toks, n_tok, c->b[k], c->b[k + 1],
                                        k ? g_buf[(k - 1) & 1] : NULL, k ? bytes : 0,
                                        last ? NULL : g_buf[k & 1], g_cap, last ? NULL : &ob,
                                        last ? logits_out : NULL, err, sizeof(err), flags);
        if (rc != 0) { printf("    %s: stage %d [%u,%u) rc=%d: %s\n", c->name, k, c->b[k], c->b[k + 1], rc, err); return rc; }
        bytes = ob;
    }
    if (!(flags & P36_STAGE_VERIFY)) {
        for (uint32_t i = 0; i < n_tok; i++) c->hist[c->pos + i] = toks[i];
        c->pos += n_tok;
    }
    return 0;
}

/* Prefill n tokens in engine chunks (the same rows per call); logits of the last row into out. */
static int chain_prefill(chain *c, const int *toks, uint32_t n, uint32_t chunk, float *out) {
    for (uint32_t off = 0; off < n; off += chunk) {
        uint32_t nt = n - off < chunk ? n - off : chunk;
        if (chain_pass(c, toks + off, nt, false, 0u, off + nt >= n ? out : NULL) != 0) return 1;
    }
    return 0;
}

/* n decode steps.  toks: given tokens, or NULL = greedy from *last (the chosen tokens go to toks_out).
 * Logits of every step go to rows (n x nv). */
static int chain_steps(chain *c, int n, const int *toks, int *toks_out, const float *last, float *rows) {
    for (int i = 0; i < n; i++) {
        int t = toks ? toks[i] : argmax_row(i ? rows + (size_t)(i - 1) * g_nv : last, g_nv);
        if (toks_out) toks_out[i] = t;
        if (chain_pass(c, &t, 1, true, 0u, rows + (size_t)i * g_nv) != 0) return 1;
    }
    return 0;
}

/* SNAPSHOT / ROLLBACK on every stage.  Returns the number of stages that accepted. */
static int chain_snap(chain *c, uint32_t slot, uint32_t pos, bool rollback, bool quiet) {
    char err[256];
    int ok = 0;
    for (int k = 0; k < c->n; k++) {
        int rc = rollback ? p36_qwen4_stage_rollback(c->e, c->s[k], c->b[k], c->b[k + 1], slot, pos, err, sizeof(err))
                          : p36_qwen4_stage_snapshot(c->e, c->s[k], c->b[k], c->b[k + 1], slot, pos, err, sizeof(err));
        if (rc == 0) ok++;
        else if (!quiet) printf("    %s: %s stage %d rc=%d: %s\n", c->name, rollback ? "rollback" : "snapshot", k, rc, err);
    }
    if (rollback && ok == c->n) c->pos = pos;
    return ok;
}

static int mtp_draft(chain *c, int tok, int *d, float *m) {
    return p36_test_qwen4_mtp_draft(c->s[c->n - 1], tok, d, m);
}

static bool same_draft(const char *what, int d0, float m0, int d1, float m1) {
    if (d0 == d1 && memcmp(&m0, &m1, sizeof(m0)) == 0) return true;
    printf("    %s: draft %d margin %.9g, expected %d margin %.9g\n", what, d1, (double)m1, d0, (double)m0);
    return false;
}

/* Card #280: this test fills the MTP KV on every row (the engine opens with the fill on and never turns it off), so
 * the last stage's watermark is its position.  Set it before every snapshot/save the way the p36-stage worker does. */
static void mtp_mark(chain *c, bool mtp) {
    if (mtp) p36_qwen4_stage_set_mtp_end(c->s[c->n - 1], c->pos);
}

/* Save/load part.  Returns failed comparisons. */
static int run_saveload(chain *c, uint32_t chunk, const float *last_logits, bool mtp) {
    int fails = 0;
    char err[256] = {0}, root[256];
    const size_t vb = (size_t)g_nv * sizeof(float);
    float *rows = malloc((size_t)(16 + N_STEP) * vb), *lz = malloc((size_t)N_STEP * vb), *lb = malloc(vb);
    int toks16[16], toksz[N_STEP];
    (void)chunk;
    const char *tmp = getenv("TMPDIR");
    snprintf(root, sizeof(root), "%s/q4snap_ckpt_XXXXXX", tmp && tmp[0] ? tmp : "/tmp");
    if (!mkdtemp(root)) { printf("    mkdtemp failed\n"); fails++; goto out; }
    p36_ckpt_store *st[MAX_ST] = {0};
    for (int k = 0; k < c->n; k++) {
        st[k] = p36_ckpt_open(root, 0, c->b[k], c->b[k + 1], err, sizeof(err));
        if (!st[k]) { printf("    ckpt open stage %d: %s\n", k, err); fails++; goto out; }
    }
    const uint32_t A = c->pos;
    mtp_mark(c, mtp);
    for (int k = 0; k < c->n; k++) {
        if (p36_qwen4_ckpt_take(c->s[k], st[k], c->b[k], c->b[k + 1], err, sizeof(err)) != 0 || p36_ckpt_wait(st[k]) != 0) {
            printf("    ckpt take A stage %d: %s / %s\n", k, err, p36_ckpt_last_err(st[k])); fails++; goto out;
        }
    }
    if (chain_steps(c, 16, NULL, toks16, last_logits, rows) != 0) { fails++; goto out; }
    const uint32_t B = c->pos;
    memcpy(lb, rows + (size_t)15 * g_nv, vb);
    mtp_mark(c, mtp);
    for (int k = 0; k < c->n; k++) {
        if (p36_qwen4_ckpt_take(c->s[k], st[k], c->b[k], c->b[k + 1], err, sizeof(err)) != 0 || p36_ckpt_wait(st[k]) != 0) {
            printf("    ckpt take B stage %d: %s / %s\n", k, err, p36_ckpt_last_err(st[k])); fails++; goto out;
        }
        uint32_t cr = 0, ke = 0; uint64_t disk = 0;
        p36_ckpt_committed(st[k], &cr, &ke, &disk);
        printf("    stage %d [%u,%u): store rows %u kv_end %u, %llu bytes on disk\n", k, c->b[k], c->b[k + 1], cr, ke,
               (unsigned long long)disk);
    }
    /* direct record of KV|TAIL from 0 at B */
    char dpath[MAX_ST][320];
    uint64_t dbytes[MAX_ST];
    for (int k = 0; k < c->n; k++) {
        snprintf(dpath[k], sizeof(dpath[k]), "%s/direct_%d.q4sc", root, k);
        FILE *f = fopen(dpath[k], "wb");
        int rc = f ? p36_qwen4_stage_save(c->s[k], c->b[k], c->b[k + 1], 0, P36_CKPT_KV | P36_CKPT_TAIL, f, err, sizeof(err)) : -EIO;
        long sz = f ? ftell(f) : -1;
        if (f) fclose(f);
        dbytes[k] = (uint64_t)sz;
        uint64_t want = p36_qwen4_stage_save_bytes(c->s[k], c->b[k], c->b[k + 1], 0, P36_CKPT_KV | P36_CKPT_TAIL);
        if (rc != 0 || sz < 0 || (uint64_t)sz != want) {
            printf("    direct save stage %d rc=%d bytes %ld (sizing says %llu): %s\n", k, rc, sz, (unsigned long long)want, err);
            fails++; goto out;
        }
        printf("    stage %d direct record %llu bytes, snapshot slot %llu bytes\n", k, (unsigned long long)want,
               (unsigned long long)p36_qwen4_stage_snapshot_bytes(c->s[k], c->b[k], c->b[k + 1]));
    }
    /* card #280: the live MTP draft at B (it attends the MTP KV rows [0, B)); a restore must give the same bits */
    const int tB = argmax_row(lb, g_nv);
    int dB = -1, dr = -1;
    float mB = 0.0f, mr = 0.0f;
    if (mtp && mtp_draft(c, tB, &dB, &mB) != 0) { printf("    MTP draft at B failed\n"); fails++; goto out; }
    if (chain_steps(c, N_STEP, NULL, toksz, lb, lz) != 0) { fails++; goto out; }
    int32_t histB[MAX_HIST];
    memcpy(histB, c->hist, (size_t)B * sizeof(int32_t));
    for (int k = 0; k < c->n; k++) { p36_ckpt_close(st[k]); st[k] = NULL; }
    (void)A;

    for (int pass = 0; pass < 2; pass++) {
        const char *how = pass == 0 ? "store restore" : "direct load";
        chain_close(c);
        if (chain_open(c) != 0) { fails++; goto out; }
        for (int k = 0; k < c->n; k++) {
            int rc;
            uint32_t rows_out = 0, parts = 0;
            if (pass == 0) {
                rc = p36_qwen4_ckpt_restore(c->s[k], root, 0, c->b[k], c->b[k + 1], histB, B, B, true, &rows_out, err, sizeof(err));
            } else {
                FILE *f = fopen(dpath[k], "rb");
                rc = f ? p36_qwen4_stage_load(c->s[k], c->b[k], c->b[k + 1], f, dbytes[k], &rows_out, &parts, err, sizeof(err)) : -EIO;
                if (f) fclose(f);
                if (rc == 0) rc = p36_qwen4_stage_load_finish(c->s[k], histB, B, err, sizeof(err));
            }
            if (rc != 0 || rows_out != B) { printf("    %s stage %d rc=%d rows %u (want %u): %s\n", how, k, rc, rows_out, B, err); fails++; goto out; }
        }
        memcpy(c->hist, histB, (size_t)B * sizeof(int32_t));
        c->pos = B;
        int n = 0;
        const float *rl = p36_session_logits(c->s[c->n - 1], &n);
        char what[96];
        snprintf(what, sizeof(what), "%s: logits at %u", how, B);
        if (!rl || !same_rows(what, lb, rl, (size_t)g_nv)) fails++;
        if (mtp) {   /* card #280: watermark restored (version 2 record) and the MTP KV gives the live draft */
            const uint32_t me = p36_qwen4_stage_mtp_end(c->s[c->n - 1]);
            if (me != B) { printf("    %s: MTP watermark %u after the restore, want %u\n", how, me, B); fails++; }
            snprintf(what, sizeof(what), "%s: MTP draft at %u", how, B);
            if (mtp_draft(c, tB, &dr, &mr) != 0 || !same_draft(what, dB, mB, dr, mr)) fails++;
        }
        if (chain_steps(c, N_STEP, toksz, NULL, NULL, rows) != 0) { fails++; goto out; }
        int bad = 0;
        for (int i = 0; i < N_STEP; i++) {
            snprintf(what, sizeof(what), "%s: step %d after restore", how, i);
            if (!same_rows(what, lz + (size_t)i * g_nv, rows + (size_t)i * g_nv, (size_t)g_nv)) bad++;
        }
        fails += bad;
        printf("    %s at %u (base at %u + delta): logits %s, %d of %d steps bitwise equal\n", how, B, A,
               fails ? "checked" : "equal", N_STEP - bad, N_STEP);
    }
    /* a record refuses a stage of another range */
    if (c->n > 1) {
        FILE *f = fopen(dpath[0], "rb");
        uint32_t ro = 0, pa = 0;
        int rc = f ? p36_qwen4_stage_load(c->s[1], c->b[1], c->b[2], f, dbytes[0], &ro, &pa, err, sizeof(err)) : 0;
        if (f) fclose(f);
        CHECK(rc != 0, "record of stage 0 loaded into stage 1");
        if (rc != 0) printf("    refused as expected: %s\n", err);
    }
out:
    free(rows); free(lz); free(lb);
    return fails;
}

static int run_chain(chain *c, const p36_tokens *corpus, uint32_t chunk, bool mtp) {
    const size_t vb = (size_t)g_nv * sizeof(float);
    int fails = 0;
    char err[256];
    float *pre = malloc(vb), *la = malloc(vb), *got = malloc(vb);
    float *l1 = malloc((size_t)N_STEP * vb), *lb = malloc((size_t)N_STEP * vb), *rows = malloc((size_t)N_STEP * vb);
    int t1[N_STEP], tb[N_STEP], ta[N_STEP], t0[N_STEP];
    const int *mref = corpus->v + PROMPT_LEN, *malt = corpus->v + 500;
    int d1 = -1, dx = -1; float m1 = 0.0f, mx = 0.0f;
    if (chain_open(c) != 0) { fails++; goto out; }
    if (chain_prefill(c, corpus->v, PROMPT_LEN, chunk, pre) != 0) { fails++; goto out; }
    if (chain_steps(c, N_STEP, NULL, t0, pre, rows) != 0) { fails++; goto out; }
    const uint32_t S0 = c->pos;
    if (chain_snap(c, 0, S0, false, false) != c->n) { fails++; goto out; }
    /* M_ref, first run */
    if (chain_prefill(c, mref, M_LEN, chunk, la) != 0 || chain_steps(c, N_STEP, NULL, t1, la, l1) != 0) { fails++; goto out; }
    const uint32_t E = c->pos;
    if (chain_snap(c, 1, E, false, false) != c->n) { fails++; goto out; }
    const int tE = argmax_row(l1 + (size_t)(N_STEP - 1) * g_nv, g_nv);
    if (mtp) {
        if (mtp_draft(c, tE, &d1, &m1) != 0) { printf("    MTP draft failed\n"); fails++; goto out; }
        if (chain_snap(c, 1, E, true, false) != c->n) { fails++; goto out; }
        if (mtp_draft(c, tE, &dx, &mx) != 0 || !same_draft("MTP draft after rollback to E", d1, m1, dx, mx)) fails++;
    }
    if (chain_steps(c, N_STEP, NULL, tb, l1 + (size_t)(N_STEP - 1) * g_nv, lb) != 0) { fails++; goto out; }
    /* rollback 1, same steps */
    if (chain_snap(c, 1, E, true, false) != c->n) { fails++; goto out; }
    if (chain_steps(c, N_STEP, tb, NULL, NULL, rows) != 0) { fails++; goto out; }
    int bad = 0;
    char what[96];
    for (int i = 0; i < N_STEP; i++) {
        snprintf(what, sizeof(what), "rollback to E=%u, step %d", E, i);
        if (!same_rows(what, lb + (size_t)i * g_nv, rows + (size_t)i * g_nv, (size_t)g_nv)) bad++;
    }
    fails += bad;
    printf("    rollback slot 1 (pos %u): %d of %d steps bitwise equal\n", E, N_STEP - bad, N_STEP);
    /* rollback 0, other tokens, slot 1 refused, rollback 0, M_ref again */
    if (chain_snap(c, 0, S0, true, false) != c->n) { fails++; goto out; }
    if (chain_prefill(c, malt, M_LEN, chunk, got) != 0 || chain_steps(c, N_STEP, NULL, ta, got, rows) != 0) { fails++; goto out; }
    {
        int acc = chain_snap(c, 1, E, true, true);
        CHECK(acc == 0, "%s: rollback to slot 1 after other tokens was accepted by %d stages", c->name, acc);
    }
    if (chain_snap(c, 0, S0, true, false) != c->n) { fails++; goto out; }
    if (chain_prefill(c, mref, M_LEN, chunk, got) != 0) { fails++; goto out; }
    if (!same_rows("M_ref chunk after rollback", la, got, (size_t)g_nv)) fails++;
    if (chain_steps(c, N_STEP, t1, NULL, NULL, rows) != 0) { fails++; goto out; }
    bad = 0;
    for (int i = 0; i < N_STEP; i++) {
        snprintf(what, sizeof(what), "rollback to S0=%u, M_ref step %d", S0, i);
        if (!same_rows(what, l1 + (size_t)i * g_nv, rows + (size_t)i * g_nv, (size_t)g_nv)) bad++;
    }
    fails += bad;
    printf("    rollback slot 0 (pos %u) after %d other tokens: chunk + %d of %d steps bitwise equal\n", S0, M_LEN + N_STEP,
           N_STEP - bad, N_STEP);
    if (mtp) {
        if (chain_snap(c, 1, E, false, false) != c->n) { fails++; goto out; }   /* keep E for the draft check */
        if (mtp_draft(c, tE, &dx, &mx) != 0 || !same_draft("MTP draft after rollback to S0 + rerun", d1, m1, dx, mx)) fails++;
        if (chain_snap(c, 1, E, true, false) != c->n) { fails++; goto out; }
    }
    /* refusals */
    CHECK(chain_snap(c, 0, S0 + 1u, true, true) == 0, "%s: rollback with a wrong pos accepted", c->name);
    CHECK(chain_snap(c, 2, c->pos, false, true) == 0, "%s: snapshot slot 2 accepted", c->name);
    CHECK(chain_snap(c, 0, c->pos + 1u, false, true) == 0, "%s: snapshot at a pos != session accepted", c->name);
    if (mtp) {
        int v[3] = { tE, corpus->v[100], corpus->v[101] };
        float *vr = malloc(3 * vb);
        if (chain_pass(c, v, 3, false, P36_STAGE_VERIFY, vr) != 0) { fails++; free(vr); goto out; }
        CHECK(chain_snap(c, 0, c->pos, false, true) == 0, "%s: snapshot with a pending verify accepted", c->name);
        FILE *f = tmpfile();
        CHECK(f && p36_qwen4_stage_save(c->s[0], c->b[0], c->b[1], 0, P36_CKPT_TAIL, f, err, sizeof(err)) != 0,
              "%s: save with a pending verify accepted", c->name);
        if (f) fclose(f);
        for (int k = 0; k < c->n; k++)
            if (p36_qwen4_stage_commit(c->e, c->s[k], c->b[k], c->b[k + 1], v, 3, 3, err, sizeof(err)) != 0) {
                printf("    commit stage %d: %s\n", k, err); fails++; free(vr); goto out;
            }
        for (int i = 0; i < 3; i++) c->hist[c->pos + i] = v[i];
        c->pos += 3;
        memcpy(got, vr + (size_t)2 * g_nv, vb);
        free(vr);
    } else {
        memcpy(got, rows + (size_t)(N_STEP - 1) * g_nv, vb);
    }
    printf("    refusals checked\n");
    fails += run_saveload(c, chunk, got, mtp);
out:
    chain_close(c);
    free(pre); free(la); free(got); free(l1); free(lb); free(rows);
    return fails;
}

int main(int argc, char **argv) {
    const char *model = getenv("P36_TEST_MODEL");
    const char *corpus_path = getenv("P36_TEST_CORPUS");
    int only = -1;
    setvbuf(stdout, NULL, _IOLBF, 0);
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--config") && i + 1 < argc) only = atoi(argv[++i]);
    if (!corpus_path) corpus_path = "tests/long_context_story_prompt.txt";
    if (!model) { printf("skipped: set P36_TEST_MODEL (BCQ model dir)\n"); return 0; }
    p36_engine_options opt = {0};
    opt.model_path = model;
    opt.backend = P36_BACKEND_VULKAN;
    opt.context_size = CTX;
    opt.session_count = 3;
    opt.mtp_draft_tokens = getenv("P36_TEST_NO_MTP") ? 0 : 4;
    const char *ch = getenv("P36_TEST_PREFILL_CHUNK");   /* 256 for the 3-stage partition on a 16 GB board */
    opt.prefill_chunk = ch ? (uint32_t)atoi(ch) : 0u;
    p36_engine *e = NULL;
    if (p36_engine_open(&e, &opt) != 0 || !e) { fprintf(stderr, "engine open failed\n"); return 1; }
    g_nv = p36_engine_vocab_size(e);
    const bool mtp = p36_engine_mtp_draft_tokens(e) > 1;
    p36_tokens corpus = {0};
    {
        char *txt = read_file(corpus_path);
        if (!txt) { fprintf(stderr, "cannot read corpus %s\n", corpus_path); return 1; }
        p36_tokenize_text(e, txt, &corpus);
        free(txt);
    }
    if (corpus.len < PROMPT_LEN + M_LEN) { fprintf(stderr, "corpus too short (%d tokens, need %d)\n", corpus.len, PROMPT_LEN + M_LEN); return 1; }
    const uint32_t chunk = p36_engine_prefill_chunk(e);
    printf("stage snapshot gate: prefill chunk %u, MTP %s, corpus %d tokens\n", chunk, mtp ? "loaded" : "off", corpus.len);
    g_cap = (size_t)chunk * P36_QWEN4_BOUNDARY_DIM * sizeof(float) + 65536u;
    g_buf[0] = malloc(g_cap);
    g_buf[1] = malloc(g_cap);
    chain parts[3] = {
        { "1 stage [0,40)", 1, { 0, 40 }, e, { 0 }, { 0 }, 0 },
        { "2 stages [0,20)+[20,40)", 2, { 0, 20, 40 }, e, { 0 }, { 0 }, 0 },
        { "3 stages [0,1)+[1,21)+[21,40)", 3, { 0, 1, 21, 40 }, e, { 0 }, { 0 }, 0 },
    };
    for (int p = 0; p < 3; p++) {
        if (only >= 0 && p != only) continue;
        printf("  %s\n", parts[p].name);
        int f = run_chain(&parts[p], &corpus, chunk, mtp);
        printf("%s %s (%d failed comparisons)\n", f ? "FAIL" : "PASS", parts[p].name, f);
        CHECK(f == 0, "%s", parts[p].name);
    }
    p36_engine_close(e);
    free(g_buf[0]); free(g_buf[1]);
    p36_tokens_free(&corpus);
    printf(g_fail ? "RESULT FAIL (%d)\n" : "RESULT OK (%d failures)\n", g_fail);
    return g_fail ? 1 : 0;
}
