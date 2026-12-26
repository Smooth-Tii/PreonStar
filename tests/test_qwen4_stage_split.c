/* Bitwise gate for Qwen4 BCQ pipeline stages and the stage loader.
 *
 * Modes (P36_TEST_MODEL = BCQ model dir, P36_TEST_CORPUS = text file, default the story prompt):
 *   --mode ref --dump F   Full engine, fixed script, write every logits row to F (raw f32).  Builds against a
 *                         tree WITHOUT the stage API too (it only uses the session API), so the same dump
 *                         from the base commit and from this commit proves the [0,40) refactor is
 *                         byte-identical to the old forward.
 *   --mode split          Full engine.  Reference = production single-session path.  Then the same script
 *                         through the stage API on one engine: [0,40); [0,20)+[20,40); [0,1)+[1,21)+[21,40).
 *   --mode ranged         Full engine reference + tensor hashes + BCQ arena bytes, engine closed.  Then two
 *                         range-loaded engines in this process, [0,20) and [20,40): tensor hashes == full,
 *                         arena bytes per stage (vs P36_TEST_EXPECT_ARENA "full,lo,hi" when given), GTT
 *                         deltas, and the 2-stage script compared with the full reference.
 * P36_TEST_MAX_ARENA_SLACK limits unused BCQ arena bytes in ref and ranged modes.
 * Script: prefill (chunks of the engine prefill cap), 32 greedy decode steps; with MTP loaded also a
 * 4-row verify with partial accept (2), one decode, a 3-row verify with full accept, one decode, then
 * q4_last_h and one MTP draft.  Every logits row is compared with memcmp; the first mismatch and the
 * max abs diff are printed.
 */
#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/p36.h"

#define N_DECODE 32
#define PROMPT_LEN 1500
#define CTX 4096

static int g_fail;
#define CHECK(cond, ...) do { if (!(cond)) { g_fail++; fprintf(stdout, "FAIL: "); fprintf(stdout, __VA_ARGS__); fprintf(stdout, "\n"); } } while (0)

static int argmax_row(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}

#ifdef P36_QWEN4_BOUNDARY_DIM
/* memcmp plus first mismatch and max abs diff on failure */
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
#endif

typedef struct {
    int nv;
    p36_tokens prompt;
    int dec_tok[N_DECODE];
    float *pre;                 /* nv */
    float *dec;                 /* N_DECODE * nv */
    bool spec;                  /* verify part ran (MTP loaded) */
    int va[4], vb[3], t1, t2, mtp_tok;
    float *va_rows, *vb_rows;   /* 4 * nv, 3 * nv */
    float *d1, *d2;             /* nv each */
    float last_h[8192];
    int mtp_draft;
    float mtp_margin;
} script;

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

static p36_engine *open_engine(const char *model, uint32_t lo, uint32_t hi, bool mtp) {
    p36_engine_options opt = {0};
    opt.model_path = model;
    opt.backend = P36_BACKEND_VULKAN;
    opt.context_size = CTX;
    opt.session_count = 3;
    const char *ch = getenv("P36_TEST_PREFILL_CHUNK");
    opt.prefill_chunk = ch ? (uint32_t)atoi(ch) : 0u;
    opt.mtp_draft_tokens = mtp ? 4 : 0;
    opt.stage_il_start = lo;
    opt.stage_il_end = hi;
    p36_engine *e = NULL;
    if (p36_engine_open(&e, &opt) != 0 || !e) { fprintf(stderr, "engine open failed [%u,%u)\n", lo, hi); return NULL; }
    return e;
}

/* ---- reference: production single-session path ---- */
static int run_reference(p36_engine *e, script *sc, FILE *dump) {
    char err[256] = {0};
    const int nv = sc->nv;
    const size_t vb = (size_t)nv * sizeof(float);
    p36_session *z = NULL;
    if (p36_session_create(&z, e, CTX) != 0 || p36_session_sync(z, &sc->prompt, err, sizeof(err)) != 0) {
        fprintf(stderr, "reference prefill failed: %s\n", err);
        return 1;
    }
    int n = 0;
    memcpy(sc->pre, p36_session_logits(z, &n), vb);
    if (dump) fwrite(sc->pre, 1, vb, dump);
    const float *last = sc->pre;
    for (int i = 0; i < N_DECODE; i++) {
        sc->dec_tok[i] = argmax_row(last, nv);
        if (p36_session_eval(z, sc->dec_tok[i], err, sizeof(err)) != 0) { fprintf(stderr, "reference decode %d: %s\n", i, err); return 1; }
        memcpy(sc->dec + (size_t)i * nv, p36_session_logits(z, &n), vb);
        if (dump) fwrite(sc->dec + (size_t)i * nv, 1, vb, dump);
        last = sc->dec + (size_t)i * nv;
    }
    sc->spec = false;
#ifdef P36_QWEN4_BOUNDARY_DIM
    if (p36_engine_mtp_draft_tokens(e) > 1 && !getenv("P36_TEST_NO_SPEC")) {
        /* verify A: 4 rows, accept 2 (partial replay) */
        sc->va[0] = argmax_row(last, nv);
        sc->va[1] = sc->prompt.v[100]; sc->va[2] = sc->prompt.v[101]; sc->va[3] = sc->prompt.v[102];
        if (p36_test_qwen4_verify(z, sc->va, 4, sc->va_rows, err, sizeof(err)) != 0 ||
            p36_test_qwen4_commit(z, sc->va, 4, 2, err, sizeof(err)) != 0) { fprintf(stderr, "reference verify A: %s\n", err); return 1; }
        sc->t1 = argmax_row(sc->va_rows + (size_t)1 * nv, nv);
        if (p36_session_eval(z, sc->t1, err, sizeof(err)) != 0) { fprintf(stderr, "reference decode after A: %s\n", err); return 1; }
        memcpy(sc->d1, p36_session_logits(z, &n), vb);
        /* verify B: 3 rows, accept all (frontier adopt) */
        sc->vb[0] = argmax_row(sc->d1, nv);
        sc->vb[1] = sc->prompt.v[200]; sc->vb[2] = sc->prompt.v[201];
        if (p36_test_qwen4_verify(z, sc->vb, 3, sc->vb_rows, err, sizeof(err)) != 0 ||
            p36_test_qwen4_commit(z, sc->vb, 3, 3, err, sizeof(err)) != 0) { fprintf(stderr, "reference verify B: %s\n", err); return 1; }
        sc->t2 = argmax_row(sc->vb_rows + (size_t)2 * nv, nv);
        if (p36_session_eval(z, sc->t2, err, sizeof(err)) != 0) { fprintf(stderr, "reference decode after B: %s\n", err); return 1; }
        memcpy(sc->d2, p36_session_logits(z, &n), vb);
        if (p36_test_qwen4_last_h(z, sc->last_h) != 0) { fprintf(stderr, "reference last_h failed\n"); return 1; }
        sc->mtp_tok = argmax_row(sc->d2, nv);
        if (p36_test_qwen4_mtp_draft(z, sc->mtp_tok, &sc->mtp_draft, &sc->mtp_margin) != 0) { fprintf(stderr, "reference MTP draft failed\n"); return 1; }
        sc->spec = true;
        printf("  reference: verify A accept 2 of 4, verify B accept 3 of 3, MTP draft %d (margin %.6g)\n",
               sc->mtp_draft, (double)sc->mtp_margin);
    }
#endif
    printf("  reference: prompt %d tokens, %d decode steps, first decode token %d\n",
           sc->prompt.len, N_DECODE, sc->dec_tok[0]);
    p36_session_free(z);
    return 0;
}

#ifdef P36_QWEN4_BOUNDARY_DIM
#define MAX_ST 3
typedef struct {
    const char *name;
    int n;
    uint32_t b[MAX_ST + 1];
    p36_engine *e[MAX_ST];
    p36_session *s[MAX_ST];
} chain;

static uint8_t *g_buf[2];
static size_t g_cap;
/* --dump-chain PREFIX (stage wire gate): the boundary bytes stage 0 emits (PREFIX.bnd) and every logits row of the chain
 * (PREFIX.f32), in the order p36-stage --qwen4 --role coordinator --dump writes them, so cmp decides parity. */
static FILE *g_dbnd, *g_dlg;
static bool chk_rows(const char *what, const float *ref, const float *got, size_t n) {
    if (g_dlg) fwrite(got, sizeof(float), n, g_dlg);
    return same_rows(what, ref, got, n);
}

/* One pass through every stage.  run: decode of 1 token (stage_run_f), else stage_prefill_f with flags. */
static int chain_pass(chain *c, const int *toks, uint32_t n_tok, bool run, uint32_t flags, float *logits_out) {
    char err[256] = {0};
    size_t bytes = 0;
    for (int k = 0; k < c->n; k++) {
        const bool last = k == c->n - 1;
        size_t ob = 0;
        int rc = run
            ? p36_qwen4_stage_run_f(c->e[k], &c->s[k], 1, toks, c->b[k], c->b[k + 1],
                                    k ? g_buf[(k - 1) & 1] : NULL, k ? bytes : 0,
                                    last ? NULL : g_buf[k & 1], g_cap, last ? NULL : &ob,
                                    last ? logits_out : NULL, err, sizeof(err), 0u)
            : p36_qwen4_stage_prefill_f(c->e[k], c->s[k], toks, n_tok, c->b[k], c->b[k + 1],
                                        k ? g_buf[(k - 1) & 1] : NULL, k ? bytes : 0,
                                        last ? NULL : g_buf[k & 1], g_cap, last ? NULL : &ob,
                                        last ? logits_out : NULL, err, sizeof(err), flags);
        if (rc != 0) { fprintf(stderr, "%s: stage %d [%u,%u) rc=%d: %s\n", c->name, k, c->b[k], c->b[k + 1], rc, err); return rc; }
        if (k == 0 && !last && g_dbnd) fwrite(g_buf[0], 1, ob, g_dbnd);
        bytes = ob;
    }
    return 0;
}

static int chain_commit(chain *c, const int *v, uint32_t vn, uint32_t cn) {
    char err[256] = {0};
    for (int k = 0; k < c->n; k++) {
        int rc = p36_qwen4_stage_commit(c->e[k], c->s[k], c->b[k], c->b[k + 1], v, vn, cn, err, sizeof(err));
        if (rc != 0) { fprintf(stderr, "%s: commit stage %d rc=%d: %s\n", c->name, k, rc, err); return rc; }
    }
    return 0;
}

/* The reference script through the stages.  Returns the number of failed comparisons. */
static int run_chain(chain *c, const script *sc, uint32_t chunk) {
    const int nv = sc->nv;
    const size_t vb = (size_t)nv * sizeof(float);
    int fails = 0;
    float *got = malloc(4 * vb);
    char err[256] = {0};
    for (int k = 0; k < c->n; k++) {
        if (p36_session_create(&c->s[k], c->e[k], CTX) != 0) { fprintf(stderr, "%s: session %d failed\n", c->name, k); free(got); return 1; }
    }
    for (int k = 1; k < c->n; k++) {
        uint64_t h0 = p36_qwen4_stage_config_hash(c->s[0]), hk = p36_qwen4_stage_config_hash(c->s[k]);
        if (h0 != hk) { printf("    config hash differs: stage 0 %016llx stage %d %016llx\n", (unsigned long long)h0, k, (unsigned long long)hk); fails++; }
    }
    /* prefill in the same chunks as p36_session_prefill_range */
    int rc = 0;
    for (int pos = 0; pos < sc->prompt.len && rc == 0; pos += (int)chunk) {
        uint32_t nt = (uint32_t)(sc->prompt.len - pos) < chunk ? (uint32_t)(sc->prompt.len - pos) : chunk;
        bool fin = pos + (int)nt >= sc->prompt.len;
        rc = chain_pass(c, sc->prompt.v + pos, nt, false, 0u, fin ? got : NULL);
    }
    if (rc != 0) { fails++; goto out; }
    if (!chk_rows("prefill last-token logits", sc->pre, got, (size_t)nv)) fails++;
    int dec_bad = 0;
    for (int i = 0; i < N_DECODE; i++) {
        if (chain_pass(c, &sc->dec_tok[i], 1, true, 0u, got) != 0) { fails++; goto out; }
        char what[64];
        snprintf(what, sizeof(what), "decode step %d", i);
        if (!chk_rows(what, sc->dec + (size_t)i * nv, got, (size_t)nv)) dec_bad++;
    }
    fails += dec_bad;
    printf("    prefill %s, %d of %d decode steps bitwise equal\n", fails ? "checked" : "bitwise equal", N_DECODE - dec_bad, N_DECODE);
    if (sc->spec) {
        if (chain_pass(c, sc->va, 4, false, P36_STAGE_VERIFY, got) != 0) { fails++; goto out; }
        if (!chk_rows("verify A rows", sc->va_rows, got, (size_t)4 * nv)) fails++;
        if (chain_commit(c, sc->va, 4, 2) != 0) { fails++; goto out; }
        if (chain_pass(c, &sc->t1, 1, true, 0u, got) != 0) { fails++; goto out; }
        if (!chk_rows("decode after partial accept", sc->d1, got, (size_t)nv)) fails++;
        if (chain_pass(c, sc->vb, 3, false, P36_STAGE_VERIFY, got) != 0) { fails++; goto out; }
        if (!chk_rows("verify B rows", sc->vb_rows, got, (size_t)3 * nv)) fails++;
        if (chain_commit(c, sc->vb, 3, 3) != 0) { fails++; goto out; }
        if (chain_pass(c, &sc->t2, 1, true, 0u, got) != 0) { fails++; goto out; }
        if (!chk_rows("decode after full accept", sc->d2, got, (size_t)nv)) fails++;
        static float lh[8192];
        p36_session *ls = c->s[c->n - 1];
        if (p36_test_qwen4_last_h(ls, lh) != 0 || !same_rows("q4_last_h", sc->last_h, lh, 8192)) fails++;
        int d = -1;
        float m = 0.0f;
        if (p36_test_qwen4_mtp_draft(ls, sc->mtp_tok, &d, &m) != 0 || d != sc->mtp_draft ||
            memcmp(&m, &sc->mtp_margin, sizeof(m)) != 0) {
            printf("    MTP draft %d margin %.9g, reference %d margin %.9g\n", d, (double)m, sc->mtp_draft, (double)sc->mtp_margin);
            fails++;
        }
        printf("    verify (partial + full accept), commits, q4_last_h and MTP draft checked\n");
    }
    /* refusals */
    if (c->n > 1) {
        int t = 0;
        size_t ob = 0;
        rc = p36_qwen4_stage_run_f(c->e[1], &c->s[1], 1, &t, c->b[1], c->b[2], NULL, 0, g_buf[0], g_cap, &ob,
                                   NULL, err, sizeof(err), 0u);
        if (rc == 0) { printf("    FAIL: stage %u without an input boundary was accepted\n", c->b[1]); fails++; }
    }
out:
    for (int k = 0; k < c->n; k++) { p36_session_free(c->s[k]); c->s[k] = NULL; }
    free(got);
    return fails;
}

/* ---- stage loader: tensor hashes and arena accounting ---- */
typedef struct { char name[160]; uint64_t bytes, hash; } thash;
typedef struct { thash *v; int n, cap; } thash_list;

static void thash_add(void *ud, const char *name, uint64_t bytes, uint64_t hash) {
    thash_list *l = ud;
    if (l->n == l->cap) { l->cap = l->cap ? l->cap * 2 : 1024; l->v = realloc(l->v, (size_t)l->cap * sizeof(thash)); }
    snprintf(l->v[l->n].name, sizeof(l->v[l->n].name), "%s", name);
    l->v[l->n].bytes = bytes;
    l->v[l->n].hash = hash;
    l->n++;
}

static const thash *thash_find(const thash_list *l, const char *name) {
    for (int i = 0; i < l->n; i++) if (!strcmp(l->v[i].name, name)) return &l->v[i];
    return NULL;
}

static long long gtt_used(void) {
    char path[256], line[256];
    for (int c = 0; c < 16; c++) {
        snprintf(path, sizeof(path), "/sys/class/drm/card%d/device/uevent", c);
        FILE *fp = fopen(path, "r");
        if (!fp) continue;
        bool amd = false;
        while (fgets(line, sizeof(line), fp)) if (!strncmp(line, "DRIVER=amdgpu", 13)) amd = true;
        fclose(fp);
        if (!amd) continue;
        snprintf(path, sizeof(path), "/sys/class/drm/card%d/device/mem_info_gtt_used", c);
        fp = fopen(path, "r");
        long long v = -1;
        if (fp) { if (fscanf(fp, "%lld", &v) != 1) v = -1; fclose(fp); }
        return v;
    }
    return -1;
}

/* used = sum of the 256-byte rounded BCQ weight allocations: what stage_arena_bytes.py computes. */
static void arena_report(const char *label, uint64_t *used_out) {
    uint64_t a = 0, u = 0;
    uint32_t nb = 0;
    p36_test_bcq_arena_stats(&a, &u, &nb);
    printf("ARENA %s alloc=%llu used=%llu blocks=%u gtt_used=%lld\n", label, (unsigned long long)a,
           (unsigned long long)u, nb, gtt_used());
    if (used_out) *used_out = u;
    const char *limit = getenv("P36_TEST_MAX_ARENA_SLACK");
    if (limit && *limit)
        CHECK(nb && a >= u && a - u <= strtoull(limit, NULL, 10),
              "%s BCQ arena slack exceeds %s bytes", label, limit);
}
#endif

int main(int argc, char **argv) {
    const char *model = getenv("P36_TEST_MODEL");
    const char *corpus = getenv("P36_TEST_CORPUS");
    const char *mode = "split", *dump_path = NULL, *dump_chain = NULL;
    int only_config = -1;   /* split: run one partition only (0, 1 or 2); each holds its own sessions */
    setvbuf(stdout, NULL, _IOLBF, 0);   /* keep every line if the memory guard kills the run */
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump_path = argv[++i];
        else if (!strcmp(argv[i], "--dump-chain") && i + 1 < argc) dump_chain = argv[++i];
        else if (!strcmp(argv[i], "--config") && i + 1 < argc) only_config = atoi(argv[++i]);
    }
    if (!corpus) corpus = "tests/long_context_story_prompt.txt";
    if (!model) { printf("skipped: set P36_TEST_MODEL (BCQ model dir)\n"); return 0; }
    const bool mtp = getenv("P36_TEST_NO_MTP") == NULL;
    const bool ranged = !strcmp(mode, "ranged");
    if (strcmp(mode, "ref") && strcmp(mode, "split") && !ranged) { fprintf(stderr, "unknown mode %s\n", mode); return 2; }

    p36_engine *e = open_engine(model, 0, 0, mtp);
    if (!e) return 1;
    script sc;
    memset(&sc, 0, sizeof(sc));
    sc.nv = p36_engine_vocab_size(e);
    {
        char *txt = read_file(corpus);
        if (!txt) { fprintf(stderr, "cannot read corpus %s\n", corpus); return 1; }
        p36_tokens all = {0};
        p36_tokenize_text(e, txt, &all);
        free(txt);
        if (all.len < PROMPT_LEN) { fprintf(stderr, "corpus too short (%d tokens)\n", all.len); return 1; }
        for (int i = 0; i < PROMPT_LEN; i++) p36_tokens_push(&sc.prompt, all.v[i]);
        p36_tokens_free(&all);
    }
    const size_t vb = (size_t)sc.nv * sizeof(float);
    sc.pre = malloc(vb); sc.dec = malloc((size_t)N_DECODE * vb);
    sc.va_rows = malloc(4 * vb); sc.vb_rows = malloc(3 * vb); sc.d1 = malloc(vb); sc.d2 = malloc(vb);
    const uint32_t chunk = p36_engine_prefill_chunk(e);
    printf("mode %s, prefill chunk %u, MTP %s\n", mode, chunk, p36_engine_mtp_draft_tokens(e) > 1 ? "loaded" : "off");

    FILE *dump = dump_path ? fopen(dump_path, "wb") : NULL;
    if (dump_path && !dump) { fprintf(stderr, "cannot write %s\n", dump_path); return 1; }
    if (run_reference(e, &sc, dump) != 0) return 1;
    if (dump) { fclose(dump); printf("RESULT OK: dumped %d logits rows to %s\n", 1 + N_DECODE, dump_path); }
#ifdef P36_QWEN4_BOUNDARY_DIM
    /* Measure after draft script registration, which can grow the arena after load. */
    if (!strcmp(mode, "ref")) arena_report("full", NULL);
#endif
    if (!strcmp(mode, "ref")) { p36_engine_close(e); return g_fail != 0; }

#ifdef P36_QWEN4_BOUNDARY_DIM
    g_cap = (size_t)chunk * P36_QWEN4_BOUNDARY_DIM * sizeof(float) + 65536u;
    g_buf[0] = malloc(g_cap);
    g_buf[1] = malloc(g_cap);
    if (dump_chain) {   /* one partition only: the files hold one chain */
        if (only_config < 0 && !ranged) { fprintf(stderr, "--dump-chain needs --config K or --mode ranged\n"); return 2; }
        char p[1024];
        snprintf(p, sizeof(p), "%s.bnd", dump_chain);
        g_dbnd = fopen(p, "wb");
        snprintf(p, sizeof(p), "%s.f32", dump_chain);
        g_dlg = fopen(p, "wb");
        if (!g_dbnd || !g_dlg) { fprintf(stderr, "cannot write %s.bnd/.f32\n", dump_chain); return 1; }
    }
    if (!ranged) {
        chain parts[3] = {
            { "1 stage [0,40)", 1, { 0, 40 }, { e }, { 0 } },
            { "2 stages [0,20)+[20,40)", 2, { 0, 20, 40 }, { e, e }, { 0 } },
            { "3 stages [0,1)+[1,21)+[21,40)", 3, { 0, 1, 21, 40 }, { e, e, e }, { 0 } },
        };
        for (int p = 0; p < 3; p++) {
            if (only_config >= 0 && p != only_config) continue;
            printf("  %s\n", parts[p].name);
            int f = run_chain(&parts[p], &sc, chunk);
            printf("%s %s\n", f ? "FAIL" : "PASS", parts[p].name);
            CHECK(f == 0, "%s: %d comparisons failed", parts[p].name, f);
        }
        p36_engine_close(e);
    } else {
        thash_list full = {0}, lo = {0}, hi = {0};
        uint64_t a_full = 0, a_lo = 0, a_hi = 0, a_tot = 0;
        if (p36_test_bcq_tensor_hashes(e, thash_add, &full) <= 0) { fprintf(stderr, "full hashes failed\n"); return 1; }
        arena_report("full", &a_full);
        long long g_full = gtt_used();
        p36_engine_close(e);   /* its BCQ arena is freed by the next load (p36_gpu_bcq_reset) */
        p36_engine *el = open_engine(model, 0, 20, mtp);
        if (!el) return 1;
        long long g1 = gtt_used();
        arena_report("lo", &a_lo);
        if (p36_test_bcq_tensor_hashes(el, thash_add, &lo) <= 0) { fprintf(stderr, "lo hashes failed\n"); return 1; }
        p36_engine *eh = open_engine(model, 20, 40, mtp);
        if (!eh) return 1;
        long long g2 = gtt_used();
        arena_report("lo+hi", &a_tot);
        a_hi = a_tot - a_lo;
        if (p36_test_bcq_tensor_hashes(eh, thash_add, &hi) <= 0) { fprintf(stderr, "hi hashes failed\n"); return 1; }
        printf("GTT used (whole process, sysfs): full engine %lld, after lo load %lld, after hi load %lld; hi delta %lld\n",
               g_full, g1, g2, g2 - g1);
        printf("ARENA stage hi used=%llu (lo+hi minus lo)\n", (unsigned long long)a_hi);
        /* hashes: every stage tensor equals the same tensor of the full load; every full tensor is covered */
        int match = 0, bad = 0, missing = 0, uncovered = 0;
        thash_list *st[2] = { &lo, &hi };
        for (int k = 0; k < 2; k++)
            for (int i = 0; i < st[k]->n; i++) {
                const thash *f = thash_find(&full, st[k]->v[i].name);
                if (!f) { missing++; printf("    %s stage tensor %s not in the full load\n", k ? "hi" : "lo", st[k]->v[i].name); }
                else if (f->hash != st[k]->v[i].hash || f->bytes != st[k]->v[i].bytes) {
                    bad++;
                    printf("    %s differs: full %llu B %016llx, stage %llu B %016llx\n", f->name,
                           (unsigned long long)f->bytes, (unsigned long long)f->hash,
                           (unsigned long long)st[k]->v[i].bytes, (unsigned long long)st[k]->v[i].hash);
                } else match++;
            }
        for (int i = 0; i < full.n; i++)
            if (!thash_find(&lo, full.v[i].name) && !thash_find(&hi, full.v[i].name)) {
                uncovered++;
                printf("    full tensor %s is in no stage\n", full.v[i].name);
            }
        printf("%s tensor hashes: %d equal, %d differ, %d not in full, %d full tensors in no stage (full %d, lo %d, hi %d)\n",
               (bad || missing || uncovered) ? "FAIL" : "PASS", match, bad, missing, uncovered, full.n, lo.n, hi.n);
        CHECK(!bad && !missing && !uncovered, "tensor hashes");
        const char *ex = getenv("P36_TEST_EXPECT_ARENA");
        if (ex) {
            unsigned long long xf = 0, xl = 0, xh = 0;
            if (sscanf(ex, "%llu,%llu,%llu", &xf, &xl, &xh) == 3) {
                bool ok = xf == a_full && xl == a_lo && xh == a_hi;
                printf("%s arena used bytes vs stage_arena_bytes.py: full %llu/%llu lo %llu/%llu hi %llu/%llu (measured/computed)\n",
                       ok ? "PASS" : "FAIL", (unsigned long long)a_full, xf, (unsigned long long)a_lo, xl,
                       (unsigned long long)a_hi, xh);
                CHECK(ok, "arena bytes per stage");
            }
        }
        chain two = { "2 range-loaded engines [0,20)+[20,40)", 2, { 0, 20, 40 }, { el, eh }, { 0 } };
        printf("  %s\n", two.name);
        int f = run_chain(&two, &sc, chunk);
        printf("%s %s\n", f ? "FAIL" : "PASS", two.name);
        CHECK(f == 0, "%s: %d comparisons failed", two.name, f);
        p36_engine_close(eh);
        p36_engine_close(el);
        free(full.v); free(lo.v); free(hi.v);
    }
    free(g_buf[0]); free(g_buf[1]);
    if (g_dbnd) fclose(g_dbnd);
    if (g_dlg) fclose(g_dlg);
#else
    (void)dump_chain;
    fprintf(stderr, "this tree has no Qwen4 stage API: only --mode ref works\n");
    return 2;
#endif
    printf(g_fail ? "RESULT FAIL (%d)\n" : "RESULT OK (%d failures)\n", g_fail);
    return g_fail ? 1 : 0;
}
