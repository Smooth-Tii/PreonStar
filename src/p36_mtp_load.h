/* MTP on/off by load for the Qwen4 BCQ pool server (card #276, rebase/mtp_by_load/DESIGN.md).
 *
 * The draft depth k of a request's next step is a function of the number of active decode streams n (server
 * active_generations: requests past their prefill, still generating). k = 0: a plain step (batchable through
 * QS_STEP_BATCH, every row still fills the MTP KV on the last stage). k > 0: a pooled MTP cycle whose verify rows are
 * capped at k + 1 (qs_spec_req.draft_cap). Pure header: no engine, no server, unit tested in tests/test_mtp_load.c.
 *
 * Table syntax (--qpool-mtp-load): "N:V[,N:V...]". N = stream count 1..P36_MTP_LOAD_MAX_N, strictly increasing, the
 * first N is 1; an entry holds from its N up to the next N - 1, the last one up to every larger count. V = "d" (the
 * worker's own draft depth, exactly the fixed-mode MTP path) or 0..P36_MTP_LOAD_MAX_K. "fixed" = the feature is off
 * (a request is MTP or not for its whole life, as before). "default" / "strong" = P36_MTP_LOAD_DEFAULT (MTP at every
 * load), "weak" = P36_MTP_LOAD_WEAK (an nf4b-class head: MTP at 1 stream only). */
#ifndef P36_MTP_LOAD_H
#define P36_MTP_LOAD_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define P36_MTP_LOAD_MAX_N 16
#define P36_MTP_LOAD_MAX_K 16
#define P36_MTP_LOAD_D (-1)
/* Presets (DESIGN.md section 5). "default" = "strong" = MTP at every load: stock BCQ v3.0 on 2 nodes, cut 22
 * (SPEED_2NODE.md), aggregate decode median t/s, fixed MTP-on vs fixed MTP-off: np1 109.8 vs 71.4, np2 192.1 vs 137.5,
 * np4 200.4 vs 189.3 (batched); the old default's 4:0 gave 187.8 at np4. "weak" = an nf4b-class MTP head: np2 MTP on was
 * -3.4% on nf4b (POOL_INT_STATUS.md), batching wins from 2 streams. bcq.json has no optional metadata slot to carry the
 * class, so the server does not guess it: "default" applies whenever the last stage reports QS_CAP_MTP (without it no
 * request runs MTP anyway) and an nf4b-class model is started with --qpool-mtp-load weak. */
#define P36_MTP_LOAD_DEFAULT "1:d"
#define P36_MTP_LOAD_WEAK "1:d,2:0"

typedef struct {
    int on;                             /* 0 = fixed mode (legacy) */
    int k[P36_MTP_LOAD_MAX_N + 1];      /* k[n] for n = 1..P36_MTP_LOAD_MAX_N; k[0] unused */
} p36_mtp_load_table;

static inline void p36_mtp_load_fixed(p36_mtp_load_table *t) { memset(t, 0, sizeof(*t)); }

/* 0 = ok, -1 = refused (err set). On a refusal *t is fixed mode. */
static inline int p36_mtp_load_parse(const char *spec, p36_mtp_load_table *t, char *err, size_t errlen) {
    p36_mtp_load_fixed(t);
    if (err && errlen) err[0] = '\0';
    if (!spec || !spec[0]) { if (err && errlen) snprintf(err, errlen, "empty MTP load table"); return -1; }
    if (!strcmp(spec, "fixed") || !strcmp(spec, "off")) return 0;
    if (!strcmp(spec, "default") || !strcmp(spec, "strong")) spec = P36_MTP_LOAD_DEFAULT;
    else if (!strcmp(spec, "weak")) spec = P36_MTP_LOAD_WEAK;
    int keys[P36_MTP_LOAD_MAX_N], vals[P36_MTP_LOAD_MAX_N], n = 0;
    const char *p = spec;
    while (*p) {
        if (n >= P36_MTP_LOAD_MAX_N) { if (err && errlen) snprintf(err, errlen, "more than %d entries", P36_MTP_LOAD_MAX_N); return -1; }
        char *end = NULL;
        const long key = strtol(p, &end, 10);
        if (end == p || *end != ':') { if (err && errlen) snprintf(err, errlen, "entry %d: expected N:V", n + 1); return -1; }
        if (key < 1 || key > P36_MTP_LOAD_MAX_N) {
            if (err && errlen) snprintf(err, errlen, "entry %d: stream count %ld is outside 1..%d", n + 1, key, P36_MTP_LOAD_MAX_N);
            return -1;
        }
        if ((n == 0 && key != 1) || (n > 0 && key <= keys[n - 1])) {
            if (err && errlen) snprintf(err, errlen, "entry %d: stream counts must start at 1 and increase", n + 1);
            return -1;
        }
        p = end + 1;
        long v;
        if (*p == 'd') { v = P36_MTP_LOAD_D; p++; }
        else {
            v = strtol(p, &end, 10);
            if (end == p) { if (err && errlen) snprintf(err, errlen, "entry %d: expected d or 0..%d", n + 1, P36_MTP_LOAD_MAX_K); return -1; }
            if (v < 0 || v > P36_MTP_LOAD_MAX_K) {
                if (err && errlen) snprintf(err, errlen, "entry %d: draft depth %ld is outside 0..%d", n + 1, v, P36_MTP_LOAD_MAX_K);
                return -1;
            }
            p = end;
        }
        if (*p && *p != ',') { if (err && errlen) snprintf(err, errlen, "entry %d: trailing text", n + 1); return -1; }
        if (*p == ',') { p++; if (!*p) { if (err && errlen) snprintf(err, errlen, "trailing comma"); return -1; } }
        keys[n] = (int)key; vals[n] = (int)v; n++;
    }
    for (int i = 0; i < n; i++) {
        const int to = i + 1 < n ? keys[i + 1] : P36_MTP_LOAD_MAX_N + 1;
        for (int c = keys[i]; c < to; c++) t->k[c] = vals[i];
    }
    t->on = 1;
    return 0;
}

/* k for n active decode streams (n < 1 reads as 1, n > P36_MTP_LOAD_MAX_N as the largest). */
static inline int p36_mtp_load_k(const p36_mtp_load_table *t, int n) {
    if (!t->on) return P36_MTP_LOAD_D;
    if (n < 1) n = 1;
    if (n > P36_MTP_LOAD_MAX_N) n = P36_MTP_LOAD_MAX_N;
    return t->k[n];
}

/* qs_spec_req.draft_cap for depth k (> 0 or d) on a worker drafting worker_draft tokens: 0 = the worker's own cap
 * (d, or k at or above its depth: the fixed-mode path, byte for byte), else k + 1 verify rows. */
static inline uint32_t p36_mtp_load_draft_cap(int k, int worker_draft) {
    if (k < 0 || k >= worker_draft) return 0u;
    return k == 0 ? 0u : (uint32_t)k + 1u;
}

/* Canonical text of a table ("fixed" or N:V entries, merged runs), for the startup log. */
static inline void p36_mtp_load_format(const p36_mtp_load_table *t, char *out, size_t cap) {
    if (!out || !cap) return;
    out[0] = '\0';
    if (!t->on) { snprintf(out, cap, "fixed"); return; }
    size_t at = 0;
    for (int c = 1; c <= P36_MTP_LOAD_MAX_N; c++) {
        if (c > 1 && t->k[c] == t->k[c - 1]) continue;
        char v[16];
        if (t->k[c] < 0) snprintf(v, sizeof(v), "d"); else snprintf(v, sizeof(v), "%d", t->k[c]);
        const int w = snprintf(out + at, cap - at, "%s%d:%s", at ? "," : "", c, v);
        if (w < 0 || (size_t)w >= cap - at) return;
        at += (size_t)w;
    }
}

/* ---- Switching (per request, server generator loop) ----
 * The request is in plain mode (its tokens go through plain steps) or spec mode (pooled MTP cycles). The decision is
 * taken at the top of every generator iteration from k. has_pend: a plain-mode token was selected and is not yet
 * evaluated (the head-remote "pend"). spec_have: a finished cycle left t0 + drafts for this iteration. can_switch:
 * plain -> spec is allowed now (no think-close ranking or forced close in this iteration: the cycle path does not rank).
 *
 * Actions:
 *  PLAIN          plain step (server_remote_select), nothing changes
 *  SPEC           spec mode goes on: the held cycle (spec_have), or a sample-only start step when nothing is held
 *  TO_PLAIN       spec -> plain: the held t0 becomes the pending plain token, its drafts are dropped (S_last drops its
 *                 held cycle at the next plain STEP); without a held cycle the request simply decodes plain
 *  TO_SPEC_START  plain -> spec with nothing pending: the sample-only start step (p36_pool_spec_start)
 *  TO_SPEC_STEP   plain -> spec with a pending token: ONE 1-row spec step evaluates it, samples the next token and
 *                 drafts (p36_pool_spec_submit n = 1), which replaces the plain step for that token. No extra round
 *                 trip, and the sample is the one the plain step would have made (same request, same rng). */
enum {
    P36_ML_PLAIN = 0,
    P36_ML_SPEC = 1,
    P36_ML_TO_PLAIN = 2,
    P36_ML_TO_SPEC_START = 3,
    P36_ML_TO_SPEC_STEP = 4,
};

typedef struct {
    int spec;                   /* current mode: 1 = spec */
    int k;                      /* depth of the last decision */
    uint32_t n_on, n_off;       /* switches plain -> spec (the first start included) and spec -> plain */
    uint32_t n_defer;           /* plain -> spec wanted but not allowed in that iteration */
} p36_mtp_load_state;

static inline int p36_mtp_load_decide(p36_mtp_load_state *st, int k, int has_pend, int spec_have, int can_switch) {
    st->k = k;
    if (st->spec) {
        if (k != 0) return P36_ML_SPEC;
        st->spec = 0;
        st->n_off++;
        return spec_have ? P36_ML_TO_PLAIN : P36_ML_PLAIN;
    }
    if (k == 0) return P36_ML_PLAIN;
    if (!can_switch) { st->n_defer++; return P36_ML_PLAIN; }
    st->spec = 1;
    st->n_on++;
    return has_pend ? P36_ML_TO_SPEC_STEP : P36_ML_TO_SPEC_START;
}

/* Forced schedule for the gate (P36_QPOOL_MTP_LOAD_FORCE="POS:K[,POS:K...]", positions increasing): from the first
 * iteration whose position is >= POS the depth is K (d allowed), whatever the load. Lets one request alone reproduce
 * the switch positions a concurrent run logged. "+N:K" entries are relative to the request's first decode position
 * (all entries relative or none; p36_mtp_load_force_anchor resolves them), so one schedule fits prompts of any length.
 * Returns the number of entries, -1 on a syntax error. */
#define P36_MTP_LOAD_FORCE_MAX 64
typedef struct { int n, rel; uint32_t pos[P36_MTP_LOAD_FORCE_MAX]; int k[P36_MTP_LOAD_FORCE_MAX]; } p36_mtp_load_force;

static inline int p36_mtp_load_force_parse(const char *spec, p36_mtp_load_force *f) {
    memset(f, 0, sizeof(*f));
    if (!spec || !spec[0]) return 0;
    const char *p = spec;
    while (*p) {
        if (f->n >= P36_MTP_LOAD_FORCE_MAX) return -1;
        const int rel = *p == '+';
        if (rel) p++;
        if (f->n > 0 && rel != f->rel) return -1;   /* all relative or none */
        f->rel = rel;
        char *end = NULL;
        const long pos = strtol(p, &end, 10);
        if (end == p || *end != ':' || pos < 0) return -1;
        if (f->n > 0 && (uint32_t)pos <= f->pos[f->n - 1]) return -1;
        p = end + 1;
        long k;
        if (*p == 'd') { k = P36_MTP_LOAD_D; p++; }
        else {
            k = strtol(p, &end, 10);
            if (end == p || k < 0 || k > P36_MTP_LOAD_MAX_K) return -1;
            p = end;
        }
        if (*p == ',') p++;
        else if (*p) return -1;
        f->pos[f->n] = (uint32_t)pos; f->k[f->n] = (int)k; f->n++;
    }
    return f->n;
}

/* Resolve a relative schedule at the request's first decode position (no-op for an absolute one). */
static inline void p36_mtp_load_force_anchor(p36_mtp_load_force *f, uint32_t base) {
    if (!f->rel) return;
    for (int i = 0; i < f->n; i++) f->pos[i] += base;
    f->rel = 0;
}

/* The forced depth at position pos, or `fallback` before the first entry / without a schedule. */
static inline int p36_mtp_load_force_k(const p36_mtp_load_force *f, uint32_t pos, int fallback) {
    int k = fallback;
    for (int i = 0; i < f->n && f->pos[i] <= pos; i++) k = f->k[i];
    return k;
}

/* ---- Adaptive per-request MTP draft depth (EMA of acceptance ratio) ----
 * Tracks an exponential moving average of per-cycle acceptance (accepted / drafted) and adapts cur_k within
 * [min_k, max_k]: full max_k on predictable code/tool output (fast ramp-up on full accepts), stepping down
 * toward min_k on high-entropy thinking/prose to avoid wasted verify rows. Pure policy, disabled in parity/forced modes. */
typedef struct {
    int on;
    int min_k;
    int max_k;
    int cur_k;
    uint32_t cycles;
    float ema;
    float alpha;
} p36_mtp_adapt_state;

static inline void p36_mtp_adapt_init(p36_mtp_adapt_state *a, int on, int max_k) {
    memset(a, 0, sizeof(*a));
    if (!on || max_k <= 2) return;
    a->on = 1;
    a->max_k = max_k > P36_MTP_LOAD_MAX_K ? P36_MTP_LOAD_MAX_K : max_k;
    a->min_k = a->max_k >= 3 ? 2 : 1;
    a->cur_k = a->max_k;
    a->ema = 0.85f;
    a->alpha = 0.25f;
}

static inline int p36_mtp_adapt_update(p36_mtp_adapt_state *a, int drafted, int accepted) {
    if (!a || !a->on || drafted <= 0) return a ? a->cur_k : 0;
    if (accepted < 0) accepted = 0;
    if (accepted > drafted) accepted = drafted;
    const float rate = (float)accepted / (float)drafted;
    a->ema = a->alpha * rate + (1.0f - a->alpha) * a->ema;
    a->cycles++;
    if (a->cycles < 2u) return a->cur_k;
    /* Fast ramp-up: if every draft in the current cycle was accepted, grow depth immediately. */
    if (accepted == drafted && a->cur_k < a->max_k) {
        a->cur_k++;
        return a->cur_k;
    }
    int target;
    if (a->ema >= 0.35f) target = a->max_k;
    else if (a->ema >= 0.22f) target = a->max_k - 1;
    else if (a->ema >= 0.12f) target = a->min_k;
    else target = 1;
    if (target < 1) target = 1;
    if (target > a->max_k) target = a->max_k;
    if (target > a->cur_k) {
        a->cur_k++;
    } else if (target < a->cur_k) {
        const int step = (accepted == 0 && a->ema < 0.25f && a->cur_k - target >= 2) ? 2 : 1;
        a->cur_k -= step;
    }
    return a->cur_k;
}

/* Combine load-table k (P36_MTP_LOAD_D or 0..16) with adaptive k: never raises above load k, preserves k == 0. */
static inline int p36_mtp_adapt_effective_k(const p36_mtp_adapt_state *a, int load_k) {
    if (load_k == 0) return 0;
    if (!a || !a->on) return load_k;
    if (load_k < 0 || a->cur_k < load_k) return a->cur_k;
    return load_k;
}

#endif
