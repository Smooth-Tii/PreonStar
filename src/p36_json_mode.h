/* p36_json_mode.h - OpenAI response_format JSON mode.
 *
 * An incremental JSON PREFIX validator (stdlib C, no allocation) and a constrained token pick.
 * The validator answers one question: "is this byte string still the start of a valid JSON text
 * whose top-level value is an object?"  It does not build a value.  Strings accept any byte >= 0x20
 * (UTF-8 is not validated, so a multi-byte character split over two tokens is fine), escapes and
 * \uXXXX are checked, numbers follow RFC 8259, nesting depth is capped at P36_JSON_MAX_DEPTH.
 * One rule is stricter than JSON: a run of whitespace outside strings has a limit (p36_json_ws_cap).
 * Header-only so the server and the unit test share one copy. */
#ifndef P36_JSON_MODE_H
#define P36_JSON_MODE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define P36_JSON_MAX_DEPTH 64

typedef enum {
    P36_JS_START = 0,     /* only whitespace or '{' */
    P36_JS_OBJ_FIRST,     /* after '{': ws, '"' or '}' */
    P36_JS_OBJ_KEY,       /* after ',' in an object: ws or '"' */
    P36_JS_COLON,         /* after a key: ws or ':' */
    P36_JS_VALUE,         /* after ':' or ',' in an array: ws or a value */
    P36_JS_ARR_FIRST,     /* after '[': ws, a value or ']' */
    P36_JS_AFTER,         /* after a value: ws, ',' or the closer of the innermost container */
    P36_JS_STR,
    P36_JS_ESC,
    P36_JS_UNI,
    P36_JS_N_MINUS, P36_JS_N_ZERO, P36_JS_N_INT, P36_JS_N_DOT, P36_JS_N_FRAC,
    P36_JS_N_E, P36_JS_N_ESIGN, P36_JS_N_EXP,
    P36_JS_LIT,           /* inside true/false/null */
    P36_JS_DONE,          /* top-level object closed: only whitespace */
    P36_JS_BAD
} p36_json_st;

typedef struct {
    p36_json_st st;
    uint8_t depth;          /* open containers */
    uint8_t uni_left;       /* hex digits still owed in \uXXXX */
    uint8_t str_is_key;
    uint8_t lit_len, lit_pos;
    uint16_t ws;            /* length of the current whitespace run outside strings */
    const char *lit;
    uint64_t is_obj;        /* bit i set: container i is an object (i = 0 outermost) */
} p36_json_state;

static inline void p36_json_init(p36_json_state *j) { memset(j, 0, sizeof(*j)); }

static inline bool p36_json_complete(const p36_json_state *j) { return j->st == P36_JS_DONE; }

static inline bool p36_json_ws(unsigned char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

/* JSON allows any amount of whitespace between tokens. A model that does not want to write JSON can take that
 * way out and repeat newlines until max_tokens. A blank line and an indent of 8 per open container are enough. */
static inline unsigned p36_json_ws_cap(unsigned depth) { return 4u + 8u * depth; }

static inline bool p36_json_top_is_obj(const p36_json_state *j) {
    return j->depth > 0 && ((j->is_obj >> (j->depth - 1)) & 1u);
}

/* Begin a value at character c in a value position. Returns false when c cannot start one. */
static inline bool p36_json_begin_value(p36_json_state *j, unsigned char c) {
    if (c == '{' || c == '[') {
        if (j->depth >= P36_JSON_MAX_DEPTH) return false;
        if (c == '{') j->is_obj |= (uint64_t)1 << j->depth;
        else j->is_obj &= ~((uint64_t)1 << j->depth);
        j->depth++;
        j->st = c == '{' ? P36_JS_OBJ_FIRST : P36_JS_ARR_FIRST;
        return true;
    }
    if (c == '"') { j->st = P36_JS_STR; j->str_is_key = 0; return true; }
    if (c == '-') { j->st = P36_JS_N_MINUS; return true; }
    if (c == '0') { j->st = P36_JS_N_ZERO; return true; }
    if (c >= '1' && c <= '9') { j->st = P36_JS_N_INT; return true; }
    if (c == 't') { j->st = P36_JS_LIT; j->lit = "true"; j->lit_len = 4; j->lit_pos = 1; return true; }
    if (c == 'f') { j->st = P36_JS_LIT; j->lit = "false"; j->lit_len = 5; j->lit_pos = 1; return true; }
    if (c == 'n') { j->st = P36_JS_LIT; j->lit = "null"; j->lit_len = 4; j->lit_pos = 1; return true; }
    return false;
}

/* A value just ended: pop to AFTER, or to DONE when it was the top-level object. */
static inline void p36_json_value_done(p36_json_state *j) {
    j->st = j->depth == 0 ? P36_JS_DONE : P36_JS_AFTER;
}

static inline bool p36_json_close(p36_json_state *j, unsigned char c) {
    const bool obj = p36_json_top_is_obj(j);
    if ((c == '}' && !obj) || (c == ']' && obj)) return false;
    j->depth--;
    p36_json_value_done(j);
    return true;
}

/* Feed one byte. Returns false (and sets BAD) when the prefix is no longer valid. */
static inline bool p36_json_feed(p36_json_state *j, unsigned char c) {
    if (!p36_json_ws(c) || j->st == P36_JS_STR || j->st == P36_JS_DONE) j->ws = 0;
    else if (j->ws >= p36_json_ws_cap(j->depth)) { j->st = P36_JS_BAD; return false; }
    else j->ws++;
    for (;;) {
        switch (j->st) {
        case P36_JS_START:
            if (p36_json_ws(c)) return true;
            if (c == '{' && p36_json_begin_value(j, c)) return true;
            break;
        case P36_JS_DONE:
            if (p36_json_ws(c)) return true;
            break;
        case P36_JS_OBJ_FIRST:
            if (p36_json_ws(c)) return true;
            if (c == '"') { j->st = P36_JS_STR; j->str_is_key = 1; return true; }
            if (c == '}') return p36_json_close(j, c) || (j->st = P36_JS_BAD, false);
            break;
        case P36_JS_OBJ_KEY:
            if (p36_json_ws(c)) return true;
            if (c == '"') { j->st = P36_JS_STR; j->str_is_key = 1; return true; }
            break;
        case P36_JS_COLON:
            if (p36_json_ws(c)) return true;
            if (c == ':') { j->st = P36_JS_VALUE; return true; }
            break;
        case P36_JS_VALUE:
            if (p36_json_ws(c)) return true;
            if (p36_json_begin_value(j, c)) return true;
            break;
        case P36_JS_ARR_FIRST:
            if (p36_json_ws(c)) return true;
            if (c == ']') return p36_json_close(j, c) || (j->st = P36_JS_BAD, false);
            if (p36_json_begin_value(j, c)) return true;
            break;
        case P36_JS_AFTER:
            if (p36_json_ws(c)) return true;
            if (c == ',') { j->st = p36_json_top_is_obj(j) ? P36_JS_OBJ_KEY : P36_JS_VALUE; return true; }
            if (c == '}' || c == ']') return p36_json_close(j, c) || (j->st = P36_JS_BAD, false);
            break;
        case P36_JS_STR:
            if (c == '"') {
                if (j->str_is_key) j->st = P36_JS_COLON;
                else p36_json_value_done(j);
                return true;
            }
            if (c == '\\') { j->st = P36_JS_ESC; return true; }
            if (c >= 0x20) return true;
            break;
        case P36_JS_ESC:
            if (c == 'u') { j->st = P36_JS_UNI; j->uni_left = 4; return true; }
            if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' || c == 't') {
                j->st = P36_JS_STR;
                return true;
            }
            break;
        case P36_JS_UNI:
            if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')) {
                if (--j->uni_left == 0) j->st = P36_JS_STR;
                return true;
            }
            break;
        case P36_JS_N_MINUS:
            if (c == '0') { j->st = P36_JS_N_ZERO; return true; }
            if (c >= '1' && c <= '9') { j->st = P36_JS_N_INT; return true; }
            break;
        case P36_JS_N_ZERO:
            if (c == '.') { j->st = P36_JS_N_DOT; return true; }
            if (c == 'e' || c == 'E') { j->st = P36_JS_N_E; return true; }
            p36_json_value_done(j);
            if (j->st == P36_JS_DONE) break;   /* a number cannot be the top-level value */
            continue;
        case P36_JS_N_INT:
            if (c >= '0' && c <= '9') return true;
            if (c == '.') { j->st = P36_JS_N_DOT; return true; }
            if (c == 'e' || c == 'E') { j->st = P36_JS_N_E; return true; }
            p36_json_value_done(j);
            continue;
        case P36_JS_N_DOT:
            if (c >= '0' && c <= '9') { j->st = P36_JS_N_FRAC; return true; }
            break;
        case P36_JS_N_FRAC:
            if (c >= '0' && c <= '9') return true;
            if (c == 'e' || c == 'E') { j->st = P36_JS_N_E; return true; }
            p36_json_value_done(j);
            continue;
        case P36_JS_N_E:
            if (c == '+' || c == '-') { j->st = P36_JS_N_ESIGN; return true; }
            if (c >= '0' && c <= '9') { j->st = P36_JS_N_EXP; return true; }
            break;
        case P36_JS_N_ESIGN:
            if (c >= '0' && c <= '9') { j->st = P36_JS_N_EXP; return true; }
            break;
        case P36_JS_N_EXP:
            if (c >= '0' && c <= '9') return true;
            p36_json_value_done(j);
            continue;
        case P36_JS_LIT:
            if (c == (unsigned char)j->lit[j->lit_pos]) {
                if (++j->lit_pos == j->lit_len) p36_json_value_done(j);
                return true;
            }
            break;
        case P36_JS_BAD:
            return false;
        }
        j->st = P36_JS_BAD;
        return false;
    }
}

/* Feed a byte string into a COPY of j; true when every byte keeps the prefix valid. */
static inline bool p36_json_try(const p36_json_state *j, const char *s, size_t n, p36_json_state *out) {
    p36_json_state t = *j;
    if (n == 0) return false;               /* an empty piece makes no progress */
    for (size_t i = 0; i < n; i++)
        if (!p36_json_feed(&t, (unsigned char)s[i])) return false;
    if (out) *out = t;
    return true;
}

/* Token text source: returns a malloc'd string or NULL; *len is set. */
typedef char *(*p36_json_text_fn)(void *ctx, int token, size_t *len);

static inline bool p36_json_token_ok(const p36_json_state *j, p36_json_text_fn fn, void *ctx, int token,
                                     p36_json_state *out) {
    size_t n = 0;
    char *t = fn(ctx, token, &n);
    if (!t) return false;
    const bool ok = p36_json_try(j, t, n, out);
    free(t);
    return ok;
}

#define P36_JSON_TOPN 64

/* Constrained pick. `preferred` is the token the ordinary sampler chose (-1 if none): kept when valid.
 * Otherwise the best-by-logit valid token among the top 64, then the best valid in the whole vocabulary,
 * and when nothing is valid `eos` (end the answer). *how: 0 = preferred, 1 = top64, 2 = full scan, 3 = eos. */
static inline int p36_json_pick(const float *logits, uint32_t n_vocab, int preferred, const p36_json_state *j,
                                p36_json_text_fn fn, void *ctx, int eos, p36_json_state *next, int *how) {
    int dummy;
    if (!how) how = &dummy;
    if (preferred >= 0 && (uint32_t)preferred < n_vocab && p36_json_token_ok(j, fn, ctx, preferred, next)) {
        *how = 0;
        return preferred;
    }
    int ids[P36_JSON_TOPN];
    float vals[P36_JSON_TOPN];
    int n = 0;
    for (uint32_t i = 0; i < n_vocab; i++) {
        const float v = logits[i];
        if (v != v) continue;
        if (n == P36_JSON_TOPN && v <= vals[n - 1]) continue;
        int k = n < P36_JSON_TOPN ? n++ : n - 1;
        while (k > 0 && vals[k - 1] < v) { vals[k] = vals[k - 1]; ids[k] = ids[k - 1]; k--; }
        vals[k] = v;
        ids[k] = (int)i;
    }
    for (int i = 0; i < n; i++) {
        if (p36_json_token_ok(j, fn, ctx, ids[i], next)) { *how = 1; return ids[i]; }
    }
    /* Full scan, best valid by logit. Tokens already tried are cheap to retry, so no skip list. */
    int best = -1;
    float best_v = 0.0f;
    for (uint32_t i = 0; i < n_vocab; i++) {
        const float v = logits[i];
        if (v != v) continue;
        if (best >= 0 && v <= best_v) continue;
        if (p36_json_token_ok(j, fn, ctx, (int)i, NULL)) { best = (int)i; best_v = v; }
    }
    if (best >= 0) {
        p36_json_token_ok(j, fn, ctx, best, next);
        *how = 2;
        return best;
    }
    *how = 3;
    return eos;
}

#endif
