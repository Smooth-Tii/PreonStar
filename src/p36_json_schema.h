/* p36_json_schema.h - strict JSON Schema constrained decoding (response_format
 * {"type":"json_schema","json_schema":{"strict":true,"schema":{...}}}).
 *
 * Three pieces, all header-only like p36_json_mode.h so the server and the
 * unit tests share one copy:
 *
 * 1. p36_js_compile: a fail-fast compiler for a documented JSON Schema SUBSET
 *    (see "Supported subset" below). Anything outside the subset is a compile
 *    error with a message - never silently ignored.
 *
 * 2. A byte-level FSM (p36_js_state) that answers "is this byte string still
 *    the start of a JSON text valid against the compiled schema?". It runs the
 *    generic prefix validator of p36_json_mode.h as the JSON syntax oracle and
 *    a parallel cursor stack (p36_js_frame) that enforces the schema: property
 *    names, required, additionalProperties, value types, string enum/const,
 *    integer-vs-number, array items. The whole state is fixed-size and
 *    memcpy-able (~600 bytes).
 *
 * 3. Compact per-draft-step rollback snapshots (p36_js_snapshot) paired with
 *    p36_session_rewind for MTP speculative verify batches - see the snapshot
 *    contract below. This is what keeps MTP speculative decoding ENABLED under
 *    a strict schema: the server walks each committed verify-batch token
 *    through the FSM, and a draft that would violate the schema is cut at the
 *    last FSM-valid depth, rewinding the session there.
 *
 * Supported subset (everything else is a compile error):
 *   - "type": "object"|"array"|"string"|"number"|"integer"|"boolean"|"null",
 *     or an array of those strings.
 *   - "properties": { name: subschema } (<= P36_JS_MAX_CAND entries).
 *   - "required": [ name, ... ] (names must exist in "properties").
 *   - "additionalProperties": true|false (a schema here is rejected).
 *   - "items": subschema (single schema; tuple form is rejected). Without
 *     "type", "items" implies an array node; with a "type" that is not
 *     "array" it is a compile error (same for "properties" vs "object").
 *   - "enum": [ scalar, ... ] and "const": scalar, for STRING, BOOLEAN and
 *     NULL values only (number enum/const is rejected; "const" compiles to a
 *     one-entry "enum"). The node must have exactly one scalar type.
 *   - "minItems"/"maxItems": element count of an ARRAY.
 *   - "minLength"/"maxLength": Unicode code points of a STRING. An escape is one, also a
 *     \uXXXX surrogate pair or a lone half of one. The raw bytes of such a string must be valid UTF-8.
 *     Next to "enum"/"const" the values that do not fit are dropped.
 *     A limit applies to values of its own type, which "type" must allow. Limits that no value
 *     can meet remove that type; it is an error when no type is left.
 *   - "minimum"/"maximum"/"exclusiveMinimum"/"exclusiveMaximum" (numbers, not the old
 *     boolean form) of a NUMBER or INTEGER, compared as exact decimals. Such a number is
 *     written without an exponent, so that each digit can be checked against the bounds.
 *   - Annotations are accepted and ignored: "title", "description", "$schema",
 *     "$id", "id", "$comment", "default", "examples", "name", "strict".
 *   - The top-level schema must allow type "object" or "array". When neither "type"
 *     nor "properties"/"items" tells the type, the response is an object, as in the generic
 *     json_object mode.
 * Rejected (fail fast): $ref/$defs/definitions, anyOf/oneOf/allOf/not,
 * if/then/else, pattern, format, multipleOf,
 * uniqueItems, propertyNames,
 * patternProperties, dependencies, content*, and any other unknown keyword.
 * Limits: schema nesting <= P36_JS_MAX_DEPTH, <= P36_JS_MAX_CAND properties or
 * enum values per node, property names and enum strings <= P36_JS_MAX_STRLEN
 * bytes and must not contain bytes that need JSON escaping in the OUTPUT
 * ('"', '\\', < 0x20): the FSM byte-matches keys and enum strings, and an
 * escape is allowed in an output key only after its prefix rules out all
 * declared properties. Unconstrained strings may use any JSON escape.
 *
 * Runtime notes:
 *   - Output nesting deeper than P36_JS_MAX_DEPTH open containers is rejected
 *     (the generic mode allows 64; the schema cursor stack is smaller).
 *   - Each declared property can occur once per object. Unlisted names in
 *     open objects are unconstrained and are not tracked for duplicates.
 *   - Unconstrained positions (no subschema, additionalProperties default,
 *     items absent) accept any JSON value.
 *
 * Snapshot contract (pairing with p36_session_rewind, draft depths 1..N):
 *   Before feeding the token at verify-batch depth d (session position
 *   block_start + d), take p36_js_snapshot_take(&snap[d], &fsm, block_start + d).
 *   When the token at depth d violates the FSM:
 *     p36_session_rewind(session, snap[d].pos);   // cut the session to the
 *                                                  // last FSM-valid position
 *     p36_js_snapshot_restore(&fsm, &snap[d]);     // restore the FSM to match
 *   The snapshot is the FSM state plus the session position marker - NOT a KV
 *   copy (a KV copy would be megabytes; this is ~620 bytes). p36_session_rewind
 *   already restores the model state and the frontier logits for a cut inside
 *   the last speculative tail (p36_vulkan_spec_rewind), or re-prefills on
 *   models without that fast path; either way the pairing above leaves session
 *   and FSM at the same token position. The server asserts snap[d].pos equals
 *   the rewind target (block_start + kept) and fails the request on mismatch.
 */
#ifndef P36_JSON_SCHEMA_H
#define P36_JSON_SCHEMA_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "p36_json_mode.h"

#define P36_JS_MAX_DEPTH 16     /* schema nesting (compile) and open containers (runtime) */
#define P36_JS_MAX_CAND 64      /* properties per object / enum values per node */
#define P36_JS_MAX_STRLEN 63    /* property name / enum string bytes */
#define P36_JS_MAX_NODES 4096   /* subschemas in one schema */
#define P36_JS_MAX_ZEROS 18      /* zeros after an excluded 0, before another digit is needed */
#define P36_JS_NEAR_ZEROS 6      /* the same after another bound: 1.0000001 is still not 1 as a double */
#define P36_JS_NODE_ANY 0xFFFFFFFFu   /* unconstrained node */

/* type mask bits */
#define P36_JS_T_OBJ  0x01u
#define P36_JS_T_ARR  0x02u
#define P36_JS_T_STR  0x04u
#define P36_JS_T_NUM  0x08u
#define P36_JS_T_INT  0x10u
#define P36_JS_T_BOOL 0x20u
#define P36_JS_T_NULL 0x40u
#define P36_JS_T_ALL  0x7Fu

/* ------------------------------------------------------------------ */
/* Compiled schema (immutable during generation; owned by the request) */
/* ------------------------------------------------------------------ */

typedef struct {
    uint32_t type_mask;
    uint32_t props_off, props_n;   /* into sch->props */
    uint64_t required_bits;        /* bit i: props[props_off + i] is required */
    uint32_t items;                /* node index, P36_JS_NODE_ANY when absent */
    uint32_t enum_off, enum_n;     /* into sch->vals; enum_n == 0: no enum/const */
    uint32_t items_min, items_max; /* array elements; UINT32_MAX: no upper limit */
    uint32_t len_min, len_max;     /* string code points; UINT32_MAX: no upper limit */
    uint64_t num_lo, num_hi;       /* number bounds without the sign, in units of 10^-num_scale */
    uint8_t  num_flags;            /* P36_JS_B_*; 0: no bounds */
    uint8_t  num_scale;
    uint8_t  additional;           /* 0 default (allow), 1 allow (true), 2 deny (false) */
    uint8_t  pad[5];
} p36_js_node;

#define P36_JS_B_LO      0x01u     /* num_lo is set */
#define P36_JS_B_HI      0x02u     /* num_hi is set */
#define P36_JS_B_LO_OPEN 0x04u     /* num_lo itself is excluded */
#define P36_JS_B_HI_OPEN 0x08u
#define P36_JS_B_LO_NEG  0x10u     /* num_lo is below 0 */
#define P36_JS_B_HI_NEG  0x20u

typedef struct {
    uint32_t name_off, name_len;   /* bytes in sch->strs */
    uint32_t node;                 /* subschema node index */
} p36_js_prop;

enum { P36_JS_V_STR = 0, P36_JS_V_TRUE, P36_JS_V_FALSE, P36_JS_V_NULL };

typedef struct {
    uint32_t off, len;             /* string bytes in sch->strs (kind STR) */
    uint8_t  kind;
    uint8_t  pad[3];
} p36_js_val;

typedef struct {
    p36_js_node *nodes; uint32_t n_nodes, cap_nodes;
    p36_js_prop *props; uint32_t n_props, cap_props;
    p36_js_val  *vals;  uint32_t n_vals,  cap_vals;
    char        *strs;  uint32_t n_strs, cap_strs;   /* byte arena: names, enum strings */
    bool typed_root;                                 /* the top level tells its type */
    char err[192];                                   /* set on compile failure */
} p36_js_schema;

static inline void p36_js_schema_free(p36_js_schema *sch) {
    if (!sch) return;
    free(sch->nodes);
    free(sch->props);
    free(sch->vals);
    free(sch->strs);
    sch->nodes = NULL; sch->props = NULL; sch->vals = NULL; sch->strs = NULL;
    sch->n_nodes = sch->cap_nodes = 0;
    sch->n_props = sch->cap_props = 0;
    sch->n_vals = sch->cap_vals = 0;
    sch->n_strs = sch->cap_strs = 0;
    /* sch->err is kept: it holds the compile failure message */
}

/* ------------------------------------------------------------------ */
/* Schema compiler                                                     */
/* ------------------------------------------------------------------ */

typedef struct {
    const char *p, *end;
    p36_js_schema *sch;
} p36_js_parser;

static void p36_js_perr(p36_js_parser *ps, const char *msg) {
    if (!ps->sch->err[0])
        snprintf(ps->sch->err, sizeof(ps->sch->err), "%s", msg);
}

static void p36_js_perr1(p36_js_parser *ps, const char *what, const char *name) {
    if (!ps->sch->err[0])
        snprintf(ps->sch->err, sizeof(ps->sch->err), "%s \"%s\"", what, name);
}

static void p36_js_skip_ws(p36_js_parser *ps) {
    while (ps->p < ps->end && p36_json_ws((unsigned char)*ps->p)) ps->p++;
}

static bool p36_js_reserve(void **arr, uint32_t *cap, uint32_t need, size_t elemsz) {
    if (need <= *cap) return true;
    uint32_t nc = *cap ? *cap : 8;
    while (nc < need) nc *= 2;
    void *p = realloc(*arr, (size_t)nc * elemsz);
    if (!p) return false;
    *arr = p;
    *cap = nc;
    return true;
}

/* Copy bytes into the string arena; *off is the offset. */
static bool p36_js_add_str(p36_js_parser *ps, const char *s, size_t n, uint32_t *off) {
    p36_js_schema *sch = ps->sch;
    if (!p36_js_reserve((void **)&sch->strs, &sch->cap_strs, sch->n_strs + (uint32_t)n + 1, 1)) {
        p36_js_perr(ps, "out of memory");
        return false;
    }
    *off = sch->n_strs;
    memcpy(sch->strs + sch->n_strs, s, n);
    sch->n_strs += (uint32_t)n;
    sch->strs[sch->n_strs++] = '\0';  /* keep names terminated for diagnostics */
    return true;
}

static int p36_js_hex(unsigned char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/* Validate raw UTF-8 incrementally. Only the first continuation can make
 * a sequence overlong, encode a surrogate, or exceed U+10FFFF. */
static inline bool p36_js_utf8_byte(uint8_t *left, uint8_t *lead, unsigned char c) {
    if (*left) {
        if (c < 0x80 || c > 0xbf ||
            (*lead == 0xe0 && c < 0xa0) || (*lead == 0xed && c > 0x9f) ||
            (*lead == 0xf0 && c < 0x90) || (*lead == 0xf4 && c > 0x8f)) return false;
        *lead = 0;
        --*left;
    } else if (c >= 0x80) {
        if (c < 0xc2 || c > 0xf4) return false;
        *lead = c;
        *left = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
    }
    return true;
}

/* Parse a JSON string at *ps->p (which must be '"') into malloc'd decoded
 * UTF-8 bytes. Handles the standard escapes and \uXXXX including surrogate
 * pairs. */
static bool p36_js_parse_string(p36_js_parser *ps, char **out, size_t *out_len) {
    if (ps->p >= ps->end || *ps->p != '"') { p36_js_perr(ps, "expected a string"); return false; }
    ps->p++;
    size_t cap = 16, n = 0;
    char *buf = malloc(cap);
    if (!buf) { p36_js_perr(ps, "out of memory"); return false; }
    uint8_t left = 0, lead = 0;
    while (ps->p < ps->end && *ps->p != '"') {
        unsigned char c = (unsigned char)*ps->p;
        if (c < 0x20 || !p36_js_utf8_byte(&left, &lead, c)) goto bad;
        const bool raw = c != '\\';
        unsigned long cp = c;
        if (!raw) {
            ps->p++;
            if (ps->p >= ps->end) goto bad;
            c = (unsigned char)*ps->p;
            switch (c) {
            case '"': cp = '"'; break;
            case '\\': cp = '\\'; break;
            case '/': cp = '/'; break;
            case 'b': cp = '\b'; break;
            case 'f': cp = '\f'; break;
            case 'n': cp = '\n'; break;
            case 'r': cp = '\r'; break;
            case 't': cp = '\t'; break;
            case 'u': {
                if (ps->end - ps->p < 5) goto bad;
                int h = 0;
                for (int i = 1; i <= 4; i++) {
                    const int d = p36_js_hex((unsigned char)ps->p[i]);
                    if (d < 0) goto bad;
                    h = h * 16 + d;
                }
                ps->p += 4;
                cp = (unsigned long)h;
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    /* high surrogate: require a low surrogate */
                    if (ps->end - ps->p < 7 || ps->p[1] != '\\' || ps->p[2] != 'u') goto bad;
                    int lo = 0;
                    for (int i = 3; i <= 6; i++) {
                        const int d = p36_js_hex((unsigned char)ps->p[i]);
                        if (d < 0) goto bad;
                        lo = lo * 16 + d;
                    }
                    if (lo < 0xDC00 || lo > 0xDFFF) goto bad;
                    ps->p += 6;
                    cp = 0x10000u + ((cp - 0xD800u) << 10) + (unsigned long)(lo - 0xDC00);
                } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                    goto bad;   /* lone low surrogate */
                }
                break;
            }
            default: goto bad;
            }
        }
        ps->p++;
        /* Raw bytes are already UTF-8. Only escapes need encoding. */
        char enc[4];
        size_t en = 0;
        if (raw || cp < 0x80) { enc[0] = (char)cp; en = 1; }
        else if (cp < 0x800) {
            enc[0] = (char)(0xC0 | (cp >> 6)); enc[1] = (char)(0x80 | (cp & 0x3F)); en = 2;
        } else if (cp < 0x10000) {
            enc[0] = (char)(0xE0 | (cp >> 12)); enc[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
            enc[2] = (char)(0x80 | (cp & 0x3F)); en = 3;
        } else {
            enc[0] = (char)(0xF0 | (cp >> 18)); enc[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
            enc[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); enc[3] = (char)(0x80 | (cp & 0x3F)); en = 4;
        }
        if (n + en + 1 > cap) {
            cap *= 2;
            char *nb = realloc(buf, cap);
            if (!nb) { free(buf); p36_js_perr(ps, "out of memory"); return false; }
            buf = nb;
        }
        memcpy(buf + n, enc, en);
        n += en;
    }
    if (left || ps->p >= ps->end) goto bad;
    ps->p++;   /* closing quote */
    buf[n] = '\0';
    *out = buf;
    *out_len = n;
    return true;
bad:
    free(buf);
    p36_js_perr(ps, "bad string in schema");
    return false;
}

/* Check a number or literal as if it were an array element. */
static bool p36_js_skip_scalar(p36_js_parser *ps) {
    p36_json_state j;
    p36_json_init(&j);
    j.depth = 1;
    j.st = P36_JS_VALUE;
    while (ps->p < ps->end) {
        const char d = *ps->p;
        if (p36_json_ws((unsigned char)d) || d == ',' || d == '}' || d == ']') break;
        if (!p36_json_feed(&j, (unsigned char)d)) break;
        ps->p++;
    }
    return p36_json_feed(&j, ' ') && j.st == P36_JS_AFTER;
}

/* Skip any JSON value (annotations). Depth-capped. */
static bool p36_js_skip_value(p36_js_parser *ps, int depth) {
    if (depth > 64) { p36_js_perr(ps, "annotation value nested too deep"); return false; }
    p36_js_skip_ws(ps);
    if (ps->p >= ps->end) { p36_js_perr(ps, "unexpected end of schema"); return false; }
    const char c = *ps->p;
    if (c == '"') {
        char *s = NULL; size_t n = 0;
        const bool ok = p36_js_parse_string(ps, &s, &n);
        free(s);
        return ok;
    }
    if (c == '{' || c == '[') {
        const char close = c == '{' ? '}' : ']';
        ps->p++;
        p36_js_skip_ws(ps);
        if (ps->p < ps->end && *ps->p == close) { ps->p++; return true; }
        for (;;) {
            if (c == '{') {
                char *k = NULL; size_t kn = 0;
                if (!p36_js_parse_string(ps, &k, &kn)) return false;
                free(k);
                p36_js_skip_ws(ps);
                if (ps->p >= ps->end || *ps->p != ':') { p36_js_perr(ps, "expected ':' in annotation"); return false; }
                ps->p++;
            }
            if (!p36_js_skip_value(ps, depth + 1)) return false;
            p36_js_skip_ws(ps);
            if (ps->p >= ps->end) { p36_js_perr(ps, "unexpected end of schema"); return false; }
            if (*ps->p == close) { ps->p++; return true; }
            if (*ps->p != ',') { p36_js_perr(ps, "expected ',' in annotation"); return false; }
            ps->p++;
            p36_js_skip_ws(ps);
        }
    }
    if (p36_js_skip_scalar(ps)) return true;
    p36_js_perr(ps, "invalid annotation value");
    return false;
}

static bool p36_js_expect(p36_js_parser *ps, char c, const char *what) {
    p36_js_skip_ws(ps);
    if (ps->p >= ps->end || *ps->p != c) {
        if (!ps->sch->err[0]) {
            char msg[96];
            snprintf(msg, sizeof(msg), "expected '%c' %s", c, what);
            p36_js_perr(ps, msg);
        }
        return false;
    }
    ps->p++;
    return true;
}

static bool p36_js_parse_node(p36_js_parser *ps, uint32_t depth, uint32_t *out);

/* "type": string or array of strings -> mask bits. */
static bool p36_js_type_bit(const char *s, uint32_t *bit) {
    if (!strcmp(s, "object")) *bit = P36_JS_T_OBJ;
    else if (!strcmp(s, "array")) *bit = P36_JS_T_ARR;
    else if (!strcmp(s, "string")) *bit = P36_JS_T_STR;
    else if (!strcmp(s, "number")) *bit = P36_JS_T_NUM;
    else if (!strcmp(s, "integer")) *bit = P36_JS_T_INT;
    else if (!strcmp(s, "boolean")) *bit = P36_JS_T_BOOL;
    else if (!strcmp(s, "null")) *bit = P36_JS_T_NULL;
    else return false;
    return true;
}

/* "type": a string or an array of strings -> mask bits. */
static bool p36_js_parse_type(p36_js_parser *ps, uint32_t *mask) {
    p36_js_skip_ws(ps);
    if (ps->p >= ps->end) { p36_js_perr(ps, "unexpected end of schema"); return false; }
    *mask = 0;
    if (*ps->p == '"') {
        char *s = NULL; size_t n = 0;
        if (!p36_js_parse_string(ps, &s, &n)) return false;
        uint32_t bit = 0;
        const bool ok = strlen(s) == n && p36_js_type_bit(s, &bit);
        if (!ok) p36_js_perr1(ps, "unsupported type", s);
        free(s);
        if (!ok) return false;
        *mask = bit;
        return true;
    }
    if (*ps->p != '[') { p36_js_perr(ps, "type must be a string or an array of strings"); return false; }
    ps->p++;
    p36_js_skip_ws(ps);
    if (ps->p < ps->end && *ps->p == ']') { p36_js_perr(ps, "type array must not be empty"); return false; }
    for (;;) {
        char *s = NULL; size_t n = 0;
        if (!p36_js_parse_string(ps, &s, &n)) return false;
        uint32_t bit = 0;
        const bool ok = strlen(s) == n && p36_js_type_bit(s, &bit);
        if (!ok) p36_js_perr1(ps, "unsupported type", s);
        free(s);
        if (!ok) return false;
        *mask |= bit;
        p36_js_skip_ws(ps);
        if (ps->p >= ps->end) { p36_js_perr(ps, "unexpected end of schema"); return false; }
        if (*ps->p == ']') { ps->p++; return true; }
        if (*ps->p != ',') { p36_js_perr(ps, "expected ',' in type array"); return false; }
        ps->p++;
        p36_js_skip_ws(ps);
    }
}

/* One enum/const scalar: string, true, false or null. Numbers are rejected. */
static bool p36_js_parse_scalar(p36_js_parser *ps, p36_js_val *v) {
    p36_js_skip_ws(ps);
    if (ps->p >= ps->end) { p36_js_perr(ps, "unexpected end of schema"); return false; }
    memset(v, 0, sizeof(*v));
    const char c = *ps->p;
    if (c == '"') {
        char *s = NULL; size_t n = 0;
        if (!p36_js_parse_string(ps, &s, &n)) return false;
        if (n > P36_JS_MAX_STRLEN) {
            free(s);
            p36_js_perr(ps, "enum/const string too long");
            return false;
        }
        for (size_t i = 0; i < n; i++) {
            const unsigned char b = (unsigned char)s[i];
            if (b < 0x20 || b == '"' || b == '\\') {
                free(s);
                p36_js_perr(ps, "enum/const strings must not need JSON escapes");
                return false;
            }
        }
        if (!p36_js_add_str(ps, s, n, &v->off)) { free(s); return false; }
        v->len = (uint32_t)n;
        v->kind = P36_JS_V_STR;
        free(s);
        return true;
    }
    if ((size_t)(ps->end - ps->p) >= 4 && !strncmp(ps->p, "true", 4)) {
        ps->p += 4; v->kind = P36_JS_V_TRUE; return true;
    }
    if ((size_t)(ps->end - ps->p) >= 5 && !strncmp(ps->p, "false", 5)) {
        ps->p += 5; v->kind = P36_JS_V_FALSE; return true;
    }
    if ((size_t)(ps->end - ps->p) >= 4 && !strncmp(ps->p, "null", 4)) {
        ps->p += 4; v->kind = P36_JS_V_NULL; return true;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        p36_js_perr(ps, "enum/const on numbers is not supported");
        return false;
    }
    p36_js_perr(ps, "enum/const values must be strings, booleans or null");
    return false;
}

/* Keywords that limit a value of one type. */
enum { P36_JS_L_MIN_ITEMS = 0, P36_JS_L_MAX_ITEMS, P36_JS_L_MIN_LEN, P36_JS_L_MAX_LEN,
       P36_JS_L_MIN, P36_JS_L_MAX, P36_JS_L_XMIN, P36_JS_L_XMAX, P36_JS_L_N };

static const struct { const char *name, *type; uint32_t bit; } p36_js_limits[P36_JS_L_N] = {
    {"minItems", "array", P36_JS_T_ARR},
    {"maxItems", "array", P36_JS_T_ARR},
    {"minLength", "string", P36_JS_T_STR},
    {"maxLength", "string", P36_JS_T_STR},
    {"minimum", "number", P36_JS_T_NUM | P36_JS_T_INT},
    {"maximum", "number", P36_JS_T_NUM | P36_JS_T_INT},
    {"exclusiveMinimum", "number", P36_JS_T_NUM | P36_JS_T_INT},
    {"exclusiveMaximum", "number", P36_JS_T_NUM | P36_JS_T_INT},
};

static int p36_js_limit(const char *key) {
    for (int i = 0; i < P36_JS_L_N; i++)
        if (!strcmp(key, p36_js_limits[i].name)) return i;
    return -1;
}

/* A number of the schema, exact: mant * 10^exp, with no trailing zero in mant. */
typedef struct { uint64_t mant; int64_t exp; bool neg; } p36_js_dec;

static bool p36_js_parse_dec(p36_js_parser *ps, const char *key, p36_js_dec *out) {
    p36_js_skip_ws(ps);
    const char *s = ps->p;
    if (s >= ps->end || (*s != '-' && (*s < '0' || *s > '9')) || !p36_js_skip_scalar(ps)) {
        p36_js_perr1(ps, "a number is needed for", key);
        return false;
    }
    memset(out, 0, sizeof(*out));
    const bool neg = *s == '-';
    bool frac = false, big = false;
    uint64_t m = 0;
    int64_t e = 0, zeros = 0;   /* zeros: seen after m, they join it only when another digit follows */
    for (s += neg; s < ps->p && *s != 'e' && *s != 'E'; s++) {
        if (*s == '.') { frac = true; continue; }
        e -= frac;
        if (*s == '0') { zeros += m != 0; continue; }
        for (; zeros >= 0 && !big; zeros--) {
            const uint64_t d = zeros ? 0 : (uint64_t)(*s - '0');
            if (m > (UINT64_MAX - d) / 10) big = true;
            else m = m * 10 + d;
        }
        zeros = 0;
    }
    if (s < ps->p) {
        const bool eneg = s[1] == '-';
        int64_t x = 0;
        for (s += 1 + (s[1] == '-' || s[1] == '+'); s < ps->p; s++) {
            if (x > INT64_MAX / 100) big = true;
            else x = x * 10 + (*s - '0');
        }
        e += eneg ? -x : x;
    }
    if (!m) return true;
    e += zeros;
    if (big || e < -18 || e > 19) {
        p36_js_perr1(ps, "too many digits in", key);
        return false;
    }
    out->mant = m;
    out->exp = e;
    out->neg = neg;
    return true;
}

/* m * 10^n, or false when it does not fit. */
static bool p36_js_shift10(uint64_t *m, int64_t n) {
    for (; n > 0; n--) {
        if (*m > UINT64_MAX / 10) return false;
        *m *= 10;
    }
    return true;
}

/* A count. From UINT32_MAX on, a maximum is no limit. */
static bool p36_js_parse_count(p36_js_parser *ps, const char *key, uint32_t *out) {
    p36_js_dec d;
    if (!p36_js_parse_dec(ps, key, &d)) return false;
    if (d.neg || d.exp < 0) {
        p36_js_perr1(ps, "a non-negative integer is needed for", key);
        return false;
    }
    *out = p36_js_shift10(&d.mant, d.exp) && d.mant < UINT32_MAX ? (uint32_t)d.mant : UINT32_MAX;
    return true;
}

static int p36_js_cmp(bool aneg, uint64_t a, bool bneg, uint64_t b) {
    if (aneg != bneg) return aneg ? -1 : 1;
    const int c = a < b ? -1 : a > b;
    return aneg ? -c : c;
}

/* Merge the four keywords into one interval. The bounds of an integer node move to the nearest
 * integers inside it. *empty: no number is left. False only for a bound that does not fit. */
static bool p36_js_set_bounds(p36_js_parser *ps, p36_js_node *nd, bool integer, uint32_t limits,
                              const p36_js_dec *b, bool *empty) {
    int64_t scale = 0;
    for (int i = P36_JS_L_MIN; i <= P36_JS_L_XMAX; i++)
        if (!integer && (limits & (1u << i)) && -b[i].exp > scale) scale = -b[i].exp;
    bool lneg = false, hneg = false;
    for (int i = P36_JS_L_MIN; i <= P36_JS_L_XMAX; i++) {
        if (!(limits & (1u << i))) continue;
        const bool lower = i == P36_JS_L_MIN || i == P36_JS_L_XMIN;
        bool open = i >= P36_JS_L_XMIN, neg = b[i].neg, fits = true;
        uint64_t v = b[i].mant;
        if (integer && b[i].exp < 0) {
            /* Not an integer: a positive lower or a negative upper bound moves away from 0. */
            for (int64_t e = b[i].exp; e < 0; e++) v /= 10;
            v += neg != lower;
            open = false;
        } else {
            fits = p36_js_shift10(&v, b[i].exp + scale);
        }
        if (integer && open && fits) {
            if (neg != lower) {
                fits = v != UINT64_MAX;
                v++;
            } else if (v) {
                v--;
            } else {   /* below 0 */
                v = 1;
                neg = true;
            }
            open = false;
        }
        if (!fits) {
            p36_js_perr1(ps, "too many digits in", p36_js_limits[i].name);
            return false;
        }
        if (!v) neg = false;
        const uint8_t set = lower ? P36_JS_B_LO : P36_JS_B_HI;
        const uint8_t excl = lower ? P36_JS_B_LO_OPEN : P36_JS_B_HI_OPEN;
        const int c = !(nd->num_flags & set) ? 0 :
                      lower ? p36_js_cmp(neg, v, lneg, nd->num_lo) : p36_js_cmp(hneg, nd->num_hi, neg, v);
        if ((nd->num_flags & set) && (c < 0 || (c == 0 && !open))) continue;   /* the old bound is tighter */
        if (lower) { nd->num_lo = v; lneg = neg; }
        else { nd->num_hi = v; hneg = neg; }
        nd->num_flags = (uint8_t)((nd->num_flags & ~excl) | set | (open ? excl : 0));
    }
    nd->num_scale = (uint8_t)scale;
    if (lneg) nd->num_flags |= P36_JS_B_LO_NEG;
    if (hneg) nd->num_flags |= P36_JS_B_HI_NEG;
    const int c = p36_js_cmp(lneg, nd->num_lo, hneg, nd->num_hi);
    *empty = (nd->num_flags & P36_JS_B_LO) && (nd->num_flags & P36_JS_B_HI) &&
             (c > 0 || (c == 0 && (nd->num_flags & (P36_JS_B_LO_OPEN | P36_JS_B_HI_OPEN))));
    return true;
}

static bool p36_js_is_annotation(const char *key) {
    static const char *const ann[] = {
        "title", "description", "$schema", "$id", "id", "$comment",
        "default", "examples", "name", "strict",
    };
    for (size_t i = 0; i < sizeof(ann) / sizeof(ann[0]); i++)
        if (!strcmp(key, ann[i])) return true;
    return false;
}

/* Parse one schema object into a new node; *out is its index. */
static bool p36_js_parse_node(p36_js_parser *ps, uint32_t depth, uint32_t *out) {
    p36_js_schema *sch = ps->sch;
    if (depth >= P36_JS_MAX_DEPTH) {
        p36_js_perr(ps, "schema nesting too deep");
        return false;
    }
    if (!p36_js_expect(ps, '{', "(schema must be an object)")) return false;

    const uint32_t idx = sch->n_nodes;
    if (idx >= P36_JS_MAX_NODES) {
        p36_js_perr(ps, "too many subschemas (max 4096)");
        return false;
    }
    if (!p36_js_reserve((void **)&sch->nodes, &sch->cap_nodes, idx + 1, sizeof(p36_js_node))) {
        p36_js_perr(ps, "out of memory");
        return false;
    }
    memset(&sch->nodes[idx], 0, sizeof(p36_js_node));
    sch->n_nodes++;
    sch->nodes[idx].items = P36_JS_NODE_ANY;

    uint32_t type_mask = 0;
    bool have_type = false, have_props = false, have_required = false;
    bool have_additional = false, have_items = false, have_enum = false;
    uint32_t props_off = 0, props_n = 0;
    uint32_t items = P36_JS_NODE_ANY;
    uint8_t additional = 0;
    uint32_t enum_off = 0, enum_n = 0;
    int enum_class = -1;   /* 0 string, 1 boolean, 2 null; -1 unset */
    uint32_t limits = 0;   /* bit i: p36_js_limits[i] was given */
    uint32_t count[P36_JS_L_N] = {0};
    p36_js_dec bound[P36_JS_L_N] = {{0, 0, false}};
    int lim;
    /* required names, collected as arena offsets (properties may come later) */
    uint32_t req_off[P36_JS_MAX_CAND], req_len[P36_JS_MAX_CAND], req_n = 0;

    for (bool first = true; ; first = false) {
        p36_js_skip_ws(ps);
        if (ps->p >= ps->end) { p36_js_perr(ps, "unexpected end of schema"); return false; }
        if (first && *ps->p == '}') { ps->p++; break; }
        char *key = NULL; size_t kn = 0;
        if (!p36_js_parse_string(ps, &key, &kn)) return false;
        if (strlen(key) != kn) { free(key); p36_js_perr(ps, "invalid schema keyword"); return false; }
        if (!p36_js_expect(ps, ':', "after a schema keyword")) { free(key); return false; }
        bool ok = true;
        if (!strcmp(key, "type")) {
            if (have_type) { p36_js_perr(ps, "duplicate \"type\""); ok = false; }
            else ok = p36_js_parse_type(ps, &type_mask);
            have_type = true;
        } else if (!strcmp(key, "properties")) {
            if (have_props) { p36_js_perr(ps, "duplicate \"properties\""); ok = false; }
            else {
                /* Properties are collected locally and appended to the arena in
                 * one block when the object closes: a nested node's properties
                 * are parsed (and appended) in between, so appending each prop
                 * as it is parsed would leave this node's props non-contiguous. */
                have_props = true;
                uint32_t p_off[P36_JS_MAX_CAND], p_len[P36_JS_MAX_CAND], p_node[P36_JS_MAX_CAND];
                uint32_t pn = 0;
                ok = p36_js_expect(ps, '{', "(properties must be an object)");
                while (ok) {
                    p36_js_skip_ws(ps);
                    if (ps->p >= ps->end) { p36_js_perr(ps, "unexpected end of schema"); ok = false; break; }
                    if (!pn && *ps->p == '}') { ps->p++; break; }
                    char *name = NULL; size_t nn = 0;
                    if (!p36_js_parse_string(ps, &name, &nn)) { ok = false; break; }
                    bool name_bad = nn > P36_JS_MAX_STRLEN;
                    if (name_bad) p36_js_perr(ps, "property name too long");
                    for (size_t i = 0; !name_bad && i < nn; i++) {
                        const unsigned char b = (unsigned char)name[i];
                        if (b < 0x20 || b == '"' || b == '\\') {
                            p36_js_perr(ps, "property names must not need JSON escapes");
                            name_bad = true;
                        }
                    }
                    for (uint32_t i = 0; !name_bad && i < pn; i++) {
                        if (p_len[i] == nn && !memcmp(sch->strs + p_off[i], name, nn)) {
                            p36_js_perr1(ps, "duplicate property", name);
                            name_bad = true;
                        }
                    }
                    if (name_bad) { free(name); ok = false; break; }
                    if (pn >= P36_JS_MAX_CAND) {
                        p36_js_perr(ps, "too many properties (max 64)");
                        free(name); ok = false; break;
                    }
                    if (!p36_js_expect(ps, ':', "after a property name")) { free(name); ok = false; break; }
                    uint32_t child = 0;
                    if (!p36_js_parse_node(ps, depth + 1, &child)) { free(name); ok = false; break; }
                    uint32_t noff = 0;
                    if (!p36_js_add_str(ps, name, nn, &noff)) { free(name); ok = false; break; }
                    free(name);
                    p_off[pn] = noff;
                    p_len[pn] = (uint32_t)nn;
                    p_node[pn] = child;
                    pn++;
                    p36_js_skip_ws(ps);
                    if (ps->p >= ps->end) { p36_js_perr(ps, "unexpected end of schema"); ok = false; break; }
                    if (*ps->p == '}') { ps->p++; break; }
                    if (*ps->p != ',') { p36_js_perr(ps, "expected ',' in properties"); ok = false; break; }
                    ps->p++;
                }
                if (ok) {
                    props_off = sch->n_props;
                    props_n = pn;
                    if (!p36_js_reserve((void **)&sch->props, &sch->cap_props,
                                        sch->n_props + pn, sizeof(p36_js_prop))) {
                        p36_js_perr(ps, "out of memory");
                        ok = false;
                    } else {
                        for (uint32_t i = 0; i < pn; i++) {
                            p36_js_prop *pr = &sch->props[sch->n_props++];
                            pr->name_off = p_off[i];
                            pr->name_len = p_len[i];
                            pr->node = p_node[i];
                        }
                    }
                }
            }
        } else if (!strcmp(key, "required")) {
            if (have_required) { p36_js_perr(ps, "duplicate \"required\""); ok = false; }
            else {
                have_required = true;
                ok = p36_js_expect(ps, '[', "(required must be an array)");
                while (ok) {
                    p36_js_skip_ws(ps);
                    if (ps->p >= ps->end) { p36_js_perr(ps, "unexpected end of schema"); ok = false; break; }
                    if (!req_n && *ps->p == ']') { ps->p++; break; }
                    char *name = NULL; size_t nn = 0;
                    if (!p36_js_parse_string(ps, &name, &nn)) { ok = false; break; }
                    if (nn > P36_JS_MAX_STRLEN) {   /* no property has such a name */
                        p36_js_perr(ps, "required property name too long");
                        free(name); ok = false; break;
                    }
                    if (req_n >= P36_JS_MAX_CAND) {
                        p36_js_perr(ps, "too many required entries (max 64)");
                        free(name); ok = false; break;
                    }
                    if (!p36_js_add_str(ps, name, nn, &req_off[req_n])) { free(name); ok = false; break; }
                    req_len[req_n] = (uint32_t)nn;
                    req_n++;
                    free(name);
                    p36_js_skip_ws(ps);
                    if (ps->p >= ps->end) { p36_js_perr(ps, "unexpected end of schema"); ok = false; break; }
                    if (*ps->p == ']') { ps->p++; break; }
                    if (*ps->p != ',') { p36_js_perr(ps, "expected ',' in required"); ok = false; break; }
                    ps->p++;
                }
            }
        } else if (!strcmp(key, "additionalProperties")) {
            if (have_additional) { p36_js_perr(ps, "duplicate \"additionalProperties\""); ok = false; }
            else {
                have_additional = true;
                p36_js_skip_ws(ps);
                if ((size_t)(ps->end - ps->p) >= 4 && !strncmp(ps->p, "true", 4)) {
                    ps->p += 4; additional = 1;
                } else if ((size_t)(ps->end - ps->p) >= 5 && !strncmp(ps->p, "false", 5)) {
                    ps->p += 5; additional = 2;
                } else {
                    p36_js_perr(ps, "additionalProperties must be true or false (a schema is not supported)");
                    ok = false;
                }
            }
        } else if (!strcmp(key, "items")) {
            if (have_items) { p36_js_perr(ps, "duplicate \"items\""); ok = false; }
            else {
                have_items = true;
                p36_js_skip_ws(ps);
                if (ps->p < ps->end && *ps->p == '[') {
                    p36_js_perr(ps, "tuple-form items is not supported (use a single schema)");
                    ok = false;
                } else {
                    ok = p36_js_parse_node(ps, depth + 1, &items);
                }
            }
        } else if (!strcmp(key, "enum") || !strcmp(key, "const")) {
            const bool is_const = !strcmp(key, "const");
            if (have_enum) { p36_js_perr(ps, "duplicate \"enum\"/\"const\""); ok = false; }
            else {
                have_enum = true;
                enum_off = sch->n_vals;
                if (is_const) {
                    p36_js_val v;
                    ok = p36_js_parse_scalar(ps, &v);
                    if (ok) {
                        if (!p36_js_reserve((void **)&sch->vals, &sch->cap_vals,
                                            sch->n_vals + 1, sizeof(p36_js_val))) {
                            p36_js_perr(ps, "out of memory"); ok = false;
                        } else {
                            sch->vals[sch->n_vals++] = v;
                            enum_n = 1;
                        }
                    }
                } else {
                    ok = p36_js_expect(ps, '[', "(enum must be an array)");
                    while (ok) {
                        p36_js_skip_ws(ps);
                        if (ps->p >= ps->end) { p36_js_perr(ps, "unexpected end of schema"); ok = false; break; }
                        if (!enum_n && *ps->p == ']') { ps->p++; break; }
                        if (enum_n >= P36_JS_MAX_CAND) {
                            p36_js_perr(ps, "too many enum values (max 64)");
                            ok = false; break;
                        }
                        p36_js_val v;
                        if (!p36_js_parse_scalar(ps, &v)) { ok = false; break; }
                        const int cls = v.kind == P36_JS_V_STR ? 0 :
                                        v.kind == P36_JS_V_NULL ? 2 : 1;
                        if (enum_class < 0) enum_class = cls;
                        else if (enum_class != cls) {
                            p36_js_perr(ps, "enum values must all have the same type");
                            ok = false; break;
                        }
                        if (!p36_js_reserve((void **)&sch->vals, &sch->cap_vals,
                                            sch->n_vals + 1, sizeof(p36_js_val))) {
                            p36_js_perr(ps, "out of memory"); ok = false; break;
                        }
                        sch->vals[sch->n_vals++] = v;
                        enum_n++;
                        p36_js_skip_ws(ps);
                        if (ps->p >= ps->end) { p36_js_perr(ps, "unexpected end of schema"); ok = false; break; }
                        if (*ps->p == ']') { ps->p++; break; }
                        if (*ps->p != ',') { p36_js_perr(ps, "expected ',' in enum"); ok = false; break; }
                        ps->p++;
                    }
                    if (ok && enum_n == 0) { p36_js_perr(ps, "enum must not be empty"); ok = false; }
                }
                if (ok && is_const) {
                    const p36_js_val *v = &sch->vals[enum_off];
                    enum_class = v->kind == P36_JS_V_STR ? 0 : v->kind == P36_JS_V_NULL ? 2 : 1;
                }
            }
        } else if ((lim = p36_js_limit(key)) >= 0) {
            if (limits & (1u << lim)) { p36_js_perr1(ps, "duplicate", key); ok = false; }
            else if (lim >= P36_JS_L_MIN) ok = p36_js_parse_dec(ps, key, &bound[lim]);
            else ok = p36_js_parse_count(ps, key, &count[lim]);
            limits |= 1u << lim;
        } else if (p36_js_is_annotation(key)) {
            ok = p36_js_skip_value(ps, 0);
        } else {
            p36_js_perr1(ps, "unsupported schema keyword", key);
            ok = false;
        }
        free(key);
        if (!ok) return false;
        p36_js_skip_ws(ps);
        if (ps->p >= ps->end) { p36_js_perr(ps, "unexpected end of schema"); return false; }
        if (*ps->p == '}') { ps->p++; break; }
        if (*ps->p != ',') { p36_js_perr(ps, "expected ',' in schema object"); return false; }
        ps->p++;
    }

    /* Resolve "required" against "properties". */
    uint64_t required_bits = 0;
    if (req_n) {
        if (!props_n) {
            p36_js_perr(ps, "\"required\" needs \"properties\"");
            return false;
        }
        for (uint32_t r = 0; r < req_n; r++) {
            uint32_t found = UINT32_MAX;
            for (uint32_t i = 0; i < props_n; i++) {
                const p36_js_prop *pr = &sch->props[props_off + i];
                if (pr->name_len == req_len[r] &&
                    !memcmp(sch->strs + pr->name_off, sch->strs + req_off[r], req_len[r])) {
                    found = i;
                    break;
                }
            }
            if (found == UINT32_MAX) {
                p36_js_perr1(ps, "required property not in properties:", sch->strs + req_off[r]);
                return false;
            }
            required_bits |= 1ull << found;
        }
    }

    /* Derive the type mask. */
    if (have_enum) {
        const uint32_t ebit = enum_class == 0 ? P36_JS_T_STR :
                              enum_class == 2 ? P36_JS_T_NULL : P36_JS_T_BOOL;
        if (have_type) {
            if (type_mask != ebit) {
                p36_js_perr(ps, "enum/const needs exactly one scalar type matching its values");
                return false;
            }
        } else {
            type_mask = ebit;
            have_type = true;
        }
    }
    if (!have_type) {
        type_mask = 0;
        if (props_n) type_mask |= P36_JS_T_OBJ;
        if (items != P36_JS_NODE_ANY) type_mask |= P36_JS_T_ARR;
        if (!type_mask) type_mask = P36_JS_T_ALL;
        else have_type = true;
    } else {
        if (props_n && !(type_mask & P36_JS_T_OBJ)) {
            p36_js_perr(ps, "\"properties\" requires type \"object\"");
            return false;
        }
        if (items != P36_JS_NODE_ANY && !(type_mask & P36_JS_T_ARR)) {
            p36_js_perr(ps, "\"items\" requires type \"array\"");
            return false;
        }
    }

    p36_js_node *nd = &sch->nodes[idx];
    /* A limit alone does not imply a type. */
    for (int i = 0; i < P36_JS_L_N; i++) {
        if ((limits & (1u << i)) && !(type_mask & p36_js_limits[i].bit)) {
            if (!sch->err[0])
                snprintf(sch->err, sizeof(sch->err), "\"%s\" requires type \"%s\"",
                         p36_js_limits[i].name, p36_js_limits[i].type);
            return false;
        }
    }
    for (int i = 0; i < P36_JS_L_MIN; i += 2) {
        if (!(limits & (2u << i))) count[i + 1] = UINT32_MAX;
        if (count[i] > count[i + 1] || count[i] == UINT32_MAX) type_mask &= ~p36_js_limits[i].bit;
    }
    if (limits >> P36_JS_L_MIN) {
        bool empty;
        if (!p36_js_set_bounds(ps, nd, !(type_mask & P36_JS_T_NUM), limits, bound, &empty)) return false;
        if (empty) type_mask &= ~(P36_JS_T_NUM | P36_JS_T_INT);
    }
    /* Enum strings match byte for byte: drop the ones with a wrong length here. */
    if (enum_class == 0) {
        uint32_t kept = 0;
        for (uint32_t i = 0; i < enum_n; i++) {
            const p36_js_val v = sch->vals[enum_off + i];
            uint32_t n = 0;
            for (uint32_t k = 0; k < v.len; k++)
                n += ((unsigned char)sch->strs[v.off + k] & 0xc0) != 0x80;
            if (n >= count[P36_JS_L_MIN_LEN] && n <= count[P36_JS_L_MAX_LEN])
                sch->vals[enum_off + kept++] = v;
        }
        enum_n = kept;
        if (!kept) type_mask = 0;
    }
    if (!type_mask) {
        p36_js_perr(ps, "no value can meet the limits");
        return false;
    }

    if (!depth) sch->typed_root = have_type;
    nd->type_mask = type_mask;
    nd->items_min = count[P36_JS_L_MIN_ITEMS];
    nd->items_max = count[P36_JS_L_MAX_ITEMS];
    nd->len_min = count[P36_JS_L_MIN_LEN];
    nd->len_max = count[P36_JS_L_MAX_LEN];
    nd->props_off = props_off;
    nd->props_n = props_n;
    nd->required_bits = required_bits;
    nd->items = items;
    nd->enum_off = enum_off;
    nd->enum_n = enum_n;
    nd->additional = additional;
    *out = idx;
    return true;
}

/* Compile schema JSON text into sch. On failure sch->err holds the reason and
 * the partial arenas are freed (sch itself stays valid to free again). */
static inline bool p36_js_compile(const char *text, size_t len, p36_js_schema *sch) {
    memset(sch, 0, sizeof(*sch));
    p36_js_parser ps = { text, text + len, sch };
    uint32_t root = UINT32_MAX;
    bool ok = p36_js_parse_node(&ps, 0, &root);
    if (ok) {
        p36_js_skip_ws(&ps);
        if (ps.p != ps.end) {
            p36_js_perr(&ps, "trailing text after the schema");
            ok = false;
        }
    }
    if (ok && root != 0) {
        p36_js_perr(&ps, "internal error: root is not node 0");
        ok = false;
    }
    if (ok && !(sch->nodes[0].type_mask & (P36_JS_T_OBJ | P36_JS_T_ARR))) {
        p36_js_perr(&ps, "top-level schema must allow type \"object\" or \"array\"");
        ok = false;
    }
    if (!ok) p36_js_schema_free(sch);
    return ok;
}

/* ------------------------------------------------------------------ */
/* Runtime FSM: generic JSON skeleton + schema cursor stack            */
/* ------------------------------------------------------------------ */

enum {
    P36_JS_PH_ROOT = 0,   /* before the top-level '{' or '[' */
    P36_JS_PH_OBJ_FIRST, /* after '{': ws, '"' (key) or '}' */
    P36_JS_PH_OBJ_KEY,   /* after ',' in an object: ws or '"' */
    P36_JS_PH_KEY,       /* inside a key string (cand/pend_len narrow it) */
    P36_JS_PH_COLON,     /* after a key: ws or ':' */
    P36_JS_PH_VALUE,     /* expecting an object property value (pend_node) */
    P36_JS_PH_OBJ_AFTER, /* after a property value: ws, ',' or '}' */
    P36_JS_PH_ARR_FIRST, /* after '[': ws, a value or ']' */
    P36_JS_PH_ARR_VALUE, /* after ',' in an array: ws or a value */
    P36_JS_PH_ARR_AFTER, /* after an element: ws, ',' or ']' */
    P36_JS_PH_STR,       /* inside a string value (cand/pend_len: enum match) */
    P36_JS_PH_NUM,       /* inside a number value */
    P36_JS_PH_LIT,       /* inside true/false/null */
    P36_JS_PH_CHILD      /* a child container frame is open above this one */
};

#define P36_JS_F_KEY_ESC   0x01u   /* the key had an escape: cannot byte-match */
#define P36_JS_F_KEY_OTHER 0x02u   /* the key matched no property name prefix */
#define P36_JS_F_STR_ESC   0x04u   /* the pending enum string had an escape */
#define P36_JS_F_INT       0x08u   /* the pending number must stay an integer */
#define P36_JS_F_NEG       0x10u   /* the pending number has a minus sign */
#define P36_JS_F_DOT       0x20u   /* the pending number has a decimal point */
#define P36_JS_F_STR_HIGH  0x40u   /* the last character was a \uXXXX high surrogate */
#define P36_JS_F_STR_UNI   0x80u   /* the pending string escape is \uXXXX */

typedef struct {
    uint32_t node;       /* schema node of this container, P36_JS_NODE_ANY = unconstrained */
    uint32_t pend_node;  /* node of the value expected / in progress */
    uint64_t cand;       /* PH_KEY: property candidates; PH_STR: enum candidates, or the code points so far;
                          * PH_NUM with bounds: the digits so far, at most num_scale after the point */
    uint64_t seen;       /* object frames: declared properties already emitted; array frames: elements begun */
    uint16_t pend_len;   /* bytes matched so far in the key / enum string; \uXXXX value in a counted string;
                          * PH_NUM: digits after the point, at most num_scale + P36_JS_MAX_ZEROS + 1 */
    uint8_t  phase;
    uint8_t  flags;
    uint8_t  is_obj;     /* this frame is an object (vs array) container */
    uint8_t  lit_len;    /* PH_LIT: total literal length; counted string: UTF-8 bytes still owed;
                          * PH_NUM: 1 a digit was seen, 2 the digits do not fit in cand */
    uint8_t  lit_pos;    /* PH_LIT: bytes consumed; counted string: UTF-8 lead byte;
                          * PH_NUM: a nonzero digit after the num_scale digits in cand */
    uint8_t  esc_left;   /* escape bytes to skip without narrowing */
} p36_js_frame;

typedef struct {
    p36_json_state g;                  /* generic JSON syntax oracle */
    const p36_js_schema *sch;          /* compiled schema, not owned */
    p36_js_frame stack[P36_JS_MAX_DEPTH];
    uint8_t depth;                     /* open frames; 0 = top-level value closed */
    uint8_t bad;
} p36_js_state;

static inline const p36_js_node *p36_js_node_at(const p36_js_schema *sch, uint32_t idx) {
    if (!sch || idx == P36_JS_NODE_ANY || idx >= sch->n_nodes) return NULL;
    return &sch->nodes[idx];
}

static inline void p36_js_init(p36_js_state *st, const p36_js_schema *sch) {
    memset(st, 0, sizeof(*st));
    p36_json_init(&st->g);
    st->sch = sch;
    st->depth = 1;
    st->stack[0].node = 0;             /* the compiled root (node 0) */
    st->stack[0].is_obj = 1;
    st->stack[0].phase = P36_JS_PH_ROOT;
    st->stack[0].pend_node = P36_JS_NODE_ANY;
}

static inline bool p36_js_complete(const p36_js_state *st) {
    return !st->bad && st->g.st == P36_JS_DONE;
}

/* The next token can open or continue a string drawn from a fixed list.
 * Open objects also admit unlisted keys. A string const is a one-value enum. */
static inline bool p36_js_text_fixed(const p36_js_state *st) {
    if (st->bad || !st->depth) return false;
    const p36_js_frame *f = &st->stack[st->depth - 1];
    if (f->phase == P36_JS_PH_OBJ_FIRST || f->phase == P36_JS_PH_OBJ_KEY || f->phase == P36_JS_PH_KEY) {
        const p36_js_node *nd = p36_js_node_at(st->sch, f->node);
        return nd && nd->additional == 2;
    }
    if (f->phase != P36_JS_PH_VALUE && f->phase != P36_JS_PH_ARR_FIRST &&
        f->phase != P36_JS_PH_ARR_VALUE && f->phase != P36_JS_PH_STR) return false;
    const p36_js_node *pn = p36_js_node_at(st->sch, f->pend_node);
    return pn && pn->enum_n && pn->type_mask == P36_JS_T_STR;
}

static inline uint64_t p36_js_bits(uint32_t n) {
    return n >= 64 ? ~0ull : ((1ull << n) - 1u);
}

/* Consume one escape byte without narrowing (the generic machine validates
 * the escape itself). */
static inline void p36_js_esc_byte(p36_js_frame *f, unsigned char c) {
    if (f->esc_left == 1) f->esc_left = (c == 'u') ? 4 : 0;
    else f->esc_left--;
}

static inline bool p36_js_keys_exhausted(const p36_js_frame *f, const p36_js_node *nd) {
    return nd && nd->additional == 2 && f->seen == p36_js_bits(nd->props_n);
}

static inline void p36_js_key_start(p36_js_frame *f, const p36_js_node *nd) {
    f->phase = P36_JS_PH_KEY;
    f->pend_len = 0;
    f->esc_left = 0;
    f->flags &= (uint8_t)~(P36_JS_F_KEY_ESC | P36_JS_F_KEY_OTHER);
    f->cand = nd ? p36_js_bits(nd->props_n) : 0;
    /* In open objects a seen name may prefix an unlisted key. Keep it
     * recognizable until the quote so it cannot pass as unlisted itself. */
    if (nd && nd->additional == 2) f->cand &= ~f->seen;
}

static inline void p36_js_key_byte(p36_js_state *st, p36_js_frame *f,
                                   const p36_js_node *nd, unsigned char c) {
    if (f->flags & P36_JS_F_KEY_OTHER) return;   /* already an unlisted key */
    uint64_t m = 0;
    if (nd) {
        for (uint32_t i = 0; i < nd->props_n; i++) {
            if (!(f->cand & (1ull << i))) continue;
            const p36_js_prop *pr = &st->sch->props[nd->props_off + i];
            if (pr->name_len > f->pend_len &&
                (unsigned char)st->sch->strs[pr->name_off + f->pend_len] == c)
                m |= 1ull << i;
        }
    }
    f->pend_len++;
    if (!m) {
        if (nd && nd->additional == 2) { st->bad = 1; return; }  /* additionalProperties: false */
        f->flags |= P36_JS_F_KEY_OTHER;
        f->cand = 0;
    } else {
        f->cand = m;
    }
}

static inline bool p36_js_key_end(p36_js_state *st, p36_js_frame *f, const p36_js_node *nd) {
    uint32_t prop = UINT32_MAX;
    if (nd && !(f->flags & (P36_JS_F_KEY_ESC | P36_JS_F_KEY_OTHER))) {
        for (uint32_t i = 0; i < nd->props_n; i++) {
            if (!(f->cand & (1ull << i))) continue;
            const p36_js_prop *pr = &st->sch->props[nd->props_off + i];
            if (pr->name_len == f->pend_len) { prop = i; break; }
        }
    }
    if (prop != UINT32_MAX) {
        if (f->seen & (1ull << prop)) { st->bad = 1; return false; }
        f->pend_node = st->sch->props[nd->props_off + prop].node;
        f->seen |= 1ull << prop;
    } else if (!nd || nd->additional != 2) {
        f->pend_node = P36_JS_NODE_ANY;   /* unlisted key, unconstrained value */
    } else {
        st->bad = 1;
        return false;
    }
    f->phase = P36_JS_PH_COLON;
    return true;
}

static inline void p36_js_str_byte(p36_js_state *st, p36_js_frame *f, unsigned char c) {
    const p36_js_node *pn = p36_js_node_at(st->sch, f->pend_node);
    if (!pn || !pn->enum_n) return;   /* unconstrained string */
    uint64_t m = 0;
    for (uint32_t i = 0; i < pn->enum_n; i++) {
        if (!(f->cand & (1ull << i))) continue;
        const p36_js_val *v = &st->sch->vals[pn->enum_off + i];
        if (v->len > f->pend_len && (unsigned char)st->sch->strs[v->off + f->pend_len] == c)
            m |= 1ull << i;
    }
    f->pend_len++;
    if (!m) { st->bad = 1; return; }   /* no enum value has this prefix */
    f->cand = m;
}

static inline bool p36_js_str_end(p36_js_state *st, p36_js_frame *f) {
    const p36_js_node *pn = p36_js_node_at(st->sch, f->pend_node);
    if (pn && pn->enum_n) {
        if (f->flags & P36_JS_F_STR_ESC) { st->bad = 1; return false; }
        uint64_t m = 0;
        for (uint32_t i = 0; i < pn->enum_n; i++) {
            if (!(f->cand & (1ull << i))) continue;
            const p36_js_val *v = &st->sch->vals[pn->enum_off + i];
            if (v->len == f->pend_len) m |= 1ull << i;
        }
        if (!m) { st->bad = 1; return false; }
    }
    f->phase = f->is_obj ? P36_JS_PH_OBJ_AFTER : P36_JS_PH_ARR_AFTER;
    return true;
}

static inline bool p36_js_counted(const p36_js_node *pn) {
    return pn && !pn->enum_n && (pn->len_min || pn->len_max != UINT32_MAX);
}

/* One byte of a string with a length limit, the closing quote included. The generic machine has
 * already taken it. The limit is checked when a character starts, so a prefix that is accepted can
 * always be completed. The second half of a surrogate pair is not a new character: with no room
 * left, an escape can only be that half. */
static inline bool p36_js_counted_byte(p36_js_state *st, p36_js_frame *f,
                                       const p36_js_node *pn, unsigned char c) {
    const bool full = f->cand >= pn->len_max;
    if (f->esc_left) {
        bool one = false;   /* the escape is complete and is a character */
        if (!(f->flags & P36_JS_F_STR_UNI)) {
            if (c == 'u') {
                f->flags |= P36_JS_F_STR_UNI;
                f->pend_len = 0;
                return true;
            }
            one = true;
        } else {
            f->pend_len = (uint16_t)(f->pend_len << 4 | p36_js_hex(c));
            if (st->g.st == P36_JS_UNI) {
                if (full && ((st->g.uni_left == 3 && f->pend_len != 0xd) ||
                             (st->g.uni_left == 2 && f->pend_len < 0xdc))) return false;
                return true;
            }
            const bool low = f->pend_len >= 0xdc00 && f->pend_len <= 0xdfff;
            one = !(low && (f->flags & P36_JS_F_STR_HIGH));
        }
        if (one && full) return false;
        const bool high = (f->flags & P36_JS_F_STR_UNI) && f->pend_len >= 0xd800 && f->pend_len <= 0xdbff;
        f->flags &= (uint8_t)~(P36_JS_F_STR_UNI | P36_JS_F_STR_HIGH);
        if (high) f->flags |= P36_JS_F_STR_HIGH;
        f->esc_left = 0;
        f->cand += one;
        return true;
    }
    const bool inside = f->lit_len != 0;
    if (!p36_js_utf8_byte(&f->lit_len, &f->lit_pos, c)) return false;
    if (inside) return true;
    if (c == '"') {
        if (f->cand < pn->len_min) return false;
        f->phase = f->is_obj ? P36_JS_PH_OBJ_AFTER : P36_JS_PH_ARR_AFTER;
        return true;
    }
    if (c == '\\') {
        f->esc_left = 1;
        return !full || (f->flags & P36_JS_F_STR_HIGH);
    }
    if (full) return false;
    f->flags &= (uint8_t)~P36_JS_F_STR_HIGH;
    f->cand++;
    return true;
}

/* a * 10 + d. False, with a unchanged, when it does not fit. */
static inline bool p36_js_mul10(uint64_t *a, uint64_t d) {
    if (*a > (UINT64_MAX - d) / 10) return false;
    *a = *a * 10 + d;
    return true;
}

/* Can the pending number still end inside the bounds (end: is it inside now)? Digits after the
 * prefix give the values [a, b): a point keeps the integer part, one more digit before the point
 * multiplies a and b by 10. The sign is dropped and the bounds of a negative number are mirrored.
 * A value that does not fit in 64 bits is past every bound. */
static inline bool p36_js_num_fits(const p36_js_frame *f, const p36_js_node *pn, bool end) {
    const uint8_t b_ = pn->num_flags;
    const bool neg = (f->flags & P36_JS_F_NEG) != 0;
    const uint64_t lo = neg ? pn->num_hi : pn->num_lo, hi = neg ? pn->num_lo : pn->num_hi;
    bool has_lo = b_ & (neg ? P36_JS_B_HI : P36_JS_B_LO);
    const bool has_hi = b_ & (neg ? P36_JS_B_LO : P36_JS_B_HI);
    const bool lo_open = b_ & (neg ? P36_JS_B_HI_OPEN : P36_JS_B_LO_OPEN);
    const bool hi_open = b_ & (neg ? P36_JS_B_LO_OPEN : P36_JS_B_HI_OPEN);
    /* The bound on the other side of 0: nothing with this sign is below lo, or nothing is left. */
    if (lo && (neg ? !(b_ & P36_JS_B_HI_NEG) : (b_ & P36_JS_B_LO_NEG) != 0)) has_lo = false;
    if (has_hi && hi && (neg ? !(b_ & P36_JS_B_LO_NEG) : (b_ & P36_JS_B_HI_NEG) != 0)) return false;
    if (has_hi && !hi && (hi_open || neg)) return false;   /* no "-0" for a minimum of 0 */
    if (!f->lit_len) return true;   /* only the sign */
    if (f->lit_len == 2) return !has_hi;
    uint64_t a = f->cand, b = a + 1;
    bool past = b == 0;   /* b does not fit */
    for (int i = f->pend_len; i < pn->num_scale; i++) {
        if (!p36_js_mul10(&a, 0)) return !has_hi;
        past = past || !p36_js_mul10(&b, 0);
    }
    const bool tail = f->lit_pos != 0;   /* the value is above a, by less than one unit */
    if (end)
        return (!has_lo || a > lo || (a == lo && (tail || !lo_open))) &&
               (!has_hi || a < hi || (a == hi && !tail && !hi_open));
    if (tail) return (!has_lo || a >= lo) && (!has_hi || a < hi);
    for (;;) {
        if (has_hi && (a > hi || (a == hi && hi_open))) return false;
        if (!has_lo || past || b > lo) return true;
        if ((f->flags & P36_JS_F_DOT) || a == 0) return false;   /* no digit can follow a leading 0 */
        if (!p36_js_mul10(&a, 0)) return !has_hi;
        past = !p36_js_mul10(&b, 0);
    }
}

/* One byte of a number with bounds. */
static inline bool p36_js_num_byte(p36_js_frame *f, const p36_js_node *pn, unsigned char c) {
    if (c == '-') {
        f->flags |= P36_JS_F_NEG;
    } else if (c == '.') {
        f->flags |= P36_JS_F_DOT;
    } else if (c < '0' || c > '9') {
        return false;   /* exponent */
    } else {
        if (!f->lit_len) f->lit_len = 1;
        if (!(f->flags & P36_JS_F_DOT)) {
            if (!p36_js_mul10(&f->cand, (uint64_t)(c - '0'))) f->lit_len = 2;
        } else {
            if (f->pend_len < pn->num_scale) {
                if (!p36_js_mul10(&f->cand, (uint64_t)(c - '0'))) f->lit_len = 2;
            } else {
                f->lit_pos |= c != '0';
            }
            if (f->pend_len <= pn->num_scale + P36_JS_MAX_ZEROS) f->pend_len++;
            /* Still equal to an excluded bound, as 0.000 above 0: do not let the zeros go on forever. */
            if (!f->lit_pos && f->pend_len > pn->num_scale + (f->cand ? P36_JS_NEAR_ZEROS : P36_JS_MAX_ZEROS) &&
                !p36_js_num_fits(f, pn, true)) return false;
        }
    }
    return p36_js_num_fits(f, pn, false);
}

/* A value starts at byte c for pend_node. Pushes a frame for containers,
 * sets up scalar tracking otherwise. */
static inline bool p36_js_begin_value(p36_js_state *st, p36_js_frame *f, unsigned char c) {
    const p36_js_node *pn = p36_js_node_at(st->sch, f->pend_node);
    const uint32_t mask = pn ? pn->type_mask : P36_JS_T_ALL;
    uint32_t need;
    switch (c) {
    case '{': need = P36_JS_T_OBJ; break;
    case '[': need = P36_JS_T_ARR; break;
    case '"': need = P36_JS_T_STR; break;
    case 't': case 'f': need = P36_JS_T_BOOL; break;
    case 'n': need = P36_JS_T_NULL; break;
    default:
        if (c == '-' || (c >= '0' && c <= '9')) need = P36_JS_T_NUM;
        else { st->bad = 1; return false; }
    }
    if (!(mask & need) && !(need == P36_JS_T_NUM && (mask & P36_JS_T_INT))) {
        st->bad = 1;
        return false;
    }
    if (c == 't' || c == 'f' || c == 'n') {
        /* enum/const may restrict which literal may start */
        if (pn && pn->enum_n) {
            bool ok = false;
            for (uint32_t i = 0; i < pn->enum_n; i++) {
                const p36_js_val *v = &st->sch->vals[pn->enum_off + i];
                if ((c == 't' && v->kind == P36_JS_V_TRUE) ||
                    (c == 'f' && v->kind == P36_JS_V_FALSE) ||
                    (c == 'n' && v->kind == P36_JS_V_NULL)) { ok = true; break; }
            }
            if (!ok) { st->bad = 1; return false; }
        }
        f->phase = P36_JS_PH_LIT;
        f->lit_pos = 1;
        f->lit_len = c == 'f' ? 5 : 4;
        return true;
    }
    if (c == '{' || c == '[') {
        if (st->depth >= P36_JS_MAX_DEPTH) { st->bad = 1; return false; }
        p36_js_frame *ch = &st->stack[st->depth++];
        memset(ch, 0, sizeof(*ch));
        ch->node = f->pend_node;
        ch->is_obj = (c == '{');
        ch->phase = c == '{' ? P36_JS_PH_OBJ_FIRST : P36_JS_PH_ARR_FIRST;
        ch->pend_node = pn ? pn->items : P36_JS_NODE_ANY;
        f->phase = P36_JS_PH_CHILD;
        return true;
    }
    if (c == '"') {
        f->phase = P36_JS_PH_STR;
        f->pend_len = 0;
        f->esc_left = 0;
        f->lit_len = 0;
        f->lit_pos = 0;
        f->flags &= (uint8_t)~(P36_JS_F_STR_ESC | P36_JS_F_STR_HIGH | P36_JS_F_STR_UNI);
        f->cand = (pn && pn->enum_n) ? p36_js_bits(pn->enum_n) : 0;
        return true;
    }
    /* number */
    f->phase = P36_JS_PH_NUM;
    f->flags &= (uint8_t)~(P36_JS_F_INT | P36_JS_F_NEG | P36_JS_F_DOT);
    if ((mask & P36_JS_T_INT) && !(mask & P36_JS_T_NUM)) f->flags |= P36_JS_F_INT;
    if (pn && pn->num_flags) {
        f->cand = 0;
        f->pend_len = 0;
        f->lit_len = 0;
        f->lit_pos = 0;
        if (!p36_js_num_byte(f, pn, c)) { st->bad = 1; return false; }
    }
    return true;
}

static inline bool p36_js_array_full(const p36_js_frame *f, const p36_js_node *nd) {
    return nd && f->seen >= nd->items_max;
}

/* An element starts at byte c. The limit was checked at the comma, or here for the first one, so
 * that a comma is never accepted without room for the element after it. */
static inline bool p36_js_begin_element(p36_js_state *st, p36_js_frame *f,
                                        const p36_js_node *nd, unsigned char c) {
    if (p36_js_array_full(f, nd)) { st->bad = 1; return false; }
    if (f->seen < UINT32_MAX) f->seen++;
    return p36_js_begin_value(st, f, c);
}

/* A container closes ('}' or ']'). Required and minItems check, pop, resume the parent. */
static inline bool p36_js_close(p36_js_state *st, p36_js_frame *f, const p36_js_node *nd) {
    if (nd && (f->is_obj ? (f->seen & nd->required_bits) != nd->required_bits
                         : f->seen < nd->items_min)) {
        st->bad = 1;
        return false;
    }
    st->depth--;
    if (st->depth == 0) return true;   /* top-level value closed */
    p36_js_frame *par = &st->stack[st->depth - 1];
    if (par->phase == P36_JS_PH_CHILD)
        par->phase = par->is_obj ? P36_JS_PH_OBJ_AFTER : P36_JS_PH_ARR_AFTER;
    return true;
}

/* A schema that does not tell its type keeps the object of the generic mode. */
static inline bool p36_js_root_array(const p36_js_schema *sch) {
    return sch && sch->typed_root && (sch->nodes[0].type_mask & P36_JS_T_ARR);
}

/* Feed one byte. Returns false (and latches bad) when the byte would break
 * JSON syntax or the schema. */
static inline bool p36_js_feed(p36_js_state *st, unsigned char c) {
    if (st->bad) return false;
    if (c == '[' && st->g.st == P36_JS_START && p36_js_root_array(st->sch)) {
        /* The generic machine starts with an object only. */
        st->g.ws = 0;
        p36_json_begin_value(&st->g, c);
        p36_js_frame *root = &st->stack[0];
        root->is_obj = 0;
        root->phase = P36_JS_PH_ARR_FIRST;
        root->pend_node = st->sch->nodes[0].items;
        return true;
    }
    if (!p36_json_feed(&st->g, c)) { st->bad = 1; return false; }
    for (;;) {
        if (st->depth == 0) return true;   /* closed; the generic machine allows only ws */
        p36_js_frame *f = &st->stack[st->depth - 1];
        const p36_js_node *nd = p36_js_node_at(st->sch, f->node);
        switch (f->phase) {
        case P36_JS_PH_ROOT:
            if (p36_json_ws(c)) return true;
            if (c == '{' && nd && (nd->type_mask & P36_JS_T_OBJ)) { f->phase = P36_JS_PH_OBJ_FIRST; return true; }
            break;
        case P36_JS_PH_OBJ_FIRST:
            if (p36_json_ws(c)) return true;
            if (c == '}') return p36_js_close(st, f, nd);
            if (c == '"' && !p36_js_keys_exhausted(f, nd)) { p36_js_key_start(f, nd); return true; }
            break;
        case P36_JS_PH_OBJ_KEY:
            if (p36_json_ws(c)) return true;
            if (c == '"') { p36_js_key_start(f, nd); return true; }
            break;
        case P36_JS_PH_KEY:
            if (f->esc_left) { p36_js_esc_byte(f, c); return true; }
            if (c == '"') return p36_js_key_end(st, f, nd);
            if (c == '\\') {
                /* A closed key could never end. In an open object an escape
                 * could disguise a declared key until its closing quote. */
                if (f->cand || (nd && nd->additional == 2)) break;
                f->esc_left = 1;
                f->flags |= P36_JS_F_KEY_ESC;
                return true;
            }
            p36_js_key_byte(st, f, nd, c);
            return !st->bad;
        case P36_JS_PH_COLON:
            if (p36_json_ws(c)) return true;
            if (c == ':') { f->phase = P36_JS_PH_VALUE; return true; }
            break;
        case P36_JS_PH_VALUE:
            if (p36_json_ws(c)) return true;
            return p36_js_begin_value(st, f, c);
        case P36_JS_PH_OBJ_AFTER:
            if (p36_json_ws(c)) return true;
            if (c == ',' && !p36_js_keys_exhausted(f, nd)) { f->phase = P36_JS_PH_OBJ_KEY; return true; }
            if (c == '}') return p36_js_close(st, f, nd);
            break;
        case P36_JS_PH_ARR_FIRST:
            if (p36_json_ws(c)) return true;
            if (c == ']') return p36_js_close(st, f, nd);
            return p36_js_begin_element(st, f, nd, c);
        case P36_JS_PH_ARR_VALUE:
            if (p36_json_ws(c)) return true;
            return p36_js_begin_element(st, f, nd, c);
        case P36_JS_PH_ARR_AFTER:
            if (p36_json_ws(c)) return true;
            if (c == ',' && !p36_js_array_full(f, nd)) { f->phase = P36_JS_PH_ARR_VALUE; return true; }
            if (c == ']') return p36_js_close(st, f, nd);
            break;
        case P36_JS_PH_STR: {
            const p36_js_node *pn = p36_js_node_at(st->sch, f->pend_node);
            if (p36_js_counted(pn)) {
                if (p36_js_counted_byte(st, f, pn, c)) return true;
                break;
            }
            if (f->esc_left) { p36_js_esc_byte(f, c); return true; }
            if (c == '"') return p36_js_str_end(st, f);
            if (c == '\\') {
                if (pn && pn->enum_n) break;  /* p36_js_str_end cannot accept an escaped enum */
                f->esc_left = 1;
                f->flags |= P36_JS_F_STR_ESC;
                return true;
            }
            p36_js_str_byte(st, f, c);
            return !st->bad;
        }
        case P36_JS_PH_NUM: {
            const p36_js_node *pn = p36_js_node_at(st->sch, f->pend_node);
            const bool bounds = pn && pn->num_flags;
            const bool digit = (c >= '0' && c <= '9') || c == '+' || c == '-';
            if (digit || c == '.' || c == 'e' || c == 'E') {
                if (!digit && (f->flags & P36_JS_F_INT)) break;   /* integer type: no fraction/exponent */
                if (bounds && !p36_js_num_byte(f, pn, c)) break;
                return true;
            }
            if (bounds && !p36_js_num_fits(f, pn, true)) break;
            /* the number ended before this byte: reprocess it as a separator */
            f->phase = f->is_obj ? P36_JS_PH_OBJ_AFTER : P36_JS_PH_ARR_AFTER;
            continue;
        }
        case P36_JS_PH_LIT:
            if (++f->lit_pos >= f->lit_len)
                f->phase = f->is_obj ? P36_JS_PH_OBJ_AFTER : P36_JS_PH_ARR_AFTER;
            return true;
        case P36_JS_PH_CHILD:
            break;   /* unreachable: the child frame sits on top */
        }
        st->bad = 1;
        return false;
    }
}

/* Feed a byte string into a COPY of st; true when every byte keeps the prefix
 * valid against the schema. */
static inline bool p36_js_try(const p36_js_state *st, const char *s, size_t n, p36_js_state *out) {
    p36_js_state t = *st;
    if (n == 0) return false;               /* an empty piece makes no progress */
    for (size_t i = 0; i < n; i++)
        if (!p36_js_feed(&t, (unsigned char)s[i])) return false;
    if (out) *out = t;
    return true;
}

/* Constrained pick, mirroring p36_json_pick: keep the sampler's `preferred`
 * token when its text keeps the schema prefix valid, else the best-by-logit
 * valid token among the top 64, then the whole vocabulary, else `eos`.
 * *how: 0 = preferred, 1 = top64, 2 = full scan, 3 = eos. */
static inline bool p36_js_token_ok(const p36_js_state *st, p36_json_text_fn fn, void *ctx,
                                   int token, p36_js_state *out) {
    size_t n = 0;
    char *t = fn(ctx, token, &n);
    if (!t) return false;
    const bool ok = p36_js_try(st, t, n, out);
    free(t);
    return ok;
}

static inline int p36_js_pick(const float *logits, uint32_t n_vocab, int preferred,
                              const p36_js_state *st, p36_json_text_fn fn, void *ctx,
                              int eos, p36_js_state *next, int *how) {
    int dummy;
    if (!how) how = &dummy;
    if (preferred >= 0 && (uint32_t)preferred < n_vocab &&
        p36_js_token_ok(st, fn, ctx, preferred, next)) {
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
        if (p36_js_token_ok(st, fn, ctx, ids[i], next)) { *how = 1; return ids[i]; }
    }
    int best = -1;
    float best_v = 0.0f;
    for (uint32_t i = 0; i < n_vocab; i++) {
        const float v = logits[i];
        if (v != v) continue;
        if (best >= 0 && v <= best_v) continue;
        if (p36_js_token_ok(st, fn, ctx, (int)i, NULL)) { best = (int)i; best_v = v; }
    }
    if (best >= 0) {
        p36_js_token_ok(st, fn, ctx, best, next);
        *how = 2;
        return best;
    }
    *how = 3;
    return eos;
}

/* ------------------------------------------------------------------ */
/* Compact per-draft-step rollback snapshots, paired with              */
/* p36_session_rewind (see the contract in the header comment)         */
/* ------------------------------------------------------------------ */

#define P36_JS_SNAP_TAG 0x4A534E31u   /* "JSN1" */

typedef struct {
    p36_js_state fsm;    /* the whole constraint state (fixed size, ~600 bytes) */
    int32_t pos;         /* session token position (p36_session_pos) this state pairs with */
    uint32_t tag;        /* P36_JS_SNAP_TAG when the snapshot is valid */
} p36_js_snapshot;

static inline void p36_js_snapshot_take(p36_js_snapshot *snap, const p36_js_state *st, int pos) {
    snap->fsm = *st;
    snap->pos = pos;
    snap->tag = P36_JS_SNAP_TAG;
}

static inline bool p36_js_snapshot_restore(p36_js_state *st, const p36_js_snapshot *snap) {
    if (snap->tag != P36_JS_SNAP_TAG) return false;
    *st = snap->fsm;
    return true;
}

#endif
