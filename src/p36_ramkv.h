/* p36_ramkv.h - RAM pool of immutable pinned prefix-KV snapshots ("RAM KV pool").
 *
 * Header-only with zero GPU or engine-link dependencies so both p36-server and
 * standalone CPU unit tests (tests/test_ramkv.c) share one copy.
 *
 * The pool holds up to P36_RAMKV_MAX_SNAPSHOTS snapshots of a session
 * payload captured after prefilling a shared prefix (typically the
 * system+tools turn).  A snapshot is keyed on
 *   model fingerprint + quant bits + KV cache types + prefill chunk
 *   + prefix token count + prefix token-ID hash,
 * so a snapshot captured under one model/quant/KV configuration can never be
 * loaded into a session running another.  Lookup additionally verifies the
 * exact prefix token IDs (the hash only picks the candidate), which makes a
 * hash collision harmless.
 *
 * When a new store reaches P36_RAMKV_MAX_SNAPSHOTS or exceeds budget_bytes,
 * the least-recently-used snapshot is evicted (while single entries larger than
 * budget_bytes still return P36_RAMKV_STORE_BUDGET).  The pool bytes are
 * accounted in src/p36_memguard.h's plan (p36_mem_plan_input.ram_kv_pool_bytes)
 * so the memory guard and --ctx auto stay honest.
 *
 * Concurrency: the pool itself is not thread-safe; p36-server guards every
 * access with inference_mu + kv_mu, the same locks that protect the disk KV
 * cache. */
#ifndef P36_RAMKV_H
#define P36_RAMKV_H

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define P36_RAMKV_MAX_SNAPSHOTS 8
#define P36_RAMKV_KEY_VERSION "p36-ramkv-v1"
#define P36_RAMKV_IDENT_CAP 41

typedef struct {
    char model_ident[P36_RAMKV_IDENT_CAP]; /* model/tokenizer content fingerprint (hex) */
    uint32_t quant_bits;                   /* routed quant bits of the capturing engine */
    uint32_t cache_type_k;                 /* p36_kv_cache_type of the capturing engine */
    uint32_t cache_type_v;
    uint32_t prefill_chunk;                /* SealKV ring / prefill schedule identity */
    uint32_t n_tokens;                     /* prefix length in tokens */
    uint64_t token_hash;                   /* p36_ramkv_hash_tokens(prefix) */
} p36_ramkv_key;

typedef enum {
    P36_RAMKV_MATCH = 0,
    P36_RAMKV_MISMATCH_MODEL = 1,   /* different model fingerprint */
    P36_RAMKV_MISMATCH_QUANT = 2,   /* different quant bits */
    P36_RAMKV_MISMATCH_KV_TYPE = 3, /* different KV cache type or prefill chunk */
    P36_RAMKV_MISMATCH_PREFIX = 4,  /* same model/KV config, different prefix tokens */
    P36_RAMKV_NO_ENTRY = 5,         /* the pool holds no snapshot at all */
} p36_ramkv_match;

typedef enum {
    P36_RAMKV_STORE_OK = 0,
    P36_RAMKV_STORE_INVALID = 1,   /* bad arguments */
    P36_RAMKV_STORE_DUPLICATE = 2, /* an identical key is already pinned */
    P36_RAMKV_STORE_FULL = 3,      /* every snapshot slot is pinned (immutable) */
    P36_RAMKV_STORE_BUDGET = 4,    /* the snapshot would exceed the pool budget */
} p36_ramkv_store_result;

typedef struct {
    p36_ramkv_key key;
    int32_t *tokens;        /* exact prefix token IDs (lookup verification) */
    uint8_t *payload;       /* pinned session payload bytes (owned) */
    uint64_t payload_bytes;
    uint64_t total_bytes;   /* payload + token IDs, charged against the budget */
    uint64_t hits;
    uint64_t last_used;
    bool pinned;
} p36_ramkv_entry;

typedef struct {
    uint64_t budget_bytes;
    uint64_t used_bytes;
    p36_ramkv_entry entry[P36_RAMKV_MAX_SNAPSHOTS];
    int len;
    uint64_t lookups;
    uint64_t hits;
    uint64_t stores;
    uint64_t rejects;
    uint64_t lru_clock;
} p36_ramkv_pool;

/* FNV-1a 64 over the prefix token IDs (little-endian u32 each), seeded with
 * the key version so a key-format change re-keys every snapshot.  The hash
 * only picks a candidate; lookups always verify the exact token IDs. */
static inline uint64_t p36_ramkv_hash_tokens(const int32_t *tokens, uint32_t n) {
    uint64_t h = 1469598103934665603ULL;
    const char *ver = P36_RAMKV_KEY_VERSION;
    while (*ver) {
        h ^= (uint8_t)*ver++;
        h *= 1099511628211ULL;
    }
    for (uint32_t i = 0; i < n; i++) {
        uint32_t t = (uint32_t)tokens[i];
        for (int b = 0; b < 4; b++) {
            h ^= (uint8_t)(t >> (8 * b));
            h *= 1099511628211ULL;
        }
    }
    h ^= (uint64_t)n;
    h *= 1099511628211ULL;
    return h;
}

static inline void p36_ramkv_key_init(p36_ramkv_key *k, const char *model_ident,
                                      uint32_t quant_bits, uint32_t cache_type_k,
                                      uint32_t cache_type_v, uint32_t prefill_chunk,
                                      const int32_t *tokens, uint32_t n_tokens) {
    if (!k) return;
    memset(k, 0, sizeof(*k));
    if (model_ident) {
        size_t n = strlen(model_ident);
        if (n > P36_RAMKV_IDENT_CAP - 1) n = P36_RAMKV_IDENT_CAP - 1;
        memcpy(k->model_ident, model_ident, n);
        k->model_ident[n] = '\0';
    }
    k->quant_bits = quant_bits;
    k->cache_type_k = cache_type_k;
    k->cache_type_v = cache_type_v;
    k->prefill_chunk = prefill_chunk;
    k->n_tokens = n_tokens;
    k->token_hash = p36_ramkv_hash_tokens(tokens, n_tokens);
}

/* First differing key component, in rejection order. */
static inline p36_ramkv_match p36_ramkv_key_mismatch(const p36_ramkv_key *a,
                                                      const p36_ramkv_key *b) {
    if (!a || !b) return P36_RAMKV_MISMATCH_MODEL;
    if (strcmp(a->model_ident, b->model_ident) != 0) return P36_RAMKV_MISMATCH_MODEL;
    if (a->quant_bits != b->quant_bits) return P36_RAMKV_MISMATCH_QUANT;
    if (a->cache_type_k != b->cache_type_k || a->cache_type_v != b->cache_type_v ||
        a->prefill_chunk != b->prefill_chunk)
        return P36_RAMKV_MISMATCH_KV_TYPE;
    if (a->n_tokens != b->n_tokens || a->token_hash != b->token_hash)
        return P36_RAMKV_MISMATCH_PREFIX;
    return P36_RAMKV_MATCH;
}

static inline bool p36_ramkv_key_equal(const p36_ramkv_key *a, const p36_ramkv_key *b) {
    return p36_ramkv_key_mismatch(a, b) == P36_RAMKV_MATCH;
}

static inline const char *p36_ramkv_match_name(p36_ramkv_match m) {
    switch (m) {
    case P36_RAMKV_MATCH: return "match";
    case P36_RAMKV_MISMATCH_MODEL: return "model-mismatch";
    case P36_RAMKV_MISMATCH_QUANT: return "quant-mismatch";
    case P36_RAMKV_MISMATCH_KV_TYPE: return "kv-type-mismatch";
    case P36_RAMKV_MISMATCH_PREFIX: return "prefix-mismatch";
    default: return "no-entry";
    }
}

static inline const char *p36_ramkv_store_result_name(p36_ramkv_store_result r) {
    switch (r) {
    case P36_RAMKV_STORE_OK: return "stored";
    case P36_RAMKV_STORE_INVALID: return "invalid";
    case P36_RAMKV_STORE_DUPLICATE: return "duplicate";
    case P36_RAMKV_STORE_FULL: return "pool-full";
    case P36_RAMKV_STORE_BUDGET: return "over-budget";
    default: return "unknown";
    }
}

static inline void p36_ramkv_pool_init(p36_ramkv_pool *p, uint64_t budget_bytes) {
    if (!p) return;
    memset(p, 0, sizeof(*p));
    p->budget_bytes = budget_bytes;
}

/* Drop every snapshot but keep the budget (model swap: keys no longer apply). */
static inline void p36_ramkv_pool_clear(p36_ramkv_pool *p) {
    if (!p) return;
    for (int i = 0; i < p->len; i++) {
        free(p->entry[i].tokens);
        free(p->entry[i].payload);
    }
    memset(p->entry, 0, sizeof(p->entry));
    p->len = 0;
    p->used_bytes = 0;
}

static inline void p36_ramkv_pool_free(p36_ramkv_pool *p) {
    if (!p) return;
    p36_ramkv_pool_clear(p);
    p->budget_bytes = 0;
}

/* Find the snapshot whose model/quant/KV components match the current engine
 * and whose exact prefix token IDs are a prefix of `prompt`.  Returns the
 * entry index (>= 0) or -1; on -1 `mismatch_out` (when given) receives the
 * closest rejection reason for logging. */
static inline int p36_ramkv_pool_find(p36_ramkv_pool *p, const char *model_ident,
                                      uint32_t quant_bits, uint32_t cache_type_k,
                                      uint32_t cache_type_v, uint32_t prefill_chunk,
                                      const int32_t *prompt, uint32_t prompt_len,
                                      p36_ramkv_match *mismatch_out) {
    if (mismatch_out) *mismatch_out = P36_RAMKV_NO_ENTRY;
    if (!p || !prompt || prompt_len == 0) return -1;
    p->lookups++;
    if (p->len == 0) return -1;
    /* Closest rejection seen: a component mismatch of the first entry, unless
     * some entry matched every model/quant/KV component and only the prefix
     * differed (that is the interesting case for the log). */
    p36_ramkv_match best = P36_RAMKV_NO_ENTRY;
    bool saw_prefix_mismatch = false;
    int best_idx = -1;
    uint32_t best_toks = 0u;
    for (int i = 0; i < p->len; i++) {
        p36_ramkv_entry *e = &p->entry[i];
        p36_ramkv_match cm = P36_RAMKV_MATCH;
        if (!model_ident || strcmp(e->key.model_ident, model_ident) != 0) {
            cm = P36_RAMKV_MISMATCH_MODEL;
        } else if (e->key.quant_bits != quant_bits) {
            cm = P36_RAMKV_MISMATCH_QUANT;
        } else if (e->key.cache_type_k != cache_type_k ||
                   e->key.cache_type_v != cache_type_v ||
                   e->key.prefill_chunk != prefill_chunk) {
            cm = P36_RAMKV_MISMATCH_KV_TYPE;
        }
        if (cm != P36_RAMKV_MATCH) {
            if (best == P36_RAMKV_NO_ENTRY) best = cm;
            continue;
        }
        /* Model/quant/KV components all match: the prefix decides. */
        if (e->key.n_tokens > prompt_len ||
            p36_ramkv_hash_tokens(prompt, e->key.n_tokens) != e->key.token_hash ||
            !e->tokens ||
            memcmp(e->tokens, prompt, (size_t)e->key.n_tokens * sizeof(int32_t)) != 0) {
            /* The exact token-ID verification backs the hash, so a collision
             * can never load the wrong state. */
            saw_prefix_mismatch = true;
            continue;
        }
        if (best_idx < 0 || e->key.n_tokens > best_toks) {
            best_idx = i;
            best_toks = e->key.n_tokens;
        }
    }
    if (best_idx >= 0) {
        p36_ramkv_entry *e = &p->entry[best_idx];
        p->hits++;
        e->hits++;
        e->last_used = ++p->lru_clock;
        if (mismatch_out) *mismatch_out = P36_RAMKV_MATCH;
        return best_idx;
    }
    if (mismatch_out) *mismatch_out = saw_prefix_mismatch ? P36_RAMKV_MISMATCH_PREFIX : best;
    return -1;
}

/* Remove entry `idx` from the pool (e.g. when a distributed worker evicted its paired RAM record). */
static inline void p36_ramkv_pool_remove(p36_ramkv_pool *p, int idx) {
    if (!p || idx < 0 || idx >= p->len) return;
    p36_ramkv_entry *e = &p->entry[idx];
    if (p->used_bytes >= e->total_bytes) p->used_bytes -= e->total_bytes;
    else p->used_bytes = 0;
    free(e->tokens);
    free(e->payload);
    for (int i = idx + 1; i < p->len; i++) p->entry[i - 1] = p->entry[i];
    p->len--;
    memset(&p->entry[p->len], 0, sizeof(p->entry[p->len]));
}

/* Store a snapshot.  On P36_RAMKV_STORE_OK the pool takes ownership of
 * `payload` (and copies the token IDs); on any rejection the caller keeps
 * ownership of `payload`.  When the pool is at capacity or budget, existing
 * entries are evicted least-recently-used first. */
static inline p36_ramkv_store_result p36_ramkv_pool_put(p36_ramkv_pool *p,
                                                         const p36_ramkv_key *key,
                                                         const int32_t *tokens,
                                                         uint8_t *payload,
                                                         uint64_t payload_bytes) {
    if (!p) return P36_RAMKV_STORE_INVALID;
    if (!key || !payload || payload_bytes == 0 || key->n_tokens == 0 || !tokens) {
        p->rejects++;
        return P36_RAMKV_STORE_INVALID;
    }
    for (int i = 0; i < p->len; i++) {
        if (p36_ramkv_key_equal(&p->entry[i].key, key)) {
            p->entry[i].last_used = ++p->lru_clock;
            p->rejects++;
            return P36_RAMKV_STORE_DUPLICATE;
        }
    }
    const uint64_t total = payload_bytes + (uint64_t)key->n_tokens * sizeof(int32_t);
    if (total > p->budget_bytes) {
        p->rejects++;
        return P36_RAMKV_STORE_BUDGET;
    }
    int32_t *tok_copy = (int32_t *)malloc((size_t)key->n_tokens * sizeof(int32_t));
    if (!tok_copy) {
        p->rejects++;
        return P36_RAMKV_STORE_INVALID;
    }
    memcpy(tok_copy, tokens, (size_t)key->n_tokens * sizeof(int32_t));
    while (p->len >= P36_RAMKV_MAX_SNAPSHOTS || p->used_bytes + total > p->budget_bytes) {
        if (p->len <= 0) {
            free(tok_copy);
            p->rejects++;
            return P36_RAMKV_STORE_BUDGET;
        }
        int victim = 0;
        for (int i = 1; i < p->len; i++) {
            if (p->entry[i].last_used < p->entry[victim].last_used) victim = i;
        }
        p->used_bytes -= p->entry[victim].total_bytes;
        free(p->entry[victim].tokens);
        free(p->entry[victim].payload);
        if (victim < p->len - 1) {
            memmove(&p->entry[victim], &p->entry[victim + 1],
                    (size_t)(p->len - 1 - victim) * sizeof(p->entry[0]));
        }
        p->len--;
        memset(&p->entry[p->len], 0, sizeof(p->entry[0]));
    }
    p36_ramkv_entry *e = &p->entry[p->len++];
    memset(e, 0, sizeof(*e));
    e->key = *key;
    e->tokens = tok_copy;
    e->payload = payload;   /* ownership transferred */
    e->payload_bytes = payload_bytes;
    e->total_bytes = total;
    e->last_used = ++p->lru_clock;
    e->pinned = true;
    p->used_bytes += total;
    p->stores++;
    return P36_RAMKV_STORE_OK;
}

#endif /* P36_RAMKV_H */
