/* Unit tests for src/p36_ramkv.h (CPU-only, zero GPU/engine deps). */
#define _POSIX_C_SOURCE 200809L
#include "../src/p36_ramkv.h"

#include <stdio.h>
#include <string.h>

static int g_fails, g_total;

#define CHECK(cond, msg) do { \
    g_total++; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        g_fails++; \
    } \
} while (0)

#define MIB (1024ULL * 1024ULL)

static const char *IDENT_A = "0123456789abcdef0123456789abcdef01234567";
static const char *IDENT_B = "fedcba9876543210fedcba9876543210fedcba98";

static void test_hash(void) {
    int32_t a[4] = {10, 20, 30, 40};
    int32_t b[4] = {10, 20, 30, 41};
    int32_t c[4] = {40, 30, 20, 10};
    int32_t d[3] = {10, 20, 30};

    CHECK(p36_ramkv_hash_tokens(a, 4) == p36_ramkv_hash_tokens(a, 4), "hash deterministic");
    CHECK(p36_ramkv_hash_tokens(a, 4) != p36_ramkv_hash_tokens(b, 4), "hash sees last token");
    CHECK(p36_ramkv_hash_tokens(a, 4) != p36_ramkv_hash_tokens(c, 4), "hash sees token order");
    CHECK(p36_ramkv_hash_tokens(a, 4) != p36_ramkv_hash_tokens(d, 3), "hash sees length");
    CHECK(p36_ramkv_hash_tokens(a, 0) != p36_ramkv_hash_tokens(a, 4), "empty vs non-empty");
    CHECK(p36_ramkv_hash_tokens(NULL, 0) == p36_ramkv_hash_tokens(a, 0), "NULL with n=0 allowed");
}

static void test_key_mismatch(void) {
    int32_t toks[3] = {7, 8, 9};
    p36_ramkv_key k1, k2;
    p36_ramkv_key_init(&k1, IDENT_A, 4, 2, 3, 1024, toks, 3);
    p36_ramkv_key_init(&k2, IDENT_A, 4, 2, 3, 1024, toks, 3);
    CHECK(p36_ramkv_key_equal(&k1, &k2), "identical keys equal");
    CHECK(p36_ramkv_key_mismatch(&k1, &k2) == P36_RAMKV_MATCH, "identical keys match");
    CHECK(k1.n_tokens == 3 && k1.token_hash == p36_ramkv_hash_tokens(toks, 3), "key fields filled");
    CHECK(strlen(k1.model_ident) == 40, "ident copied");

    p36_ramkv_key_init(&k2, IDENT_B, 4, 2, 3, 1024, toks, 3);
    CHECK(p36_ramkv_key_mismatch(&k1, &k2) == P36_RAMKV_MISMATCH_MODEL, "model mismatch");

    p36_ramkv_key_init(&k2, IDENT_A, 8, 2, 3, 1024, toks, 3);
    CHECK(p36_ramkv_key_mismatch(&k1, &k2) == P36_RAMKV_MISMATCH_QUANT, "quant mismatch");

    p36_ramkv_key_init(&k2, IDENT_A, 4, 5, 3, 1024, toks, 3);
    CHECK(p36_ramkv_key_mismatch(&k1, &k2) == P36_RAMKV_MISMATCH_KV_TYPE, "cache_type_k mismatch");
    p36_ramkv_key_init(&k2, IDENT_A, 4, 2, 6, 1024, toks, 3);
    CHECK(p36_ramkv_key_mismatch(&k1, &k2) == P36_RAMKV_MISMATCH_KV_TYPE, "cache_type_v mismatch");
    p36_ramkv_key_init(&k2, IDENT_A, 4, 2, 3, 512, toks, 3);
    CHECK(p36_ramkv_key_mismatch(&k1, &k2) == P36_RAMKV_MISMATCH_KV_TYPE, "prefill chunk mismatch");

    int32_t other[3] = {7, 8, 10};
    p36_ramkv_key_init(&k2, IDENT_A, 4, 2, 3, 1024, other, 3);
    CHECK(p36_ramkv_key_mismatch(&k1, &k2) == P36_RAMKV_MISMATCH_PREFIX, "prefix token mismatch");
    p36_ramkv_key_init(&k2, IDENT_A, 4, 2, 3, 1024, toks, 2);
    CHECK(p36_ramkv_key_mismatch(&k1, &k2) == P36_RAMKV_MISMATCH_PREFIX, "prefix length mismatch");

    /* Rejection order: model wins over quant wins over kv wins over prefix. */
    p36_ramkv_key_init(&k2, IDENT_B, 8, 5, 6, 512, other, 2);
    CHECK(p36_ramkv_key_mismatch(&k1, &k2) == P36_RAMKV_MISMATCH_MODEL, "model checked first");

    /* Over-long ident is truncated, never overflows. */
    char long_ident[128];
    memset(long_ident, 'x', sizeof(long_ident) - 1);
    long_ident[sizeof(long_ident) - 1] = '\0';
    p36_ramkv_key_init(&k2, long_ident, 4, 2, 3, 1024, toks, 3);
    CHECK(strlen(k2.model_ident) == P36_RAMKV_IDENT_CAP - 1, "long ident truncated");

    CHECK(p36_ramkv_match_name(P36_RAMKV_MISMATCH_MODEL) != NULL, "match name model");
    CHECK(p36_ramkv_match_name(P36_RAMKV_NO_ENTRY) != NULL, "match name no-entry");
    CHECK(p36_ramkv_store_result_name(P36_RAMKV_STORE_BUDGET) != NULL, "store name budget");
}

static uint8_t *make_payload(uint64_t bytes, uint8_t seed) {
    uint8_t *p = (uint8_t *)malloc((size_t)bytes);
    if (!p) return NULL;
    for (uint64_t i = 0; i < bytes; i++) p[i] = (uint8_t)(seed + i);
    return p;
}

static void test_pool_put_find(void) {
    int32_t prefix[4] = {100, 101, 102, 103};
    int32_t prompt[6] = {100, 101, 102, 103, 104, 105};
    int32_t other_prompt[6] = {100, 101, 102, 999, 104, 105};

    p36_ramkv_pool pool;
    p36_ramkv_pool_init(&pool, 16 * MIB);
    CHECK(pool.budget_bytes == 16 * MIB && pool.len == 0 && pool.used_bytes == 0, "init state");

    /* Empty pool: clean miss with NO_ENTRY. */
    p36_ramkv_match why = P36_RAMKV_MATCH;
    CHECK(p36_ramkv_pool_find(&pool, IDENT_A, 4, 2, 3, 1024, prompt, 6, &why) == -1,
          "empty pool misses");
    CHECK(why == P36_RAMKV_NO_ENTRY, "empty pool reports no-entry");

    /* Invalid puts are refused and keep ownership with the caller. */
    p36_ramkv_key key;
    p36_ramkv_key_init(&key, IDENT_A, 4, 2, 3, 1024, prefix, 4);
    uint8_t *pay = make_payload(1024, 1);
    CHECK(p36_ramkv_pool_put(&pool, NULL, prefix, pay, 1024) == P36_RAMKV_STORE_INVALID, "NULL key refused");
    CHECK(p36_ramkv_pool_put(&pool, &key, prefix, NULL, 1024) == P36_RAMKV_STORE_INVALID, "NULL payload refused");
    CHECK(p36_ramkv_pool_put(&pool, &key, prefix, pay, 0) == P36_RAMKV_STORE_INVALID, "empty payload refused");
    CHECK(p36_ramkv_pool_put(&pool, &key, NULL, pay, 1024) == P36_RAMKV_STORE_INVALID, "NULL tokens refused");
    free(pay);
    CHECK(pool.len == 0 && pool.rejects == 4, "invalid puts counted, nothing stored");

    /* Happy path: store, then find with a longer prompt that starts with the prefix. */
    pay = make_payload(1024, 2);
    CHECK(p36_ramkv_pool_put(&pool, &key, prefix, pay, 1024) == P36_RAMKV_STORE_OK, "store ok");
    CHECK(pool.len == 1 && pool.stores == 1, "store counted");
    CHECK(pool.used_bytes == 1024 + 4 * sizeof(int32_t), "used bytes = payload + tokens");
    CHECK(pool.entry[0].payload == pay, "pool took ownership of the payload");
    CHECK(pool.entry[0].pinned, "entry pinned");
    CHECK(pool.entry[0].tokens != prefix &&
          memcmp(pool.entry[0].tokens, prefix, sizeof(prefix)) == 0, "tokens copied");

    why = P36_RAMKV_NO_ENTRY;
    int idx = p36_ramkv_pool_find(&pool, IDENT_A, 4, 2, 3, 1024, prompt, 6, &why);
    CHECK(idx == 0, "find hit on exact prefix");
    CHECK(why == P36_RAMKV_MATCH, "hit reports match");
    CHECK(pool.hits == 1 && pool.lookups == 2 && pool.entry[0].hits == 1, "hit counters");

    /* Exact-length prompt also hits. */
    CHECK(p36_ramkv_pool_find(&pool, IDENT_A, 4, 2, 3, 1024, prefix, 4, NULL) == 0,
          "exact-length prompt hits");

    /* Mismatch rejection, one component at a time. */
    CHECK(p36_ramkv_pool_find(&pool, IDENT_B, 4, 2, 3, 1024, prompt, 6, &why) == -1 &&
          why == P36_RAMKV_MISMATCH_MODEL, "model mismatch rejected");
    CHECK(p36_ramkv_pool_find(&pool, IDENT_A, 8, 2, 3, 1024, prompt, 6, &why) == -1 &&
          why == P36_RAMKV_MISMATCH_QUANT, "quant mismatch rejected");
    CHECK(p36_ramkv_pool_find(&pool, IDENT_A, 4, 9, 3, 1024, prompt, 6, &why) == -1 &&
          why == P36_RAMKV_MISMATCH_KV_TYPE, "kv type mismatch rejected");
    CHECK(p36_ramkv_pool_find(&pool, IDENT_A, 4, 2, 3, 512, prompt, 6, &why) == -1 &&
          why == P36_RAMKV_MISMATCH_KV_TYPE, "chunk mismatch rejected");
    CHECK(p36_ramkv_pool_find(&pool, IDENT_A, 4, 2, 3, 1024, other_prompt, 6, &why) == -1 &&
          why == P36_RAMKV_MISMATCH_PREFIX, "prefix tokens mismatch rejected");
    CHECK(p36_ramkv_pool_find(&pool, IDENT_A, 4, 2, 3, 1024, prompt, 3, &why) == -1 &&
          why == P36_RAMKV_MISMATCH_PREFIX, "prompt shorter than snapshot rejected");
    CHECK(p36_ramkv_pool_find(&pool, IDENT_A, 4, 2, 3, 1024, NULL, 6, &why) == -1,
          "NULL prompt rejected");
    CHECK(pool.hits == 2, "rejections are not hits");

    /* Hash-collision guard: force the stored hash to match a different token
     * sequence; the exact token-ID verification must still refuse the load. */
    {
        int32_t evil[4] = {100, 101, 102, 777};
        pool.entry[0].key.token_hash = p36_ramkv_hash_tokens(evil, 4);
        CHECK(p36_ramkv_pool_find(&pool, IDENT_A, 4, 2, 3, 1024, evil, 4, &why) == -1 &&
              why == P36_RAMKV_MISMATCH_PREFIX, "hash collision refused by exact token check");
        pool.entry[0].key.token_hash = p36_ramkv_hash_tokens(prefix, 4);
        CHECK(p36_ramkv_pool_find(&pool, IDENT_A, 4, 2, 3, 1024, prompt, 6, NULL) == 0,
              "restored hash hits again");
    }

    /* Duplicate key refused; caller keeps ownership. */
    pay = make_payload(2048, 3);
    CHECK(p36_ramkv_pool_put(&pool, &key, prefix, pay, 2048) == P36_RAMKV_STORE_DUPLICATE,
          "duplicate key refused");
    free(pay);
    CHECK(pool.len == 1 && pool.used_bytes == 1024 + 4 * sizeof(int32_t), "duplicate changed nothing");

    /* Fill up to P36_RAMKV_MAX_SNAPSHOTS (8), then verify LRU eviction on the 9th store. */
    int32_t prefix2[2] = {200, 201};
    p36_ramkv_key key2;
    p36_ramkv_key_init(&key2, IDENT_A, 4, 2, 3, 1024, prefix2, 2);
    pay = make_payload(4096, 4);
    CHECK(p36_ramkv_pool_put(&pool, &key2, prefix2, pay, 4096) == P36_RAMKV_STORE_OK, "second store ok");
    for (int extra = 3; extra <= P36_RAMKV_MAX_SNAPSHOTS; extra++) {
        int32_t px[2] = {100 * extra, 100 * extra + 1};
        p36_ramkv_key ek;
        p36_ramkv_key_init(&ek, IDENT_A, 4, 2, 3, 1024, px, 2);
        pay = make_payload(1024, (uint8_t)extra);
        CHECK(p36_ramkv_pool_put(&pool, &ek, px, pay, 1024) == P36_RAMKV_STORE_OK, "snapshot within 8-slot cap ok");
    }
    CHECK(pool.len == P36_RAMKV_MAX_SNAPSHOTS, "eight snapshots stored");

    /* Touch entry 0 so entry 1 (prefix2) is the least-recently-used victim when a 9th snapshot arrives. */
    CHECK(p36_ramkv_pool_find(&pool, IDENT_A, 4, 2, 3, 1024, prompt, 6, NULL) == 0,
          "touch first snapshot before LRU eviction");
    int32_t prefix9[2] = {900, 901};
    p36_ramkv_key key9;
    p36_ramkv_key_init(&key9, IDENT_A, 4, 2, 3, 1024, prefix9, 2);
    pay = make_payload(2048, 9);
    CHECK(p36_ramkv_pool_put(&pool, &key9, prefix9, pay, 2048) == P36_RAMKV_STORE_OK,
          "ninth snapshot evicts LRU");
    CHECK(pool.len == P36_RAMKV_MAX_SNAPSHOTS, "pool remains at cap after LRU eviction");

    int32_t prompt2[3] = {200, 201, 202};
    CHECK(p36_ramkv_pool_find(&pool, IDENT_A, 4, 2, 3, 1024, prompt2, 3, &why) == -1 &&
          why == P36_RAMKV_MISMATCH_PREFIX, "LRU victim (prefix2) was evicted");
    CHECK(p36_ramkv_pool_find(&pool, IDENT_A, 4, 2, 3, 1024, prompt, 6, NULL) >= 0,
          "recently used first snapshot retained");
    int32_t prompt9[3] = {900, 901, 902};
    CHECK(p36_ramkv_pool_find(&pool, IDENT_A, 4, 2, 3, 1024, prompt9, 3, NULL) >= 0,
          "newly inserted ninth snapshot findable");

    /* Budget rejection and budget-driven LRU eviction on a small pool (budget 4096, prefix tokens cost 16). */
    p36_ramkv_pool small;
    p36_ramkv_pool_init(&small, 4096);
    pay = make_payload(4096, 6);
    CHECK(p36_ramkv_pool_put(&small, &key, prefix, pay, 4096) == P36_RAMKV_STORE_BUDGET,
          "payload alone over budget refused");
    free(pay);
    pay = make_payload(4090, 7);
    CHECK(p36_ramkv_pool_put(&small, &key, prefix, pay, 4090) == P36_RAMKV_STORE_BUDGET,
          "payload + tokens over budget refused");
    free(pay);
    CHECK(small.len == 0 && small.used_bytes == 0, "refused puts stored nothing");
    pay = make_payload(4096 - 4 * sizeof(int32_t), 8);
    CHECK(p36_ramkv_pool_put(&small, &key, prefix, pay, 4096 - 4 * sizeof(int32_t)) == P36_RAMKV_STORE_OK,
          "exact fit accepted");
    CHECK(small.used_bytes == 4096, "exact fit accounting");
    /* A second snapshot that fits within total budget evicts the first to respect budget_bytes. */
    pay = make_payload(64, 9);
    CHECK(p36_ramkv_pool_put(&small, &key2, prefix2, pay, 64) == P36_RAMKV_STORE_OK,
          "budget-bounded store evicts LRU snapshot");
    CHECK(small.len == 1 && small.used_bytes == 64 + 2 * sizeof(int32_t), "evicted budget accounting");
    p36_ramkv_pool_free(&small);
    CHECK(small.budget_bytes == 0 && small.len == 0 && small.used_bytes == 0, "free resets pool");

    /* Longest matching prefix wins when multiple prefix depths coexist, and remove() drops stale entries. */
    {
        p36_ramkv_pool lp;
        p36_ramkv_pool_init(&lp, 16 * MIB);
        const int32_t long_prompt[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
        p36_ramkv_key k3, k6;
        p36_ramkv_key_init(&k3, IDENT_A, 4, 2, 3, 1024, long_prompt, 3);
        p36_ramkv_key_init(&k6, IDENT_A, 4, 2, 3, 1024, long_prompt, 6);
        uint8_t *p3 = (uint8_t *)malloc(128);
        uint8_t *p6 = (uint8_t *)malloc(256);
        CHECK(p36_ramkv_pool_put(&lp, &k3, long_prompt, p3, 128) == P36_RAMKV_STORE_OK, "put short prefix");
        CHECK(p36_ramkv_pool_put(&lp, &k6, long_prompt, p6, 256) == P36_RAMKV_STORE_OK, "put longer prefix");
        int best = p36_ramkv_pool_find(&lp, IDENT_A, 4, 2, 3, 1024, long_prompt, 8, &why);
        CHECK(best >= 0 && lp.entry[best].key.n_tokens == 6, "longest matching prefix wins");
        p36_ramkv_pool_remove(&lp, best);
        CHECK(lp.len == 1 && lp.used_bytes == 128 + 3 * sizeof(int32_t), "remove updates len and used_bytes");
        int next = p36_ramkv_pool_find(&lp, IDENT_A, 4, 2, 3, 1024, long_prompt, 8, &why);
        CHECK(next >= 0 && lp.entry[next].key.n_tokens == 3, "fallback to remaining shorter prefix after remove");
        p36_ramkv_pool_free(&lp);
    }

    /* Clear keeps the budget but drops the snapshots (model swap). */
    p36_ramkv_pool_clear(&pool);
    CHECK(pool.budget_bytes == 16 * MIB && pool.len == 0 && pool.used_bytes == 0, "clear keeps budget");
    CHECK(p36_ramkv_pool_find(&pool, IDENT_A, 4, 2, 3, 1024, prompt, 6, &why) == -1 &&
          why == P36_RAMKV_NO_ENTRY, "cleared pool misses");
    p36_ramkv_pool_free(&pool);
}

int main(void) {
    test_hash();
    test_key_mismatch();
    test_pool_put_find();
    if (g_fails) {
        fprintf(stderr, "test_ramkv: %d/%d check(s) failed\n", g_fails, g_total);
        return 1;
    }
    printf("test_ramkv: %d/%d checks ok\n", g_total, g_total);
    return 0;
}
