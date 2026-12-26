/* Unit & concurrency tests for async double-buffered vision layer streaming.
 * Pure host/pthread tests: no model, no GPU; also run under ASan and TSan. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "../src/p36_vision_stream.h"

static int fails, total;
#define CHECK(c, msg) do { total++; if (!(c)) { fprintf(stderr, "FAIL: %s\n", msg); fails++; } } while (0)

typedef struct {
    const uint8_t *backing;
    uint64_t backing_size;
    int fail_at_call;
    int call_count;
    int delay_us;
} fake_fill_ctx;

static int fake_fill(void *vctx, uint8_t *dst, uint64_t file_offset, uint64_t bytes, uint32_t flags) {
    (void)flags;
    fake_fill_ctx *c = (fake_fill_ctx *)vctx;
    int call = c->call_count++;
    if (c->fail_at_call >= 0 && call == c->fail_at_call) return 0;
    if (c->delay_us > 0) usleep((useconds_t)c->delay_us);
    if (file_offset > c->backing_size || bytes > c->backing_size - file_offset) return 0;
    memcpy(dst, c->backing + file_offset, (size_t)bytes);
    return 1;
}

static void test_stage_planning(void) {
    CHECK(p36_vision_layer_stream_enabled(NULL) == 1, "NULL -> default enabled");
    CHECK(p36_vision_layer_stream_enabled("") == 1, "empty -> default enabled");
    CHECK(p36_vision_layer_stream_enabled("1") == 1, "1 -> enabled");
    CHECK(p36_vision_layer_stream_enabled("0") == 0, "0 -> disabled");

    p36_vision_stage st;
    p36_vision_stage_init(&st);
    CHECK(p36_vision_stage_add(&st, 100, 300) == 1, "add span 0");
    CHECK(st.spans[0].slot_offset == 0 && st.total_bytes == 512, "span 0 aligned to 256");
    CHECK(p36_vision_stage_add(&st, 500, 256) == 1, "add span 1");
    CHECK(st.spans[1].slot_offset == 512 && st.total_bytes == 768, "span 1 exact 256");
    CHECK(p36_vision_stage_add(&st, 900, 1) == 1, "add span 2");
    CHECK(st.spans[2].slot_offset == 768 && st.total_bytes == 1024, "span 2 aligned");
    CHECK(p36_vision_stage_add(&st, 1200, 513) == 1, "add span 3");
    CHECK(st.spans[3].slot_offset == 1024 && st.total_bytes == 1792, "span 3 aligned");
    CHECK(p36_vision_stage_add(&st, 2000, 64) == 0, "5th span rejected");
    CHECK(p36_vision_stage_add(&st, 0, 0) == 0, "zero-byte span rejected");

    p36_vision_stage ov;
    p36_vision_stage_init(&ov);
    CHECK(p36_vision_stage_add(&ov, 0, UINT64_MAX - 10u) == 0, "overflow rejected");

    p36_vision_stage arr[3];
    p36_vision_stage_init(&arr[0]); p36_vision_stage_add(&arr[0], 0, 1024);
    p36_vision_stage_init(&arr[1]); p36_vision_stage_add(&arr[1], 0, 4096);
    p36_vision_stage_init(&arr[2]); p36_vision_stage_add(&arr[2], 0, 2048);
    CHECK(p36_vision_stage_max_slot_bytes(arr, 3) == 4096, "max slot bytes");
}

static void run_pipeline_case(int prod_delay_us, int cons_delay_us, const char *label) {
    enum { N_STAGES = 30 };
    const uint64_t backing_sz = 128u * 1024u;
    uint8_t *backing = malloc(backing_sz);
    for (uint64_t i = 0; i < backing_sz; i++) backing[i] = (uint8_t)((i * 37u + 13u) & 0xffu);

    p36_vision_stage stages[N_STAGES];
    uint64_t pos = 0;
    for (uint32_t s = 0; s < N_STAGES; s++) {
        p36_vision_stage_init(&stages[s]);
        uint32_t nt = (s == 0) ? 2u : (s <= 27u ? 4u : 1u);
        for (uint32_t k = 0; k < nt; k++) {
            uint64_t len = 300u + (uint64_t)((s * 17u + k * 53u) % 700u);
            p36_vision_stage_add(&stages[s], pos, len);
            pos += len;
        }
    }
    uint64_t slot_bytes = p36_vision_stage_max_slot_bytes(stages, N_STAGES);
    uint8_t *slot0 = calloc(1, (size_t)slot_bytes);
    uint8_t *slot1 = calloc(1, (size_t)slot_bytes);
    uint8_t *slots[2] = { slot0, slot1 };

    fake_fill_ctx fctx = { backing, backing_sz, -1, 0, prod_delay_us };
    p36_vision_prefetch pf;
    int started = p36_vision_prefetch_start(&pf, stages, N_STAGES, slot0, slot1,
                                            slot_bytes, fake_fill, &fctx);
    CHECK(started == 1, label);

    int all_match = 1;
    int prev_stage = -1;
    for (uint32_t s = 0; s < N_STAGES; s++) {
        if (!p36_vision_prefetch_acquire(&pf, s)) { all_match = 0; break; }
        uint32_t b = s & 1u;
        /* Verify every byte of current stage while previous stage is still held */
        for (uint32_t k = 0; k < stages[s].n_tensors; k++) {
            const p36_vision_stage_span *sp = &stages[s].spans[k];
            if (memcmp(slots[b] + sp->slot_offset, backing + sp->file_offset, (size_t)sp->bytes) != 0)
                all_match = 0;
        }
        /* Re-verify previous stage is untouched before releasing it (catches races!) */
        if (prev_stage >= 0) {
            uint32_t pb = (uint32_t)prev_stage & 1u;
            for (uint32_t k = 0; k < stages[prev_stage].n_tensors; k++) {
                const p36_vision_stage_span *sp = &stages[prev_stage].spans[k];
                if (memcmp(slots[pb] + sp->slot_offset, backing + sp->file_offset, (size_t)sp->bytes) != 0)
                    all_match = 0;
            }
            if (cons_delay_us > 0) usleep((useconds_t)cons_delay_us);
            p36_vision_prefetch_release(&pf, (uint32_t)prev_stage);
        }
        prev_stage = (int)s;
    }
    if (prev_stage >= 0) p36_vision_prefetch_release(&pf, (uint32_t)prev_stage);
    p36_vision_prefetch_stop(&pf);
    CHECK(all_match == 1, label);

    free(slot0); free(slot1); free(backing);
}

static void test_error_and_early_abort(void) {
    enum { N_STAGES = 12 };
    uint8_t backing[16384];
    memset(backing, 0x5a, sizeof(backing));
    p36_vision_stage stages[N_STAGES];
    for (uint32_t s = 0; s < N_STAGES; s++) {
        p36_vision_stage_init(&stages[s]);
        p36_vision_stage_add(&stages[s], (uint64_t)s * 512u, 512u);
    }
    uint8_t slot0[512], slot1[512];

    /* 1. Producer error mid-stream must wake consumer cleanly with 0 */
    fake_fill_ctx fctx = { backing, sizeof(backing), 5, 0, 0 };
    p36_vision_prefetch pf;
    CHECK(p36_vision_prefetch_start(&pf, stages, N_STAGES, slot0, slot1, 512, fake_fill, &fctx) == 1,
          "error case start");
    int saw_fail = 0;
    for (uint32_t s = 0; s < N_STAGES; s++) {
        if (!p36_vision_prefetch_acquire(&pf, s)) { saw_fail = 1; break; }
        p36_vision_prefetch_release(&pf, s);
    }
    p36_vision_prefetch_stop(&pf);
    CHECK(saw_fail == 1, "producer error surfaced to consumer without deadlock");

    /* 2. Consumer early abort while producer blocked on full slots */
    fake_fill_ctx fctx2 = { backing, sizeof(backing), -1, 0, 0 };
    CHECK(p36_vision_prefetch_start(&pf, stages, N_STAGES, slot0, slot1, 512, fake_fill, &fctx2) == 1,
          "early abort start");
    CHECK(p36_vision_prefetch_acquire(&pf, 0) == 1, "early abort acquire 0");
    CHECK(p36_vision_prefetch_acquire(&pf, 1) == 1, "early abort acquire 1");
    /* Both slots now IN_USE, producer blocked waiting on FREE; stop must unwind cleanly */
    p36_vision_prefetch_stop(&pf);
    p36_vision_prefetch_stop(&pf); /* idempotent */
    CHECK(1, "early abort + double stop clean");
}

int main(void) {
    test_stage_planning();
    run_pipeline_case(0, 0, "pipeline zero-delay");
    run_pipeline_case(200, 0, "pipeline slow-producer");
    run_pipeline_case(0, 200, "pipeline slow-consumer");
    test_error_and_early_abort();
    printf("test_vision_stream: %d/%d passed\n", total - fails, total);
    return fails ? 1 : 0;
}
