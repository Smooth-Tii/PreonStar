#ifndef P36_VISION_STREAM_H
#define P36_VISION_STREAM_H
/* Pure helpers for async double-buffered layer streaming in staged GPU vision
 * (P36_VISION_LAYER_STREAM=0|1, default on).  No Vulkan or engine deps;
 * unit-tested by tests/test_vision_stream.c (make check / check-asan / check-tsan). */
#include <pthread.h>
#include <stdint.h>
#include <string.h>

#define P36_VISION_STAGE_MAX_TENSORS 4u
#define P36_VISION_STAGE_ALIGN 256ull
#define P36_VSPAN_RAW 0u
#define P36_VSPAN_F32_TO_F16 1u

enum {
    P36_VSLOT_FREE = 0,
    P36_VSLOT_LOADING = 1,
    P36_VSLOT_READY = 2,
    P36_VSLOT_IN_USE = 3,
};

typedef struct {
    uint64_t file_offset;
    uint64_t bytes;
    uint64_t slot_offset;
    uint32_t flags;
} p36_vision_stage_span;

typedef struct {
    uint32_t n_tensors;
    uint64_t total_bytes;
    p36_vision_stage_span spans[P36_VISION_STAGE_MAX_TENSORS];
} p36_vision_stage;

typedef int (*p36_vision_fill_span_fn)(void *ctx, uint8_t *dst,
                                       uint64_t file_offset, uint64_t bytes,
                                       uint32_t flags);

typedef struct {
    const p36_vision_stage *stages;
    uint32_t n_stages;
    uint8_t *slot_ptrs[2];
    uint64_t slot_bytes;
    p36_vision_fill_span_fn fill_span;
    void *ctx;

    pthread_mutex_t mu;
    pthread_cond_t cv_prod;
    pthread_cond_t cv_cons;
    pthread_t thread;
    int started;
    int sync_inited;
    int stop;
    int error;
    uint32_t next_prod_stage;
    int slot_state[2];
    uint32_t slot_stage[2];
} p36_vision_prefetch;

/* Returns 0 iff explicitly disabled ("0"), 1 otherwise (default on). */
static inline int p36_vision_layer_stream_enabled(const char *env) {
    if (!env || !env[0]) return 1;
    return strcmp(env, "0") == 0 ? 0 : 1;
}

static inline void p36_vision_stage_init(p36_vision_stage *st) {
    if (!st) return;
    memset(st, 0, sizeof(*st));
}

static inline uint64_t p36_vision_align_up(uint64_t v, uint64_t align) {
    uint64_t mask = align - 1u;
    if (v > UINT64_MAX - mask) return UINT64_MAX;
    return (v + mask) & ~mask;
}

/* Append a 256B-aligned tensor span to a stage. Returns 1 on success, 0 on
 * overflow or capacity exceeded. */
static inline int p36_vision_stage_add_ex(p36_vision_stage *st,
                                          uint64_t file_offset,
                                          uint64_t bytes,
                                          uint32_t flags) {
    if (!st || bytes == 0u || st->n_tensors >= P36_VISION_STAGE_MAX_TENSORS)
        return 0;
    uint64_t off = p36_vision_align_up(st->total_bytes, P36_VISION_STAGE_ALIGN);
    if (off == UINT64_MAX || bytes > UINT64_MAX - off) return 0;
    uint64_t end = p36_vision_align_up(off + bytes, P36_VISION_STAGE_ALIGN);
    if (end == UINT64_MAX) return 0;
    p36_vision_stage_span *sp = &st->spans[st->n_tensors++];
    sp->file_offset = file_offset;
    sp->bytes = bytes;
    sp->slot_offset = off;
    sp->flags = flags;
    st->total_bytes = end;
    return 1;
}

static inline int p36_vision_stage_add(p36_vision_stage *st,
                                       uint64_t file_offset,
                                       uint64_t bytes) {
    return p36_vision_stage_add_ex(st, file_offset, bytes, P36_VSPAN_RAW);
}

static inline uint64_t p36_vision_stage_max_slot_bytes(
    const p36_vision_stage *stages, uint32_t n_stages) {
    uint64_t mx = 0;
    if (!stages) return 0;
    for (uint32_t i = 0; i < n_stages; i++) {
        if (stages[i].total_bytes > mx) mx = stages[i].total_bytes;
    }
    return mx;
}

static inline void *p36_vision_prefetch_main(void *arg) {
    p36_vision_prefetch *p = (p36_vision_prefetch *)arg;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        while (!p->stop && !p->error && p->next_prod_stage < p->n_stages &&
               p->slot_state[p->next_prod_stage & 1u] != P36_VSLOT_FREE) {
            pthread_cond_wait(&p->cv_prod, &p->mu);
        }
        if (p->stop || p->error || p->next_prod_stage >= p->n_stages) {
            pthread_mutex_unlock(&p->mu);
            break;
        }
        uint32_t s = p->next_prod_stage++;
        uint32_t b = s & 1u;
        p->slot_state[b] = P36_VSLOT_LOADING;
        p->slot_stage[b] = s;
        pthread_mutex_unlock(&p->mu);

        const p36_vision_stage *st = &p->stages[s];
        int ok = 1;
        for (uint32_t i = 0; ok && i < st->n_tensors; i++) {
            const p36_vision_stage_span *sp = &st->spans[i];
            if (sp->slot_offset > p->slot_bytes ||
                sp->bytes > p->slot_bytes - sp->slot_offset) {
                ok = 0;
                break;
            }
            if (!p->fill_span(p->ctx, p->slot_ptrs[b] + sp->slot_offset,
                              sp->file_offset, sp->bytes, sp->flags)) {
                ok = 0;
                break;
            }
        }

        pthread_mutex_lock(&p->mu);
        if (ok) {
            p->slot_state[b] = P36_VSLOT_READY;
        } else {
            p->error = 1;
            p->slot_state[b] = P36_VSLOT_FREE;
        }
        pthread_cond_broadcast(&p->cv_cons);
        pthread_mutex_unlock(&p->mu);
    }
    return NULL;
}

static inline int p36_vision_prefetch_start(p36_vision_prefetch *p,
                                            const p36_vision_stage *stages,
                                            uint32_t n_stages,
                                            uint8_t *slot0, uint8_t *slot1,
                                            uint64_t slot_bytes,
                                            p36_vision_fill_span_fn fill_span,
                                            void *ctx) {
    if (!p || !stages || n_stages == 0u || !slot0 || !slot1 ||
        slot_bytes == 0u || !fill_span)
        return 0;
    memset(p, 0, sizeof(*p));
    p->stages = stages;
    p->n_stages = n_stages;
    p->slot_ptrs[0] = slot0;
    p->slot_ptrs[1] = slot1;
    p->slot_bytes = slot_bytes;
    p->fill_span = fill_span;
    p->ctx = ctx;
    p->slot_state[0] = P36_VSLOT_FREE;
    p->slot_state[1] = P36_VSLOT_FREE;

    if (pthread_mutex_init(&p->mu, NULL) != 0) return 0;
    if (pthread_cond_init(&p->cv_prod, NULL) != 0) {
        pthread_mutex_destroy(&p->mu);
        return 0;
    }
    if (pthread_cond_init(&p->cv_cons, NULL) != 0) {
        pthread_cond_destroy(&p->cv_prod);
        pthread_mutex_destroy(&p->mu);
        return 0;
    }
    p->sync_inited = 1;
    if (pthread_create(&p->thread, NULL, p36_vision_prefetch_main, p) != 0) {
        pthread_cond_destroy(&p->cv_cons);
        pthread_cond_destroy(&p->cv_prod);
        pthread_mutex_destroy(&p->mu);
        p->sync_inited = 0;
        return 0;
    }
    p->started = 1;
    return 1;
}

/* Wait until `stage_idx` has been loaded into slot `stage_idx & 1` and take
 * exclusive consumer ownership of that slot. Returns 1 on success, 0 on error. */
static inline int p36_vision_prefetch_acquire(p36_vision_prefetch *p,
                                              uint32_t stage_idx) {
    if (!p || !p->started || stage_idx >= p->n_stages) return 0;
    uint32_t b = stage_idx & 1u;
    pthread_mutex_lock(&p->mu);
    while (!p->stop && !p->error &&
           !(p->slot_state[b] == P36_VSLOT_READY && p->slot_stage[b] == stage_idx)) {
        pthread_cond_wait(&p->cv_cons, &p->mu);
    }
    int ok = (!p->stop && !p->error &&
              p->slot_state[b] == P36_VSLOT_READY &&
              p->slot_stage[b] == stage_idx);
    if (ok) p->slot_state[b] = P36_VSLOT_IN_USE;
    pthread_mutex_unlock(&p->mu);
    return ok;
}

/* Hand slot `stage_idx & 1` back to the producer after the consumer (and any
 * GPU work referencing it) has finished reading it. */
static inline void p36_vision_prefetch_release(p36_vision_prefetch *p,
                                               uint32_t stage_idx) {
    if (!p || !p->started) return;
    uint32_t b = stage_idx & 1u;
    pthread_mutex_lock(&p->mu);
    if (p->slot_state[b] == P36_VSLOT_IN_USE && p->slot_stage[b] == stage_idx) {
        p->slot_state[b] = P36_VSLOT_FREE;
        pthread_cond_signal(&p->cv_prod);
    }
    pthread_mutex_unlock(&p->mu);
}

/* Request stop, wake producer, join thread, and destroy sync primitives.
 * Safe to call multiple times or on a zero-initialized struct. */
static inline void p36_vision_prefetch_stop(p36_vision_prefetch *p) {
    if (!p || !p->sync_inited) return;
    pthread_mutex_lock(&p->mu);
    p->stop = 1;
    pthread_cond_broadcast(&p->cv_prod);
    pthread_cond_broadcast(&p->cv_cons);
    pthread_mutex_unlock(&p->mu);
    if (p->started) {
        pthread_join(p->thread, NULL);
        p->started = 0;
    }
    pthread_cond_destroy(&p->cv_cons);
    pthread_cond_destroy(&p->cv_prod);
    pthread_mutex_destroy(&p->mu);
    p->sync_inited = 0;
}

#endif
