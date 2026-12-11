/* Pick policy of the Qwen4 stage worker (priority lane). Pure: queue in, index
 * out, no engine, no sockets, so tests/test_qs_pick.c checks it in make check. Ported unchanged from an earlier
 * p36_qstage_pick.h onto the Qwen4 stage worker. */
#ifndef P36_QSTAGE_PICK_H
#define P36_QSTAGE_PICK_H

#include <stddef.h>
#include <stdint.h>

#define QS_PICK_STEP 32u      /* == QS_STEP */
#define QS_PICK_STEP_BATCH 46u /* == QS_STEP_BATCH (pool batch): STEP-like, its slots are `mask` */
#define QS_PICK_F_PRIO 8u     /* == QS_F_PRIO: the coordinator marks decode / MTP-verify steps */
#define QS_PICK_AGING 8u      /* a frame passed over this many times runs next */

typedef struct {
    uint32_t type;     /* frame type */
    uint32_t slot;     /* STEP slot (unused for other types) */
    uint32_t flags;    /* STEP flags */
    uint32_t skipped;  /* times a younger frame ran before this one */
    uint32_t mask;     /* QS_PICK_STEP_BATCH: bit per slot of its rows (0 for other types) */
} qs_qent;

/* Slots a step frame touches (bit per slot), or 0 for a barrier frame (not a STEP / STEP_BATCH). */
static inline uint32_t qs_pick_bits(const qs_qent *e) {
    if (e->type == QS_PICK_STEP) return e->slot < 32u ? (1u << e->slot) : 0xffffffffu;
    if (e->type == QS_PICK_STEP_BATCH) return e->mask ? e->mask : 0xffffffffu;
    return 0u;
}

/* Index of the frame to run next (0..n-1), or -1 for an empty queue. Rules:
 * - the oldest frame runs if it was passed over QS_PICK_AGING times (no starvation);
 * - else the oldest STEP marked QS_PICK_F_PRIO whose slot has no older queued frame (per-slot order is kept), scanning
 *   only up to the first non-STEP frame (CREATE / FREE / SPEC_COMMIT / SPEC_REWIND are barriers). A STEP_BATCH is a
 *   STEP over all slots of its mask: it runs early only when none of them has an older queued frame;
 * - else the oldest frame.
 * Every frame older than the pick gets skipped++ (the caller removes the pick from the queue). */
static inline int qs_pick(qs_qent *q, int n) {
    if (n <= 0) return -1;
    int pick = 0;
    if (q[0].skipped < QS_PICK_AGING) {
        uint32_t seen = 0;
        for (int j = 0; j < n; j++) {
            const uint32_t bit = qs_pick_bits(&q[j]);
            if (!bit) break;
            if ((q[j].flags & QS_PICK_F_PRIO) && !(seen & bit)) { pick = j; break; }
            seen |= bit;
        }
    }
    for (int j = 0; j < pick; j++) q[j].skipped++;
    return pick;
}

/* 1 if the queue holds a QS_PICK_F_PRIO step that qs_pick would run now (no side effects). */
static inline int qs_has_runnable_prio(const qs_qent *q, int n) {
    if (n <= 0 || q[0].skipped >= QS_PICK_AGING) return 0;
    uint32_t seen = 0;
    for (int j = 0; j < n; j++) {
        const uint32_t bit = qs_pick_bits(&q[j]);
        if (!bit) return 0;
        if ((q[j].flags & QS_PICK_F_PRIO) && !(seen & bit)) return 1;
        seen |= bit;
    }
    return 0;
}

/* read-ahead arena: a frame of next bytes fits behind used bytes of a cap-byte arena */
static inline int qs_ra_fits(size_t used, size_t next, size_t cap) { return next <= cap && used <= cap - next; }

#endif
