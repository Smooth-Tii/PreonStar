/* Unit test of the protocol v2 pick policy (p36_qstage_pick.h): same-slot order kept, never past CREATE/FREE, aging.
 * The bytes cap of the read-ahead lives in serve() (it is a read decision, not a pick decision) and is checked there by
 * qs_ra_fits, tested below too. */
#include <stdio.h>
#include <string.h>
#include "../p36_qstage_pick.h"

static int fails;
#define CHECK(c, msg) do { if (!(c)) { fprintf(stderr, "FAIL: %s\n", msg); fails++; } } while (0)

static qs_qent st(uint32_t slot, int prio) { qs_qent e = { QS_PICK_STEP, slot, prio ? QS_PICK_F_PRIO : 0u, 0u, 0u }; return e; }
static qs_qent ctl(void) { qs_qent e = { 31u, 0u, 0u, 0u, 0u }; return e; }

int main(void) {
    qs_qent q[8];
    CHECK(qs_pick(q, 0) == -1, "empty queue");
    /* a prio step of another slot overtakes a prefill chunk */
    q[0] = st(0, 0); q[1] = st(1, 1);
    CHECK(qs_pick(q, 2) == 1, "prio step of slot 1 runs before the slot-0 chunk");
    CHECK(q[0].skipped == 1, "the passed-over chunk ages");
    /* same slot: order kept */
    q[0] = st(2, 0); q[1] = st(2, 1);
    CHECK(qs_pick(q, 2) == 0, "a prio step never passes an older frame of its own slot");
    /* the first eligible prio step wins, an older one of a blocked slot does not */
    q[0] = st(0, 0); q[1] = st(0, 1); q[2] = st(3, 1);
    CHECK(qs_pick(q, 3) == 2, "slot 0 blocked by its own chunk, slot 3 step runs");
    /* CREATE/FREE are barriers */
    q[0] = st(0, 0); q[1] = ctl(); q[2] = st(1, 1);
    CHECK(qs_pick(q, 3) == 0, "no step passes a control frame");
    q[0] = ctl(); q[1] = st(1, 1);
    CHECK(qs_pick(q, 2) == 0, "a control frame at the head runs first");
    /* no prio step: FIFO */
    q[0] = st(0, 0); q[1] = st(1, 0);
    CHECK(qs_pick(q, 2) == 0, "unmarked steps keep FIFO order");
    /* aging */
    q[0] = st(0, 0); q[0].skipped = QS_PICK_AGING; q[1] = st(1, 1);
    CHECK(qs_pick(q, 2) == 0, "a frame passed over QS_PICK_AGING times runs next");
    {   /* a steady stream of decode steps cannot starve a chunk */
        qs_qent c = st(0, 0); int runs = 0;
        for (int i = 0; i < 100; i++) { q[0] = c; q[1] = st(1, 1); int p = qs_pick(q, 2); c = q[0]; if (p == 0) { runs = i + 1; break; } }
        CHECK(runs == (int)QS_PICK_AGING + 1, "the chunk runs after QS_PICK_AGING overtakes");
    }
    /* stop reading ahead once a runnable prio step is queued */
    q[0] = st(0, 0); q[1] = st(1, 1);
    CHECK(qs_has_runnable_prio(q, 2) == 1, "a prio step of another slot is runnable");
    q[0] = st(1, 0); q[1] = st(1, 1);
    CHECK(qs_has_runnable_prio(q, 2) == 0, "a prio step behind its own slot is not runnable");
    q[0] = st(0, 0); q[1] = ctl(); q[2] = st(1, 1);
    CHECK(qs_has_runnable_prio(q, 3) == 0, "a prio step behind a control frame is not runnable");
    q[0] = st(0, 0); q[0].skipped = QS_PICK_AGING; q[1] = st(1, 1);
    CHECK(qs_has_runnable_prio(q, 2) == 0, "an aged head runs first");
    /* bytes cap (the predicate serve() calls) */
    CHECK(qs_ra_fits(0, 32u << 20, 72u << 20), "a 32 MiB frame fits an empty 72 MiB arena");
    CHECK(!qs_ra_fits(48u << 20, 32u << 20, 72u << 20), "48 + 32 MiB does not fit");
    CHECK(qs_ra_fits(64u << 20, 8u << 20, 72u << 20), "64 + 8 MiB fits exactly");
    if (fails) { fprintf(stderr, "test_qs_pick: %d failure(s)\n", fails); return 1; }
    printf("test_qs_pick: ok\n");
    return 0;
}
