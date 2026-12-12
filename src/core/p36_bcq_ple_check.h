/* Check of the optional PLE n-gram table (ple_ngram.bin) of a BCQ directory.
 *
 * bcq.json can declare the table.  A load that needs it (a full load, or a stage whose layer range holds layer 1)
 * must not continue without it: the model runs, but the PLE layer reads no table and the quality drops without any
 * message.  This check decides if the file on disk matches the declaration.  It needs no GPU and no weights, so a
 * unit test can run it (tests/test_bcq_ple_check.c).
 *
 * Opt-out: P36_BCQ_ALLOW_MISSING_PLE=1 keeps the old behaviour (load without the table) and prints a warning. */
#ifndef P36_BCQ_PLE_CHECK_H
#define P36_BCQ_PLE_CHECK_H

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

typedef enum {
    P36_BCQ_PLE_OK = 0,        /* file present with the declared size */
    P36_BCQ_PLE_NOT_NEEDED,    /* the load does not use the table, or none is declared */
    P36_BCQ_PLE_ALLOWED,       /* problem found, but P36_BCQ_ALLOW_MISSING_PLE=1: load without the table (warned) */
    P36_BCQ_PLE_REFUSED        /* problem found: the load must fail */
} p36_bcq_ple_verdict;

/* Size the table must have: size_bytes of bcq.json if declared, else rows * row_bytes. 0 = not derivable. */
static inline uint64_t p36_bcq_ple_expected_size(uint64_t size_bytes, uint64_t rows, uint32_t row_bytes) {
    if (size_bytes) return size_bytes;
    return rows * (uint64_t)row_bytes;
}

static inline int p36_bcq_ple_allow_missing(void) {
    const char *v = getenv("P36_BCQ_ALLOW_MISSING_PLE");
    return v && v[0] && strcmp(v, "0") != 0;
}

/* declared: bcq.json declares the table.  needed: this load uses it.  path: full path of the file.
 * On a problem the message (path, expected size, actual size) is written to msg and, for ALLOWED and REFUSED, also
 * to stderr by the caller. */
static inline p36_bcq_ple_verdict p36_bcq_ple_check(int declared, int needed, const char *path, uint64_t size_bytes,
                                                    uint64_t rows, uint32_t row_bytes, int allow_missing,
                                                    char *msg, size_t msg_cap) {
    if (msg && msg_cap) msg[0] = '\0';
    if (!declared || !needed) return P36_BCQ_PLE_NOT_NEEDED;
    const uint64_t want = p36_bcq_ple_expected_size(size_bytes, rows, row_bytes);
    struct stat sb;
    const char *why = NULL;
    long long have = -1;
    if (stat(path, &sb) != 0 || !S_ISREG(sb.st_mode)) {
        why = "is missing";
    } else {
        have = (long long)sb.st_size;
        FILE *f = fopen(path, "rb");
        if (!f) why = "cannot be opened";
        else fclose(f);
        if (!why && want == 0) why = "has no declared size (size_bytes or rows and row_bytes) to check against";
        else if (!why && (uint64_t)have != want) why = "has the wrong size";
    }
    if (!why) return P36_BCQ_PLE_OK;
    if (msg && msg_cap)
        snprintf(msg, msg_cap,
                 "bcq.json declares the PLE n-gram table but %s %s: expected %" PRIu64 " bytes, found %lld bytes",
                 path, why, want, have);
    return allow_missing ? P36_BCQ_PLE_ALLOWED : P36_BCQ_PLE_REFUSED;
}

#endif
