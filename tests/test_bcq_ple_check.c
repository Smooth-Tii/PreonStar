/* CPU-only test of the PLE n-gram table check (src/core/p36_bcq_ple_check.h).
 * It builds a temp directory with a bcq.json that declares the table and checks the verdict for a missing file,
 * a wrong-size file, a right-size file, the opt-out, and loads that do not need the table. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "p36_bcq_ple_check.h"

static int g_fail = 0;
#define CHECK(c, m) do { if (!(c)) { fprintf(stderr, "FAIL: %s (line %d)\n", m, __LINE__); g_fail++; } } while (0)

static void write_file(const char *path, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(2); }
    for (size_t i = 0; i < n; i++) fputc((int)(i & 0xff), f);
    fclose(f);
}

int main(void) {
    char dir[] = "/tmp/test_bcq_pleXXXXXX";
    if (!mkdtemp(dir)) { perror("mkdtemp"); return 2; }
    char json[256], ple[256], msg[1024];
    snprintf(json, sizeof(json), "%s/bcq.json", dir);
    snprintf(ple, sizeof(ple), "%s/ple_ngram.bin", dir);
    FILE *f = fopen(json, "wb");
    fputs("{\"format_version\":1,\"ple_ngram\":{\"file\":\"ple_ngram.bin\",\"codec\":\"q4\",\"rows\":8,"
          "\"dim\":16,\"row_bytes\":12,\"size_bytes\":96}}", f);
    fclose(f);

    /* size_bytes 96 = 8 rows * 12 bytes */
    CHECK(p36_bcq_ple_expected_size(96, 8, 12) == 96, "declared size_bytes wins");
    CHECK(p36_bcq_ple_expected_size(0, 8, 12) == 96, "size implied by rows * row_bytes");
    CHECK(p36_bcq_ple_expected_size(0, 0, 0) == 0, "nothing declared: not derivable");

    /* missing file */
    p36_bcq_ple_verdict v = p36_bcq_ple_check(1, 1, ple, 96, 8, 12, 0, msg, sizeof(msg));
    CHECK(v == P36_BCQ_PLE_REFUSED, "missing file refuses the load");
    CHECK(strstr(msg, ple) && strstr(msg, "is missing") && strstr(msg, "expected 96 bytes") && strstr(msg, "found -1 bytes"),
          "the message names the path, the expected size and the actual size");

    /* wrong size, too small and too large */
    write_file(ple, 95);
    v = p36_bcq_ple_check(1, 1, ple, 96, 8, 12, 0, msg, sizeof(msg));
    CHECK(v == P36_BCQ_PLE_REFUSED && strstr(msg, "wrong size") && strstr(msg, "found 95 bytes"), "truncated file refuses");
    write_file(ple, 97);
    v = p36_bcq_ple_check(1, 1, ple, 96, 8, 12, 0, msg, sizeof(msg));
    CHECK(v == P36_BCQ_PLE_REFUSED, "oversize file refuses");

    /* wrong size judged against the size implied by the dims when size_bytes is not declared */
    write_file(ple, 96);
    v = p36_bcq_ple_check(1, 1, ple, 0, 8, 12, 0, msg, sizeof(msg));
    CHECK(v == P36_BCQ_PLE_OK, "right size by rows * row_bytes is accepted");
    v = p36_bcq_ple_check(1, 1, ple, 0, 9, 12, 0, msg, sizeof(msg));
    CHECK(v == P36_BCQ_PLE_REFUSED && strstr(msg, "expected 108 bytes"), "wrong size by implied dims refuses");
    v = p36_bcq_ple_check(1, 1, ple, 0, 0, 0, 0, msg, sizeof(msg));
    CHECK(v == P36_BCQ_PLE_REFUSED, "a declaration with no size at all refuses");

    /* right size */
    v = p36_bcq_ple_check(1, 1, ple, 96, 8, 12, 0, msg, sizeof(msg));
    CHECK(v == P36_BCQ_PLE_OK && msg[0] == '\0', "right size is accepted without a message");

    /* a path that is a directory is no table */
    v = p36_bcq_ple_check(1, 1, dir, 96, 8, 12, 0, msg, sizeof(msg));
    CHECK(v == P36_BCQ_PLE_REFUSED, "a directory in place of the file refuses");

    /* opt-out: accepted, with a message for the warning */
    remove(ple);
    v = p36_bcq_ple_check(1, 1, ple, 96, 8, 12, 1, msg, sizeof(msg));
    CHECK(v == P36_BCQ_PLE_ALLOWED && strstr(msg, "is missing"), "opt-out accepts a missing file and yields the warning text");
    write_file(ple, 10);
    v = p36_bcq_ple_check(1, 1, ple, 96, 8, 12, 1, msg, sizeof(msg));
    CHECK(v == P36_BCQ_PLE_ALLOWED && strstr(msg, "wrong size"), "opt-out accepts a wrong-size file and yields the warning text");

    /* loads that do not need the table: a range load without layer 1, or no declaration */
    remove(ple);
    v = p36_bcq_ple_check(1, 0, ple, 96, 8, 12, 0, msg, sizeof(msg));
    CHECK(v == P36_BCQ_PLE_NOT_NEEDED, "a stage without layer 1 is not refused");
    v = p36_bcq_ple_check(0, 1, ple, 0, 0, 0, 0, msg, sizeof(msg));
    CHECK(v == P36_BCQ_PLE_NOT_NEEDED, "no declared table: nothing to check");

    /* the environment switch */
    unsetenv("P36_BCQ_ALLOW_MISSING_PLE");
    CHECK(!p36_bcq_ple_allow_missing(), "opt-out off by default");
    setenv("P36_BCQ_ALLOW_MISSING_PLE", "0", 1);
    CHECK(!p36_bcq_ple_allow_missing(), "0 is off");
    setenv("P36_BCQ_ALLOW_MISSING_PLE", "1", 1);
    CHECK(p36_bcq_ple_allow_missing(), "1 is on");
    unsetenv("P36_BCQ_ALLOW_MISSING_PLE");

    remove(json); remove(ple); rmdir(dir);
    if (g_fail) { fprintf(stderr, "test_bcq_ple_check: %d failure(s)\n", g_fail); return 1; }
    printf("test_bcq_ple_check: ok\n");
    return 0;
}
