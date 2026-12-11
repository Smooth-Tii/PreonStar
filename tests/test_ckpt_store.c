/* Crash-safety and bookkeeping test for the per-stage checkpoint store (docs/distributed-inference.md).  CPU only, no model needed.
 *   T1 chain: five checkpoints with KV parts and one tail each, load with CRC check, one tail file left, KV chain contiguous
 *   T2 busy: a submit while the writer works is refused and leaves nothing behind, the next one after the drain covers the larger range
 *   T3 fault injection: for every I/O step of a checkpoint the writer process dies (_exit) at that step, the loaded state is the previous
 *      checkpoint or the new one, never a mix, passes the CRC check, and the reopened store accepts the next checkpoint
 *   T4 kill -9 at random times while a child writes checkpoints back to back: every load is valid or "nothing stored"
 *   T5 damage: flipped byte in the tail, cut KV part, edited manifest are all detected
 *   T6 refusals: wrong kv_from, position going backwards
 */
#include <dirent.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "../p36_ckpt.h"

static int g_fail;
#define CHECK(cond, ...) do { if (!(cond)) { g_fail++; fprintf(stderr, "FAIL: "); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

static char g_root[256];

static void *pat(size_t len, uint32_t seed) {
    unsigned char *b = malloc(len ? len : 1);
    uint32_t x = seed * 2654435761u + 1u;
    for (size_t i = 0; i < len; i++) { x = x * 1664525u + 1013904223u; b[i] = (unsigned char)(x >> 24); }
    return b;
}

/* checkpoint k of a run: position 1000*k, KV part [kv_end_before, padded(position)) sized 1 byte per row for the test */
static uint32_t padded(uint32_t rows) { return (rows + 31u) & ~31u; }

static int submit_k(p36_ckpt_store *st, uint32_t k, uint32_t prev_kv_end) {
    const uint32_t rows = 1000u * k, to = padded(rows);
    const size_t kvl = to > prev_kv_end ? (size_t)(to - prev_kv_end) * 16u : 0u, tl = 4096u + (size_t)k * 100u;
    void *kv = kvl ? pat(kvl, k) : NULL, *tail = pat(tl, 1000u + k);
    int rc = p36_ckpt_submit(st, prev_kv_end, to, kv, kvl, tail, tl, rows, 0x1234567800000000ull + k);
    if (rc != 0) { free(kv); free(tail); }
    return rc;
}

static void rmtree(const char *path) {
    char cmd[600];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", path);
    if (system(cmd) != 0) { /* ignore */ }
}

static int count_files(const char *dir) {
    int n = 0;
    DIR *d = opendir(dir);
    struct dirent *de;
    while (d && (de = readdir(d))) if (strcmp(de->d_name, ".") && strcmp(de->d_name, "..")) n++;
    if (d) closedir(d);
    return n;
}

static void t1_chain(void) {
    char err[256] = {0};
    p36_ckpt_store *st = p36_ckpt_open(g_root, 1, 6, 42, err, sizeof(err));
    CHECK(st != NULL, "T1 open: %s", err);
    if (!st) return;
    uint32_t kv_end = 0;
    for (uint32_t k = 1; k <= 5; k++) {
        int rc = submit_k(st, k, kv_end);
        CHECK(rc == 0, "T1 submit %u rc=%d", k, rc);
        CHECK(p36_ckpt_wait(st) == 0, "T1 writer failed at %u: %s", k, p36_ckpt_last_err(st));
        p36_ckpt_committed(st, NULL, &kv_end, NULL);
    }
    p36_ckpt_info info;
    int lr = p36_ckpt_load(g_root, 1, 6, 42, true, &info, err, sizeof(err));
    CHECK(lr == 0 && info.rows == 5000 && info.n_kv == 5 && info.kv_end == padded(5000) && info.tok_hash == 0x1234567800000005ull,
          "T1 load rc=%d rows=%u n_kv=%u kv_end=%u: %s", lr, lr == 0 ? info.rows : 0, lr == 0 ? info.n_kv : 0, lr == 0 ? info.kv_end : 0, err);
    char dir[512];
    snprintf(dir, sizeof(dir), "%s/slot1_6_42", g_root);
    int files = count_files(dir);   /* manifest + 1 tail + 5 kv parts */
    CHECK(files == 7, "T1 expected 7 files on disk (manifest, one tail, five KV parts), found %d", files);
    uint64_t on_disk = 0;
    p36_ckpt_committed(st, NULL, NULL, &on_disk);
    printf("%s T1 chain: 5 checkpoints, %d files, %llu bytes on disk, one tail\n", (lr == 0 && files == 7) ? "PASS" : "FAIL", files, (unsigned long long)on_disk);
    if (lr == 0) p36_ckpt_info_free(&info);
    p36_ckpt_close(st);
    p36_ckpt_remove(g_root, 1, 6, 42);
}

static void t2_busy_and_refusals(void) {
    char err[256] = {0};
    p36_ckpt_store *st = p36_ckpt_open(g_root, 2, 0, 6, err, sizeof(err));
    CHECK(st != NULL, "T2 open: %s", err);
    if (!st) return;
    p36_ckpt_test_delay_ms(st, 300);
    int r1 = submit_k(st, 1, 0);
    int r2 = submit_k(st, 2, 0);   /* writer busy: refused as busy, buffers stay with us (submit_k frees them) */
    CHECK(r1 == 0 && r2 == 1, "T2 expected queued then busy, got %d and %d", r1, r2);
    CHECK(p36_ckpt_wait(st) == 0, "T2 writer failed");
    uint32_t rows = 0, kv_end = 0;
    p36_ckpt_committed(st, &rows, &kv_end, NULL);
    CHECK(rows == 1000 && kv_end == padded(1000), "T2 after the busy refusal committed rows=%u kv_end=%u", rows, kv_end);
    p36_ckpt_test_delay_ms(st, 0);
    int r3 = submit_k(st, 3, kv_end);   /* the dropped checkpoint 2 is skipped, 3 covers the larger range */
    CHECK(r3 == 0 && p36_ckpt_wait(st) == 0, "T2 larger range after a drop: rc=%d", r3);
    p36_ckpt_committed(st, &rows, &kv_end, NULL);
    CHECK(rows == 3000 && kv_end == padded(3000), "T2 final rows=%u kv_end=%u", rows, kv_end);
    /* T6 refusals */
    int bad_from = submit_k(st, 4, 0);          /* kv_from 0 but committed end is padded(3000) */
    int backwards = submit_k(st, 2, kv_end);    /* position 2000 < 3000 */
    CHECK(bad_from == -1 && backwards == -1, "T6 refusals: wrong kv_from rc=%d, backwards rc=%d", bad_from, backwards);
    printf("%s T2 busy: second submit refused while the writer works, larger range accepted after, T6 wrong kv_from and backwards position refused\n",
           (r1 == 0 && r2 == 1 && r3 == 0 && bad_from == -1 && backwards == -1) ? "PASS" : "FAIL");
    p36_ckpt_close(st);
    p36_ckpt_remove(g_root, 2, 0, 6);
}

static void write_two(uint32_t slot, uint32_t a, uint32_t b) {
    char err[256] = {0};
    p36_ckpt_store *st = p36_ckpt_open(g_root, slot, a, b, err, sizeof(err));
    uint32_t kv_end = 0;
    for (uint32_t k = 1; k <= 2; k++) {
        if (submit_k(st, k, kv_end) != 0 || p36_ckpt_wait(st) != 0) { fprintf(stderr, "setup failed\n"); exit(2); }
        p36_ckpt_committed(st, NULL, &kv_end, NULL);
    }
    p36_ckpt_close(st);
}

static void t3_fault_injection(void) {
    int bad = 0, got_old = 0, got_new = 0;
    const int max_step = 16;
    for (int n = 1; n <= max_step; n++) {
        char err[256] = {0};
        const uint32_t slot = 30u + (uint32_t)n;
        write_two(slot, 6, 42);
        pid_t pid = fork();
        if (pid == 0) {
            p36_ckpt_store *st = p36_ckpt_open(g_root, slot, 6, 42, err, sizeof(err));
            if (!st) _exit(3);
            uint32_t kv_end = 0;
            p36_ckpt_committed(st, NULL, &kv_end, NULL);
            p36_ckpt_test_fault(st, n);
            if (submit_k(st, 3, kv_end) != 0) _exit(4);
            p36_ckpt_wait(st);
            p36_ckpt_close(st);
            _exit(0);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        p36_ckpt_info info;
        int lr = p36_ckpt_load(g_root, slot, 6, 42, true, &info, err, sizeof(err));
        bool ok = lr == 0 && ((info.rows == 2000 && info.n_kv == 2) || (info.rows == 3000 && info.n_kv == 3)) && info.kv_end == padded(info.rows);
        if (ok) { if (info.rows == 2000) got_old++; else got_new++; }
        if (!ok) { bad++; fprintf(stderr, "T3 fault step %d: load rc=%d rows=%u n_kv=%u %s\n", n, lr, lr == 0 ? info.rows : 0, lr == 0 ? info.n_kv : 0, err); }
        if (lr == 0) p36_ckpt_info_free(&info);
        /* reopen: orphans are cleaned, the store takes the next checkpoint */
        p36_ckpt_store *st = p36_ckpt_open(g_root, slot, 6, 42, err, sizeof(err));
        uint32_t rows = 0, kv_end = 0;
        if (st) p36_ckpt_committed(st, &rows, &kv_end, NULL);
        char dir[512];
        snprintf(dir, sizeof(dir), "%s/slot%u_6_42", g_root, slot);
        const int expect_files = 1 + 1 + (int)(rows / 1000u);
        int files = count_files(dir);
        bool reopen_ok = st != NULL && files == expect_files && submit_k(st, 4, kv_end) == 0 && p36_ckpt_wait(st) == 0;
        if (!reopen_ok) { bad++; fprintf(stderr, "T3 fault step %d: reopen/next checkpoint failed (files=%d expected %d)\n", n, files, expect_files); }
        if (st) p36_ckpt_close(st);
        p36_ckpt_remove(g_root, slot, 6, 42);
    }
    CHECK(bad == 0, "T3 %d bad outcomes", bad);
    printf("%s T3 fault injection at steps 1..%d: %d runs kept the previous checkpoint, %d reached the new one, %d bad\n", bad == 0 ? "PASS" : "FAIL", max_step, got_old, got_new, bad);
}

static void t4_kill9(void) {
    int bad = 0, valid = 0, empty = 0;
    srand(12345);
    for (int it = 0; it < 40; it++) {
        char err[256] = {0};
        const uint32_t slot = 100u + (uint32_t)it;
        pid_t pid = fork();
        if (pid == 0) {
            p36_ckpt_store *st = p36_ckpt_open(g_root, slot, 0, 48, err, sizeof(err));
            if (!st) _exit(3);
            uint32_t kv_end = 0;
            for (uint32_t k = 1; k < 200; k++) {
                if (submit_k(st, k, kv_end) == 0) { p36_ckpt_wait(st); p36_ckpt_committed(st, NULL, &kv_end, NULL); }
            }
            _exit(0);
        }
        struct timespec ts = { 0, (long)(2 + rand() % 60) * 1000000L };
        nanosleep(&ts, NULL);
        kill(pid, SIGKILL);
        int status = 0;
        waitpid(pid, &status, 0);
        p36_ckpt_info info;
        int lr = p36_ckpt_load(g_root, slot, 0, 48, true, &info, err, sizeof(err));
        if (lr == 0) { valid++; p36_ckpt_info_free(&info); }
        else if (lr == 1) empty++;
        else { bad++; fprintf(stderr, "T4 iteration %d: load rc=%d %s\n", it, lr, err); }
        p36_ckpt_remove(g_root, slot, 0, 48);
    }
    CHECK(bad == 0, "T4 %d corrupt loads", bad);
    printf("%s T4 kill -9 at random times, 40 runs: %d valid loads, %d empty (killed before the first commit), %d corrupt\n", bad == 0 ? "PASS" : "FAIL", valid, empty, bad);
}

static void flip_byte(const char *path, long off) {
    FILE *f = fopen(path, "r+b");
    if (!f) return;
    fseek(f, off, SEEK_SET);
    int c = fgetc(f);
    fseek(f, off, SEEK_SET);
    fputc(c ^ 0x5a, f);
    fclose(f);
}

static void t5_damage(void) {
    char err[256] = {0}, path[640];
    int detected = 0;
    for (int kind = 0; kind < 3; kind++) {
        write_two(200u + (uint32_t)kind, 0, 6);
        char dir[512];
        snprintf(dir, sizeof(dir), "%s/slot%u_0_6", g_root, 200u + (uint32_t)kind);
        p36_ckpt_info info;
        if (p36_ckpt_load(g_root, 200u + (uint32_t)kind, 0, 6, false, &info, err, sizeof(err)) != 0) { CHECK(false, "T5 setup load"); continue; }
        if (kind == 0) { snprintf(path, sizeof(path), "%s/%s", dir, info.tail_name); flip_byte(path, 100); }
        if (kind == 1) { snprintf(path, sizeof(path), "%s/%s", dir, info.kv[1].name); if (truncate(path, 10) != 0) { /* ignore */ } }
        if (kind == 2) { snprintf(path, sizeof(path), "%s/manifest", dir); flip_byte(path, 20); }
        p36_ckpt_info_free(&info);
        p36_ckpt_info info2;
        int lr = p36_ckpt_load(g_root, 200u + (uint32_t)kind, 0, 6, true, &info2, err, sizeof(err));
        if (lr == -1) detected++;
        else { CHECK(false, "T5 damage kind %d not detected (rc=%d)", kind, lr); if (lr == 0) p36_ckpt_info_free(&info2); }
        p36_ckpt_remove(g_root, 200u + (uint32_t)kind, 0, 6);
    }
    printf("%s T5 damage: flipped tail byte, cut KV part, edited manifest: %d of 3 detected\n", detected == 3 ? "PASS" : "FAIL", detected);
}

static bool exists_slot(uint32_t slot) {
    char dir[512];
    struct stat sb;
    snprintf(dir, sizeof(dir), "%s/slot%u_6_42", g_root, slot);
    return stat(dir, &sb) == 0;
}

static void t7_budget(void) {
    char dir[512];
    for (uint32_t slot = 5; slot <= 8; slot++) write_two(slot, 6, 42);   /* four stores of equal size */
    for (uint32_t slot = 5; slot <= 8; slot++) {                         /* ages: slot 5 oldest */
        snprintf(dir, sizeof(dir), "%s/slot%u_6_42", g_root, slot);
        struct timeval tv[2];
        tv[0].tv_sec = tv[1].tv_sec = 1000000000 + (long)(slot - 5) * 1000;
        tv[0].tv_usec = tv[1].tv_usec = 0;
        utimes(dir, tv);
    }
    const uint32_t live = 1u << 8;
    const uint64_t total = p36_ckpt_root_bytes(g_root);
    const uint64_t same = p36_ckpt_evict_stale(g_root, live, 0u);
    const bool a = same == total && exists_slot(5) && exists_slot(6) && exists_slot(7) && exists_slot(8);
    CHECK(a, "T7 cap 0 must change nothing (total %llu -> %llu)", (unsigned long long)total, (unsigned long long)same);
    const uint64_t one_gone = p36_ckpt_evict_stale(g_root, live, total - 1u);
    const bool b = !exists_slot(5) && exists_slot(6) && exists_slot(7) && exists_slot(8) && one_gone < total;
    CHECK(b, "T7 a cap just under the total must drop only the oldest stale store (5 gone=%d, 6=%d 7=%d 8=%d)", !exists_slot(5), exists_slot(6), exists_slot(7), exists_slot(8));
    const uint64_t rest = p36_ckpt_evict_stale(g_root, live, 1u);
    const bool c = !exists_slot(6) && !exists_slot(7) && exists_slot(8) && rest >= 1u;
    CHECK(c, "T7 a tiny cap must drop every stale store and keep the live one (6=%d 7=%d 8 kept=%d)", exists_slot(6), exists_slot(7), exists_slot(8));
    printf("%s T7 disk budget: cap 0 changes nothing, a cap just under the total drops the oldest stale store only, a tiny cap clears all stale stores and keeps the live one\n", (a && b && c) ? "PASS" : "FAIL");
    p36_ckpt_remove(g_root, 8, 6, 42);
}

int main(void) {
    const char *tmp = getenv("TMPDIR");
    int rn = snprintf(g_root, sizeof(g_root), "%s/p36_ckpt_test_%d", (tmp && *tmp) ? tmp : "/tmp", (int)getpid());
    if (rn < 0 || (size_t)rn >= sizeof(g_root)) { fprintf(stderr, "TMPDIR path too long\n"); return 1; }
    rmtree(g_root);
    t1_chain();
    t2_busy_and_refusals();
    t3_fault_injection();
    t4_kill9();
    t5_damage();
    t7_budget();
    rmtree(g_root);
    printf(g_fail ? "RESULT FAIL (%d)\n" : "RESULT OK (%d failures)\n", g_fail);
    return g_fail ? 1 : 0;
}
