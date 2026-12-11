/* Loopback test of the checkpoint replication to a warm spare (p36_ckpt_rep).  CPU only, no model.
 *   T1 chain: three checkpoints committed in store A reach store B (receiver), B loads with CRC check, same rows and token hash, same files (old tail pruned)
 *   T2 restart of the conversation in the slot (same KV part names, new content): the spare gets the new content, not the old
 *   T3 secret: a sender without the secret or with a wrong one replicates nothing, the right one does
 *   T4 spare restart: receiver down while commits happen, back up, the next commit delivers everything that is missing
 */
#include <dirent.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "../p36_ckpt.h"
#include "../p36_ckpt_rep.h"

static int g_fail;
#define CHECK(cond, ...) do { if (!(cond)) { g_fail++; fprintf(stderr, "FAIL: "); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

static char rootA[256], rootB[256];

static uint32_t padded(uint32_t rows) { return (rows + 31u) & ~31u; }
static void *pat(size_t len, uint32_t seed) {
    unsigned char *b = malloc(len ? len : 1);
    uint32_t x = seed * 2654435761u + 7u;
    for (size_t i = 0; i < len; i++) { x = x * 1664525u + 1013904223u; b[i] = (unsigned char)(x >> 24); }
    return b;
}
/* checkpoint k at position 1000*k; the KV part starts at prev_kv_end; `seed` makes the content differ between conversations */
static int submit_k(p36_ckpt_store *st, uint32_t k, uint32_t prev_kv_end, uint32_t seed) {
    const uint32_t rows = 1000u * k, to = padded(rows);
    const size_t kvl = (size_t)(to - prev_kv_end) * 20000u, tl = 300000u + (size_t)k * 1000u;
    void *kv = pat(kvl, seed * 100u + k), *tail = pat(tl, seed * 100u + 50u + k);
    int rc = p36_ckpt_submit(st, prev_kv_end, to, kv, kvl, tail, tl, rows, 0xABC000ull * seed + k);
    if (rc != 0) { free(kv); free(tail); }
    return rc;
}
static void rm(const char *p) { char c[600]; snprintf(c, sizeof(c), "rm -rf '%s'", p); if (system(c) != 0) { /* ignore */ } }
static int nfiles(const char *dir) { int n = 0; DIR *d = opendir(dir); struct dirent *e; while (d && (e = readdir(d))) if (strcmp(e->d_name, ".") && strcmp(e->d_name, "..")) n++; if (d) closedir(d); return n; }
static bool wait_acked(p36_ckpt_rep *tx, int n, int ms) {
    for (int t = 0; t < ms; t += 20) { if (p36_ckpt_rep_acked(tx) >= n) return true; struct timespec ts = { 0, 20 * 1000000L }; nanosleep(&ts, NULL); }
    return false;
}
static void on_commit(void *u, uint32_t slot, uint32_t a, uint32_t b) { p36_ckpt_rep_notify((p36_ckpt_rep *)u, slot, a, b); }

static bool same(uint32_t slot, uint32_t a, uint32_t b, const char *why) {
    p36_ckpt_info ia, ib;
    char err[200] = {0};
    int ra = p36_ckpt_load(rootA, slot, a, b, true, &ia, err, sizeof(err));
    int rb = p36_ckpt_load(rootB, slot, a, b, true, &ib, err, sizeof(err));
    bool ok = ra == 0 && rb == 0 && ia.rows == ib.rows && ia.tok_hash == ib.tok_hash && ia.n_kv == ib.n_kv && ia.tail_crc == ib.tail_crc;
    if (!ok) fprintf(stderr, "%s: A rc=%d rows=%u, B rc=%d rows=%u (%s)\n", why, ra, ra == 0 ? ia.rows : 0, rb, rb == 0 ? ib.rows : 0, err);
    if (ra == 0) p36_ckpt_info_free(&ia);
    if (rb == 0) p36_ckpt_info_free(&ib);
    return ok;
}

int main(void) {
    const char *tmp = getenv("TMPDIR");
    if (!tmp || !*tmp) tmp = "/tmp";
    int na = snprintf(rootA, sizeof(rootA), "%s/p36_rep_A_%d", tmp, (int)getpid());
    int nb = snprintf(rootB, sizeof(rootB), "%s/p36_rep_B_%d", tmp, (int)getpid());
    if (na < 0 || nb < 0 || (size_t)na >= sizeof(rootA) || (size_t)nb >= sizeof(rootB)) { fprintf(stderr, "TMPDIR path too long\n"); return 1; }
    rm(rootA); rm(rootB);
    const int port = 20000 + (int)(getpid() % 20000);
    char err[256] = {0};

    /* T1 + T2 */
    p36_ckpt_rep *rx = p36_ckpt_rep_receiver_open(rootB, "127.0.0.1", port, NULL, 0, 0);
    p36_ckpt_rep *tx = p36_ckpt_rep_sender_open(rootA, "127.0.0.1", port, NULL, 0);
    CHECK(rx && tx, "T1 receiver or sender did not start");
    if (!rx || !tx) return 1;
    p36_ckpt_store *st = p36_ckpt_open(rootA, 3, 6, 48, err, sizeof(err));
    p36_ckpt_set_commit_cb(st, on_commit, tx);
    uint32_t kv_end = 0;
    for (uint32_t k = 1; k <= 3; k++) {
        CHECK(submit_k(st, k, kv_end, 1) == 0, "T1 submit %u", k);
        CHECK(p36_ckpt_wait(st) == 0, "T1 writer %u", k);
        p36_ckpt_committed(st, NULL, &kv_end, NULL);
        CHECK(wait_acked(tx, (int)k, 8000), "T1 spare did not acknowledge checkpoint %u", k);
    }
    char dA[400], dB[400];
    snprintf(dA, sizeof(dA), "%s/slot3_6_48", rootA); snprintf(dB, sizeof(dB), "%s/slot3_6_48", rootB);
    bool t1 = same(3, 6, 48, "T1") && nfiles(dA) == nfiles(dB);
    CHECK(t1, "T1 replica differs from the primary (files A=%d B=%d)", nfiles(dA), nfiles(dB));
    printf("%s T1 chain: three checkpoints replicated, CRC-checked load on the spare equals the primary, %d files on both\n", t1 ? "PASS" : "FAIL", nfiles(dB));

    p36_ckpt_reset(st);   /* a new conversation takes the slot: same KV part names, other content */
    kv_end = 0;
    CHECK(submit_k(st, 1, 0, 2) == 0 && p36_ckpt_wait(st) == 0, "T2 submit");
    bool got = wait_acked(tx, 4, 8000);
    bool t2 = got && same(3, 6, 48, "T2");
    CHECK(t2, "T2 the spare kept the old conversation (acked=%d)", got);
    printf("%s T2 restart of the slot: the spare took the new content under the same file names\n", t2 ? "PASS" : "FAIL");
    p36_ckpt_close(st);
    p36_ckpt_rep_sender_close(tx);
    p36_ckpt_rep_receiver_close(rx);

    /* T3 secret */
    rm(rootB);
    const uint8_t sec[17] = "0123456789abcdef", bad[17] = "0123456789abcdeX";   /* 16-byte secrets, the NUL is not used */
    const size_t sec_len = 16u;
    rx = p36_ckpt_rep_receiver_open(rootB, "127.0.0.1", port + 1, sec, sec_len, 0);
    int ok_cnt = 0;
    for (int mode = 0; mode < 3; mode++) {   /* 0 no secret, 1 wrong secret, 2 right secret */
        char root2[300];
        snprintf(root2, sizeof(root2), "%s_m%d", rootA, mode);
        rm(root2);
        p36_ckpt_rep *t = p36_ckpt_rep_sender_open(root2, "127.0.0.1", port + 1, mode == 0 ? NULL : (mode == 1 ? bad : sec), mode == 0 ? 0 : sec_len);
        p36_ckpt_store *s2 = p36_ckpt_open(root2, 4u + (uint32_t)mode, 6, 48, err, sizeof(err));
        p36_ckpt_set_commit_cb(s2, on_commit, t);
        submit_k(s2, 1, 0, 3);
        p36_ckpt_wait(s2);
        bool acked = wait_acked(t, 1, mode == 2 ? 8000 : 1500);
        if ((mode == 2) == acked) ok_cnt++;
        else fprintf(stderr, "T3 mode %d: acked=%d\n", mode, acked);
        p36_ckpt_close(s2);
        p36_ckpt_rep_sender_close(t);
        rm(root2);
    }
    CHECK(ok_cnt == 3, "T3 secret handling");
    printf("%s T3 secret: no secret and a wrong secret replicate nothing, the right secret does\n", ok_cnt == 3 ? "PASS" : "FAIL");
    p36_ckpt_rep_receiver_close(rx);

    /* T4 spare restart */
    rm(rootA); rm(rootB);
    tx = p36_ckpt_rep_sender_open(rootA, "127.0.0.1", port + 2, NULL, 0);   /* the spare is not up yet */
    st = p36_ckpt_open(rootA, 3, 6, 48, err, sizeof(err));
    p36_ckpt_set_commit_cb(st, on_commit, tx);
    kv_end = 0;
    for (uint32_t k = 1; k <= 2; k++) { submit_k(st, k, kv_end, 4); p36_ckpt_wait(st); p36_ckpt_committed(st, NULL, &kv_end, NULL); }
    bool none = !wait_acked(tx, 1, 800);
    rx = p36_ckpt_rep_receiver_open(rootB, "127.0.0.1", port + 2, NULL, 0, 0);
    submit_k(st, 3, kv_end, 4); p36_ckpt_wait(st);
    bool delivered = wait_acked(tx, 1, 8000);
    bool t4 = none && delivered && same(3, 6, 48, "T4");
    CHECK(t4, "T4 none=%d delivered=%d", none, delivered);
    printf("%s T4 spare restart: nothing acknowledged while it was down, the next commit delivered all three checkpoints\n", t4 ? "PASS" : "FAIL");
    p36_ckpt_close(st);
    p36_ckpt_rep_sender_close(tx);
    p36_ckpt_rep_receiver_close(rx);
    rm(rootA); rm(rootB);
    printf(g_fail ? "RESULT FAIL (%d)\n" : "RESULT OK (%d failures)\n", g_fail);
    return g_fail ? 1 : 0;
}
