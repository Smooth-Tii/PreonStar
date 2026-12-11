/* On-disk store for per-stage checkpoints (docs/distributed-inference.md).  No GPU code here: the caller hands over buffers made by p36_inkling2_stage_snapshot.
 *
 * One store = one directory <dir>/slot<k>_<il_start>_<il_end>/ holding
 *   kv.<from>-<to>   append-only KV parts, contiguous from 0 (never rewritten)
 *   tail.<rows>      SWA rings + conv state at position <rows> (replaced at every checkpoint)
 *   manifest         text, written last by rename, carries sizes and CRC32 of every file and a check line
 * Commit order: kv part, tail, manifest (each: write tmp, fsync, rename), directory fsync, then delete the old tail.  A crash at any point leaves
 * the previous manifest and its files intact, so a load returns either the previous or the new checkpoint, never a mix.
 * One checkpoint in flight per store: a submit while the writer is busy is refused (busy), never queued, so memory stays bounded.
 */
#ifndef P36_CKPT_H
#define P36_CKPT_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef struct p36_ckpt_store p36_ckpt_store;

typedef struct { char name[64]; uint32_t from, to; uint64_t len; uint32_t crc; } p36_ckpt_kvfile;
typedef struct {
    uint32_t il_start, il_end, slot;
    uint32_t rows;                    /* position of the tail */
    uint32_t kv_end;                  /* end of the KV chain, rows rounded up to 32 */
    uint64_t tok_hash;                /* caller's hash of tokens[0..rows) */
    char tail_name[64];
    uint64_t tail_len;
    uint32_t tail_crc;
    uint32_t n_kv;
    p36_ckpt_kvfile *kv;              /* n_kv entries, owned by this struct */
    char dir[512];                    /* the store directory, files are <dir>/<name> */
} p36_ckpt_info;

/* Opens (creates) the store, removes temporary and unreferenced files, remembers the committed state.  NULL on failure, err filled. */
p36_ckpt_store *p36_ckpt_open(const char *root, uint32_t slot, uint32_t il_start, uint32_t il_end, char *err, size_t errlen);
/* Drains the writer and frees the store. */
void p36_ckpt_close(p36_ckpt_store *st);
/* Queue one checkpoint.  KV part covers rows [kv_from, kv_to) and may be empty (kv_len 0, kv_from == kv_to == committed kv_end).
 * Returns 0 queued (the store now owns kv_buf and tail_buf and frees them), 1 busy (caller keeps and frees the buffers, nothing written),
 * -1 refused (kv_from is not the committed kv_end, or kv_end - 32 when the committed position is not a multiple of 32, or bad arguments).  The tail is mandatory. */
int p36_ckpt_submit(p36_ckpt_store *st, uint32_t kv_from, uint32_t kv_to, void *kv_buf, size_t kv_len,
                    void *tail_buf, size_t tail_len, uint32_t rows, uint64_t tok_hash);
/* Waits until the writer is idle.  Returns 0 if the last checkpoint committed, 1 if it failed (error in last_err). */
int p36_ckpt_wait(p36_ckpt_store *st);
/* Committed state as the writer knows it. */
void p36_ckpt_committed(p36_ckpt_store *st, uint32_t *rows, uint32_t *kv_end, uint64_t *bytes_on_disk);
const char *p36_ckpt_last_err(p36_ckpt_store *st);
/* Token hash of the committed checkpoint (0 when nothing is stored) and the hash function the callers use: FNV-1a 64 over the int32 tokens. */
uint64_t p36_ckpt_committed_hash(p36_ckpt_store *st);
/* True while the writer works on a checkpoint (a submit would be refused as busy). */
bool p36_ckpt_busy(p36_ckpt_store *st);
/* True when the last commit failed (disk full, I/O error): callers should stop queueing checkpoints for this store until a retry succeeds. */
bool p36_ckpt_failed(p36_ckpt_store *st);
uint64_t p36_ckpt_hash_tokens(const int32_t *tokens, size_t n);
/* Drops everything stored (a new conversation took the slot).  Waits for the writer first. */
void p36_ckpt_reset(p36_ckpt_store *st);

/* Reads the manifest of a store directory and checks it.  verify_crc also reads every file and checks CRC32 (restore path); without it only sizes.
 * 0 ok, 1 nothing stored, -1 corrupt or does not match (err filled). */
int p36_ckpt_load(const char *root, uint32_t slot, uint32_t il_start, uint32_t il_end, bool verify_crc, p36_ckpt_info *out, char *err, size_t errlen);
void p36_ckpt_info_free(p36_ckpt_info *info);
/* Disk budget.  root_bytes: size of everything under root.  evict_stale: while the total is at or over cap_bytes, remove the slot directory with the oldest modification time
 * whose slot is not in live_mask (bit k = slot k is open in this process).  Returns the total after eviction.  cap_bytes 0 = no cap. */
uint64_t p36_ckpt_root_bytes(const char *root);
uint64_t p36_ckpt_evict_stale(const char *root, uint32_t live_mask, uint64_t cap_bytes);
/* Called by the writer thread after a checkpoint was committed (manifest renamed, old tail removed), outside the store's lock. */
typedef void (*p36_ckpt_commit_cb)(void *user, uint32_t slot, uint32_t il_start, uint32_t il_end);
void p36_ckpt_set_commit_cb(p36_ckpt_store *st, p36_ckpt_commit_cb cb, void *user);
/* Removes every file of a slot directory that its manifest does not list (replica side, after a new manifest arrived). */
void p36_ckpt_prune(const char *root, uint32_t slot, uint32_t il_start, uint32_t il_end);
/* Removes a slot's store from disk. */
void p36_ckpt_remove(const char *root, uint32_t slot, uint32_t il_start, uint32_t il_end);

uint32_t p36_crc32(uint32_t crc, const void *buf, size_t len);

/* Test hooks: _exit(9) at the n-th I/O step of the next checkpoint (1-based, 0 = off), and an artificial delay in ms before each commit. */
void p36_ckpt_test_fault(p36_ckpt_store *st, int fault_step);
void p36_ckpt_test_delay_ms(p36_ckpt_store *st, int ms);
#endif
