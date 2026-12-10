/* Checkpoint replication to a warm spare (operator 2026-12-03: "copy checkpoints in warm node config").
 * The primary worker's store calls p36_ckpt_rep_notify() after every commit; a sender thread copies the files of that slot that the spare does not have yet (KV parts, the new tail),
 * then the manifest, over a TCP connection of the RPC framing (optional shared-secret handshake, no encryption).  The spare runs a receiver that writes tmp, fsync, rename in the same
 * order as the store itself and prunes what the new manifest no longer lists.  A replication failure never touches the service: the next commit retries and resends what is missing.
 * Files are identified by name, length and CRC32 from the manifest, so a slot that started over (same KV part name, new content) is resent.
 */
#ifndef P36_CKPT_REP_H
#define P36_CKPT_REP_H
#include <stddef.h>
#include <stdint.h>

typedef struct p36_ckpt_rep p36_ckpt_rep;

/* Sender: copies the stores under `root` to host:port.  NULL on failure to start the thread (the connection itself is made lazily and retried). */
p36_ckpt_rep *p36_ckpt_rep_sender_open(const char *root, const char *host, int port, const uint8_t *secret, size_t secret_len);
/* A commit happened in the store of (slot, il_start, il_end): replicate it. Cheap, returns at once. */
void p36_ckpt_rep_notify(p36_ckpt_rep *r, uint32_t slot, uint32_t il_start, uint32_t il_end);
void p36_ckpt_rep_sender_close(p36_ckpt_rep *r);
/* Number of commits the spare acknowledged so far (for tests and logs). */
int p36_ckpt_rep_acked(p36_ckpt_rep *r);

/* Receiver: listens on ip:port and writes into `root`; cap_bytes > 0 drops the oldest other slot stores when over.  Returns a handle, NULL on failure. */
p36_ckpt_rep *p36_ckpt_rep_receiver_open(const char *root, const char *ip, int port, const uint8_t *secret, size_t secret_len, uint64_t cap_bytes);
void p36_ckpt_rep_receiver_close(p36_ckpt_rep *r);
#endif
