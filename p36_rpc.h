#ifndef P36_RPC_H
#define P36_RPC_H

/* TCP transport for stage-to-stage RPC.  CPU only, no GPU dependency.
 * Frame: 12 bytes network order [magic, type, payload_bytes], then payload.
 * One message = one sendmsg() when the kernel accepts all bytes at once;
 * a partial write is finished with further sendmsg calls.  Send honours the
 * same deadline and cancel callback as receive (poll POLLOUT, MSG_DONTWAIT).
 * After ANY send error the connection must be closed: E_STREAM_BROKEN says
 * bytes were already written, so the peer would parse a torn frame.  Boundary payloads use native byte order
 * (both ends must be little-endian x86_64); HELLO words and the
 * frame header are network order. */

#include <stddef.h>
#include <stdint.h>
#include "p36_rpc_boundary.h"

#define P36_RPC_FRAME_BYTES   12u
#define P36_RPC_MAX_PAYLOAD   (64u * 1024u * 1024u)
#define P36_RPC_DEFAULT_DEADLINE_MS 120000

enum {
    P36_RPC_MSG_HELLO = 1, P36_RPC_MSG_ERROR = 2, P36_RPC_MSG_WORK = 3,
    P36_RPC_MSG_RESULT = 4, P36_RPC_MSG_FREE = 5, P36_RPC_MSG_AUTH = 8
};

/* All functions return 0 on success or a negative P36_RPC_E_* code. */
enum {
    P36_RPC_OK = 0,
    P36_RPC_E_IO = -1,          /* socket error, see errno */
    P36_RPC_E_BAD_MAGIC = -2,
    P36_RPC_E_TOO_BIG = -3,     /* frame length > P36_RPC_MAX_PAYLOAD */
    P36_RPC_E_CLOSED = -4,      /* peer closed cleanly between frames */
    P36_RPC_E_TRUNCATED = -5,   /* peer closed in the middle of a frame */
    P36_RPC_E_TIMEOUT = -6,
    P36_RPC_E_CANCELLED = -7,
    P36_RPC_E_CAPACITY = -8,    /* payload larger than caller buffer (drained) */
    P36_RPC_E_BAD_ARG = -9,
    P36_RPC_E_HELLO_SIZE = -10,
    P36_RPC_E_VERSION = -11,
    P36_RPC_E_FINGERPRINT = -12,
    P36_RPC_E_DIMS = -13,
    P36_RPC_E_RANGE = -14,
    P36_RPC_E_STREAM_BROKEN = -15, /* send timed out, was cancelled or failed AFTER some
                                      bytes were written: the stream is mid-frame, the
                                      caller MUST close the connection */
    P36_RPC_E_AUTH = -16           /* the two sides disagree on authentication, or the shared secret did not match */
};
const char *p36_rpc_strerror(int code);

typedef struct {
    int deadline_ms;                     /* whole-call budget, <=0 = default 120 s */
    int (*cancel)(void *ud);             /* nonzero aborts; polled every ~50 ms */
    void *cancel_ud;
} p36_rpc_opts;                          /* pass NULL for defaults */

/* Idle wait for the FIRST byte of the next message, used by every recv.
 * ms <= 0 waits forever (cancel callback still polled).  ms > 0 bounds it.
 * Once the first byte has arrived, the rest of the message is bounded by the
 * normal per-call deadline (opts.deadline_ms, default 120 s).  If this is never
 * called the old behaviour stands: one deadline covers the whole call.  The
 * setting is process-wide.  A worker waiting for work should call it with 0. */
void p36_rpc_set_idle_timeout_ms(int ms);

/* ---- sockets ---- */
/* Listen on ip:port (port 0 = ephemeral; actual port in *bound_port). Returns fd or negative code. */
int p36_rpc_listen(const char *ip, int port, int backlog, int *bound_port);
/* Accept with timeout_ms (<0 = block). Returns fd with options set, or negative code. */
int p36_rpc_accept(int listen_fd, int timeout_ms);
/* Connect with timeout. Returns fd with options set, or negative code. */
int p36_rpc_connect(const char *ip, int port, int timeout_ms);
/* TCP_NODELAY, SO_KEEPALIVE, FD_CLOEXEC. */
int p36_rpc_tune_socket(int fd);

/* ---- frames ---- */
int p36_rpc_send(int fd, uint32_t type, const void *payload, size_t len, const p36_rpc_opts *o);
/* Receives one frame into buf (capacity cap). *len gets the payload size.
 * On E_CAPACITY the payload is drained so the stream stays in sync. */
int p36_rpc_recv(int fd, uint32_t *type, void *buf, size_t cap, size_t *len, const p36_rpc_opts *o);

/* 64-bit FNV-1a over the file size, the whole GGUF header and tensor-info block and the last 1 MiB of a GGUF model
 * file; 0 if the path is not a readable GGUF v2/v3 file. Both sides of a pipeline compare it in HELLO. */
uint64_t p36_rpc_model_fingerprint(const char *path);

/* ---- HELLO ---- */
typedef struct {
    uint32_t version, n_logical_layer, n_embd, n_vocab;
    uint32_t loop_start, loop_end, loop_count;
    uint32_t il_start, il_end;          /* this stage owns [il_start, il_end) */
    uint32_t ctx_size, prefill_cap;
    uint32_t fingerprint_hi, fingerprint_lo;
    uint32_t flags;
    /* v2: a stage may own a second range (ring layout: coordinator holds the
     * prelude and the postlude, the worker holds the loop core).  il2_start ==
     * il2_end == 0 means no second range.  stage_id is this stage's position in
     * the pipeline (0 = coordinator), n_stages the pipeline length. */
    uint32_t il2_start, il2_end;
    uint32_t stage_id, n_stages;
} p36_rpc_hello;
#define P36_RPC_HELLO_WORDS 18u
#define P36_RPC_HELLO_BYTES (P36_RPC_HELLO_WORDS * 4u)
#define P36_RPC_HF_FP16_WIRE (1u << 0)
#define P36_RPC_HF_BATCH_MAX4 (1u << 1)
#define P36_RPC_HF_AUTH (1u << 4)         /* this side has a shared secret and will run the handshake */
#define P36_RPC_HF_HEAD_LOCAL (1u << 3)   /* single cut, the LM head and sampler run on the coordinator */
#define P36_RPC_HF_RING (1u << 2)   /* two-cut ring: the coordinator runs [0,6) and [42,48) plus the head, the worker the loop core */

void p36_rpc_hello_encode(const p36_rpc_hello *h, uint8_t out[P36_RPC_HELLO_BYTES]);
int  p36_rpc_hello_decode(const uint8_t *in, size_t len, p36_rpc_hello *h);
/* Checks version, fingerprint, model dims (layers/embd/vocab/loop), n_stages,
 * then that every range is valid, no range of one side overlaps a range of the
 * other, and the two sides touch (some range ends where a range of the other
 * starts) or together cover the whole model (the two-node ring). */
int  p36_rpc_hello_validate(const p36_rpc_hello *local, const p36_rpc_hello *peer);
int  p36_rpc_send_hello(int fd, const p36_rpc_hello *h, const p36_rpc_opts *o);

/* ---- optional shared-secret authentication (no encryption) ----
 * Both sides must either have a secret (they set P36_RPC_HF_AUTH in HELLO, p36_rpc_hello_validate refuses a difference with
 * P36_RPC_E_AUTH) or neither.  After the HELLOs were exchanged and validated the acceptor calls p36_rpc_auth_accept and the connector
 * p36_rpc_auth_connect on the same fd: a mutual HMAC-SHA256 challenge/response bound to both HELLOs.  The secret never crosses the wire.
 * A failure returns P36_RPC_E_AUTH (or a transport error); the caller closes the connection. */
void p36_rpc_sha256(const uint8_t *data, size_t len, uint8_t out[32]);
void p36_rpc_hmac_sha256(const uint8_t *key, size_t klen, const uint8_t *data, size_t len, uint8_t out[32]);
/* Reads the first line of a secret file (at most cap bytes, trailing white space removed). Returns the length or a negative code.
 * An empty file or a file that is readable by group or others is refused (returns P36_RPC_E_AUTH). */
int  p36_rpc_load_secret(const char *path, uint8_t *out, size_t cap);
int  p36_rpc_auth_accept(int fd, const uint8_t *secret, size_t slen, const p36_rpc_hello *local, const p36_rpc_hello *peer,
                         const p36_rpc_opts *o);
int  p36_rpc_auth_connect(int fd, const uint8_t *secret, size_t slen, const p36_rpc_hello *local, const p36_rpc_hello *peer,
                          const p36_rpc_opts *o);
int  p36_rpc_recv_hello(int fd, p36_rpc_hello *h, const p36_rpc_opts *o);

/* ---- step (boundary) messages ---- */
/* Sends header + row table + cur + blocks_normed in ONE sendmsg (FP32 is
 * zero-copy via iovecs; FP16 is packed into a temporary buffer first).
 * type is WORK or RESULT.  blocks_normed block b starts at + b*state_stride.
 * Decode (no P36_RPC_F_PREFILL): n_rows 1..4, n_tok == n_rows.  Prefill: n_rows 1,
 * n_tok 1..P36_RPC_MAX_TOK; vectors hold n_tok rows, state_stride >= n_tok*dim.
 * A message above P36_RPC_MAX_PAYLOAD returns P36_RPC_E_TOO_BIG and sends nothing. */
int p36_rpc_send_boundary(int fd, uint32_t type, const p36_rpc_boundary_hdr *hdr,
                          const p36_rpc_row_desc *rows, const float *cur,
                          const float *blocks_normed, uint32_t state_stride,
                          uint32_t dim, const p36_rpc_opts *o);
/* Receives one boundary message as raw bytes (hdr+rows+tensor) into buf.
 * Decode with p36_rpc_boundary_unpack(). */
int p36_rpc_recv_boundary(int fd, uint32_t *type, void *buf, size_t cap, size_t *len,
                          const p36_rpc_opts *o);

/* Test hook: number of sendmsg() syscalls issued by this library. */
extern unsigned long p36_rpc_sendmsg_calls;

#endif
