/* The socket of a stage worker, with two threads. One reads the next frames while the GPU works on this one, the other sends a large
 * reply while the GPU works on the next frame. A prefill step is about 17 MB each way, and without the threads the GPU waits for it.
 *
 * Frames lie in one arena. The caller picks one (src/p36_qstage_pick.h), runs it, and gives its bytes back with qs_io_done. The
 * reader only writes where no frame lies. A full arena stops the reader, and TCP then holds the coordinator back. The order of the
 * frames that run, and of the replies, is the caller's: the threads only change when bytes move. No engine in here. */
#ifndef P36_QSTAGE_IO_H
#define P36_QSTAGE_IO_H

#include <arpa/inet.h>
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>

#include "p36_rpc.h"
#include "pool_awake.h"
#include "p36_qstage_pick.h"
#include "p36_qstage_proto_v3.h"

#define QS_QUEUE_MAX 16
#define QS_RECENT 4u                        /* a decode step among the last 4 frames: another user is decoding */

typedef struct { size_t off, len; uint32_t type; } qs_frame;

typedef struct {
    int fd;
    uint8_t *arena;
    size_t cap;
    bool in_order;                          /* protocol version 1 */
    pthread_t reader, sender;
    pthread_mutex_t mu;                     /* never held during a socket call or a forward */
    pthread_cond_t cv;
    qs_frame q[QS_QUEUE_MAX];               /* in order of arrival. The picked frame stays until qs_io_done */
    qs_qent pq[QS_QUEUE_MAX];
    int n;
    bool reading, full, closed;             /* the reader: takes a frame, waits for room, has ended */
    uint32_t since_decode;                  /* frames since the last decode step, at most QS_RECENT */
    const void *out; size_t out_len; uint32_t out_type;   /* for the sender, out NULL = it is idle */
    int failed;                             /* the sender */
    int stop;                               /* atomic: the socket calls ask for it */
} qs_io;

/* Room for len bytes that touches none of the n frames. */
static inline bool qs_io_gap(const qs_frame *q, int n, size_t cap, size_t len, size_t *off) {
    size_t at = 0;
    for (int i = 0; i < n; i++)
        if (at < q[i].off + q[i].len && q[i].off < at + len) { at = q[i].off + q[i].len; i = -1; }   /* behind this one, and look again */
    *off = at;
    return len <= cap && at <= cap - len;
}

/* Wait for the next frame and read its payload length from the frame header, which stays in the socket. False = closed or broken.
 * The first byte may take any time, the rest of the header QS_HEADER_MS. */
#define QS_HEADER_MS 120000                 /* the limit of p36_rpc_recv for one frame */
static inline bool qs_io_frame_len(int fd, size_t *len) {
    struct pollfd p = { fd, POLLIN, 0 };
    while (pool_poll(&p, 1, -1) < 0) if (errno != EINTR) return false;
    for (int ms = 0; ms < QS_HEADER_MS; ms++) {
        uint32_t hdr[3];
        struct pollfd gone = { fd, POLLRDHUP, 0 };
        const bool end = poll(&gone, 1, 0) > 0;   /* closed by either side. Asked first: what came before that is there now */
        const ssize_t r = recv(fd, hdr, sizeof(hdr), MSG_PEEK | MSG_DONTWAIT);
        if (r == (ssize_t)sizeof(hdr)) { *len = ntohl(hdr[2]); return true; }
        if (end || r == 0 || (r < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK)) return false;
        (void)poll(NULL, 0, 1);             /* the socket stays readable, so poll cannot wait for the other bytes */
    }
    return false;
}

static inline int qs_io_stopped(void *io) { return __atomic_load_n(&((qs_io *)io)->stop, __ATOMIC_ACQUIRE); }

static void *qs_io_reader(void *arg) {
    qs_io *io = (qs_io *)arg;
    const p36_rpc_opts o = { .cancel = qs_io_stopped, .cancel_ud = io };
    size_t need = 0, off = 0;
    while (qs_io_frame_len(io->fd, &need)) {
        if (need > io->cap) { fprintf(stderr, "p36-qstage: a frame of %zu bytes is too large\n", need); break; }
        pthread_mutex_lock(&io->mu);
        io->reading = true;
        while (!io->stop && (io->n == QS_QUEUE_MAX || !qs_io_gap(io->q, io->n, io->cap, need, &off))) {
            io->full = true;
            pthread_cond_broadcast(&io->cv);
            pthread_cond_wait(&io->cv, &io->mu);
        }
        io->full = false;
        const bool stop = io->stop != 0;
        pthread_mutex_unlock(&io->mu);
        if (stop) break;
        uint32_t type = 0; size_t len = 0;
        const int r = p36_rpc_recv(io->fd, &type, io->arena + off, need, &len, &o);
        if (r != 0) { if (!qs_io_stopped(io)) fprintf(stderr, "p36-qstage: receive failed: %s\n", p36_rpc_strerror(r)); break; }
        qs3_step h; memset(&h, 0, sizeof(h));
        if (type == QS3_STEP && len >= sizeof(h)) memcpy(&h, io->arena + off, sizeof(h));
        pthread_mutex_lock(&io->mu);
        io->q[io->n] = (qs_frame){ off, len, type };
        io->pq[io->n] = (qs_qent){ .type = type == QS3_STEP ? type : 0u, .slot = h.slot, .flags = h.flags };   /* 0: nothing overtakes it */
        io->n++;
        io->reading = false;
        pthread_cond_broadcast(&io->cv);
        pthread_mutex_unlock(&io->mu);
    }
    pthread_mutex_lock(&io->mu);
    io->closed = true;
    io->reading = false;
    pthread_cond_broadcast(&io->cv);
    pthread_mutex_unlock(&io->mu);
    return NULL;
}

static void *qs_io_sender(void *arg) {
    qs_io *io = (qs_io *)arg;
    const p36_rpc_opts o = { .cancel = qs_io_stopped, .cancel_ud = io };
    pthread_mutex_lock(&io->mu);
    for (;;) {
        while (!io->out && !io->stop) pthread_cond_wait(&io->cv, &io->mu);
        if (!io->out) break;
        pthread_mutex_unlock(&io->mu);
        const int r = p36_rpc_send(io->fd, io->out_type, io->out, io->out_len, &o);
        pthread_mutex_lock(&io->mu);
        if (r != 0) io->failed = r;
        io->out = NULL;
        pthread_cond_broadcast(&io->cv);
    }
    pthread_mutex_unlock(&io->mu);
    return NULL;
}

/* A prefill step would run next, but another user decodes and more is on the wire: take that first. Otherwise a decode step right
 * behind a half received prefill step waits for a whole forward. mu held. */
static inline void qs_io_look_again(qs_io *io) {
    while (io->since_decode < QS_RECENT && !io->closed && !io->failed && !io->full && io->n < QS_QUEUE_MAX &&
           io->pq[0].skipped < QS_PICK_AGING && !qs_has_runnable_prio(io->pq, io->n)) {
        struct pollfd p = { io->fd, POLLIN, 0 };
        if (!io->reading && poll(&p, 1, 0) != 1) return;   /* nothing there */
        struct timespec t; clock_gettime(CLOCK_REALTIME, &t);
        t.tv_nsec += 1000000L; if (t.tv_nsec >= 1000000000L) { t.tv_sec++; t.tv_nsec -= 1000000000L; }
        (void)pthread_cond_timedwait(&io->cv, &io->mu, &t);
    }
}

/* Wait for a frame and pick the one that runs next. -1 = the connection is gone. */
static inline int qs_io_next(qs_io *io) {
    int k = -1;
    pthread_mutex_lock(&io->mu);
    while (io->n == 0 && !io->closed && !io->failed) {
        pthread_mutex_unlock(&io->mu);      /* this thread computes the next step, so its core stays awake too */
        const bool again = pool_awake();
        pthread_mutex_lock(&io->mu);
        if (!again && io->n == 0 && !io->closed && !io->failed) pthread_cond_wait(&io->cv, &io->mu);
    }
    if (!io->closed && !io->failed && !io->in_order) qs_io_look_again(io);
    if (!io->closed && !io->failed) {
        const bool due = io->pq[0].skipped >= QS_PICK_AGING;
        k = io->in_order ? 0 : qs_pick(io->pq, io->n);
        /* Prefill steps that wait together get old together. One of them runs now, the others start again, or all of them would run
         * before the next decode step. */
        if (due) for (int i = 0; i < io->n; i++) io->pq[i].skipped = 0u;
        if (io->pq[k].flags & QS_PICK_F_PRIO) io->since_decode = 0u;
        else if (io->since_decode < QS_RECENT) io->since_decode++;
    }
    pthread_mutex_unlock(&io->mu);
    return k;
}

/* Frame k has run, its bytes are free. */
static inline void qs_io_done(qs_io *io, int k) {
    pthread_mutex_lock(&io->mu);
    io->n--;
    memmove(io->q + k, io->q + k + 1, (size_t)(io->n - k) * sizeof(io->q[0]));
    memmove(io->pq + k, io->pq + k + 1, (size_t)(io->n - k) * sizeof(io->pq[0]));
    io->full = false;
    pthread_cond_broadcast(&io->cv);
    pthread_mutex_unlock(&io->mu);
}

/* Send behind every reply before it. later: the sender thread does it, and buf must stay as it is until the next qs_io_send returns. */
static inline bool qs_io_send(qs_io *io, uint32_t type, const void *buf, size_t len, bool later) {
    pthread_mutex_lock(&io->mu);
    while (io->out) pthread_cond_wait(&io->cv, &io->mu);
    const bool ok = io->failed == 0;
    if (ok && later) { io->out_type = type; io->out_len = len; io->out = buf; pthread_cond_broadcast(&io->cv); }
    pthread_mutex_unlock(&io->mu);
    return ok && (later || p36_rpc_send(io->fd, type, buf, len, NULL) == 0);
}

static inline void qs_io_stop(qs_io *io, bool reader, bool sender) {
    pthread_mutex_lock(&io->mu);
    while (sender && io->out && !io->closed) pthread_cond_wait(&io->cv, &io->mu);   /* the last reply still goes out */
    __atomic_store_n(&io->stop, 1, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&io->cv);
    pthread_mutex_unlock(&io->mu);
    shutdown(io->fd, SHUT_RDWR);            /* wakes the reader */
    if (reader) pthread_join(io->reader, NULL);
    if (sender) pthread_join(io->sender, NULL);
    pthread_mutex_destroy(&io->mu); pthread_cond_destroy(&io->cv);
}

static inline bool qs_io_start(qs_io *io, int fd, uint8_t *arena, size_t cap, bool in_order) {
    memset(io, 0, sizeof(*io));
    io->fd = fd; io->arena = arena; io->cap = cap; io->in_order = in_order; io->since_decode = QS_RECENT;
    pthread_mutex_init(&io->mu, NULL); pthread_cond_init(&io->cv, NULL);
    const bool sender = pthread_create(&io->sender, NULL, qs_io_sender, io) == 0;
    const bool reader = sender && pthread_create(&io->reader, NULL, qs_io_reader, io) == 0;
    if (!reader) qs_io_stop(io, false, sender);
    return reader;
}

#endif
