/* src/exp/pool/pool_awake.h: a wait stays awake for a while after a frame, and only then. The CPU time of the thread shows if it slept. */
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "pool_awake.h"

static double ms_of(clockid_t c) { struct timespec t; clock_gettime(c, &t); return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6; }
static void *late(void *fd) { usleep(8000); return write(*(int *)fd, "x", 1) == 1 ? NULL : fd; }

/* 0 = right, else the number of the step that failed. The setting is read once, so each has a process of its own. */
static int waits(const char *us, bool awake) {
    int fd[2];
    char b;
    setenv("P36_RPC_SPIN_US", us, 1);
    if (pipe(fd) != 0) return 1;
    struct pollfd p = { fd[0], POLLIN, 0 };
    double cpu = ms_of(CLOCK_THREAD_CPUTIME_ID), wall = ms_of(CLOCK_MONOTONIC);
    if (pool_poll(&p, 1, 40) != 0) return 2;                                                /* no frame yet: it sleeps the whole time */
    if (ms_of(CLOCK_THREAD_CPUTIME_ID) - cpu > 5.0 || ms_of(CLOCK_MONOTONIC) - wall < 39.0) return 3;
    if (write(fd[1], "x", 1) != 1 || pool_poll(&p, 1, 40) != 1 || read(fd[0], &b, 1) != 1) return 4;
    pthread_t t;
    if (pthread_create(&t, NULL, late, &fd[1]) != 0) return 5;
    cpu = ms_of(CLOCK_THREAD_CPUTIME_ID);
    if (pool_poll(&p, 1, -1) != 1) return 6;                                                /* 8 ms after a frame */
    cpu = ms_of(CLOCK_THREAD_CPUTIME_ID) - cpu;
    pthread_join(t, NULL);
    if (read(fd[0], &b, 1) != 1 || (awake ? cpu < 3.0 : cpu > 2.0)) return 7;
    cpu = ms_of(CLOCK_THREAD_CPUTIME_ID); wall = ms_of(CLOCK_MONOTONIC);
    if (pool_poll(&p, 1, 100) != 0) return 8;                                               /* awake for 20 ms, asleep for the rest */
    if (ms_of(CLOCK_THREAD_CPUTIME_ID) - cpu > 30.0 || ms_of(CLOCK_MONOTONIC) - wall < 99.0) return 9;
    close(fd[1]);
    return pool_poll(&p, 1, 40) == 1 && (p.revents & POLLHUP) ? 0 : 10;                     /* a closed connection ends the wait */
}

int main(void) {
    static const struct { const char *us; bool awake; } set[] = { { "20000", true }, { "0", false } };
    int bad = 0;
    for (unsigned i = 0; i < 2u; i++) {
        int step = -1;
        for (int go = 0; go < 3 && step != 0; go++) {   /* a busy host may miss a time */
            const pid_t pid = fork();
            if (pid == 0) _exit(waits(set[i].us, set[i].awake));
            int st = 0;
            step = pid > 0 && waitpid(pid, &st, 0) == pid && WIFEXITED(st) ? WEXITSTATUS(st) : -1;
        }
        if (step) { fprintf(stderr, "FAIL P36_RPC_SPIN_US=%s: step %d\n", set[i].us, step); bad = 1; }
    }
    if (!bad) printf("test_pool_awake: ok\n");
    return bad;
}
