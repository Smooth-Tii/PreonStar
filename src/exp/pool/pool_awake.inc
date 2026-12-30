/* pool_awake.h, read at the end of src/p36_rpc.c */
static int64_t pool_last_frame;             /* atomic, us: when a socket was ready the last time, any thread */

static int64_t pool_us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (int64_t)t.tv_sec * 1000000 + t.tv_nsec / 1000; }

static int pool_awake_us(void) {
    static int us = -1;                     /* atomic */
    int v = __atomic_load_n(&us, __ATOMIC_RELAXED);
    if (v >= 0) return v;
    const char *s = getenv("P36_RPC_SPIN_US");
    v = s && *s ? atoi(s) : 50000;
    v = v < 0 ? 0 : v > 100000 ? 100000 : v;
    __atomic_store_n(&us, v, __ATOMIC_RELAXED);
    return v;
}

bool pool_awake(void) {
    if (pool_us() - __atomic_load_n(&pool_last_frame, __ATOMIC_RELAXED) >= pool_awake_us()) return false;
#if defined(__x86_64__)
    for (int i = 0; i < 32; i++) __builtin_ia32_pause();
#endif
    return true;
}

int pool_poll_awake(struct pollfd *p, nfds_t n, int ms) {
    const int64_t end = pool_us() + (int64_t)ms * 1000;
    int r = poll(p, n, 0);
    while (r == 0 && (ms < 0 || pool_us() < end) && pool_awake()) r = poll(p, n, 0);
    if (r > 0) __atomic_store_n(&pool_last_frame, pool_us(), __ATOMIC_RELAXED);
    return r;
}

int pool_poll(struct pollfd *p, nfds_t n, int ms) {
    const int64_t end = pool_us() + (int64_t)ms * 1000;
    int r = pool_poll_awake(p, n, ms);
    const int64_t left = ms < 0 ? 1 : end - pool_us();
    if (r != 0 || left <= 0) return r;
    r = poll(p, n, ms < 0 ? -1 : (int)((left + 999) / 1000));
    if (r > 0) __atomic_store_n(&pool_last_frame, pool_us(), __ATOMIC_RELAXED);
    return r;
}
