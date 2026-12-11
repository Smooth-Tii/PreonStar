#define _POSIX_C_SOURCE 200809L
#include "p36_power_hint.h"

#include <arpa/inet.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

enum {
    PH_MODE_OFF = 0,
    PH_MODE_LISTENER = 1,
    PH_MODE_SYSFS = 2
};

#define PH_MAX_POLICIES 64

typedef struct {
    char path[512];
    char orig_gov[64];
    size_t orig_len;
} ph_policy;

static pthread_mutex_t g_ph_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_ph_cv = PTHREAD_COND_INITIALIZER;
static bool g_ph_inited = false;
static bool g_ph_shutdown = false;
static bool g_ph_thread_started = false;
static pthread_t g_ph_thread;

static int g_ph_mode = PH_MODE_OFF;
static int g_ph_fd = -1;
static struct sockaddr_in g_ph_dst;
static char g_ph_inst[64];
static uint64_t g_ph_seq = 0;

static bool g_ph_busy = false;
static uint64_t g_ph_last_active_ns = 0;
static uint64_t g_ph_last_busy_ns = 0;
static uint64_t g_ph_idle_ns = 60ULL * 1000000000ULL;

static ph_policy g_ph_pol[PH_MAX_POLICIES];
static int g_ph_npol = 0;
static bool g_ph_sysfs_perf = false;

static struct sigaction g_ph_old_sigint;
static struct sigaction g_ph_old_sigterm;
static volatile sig_atomic_t g_ph_sig_installed = 0;

static uint64_t ph_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static bool ph_proc_udp_has_port(const char *proc_path, uint16_t port) {
    FILE *f = fopen(proc_path, "r");
    if (!f) return false;
    char line[512];
    char needle[16];
    snprintf(needle, sizeof(needle), ":%04X", (unsigned)port);
    bool found = false;
    if (fgets(line, sizeof(line), f)) { /* skip header */ }
    while (fgets(line, sizeof(line), f)) {
        char *colon = strchr(line, ':');
        if (!colon) continue;
        char local_addr[128] = {0};
        char rem_addr[128] = {0};
        unsigned st = 0;
        if (sscanf(colon + 1, " %127s %127s %x", local_addr, rem_addr, &st) == 3) {
            if (st == 0x07u && strstr(local_addr, needle) != NULL) {
                found = true;
                break;
            }
        }
    }
    fclose(f);
    return found;
}

static bool ph_listener_active(uint16_t port) {
    return ph_proc_udp_has_port("/proc/net/udp", port) ||
           ph_proc_udp_has_port("/proc/net/udp6", port);
}

static int ph_scan_sysfs_policies(void) {
    const char *base = "/sys/devices/system/cpu/cpufreq";
    DIR *d = opendir(base);
    if (!d) return 0;
    int n = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL && n < PH_MAX_POLICIES) {
        if (strncmp(de->d_name, "policy", 6) != 0) continue;
        char path[512];
        snprintf(path, sizeof(path), "%s/%s/scaling_governor", base, de->d_name);
        if (access(path, W_OK) != 0) continue;
        int fd = open(path, O_RDONLY);
        if (fd < 0) continue;
        char buf[64];
        ssize_t r = read(fd, buf, sizeof(buf) - 1);
        close(fd);
        if (r <= 0) continue;
        buf[r] = '\0';
        while (r > 0 && (buf[r - 1] == '\n' || buf[r - 1] == '\r' || buf[r - 1] == ' ')) {
            buf[--r] = '\0';
        }
        if (r == 0) continue;
        snprintf(g_ph_pol[n].path, sizeof(g_ph_pol[n].path), "%s", path);
        snprintf(g_ph_pol[n].orig_gov, sizeof(g_ph_pol[n].orig_gov), "%s", buf);
        g_ph_pol[n].orig_len = (size_t)r;
        n++;
    }
    closedir(d);
    return n;
}

static void ph_send_udp(const char *msg) {
    if (g_ph_fd < 0 || !msg) return;
    size_t len = strlen(msg);
    (void)sendto(g_ph_fd, msg, len, MSG_DONTWAIT,
                 (const struct sockaddr *)&g_ph_dst, sizeof(g_ph_dst));
}

static void ph_write_sysfs_perf(bool perf) {
    for (int i = 0; i < g_ph_npol; i++) {
        int fd = open(g_ph_pol[i].path, O_WRONLY);
        if (fd < 0) continue;
        const char *val = perf ? "performance" : g_ph_pol[i].orig_gov;
        size_t len = perf ? 11u : g_ph_pol[i].orig_len;
        ssize_t w = write(fd, val, len);
        (void)w;
        close(fd);
    }
    g_ph_sysfs_perf = perf;
}

static void ph_signal_handler(int sig) {
    if (g_ph_mode == PH_MODE_LISTENER && g_ph_fd >= 0 && g_ph_busy) {
        char msg[96];
        int n = snprintf(msg, sizeof(msg), "IDLE %s", g_ph_inst);
        if (n > 0) {
            (void)sendto(g_ph_fd, msg, (size_t)n, MSG_DONTWAIT,
                         (const struct sockaddr *)&g_ph_dst, sizeof(g_ph_dst));
        }
    } else if (g_ph_mode == PH_MODE_SYSFS && g_ph_sysfs_perf) {
        ph_write_sysfs_perf(false);
    }
    struct sigaction *old = (sig == SIGINT) ? &g_ph_old_sigint : &g_ph_old_sigterm;
    if (old->sa_handler != SIG_DFL && old->sa_handler != SIG_IGN && old->sa_handler != NULL) {
        old->sa_handler(sig);
    } else {
        signal(sig, SIG_DFL);
        raise(sig);
    }
}

static void *ph_ticker_main(void *arg) {
    (void)arg;
    pthread_mutex_lock(&g_ph_mu);
    while (!g_ph_shutdown) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_sec += 1;
        pthread_cond_timedwait(&g_ph_cv, &g_ph_mu, &ts);
        if (g_ph_shutdown) break;
        uint64_t now = ph_now_ns();
        if (g_ph_mode == PH_MODE_LISTENER) {
            if (g_ph_busy && (now - g_ph_last_active_ns >= 2000000000ULL)) {
                char msg[96];
                snprintf(msg, sizeof(msg), "ACTIVE %s %llu",
                         g_ph_inst, (unsigned long long)(++g_ph_seq));
                ph_send_udp(msg);
                g_ph_last_active_ns = now;
            }
        } else if (g_ph_mode == PH_MODE_SYSFS) {
            if (!g_ph_busy && g_ph_sysfs_perf && (now - g_ph_last_busy_ns >= g_ph_idle_ns)) {
                ph_write_sysfs_perf(false);
            }
        }
    }
    pthread_mutex_unlock(&g_ph_mu);
    return NULL;
}

static void ph_init_locked(const char *role) {
    if (g_ph_inited) return;
    g_ph_inited = true;

    const char *env = getenv("P36_POWER_HINT");
    const char *mode_s = (env && env[0]) ? env : "auto";
    if (strcmp(mode_s, "off") == 0 || strcmp(mode_s, "0") == 0) {
        g_ph_mode = PH_MODE_OFF;
        return;
    }

    uint16_t port = 47800;
    const char *pe = getenv("P36_POWER_HINT_PORT");
    if (pe && pe[0]) {
        int pv = atoi(pe);
        if (pv > 0 && pv <= 65535) port = (uint16_t)pv;
    }

    const char *ie = getenv("P36_POWER_HINT_IDLE_S");
    if (ie && ie[0]) {
        int iv = atoi(ie);
        if (iv >= 0) g_ph_idle_ns = (uint64_t)iv * 1000000000ULL;
    }

    const char *nm = getenv("P36_POWER_HINT_NAME");
    if (nm && nm[0]) {
        snprintf(g_ph_inst, sizeof(g_ph_inst), "%s", nm);
    } else {
        snprintf(g_ph_inst, sizeof(g_ph_inst), "p36-%ld", (long)getpid());
    }

    bool listener_up = ph_listener_active(port);
    int want = PH_MODE_OFF;
    if (strcmp(mode_s, "listener") == 0) {
        want = PH_MODE_LISTENER;
    } else if (strcmp(mode_s, "sysfs") == 0) {
        if (listener_up) {
            fprintf(stderr, "p36: power hint sysfs refused (listener active on :%u, one owner only)\n",
                    (unsigned)port);
            want = PH_MODE_OFF;
        } else {
            want = PH_MODE_SYSFS;
        }
    } else {
        /* auto: only the listener, which just sends UDP to localhost. Writing the system-wide cpufreq
         * governor changes the host for every process, so it needs the explicit P36_POWER_HINT=sysfs opt-in
         * (as root, auto used to do it silently). */
        want = listener_up ? PH_MODE_LISTENER : PH_MODE_OFF;
        if (!listener_up)
            fprintf(stderr, "p36: power hint off (auto: no listener on :%u; P36_POWER_HINT=sysfs manages cpufreq)\n",
                    (unsigned)port);
    }

    if (want == PH_MODE_LISTENER) {
        int fd = socket(AF_INET, SOCK_DGRAM, 0);
        if (fd >= 0) {
            int fl = fcntl(fd, F_GETFL, 0);
            if (fl >= 0) fcntl(fd, F_SETFL, fl | O_NONBLOCK);
            memset(&g_ph_dst, 0, sizeof(g_ph_dst));
            g_ph_dst.sin_family = AF_INET;
            g_ph_dst.sin_port = htons(port);
            g_ph_dst.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            g_ph_fd = fd;
            g_ph_mode = PH_MODE_LISTENER;
            fprintf(stderr, "p36: power hint listener (127.0.0.1:%u, inst %s%s%s)\n",
                    (unsigned)port, g_ph_inst,
                    (role && role[0]) ? ", " : "",
                    (role && role[0]) ? role : "");
        } else {
            fprintf(stderr, "p36: power hint off (UDP socket failed: %s)\n", strerror(errno));
            g_ph_mode = PH_MODE_OFF;
        }
    } else if (want == PH_MODE_SYSFS) {
        g_ph_npol = ph_scan_sysfs_policies();
        if (g_ph_npol > 0) {
            g_ph_mode = PH_MODE_SYSFS;
            fprintf(stderr, "p36: power hint sysfs (%d policies, idle %llus%s%s)\n",
                    g_ph_npol, (unsigned long long)(g_ph_idle_ns / 1000000000ULL),
                    (role && role[0]) ? ", " : "",
                    (role && role[0]) ? role : "");
        } else {
            g_ph_mode = PH_MODE_OFF;
            fprintf(stderr, "p36: power hint off (no listener on :%u and cpufreq sysfs not writable)\n",
                    (unsigned)port);
        }
    }

    if (g_ph_mode != PH_MODE_OFF) {
        atexit(p36_power_hint_shutdown);
        if (!g_ph_sig_installed) {
            struct sigaction sa;
            memset(&sa, 0, sizeof(sa));
            sa.sa_handler = ph_signal_handler;
            sigemptyset(&sa.sa_mask);
            sigaction(SIGINT, &sa, &g_ph_old_sigint);
            sigaction(SIGTERM, &sa, &g_ph_old_sigterm);
            g_ph_sig_installed = 1;
        }
        if (pthread_create(&g_ph_thread, NULL, ph_ticker_main, NULL) == 0) {
            g_ph_thread_started = true;
        }
    }
}

void p36_power_hint_init(const char *role) {
    pthread_mutex_lock(&g_ph_mu);
    ph_init_locked(role);
    pthread_mutex_unlock(&g_ph_mu);
}

void p36_power_hint_busy(bool busy) {
    pthread_mutex_lock(&g_ph_mu);
    if (!g_ph_inited) ph_init_locked(NULL);
    if (g_ph_shutdown || g_ph_mode == PH_MODE_OFF) {
        pthread_mutex_unlock(&g_ph_mu);
        return;
    }
    uint64_t now = ph_now_ns();
    if (busy) {
        g_ph_last_busy_ns = now;
        if (!g_ph_busy) {
            g_ph_busy = true;
            if (g_ph_mode == PH_MODE_LISTENER) {
                char msg[96];
                snprintf(msg, sizeof(msg), "ACTIVE %s %llu",
                         g_ph_inst, (unsigned long long)(++g_ph_seq));
                ph_send_udp(msg);
                g_ph_last_active_ns = now;
            } else if (g_ph_mode == PH_MODE_SYSFS && !g_ph_sysfs_perf) {
                ph_write_sysfs_perf(true);
            }
        } else if (g_ph_mode == PH_MODE_LISTENER &&
                   (now - g_ph_last_active_ns >= 2000000000ULL)) {
            char msg[96];
            snprintf(msg, sizeof(msg), "ACTIVE %s %llu",
                     g_ph_inst, (unsigned long long)(++g_ph_seq));
            ph_send_udp(msg);
            g_ph_last_active_ns = now;
        }
    } else {
        if (g_ph_busy) {
            g_ph_busy = false;
            g_ph_last_busy_ns = now;
            if (g_ph_mode == PH_MODE_LISTENER) {
                char msg[96];
                snprintf(msg, sizeof(msg), "IDLE %s", g_ph_inst);
                ph_send_udp(msg);
            }
        }
    }
    pthread_mutex_unlock(&g_ph_mu);
}

void p36_power_hint_shutdown(void) {
    pthread_mutex_lock(&g_ph_mu);
    if (!g_ph_inited || g_ph_shutdown) {
        pthread_mutex_unlock(&g_ph_mu);
        return;
    }
    g_ph_shutdown = true;
    bool was_busy = g_ph_busy;
    g_ph_busy = false;
    bool join_thr = g_ph_thread_started;
    g_ph_thread_started = false;
    pthread_cond_broadcast(&g_ph_cv);
    pthread_mutex_unlock(&g_ph_mu);

    if (join_thr) pthread_join(g_ph_thread, NULL);

    pthread_mutex_lock(&g_ph_mu);
    if (g_ph_mode == PH_MODE_LISTENER && g_ph_fd >= 0) {
        if (was_busy) {
            char msg[96];
            snprintf(msg, sizeof(msg), "IDLE %s", g_ph_inst);
            ph_send_udp(msg);
        }
        close(g_ph_fd);
        g_ph_fd = -1;
    } else if (g_ph_mode == PH_MODE_SYSFS && g_ph_sysfs_perf) {
        ph_write_sysfs_perf(false);
    }
    pthread_mutex_unlock(&g_ph_mu);
}
