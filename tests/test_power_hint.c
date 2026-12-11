/* CPU-only test of the P36_POWER_HINT listener and off modes (p36_power_hint.c).
 *
 * A UDP socket on 127.0.0.1 plays the listener.  In listener mode the hint must send
 * "ACTIVE <inst> <seq>" on the idle->busy edge and "IDLE <inst>" on the busy->idle edge.
 * In off mode it must send nothing.  The sysfs mode writes the cpufreq governor and is
 * not exercised here (it needs root on real hardware).
 *
 * usage: test_power_hint          listener mode
 *        test_power_hint off      off mode */
#define _POSIX_C_SOURCE 200809L
#include "../p36_power_hint.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

static int g_fail;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

/* Receive one datagram, waiting at most ~500 ms. Returns the length, or -1 on timeout. */
static int recv_msg(int fd, char *buf, size_t n) {
    ssize_t r = recv(fd, buf, n - 1, 0);
    if (r < 0) return -1;
    buf[r] = '\0';
    return (int)r;
}

int main(int argc, char **argv) {
    const int off = argc > 1 && strcmp(argv[1], "off") == 0;
    const unsigned short port = 47811;

    int fd = socket(AF_INET, SOCK_DGRAM, 0);
    CHECK(fd >= 0);
    struct sockaddr_in a;
    memset(&a, 0, sizeof(a));
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    CHECK(bind(fd, (struct sockaddr *)&a, sizeof(a)) == 0);
    struct timeval tv = {0, 500000};
    CHECK(setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) == 0);

    setenv("P36_POWER_HINT", off ? "off" : "listener", 1);
    setenv("P36_POWER_HINT_PORT", "47811", 1);
    setenv("P36_POWER_HINT_NAME", "unit", 1);

    char buf[128];
    p36_power_hint_init("test_power_hint");
    p36_power_hint_busy(true);
    if (off) {
        CHECK(recv_msg(fd, buf, sizeof(buf)) < 0);
        p36_power_hint_busy(false);
        CHECK(recv_msg(fd, buf, sizeof(buf)) < 0);
    } else {
        CHECK(recv_msg(fd, buf, sizeof(buf)) > 0);
        CHECK(strcmp(buf, "ACTIVE unit 1") == 0);
        /* a second busy(true) inside the 2 s refresh window sends nothing */
        p36_power_hint_busy(true);
        CHECK(recv_msg(fd, buf, sizeof(buf)) < 0);
        p36_power_hint_busy(false);
        CHECK(recv_msg(fd, buf, sizeof(buf)) > 0);
        CHECK(strcmp(buf, "IDLE unit") == 0);
        /* busy again starts a new sequence number */
        p36_power_hint_busy(true);
        CHECK(recv_msg(fd, buf, sizeof(buf)) > 0);
        CHECK(strcmp(buf, "ACTIVE unit 2") == 0);
        /* shutdown while busy sends the final IDLE */
        p36_power_hint_shutdown();
        CHECK(recv_msg(fd, buf, sizeof(buf)) > 0);
        CHECK(strcmp(buf, "IDLE unit") == 0);
    }
    p36_power_hint_shutdown();
    close(fd);
    if (g_fail) { fprintf(stderr, "test_power_hint%s: %d failure(s)\n", off ? " off" : "", g_fail); return 1; }
    printf("test_power_hint%s: ok\n", off ? " off" : "");
    return 0;
}
