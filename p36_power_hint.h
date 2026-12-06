#ifndef P36_POWER_HINT_H
#define P36_POWER_HINT_H

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

/* BC-250 CPU power hint.
 * P36_POWER_HINT=auto|off|listener|sysfs (default auto):
 *   listener: UDP 'ACTIVE <inst> <seq>' every 2 s while busy, 'IDLE <inst>' on idle/exit to 127.0.0.1:47800.
 *   sysfs:    write 'performance' to /sys/devices/system/cpu/cpufreq/policyN/scaling_governor while busy,
 *             restore startup governor after P36_POWER_HINT_IDLE_S (default 60 s) idle and on exit/signal.
 *   auto:     listener if UDP port 47800 is bound on localhost, else sysfs if writable, else no-op.
 * One owner only: never writes sysfs when the listener is active. */
void p36_power_hint_init(const char *role);
void p36_power_hint_busy(bool busy);
void p36_power_hint_shutdown(void);

#ifdef __cplusplus
}
#endif

#endif
