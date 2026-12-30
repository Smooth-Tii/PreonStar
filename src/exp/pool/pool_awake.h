/* Waiting for the other boards of the pool without sleep. The CPU core of a waiting board goes to rest, and the next step then starts late.
 * So a thread keeps asking until 50 ms after the last frame, longer than a token takes, and sleeps after that: a pool without work rests.
 * P36_RPC_SPIN_US sets the time, 0 = always sleep. The code is at the end of src/p36_rpc.c. */
#ifndef P36_POOL_AWAKE_H
#define P36_POOL_AWAKE_H
#include "../p36x_hook.h"
#ifdef P36X_ON
#include <poll.h>
#include <stdbool.h>

bool pool_awake(void);                                       /* true = ask again, about 1 us has gone. false = sleep */
int pool_poll_awake(struct pollfd *p, nfds_t n, int ms);     /* poll() that ends when it would have to sleep */
int pool_poll(struct pollfd *p, nfds_t n, int ms);           /* poll(). ms < 0 = no limit */
#endif
#endif
