/* P36X(...) in a file of the main tree is ONE call of a helper of the experimental code, or it hands the function over to one:
 * if (p36x_session_on(s)) return p36x_...(s). There is no other logic in it. Without make P36_EXPERIMENTAL_POOL=1 it is empty and the
 * object is the one of the main tree (scripts/exp/off_meter.py). */
#ifndef P36X_HOOK_H
#define P36X_HOOK_H

#if defined(P36_EXPERIMENTAL_POOL) && !defined(P36_NO_GPU)
#define P36X_ON
#define P36X(...) __VA_ARGS__
#else
#define P36X(...)
#endif

#endif
