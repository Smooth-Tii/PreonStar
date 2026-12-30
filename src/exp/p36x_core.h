/* The hooks in src/core (p36x_hook.h) and the helpers they call. */
#ifndef P36X_CORE_H
#define P36X_CORE_H

#include "p36x_hook.h"

#ifdef P36X_ON
#include "exp/qfn/p36_trellis.h"
/* src/exp/qfn/trellis_core.inc */
static void p36x_trellis_check(const p36_model *m);
#endif

#endif
