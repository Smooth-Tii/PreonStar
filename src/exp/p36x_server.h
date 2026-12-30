/* The hooks in src/server (p36x_hook.h) and the helpers they call, src/exp/pool/pool_server.inc. */
#ifndef P36X_SERVER_H
#define P36X_SERVER_H

#include "p36x_hook.h"

#ifdef P36X_ON
#include "p36x.h"

#define P36X_POOL_HELP \
        "  --pool-connect HOST:PORT[,HOST:PORT...] --pool-cut N[,M...]   (experimental, Qwen3.8-Flash-Next)\n" \
        "      Run layers [0,N) and the head here, and the rest on one or more p36-qstage workers: [N,M), ... to the end.\n" \
        "      Text only. The workers may start later, --pool-budget-s says how long the server waits. docs/exp/README.md\n" \
        "  --ple-file FILE\n" \
        "      Qwen3.8-Flash-Next: the GGUF file with the n-gram table, if the model file does not have it. On an NVMe drive.\n"
#endif

#endif
