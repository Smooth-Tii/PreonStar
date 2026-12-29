# Distributed inference

PreonStar supports three distributed inference modes outside the single-node release gates in `docs/QA_BEFORE_RELEASES.md`. Use `--qpool` to run Qwen4-35B-A3B BCQ-M across two or three machines. Use `--pool-connect` to run Inkling-2-Mini across two machines. Use `p36-stage --muse-glimmer` to run one prompt through Muse-Glimmer on two or more machines.

## Qwen4-35B-A3B BCQ-M (--qpool)

You can split one Qwen4-35B-A3B BCQ-M model (`40` layers) across one coordinator and one or two workers. Only the FP32 residual boundary (`8192` floats, `32 KiB/token`) and token IDs cross the network.

### Architecture

- **Coordinator (`p36-server --qpool`)**: Runs embeddings, the `20.27 GiB` host-mmap PLE n-gram table, and layers `[0, C1)`.
- **One worker (`--qpool-cuts C1`)**: Runs layers `[C1, 40)`, the bucketed `lm_head`, the sampler, and the MTP head.
- **Two workers (`--qpool-cuts C1,C2`)**: Worker A runs `[C1, C2)` and returns hidden states to the coordinator, which forwards them to worker B `[C2, 40)`.
- **Order A**: A discrete-GPU host runs `p36-server --qpool` (`[0, C1)`), and an AMD BC-250 runs the worker (`[C1, 40)` + head + MTP).
- **Order B**: An AMD BC-250 runs `p36-server --qpool` (`[0, C1)`), and a discrete-GPU host runs the worker (`[C1, 40)` + head + MTP).
- **Async sender (`q4p_tx_main`)**: Two alternating buffers in `core_qwen4_pool.inc` send the `16.0 MiB` 512-token prefill boundary while the coordinator computes the next chunk.
- **Wire protocol v5**: `src/p36_qstage_proto.h` defines `QS_PROTO_VERSION 5` over KL RPC with priority decode (`QS_F_PRIO`), batched decode (`QS_STEP_BATCH`), and snapshots (`QS_SNAPSHOT`/`QS_ROLLBACK`).

### Cut and backend choice

Cut placement depends on the free VRAM and session count on each GPU. On `[0, 24)` with `-ctk q8_0 -ctv q4_0`, each `8192`-token session uses about `210 MiB` of KV cache.

- **Standalone CUDA (`--cuda`)**: Secondary backend that exists only for this distributed mode. It gets less attention than the BC-250 Vulkan runtime. Requires a `WITH_CUDA=1` build and skips Vulkan init completely. Set `P36_CUDA_DEVICE` to select a GPU on multi-GPU hosts.
- **Generic Vulkan (`--vulkan`)**: Works on NVIDIA, AMD, and Intel GPUs. It enables `VK_KHR_cooperative_matrix` (`16x16x16` F16 to F32) automatically when supported (`P36_VK_COOPMAT=0` disables it).

Zero Vulkan init in `--cuda` mode frees VRAM on 10 GiB GPUs. On an RTX 3080 (`~9.15 GiB` free), `--cuda` fits `A26 s1` (`423 MiB` free) and `A24 s4` (`313 MiB` free). Generic Vulkan fits `A24 s1` (`1,161 MiB` free) and `A22 s4` (`8,683 MiB` used).

Both nodes must match model fingerprint (`bcq.json`), context length (`-c`/`--ctx`), `--prefill-chunk`, and KV types (`-ctk`/`-ctv`).

#### Launch: Standalone CUDA (Order A)

Use these commands for a discrete NVIDIA GPU coordinator (`--cuda`) and an AMD BC-250 worker (`WORKER_IP`).

1. Start the worker on the AMD BC-250 for `A26 s1` (`--range 26 40`).

```sh
./p36-stage --qwen4 --role worker --listen WORKER_IP 9921 \
  -m ~/bcq-models/qwen4-35b-bcq-m --range 26 40 \
  --ctx 8192 --prefill-chunk 512 --sessions 1 \
  -ctk q8_0 -ctv q4_0 --mtp-draft 5 --mtp-margin 1.0
```

2. Start the coordinator on the NVIDIA GPU host for `A26 s1`.

```sh
./p36-server --cuda --host 0.0.0.0 --port 8010 \
  -c 8192 --prefill-chunk 512 -ctk q8_0 -ctv q4_0 --qpool-mtp on \
  -m ~/bcq/packed_qwen4_35b_bcq_m \
  --qpool WORKER_IP:9921 --qpool-cuts 26
```

3. Change the cut to `24` and set four sessions on both nodes for `A24 s4`.

```sh
# worker node (BC-250)
./p36-stage --qwen4 --role worker --listen WORKER_IP 9921 \
  -m ~/bcq-models/qwen4-35b-bcq-m --range 24 40 \
  --ctx 8192 --prefill-chunk 512 --sessions 4 \
  -ctk q8_0 -ctv q4_0 --mtp-draft 5 --mtp-margin 1.0

# coordinator node (NVIDIA GPU)
./p36-server --cuda --host 0.0.0.0 --port 8010 \
  -c 8192 --prefill-chunk 512 --batched-session 4 \
  -ctk q8_0 -ctv q4_0 --qpool-mtp on \
  -m ~/bcq/packed_qwen4_35b_bcq_m \
  --qpool WORKER_IP:9921 --qpool-cuts 24
```

#### Launch: Generic Vulkan (Order A)

Use `--vulkan` when you run without CUDA or when you want portable Vulkan runs across GPUs.

1. Start the worker on the AMD BC-250 for `A24 s1` (`--range 24 40`).

```sh
./p36-stage --qwen4 --role worker --listen WORKER_IP 9921 \
  -m ~/bcq-models/qwen4-35b-bcq-m --range 24 40 \
  --ctx 8192 --prefill-chunk 512 --sessions 1 \
  -ctk q8_0 -ctv q4_0 --mtp-draft 5 --mtp-margin 1.0
```

2. Start the coordinator on the GPU host for `A24 s1`.

```sh
./p36-server --vulkan --host 0.0.0.0 --port 8010 \
  -c 8192 --prefill-chunk 512 -ctk q8_0 -ctv q4_0 --qpool-mtp on \
  -m ~/bcq/packed_qwen4_35b_bcq_m \
  --qpool WORKER_IP:9921 --qpool-cuts 24
```

3. For four concurrent sessions (`A22 s4`), set `--range 22 40`, `--qpool-cuts 22`, and four sessions on both nodes.

```sh
# worker node (BC-250)
./p36-stage --qwen4 --role worker --listen WORKER_IP 9921 \
  -m ~/bcq-models/qwen4-35b-bcq-m --range 22 40 \
  --ctx 8192 --prefill-chunk 512 --sessions 4 \
  -ctk q8_0 -ctv q4_0 --mtp-draft 5 --mtp-margin 1.0

# coordinator node (Vulkan GPU)
./p36-server --vulkan --host 0.0.0.0 --port 8010 \
  -c 8192 --prefill-chunk 512 --batched-session 4 \
  -ctk q8_0 -ctv q4_0 --qpool-mtp on \
  -m ~/bcq/packed_qwen4_35b_bcq_m \
  --qpool WORKER_IP:9921 --qpool-cuts 22
```

#### Launch: Order B (worker with --cuda)

Use Order B to run `lm_head` and MTP on the NVIDIA GPU (`PC_IP`) instead of the BC-250.

1. Start the worker on the NVIDIA GPU host with `--cuda` and `--range 20 40`.

```sh
./p36-stage --qwen4 --cuda --role worker --listen PC_IP 9921 \
  -m ~/bcq/packed_qwen4_35b_bcq_m --range 20 40 \
  --ctx 8192 --prefill-chunk 512 --sessions 1 \
  -ctk q8_0 -ctv q4_0 --mtp-draft 5 --mtp-margin 1.0
```

2. Start the coordinator on the AMD BC-250 with `--vulkan` and `--qpool-cuts 20`.

```sh
./p36-server --vulkan --host 0.0.0.0 --port 8010 \
  -c 8192 --prefill-chunk 512 -ctk q8_0 -ctv q4_0 --qpool-mtp on \
  -m ~/bcq-models/qwen4-35b-bcq-m \
  --qpool PC_IP:9921 --qpool-cuts 20
```

### Options reference

| Server option | Meaning |
|---|---|
| `--qpool HOST:PORT[,HOST:PORT]` | Enable Qwen4 pool coordinator with one or two workers |
| `--qpool-cuts C1[,C2]` | Layer cut per worker (default `20` or `13,27`) |
| `--qpool-mtp on\|off` | Enable or disable pooled MTP per server default |
| `--qpool-mtp-fill request\|always` | Fill worker MTP KV per request or on every step |
| `--qpool-mtp-load N:V[,N:V...]` | Set MTP threshold table by active stream count |
| `--batched-session N` | Enable up to `8` concurrent pool sessions |
| `--cuda` / `--vulkan` | Select standalone CUDA (`WITH_CUDA=1`) or Generic Vulkan |
| `--prefill-chunk N` | Set prefill chunk width (use `512` for Qwen4 `--qpool`) |
| `-ctk TYPE` / `-ctv TYPE` | Set KV cache type (`f16`, `q8_0`, `q4_0`) |
| `--ram-kv-pool-mib N` | Share pinned prefix-KV snapshots across slots in RAM (requires worker `--ram-kv-pool-mib`) |
| `--parity` | Return last-stage logits rows for parity checks (forces FP32 boundary frames) |

| Worker option (`p36-stage --qwen4 --role worker`) | Meaning |
|---|---|
| `--listen IP PORT` | Listen address and port (`9921` default) |
| `-m BCQ_DIR` | Path to the BCQ model directory |
| `--range LO HI` | Layer range (`HI` is `40` on the last stage) |
| `--ctx N` | Context size per session (must match server `-c`) |
| `--prefill-chunk N` | Prefill chunk width (must match server `--prefill-chunk`) |
| `--sessions N` | Session slots on the worker (default `2`, max `8`) |
| `-ctk TYPE` / `-ctv TYPE` | KV cache types (must match the coordinator) |
| `--cuda` | Use standalone CUDA backend on the worker (`WITH_CUDA=1`) |
| `--mtp-draft N` / `--mtp-margin M` | MTP draft count (default `4`) and margin (default `3.0`) |
| `--no-mtp` | Disable MTP on the worker |
| `--auth-secret-file FILE` | Enable mutual HMAC-SHA256 auth |
| `--ckpt-dir DIR` / `--ckpt-max-gb G` | Store stage checkpoint records on disk and set disk cap |
| `--ram-kv-pool-mib N` | Enable bounded in-RAM LRU checkpoint store (`QS_CAP_RAM_CKPT` / `QS_SAVE_STAGE_RAM`) for cross-slot `--qpool` RAMKV (`P36_QSTAGE_RAM_KV_MIB` fallback) |

**Wire, caching, and decode optimizations:**
- **FP16 hidden-state wire (`QS_F_HIDDEN_F16`)**: Automatically negotiated via `QS_CAP_HIDDEN_F16` when `--parity` is off (halving boundary wire bytes from 32 KiB → 16 KiB per token, clamped to `±65504` with AVX2+F16C SIMD; set `P36_QPOOL_HOP_F16=0` to force FP32). Older workers without `QS_CAP_HIDDEN_F16` seamlessly stay on FP32.
- **Cross-slot RAMKV (`--ram-kv-pool-mib`)**: Start both coordinator and workers with `--ram-kv-pool-mib N` so slots share pinned system+tools KV + GDN + MTP KV snapshots in RAM (zero disk I/O, zero MTP holes, auto-cleared on worker reconnect).
- **CUDA Graphs (`P36_CUDA_GRAPHS`)**: On standalone `--cuda` coordinators/workers, decode (`n_tok=1`) and MTP verify (`n_tok=2..15`) run via zero-patching CUDA Graphs (`d_step` updated asynchronously per step; set `P36_CUDA_GRAPHS=0` to disable).
- **Images**: Image sessions use MTP, CUDA Graphs, and rollback marks, as text sessions do. A rollback can go back only to a mark after the last image; a change before it needs a full prefill.
- **Adaptive MTP draft depth (`P36_MTP_ADAPT=1`)**: Opt-in per-request EMA controller that trims verify depth during sustained low-acceptance thinking while ramping back up on full accepts.

See [env-vars.md](env-vars.md) for `P36_CUDA_BACKEND`, `P36_CUDA_DEVICE`, `P36_CUDA_GRAPHS`, `P36_QPOOL_HOP_F16`, `P36_QSTAGE_RAM_KV_MIB`, `P36_MTP_ADAPT`, `P36_VK_COOPMAT`, `P36_CUDA_PROF`, and `P36_STAGE_TIMING`.

### Parity and acceptance gates

All Qwen4-35B-A3B BCQ-M gates ran on RTX 3080 10 GiB + AMD BC-250 (`ctx=8192`, `chunk=512`, `-ctk q8_0 -ctv q4_0`, 2026-12-27).

| Gate | Scope | Result |
|---|---|---|
| `greedy_128` (`temperature=0.0`) | Standalone CUDA (`A26`, `A24`), Generic Vulkan (`A24`), Order B (`B20`) | Bit-exact identical (`sha12: 8990026cc564`, `0` loops) |
| Needle retrieval (50% and 95% of `8192`) | Standalone CUDA (`A26`, `A24`), Generic Vulkan (`A24`), Order B (`B20`) | `3/3` verbatim codes retrieved (plain and MTP) |
| Concurrent soak (`soak_c4`) | Standalone CUDA `A24 s4` and Generic Vulkan `A22 s4` | `4/4` streams pass (`8/8` needles, `3.33 s` CUDA / `3.59 s` Vulkan) |
| Unit and build checks | `./tests/test_cuda`, `make WITH_CUDA=1 check`, `WITH_CUDA=0`, `sm_75`, `make cpu` | All pass with zero errors |

See [benchmarks.md](benchmarks.md) for full throughput measurements.

## Muse-Glimmer-1.5-30B (p36-stage --muse-glimmer)

`p36-stage --muse-glimmer` runs one prompt over two or more machines. It is a command-line tool. `p36-server` does not use it. Every machine needs a copy of the model directory.

- **Coordinator:** runs the embeddings and layers `[0, C)`, and prints the reply.
- **Worker:** runs layers `[LO, HI)`. The last worker (`HI` = 52) also runs the `lm_head`. Another worker needs `--connect NEXT_IP NEXT_PORT`.

The link has no authentication and no encryption. Use it only on a trusted network.

Start the worker first. In this example a BC-250 runs layers 37 to 51, and a PC with an NVIDIA GPU runs layers 0 to 36:

```sh
# On the BC-250
./p36-stage --muse-glimmer --role worker --listen 0.0.0.0 19060 \
  -m Muse-Glimmer-1.5-30B-BCQ --range 37 52 --ctx 4096

# On the PC (built with WITH_CUDA=1)
./p36-stage --muse-glimmer --role coordinator --connect BC250_IP 19060 \
  -m Muse-Glimmer-1.5-30B-BCQ --cut 37 --ctx 4096 --cuda --f16-wire -p "Hello" -n 128
```

Without `--cuda`, the coordinator uses Vulkan. `--f16-wire` sends half-precision values and halves the traffic.

Measured on 2026-12-26 with an RTX 3080 and a BC-250 (`--cuda`, cut 37, `--f16-wire`, median of 3 runs):

| Prompt tokens | Prefill | Decode |
|---:|---:|---:|
| 491 | 493.1 t/s | 32.8 t/s |
| 3593 | 591.7 t/s | 31.2 t/s |

These runs are from before the correction of the sliding-window KV cache (see the [changelog](changelog.md)). On 2026-12-27, the `v2026.12.27` build passed a check with `--cuda` and cut 34: the reference logits agreed within 0.005, and a 2,123-token prompt gave the correct answer. The speed table was not measured again.

## Inkling-2-Mini (--pool-connect)

You can run one Inkling-2-Mini model over two machines. The server node keeps
the first layers, the LM head, and the sampler. A worker node runs the rest of
the layers. Only the residual state crosses the network.

**Status: an optional addition outside p36's release scope.** Nothing here is
part of the single-node release gates in `docs/QA_BEFORE_RELEASES.md`. A build
without `--pool-connect` runs exactly the single-node code path. The pool is
never opened, no thread or socket is created, and every hook returns at once
when the engine has no pool. `make check` runs the CPU tests of the transport
and the checkpoint store (`make test-distributed`). You must run the
model-backed gates below by hand, because they need two machines.

### Topology

Inkling-2-Mini has 48 logical layers: prelude 0..5, the loop core 6..41 (12
physical layers run three times), and postlude 42..47. The state that crosses a
cut is `cur` plus up to 4 block vectors and the block count. The loop state is
rebuilt inside the core, so the pool refuses a cut inside the core. Legal cuts
are 6 and 42.

| layout | server node (`p36-server --pool-connect`) | worker node (`p36-stage --role worker`) |
|---|---|---|
| single cut (default) | layers [0,6), final mix, LM head, sampler | layers [6,48) |
| single cut at 42 | layers [0,42), head | layers [42,48) |
| ring | layers [0,6) and [42,48), head | loop core [6,42) |

The ring splits the weights about evenly. The single cut at 6 puts most of the
weights on the worker. The HTTP API, the chat templates, batching, the GPU
sampler, and vision are unchanged. The hook sits in the Inkling-2 forward, so
the logits arrive in the same GPU tensor as on one node. Up to 8 sessions are
supported (`--batched-session 8`).

The pool refuses these options at startup: `--mtp`, `--mtp-draft`, `--lookup-k`,
`--kv-disk-dir`, `--models-dir`. They roll sessions back or save engine state
that also lives on the worker. The pool does not replay vision sessions after a
recovery, and it drops them.

### Launch

Both nodes need the same GGUF file. The handshake compares a file fingerprint,
the dimensions, and the layer ranges, and it refuses a mismatch. The
fingerprint covers the file size, the whole GGUF header and tensor-info block,
and the last 1 MiB of tensor data.

Single cut (`WORKER_IP` is the worker's address on the link between the nodes):

    # worker node
    ./p36-stage --role worker --listen WORKER_IP 12050 -m MODEL.gguf \
        --cut 6 --head-local --stage-weights
    # server node
    ./p36-server -m MODEL.gguf --host 0.0.0.0 --port 8000 \
        --batched-session 2 -c 32768 --pool-connect WORKER_IP:12050

Ring:

    # worker node
    ./p36-stage --role worker --listen WORKER_IP 12050 -m MODEL.gguf \
        --cut 6 --cut-end 42 --head-local --stage-weights
    # server node
    ./p36-server -m MODEL.gguf ... --pool-connect WORKER_IP:12050 \
        --pool-cut 6 --pool-cut-end 42

`--stage-weights` uploads only the worker's layers. `--head-local` means the
head runs on the server node. Launch the worker first. A worker serves one
server and exits when that server goes away or the worker fails. Run it under a
supervisor loop or a systemd unit with `Restart=always` (the measurements below
did). A connection that fails the handshake is dropped, and the worker keeps
listening.

#### Server options

| option | meaning |
|---|---|
| `--pool-connect HOST:PORT` | turn the pool on, address of the worker |
| `--pool-cut N` | 6 (default) or 42 |
| `--pool-cut-end N` | 42 = ring (needs `--pool-cut 6`), 48 or unset = single cut |
| `--pool-budget-s N` | recovery budget, default 120 s. Requests wait this long for a lost worker |
| `--pool-spare HOST:PORT` | second worker, tried after `--pool-grace-s` (default 10 s) |
| `--pool-auth-secret-file F` | shared secret, see Security |
| `--pool-ckpt-dir DIR` | per-stage checkpoints of the local layers, see Checkpoints |
| `--pool-ckpt-interval N` | tokens between checkpoints of a session, default 4096 |
| `--pool-ckpt-max-gb G` | disk budget of the checkpoint directory, default no cap |

Environment: `P36_POOL_ALERT_CMD` runs on DEGRADED, RECOVERED, and exit events.
`P36_POOL_SPARE_START_CMD` runs once when the pool first tries the spare (an
on-demand spare). `P36_POOL_PROF=1` and `P36_STAGE_PROF=1` print phase timers.

#### Worker options (`p36-stage --role worker`)

`--listen IP PORT`, `-m MODEL`, `--cut 6|42`, `--cut-end 42`, `--head-local`,
`--stage-weights`, `--auth-secret-file F`, `--ckpt-dir DIR`, `--ckpt-max-gb G`,
`--ckpt-replicate-to HOST:PORT` (copy checkpoints to a warm spare),
`--ckpt-replica-listen IP:PORT` (the spare side).
`p36-stage --role coordinator` is a test driver. It runs a split without the server and can
compare every step with the unsplit forward (`--logits`).

### Network

- One TCP connection per server. Each decode step sends one boundary message
  per direction and per cut. Prefill sends one message per chunk of up to 1024
  tokens, with two chunks in flight.
- A boundary row is up to 5 vectors of `n_embd` FP32 values (cur plus 4
  blocks). The frame cap is 64 MiB. A 1024-token prefill chunk at the last
  layer is about 45 MiB. These sizes come from the code, not from a
  measurement.
- The measurements below used the nodes' 2.5 GbE ports through one switch.
  On that link on 2026-12-02, the round trip was 0.31-0.34 ms for 8 KB and
  0.41-0.45 ms for 18 KB (one decode row). Sustained throughput was 1.27-1.78
  Gbit/s with several TCP streams. Decode pays the round trip on every token, so latency
  matters more than bandwidth. Slower links were not measured.
- No encryption. Put the worker on a private network or a VPN.

### Failure and recovery

When a call to the worker fails (process killed, connection lost, step
deadline passed, worker error), the server logs `DEGRADED`. It reconnects (the
primary first, the spare after the grace period), re-syncs every live session,
and retries the call. It then logs `RECOVERED`. Clients see a pause, not an
error, as long as the budget is not exhausted. The server does not retry
configuration errors (version, fingerprint, dimensions, ranges, secret).

Without checkpoints, a re-sync is a full re-prefill of every session's history,
so the pause grows with the context. With `--pool-ckpt-dir` on the server and
`--ckpt-dir` on the worker, each side writes a checkpoint of its own layer
range every `--pool-ckpt-interval` tokens. A checkpoint is a base, then deltas
of the full-attention KV plus the SWA and conv state. It is written on a
background writer thread, CRC-checked, with an atomically replaced manifest.
After a loss both sides restore the same position, and only the tokens after it
are replayed. A failed disk write is reported, and no new checkpoint is queued
while the disk refuses writes. When no usable checkpoint exists, recovery
falls back to the full re-prefill.

### Security

`--auth-secret-file` on both sides enables a mutual HMAC-SHA256
challenge-response after the handshake. The file must be mode 600, non-empty,
and at most 256 bytes on its first line. A side with a secret never talks to a
side without one (no downgrade). A worker that listens on 0.0.0.0 without a
secret prints a warning.

### Measured

Two AMD BC-250 nodes on the link above, Inkling-2-Mini-APEX-I-NanoPlus-V2.1
(sha256 `2090ecd1b45a44d4deb98f40fd566a20bdbddb3160606335cbe64255291823e4`),
`P36_INK_KV_Q8=1`, greedy requests, one run per arm, 2026-12-03. The reference
is the normal single-node `p36-server` on one of the same nodes.

| what | result |
|---|---|
| text vs single node: short chat, 1,400-token prompt, follow-up turn, 700 and 2,000-token generations | identical, 7 of 7 requests |
| text vs single node: 15,225-token prompt, two concurrent 2,000-token generations | identical, 5 of 5 |
| 30-minute soak, worker killed 3 times | 259 of 259 answers identical, 0 errors, 51 concurrent pairs without error |
| recovery pause, worker killed (no checkpoints) | 14.0 s (one session). 16.7 s during a 15k prefill. 26.1 s with two sessions. 25.9 / 38.8 / 29.1 s in the soak |
| spare takes over (primary not restarted) | 16.6 s, text identical |
| wrong shared secret | server refuses to launch |
| decode, single cut (one 2,000-token request) | 73.3 t/s vs 83.9 t/s on one node |
| 15k-token cold prefill, single cut / ring | 777-806 t/s / 900-911 t/s (3 offsets each) |
| GTT, 2 sessions at 32k context | server node 4.09 GB + worker 8.66 GB, vs 12.01 GB on one node |
| GTT flat over the 30-minute soak | 4.07 GB and 8.66 GB, first and last fifth equal |
| recovery at about 45k tokens of history | 17.9 s with checkpoints (1,059 tokens replayed in 2.4 s) vs 81.7 s with a full re-prefill |

The checkpoint drill at about 45k tokens did **not** give text identical to the
run without a fault, in either arm (with or without checkpoints). Runs without
a fault, with and without checkpoints, were identical to each other. This is an
open item, see Known limits.

### Known limits

- Inkling-2-Mini only. The pool client refuses other models.
- Two nodes. The code has a ring layout but no chain of more than two machines.
- Measured with `P36_INK_KV_Q8=1` only. The default `Q4_1` KV uses the same
  row-size helper as the single-node payload, but the pool and the checkpoints
  were not run with it.
- After a recovery at long context, the continuation was not identical to the
  uninterrupted run (checkpoint drill above). Short-context recoveries were
  identical.
- Sampling with temperature, `/v1/responses` and `/v1/messages` through the
  pool, context above 32768, a real power loss, and two failures in a row were
  not measured.

### Tests

- `make test-distributed` (part of `make check`, no model, no GPU). It covers
  boundary codec round trips and every validation failure, loopback TCP
  transport with deadlines, cancel, partial reads, peer close, oversize frames,
  and HELLO checks. It checks SHA-256 / HMAC-SHA256 against NIST and RFC 4231 vectors,
  and it checks the secret file rules. It also covers the checkpoint store with
  fault injection, `kill -9` during a write, damaged files, and the disk
  budget. It covers replication to a spare over loopback too.
- `tests/test_inkling2_stage_split` (`P36_TEST_MODEL`, `P36_TEST_CORPUS`, a
  GPU). It checks split decode and chunked prefill bitwise equal to the unsplit
  forward at the legal cuts. It also checks refusal of a cut inside the loop
  core.
- `tests/test_ckpt_stage` (same variables). A snapshot then restore of a layer
  range gives bitwise identical next-token logits. This covers base plus
  deltas and ring parts through the store. It also covers refusals for a wrong range and a
  truncated file.
