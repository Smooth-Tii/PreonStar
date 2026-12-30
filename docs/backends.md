# Backends

PreonStar targets the AMD BC-250 through Vulkan (production) and supports generic Vulkan GPUs. A secondary CUDA backend exists only for distributed inference. A CPU runtime exists for reference and debug use. Each build produces the same executables: `p36`, `p36-server`, `p36-bench`, `p36-agent`, `p36-eval`, `p36_test`, and `p36-stage`.

| Runtime | Build | Explicit invocation |
| --- | --- | --- |
| Linux / generic Vulkan | `make` or `make vulkan-generic` | `./p36 --vulkan -p "Hello"` |
| Linux / BC-250 checked Vulkan | `make vulkan-bc250` | `./p36 --vulkan -p "Hello"` |
| Standalone CUDA (BCQ) | `make WITH_CUDA=1` | `./p36 --cuda -p "Hello"` |
| CPU reference | `make cpu` | `./p36 --cpu -p "Hello"` |

Building another runtime overwrites those local executable names. Use separate worktrees or copy build artifacts to keep Vulkan, CUDA, and CPU binaries side by side. The `--backend vulkan|cpu` flag is equivalent to `--vulkan` and `--cpu` across `p36`, `p36-server`, `p36-bench`, `p36-agent`, and `p36-eval`. Pass `--cuda` on `p36`, `p36-server`, `p36-bench`, or `p36-stage --qwen4` to select standalone CUDA.

## Vulkan device and compatibility policy

The generic and BC-250 targets contain the same Vulkan backend and SPIR-V shaders. The `vulkan-generic` target queries device features at runtime and uses portable shaders when tuned subgroup or 16-bit features are absent. The engine recognizes an AMD BC-250 (`1002:13fe`) at runtime and keeps the tuned BC-250 path. The `vulkan-bc250` target adds a vendor/device check so a board-specific release artifact stops on other hardware.

### Generic Vulkan features

On discrete GPUs (`VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU`) and other Vulkan 1.1+ devices, the generic backend adapts automatically:

| Capability | Behavior | Reference |
| --- | --- | --- |
| Cooperative matrix | Auto-enables `VK_KHR_cooperative_matrix` (`16x16x16` F16 to F32) for BCQ dense and MoE prefill when Vulkan 1.2+, F16, and 32-lane subgroups exist. | `P36_VK_COOPMAT` in [env-vars.md](env-vars.md#2-performance--kernel-tuning) |
| Discrete VRAM residency | Allocates BCQ weights and GPU-only BCQ scratch in unmapped device-local VRAM via a 64 MiB staging buffer. Persistent tensors prefer device-local host-visible VRAM before system RAM. | `src/vulkan/vk_16_bcq.inc`, `src/vulkan/vk_06_prof_report.inc` |
| GDN prefill tuning | Uses `delta_net_decode_reg_f16` by default on BC-250 and `subgroup_clustered` GPUs. Uses `delta_net_cols` on non-clustered GPUs with `subgroupSizeControl`. | `P36_VK_DELTA_COL_PREFILL` in [env-vars.md](env-vars.md#2-performance--kernel-tuning) |

Remove the device identity check only after you test a new GPU. Before marking a Vulkan device supported in [COMPAT.md](COMPAT.md), run the isolated kernel suite and the short CPU/GPU parity gate. Then record prefill and decode throughput at the target context sizes.

### Prefill chunk safety clamp

On GFX1013 the engine clamps the prefill chunk (to 1024, or to 256 when the
model's GQA ratio is not 8) after any `--prefill-chunk` override. The override is
exactly the value that can push one attention dispatch past the kernel watchdog
and destroy the GPU context. The clamp also feeds the context-memory estimate.
Scratch is thus sized for the chunk that will actually run, not the one
requested. Scratch grows with chunk width, so sizing for an unclamped request
reserves memory that is never touched.

`P36_VK_PREFILL_CHUNK_UNSAFE=1` restores the raw value. It is not recommended.
Beyond the watchdog risk, a chunk wider than the clamp measured *slower* on
this hardware as well as larger. The clamp costs nothing in practice. Sweep
`--prefill-chunk` on your own board to measure the optimum for it.

### Optional GPU fast paths

Two kernel variants trade bit-exactness for speed. Both are **off by default**.
Both are available as flags on every front end (`p36`, `p36-server`,
`p36-bench`, `p36-eval`, `p36-agent`), and both also read an equivalent
`P36_VK_*` environment variable.

| flag | what it changes | exactness |
| --- | --- | --- |
| `--f32-fast-wide` | Runs the f32 matvec with a 256-thread workgroup instead of 64. The narrow form dispatches a single wave for the router and shared-expert gates, which cannot cover memory latency. | **Not bit-exact, and known to fail in production use.** The kernel combines four subgroup partials through shared memory instead of
one subgroup reducing alone. This kernel computes the MoE router gate, so a rounding flip can change *which experts* a token selects. Treat it as a benchmarking switch only. Test it with the evaluation harness, not with a logits diff. |
| `--attn-span N` | Split-K span width in keys for decode attention (default 512). Narrower spans raise occupancy, since decode dispatches `n_head * spans` workgroups. | **Not bit-exact.** `attn_combine` reduces the per-span partials sequentially in f32, so a different span count regroups that sum. |

`--f32-fast-wide` is the more dangerous of the two and the smaller. Isolated
per-kernel profiling puts it at about **half a percent of GPU time** on one
BC-250 (whole-run comparisons overstated it). Its danger is not hypothetical.
It perturbs the router softmax input, so a rounding flip can change which
experts a token selects. On one BC-250 it caused a degenerate failure in long
tool-calling chat: the sampled distribution collapsed and generation ran to the
token budget. A short-context logits diff will not catch this. Enable it only
for measurement runs, never for a served endpoint.

Prefill attention uses the flash-attention kernel by default (see
[Speed, models, and memory](../README.md#speed-models-and-memory)). It is **not bit-exact** with the
previous `attn_prefill_qtile2` kernel, because it adds f32 sums in a different
order. On a teacher-forced next-token check at 8k, it moved scores less than
changing `--prefill-chunk` from 256 to 128 does. Set `P36_VK_ATTN_FA=0` to go
back for A/B comparisons.

`--attn-span` trades sequential `attn_combine` rescale cost against split-K
occupancy. Narrower spans help at short context and can hurt at long context. The
measurement on one BC-250 at span 128 vs. the default 512 gave **+2.2% decode at
ctx 2048, +1.2% at 8192, -1.9% at 16384**. It does not affect prefill. Measure both
flags on your own board at the context length you actually run. The benefit
depends on CU count, thermal headroom, and context.

## Standalone native CUDA backend

> **Status: secondary, for distributed inference only.** This backend lets an NVIDIA GPU run part of a Qwen4 or Muse-Glimmer BCQ model next to a BC-250. See [distributed-inference.md](distributed-inference.md). The BC-250 Vulkan runtime is the main backend. It gets new features, tuning, and fixes first, and CUDA will not get the same attention. Use `--vulkan` for single-GPU work.

PreonStar includes a standalone native CUDA backend in [p36_cuda.cu](../src/p36_cuda.cu) and [p36_cuda.h](../src/p36_cuda.h). When active, it skips Vulkan startup completely and avoids Vulkan-to-CUDA semaphore switches. It owns a dedicated CUDA stream, a `cuBLAS` handle, double-buffered host-to-device staging, and native CUDA kernels.

### Scope and error behavior

The standalone CUDA backend supports `Qwen4-35B-A3B` BCQ models. Muse-Glimmer BCQ has its own CUDA kernels in [p36_mg_cuda.cu](../src/p36_mg_cuda.cu). They run only in `p36-stage --muse-glimmer`. The same build (`WITH_CUDA=1`) and the same switches (`--cuda`, `P36_CUDA_BACKEND`, `P36_CUDA_DEVICE`) select them. `p36` and `p36-server` refuse `--cuda` with a Muse-Glimmer model. It does not support GGUF models or `Inkling-2-Mini`. If `--cuda` reaches a Vulkan-only or GGUF operation, it prints `p36: --cuda currently supports BCQ models; op '<op>' is Vulkan-only (use --vulkan)` to `stderr` and fails. Use `--vulkan` for GGUF models and `Inkling-2-Mini`.

### Build options

CUDA support is off by default (`WITH_CUDA=0`).

1. Set `WITH_CUDA=1` when you run `make`:

   ```sh
   make WITH_CUDA=1
   ```

2. Override `CUDA_DIR` (default `/opt/cuda`) or `CUDA_ARCH` (default `native`) if your system needs another path or SM target:

   ```sh
   make WITH_CUDA=1 CUDA_DIR=/usr/local/cuda CUDA_ARCH=sm_75
   ```

3. Build `tests/test_cuda` to run the standalone CUDA kernel check:

   ```sh
   make WITH_CUDA=1 tests/test_cuda && ./tests/test_cuda
   ```

### Multi-SM portability and VRAM residency

| Component | Behavior |
| --- | --- |
| Dense prefill (`M >= 16`) | Uses `cuBLAS` (`cublasGemmEx` and `cublasSgemm`) across NVIDIA GPU generations. |
| MoE prefill (`M >= 16`, `I` and `K` divisible by 128) | Uses Ampere+ Tensor Core `mma.sync` (`m16n8k16` with `ldmatrix`) when `SM >= 8.0`. Uses a portable CUDA kernel when `SM < 8.0`. |
| Decode and GDN/QSA/attention | Uses native CUDA kernels for BCQ decode, hyper-connections, PLE, GatedDeltaNet, QSA, and dense attention. |
| CUDA Graphs (`P36_CUDA_GRAPHS`) | On by default for decode (`n_tok=1`) and MTP verify (`n_tok=2..15`): hoists CPU PLE gather before launch, updates a 32-byte `d_step` struct asynchronously, and replays the full stage in one `cudaGraphLaunch` (16-entry LRU cache, auto-invalidated on VRAM free; image sessions use them too, except for a step whose QSA block still holds image rows; bypassed for paged KV, `--quality`, and `P36_CUDA_PROF=1`). |
| VRAM residency | Queries free and total VRAM dynamically with `cudaMemGetInfo`. Stores weights, BCQ arenas, KV caches, and GPU scratch in `cudaMalloc` VRAM. |
| Host-read buffers | Allocates host-readable outputs in mapped pinned memory (`cudaHostAllocMapped`). |

Pass `--cuda` on `p36`, `p36-server`, `p36-bench`, or `p36-stage --qwen4` to run on CUDA. See [configuration.md](configuration.md#backend-selection) for CLI flags and [env-vars.md](env-vars.md#2-performance--kernel-tuning) for `P36_CUDA_BACKEND`, `P36_CUDA_DEVICE`, `P36_CUDA_GRAPHS`, and `P36_CUDA_PROF`.

## CPU reference runtime

Do not treat the CPU path as the production target. The CLI and `p36-server`
support the CPU backend for reference/debug use. They share the same KV session
and snapshot format as Vulkan, but normal inference should use the Vulkan
runtime.
