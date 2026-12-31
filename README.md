<p align="center">
  <img src="docs/assets/logo.svg" alt="PreonStar logo" width="220">
</p>

# PreonStar

[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)
![Platform: Linux](https://img.shields.io/badge/platform-Linux-lightgrey.svg)
![Backends: Vulkan | CUDA](https://img.shields.io/badge/backends-Vulkan%20%7C%20CUDA-blue.svg)
![Language: C99](https://img.shields.io/badge/language-C99-555.svg)

> PreonStar is a fork of [**q36 (QuarkStar)**](https://github.com/Ninnix/q36) by
> Ninnix. See [Lineage and acknowledgments](#lineage-and-acknowledgments).

PreonStar is a plain C99 inference engine for 35B-parameter MoE and looped models on Linux. Its main target is the AMD BC-250 through Vulkan. It also runs on other Vulkan GPUs, and an NVIDIA GPU can join a distributed setup through CUDA.

Updates: [@Trecto34 on X](https://x.com/Trecto34) · Questions: [Discussions](https://github.com/Trecto34/PreonStar/discussions)

## Why PreonStar

Large 35B-parameter MoE models usually need a datacenter card or a 24 GB GPU. PreonStar fits them into 10 to 16 GB of memory. It streams experts from SSD when weights exceed memory, or splits layers across two machines.

- **10 to 16 GB memory fit**: Runs 35B MoE models (~3B active parameters per token) with native **BCQ** and asymmetric GGUF quants.
- **BC-250 first**: Tuned AMD BC-250 Vulkan kernels are the main runtime. Generic Vulkan uses `VK_KHR_cooperative_matrix` where available. A secondary CUDA backend (`--cuda`) exists only for distributed inference.
- **Long-context KV compression and paging**: Supports [SealKV](docs/sealkv.md) 2–4 bit KV compression and [MFlashKV](docs/mflashkv.md) NVMe KV paging up to 1M tokens.
- **No framework in the hot path**: Plain C99 and GNU `make` build the CLI, HTTP server, agent, benchmark tool, evaluator, and stage worker.

<details>
<summary>Contents</summary>

- [Why PreonStar](#why-preonstar)
- [Quickstart](#quickstart)
- [Install and build](#install-and-build)
- [Speed, models, and memory](#speed-models-and-memory)
- [Configuration and documentation](#configuration-and-documentation)
- [Caveats](#caveats)
- [Contributing](#contributing)
- [Lineage and acknowledgments](#lineage-and-acknowledgments)
- [License](#license)

</details>

### Supported models

| Model family | Format | Summary |
|---|---|---|
| **Qwen4-35B-A3B** | BCQ and GGUF | Hybrid GatedDeltaNet + QSA sparse-attention MoE (3B active, 1M context, MTP, vision) |
| **Qwen3.6-35B-A3B** (Sage, Axion) | GGUF | Sparse MoE (3B active, 256K context, vision) |
| **Qwen3.8-27B** (Swift-1.5) | GGUF | Dense transformer (vision) |
| **Inkling-2-Mini** | BCQ and GGUF | Thinking Machines `inkling2_loop` MoE (24 physical / 48 logical layers, 1M context, vision) |
| **Muse-Glimmer-1.5-30B** | BCQ | Dense transformer (52 layers, sliding-window and global attention). Text only, Vulkan only. |

Sage and Axion use the Qwen3.6-35B-A3B code path.

### Supported backends

| Backend | Platform | Status |
|---|---|---|
| **Vulkan (Generic)** | Linux, Vulkan 1.1+ | Production path. Auto-enables `VK_KHR_cooperative_matrix` on NVIDIA, RDNA3+, and Intel Arc; auto-selects BC-250 kernels. |
| **Vulkan (BC-250)** | Linux, Mesa/RADV | Tuned reference path. `make vulkan-bc250` checks the AMD BC-250 device ID at startup. |
| **CUDA (Standalone)** | Linux, NVIDIA SM 7.5+ | **Secondary, for distributed inference only** (`make WITH_CUDA=1`, `--cuda`). Lets an NVIDIA GPU run part of a Qwen4 or Muse-Glimmer BCQ model next to a BC-250. It gets less attention than the BC-250 runtime. |
| **CPU** | Any C99 platform | Reference and debug backend only (`make cpu`, `--cpu`). |

The build system does not support Windows or macOS.

## Quickstart

### Download a prebuilt release (Linux x86-64)

Prebuilt tarballs live on the [Releases](https://github.com/Trecto34/PreonStar/releases) page. They need glibc 2.35+, an AVX2 CPU (`x86-64-v3`), the Vulkan loader, and Mesa RADV. We validate prebuilt releases on the AMD BC-250.

Unpack the archive. Check the SHA-256 hashes. Download a model:

```sh
tar xzf preonstar-*-linux-x86_64.tar.gz && cd preonstar-*-linux-x86_64
sha256sum -c SHA256SUMS && ./p36 --version
./download_model.sh q2-imatrix
```

### Build and run on Vulkan (BC-250 or Generic Vulkan)

Install the build tools. Clone the repository. Build the binaries and check your host. Download a model:

```sh
sudo apt-get update && sudo apt-get install -y build-essential glslang-tools libvulkan-dev
git clone https://github.com/Trecto34/PreonStar.git && cd PreonStar
make -j"$(nproc)" && ./p36 --doctor
./scripts/download_model.sh qwen4-bcq    # or inkling2-bcq, muse-glimmer-bcq, or q2-imatrix (10 GB GGUF)
```

Use these commands to run a prompt, plan memory, start the server, or start the agent:

```sh
./p36 --vulkan -m gguf/Qwen4-35B-A3B-BCQ-M -p "Explain Redis streams in one paragraph."

# Check memory fit before loading onto GPU:
./p36-server --config docs/preonstar.example.toml --profile qwen4-fast --plan

./p36-server --config docs/preonstar.example.toml --profile qwen4-fast

./p36-agent
```

### Build the CUDA backend for distributed inference (`--cuda`)

The CUDA backend exists only for [distributed inference](docs/distributed-inference.md). It is a secondary backend and gets less attention than the BC-250 Vulkan runtime. Use `--vulkan` for all single-GPU work.

Build with `WITH_CUDA=1` using the CUDA toolkit and `nvcc`. Then pass `--cuda` to the coordinator or the worker, as the next section shows:

```sh
make -j"$(nproc)" WITH_CUDA=1
```

### Run distributed inference across two machines (`--qpool`)

Split **Qwen4-35B-A3B BCQ** layers between a server coordinator (`--qpool`) and a stage worker (`p36-stage --qwen4`):

```sh
# 0. On both machines: get a v3 pack (--cuda cannot load BCQ v4)
hf download Trecto/Qwen4-35B-A3B-BCQ --revision v3.0 --local-dir gguf/Qwen4-35B-A3B-BCQ

# 1. Start the worker on machine B (layers 20..40 + LM head + MTP)
./p36-stage --qwen4 --role worker --listen 0.0.0.0 9921 \
  -m gguf/Qwen4-35B-A3B-BCQ --range 20 40 --ctx 65536 --sessions 4

# 2. Start the server on machine A (layers 0..20, using --vulkan or --cuda)
./p36-server --cuda -m gguf/Qwen4-35B-A3B-BCQ \
  --qpool WORKER_IP:9921 --qpool-cuts 20 --ctx 65536 --qpool-mtp on
```

For **Inkling-2-Mini** two-node inference (`--pool-connect`), read [docs/distributed-inference.md](docs/distributed-inference.md).

## Install and build

### Requirements

- Linux, a C99 compiler, and GNU `make`.
- 16 GB of memory for resident models (8 GB works with `--ssd-streaming`).
- `glslang-tools` (or `glslc`) to compile Vulkan shaders.
- A Vulkan 1.1+ driver with shader `float64` and `int64` ([docs/backends.md](docs/backends.md)).
- Optional CUDA toolkit (`CUDA_DIR`, default `/opt/cuda`) and `nvcc` when building with `WITH_CUDA=1`.
- On AMD BC-250: recent Mesa/RADV, a 512 MB UMA split, and the SMU governor ([docs/hardware/bc250.md](docs/hardware/bc250.md)).

### Build targets

| Command | Output |
|---|---|
| `make -j"$(nproc)"` | Generic Vulkan binaries (`p36`, `p36-server`, `p36-agent`, `p36-bench`, `p36-eval`, `p36-stage`, `p36_test`) with runtime BC-250 detection and `VK_KHR_cooperative_matrix` |
| `make vulkan-bc250` | Same Vulkan backend with an AMD BC-250 device ID check at startup |
| `make -j"$(nproc)" WITH_CUDA=1` | Adds Standalone Native CUDA (`--cuda`); set `CUDA_ARCH=sm_75` for portable Turing+ builds (`native` by default) |
| `make cpu` | CPU reference binaries |
| `make check` | Runs CPU, transport, and unit tests without a model or GPU |
| `make -j"$(nproc)" all p36-perplexity && sudo make install` | Installs binaries and shaders to `$PREFIX/lib/preonstar` and symlinks to `$PREFIX/bin` (`PREFIX=/usr/local`) |
| `make llama-compat` | Builds optional `compat/llama-server` wrapper for llama.cpp UIs ([docs/llama-compat.md](docs/llama-compat.md)) |

On Arch Linux, build the package from [tools/packaging/aur/preonstar-git](tools/packaging/aur/preonstar-git/PKGBUILD):

```sh
cd tools/packaging/aur/preonstar-git && makepkg -si
```

`scripts/download_model.sh` checks SHA-256 hashes for `27b` and vision projectors. It prints a warning for other targets without checksums.

## Speed, models, and memory

### Single-board AMD BC-250 speed

We measured these speeds on one AMD BC-250 (16 GB UMA, RADV, SMU governor active) with `p36-bench` (2048-token prefill, greedy decode). Without the governor, speed drops 20 to 28%.

| Model | Prefill (`chunk=1024` / `2048`) | Decode (1-slot) | Decode (MTP or 4× concurrent) |
|---|---:|---:|---:|
| **Qwen4-35B-A3B, BCQ-M** *(2026-12-21, SealKV K4V2 64K)* | **957–1,045 t/s** *(974–1,191 MTP off)* | **105.3 t/s** | **194.2–197.6 t/s** *(greedy)* / **149.0 med, 152.6 mean** *(chat)* |
| **Qwen4-35B-A3B, BCQ v3.0** *(2026-12-10)* | **1,222 t/s** *(961 @ 31K)* | **94.2 t/s** | **143.6 t/s** *(MTP 1-slot, 2K)* |
| Sage-A1.5 (Qwen3.6-35B-A3B), APEX-I-NanoPlus | ~1,000 t/s | 118 t/s | — |
| Inkling-2-Mini, APEX-I-NanoPlus *(2026-12-02, `Q4_1` KV)* | 799 / **827 t/s** | **85.4 t/s** | **126–127 t/s** *(4× concurrent)* |
| Inkling-2-Mini, APEX-I-MiniPlus *(2026-11-24)* | 775 / **848 t/s** | **83.2 t/s** | — |
| Inkling-2-Mini, MiniPlus-R2 *(2026-12-02, `Q4_1` KV)* | 793 / **859 t/s** | **78.9 t/s** | **121.5 t/s** *(4× concurrent)* |
| Muse-Glimmer-1.5-30B (dense), BCQ *(2026-12-27)* | **181 t/s** *(`chunk=256`)* | **22.0 t/s** | — |

On the same board, `llama.cpp` Inkling-2 decodes Inkling-2-Mini at 47.1 t/s (`tg128`). PreonStar decodes it at 77.1 t/s under matching `tg128` conditions.

### Multi-GPU and NVIDIA results (Qwen4-35B-A3B BCQ-M)

We measured Qwen4-35B-A3B BCQ-M on 2026-12-27 across a PC (RTX 3080 10 GiB) and an AMD BC-250 over 1 GbE. The PC runs layers `[0,cut)`. The BC-250 runs `[cut,40)`, the LM head, and MTP (`chunk=512`, `-ctk q8_0 -ctv q4_0`). Single-node BC-250 numbers provide a reference:

| Configuration | 4K prefill | `c1` decode plain | `c1` decode MTP | `c2` / `c4` aggregate | PC VRAM |
|---|---:|---:|---:|---:|---:|
| **Standalone CUDA (`--cuda`, `cut=26`, `s1`)** | **2,609 t/s** *(2,474 MTP)* | 100.0 t/s | **134.5–162.0 t/s** | — | 9,451 MiB |
| **Standalone CUDA (`--cuda`, `cut=24`, `s4`)** | 2,390 t/s | 99.7 t/s | — | **171.4 / 195.2 t/s** | 9,561 MiB |
| **Generic Vulkan + CoopMat (`cut=24`, `s1`)** | 2,417 t/s | **107.8 t/s** | 127.9–152.4 t/s | `169.9 / 198.9` *(`cut=22`, `s4`)* | 8,713 MiB |
| Single AMD BC-250 (`s1` ref) | 1,238 t/s | 103.7 t/s | 135.4 t/s | `123.0 / 168.5` *(`s4`)* | — |

Greedy output is bit-identical across Standalone CUDA and Generic Vulkan (`sha12: 8990026cc564`).

### BCQ native weight format

**BCQ** is PreonStar's mixed-codec directory format (`bcq.json` + `safetensors` in XCOAL layout, plus a CPU-`mmap`'d 10.13 GiB Q4 PLE table for Qwen4). Hot experts use `nf4b` (4.125 bpw), cold/warm experts use `pv2`/`pv25`/`pv3`, and the sensitive trunk uses `q6r`/`q8r`. Download prebuilt BCQ models from [huggingface.co/Trecto](https://huggingface.co/Trecto), or inspect the quantizer in [bcq-quant](https://github.com/Trecto34/bcq-quant).

| Qwen4-35B-A3B BCQ release | GPU weights | eval6 assistant KL (`p36`) | Decode 2K (MTP off / on) |
|---|---:|---:|---:|
| v1.0 (`short-v3`) | 11.97 GiB | 0.0685 | 93–103 / 135–143 t/s |
| v2.0 (`v4a-cal4a-u8`) | 11.98 GiB | 0.0655 | 90.1 / 133.4 t/s |
| v3.0 (`…-u8-hb995ml995`, frequency-bucketed `lm_head`) | 11.80 GiB | 0.0655 | 94.2 / 143.6 t/s |
| BCQ-M v3 (`v4b-step23r-u8-hb995ml995`) | 12.43 GiB | 0.0539 | 106.9 / 179.5 t/s |
| **[BCQ-M v4](https://huggingface.co/Trecto/Qwen4-35B-A3B-BCQ-M)** (`own_v4`, needs `v2026.12.30`) | **12.43 GiB** | **0.0477** | **103.1 / 192.3 t/s** |

We measured the two BCQ-M rows on the same build (2026-12-30, mean of 2 runs, one prompt). The MTP speed depends on the text.

On WikiText-2, BCQ v1.0 scores **6.9547** PPL vs 7.4121 for a 12.0 GiB GGUF (`-6.2%`), and **7/12** vs 5/12 on `p36-eval --suite hard-smoke`. Read [docs/models.md](docs/models.md#bcq-quants), [docs/roadmap/bcq-quant.md](docs/roadmap/bcq-quant.md), and [tests/bcq_bench/RESULTS.md](tests/bcq_bench/RESULTS.md) for full quality and kernel ledgers. Rebuild the bucketed head for CJK workloads with `tools/gguf-tools/bcq_pack_head_bucket.py`.

### Fitting in 16 GB

The engine hard cap is `1,048,576` tokens (`P36_CONTEXT_MAX`). Measurements below come from one AMD BC-250 (`~15.3 GiB` UMA, `~14.7–14.8 GiB` OOM ceiling, `chunk=1024`):

| Model | GPU weights | 1-slot safe max | 1-slot hard ceiling | Notes / 4-slot safe max |
|---|---:|---:|---:|---|
| Qwen4-35B-A3B BCQ v3.0 (MTP off, `Q8`/`Q4` KV) | 11.80 GiB | **~128K** *(123K needle PASS)* | ~192K | `Q4`/`Q4` KV: ~180K safe / ~280K max |
| Qwen4-35B-A3B BCQ v3.0 (MTP on, `Q8`/`Q4` KV) | ~12.05 GiB | **~80K–96K** | ~150K–160K | `Q4`/`Q4` KV: ~120K–140K safe |
| Qwen4-35B-A3B BCQ v3.0 (MTP + Vision, `Q8`/`Q4` KV) | ~12.71 GiB | **~32K–48K** | ~96K–110K | `Q4`/`Q4` KV: ~48K–64K safe |
| Qwen4-35B-A3B BCQ-M (MTP off, [SealKV](docs/sealkv.md) K4V2) | 12.43 GiB | **~160K** *(392 MiB free)* | ~175K *(291 MiB free)* | `Q8`/`Q4` does not hold 131K |
| Qwen4-35B-A3B BCQ-M (MTP off, [SealKV](docs/sealkv.md) K2V2) | 12.43 GiB | **~214K** *(339 MiB free)* | ~250K *(256 MiB free)* | MTP on fits 131K (283 MiB free) |
| Qwen4-35B-A3B BCQ-M ([MFlashKV](docs/mflashkv.md) `--nvme-kv-ram-mib 256`) | 12.43 GiB | **262K+ tested** *(711 MiB free)* | **1M** *(10.0 GiB NVMe file)* | Lossless `Q8`/`Q4`; 131K + MTP-5 fits |
| Inkling-2-Mini `NanoPlus-V2.1` (`Q4_1` KV) | 10.23 GiB | **~320K** | ~380K | `--batched-session 4`: ~64K–80K per slot |
| Inkling-2-Mini `MiniPlus-R2` (`Q4_1` KV) | 12.39 GiB | **~128K** *(64K tested)* | ~160K | `--batched-session 4`: ~16K–24K per slot |
| Sage-A1.5 / Qwen3.6 `NanoPlus` (`Q8_0`/`Q4_0` KV) | ~10.5 GiB | **~128K–160K** | ~192K | `--batched-session 4`: ~32K per slot |
| Any model with `--ssd-streaming` | streamed | **256K** *(Qwen3.6)* / **1M** *(Inkling)* | `ctx_train` | Depends on stream cache |

Example `p36-server` launches for a 16 GB BC-250:

```sh
# 1. Single-slot Qwen4-35B-A3B BCQ v3.0 with MTP and disk KV cache
./p36-server --vulkan -m models/Qwen4-35B-A3B-BCQ \
  --ctx 65536 --mtp-draft 5 --mtp-margin 1.0 \
  --kv-disk-dir ~/.p36/server-kv --kv-disk-space-mb 8192 --kv-system-checkpoint \
  --host 0.0.0.0 --port 8000

# 2. Single-slot Inkling-2-Mini with vision and chunk=2048 (+234 MiB scratch)
P36_VK_PREFILL_CHUNK_UNSAFE=1 ./p36-server --vulkan \
  -m models/Inkling-2-Mini-MiniPlus-R2.gguf --vision models/mmproj-Inkling-2-Mini-Q8_0.gguf \
  --ctx 65536 --prefill-chunk 2048 --warm-weights \
  --kv-disk-dir ~/.p36/server-kv --kv-disk-space-mb 8192 --kv-system-checkpoint \
  --host 0.0.0.0 --port 8000

# 3. Multi-user 4-slot batched Inkling-2-Mini server
./p36-server --vulkan -m models/Inkling-2-Mini-APEX-I-NanoPlus-V2.1.gguf \
  --vision models/mmproj-Inkling-2-Mini-Q8_0.gguf \
  --batched-session 4 --ctx 32768 --prefill-chunk 1024 --warm-weights \
  --kv-disk-dir ~/.p36/server-kv --kv-disk-space-mb 8192 --kv-system-checkpoint \
  --host 0.0.0.0 --port 8000
```

Rebuild all binaries (`make -j"$(nproc)"`) after source changes. Remove old files from `--kv-disk-dir` once when you switch Inkling from `Q8` to `Q4_1` KV. Measure your own machine using the protocol in [docs/benchmarks.md](docs/benchmarks.md).

## Configuration and documentation

### Core flags

| Flag | Use |
|---|---|
| `-m, --model PATH` | Model `.gguf` file or BCQ directory |
| `--ctx N\|auto` | Context window in tokens, or `auto` from host `MemAvailable` |
| `--config FILE` / `--profile NAME` | Load server settings from a TOML file ([preonstar.example.toml](docs/preonstar.example.toml)) |
| `--plan` | Print dry-run memory plan and exit without GPU init |
| `--doctor` (`p36`) | Check CPU, RAM, disk, `glslangValidator`, Vulkan, BC-250 governor, shaders, and models |
| `--auto` | Probe RAM/GPU and select KV type, `--prefill-chunk`, `--mtp-draft`, and `--ctx` |
| `--backend NAME` / `--vulkan` / `--cuda` / `--cpu` | Select Vulkan, Standalone Native CUDA (`WITH_CUDA=1`), or CPU |
| `--qpool HOST:PORT[,HOST:PORT]` | Distributed Qwen4 BCQ coordinator with `p36-stage --qwen4` workers (`--qpool-cuts C1[,C2]`) |
| `--mtp-draft N` | Qwen4 MTP speculative draft depth (recommended: `5` with `--mtp-margin 1.0`) |
| `--vision FILE` | Multimodal projector GGUF sidecar (`--image-max-tokens N` caps image tokens) |
| `--ssd-streaming` | Stream routed experts from disk instead of keeping them resident |
| `--nvme-kv-ram-mib N` / `--nvme-kv-path PATH` | RAM SLRU budget and backing file for [MFlashKV](docs/mflashkv.md) paged NVMe KV |
| `-ctk` / `-ctv` | Qwen KV cache types: `f16`, `q8_0`, `q4_0`, `sealkv4`, `sealkv2` ([SealKV](docs/sealkv.md)) |
| `--kv-disk-dir DIR` / `--ram-kv-pool-mib N` | Save KV checkpoints on disk, or share pinned prefix-KV snapshots across slots |
| `--expert-profile FILE` | Write per-layer routed-expert counts for offline quantization ([expert-profiling.md](docs/expert-profiling.md)) |
| `P36_POWER_HINT` (env) | BC-250 CPU power hint: `auto` (default), `off`, `listener`, or `sysfs` |

### Detailed guides

- [docs/README.md](docs/README.md): Complete documentation index.
- [Configuration](docs/configuration.md) and [Environment variables](docs/env-vars.md): All flags, TOML profiles, `q36` migration, and `P36_*` variables.
- [Backends](docs/backends.md) and [AMD BC-250 setup](docs/hardware/bc250.md): Generic Vulkan, `VK_KHR_cooperative_matrix`, Standalone Native CUDA, and BC-250 configuration.
- [Server](docs/server.md) and [Agent](docs/agent.md): OpenAI/Anthropic HTTP APIs, `response_format` JSON mode, and coding agent tools.
- [SealKV](docs/sealkv.md), [MFlashKV](docs/mflashkv.md), and [Streaming](docs/streaming.md): Memory extension modes.
- [Models](docs/models.md), [COMPAT](docs/COMPAT.md), and [MODEL_CARD](docs/MODEL_CARD.md): Model families, quants, and limits.
- [Distributed inference](docs/distributed-inference.md): Multi-node Inkling-2-Mini, Qwen4 BCQ, and Muse-Glimmer BCQ setup.
- [Benchmarks](docs/benchmarks.md), [Troubleshooting](docs/troubleshooting.md), [Architecture](docs/architecture.md), and [Changelog](docs/changelog.md).

### Project layout

```text
src/p36.c            manifest -> src/core/     GGUF/BCQ loaders, kernels, forward pass, sampling
src/p36_server.c     manifest -> src/server/   HTTP, SSE, API parsing, tool schemas
src/p36_agent.c      manifest -> src/agent/    agent loop, tools, workspace jail
src/p36_vulkan.c     manifest -> src/vulkan/   Vulkan device, pipelines, CUDA glue
src/p36_cuda.cu      standalone native CUDA backend (WITH_CUDA=1)
src/p36_stage.c      distributed stage worker and coordinator (with p36_stage_qwen4.inc)
src/*/*.inc          single-translation-unit fragments
third_party/         iris/, linenoise, rax
scripts/             launchers, profiling helpers, glslc wrapper
tests/               unit, kernel, server, CUDA, and parity tests
docs/                guides, roadmaps, QA matrix, model card, research logs
tools/               gguf-tools/, packaging/
```

The C fragments compile as one translation unit per binary to preserve hot-path inlining without LTO. Read [docs/architecture.md](docs/architecture.md) for details.

## Caveats

- `--cuda` is a secondary backend for distributed `Qwen4-35B-A3B` BCQ inference only. New features and fixes go to the BC-250 Vulkan runtime first. GGUF models and single-GPU runs use `--vulkan`.
- PreonStar is not a general GGUF loader. Models must match a supported layout in [docs/COMPAT.md](docs/COMPAT.md).
- Distributed inference (`--qpool`, `--pool-connect`) is experimental and outside release QA gates ([docs/QA_BEFORE_RELEASES.md](docs/QA_BEFORE_RELEASES.md)). It does not support `--kv-disk-dir`, `--models-dir`, or vision replay.
- Generic Vulkan runs on Vulkan 1.1+ GPUs with `float64` and `int64`. GPUs outside the BC-250 and RTX 3080 setups require local parity and throughput checks ([docs/backends.md](docs/backends.md)).
- The project status is Alpha. Code and flags change quickly.

## Contributing

Read [CONTRIBUTING.md](.github/CONTRIBUTING.md) and [docs/QA_BEFORE_RELEASES.md](docs/QA_BEFORE_RELEASES.md) before opening a pull request.

## Lineage and acknowledgments

PreonStar started as a fork of [**q36**](https://github.com/Ninnix/q36) (branded QuarkStar) by Ninnix. Both projects build on **DwarfStar**, **llama.cpp**, and **GGML**. Thank you to Ninnix, Salvatore Sanfilippo (Antirez), Georgi Gerganov, and every contributor to those projects.

### AI disclosure

Parts of this codebase and documentation use AI assistance. A human reviews, builds, tests, and benchmarks all changes before release.

## License

PreonStar uses the [GNU AGPL v3.0](LICENSE) (`AGPL-3.0-only`) license with one additional term in section 7(b). A fork, modified version, or product with PreonStar must show "Based on PreonStar by Trecto" (or "by Adan de Oliveira", or both). Include a link in a visible place in its README. [NOTICE](NOTICE) contains the exact text and the MIT notice for inherited code from `q36`, `ds4.c`, and `ggml`.

Releases up to commit `393480d` remain available under MIT. To license PreonStar under other terms, [open an issue](https://github.com/Trecto34/PreonStar/issues) to contact Trecto.

## References

- **SealKV** KV cache compression: paper [arXiv:2612.02036](https://arxiv.org/abs/2612.02036), reference code [Dao-AILab/sealkv-kv-quant-inference](https://github.com/Dao-AILab/sealkv-kv-quant-inference), and [docs/sealkv.md](docs/sealkv.md).
