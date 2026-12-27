# Documentation

Read the [main README](../README.md) first. It explains the engine and shows how to run it. This directory holds the detailed guides.

## Using PreonStar

| Document | Contents |
|---|---|
| [configuration.md](configuration.md) | All CLI, server, and agent flags, KV cache options, and `q36` migration steps |
| [env-vars.md](env-vars.md) | Complete `getenv()` reference for runtime, tuning, diagnostics, and distributed variables |
| [server.md](server.md) | HTTP server, OpenAI and Anthropic endpoints, SSE streaming, tool calls, and client setup |
| [agent.md](agent.md) | Native coding agent, tools, budgets, and session model |
| [models.md](models.md) | Supported model families, quantizations, vision sidecars, and download sources |
| [llama-compat.md](llama-compat.md) | Optional `compat/llama-server` wrapper for llama.cpp UIs and BCQ pointer GGUFs |
| [streaming.md](streaming.md) | SSD weight streaming for models larger than memory |
| [sealkv.md](sealkv.md) | Optional SealKV compressed KV cache for long Qwen4 context on Vulkan |
| [mflashkv.md](mflashkv.md) | Optional MFlashKV paged NVMe sparse KV cache for Qwen4 on Vulkan |

## Running and tuning

| Document | Contents |
|---|---|
| [backends.md](backends.md) | Vulkan (`VK_KHR_cooperative_matrix`, BC-250 fast path), Standalone Native CUDA (`--cuda`), and CPU requirements |
| [benchmarks.md](benchmarks.md) | Throughput measurement steps, A/B protocol, perplexity, KL divergence, and result tables |
| [troubleshooting.md](troubleshooting.md) | Steering, debug switches, and common failure fixes |
| [hardware/bc250.md](hardware/bc250.md) | AMD BC-250 reference setup: RADV, UMA split, governor, and optional unlocks |
| [distributed-inference.md](distributed-inference.md) | Experimental multi-machine inference for Qwen4-35B-A3B (`--qpool`, `p36-stage --qwen4`), Muse-Glimmer (`p36-stage --muse-glimmer`), and Inkling-2-Mini (`--pool-connect`, `p36-stage`) |

## Developing and testing

| Document | Contents |
|---|---|
| [architecture.md](architecture.md) | Engine design, single-translation-unit layout, and module ownership |
| [testing.md](testing.md) | Test targets and CI gates |
| [../.github/CONTRIBUTING.md](../.github/CONTRIBUTING.md) | Correctness and speed regression rules for contributors |
| [QA_BEFORE_RELEASES.md](QA_BEFORE_RELEASES.md) | Release test matrix |
| [MAP.md](MAP.md) | Repository layout and old-to-new path map |
| [COMPAT.md](COMPAT.md) | Supported models and compatibility matrix |
| [MODEL_CARD.md](MODEL_CARD.md) | Model details and limits |
| [BUG_TRACKER.md](BUG_TRACKER.md) | Tracked bugs and status |
| [EVAL_DATA.md](EVAL_DATA.md) | Evaluation datasets and licenses |
| [SPEEDUP.md](SPEEDUP.md) | Speed measurement protocol and tuning notes |
| [ROADMAP.md](ROADMAP.md) | Active roadmaps and links into `docs/roadmap/` |
| [research/karpathy/CAMPAIGN.md](research/karpathy/CAMPAIGN.md) | Measurement campaign gates, noise floors, and exact commands |

## Hardware support

PreonStar targets the AMD BC-250 first. It also runs on generic Vulkan GPUs. NVIDIA GPUs can use a secondary CUDA backend for distributed inference.

- **Generic Vulkan (`make` or `make vulkan-generic`)**: Detects device capabilities at runtime. The engine enables `VK_KHR_cooperative_matrix` (`16x16x16` F16-to-F32) on NVIDIA, AMD RDNA3+, and Intel Arc GPUs. It selects the tuned fast path automatically on the AMD BC-250.
- **AMD BC-250 (`make vulkan-bc250`)**: Builds the same Vulkan backend and checks the BC-250 device ID at startup.
- **Standalone Native CUDA (`make WITH_CUDA=1`, `--cuda`)**: Secondary backend for distributed inference only. It gets less attention than the BC-250 runtime. It runs a part of Qwen4-35B-A3B BCQ on NVIDIA GPUs (`SM 7.5+`) without Vulkan initialization. The backend uses `mma.sync` and `ldmatrix` Tensor Cores on Ampere (`SM 8.0+`) and newer GPUs. It uses a portable CUDA fallback on Turing (`SM 7.5`).
- **CPU reference (`make cpu`, `--cpu`)**: Runs on any C99 host for reference and debug work.

Read [backends.md](backends.md) for capability requirements and [hardware/bc250.md](hardware/bc250.md) for BC-250 host setup.

## References

- **SealKV** KV cache compression: paper [arXiv:2612.02036](https://arxiv.org/abs/2612.02036), reference code [Dao-AILab/sealkv-kv-quant-inference](https://github.com/Dao-AILab/sealkv-kv-quant-inference), and [sealkv.md](sealkv.md).
