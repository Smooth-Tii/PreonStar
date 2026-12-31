# Compatibility

Snapshot of what p36 loads and runs. It comes from `README.md`, the GGUF
loaders in `src/core/core_08_model_open.inc` (`weights_validate_layout`,
`tensor_type_is_routed_*`) and `src/core/core_inkling2_02_init_scratch.inc`,
the BCQ loader in `src/core/core_bcq.inc`, and the shader set in `vulkan/`.
Items marked *tested* ran on hardware. Everything else is read from the code and
may lag behind it.

p36 is not a general GGUF loader. A file or BCQ directory must match the
expected tensor layout, quantization mix, and metadata for one of the models
below.

## Models

| Model | Status | Notes |
| --- | --- | --- |
| Qwen4-35B-A3B (BCQ & GGUF) | Primary target, *tested* | Hybrid GatedDeltaNet + QSA sparse attention + 4-stream hyper-connections + layer-1 PLE (`1M` trained ctx). BCQ directory (`bcq.json` + safetensors, v1.0–v3.0, BCQ-M, Unbound, Swift, ThinkingCap, Fable-5; v3.0 uses a frequency-bucketed `lm_head`). GGUF (`qwen4exp`) uses 2-shard split (`per_layer_token_embd.weight` `IQ4_NL` or `Q5_1` CPU-mmap'd). Optional MTP head + vision mmproj sidecar |
| Qwen3.6/3.8 35B-A3B MoE family (`qwen35moe`, incl. Axion-1.0-35B and Sage) | Supported, *tested* | Q2 routed experts (`IQ2_XXS` gate/up, `Q2_K` down, `Q8_0` rest). Mixed Q2 + `Q4_K` on layers 34–39 |
| Qwen3.8-27B (dense, `qwen35`) | Supported, *tested* | `UD-IQ3_S`, Swift-1.5 / GSQ-RCO `IQ3_S` / `IQ3_XXS` derivatives. `IQ4_XS` was dropped because it was too slow and triggered the host OOM killer |
| Ternary-Bonsai-2-27B (`PQ2_0` / `PTQ1_0`) | Supported, *tested* | `PQ2_0` / `PTQ1_0` have dedicated Vulkan kernels (requires integer dot product, wave64, and subgroup arithmetic) |
| Ornith-1.5-35B-A3B and finetunes (e.g. CyberTiel) | Supported, *tested* | p36 re-quants use `IQ2_XXS` gate/up, `Q2_K` down, and `Q8_0` rest. The APEX-I NanoPlus mix has its own Vulkan prefill/decode kernels for its three expert recipes. Use `--strip-nextn` when building from a source that carries the MTP block |
| Inkling-2-Mini (`inkling2_loop`: NanoPlus-V2.1, MiniPlus-V2.1, MiniPlus-R2, GSQ-RCO-IQ3_S, BCQ) | Supported, *tested* | GGUF (APEX-I and upstream PR #32695 layouts, incl. `Q5_0`/`IQ4_NL` down) and BCQ (`Inkling-2-Mini-BCQ`, bundled Adaptive-Harmonic Orbit-2 sidecar). Dedicated `vulkan/inkling2_*.comp` and `vulkan/bcq_ink_*.comp` shaders. Affine `Q4_1` KV default (`~128K` safe / `~160K` hard on BC-250 for `MiniPlus-R2`). Vision mmproj sidecars (`inkling2v`) |
| Muse-Glimmer-1.5-30B (`muse_glimmer`, BCQ only) | Supported, *tested* on BC-250 Vulkan | Dense, 52 layers: three sliding-window layers (2048 tokens) and one global layer, in turn. 11.07 GiB of weights. Works in `p36`, `p36-server`, `p36-bench`, and `p36-stage --muse-glimmer`. No vision, no MTP, no `p36-agent`, no CPU backend. Tested up to 4406 tokens of context |
| Clover-35B-A3B (`clover_moe`) | Experimental | Block-diffusion GDN + coreset routing (`P36_CLOVER_BLOCK`). Present in code, outside release QA |
| Other GGUFs / BCQ directories | No | |

## Quantization types

### GGUF tensors

"Loader" = accepted by the layout validator (`core_08_model_open.inc` for Qwen/Clover,
`core_inkling2_02_init_scratch.inc` for Inkling-2-Mini). "Kernel" = a Vulkan
shader exists in `vulkan/` and is wired into dispatch (`vk_07_*`, `vk_08_*`,
`vk_09_*`, `vk_13_*`, `vk_14_*`).

| Tensor class | Loader accepts | Kernels found |
| --- | --- | --- |
| Routed experts gate/up | `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS` | Dedicated f32-activation GEMM / decode paths for `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` (GEMM), `IQ1_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS`, mixed `IQ2_S+IQ2_XXS`, plus Inkling-2 `Q4_K`/`IQ3_XXS`/`IQ3_S`/`IQ2_*`/`IQ1_S` kernels. Generic `moe_matvec` / `moe_gate_up` for remaining combinations |
| Routed experts down | `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ1_S`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `IQ4_XS` (plus `Q2_0`, `Q5_0`, `NVFP4` on Inkling-2-Mini) | Dedicated GEMM / sum-decode paths for `Q2_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_0`, `Q5_K`, `Q6_K`, `Q8_0` (GEMM), `IQ1_S`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL` (incl. split layout on Inkling-2), `IQ4_XS`, `NVFP4`. Generic `moe_matvec` / `moe_down_route_reduce` for the rest |
| Dense / shared-expert matrices | `F32`, `F16`, `BF16`, `Q8_0`, `Q2_0`, `PQ2_0`, `PTQ1_0`, `Q2_K`–`Q6_K`, `IQ1_S`/`M`, `IQ2_XXS`/`XS`/`S`, `IQ3_XXS`/`S`, `IQ4_NL`/`XS` | `Q8_0` (wave32 MM + f32b decode/nx), `Q2_K`–`Q6_K` (specialized decode/rows/MMQ), `IQ1_M` (+MMQ), `IQ3_S`, `IQ3_XXS` (+pair/nx), `IQ4_XS` (+rows), `IQ2_XXS`/`XS`/`S` (+pair), `Q2_0`, `PQ2_0`, `PTQ1_0` (+nx), `BF16` (`matmul_bf16_t8`), `F16`, `F32` |
| Norms, SSM state, router | `F32` (router also accepts `Q8_0`; Qwen4 `ple_conv1d` is `BF16`) | Dedicated GPU norm/conv/GDN/router shaders |

### BCQ containers (`bcq.json` + safetensors)

BCQ validates `format_version` and `arch` (`"qwen4_moe"`, `"inkling2_loop"`, or `"muse_glimmer"`),
and refuses unknown codec IDs (`src/core/core_bcq.inc`). `format_version` 1 is BCQ v3 and older. `format_version` 2 is
BCQ v4: `qwen4_moe` on Vulkan only, where each `pv2`/`pv25`/`pv3` expert group has a 2x2 matrix (`spinor_v4` tables in
`bcq.json`, bit 9 of the expert codec word, `vulkan/bcq_moe_*_v4.spv`). `--cuda` refuses it.

| Tensor class | Supported BCQ codecs | Kernels |
| --- | --- | --- |
| Routed experts | `pv2`, `pv25`, `pv3`, `nf4b` (plus `q6r` on Inkling-2; bit-8 `u8` scale flag on Qwen4 v2.0+) | `vulkan/bcq_moe_*.comp`, `vulkan/bcq_ink_moe_*.comp` (incl. M=2..4 dedup + grouped prefill) |
| Dense trunk / `lm_head` / MTP | `q6r` (6.125 bpw), `q8r` (8.125 bpw), `nf4b` (4.125 bpw, frequency-bucketed `lm_head`), `bf16_u16`, `raw` | `vulkan/bcq_dense*.comp`, `vulkan/bcq_q8r_1row.comp`, `vulkan/bcq_fh_*.comp` (FlashHead) |
| Muse-Glimmer dense layers | `pv3`, `nf4b`, `q6r`, `q8r` | `vulkan/bcq_dense*.comp`, `vulkan/bcq_mg_*.comp` |
| PLE n-gram table (`ple_ngram.bin`) | `q4`, `q8`, `q8_0`, `bf16` | CPU-`mmap`'d row gather (`ple_ngram.bin` required unless `P36_BCQ_ALLOW_MISSING_PLE=1`) |

Known gaps:

- `PQ2_0` and `PTQ1_0` Vulkan kernels require integer dot product (`have_int_dot`),
  subgroup size 64, and subgroup arithmetic; otherwise the GPU path refuses them.
- The GGUF layout validator checks mixed non-routed matrix quants by capability.
  It does not use the optional 20-tensor embedded NextN block as a proxy for the
  quant recipe.

## Backends and hardware

| Backend | Build | Hardware | Supported models | Status |
| --- | --- | --- | --- | --- |
| BC-250 Vulkan (`--vulkan`) | `make vulkan-bc250` or `make` | AMD BC-250 (`gfx1013`, 16 GB UMA) | GGUF and BCQ | Primary, *tested* |
| Generic Vulkan (`--vulkan`) | `make` or `make vulkan-generic` | Discrete NVIDIA, AMD, Intel GPUs (Vulkan 1.1+, `shaderFloat64`, `shaderInt64`) | GGUF and BCQ | *Tested* on RTX 3080 (`Qwen4-35B-A3B` BCQ with `VK_KHR_cooperative_matrix`) |
| Standalone CUDA (`--cuda`) | `make WITH_CUDA=1` | NVIDIA GPUs (Ampere+ `SM >= 8.0` Tensor Core MoE; `SM < 8.0` portable fallback; `cuBLAS` dense prefill) | `Qwen4-35B-A3B` BCQ; Muse-Glimmer BCQ in `p36-stage` only | Secondary, for distributed inference only. *Tested* on RTX 3080 |
| CPU (`--cpu`) | `make cpu` or `--cpu` | Host x86_64 CPU | GGUF and BCQ | Reference and debug only |
| Metal/macOS, Windows | None | Apple / Windows hosts | None | Not supported |

Generic Vulkan loads `vulkan_w32/` shaders on 32-lane subgroup GPUs. It auto-enables `VK_KHR_cooperative_matrix` (`16x16x16` F16 to F32) when Vulkan 1.2+, F16, and 32-lane subgroups exist. Discrete GPUs store BCQ weights and scratch in unmapped device-local VRAM.

Standalone CUDA skips Vulkan startup completely. Use `--vulkan` for GGUF models and `Inkling-2-Mini`. See [backends.md](backends.md) and [configuration.md](configuration.md) for build flags and runtime options.

## Runtime features

| Feature | Status |
| --- | --- |
| Expert streaming from SSD | Yes (`--ssd-streaming`) for GGUF MoE models larger than RAM |
| MTP (in-file / companion draft head) | **Qwen4-35B-A3B (BCQ & GGUF)**: *tested* major speedup (`--mtp-draft 5 --mtp-margin 1.0`, FlashHead / script-masked hot `lm_head`; 143.6 t/s on BCQ v3.0, 149–197 t/s on BCQ-M). **Qwen3.6 / Qwen3.8**: optional (`--mtp-draft 1` default), experimental slight speedup or net loss on BC-250 |
| External draft-model speculative decoding (DFlash, EAGLE, ...) | No |
| Vision (mmproj sidecar) | Yes: Qwen4-35B-A3B, Qwen3.6, Qwen3.8, and Inkling-2-Mini. `p36-server --models` pairs each model with its own sidecar (`--vision-dir`, `--vision-for`). Auto-selects GPU-resident vs staged (`P36_VISION_RESIDENT`) |
| KV cache types | **Qwen**: K and V `f16`, `q8_0`, `q4_0` (GPU resident default: K `q8_0`, V `q4_0`; CPU / SSD streaming: `f16`). **SealKV (Qwen4, Vulkan only)**: `sealkv4` / `sealkv2` (`-ctk` and `-ctv` must both be SealKV; see [sealkv.md](sealkv.md)). **Inkling-2-Mini**: default affine `Q4_1` (`10 KiB/tok` full-attn + `50 MiB` SWA, `blk32` blocks); `P36_INK_KV_Q8=1` or `P36_INK_KV_F16=1` overrides |
| Distributed inference (experimental, outside release QA) | **Inkling-2-Mini**: `p36-stage` + `p36-server --pool-connect` (single cut or ring; see [distributed-inference.md](distributed-inference.md)). **Muse-Glimmer BCQ**: `p36-stage --muse-glimmer`. **Qwen4 BCQ (`--qpool`)**: merged in `p36-server` / `p36-stage`, undocumented |

## Hardware reference

The tuned device is an AMD BC-250 (gfx1013, 24 CUs stock / 40 unlocked, 16 GB
unified memory). About 10–14 GB is usable for weights after the OS and KV
cache (practical OOM ceiling ~14.7–14.8 GiB). A model near 14 GiB resident can
trigger the host OOM killer.
