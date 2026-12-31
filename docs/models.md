# Models and weights

This implementation works with the Qwen3.6/3.8 35B-A3B MoE family, for example
Axion-1.0-35B and Sage (both finetunes of Qwen3.6-35B-A3B). It also works with
dense Qwen3.8-27B (Swift-1.5 IQ3_S) and Inkling-2-Mini (`inkling2_loop`:
NanoPlus-V2.1, MiniPlus-V2.1, MiniPlus-R2, GSQ-RCO-IQ3_S, with mmproj vision
sidecars) GGUFs. Native BCQ model directories work for Qwen4-35B-A3B,
Muse-Glimmer-1.5-30B, and Inkling-2-Mini ([BCQ quants](#bcq-quants)). See [COMPAT.md](COMPAT.md) for the
supported quantization matrix.

It is not a general GGUF loader. Arbitrary GGUF files will not have the tensor
layout, quantization mix, metadata, or optional MTP state that the engine
expects. The 2-bit quants provided here are verified high quality. They behave
well and call tools reliably under coding agents.

Start dense Qwen3.8-27B explicitly:

```sh
./p36-server \
  -m gguf/Qwen3.8-27B-UD-IQ3_S.gguf \
  --vulkan
```

## Vision

p36 accepts the matching Qwen3-VL projector as a disk-backed sidecar. It maps
the file without copying the model and streams one weight tensor at a time
through a reusable Vulkan buffer. The full 0.9 GiB projector is never retained
in RAM or VRAM, and the engine releases streamed pages after each dispatch.

```sh
./p36 --vision gguf/Qwen3.6-35B-A3B-mmproj-F16.gguf
./p36 -m gguf/Qwen3.8-27B-UD-IQ3_S.gguf \
  --vision gguf/Qwen3.8-27B-mmproj-F16.gguf
```

At the interactive prompt, `/read photo.jpg` and `/read image.png` submit an
image turn, optionally with a prompt (`/read photo.jpg Describe this image`).
JPEG/PNG decoding is built in. Vision prompt execution currently requires
Vulkan. `p36-agent --vision FILE` exposes `view_image` for local files.
`p36-server --vision FILE` accepts OpenAI image data URIs, Responses image
blocks, and Anthropic base64 images (it rejects remote image URLs). The server
keeps a reusable cache of encoded images so repeat images in a conversation are
not re-encoded: up to 32 entries, LRU-evicted at insert when over budget, with a
default budget of **192 MiB** (one 1600x1000 screenshot is ~10 MB of fp32
embedding + PNG, so this holds the 16-image request limit). Override with
`P36_VISION_CACHE_MAX_MIB` (whole MiB, 1..4096; invalid values fall back to the
default). The budget counts exactly the cache-owned allocations — the encoded
image copy plus the fp32 embedding (`token_count x embd_dim x 4` bytes); it does
NOT include request-owned embedding copies (freed when the request finishes),
the ViT encode staging buffers, session KV for image tokens, or Vulkan/GTT
vision buffers, which are separate consumers. Projector weights stay streamed
from disk. Vision sessions can be saved and resumed as *agent*
sessions (`p36-agent --vision FILE`, `/save` and `/switch`): the checkpoint
records the SHA-256 hash of every image, the multimodal (M-RoPE) position
metadata and the mmproj identity, the payload restores the vision spans and
rope delta, and loading against a different projector or corrupt metadata
fails fast with a clear error instead of silently restoring garbage (see
docs/agent.md for the exact guarantees and limits — restored sessions can be
extended but not rebuilt, since embedding floats are never persisted).
`p36-server --kv-disk-dir` still skips vision sessions; its own cache envelope
has no vision binding block yet.

The 2 bit quants use a very asymmetrical quantization. Only the routed MoE
experts are quantized, up/gate at `IQ2_XXS` and down at `Q2_K`. These experts
are the majority of the model space. The engine leaves the other components
(shared experts, projections, routing) untouched to guarantee quality. The
resulting weight footprint is roughly 10-11 GB, which fits the BC-250 with room
left for KV cache and OS.

The higher-quality mixed model keeps that layout for layers 0..33 and uses
`Q4_K` routed gate, up, and down tensors in layers 34..39. Its roughly 13 GB
weight file is intended for SSD streaming on 16 GB machines.

Download one main model.

```sh
./scripts/download_model.sh q2-imatrix   # 16 GB unified memory machines
./scripts/download_model.sh q2-q4-imatrix # higher quality; stream on 16 GB machines
./scripts/download_model.sh 27b           # Dense Qwen3.8-27B IQ3_S
```

Choose one. The first target matches the compiled default path. Select the
second explicitly:

```sh
./p36 -m gguf/Qwen3.6-35B-A3B-Layers34-39Q4KExperts-OtherExpertLayersIQ2XXSGateUp-Q2KDown-Q8Rest-imatrix.gguf \
  --ssd-streaming -p "Hello"
```

The script downloads Qwen3.6 models from
`https://huggingface.co/Ninnix96/Qwen3.6-35B-A3B-gguf` and dense Qwen3.8-27B
from `https://huggingface.co/unsloth/Qwen3.8-27B-GGUF`. It stores files under
`./gguf/`, resumes partial downloads with `curl -C -`, and updates
`./p36moe.gguf` to point at the selected model for older scripts.

For the reasoning-efficient Swift derivative, the practical tier for this
16 GB BC-250 is IQ3_XXS, from `ukisai/Swift-Qwen3.8-27B-GGUF`:

```sh
./scripts/download_model.sh swift-iq3
./p36 --vulkan -m gguf/Swift-Qwen3.8-27B-IQ3_XXS.gguf --ctx 4096 --nothink -p "Explain why the sky is blue in two sentences."
```

IQ4_XS had a dedicated bounded-memory profile, but its 14.6 GiB file was
removed. It was unusably slow on this hardware, and full residency triggered
the host OOM killer.

## BCQ quants

BCQ (BC-250-native Quantization) is this project's own mixed-codec weight
format. It is a directory (`bcq.json` plus safetensors payloads) in the XCOAL
layout, not a GGUF. `p36` loads it natively with dedicated Vulkan shaders. UIs
that only accept `.gguf` can use a pointer file (see
[llama-compat.md](llama-compat.md#bcq-models)). The quantizer and its receipts
are in [bcq-quant](https://github.com/Trecto34/bcq-quant).

| BCQ quant | Base model | GPU-resident |
|---|---|---:|
| [Qwen4-35B-A3B-BCQ-M](https://huggingface.co/Trecto/Qwen4-35B-A3B-BCQ-M) (v4; v3 on the `v3` branch) | Qwen4-35B-A3B | 12.43 GiB |
| [Qwen4-35B-A3B-BCQ](https://huggingface.co/Trecto/Qwen4-35B-A3B-BCQ) (v3.0) | Qwen4-35B-A3B | 11.80 GiB |
| [Qwen4-35B-A3B-Unbound-BCQ](https://huggingface.co/Trecto/Qwen4-35B-A3B-Unbound-BCQ) (v3.0) | nokeepai/Qwen4-35B-A3B-Unbound | 11.80 GiB |
| [Swift-Qwen4-35B-A3B-BCQ](https://huggingface.co/Trecto/Swift-Qwen4-35B-A3B-BCQ) (v3.0) | Swift-Qwen4-35B-A3B | 11.98 GiB |
| [ThinkingCap-Qwen4-35B-A3B-BCQ](https://huggingface.co/Trecto/ThinkingCap-Qwen4-35B-A3B-BCQ) (v3.0) | ThinkingCap-Qwen4-35B-A3B | 11.81 GiB |
| [Qwen4-35B-A3B-Fable-5-Coding-Distilled-BCQ](https://huggingface.co/Trecto/Qwen4-35B-A3B-Fable-5-Coding-Distilled-BCQ) (v3.0) | Qwen4-35B-A3B-Fable-5-Coding-Distilled | 11.81 GiB |
| [Inkling-2-Mini-BCQ](https://huggingface.co/Trecto/Inkling-2-Mini-BCQ) (v1.0) | Inkling-2-Mini + Adaptive-Harmonic sidecar | 11.63 GiB |
| [Muse-Glimmer-1.5-30B-BCQ](https://huggingface.co/Trecto/Muse-Glimmer-1.5-30B-BCQ) (v1.0) | meta-models/Muse-Glimmer-1.5-30B (text only) | 11.07 GiB |

The Qwen4 packs also need the 10.13 GiB q4 PLE n-gram table (`ple_ngram.bin`,
mmap'd from disk) and optionally the MTP draft head. The Inkling-2 pack bundles
the Adaptive-Harmonic Orbit-2 sidecar. Each model card states the minimum
PreonStar commit. The bucketed-head v3.0 packs need `4882b3d` (tag `bcq-v3.0`),
the Inkling-2 pack needs `022569d`, the Muse-Glimmer pack needs `v2026.12.27`,
and BCQ v4 packs need `v2026.12.30` and Vulkan. Download one with
`hf download <repo> --local-dir <dir>` and pass the directory to `-m`.

## Muse-Glimmer-1.5-30B (`muse_glimmer`)

Muse-Glimmer-1.5-30B is a dense model with 52 layers. PreonStar runs its text part from a BCQ directory on Vulkan:

```sh
./scripts/download_model.sh muse-glimmer-bcq
./p36-server --vulkan -m <dir>/Muse-Glimmer-1.5-30B-BCQ --ctx 8192
```

- `p36-server` supports chat, reasoning, parallel tool calls, strict JSON schemas, `/v1/messages`, `/v1/responses`, and the KV disk cache.
- The server renders the prompt with its own code, not with `chat_template.jinja`.
- Speed on one BC-250 (2026-12-27, `p36-bench`, `v2026.12.27`): 180.7 t/s prefill (`chunk=256`) and 22.0 t/s decode at 2048 tokens. See [benchmarks.md](benchmarks.md).
- Limits: no images, no MTP, no `p36-agent`, no CPU backend, and no `--batched-session` test. The longest tested context is 4406 tokens.
- To check a build on a GPU, run `python3 tests/muse_glimmer_check.py MODEL_DIR`.

## Inkling-2-Mini (`inkling2_loop`)

Inkling-2-Mini is Thinking Machines' looped MoE architecture. It has 24
physical layers executed as 48 logical layers, 40 sliding-window attention
layers with a 1024-token window, 8 full-attention layers, and 1M trained
context. PreonStar
runs both APEX-I and upstream `llama.cpp` PR #32695 loop-controller tensor
layouts through dedicated Vulkan shaders (`vulkan/inkling2_*.comp`).

Tested quants on the 16 GB BC-250:

- **APEX-I NanoPlus-V2.1** (`10.23 GiB`) and **MiniPlus-V2.1** (`12.09 GiB`):
  custom mixed quants with `Q4_K`/`IQ3_XXS` gate-up and `IQ4_NL` down experts.
- **MiniPlus-R2**
  ([Inkling-2-Mini-Unbound-v3.1-MiniPlus-R2-GGUF](https://huggingface.co/Trecto/Inkling-2-Mini-Unbound-v3.1-MiniPlus-R2-GGUF),
  `12.39 GiB`): `Q6_K` attention output / `lm_head`, `Q4_K`/`IQ3_XXS` gate-up,
  `IQ4_NL` down. The default affine `Q4_1` KV cache uses `10 KiB/tok` for full
  attention plus `50 MiB` SWA. With it, `MiniPlus-R2` fits **`~128K` safe /
  `~160K` hard** context on a 16 GB BC-250 (up from `~40K` safe / `~48K` hard in
  `F16`).
- **GSQ-RCO-IQ3_S**: supported via dedicated `IQ1_S` gate-up, `Q2_0` down, and
  8-token `BF16` prefill kernels (`matmul_bf16_t8`).

Inkling-2-Mini vision `mmproj` sidecars are supported via `--vision` /
`--vision-dir` / `--vision-for` (same streaming projector path as Qwen3-VL).

## Building for the target platform

Build for the target platform:

```sh
make                  # Linux / generic Vulkan, automatic BC-250 fast path
make vulkan-generic   # explicit generic Vulkan build
make vulkan-bc250     # Vulkan build that requires a BC-250 at runtime
```

The normal and CPU-only builds are self-contained. They do not require a
llama.cpp checkout or GGML libraries. Only explicit optional reference targets
under `make test-llama` and `make test-vectors-local` use those.

The vendored JPEG/PNG decoder in `third_party/iris` is Copyright (c) 2026
Salvatore Sanfilippo and distributed under its included MIT license.

`gguf/Qwen3.6-35B-A3B-AntirezExperts-IQ2XXS-gateup-Q2K-down-Q8rest.gguf` is
the default model path used by all runtime binaries. Pass `-m` to select another
supported GGUF from `./gguf/`. Run `./p36 --help` and
`./p36-server --help` for the full flag list.

If you want to regenerate GGUF files, quantize community fine-tunes or
abliterated models (via `--strip-nextn`), or collect a new imatrix, see
[tools/gguf-tools/README.md](../tools/gguf-tools/README.md). Those tools support offline
Qwen3.6 model-building work. The native quantizer accepts Q8, F16, or BF16
inputs, and imatrix collection still uses the optional llama.cpp tooling.

`./scripts/download_model.sh mtp` fetches the optional speculative decoding support
GGUF for Qwen 3.6 MoE. You can use it with the `q2-imatrix` and
`q2-q4-imatrix` main models, but you must enable it explicitly with `--mtp`.
The current MTP/speculative decoding path is still experimental. It is
correctness-gated and currently gives at most a slight speedup, not a
meaningful generation-speed win.
