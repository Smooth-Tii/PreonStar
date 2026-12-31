# Changelog

## Unreleased

- `scripts/download_model.sh qwen4-bcq` now downloads the BCQ v4 pack Qwen4-35B-A3B-BCQ-M into `gguf/Qwen4-35B-A3B-BCQ-M`. Before, it
  downloaded Qwen4-35B-A3B-BCQ v3.0; that folder is not changed. The Qwen4 profiles in `preonstar.example.toml` use the new folder.
- `scripts/download_model.sh qwen4-bcq*` no longer downloads the optional Q8_0 PLE table (`ple/ple_ngram_q8_0.gguf`, 20.27 GiB). The
  default `bcq.json` does not use it. After the download, the script prints the command that gets it.
- `p36-server --plan`, `--ctx auto` and `--auto` now count the shards in the `experts/` and `layers/` folders of a BCQ pack. Before,
  they left out about 10 GiB of weights, so the maximum safe `--ctx` was too high. An explicit `--ctx` still starts as before.
- The current `unsloth/Qwen4-35B-A3B-GGUF` files load (`expected 881 tensors, got 911`). They have the draft head inside as block 40,
  which is not used and not loaded into GPU memory, and `ple_conv1d` as F16, which the loader now converts to BF16.

## v2026.12.30 — BCQ v4 packs, CUDA vision, and `--qpool` images and caching (#76, #77)

- **BCQ v4 packs (`format_version` 2) on Vulkan.** Each group of 128 weights in the `pv2`/`pv25`/`pv3` experts has a 2x2 matrix,
  selected by the same scale byte as in v3, so the size does not change. Qwen4-35B-A3B BCQ-M: eval6 assistant KL 0.0477 on the
  BC-250 (v3: 0.0539). Decode at 2K is 103.1 t/s (v3: 106.9 t/s) without MTP. v3 packs run as before: their shader files are
  byte-identical and their prefill logits are equal. `--cuda` refuses a v4 pack, and `--qpool` with a v4 pack is not tested.
- `--qpool` status: `GET /qpool` and the HUD show the pool topology and the workers. A tool turn now rolls back to a checkpoint and
  does not prefill the prompt again, and the prefix cache keeps four snapshots with the system prompt and tools pinned.
- Distributed FP16 hidden-state wire (`--qpool`, `QS_F_HIDDEN_F16` / `QS_CAP_HIDDEN_F16`): Qwen4 pool stages now negotiate FP16 boundary transfers automatically when `--parity` is off (halving boundary wire traffic on `QS_STEP` and `QS_STEP_BATCH`, using AVX2+F16C SIMD clamped to `±65504`; `P36_QPOOL_HOP_F16=0` forces FP32, older workers stay on FP32).
- Standalone CUDA Graphs (`P36_CUDA_GRAPHS`, default on): `--cuda` decode (`n_tok=1`) and MTP verify (`n_tok=2..15`) hoist the CPU PLE gather and capture/replay the full stage in a single `cudaGraphLaunch` with an async 32-byte `d_step` update (bit-exact vs ungraphed across dense and QSA regimes; auto-invalidated on VRAM free).
- Cross-slot `--qpool` RAMKV (`--ram-kv-pool-mib` / `P36_QSTAGE_RAM_KV_MIB`): `p36-stage` workers now support a bounded in-RAM LRU checkpoint store (`QS_CAP_RAM_CKPT`, `QS_SAVE_STAGE_RAM = 47`, RAM-first `QS_LOAD_STAGE`), enabling `--ram-kv-pool-mib` under `--qpool` with longest-prefix lookup, worker-reconnect invalidation, stale-key pruning, and MTP-filled prefix capture.
- Tool-turn canonicalization and mid-generation GDN snapshots: `append_qwen4_tool_calls_text()` now honors `calls->raw_tool_text` and `build_tool_checkpoint_suffix()` matches untrimmed Qwen4 history rendering (eliminating avoidable tool-turn retokenization divergence); decode now also takes one non-pinned GDN snapshot at `</think>` close (or pre-`<tool_call>` when thinking is off) on both single-board and `--qpool` (including 2-worker pools).
- Adaptive per-request MTP draft depth (`P36_MTP_ADAPT=1`, opt-in): EMA acceptance-rate controller in [p36_mtp_load.h](../src/p36_mtp_load.h) trims wasted verify rows during sustained low-acceptance spans and ramps back up on full accepts (single-board and `--qpool`; excluded from `HELLO_EXT`, disabled in parity/quality/forced-schedule modes).
- Distributed vision (`--qpool` + `--vision` / `--vision-dir`): Qwen4 BCQ pool coordinators now encode images locally and forward M-RoPE `rope_delta`, QSA `pre[9]`, and per-token `(t,h,w)` positions over `QS_STEP` (`QS_F_POS3` / `QS_CAP_POS3`), with fused CUDA M-RoPE kernels and zero overhead on text-only sessions.
- Images with `--cuda`: the Qwen-VL vision encoder now runs on the GPU. Before, `--cuda` sent it to the scalar CPU path, so a
  1716x1330 image looked like a freeze for minutes. New: a Tensor Core flash attention kernel (cuBLAS below SM 8.0), CUDA versions
  of the vision operations and of the F16 / Q8_0 weights, and layer streaming through mapped host memory with one fence for each
  buffer. An RTX 3080 encodes 2268 tokens in about 0.44 s and 4000 tokens in about 0.88 s, and frees all vision VRAM afterwards.
- Images with `--qpool`: decode now uses MTP and CUDA Graphs, as text does. Before, each image session ran plain decode without
  graphs. The last stage now also fills the MTP KV of the image rows. **Update `p36-stage` on the workers too.**
- Images with `--qpool`: a changed tool call or a repeated prompt now rolls back to a mark after the last image. Before, the pool
  refused every mark in an image session, and the server prefilled the whole prompt again (`WARN vision: live KV shares ...`).
- `--qpool`, wrong answers after an image: a text prompt that loaded its prefix from the RAM or disk KV store kept the image
  position offset of the earlier session on the worker, so the worker layers ran at shifted positions. A load now clears it.
- Images with `--cuda` and little free VRAM: the encoder now puts its work buffers in host memory instead of a refusal
  (`insufficient free memory to encode image`). The result is identical, but the encode is slower: 1.9 s, not 0.5 s, for
  2268 tokens with 229 MiB free, and 9.9 s with 160 MiB free. It refuses only when the FP16 scratch does not fit.
- `--cuda`: a large upload from pageable memory could still be in flight when the next kernel started. It now runs on the engine stream.
- Strict `json_schema` with MTP or prompt lookup: a control token in a draft, for example `<|im_start|>`, could get into a JSON
  string as text. The server now refuses it there, as it does for every other token.
- Images with Qwen3.8-27B on Vulkan: a work buffer of the encoder was too small for the last step (4608 floats for each image token,
  5120 needed). The read of the result failed, and the image was encoded a second time on the CPU.
- `reasoning_effort: medium` with a Qwen4 chat template: the template refuses `medium`, and the server silently used the built-in
  prompt, so template features such as `{REASON:...}` tags were lost. `medium` now becomes `high` there, and each template
  failure writes a `chat template failed` line to the log.
- `--qpool`: a request with a strict `json_schema` gets HTTP 400 at once. Before, it failed only after the whole prefill.
- `--auto` with SealKV: disk and RAM KV cache keys now use the live engine's resolved KV cache types and prefill chunk instead of the pre-`--auto` options copy, and KV store failure logs now report the engine error before any leftover `errno` (#77).

## v2026.12.28 — BCQ model folders and server fixes (#73-#75)

### 2026-12-28 — BCQ multi-model folders

- Passing a folder of BCQ models to `-m` / `--model` now serves it as a multi-model catalog, the
  same as `--models-dir DIR`. The folder itself has no `bcq.json`; each subdirectory that has one is
  a model. GGUF files in a catalog folder are listed too.
- The catalog starts unloaded unless `-m` also names a model. `GET /models` and `GET /v1/models`
  list every model with `status.value` `loaded`, `loading` or `unloaded`; `GET /models/<id>` and
  `GET /v1/models/<id>` return one entry.
- `POST /models/load` and `POST /models/unload` (also under `/v1/models`) load one catalog model,
  swapping out the resident model first, or unload it and free the engine, session, KV cache and
  memory. A request whose `"model"` names a catalog model still loads or swaps it automatically.
- BCQ models pair with vision sidecars, and `--auto` / `--ctx auto` resolves per model when it is
  loaded. Verified on the BC-250 with `/home/server/bcq-models`: all 6 BCQ models were listed as
  unloaded, and Inkling-2-Mini, Deckard20-BCQ-M and Muse-Glimmer-1.5-30B loaded, answered a chat
  request, swapped and unloaded.

The items below are pull requests #73-#75. **Thank you to
[@renovys](https://github.com/renovys)**, who found, fixed, tested and documented this work.

- `null` in `thinking_budget`, `thinking_budget_tokens`, `reasoning_budget_tokens` or
  `thinking.budget_tokens` is now the same as leaving that key out. The server refused the
  request with HTTP 400.
- `/v1/messages` and `/v1/responses` accept `response_language`, with the same effect as in
  `/v1/chat/completions`. They ignored it without an error.
- With `response_language`, a request that has only tool results can continue the live image
  context again, on the Qwen formats before Qwen4, unless it asks for prose in another language. The
  added language message made it look like a new conversation.
- `/v1/messages`: a plain string next to a `tool_result` block is the user's text. The Qwen4,
  Inkling-2 and Muse-Glimmer prompts dropped it.
- Strict `json_schema` supports `minItems`, `maxItems`, `minLength`, `maxLength`, `minimum`, `maximum`,
  `exclusiveMinimum` and `exclusiveMaximum`. The top level can also be an array. Before, a schema with
  one of these was refused with HTTP 400. A top level that allows both an object and an array gave
  an object only; it can now give an array.
- A request with `response_format` twice no longer leaks the first strict schema. A strict schema can
  have at most 8192 subschemas.

## v2026.12.27 — Standalone CUDA, distributed Qwen4, vision layer streaming, and server fixes (#49-#72)

### 2026-12-27 — Standalone CUDA, Cooperative Matrix Vulkan, and Distributed Qwen4 (`feat/qwen4-dist-discrete`)

#### Standalone native CUDA backend

- This backend is for distributed inference only. It is secondary to the BC-250 Vulkan runtime and will not get the same attention.
- Build the standalone CUDA backend with `make WITH_CUDA=1` (off by default). Select it at runtime with `--cuda` or `P36_CUDA_BACKEND=1` in [p36_cli.c](../src/p36_cli.c), [p36_bench.c](../src/p36_bench.c), [server_18_parse_options.inc](../src/server/server_18_parse_options.inc), and [p36_stage_qwen4.inc](../src/p36_stage_qwen4.inc).
- The backend does not initialize Vulkan and runs only CUDA code in [p36_cuda.cu](../src/p36_cuda.cu), [p36_cuda.h](../src/p36_cuda.h), and [vk_01b_cuda.inc](../src/vulkan/vk_01b_cuda.inc). It owns one CUDA stream, one cuBLAS handle, and its own VRAM or mapped-pinned buffers.
- Set `P36_CUDA_DEVICE` to choose a GPU index on multi-GPU hosts. Set `P36_CUDA_PROF=1` to print per-op GPU timings at exit.
- MoE prefill runs Ampere `mma.sync` Tensor Core kernels (`k_moe_tc`, SM 8.0+) and runs a portable fallback kernel below SM 8.0.
- Dense prefill uses cuBLAS (`cublasGemmEx` and `cublasSgemm`). Decode GEMVs use 4-row-per-CTA, 2x-unrolled `__ldg` kernels (`k_dense_q8r_gemv`, `k_dense_q6r_gemv`, `k_dense_nf4b_gemv`).
- GDN prefill uses chunked shared-memory kernels (`k_delta_net_prefill_smem`). Attention uses `half2` tiles (`k_attn_gqa8`) for dense and QSA sparse paths.
- `--cuda` currently runs only BCQ models. Unsupported Vulkan-only or GGUF ops print an error to `stderr` and exit.
- Parity test [test_cuda.cu](../tests/test_cuda.cu) passed across MoE (`M=1, 4, 40`) and dense (`q8r`, `q6r`, `M=1, 4, 33`) codecs. Builds with `WITH_CUDA=0`, `CUDA_ARCH=sm_75`, and `make cpu` compiled with zero warnings.

#### Generic Vulkan and discrete GPU VRAM

- Generic Vulkan adds `VK_KHR_cooperative_matrix` (`16x16x16` FP16-to-FP32) BCQ prefill shaders: [bcq_dense_q6r_mm_cm.comp](../vulkan/bcq_dense_q6r_mm_cm.comp), [bcq_dense_q8r_mm_cm.comp](../vulkan/bcq_dense_q8r_mm_cm.comp), [bcq_moe_gate_up_grp_cm.comp](../vulkan/bcq_moe_gate_up_grp_cm.comp), and [bcq_moe_down_grp_cm.comp](../vulkan/bcq_moe_down_grp_cm.comp).
- Vulkan enables these shaders automatically on supported GPUs. Set `P36_VK_COOPMAT=0` in [env-vars.md](env-vars.md) to disable them.
- [delta_net_cols.comp](../vulkan/delta_net_cols.comp) now uses 8 columns and `BT=8` shared-memory tiles for GDN prefill. Vulkan also enables `delta_net_decode_reg_f16` by default on `subgroup_clustered` GPUs.
- Discrete GPUs keep BCQ weights and scratch in unmapped VRAM through staged uploads, and keep session tensors in host-visible VRAM. Integrated GPUs such as the BC-250 keep their prior layout.
- PreonStar removed the hybrid Vulkan-to-CUDA timeline semaphore bridge so Generic Vulkan runs without export flags or interop overhead.

#### Distributed Qwen4-35B-A3B BCQ-M pipeline

- [core_qwen4_pool.inc](../src/core/core_qwen4_pool.inc) adds the async ping-pong prefill sender thread (`q4p_tx_main`). This thread overlaps host-to-network 16 MiB TCP transfers with stage compute.
- [core_qwen4_stage.inc](../src/core/core_qwen4_stage.inc) adds `P36_STAGE_TIMING=1` to print per-stage GPU wall time in milliseconds.
- We verified distributed Qwen4-35B-A3B BCQ-M across an RTX 3080 (10 GiB) and AMD BC-250 (16 GiB) over 1 GbE (`chunk=512`, `-ctk q8_0 -ctv q4_0`):
  - Order A (`A26 s1`, standalone `--cuda`): `2,609 t/s` plain prefill (`pp4096`), `150 ms` short TTFT, `100.0 t/s` plain decode, `134.5-162.0 t/s` MTP decode, `9,451 MiB` PC VRAM.
  - Order A (`A24 s4`, standalone `--cuda`): `2,390 t/s` `pp4096`, `171.4 t/s` (`c2`) and `195.2 t/s` (`c4`) decode, `9,561 MiB` PC VRAM, `4/4` `c4` soak pass.
  - Order A (`A24 s1`, Generic Vulkan + Cooperative Matrix): `2,417 t/s` `pp4096`, `107.8 t/s` plain decode, `127.9-152.4 t/s` MTP decode, `8,713 MiB` PC VRAM.
  - Order B (`B20`, BC-250 `[0,20)` + `--cuda` `[20,40)` with bucketed `lm_head` and MTP): `147-150 t/s` MTP decode, bit-identical greedy `128` output (`sha12: 8990026cc564`), and `3/3` needle checks at 50% and 95%.

#### Vision layer streaming

- [p36_vision_stream.h](../src/p36_vision_stream.h) and [core_08_model_open.inc](../src/core/core_08_model_open.inc) add 30-stage async double-buffered vision layer streaming for staged Qwen3-VL and Qwen4-VL GPU vision (`P36_VISION_LAYER_STREAM=1` default, `=0` legacy single-slot).
- [vk_06_prof_report.inc](../src/vulkan/vk_06_prof_report.inc) adds `p36_gpu_tensor_wait()` so the prior slot refills while the current layer runs on the GPU.
- [vk_16_bcq.inc](../src/vulkan/vk_16_bcq.inc) adds `p36_gpu_bcq_trim_x16()` to reclaim `x16_buf` immediately after vision encoding (`-26 MiB` at 775 tokens, up to `-136 MiB` at 4,096 tokens).
- On the BC-250 (`unbound20-bcq-m`, `P36_VISION_RESIDENT=0`, exact 9/9 greedy OCR parity), staged Q6R vision sped up by `1.75x–2.21x` (`text_500`: `1,710 → 773 ms`, `text_775`: `1,430 → 753 ms`, `spatial_500`: `1,337 → 764 ms`) and staged GGUF Q8_0 by `1.17x–1.33x`.
- [test_vision_stream.c](../tests/test_vision_stream.c) adds 28 unit and concurrency checks wired into `make check`, `check-asan`, and `check-tsan`.

### 2026-12-27 — Muse-Glimmer-1.5-30B

- New model: Muse-Glimmer-1.5-30B, as a BCQ directory ([Trecto/Muse-Glimmer-1.5-30B-BCQ](https://huggingface.co/Trecto/Muse-Glimmer-1.5-30B-BCQ), 11.07 GiB of weights). Text only, Vulkan only. Get it with `./scripts/download_model.sh muse-glimmer-bcq`.
- `p36-server` renders the prompt of this model natively. It supports reasoning, parallel tool calls, strict JSON schemas, prefix reuse, and the KV disk cache.
- `p36-stage --muse-glimmer` splits the model over two or more machines. See [distributed-inference.md](distributed-inference.md). An NVIDIA GPU can use `--cuda` there.
- The sliding-window KV cache now has 4096 rows, not 2048. With 2048 rows, a prefill chunk could overwrite rows that its first tokens still needed, after 2048 tokens of context. In the window check, chunk 256 was 0.121 away from the token-by-token result. It is now within 0.004 of chunk 32.
- New checks: `tests/muse_glimmer_check.py` (GPU, reference logits and chunk sizes), `tests/muse_glimmer_render.py` (prompt against the official template), and a unit test in `p36_test --server`.
- Limits: no images, no MTP, no `p36-agent`, no CPU backend.

The sections below contain pull requests #49 to #72. **Thank you to
[@renovys](https://github.com/renovys)**, who found, fixed, tested and documented all of this work.

### Server: private requests and prompt cache

- `"cache_prompt": false` now also bypasses the disk KV cache (#49). With `--kv-disk-dir`, such a
  request still restored a matching checkpoint, so `cached_tokens` was not 0. It also wrote
  checkpoints. It now reads and writes none.
- New request field `"disk_cache": false` (#55). It keeps a conversation out of `--kv-disk-dir` and
  still reuses its prefix in memory. A checkpoint file holds the prompt text, so a client can keep
  private chats off the disk. A slot that changes between the two kinds of request starts empty.
- Local Qwen4 text chats can roll back to the end of a user message or tool result when the next
  turn drops a system reminder (#64). This saves a full prefill.
- Every Qwen4 text chat now marks its prompt end (#65). A chat with thinking, whose client does not
  send the reasoning back, no longer prefills the whole conversation on each turn. The reminder can
  have any length.

### Server: valid output

- Responses are always valid UTF-8 (#50). `max_tokens` can end an answer inside a multi-byte
  character (Hangul, emoji). The server now drops an incomplete character at the end of the text,
  also directly before a stop string in a stream. Any other malformed byte sequence is written as
  `U+FFFD`, also in `/tokenize` pieces and `/detokenize`. Valid text is unchanged.
- Strict JSON Schema decoding (#53):
  - keeps UTF-8 names and values, and accepts whitespace after commas in type arrays and annotation
    objects;
  - rejects repeated declared keys, and a comma after a closed object has used all its properties;
  - no longer lets a key of a closed object or an enum string start a JSON escape. Neither could
    ever be completed. In an open object an escape can no longer hide a declared name.
- Strict JSON no longer stops on a drafted EOS before the outer object closes (#68). With prompt
  lookup alone, discarding the first draft now restores the logits for the next schema pick.
- JSON output limits whitespace outside strings (#70). A model that was not told to write JSON
  could repeat newlines until `max_tokens`, and the reply was empty.
- `/metrics` values have 15 significant digits (#51). With six digits, a counter above one million
  tokens moved in steps of 10, and short requests did not show.

### Server: thinking budget

- `thinking_budget_tokens` and `reasoning_budget_tokens`, the llama-server names, now set
  `thinking_budget` (#52). The server ignored them without an error. When a request has several of
  them, `thinking_budget` wins, then `reasoning_budget_tokens`, in any key order.
- A hard thinking budget holds with speculative decoding (#63). A verified draft could run past it.
  The draft length is now limited to the rest of the budget (local head).
- A `thinking` field without `budget_tokens` (such as `"thinking": true`, `null`, or
  `{"type":"enabled"}`) no longer resets the priority rank of earlier budget keys (#66).

### Server: `response_language`

- The retries stay active with local speculative decoding (#58). Verified drafts are checked before
  streaming, and an EOS during thinking is handled like a locally sampled EOS.
- It also covers the strings of JSON output, `json_object` and `json_schema` (#61). The prompt of
  such a request does not change. JSON validity has priority over the language. English words pass
  until the prompt or the answer has text in the selected script.
- The English word check allows words of the prompt once the answer has begun in the selected
  language, sees words glued to punctuation ("-rich"), and tries harder on lowercase words (#61).
- JSON `response_language` checks now track the JSON parser state (#69). Quotes in reasoning no
  longer turn JSON literals such as `true` into words to retry, strict mode skips closed-object
  keys and string enums, and a JSON escape such as `\n` no longer hides a word from the prompt.

### Qwen4 and BCQ: correctness

- MTP verify state (#54): each shared expert slot of the verify router now has a single writer. One
  subgroup could clear a slot after another had published its result. A rewind that discards every
  verified row now also restores the hidden row that the next draft starts from.
- Session checkpoints zero unused SealKV slots and incomplete QSA index entries (#57). This keeps
  data of an earlier request out of those bytes. The payload format does not change.

### Qwen4 and BCQ: memory

- Attention and recurrent scratch is reused after HC and PLE finish (#56). This saves 72 MiB at a
  prefill capacity of 1,024 rows, or 36 MiB at 512, on a full model. GPU recurrence also borrows the
  HC normalization buffer for Q and K, which saves another 32 MiB or 16 MiB. Quality mode and host
  recurrence keep mapped Q and K. Grouped BCQ MoE can reuse its down-projection destination for the
  float gate output, which avoids up to 16 MiB at 1,024 rows.
- Local sessions release oversized KV allocations after a reset for a short new prompt (#59). With
  Q8/Q4 KV and MTP, the change from 114,688 rows to the initial 32,768 returns 715 MiB. A live
  prefix, paged KV and distributed stages keep their allocations.
- The BCQ arena plan covers the two permutation views of the bucketed output head and the row list
  of the MTP draft head (#60). Without them the arena opened an extra 256 MiB block that stayed
  almost empty.
- `P36_BCQ_VRAM_BLOCK_MIB` gives one large weight a block of its own, so that it can go into the
  small VRAM carve-out of an APU (#60). It is off by default.
- Vulkan pooled buffers are counted once in `p36_gpu_live_bytes` (#67). Draining or evicting the
  reuse pool no longer subtracts a pooled buffer's size a second time.

### Sampled MTP

- With top-k 1 to 64 and top-p up to 0.95, sampled MTP uses a narrower cutoff so more rows fit
  within the GPU's 512 candidate slots (#71). If rounding or omitted candidates could change the
  result, MTP reads the full row without retrying. For these top-p settings, penalties and logit
  biases keep the previous cutoff.
- When a pack contains fewer than top-k candidates, the top-p and min-p checks now account for
  rounding when the full row accumulates the remaining probabilities one at a time (#71). This also
  applies with top-p disabled: a weight just below min-p can survive normalization.
- With a nonzero frequency penalty, sampled verification reads the raw target row from the first
  repeated token onward (#71). This avoids a ranking change from rounding a count times a penalty
  instead of subtracting once per occurrence. Such requests can cost more reads.

### Tests

- `test_autoplan` no longer fails when `MemAvailable` moves between two reads (#62).
- `make check` now also runs the verify snapshot, router writer, KV padding, state machine, and
  sampled MTP pack (`test_spec_pack`) tests (#71).

### Build

- Fix GCC 15 and 16 diagnostics in the CPU and Vulkan release builds (#72). Mark optional helpers,
  keep GPU locals with their uses, make the language defaults explicit, and preserve the existing
  error message size limits.
- Initialize the speculative language test's JSON state even if parsing fails, and keep the
  truncated schema fixture unterminated on newer GCC (#72).

## v2026.12.21 — Qwen4 BCQ decode & MTP speedups (BC-250)

### BCQ: faster Qwen4 decode and MTP verify (BC-250)

- **64-entry `pv3` codebook in LDS** for decode/verify MoE kernels (`vulkan/bcq_moe_gate_up.comp`,
  `vulkan/bcq_moe_down.comp`): `131.0 -> 98.7 ms` (-24.7%) and `79.2 -> 59.7 ms` (-24.6%), bit-exact.
  Tested in prefill `*_grp` kernels too and reverted (+0.9% total prefill GPU).
- **`f16vec2` (`v_pk_fma_f16`) on ALU-bound `BM=2/4/8` dense and HC kernels**
  (`vulkan/bcq_dense.comp`, `vulkan/bcq_dense_f32in.comp`, `vulkan/bcq_hc_up_mean.comp`):
  `bcq_hc_up_mean_m4` (-26.6%), `bcq_dense_q8r_perm_m4` (-19.6%, KLD `0.000001`),
  `bcq_dense_q8r_f32_m4` (-13.1%), `bcq_dense_q6r_m4` (-8.2%), `bcq_dense_nf4b_perm_m8` (-7.2%,
  KLD `0.000000`), `bcq_hc_up_mean_m2` (-6.1%), and `bcq_dense_q8r_f32_m2` (-2.0%; `q6r_m2` kept
  FP32 after regressing +14.8 ms). `M=4` KLD vs orig: `0.0122`, top-1 `97.24%`, dNLL `-0.0021`;
  `M=2` KLD vs orig: `0.0111`, top-1 `96.06%`, dNLL `-0.0114` (both tighter than shipped
  `chunk=256` prefill vs `M=4`: `0.0173`).
- **GPU routed-expert deduplication for `M=2..4` verify** (`top_k <= 8`, always on):
  `vulkan/bcq_moe_dedup.comp`, `vulkan/bcq_moe_gate_up_dedup.comp`,
  `vulkan/bcq_moe_down_dedup.comp`, wired in `src/vulkan/vk_16_bcq.inc` (27.0% duplicate expert rate
  measured at `M=4`). Uses sequential `dot_pv_lds` with `xv[8]` preloaded to keep full RDNA1 occupancy
  and bit-exact parity (`mean KLD = -0.000003`, `top1 = 100.000%`).
- Removed redundant recipe lines in `Makefile` for the three dedup `.spv` targets.
- **Dynamic script-masked MTP draft head** (`bcq_dense_q8r_perm_act_m1` via `#ifdef ACT_ROWS` in
  `vulkan/bcq_dense_f32in.comp`, `p36_gpu_tensor_fill_u32` in `src/vulkan/vk_06_prof_report.inc`,
  script bitmask tracking in `src/core/core_15_03_qwen4_stage_layers.inc` and `src/vulkan/vk_16_bcq.inc`):
  keeps `en_ascii` + `special` always on and auto-enables `latin_ext`/`cjk`/`cyrillic`/`arabic`/`other`
  from prompt and emitted tokens (self-healing mid-generation, resets on `pos0 == 0`; zero re-packing,
  lossless in law since verify always runs the full 248,320-row `lm_head`). Cuts draft head rows to
  `36,447/72,700` (50.1%) for EN/code/JSON, `48,976` (67.4%) for PT/ES, and `47,290` (65.0%) for ZH,
  dropping `bcq_dense_q8r_perm_act_m1` `40.42 -> 27.25 ms` (-32.6%, decode GPU `638.79 ms` total).
  `P36_MTP_SCRIPT_HEAD=0` disables. Replaces the rejected static ID-sorted prefix truncation.
- **Round 4 decode/verify polish** (`638.79 -> 634.20 ms` GPU, `-15.3%` vs baseline `748.70 ms`):
  - `bcq_hc_down_lo_m4` (`vulkan/bcq_q8r_1row.comp`, `HC_LO`-only `r`-outer `f16vec2`): `34.63 -> 32.16 ms`
    (-7.1%; `M=4` KLD `0.010905`, top-1 `98.031%`, dNLL `-0.0161`). `q8r_1row_m4` kept FP32 (+0.38 ms).
  - `vulkan/router_topk_dedup.comp` (wave64 + `subgroupBallot`, fused into `router_topk` for `M=2..4`):
    `10.28 -> 9.57 ms` (-6.9%), eliminating 1,320 dispatches; bit-exact (0 KLD delta).
  - `vulkan/delta_net_decode_reg_coal.comp` (E3 coalesced `j`-inner, gated `n_tok <= 4`):
    `13.06 -> 11.68 ms` (-10.6%, plain `M=1` `103.97 -> 104.82 t/s`, +5.5% vs baseline); bit-exact
    (0 KLD delta), prefill untouched.
  - Reverted `q6r_m4` `RN=2/4` experiments (`99.7 -> 120.7 / 131.8 ms`).
- **Round 5 HC combine+norm fusion & `-DU8_SC` MoE dedup** (`634.83 -> 630.31 ms` GPU, `-15.8%` vs baseline `748.70 ms`):
  - `vulkan/qwen4_hc_combine_norm.comp` (`vec4` + `subgroupAdd`, 1 barrier; `P36_HC_COMBINE_NORM=0` fallback):
    `combine` + `norm` decode `11.96 -> 7.62 ms` (-36.3%, `-2,881` decode barriers), prefill+decode
    `82.23 -> 54.13 ms` (-34.2%); host `record_ms` `87.7 -> 77.7 ms`. KLD bisect (254 tokens): exact-order
    scalar `0.000006` (100% top-1), `vec4 + subgroupAdd` `0.019432` (PPL `11.5730` vs `11.5279`).
  - Single-dispatch `-DU8_SC` `bcq_moe_{gate_up,down}_dedup_u8.spv` (auto-selected when all experts in a
    layer use `u8` scales, generic fallback kept): `gu` `92.65 -> 91.09 ms` (-1.7%), `dn` `49.30 -> 47.77 ms`
    (-3.1%), bit-exact, zero extra dispatches/barriers.
  - Rejected 2-dispatch `pv3_u8` + `other_u8` split (`+9.0 ms`: RADV raised VGPRs `80->128` / `64->80`) and
    `xv[2]` / `[[dont_unroll]] while(rem)` dedup loops (`gu_u8_xv2` `103.3 ms`, `dn_loop_u8` `54.6 ms`).
- Qwen 4 BCQ-M (`unbound14-bcq-m`, 64K SealKV K4V2, `--prefill-chunk 1024 --mtp-draft 5
  --mtp-margin 1.0`): sampled chat MTP median `126.45 -> 148.95 t/s` (+17.8%), mean `128.03 -> 152.63 t/s`
  (+19.2%, 0 loops), plain `M=1` `99.36 -> 105.29 t/s` (+6.0%), greedy MTP `2K` `167.43 -> 194.21 t/s`
  (`R4: 196.34`, `R3: 197.56`, +16.0–18.0%), startup `21.10 s`, decode GPU `748.7 -> 630.3 ms` (-15.8%).
  43K 3-needle gate passed 3/3 exact on `final_r4` (`42.12 s`, `405.3 MiB` free). Full ledger:
  [tests/bcq_bench/RESULTS.md](../tests/bcq_bench/RESULTS.md).

### Exact Qwen pre-tokenizer (ported from HOT ROD by OVERLKD Studio)

- Text tokenization on the Qwen3.5-family tokenizers (GGUF `tokenizer.ggml.pre = qwen35`, BCQ Qwen4)
  now follows the `tokenizer.json` regex exactly. The old hand-written splitter cut `/**` after a
  closing brace and newline into `/` + `**`, split a tab from the word after it (`\treturn` became
  `ĉ` + `return`), and treated every non-ASCII character as a letter. The model then saw tokens it
  never saw in training, mostly in code. Ported from
  [HOT ROD](https://github.com/ronnyplayplace-bot/overlkd-hot-rod) by
  [OVERLKD Studio](https://store.steampowered.com/publisher/overlkd) (commit `01e4884`, MIT; the notice is in the
  headers of the ported files). Inkling-2 keeps its splitter: HOT ROD enabled the new one for every BCQ pack,
  this port only for Qwen.
- Check: `tests/check_qwen_pretokenizer.py` compares `p36 --dump-tokens` with the Hugging Face
  tokenizer on 347 texts (source files, known cases, random text from all Unicode planes). New: 0
  differences in 788K tokens on BCQ-S and on Qwen3.6-35B-A3B GGUF. Old: 157 of 340 files differed.
  Inkling-2-Mini GGUF and BCQ: token IDs identical to the old build on all 340 files.
- Greedy answers can change for prompts that contain these patterns.

### License: AGPL-3.0-only

- New releases are under the GNU AGPL v3.0 only, with one additional term: a fork, modified version
  or product that contains PreonStar must show visible credit to Trecto (Adan de Oliveira) with a
  link. See [NOTICE](../NOTICE). Releases up to `393480d` stay available under MIT.

### Server: the system checkpoint works on Qwen4

- `--kv-system-checkpoint` stored nothing on Qwen4, or only the first 1,024 tokens when the request
  had tools. The Qwen4 template writes its own system turn ("Reasoning effort is set to ...", plus
  the tools) before the request's system messages, and the boundary stopped at the end of that first
  turn. It now runs to the end of the last leading system turn. fable BCQ-M, 18.4K-token system
  prompt with tools, a new chat: 17,920 tokens cached instead of 16,384 (the cold-store boundary),
  TTFT 2.7-2.9 s -> 1.2-1.4 s (`q8_0`/`q4_0`).

### SealKV keeps the prompt cache

- Disk KV checkpoints (`--kv-disk-dir`, `--kv-system-checkpoint`) and session marks work with
  `-ctk sealkv4/sealkv2 -ctv sealkv2`. Before, SealKV refused both, so every new chat prefilled the
  whole prompt. fable BCQ-M, 64K, MTP and vision, a new chat that shares the system prompt:
  18.4K tokens 18.8 s -> 1.1-1.2 s TTFT (17,920 cached; `q8_0`/`q4_0`: 1.2-1.4 s), 59.8K tokens
  68.1 s -> 1.5-2.7 s (59,392 cached), also after a restart with the files read from disk.
- Payload format version 4 for SealKV (the SealKV tensors as they are: header, sink, window ring,
  sealed blocks). The `q8_0`/`q4_0` payload is unchanged. Each cache refuses the other's payload. The
  server keys SealKV files by the cache types and `--prefill-chunk`.
- A session mark also copies the SealKV window rows: 5.2 MiB more per mark slot (10.4 MiB for 2).
- Checks: `tests/test_session_mark` (rollback after sealing passed the mark: logits bitwise equal to an
  uninterrupted session; without the window copy they differ by up to 5.0), `tests/test_payload_roundtrip`
  with `P36_TEST_CTK/CTV` (bitwise, MTP off and on), `tests/sealkv/reuse_gate.sh`. SealKV off and on:
  greedy logprobs byte-identical to e752557 (Axion GGUF, fable BCQ-M). Evidence:
  [logs/sealkv-ckpt/](research/logs/sealkv-ckpt/). See [docs/sealkv.md](sealkv.md#prompt-cache).

### Optional repetition guard for chat answers

- Set `repetition_guard` to `true` in Chat Completions to stop an answer
  that loops (12 equal lines, or a passage that repeats 8 times). The
  server keeps the partial answer with `finish_reason: "repetition"`.
  It uses the thinking loop detector without its near-equal line rule.
  Code, tables, reasoning and tool calls are not checked. Off by default.
  Based on PR #44 by renovys.

## 2026-12-18

### Release binaries

- `make dist` packs the 7 binaries, the SPIR-V shaders, `download_model.sh`, LICENSE and README
  into `dist/preonstar-<version>-linux-x86_64.tar.gz` with `SHA256SUMS`. The binaries load the shaders
  from their own folder, so the tarball runs from anywhere.
- Every binary takes `--version` (from `git describe --tags --match 'v*'`).
- `.github/workflows/release.yml`: a manual run builds the tarball (`ubuntu-22.04`, `-march=x86-64-v3`)
  as a workflow artifact; a `v*` tag also creates a draft GitHub Release. Steps:
  [QA_BEFORE_RELEASES.md](QA_BEFORE_RELEASES.md#13-binary-release).

### SealKV KV cache

- Opt-in compressed KV cache for Qwen4 on Vulkan: `-ctk sealkv4 -ctv sealkv2` (K4V2) and
  `-ctk sealkv2 -ctv sealkv2` (K2V2). On BCQ-M it holds about 175K (K4V2) and 250K (K2V2) tokens.
  See [docs/sealkv.md](sealkv.md).

## 2026-12-12

### BCQ: decode attention span follows the context length

- Below 2K context Qwen4 decode attention (attn_decode_split) used 512-key
  spans: at 1K that is n_head x 3 workgroups on 24 CUs, latency bound (0.9 MB
  of KV in 79 us per layer). BCQ packs now halve the span down to 128 until
  there are >= 192 workgroups. Unbound Qwen4 BCQ, 1K bench, 3 pairs: plain
  97.51 -> 102.34 t/s (+5.0%), MTP d5m1 178.3 -> 182.4 (+2.3%). Attention
  float order changes (greedy text drifts at near-ties, stays coherent);
  other models keep 512. `P36_VK_ATTN_SPAN=512` restores the old span.

### Qwen4: GPU starts layer 0 before the PLE row gather

- The PLE n-gram gather (CPU, ~0.5 ms) ran before the first submit of every
  forward, leaving the GPU idle. The layers recorded so far are now submitted
  (non-blocking) first. Greedy output identical; plain decode 96.96 -> 97.42
  t/s (3 pairs, 2K bench), MTP within noise. `P36_PLE_KICK=0` disables.

### MTP drafts from the hot rows of a bucketed lm_head

- **Cheaper drafts on bucketed BCQ heads:** an MTP draft ran the full lm_head
  (hot q8r + cold nf4b, 0.87 ms). It now runs only the hot rows (99.5% of the
  mass, 0.32 ms); cold rows stay -inf in the draft logits. Verify still uses
  the full head, and the accept test uses the same draft distribution, so
  output is unchanged in law. Unbound Qwen4 BCQ, 2K bench text,
  `--mtp-draft 5 --mtp-margin 1.0`: 147.8 -> 158.8 t/s (3 interleaved pairs,
  accept 94% both); decode GPU time -6.8%. `P36_MTP_HOT_HEAD=0` restores the
  full head.

## 2026-12-11

### MTP drafts again when sampling (packs without FlashHead)

- **Sampled MTP never drafted:** on the full-lm_head draft path (BCQ packs
  without FlashHead, GGUF MTP heads) the sampling branch left the draft margin
  at 0, so `--mtp-margin` (CLI default 3.0) rejected every draft: each token
  paid for an MTP forward and decoded plainly. The margin is now the top-1 /
  top-2 logit gap of the draft distribution, `T * ln(p1 / p2)`, as on the
  FlashHead and greedy paths. Qwen4 BCQ (unbound pack), 2K bench text, temp
  0.6 / top-p 0.95 / top-k 20: 81 -> 87-100 t/s (3 seeds, accept 63-72%);
  sampled decode without MTP is ~91 t/s. Greedy unchanged.

### GPU top-k for sampling with 8 < top_k <= 64

- **Sampled decode no longer copies the logits to the CPU:** with top-k 9..64
  (Qwen's top-k 20, llama.cpp's 40) `p36_session_sample` read the whole
  ~1 MB logits row and scanned it on the host, 0.55 ms per token. A new exact
  top-64 kernel (`vulkan/topk64.comp`, bitonic tile sort, 3 passes over the
  vocab) leaves 0.21 ms. Temp 0.6 / top-p 0.95 / top-k 20, same tokens for
  the same seed: Qwen4 BCQ decode 96.6 -> 100.0 t/s (interleaved pairs),
  Axion-35B 26.0 -> 32.7 t/s. `P36_VK_TOPK64=0`
  restores the host path. Test: `tests/test_topk8` (now K = 8 and 64).

### QSA sparse attention in image sessions

- **Qwen4 QSA now runs in vision sessions:** the indexer used the KV row as its
  RoPE position, so p36 fell back to dense attention from the first image on.
  The indexer Q and pooled keys now take the main attention's M-RoPE positions
  (pooled key at its block's first row, as llama.cpp `qwen4exp`). 23K-token
  session with 5 images: prefill 92.2 s -> 27.1 s, decode 36.7 -> 96.9 t/s
  (`--mtp-draft 5`). Text sessions bit-identical. Kernel test in
  `tests/test_qwen4_kernels`.

### `p36-server` log and vision sessions

- **Readable `p36-server` log:** two lines per request (`#N ←` start, `#N →`
  finish with tool names, prefill/decode totals and thinking tokens) instead of
  a line per 50 tokens; live progress as one rewritten row on a terminal;
  `WARN` for costly events. `-v` brings back progress lines, `--debug` adds a
  line per token and the full trace on stderr. See [docs/server.md](server.md).
- **Vision sessions no longer replay from token 0 after a tool turn:** when the
  next prompt leaves the live tokens (a sampled Qwen4 reply re-tokenized with
  another split, or a retried request), the server rolls back to a mark taken
  at the end of the last sync (`p36_session_mark` /
  `p36_session_rollback_to_mark`, two marks, 35.8 MB GPU each) and prefills
  only the rest. Seen as a 61 s stall at 20K context. Gate:
  `tests/test_qwen4_vision_rollback` (bitwise logits vs control).
- **Speculative decoding with images:** `p36_session_rewind` keeps a vision
  session (cheap spec-tail rewind, else the mark) instead of dropping it, so the
  server no longer turns speculation off for requests with images. With
  `--mtp-draft 3` an image request decodes at 97-101 t/s instead of 77-80.
  Greedy text with speculation differs from plain decode at near-ties, as it
  already did for text-only requests.

### llama.cpp drop-in, `/health`, API keys

- **`compat/llama-server` (optional, `make llama-compat`):** a launcher for UIs
  that run a llama.cpp folder. It translates llama.cpp flags, drops the ones
  that don't apply, and refuses TLS, `-hf` and starting without `-m`. Tested
  end to end with Unsloth Studio on an Inkling-2 GGUF and a Qwen4 BCQ. See
  [docs/llama-compat.md](llama-compat.md).
- **BCQ pointer GGUFs:** `scripts/bcq_gguf_pointer.py DIR` writes a tensor-less
  GGUF naming the BCQ directory, so UIs that only accept `.gguf` can load BCQ.
- **`p36-server`:** `GET /health` ready probe; `--api-key` / `--api-key-file`
  (Bearer or `X-Api-Key`, constant-time check, `/health` exempt).
- **llama.cpp `timings` and flag spellings in `p36-server`:** chat and
  completion responses carry llama-server's top-level `timings`, on the final
  stream chunk, so llama.cpp UIs show tok/s (seen in Unsloth Studio's monitor).
  `--ctx-size`, `--mmproj`, `--chat-template-file`, `--n-predict`, `-c 0`,
  `-n -1` work. `--jinja` (the GGUF's embedded template), `--seed`, `--alias`,
  `-np`/`--parallel` (batched sessions, `-c` split across slots),
  `--chat-template-kwargs` and `--reasoning-budget` do what they do in
  llama.cpp; device and batch-size flags are accepted and logged; other
  unknown flags still fail.

## 2026-12-08

### Qwen4 disk KV checkpoints (GGUF + BCQ), deterministic QSA top-k, BCQ vision

- **Qwen4 checkpoints carry the full session state:** the disk/staged payload
  saved only the Qwen3.5 layout (full-attention KV, GDN conv/state), so a
  restored Qwen4 session resumed with another prompt's PLE conv history, QSA
  pooled index keys and MTP KV (logits off by up to `6.3`; GGUF NanoPlus V3 and
  BCQ alike). A `Q4ST` section now adds PLE state, last-row residuals, QSA
  pools/tails (+ MTP layer) and MTP KV; one walker sizes, writes and reads it.
  Qwen4 KV keys are salted (`qwen4-state-v1`) so old-format files are never
  matched. New `tests/test_payload_roundtrip`: bit-identical continuation after
  restore on BCQ (with/without MTP), GGUF Qwen4 and Axion (payload unchanged).
- **Deterministic QSA top-512 selection:** `qsa_topk.comp` compacted with
  `atomicAdd`, giving a run-dependent block order and a racy tie pick, so Qwen4
  sparse attention (`> 2048` tokens) varied by up to `2.8` logits run to run.
  Ordered prefix-scan compaction makes replays bit-identical at the same speed
  (BCQ decode `96.2–96.9` vs `95.7–96.3 t/s`, ctx 4K–8K).
- **BCQ model directories:** the KV fingerprint read a directory as size
  `LLONG_MAX` with failed reads, so every BCQ model shared one cache identity;
  directories now hash each file. `--vision` was silently ignored for BCQ (the
  sidecar load ran after the BCQ early return) and now loads; BCQ rejects
  `--directional-steering` instead of ignoring it.
- **Qwen-VL vision weights no longer pinned on the GPU:** the resident mmproj
  copy (`586 MiB` for the Qwen4 `Q8_0` sidecar) stayed in GTT from the first
  image until shutdown. It is now released after each encode and re-uploaded
  with readahead hints (the mapping is `MADV_RANDOM`, which faulted the copy in
  4 KiB at a time). BCQ + MTP + vision at 64K: MemAvailable after an image
  `~0.6 → ~1.2 GiB`; image requests `2.0 s` each (was `4.4 s` first, `0.74 s`
  after; NVMe re-read ~0.8 GB/s). Inkling-2 vision is unchanged.

## 2026-12-02

### Inkling-2-Mini native batched decode, disk KV checkpoints, vision batching & `chunk=2048/4096` (PRs #1–#5)

- **Native 2–4 row Inkling batched decode (PR #1, #2, `2668f01`):** Added
  `p36_inkling2_sessions_eval_batch_vulkan` with multi-row MoE, dense `Q4_K` /
  `Q8_0` pair, loop controller, merged `clip_qr` / `moe_down_reduce_conv`, and
  batched `blk32`/wave32 decode attention + combine kernels, plus byte-range
  Vulkan hazard tracking (`96` ranges). Added missing `IQ1_S` / `Q2_0` cases in
  `p36_gpu_inkling2_moe_ffn_decode_batch_tensor` (`GSQ-RCO-IQ3_S` `K=2` passes
  natively at `92.7 t/s`) and fixed `tests/test_inkling2_batch_kernels` to
  validate finite outputs across `Q4_1`, `Q8`, and `F16` KV (`max_ulp=0`). On
  BC-250 (default `Q4_1` KV), `NanoPlus-V2.1` scales to `109.2 t/s` (`K=2`,
  `+26%`) and `126.3–127.1 t/s` (`K=4`, `+51%` vs ordered); `MiniPlus-R2` hits
  `121.5 t/s` at `K=4`.
- **Vision sessions in native Inkling batch (PR #4):** Allowed Inkling vision
  sessions in the native 2–4 row batch (`P36_INK_BATCH_VISION=0` kill switch),
  cutting 3-image + 1-text warm round time by `18.5%` (`6.12 s` vs `7.51 s`).
- **Disk KV checkpoints for Inkling (PR #3):** Fixed `p36_session_payload_bytes`
  `swa_cap` mismatch (`2048 → 1024`, eliminating `50 MiB` `Q4_1` / `85 MiB` `Q8`
  header inflation on checkpoints `> 1024` tokens) and updated
  `kv_cache_try_load_text` to pick the longer of exact vs reasoning-stripped
  prefix matches.
- **Prefill chunk hard clamp lifted to 4096 (PR #5):** Lifted Inkling's runtime
  prefill cap from `1024` to `4096` and updated the SWA ring commit to copy only
  the trailing `swa_kv_cap` rows when `rn > 1024`. With
  `P36_VK_PREFILL_CHUNK_UNSAFE=1 --prefill-chunk 2048`, frontier logits are
  bit-exact (`1024 == 2048 == 4096`) and prefill improves `+7.6%` to `+14.0%`
  (`MiniPlus-R2`: `793 → 859 t/s` at 2k, `559 → 602 t/s` at 32k;
  `NanoPlus-V2.1`: `799 → 827 t/s` at 2k, `550 → 591 t/s` at 32k;
  `MiniPlus-V2.1`: `775 → 848 t/s` at 2k, `715 → 815 t/s` at 4k).

### Inkling-2-Mini `Q4_1` KV cache default & long-context attention (`c8ac8f8`..`08b0010`)

- **Affine `Q4_1` KV cache default (`75ccafb`):** Inkling-2-Mini now defaults to
  affine `Q4_1` KV (`80 B/head` = `10 KiB/tok` full-attention + `50 MiB` fixed
  SWA; `-41.2%` KV VRAM vs `Q8`, `-68.8%` vs `F16`, raising BC-250 `MiniPlus-R2`
  safe max context from `~40K` to `~128K` / hard `~160K`). Override via
  `P36_INK_KV_Q8=1` (or `P36_INK_KV_Q4=0`) and `P36_INK_KV_F16=1`. Fixed
  `core_04` Inkling-2 context-memory estimation to use active KV row bytes.
- **Long-context decode attention (`746fbd7`):** Blocked full-attention KV into
  32-token contiguous per-head chunks (`blk32`: `[slot>>5, kvh, slot&31]`, 100%
  cache-line efficiency vs 62.5% strided), added `far_split` fast path,
  IEEE-754 `0x64006400` packed-f16 `Q4_1` unpack (`kvq4_h`), rescale-only
  `[[branch]]` softmax, `4.6 KB` sequential-head LDS epilogue, and forced
  `wave32` on `inkling2_attn_decode`. `MiniPlus-R2` 32k decode kernel
  `160.6 → 116.4 ms` (`-27.5%`, marginal 16k→32k bandwidth `158 → 265 GB/s`);
  no-profiler decode `+4.3%` at 32k (`68.0 → 70.9 t/s`) and `+7.9%` at 64k
  (`59.4 → 64.1 t/s`).
- **Long-context prefill attention (`c8ac8f8`, `08b0010`):** Added LDS aliasing
  + packed-f16 `P·V` (`-15.2%` kernel), then raised query tile `BQ = 8 → 16`
  (`512` threads, `64` VGPRs, `28.2 KB` LDS, `1,024` threads/CU, direct
  `kvq4_u2` unpack, contiguous `blk32` `FETCH_TILE`), cutting kernel time a
  further `-9.1%` at 16k and `-7.2%` at 32k (real 8k–16k NLL `1.9616`, `0`
  non-finite, verbatim 19k needle recall).
- **Dense `Q6_K` & `Q8_0` kernels (`87c1559`, `e28e0af`):** Added specialized
  wave32 `dense_q6k_mmq` (`-17.3%`, bit-exact), token-packed wave32
  `matmul_q8_0_mm_f16` (`-30.3%`), and specialized `dense_q6k_decode` (`-7.9%`
  kernel, `+1.14%` 2k decode, byte-identical).

## 2026-11-30

- **`p36-server` thinking self-loop guard (`45d8fc4`):** Short-period (2..8
  byte) repetition detector over the last 96 bytes of thinking raises
  `repeat_penalty` to `1.1` on first hit and closes thinking if the cycle
  persists another 96 bytes.
- **`p36-server` hardening (`51a6d77`):** Self-pipe signal shutdown, atomic
  temp+rename KV checkpoint writes, verbatim `/v1/completions` tokenization,
  `--nothink` in-band guard, `414` on oversized request lines, hardened JSON /
  base64 / XML tool-call parsing, and Inkling-2 Anthropic `tool_result` + image
  rendering.
- **Inkling-2-Mini `GSQ-RCO-IQ3_S` kernels (`4931f3d`, `a0610a5`):** Added
  `IQ1_S` gate-up and `Q2_0` down MoE kernels plus 8-token-per-workgroup
  `matmul_bf16_t8` prefill (`+6.49%` GSQ prefill, bit-identical).

## 2026-10-23

### Documentation restructured

`README.md` went from 1341 lines to ~195. It is now a front door: pitch,
supported runtimes, requirements, a copy-paste quickstart, the six flags most
people need, three reference numbers, and an index. Everything else moved into
`docs/`, which has its own index:

- `docs/architecture.md`, `backends.md`, `benchmarks.md`, `configuration.md`,
  `server.md`, `agent.md`, `streaming.md`, `models.md`, `testing.md`,
  `troubleshooting.md`, `hardware/bc250.md`.
- BC-250 setup is no longer the assumed default. It is documented as the
  **reference configuration** behind the published numbers, and the generic
  Vulkan path is described on its own terms.
- Benchmarks now explain the harness, the flags that change what a number means,
  the interleaved A/B protocol and its noise floors, and carry a result-table
  template. The published values are labelled reference points measured on one
  board, with the command to refresh them.
- Fixed: stale "QuarkStar" branding, links into sections that moved, and the
  `CONTRIBUTING.md` pointer to the disk KV cache format.

### Renamed q36 -> p36

Sources, binaries, on-disk state and documentation are now `p36`. **This is a
breaking change for existing installs**: state moved from `~/.q36` to `~/.p36`
(with `~/.q36_history`, `~/.q36_agent_history` and `<workspace>/.q36-tmp`
moving alongside) and `Q36_AGENT_CACHE_DIR` became `P36_AGENT_CACHE_DIR`.
There is no automatic migration; see "Migrating from q36" in the README for the
three `mv` commands. The only remaining `q36` strings are the upstream fork
name and the benchmark provenance table that cites it.

### Split the monoliths into fragments

`p36.c`, `p36_server.c`, `p36_agent.c` and `p36_vulkan.c` had grown to
16k/16k/15k/10k lines. Each is now a thin manifest over ordered fragments in
`src/core`, `src/server`, `src/agent` and `src/vulkan`. The fragments are
`#include`d in order into one translation unit on purpose: the build has no
LTO, so promoting a function to its own `.c` file would export it and lose
inlining on the hottest paths. Generated code is unchanged — `p36`,
`p36-server`, `p36-bench`, `p36-agent` and `p36-eval` are codegen-identical
to the pre-split build.

### CI

Added `make check` and a GitHub Actions workflow running it: every binary plus
the test modes that need neither a GGUF model nor a Vulkan device.

## 2026-10-16

- Added `repeat_penalty` (llama.cpp-style multiplicative; request alias
  `repetition_penalty`) to the sampler, the server API and `p36-agent --repeat-penalty`.
- Added `p36-server` startup defaults `--temp`, `--top-k`, `--top-p`, `--min-p`
  and `--repeat-penalty`; explicit request values still win.
- Penalized sampling now restores logits exactly instead of adding the penalty back.

## 2026-09-17

- Added Swift Qwen3.8-27B download support for `ukisai/Swift-Qwen3.8-27B-GGUF`.
- Added `run_swift.sh` with BC-250 Vulkan fast-path settings, embedded MTP,
  and automatic model-sensitive context/cache defaults.
- Added `run_swift_iq4_xs.sh` for the IQ4_XS model.
- Added a bounded dense-weight cache controlled by `P36_VK_DENSE_WEIGHT_CACHE_GIB`
  and `P36_VK_DENSE_WEIGHT_PIN_GIB`. Cache eviction drains all Vulkan work first,
  preventing use-after-free while allowing the 14.6 GiB IQ4_XS model to run on
  the 16 GiB BC-250 memory budget.
- IQ4_XS launcher defaults: prewarming disabled, 7 GiB retained prefix plus a
  reclaimable 2 GiB streaming window. Stream-window Vulkan allocations are
  recycled instead of repeatedly allocated and freed,
  1024-token context, and the same optimized Vulkan kernels as the Swift launcher.
- Updated the README with Swift download and launch instructions.
- Added the `swift-iq3` downloader target and `run_swift_iq3_xxs.sh` launcher
  for the faster IQ3_XXS Swift tier.
- Resumed and completed `Swift-Qwen3.8-27B-IQ3_XXS.gguf` at 11.67 GiB, then
  permanently deleted the unused 14.6 GiB IQ4_XS file to reclaim disk space.
- Verified the IQ3_XXS launcher with Vulkan inspection and a protected text
  generation test: `READY`, 39.92 tok/s prefill, and 21.90 tok/s generation.
- Benchmarked IQ3_XXS with `p36-bench` at 1024 context: 180.27 tok/s prefill
  and 23.01 tok/s generation without MTP; three-position MTP measured 175.21
  and 21.73 tok/s, so the launcher now defaults to one draft position.
- Tested attention span 128 at 1024 and 2048 context; it measured 23.80 and
  19.10 tok/s versus 23.01 and 22.02 tok/s at span 512, so it was rejected as
  an unreliable default optimization.
- Verified `make vulkan-generic -j2`, shell syntax, IQ4_XS Vulkan inspection, and
  a bounded single-token generation smoke test returning `READY` without a
  SIGKILL. The IQ4_XS file was subsequently permanently deleted after the
  faster IQ3_XXS replacement was validated.
- Tested a resident IQ4_XS split-heap experiment, but rejected it: the kernel
  reported 14.6 GiB of active GPU memory and the host OOM killer terminated the
  Codex process. The launcher therefore remains on the tested bounded-cache
  profile, which prevents this recurring crash.
- Enabled parallel host copies for large bounded IQ4_XS weight uploads, using
  the existing worker pool without changing GPU residency or model numerics.
- Rebuilt and retested the bounded profile after this change; the smoke test
  still returned `READY` at about 0.11 tok/s with no SIGKILL. The copy setting
  did not materially change this workload, confirming that dense weight
  turnover—not single-threaded memcpy—is the dominant limit.
- Local reference measurements with the same 1024-token prompt: Qwen3.6
  35B-A3B IQ2XXS reached 53.39 tok/s, Qwen3.8-27B IQ3_S reached 18.93 tok/s,
  and bounded IQ4_XS reached 0.11 tok/s. The first two are the practical fast
  options on this machine; IQ4_XS is capacity/I/O limited by its 14.6 GiB size.

## Karpathy bilevel setup

- Added a versioned Swift target profile under `karpathy/`; its entrypoints now
  delegate inner/outer control, persistent state, and experiment branching to
  the authoritative `~/Karpathy` implementation.
- Added `karpathy/compat_gate.sh`, which serially runs Swift IQ3_XXS smoke and
  Qwen3.5/Qwen3.6 qwen35moe CPU/Vulkan parity with per-process timeouts.
- The inner report finalizer records the gate as evidence and prevents a failed
  compatibility run from being accepted. The outer loop performs preflight and
  postflight gates and defaults to one pass to avoid unattended crash loops.
- The compatibility gate was run successfully on the BC-250: Qwen3.5/Qwen3.6
  `qwen35moe` short CPU/Vulkan parity was `OK`, followed by Swift IQ3_XXS at
  177.84 prefill tok/s and 21.19 generation tok/s, with no lingering GPU
  process.
- Added process-group cleanup for Ctrl-C in the shared Karpathy orchestrator and
  target gate, terminating active model/agent children together instead of
  leaving an orphaned `p36_test` behind.
- Reduced the shared meta-agent provider watchdog to 180 seconds per tier,
  added fallback-stage output, and exposed `KARPATHY_META_TIMEOUT` for faster
  failure when the provider is unavailable.
- Added `KARPATHY_SKIP_META=1` to bypass one scheduled meta audit and start the
  inner pass immediately when persistent cadence state lands on that audit.
- Added a project-local direct DeepSeek provider in `opencode.json`, using the
  current `deepseek-flash` API model (DeepSeek V4.1 Flash) at DeepSeek's
  official OpenAI-compatible base URL, and
  `DEEPSEEK_API_KEY`/`DEEPSEEK_API_KEY_FILE` without storing credentials.
- Added `KARPATHY_PROVIDER=deepseek` support to both shared Karpathy loops.
  Inner and outer runs use `deepseek-direct/deepseek-flash`, target the local
  OpenCode config explicitly, and stop on provider failure unless fallback is
  deliberately enabled outside this default mode.
- Added an outer-loop credential preflight so a missing DeepSeek key exits
  before any compatibility/GPU process is launched.
- Fixed the outer Python entrypoint to propagate preflight and loop failure
  statuses, and aligned the shared fallback regression fixture with the
  mandatory target compatibility-gate contract.
- The DeepSeek launcher now automatically loads the owner-only key file at
  `${HOME}/.config/deepseek/api-key`, so normal runs require no per-session
  export; explicit environment variables still override it.
- The target wrappers now select DeepSeek by default, so the persisted-key
  setup runs with `./karpathy/run_outer.sh` directly; `KARPATHY_PROVIDER=union`
  remains an explicit legacy override.
- Tightened the inner DeepSeek worker: the harness injects target/shared
  previous-attempt snapshots and requires a `LEDGER_CHECK` before source work;
  the direct model is capped at 32K context and 4096 output tokens, with a
  600-second default watchdog to stop open-ended exploratory passes.
- Failed or incomplete worker turns now skip the expensive compatibility gate;
  only a successful turn with a `LEDGER_CHECK` marker can consume GPU time on
  validation.
- Added Linux parent-death signals to the orchestrator and experiment worker;
  abrupt supervisor termination can no longer leave an orphaned DeepSeek agent
  running and consuming tokens.
- Added `--verbose`/`KARPATHY_VERBOSE=1` to both target loops; inner worker
  output now streams live to the terminal while remaining saved to its worker
  log.
- Closed and recorded the interrupted DeepSeek experiment
  `20260917T120056-9e9fa702`: its lane-split `dense_iq3_xxs_mmq` candidate was
  bit-exact but regressed down projection by about 2.7%, and the incomplete
  worker was terminated before its report. The rejected mechanism is now in
  the target `karpathy/AlreadyTried.md` ledger.

## 2026-09-17 — vllm-mxfp4 transfer audit on BC-250

- Created branch `experiment/radiance-transfer-bc250` in the clean Swift target;
  left the separate, dirty `/home/server/p36-opt` checkout untouched. Added
  `tests/benchmark_transfer.sh` to benchmark Swift IQ3_XXS and Qwen3.6 IQ2_XXS
  serially at context 1024, 16 generated tokens, safe per-model prefill chunks,
  and three repetitions by default. It kills an active benchmark on interrupt.
- Profiled both models and tested four shader ideas, reverting all source
  candidates that did not improve end-to-end throughput: 512-thread fused
  add/RMS (Swift kernel 23.64 -> 30.13 ms); integer sign-mask IQ3_XXS decode
  (Swift decode kernel 373.83 -> 407.97 ms); XOR-swizzled IQ3_XXS MMQ staging
  (Swift MMQ kernel 940.28 -> 1309.31 ms). Direct global-table reads in the
  Qwen3.6 MoE gate/up GEMM changed its 128-token kernel time 197.71 -> 194.26
  ms, but three full-context candidate runs were 932.91/913.41/953.56 prefill
  tok/s, not a reliable gain over the 951.38 tok/s single baseline point; it
  too was reverted. The model kernels remain unchanged.
- Safe prefill-chunk sweep at context 1024: Swift 64/128/256 yielded
  96.37/164.73/171.91 tok/s; Qwen3.6 256/512/1024 yielded
  720.58/858.86/951.38 tok/s. Existing defaults (256 and 1024) were best
  among tested safe options.
- Final unchanged-kernel three-run means from the new script: Swift 172.41
  prefill and 22.53 decode tok/s; Qwen3.6 923.48 prefill and 88.01 decode
  tok/s. **Accepted model-speed gain: 0% on both.** These are honest baseline
  measurements, not a claimed vLLM-MXFP4 port: neither model uses MXFP4 and
  the candidate kernel transfers failed the BC-250 speed gate. The existing
  Qwen3.6 CPU/Vulkan parity and Swift Vulkan smoke compatibility gate passed.

### Follow-up after throughput feedback

- Tried wider and narrower IQ3_XXS prefill tiles with matching Vulkan
  dispatch changes. At context 1024, the 256-token tile yielded 166.87
  prefill tok/s and the 64-token tile 161.07 tok/s, both below the 172.41
  tok/s three-run baseline for the 128-token tile. Both were reverted.
- Tested Swift's in-file MTP draft depth 2 over 128 generated tokens: 23.28
  tok/s versus 24.14 tok/s with the existing depth 1. No default change.
- Removing forced unrolling in the IQ3_XXS MMQ shader increased 128-token
  kernel time from roughly 940 to 960 ms; reverted. An eight-row IQ3_XXS
  decode variant matched the existing 24.14 tok/s generation rate over 128
  tokens, so it was also reverted. Restored the original shaders and build.
- No runtime speedup was accepted. The next meaningful step would require a
  larger change to the dominant IQ3_XXS prefill or Qwen3.6 MoE data path,
  with correctness and thermal-controlled end-to-end validation.
