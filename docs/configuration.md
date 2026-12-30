# Configuration

This page explains how to run each binary and every knob that changes what it
does. Options common to all platforms are marked so. The few options specific
to one backend or one board are called out and explained in
[hardware docs](hardware/) or [backends.md](backends.md).

## CLI

One-shot prompt:

```sh
./p36 -p "Explain Redis streams in one paragraph."
```

Without `-p`, p36 starts an interactive multi-turn chat:

```sh
./p36
p36>
```

The CLI keeps the rendered transcript and the live graph KV checkpoint, so each
turn extends the previous conversation. Useful commands are `/help`, `/think`,
`/think-max`, `/nothink`, `/ctx N`, `/read FILE [PROMPT]`, and `/quit`. Ctrl+C
interrupts the current generation and returns to `p36>`.

Thinking mode is enabled by default. Use `/nothink` or `--nothink` for direct
answers. `--mtp MTP.gguf --mtp-draft 2` enables the optional MTP speculative
path for greedy decoding. It uses `--mtp-margin` as a confidence gate. It is
currently an experimental slight-speedup path.

For a zero-model environment preflight check (host CPU AVX2/FMA, `/proc/meminfo`,
disk headroom, `glslangValidator` version, Vulkan device/features, BC-250 SMU
governor, compiled `.spv` shaders, and local models in `./gguf/`), run:

```sh
./p36 --doctor
```

## Backend Selection

Select a backend with CLI flags or environment variables. See [backends.md](backends.md) for build requirements and device details.

| Flag | Backend | Supported binaries | Scope |
| --- | --- | --- | --- |
| `--vulkan` / `--backend vulkan` | Vulkan (default) | `p36`, `p36-server`, `p36-bench`, `p36-agent`, `p36-eval` (`p36-stage` uses Vulkan by default) | BC-250 and generic Vulkan 1.1+ GPUs (`GGUF` and `BCQ`) |
| `--cuda` | Standalone CUDA | `p36`, `p36-server`, `p36-bench`, `p36-stage --qwen4`, `p36-stage --muse-glimmer` | Secondary backend for distributed Qwen4 and Muse-Glimmer BCQ inference (`WITH_CUDA=1` build only) |
| `--cpu` / `--backend cpu` | CPU reference | `p36`, `p36-server`, `p36-bench`, `p36-agent`, `p36-eval` | Reference and debug use |

Run `./p36 --cuda`, `./p36-server --cuda`, `./p36-bench --cuda`, or `./p36-stage --qwen4 --cuda` to use standalone CUDA. `p36-agent` and `p36-eval` reject `--cuda`. For Muse-Glimmer, only `p36-stage --muse-glimmer` accepts `--cuda`.

Use these environment variables in [env-vars.md](env-vars.md#2-performance--kernel-tuning) to control which backend runs and how kernels execute:

- `P36_CUDA_BACKEND`: enables standalone CUDA when set to `1` (equivalent to `--cuda`).
- `P36_CUDA_DEVICE`: selects the NVIDIA GPU index on multi-GPU hosts.
- `P36_CUDA_PROF`: prints per-op-family CUDA GPU timings on exit when set to `1`.
- `P36_VK_COOPMAT`: disables Vulkan `VK_KHR_cooperative_matrix` BCQ prefill shaders when set to `0`.

## Thinking Modes

Qwen3.6-35B-A3B and Qwen3.8-27B have distinct non-thinking and thinking modes.
The model controls them natively with ` thinking...</think>` blocks rendered
into the prompt. The server defaults to thinking mode.

Mapping of API thinking controls to prompt rendering:

- Anthropic `thinking: {"type":"enabled"}` → thinking on (default).
- Anthropic `thinking: {"type":"disabled"}` → thinking off.
- Qwen3.8-27B supports `low`, `medium`, and `xhigh` in its chat template.
  `high` and the default select `xhigh`. `minimal` selects `low`.
- Qwen3.6-35B-A3B has only thinking on or off. Positive efforts all enable
  thinking without a model-specific effort instruction.
- Numeric effort strings map `"0"` to thinking off, `"1"`–`"33"` to `low`,
  `"34"`–`"66"` to `medium`, and `"67"`–`"100"` to `xhigh`. On Qwen3.6, all
  positive values enable the same thinking mode. Only `"max"` selects Think
  Max.
- `thinking.budget_tokens` on chat or Anthropic messages starts adaptive
  `</think>` ranking at that token count. On Qwen3.8 it also selects `low`
  through 8000, `medium` through 16000, `high` through 24000, and `xhigh`
  above 24000. Explicit `none` and `max` efforts keep their mode.
- Explicit non-thinking: `thinking:{"type":"disabled"}`, `think:false`, or
  `chat_template_kwargs:{"enable_thinking":false}`. Both profiles use the
  ` thinking\n\n</think>\n\n` non-thinking prefix.

## Final answer repetition

Chat Completions accepts `"repetition_guard": true` per request. It is off
by default and independent of thinking controls and `response_language`.
Clients must accept a partial answer with `finish_reason: "repetition"`.
See [server extension fields](server.md#server-extension-fields-v1chatcompletions)
for the patterns and exclusions.

## KV Cache Quantization

p36 supports `f16`, `q8_0`, and `q4_0` KV rows. Qwen4 on Vulkan also supports
the SealKV types `sealkv4` and `sealkv2` (see [sealkv.md](sealkv.md)). Select key and value types
independently with `-ctk` and `-ctv`:

```sh
./p36 -ctk q8_0 -ctv q4_0 -p "Explain radix trees."
./p36-server -ctk f16 -ctv f16
```

Resident Vulkan frontends default to Q8_0 keys and Q4_0 values for Qwen models.
CPU and SSD streaming default to F16 for both. Explicit flags always override
these defaults. KV quantization reduces context memory. It does not change
model weight quantization or extend Qwen3.6's 262144-token native context.

For Qwen4 (`qwen4exp`) on Vulkan when you need 131K–1M context with lossless
`q8_0`/`q4_0` (or `q4_0`/`q4_0`, `f16`/`f16`) KV rows, enable the paged NVMe
sparse KV cache ([mflashkv.md](mflashkv.md)) with `--nvme-kv-ram-mib N` and
optional `--nvme-kv-path PATH`:

```sh
./p36-server --vulkan -m ~/bcq-models/qwen4-35b-bcq-m \
  -c 262144 --prefill-chunk 512 \
  --nvme-kv-ram-mib 256 --nvme-kv-path /var/tmp/p36-mflashkv.bin
```

- `--nvme-kv-ram-mib N`: sets the shared RAM SLRU pool size in MiB across the
  10 full-attention layers (plus the MTP layer when enabled with matching KV
  types). Clamped to at least `n_layers * 520` 4-token slots. Accounted in
  `--plan` and `--ctx auto`. Also settable via `P36_NVME_KV_RAM_MIB`.
- `--nvme-kv-path PATH`: backing file path for spilled 4-token blocks (defaults
  to an auto-created, unlinked temporary file in `.` or `/var/tmp`). Also
  settable via `P36_NVME_KV_PATH`.
- Incompatible with SealKV (`sealkv4`/`sealkv2`), CPU backend, `--quality`,
  `--ssd-streaming`, `P36_QSA_DISABLE=1`, `p36-stage` layer slicing, disk KV
  checkpoints (`--kv-disk-dir`), and native multi-session batched decode.

**Inkling-2-Mini (`inkling2_loop`)** uses its own Vulkan KV cache path and
defaults to **affine `Q4_1`** (`80 B/head` = `640 B/row`: `10 KiB/tok` across
the 8 full-attention layers plus `50 MiB` fixed for the 40 sliding-window
layers). Full-attention KV rows are stored in 32-token contiguous per-head
blocks (`[slot>>5, kvh, slot&31]`) for full cache-line efficiency. Override via
environment variables. `P36_INK_KV_Q8=1` (or `P36_INK_KV_Q4=0`) selects `Q8`
(`17 KiB/tok` + `85 MiB` SWA). `P36_INK_KV_F16=1` selects `F16`
(`32 KiB/tok` + `160 MiB` SWA).

## Disk KV Cache

Chat/completion APIs are stateless. Agent clients usually resend the whole
conversation every request. `p36-server` first tries the cheap exact
token-prefix check. It then falls back to comparing rendered prompt bytes with
decoded checkpoint bytes. The live in-memory checkpoint covers the current
session. The disk KV cache makes useful prefixes survive session switches and
server restarts.

The default server has one live KV cache. With `--batched-session N`, each
resident slot has one, and the server never evicts active slots. When an
unrelated request reuses an idle slot, its old checkpoint can only resume
without re-processing if it was written to the disk KV cache.

Enable it with:

```sh
./p36-server --kv-disk-dir /tmp/p36-kv --kv-disk-space-mb 8192
```

**Measured cost** (2026-12-16, one BC-250, Qwen3.6-35B-A3B APEX-I-NanoPlus,
`--ctx 16384 --prefill-chunk 512`, `Q8_0` K / `Q4_0` V, governor active, 10,656-token
prompt): decode is unchanged within run-to-run noise (105.3 t/s without, 107.5-107.8 t/s
with). After a server restart, the cache restored 10,240 tokens in about 0.2 s, and
only 416 tokens needed prefill (0.72 s). The first token thus arrived in about
1 s, instead of about 12 s for a cold prefill. It buys prefix reuse across restarts and
costs nothing per generated token.

The cache key is the SHA1 of the rendered byte prefix, and files are named
`<sha1>.kv`. The p36 payload still stores the exact token IDs and graph state
for that prefix. This matters for continued chats. The model may have generated
one token whose decoded text a client later sends back as two canonical prompt
tokens. A rendered byte-prefix hit can still reuse the checkpoint and tokenize
only the new suffix. The file uses ordinary `read`/`write` I/O, not `mmap`.
Restoring cache entries thus does not add more VM mappings to a process that
already maps the model.

Tool calls also keep a bounded exact-replay map keyed by unguessable tool IDs.
It lets the server render client JSON history back to the exact sampled text. The RAM
map keeps up to 100000 IDs by default. Tune it with `--tool-memory-max-ids`.
Use `--disable-exact-tool-replay` to disable this and fall back to canonical
JSON-to-Qwen rendering.

Each cache file (`<sha1>.kv`) holds a small header, the human-readable rendered
prefix text, the full p36 session payload, and an optional tool-call
exact-replay map. The rendered text is both the lookup key source and the check
against BPE re-tokenization drift. The payload holds checkpoint tokens,
next-token logits, and per-layer K/V or recurrent state. The map lets restarted
servers render client tool history byte-for-byte. See
[CONTRIBUTING.md](../.github/CONTRIBUTING.md#disk-kv-cache-file-format) for the exact
on-disk byte layout.

The server writes checkpoints at four points: `cold` (first stable prefix),
`continued` (roughly every 10k tokens by default), `evict` (before an idle slot
is reused), and `shutdown`. The defaults are conservative (512-token minimum,
30000-token cold cap, 32-token tail trim, 2048-token alignment) to avoid
retokenization misses at chunk boundaries. Tunable knobs:
`--kv-cache-min-tokens`, `--kv-cache-cold-max-tokens`,
`--kv-cache-continued-interval-tokens`, `--kv-cache-boundary-trim-tokens`,
`--kv-cache-boundary-align-tokens`, `--tool-memory-max-ids`,
`--disable-exact-tool-replay`.

The cache directory is disposable. Stop the server and remove it if behavior
looks suspicious. Files use plain `read`/`write` I/O (not `mmap`) and store the
verbatim cached prompt text, so `hexdump` can inspect them directly.

### System+tools checkpoint (`--kv-system-checkpoint`)

Agents start every session with the same system prompt and tool schemas
(~1.6-1.8k tokens). With `--kv-disk-dir` and `--kv-system-checkpoint`, the first
request prefills the system turn on its own and stores that state. Every later
conversation with the same prefix restores it instead of recomputing it.

- **Identity.** Every cache key is
  `sha1(model fingerprint || sha1(rendered prefix text))`. The rendered text
  already pins the system prompt, tool schemas, template flags, and think mode.
  The model fingerprint pins the weights, tokenizer, and any
  `--directional-steering-file`, together with a key-format version. For the
  steering file it uses the size, the first 16 MiB, 32 spread 64 KiB samples,
  the last MiB, and the file itself. A changed prompt, tool schema, model, or steering file is a clean
  miss. Entries written by older builds never match and age out through the
  normal disk budget. If the model cannot be read, the cache is disabled rather
  than keyed by a guess. Limitation: a patch confined to unsampled bytes of an
  equal-size file would not change the fingerprint.
- **Exactness.** The checkpoint is floored to a multiple of the prefill chunk,
  so a restored session continues on exactly the chunk schedule of a cold
  prompt. Measured: restored and cold greedy replies (reasoning, content,
  tool-call arguments) were identical in 12 of 12 sessions, at chunk 1024 and
  at 512. A checkpoint inside a chunk diverged in 2 of 12 and is therefore not
  used. With the default 1024 chunk, a ~1.7k-token prefix caches 1024 tokens.
  `--prefill-chunk 512` caches 1536.
- **Cost.** About 80 MiB per checkpoint on disk (dominated by fixed recurrent
  state, not token count), bounded by `--kv-disk-space-mb` with the usual
  eviction. The first session pays one extra save (~0.1 s). A disk-full store
  fails quietly and the request runs cold.
- **Metrics.** Chat usage gains
  `timings.system_checkpoint: {hit, tokens, restore_ms, build_ms}` when enabled.

### RAM KV pool (`--ram-kv-pool-mib`)

With `--batched-session N`, every slot owns an isolated KV cache, so N
concurrent agents that share the same system+tools prefix pay N times its KV
RAM. `--ram-kv-pool-mib N` (default 0 = off) carves a bounded RAM LRU pool that
holds up to 8 **prefix-KV snapshots** shared across all slots: the first
request that prefills a system+tools boundary (>= 512 tokens, chunk-aligned)
stores a snapshot of it, and any later request on any slot whose prompt starts
with those exact prefix tokens loads the **longest matching** snapshot instead
of re-prefilling.

- **Keying.** A snapshot is keyed on model content fingerprint + routed quant
  bits + KV cache types (K/V) + prefill chunk + prefix token count + prefix
  token-ID hash. Lookup additionally verifies the exact prefix token IDs, so a
  snapshot can never load under a different model, quant, or KV configuration,
  or for different prefix tokens; every mismatch is a clean miss that falls
  back to a normal prefill. A `--models-dir` swap or `--qpool` worker reconnect
  clears the pool.
- **LRU eviction.** When the pool reaches capacity (8 entries) or its MiB
  budget, least-recently-used snapshots are evicted to make room for new
  captures. A single snapshot larger than the total budget is rejected cleanly
  (`over-budget`). There is no copy-on-write sharing of the recurrent/SealKV
  state beyond the cached prefix; the suffix after the prefix is prefilled per
  slot as usual.
- **Distributed (`--qpool`).** Works with `--qpool` when workers are also
  started with `--ram-kv-pool-mib N` (or `P36_QSTAGE_RAM_KV_MIB=N`): workers
  advertise `QS_CAP_RAM_CKPT`, save stage records in RAM via `QS_SAVE_STAGE_RAM`
  (without touching disk), and check their in-RAM LRU store before `--ckpt-dir`
  on `QS_LOAD_STAGE`. Captured system+tools prefixes fill MTP KV so slots
  loading them have no MTP holes.
- **Accounting.** The pool budget is charged in the `--plan` estimate and in
  the `--ctx auto` max-safe-ctx search like weights or vision sidecars, so the
  memory guard stays honest.
- **TOML.** `ram_kv_pool_mib = 2048` in `[default]` or a profile; the CLI flag
  wins.

## Server Configuration File (`--config` / `--profile`)

`p36-server` can load defaults and named profiles from a pure-C99 minimal TOML
subset file via `--config FILE` and `--profile NAME` (see
[preonstar.example.toml](preonstar.example.toml) for a BC-250 template):

```sh
./p36-server --config docs/preonstar.example.toml --profile qwen4-fast
```

- **Supported subset**: `#` comments, flat `[default]` and `[profile.<name>]`
  tables, and scalar `key = value` entries (strings, integers, floats,
  booleans). Nested tables, dotted keys, arrays, inline tables, multiline
  strings, duplicate keys/sections, and unknown keys are rejected with
  `file:line` diagnostics (max 64 KiB file, 1024 B line, 32 sections).
- **Precedence**: `CLI flags > env vars > [profile.<name>] > [default] > built-in defaults`.
  Specifically, `P36_MEM_GUARD_MIB`, `P36_THREADS`, `P36_VK_PREFILL_CHUNK` /
  `P36_CPU_PREFILL_CHUNK`, and `P36_CHAT_TEMPLATE` override TOML values unless
  the corresponding CLI flag is explicitly passed. `--auto` choices sit below
  all of these layers: they only fill values that would otherwise fall
  through to built-in defaults.
- **Path resolution**: Relative paths in path keys (`model`, `vision`/`mmproj`,
  `mtp`, `chat_template` unless keyword `off`/`none`/`false`/`0`/`default`,
  `kv_disk_dir`, `api_key_file`, `models_dir`, `vision_dir`, `trace`) resolve
  relative to the TOML file's directory, and `~/` expands `$HOME`.

## Server Memory Planning, OOM Guard, and Resilience

- **`--ctx auto`**: Estimates weight, vision, MTP, KV, recurrent, and scratch
  memory against `/proc/meminfo` `MemAvailable` minus `guard + 256 MiB` spike
  cushion, then selects the largest safe `--ctx` aligned to `prefill_chunk`
  (or 1024; minimum `2048` tokens). Fails at startup if the minimum cannot fit.
  Explicit `--ctx N` values are always honored, with a startup warning if the
  estimate is `TIGHT` or `LIKELY OOM`.
- **`--auto`** (server only, default off; also settable as `auto = true` in
  TOML): Extends `--ctx auto` into a full hardware-aware planner. It probes
  host `MemAvailable` and, on the Vulkan backend, the GPU's UMA/VRAM size and
  shader features (instance-level enumeration only, like `p36-doctor`; no
  device is created), then chooses:
  - **KV cache type**: the built-in default stays, except on Vulkan with a
    Qwen4-family model, working f16 shaders, no SSD streaming / `--quality` /
    `P36_VK_STRICT_PARITY`, and memory binding below the model's trained
    context (`max safe --ctx` < model `max_ctx_train`): then the mildest
    SealKV pair `sealkv4`/`sealkv2` (K4V2) is picked to fit more context.
    SealKV needs both K and V, so the pair is only auto-chosen when neither
    `-ctk` nor `-ctv` was set.
  - **`--prefill-chunk`**: the engine's variant-aware default stays (it
    already clamps on gfx1013), except when the candidate plan verdicts
    `TIGHT`/`LIKELY OOM` on Vulkan: then `512` halves the prefill scratch.
    `P36_VK_PREFILL_CHUNK` / `P36_CPU_PREFILL_CHUNK` win over `--auto`.
  - **`--mtp-draft`**: stays `1` unless the model carries an MTP shard (or
    `--mtp` was passed) and a candidate plan built with draft depth `3`
    still verdicts `OK`: then `3` is adopted.
  - **`--ctx`**: auto-sized from the final memguard plan unless an explicit
    `--ctx N` was passed (which is honored with the usual warning).

  Every choice is printed in a `--plan`-style readout tagged `explicit`,
  `auto`, or `default`. Precedence: **CLI flags > env vars > TOML > `--auto`
  choices > built-in defaults** — `--auto` never overrides a value you set
  explicitly. Combine with `--plan` to see the readout plus the full memory
  dry-run without loading the model.
- **`--plan`**: Prints the full memory and config dry-run (GPU weights,
  host-mmap PLE/embed weights, KV bytes/token, MTP/vision overhead, scratch,
  `MemAvailable`, verdict `OK`/`TIGHT`/`LIKELY OOM`, and `max safe --ctx`) and
  exits without initializing Vulkan or loading weights.
- **`--mem-guard-mib N`** (default `256`, `0` disables; overrides
  `P36_MEM_GUARD_MIB`): Refuses new inference `POST` requests
  (`/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/messages`)
  with HTTP `503` when `/proc/meminfo` `MemAvailable` drops below `N` MiB.
- **`--exit-on-device-loss`**: Exits with status `75` (`EX_TEMPFAIL`) once
  Vulkan latches `VK_ERROR_DEVICE_LOST` so service supervisors (such as
  `systemd` with `Restart=on-failure`) can restart the server cleanly.
- **`--cors-origin ORIGIN[,ORIGIN]`**: Repeatable; implies `--cors` and
  restricts `Access-Control-Allow-Origin` to matching `scheme://host[:port]`
  origins (with `Vary: Origin`).

## Migrating from q36

The project, its binaries, and its on-disk state were renamed from `q36` to
`p36`. Nothing is migrated for you and there is no fallback path. Until you move
the directories, an existing install simply looks new, so `/list` shows no
saved sessions and shell history starts empty.

```bash
mv ~/.q36                ~/.p36                  # kv cache, browser profile, server-kv
mv ~/.q36_history        ~/.p36_history
mv ~/.q36_agent_history  ~/.p36_agent_history
mv <workspace>/.q36-tmp  <workspace>/.p36-tmp   # if the agent ever ran there
```

The agent cache directory follows the same rename: `Q36_AGENT_CACHE_DIR` is now
`P36_AGENT_CACHE_DIR`. Saved sessions, the disk KV cache, and both command
histories resolve again once the directories are in place. Nothing needs to be
re-prefilled.

## Environment switches

Runtime knobs that are not CLI flags. Set them in the shell that starts `p36`
or `p36-server`. The engine reads most of them once at startup or first use.
Below are the main user-facing and tuning switches; for the complete audited
list of all `getenv()` variables in `src/`, see [env-vars.md](env-vars.md).

| Variable | Default | Effect |
|---|---|---|
| `P36_THREADS` | online CPUs (cap 32) | Host worker thread count when `--threads` is not passed. |
| `P36_CHAT_TEMPLATE` | model metadata | Override chat template string or mode (`--chat-template` wins if set). |
| `P36_POWER_HINT` | `auto` | BC-250 CPU power hint: `auto`, `off`, `listener`, or `sysfs` (`P36_POWER_HINT_PORT` default `47800`, `P36_POWER_HINT_IDLE_S` default `60`, `P36_POWER_HINT_NAME`). |
| `P36_VK_PIPELINE_CACHE` | off | `=1` enables loading/saving the persistent Vulkan `VkPipelineCache` under `$XDG_CACHE_HOME/p36/pipeline_cache.bin` (or `~/.cache/p36/`). |
| `P36_MTP_HOT_HEAD` | on | `=0` disables hot-row-only drafting on bucketed BCQ `lm_head` (falls back to full `lm_head` for MTP draft). |
| `P36_BCQ_VRAM_BLOCK_MIB` | off | Size of a weight block for the VRAM carve-out of an APU. The driver uses that memory only for buffers that fit as a whole, and the normal blocks of up to 2 GiB do not. The first weight between 75% and 100% of this size gets a block of its own. It applies to every BCQ model that uses the BCQ arena, not only Qwen4. `320` suits a 384 MiB carve-out with Qwen4-35B-A3B. |
| `P36_MTP_SCRIPT_HEAD` | on | `=0` disables per-session script filtering on bucketed BCQ `lm_head` (keeps all hot rows active). |
| `P36_FH_DISABLE` | off | `=1` disables the BCQ-native FlashHead MTP draft path (`bcq_fh_*`) and falls back to bucketed/full `lm_head`. |
| `P36_FH_TOPP` | `32` | FlashHead candidate shortlist width (`1..64`) when FlashHead is active. |
| `P36_PLE_KICK` | on | `=0` disables flushing queued Vulkan commands right before the Qwen4 CPU PLE gather. |
| `P36_PLE_PREFETCH_MTP` | off | `=1` issues `madvise(..., MADV_WILLNEED)` hints on `ple_ngram.bin` rows for MTP draft/verify tokens. |
| `P36_HC_COMBINE_NORM` | on | `=0` disables the fused `qwen4_hc_combine_norm` shader and runs separate combine + norm dispatches. |
| `P36_Q4_SESSION_BATCH` | on | `=0` disables Qwen4 multi-session native batched decode. |
| `P36_BCQ_ALLOW_MISSING_PLE` | off | `=1` allows opening a BCQ directory without a valid `ple_ngram.bin` (prints a warning; quality drops severely). |
| `P36_VK_ATTN_SPAN` | `512` | Split-K attention span in keys (`64..4096`, power of 2). Non-bit-exact; also exposed via `--attn-span`. |
| `P36_VK_ATTN_DECODE_FA_MIN` | `4096` | Minimum KV length before switching decode attention to `attn_decode_fa` (`=0` disables). |
| `P36_VK_F32_FAST_WIDE` | off | `=1` uses 256-thread `matmul_f32_fast_w256` (non-bit-exact router reassociation; also `--f32-fast-wide`). |
| `P36_VK_PREFILL_CHUNK` | model-dependent | Default Vulkan prefill chunk width (`1024` Inkling-2 & Qwen4 BCQ; `512` Qwen4 GGUF & SSD streaming). |
| `P36_VK_PREFILL_CHUNK_UNSAFE` | off | `=1` bypasses the default 1024-token prefill-chunk clamp on GFX1013. On Inkling-2-Mini, `--prefill-chunk 2048` (hard clamp `4096`) is bit-exact and raises prefill +7.6% to +14% at the cost of +234 MiB scratch (`470 MiB` vs `235 MiB`). |
| `P36_VK_MOE_PAIR_DECODE` | on | `=0` disables the fused expert pair at decode and restores the bit-exact q8 route (decode 74-76 -> 52-54 t/s on the BC-250). Use `=0` when you need token-for-token reproducibility against builds from before the pair route. |
| `P36_INK_KV_Q8` / `P36_INK_KV_Q4` | `Q4_1` | `P36_INK_KV_Q8=1` (or `P36_INK_KV_Q4=0`) switches Inkling-2-Mini from default affine `Q4_1` KV (`10 KiB/tok`) to `Q8` (`17 KiB/tok`). |
| `P36_INK_KV_F16` | off | `=1` switches Inkling-2-Mini KV cache to `F16` (`32 KiB/tok`, `160 MiB` SWA). It takes precedence over `Q8`/`Q4`. |
| `P36_INK_SESSION_BATCH` | on | `=0` forces Inkling-2-Mini `--batched-session` onto the ordered single-session fallback. |
| `P36_INK_BATCH_VISION` | on | `=0` keeps Inkling-2-Mini vision sessions on the ordered fallback while text sessions still batch natively. |
| `P36_VISION_RESIDENT` | auto | Controls Vulkan GPU-resident vs GPU-streamed staged vision encoding. Unset (auto) uses the resident path when available headroom covers the sidecar, activation buffers, and a `512 MiB` safety margin (on UMA: `min(MemAvailable, Vulkan free)`; on discrete GPUs: Vulkan free), and falls back to the GPU-streamed staged path otherwise (streams 2D weights sequentially through the existing stream buffer with a ~11.7 MiB `g1d` buffer for Qwen3-VL biases/norms/positions, avoiding the ~586 MiB GTT spike). `=0` forces staged; `=1` forces resident (still falling back if allocation fails). |
| `P36_INK_Q8_NX` | on | `=0` disables the dense `q8_0` nx multi-row path during Inkling batched decode (debugging only). |
| `P36_INK_BATCH_SPLIT` | off | `=1` runs the test oracle with one live row mirrored across the batch for bitwise row-independence checks. |
| `P36_VK_SESSION_BATCH_LOG` | off | `=1` logs per-step session batch size and native vs ordered routing. |
| `P36_INK_DOWN_SPLIT` | on | `=0` disables the upload-time split layout for Inkling-2-Mini `IQ4_NL` MoE down weights. |
| `P36_INK_GU_STEPMAJOR` | on | `=0` disables the upload-time step-major layout for Inkling-2-Mini `Q4_K`/`IQ3_XXS` MoE gate-up weights. |
| `P36_VK_DENSE_Q6K_MMQ` | on | `=0` disables the specialized wave32 `dense_q6k_mmq` prefill kernel and falls back to the generic k-quant MMQ shader. |
| `P36_VK_DENSE_Q6K_DECODE` | on | `=0` disables the specialized `dense_q6k_decode` kernel and falls back to the multi-quant decode shader. |
| `P36_VK_BF16_T8` | on | `=0` disables the 8-token-per-workgroup `matmul_bf16_t8` prefill kernel. |
| `P36_SHADER_DIR` | repo root | Alternate root directory for compiled SPIR-V shaders (expects `$P36_SHADER_DIR/vulkan/<name>.spv`). Useful for A/B shader prototyping without rebuilding binaries. |
| `P36_MEM_GUARD_MIB` | `256` | Host `MemAvailable` floor in MiB below which `p36-server` rejects inference `POST` requests with HTTP `503` (`0` disables; `--mem-guard-mib` wins). |
| `P36_NVME_KV_RAM_MIB` | `0` (off) | Shared RAM pool budget in MiB for MFlashKV paged NVMe KV cache (`--nvme-kv-ram-mib` wins). |
| `P36_NVME_KV_PATH` | auto temp file | Backing file path for spilled MFlashKV blocks (`--nvme-kv-path` wins). |
| `P36_NVME_KV_POLICY` | `slru` | MFlashKV eviction policy: `slru` (75% Protected / 25% Probation) or `lru`. |
| `P36_NVME_KV_STATS` | off | `=1` prints MFlashKV hit/miss, eviction, and NVMe I/O statistics on reset/teardown. |
| `P36_WEB_ALLOW_PRIVATE` | off | `=1` disables `p36-agent` `visit_page` SSRF blocking of private, loopback, and link-local addresses (local development only). |
| `P36_LOAD_PROF` | off | `=1` (opt-in) prints model load phase timing breakdown. |
| `P36_VK_PROF_KERNEL` | off | `=1` prints per-op and per-shader Vulkan GPU timestamp totals at exit. It adds timestamp barriers during decode, so do not use it for end-to-end decode throughput numbers. |
