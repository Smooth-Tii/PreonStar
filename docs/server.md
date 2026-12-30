# Server

A local HTTP server that exposes OpenAI- and Anthropic-compatible endpoints,
backed by the same engine as the CLI.

Start a local OpenAI/Anthropic-compatible server:

```sh
./p36-server --vulkan --ctx 32768 \
  --kv-disk-dir /tmp/p36-kv --kv-disk-space-mb 8192

# several models (GGUF files and/or BCQ directories), one resident at a time;
# starts unloaded unless -m is also given, swaps on request "model" or /models/load
./p36-server --models ~/bcq-models ~/models/llm --vision-dir ~/models/vision

# passing a folder of BCQ models directly to -m also enables multi-model mode
./p36-server --vulkan -m ~/bcq-models --auto
```

For a model larger than memory, stream experts from SSD:

```sh
./p36-server --vulkan --ssd-streaming \
  --ssd-streaming-cache-experts 512 --ctx 4096
```

Let the hardware-aware planner pick the memory-related options for you:

```sh
./p36-server --vulkan -m ~/models/qwen4-35b-bcq-m --auto
```

`--auto` probes host `MemAvailable` and (on the Vulkan backend) the GPU's
UMA/VRAM size and shader features, then chooses the KV cache type,
`--prefill-chunk`, `--mtp-draft`, and `--ctx` from the memguard plan, printing
a `--plan`-style readout of every choice and its source (`explicit`, `auto`,
or `default`). It extends `--ctx auto`: context is auto-sized unless an
explicit `--ctx N` is passed. Explicit values always win — precedence is
CLI flags > env vars > TOML > `--auto` choices > built-in defaults — so
`--auto` never overrides a flag you passed. See
[configuration.md](configuration.md#server-memory-planning-oom-guard-and-resilience)
for the exact decision rules.

Without extra options the server keeps one mutable backend/KV checkpoint and
uses the original single graph worker. Stateless clients that resend a longer
version of the same prompt can reuse that prefix instead of pre-filling from
token zero.

Local Qwen4 text chats mark the recurrent state at the end of each prompt. The
next turn can leave the live tokens after that point: most clients do not send
the reasoning back, and a reply can be tokenized with another split. The slot
then goes back to the longest matching mark and prefills only the rest. If
system reminders follow the last user message or tool result (e.g. from
`response_language`), the mark is before them, because the next turn may not have
them. The marks come before disk KV and also work without it. They use about
34 MiB each, two per slot, allocated on first use. `cached_tokens` includes the
restored prefix. `"cache_prompt": false` turns this off.

`--batched-session N` opts into `N` independent resident sessions:

```sh
./p36-server --ctx 32768 --batched-session 4
```

Use `--mixed-prefill-quantum N` to tune how many prefill tokens a batched
session runs per scheduling turn while another session is generating. The
default is 128. Smaller values favor decode latency, and larger values favor
prefill throughput.

Each active request owns one slot until it finishes. Excess requests wait for
an idle slot. Assignment prefers the resident live/token prefix with the
longest match. When disk KV caching is enabled, the server persists an
unmatched idle slot before reuse. Thinking state, tool continuations, RNG,
logits, recurrent state, and full-attention KV remain session-local.

`--ram-kv-pool-mib N` (default 0 = off) adds a bounded RAM LRU pool of up to 8
system+tools prefix-KV snapshots shared across the slots: a slot whose prompt
starts with a cached prefix (matched on model + quant + KV type + prefix
token-ID hash, verified token-for-token, picking the longest match) reuses the
snapshot instead of re-prefilling it, so N concurrent agents no longer pay N
times the shared prefix's KV RAM. Under `--qpool`, it activates automatically
when workers are also started with `--ram-kv-pool-mib N`. The pool bytes are
counted in `--plan` and the `--ctx auto` search. See
[configuration.md](configuration.md#ram-kv-pool---ram-kv-pool-mib) for keying,
invalidation, and failure modes.

One coordinator owns model execution. Decode-ready slots coalesce for up to
2 ms and advance in one model step. Prefills run round-robin in bounded quanta:
2048 tokens while no generation is active and 128 while any generation is
active. This prevents one large prompt from blocking every active decoder. MTP
speculative decoding is disabled in batched mode.

Resident context memory is multiplied by `N`. Startup prints both the
per-session estimate and the total. Choose `N` and `--ctx` so all session KV,
recurrent state, and graph scratch fit. Backend behavior is:

| Backend | Multi-session execution |
| --- | --- |
| Vulkan resident, 2-8 decode-ready rows | Native row-batched shared projections and FFN work with private positions, recurrent state, and typed KV when graph scratch can hold every row. F16/F16 and Q8_0/Q4_0 KV are supported. Other KV pairs and unsupported shapes use ordered fallback. |
| Vulkan resident Inkling-2-Mini, 2-4 decode-ready rows | Native batched decode through its own driver (not the Qwen one) and multi-row decode kernels. Every row keeps its own position, KV ring, and conv state. It falls back to ordered decode for SSD streaming, more than 4 rows, or `P36_INK_SESSION_BATCH=0`. Vision sessions are included. |
| Vulkan SSD streaming | Deterministic ordered fallback, preserving expert-cache ownership. |
| CPU, batches above 8, or forced `P36_VK_SESSION_BATCH=0` | Deterministic ordered fallback.  |

Batch size one calls `p36_session_eval()` directly. If a batched step fails,
all members are invalidated so none can silently continue from a partially
advanced frontier. Ordered fallback preserves concurrency and scheduling
fairness. It does not provide the aggregate throughput gain of native GPU
batching.

### Inkling-2-Mini batched decode

Inkling-2-Mini has its own batched decode driver
(`p36_inkling2_sessions_eval_batch_vulkan`) for 2 to 4 resident sessions. The
same `--batched-session N` option reaches it. All switches come from the
environment:

| Variable | Effect |
| --- | --- |
| `P36_INK_SESSION_BATCH=0` | Force the ordered fallback for Inkling. |
| `P36_INK_BATCH_VISION=0` | Keep sessions that hold images on the ordered path. |
| `P36_INK_Q8_NX=0` | Do not route dense q8_0 rows 2..8 through the nx path during a batched step. Slower, for debugging only. |
| `P36_INK_BATCH_SPLIT=1` | Test oracle. One row is live and the others mirror it, so a batched step can be compared bitwise with a single-row run. Used by `p36_test --vulkan-ink-session-batch`. |
| `P36_VK_SESSION_BATCH_LOG=1` | Log the number of rows per step and whether the step was native or ordered. |

When the server plans more than one session, it releases each session's
prefill scratch slab (about 250 MB) at the end of every sync. Idle sessions
then do not hold it. `tests/test_inkling2_batch_kernels` checks the multi-row
kernels against the single-row kernels (random data, 2 to 4 rows, across
`Q4_1`, `Q8`, and `F16` KV). Batched rows are not bitwise equal to
single-session decode. The test gate compares each batched row with the same
row run alone (bitwise) and with single decode (KLD and argmax flips). See
`tests/p36_test.c`.

Measured on BC-250 (`--batched-session 4`, default `Q4_1` KV, 128 generated
tokens, `c=4096`): `NanoPlus-V2.1` scales from `88.2 t/s` (`K=1`) to `109.2 t/s`
(`K=2`, `+26%` vs ordered) and `126.3–127.1 t/s` (`K=4`, `+51%` vs ordered).
`MiniPlus-R2` reaches `121.5 t/s` aggregate decode at `K=4`. With 3 concurrent
image requests plus 1 text request (`mmproj-Inkling-2-Mini-Q8_0`, `c=8192`),
native vision batching cuts warm wall time by `18.5%` (`6.12 s` vs `7.51 s`
ordered).

Supported endpoints:

- `GET /health` (also `/v1/health`, ready probe, no API key needed; returns HTTP `503` once `VK_ERROR_DEVICE_LOST` has latched)
- `GET /v1/models` (and `GET /models`; includes `status.value`: `"loaded"`, `"loading"`, or `"unloaded"`)
- `GET /v1/models/<model-id>` (and `GET /models/<model-id>`)
- `POST /models/load` (and `POST /v1/models/load`, `{"model": "<id>"}` -> `{"success": true, ...}`; loads a catalog model, unloading any different resident model first)
- `POST /models/unload` (and `POST /v1/models/unload`, `{"model": "<id>"}` or `{}` -> `{"success": true, ...}`; unloads the resident catalog model and frees GPU/RAM memory)
- `GET /metrics` (requires `--metrics`)
- `GET /expert-profile` (requires `--expert-profile FILE` or `P36_EXPERT_PROFILE`; see [expert-profiling.md](expert-profiling.md))
- `GET /slots` (enabled by default)
- `POST /tokenize` (`{"content": "...", "add_special": false, "parse_special": false, "with_pieces": false}` -> `{"tokens": [...]}`; caps: 8 MiB body, 1 MiB `content`)
  With `with_pieces`, a token that holds only part of a UTF-8 character shows `U+FFFD` as its piece.
- `POST /detokenize` (`{"tokens": [...]}` -> `{"content": "..."}`; caps: 4 MiB body, 131072 tokens, vocabulary-checked)
- `POST /apply-template` (accepts a chat-completions JSON body, max 8 MiB, and returns the rendered `{"prompt": "..."}`)
- `POST /v1/chat/completions`
- `POST /v1/responses`
- `POST /v1/completions`
- `POST /v1/messages`

The HTTP/1.1 parser supports bounded persistent keep-alive connections (5 s idle
timeout, up to 100 requests per connection, disabled above 32 concurrent clients
or on streaming / `Connection: close` / `400`/`413`/`414`/`501` responses; 64 KiB
max header, 64 MiB max body). `Transfer-Encoding: chunked` requests are decoded
with strict anti-smuggling checks: conflicting `Transfer-Encoding` and
`Content-Length` headers, whitespace before `:`, or malformed framing/trailers
return HTTP `400`; unsupported or stacked `Transfer-Encoding` values return `501`;
chunked bodies over 64 MiB return `413`.

`/v1/chat/completions` accepts the usual OpenAI-style `messages`,
`max_tokens`/`max_completion_tokens`, `temperature`, `top_p`, `top_k`,
`min_p`, `presence_penalty`, `frequency_penalty`, `repeat_penalty` (alias
`repetition_penalty`), `seed`, `stream`, `stream_options.include_usage`,
`tools`, and `tool_choice`. Tool schemas and calls use the native Qwen3 Coder
tagged format, and the server maps generated calls back to OpenAI tool calls.

Flash attention is built in, so there is no `-fa` switch (unlike llama.cpp).
Vulkan prefill uses the flash-attention kernels `attn_prefill_fa_gqa6/gqa8`
(on by default, `P36_VK_ATTN_FA=0` falls back to the qtile2 kernel for A/B
checks). Decode uses split-K flash-decoding (`attn_decode_split` +
`attn_combine`). The server does not accept llama.cpp flags such as `-fa on`.

Server sampling defaults apply when a request omits a field. Explicit request
values always win:

```
p36-server --temp 0.2 --top-p 0.9 --min-p 0.05 --top-k 40 --repeat-penalty 1.05
```

`--temp` (0..100), `--top-k` (0 = off), `--top-p` (0..1), `--min-p` (0..1) and
`--repeat-penalty` (0.5..2.0, 1 = off) override the model's built-in defaults.
`repeat_penalty` is llama.cpp-style. The server divides the logit of every token already
generated by the penalty when positive and multiplies it when negative.
Out-of-range request values are clamped to 0.5..2.0. It is disabled inside
native tool-call syntax, like the other penalties. For coding, keep the V cache
at `-ctv q8_0` or `f16`. The Vulkan default is q4_0.

Both Qwen3.6 and Qwen3.8 accept the fixed-template controls:

```json
"chat_template_kwargs": {
  "enable_thinking": false,
  "preserve_thinking": true
}
```

`preserve_thinking` defaults to `true`. It retains earlier assistant reasoning
verbatim so later prompts remain a prefix-cache match. Set it to `false` to
strip reasoning before the latest user query. System and user messages may also
contain `<|think_on|>` or `<|think_off|>`. p36 removes the control marker before
rendering and applies it to subsequent turns.

With `--chat-template FILE`, any other `chat_template_kwargs` key is passed to
the template as a global, e.g. `{"verification": true}` for a template that
gates a model's verification protocol on it. Bools, ints, strings, and null keep
their type. Floats arrive as their literal text. Arrays and objects are opaque
(use `| tojson`). Built-in globals (`messages`, `tools`, `enable_thinking`, ...)
cannot be overridden. If a request sends such keys and the template fails (e.g.
its own `raise_exception` rejects a value), the request gets HTTP 400. The
response carries the template's message instead of the built-in fallback
prompt.

When the client omits them, Qwen uses `temperature=1`, `top_p=1`, no top-k cap,
and `min_p=0.05`. CLI, agent, and server use the loaded model's defaults. Eval
stays fixed at the Qwen sampling defaults for comparable runs. Explicit values
always win.

`/v1/responses` accepts string or message-array input, instructions, direct
tool schemas, function-call continuations, function-call outputs, sampling
controls, reasoning controls, and `max_output_tokens`. It returns native
Responses API message, reasoning, and function-call output items. With
`stream:true`, it emits Responses API SSE events through `response.completed`.

`/v1/messages` is the Anthropic-compatible endpoint used by Claude Code style
clients. It accepts `system`, `messages`, `tools`, `tool_choice`, `max_tokens`,
`temperature`, `top_p`, `top_k`, `stream`, `stop_sequences`, and thinking
controls. Tool uses are returned as Anthropic `tool_use` blocks.

Both APIs support SSE streaming. In thinking mode, reasoning is streamed in the
native API shape instead of being mixed into final text. OpenAI chat streaming
also streams tool calls as soon as it recognizes the `<tool_call>` opening. It
sends the tool header first, then forwards each completed native parameter as a
`tool_calls[].function.arguments` delta while generation continues. The
Anthropic endpoint streams thinking and text live, then emits structured
`tool_use` blocks when the generated tool block is complete.

Pass `--cors` to add `Access-Control-Allow-Origin: *`,
`Access-Control-Allow-Methods: GET, POST, OPTIONS`, and explicit
`Access-Control-Allow-Headers: Authorization, X-Api-Key, Content-Type, Accept`
headers and to answer browser `OPTIONS` preflight requests. Use
`--cors-origin ORIGIN[,ORIGIN]` (repeatable, implies `--cors`) to restrict
`Access-Control-Allow-Origin` to matching origins with `Vary: Origin`. CORS
headers are disabled by default.

### llama.cpp timings

OpenAI chat and completion responses include llama-server's top-level `timings`
object (`prompt_n`, `prompt_ms`, `prompt_per_second`, `predicted_n`,
`predicted_ms`, `predicted_per_second`, ...). When streaming, it is on the final
chunk: the usage chunk if `stream_options.include_usage` is set, otherwise the
`finish_reason` chunk. llama-server flag spellings (`--ctx-size`, `--mmproj`,
`--jinja`, `--seed`, `--alias`, `-np`, `--chat-template-kwargs`,
`--reasoning-budget`, ...) work with their llama.cpp meaning. See
[llama-compat.md](llama-compat.md).

### API keys

`--api-key KEY[,KEY]` or `--api-key-file FILE` (one key per line) makes every
route except `OPTIONS` and `/health` require `Authorization: Bearer KEY` or
`X-Api-Key: KEY`. Otherwise the server answers 401 `authentication_error`. The
spelling is the same as llama-server. See [llama-compat.md](llama-compat.md).

### Console log

By default every request gets two lines, tagged with a request number, plus
warnings:

```text
20:17:56 #1 ← chat 953 ctx, +953 new (0 cached), 1 img, tools, think=high
20:18:00 #1 → tool_calls: read | prefill 953 tok 1.12s (853 t/s) | gen 200 tok 2.58s (77.5 t/s, 120 thinking) | 3.70s
```

On a terminal, prefill and decode progress show in one status row that is
rewritten in place. Pipes and journald get finished lines only. Warnings
(`WARN`) mark events that cost time or changed the reply. These are a vision
context replayed from token 0, failed checkpoint canonicalization, recovered or
invalid tool calls, and failed streams.

- `-v` / `--verbose`: also a progress line per prefill chunk and per 50
  generated tokens, image cache hits, and checkpoint canonicalizations.
  Prefill chunk rates are GPU submit times (a chunk without logits returns
  before its GPU work ends). The done line's totals are exact.
- `--debug`: everything in `-v`, request parameters on the start line, and one
  line per generated token (index, id, time since the previous token, phase,
  text). Unless `--trace FILE` is given, it also prints the full trace on
  stderr: raw request JSON, rendered prompt, cache diagnostics, and every trace
  event.

### Telemetry flags

`--metrics` enables the Prometheus-compatible `GET /metrics` endpoint. It is
disabled by default. `GET /slots` is enabled by default and can be disabled
with `--no-slots`. `--slots` is accepted as an explicit enable for llama.cpp
command-line compatibility, but it does not change the default.

### Telemetry endpoints

`GET /metrics` returns the llama.cpp Prometheus text schema with content type
`text/plain; version=0.0.4` and a `Process-Start-Time-Unix` header. It exposes
the standard `llamacpp:` counters and gauges. These include prompt and
predicted token totals and seconds, cached prompt tokens, `n_decode_total`,
`n_tokens_max`, and the three speculative-decoding counters. They also include
the prompt/predicted throughput, processing, deferred, and busy-slot gauges. The speculative counters come from
the shared speculative commit path. They cover every model and draft source,
and they stay at zero unless speculative decoding is in use. Aggregate prefill and
decode rates are the `llamacpp:prompt_tokens_seconds` and
`llamacpp:predicted_tokens_seconds` gauges, averaged over the interval since
the previous scrape. Alongside `llamacpp:*`, PreonStar exports `p36:` metrics:
`p36:host_mem_total_bytes`, `p36:host_mem_available_bytes`,
`p36:host_swap_free_bytes`, `p36:gpu_clock_mhz`, `p36:gpu_temp_celsius`, and
`p36:cpu_governor_performance` gauges; `p36:kv_disk_hits_total`,
`p36:kv_disk_misses_total`, `p36:kv_disk_stores_total`, and
`p36:kv_disk_evictions_total` counters; and `p36:ttft_seconds` and
`p36:itl_seconds` histograms. When `--metrics` is absent, the endpoint returns
HTTP 501 with `type: not_supported_error` and `code: 501`.

`GET /slots` returns a JSON array with one object per configured slot. Objects
include `id`, `n_ctx`, `speculative` (`true`/`false`), `is_processing`, and, for
a slot with a request snapshot, `id_task`, `n_prompt_tokens`,
`n_prompt_tokens_processed`, `n_prompt_tokens_cache`, `params` (including
`speculative.types`: `"mtp"`, `"lookup"`, `"mtp,lookup"`, `"block"`, or
`"none"`), and `next_token`. The default view omits
prompt and generated text, matching llama.cpp's metrics-only slot view.
`GET /props` reports the configured `total_slots`, which equals the array
length. Remaining capacity is the number of entries with `is_processing` false.
`GET /slots?fail_on_no_slot=1` returns HTTP 503 when every slot is busy. With
`--no-slots` the endpoint returns HTTP 501 with the same error shape as
`/metrics`.

### Expert profiling endpoint

`--expert-profile FILE` (or `P36_EXPERT_PROFILE=FILE`) opts in to per-layer
routed-expert histogram counters on MoE models. The histogram is written to
`FILE` as JSON on exit and served at any time by `GET /expert-profile`
(`application/json`; HTTP 501 `not_supported_error` when profiling was not
enabled). The format, its offline use for bcq-quant bit-allocation/pruning
recipes, and the explicit deferrals (no per-domain tagging) are documented in
[expert-profiling.md](expert-profiling.md). Off by default: one predictable
branch per routed-MoE forward when disabled.

### Device-loss recovery and service templates

Pass `--exit-on-device-loss` so `p36-server` latches Vulkan
`VK_ERROR_DEVICE_LOST`, switches `GET /health` and `GET /v1/health` to HTTP
`503` (`{"status":"error","error":"vulkan device lost"}`), stops accepting new
connections, and exits with status `75` (`EX_TEMPFAIL`). Ready-to-use service
templates with `Restart=on-failure`, BC-250 SMU governor ordering, and
`--mem-guard-mib 256` live in
[tools/packaging/systemd/preonstar.service](../tools/packaging/systemd/preonstar.service),
[tools/packaging/quadlet/preonstar.container](../tools/packaging/quadlet/preonstar.container),
and [tools/packaging/systemd/README.md](../tools/packaging/systemd/README.md).

The client derives per-stream prefill and decode rates from successive
`/slots` polls. The server does not export them as extra fields. Diff
`n_prompt_tokens_processed` for prefill and `next_token[].n_decoded` for
decode, then divide by the poll interval. Metric values are build-specific,
like other llama.cpp timing fields. PreonStar's prefill timing includes
cache-restore work, so absolute values can differ from another llama.cpp build
while the names and types match.

## Tool call handling and canonicalization

Qwen3.6-35B-A3B emits tool calls in its native tagged format. The system
prompt provides tool definitions inside `<tools>...</tools>`. A call has one
`<function=name>` block inside `<tool_call>`, with one `<parameter=name>` block
per argument:

```text
<tool_call>
<function=list_files>
<parameter=pattern>
*.c
</parameter>
<parameter=max_depth>
2
</parameter>
</function>
</tool_call>
```

Agent clients do not send that same text back on the next request. They send
normalized OpenAI/Anthropic JSON tool-call objects. **If the server re-rendered
those objects slightly differently, the rendered byte prefix would no longer
match the live KV checkpoint.** The next turn would then have to be rebuilt.

All markers are plain ASCII. p36 keeps the exact replay and canonicalization
machinery inherited from `ds4`. A sampled call and its next-turn API rendering
must stay byte-identical to avoid silent KV drift.

The first line of defense is exact replay. Every tool call gets an unguessable
API tool ID, and the server remembers `tool id -> exact sampled <tool_call> block` in a
bounded in-memory map backed by radix trees. When the client later
sends that tool ID back, the prompt renderer uses the exact bytes the model
sampled, not a freshly formatted approximation. This map can also be saved
inside KV cache files, so exact replay survives server restarts for cached
histories.

**Canonicalization is only the backup path**. If the exact sampled block is
missing, or exact replay is disabled with `--disable-exact-tool-replay`, the
server renders deterministic native Qwen tags from the JSON tool object. It
follows schema property order. After a tool-call turn, it compares the live
sampled token stream with the prompt that the next client request will render.
If needed, it rewrites the live checkpoint. Alternatively it falls back to an
older disk KV snapshot and replays only the suffix. This keeps the model
continuation aligned with the stateless API transcript.

During generation, the server also treats native Qwen syntax differently from
payload. When the model emits stable protocol structure (tool, function, and
parameter tags), the server forces sampling to `temperature=0` so the tool call
stays parseable. This greedy mode does **not** apply to argument values. String
contents inside the arguments JSON, including file contents and edit text, use
the request's normal sampling settings. That separation is important.
Deterministic decoding helps syntax, but it can create repeated text when
applied to long code or file bodies.

Minimal OpenAI example:

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"qwen3.6-35b-a3b",
    "messages":[{"role":"user","content":"List three Redis design principles."}],
    "stream":true
  }'
```

## Agent Client Usage

`p36-server` can serve local coding agents that speak OpenAI-compatible chat
completions. Start the server first, and set the client context limit no higher
than the `--ctx` value you started the server with:

```sh
./p36-server --ctx 32768 --kv-disk-dir /tmp/p36-kv --kv-disk-space-mb 8192
```

On a BC-250 with 16 GB of unified memory, weights take ~10–11 GB at Q2. That
leaves roughly 2–4 GB for KV cache, scratch buffers, OS, and your client. The
model's native context is 256K tokens, but the live context must still fit in
available memory. Disk KV checkpoints avoid repeated prefill and preserve
sessions across restarts. They do not enlarge the active context window.

The `262144` output limit in the configs below matches the model's native
context ceiling. The server stops earlier when its configured context window
is full.

For **opencode**, add a provider and agent entry to
`~/.config/opencode/opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "p36": {
      "name": "p36.c (local)",
      "npm": "@ai-sdk/openai-compatible",
      "options": {
        "baseURL": "http://127.0.0.1:8000/v1",
        "apiKey": "p36-local"
      },
      "models": {
        "qwen3.6-35b-a3b": {
          "name": "Qwen 3.6 MoE (p36.c local)",
          "limit": {
            "context": 32768,
            "output": 262144
          }
        }
      }
    }
  },
  "agent": {
    "p36": {
      "description": "Qwen 3.6 MoE served by local p36-server",
      "model": "p36/qwen3.6-35b-a3b",
      "temperature": 0
    }
  }
}
```

For **Pi**, add a provider to `~/.pi/agent/models.json`:

```json
{
  "providers": {
    "p36": {
      "name": "p36.c local",
      "baseUrl": "http://127.0.0.1:8000/v1",
      "api": "openai-completions",
      "apiKey": "p36-local",
      "compat": {
        "supportsStore": false,
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": true,
        "supportsUsageInStreaming": true,
        "maxTokensField": "max_tokens",
        "supportsStrictMode": false,
        "thinkingFormat": "qwen",
        "requiresReasoningContentOnAssistantMessages": true
      },
      "models": [
        {
          "id": "qwen3.6-35b-a3b",
          "name": "Qwen 3.6 MoE (p36.c local)",
          "reasoning": true,
          "thinkingLevelMap": {
            "off": null,
            "minimal": "low",
            "low": "low",
            "medium": "medium",
            "high": "high",
            "xhigh": "xhigh"
          },
          "input": ["text"],
          "contextWindow": 32768,
          "maxTokens": 262144,
          "cost": {
            "input": 0,
            "output": 0,
            "cacheRead": 0,
            "cacheWrite": 0
          }
        }
      ]
    }
  }
}
```

Optionally make it the default Pi model in `~/.pi/agent/settings.json`:

```json
{
  "defaultProvider": "p36",
  "defaultModel": "qwen3.6-35b-a3b"
}
```

For **Claude Code**, use the Anthropic-compatible endpoint. A wrapper like
this matches the local `~/bin/claude-p36` setup:

```sh
#!/bin/sh
unset ANTHROPIC_API_KEY

export ANTHROPIC_BASE_URL="${P36_ANTHROPIC_BASE_URL:-http://127.0.0.1:8000}"
export ANTHROPIC_AUTH_TOKEN="${P36_API_KEY:-p36-local}"
export ANTHROPIC_MODEL="qwen3.6-35b-a3b"

export ANTHROPIC_CUSTOM_MODEL_OPTION="qwen3.6-35b-a3b"
export ANTHROPIC_CUSTOM_MODEL_OPTION_NAME="Qwen 3.6 MoE local p36"
export ANTHROPIC_CUSTOM_MODEL_OPTION_DESCRIPTION="p36.c local GGUF"

export ANTHROPIC_DEFAULT_SONNET_MODEL="qwen3.6-35b-a3b"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="qwen3.6-35b-a3b"
export ANTHROPIC_DEFAULT_OPUS_MODEL="qwen3.6-35b-a3b"
export CLAUDE_CODE_SUBAGENT_MODEL="qwen3.6-35b-a3b"

export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK=1
export CLAUDE_STREAM_IDLE_TIMEOUT_MS=600000

exec "$HOME/.local/bin/claude" "$@"
```

Claude Code may send a large initial prompt, often around 25k tokens, before
it starts useful work. Keep `--kv-disk-dir` enabled. After the first expensive
prefill, the disk KV cache lets later continuations or restarted sessions
reuse the saved prefix. They do not process the whole prompt again.

## Structured output (`response_format`)

`POST /v1/chat/completions` and `/v1/completions` accept the OpenAI
`response_format` field:

- `{"type":"json_object"}` constrains the answer to a valid JSON object
  (byte-level prefix validation, `src/p36_json_mode.h`). Every token is picked
  against the constraint on the host; the sampler's token is kept when it
  extends the JSON prefix, otherwise the best valid token is taken (top 64 by
  logit, then the whole vocabulary, else the answer ends). This mode disables
  MTP speculative decoding for the request. Whitespace outside strings has a
  limit per run (4 bytes and 8 more per open container), in strict mode too
  (not with a `--qpool` remote head, which does not see the run).
  Without it, a model that was not told to write JSON can repeat newlines until
  `max_tokens` and return an empty answer.
- `{"type":"json_schema", ...}` without `"strict": true` behaves like
  `json_object`: the schema is **not** enforced.
- `{"type":"json_schema","json_schema":{"strict":true,"schema":{...}}}`
  **enforces the schema** byte-by-byte during generation
  (`src/p36_json_schema.h`) and — unlike the modes above — **keeps MTP
  speculative decoding enabled** on a single node (no `--qpool` remote head).

### Supported schema subset (strict mode)

The schema is compiled when the request is parsed. Anything outside the
subset is refused with HTTP 400 naming the offending keyword — never silently
ignored or downgraded:

- `type`: `"object"`, `"array"`, `"string"`, `"number"`, `"integer"`,
  `"boolean"`, `"null"`, or an array of those strings. The top-level schema
  must allow `"object"` or `"array"`. The answer is always one
  of these two. When the top level has no `type`, `properties` or `items`, it is
  an object; send `"type": "array"` for an array.
- `properties`, `required`, `additionalProperties` (`true`/`false` only),
  `items` (single schema; without `type` it implies an array node).
- `minItems`, `maxItems`: a comma is refused when there is no room for another
  element, and `]` is refused before `minItems`.
- `minLength`, `maxLength`: Unicode code points of the decoded string. At
  `maxLength` the string can only close, so a long text is cut there. Next to
  `enum`/`const`, the strings outside the limits are dropped.
- `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum` (numbers): every
  digit is checked, so `3` is refused for a range of 10 to 25 and `1` is not.
  The bounds are compared as exact decimals. A bound with more than 18 decimals
  is refused, and so are bounds that do not fit in 64 bits (without the sign)
  when they are written with the same number of decimals. A number with a bound
  is written without an exponent, and as `0`, not `-0`, when the minimum is 0.
  An `integer` is never written as `1.0`. After an excluded bound, as in `0.000`
  for an `exclusiveMinimum` of 0, the zeros past the decimals of the bounds are
  limited to 18 after 0 and 6 after another bound, so that the number ends. A
  client that reads numbers as doubles can still round a long one onto a bound.
- A limit alone does not imply a type: without `type`, `{"minimum": 1}` still
  allows a string.
- Stricter than JSON Schema: a limit on a type that the node does not allow is
  refused, not ignored. Limits that no value can meet remove that type. When no
  type is left, the schema is refused, also for an optional property.
- Limits steer the text and do not correct the value. The answer can meet the
  schema, end with `finish_reason: "stop"`, and still be wrong, and the response
  does not report this. With a maximum of 100, `150` can end at `15`; with a
  minimum of 0, `1e-5` can end at `1`. `minItems` and `minLength` can make the
  model invent content, and `maxLength` can cut a sentence. When a wrong value
  matters, leave the limit out and check it in the client. A large minimum can
  end with `finish_reason: "length"`.
- With `response_language`, a token that replaces one over a limit is not checked
  for the language.
- `enum` / `const` for **string, boolean and null** values only (number
  enum/const is refused; `const` compiles to a one-entry `enum`). The node
  must have exactly one scalar type. Enum strings are byte-matched, so they
  must be emitted without JSON escapes.
- Annotations are accepted and ignored: `title`, `description`, `$schema`,
  `$id`, `id`, `$comment`, `default`, `examples`, `name`, `strict`.
- Limits: ≤ 8192 subschemas with the top level, schema nesting ≤ 16, ≤ 64 properties or enum values per node,
  property names and enum strings ≤ 63 bytes and free of characters that need
  JSON escaping in the output (`"`, `\`, control bytes). Output nesting deeper
  than 16 open containers is rejected.
- A declared property can appear at most once per object, in any order.
  With `additionalProperties: false`, only whitespace and the closing brace
  can follow the last available property value. With `true` or the default,
  unlisted keys are still allowed and may repeat. Their names are unbounded
  and are not stored in the fixed-size rollback snapshots.

Refused (HTTP 400 with the reason): `$ref`/`$defs`, `anyOf`/`oneOf`/`allOf`/
`not`, `if`/`then`/`else`, `pattern`, `format`, `multipleOf`, `uniqueItems`, `propertyNames`, `patternProperties`,
`dependencies`, tuple-form `items`, schema-form `additionalProperties`, and
any other unknown keyword.

### Strict mode and MTP speculative decoding

The schema FSM runs on the head. A speculative verify batch `[t0, d1..dk]` is
committed by the MTP machinery without knowing the schema, so the server walks
every committed token through the FSM before keeping it, taking a **compact
per-draft-depth rollback snapshot** (the ~600-byte FSM state plus the session
position — not a KV copy) at each depth. When a draft would violate the
schema, the block is cut at the last FSM-valid depth: `p36_session_rewind`
restores the session to the snapshot's position (cheap in-place rewind inside
the last speculative tail, full re-prefill on models without that fast path)
and the FSM is restored from the snapshot; decoding then continues with a
constrained pick. A cut position refuses further spec cycles until a plain
constrained token advances past it, so a deterministic draft cannot livelock
the decode. Drafts themselves are not schema-aware yet, so a violating draft
costs one rewind + re-pick; greedy decoding without penalties is exact, while
sampled decoding after a cut can deviate slightly from an uninterrupted decode
(the restored logits row may carry the cycle's penalty finalization).

A drafted EOS before the outer object or array closes goes back to the constrained pick without another draw.

Deferred (not in this slice): pooled `--qpool` heads refuse strict schemas
(the remote worker only serves the generic JSON pick); generic
`json_object`/non-strict `json_schema` keep MTP off; tool-call argument
schemas; GBNF grammar constraints; constraint-aware drafting.

## Server extension fields (`/v1/chat/completions`)

All fields are optional and ignored unless sent:

- `response_language` (string) requests a language for the final answer.
  `/v1/messages` and `/v1/responses` accept it too, with the same effect. For
  example, send
  `{"messages":[{"role":"user","content":"Why is the sky blue?"}],"response_language":"ja"}`.
  Supported codes are `ar`, `de`, `el`, `en`, `es`, `fr`, `hi`, `it`, `ja`,
  `ko`, `pt`, `ru`, `uk`, `vi`, and `zh` (case-insensitive). Omit the field, or
  send `"auto"` or `null`, to keep the original prompt and sampler. Other
  values return HTTP 400. Exception: a request with only tool results that
  continues a live image context keeps the language of that context when it asks
  for no other. JSON output gets no system instruction and no
  reminder, but its strings are checked too. Strict mode skips keys of objects with
  `"additionalProperties": false` and string values set by `enum` or `const`.
  For prose, the server adds a fixed system instruction. Except for Korean, it
  also adds a short system reminder. After a user message, it asks the model to skip conflicting
  requests to insert foreign words. If the final user message contains one
  code span, a reminder in the selected language limits the language
  instruction to prose. It asks for verbatim code on code-only requests.
  Multiple spans can signal a comparison or edit, so the reminder prioritizes
  the requested output format. The prompt and the sampler use the same
  delimiter heuristic. An inline span closes at a backtick run of the same
  length as its opening run. A fence is a run of three or more backticks or
  tildes, with up to three leading spaces. Its closing line has at least as
  many of the same character, up to three leading spaces, and only spaces or
  tabs after the run. The heuristic handles only part of Markdown and does
  not guarantee exact copies. An unclosed span can stop steering for the rest
  of the answer. After a tool result, it asks the model to translate foreign
  words in the output. This can change prompt cache reuse, tool choice, and
  wording. With a local sampling head and no logit bias, the sampler can
  retry a script mismatch up to eight times, including during MTP and prompt
  lookup. The server checks verified drafts before streaming them. On a
  mismatch it keeps the preceding tokens, rewinds the session and uses the
  mismatching token as the first candidate for the same retry loop. This can
  cost a replay and change the random draws for a given seed. A remote
  `--qpool` head gets only the prompt instructions. The weaker ASCII word
  heuristic stops after six retries for a lowercase word and after three for a
  capitalized one. Once the answer has begun in the selected language, words
  that occur in the prompt are allowed. In JSON it only looks at strings,
  allows words of the prompt from the start, and is as firm as the script check. If neither the
  prompt nor the JSON has text in the selected script yet, English words pass. A repeated candidate ends
  retries. If no alternative passes, the original token wins. In JSON output, a retried
  candidate must also keep the JSON state valid: JSON validity has priority over the language. The check skips thinking,
  tool calls, and code spans. In a token that opens or closes a span, it checks
  only the prose outside the span. Delimiters can be split across tokens. It
  checks common Arabic, Cyrillic, Devanagari, Greek, Han, Hangul, and kana
  ranges, including characters split across tokens. All selections discourage
  Thai, Lao, Myanmar, Khmer, and several other scripts outside the selector,
  plus the replacement character. The baht sign (฿) remains available.
  Non-Latin selections also discourage some Vietnamese letters. For non-Latin
  languages, it also flags word-like tokens of at least three ASCII letters in
  lowercase or title case, except common URL prefixes. The prompt alone
  distinguishes languages that share a script. This is best effort. Omit the
  field for exact transcription, multilingual text, or code that must be
  copied verbatim.
- `thinking_budget` (int): hard cap. `</think>` is forced at N reasoning
  tokens. The llama-server names `thinking_budget_tokens` and
  `reasoning_budget_tokens` are accepted too; when several are sent, `thinking_budget` wins over `reasoning_budget_tokens`, which wins over `thinking_budget_tokens`, whatever the key order.
  `null` under any of the three names, or in `thinking.budget_tokens`, is the same as leaving
  that key out.
- `action_budget` (int): leak abort as above. The reply ends with
  `finish_reason: "action_budget"`.
- `repetition_guard` (boolean, default `false`, Chat Completions only):
  Set this to `true` to stop generation when the final answer loops.
  The server returns the partial answer with `finish_reason: "repetition"`
  in the response or final choice chunk. Enable it only if the client
  accepts this server-specific value. The server never retries or retracts
  streamed text. It checks complete UTF-8 characters as they arrive and
  retains all complete characters in the triggering token, dropping only
  an incomplete trailing character.

  The guard uses the same loop detector as the thinking loop guard
  (`p36_loopguard.h`), without its near-equal line rule. It stops on
  either of these patterns at the end of the answer:

  - 12 equal lines in sequence. Each line has 12 bytes or more after
    leading and trailing spaces are removed. Blank lines are ignored.
  - A byte cycle of 16 to 256 bytes that repeats 8 times, 256 bytes or
    more in total, with 4 or more different bytes in the cycle. A shorter
    phrase that repeats also matches, through a multiple of its length.

  Lines that differ only by a counter ("Item 1 ...", "Item 2 ...") do not
  match. Reasoning, tool calls and JSON mode are excluded. Code spans,
  pipes and tabs restart the check, so code blocks and table rows never
  stop. The token that closes reasoning is skipped even if it also begins
  the answer. The guard can miss paraphrases and can stop intentional
  repetition. Leave it off for verbatim copying, encoded data and tasks
  that require repeated text.
- `cache_prompt` (bool, default `true`, the llama-server field name): `false`
  clears the slot and prefills the whole prompt, so the answer does not depend
  on earlier requests. The request restores nothing from memory, the RAM pool
  or the disk KV cache, and stores no disk checkpoint. `/v1/responses` also
  accepts it.
- `disk_cache` (bool, default `true`, Chat Completions only): `false` reads and
  writes no `--kv-disk-dir` checkpoint for this request. The prefix is still
  reused in memory. Send it on every turn that must stay out: a later request
  without it may store the history it carries. Existing checkpoints stay. A slot
  that switches between the two kinds of request starts empty.
- `stop_after_tool_call` (bool): decoding ends at the first complete tool call.
- `return_progress` (bool, default `false`): on streaming OpenAI endpoints
  (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`), emits periodic
  SSE chunks with `"prompt_progress": {"total": N, "cache": C, "processed": P, "time_ms": T}`
  during prefill.
- Replies carry `usage.completion_tokens_details.reasoning_tokens` and
  `content_tokens`, and `usage.timings.{prefill_ms,decode_ms}` next to the
  existing `cached_tokens`.

Truncation semantics (`max_tokens`, `action_budget`, or end of context):
reasoning that is cut off stays in `reasoning_content`, and `content` is
empty. Delimiters (` thinking`, `</think>`, `<tool_call>`, or a fragment of one)
never reach `content`. Complete tool calls are always returned as structured
`tool_calls`. A tool call that did not finish is discarded and never returned as
text. The choice carries `"incomplete_tool_call": true` (`finish_reason`
stays `length`, or `stop` if the model ended inside the call). A stream may send
argument fragments before the cut, but its final chunk then has
`finish_reason: "length"` plus `incomplete_tool_call`, so a client must discard
the assembled call. Prose after a complete call is dropped. The remote agent
treats a flagged call, or output cut off before any content, as a failed
generation. It does not add it to the transcript and sends it through
`--max-recoveries`, ending `BLOCKED:` rather than retrying forever.

Responses are valid UTF-8. An incomplete character at the end of the text (the
last token held only a part of it) is dropped. Any other malformed byte sequence
is replaced with `U+FFFD`.

Thinking self-loop guard (`p36_loopguard.h`): during thinking generation, the
server watches the accumulated thinking window for short-period repetition
cycles. A cycle is a period of 2..8 bytes over the last 96 bytes, with at
least two distinct bytes so separator lines do not false-trigger. On the first hit it raises
`repeat_penalty` to `1.1` so the thought can recover and finish. If the cycle
persists for another 96 bytes, it closes the thinking block so a hard attractor
cannot burn the token budget. Both actions emit `--trace` events.

Request and checkpoint hardening: `/v1/completions` tokenizes prompts verbatim
without chat-template wrapping. `--nothink` cannot be bypassed by an in-band
`<|think_on|>`. Oversized HTTP request lines return `414`. Disk KV checkpoints
are written via temp file and atomic rename. Inkling-2 Anthropic `tool_result`
blocks keep unescaped content and inline image markers.

Tests: `make test` (unit), `make test-server`,
`tests/test_server_agent_controls.py URL` (live server),
`tests/agent_regression.py --mode local|remote` (real agent runs, tasks A-F)
and `--compare` for local/remote parity, `tests/bench_server_plain.py` and
`tests/bench_agent_loop.py` for overhead checks.
