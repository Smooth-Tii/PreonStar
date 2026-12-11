# llama.cpp drop-in (`compat/llama-server`)

Many UIs don't link llama.cpp. They run `llama-server` from a folder you point
them at (often called a "custom llama.cpp folder"), pass it llama.cpp flags, and
talk to its HTTP API. `compat/llama-server` lets those UIs run `p36-server`
instead. It's an optional build: `make` and `make install` leave it out.

Tested with Unsloth Studio on Linux, with both a GGUF model (Inkling-2-Mini
NanoPlus) and a BCQ model (Qwen4-35B-A3B).

## Build

```sh
make                 # builds ./p36-server
make llama-compat    # adds compat/llama-server
make test-llama-compat   # self-test of the flag translation (no GPU needed)
```

`compat/llama-server` is a small launcher with no inference code. It translates
its arguments and replaces itself with `p36-server`, which it looks for in this
order:

1. `$P36_SERVER`
2. next to the launcher
3. one level up (the repo layout, `compat/../p36-server`)
4. `PATH`

## Point a UI at it

Give the UI the `compat/` folder (or the full path to `compat/llama-server` if
it asks for a binary).

**Unsloth Studio:** install its backend with the folder linked:

```sh
sh /usr/lib/Unsloth/install.sh --no-torch --with-llama-cpp-dir ~/q36/compat
```

`--no-torch` skips PyTorch, which Unsloth only needs for training. Studio then
shows `llama.cpp linked local directory: .../compat`. Load a model in the UI or
with `unsloth studio run --model PATH.gguf --context-length 4096`.

## BCQ models

A BCQ model is a directory (`bcq.json` plus weight files). UIs only send `.gguf`
files to llama-server; given a directory, Unsloth tries its PyTorch path and
fails. Write a pointer once per BCQ model:

```sh
scripts/bcq_gguf_pointer.py ~/bcq-models/qwen4-35b-bcq-v4a-cal4a-u8
# -> ~/bcq-models/qwen4-35b-bcq-v4a-cal4a-u8.gguf  (~12 KB)
```

The pointer is a valid GGUF with no tensors. Its first metadata key,
`p36.bcq_dir`, holds the directory's path. The other keys are the ones UIs read
for display and sizing: architecture, name, context length, layer count and
chat template. Load the `.gguf` in the UI. The launcher sees `p36.bcq_dir` and
passes the directory to `p36-server -m`. Other GGUFs pass through unchanged. If
you move the BCQ directory, write the pointer again.

## Flag translation

llama-server takes no positional arguments, so a token that doesn't start with
`-` (or is a negative number) is always the value of the flag before it. That
lets the launcher drop an unknown flag together with its value without keeping
a list of every llama.cpp option.

| llama.cpp | p36-server |
|---|---|
| `-m`, `--model`, `--host`, `--port`, `--temp`, `--top-k`, `--top-p`, `--min-p`, `--repeat-penalty`, `--presence-penalty`, `--frequency-penalty`, `--metrics`, `--slots`, `--no-slots`, `--api-key`, `--api-key-file` | same |
| `-c`, `--ctx-size` | `-c` (`0` = auto, so p36's default is used) |
| `-n`, `--n-predict`, `--predict` | `-n` (`-1` = unlimited, so p36's default is used) |
| `-t`, `--threads` | `-t` (`<= 0`: p36 default) |
| `-ctk`, `-ctv` and the long forms | same for `f16`, `q8_0`, `q4_0`; other types fall back to p36's default |
| `--mmproj FILE` | `--vision FILE` |
| `--chat-template-file FILE` | `--chat-template FILE` |
| no `--port` | `--port 8080` (llama-server's default; p36-server's own is 8000) |
| `--ssl-key-file`, `--ssl-cert-file`, `-hf`, `--hf-repo`, `-mu`, `--model-url` | **refused**: exit 1 |
| no `-m` (except `--help`) | **refused**: exit 1 |
| everything else (`-ngl`, `-fa`, `--jinja`, `--alias`, `-np`, `--seed`, `--fit`, `--chat-template-kwargs`, ...) | ignored, with a note on stderr |

Why the refusals:

- **TLS:** serving plain HTTP to a client that asked for TLS would expose it.
- **`-hf` and model URLs:** p36 doesn't download models.
- **No `-m`:** without a model `p36-server` would load its built-in default.
  UIs probe the binary with `--list-devices`, so starting a model load on a
  probe is the wrong answer. A non-zero exit reads as "unknown devices".

`--version` prints `version: 0 (p36)`. Unsloth reads an unknown build number as
"current". `--help` prints `p36-server --help`.

## Server side

Two `p36-server` features exist mainly for these UIs, but work without the
launcher too:

- **`GET /health`** (and `/v1/health`) returns `{"status":"ok"}`. The socket only
  opens after the model has loaded, so any answer means ready. It doesn't need
  the API key.
- **`--api-key KEY[,KEY]`** and **`--api-key-file FILE`** (one key per line).
  When set, every route except `OPTIONS` and `/health` needs
  `Authorization: Bearer KEY` or `X-Api-Key: KEY`; without it the server
  answers 401 `authentication_error`. Unsloth always starts the backend with
  `--api-key-file` and sends the key itself.

## Limits

- Only the model families in [COMPAT.md](../COMPAT.md) load. Any other GGUF a UI
  offers fails at load with p36's loader error.
- No `llama-cli` drop-in, and no `/tokenize`, `/detokenize`, `/completion`
  (without `v1`), `/apply-template`, `/v1/embeddings` or `/infill`.
- Unsloth warns that the build "lacks MTP support" and drops its
  speculative-decoding flags. That is harmless; p36's own `--mtp` isn't set
  through Unsloth.
- With `--cors`, browsers may still block a page that sends `Authorization`
  cross-origin (`Access-Control-Allow-Headers: *` doesn't cover it). Unsloth
  proxies from its own backend, so it isn't affected.
