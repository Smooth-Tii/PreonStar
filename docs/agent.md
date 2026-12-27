# Native agent

p36 includes a native coding agent. The agent controls inference itself, with no
socket or API boundary, so the transcript and the live KV state are one session.
The tools and the system prompt use Qwen3.6's native tagged tool format
directly. This has a few advantages:

- Low latency for generated text, tool calls, and new sessions.
- Live progress during long prefills.
- No OpenAI, Anthropic, or Hermes conversion in the model loop.
- The transcript and the KV state cannot drift apart.
- Built-in file, search, shell, process, and web tools tuned for the model.
- You can switch saved sessions without prefill when their KV payload is
  present.

Start the agent in the current directory, in another project, or in one-shot
mode:

```sh
./p36-agent
./p36-agent --chdir /path/to/project
./p36-agent --non-interactive -p "Inspect the tests and fix the failure."
```

`--thinking-budget` is a hard maximum for each thinking block. It defaults to
50000 thinking tokens. Adaptive `</think>` rank bias starts at 75% of the hard
budget. At 100%, the agent emits `</think>` unconditionally and continues with
its normal action or final response. The agent does not count the closing token
as a thinking token. `--tokens` remains the separate hard limit for the complete
assistant generation.

The agent conservatively stops obvious repeated-generation loops. It triggers
recovery on twelve identical consecutive nontrivial lines, on 32 near-identical
consecutive lines, or on an exact 16-256 byte suffix period. A suffix period
triggers recovery when it repeats at least eight times across at least 256
bytes. Repetitive thinking is closed and normal
generation continues. A repetitive partial tool call is discarded before it can
execute, and the model is asked to express the same change more compactly.
`--frequency-penalty` (also accepted as `--default-frequency-penalty`) is an
optional low-strength sampler aid. It defaults to 0 and is not used for greedy
native tool syntax. `--repeat-penalty F` (0.5..2.0, default 1 = off) adds the
multiplicative llama.cpp-style penalty. It works in local mode and is forwarded
to a `--server` as `repeat_penalty`.

With Qwen3.8-27B, `--thinking-budget` also selects the starting effort. A budget
up to 8000 tokens is `low`, up to 16000 is `medium`, up to 24000 is `high`, and
larger budgets use `xhigh`. The default is `xhigh` with a 50000-token hard
thinking budget. `high` uses Qwen3.8's native `xhigh` instruction. Explicit
`--think-low`, `--think-medium`, `--think`, or `--think-xhigh` overrides the
starting mode without changing the budget. At an empty idle agent prompt, Tab
cycles `low → medium → high → xhigh` for Qwen3.8 and `off ↔ on` for Qwen3.6. Tab
leaves the closure budget unchanged, and the footer shows both.

Agent user and system messages accept `<|think_on|>` and `<|think_off|>`. The
agent removes the marker before rendering, and it remains in effect for later
turns. Historical thinking stays in the append-only transcript until
compaction.

Resident Vulkan uses Q8_0 keys with Q4_0 values and defaults to a 100000-token
agent context. The backend's automatic resident GPU prefill width resolves to
1024 tokens. CPU uses F16 KV. SSD-streamed model weights also default to a
100000-token context with F16 KV. Explicit `--ctx`, `-ctk`, and `-ctv` values
override the preset.

`p36-agent --chdir` loads its model and runtime assets from the start
directory, then changes to the requested project for agent tools. Built-in path
tools also expand `~` to the current user's home directory.

When a command such as `sudo` requests a terminal password, the interactive
agent opens a private prompt with hidden input. Type the password there. Ctrl+C
cancels the command. The agent sends password input directly to the command,
without entering chat history, traces, or captured tool output. Other command
stdin reads receive EOF. `--non-interactive` cannot prompt for passwords.

Use `/hints on` for occasional short explanations of programming concepts
behind the current work, rendered as teal blockquotes. `/hints off` disables
them. This setting lasts for the current process and is reapplied after context
compaction.

Both `p36` and `p36-agent` accept `--prefix-file FILE`. The file contains
alternating `USER:` and `ASSISTANT:` lines, starts with a user line, and ends
with an assistant line. Turn content may span multiple lines. The CLI prefills
this conversation before the first interactive prompt, and the agent keeps it
through reset and compaction. For example:

```text
USER: Our project uses C99 and has no external dependencies.
ASSISTANT: I will follow those constraints.
```

Sessions are stored in `~/.p36/kvcache`. Use `/save` to persist the current
session, `/list` to show saved sessions, and `/switch <sha>` to resume one. The
session ID remains stable across later saves. `/del <sha>` removes a saved
session. `/strip <sha>` keeps its transcript and title but removes the KV
payload. Switching to a stripped session rebuilds the KV cache by prefilling
the saved text. `/compact` compacts the current context immediately. Exiting
during generation stops the worker before asking whether to save. Sessions
containing images can be saved and resumed like text sessions; declining to
exit after a save failure returns to the current chat.

The checkpoint files use envelope version 2, which stays back-compatible with
version 1 text-only saves (old files still load, and rewrites preserve a
file's original version). Version 2 adds an optional vision binding block
after the fixed header: the SHA-256 hash of every image in the session, the
multimodal (M-RoPE) position metadata (token spans, grid dimensions, rope
delta) and the SHA-256 identity of the mmproj sidecar. The session payload
itself carries a matching vision state block (span identities plus the rope
delta) after the layer data, so a load restores the multimodal position
metadata instead of dropping it. Loading a vision-bound checkpoint verifies
all of it before continuing: the mmproj identity against the loaded
`--vision` sidecar, the envelope binding against the restored payload state,
and every span record against the restored token history. Any mismatch —
wrong projector, no `--vision` sidecar loaded, corrupt or tampered metadata —
fails fast with a clear error instead of silently restoring an
image-conditioned payload against different inputs.

Vision checkpoints persist span *identities*, never embedding floats, which
shapes what a restored session can do:

- A resumed vision session can be **extended**: new turns and new images
  continue from the restored KV rows at the correct M-RoPE positions (the
  worker re-supplies the restored span identities on `/switch`).
- It cannot be **rebuilt from scratch**: `/compact` on a resumed vision
  session fails with a clear error (rebuilding would need the embedding
  floats), and `/strip` refuses vision-bound checkpoints for the same
  reason. A plain text sync of a prompt that contains image pad tokens is
  likewise refused instead of embedding the pads as text.
- `p36-server --kv-disk-dir` still skips vision sessions: the server's own
  cache envelope has no vision binding block yet.

## Agent execution control

These controls live in the harness and server, not in the prompt. None of them
adds prompt text. Defaults are conservative, and every control can be turned
off.

| Flag | Default | Meaning |
|------|---------|---------|
| `--action-budget N` | 384 | After thinking ends (or from token 0 without thinking), the model must act or answer. After N content tokens with no tool call started, the content is scanned for reasoning restarts (`Wait,` `Actually,` `Let me re...`, 3 or more) or repetition. Past 4N, a single restart is enough. A real final answer has neither and is never cut. `0` disables. |
| `--max-recoveries N` | 3 | The agent drops a leaked round and never feeds the monologue back. It adds `ACTION REQUIRED...` and runs the retry with thinking off. After N recoveries, the turn ends `BLOCKED:`. |
| `--max-repeat-tool N` | 1 | Identical read-only calls allowed against an unchanged workspace. Any write/edit/bash resets the memory. The agent blocks the same call back to back for every tool. Blocked calls return `REPEAT_CALL_BLOCKED`. |
| `--max-stagnant-turns N` | 2 | Blocked or identically failing calls in a row before a recovery. |
| `--max-verify-steps N` | 8 | The controller is in phase `IMPLEMENT` (default), `VERIFY`, or `FINALIZE_REQUIRED`. Reads, searches, and listings never enter `VERIFY`, so recovering after compaction is free. A known test command (`node --check`, `pytest`, `make test`, lint, headless browser), a verification-helper run, or a page visit after a target edit does enter it. The agent then gets N steps to check its work. A target edit returns to `IMPLEMENT` and resets the count. A tool result with a `MISSING:` / `- item` block (concrete evidence work is absent) also resets the count and blocks `VERIFY`. Edits to disposable verification helpers (temp-dir scripts, or files the agent created itself named like `verify`, `probe`, `mock`) do not. A repeated or near-identical test costs 2. When the budget is spent, the state is `FINALIZE_REQUIRED`. Further tool calls are refused with `VERIFICATION_BUDGET_EXHAUSTED`, and the model must report what works, what fails, and what is unresolved. If it keeps calling tools, the controller ends the turn with a stop report built from tracked facts, not a success claim. `0` disables. Read-only investigations before the first edit are not limited. |
| `--workspace DIR` | start dir | Workspace jail root. The file tools (`read`, `write`, `edit`, `search`, `list`, `view_image`) return `WORKSPACE_ESCAPE_BLOCKED` unless the canonical path is inside it. This includes `..`, absolute paths, and symlink escapes. `bash` runs under bubblewrap. The cwd is the root. Only the root is writable. System dirs are read-only. Other home/project directories do not exist. Scratch lives in `DIR/.p36-tmp`. The root appears as `WORKSPACE_ROOT` in the compacted task state, and the model cannot change it. |
| `--yolo` | off | Explicit opt-out of the whole jail (file tools and shell). It prints a startup warning. |
| `--unsafe-filesystem` | off | File tools may leave the workspace. The shell stays confined. |
| `--max-implementation-steps N` | 96 | Emergency ceiling on tool steps spent in the IMPLEMENT phase per turn. Unlike the progress counters, target edits do not reset it. Mutation thrashing thus ends in an INCOMPLETE/STOPPED report, never VERIFY and never BLOCKED. `0` disables. |
| `--max-no-progress-steps N` | 16 | Ceiling on verification steps without the double cost, for when `--max-verify-steps` is raised. Four times this value bounds non-verification steps while implementing. `0` disables. The session summary lists phase transitions and the final phase. |
| `--think auto\|low\|medium\|high` | off | `auto` picks the thinking budget per turn (256/1024/2048) from the prompt and raises it after tool failures or recoveries. It never lowers the budget within a turn. An explicit `--thinking-budget` stays a ceiling. The bare `--think*` flags are unchanged. |
| `--compact-llm` | off | Compaction renders harness-tracked task state instead of asking the model for a narrative. The state includes GOAL, VERIFIED FACTS, COMPLETED, FILES, FAILED ATTEMPTS, CURRENT EDIT STATE, NEXT REQUIRED ACTION, and DO NOT REPEAT. After the first edit it also includes VERIFICATION STATE with LAST_TARGET_MUTATION, VERIFY_STEPS_USED, MAX_VERIFY_STEPS, NO_PROGRESS_STEPS, and UNRESOLVED. Compaction strips closed thinking from the retained tail. `--compact-llm` restores the model-written summary. A restored session with no tracked state also falls back to it. |

Tool changes: `write` takes `append=true` and is limited to 12 KiB per call. An
oversized call is cut while streaming and answered with
`WRITE_PAYLOAD_TOO_LARGE`, and the result reports `total=` and `max_payload=`.
`edit` takes `start_line`/`end_line` without `old` (whitespace-safe). It reports
`EDIT_MATCH_NOT_FOUND`, `EDIT_MATCH_NOT_UNIQUE`, `EDIT_NO_CHANGE`, or
`EDIT_LINE_RANGE_INVALID` with counts, and adds `hint=whitespace_differs` when
only whitespace differs.

With `--trace FILE`, the trace tags `[THINK]`, `[ACTION]`, `[TOOL CALL]`,
`[TOOL RESULT]`, `[RECOVERY]`, `[COMPACTION]`, `[FINAL]`, and `[SUMMARY]`.
Non-interactive runs end with a session summary: steps, tools, reasoning and
action tokens, recoveries, repeated calls blocked, compactions, cached prompt
share, and prefill/decode tok/s.

### Web tool (`visit_page`) SSRF guard

`visit_page` accepts only `http://` and `https://` URLs (without control/whitespace
characters) and blocks `localhost`/`*.localhost`/`*.local` hostnames as well as
private, loopback, link-local/metadata (`169.254.0.0/16`), and multicast IPv4/IPv6
ranges both literally and via pre-navigation DNS resolution. During headless
Chrome navigation, CDP `Fetch.enable` (`Fetch.requestPaused`) validates
`Document` navigations across the initial load and every 3xx redirect hop,
failing blocked targets with `BlockedByClient`, and `location.href` is checked
again before extraction. Set `P36_WEB_ALLOW_PRIVATE=1` for local development to
bypass private/loopback blocking. Residual limitation: because Chrome performs
its own DNS lookup independently of the pre-navigation `getaddrinfo` check,
TOCTOU DNS rebinding is not completely eliminated without a local proxy.

### Remote agent

```sh
p36-agent --server http://192.0.2.50:8000 --server-model MODEL \
  --think --thinking-budget 768 --action-budget 384 --chdir repo
```

Inference runs on a `p36-server`. Tools, shell, watchdog, recovery, and
compaction state stay local. The server owns the chat template, tokenizer,
reasoning split, KV, and exact tool-call replay. The client sends OpenAI-format
messages with structured `tools` and streams the reply. `--api-key` adds a
Bearer header. `--server-timeout` bounds silence (default 600 s).
`--server-protocol` accepts `auto` or `chat`. The agent sends its own
`reasoning_content` back with each assistant turn. The server keeps it for
turns after the last user message, as the local transcript does. A hard
`thinking_budget` closes thinking softly from 75% of the budget and forcibly at
100%, the same schedule as the local agent. The client loads no local model,
and the context size is clamped to the server's. Limits: plain `http://` only.
Tool images (`view_image`) and saved sessions are not available remotely. Only
the first tool call of a reply is executed, and the server is asked to stop
there.
