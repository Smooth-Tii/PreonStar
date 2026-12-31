# Repository map

Where things live, and where they used to live. Use the "moved" table to rebase
old work. Git follows the renames (`git rebase`, `git cherry-pick`, and
`git merge` all detect them at 100% similarity). Only patches written by hand against
old paths need rewriting.

## Layout

| Path | What it is |
|---|---|
| `src/` | Engine entry points, protocol and helper headers (`p36.c`, `p36.h`, `p36_*.c/.h/.inc`), standalone CUDA backend (`p36_cuda.cu`, `p36_cuda.h`), unity build. |
| `src/core/` | Engine core slices (`core_*.inc`): loaders (GGUF, BCQ), CPU/GPU forward, Qwen4 pool and stages. |
| `src/vulkan/` | Vulkan backend slices (`vk_*.inc`) and standalone CUDA dispatch glue (`vk_01b_cuda.inc`). |
| `src/server/` | `p36-server` slices (`server_*.inc`): HTTP, chat API, option parsing (`server_18`), `main()` (`server_19_main.inc`), and the server unit tests (`server_20`..`server_24`, built by `p36_test --server`). |
| `src/agent/` | `p36-agent` slices. |
| `src/eval/` | `p36-eval` slices (`eval_01..07_*.inc`): options, TUI, prompt building, answer extraction, regrading, self-tests/run loop, case reports. `src/p36_eval.c` keeps the includes, types, globals and `main()`. |
| `third_party/` | Vendored libraries: `iris/` image decoders, `linenoise.{c,h}`, `rax.{c,h,malloc.h}`. |
| `vulkan/` | GLSL compute shaders (`*.comp`) and `VK_KHR_cooperative_matrix` shaders (`*_cm.comp`). The Makefile builds the `.spv` outputs, and git does not track them. |
| `tools/` | `gguf-tools/` (quantize, imatrix, quality-testing) and `packaging/` (AUR PKGBUILD). |
| `tests/` | Unit, parity, and CUDA tests (`make check`, `make test-distributed`, `tests/test_cuda.cu`). |
| `scripts/` | Helper scripts (`download_model.sh`, `bcq_gguf_pointer.py`, `p36_prof.py`) and the `glslc` wrapper. |
| `docs/` | Guides, `changelog.md`, `AGENT.md`, `CLAUDE.md`, `MAP.md`, `COMPAT.md`, `MODEL_CARD.md`, `EVAL_DATA.md`, `QA_BEFORE_RELEASES.md`, `BUG_TRACKER.md`, `SPEEDUP.md`, `ROADMAP.md`, `roadmap/`, `assets/logo.svg`, historical `changelog.txt`, and `research/`. |
| `docs/research/` | Optimization-campaign records, `evidence/`, `karpathy/`, `dir-steering/`, tracked `logs/`, historical `reports/`, and `speed-bench/`. Not part of the build. |
| `.github/` | CI/release workflows, issue/PR templates, `CODE_OF_CONDUCT.md`, `CONTRIBUTING.md`, and `SECURITY.md`. |

### Standalone CUDA and Cooperative Matrix files

| Path | Purpose |
|---|---|
| [`src/p36_cuda.cu`](../src/p36_cuda.cu) | Standalone native CUDA kernels, cuBLAS dense prefill, and CUDA memory manager (`WITH_CUDA=1`). |
| [`src/p36_cuda.h`](../src/p36_cuda.h) | C interface header for standalone CUDA backend calls (`p36_cu_*`). |
| [`src/vulkan/vk_01b_cuda.inc`](../src/vulkan/vk_01b_cuda.inc) | GPU dispatch glue that routes BCQ ops to standalone CUDA when `--cuda` or `P36_CUDA_BACKEND=1` is active. |
| [`tests/test_cuda.cu`](../tests/test_cuda.cu) | Standalone CUDA parity and MoE benchmark test (`make WITH_CUDA=1 tests/test_cuda`). |
| [`vulkan/bcq_dense_q6r_mm_cm.comp`](../vulkan/bcq_dense_q6r_mm_cm.comp) | `VK_KHR_cooperative_matrix` 16x16x16 FP16-to-FP32 prefill shader for BCQ `q6r` dense weights. |
| [`vulkan/bcq_dense_q8r_mm_cm.comp`](../vulkan/bcq_dense_q8r_mm_cm.comp) | `VK_KHR_cooperative_matrix` 16x16x16 FP16-to-FP32 prefill shader for BCQ `q8r` dense weights. |
| [`vulkan/bcq_pv.glsl`](../vulkan/bcq_pv.glsl) | BCQ v4 pair decode (2x2 matrix per scale group) for the `bcq_moe_*` shaders, used by the `-DSPINOR` builds `bcq_moe_*_v4.spv`. |
| [`vulkan/bcq_moe_gate_up_grp_cm.comp`](../vulkan/bcq_moe_gate_up_grp_cm.comp) | `VK_KHR_cooperative_matrix` 16x16x16 FP16-to-FP32 prefill shader for grouped BCQ MoE gate-up weights. |
| [`vulkan/bcq_moe_down_grp_cm.comp`](../vulkan/bcq_moe_down_grp_cm.comp) | `VK_KHR_cooperative_matrix` 16x16x16 FP16-to-FP32 prefill shader for grouped BCQ MoE down weights. |

## Moved (2026-12-21 repo root redesign)

Reduced the repo root from 99 tracked entries to 13 so users reach `README.md` without excessive scrolling.

| Old path | New path |
|---|---|
| `p36.c`, `p36.h`, `p36_*.c/.h/.inc` | `src/` (same names) |
| `linenoise.{c,h}`, `rax.{c,h,malloc.h}` | `third_party/` (same names) |
| `glslc`, `download_model.sh` | `scripts/` (same names) |
| `CODE_OF_CONDUCT.md`, `CONTRIBUTING.md`, `SECURITY.md` | `.github/` (same names) |
| `AGENT.md`, `CLAUDE.md`, `BUG_TRACKER.md`, `COMPAT.md`, `EVAL_DATA.md`, `MAP.md`, `MODEL_CARD.md`, `QA_BEFORE_RELEASES.md`, `ROADMAP.md`, `SPEEDUP.md`, `changelog.md`, `changelog.txt` | `docs/` (same names) |
| `logo.svg` | `docs/assets/logo.svg` |
| `roadmap/` | `docs/roadmap/` |
| `research/` | `docs/research/` |
| `logs/` (tracked files only) | `docs/research/logs/` |
| `reports/` | `docs/research/reports/` |
| `speed-bench/` | `docs/research/speed-bench/` |
| `gguf-tools/` | `tools/gguf-tools/` |
| `packaging/` (tracked files only) | `tools/packaging/` |
| `scripts/{agent_prompt_tokens,bench_soak,run_swift*,setup_bc250_env}.sh` | removed (2026-12-21 cleanup: outdated/unused scripts) |
| `.mcp.json`, `opencode.json` | untracked (machine-local configs; kept on disk and ignored by `*.json`) |

## Moved (2026-12-14 cleanup)

| Old path | New path |
|---|---|
| `run_swift.sh`, `run_swift_iq3_xxs.sh`, `run_swift_iq4_xs.sh` | `scripts/` (same names) |
| `karpathy/` | `research/karpathy/` |
| `evidence/` (repo root) | `research/evidence/` |
| `dir-steering/` | `research/dir-steering/` |
| `bcq/` | removed: it was a stale copy of the separate `bcq-quant` repo (6 files, every one byte-identical to a `bcq-quant` revision). `tests/bcq_decode.py` now imports from the `bcq-quant` checkout (`code/`): `$BCQ_QUANT_DIR`, default `<repo>/../bcq-quant`. |

Some files keep the old paths on purpose: `changelog.md`, `changelog.txt`, and
`reports/`. They record what the paths were at the time. Old path strings in
those files, or in `gguf-tools/imatrix/dataset/`, map to the table above.

To rewrite an old patch or script:

```sh
sed -i -e 's#\bkarpathy/#research/karpathy/#g' -e 's#\bdir-steering/#research/dir-steering/#g' \
       -e 's#\brun_swift#scripts/run_swift#g' my.patch   # check "research/research" did not appear
```

## Build notes

- `core_15_forward_tokens_cpu.inc` and `core_inkling2.inc` are now umbrellas
  over `core_15_01..05_*.inc` and `core_inkling2_01..05_*.inc`. Their
  `#ifndef P36_NO_GPU` guard spans the whole file, so each slice re-opens and
  closes it (`#ifndef P36_NO_GPU` at the top, `#endif` at the bottom). Keep that
  when you add code. `cc -E -P` output is byte-identical in the GPU and CPU
  builds.

- `p36_eval.c` (5036 lines) uses the same split. `src/eval/eval_01..07_*.inc`
  are textual includes in the original order (`cc -E -P` output byte-identical
  in the GPU and CPU builds). The Makefile lists them through `EVAL_INCS`.

- `server_18_parse_options.inc` used to hold option parsing, `main()`, and 5.7k
  lines of unit tests. It is now option parsing plus `#include`s of
  `server_19_main.inc` (normal build) or the `server_20..24_tests_*.inc` files
  (`P36_SERVER_TEST`). The slices are textual includes in the same order as
  before, so the preprocessed output is identical. This was checked with
  `cc -E -P` in all three configurations. Only `__FILE__`/`__LINE__` inside test
  assertions differ. Add new server tests to the matching `server_2x_tests_*.inc`, and
  keep declaration-before-use order.

- `Makefile`: the plain shader rules are two static pattern rules over
  `SPV_VK11` (`-O --target-env=vulkan1.1`) and
  `SPV_VK13` (`--target-env=vulkan1.3 -O`). A new plain shader that compiles with one of those flag sets goes in the
  matching list. Shaders with extra `-D` defines or shared sources keep their
  own rule.
- Equivalence of the pattern rules was checked by comparing the sorted
  `make -n -B all` output before and after (identical, 615 lines).
- `Makefile` supports `WITH_CUDA=1` (default `0`) with `CUDA_DIR` and `CUDA_ARCH` (default `native`). This option compiles `p36_cuda.o` and `tests/test_cuda`.
- The four `vulkan/*_cm.comp` shaders belong to `SPV_VK13` and compile with `--target-env=vulkan1.3 -O`.

## Local-only leftovers

`karpathy/` and `evidence/` may still exist in an old checkout as untracked run
logs (git moves only tracked files). New campaign evidence goes under
`research/karpathy/evidence/`.
