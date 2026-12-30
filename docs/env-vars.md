# Environment Variables Reference

Complete reference for all `getenv()` lookups audited across `src/` (303
unique variable names: 186 literal `getenv("...")` names plus 117 names resolved
through helper wrappers such as `p36_vk_env_on`, `p36_vk_env_default_on`,
`p36_parse_env_u32`, `p36_vk_env_gib`, `q4p_env_ms`, and `P36_VK_ACC_*`).
`scripts/` was also checked and contains no `getenv()` calls (only shell
variables in launchers).

> [!NOTE]
> Most Vulkan/core switches are cached on first use (`static int cached = -1`).
> Set them before starting `p36`, `p36-server`, `p36-agent`, `p36-bench`, or
> `p36-stage`. For the most common user and tuning knobs, see
> [configuration.md](configuration.md#environment-switches).

## Summary by Category

| Category | Count |
|---|---:|
| [1. User-facing / Runtime Config](#1-user-facing--runtime-config) | 38 |
| [2. Performance & Kernel Tuning](#2-performance--kernel-tuning) | 160 |
| [3. Diagnostics / Profiling / Fault Injection](#3-diagnostics--profiling--fault-injection) | 60 |
| [4. Distributed (`p36-stage` / `--pool-connect` / `--qpool`)](#4-distributed-p36-stage----pool-connect----qpool) | 36 |
| [5. Test / Internal](#5-test--internal) | 12 |
| [6. Apparently Dead / Unused / Shadowed](#6-apparently-dead--unused--shadowed) | 4 |
| **Total unique `getenv()` names** | **311** |

*Counting note (reconciled Wave 7+): 311 = every distinct env name read in `src/`, including 4 OS vars (`HOME`, `PATH`, `TMPDIR`, `XDG_CACHE_HOME`). The CI guard `scripts/check_env_vars.py` tracks the **307** non-OS names — 293 via direct literal calls plus 14 that only appear as ternary/identifier/snprintf-constructed arguments (12× `P36_VK_ACC_*` from the `p36_vk_acc_tab[]` keys in `src/vulkan/p36_vk_acc.h`, and `P36_SERVER_PREFILL_QUANTUM` / `P36_SERVER_MIXED_PREFILL_QUANTUM` from the ternary in `src/server/server_15_trace_event.inc`) — and fails if any of the 307 is missing here.*

---

## 1. User-facing / Runtime Config

### System paths, binaries & templates

| Variable | Default | Effect | Source |
|---|---|---|---|
| `HOME` | OS env | Fallback root for `~/.p36`, `~/.cache/p36`, CLI/agent history, and Harmonic sidecar probe | `p36_cli.c`, `p36_web.c`, `agent_*`, `vk_05_*` |
| `PATH` | OS env | Browser binary lookup in web tool | `p36_web.c:994` |
| `TMPDIR` | `/tmp` | Scratch directory for agent watchdog and session temp files | `core_19_*:2015`, `agent_12_*:84` |
| `XDG_CACHE_HOME` | `~/.cache` | Base directory for persistent `VkPipelineCache` (`$XDG_CACHE_HOME/p36/pipeline_cache.bin`) | `vk_05_*:286` |
| `P36_AGENT_CACHE_DIR` | `~/.p36` | Overrides `p36-agent` cache/state directory | `agent_05_*:906` |
| `P36_CHAT_TEMPLATE` | model metadata | Overrides chat template string/mode when `--chat-template` is not set | `core_17_*:1032,1100`, `eval_03_*:15` |
| `P36_CHROME` | auto-detect | Browser executable path for `p36-agent` web tool | `p36_web.c:964` |
| `P36_SERVER` | sibling `p36-server` | Path to `p36-server` invoked by `compat/llama-server` | `p36_llama_server.c:198` |
| `P36_SHADER_DIR` | repo / exe root | Alternate root for compiled SPIR-V shaders (`$P36_SHADER_DIR/vulkan/<name>.spv`) | `vk_02_*:479` |
| `P36_THREADS` | online CPUs (cap `32`) | Host worker thread count when `--threads` is not passed | `core_00_*:1367`, `vk_01_*:341` |

### Power hint (`p36_power_hint.c`)

| Variable | Default | Effect | Source |
|---|---|---|---|
| `P36_POWER_HINT` | `auto` | BC-250 CPU power hint mode: `auto`, `off`/`0`, `listener`, or `sysfs` | `p36_power_hint.c:198` |
| `P36_POWER_HINT_PORT` | `47800` | UDP localhost port for `listener` mode | `p36_power_hint.c:206` |
| `P36_POWER_HINT_IDLE_S` | `60` | Seconds idle before `sysfs` restores the previous cpufreq governor | `p36_power_hint.c:212` |
| `P36_POWER_HINT_NAME` | `p36-<pid>` | Instance identifier sent in `ACTIVE`/`IDLE` UDP packets | `p36_power_hint.c:218` |

### Chunking, device, cache, BCQ & vision runtime

| Variable | Default | Effect | Source |
|---|---|---|---|
| `P36_CPU_PREFILL_CHUNK` | `16` | Default CPU backend prefill chunk size | `core_00_*:1374` |
| `P36_VK_PREFILL_CHUNK` | model-dependent | Overrides default Vulkan prefill chunk (`1024` Inkling-2 & Qwen4 BCQ, `512` Qwen4 GGUF & SSD streaming) | `core_00_*:1383,1431-1437` |
| `P36_VK_PREFILL_CHUNK_UNSAFE` | off | `=1` bypasses the GFX1013 prefill-chunk watchdog clamp (`1024` / `256`) | `core_00_*:1413` |
| `P36_VK_PIPELINE_CACHE` | off | `=1` loads and saves persistent Vulkan `VkPipelineCache` (`pipeline_cache.bin`) | `vk_05_*:304`, `vk_06_*:90` |
| `P36_VK_ACE` | on (if compute queue) | `=0` forces graphics queue instead of async compute engine (ACE) queue on BC-250 | `vk_05_*:745` |
| `P36_BCQ_ALLOW_MISSING_PLE` | off | `=1` allows loading a BCQ directory with missing/undersized `ple_ngram.bin` (warns; severe quality loss) | `p36_bcq_ple_check.h:33` |
| `P36_VISION_RESIDENT` | `auto` | Vision weight placement: `auto`, `0` (force GPU-streamed staged), `1` (force GPU-resident with fallback). With `--cuda`, `auto` is always staged (faster there) | `core_08_*:304` |
| `P36_MEM_GUARD_MIB` | `256` | Host `MemAvailable` floor in MiB below which `p36-server` rejects inference `POST` routes with HTTP `503` (`0` disables; `--mem-guard-mib` overrides) | `p36_memguard.h:158`, `p36_config.h:1203` |
| `P36_NVME_KV_RAM_MIB` | `0` (off) | Shared RAM SLRU pool budget in MiB for MFlashKV paged NVMe KV cache (Qwen4 Vulkan; `--nvme-kv-ram-mib` overrides) | `core_04_*:133`, `core_17_*:997`, `server_19_*:45` |
| `P36_NVME_KV_PATH` | auto temp file | Backing file path for spilled MFlashKV 4-token blocks (`--nvme-kv-path` overrides) | `core_17_*:1007` |
| `P36_NVME_KV_POLICY` | `slru` | MFlashKV eviction policy: `slru` (75% Protected / 25% Probation) or `lru` | `p36_mflashkv.c:816` |
| `P36_WEB_ALLOW_PRIVATE` | off | `=1` disables `p36-agent` `visit_page` SSRF blocking of private, loopback, and link-local/metadata addresses (local dev only) | `p36_web.c:1812` |

### Inkling-2-Mini KV cache & Adaptive-Harmonic sidecar

| Variable | Default | Effect | Source |
|---|---|---|---|
| `P36_INK_KV_Q4` | on (`Q4_1`) | `=0` disables default affine `Q4_1` KV cache on Inkling-2-Mini (selects `Q8` unless `F16` is set) | `core_04_*:48`, `vk_14_*:98` |
| `P36_INK_KV_Q8` | off | `=1` selects `Q8` KV cache on Inkling-2-Mini (`17 KiB/tok` + `85 MiB` SWA) | `core_04_*:47`, `vk_14_*:97` |
| `P36_INK_KV_F16` | off | `=1` selects `F16` KV cache on Inkling-2-Mini (`32 KiB/tok` + `160 MiB` SWA; overrides `Q8`/`Q4`) | `core_04_*:46`, `vk_14_*:96` |
| `INKLING2_HARMONIC_ENABLE` | off | `=1` enables Adaptive-Harmonic Orbit-2 loop controller (`T=6`) | `core_inkling2_01_*:284` |
| `INKLING2_HARMONIC_MODE` | `phase_latch` | Harmonic mode (`off`/`none`/`stock_t3`, `naive_t6`, `fixed_t6`, `phase_latch`, `adaptive`, `adaptive_bal`) | `core_inkling2_01_*:281` |
| `INKLING2_HARMONIC_SIDECAR` | auto-probe | Path or directory of `inkling2_harmonic_adapter.safetensors` | `core_inkling2_01_*:283` |
| `INKLING2_HARMONIC_SHARE_CACHE` | off | `=1` enables shared KV/state cache across Harmonic loop steps | `core_inkling2_01_*:320` |
| `INKLING2_HARMONIC_ADAPTIVE_PREFILL` | off | `=1` enables adaptive Harmonic gating during prefill | `core_inkling2_01_*:322` |
| `INKLING2_HARMONIC_TAU3` | JSON / `1.457849` | `tau3` threshold (`fast`, `bal`/`balanced`, `auto`, or float) | `core_inkling2_01_*:400` |
| `INKLING2_HARMONIC_LATCH_WARMUP` | JSON / `768` | Warmup tokens before phase latch engages | `core_inkling2_01_*:410` |
| `INKLING2_HARMONIC_EMA_ALPHA` | JSON / `0.08` | EMA smoothing factor for Harmonic phase latch | `core_inkling2_01_*:414` |
| `INKLING2_HARMONIC_HARD_LATCH_STEPS` | JSON / `2048` | Step cap for hard latch (`0` disables) | `core_inkling2_01_*:418` |

---

## 2. Performance & Kernel Tuning

### Qwen4 / MTP / PLE / Hyper-Connections / Session Batching

| Variable | Default | Effect | Source |
|---|---|---|---|
| `P36_FH_DISABLE` | off | `=1` disables BCQ FlashHead MTP draft kernel (`bcq_fh_*`) and falls back to bucketed/full `lm_head` | `core_15_03_*:189` |
| `P36_FH_TOPP` | `32` | FlashHead shortlist width (`1..64`) | `core_15_03_*:192` |
| `P36_MTP_HOT_HEAD` | on | `=0` disables hot-row-only drafting on bucketed BCQ `lm_head` | `core_15_03_*:222` |
| `P36_BCQ_VRAM_BLOCK_MIB` | off | Gives the first BCQ weight of 75-100% of this size a block of its own, so that it fits into the VRAM carve-out of an APU. Applies to every BCQ model that uses the BCQ arena, not only Qwen4 | `vk_16_bcq` |
| `P36_MTP_SCRIPT_HEAD` | on | `=0` disables per-session script filtering on bucketed BCQ `lm_head` | `core_15_03_*:317` |
| `P36_MTP_REFRESH` | on | `=0` skips MTP KV catch-up replay of accepted suffix tokens after partial accept/rewind | `core_15_05_*:382`, `core_19_*:137`, `core_qwen4_stage:477` |
| `P36_MTP_SPEC_DISABLE` | off | Any non-NULL value disables speculative/MTP decoding in CLI, bench, and server | `p36_cli.c:638,1267`, `p36_bench.c:631`, `server_16_*:821` |
| `P36_PLE_KICK` | on | `=0` disables flushing Vulkan commands before the Qwen4 CPU PLE gather | `core_15_03_*:433` |
| `P36_PLE_PREFETCH_MTP` | off | `=1` issues `madvise(..., MADV_WILLNEED)` on `ple_ngram.bin` rows for MTP draft/verify tokens | `core_15_02_*:831` |
| `P36_HC_COMBINE_NORM` | on | `=0` disables fused `qwen4_hc_combine_norm` shader | `core_15_02_*:744` |
| `P36_Q4_SESSION_BATCH` | on | `=0` disables Qwen4 multi-session native batched decode | `core_15_04_*:580` |
| `P36_Q4_BATCH_GGUF` | off | `=1` enables Qwen4 native batched decode on GGUF (default off for non-bitwise GDN/shared-FFN order) | `core_15_04_*:585` |
| `P36_QSA_DISABLE` | off | `=1` disables QSA sparse attention on Qwen4 (incompatible with SealKV and MFlashKV) | `core_12_*:583,804` |
| `P36_NVME_KV_NO_OVERLAP` | off | `=1` disables concurrent GPU Q/K/V + CPU SLRU/NVMe read overlap in MFlashKV | `core_15_02_*:529` |
| `P36_VK_SESSION_BATCH` | on | `=0` forces ordered single-session decode instead of native batched decode | `core_18_*:953` |

### Inkling-2-Mini Layout & Batching

| Variable | Default | Effect | Source |
|---|---|---|---|
| `P36_INK_SESSION_BATCH` | on | `=0` forces Inkling-2-Mini `--batched-session` onto ordered fallback | `core_inkling2_05_*:75` |
| `P36_INK_BATCH_VISION` | on | `=0` keeps Inkling-2-Mini vision sessions on ordered fallback | `core_inkling2_05_*:70` |
| `P36_INK_DOWN_SPLIT` | on | `=0` disables upload-time split layout for Inkling-2 `IQ4_NL` MoE down weights | `core_inkling2_02_*:210` |
| `P36_INK_GU_STEPMAJOR` | on | `=0` disables upload-time step-major layout for Inkling-2 `Q4_K`/`IQ3_XXS` MoE gate-up weights | `core_inkling2_02_*:224` |
| `P36_INK_Q8_NX` | on | `=0` disables dense `q8_0` nx multi-row path during Inkling batched decode | `core_inkling2_05_*:174,356` |

### Vision Kernels & Chunking

| Variable | Default | Effect | Source |
|---|---|---|---|
| `P36_VIS_ATTN_TILED` | on | `=0` disables tiled flash vision attention for `head_dim=72` (falls back to scalar/hd72) | `vk_07_*:601` |
| `P36_VIS_ATTN_F32` | off | `=1` uses `f32` K/V in LDS instead of `f16` for `vision_attention_tiled_hd72` | `vk_07_*:604` |
| `P36_VIS_ATTN_CHUNK_PAIRS` | `32M` | Query x key row budget per queue submit for tiled `hd72` vision attention | `vk_07_*:615,620` |
| `P36_VIS_ATTN_CHUNK` | rows | Explicit row chunk size for non-tiled `vision_attention_hd72` | `vk_07_*:650` |
| `P36_VIS_ONE_SUBMIT` | off | Any non-NULL value submits the entire ViT encoder in one Vulkan batch instead of per-block | `core_08_*:1309` |
| `P36_VISION_GELU_TANH` | on | `=0` switches Qwen-VL ViT MLP/merger GELU from tanh approximation to exact `erf` | `core_08_*:512` |

### Vulkan Attention, RoPE, Norms & Recurrent / GDN

| Variable | Default | Effect | Source |
|---|---|---|---|
| `P36_VK_ATTN_FUSED` | on | `=0` disables fused Vulkan attention (falls back to `attn_scores`/`attn_post`/`attn_reduce`) | `vk_02_*:13` |
| `P36_VK_ATTN_QTILE` | on | `=0` disables GQA-tiled prefill attention (`attn_prefill_qtile*`) | `vk_01_*:706` |
| `P36_VK_ATTN_QTILE2` | on | `=0` disables `attn_prefill_qtile2{_gqa6}` (falls back to `attn_prefill_qtile`) | `vk_02_*:2` |
| `P36_VK_ATTN_FA` | on | `=0` disables `attn_prefill_fa*` (falls back to `attn_prefill_qtile2`) | `vk_02_*:8` |
| `P36_VK_ATTN_FA_F16` | on | `=0` restores `f32`-staged flash-attention prefill/decode kernels | `vk_05_*:471` |
| `P36_VK_ATTN_DECODE_FA_F16` | follows `FA_F16` | `=0`/`=1` overrides `f16` vs `f32` LDS staging for `attn_decode_fa` alone | `vk_05_*:472` |
| `P36_VK_ATTN_DECODE_FA_MIN` | `4096` | Minimum KV length for `attn_decode_fa` (`=0` disables) | `vk_02_*:111` |
| `P36_VK_ATTN_SPLITK` | on | `=0` disables split-K decode attention (`attn_decode_split`) | `vk_02_*:54` |
| `P36_VK_ATTN_SPAN` | `512` | Split-K key span (`64..4096`, power of 2; non-bit-exact) | `vk_02_*:119`, `vk_12_*:44` |
| `P36_VK_ATTN_ROWS_DECODE` | on | `=0` sends 2..4-row micro-batches through prefill tile instead of decode kernels | `vk_12_*:118` |
| `P36_VK_GPU_ATTN_POST` | on | `=0` disables GPU `attn_post` kernel | `vk_01_*:685` |
| `P36_VK_GPU_KV_STORE` | on | `=0` disables GPU `kv_store` / `kv_store_quant` | `vk_11_*:494,518` |
| `P36_VK_GPU_ROPE` | on | `=0` runs non-MRoPE RoPE on host CPU | `core_15_01_*:691` |
| `P36_VK_NORM_ROPE` | on | `=0` splits fused `rms_norm_rope_qwen` into separate norm + RoPE | `core_15_01_*:723` |
| `P36_VK_NORM_ROPE_KV` | on | `=0` splits fused `rms_norm_rope_kv_qwen{_quant}` | `core_15_02_*:56`, `core_15_03_*:962` |
| `P36_VK_GPU_RMS` | on | `=0` disables GPU `rms_norm` | `vk_02_*:22` |
| `P36_VK_ADD_RMS` | on | `=0` disables fused `add_rms_norm` | `vk_02_*:26` |
| `P36_VK_GPU_RECURRENT` | on | `=0` disables GPU recurrent/GDN shaders | `vk_02_*:30` |
| `P36_VK_RECURRENT_CONV_DECODE` | on | `=0` disables fused `recur_conv_silu_decode` | `core_12_*:616` |
| `P36_VK_RECURRENT_STATE_F16` | model-dependent | `=0`/`=1` overrides `f16` vs `f32` GDN recurrent state storage | `core_12_*:621` |
| `P36_VK_RECURRENT_NORM_GATE` | on | `=0` splits fused `recur_norm_gate` | `vk_12_*:1100` |
| `P36_VK_RECURRENT_NORM_GATE_Q8` | on | `=0` disables fused `recur_norm_gate_q8_k` | `vk_12_*:1137` |
| `P36_VK_GDN_FRONT` | on | `=0` disables fused `gdn_front` (conv + alpha/beta + gates) | `vk_10_*:399` |
| `P36_VK_DELTA_FAST_PREFILL` | on | `=0` disables `delta_net_fast` prefill kernel | `vk_02_*:34` |
| `P36_VK_DELTA_COL_PREFILL` | off on BC-250 / `subgroup_clustered` GPUs | `=1`/`=0` overrides `delta_net_cols` column-tiled prefill (`delta_net_decode_reg_f16` default when `subgroup_clustered`) | `vk_02_*:42` |
| `P36_VK_COOPMAT` | on (when supported) | `=0` disables `VK_KHR_cooperative_matrix` (`16x16x16` F16→F32) BCQ prefill GEMM/MoE shaders | `vk_05_*:955` |
| `P36_CUDA_BACKEND` | off | `=1` selects the standalone native CUDA backend (same as `--cuda`, requires `WITH_CUDA=1`; skips Vulkan init completely) | `vk_01b_cuda.inc:25` |
| `P36_CUDA_DEVICE` | `0` | CUDA device index for the standalone `--cuda` backend on multi-GPU systems | `p36_cuda.cu:2421` |
| `P36_CUDA_PROF` | off | `=1` synchronizes and prints per-op-family standalone CUDA GPU timings at shutdown (disables CUDA Graphs) | `p36_cuda.cu:62` |
| `P36_CUDA_GRAPHS` | on | `=0` disables CUDA Graph capture/replay for decode and MTP-verify on standalone `--cuda` | `p36_cuda.cu` |
| `P36_VK_DELTA_DECODE` | on | `=0` disables `delta_net_decode*` | `vk_02_*:45` |
| `P36_VK_DELTA_REG` | on | `=0` disables register-tiled `delta_net_decode_reg` | `vk_02_*:50` |
| `P36_VK_DELTA_COLS` | `32` | Column count (`8`, `16`, `32`) matching compiled `delta_net_decode_reg*.spv` | `vk_11_*:377` |
| `P36_VK_DELTA_QKV` | on | `=0` splits `delta_qkv` into `delta_qk` + extract V | `core_15_02_*:662`, `core_15_04_*:344` |

### Vulkan MoE & Router

| Variable | Default | Effect | Source |
|---|---|---|---|
| `P36_VK_ROUTER_GPU` | on | `=0` runs `router_topk` on host CPU | `vk_12_*:634` |
| `P36_VK_MOE_FAST` | on | `=0` disables `moe_matvec_fast` | `vk_02_*:147` |
| `P36_VK_MOE_GATE_UP` | on | `=0` disables fused `moe_gate_up` | `vk_02_*:158` |
| `P36_VK_MOE_PAIR_DECODE` | on | `=0` disables fused f32 expert pair at decode (restores bit-exact q8 route) | `vk_00_*:851` |
| `P36_VK_MOE_DOWN_SUM_DECODE` | on | `=0` disables `moe_down_*_sum_decode` | `vk_01_*:699` |
| `P36_VK_MOE_GEMM` | on | `=0` disables register-tiled MoE prefill GEMMs | `vk_13_*:1749` |
| `P36_VK_MOE_GEMM_MIN` | `128` | Minimum token count to switch routed MoE to GEMM kernels | `vk_01_*:692` |
| `P36_VK_MOE_F32B` | on | `=0` disables fused f32-activation MoE path (forces q8 path) | `vk_13_*:1642` |
| `P36_VK_MOE_Q4K_F32B` | on | `=0` disables Q4_K f32-activation decode pair | `vk_13_*:1650` |
| `P36_VK_MOE_KQ_GEMM` | on | `=0` disables K-quant / IQ4_XS MoE prefill GEMMs | `vk_13_*:1480` |
| `P36_VK_MOE_KQ_F32B` | on | `=0` disables K-quant / IQ4_XS f32-activation MoE decode pair | `vk_13_*:1492` |
| `P36_VK_MOE_KQ_LANE16` | on | `=0` disables merged 32-bit weight loads on Q5_K routed decode | `vk_13_*:1360` |
| `P36_VK_MOE_GU_ROWS` | `4` | Rows per workgroup (`1` or `4`) for MoE decode gate/up | `vk_13_*:1374` |
| `P36_VK_MOE_DOWN_ROWS` | `4` | Rows per workgroup (`1` or `4`) for MoE decode down | `vk_13_*:1383` |
| `P36_VK_MOE_F32_ROWS` | on | `=0` disables f32-pair multi-row micro-batch verify path | `vk_13_*:1521,1556` |
| `P36_VK_MOE_ROWS_SHARE` | on | `=0` runs 2..4-row MTP verify one row at a time instead of shared-expert pass | `vk_13_*:1522` |
| `P36_VK_MOE_F32DEC_SPLIT` | on | `=0` disables split down-sum reduction on f32 MoE decode | `vk_13_*:1779` |
| `P36_VK_MOE_DOWN_IQ3XXS4` | on | `=0` disables 4-row `IQ3_XXS` down decode kernel | `vk_13_*:1421` |
| `P36_VK_MOE_ROUTE_TAIL_FUSE` | on | `=0` disables fusing `ffn_tail` into MoE down reduce | `vk_13_*:1427` |
| `P36_VK_MOE_APEX_IQ3XXS` | on | `=0` disables APEX `IQ3_XXS`+`IQ3_XXS` MoE kernels | `vk_13_*:1533` |
| `P36_VK_MOE_APEX_IQ3S` | on | `=0` disables `IQ3_S`+`IQ3_S` MoE kernels | `vk_13_*:1537` |
| `P36_VK_MOE_APEX_Q3K` | on | `=0` disables `Q3_K`+`Q3_K` MoE kernels | `vk_13_*:1540` |
| `P36_VK_MOE_APEX_IQ3XXS_Q3K` | on | `=0` disables `IQ3_XXS` gate/up + `Q3_K` down MoE kernels | `vk_13_*:1495` |
| `P36_VK_MOE_APEX_IQ3XXS_IQ3S` | on | `=0` disables `IQ3_XXS` gate/up + `IQ3_S` down MoE kernels | `vk_13_*:1548` |
| `P36_VK_MOE_APEX_IQ2S_IQ3XXS` | on | `=0` disables `IQ2_S` gate/up + `IQ3_XXS` down MoE kernels | `vk_13_*:1497` |
| `P36_VK_MOE_APEX_MIXED` | on | `=0` disables `IQ2_S`/`IQ2_XXS` gate/up + `IQ3_XXS` down MoE kernels | `vk_13_*:1499` |
| `P36_VK_MOE_APEX_MIXED_IQ2S` | on | `=0` disables `IQ2_S`/`IQ2_XXS` gate/up + `IQ2_S` down MoE kernels | `vk_13_*:1504` |
| `P36_VK_WAVE32_MOE_DOWN` | on | `=0` restores wave64 instead of wave32 on 32-lane `moe_down_*_sum_decode` | `vk_02_*:685` |
| `P36_VK_GPU_FFN_TAIL` | on | `=0` runs `ffn_tail` on host | `vk_02_*:139` |
| `P36_VK_GPU_SWIGLU` | on | `=0` runs `swiglu` on host | `vk_02_*:143` |
| `P36_VK_SWIGLU_Q8` | on | `=0` disables fused `swiglu_q8_k` | `vk_09_*:846` |
| `P36_VK_SHARED_FFN_DECODE` | on | `=0` disables fused `shared_gate_up_decode` + `shared_down_tail_decode` | `core_15_01_*:551` |

### Vulkan Dense / Q8 / K-Quant / IQ-Quant / F32 / BF16

| Variable | Default | Effect | Source |
|---|---|---|---|
| `P36_VK_Q8_0_GPU` | on | `=0` disables all GPU `q8_0` matmul kernels | `vk_02_*:167` |
| `P36_VK_Q8_0_F32B` | on | `=0` disables `matmul_q8_0_f32b*` kernels | `vk_02_*:197` |
| `P36_VK_Q8_0_GPU_QUANT` | on | `=0` disables GPU input quantization path for `matmul_q8_0` | `vk_08_*:469` |
| `P36_VK_Q8_GPU` | on | `=0` disables GPU `quantize_q8_k` for `n_tok > 8` | `vk_02_*:338` |
| `P36_VK_Q8_K_MOE_GPU` | on | `=0` disables GPU `quantize_q8_k` for `n_tok <= 8` | `vk_02_*:328,334` |
| `P36_VK_Q8_MM_F16` | on | `=0` disables packed-f16 `matmul_q8_0_mm_f16` prefill GEMM | `vk_08_*:69` |
| `P36_VK_Q8_MM_F16_OUT32` | on | `=0` disables `matmul_q8_0_mm_f16_out32` | `vk_08_*:73` |
| `P36_VK_Q8_NX` | off (on in micro-batch) | Any non-NULL value forces `matmul_q8_0_f32b_nx` for `n_tok 2..8` | `vk_08_*:455` |
| `P36_VK_Q8_NX_DECODE` | off | Any non-NULL value forces `matmul_q8_0_f32b_nx` at `n_tok == 1` | `vk_08_*:434` |
| `P36_VK_Q8_MM_DECODE` | off | Any non-NULL value forces `matmul_q8_0_mm` at `n_tok == 1` | `vk_08_*:439` |
| `P36_VK_Q8_PAIR` | on | `=0` disables fused `matmul_q8_0_f32b_pair` for recurrent QKV/gate and alpha/beta | `core_15_02_*:455` |
| `P36_VK_F32_FAST` | on | `=0` disables `matmul_f32_fast` | `vk_02_*:135` |
| `P36_VK_F32_FAST_T8` | on | `=0` disables 8-token `matmul_f32_fast_t8` | `vk_07_*:335` |
| `P36_VK_F32_FAST_WIDE` | off | `=1` enables 256-thread `matmul_f32_fast_w256` (non-bit-exact router reassociation) | `vk_07_*:759` |
| `P36_VK_BF16_T8` | on | `=0` disables 8-token `matmul_bf16_t8` | `vk_07_*:346` |
| `P36_VK_DENSE_KQUANT_DECODE` | on | `=0` disables specialized K-quant decode shaders (`dense_*_decode`) | `vk_09_*:135` |
| `P36_VK_DENSE_Q2K_DECODE` | on | `=0` disables `dense_q2k_decode` | `vk_09_*:169` |
| `P36_VK_DENSE_Q3K_DECODE` | on | `=0` disables `dense_q3k_decode` | `vk_09_*:166` |
| `P36_VK_DENSE_Q6K_DECODE` | on | `=0` disables `dense_q6k_decode` | `vk_09_*:171,585` |
| `P36_VK_DENSE_KQ_FAST` | off | `=1` enables fast decode variants for both `Q5_K` and `Q6_K` | `vk_09_*:172` |
| `P36_VK_DENSE_Q5K_FAST` | off | `=1` enables `dense_q5k_decode_fast*` | `vk_09_*:174` |
| `P36_VK_DENSE_Q6K_FAST` | off | `=1` enables `dense_q6k_decode_fast*` | `vk_09_*:176` |
| `P36_VK_DENSE_KQUANT_ROWS` | on | `=0` disables 2..4-row `dense_*_rows*` K-quant verify kernels | `vk_09_*:218,465,480` |
| `P36_VK_DENSE_KQUANT_MMQ` | on | `=0` disables `dense_kquant_mmq` / `dense_q{4,5,6}k_mmq` | `vk_09_*:264,466,481` |
| `P36_VK_DENSE_Q4K_MMQ` | on | `=0` disables `dense_q4k_mmq` | `vk_09_*:298` |
| `P36_VK_DENSE_Q5K_MMQ` | on | `=0` disables `dense_q5k_mmq` | `vk_09_*:301` |
| `P36_VK_DENSE_Q6K_MMQ` | on | `=0` disables `dense_q6k_mmq` | `vk_09_*:304,514` |
| `P36_VK_Q4K_DECODE_ROWS` | auto (`1`/`4`) | `=1` or `=4` overrides shape-based row packing for `dense_q4k_decode` | `vk_09_*:90` |
| `P36_VK_KQ_F16ACT` | off | `=1` uses packed `f16` activations instead of `Q8_K` for K-quant MMQ prefill | `vk_09_*:384` |
| `P36_VK_DECODE_F16ACT` | off | `=1` uses packed `f16` activations for 1-token K-quant decode (`dense_*_decode_f16act`) | `vk_09_*:604` |
| `P36_VK_DENSE_IQ3_FAST` | on | `=0` disables fast wave64 `dense_iq3_*` and `dense_iq4_xs*` kernels | `vk_02_*:154` |
| `P36_VK_DENSE_IQ3_PAIR` | on | `=0` disables `dense_iq3_xxs_mmq_pair` for shared gate/up | `core_15_01_*:368` |
| `P36_VK_DENSE_IQ3_NX` | on | `=0` disables 2..8-row `dense_iq3_xxs_decode_nx*` | `vk_13_*:742` |
| `P36_VK_DENSE_IQ3_NX2` | on | `=0` disables specialized 2-row `dense_iq3_xxs_decode_nx2` | `vk_13_*:768` |
| `P36_VK_DENSE_IQ3_NX3` | on | `=0` disables specialized 3-row `dense_iq3_xxs_decode_nx3` | `vk_13_*:770` |
| `P36_VK_DENSE_IQ3_NX4` | on | `=0` disables specialized 4-row `dense_iq3_xxs_decode_nx4` | `vk_13_*:772` |
| `P36_VK_DENSE_IQ4_ROWS` | on | `=0` disables 2..4-row `dense_iq4_xs_rows*` | `vk_13_*:613` |
| `P36_VK_DENSE_IQ1M_MMQ` | on | `=0` disables 128-tok `dense_extra_mmq` for `IQ1_M` prefill | `vk_13_*:360` |
| `P36_VK_IQ2S_EXTRA` | on | `=0` disables specialized `dense_extra_{decode,mmq}_iq2s` | `vk_13_*:434,565` |
| `P36_VK_IQ2_EXTRA` | on | `=0` disables specialized `dense_extra_decode_iq2{xxs,xs}` | `vk_13_*:436,438` |
| `P36_VK_IQ2S_PAIR` | on | `=0` disables `dense_extra_decode_iq2s_pair` | `vk_13_*:280` |
| `P36_VK_Q2_SMALL_MAX` | `16` | Max tokens for `Q2_0`/`PQ2_0` small-batch kernel (`0` disables, max `4096`) | `vk_01_*:660` |

### Accumulation Precision (`src/vulkan/p36_vk_acc.h`)

| Variable | Default | Effect | Source |
|---|---|---|---|
| `P36_VK_ACC_ALL` | `f16` | Global fallback accumulation mode (`f16` or `f32`) for all packed-f16 GEMM families below | `p36_vk_acc.h:60` |
| `P36_VK_ACC_Q6K` | `f16` | `f16`\|`f32` accumulation for `dense_q6k_mmq` | `p36_vk_acc.h:30,66` |
| `P36_VK_ACC_Q8MM` | `f16` | `f16`\|`f32`\|`block` accumulation for `matmul_q8_0_mm_f16` | `p36_vk_acc.h:31,66` |
| `P36_VK_ACC_MOE_GU` | `f16` | `f16`\|`f32` accumulation for `moe_gate_up_gemm*` | `p36_vk_acc.h:32,66` |
| `P36_VK_ACC_MOE_DOWN` | `f16` | `f16`\|`f32` accumulation for `moe_down_gemm*` | `p36_vk_acc.h:33,66` |
| `P36_VK_ACC_KQUANT` | `f16` | `f16`\|`f32` accumulation for `dense_kquant_mmq` | `p36_vk_acc.h:34,66` |
| `P36_VK_ACC_IQ3XXS` | `f16` | `f16`\|`f32` accumulation for `dense_iq3_xxs_mmq*` | `p36_vk_acc.h:35,66` |
| `P36_VK_ACC_IQ3S` | `f16` | `f16`\|`f32` accumulation for `dense_iq3_s_*mmq*` | `p36_vk_acc.h:36,66` |
| `P36_VK_ACC_IQ4XS` | `f16` | `f16`\|`f32` accumulation for `dense_iq4_xs_mmq` | `p36_vk_acc.h:37,66` |
| `P36_VK_ACC_EXTRA` | `f16` | `f16`\|`f32` accumulation for `dense_extra_mmq*` | `p36_vk_acc.h:38,66` |
| `P36_VK_ACC_Q8OUT32` | `f16` | `f16`\|`f32` accumulation for `matmul_q8_0_mm_f16_out32` | `p36_vk_acc.h:40,66` |
| `P36_VK_ACC_INK_GEMM` | `f16` | `f16`\|`f32` accumulation for `inkling2_f32_gemm` | `p36_vk_acc.h:41,66` |
| `P36_VK_ACC_INK_GATE` | `f16` | `f16`\|`f32` accumulation for `inkling2_control_gate` | `p36_vk_acc.h:42,66` |

### Sampling / GPU Logits Packing

| Variable | Default | Effect | Source |
|---|---|---|---|
| `P36_VK_ARGMAX` | on | `=0` disables GPU `top2` / `argmax_rows` | `vk_12_*:708,758` |
| `P36_VK_SPEC_PACK` | on | `=0` disables GPU `spec_logits_pack` | `vk_12_*:914` |
| `P36_VK_MINP_PACK` | on | `=0` disables GPU `logits_minp_pack` | `vk_12_*:974` |
| `P36_VK_TOPK8` | on | `=0` disables GPU `topk8` | `vk_12_*:1014` |
| `P36_VK_TOPK64` | on | `=0` disables GPU `topk64` | `vk_12_*:1060` |

### Memory, Arena, Prewarm & SSD Streaming Cache

| Variable | Default | Effect | Source |
|---|---|---|---|
| `P36_VK_PREWARM` | on | `=0` skips eager upload-time weight prewarming | `core_09_*:1057` |
| `P36_VK_PREPARE_DENSE` | on | `=0` skips pre-creating dense SPIR-V pipelines at model open | `vk_06_*:966` |
| `P36_VK_PLAN_ARENA` | on | `=0` disables packed weight arena planning | `vk_06_*:888` |
| `P36_VK_ARENA_TAIL_512` | off | `=1` forces 512 MiB fallback arena blocks instead of exact tail sizing | `vk_04_*:62` |
| `P36_VK_PRIVATE_LIMIT_MB` | `P36_VK_PRIVATE_LIMIT` | Overrides device-local scratch pool cap in MiB | `vk_03_*:96` |
| `P36_VK_DENSE_WEIGHT_CACHE_GIB` | unlimited | Caps dense model weight cache in GiB (`0` = unlimited) | `vk_03_*:638` |
| `P36_VK_DENSE_WEIGHT_PIN_GIB` | `cache - 2 GiB` | Caps pinned weight subset inside bounded dense cache | `vk_03_*:642` |
| `P36_VK_DENSE_WEIGHT_COPY_PARALLEL` | on | `=0` disables multi-threaded host-to-staging weight copies | `vk_04_*:223` |
| `P36_VK_STREAM_CACHE_INDEX` | on | `=0` disables O(1) `(layer, expert) -> slot` index in SSD streaming cache | `vk_04_*:371` |
| `P36_VK_STREAM_EVICT_PAST_LAYERS_FIRST` | auto | `=1`/`=0` overrides evicting already-visited prefill layers first | `vk_04_*:447` |
| `P36_VK_STREAM_PROTECT_SELECTED` | on | `=0` disables protecting active batch experts during SSD stream eviction | `vk_04_*:443` |
| `P36_VK_STREAM_READAHEAD` | off | Any non-NULL value skips `posix_fadvise(..., POSIX_FADV_RANDOM)` in SSD streaming | `vk_06_*:865` |
| `P36_VK_STREAMING_EXPERT_HOTLIST` | built-in list | Path to custom `layer expert hits` hotlist file for SSD streaming | `core_09_*:942` |
| `P36_VK_DISABLE_STREAMING_EXPERT_HOTLIST` | off | Any non-NULL value disables built-in default expert hotlist seeding/biasing | `core_09_*:943` |

---

## 3. Diagnostics / Profiling / Fault Injection

### Profiling & Timers

| Variable | Default | Effect | Source |
|---|---|---|---|
| `P36_VK_PROF` | off | Any non-NULL value enables op/dispatch summary report at exit | `vk_05_*:345,992` |
| `P36_VK_PROF_KERNEL` | off | Any non-NULL value enables per-shader Vulkan GPU timestamp profiling at exit (adds barriers) | `vk_05_*:345,975,992` |
| `P36_VK_PROF_OP` | off | Any non-NULL value enables per-op Vulkan dispatch counters/host timing at exit | `vk_05_*:345,992` |
| `P36_VK_PROF_PREFILL` | off | Any non-NULL value prints Vulkan prefill profile in `p36-bench` | `p36_bench.c:644` |
| `P36_VK_PROF_DECODE` | off | Any non-NULL value prints Vulkan decode profile in `p36-bench` / `core_17` | `p36_bench.c:677`, `core_17_*:1664` |
| `P36_VK_PROF_SHAPE` | off | Any non-NULL value splits dense/IQ op labels by `(type, in_dim, out_dim, n_tok)` | `vk_01_*:102` |
| `P36_VK_PROF_SKIP` | `0` | Skips first `N` dispatches from `P36_VK_PROF_KERNEL` timestamp queries | `vk_05_*:978` |
| `P36_VK_PROF_TIMELINE` | off | File path to write per-dispatch Vulkan timestamp timeline | `vk_01_*:254` |
| `P36_VK_PROF_WG_HIST` | off | Any non-NULL value prints workgroup-count bucket histogram per op at exit | `vk_01_*:171`, `vk_05_*:993`, `vk_06_*:68` |
| `P36_HOST_PROF` | off | Any non-NULL value logs per-token host forward/last_h/top2/read ms | `core_15_05_*:47` |
| `P36_MTP_STATS` | off | Any non-NULL value prints aggregate MTP acceptance summary at exit | `core_00_*:1332` |
| `P36_MTP_TIMING` | off | Any non-NULL value prints per-cycle MTP draft/snapshot/verify timing | `core_19_*:959,1147`, `p36_stage_qwen4.inc:466` |
| `P36_LOOKUP_TIME` | off | Any non-NULL value logs prompt-lookup verify & rewind timing | `core_15_05_*:224`, `core_19_*:1539,1547` |
| `P36_PAYLOAD_PROF` | off | Any non-NULL value logs disk KV payload save/load timing | `core_19_*:1693` |
| `P36_NVME_KV_STATS` | off | `=1` prints MFlashKV hit/miss, eviction, and NVMe read/write bandwidth stats on reset/teardown | `p36_mflashkv.c:916`, `core_12_*:445` |
| `P36_LOAD_PROF` | off | `=1` (opt-in) prints model load phase timing breakdown | opt-in |
| `P36_VISION_CACHE_MAX_MIB` | `192` | Reusable vision image-embedding cache budget in whole MiB (1..4096; invalid values fall back to 192). Counts the encoded image copy + fp32 embedding only | `server_10_*:344,392` |
| `P36_VISION_TIME` | off | Any non-NULL value logs ViT encoding phase breakdown | `core_08_*:1119,1431`, `server_10_*:550` |
| `P36_VK_MEMORY_REPORT` | off | Any non-NULL value prints Vulkan memory usage summary in `p36-bench` | `p36_bench.c:772` |
| `P36_VK_STREAMING_EXPERT_PROFILE` | off | Output path to dump SSD streaming expert frequency profile | `vk_01_*:22` |
| `P36_VK_STREAMING_EXPERT_HOTLIST_OUT` | off | Output path for SSD streaming hotlist (overrides `P36_VK_STREAMING_EXPERT_PROFILE`) | `vk_01_*:23` |

### Logging, Tracing & Dumps

| Variable | Default | Effect | Source |
|---|---|---|---|
| `P36_BENCH_TRACE` | off | Any non-NULL value prints `p36-bench` per-phase trace | `p36_bench.c:662` |
| `P36_BENCH_SPEC_TRACE` | off | Any non-NULL value prints `p36-bench` speculative trace | `p36_bench.c:683` |
| `P36_VK_SHADER_TRACE` | off | Any non-NULL value logs SPIR-V path and `vulkan_w32/` selection on pipeline build | `vk_02_*:468,729` |
| `P36_VK_SESSION_BATCH_LOG` | off | Any non-NULL value logs native vs ordered session batching per step | `core_18_*:1071,1086`, `core_inkling2_05_*:171` |
| `P36_SERVER_BATCH_LOG` | off | Any non-NULL value logs server decode batching activity | `server_15_*:888,983,1110` |
| `P36_MTP_SCRIPT_LOG` | off | Any non-NULL value logs Qwen4 bucketed MTP script mask transitions | `vk_16_bcq.inc:855` |
| `P36_VK_MOE_ROUTE_DEBUG` | off | Any non-NULL value logs why a layer fell off the fused f32 MoE path | `core_15_01_*:543` |
| `P36_VK_MOE_ACT_STATS` | off | `=1` prints MoE activation/tile statistics | `vk_13_*:2046` |
| `P36_VK_DBG_IQ3N` | off | Any non-NULL value logs `dense_iq3_*` nx vs mmq selection | `vk_13_*:709,764,801` |
| `P36_VK_Q8_CHECK` | off | Any non-NULL value prints `q8_0` multi-row diagnostic info | `core_15_03_*:768`, `vk_08_*:450` |
| `P36_DUMP_DENSE_TYPES` | off | Any non-NULL value logs tensor types per layer on dense models | `core_17_*:1185` |
| `P36_AGENT_DUMP_REQ` | off | File path to dump `p36-agent`'s last HTTP request JSON body | `agent_14_*:327` |
| `P36_LOGITS_DUMP` | off | Binary file path to dump raw float logits per step | `core_15_05_*:21` |
| `P36_EXPERT_PROFILE` | off | File path for the opt-in per-layer routed-expert histogram JSON dump (written on exit; `p36-server` also serves it on `GET /expert-profile`). Values `0`/`off`/`false`/`no` disable. See docs/expert-profiling.md | `p36_expertprof.c:72` |
| `P36_VK_DUMP_DIR` | `.` | Directory for `P36_VK_DUMP_*` / `P36_SEALKV_DUMP` binary dumps | `core_15_01_*:269` |
| `P36_VK_DUMP_LAYER` | unset | Layer index to dump intermediates (`P36_VK_DUMP_LAYER0` dumps layer 0) | `core_15_01_*:256` |
| `P36_VK_DUMP_LAYER0` | off | Any non-NULL value enables layer-0 tensor dumps | `core_15_01_*:259` |
| `P36_VK_DUMP_POS` | `0` | Position filter for layer tensor dumps | `core_15_01_*:257` |
| `P36_VK_DUMP_QKV` | off | Any non-NULL value dumps layer-0 recurrent `qkv` pre-conv tensors | `core_15_02_*:538` |
| `P36_VK_SWEEP_LAYERS` | off | Any non-NULL value dumps `LXX_hidden` and `LXX_ffn` across all layers at `P36_VK_SWEEP_POS` | `core_15_03_*:805` |
| `P36_VK_SWEEP_POS` | `0` | Token position `pos0` for `P36_VK_SWEEP_LAYERS` | `core_15_03_*:806` |
| `P36_SEALKV_DUMP` | off | Any non-NULL value dumps SealKV K/V cache tensors (`pos0==0` or `P36_SEALKV_DUMP_POS`) | `core_15_02_*:91,249` |
| `P36_SEALKV_DUMP_POS` | unset | Additional `pos0` at which `P36_SEALKV_DUMP` also dumps `q`, `qg`, `out` | `core_15_02_*:247` |

### Parity, Hazards, Barriers & Fault Injection

| Variable | Default | Effect | Source |
|---|---|---|---|
| `P36_VK_STRICT_PARITY` | off | Any non-NULL value forces strict parity routes (`f16` KV unless `STRICT_Q8_KV`, `q8` nx, no `q8_pair`, `f32` GDN state) | `core_01_*:45,53`, `core_12_*:623`, `core_15_02_*:456`, `vk_08_*:434,455` |
| `P36_VK_STRICT_Q8_KV` | off | Any non-NULL value keeps `q8_0`/`q4_0` KV defaults when `P36_VK_STRICT_PARITY` is set | `core_01_*:45,53` |
| `P36_CPU_MMQ_CONTRACT` | off | `=1` makes CPU reference emulate f16 dense MMQ activation contract for parity | `core_17_*:998` |
| `P36_VK_SERIAL_ATTN` | off | Any non-NULL value runs 2..4-row full-attention batches one row at a time | `core_15_03_*:577` |
| `P36_VK_SERIAL_QKV` | off | Any non-NULL value runs 2..4-row recurrent `qkv`/`z` one row at a time | `core_15_02_*:489` |
| `P36_VK_SERIAL_RECURRENT` | off | Any non-NULL value runs 2..4-row recurrent blocks one row at a time | `core_15_03_*:629` |
| `P36_REWIND_FULL` | off | Any non-NULL value disables cheap Vulkan frontier rewind and forces full resync | `core_19_*:1480,1533`, `core_qwen4_pool:2409` |
| `P36_VK_HAZARD_STATS` | off | Any non-NULL value prints barrier hazard counts (RAW/WAW/WAR) at exit | `vk_06_*:45` |
| `P36_VK_HAZARD_ROOT` | off | `=1` treats disjoint sub-range overlaps on the same root tensor as a RAW hazard | `vk_05_*:135` |
| `P36_VK_HAZARD_ROOT_LOG` | `0` | Logs up to `N` root-overlap / `weight_only` hazard events | `vk_05_*:134` |
| `P36_VK_BARRIER_ALWAYS` | off | `=1` inserts a Vulkan pipeline barrier before every dispatch | `vk_05_*:165` |
| `P36_VK_BARRIER_FULL` | off | `=1` adds transfer/host bits to every Vulkan compute barrier | `vk_01_*:503` |
| `P36_VK_BARRIER_OPS` | unset | Comma-separated op-name prefixes before which a barrier is forced | `vk_05_*:169` |
| `P36_VK_BARRIER_SRC` | off | `=1` keeps `VK_ACCESS_SHADER_WRITE_BIT` in barrier source access mask | `vk_01_*:509` |
| `P36_VK_SKIP_BARRIERS` | off | Any non-NULL value omits Vulkan compute barriers (unsafe, diagnostic only) | `vk_00_*:840` |
| `P36_VK_FAULT_INJECT_LOST` | `0` | Injects `VK_ERROR_DEVICE_LOST` on the `N`-th `vkQueueSubmit` call | `vk_05_*:347` |
| `P36_VISION_KEEP_CACHE` | off | `=1` keeps vision `mmproj` file pages in OS page cache instead of calling `MADV_DONTNEED` | `core_08_*:1767` |
| `P36_VISION_LAYER_STREAM` | on | `=0` disables async double-buffered layer streaming in staged Qwen3-VL/Qwen4-VL GPU vision (falls back to single-slot synchronous streaming) | `core_08_*:1240` |

---

## 4. Distributed (`p36-stage` / `--pool-connect` / `--qpool`)

### Inkling-2-Mini Pool & `p36-stage` Generic Worker

| Variable | Default | Effect | Source |
|---|---|---|---|
| `P36_POOL_ALERT_CMD` | unset | Shell command invoked on pool `DEGRADED`, `RECOVERED`, and exit events | `p36_stage.c:177`, `core_inkling2_pool:99` |
| `P36_POOL_SPARE_START_CMD` | unset | Shell command invoked once when the pool first tries the spare worker | `p36_stage.c:1485`, `core_inkling2_pool:164` |
| `P36_POOL_NO_PIPE` | off | Any non-NULL value disables pipelined prefill for small pool chunks | `core_inkling2_pool:833,835` |
| `P36_POOL_PROF` | off | Any non-NULL value prints pool coordinator phase timers | `core_inkling2_pool:633,712,828` |
| `P36_STAGE_PROF` | off | Any non-NULL value prints `p36-stage` worker phase timers | `p36_stage.c:387`, `core_inkling2_05_*:275` |
| `P36_STAGE_FAULT_AFTER` | `-1` (off) | Test fault injection: worker fails on its `(N+1)`-th `WORK` frame | `p36_stage.c:1715` |
| `P36_RING_SYNC_REPLY` | off | Any non-NULL value forces synchronous reply handling in Inkling ring mode | `p36_stage.c:949` |

### Qwen4 Pool (`--qpool`) & Stage Worker (`p36-stage`)

| Variable | Default | Effect | Source |
|---|---|---|---|
| `P36_QPOOL3_WINDOW` | `3` | Prefill steps under way on the experimental pool besides the one computed on the coordinator (`0..8`). Only with `make P36_EXPERIMENTAL_POOL=1` | `src/exp/pool/pool_chain.inc` |
| `P36_RPC_SPIN_US` | `50000` | Microseconds after the last frame in which a waiting board of the experimental pool does not sleep, up to two busy CPU cores (`0..100000`, `0` = always sleep). Only with `make P36_EXPERIMENTAL_POOL=1` | `src/exp/pool/pool_awake.inc` |
| `P36_QPOOL_BATCH` | on | `=0` disables decode batching in Qwen4 pool coordinator | `core_qwen4_pool:453` |
| `P36_QPOOL_BATCH_MAX` | `QS_MAX_BATCH` | Caps max rows per Qwen4 pool decode batch | `core_qwen4_pool:455` |
| `P36_QPOOL_BATCH_SPLIT` | `nw + 1` | Pipeline batch split factor across Qwen4 pool stages (`1..8`) | `core_qwen4_pool:458` |
| `P36_QPOOL_BATCH_COALESCE_US` | `12000` | Microseconds server waits to coalesce partial `--qpool` decode groups (`0..200000`) | `server_15_*:855` |
| `P36_QPOOL_BATCH_STATS_EVERY` | `64` | Period (steps) for printing Qwen4 pool batch statistics | `core_qwen4_pool:1741` |
| `P36_QPOOL_CKPT_MS` | `300000` | Deadline in ms for Qwen4 pool checkpoint RPCs | `core_qwen4_pool:451` |
| `P36_QPOOL_CTRL_MS` | `Q4P_DL_CTRL_MS` | Deadline in ms for Qwen4 pool control RPCs | `core_qwen4_pool:440` |
| `P36_QPOOL_DECODE_MS` | `Q4P_DL_DECODE_MS` | Deadline in ms for Qwen4 pool decode RPCs | `core_qwen4_pool:438` |
| `P36_QPOOL_PREFILL_MS` | `Q4P_DL_PREFILL_MS` | Deadline in ms for Qwen4 pool prefill RPCs | `core_qwen4_pool:439` |
| `P36_QPOOL_REPLY_TIMEOUT_MS` | `0` (per-op) | Global override deadline in ms for decode, prefill, and control RPCs | `core_qwen4_pool:437` |
| `P36_QPOOL_HOP_F16` | on (`!parity`) | `=0` forces FP32 boundary frames on `--qpool`; default auto-uses FP16 (`QS_F_HIDDEN_F16`) when workers report `QS_CAP_HIDDEN_F16` (refused with `--parity`) | `core_qwen4_pool.inc`, `server_18_*.inc` |
| `P36_QPOOL_MTP_LOAD_FORCE` | unset | Process-wide forced `POS:K[,...]` MTP-by-load schedule | `server_19_*:82` |
| `P36_QPOOL_MTP_LOAD_FORCE_FILE` | unset | Path to file re-read per request for forced MTP-by-load schedule | `server_15_*:654` |
| `P36_QPOOL_MTP_LOAD_LOG` | off | `=1` enables per-transition `mtp-load` console lines at default server verbosity | `server_16_*:924` |
| `P36_MTP_ADAPT` | off | `=1` enables adaptive per-request EMA MTP draft depth (single-board and `--qpool`); automatically off under `--parity`, `--quality`, `P36_VK_STRICT_PARITY`, or forced load schedules | `p36_mtp_load.h`, `server_16_*.inc`, `core_19_*.inc` |
| `P36_QPOOL_SECRET_FILE` | unset | Shared RPC auth secret file matching workers' `--auth-secret-file` | `core_qwen4_pool:467` |
| `P36_QPOOL_SNAP` | on | `=0` disables stage snapshots/rollbacks; `=legacy` selects legacy snapshot mode | `core_qwen4_pool:444` |
| `P36_QPOOL_WINDOW` | `2` | Qwen4 pool in-flight pipeline window (`0..8`) | `core_qwen4_pool:441` |
| `P36_QSTAGE_BATCH` | on | `=0` disables `QS_STEP_BATCH` capability on Qwen4 stage worker | `p36_stage_qwen4.inc:870` |
| `P36_QSTAGE_BATCH_MTP` | on | `=0` disables `QS_CAP_BATCH_MTP` capability on Qwen4 stage worker | `p36_stage_qwen4.inc:871` |
| `P36_QSTAGE_BATCH_STATS_EVERY` | `64` | Period (batches) for worker batch stats logging | `p36_stage_qwen4.inc:644` |
| `P36_QSTAGE_DUMP_DIR` | unset | Directory for Qwen4 stage worker boundary/state dumps | `p36_stage_qwen4.inc:116` |
| `P36_QSTAGE_NO_JSON` | off | `=1` omits `QS_CAP_JSON` capability (simulates older worker in gate tests) | `p36_stage_qwen4.inc:916` |
| `P36_QSTAGE_NO_POS3` | off | `=1` omits `QS_CAP_POS3` capability (simulates older worker without vision M-RoPE in tests) | `p36_stage_qwen4.inc:919` |
| `P36_QSTAGE_NO_HIDDEN_F16` | off | `=1` omits `QS_CAP_HIDDEN_F16` capability (forces coordinator to stay FP32; simulates older worker) | `p36_stage_qwen4.inc` |
| `P36_QSTAGE_RAM_KV_MIB` | `0` | Fallback MiB budget for worker in-RAM LRU checkpoint store (`--ram-kv-pool-mib` takes precedence) | `p36_stage_qwen4.inc` |
| `P36_QSTAGE_STATUS_EVERY_S` | `5` | Interval in seconds for periodic live activity summaries on Qwen4 stage worker (`0` disables) | `p36_stage_qwen4.inc` |
| `P36_SNAP_PROF` | off | `=1`/`=2` prints snapshot/rollback quiesce and latency breakdown | `core_qwen4_pool:447,1233,1426,1481`, `core_qwen4_stage_snap:202,229` |
| `P36_STAGE_TIMING` | off | `=1` synchronizes and prints per-stage forward wall time (`ms`) on each `q4s_forward` call | `core_qwen4_stage.inc:111` |
| `P36_TEST_FAIL_PARTIAL` | off | `=1` forces partial-accept replay path on every pooled MTP verify | `core_qwen4_stage:437` |
| `P36_SERVER_CONTINUOUS` | on (for `--qpool`) | Validated by `server_qpool_check` (`=0` refused under `--qpool`) | `server_18_*:582` |
| `P36_SERVER_CONT_FINAL` | `64` | Final prefill slice length in tokens before logits drain under `--qpool` (`0` = no split) | `server_15_*:273`, `server_23_*:977` |
| `P36_SERVER_CONT_INTERLEAVE` | on | `=0` disables interleaved prefill/decode slicing under `--qpool` | `server_15_*:288`, `server_23_*:1012` |
| `P36_SERVER_CONT_PREFILL_CHUNK` | `1024` | Prefill slice chunk size under interleaved `--qpool` | `server_15_*:290` |

---

## 5. Test / Internal

| Variable | Default | Effect | Source |
|---|---|---|---|
| `LINENOISE_ASSUME_TTY` | off | Any non-NULL value forces linenoise interactive editing even when stdin is not a TTY | `agent_17_*:540,575` |
| `P36_INK_BATCH_SPLIT` | off | `=1` mirrors one live row across the batch for bitwise row-independence testing (`p36_test`) | `core_inkling2_05_*:169` |
| `P36_SERVER_DECODE_COALESCE_US` | `2000` | Microseconds server decode worker coalesces pending decode slots (`0..100000`) | `server_15_*:757` |
| `P36_SERVER_PREFILL_QUANTUM` | `2048` | Prefill quantum in tokens when no generation is active | `server_15_*:343` |
| `P36_SERVER_MIXED_PREFILL_QUANTUM` | `128` | Prefill quantum in tokens while decode generations are active | `server_15_*:343` |
| `P36_CLOVER_BLOCK` | `8` | Clover-35B-A3B (`clover_moe`) experimental block-diffusion draft size (`2..16`) | `core_19_*:927,1602` |
| `P36_CLOVER_DISABLE` | off | Any non-NULL value disables Clover block-diffusion preview drafting | `core_19_*:949` |
| `P36_VK_CLOVER_CORESET` | on | `=0` disables `clover_router_topk` coreset kernel | `vk_12_*:687` |
| `P36_VK_UPSTREAM_VERIFY` | off | Temporary A/B gate (`=1`) for 2..8-row `*_verify.spv` kernels | `vk_01_*:676` |
| `P36_VK_FUSED_HAD` | off | Opt-in experimental fused Hadamard epilogue (measured slower on BC-250) | `core_15_01_*:208` |
| `P36_VK_WAVE32_CLEAN` | off | `=1` forces wave32 on `p36_vk_clean_scan_wave32` kernels for A/B testing | `vk_02_*:667` |
| `P36_VK_MOE_RR_OLD` | off | `=1` restores old round-robin MoE tile builder | `vk_13_*:1350` |

---

## 6. Shadowed / Fallback Switches

Every `getenv()` call in `src/` feeds a variable or branch, so there are no
completely unreferenced variables. The following switches gate secondary
fallback or legacy benchmark paths (their duplicate unreachable peer
`P36_VK_SKIP_HADAMARD` line 192 check has been pruned):

| Variable | Status | Verification note | Source |
|---|---|---|---|
| `P36_VK_MMQ` | **Shadowed legacy path** | Checked at `vk_09_*:317` *after* the `P36_VK_DENSE_KQUANT_MMQ` branch (`vk_09_*:264`, default on, returns unconditionally). Reachable when `P36_VK_DENSE_KQUANT_MMQ=0` or `have_f16`/`subgroup_size_control` is false. | `vk_01_*:646`, `vk_09_*:317` |
| `P36_VK_MMQ_FAST` | **Shadowed legacy path** | Only called inside `p36_vk_matmul_kquant_mmq_unlocked` (`vk_09_*:60`), which is itself reached via `P36_VK_MMQ`. | `vk_01_*:651`, `vk_09_*:60` |
| `P36_VK_ROUTER_FAST_PREFILL` | **Shadowed host-fallback switch** | Only consulted in the CPU fallback of `p36_gpu_router_topk_tensor` (`vk_12_*:661`) when `!p36_gpu_quality && n_tok >= 32`. Reachable with `P36_VK_ROUTER_GPU=0` (or if GPU routing fails) and `--quality` off. | `vk_02_*:162`, `vk_12_*:661` |
