# BCQ — a BC-250-native weight format for Qwen4-35B-A3B

**Status:** P0–P8 complete (2026-12-07, `tests/bcq_bench/RESULTS.md`, model card at `/home/server/bcq-models/qwen4-35b-bcq-short-v3/README.md`).
- v3 pipeline (`bcq/recipes/qwen4_moe.json`: `q8r` attn/shared/HC/router, `q6r` GDN, WHT-32 on BOTH `gate_up` and `down`, adaptive per-expert GPTQ damping, P2-weighted normalized P3 allocation) runs P4 in **~23 min** on the local RTX 3080.
- `allocshort_v2-v3` (`2.67 bpw` experts, ~11.97 GiB GPU weights + 10.13 GiB host-mmap `ple_ngram.bin` → fits **192K ctx** with default Q8/Q4 KV on BC-250): **non-chat KLD 0.118** (reasoning `0.055`, docs `0.066`, code `0.075`, top1 `0.892`).
- `alloc500k_v2-v3` + P5 polish (`2.27 bpw` experts, ~10.2 GiB weights → full **500K ctx**): **non-chat KLD 0.176** (code `0.097`, reasoning `0.107`, docs `0.111`, top1 `0.867`; 40/40 polish layers kept).
- **P6 PASS:** `gguf-tools/bcq_pack.py` packed `short_v3` in 90 s (`11.978 GiB` resident); `tests/bcq_decode.py` verified bit-exact XCOAL decode (`max_abs_diff ≤ 5.96e-7` across all 40 layers + 2,048 experts) and single-layer forward parity at pos 0 & 1 (`rel_err ≤ 2.0e-7` on L0 GDN & L3 IndexedAttn).
- **P7 PASS:** Production `p36` Vulkan runtime (`vk_16_bcq.inc`, `core_bcq.inc`, 2D LDS `f16vec2` GEMMs, GPU-side expert-grouped MoE prefill, fused HC/MoE-tail decode, 1-row-per-WG small-N `q8r`, packed-FP16 `0x64006400` + 2-way pipelined `q6r`/`q8r`, and **Qwen4 QSA sparse attention** with pooled Q8 indexer keys, parallel radix top-512, GQA-8 shared-KV prefill, and 8-span decode). Short-ctx decode jumped `63.9 -> 95.3 t/s` (peak `103.0 t/s`), prefill `186 -> 751 t/s`.
- **P8 PASS (head-to-head vs `Qwen4-35B-A3B-VAL-APEX-NanoPlus-V3` on NVMe, BC-250):**
  - **WikiText-2 PPL (`-c 512`, 10,200 tok):** BCQ **`6.9547 ± 0.1854`** vs NanoPlus V3 `7.4121 ± 0.1976` (**-0.457 PPL / -6.2%**, top-1 target acc `57.52%` vs `56.61%`, BCQ wins per-token NLL on `57.2%` of tokens).
  - **`p36-eval --suite hard-smoke` (`--temp 0`, 4K cap):** BCQ **`7/12` passed** (5/6 MMLU-Pro, 2/2 Juliet, 5m) vs NanoPlus V3 `5/12` passed (3/6 MMLU-Pro, 2/2 Juliet, 7m).
  - **Speed (NVMe `p36-bench`):** 2K `674.4 / 93.4 t/s` vs `627.9 / 87.6 t/s` (**+6.7% dec**); 8K `646.8 / 95.3 t/s` vs `679.5 / 85.5 t/s` (**+11.4% dec**); 32K QSA `586.5 / 78.6 t/s` vs `594.2 / 79.4 t/s`.
  - **Long-Context QSA:** **41K needle PASS** (`630.9 t/s` pref, `85.4 t/s` dec); **123K needle PASS** (`560.6 t/s` pref, `71.5 t/s` dec, `13.55 GiB` UMA, 0 OOM); **192K allocation PASS** (`-c 196608`, `14.13 GiB` UMA, `88.8 t/s`, 0 OOM). Next: **P9 (Qwen4 BCQ MTP)**.
- **P9 PASS (opt-in, short & long context):** BCQ MTP (`mtp.safetensors`) + BCQ-native FlashHead draft head + split-K QSA verify + kv-only MTP fill + device-side `tensor_zero`. `--mtp-draft 5 --mtp-margin 1.0` decodes **142.7 / 134.8 t/s** short-ctx (code / prose, +45% / +34% vs 98.1 / 100.4 base) and **117.2 t/s** at 24K needle (**+28.2%** vs 91.5 base, **+47.2%** vs pre-split-K 79.6; 7/7 PASS). 4K MTP prefill GPU overhead is +2.2% (+125 ms; wall -4.6% at 4K, -7.8% at 24K). Non-MTP logits bit-identical; GGUF Sage-A1.5, Axion-35B & Ekbasis-27B bit-identical. Open: pre-existing QSA top-k nondeterminism above 2K (`qsa_topk.comp` atomic compaction). Details `tests/bcq_bench/RESULTS.md` P9.

- **2026-12-09 cal4:** v4b-cal4a 0.0557 / v4a-cal4a 0.0674 eval6 assistant KL (from 0.0621 / 0.0731); v4a
  is the daily-driver size (64K interactive ctx); ledger, rejected cal4c and the measured next steps in **§9**;
  the v5-native plan (target UMA budget, phases, acceptance gates) in **§10**.

BCQ is a new container + codec set, in the spirit of LAMQ (LookAtMyQuant) but
designed around the BC-250 (RADV GFX1013, 40 CUs) instead of Apple/CUDA. It is
not a GGUF and not a GGUF type mix.

## 1. Targets

| | 500K build | short-context build |
|---|---|---|
| Max context | 500K | ~32K |
| Resident weights | ~10.2 GiB | ~11.7 GiB |
| Routed experts avg | ~2.37 bpw | ~2.79 bpw |
| Quality (KLD vs BF16, top-64, 0-16K) | ≤ 0.07 | ≤ 0.05 |
| Decode, short ctx | ≥ 100 t/s (120+ after dispatch cuts) | same |
| Decode @500K | ≥ 70 t/s (80-95 if QSA churn is low) | n/a |
| Prefill ≤ 8K | 800-900 t/s (depends on sustained 40-CU clock) | same |

Reference points: LAMQ 11.4 GB = KLD 0.092, LAMQ 14.7 GB = 0.050, LAMQ 19.1 GB =
0.021. p36 + NanoPlus GGUF today: 86 t/s decode, ~630 t/s prefill.
"~100% precision" (KLD ~0.02) does not fit resident in 14.84 GiB; flash
streaming cannot make up the gap on this board (see §2).

Both builds come out of the same pipeline with a different byte budget (§6
P3). Building both is cheap once the pipeline exists: only P3 and P4 rerun.

## 2. Settled facts (do not re-litigate)

| Fact | Evidence |
|---|---|
| No int8 dot product, no cooperative matrix; packed FP16 + `v_fma_mix_f32` is the fast path | vulkaninfo 2026-12-06; `vulkan/inkling2_attn_decode.comp:28-33` already ships the `0x64006400` Q4_1 unpack and `v_fma_mix_f32` |
| 40 CUs, 2000 MHz burst; P0.5 at 40 CU: decode holds 1.9-2.0 GHz, sustained prefill falls to ~1.6 GHz after ~2 min (thermal, 85 C edge) | `RADV_DEBUG=info`; `tests/bcq_bench/RESULTS.md` P0.5 |
| DRAM 437.5 GB/s seq, 53.6 GB/s random | memory `bc250-measured-bandwidth` |
| NVMe link is PCIe Gen2 x2, pread ceiling ~0.8 GB/s | sysfs `current_link_speed`; LAMQ commit `82ceca5` |
| Every weight a token touches must be resident; no per-token expert streaming | the two lines above |
| LAMQ trellis GEMVs sit at ~94 GB/s because they are short of memory-level parallelism, not because of the LUT method | lamq-opt PLAN E27/E28 |
| Decode's fixed gap is dispatch count (1428 dispatches/token); a fused kernel that cut GPU time still slowed decode | `.worktrees/qwen4-lamq/ROADMAP.md:110` |
| QSA indexer budget = 2048 **tokens** = 512 pooled blocks of 4 | llama.cpp `models/qwen4exp.cpp:76` |
| Decode scores only pooled keys; raw indexer keys are needed only until their 4-token block completes | `qwen4exp.cpp:811-879` (`build_qsa_sel`) |
| Qwen4 RMSNorm is `x*(1+w)`; HF stores raw `w`; GDN value head j reads key head j/rep | memory `lamq-container-convention` |

## 3. Memory budget

MemTotal 14.84 GiB. OS + server + scratch ~1.5 GiB (headless helps).

| Item | 500K build | short build |
|---|---|---|
| Main KV, Q4_1 (10 layers × K,V × 2 heads × 256 ≈ 6.4 KB/token) | ~3.0 GiB | ~0.2 GiB |
| QSA pooled keys, Q8 (+3-token raw tail) | ~0.16 GiB | ~0.01 GiB |
| Trunk (~1.73B params: GDN/attn/HC/shared/router) @ ~4.5 bpw, HC/router higher | ~0.95 GiB | ~0.95 GiB |
| Frequency-bucketed LM head | ~0.18 GiB | ~0.18 GiB |
| Norms, indexer, steering, small tensors | ~0.12 GiB | ~0.12 GiB |
| **Routed experts (32.21B params)** | **~8.95 GiB (2.37 bpw)** | **~10.45 GiB (2.79 bpw)** |
| `token_embd`, PLE n-gram table | host mmap / NVMe, not counted | same |

KV stays resident by default. NVMe KV spill is decode-only and only if P0
measures low selection churn; it is never used during prefill unless the
per-chunk selection union is measured to be small (§6 P0.4).

## 4. Format design

### 4.1 Codecs (all decode straight into `f16vec2` for `v_pk_fma_f16`, FP32 accumulate)

| id | Use | bpw (incl. scales) | Decode |
|---|---|---|---|
| `q8r` | router, HC if sensitive | 8.5 | bytes → f16 |
| `q6r` | sensitive trunk (decided by sensitivity scan) | ~6.5 | shift/mask + magic bias |
| `q4h` | trunk, hot experts | 4.25 (g128, f16 scale+min) | `(w & 0x000f000f) \| 0x64006400`, sub 1024, fma |
| `nf4b` | **chosen over `q4h` in P0.3** (-20% error, -5% speed) | 4.125 | 16-entry f16 table in one VGPR, one shuffle per weight |
| `pv25` | warm experts | 2.625 | 2D pair-VQ: 32-entry `f16vec2` codebook across wave32 lanes, one `ds_bpermute_b32` → 2 weights |
| `pv2` | cold experts | 2.125 | same, 16-entry codebook |
| ~~`e8g`~~ | dropped in P0.2 | ~2.06-2.56 | IQ2-style 8D grid ran at 40% / 15% of peak |

`pv*` vs `e8g` is decided in P0 on both bandwidth and quantization error, not
assumed. No bit-planes, no LDS LUT in the inner loop.

### 4.2 Rotation

Random-sign Walsh-Hadamard along K, applied to the weights offline and to the
activation inside the GEMV in registers (wave32 `subgroupShuffleXor`, no
dispatch, no LDS, no barrier). **Updated in P4 v3:** WHT-32 is applied to trunk (`q6r` GDN),
`gate_up`, **and `down`** (P0.3's diagonal imatrix RTN rejected `down` rotation, but held-out
GPTQ sweeps on L0 and L3 proved WHT-32 cuts `down` output MSE by 15–62% across all codecs
and lets all experts share the fixed Gaussian codebook). Per-tensor sign seed stored in metadata.

### 4.3 Layout

- One workgroup = one expert's rows → codec is uniform per WG, no divergence.
- Each layer's experts sorted hot → cold; router rows permuted to match.
  A per-expert `{codec, offset}` table lives on the device: router top-8 →
  dispatch with no host round trip.
- gate+up rows interleaved in one tensor (same input): one dispatch, SwiGLU in
  the epilogue. Down: one WG sums all 8 experts for its output rows.
- Tensors stored in GPU tile order, 64 KiB aligned: load = mmap + one upload,
  no repack.
- Loads are 128-bit per lane with ≥2 outstanding per lane (the E28 lesson).

### 4.4 Container

safetensors files (reuse the parser and Python tooling) plus `bcq.json`:

```
bcq.json                     format version, model config, budget, codec table, per-tensor {codec, group, seed, file, offset}
trunk.safetensors           trunk + head + norms + indexer + router (U8 blobs in tile layout)
experts_LL.safetensors      per layer: packed expert blob + expert table
ple_ngram.bin / embd        host-only tables (keep at Q8/BF16: costs disk, not RAM)
tokenizer.json, chat_template.jinja, config.json
```

## 5. What is needed

| Need | Detail | Status |
|---|---|---|
| Source weights | `Qwen/Qwen4-35B-A3B` BF16 safetensors, 113.6 GB in 33 shards (incl. n-gram table, vision) | download to `/mnt/external/bcq/src`; shards 13/32/33 (layers 3-4 + trunk) already there (HDD has 400 GB free) |
| Local disk | NVMe has **18 GB free**: final BCQ (~12 GB) + scratch need ~30 GB | free space on `/` before P8 |
| GPU | **RTX 3080 10 GB + 32 GB RAM on the pc (owner decision 2026-12-07)**, layer-major per §5.1 | decided |
| GPU budget (rough) | `--fast`: stats pass ~0.5-1 h, GPTQ pass ~1.5-3 h; polish ~0.5-1 h; overnight `--distill` only if gated in | estimate; refine after the first P1 run |
| Calibration corpus | 128K-256K tokens (`--fast`; more only for `--distill`): chat, agent/tool, code, multilingual, long docs; reuse `gguf-tools/imatrix/dataset` + EVAL_DATA sources | assemble |
| Eval corpus | ~32 × 1K tokens (short-bench rule) + 128K/500K needle; held out from calibration | assemble |
| Python | numpy + safetensors on the BC-250; torch + CUDA on the pc | check on the pc |
| p36 work | BCQ loader, codec kernels, fused MoE dispatch, QSA sparse attention, dispatch reduction | §6 P7 |

### 5.1 Running P1-P5 on the local RTX 3080 (10 GB) + 32 GB RAM

Possible for everything except a full end-to-end KL stage, by processing the
model **layer-major** (all calibration tokens through layer L, then L+1), with
one BF16 layer (~1.7 GB) on the GPU at a time, read from mmap'd safetensors.

| Step | Fits? | How |
|---|---|---|
| Teacher top-64 refs (eval, ~32K tokens) | yes | layer-major pass; head applied in chunks, keep top-64 only |
| Stats pass (P1) | yes | 128K-256K tokens in sequences ≤ 2048 (QSA is dense there, so attention is exact); 4 HC streams × 2048 f16 = 16 KB/token → 2-4 GiB per layer boundary in RAM |
| Sensitivity recipe (P2) | yes, slow, once per architecture | per class, layer-major KLD on an eval subset |
| GPTQ pass (P4) | yes | ~10240 experts × 1 codec; Hessians built per layer (per-expert gate/up 2048² f32 = 16 MiB, in expert batches) and dropped |
| Polish / blockwise distillation (P5) | yes | per layer: student layer + stored teacher in/out; teacher and student streams kept in lockstep |
| End-to-end KL | no (student ~11 GB > 10 GB VRAM) | skip, or rent an 80 GB GPU for ~5-10 h only if blockwise misses the KLD gate |

Notes: cold experts see few routed tokens (1M tokens → ~32K average, a few
hundred for the coldest), so blend their Hessian with the layer-level one
(dampening). Checkpoint after every layer: the pc's NVIDIA driver has a known
freeze (env.pc.nvidia notes), and a lost run must cost one layer, not a day.

## 6. Step by step

Each phase ends at a gate. Commit each kept step with its evidence (AGENT.md).

### P0 — microbench + measurements on the BC-250 (decides the codec, ~2-3 days)

Status 2026-12-06 (details in `tests/bcq_bench/RESULTS.md`):
- P0.1 PASS: top 20% of experts take 61% of selections.
- P0.2 PASS with the coalesced-x layout (XCOAL): `q4s` 85%, `pv2` 78% (1283 Gw/s),
  `u2` 73%, `pv25` 76%, `n2` 58% of 437.5 GB/s at true bpw; IQ2 kernels in p36 today
  run ~40% / ~15%. The packer must emit the XCOAL k order. `e8g` dropped (the IQ2
  path measured above).
- P0.3 done: `nf4b` over `q4s`, `pv2` over `u2`/`n2`, one pv2 codebook per tensor,
  WHT-32 on trunk/gate_up and none on down; `pv25` sits on the pv2-nf4b log chord.

0.1 Routing skew: run p36 qwen4exp (NanoPlus) with the expert profiler
(`P36_VK_STREAMING_EXPERT_PROFILE`, add weight accumulation, see
`roadmap/moe-expert-pruning.md`) over ~200K tokens of the calibration mix.
Output: per-(layer, expert) selection count + routing-weight mass.
**Gate:** top 20% of experts carry ≥ 35% of routing mass, or the tiering
in §4.1 is pointless and the budget goes uniform.

0.2 One parameterised GEMV shader (`vulkan/bcq_gemv.comp`) for `q4h`, `nf4b`,
`pv25`, `pv2`, plus the existing IQ2_S/IQ2_XXS kernels, at shapes 1024×2048
(gate+up), 2048×512 (down), 8192×2048 (trunk). 128-bit loads, ≥2 in flight
per lane. Report GB/s vs 437.5.
**Gate:** `q4h` ≥ 70%, best 2-bit tier ≥ 60%. Otherwise redesign before P1.

0.3 Rotation block size: on real Qwen4 expert/trunk weights (dequantised from
the BF16 shards, numpy), quantise with each codec after block-32, block-256 and
full WHT. Report weighted MSE (imatrix-weighted). Also time block-32 in-register
WHT inside the GEMV.
**Gate:** pick the smallest block within 5% MSE of full width.

0.4 QSA behaviour at 128K (needs a minimal QSA path or llama.cpp instrumentation):
per-decode-token selection churn (new blocks per step per layer) and per-512-chunk
selection union during prefill.
Decides: KV spill for decode yes/no; for prefill almost certainly no.
**Result (16K/32K):** 31% of the 512-block selection changes per decode token; a
prefill chunk touches 30-50% of the context. No KV spill: KV stays fully resident.

0.5 Sustained clock at 40 CUs: 2-min p36-bench while logging `freq1_input`,
temperature, power. Sets the prefill ceiling; decides whether cooling work pays.

**Requirement (owner, 2026-12-07): quantizing must be cheap.** A fine-tune of a supported
base, or a new model, must go through the pipeline in hours on the RTX 3080, not days.
So the default path is `--fast`: two layer-major passes, one GPTQ per matrix on its chosen
codec, no stored Hessians, and distillation only if the measured KLD asks for it. The
quantizer is model-agnostic: it walks the HF model's layers from `AutoConfig` and
quantizes `nn.Linear` / fused-expert parameters picked by name patterns from a per-
architecture recipe file. Qwen4 specifics (HC streams, GDN, QSA, PLE) stay inside HF's
modeling code. Budget for one Qwen4 run: ~2-4 h, then optional polish.

### P1 — reference + statistics pass (pc, layer-major, `bcq-quant stats`)

1. Weights on the pc's NVMe (`hf download Qwen/Qwen4-35B-A3B`, all 33 shards:
   vision shares shards with the LLM layers).
2. One BF16 teacher pass, layer-major, with one layer on the GPU at a time:
   - eval set (~32 × 1K tokens): store top-64 logprobs per position (`ref_top64.npz`),
     the KLD reference for every later step;
   - calibration set (**128K-256K tokens**, sequences ≤ 2048, mixed chat / agent+tool /
     code / reasoning / multilingual / long docs; the allocation follows its routing mass): per layer,
     per-expert routing mass, and per input space the diagonal energy
     `E[x²]` plus `||W||²_diag(E[x²])` per matrix. That is all the allocator needs. Size:
     kilobytes per layer.
   Teacher activations are kept for one layer boundary only (128K × 4 HC × 2048 × 2 B
   ≈ 2 GiB, in RAM). Checkpoint after every layer.

### P2 — sensitivity recipe (once per base architecture, `bcq-quant sense`)

3. For each tensor class (HC down/up, GDN qkv/z/out, attn q/k/v/o, shared expert,
   router, head, expert gate/up/down), quantize only that class to its low codec and
   measure KLD vs `ref_top64` on a short eval subset. Output: `recipe/<arch>.json`,
   with each class's codec floor and KLD per byte. **Fine-tunes of the same base reuse
   it and skip P2.** A new architecture without a recipe starts from the defaults
   (trunk nf4b, router/head q8r) and can run P2 later.

### P3 — allocation (CPU, seconds, `bcq-quant alloc`)

4. Estimated error of expert e under codec c: `mass_e × ||W_e||²_H × r_c`, where r_c
   is the codec's relative error measured in P0.3 (pv2 1.04e-1, pv25 5.4e-2, nf4b
   7.8e-3 on rotated weights; down unrotated: 9.8e-2 / 5.1e-2 / 6.8e-3). P0.3
   showed these ratios hold across experts within ~5%, so the allocator does not need
   a GPTQ per candidate codec. Greedy knapsack over (expert, projection) upgrades by
   error reduction per byte until the budget (§3) is met. Trunk floors come from the
   recipe. Output `allocation.json`.

### P4 — GPTQ pass (pc, layer-major, `bcq-quant gptq`)

5. Second layer-major pass, fed the **quantized** output of layer L-1 (sequential GPTQ,
   default; `--teacher-inputs` to compare), so later layers absorb earlier error. Per layer: build the Hessians
   in GPU/RAM from the calibration activations, apply WHT-32 (seeded) to trunk and
   gate_up, keep down unrotated, run GPTQ **once per matrix on its allocated codec**,
   write the packed result, discard the Hessians. Cold experts with few routed tokens
   blend their Hessian with the layer-level one (dampening).
   Codebooks: rotated pv2/pv25 start from a fixed Gaussian-optimal 2D codebook (rotated
   weights are Gaussian, per P0.3). Down's per-tensor codebook is a k-means fit taking
   seconds. nf4b starts at NF4.
6. Measure KLD vs `ref_top64` right away (layer-major student forward on the eval set).

### P5 — polish / distillation (optional, gated on step 6)

7. `--polish` (~30-60 min): blockwise, per layer, with the teacher's layer input,
   minimize the MSE of the 4 HC output streams vs the teacher. Trainable: group scales,
   pv/nf4b codebook levels, norms. Codes are frozen, then re-assigned once.
   ~64K-128K tokens, 1-2 epochs.
8. `--distill` (overnight, flagship builds only): the same, with more tokens and
   epochs, plus rank-8 trunk adapters if the gate still misses. End-to-end KL needs a
   >10 GB GPU and stays out unless blockwise misses the gate.
**Gate:** KLD vs `ref_top64` at or under the §1 target. Run the steps in order and stop
at the first that passes.

Cost for a fine-tune of a supported base: P1 + P3 + P4 (+ optional polish) ≈ 2-4 h on the
3080. P2 is reused.

### P6 — pack + verify (BC-250, CPU)

12. `gguf-tools/bcq-pack` (Python or C): emit §4.4 files in tile layout, router
    rows permuted, norms stored as `1+w` where Qwen4 applies `x*(1+w)`
    (gated GDN norm stays plain `w`).
13. NumPy reference decoder (`tests/bcq_decode.py`): decode every tensor back,
    bit-compare with the P5 export. Then NumPy single-layer forward vs teacher
    activations at pos 0 and 1 (the LAMQ lesson: debug with NumPy recompute
    from the container before touching kernels).

### P7 — p36 runtime (BC-250)

Base on the production qwen4exp graph (86 t/s, llama.cpp parity), not the
LAMQ backend; reuse LAMQ's in-register rotation ideas and NumPy oracles.

14. Loader: `bcq.json` + mmap + single upload; refuse unknown codec ids.
15. Kernels from P0 promoted to production: GEMV + prefill GEMM per codec
    (decode in the GEMM, single pass), fused gate+up+SwiGLU, fused 8-expert
    down, device-side expert table.
16. Dispatch reduction in the same phase (not later): per-layer command batching,
    fold `hc_mean` into `hc_up`, overlap PLE fetch with layer 0. Target < 600
    dispatches/token.
17. Frequency-bucketed head (6-8 / 4 / 2-bit buckets), single pass.
18. QSA: pooled-key indexer in Q8, 3-token raw tail, top-512-block selection,
    sparse attention past 2048 tokens; Q4_1 KV.
**Gates:** kernel output bit-exact vs CPU oracle (like `lamq_vk_parity`);
model logits vs NumPy forward; Sage + Axion bit-identical (shared shaders);
no new semantic flags.

### P8 — qualification (BC-250)

19. Quality: KLD + top-1 agreement vs `ref_top64`, p36-eval, short task set;
    compare against NanoPlus GGUF and LAMQ 11.4 on the same tokens.
20. Context: needle at 32K/128K/500K (500K build), soak run, no OOM; NVMe arm
    if KV spill is enabled.
21. Speed: governor checked, control-candidate-control, 3 reps, ctx 512-1024
    plus one 32K and one 500K point; finish with `~/q36-runs/gate_check.py`.
22. Write model card: budgets, KLD, speed, known limits.

### P9 — Qwen4 BCQ MTP (optional companion `mtp.safetensors` + `p36` runtime)

- **Quantizer (`bcq/p4_quant.py`):** Quantize `mtp.layers.0` (1 full-attention MoE layer + `nextn_fc_embedding` / `nextn_fc_hidden` + norms) as an optional 41st layer; experts can use `pv2` (~0.25–0.30 GiB total) since MTP never alters output quality (main model verifies every drafted token).
- **Packer (`gguf-tools/bcq_pack.py`):** Emit optional companion `mtp.safetensors` alongside `bcq.json` (`0 GiB` VRAM overhead when not enabled; ~`0.28 GiB` when enabled, still fitting ~128K–160K context on `short-v3` and ~450K on `500K`).
- **Runtime (`p36`):** Add Qwen4 MTP draft + 2-token batched verify path (`BM=2` reuses dense trunk + `lm_head` weights once across both tokens; MoE experts are only 14% of BCQ decode time, projecting ~115–140 t/s on code/structured text).
- Cooling/undervolt if P0.5 shows clock sag.

## 7. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| P0 codec < 60-70% bandwidth | decode ~90-100 t/s | redesign layout before any GPU spend |
| Distilled 2.37 bpw misses KLD 0.07 | 500K build too lossy | prune/1-bit coldest experts, or ship only the short build |
| Prefill selection union wide | KV must stay resident (already the default) | budget already assumes resident KV |
| Dispatch gap does not shrink | decode capped ~110 t/s | P7 step 16 is in scope, measured per step |
| Disk space | NVMe 93% full | work on `/mnt/external`, free ~30 GB on `/` before P8 |
| 40-CU sustained clock lower than 1.75 GHz — **fired in P0.5 (~1.6 GHz, thermal)** | prefill ~10% below the 1.75 GHz estimate | cooling/undervolt (P9) |

## 8. Post-P9 Speedup Roadmap & Context Capacity (BC-250, as of `51649f8`)

Measured baseline on AMD BC-250 (RADV GFX1013, 40 CUs, 437.5 GB/s seq DRAM, 15.34 GiB UMA, no matrix cores) from `~/q36-runs/p9split/`:

| Metric | Current (`51649f8`) | Hard Physics Floor | Realistic BC-250 Ceiling | Biggest Next Lever |
|---|---:|---:|---:|---|
| Plain decode (`M=1`, short–4K) | 93–103 t/s (~10.0 ms) | 182 t/s (5.49 ms @ 2.40 GB/tok) | **115–125 t/s** lossless (**130–145 t/s** w/ bucketed head + `nf4b` GDN) | Frequency-bucketed `lm_head` + `q6r`/MoE BW |
| MTP decode (short ctx) | 135–143 t/s | — | **185–210 t/s** (burst >230; 250+ w/ `--lookup`) | Small-`M` grouped MoE (`M=2..8`) + bucketed `lm_head` |
| MTP decode (24K ctx) | 117.2 t/s | — | **155–175 t/s** | Same (`verify n=4` 19–22 ms → 13–14 ms) |
| Prefill (sustained, 2K–31K) | **1,222 t/s** (2K) / **961–1,018 t/s** (4K–31K) | ~1,360 t/s FP32 / 16.4 TFLOP/s FP16 @ 1.6 GHz | **960–1,220 t/s** SW *(reached)* (**1,150–1,500 t/s** cooled) | Hardware cooling (hold 2.0 GHz sustained) |

### 8.1 Plain `M=1` decode levers (`~9.2 ms` GPU / `~10.0 ms` wall in `pf/kon5.err`)

Current per-token GPU kernel breakdown:
- `bcq_dense_q6r` (GDN, 60 dispatches, ~718 MiB): **2.41 ms** (~68% of peak DRAM BW)
- `bcq_dense_q8r_f32` + `w64` (attn/shared/router/indexer, 156 dispatches, ~640 MiB): **1.78 ms** (~82% BW)
- `bcq_moe_gate_up` + `down_tail` (8 active experts × 40L, ~380 MiB): **1.58 ms** (~57% BW)
- `bcq_dense_q8r_perm_m1` (`lm_head`, 481 MiB): **1.43 ms** (~77% BW)
- `bcq_hc_down_lo` + `bcq_hc_up_mean` (162 dispatches): **1.36 ms** (launch/barrier dominated)
- QSA sparse attention + score + top-k (10 layers @ 4K): **0.69 ms**

Ordered levers:
1. **Frequency-bucketed `lm_head`:** keep hot vocab rows `q8r`, bucket cold rows to 2–4 bit (-300 MiB). Saves **0.8–0.9 ms/tok** (+9–10 t/s M=1) and fully offsets MTP's 259.6 MiB GPU footprint.
2. **BW-tune `bcq_dense_q6r` + MoE `gate_up`/`down_tail`:** bring `q6r` (68%) and MoE (57%) toward `q8r`'s ~82% DRAM BW via wider loads / deeper pipelining. Saves **0.7–0.9 ms/tok**.
3. **HC dispatch reduction:** fuse `qwen4_hc_combine` into preceding projections / cut small-matrix barriers. Saves **0.4–0.6 ms/tok**.
4. *(Quality-gated)* **GDN `q6r` → `nf4b`:** saves ~250 MiB and **~0.7 ms/tok** if held-out KLD stays within budget.

#### 2026-12-10 measurement refresh (u8 pack 11.978 GiB, `main` `e6c1ace`, 40 CU)

Baseline with the new harness `tests/bcq_decode_ab.sh 2048 5 [CAND.spv ...]` (interleaved arms, per-arm CWD so
only the `.spv` under test differs, medians over reps): prefill **1264 t/s**, decode **90.6 t/s**. A/A noise floor
over 5 reps is decode `90.37..91.31` (±0.5 %) and prefill ±1.4 %, so a lever needs ≥1.1 % decode to read.

Achieved DRAM bandwidth from the dispatch timeline (`P36_VK_PROF_KERNEL`, weight bytes from
`p36_vk_prof_next_bytes`, 64-token decode):

| kernel | ms/tok | MiB/tok | GB/s | % of 437.5 |
|---|---:|---:|---:|---:|
| `bcq_dense_q8r_f32` (attn/shared/router/indexer) | 2.46 | 764 | 326 | 75 % |
| `bcq_dense_q6r` (GDN) | 2.33 | 720 | 324 | 74 % |
| `bcq_hc_down_lo` | 0.70 | 162 | 243 | 56 % |
| `bcq_hc_up_mean` | 0.56 | 159 | 299 | 68 % |
| `bcq_dense_q8r_f32_w64` | 0.44 | 123 | 297 | 68 % |

What that changes in the ordered levers above (measured, not modelled):

- **Item 2 (`q6r` 68 % → 80 %) is closed as unsupported.** `q6r` already runs at 324 GB/s — the same as `q8r`
  (326) — so there is no q6r-specific deficit to fix; 437.5 GB/s is a theoretical peak and the practical GDDR6
  ceiling is ~85–90 % of it. A 4-deep prefetch (`Q6R_PIPE=4`, bit-identical logits, 38 KB vs 18 KB SPIR-V)
  measured **90.47 vs 90.71 t/s = flat**: the kernel is not load-latency limited either. Reverted. Only a pack
  layout change (fewer streams per 128 B line) could move it; out of scope here.
- **Item 3 (HC dispatch trim) is ~0.1 ms, not 0.4–0.6.** The two mix matvecs are 260 and 128 workgroups wide, so
  they are not launch-starved; they lose ~25 % to being 9 µs kernels. `qwen4_hc_norm` (2.1 µs dispatch, 40×)
  is the only sliver a fusion (norm into `bcq_hc_down_lo`) recovers.
- **Item 1 (bucketed `lm_head`) is the only trunk lever with real money left**, because it deletes bytes
  (−300 MiB ≈ −0.7 ms/token at 324 GB/s) instead of making the same bytes faster.
- **MoE byte accounting fixed 2026-12-10** (`p36_vk_prof_next_bytes` was never set on the expert dispatches, so
  the trace reported 643 GB for a 64-token run). The host now derives each layer's exact `gate_up`/`down` byte
  totals from the expert table itself — expert *e* owns words `[gu, dn)` for `gate_up` and `[dn, next gu)` for
  `down` — and reports `slots × mean-expert bytes`. First real numbers, 2K decode, u8 pack:

  | kernel | ms/tok | MiB/tok | GB/s |
  |---|---:|---:|---:|
  | `bcq_dense_q8r_f32` | 2.47 | 764 | 325 |
  | `bcq_dense_q6r` | 2.33 | 720 | 324 |
  | `bcq_moe_gate_up` | 1.09 | 205 | 198 |
  | `bcq_moe_down_tail` | 1.36 | 109 | **84** |

- **Item 4 is not a bandwidth problem, it is a workgroup-count problem.** The same `q6r` kernel reaches 374 GB/s
  with 1536 workgroups and 233 with 256, so what these kernels need is concurrency, not wider loads.
  `bcq_moe_down_tail` ran one workgroup per token (grid `64 × 1` = 1.6 waves) with a serialised
  expert-table → weight → dot chain per slot. `-DSLOT_SPLIT` dispatches one workgroup set per slot
  (grid `N/32 × M × top_k` = 512 WGs, router weight folded into `dtmp`) plus `bcq_moe_reduce_tail`
  for the slot sum and the fused shared-expert add: 86.8 → 45.4 ms per 64 tokens, **84 → 161 GB/s**,
  interleaved 5-rep A/B **90.88 → 93.32 t/s at 2K** (cand min 93.29 > ctl max 91.06).
  **REVERTED 2026-12-10: the outputs were wrong.** `eval6` (4 chunks, `report.py`) reads **KL 4.617 /
  top-1 44.8 %** with the split path vs **0.8577 / 80.3 %** with the fused one, and `P36_MOE_DN_LEGACY=1`
  reproduces the good number on the same binary — so the split path, not the pack, is broken. The frontier-logits
  "bit-identical" check that signed it off never exercised it: `--dump-frontier-logits-dir` dumps *after
  prefill*, which takes the `M ≥ 16` grouped branch. **Lesson: a shader A/B needs an eval6 (or decode) KL,
  never only the prefill frontier dump.** The 2.8 % throughput number is void — it was measured on wrong
  output. Second lesson from the same session: the `P36_VK_KERNEL` write-mask argument is binding-indexed
  and easy to get wrong (`bcq_moe_dn_slot` first shipped with `1u << 4` = A4, a read, instead of `1u << 5` = Y).
  **RE-LANDED 2026-12-11 (fixed).** Root cause of the wrong outputs: the split write multiplied by `topk_wts`
  again although the slot loop already does `total += wt * acc`, so every expert's down output was scaled by
  `wt²`. Fixed together with the write mask (`1u << 5`). Gate on `…-u8-hb995ml995`, fused (`dc0b08f`) vs split,
  full eval6: assistant KL **0.0655 → 0.0658**, paired CI of split−fused **[−0.0005, +0.0010]** (noise, within
  the +0.001 bar); raw KL 0.3203 → 0.3200, CI [−0.0032, +0.0026]; top-1 92.81 → 92.78 %. The first scored
  position is bit-identical in every chunk (prefill is untouched); per-position NLL drift grows from
  ~1e-3 nats to a ~0.03 median plateau, i.e. summation order carried through the recurrent state, no race.
  Speed, 3 interleaved reps, 2K: **M=1 94.1 → 96.3 t/s (+2.4 %)**, **MTP 142.3 → 151.9 t/s (+6.7 %)**, every
  split rep above every fused rep. Affects BCQ MoE decode (`M < 16`) only; GGUF models never reach `bcq_moe_*`.
  **Rejected in the same session:** the same 4× workgroup trick on `gate_up` (`-DLSIZE=64`, 2 rows/WG,
  512 → 2048 WGs) measured **93.59 vs 93.73 = flat**, logits bit-identical — so `gate_up` at 198 GB/s is not
  waiting on workgroup count; its remaining cost is the pair-VQ decode itself (`dot_pv` is 2 shuffles per 2
  weights), which is the `V5-2C` codec argument, not a dispatch tweak.

### 8.2 MTP speculative decode levers (`verify n=4` ~19–22 ms + draft ~4–5 ms)

1. **Small-`M` grouped MoE for verify (`M=2..8`) — #1 MTP lever.** *2026-12-10 measured (profiled MTP-on bench, 2K,
   `--mtp-draft 5 --mtp-margin 1.0`, `P36_BENCH_SPEC_TRACE=1`: 19 cycles, acceptance `1:2 2:2 3:2 4:13`, avg 3.37):
   decode is 118.7 t/s and a verify cycle is 28.4 ms, of which `gate_up` 3.63 ms + `down` 2.28 ms + reduce
   0.14 ms = **6.05 ms (21 %) is expert work**.* Per-dispatch cost by verify width (µs, 40 layers each):

   | M | `gate_up` | GB/s | `down` (slot split) | GB/s |
   |---:|---:|---:|---:|---:|
   | 1 | 28.0 | 175 | 19.1 | 133 |
   | 2 | 49.0 | 224 | 31.4 | 186 |
   | 3 | 71.4 | 230 | 43.9 | 199 |
   | 4 | 90.8 | 242 | 57.0 | 205 |

   So dedup is worth ~1.5–2.0 ms per verify cycle (32 slots → ~16–18 unique halves the *weight read + pair-VQ
   decode* half of those 6 ms, not the FMA half) ⇒ **+5–8 % MTP (~125–128 t/s)**, not the +10–15 % the DRAM-bound
   model predicted. It still survives, but it is a real grouped-tile kernel (`bcq_moe_tiles` already emits the
   `(expert, pair)` list; the work is a BM≤4 register path for `gate_up` and for the slot-split `down`), not a
   dispatch tweak — gate it on this projection, not on the old one.
1. **Small-`M` grouped MoE for verify (`M=2..8`) — #1 MTP lever:** `src/vulkan/vk_16_bcq.inc` currently sets `use_grp = (M >= 16u && top_k <= 16u)`. Consequently `verify n=4` runs ungrouped across `4 × 8 = 32` expert slots, re-reading shared hot experts up to 4× from DRAM (typically only ~14–18 unique experts out of 32). A lightweight small-`M` expert-dedup/grouped MoE path cuts **~2.0–2.5 ms per verify step** (+10–15% MTP decode at all contexts).
2. **Frequency-bucketed `lm_head` on verify rows:** cuts the 4-row `lm_head` verify pass by ~60% (**-1.2 to -1.5 ms/verify**).
3. **Tighter `M=2..4` verify dense shaders (`q6r_m4`, `q8r_m4`, HC fusion):** **-1.5 to -2.0 ms/verify**.
4. **Lighter MTP draft layer (`mtp.safetensors`):** compress MTP dense/experts from `q8r` to `nf4b`/`pv25` + tune dynamic draft stopping, cutting draft cost from ~4–5 ms to **~2.5 ms/cycle**.
5. **Multi-row `qsa_score_m8` for `M=2..3`:** `src/vulkan/vk_15_qwen4.inc` currently gates `use_m8` at `bm_tot >= 4u`; enabling it for 2–3 rows amortizes `kpool_q8` reads on short verify blocks at 80K+ context.
6. **Prompt-lookup (`--lookup`) + MTP:** already wired into `core_19_mtp_timing_report.inc`; on code editing / tool output, free lookup chains push repetitive spans to **200–350+ t/s**.

#### 2026-12-10 MTP decode breakdown + draft-width sweep (2K, u8 pack, `--mtp-margin 1.0`)

Draft-width sweep, 5 interleaved reps each, `p36-bench --gen-tokens 128`, 2K:

| `--mtp-draft` | decode t/s (median, spread) |
|---:|---|
| 2 | 92.55 [92.18..92.96] |
| 3 | 122.63 [122.34..123.58] |
| 4 | 132.45 [131.71..133.49] |
| **5** | **144.29 [143.01..144.74]** |

No cliff at `M=4` and no wasted draft passes: every extra draft still pays (the acceptance histogram at
draft 5 was `4:13` of 19 cycles, i.e. the 4th token is cheap). Keep `--mtp-draft 5`. **Profiling costs ~18 %**
(the profiled run of the same config read 118.7 t/s), so never quote profiled t/s as throughput; profile only
for where-time-goes. Decode slice of the profiled run = **453 ms GPU for 444 ms wall**, i.e. the MTP loop is
GPU-bound (no host gap to recover).

Per verify cycle (23.3 ms wall at 144.3 t/s), GPU time by kernel (19 cycles, decode slice only):

| item | ms/cycle | share |
|---|---:|---:|
| **`lm_head`** — M=1 pass (53 × 1.37 ms) + M=4 verify head (16 × 1.90 ms) | **5.41** | **23 %** |
| MoE experts — `gate_up` 3.32 + `down_slot` 2.09 + reduce 0.15 | 5.56 | 24 % |
| M=4 dense trunk (non-head) — `q6r_m4` 2.54 + `q8r_f32_m4` 2.14 | 4.68 | 20 % |
| HC at M=4 — `hc_up_mean` 1.16 + `hc_down_lo` 0.88 + norm/combine 0.34 | 2.38 | 10 % |
| QSA sparse attention | 1.68 | 7 % |
| `w64_m4`, `delta_net`, `wht32`, router, misc | ~2.0 | 9 % |

**That re-ranks the next big piece.** The `lm_head` is the largest single item once MTP is the mode, because it
runs ~2.8× per cycle (fwd pass + verify rows) at 481 MiB a pop. Bucketing the head (§8.1 item 1) removes ~62 % of
those bytes: **−3.3 ms/cycle ⇒ 144 → ~164 t/s MTP**, *and* the same change is the −0.8…−0.9 ms/token M=1 lever
(*93 → ~101 t/s*) and frees ~300 MiB for the 64K margin. The small-`M` expert dedup is worth ~1.5–2.0 ms/cycle
for a much larger kernel. Do the head first.

**Head bucketing quality gate: PASS (2026-12-10, `main` @ `8bb1a63`, fused MoE down path).** Hot rows = the
28,456 vocab rows (11.46 %) that carry 99.5 % of the teacher's top-4096 mass on eval6, kept `q8r`. The other
88.5 % are rounded to uniform 4-bit and written back into the same `q8r` container (pack
`qwen4-35b-bcq-v4a-cal4a-u8-head4`, no loader or shader change). This simulates the real cold codec, `nf4b`,
pessimistically. Full eval6, 120 chunks (`~/bcq-eval6/head4gate/`):

| pack | assistant KL | top-1 | raw KL | PPL |
|---|---:|---:|---:|---:|
| base `v4a-cal4a-u8` | 0.0655 | 92.81 % | 0.3202 | 11.204 |
| bucketed head | 0.0656 | 92.81 % | 0.3204 | 11.207 |

The `ci.py` paired difference is +0.0001 assistant KL, 95 % CI [0.0000, 0.0001]. It is statistically real but
10× under the +0.001 bar, so 99.5 % is the cut; 99.0 % (17,108 hot rows, −226 MiB) was not tested. Freed bytes:
−215 MiB. Next step: the real layout. Hot and cold rows go in contiguous row ranges with a per-entry `perm`, cold
rows are emitted as `nf4b` by the packer, and the runtime gets the existing `OUT_PERM` `q8r` path plus an `nf4b`
perm variant. Then an interleaved A/B, M=1 and MTP.
**Bucketed `lm_head`: LANDED 2026-12-10 (pack `qwen4-35b-bcq-v4a-cal4a-u8-hb995ml995`).**
`gguf-tools/bcq_pack_head_bucket.py` rewrites an existing pack's `head.safetensors`: hot rows are copied
bit-exact from the `q8r` head, cold rows go to `nf4b` (one f16 scale per XCOAL lane group, i.e. lanes `4g..4g+3`
as the shader reads them, not 128 contiguous columns; 7-point clip search; rel_err 0.093), plus `lm_head_perm`.
`bcq.json` gets a `head_bucket` block. The runtime keeps one `weights.output`, and `p36_gpu_bcq_dense_tensor`
runs the hot `q8r` perm kernel, then the cold sibling's new `bcq_dense_nf4b_perm*`. Both scatter rows to
`perm[row]` with a new `ldy` stride, so no head caller changed.
- **Eval6 is blind to the cold rows** (it is English and code). A 7-language Wikipedia set
  (`tests/eval6/ml/build_ml.py`, pt/es/zh/ja/ru/ar/ko, 14K tokens, scored against base u8) showed it: the
  English-only hot set covers only 37 % of multilingual mass, and gave KL 0.0162 (uniform 4-bit sim) /
  0.0093 (real nf4b). The fix adds hot rows fitted on a disjoint 20-language calibration set (`build_cal.py`,
  general topics through en langlinks; `ml_mass.py`, base top-256 mass, 99.5 % cut): +44,244 rows,
  72,700 hot in all.

| head | size | eval6 asst KL | 7-lang KL vs base | M=1 t/s (2K) | MTP t/s (2K) |
|---|---:|---:|---:|---:|---:|
| base `q8r` | 492.6 MiB | 0.0655 | — | 90.11 | 133.35 |
| English 99.5 % hot | 278.8 MiB | — | 0.0093 | 95.65 (+6.3 %) | 145.62 (+8.8 %) |
| + multilingual 99 % | 310.2 MiB | — | 0.0028 | — | — |
| **+ multilingual 99.5 %** | **322.0 MiB (−171)** | **0.0655** (CI [−0.0001, 0]) | **0.0021** (top-1 99.2 %) | **94.19 (+4.5 %)** | **143.58 (+7.7 %)** |

  The A/Bs are 3 interleaved reps; every candidate rep beats every control rep. Batched WikiText (M=128 head
  path) reads 10.092 vs 10.116. Other packs are unchanged: non-perm SPIR-V is byte-identical, and the u8 and
  FlashHead (`v4a-cal4a`) packs produce byte-identical KL dumps from the old and new binaries.
- **Scoring-tool fix found on the way:** `p36_perplexity.c` floored `q_tail` with `if (qt < 1e-30)`, which
  `-ffast-math` rewrites to `sq > 1`. A position where the student's top-4096 mass rounds to exactly 1 then
  scored KL = inf (eval6 pos 43649 on this pack; base escaped at q_tail 2.8e-15). It now uses `fmax`.
  Old dumps differ only in `q_tail` at such positions.
- **Left for later:** a 99.9 % multilingual cut (+82,543 rows, −134 MiB) if zh/ko (0.0035–0.0038) matter;
  head bytes at MTP verify M=4 now that the head is smaller.

The first attempt at this gate (17:25) ran on the broken slot-split path (raw KL ≈ 2.95) and is void. Its rerun
was also needed because the u8 pack's `ple_ngram.bin` symlink pointed at the deleted `short-v3` directory. That
dropped the PLE table silently (KL 4.0). Before any eval6, check that the log says
`PLE n-gram table mapped (q4): 160003584 rows`.

### 8.3 Prefill levers — **SW ceiling reached (2026-12-07: `1,222 t/s` @ 2K, `961–1,018 t/s` @ 4K–31K)**

ISA inspection proved all 4 dominant prefill GEMMs already emitted `v_pk_fma_f16` / `v_pk_fmac_f16`; the actual limiters were uncoalesced XCOAL weight loads, serialized VMEM/barrier stalls, un-tiled BM=8 MoE GEMV loops, and default `chunk=512`.
- **Landed:** XCOAL-ordered 4-thread/row coalesced `bcq_dense_q6r_mm` (`4,264 → 1,734 ms`, 11.9 TFLOP/s), branchless pipelined `bcq_dense_q8r_mm` (`3,458 → 2,113 ms`), `TILE_N=64` 128×64×32 LDS GEMMs for `bcq_moe_gate_up_grp` (`2,691 → 1,662 ms`) and `bcq_moe_down_grp` (`1,616 → 883 ms`), and default `prefill_chunk=1024` for BCQ (`total GPU 14,659 → 9,000 ms`, **+55–67% prefill**). Four follow-on micro-experiments (Split-K `q8r`, unified MoE loop, 64×32 `q8r_sm`, 24 KiB double-buffered LDS `q8r`) all regressed/landed flat.
- **Remaining lever (hardware):** P0.5 measured sustained prefill throttling `2000 → ~1590 MHz` at 85 °C; holding ~2.0 GHz adds **+20–25% sustained prefill** (`~1,150–1,500 t/s`). Note: 2,000 t/s is beyond RDNA1's 40-CU FP16 ALU physics roof (`16.4` / `20.5 TFLOP/s`, no `v_dot4_i32_i8` or matrix cores).

### 8.4 Correctness / hygiene levers

- **Deterministic `qsa_topk.comp` (>2K ctx): DONE 2026-12-10, gate PASS.** `db0ec3e` replaced the `atomicAdd`
  compaction with the ordered prefix scan (ascending `> threshold`, then exactly `rem` ties newest-first); the
  attention then sums in a fixed order. Verified on `main` (`e6c1ace`, u8 pack) with the repaired
  `tests/qsa_determinism.sh`: 8K frontier logits byte-identical run-to-run, **MTP off and MTP on** (MTP-on also
  compares the draft-acceptance histogram, which is what moved `MTP` tok/s by ±15–25% before).
  **The gate, not the shader, was the bug until now:** the test borrowed `bcq-eval6/bench/preserved/.../guarded_run.sh`,
  which `cd`s into `/home/server/q36/.worktrees/bcq` — a branch that predates `db0ec3e` and still had the 5300-byte
  atomic `qsa_topk.spv`. Every "8K FAIL" measured that stale tree. The test now rebuilds the QSA `.spv`s and runs
  `./p36-bench` from its own worktree (it prints `git rev-parse --short HEAD` + `$PWD` as provenance).
  **Rule for every p36 benchmark on this box:** run it from the worktree that contains the fix; the `.spv` files are
  gitignored, so a stale worktree silently benchmarks old kernels.

### 8.5 BC-250 (`15.34 GiB` UMA) Context Capacity

Per-token resident cost (10 full-attn layers, or 11 with MTP; includes `33 B/tok/layer` QSA pool + `64 B/tok` `qsa_scores`):
- Default **`-ctk q8_0 -ctv q4_0`**: `8.51 KiB/tok` (MTP off) / `9.35 KiB/tok` (MTP on)
- **`-ctk q4_0 -ctv q4_0`**: `6.01 KiB/tok` (MTP off) / `6.60 KiB/tok` (MTP on) *(uses generic KV path in `qsa_attn_sparse.comp`)*

| Build + KV | GPU weights + scratch | Per-token | Comfortable (good PLE page cache) | Hard ceiling (~14.2 GiB UMA) |
|---|---:|---:|---:|---:|
| **`short-v3` (current), MTP off, Q8/Q4** | `11.97 + 0.32 GiB` | `8.51 KiB` | **~128K** *(123K needle PASS @ 13.55 GiB)* | **~192K–210K** *(192K alloc PASS @ 14.13 GiB)* |
| **`short-v3` (current), MTP on, Q8/Q4** | `12.23 + 0.33 GiB` | `9.35 KiB` | **~80K–96K** *(~13.3–13.5 GiB)* | **~150K–160K** |
| **`short-v3`, MTP + Vision (resident `mmproj` 586 MiB), Q8/Q4** | `12.23 + 0.98 GiB` | `9.35 KiB` | **~32K–48K** *(~13.5–13.7 GiB)* | **~96K–110K** |
| **`short-v3`, MTP + Vision (resident `mmproj` 586 MiB), Q4/Q4** | `12.23 + 0.98 GiB` | `6.60 KiB` | **~48K–64K** | **~140K–155K** |
| **`short-v3`, MTP off, Q4/Q4** | `11.97 + 0.32 GiB` | `6.01 KiB` | **~180K** | **~270K–290K** |
| **`short-v3`, MTP on, Q4/Q4** | `12.23 + 0.33 GiB` | `6.60 KiB` | **~120K–140K** | **~215K–230K** |
| **`500k-v3` (if packed), MTP off, Q8/Q4** | `10.20 + 0.32 GiB` | `8.51 KiB` | **~320K** | **~400K–420K** *(~500K+ w/ Q4/Q4)* |

> **2026-12-09 measured, interactive use:** the ceilings above assume nothing else is resident. With a Claude
> Code session + services live (idle `MemAvailable` ~13.5 GB), a guarded `p36-bench` (`oom_score_adj=1000`,
> kill < 250 MiB `MemAvailable`) gives: `v4b` (12.57 GiB) **~8K** (8K min 245–344 MiB); `v4a` (11.97 GiB)
> **~64K** with Q8/Q4 (32K min 516 MiB, 64K min 277 MiB); Q4/Q4 at 64K min 395 MiB but decode −9%
> (74.9 → 68.3 t/s). Probe: `~/bcq-eval6/bench/probe.sh OUT CTX KTYPE VTYPE` (`M=` model dir).

## 9. Quality roadmap after cal4 (2026-12-09)

### 9.1 Ledger (torch eval6, assistant-turn KL / top-1; CI = paired chunk bootstrap, `tests/eval6/ci.py`)

Noise floor: assistant-only deltas under ~0.002 KL are not resolved (79 of 120 chunks have assistant turns).

| Build | Size | Tools | Agentic | Math | Chat | **All** | Verdict |
|---|---:|---|---|---|---|---|---|
| v4b-cal2 | 12.57 GiB | 0.0296 | 0.0590 | 0.0642 | 0.0722 | **0.0621** / 93.25% | previous best |
| v4b-cal4a_pooled (cal2 rows + 7 cal3 SWE rows) | 12.57 GiB | 0.0302 | 0.0478 | 0.0606 | 0.0751 | **0.0597** / 93.31% | −0.0024 [−0.0042, −0.0007] vs cal2 |
| **v4b-cal4a** (+ domain-max P3, λ 0.60, α 0.70) | 12.57 GiB | 0.0246 | 0.0482 | 0.0611 | 0.0651 | **0.0557** / 93.41% | −0.0040 [−0.0057, −0.0021] vs pooled: **kept** |
| v4b-cal4c (P5b Hessian pair-flip on `down`) | 12.57 GiB | | | | | **0.0555** | −0.0002 [−0.0012, +0.0008]: **rejected** |
| v4a-cal2 | 11.97 GiB | 0.0345 | 0.0682 | 0.0738 | 0.0875 | **0.0731** / 92.46% | |
| **v4a-cal4a** | 11.97 GiB | 0.0314 | 0.0572 | 0.0690 | 0.0833 | **0.0674** / 92.65% | −0.0057 [−0.0079, −0.0035]: **daily-driver candidate** |
| v4a-cal4a + 1E route (teacher top-32 KL, full-rank ΔW) | 11.97 GiB | | | | | **0.0729** | +0.0055 [+0.0037, +0.0076]: **rejected** |
| v4a-cal4a + 1E route8 (top-8 KL, rank-16 ΔW, overlap gate) | 11.97 GiB | | | | | **0.0670** | −0.0004 [−0.0013, +0.0005]: **noise, rejected** |
| v4a-cal4a + 1D GPTAQ (α 0.25, experts) | 11.97 GiB | | | | | **0.0697** | +0.0023 [+0.0008, +0.0038]: **rejected** |
| v4a-cal4a rebuilt after the 12-10 wipe (fp16) | 11.97 GiB | 0.0306 | 0.0572 | 0.0690 | 0.0833 | **0.0673** / 92.66% | sanity: −0.0001 [−0.0003, +0.0000] vs the kept 0.0674 dump |
| v4a-cal4a + u8 group scales only (`V5-2A` step A) | 11.97 GiB | | | | | **0.0671** | −0.0002 [−0.0009, +0.0006] vs rebuilt: the grid is free -> **kept** |
| v4a-cal4a + u8 scales + reinvested alloc (`V5-2A` step B) | 11.97 GiB | 0.0292 | 0.0509 | 0.0634 | 0.0774 | **0.0619** / 92.99% | −0.0053 [−0.0070, −0.0037] vs rebuilt: **kept** |
| v4a-cal4a + u8 + fitted per-(layer,projection) codebooks (`V5-2B`) | 11.97 GiB | 0.0313 | 0.0510 | 0.0687 | 0.0780 | **0.0641** / 92.91% | +0.0021 [−0.0001, +0.0046] vs u8: **rejected** |

- **cal4a recipe** (kept, both levers significant): `bcq-quant/bench/make_cal4a.py` builds cal2's exact 64 calib rows
  (labelled repack asserted equal) + SWE rows matching cal3's 13,353 SWE calib tokens, with per-token domain
  labels (chat / agentic / math / tools / code / general). P1 records per-domain routing mass; P3
  `alloc --lam 0.60 --alpha 0.70` weights experts by `(λ·mean_d p + (1−λ)·max_d p)^α`.
- **cal4c rejected:** in-sample `down` objective −10..13% on every layer, but held-out layer-output error rose
  0.1–0.5% on 35/40 layers (rollback gate kept 5). Degrees-of-freedom overfit: ~1M free codes per expert vs a
  few hundred to a few thousand tokens. Raw all-6 KL moved −0.0033 [−0.0065, −0.0002], assistant KL did not.
  Code kept as `bcq-quant flip` (`bcq_codecs.flip_refine`); retry only with a per-expert token floor + 1 pass.
- **Router drift** (`bcq-quant/bench/router_drift.py`, v4b-cal4a vs BF16, own streams, 30 chunks): top-8
  Jaccard 0.97 (L0) → 0.88 (L7–9) → 0.79 (L16–19) → floor 0.66–0.68 (L30–37); tools worst (~0.50 deep),
  chat best (~0.77). Smooth cumulative decay, not isolated layers; routers are `q8r`.
- **Router checks** (`router_drift2.json`, v4b-cal4a): routing-weight overlap (sum of min normalized top-8
  weights) 0.99 → 0.77–0.82 deep, 0.81–0.88 on assistant positions (12–19% of routing mass moves). The `q8r`
  router fed the **teacher's** input agrees 0.98 Jaccard / 0.99 overlap at every layer: the router weights are
  clean, the drift is accumulated hidden-state drift.
- **Teacher-router oracle** (`bcq_eval6.py --oracle-router`, v4b-cal4a, BF16 top-8 ids + weights forced per
  layer): assistant KL **0.0354** / 94.59% vs 0.0557, **−0.0203 [−0.0224, −0.0182]**; tools 0.0135, agentic
  0.0280, math 0.0353, chat 0.0467; raw all-6 0.1133 vs 0.2809. Routing mismatch is ~36% of assistant KL and
  ~60% of raw KL. Ceiling for 1E (oracle also forces the teacher's mixing weights).
- **Trunk q6r ablation** (v4a-cal4a, attn q/k/o + shared_expert + lm_head as `q6r` RTN, `attn_v` kept `q8r`,
  ~220 MiB): +0.0011 [+0.0002, +0.0019], just over the +0.001 bar. RTN is an upper bound (P4 would GPTQ the
  trunk); re-test only as a P4 rerun, and `lm_head` alone stays step 1A.
- **1E router alignment rejected, twice** (`bcq-quant route`, v4a-cal4a, `bench/make_routerset.py` rows):
  run 1 (`--topk 32` loss *and* gate, full-rank `ΔW`, 100 rows / 87 train): 40/40 routers kept, held-out KLtop
  −23.5%, but weighted top-8 overlap 0.8415 → 0.8298 (worse in 25/40 layers) and eval6 **0.0729** (+0.0055).
  The loss scored ranks 9–32, which the runtime never selects, and `‖ΔW‖/‖W0‖` reached 16–21% at depth.
  Run 2 (`--topk 8`, rank-16 `ΔW` with a hard 6% norm cap, early stop *and* keep gate on held-out top-8
  weighted overlap, +0.0005 margin): 7/40 kept (L0–5, L9), mean overlap 0.8449 → 0.8452 (**+0.00025, 0.3% of
  the 0.08–0.13 gap**), `‖ΔW‖/‖W0‖` 0.48% mean / 2.2% max, eval6 **0.0670** (−0.0004, noise). From L15 on the
  fit picks step 0: no rank-16 correction clears the margin. Conclusion: the oracle gap is **not linearly
  recoverable in router space** (the `q8r` router is 0.99 clean on teacher inputs), so the drift `X_q − X_t`
  must be fixed where it is produced — `1D` GPTAQ in P4. Tools kept as the negative result.
- **1D GPTAQ rejected** (`gptq --gptaq-alpha 0.25 --layer-mse`, v4a-cal4a, experts only): asymmetric target
  `W_adj = W + α·(W dH)·H⁻¹` with `dH = (X_t − X_q)ᵀX_q` paired on the student's routing and `H` damped as
  `C.gptq` damps it; per-layer output rel-MSE vs teacher fell 0.4 % (L1) to 2.0 % (L5), shift/W ≤ 3.8 % at
  depth. eval6 **0.0697** vs 0.0674 = **+0.0023 [+0.0008, +0.0038]**, significant the wrong way. By domain it
  helped agentic (0.4139 vs 0.4201) and math (0.2309 vs 0.2325) and hurt tools (0.7256/0.7209), code
  (0.1294/0.1281), chat (0.1518/0.1480), prose (0.2099/0.2070); raw all-6 0.3102 vs 0.3094. Routing was
  unchanged, not fixed: mean weighted top-8 overlap 0.8559 vs 0.8564 (assistant 0.8839 / 0.8836, local 0.9925
  both). Lesson: the per-layer teacher MSE *is* GPTAQ's objective, so it was never a proxy for eval6 — third
  consecutive in-sample per-expert correction (cal4c, 1E, 1D) that failed to transfer on 256 experts with
  71–100 calibration rows. Guards added after a real blow-up: the L35 pv3 `gate_up` group inverted a nearly
  cold `H_qq`, produced inf, NaN'd the stream (resume impossible) — the solve now floors damping at 10 % of
  `mean(diag H)`, `nan_to_num`s, and clips each expert's shift to 0.25·‖W_e‖_F with a finite assert.
- **V5-2A u8 group scales KEPT (2026-12-10, torch only).** 194.1 MiB (0.0472 bpw over 34.52 G weights: experts
  180.0, trunk 14.1; 0.125 -> 0.0703 bpw at K=2048 and 0.0938 at K=512) went back into expert tiers at the same
  2.670 bpw budget: `pv2` 7181 -> 6620, `pv25` 5687 -> 5409, `pv3` 6405 -> 7001, `nf4b` 1207 -> 1450. P4
  in-sample KLD 0.1596 -> 0.1525, non_chat 0.1233 -> 0.1161, p99 2.238 -> 2.068, top-1 86.9 -> 87.6%. Step B is
  significant in every domain: tools 0.0306 -> 0.0292, agentic 0.0572 -> 0.0509, math 0.0690 -> 0.0634, chat
  0.0833 -> 0.0774. Two bugs the gates caught: (i) a row whose fp16 super-scale underflows to 0 divided by it —
  layer00/01 `linear_attn.in_proj_a` (3 dead rows) + layer10 (1 sub-fp16 row) gave 74 NaN scales and `KL nan /
  top-1 0.15%` on the first A run (`bcq-quant 935745d`); (ii) P4 layer 13 hit a non-PD expert Hessian (`leading
  minor 1089`) that adaptive damping did not fix, so `gptq` now escalates damping per offending element
  (`bcq-quant ed50cf3`). Both are Python-only: `bcq_pack.py` and the `p36` shaders have no u8 layout yet, so the
  BC-250 `p36-bench` half of the V5-2A gate is unmeasured.
- **V5-2A runtime (u8 expert scales) landed and gated (2026-12-10).** The packer now emits, per expert matrix,
  `u8 q_g[rows][ng]` followed by `f16 s_row[rows]` as two aligned arrays (codec-id bit 8 flags them; trunk/head stay
  fp16), and the four MoE kernels decode `q * s_row` with `s_row == 0` mapping to 0. Measured in the real container:
  **4.5 MiB/layer → 180.0 MiB** (fp16 twin of the same allocation 12.154 GiB vs u8 11.978 GiB), exactly the P0.3
  estimate; the separate-array layout is what saves it — interleaved 20 B/8 B rows would have lost the whole `down`
  saving (K=512, 4 groups + 2 B pads to fp16's 8 B) and left only ~118 MiB. p36 gates: eval6 KL **0.320228** vs the
  fp16 runtime pack **0.320225** (same harness; the torch assistant-turn 0.0619 is a different metric and not
  comparable), top-1 86.61 % vs 86.46 %; 64K `q8_0/q4_0` session headroom **min MemAvailable 1305 MiB**; bench MTP-off
  2K 89.6 → 90.6 t/s and 8K 89.3 → 88.5 (noise). MTP-on is **not gateable at 0 %** with this harness: medians flip
  sign between sample sets (2K 128.1 → 147.0 faster, 8K 122.9 → 111.0 slower) with ±15–25 % run variance, and QSA's
  >2K nondeterminism (`tests/qsa_determinism.sh` fails at 8K) feeds draft acceptance directly. Direct evidence that
  the scale path is free: the fp16 twin of the *same* allocation measured slower than u8 (127.8/129.3 vs 143.5/143.0
  at 2K MTP-on), and MTP-off parity is within noise.
- **Packer lesson:** `bcq_pack.py` copies only aux files present in `--src`; a PC `src` without `tokenizer.json` /
  `chat_template.jinja` yields a pack that p36 refuses to load, so copy them from an installed pack (and use
  `--ple-manifest` for `ple_ngram`).
- **V5-2B per-layer codebooks REJECTED (2026-12-10, torch).** One k-means codebook per `(layer, projection, codec)`
  fitted on a 32-expert rotated sample of that layer scored **0.0641** vs the shared analytic N(0,1) codebook's
  0.0619 (+0.0021 [−0.0001, +0.0046], point estimate worse on every domain except agentic, which is flat:
  tools 0.0313/0.0292, math 0.0687/0.0634, chat 0.0780/0.0774, agentic 0.0510/0.0509). P4's own KLD agrees
  (0.1537 vs 0.1525). A codebook fitted on 3% of a layer's experts is a biased prior for the other 97%, while
  the Gaussian one matches the post-WHT distribution the rotation guarantees; so `--cb gauss` stays the only
  codebook path and the `cb_base` shader work (60 KiB + push constant) is dropped. Code stays as
  `gptq --cb fit|gauss` (default gauss, byte-identical packs).
- **V5-2C E8P rejected (2026-12-10, Python, held-out GPTQ error).** A new `e8p` codec (8D magnitude k-means
  codebook, 256 entries, 8-bit index + 8-bit sign mask + f16 group scale = 2.125 bpw, exactly pv2's budget) was
  swept on layer 0's routed experts with `bench/codec_sweep.py`: gate_up **0.02198 vs pv2 0.01843 (1.19× worse)**,
  down **0.06478 vs 0.05070 (1.28× worse)**; control tiers unchanged (pv25 0.00925/0.02656, pv3 0.00458/0.01327).
  The bit budget is the problem, not the table: one magnitude bit/weight over the 8D positive orthant covers worse
  than two signed bits/weight in 2D. `mul1 + WHT-128` was not attempted — a trellis encoder plus a new wave32
  dequant path for an expected ≤0.002 KL on the 32% of experts still in pv2. Codec hunting closed; the e8p code was
  reverted from `bcq_codecs`/`bcq_quant`, `bench/codec_sweep.py` keeps only the `patch_experts` 5-arg callback fix.
- **Per-layer expert bpw** (v4a-cal4a): flat L00–14 2.70 / L15–29 2.69 / L30–34 2.66, then L35–39 2.53
  (`down` 2.36, L36–37 2.44). No mid-depth peak like Ora's L15–29 sensitivity; the late `down` drop matches.
- `p36-bench` speed baseline v4b-cal2 (`tests/long_context_security_prompt.txt`, `-n 128`): 2K 927.3 / 89.2,
  8K 913.1 / 86.5 t/s (prefill / decode).
- **BC-250 validation of v4a-cal4a** (`~/bcq-eval6/v4a_cal4a/SUMMARY.md`, guarded, one job at a time):
  - `p36` eval6 (decode, ctx 2048, 79 chunks / 122,880 tok): assistant KL **0.0685** / 92.75% vs v4a-cal2
    **0.0740**, **−0.0055 [−0.0078, −0.0032]**, same as the torch result (−0.0057). Runtime gap vs torch
    (`ci.py` on the same tokens): **+0.0011 [+0.0001, +0.0021]** — the p36 path is a real ~1.6% relative
    penalty, small but not noise; tools 0.0322, agentic 0.0589, math 0.0695, chat 0.0846.
  - WikiText-2 (`-c 512 --chunks 20`, decode): **7.7931 ± 0.297** vs v4a-cal2 **7.7114 ± 0.292** (+1.1%).
    Both score the same 5,100 tokens, so the ± overstates the noise: a small real shift, the general-text
    cost of moving bits to agentic/tools/chat. 1B's general-domain tag is the lever.
  - `p36-bench` (with the PLE table): 2K 926 / 89.1, 8K 901 / 86.5 t/s vs v4a-cal2 848 / 89.0, 890 / 85.3.
  - 64K probe Q8/Q4: guard-killed at 232 MiB (v4a-cal2 277 MiB), identical peak GTT 13,064 MiB. Not a
    cal4a regression — the width is other host processes; Q4/Q4 KV clears it at −9% decode.
  - Batched `-c 512` scoring does not fit next to a live session (~0.5 GB logits buffer); decode mode is the
    BC-250 WikiText setting.

### 9.2 Size decision

**Daily driver since 2026-12-10: `~/bcq-models/qwen4-35b-bcq-v4a-cal4a-u8-hb995ml995`** (v4a-cal4a, u8 scales,
bucketed head per §8.2: −171 MiB, 94.2 / 143.6 t/s M=1 / MTP at 2K, eval6 KL unchanged). It holds only `bcq.json` and
`head.safetensors`; every other file is a symlink into `…-u8`, so keep that pack. Need more CJK accuracy? Repack
with a higher `--extra-hot` cut (`bcq_pack_head_bucket.py`, ~2 min); the 99.9 % cut was skipped (−37 MiB more head
for ~0.002 KL on zh/ko).
`v4a` (11.97 GiB) is the daily driver: it holds 64K interactive context; `v4b` (12.57 GiB) only for headless
`p36` runs or short-context benchmarks. BC-250 validation of v4a-cal4a is done (§9.1), so the baseline (bcq-quant
code + this ledger) is committed before the next step.
**Install step (BC-250):** PC packs carry `"ple_ngram": null` (`bcq_pack.py --pack-ple skip`); copy the entry from
`qwen4-35b-bcq-short-v3/bcq.json` into the new pack's `bcq.json` (the symlink alone is ignored). Without it the
p36 log lacks `PLE n-gram table mapped` and WikiText PPL is 62.98 instead of ~7.7 (v4a-cal4a, 2026-12-09).
`p36-bench` v4a-cal4a (with PLE): 2K 926 / 89.1, 8K 901 / 86.5 t/s; v4a-cal2 848 / 89.0, 890 / 85.3.

### 9.3 Next steps, in order (each A/B'd on eval6 with `ci.py`)

> **Ordering and scope are owned by §10 (PreonStar-native v5).** This list stays as the measured detail
> behind §10's steps: item 1 = `V5-1A`, item 2 = `V5-1B`, items 3–5 = `V5-1C`, item 6 = §10.5 drafter
> benchmark, item 7 = `V5-2C`; the two trailing "candidates" are `V5-2A` and `V5-2B`.

1. **1E — router alignment (oracle passed, ~4× the bar; 0 bytes, 0 shader changes, 0 t/s).** A post-P4 pass
   `bcq-quant route --qdir <P4 ckpt>` that refits only the 40 routers (256 × 2048 each, ~21M params), experts
   frozen. Guardrails (cal4c's overfit is the warning):
   - **Sequential L0 → L39:** layer L fits on the student's MoE inputs produced by layers 0..L−1 *with their
     refitted routers*; teacher stream BF16, student stream = P4 weights (same driver as `flip`).
   - **Anchored, not free:** `W = W0 + ΔW`, ΔW init 0, loss `KLtop + λ‖ΔW‖²/‖W0‖²` toward the **BF16** router W0;
     Adam fp32, early stopping on held-out rows (whole rows held out). Low-rank ΔW (rank 16–32) only if the
     anchored full-rank fit overfits.
   - **More data than P4:** ~400 × 2048 rows, forward-only, disjoint from eval6: hermes `func_calling` rows
     200+, SWE-agent-trajectories rows 100+, UltraChat `train_sft`, OpenR1-Math, Wikipedia pt + en (full
     conversations incl. assistant turns, no generation). Builder `bcq-quant/bench/make_routerset.py`; runs on
     the PC (torch + `~/bcq/hfdata` cache), never on the BC-250.
   - **Loss on the mass that moves:** KL over the teacher's top-32 experts + one tail bucket (not 256-way MSE).
   - **Decide after `q8r`:** re-quantize the fitted router to `q8r` (same entry format as the P4 gate), keep a
     layer only if its held-out KLtop drops (rollback gate); log Jaccard / weight overlap before/after.
   - **Output:** overlay `q_<ckpt>_route/routers.pt` + `route.json`; `bcq_eval6.py --router` applies it, packing
     unchanged until it wins. Order: v4a-cal4a first (daily driver), then v4b-cal4a.
   - **Bar:** eval6 assistant KL vs the same build with `ci.py`; capturing half the oracle (~−0.010) would put
     v4a-cal4a near v4b-cal4a at 0.6 GiB less. Cost ~2 h on the 3080 (three passes over ~400 rows).
   - **Status: REJECTED (2026-12-09), twice.** Implemented and run on v4a-cal4a (40 layers, 100 disjoint rows):
     0.0729 as specified (+0.0055), then 0.0670 with top-8 loss + rank-16 ΔW + overlap gate (−0.0004, noise,
     7/40 kept). The bar was "improves both overlap and eval6 KL outside the CI"; run 2 improved overlap by
     0.00025 (0.3% of the gap) and moved eval6 within noise. `route`, `--router` and `bench/make_routerset.py`
     stay in the tree as the recorded negative result; `1D` (GPTAQ) moves into this slot.
2. **1A — `lm_head` `q8r → q6r`:** FlashHead `q6r` layout; frees ~121 MiB (~15K more interactive context)
   and ~3.5% decode. If rare-token KL rises, add an importance-weighted clip-range search per group (0 bytes,
   0 shader changes). Keep the bytes as headroom, do not reinvest in experts. (8.1's frequency-bucketed head
   is the bigger version of the same lever.)
3. **1B — EA-CDB + PT/BF16 trace:** add a Portuguese / multilingual domain tag to the cal4 corpus so
   domain-max protects its specialist experts, plus PT prompts in the sanity check.
4. **1D — GPTAQ / Qronos in P4 — REJECTED (2026-12-09).** Asymmetric GPTQ (`--gptaq-alpha 0.25`) cancelling
   `X_q − X_t` inside P4 scored **0.0697** vs 0.0674 (+0.0023 [+0.0008, +0.0038]) with routing unchanged
   (0.8559 vs 0.8564), so drift-compensation in the quantizer does not transfer either. Code stays as
   `gptq --gptaq-alpha` (default 0.0 = plain GPTQ) with `--selftest-gptaq`; no α sweep (0.05 would sit inside
   the ±0.002 noise floor). Three failed levers in a row on this MoE — cal4c, 1E, 1D — means the remaining
   budget goes to real bits and allocation (Phase 2), not per-expert corrections.
5. **1C — layer sensitivity (KronQ-style):** the allocator has no mid-depth peak (9.1); test a per-layer
   budget tilt toward L15–29 only after 1E/1D, since routing errors may be what makes those layers sensitive.
6. **Speed without KV tax:** acceptance rate of small drafters against v4a-cal4a (LAMQ's 51.9 MB base-Qwen4
   Eagle-3, Nefon's 116 MB DFly2). MTP (~260 MiB) does not fit the 64K interactive margin.
7. **Past the 2D pair-VQ wall (shader work):** BitsMoE-style shared spectral basis across the 256 experts, or
   EXL3-style mul1 + WHT-128.

Candidates, not yet measured: `u8` group scales (fewer scale bytes → reinvest in experts) and per-layer
pair-VQ codebooks instead of shared ones; both need a pack-format + shader change, so they queue behind 1E/1D.

Deferred / not doing: spherical GPTQ norm retraction (for spherical lattice codecs, not WHT-32 + pair-VQ);
`-ffp-contract=off` + SHA-256 pinning (record git commit + exact CLI args per result instead); trellis/E8
shaders (only if the ladder above stalls); P5 polish tuning (~2% KLD, done).

## 10. PreonStar-native v5 plan (BC-250, 2026-12-09)

BCQ's real advantage is full-stack ownership of all three layers for one target board: the quantizer
(`~/bcq-quant`), the container (`gguf-tools/bcq_pack.py`), and the RDNA 2 wave32 Vulkan runtime (`p36`).
On the BC-250 (gfx1013, 16 GiB UMA / 14.84 GiB usable per §3, 40 unlocked CUs = 80 SIMD32 units, no matrix
cores) every one of those 40 CUs is strictly GDDR6-bandwidth-bound at `M=1` decode, so extra VGPR/VALU work
during dequantization is practically free, while resident UMA bytes and trunk reads govern both interactive
context length and tok/s. This plan drops the cloud-distillation detours and centers on two goals inside
**~11.75–11.85 GiB**:

- **Quality:** push `v4a` (2.67+ bpw experts) past every sub-12 GiB GGUF by fixing upstream routing drift
  (`0.0557 → 0.0354` oracle ceiling, §9.1), reclaiming wasted metadata/trunk bytes, and replacing 2D pair-VQ
  with a denser wave32 register-bound codec.
- **Speed + context:** keep 89–105+ t/s base and 140–155+ t/s speculative (MTP / tiny drafter) alongside 64K+
  Q8/Q4 KV, without grazing the 250 MiB guard and without falling back to Q4/Q4 KV (−9% decode, §8.5).

Step ids here are prefixed `V5-` (the `1A/1B/1C/1D/1E` labels in §9.3 keep their meaning; the mapping is
`V5-1A` = §9.3 item 1 (`1E`), `V5-1B` = item 2 (`1A`), `V5-1C` = items 3–5 (`1B`/`1D`/`1C`) plus the
calibration work).

### 10.1 Baseline and target UMA budget

Baseline `v4a-cal4a`, 11.97 GiB (§9.1):

- **Quality:** `0.0674` torch eval6 assistant KL (92.65% top-1); WikiText-2 `7.7931` (p36 `eval6` validating now).
- **Speed:** `89.1 t/s` (2K), `86.5 t/s` (8K), `~74.9 t/s` (64K Q8/Q4) with MTP off; `134.8–142.7 t/s` with MTP
  (`--mtp-draft 5 --mtp-margin 1.0`).
- **Memory cliff:** 64K Q8/Q4 sits right on the 250 MiB guard (232–277 MiB min `MemAvailable`, 13,064 MiB peak GTT).

Target `v5`-native resident footprint (~11.75–11.85 GiB):

| Component | `v4a-cal4a` now | `v5`-native target | Delta | Notes |
|---|---:|---:|---:|---|
| Routed experts (40 × 256) | 10.013 GiB (2.67 bpw) | 10.013–10.11 GiB (~2.73–2.76 eff. payload) | 0 to +100 MiB | `u8` scales free ~200 MiB of metadata → pure weight bits (§10.4 `V5-2A`) |
| `hc` (40L) | 328 MiB (`q8r`) | 328 MiB (`q8r`) | 0 MiB | keep `q8r` (Ora 2.6bpw also keeps all 40L at `Q8_0`) |
| `lm_head` | 493 MiB (`q8r`) | 372 MiB (`q6r`) | −121 MiB | 11-point importance-weighted clip search; Ora 2.6bpw uses `Q5_K` |
| `attn` (10L, excl. `attn_v`) | 277 MiB (`q8r`) | ~208 MiB (`q6r`, `v` kept `q8r`) | −69 MiB | Ora 2.6bpw uses `IQ3_S`/`IQ4_XS` (`v` at `Q6_K`) |
| `shared_expert` (40L) | 122 MiB (`q8r`) | ~92 MiB (`q6r`) | −30 MiB | Ora 2.6bpw uses `IQ3_S`/`IQ4_XS` |
| `gdn` / SSM (30L) | 735 MiB (`q6r`) | 735 MiB (`q6r`) (later: ~540 MiB 4-bit) | 0 (later −195 MiB) | Ora 2.6bpw uses `IQ4_XS`/`Q5_K`; 4-bit pass is §10.5 |
| **Total resident GPU** | **11.978 GiB** | **~11.75–11.85 GiB** | **−120 to −220 MiB** | safely clears 64K Q8/Q4 + MTP above the 250 MiB guard |

External tensor-map reference for the Ora 2.6bpw column: `ora_tensor_map.txt`.

### 10.2 Phase 0 — lock the clean baseline (in flight)

1. Finish `v4a-cal4a` p36 `eval6` and record the runtime gap vs torch in `SUMMARY.md`.
2. Land the PC `trunkq6r` ablation **with its CI** (`tests/eval6/ci.py`), verdict in §9.1.
3. Patch the `ple_ngram` manifest install step so PC packs can never ship with `"ple_ngram": null` again
   (§9.2 install step; a `null` entry costs WikiText 62.98 instead of ~7.7).
4. Commit `q36/.worktrees/bcq` (ledger + `tests/eval6/ci.py`, **excluding** `tests/qwen4_parity`) and
   `~/bcq-quant` before starting Phase 1.

### 10.3 Phase 1 — zero-new-expert-shader wins (quality + trunk speed)

Execute strictly one lever at a time; revert anything that fails its `ci.py` gate.

#### V5-1A — Sequential router alignment (§9.3 item 1, `1E`; triggered by `0.0557 → 0.0354` oracle)

The teacher-router oracle proved **36.4%** of `v4b-cal4a`'s total error comes from upstream hidden-state drift
flipping expert routes, even though the `q8r` router itself is 0.99 clean on teacher inputs. Fixing this costs
**0 bytes, 0 shader changes, 0 tok/s**.

- **Sequential fit (L0 → L39):** each layer's router trains on the updated student hidden states produced after
  earlier layers' routers are already aligned.
- **Overfit guard** (~21M router params across 40 layers): stream 500–1,000+ domain-balanced rows (forward
  activations only — fits easily on the 10 GB 3080), keep a whole-row held-out early-stopping split, and anchor
  to the BF16 router with L2 weight decay `λ‖W − W0‖²F` (or test a low-rank update `ΔW = AB`, rank 16–32, first).
- **Loss:** EAQuant KL-Top (teacher top-8 + top runner-ups, weighted by routing mass), not unweighted 256-way MSE.
- **Re-quantize** the tuned routers back to `q8r` before scoring.
- **Gate:** must improve **both** layer-wise weighted routing overlap and held-out eval6 assistant KL outside the
  `ci.py` 95% CI on `v4a-cal4a` (and `v4b-cal4a`).
- **Verdict: REJECTED, gate missed twice.** v4a-cal4a: `0.0729` (+0.0055, top-32 KL loss/gate, full-rank ΔW,
  ‖ΔW‖/‖W0‖ 16–21%) and `0.0670` (−0.0004 noise; `--topk 8`, rank-16 ΔW capped at 6%, held-out overlap gate
  7/40 kept, overlap +0.00025). A rank-16 map of the student's MoE inputs recovers ≤0.3% of the routing gap and
  nothing from L15 on, so the accumulated drift belongs to the hidden states: this slot is now `1D` (GPTAQ),
  which applies the asymmetric `X_q`/`X_t` correction inside P4 instead of patching the router downstream.

#### V5-1B — Trunk `q6r` arbitrage (−220 MiB UMA, +6–9% decode, §9.3 item 2, `1A`)

Pending the Phase 0 verdict on `eval6/v4a_cal4a_trunkq6r.kl` (§9.1 has RTN at `+0.0011 [+0.0002, +0.0019]`,
just over the bar; RTN is an upper bound, P4 would GPTQ the trunk).

- Add the `q6r` FlashHead layout to `gguf-tools/bcq_pack.py` / `p36` for `lm_head` (−121 MiB) using an 11-point
  activation-weighted clip search (`γ ∈ [0.80, 1.00]`). Move `attn` (`q`, `k`, `o` — keeping `attn_v` at `q8r`)
  and `shared_expert` to `q6r` (−99 MiB).
- **UMA split:** bank ~120–150 MiB directly for safe 64K Q8/Q4 + MTP headroom; optionally reinvest ~70–100 MiB
  into routed experts if `v4a` benefits.
- **Gate:** bit-exact pack, eval6 KL delta `≤ +0.001`, measured BC-250 `MemAvailable` gain and measured
  `p36-bench` speedup (estimated ~95–105 t/s base / ~147–156 t/s MTP at short–mid context, ~80–82 t/s at 64K base).

#### V5-1C — Calibration, mid-peak allocation & asymmetric rounding (pure Python, RTX 3080)

**GPTAQ verdict (2026-12-09): rejected**, 0.0697 vs 0.0674 (+0.0023, significant), routing overlap flat
(0.8559 vs 0.8564). See §9.1 for the guards found the hard way (cold-expert inversion at L35).

EA-CDB + Portuguese/General tag + BF16 self-calibrated trace (§9.3 items 3–5):

- Stream extra batches in P1 **strictly for under-sampled experts** (check the exact default threshold `r` in
  `darren-fzq1/EAQuant`), add a Portuguese + general-prose domain tag (to undo cal4a's +1.1% WikiText drift and
  protect non-English experts), and replace cal3's 2-bit-generated traces with BF16 self-sampled traces. Save
  per-domain Hessians `H_d` separately for zero-cost mixture sweeps.
- **KronQ sensitivity in P3** (arXiv:2607.07964v2): record `tr(H_G)` on a small assistant-KL backward slice and
  fold `tr(H_G)·tr(H_X)` + per-expert residual MSE into P3. Target: fix BCQ's flat L0–L34 allocation (§9.1) where
  Ora's 2.6bpw/3.5bpw maps show a sharp L15–L29 sensitivity peak.
- **GPTAQ / Qronos in P4** (arXiv:2504.02692 / 2505.11695): implement behind a flag directly from
  `Intelligent-Computing-Lab-Panda/GPTAQ` (propagate `X_q` alongside `X_t`, symmetric cold-expert damping
  `λ_e·I` on both `H_qq` and `H_tq`, applied to both `gate_up` and `down`) to cancel upstream hidden-state drift
  before it reaches the routers.
- **Gate:** each sub-step must clear eval6 + `ci.py` on its own; GPTAQ/Qronos also requires a clean 16K–32K
  long-context KL check (GDN/QSA stability).

### 10.4 Phase 2 — BC-250-native format engineering (PreonStar v5)

This is where BCQ stops fighting on GGUF's terms and uses RDNA 2 wave32's idle VALU cycles to pack more
precision into the exact same GDDR6 traffic.

#### V5-2A — Compress the 0.125 bpw FP16 scale tax (~200 MiB freed, 0 tok/s cost)

Every BCQ expert codec currently burns `0.125 bpw` (~465 MiB total) on raw FP16 group scales. Per row, with
`G = K / 128` groups:

- one FP16 row super-scale `S_row`, pre-divided by 255.0 at pack time;
- `G` unsigned `u8` group scales, packed 4 per `uint32` (`q_g = clamp(round(scale_g / S_row), 1, 255)`).

Cuts overhead from `0.125 → 0.070–0.078 bpw`, reclaiming ~190–210 MiB **inside the exact same container size**,
reinvested 100% into expert bits (2.67 → ~2.73 bpw real weight payload).

Wave32 GLSL inner loop: one `uint32` load per 512 weights + `bitfieldExtract(packed, (g & 3) << 3, 8)`
(`V_BFE_U32`) + `float(q8) * s_row`. Zero LDS, zero branches, zero tok/s loss.

**Gate:** simulate in `bcq_codecs.py` first; require negligible scale-quantization loss (< 0.0005 KL before
reinvestment) and a clear eval6 win after reinvesting the freed ~200 MiB into P3.
**Verdict: REJECTED 2026-12-10.** Fitted per-(layer, projection) codebooks lose to the shared analytic N(0,1)
prior: 0.0641 vs 0.0619 (+0.0021, worse on tools/math/chat), P4 KLD 0.1537 vs 0.1525. The rotation makes the
weights Gaussian, and a codebook fitted on 32 of a layer's 256 experts overfits that sample. `--cb fit` stays as
a flag, default gauss.

**Verdict (V5-2A): KEPT 2026-12-10 (torch, step A + step B).** Grid cost −0.0002 [−0.0009, +0.0006] (free); reinvestment
−0.0053 [−0.0070, −0.0037] on v4a-cal4a, beats the predicted −0.003..−0.004. Measured reclaim is 194.1 MiB
(0.0472 bpw), not the assumed 0.055/200 MiB, because `down` at K=512 only saves 0.031 bpw. The packer/`p36`
half of the gate (bit-exact pack, 0% tok/s regression) is still open: u8 is not a runtime format yet.

#### V5-2B — Per-layer / per-projection codebooks (60 KiB total, 0 extra VGPRs)

Replace the single global 192 × `u32` codebook (`P36_BCQ_CB_WORDS`) with 80 × 192 × `u32` (60 KiB) — one fitted
weighted Lloyd-Max codebook per (layer, {`gate_up`, `down`}).

Wave32 shader change: pass `cb_base = (layer * 2 + proj) * 192` via push constant; each lane loads the exact same
6 `u32` words into the exact same VGPRs at kernel entry.

**Gate:** simulate in Python on `v4a`; keep if eval6 improves outside noise (practically free to carry).

#### V5-2C — Denser wave32 register-bound expert codec (replacing 2D pair-VQ, §9.3 item 7)

2D pair-VQ (`pv2`/`pv25`) hits its shaping floor on heavy-tailed weights. Run a Python-only bake-off on `v4a`
(eval6 + coding/tool pass@1 sanity) before writing any Vulkan MoE shader:

- **Candidate 1 — 8D E8P lattice + even-parity sign (2.0 / 2.5 / 3.0 bpw):** 8 half-integer magnitudes packed
  into one `uint32` (256 × `u32` = 1 KiB table — 8 VGPRs/lane or bank-free LDS broadcast) + 7-bit even-parity
  sign mask. Unpacks 8 weights at once with `V_BFE_U32` + sign XOR + `V_DOT2_F32_F16`. Zero integer div/mod.
  Direct drop-in for the ~7,181 `pv2` floor.
- **Candidate 2 — stateless mul1 trellis + WHT-128 (2.0–4.0 bpw unified ladder):** reference ExLlamaV3 /
  `catonooka/nefon` C++20 mul1 + WHT-128. Bitfield shift + `V_MUL_LO_U32` + tiny register LUT; WHT-128 also
  allows widening scale groups from 128 → 256 (`u8` scale tax drops to ~0.039 bpw, freeing ~320 MiB instead
  of 200 MiB).
- **Explicitly skip on gfx1013:** lattices requiring integer div/mod unpacking (e.g. 24D Leech LLVQ), which
  compile to slow float-reciprocal sequences on RDNA 2.

**Gate:** the winner must beat `pv2`/`pv25`/`pv3` cleanly on eval6 + coding/tool sanity in Python, and pass a
50-line standalone wave32 microbenchmark on the BC-250 proving `≤ 2%` decode overhead (100% GDDR6-bound) before
wiring it into `p36`.

### 10.5 Phase 3 — speed multipliers & external yardstick

- **External sub-12 GiB yardstick (Ora 2.6bpw):** score `oracomputing/Qwen4-35B-A3B-Ora-GGUF:2.6bpw`
  (11.05 GiB, Apache-2.0) on the llama-eval6 harness (122,880 tokens) to measure the exact KL gap between BCQ and
  a 97.9%-retention public release.
- **Tiny drafter vs native MTP (§9.3 item 6):** benchmark LAMQ's 51.9 MB Eagle-3 drafter and Nefon's 116 MB
  DFly2 acceptance rate in Python against native MTP (135–143 t/s). If acceptance matches, keep 140+ t/s while
  saving **~145–208 MiB** of UMA (`mtp.safetensors` is 259.6 MiB resident, not the 490 MiB the earlier estimate
  used) — which is what makes MTP fit inside the 64K interactive margin.
- **Optional 4-bit trunk pass (`gdn` + `attn` `q`/`k`), same lever as §8.1 item 4:** following Ora 2.6bpw
  (`IQ4_XS` on `attn_qkv_gate`, early `ssm_out`, `attn` `q`/`k`), a 4-bit trunk kernel reclaims another ~250 MiB
  and lifts total decode +12–16% (~100–115 t/s base / ~155–165+ t/s MTP).
- **Optional local / small-pilot scale tuning (only if needed):** if Phases 1–2 still trail the target, BCQ's clean
  `u8`/FP16 scales + 60 KiB codebooks are far easier to differentiate through than GGUF K-quants; run a small
  2–5M-token scale-only pilot before considering anything larger.

### 10.6 Master acceptance gates

| Stage | Required pass criteria |
|---|---|
| **V5-1A** sequential router align | **Rejected 2026-12-09** (0.0670 vs 0.0674, noise; overlap +0.00025). Gate unchanged: improves both weighted overlap and eval6 KL outside the 95% CI after `q8r` re-quantization. |
| **V5-1B** trunk `q6r` | Bit-exact pack; eval6 KL delta `≤ +0.001`; measured BC-250 `MemAvailable` gain & `p36-bench` speed. |
| **V5-1C** EA-CDB / KronQ / GPTAQ | Each clears eval6 + `ci.py` individually; GPTAQ passes 16K–32K long-context KL; WikiText drift controlled. |
| **V5-2A–2B** `u8` scales + per-layer CB | V5-2A torch half **passed 2026-12-10**: grid −0.0002 (free), reinvestment −0.0053 [−0.0070, −0.0037]. Still open: packer + `p36` bit-exact and 0% tok/s (no u8 runtime layout yet); V5-2B not started. |
| **V5-2C** E8P vs. mul1 codec | Python eval6 + pass@1 coding/tool win; standalone BC-250 wave32 microbench stays bandwidth-bound (`≤ 2%` delta). |
| **BC-250 final sign-off** | `guarded_eval6.sh` within 0.002 KL of torch; passes 64K Q8/Q4 + MTP with > 350 MiB min `MemAvailable`; passes the 30–50 prompt multi-turn tool/coding/Portuguese sanity check. |
