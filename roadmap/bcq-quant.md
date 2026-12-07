# BCQ — a BC-250-native weight format for Qwen4-35B-A3B

**Status:** P0 complete (2026-12-06): P0.1 PASS, P0.2 PASS, P0.3, P0.4, P0.5 done
(`tests/bcq_bench/RESULTS.md`). Owner decisions 2026-12-07: **500K context is the target**
(the 500K build is primary; the short build stays a cheap by-product) and **P1-P5 run on the
local RTX 3080 10 GB** layer-major (§5.1), no rented GPU. End-to-end KL is out unless
blockwise distillation misses the gate, which then gets revisited.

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
step 9). Building both is cheap once the pipeline exists.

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
dispatch, no LDS, no barrier). P0.3: block-32 for trunk and gate_up (256 / full
within 1%); **no rotation for down** (rotation costs it 8-12% error). Per-tensor sign seed stored in metadata (not the sign vector).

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
| GPU budget (rough) | calibration + Hessians ~3-5 h, GPTQ ~2-4 h, blockwise distill ~8-15 h, end-to-end KL ~5-10 h, ×2 builds for the last stage | estimate; refine after step 4 |
| Calibration corpus | ~2-5M tokens: chat, agent/tool, code, multilingual, long docs; reuse `gguf-tools/imatrix/dataset` + EVAL_DATA sources | assemble |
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
| Calibration pass + Hessians | yes | 256K-1M tokens in sequences ≤ 2048 (QSA is dense there, so attention is exact); activations are 4 HC streams × 2048 f16 = 16 KB/token → 4-16 GB per layer boundary, kept in RAM or on NVMe; per-expert gate/up Hessians 256 × 2048² f32 = 4 GiB/layer, process in expert batches |
| Sensitivity scan | yes, slow | per class, layer-major KLD on the eval set |
| GPTQ | yes | ~10240 experts × 2 candidate codecs; overnight |
| Blockwise distillation | yes | per layer: student layer + stored teacher in/out; teacher and student streams kept in lockstep |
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

### P1 — source + reference (pc RTX 3080, layer-major + HDD)

1. `hf download Qwen/Qwen4-35B-A3B` → `/mnt/external/pq/src`; verify hashes.
2. Teacher run (BF16, transformers or vLLM) over the eval corpus: store top-64
   logprobs per position (`ref_top64.npz`). This is the KLD reference for every
   later step.
3. Same teacher over the calibration corpus, blockwise: for each layer save the
   input activations needed for Hessians (per projection `H = XᵀX`, per expert
   from the tokens routed to it), router logits, and per-expert routing mass.
   Store Hessians, not activations: 2048² f32 = 16 MiB per input space.

### P2 — sensitivity scan (pc RTX 3080)

4. For each tensor class (HC down/up, GDN qkv/z/out, attn q/k/v/o, shared expert,
   router, head, expert gate/up/down) quantise only that class to its candidate
   low codec, measure KLD vs `ref_top64`. Output: KLD-per-byte table. This
   decides which trunk tensors stay at `q6r`/`q8r` and whether down projections
   get one tier above gate/up.

### P3 — rotation + GPTQ (pc RTX 3080)

5. Apply the P0-chosen WHT (block-32, per-tensor seed) to trunk and gate_up weights; down stays unrotated.
6. GPTQ each matrix against its Hessian for every candidate codec it may get
   (`nf4b`, `pv25`, or `pv2`). For `pv*`, fit the per-tensor 2D codebook
   with k-means on rotated weight pairs (Hessian-weighted), then GPTQ code
   assignment. Store all candidates' Hessian-weighted error.

### P4 — bit allocation (CPU, minutes)

7. Score per expert e and codec c: `routing_mass_e × err_{e,c}`, trunk from the
   P2 table. Greedy knapsack: start everything at the lowest tier, repeatedly
   upgrade the item with the best error reduction per byte until the budget
   (§3) is hit. Constraints: one codec per (expert, projection); optional
   prune/1-bit of the coldest 15-20% experts only if the 500K budget fails
   (no bit-planes, no elastic fallback).
8. Output `allocation.json`.

### P5 — distillation (pc RTX 3080, blockwise; the step that buys most of the quality)

9. Blockwise: per layer, with the teacher's layer input, minimise MSE of all 4
   HC output streams of the quantised layer vs the teacher. Trainable: group
   scales/mins, `pv*` codebook entries, norms. Codes frozen; re-assign codes
   once after codebook updates, then re-fit scales.
10. End-to-end: quantised student (~11 GB in torch, dequant on the fly) vs
    cached teacher top-64 on ~20-50M tokens; KL loss; same trainable set.
11. Run 9-10 for both budgets (10.2 and 11.7 GiB) from one P3 result.
**Gate:** KLD vs `ref_top64` at or under the §1 target on the held-out set;
otherwise widen the trainable set (add rank-8 adapters on the trunk) before
spending more budget.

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

### P9 — after release (optional)

- MTP head or a small exact drafter (LAMQ's is 52 MB): ×1.3-1.5 decode on
  predictable text; watch the MTP OOM history.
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
