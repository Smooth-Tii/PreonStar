# BCQ P0 results (BC-250, RADV GFX1013, 40 CU, governor active, 2026-12-06)

Raw logs: `~/q36-runs/pq-p0/`. Plan: `roadmap/bcq-quant.md`.

## P0.1 routing skew — PASS

`llama-imatrix` expert counts on the NanoPlus V3 GGUF, 41K tokens of
`gguf-tools/imatrix/dataset/rendered_prompts.txt`. Share of selections held by the
most-selected experts, mean over 40 layers: top10% 0.431, **top20% 0.614**
(range 0.502-0.713), top30% 0.739; 1-6 experts per layer never selected.
Gate (top20% >= 0.35) passes. Caveats: counts not routing mass, quantised router,
chat-only corpus; re-measure with the BF16 teacher in P1.

## P0.2 decode GEMV codecs — PASS (after the coalesced-x layout)

Harness: `bcq_bench.c` + `bcq_gemv.comp`, 8 expert matrices per dispatch, chains of
48 dispatches with barriers, 1.5 s clock warm-up, median of 21, CPU-checked
(rel rms err 3-7e-4, f16 accumulate per load). Weights, x and codebook all in
DEVICE_LOCAL memory. Bench stores a u32 per scale (2.25 / 4.25 bpw); the format
stores f16 scales (2.125 / 4.125), so compare in G weights/s and convert:
share of peak = Gw/s x true_bpw / 8 / 437.5.

Best config for every codec: wave32, `LAYOUT=1` (XCOAL), ROWS 1, LPR 32 (gate_up)
/ 16 (q4s down) / 8 (2-bit down), T 2 (q4s gate_up) else 1. `layouts.sh` reproduces.

| codec | true bpw | gate_up 1024x2048 x8 | down 2048x512 x8 | share of 437.5 GB/s |
|---|---|---|---|---|
| raw read (roof) | — | 425 GB/s | 411 GB/s | 97% / 94% |
| **q4s** 4-bit magic unpack | 4.125 | **719 Gw/s** | **701 Gw/s** | **85% / 83%** |
| **pv2** 2D pair-VQ, 16 entries | 2.125 | **1283 Gw/s** | **1177 Gw/s** | **78% / 71%** |
| u2 uniform 2-bit | 2.125 | 1202 | 1098 | 73% / 67% |
| pv25 pair-VQ, 32 entries | 2.625 | 1009 | 946 | 76% / 71% |
| n2 cubic 4-level codebook | 2.125 | 948 | 897 | 58% / 54% |
| p36 today: IQ2_S/IQ2_XXS decode (in-model profile) | 2.06-2.56 | ~590 | ~207 (incl. route sum) | ~40% / ~15% |

Gates: q4s >= 70% PASS; 2-bit tier >= 60% PASS (pv2, u2, pv25). pv2 decodes at
2.2x (gate_up) and 5.7x (down) the rate of the IQ2 kernels p36 uses now.

### Layout comparison (G weights/s, gate_up / down)

| codec | NAT ROWS 1 | NAT ROWS 2 | **XCOAL ROWS 1** | RPL (row per lane, uniform x) |
|---|---|---|---|---|
| q4s | 707 / 692 | 575 / 576 | **719 / 701** | 568 / 473 |
| u2 | 570 / 534 | 850 / 723 | **1202 / 1098** | 803 / 642 |
| pv2 | 564 / 540 | 806 / 750 | **1283 / 1177** | 697 / 592 |
| pv25 | 557 / 530 | 738 / 646 | **1009 / 946** | 564 / 485 |
| n2 | 560 / 531 | 776 / 647 | **948 / 897** | 666 / 590 |

**Format consequence:** codes are packed so that, for each 128-bit load, adjacent
lanes read adjacent x groups (group = (t*XPL+e)*LPR+j). The quantizer/packer must
emit that k order; the scale group stays "128 weights of the row" in that order.

### What set the numbers (measured, keep for later work)

1. **Clock warm-up.** The SMU governor targets 50-65% load; 40 short warm-up
   dispatches (and a CPU check inside the warm-up) left it at 500-1500 MHz and
   the same config read 21-37 us. Time-based 1.5 s chained warm-up fixes it.
   A "TLB jump" effect seen before the fix was this artifact, not TLB.
2. **x loads, not decode, capped the 2-bit codecs.** In the natural layout lane j
   reads x at 128 B stride (32 cache lines per x load); every 2-bit codec sat at
   ~560 Gw/s and a constant-x probe ran 1240. Coalescing x across lanes (XCOAL) is
   the fix; caching x across 2 rows was a partial one (no longer needed).
3. **ds_bpermute is not the limit**: pv2 is the fastest 2-bit codec once x is
   coalesced. Under wave64 a full-wave shuffle becomes a waterfall loop; pin wave32.
4. Rejected: 4 independent f16 accumulators (no change), x staged in LDS per
   workgroup (slower: 4 KB per 8-16 rows plus a barrier), ROWS >= 2 under XCOAL
   (register pressure), row-per-lane with uniform x (RPL: too few waves, 6-13/CU).
5. With loads fixed, ALU shows: n2's 3 FMAs per pair cost ~25% vs u2.

### Open for P0.3

- Quality decides pv2 vs u2 vs pv25 vs nf4b (4-bit) — speed no longer does.
- Per-expert vs global pv2 codebook (speed-neutral: one WG = one expert).
