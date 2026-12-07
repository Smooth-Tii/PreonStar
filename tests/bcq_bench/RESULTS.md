# BCQ P0 results (BC-250, RADV GFX1013, 40 CU, governor active, 2026-12-06)

Raw logs: `~/q36-runs/pq-p0/`. Plan: `roadmap/bcq-quant.md`.

## P0.1 routing skew — PASS

`llama-imatrix` expert counts on the NanoPlus V3 GGUF, 41K tokens of
`gguf-tools/imatrix/dataset/rendered_prompts.txt`. Share of selections held by the
most-selected experts, mean over 40 layers: top10% 0.431, **top20% 0.614**
(range 0.502-0.713), top30% 0.739; 1-6 experts per layer never selected.
Gate (top20% >= 0.35) passes. Caveats: counts not routing mass, quantised router,
chat-only corpus; re-measure with the BF16 teacher in P1.

## P0.2 decode GEMV codecs

Harness: `bcq_bench.c` + `bcq_gemv.comp`, 8 expert matrices per dispatch, chains of
48 dispatches with barriers, 1.5 s clock warm-up, median of 21, CPU-checked
(rel rms err 3-7e-4, f16 accumulate per load). Bench bpw includes a u32 scale per
128 weights (2.25 / 4.25); the format stores f16 scales (2.125 / 4.125), so
compare in G weights/s.

| codec | gate_up 1024x2048 | down 2048x512 | best config |
|---|---|---|---|
| raw read (roof) | 425 GB/s (97% of 437) | 411 GB/s | — |
| **q4s** 4-bit magic unpack | **703 Gw/s, 373 GB/s (85%)** | **694 Gw/s, 369 GB/s** | wave32, LPR 32/16, ROWS 1 |
| **u2** uniform 2-bit | **824 Gw/s** (~50% at 2.125 bpw) | **698 Gw/s** | wave32, ROWS 2 |
| **pv2** 2D pair-VQ, 16 entries | **793 Gw/s** | **748 Gw/s** | wave32, ROWS 2 |
| n2 cubic 4-level codebook | 759 Gw/s | 659 Gw/s | wave32, ROWS 2 |
| p36 today: IQ2_S/IQ2_XXS decode (in-model profile) | ~590 Gw/s | ~207 Gw/s (incl. route sum) | `moe_*_decode_iq2s*` |

Gates: q4s >= 70% **PASS**. 2-bit tier >= 60% **missed (~50%)**, but every
2-bit BCQ codec is 1.3-1.4x (gate_up) and 3.2-3.6x (down) faster than the IQ2
kernels p36 runs now.

### What set the numbers (measured, keep for later work)

1. **Clock warm-up.** The SMU governor targets 50-65% load; 40 short warm-up
   dispatches (and a CPU check inside the warm-up) left it at 500-1500 MHz and
   the same config read 21-37 us. Time-based 1.5 s chained warm-up fixes it.
   A "TLB jump" effect seen before the fix was this artifact, not TLB.
2. **x loads, not decode, cap the 2-bit codecs.** Every 2-bit codec (lookup or
   arithmetic) sat at ~560 Gw/s; with constant x, u2 ran 1240 Gw/s. Caching the
   lane's x slice in registers across 2 rows: u2 571 -> 824, pv2 571 -> 793.
3. **ds_bpermute is not the limit** once x is fixed: pv2 is within 4% of u2.
   (Under wave64 a full-wave shuffle becomes a waterfall loop; pin wave32.)
4. Rejected: 4 independent f16 accumulators (no speed change); x staged in LDS
   per workgroup (slower everywhere: 4 KB per 8-16 rows plus a barrier);
   ROWS >= 4 (register pressure).

### Next levers for the 2-bit tier

- One dispatch for gate+up (same x): 2x the rows per x load for free.
- Wider x reuse: LPR 16 lanes per row with 4 rows per wave keeps 16-lane x slices.
- Decide u2 vs pv2 by quantization error in P0.3 (speed is equal).
