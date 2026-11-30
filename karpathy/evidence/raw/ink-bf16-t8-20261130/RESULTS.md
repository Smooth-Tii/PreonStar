# Inkling-2 bf16 prefill matmul: 8 tokens per workgroup (2026-11-30)

## What was wrong

`matmul_bf16` dispatched one 256-thread workgroup per (row, token) and reduced
the row with an 8-step barrier tree. For a 2304-wide row each lane does about
nine MACs between two full-workgroup barrier reductions, so the kernel is
latency bound, not bandwidth bound: it moved 5.4 GB of L2-resident traffic per
1024-token chunk in 144 ms, i.e. 37 GB/s.

GSQ-RCO-IQ3_S stores `attn_rel.weight` (2304x384) and `attn_sink_proj.weight`
(2304x24) as BF16, 48 of each per logical layer, so the kernel fired 393k
workgroups per 1024 prefill tokens and cost 9.4% of GSQ prefill (268.9 ms of
2864.8 ms of GPU time at ctx 2048). MiniPlus-R2 keeps `attn_rel` in Q6_K and
never calls it: R2 is the null control.

## Change

`vulkan/matmul_bf16.comp` gained a `P36_BF16_TOK` build (`vulkan/matmul_bf16_t8.spv`,
`-DP36_BF16_TOK=8`), selected in `p36_vk_matmul_dense` when `n_tok >= 8`, behind
`P36_VK_BF16_T8` (default on). One workgroup serves eight tokens of a row: the
weight word is loaded once and reused, the grid shrinks 8x. Per-token arithmetic
order and the 256-way reduction tree are unchanged, so outputs are bit-identical.

## Numbers

Control = the tree before the change, candidate = after. Same binary otherwise,
each pinned to its own `vulkan/*.spv` via `P36_SHADER_DIR`.

Profiled 2048-token prefill (`P36_VK_PROF_TIMELINE` + `P36_VK_PROF_KERNEL`):

| | control | candidate |
|---|---:|---:|
| `matmul_bf16` / `matmul_bf16_t8` | 272.3 ms | 115.9 ms |
| total GPU kernel time | 2897.0 ms | 2705.7 ms (-6.60%) |
| p36-bench prefill, same runs | 669.78 t/s | 740.43 t/s |

Interleaved C-K-C, ctx 2048, tg128 (`ab-e1.csv`):

| arm | prefill t/s | decode t/s |
|---|---:|---:|
| GSQ control | 679.44 / 682.19 / 681.43 | 79.11 / 77.72 / 79.42 |
| GSQ candidate | 725.65 / 713.41 / 728.02 | 78.29 / 79.36 / 79.43 |
| R2 control | 734.69 / 753.04 / 742.18 | 77.65 / 77.73 / 77.37 |
| R2 candidate | 739.73 / 747.75 / 739.83 | 77.59 / 77.61 / 74.49 |

GSQ prefill median 681.43 -> 725.65 (**+6.49%**), minimum candidate 713.41 beats
maximum control 682.19: clean separation at the 1.25% gate. GSQ decode +0.32%,
noise, and the path is not reached at `n_tok == 1`. R2 prefill -0.33% and decode
unchanged, as expected for a null control.

Prefill-only ladder 2048..32768, last interval (16384 -> 32768):
GSQ 381.29 -> 390.23 (+2.34%), R2 394.69 -> 395.36 (+0.17%).

## Parity

Frontier logits (`p36-bench --dump-frontier-logits-dir`, frontiers 2048/4096/8192)
md5-identical between the arms on both models:

    gsq 2048 a35a742f3eb94eabf6c37185d0a379f9
    gsq 4096 4bd88ec631f45edc7e975d9e62da3200
    gsq 8192 c685a620b09e4e311a3102db81b89dda
    r2  2048 c7f4acbc27462826c06bca31ef8562b3
    r2  4096 025e27e9294c05d031dbafb8eba0df39
    r2  8192 8483f093663fabcb31eee6d9516e02ae

## Where the remaining time is

At ctx 2048 the GSQ profile is now MoE GEMMs (55.6% of GPU time, ~7.9 TFLOPS,
at the instruction limit of their dequant + f32-FMA mix), projections 24.6%,
attention 7.8%. Attention is the only term that grows with context: 26.0% of a
0->32768 prefill, and 76% of the whole 2k->32k per-chunk growth (full-attention
layers cost ~100 ms each per 1024-token chunk at pos0 31744, ~4.1 TFLOPS versus
~6.5 for the GEMMs). That is the next lever for long-context prefill.
