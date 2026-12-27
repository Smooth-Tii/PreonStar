# Sampled MTP on a BC-250

## Scope

Base `2c8ec64`, Qwen4-35B-A3B BCQ v3.0, Vulkan, 102400 context, Q8_0
K and V, prefill chunk 1024, draft 5, margin 1.0, vision nonresident and
a 320 MiB BCQ VRAM block. Both servers logged MTP timing. HTTP chat
requests used fixed seeds, no prompt or disk cache, top-k 20, top-p 0.95
and min-p 0. Greedy and prompt controls ran separately.

Each process ran three warm-ups and one complete untimed pass of the
sampled workload. These are warm decode measurements. Process starts
and loading the weights are excluded. The 16 request/seed combinations
include Korean conversation and long answers, code and JSON. Repetitions
of the same inputs measure runtime variation. They are not independent
quality samples. Rates below use the server's predicted token count divided
by decode seconds, aggregated within a run. Paired changes use the median
of the individual ratios on the same request, seed and pass.

At T=1, A–B–B–A produced 120.01, 123.23, 123.14 and 120.09 tokens/s
in chronological order (A = base). All 32 matched pairs were faster
on B. None of the timed T=1 requests incurred a major page fault.
Content, reasoning, finish reason and token count matched on all 32
sampled and 20 greedy pairs. A greedy control incurred page faults on
the first run. No speed claim for greedy decoding or prefill.

| T=1 workload | Pairs | Base tok/s | Change tok/s | Median paired gain |
|---|---:|---:|---:|---:|
| Korean chat | 12 | 97.17 | 100.37 | +3.44% |
| Long Korean answers | 12 | 110.89 | 114.36 | +3.05% |
| Code | 4 | 152.51 | 153.46 | +0.61% |
| JSON | 4 | 168.64 | 171.05 | +1.41% |
| Combined | 32 | 120.05 | 123.19 | +2.92% |

Estimated full-row reads per MTP cycle fell from 0.894 to 0.415. The
estimate uses the integral number of 970 KiB rows in each cycle's
readback counter. This small, warm run on one machine cannot establish a
general decode speedup. Code and JSON individually missed the local 2%
threshold. Only two process runs per build were timed.

## Numerical checks

`tests/test_spec_pack` models the pack on the CPU. It checks token IDs,
top-1 and probability bits against the full-row implementation whenever a
pack is accepted. It also exercises capacity, ties, non-finite inputs,
top-p and min-p boundaries, repeats in the history or draft, and a mixed
two-row verification with the bonus token and next RNG state.

A separate local comparison ran the original and revised decoders on the
same 320 rows and 20 parameter sets used in the test. Of 6,400 cases,
the original decoder requested 1,136 full rows and accepted one incorrect
distribution (T=1, k=64, p=0.95, row 9). The new one requested 962 full
rows and matched all 5,438 accepted distributions. This fixture mix is
deliberately adversarial. The counts are not production fallback rates.

The top-p and min-p checks bound the omitted weights and the FP32 sum,
then compare opposite ends of the interval for min-p. If the kept prefix
can change, the pack is discarded. With top-p disabled and min-p enabled,
the extra room for normalization costs reads (2 to 79 full rows in those
640 cases). Nonzero frequency penalties can also cost reads after a repeat:
the GPU's count times penalty can round differently from repeated CPU
subtraction. The target uses raw rows from the first repeat. The proposal
uses the distribution that actually generated the draft.

No shader, KV format, greedy path or all-vocabulary sampling change.
The CPU fixture does not cover every device's floating-point behavior.
