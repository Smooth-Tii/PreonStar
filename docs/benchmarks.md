# Benchmarks

How this project measures throughput, how to reproduce a number, and how to
add a row for your own hardware.

Two rules apply to everything below:

1. **A number without its configuration is noise.** Prefill and decode depend
   on context length, KV cache type, quantization, residency mode, and prefill
   chunk width. Every table row records all of them.
2. **A single run is not a measurement.** Run-to-run variance on a shared host
   is large. 33% on a consumer APU is normal. The project accepts changes only
   on interleaved A/B runs, never on one-off numbers.

## What is measured

- **Prefill** -- prompt tokens per second, measured at context frontiers (2048,
  4096, 6144, ... up to the model's limit).
- **Decode** -- generated tokens per second at the same frontiers, after the
  prompt becomes resident.

Both are reported for a fixed token budget so rows are comparable across models
and machines.

## Harness

`p36-bench` drives one model process, slices a fixed prompt at each frontier,
and writes a CSV.

```sh
./p36-bench \
  -m gguf/Qwen3.6-35B-A3B-AntirezExperts-IQ2XXS-gateup-Q2K-down-Q8rest.gguf \
  --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 2048 --ctx-max 32768 --step-incr 2048 \
  --gen-tokens 128 \
  -ctk q8_0 -ctv q4_0 \
  --csv docs/research/speed-bench/bc250.csv
```

The bundled story prompt tokenizes to 34392 tokens, so 32768 is the last
complete 2048-token frontier.

Flags that change what the numbers mean -- record them with the result:

| flag | meaning | default |
|---|---|---|
| `-ctk` / `-ctv` | KV cache type for keys / values: `f16`, `q8_0`, `q4_0` | resident GPU: `q8_0` / `q4_0`. CPU: `f16` |
| `--prefill-chunk` | GPU graph prefill width | auto (resident GPU resolves to 1024) |
| `--ssd-streaming` | stream experts from disk instead of full residency | off |
| `--think` / `--nothink` | thinking mode changes the generated token distribution | `--think` |
| `--backend` | `vulkan`, `cpu` | `vulkan` |

```sh
./p36-bench --help        # full list, including the measured cost of each tradeoff
```

Generation is always greedy, runs exactly `--gen-tokens` tokens, and skips EOS
so every row covers the same work. Passing `--gen-tokens 0` benchmarks prefill
only, without snapshot/decode/restore. Each frontier then extends the last
(useful for fast multi-frontier prefill or `--dump-frontier-logits-dir` NLL
sweeps).

For per-kernel GPU timestamp breakdowns, set `P36_VK_PROF_KERNEL=1`. Timestamp
profiling serializes dispatches during decode, so use it only for kernel
attribution and run final end-to-end A/B comparisons without it.

Plot a CSV:

```sh
python3 docs/research/speed-bench/plot_speed.py docs/research/speed-bench/bc250.csv --title "BC-250 Q2 t/s"
```

## A/B protocol

Any change that claims a speedup must be measured against the binary it
replaces, alternating A and B so host drift hits both equally.

```sh
tests/bench_ab.sh ./p36-old ./p36-new gguf/<MODEL>.gguf 7 \
  > docs/research/karpathy/evidence/raw/ab-<slug>.csv 2> ab-<slug>.summary
```

- **7 interleaved reps** minimum.
- **Gate: prefill median gain >= 1.5%** (`P36_AB_MIN_GAIN`) to keep a change.
- **Noise floors**: MoE prefill 3.4%, dense 27B prefill 0.7%, decode up to
  9.4%. A result below the floor is not a result.

The rejection ledger in docs/research/karpathy/AlreadyTried.md records ideas already
measured and dropped. Read it before benchmarking an idea that sounds new.

## Result table

Copy this block into a PR or a new file under `docs/research/speed-bench/` and fill every
field. **Do not add a row with unknown hardware or an unstated KV cache type.**

```markdown
| Device | CPU / RAM | GPU CUs | Memory | Bus | Model | Params (active) | Quant | Residency | KV cache | Prompt | Prefill t/s | Decode t/s |
|---|---|---|---:|---:|---|---|---|---|---|---:|---:|---:|
| <device> | <cpu> / <ram> | <n> | <gb> <type> | <bits> / <GB/s> | <model> | <total>B (<active>B) | <quant> | resident | q8_0 / q4_0 | 2048 | <n> | <n> |
```

### Reference results -- BC-250

One BC-250 (16 GB GDDR6 unified, 40 CUs, RADV), greedy decoding, Q8_0 K / Q4_0
V cache, one process at a time. **The GPU governor must be running**
(`systemctl is-active cyan-skillfish-governor-smu`). When it is stopped, the
same build reads about 20-28% slower and looks like a regression.

| Model | Context | Measurement | Result | Date / source |
|---|---:|---|---:|---|
| Qwen4-35B-A3B BCQ-M (SealKV K4V2, 64K) | 2048 | `p36-bench` prefill (`chunk=1024`) / plain `tg128` / MTP `d5 m1.0` | **957 (974 plain) / 105.3 / 194.2 t/s** *(R4: 196.3, R3: 197.6)* | 2026-12-21, `p36-bench` |
| | 256×6 | `p36-server` sampled chat MTP (temp 0.6, top-p 0.95, top-k 20) | **149.0 med / 152.6 mean t/s** *(0 loops)* | 2026-12-21, `p36-server` |
| | 43075 | `p36-server` 3-needle retrieval (MTP on, SealKV K4V2) | **3/3 exact**, 42.1 s (405 MiB free, R4) | 2026-12-21, `p36-server` |
| Sage-A1.5 NanoPlus-V2.1 (Qwen3.6-35B-A3B finetune) | 4096 | warm 2048-tok prefill / tg128 | **985-1105 / 118.2 t/s** (cold first frontier ~450-550) | 2026-11-24, `p36-bench` |
| Inkling-2-Mini MiniPlus-R2 (`Q4_1` KV) | 2048 | 0→2k prefill (`chunk=1024` / `2048`) / tg128 | **792.7 / 859.0 t/s** (+8.4%) / **78.9 t/s** | 2026-12-02, `p36-bench` (PR #5) |
| | 8192 | 2k→8k prefill (`chunk=1024` / `2048`) / tg128 | **669.9 / 731.1 t/s** (+9.1%) / **76.4 t/s** | 2026-12-02, `p36-bench` (PR #5) |
| | 32768 | 0→32k prefill (`chunk=1024` / `2048`) / tg128 | **559.4 / 602.0 t/s** (+7.6%) / **70.8–71.5 t/s** (`370 MiB` KV) | 2026-12-02, `p36-bench` (PR #5) |
| | 65536 | 0→64k prefill (`chunk=1024`) / tg128 | **453.0 / 64.1 t/s** (`690 MiB` KV) | 2026-12-02, `p36-bench` (`08b0010`) |
| | 4096 | `p36-server --batched-session 4`, K=4 gen 128 | **121.5 t/s** sum decode (`102.7 t/s` agg wall) | 2026-12-02, PR #1 |
| Muse-Glimmer-1.5-30B BCQ (dense) | 2048 | 0→2k prefill (`chunk=256`) / tg128 | **180.7 / 22.0 t/s** (3 runs: 178.3–205.4 / 21.7–23.7; the first run was on a cool board) | 2026-12-27, `p36-bench` (`v2026.12.27`) |
| Inkling-2-Mini NanoPlus-V2.1 (`Q4_1` KV) | 2048 | 0→2k prefill (`chunk=1024` / `2048`) / tg128 | **798.5 / 827.3 t/s** (+3.6%) / **85.4 t/s** | 2026-12-02, `p36-bench` (PR #5) |
| | 4096 | 2k→4k prefill (`chunk=1024` / `2048`) / tg128 | **771.6 / 810.4 t/s** (+5.0%) / **85.1 t/s** | 2026-12-02, `p36-bench` (PR #5) |
| | 8192 | 6k→8k prefill (`chunk=1024` / `2048`) / tg128 | **706.6 / 766.0 t/s** (+8.4%) / **82.6 t/s** | 2026-12-02, `p36-bench` (PR #5) |
| | 32768 | 0→32k prefill (`chunk=1024` / `2048`) / tg128 | **549.6 / 591.3 t/s** (+7.6%) / **74.2 t/s** | 2026-12-02, `p36-bench` (PR #5) |
| | 4096 | `p36-server --batched-session 4`, K=1 / K=2 / K=4 | **88.2 / 109.2 / 126.3–127.1 t/s** (+26% K=2, +51% K=4 vs ordered) | 2026-12-02, PR #1 (`0d06e6f`) |
| | 8192 | `p36-server --batched-session 4 --vision`, 3 img + 1 text | **9.82 s** cold / **6.12 s** warm (vs 11.08 / 7.51 s ordered, -18.5% warm) | 2026-12-02, PR #4 (`0d06e6f`) |
| Inkling-2-Mini MiniPlus-V2.1 (`Q4_1` KV) | 2048 | 0→2k prefill (`chunk=1024` / `2048`) / tg128 | **774.7 / 847.5 t/s** (+9.4%) / **83.2 t/s** | 2026-12-02, `p36-bench` (PR #5) |
| | 4096 | 2k→4k prefill (`chunk=1024` / `2048`) / tg128 | **714.7 / 814.7 t/s** (+14.0%) / **82.6 t/s** | 2026-12-02, `p36-bench` (PR #5) |
| Inkling-2-Mini GSQ-RCO-IQ3_S | 2048 | prefill (`matmul_bf16_t8`) | **725.7 t/s** (+6.49% vs 681.4) | 2026-11-30, `a0610a5` |
| | 4096 | `p36-server --batched-session 4`, K=2 gen 48 | **92.7 t/s** sum decode (`2/2 OK`, `IQ1_S`/`Q2_0` native) | 2026-12-02, `2668f01` |
| Axion-1.0-35B (Qwen3.6-35B-A3B finetune) | 1024 | decode, gen 64 | **111.78 t/s** (from ~103.9 at sprint start, bit-identical) | 2026-11-20, [ROADMAP.md](ROADMAP.md) |
| Inkling-2-Mini NanoPlus-V2.1 *(earlier baseline)* | 1024 | pp1024 / tg128 @ 1k / 2k | 655.41 / 77.08 / 76.89 t/s | llama.cpp inkling2 fork: 47.06 t/s |
| Inkling-2-Mini MiniPlus-V2.1 *(earlier baseline)* | 1024 | pp1024 / tg128 @ 1k / 2k | 634.28 / 75.42 / 75.09 t/s | 6.5k needle: 582.61 pp / 66.53 tg t/s |

The 2026-12-01..02 `MiniPlus-R2` sprint (`c8ac8f8`..`08b0010`) added affine
`Q4_1` KV as default (`-41.2%` KV VRAM vs `Q8`, `-68.8%` vs `F16`). It also
added specialized `dense_q6k_mmq`/`dense_q6k_decode` and wave32
`matmul_q8_0_mm_f16`, `blk32` + `far_split` + `kvq4_h` + `4.6 KB` LDS + `wave32`
decode attention (`-27.5%` 32k kernel, `+4.3%` 32k decode, `+7.9%` 64k decode),
and `BQ=16` (`512`-thread, `64` VGPR) prefill attention (`-7.2%` to `-9.1%`
kernel). PRs #1–#5 on 2026-12-02 added native 2–4 row Inkling batched decode
(including vision sessions, ported onto `blk32` decode attention and fixed for
`IQ1_S`/`Q2_0`). They fixed Inkling disk KV checkpoints (`swa_cap=1024` +
reasoning-stripped prefix selection). They also lifted the Inkling prefill
chunk hard clamp to `4096` (with bit-exact `chunk=2048` prefill gains of `+7.6%` to
`+14.0%` using `P36_VK_PREFILL_CHUNK_UNSAFE=1`, `+234 MiB` scratch).
`chunk=4096` is also bit-exact at `+703 MiB` scratch but slightly slower than
`2048`. Earlier post-Nov-24 Inkling commits (`5c08a39` upload re-layout,
`18648e8` attention prefill, `4931f3d` `IQ1_S`/`Q2_0` MoE kernels, `a0610a5`
`matmul_bf16_t8`) are included in the 2026-12-02 builds.

Older Qwen3.6-35B-A3B Q2 imatrix sweep (`docs/research/speed-bench/bc250.csv`,
`--gen-tokens 128`, prefill / decode t/s): 2048 640 / 82, 8192 502 / 75, 32768
244 / 51.

### Qwen4-35B-A3B BCQ-M distributed and CUDA vs Vulkan (2026-12-27)

These measurements test Qwen4-35B-A3B BCQ-M (`packed_qwen4_35b_bcq_m`, `12.435 GiB` GPU weights + `20.27 GiB` PLE n-gram table + `0.27 GiB` MTP head) across two nodes.

- **PC host**: AMD Ryzen 7 5700X, 32 GB DDR4, NVIDIA RTX 3080 10 GiB (`~9.15 GiB` free VRAM), `1 GbE` LAN (`0.185 ms` RTT).
- **Board host**: AMD BC-250 16 GiB GDDR6 UMA (`~14.0 GiB` free, 40 CUs, RADV), `1 GbE` LAN.
- **Common settings**: `-c 8192`, `--prefill-chunk 512`, `-ctk q8_0 -ctv q4_0`, MTP `--mtp-draft 5 --mtp-margin 1.0`, greedy decoding (`temperature=0.0`).

#### Benchmark commands

1. Build the binaries with CUDA support on the PC host.

```sh
make -j"$(nproc)" WITH_CUDA=1 p36-server p36-stage p36-bench p36
```

2. Start the AMD BC-250 worker for Standalone CUDA `A26 s1` (`--range 26 40`).

```sh
./p36-stage --qwen4 --role worker --listen 192.0.2.50 9921 \
  -m ~/bcq-models/qwen4-35b-bcq-m --range 26 40 \
  --ctx 8192 --prefill-chunk 512 --sessions 1 \
  -ctk q8_0 -ctv q4_0 --mtp-draft 5 --mtp-margin 1.0
```

3. Start `p36-server` on the PC host for Standalone CUDA `A26 s1`.

```sh
./p36-server --cuda --host 0.0.0.0 --port 8010 \
  -c 8192 --prefill-chunk 512 -ctk q8_0 -ctv q4_0 --qpool-mtp on \
  -m ~/bcq/packed_qwen4_35b_bcq_m \
  --qpool 192.0.2.50:9921 --qpool-cuts 26
```

4. For Generic Vulkan `A24 s1`, replace `--cuda` with `--vulkan` and set cut `24` (`--range 24 40` and `--qpool-cuts 24`).
5. For Standalone CUDA `A24 s4`, pass `--batched-session 4` on the server and `--sessions 4` on the worker with cut `24`.

#### Throughput measurements (2026-12-27)

| Setup | 4K prefill (`pp4096`) | 5K needle prefill | Short TTFT | `c1` plain | `c1` MTP | `c2` / `c4` agg | PC VRAM used (free) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single AMD BC-250 `s1` / `s4` (ref) | 1,238 t/s (1,115 MTP) | — | — | 103.7 t/s (109.1 `s4`) | 135.4 t/s | 123.0 / 168.5 t/s | — |
| Generic Vulkan + CoopMat `A24 s1` | 2,417 t/s | 2,447 t/s (`2.03 s`) | 191 ms | **107.8 t/s** | 127.9–152.4 t/s | — | 8,713 MiB (1,161 MiB) |
| Generic Vulkan + CoopMat `A22 s4` | 2,217 t/s | — | — | 103.0 t/s | 132.8 t/s | 165.8 / **198.9 t/s** | 8,683 MiB |
| Standalone CUDA `A26 s1` | **2,609 t/s** (2,474 MTP) | **2,752 t/s** (`1.81 s`) | **150 ms** | 100.0 t/s | **134.5–162.0 t/s** | — | 9,451 MiB (423 MiB) |
| Standalone CUDA `A24 s4` | 2,390 t/s | 2,421 t/s (`2.05 s`) | 166 ms | 99.7 t/s | — | **171.4** / 195.2 t/s | 9,561 MiB (313 MiB) |
| Order B `B20 s1` (BC-250 `[0,20)` + PC `--cuda [20,40)`) | — | — | — | — | 147–150 t/s | — | — |

- **Chunk timing (`[0,24)`, 512 tokens)**: Standalone CUDA runs `87.4–100.7 ms/chunk` versus `97.7–112.3 ms/chunk` on Generic Vulkan with `VK_KHR_cooperative_matrix`.
- **Q8R decode GEMV (`--cuda`)**: The 4-row/CTA 2x-unrolled `__ldg` kernel reaches `638.7 GB/s` on RTX 3080 (`98.7%` of raw D2D bandwidth).
- **Parity**: Standalone CUDA (`A26 s1`, `A24 s4`), Generic Vulkan (`A24 s1`), and Order B (`B20 s1`) produce bit-exact `greedy_128` output (`sha12: 8990026cc564`) and pass 50%/95% needle retrieval (`3/3`).

See [distributed-inference.md](distributed-inference.md) for architecture details and full option tables.

### Rebuild before you measure

`make` links six binaries from shared objects, so a route change compiled into
the common objects still leaves stale executables behind. Always rebuild the
whole set and check the clock:

```sh
make -j"$(nproc)"
ls -l p36 p36-server p36-agent
```

A stale `p36-server` does not error. It keeps the old route and reads about 30%
slow, which is indistinguishable from a real regression.

**These are reference points, not guarantees.** They were taken on one board in
one thermal environment, and the board is the variable that moves most. A stock
24-CU part, a different governor, or a warm case will not reproduce them.
Refresh with the harness above before quoting them anywhere.

Streaming from disk trades throughput for the ability to run a larger model on
the same memory. Expect roughly an order of magnitude less prefill and decode.

## Interpreting results

- Prefill falls with context because attention cost grows with sequence length.
  A flat curve means you are measuring something else.
- Decode falls more slowly and is dominated by memory bandwidth, not compute.
  Two devices with the same decode number are usually bandwidth-matched, not
  compute-matched.
- A change that helps prefill and hurts decode (or vice versa) is a tradeoff,
  not a win, unless the project's gate says otherwise.

## KL divergence between two quantizations (`p36-perplexity`)

`p36-perplexity` scores a text the way llama.cpp `perplexity` does (tokens
[n_ctx/2 + 1, n_ctx) of each chunk). Two extra modes compare two quantizations
of the same model without holding both in memory, like llama.cpp
`--kl-divergence-base` and `--kl-divergence`. They use the batched path only,
and `--decode` refuses them.

```sh
./p36-perplexity -m OLD.gguf -f text.txt -c 512 --chunks 50 --kld-save /data/old.kld   # run 1, reference
./p36-perplexity -m NEW.gguf -f text.txt -c 512 --chunks 50 --kld-base /data/old.kld   # run 2, candidate
```

The two options are mutually exclusive. Run 1 stores, for every scored token,
the target id and log-softmax(logits) over the vocabulary as IEEE half floats
clamped to [-40, 0]. File size:

    40 + n_scored_total * (4 + 2 * n_vocab) bytes
    n_scored_total = chunks * (n_ctx - n_ctx/2 - 1)

Run 1 prints this estimate and refuses to start if the output directory has
less room. Run 2 checks magic, n_vocab, n_ctx, chunk count, bos, a hash of the
full token array, and the file size. It aborts with a message on any mismatch.
It then prints mean KLD(base || new) with standard error, median,
90/99/99.9th percentile and max. It also prints the same-top-token percentage
and the RMS delta of the target-token probability. The report includes the PPL
of both runs, their ratio, and the mean NLL difference with standard error. The file format is documented at the
top of `p36_kld.c`. `make test-kld` checks the math (no model, no GPU).

Read the numbers with care:

- A KLD against an older quant measures the difference between two quants. It
  is not fidelity to the original weights. Use a high-precision run for that.
- The KV cache mode (`-ctk`, `-ctv`) must be identical in both runs, as must
  `-c`, `--chunks`, `--bos` and the text. The tool checks the text, `-c`,
  `--chunks` and `--bos`. It cannot see the KV types.
- Stored log-probs are half precision. The stored target NLL carries a relative
  error up to 2^-11, and near-tied top tokens can compare equal. As a result,
  "same top p" is accurate to a fraction of a percent.
