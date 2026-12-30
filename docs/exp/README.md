# Experimental pool

A model over several boards: a coordinator runs the first layers, and a `p36-qstage` worker on each other board runs the next ones. Off by
default: without the flag nothing of it is compiled, and the programs are the ones of the main tree.

    make P36_EXPERIMENTAL_POOL=1 p36-qstage     # the same make in its own folder, build-exp/on
    make P36_EXPERIMENTAL_POOL=1 check          # the tests of the main tree
    make P36_EXPERIMENTAL_POOL=1 check-exp      # the tests in tests/exp, no GPU and no model needed

`rm -rf build-exp` removes the folder.

## What this part has

The build flag, the wire protocol, the worker, and the coordinator in `p36-server`, with one model: Qwen3.8-Flash-Next (QFN) as Gyro-S, on Vulkan,
on two or more boards. The requests run through the scheduler of `--qpool`.
Images, draft models, chats on disk and BCQ files do not run over this pool. The server refuses the options for them.

| path | content |
|---|---|
| `src/exp/exp.mk` | build rules and tests, included once by the Makefile |
| `src/exp/tree.mk`, `scripts/exp/tree.sh` | the separate build folder, a tree of links to the source |
| `src/exp/pool/p36_qstage_proto_v3.h` | the wire protocol |
| `src/exp/pool/p36_qstage.c`, `p36_qstage_io.h` | the worker `p36-qstage`, and its socket with two threads |
| `src/exp/pool/pool_awake.h`, `pool_awake.inc` | waiting for the other boards without sleep, in `src/p36_rpc.c` |
| `src/exp/pool/pool_chain.inc` | the coordinator: connections, steps under way, marks. It knows only the calls of `p36x.h` |
| `src/exp/pool/pool_client.inc` | the sessions of `src/p36.c` on this coordinator |
| `src/exp/pool/pool_server.inc` | the options and the start in `p36-server` |
| `src/exp/p36x.h` | the engine calls of the pool |
| `src/exp/pool/pool_stage.inc` | these calls for a QFN model |
| `src/exp/qfn/qfn_model.inc` | the check of a QFN file, and the loader. It reads only the own layers |
| `src/exp/qfn/qfn_table.inc` | the reader of the n-gram table |
| `src/exp/qfn/qfn_runtime.inc` | the memory of a chat, the loop over the layers, the marks to go back to |
| `src/exp/p36x_hook.h`, `p36x_core.h`, `p36x_server.h` | the hooks in `src/core` and `src/server`: `P36X(...)`, one call each, empty without the flag |
| `src/exp/pool/qstage_stand_in.c` | a stand-in for the engine, for the test of the worker without a GPU |
| `tests/exp/test_pool_awake.c` | a wait stays awake after a frame, and only then |
| `tests/exp/test_qstage_wire.c` | the frame checks |
| `tests/exp/test_qstage_worker.c` | the worker with the stand-in, over TCP on one host: one worker, and two in a chain |
| `tests/exp/test_pool_chain.c` | the coordinator with one to four of these workers: two chats at once, going back, a worker that dies and comes back |
| `tests/exp/test_qfn_model.c` | header, tensor list, table reader, own layers and refusals, on small made-up files. With `--gpu`, not in `check-exp`: the state of 12 layers is right after a way back |
| `tests/exp/qfn_layers.c`, `qfn_reference.*` | every layer against the original program, on real weights |
| `tests/exp/pool_text.c`, `pool_one_board.sh` | the text of a small real file over the pool against its text in one process |

## Gyro experts

The first part of Qwen3.8-Flash-Next Gyro-S: its weight formats TQK6 and TQK7, and the routed experts on Vulkan, 2560 to 640 to 2560, up to 512 experts.
The public file has TQ1_0 in its name, but holds TQK6 and TQK7. This is not the `ptq1_0` of main. Gyro-L has other formats and is not supported.

| path | content |
|---|---|
| `src/exp/qfn/p36_qfn_experts.h`, `qfn_experts_vk.inc` | load a layer, run a step |
| `src/exp/qfn/p36_trellis.h` | the formats: decoder for the CPU, and the move into the [layout of the kernels](TQK_REPACK_LAYOUT.md) |
| `src/exp/qfn/trellis_core.inc` | the check of a file with these formats |
| `vulkan/exp/` | the kernels, and the codebook for them and for C |
| `tests/exp/test_qfn_experts.c`, `vectors/` | the test, and known numbers from the library of the authors of the formats |

| tokens in a step | gate and up | down |
|---|---|---|
| 1 to 16 | `moe_gate_up_tqk6_rp_decode_h32` | `moe_down_tqk7_rp_decode` |
| 17 and more | `qfn_pf_expert_rows` | the same file, built for down |

Up to 16 tokens a row does not depend on the other rows of the step, and all sums are in fp32. From 17 tokens the rows that use the same expert share
its weights, and x goes through fp16: the known numbers hold within 0.001 of the largest value, not 0.00001.

There is no switch and no slow path: other sizes or types, or a GPU without fp16 or a subgroup size of 32, are refused with a message.

The test needs no model. Without options it needs no GPU and is part of `check-exp`. On a board, about 1.2 GB:

    make P36_EXPERIMENTAL_POOL=1 tests/test_qfn_experts
    cd build-exp/on
    ./tests/test_qfn_experts --gpu                  # every kernel against known numbers, and faults that must be found
    ./tests/test_qfn_experts --speed --kernels      # one full layer: time of a call, and GPU time of each kernel

## The other parts of a QFN layer

`src/exp/qfn/p36_qfn_kernels.h` has one call for each part of a Qwen3.8-Flash-Next layer, `qfn_kernels_vk.inc` runs them on Vulkan. Weight types are
those of Gyro-S. One token, and steps of 2 to 512 tokens, have kernels of their own:

| part | one token | more tokens |
|---|---|---|
| Q5_K and Q6_K products | `qfn_dense_decode` | `dense_q5k_mmq_t8`, `dense_q6k_mmq_t32`, large Q6_K: `dense_q6k_mmq_f32acc` of the main tree |
| Q8_0 products | `matmul_q8_0_r4`, or main | from 32 tokens `matmul_q8_0_mm_t8` and `matmul_q8_0_mm_f16_f32acc`, below main |
| mixer of the four streams | `qfn_hc`, `qfn_hc_collapse` | the same |
| n-gram block | `qfn_ngram` | the same |
| delta net | `qfn_delta_step`, `qfn_norm_gate` | main, `qfn_norm_gate` |
| index of the attention | `qfn_index`, `qfn_index_score_1` | `qfn_index`, `qfn_index_score` from 4 tokens |
| the 512 best groups | `qfn_select_wide`, up to 16 tokens | `qfn_select`, above 16384 tokens of text `qfn_select_radix` |
| attention, sparse | `qfn_attn_split` and `qfn_attn_join`, up to 4 tokens | `qfn_attn_rows` |
| attention, up to 2048 tokens of text | main | main |
| router, shared expert | `qfn_router_pair`, `router_topk_512` | main, `router_topk_512` |

All sums are in fp32, and the state of the delta net is fp32. The rows go through fp16 into the products with K-quants. From 2 tokens the
K-quant weights do too, as in the main tree.

    make P36_EXPERIMENTAL_POOL=1 tests/test_qfn_kernels
    cd build-exp/on
    ./tests/test_qfn_kernels --gpu                  # every part against f64 code on the CPU, texts of up to 60000 tokens, about 1 GB
    ./tests/test_qfn_kernels --speed --kernels      # time of each part, and GPU time of each kernel, about 2 GB

Like the test of the experts it needs no model, and without options no GPU.

## Is OFF still main?

    scripts/exp/off_meter.py . COMMIT_OF_MAIN . --objects

It preprocesses and compiles every `src/*.c` of both trees, with and without the GPU, and compares text and objects. It also compares the
shaders, tests, scripts and third-party files, and the commands of `make all check cpu`. The last line is `RESULT: OFF IS MAIN`, or it is not.

## The worker

    p36-qstage worker --model FILE --cut A [--end B] --listen IP:PORT [--ctx N] [--ple-file TABLE]

It loads and runs layers [A,B) for one coordinator at a time. Every board needs the model file. There is no authentication and no encryption: listen on a trusted network only.

## Run QFN on two or more boards

One model file and the file of the n-gram table, for example

- `Qwen3.8-Flash-Next-Gyro-S-TQ1_0-noPLE.gguf` from [agentionai/Qwen3.8-Flash-Next-Gyro-GGUF](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF)
- the table from the same repository, or `Qwen3.8-Flash-Next-PLE-IQ4_NL.gguf` from [Delgon/Qwen3.8-Flash-Next-PLE-GGUF](https://huggingface.co/Delgon/Qwen3.8-Flash-Next-PLE-GGUF)

Every board needs the model file and the same build. Only the board with layer 1 needs the table: board 1, if the first cut is 2 or more. The
model has 48 layers. Three boards:

    ./p36-qstage worker --model FILE --cut 12 --end 30 --listen IP2:9000        # board 2
    ./p36-qstage worker --model FILE --cut 30 --listen IP3:9000                 # board 3
    ./p36-server --vulkan -m FILE --ple-file TABLE --ctx 131072 --batched-session 3 \
        --pool-connect IP2:9000,IP3:9000 --pool-cut 12,30        # board 1

With other numbers of boards start one worker for each, and give one address and one cut for each, in the order of the layers. The order of the starts does not matter: the server waits for the workers,
120 seconds or `--pool-budget-s`. K and V are Q8_0 without an option, other types are refused. The context comes from the server, the workers need
no `--ctx`. The cuts are the first layers of the workers. Choose them so that every board has room for its layers and for the KV cache of all
sessions.

- The table stays on the drive, and every token reads 16 rows from random places. Put it on an NVMe drive. On another drive without moving parts it
  runs slower and prints a warning, on a rotating disk it is refused.
- `--ple-file` goes before a table inside the model file. A model in several parts (`-00001-of-00002.gguf`) is not supported: one file, and the table.
- A copy with holes, as an unfinished download leaves it, is refused if the holes are in the layers of this board or in the table.
- The very first request after a new build is slow, because the driver compiles the shaders. It keeps them, later starts do not wait.
- Up to 8 sessions. Each user gets the next token as soon as it is there, and a long prompt runs in slices between these steps.
- The next prompt of a chat goes on from the last common mark. There are three: behind the system prompt, in front of the last question of the
  user, and behind that question or the last result of a tool. So a chat may leave out old reasoning, or change its last question. The same
  prompt again reads the few tokens that open the answer, or up to 127 more when an older mark is that close: then no new one is set.
  A mark takes about 2.5 MB of memory per layer and session.
- The steps of a prompt depend only on the prompt and on what is cached, never on other users, and so does the text.
- A worker that stops: running requests fail, and `/health` says `"qpool":"broken"`. Start the worker again. The next prompt connects to
  it and is computed from its start.
- `P36_RPC_SPIN_US=N` (0 to 100000, default 50000): while a chat writes, a board waits for the next step without sleep. That costs up to two
  busy CPU cores per board, on board 1 up to one for each worker. N microseconds after the last frame they rest. 0 = always sleep, then each token takes longer.
- `P36_QPOOL3_WINDOW=N` (0 to 8, default 3): how many prompt steps are under way besides the one on board 1. 3 was chosen with
  three boards, more boards may want more.
- `P36_SERVER_CONT_PREFILL_CHUNK=N`: tokens of one slice. The default is one prefill step, 512 for this model.

## Tests with real weights on one GPU

The whole model does not fit one board. `qfn_cut.py` makes a file of 3.5 GB with the first 4 layers and the head, from paths or links. It reads
only what it needs. The text of such a file makes no sense, but every kind of layer is in it.

    scripts/exp/qfn_cut.py MODEL TABLE cut.gguf
    make P36_EXPERIMENTAL_POOL=1 p36-qstage tests/pool_text tests/qfn_layers
    cd build-exp/on

**The original.** `qfn_reference.cpp` runs the same tokens through the original program on the CPU and writes the numbers behind every layer. How to
build it is in its first lines. `qfn_layers` compares: rounding stays below its limits, a missing step of the calculation does not.

    ./tests/qfn_layers cut.gguf short.ref long.ref

**The pool.** Worker and test program run on the same GPU, each loads only its own layers. The text must be that of one process.

    tests/exp/pool_one_board.sh cut.gguf                # all steps
    tests/exp/pool_one_board.sh cut.gguf whole two      # or some: whole, repeat, two, drafts, three, four, five
    CUTS="1 2 3" tests/exp/pool_one_board.sh cut.gguf whole four          # four processes. For five make a file with --layers 8

`drafts` puts wrong rows into some steps and drops them again. A step of three rows uses other kernels than a step of one row, so its text can
differ from the one without drafts by rounding. The step runs twice, with different wrong rows: if something of them stayed in the state, the two
texts would differ.
