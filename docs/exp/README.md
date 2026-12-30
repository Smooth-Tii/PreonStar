# Experimental pool

A model over several boards: a coordinator runs the first layers, and a `p36-qstage` worker on each other board runs the next ones. Off by
default: without the flag nothing of it is compiled, and the programs are the ones of the main tree.

    make P36_EXPERIMENTAL_POOL=1 p36-qstage     # the same make in its own folder, build-exp/on
    make P36_EXPERIMENTAL_POOL=1 check          # the tests of the main tree
    make P36_EXPERIMENTAL_POOL=1 check-exp      # the tests in tests/exp, no GPU and no model needed

`rm -rf build-exp` removes the folder.

## What this part has

The build flag, the wire protocol and the worker. There is no coordinator in the server yet, and the worker has no real model yet: it runs a
small stand-in that computes checkable rows, and it refuses every other file. The server hooks and the first model come in the next part.

| path | content |
|---|---|
| `src/exp/exp.mk` | build rules and tests, included once by the Makefile |
| `src/exp/tree.mk`, `scripts/exp/tree.sh` | the separate build folder, a tree of links to the source |
| `src/exp/pool/p36_qstage_proto_v3.h` | the wire protocol |
| `src/exp/pool/p36_qstage.c` | the worker `p36-qstage` |
| `src/exp/pool/qstage_stand_in.c` | the stand-in model, behind the engine calls in `src/exp/p36x.h` |
| `tests/exp/test_qstage_wire.c` | the frame checks |
| `tests/exp/test_qstage_worker.c` | the real program over TCP on one host: one worker, and two in a chain |

## Gyro experts

The first part of Qwen3.8-Flash-Next Gyro-S: its weight formats TQK6 and TQK7, and the routed experts on Vulkan, 2560 to 640 to 2560, up to 512 experts.
**No model runs with it yet, the layers around them come next.** Its file still ends with a message of main: `block_count=40, got 48`.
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

## Is OFF still main?

    scripts/exp/off_meter.py . COMMIT_OF_MAIN . --objects

It preprocesses and compiles every `src/*.c` of both trees, with and without the GPU, and compares text and objects. It also compares the
shaders, tests, scripts and third-party files, and the commands of `make all check cpu`. The last line is `RESULT: OFF IS MAIN`, or it is not.

## The worker

    p36-qstage worker --model FILE --cut A [--end B] --listen IP:PORT [--ctx N]

It runs layers [A,B) for one coordinator at a time. There is no authentication and no encryption: listen on a trusted network only.
