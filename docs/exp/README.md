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

## Is OFF still main?

    scripts/exp/off_meter.py . COMMIT_OF_MAIN . --objects

It preprocesses and compiles every `src/*.c` of both trees, with and without the GPU, and compares text and objects. It also compares the
shaders, tests, scripts and third-party files, and the commands of `make all check cpu`. The last line is `RESULT: OFF IS MAIN`, or it is not.

## The worker

    p36-qstage worker --model FILE --cut A [--end B] --listen IP:PORT [--ctx N]

It runs layers [A,B) for one coordinator at a time. There is no authentication and no encryption: listen on a trusted network only.
