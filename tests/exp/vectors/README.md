# Known vectors for the trellis formats TQ2_T, TQK6 and TQK7

The expected numbers come from the library of the authors of the formats, not from PreonStar:
https://github.com/agentionai/llama.cpp at `dc255f2a4b6e4211b555b0c05260b2523281f314` (MIT).

| file | bytes | content |
|---|---|---|
| `tq_blocks.bin` | 5,760 | 64 blocks TQ2_T (34 bytes each), 64 TQK6 (26), 64 TQK7 (30), out of their `tests/data/tq2t_ref.bin`, `tqk6_ref.bin`, `tqk7_ref.bin` |
| `gyro_ffn.bin` | 51,632 | one expert FFN with real weights: input, every step between, output |
| `make_tq_vectors.cpp` | | makes both files, uses only their library |
| `fetch_gyro.sh`, `gyro_parts.txt` | | gets the 317 KB of real weights from the public file, by byte range, with sha256 |

## tq_blocks.bin
One block holds 128 weights. The expected values are the last 32,768 bytes of each `*_ref.bin` (64 x 128 f32). Their sha256:

| type | sha256 of the 32,768 bytes |
|---|---|
| TQ2_T | `25739a091d794598dfd95863fc1eb033d39b8a0b072fb45caa0f582b372750ad` |
| TQK6 | `543f72268d8ba6430b7825e458a78b47d5b8cf762ff9db53e2708c2436b5485d` |
| TQK7 | `39873fb45f34729f785ae60c8dc84ee210fb8a5c3e3faf3c2ec422eb5180836e` |

## gyro_ffn.bin
Layer 0 of `Qwen3.8-Flash-Next-Gyro-S-TQ1_0-noPLE.gguf`, a small cut: 256 of 2560 inputs, 128 of 640 inner rows, 128 of 2560 outputs.
Experts 0 and 1 of the file are experts 0 and 511 of the model. The input is made up. Little endian, in this order:

| part | type | shape (last index runs fastest) |
|---|---|---|
| gate, up | TQK6 | 2 experts, 128 rows, 2 blocks (each 13,312 bytes) |
| down | TQK7 | 2 experts, 128 rows, 1 block (7,680 bytes) |
| signs of the input, signs of the inner rows | int8 | 256, 128 |
| selected experts | int32 | 3 tokens, 2 |
| router weights | f32 | 3 tokens, 2 |
| x, x rotated | f32 | 3 tokens, 256 (each) |
| silu(gate) * up, the same rotated | f32 | 3 tokens, 2 experts, 128 (each) |
| down, before the router weight | f32 | 3 tokens, 2 experts, 128 |
| output | f32 | 3 tokens, 128 |

A cut of an expert gives no meaningful text. It checks the arithmetic: block layout, signs before the Hadamard matrix, rotation of both inputs.

**For kernels with a fixed size** (2560, 640, 2560): put the cut at any block position of a full size expert and fill the rest with zero bytes. The
scale of a zero block is 0, so all its weights are 0. The numbers above must appear at the same position, and 0 everywhere else. Move the signs too.

## Make them again
```
git clone https://github.com/agentionai/llama.cpp up && git -C up checkout dc255f2a4b6e4211b555b0c05260b2523281f314
cmake -S up/ggml -B up/build -DBUILD_SHARED_LIBS=OFF -DGGML_OPENMP=OFF -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF && cmake --build up/build
tests/exp/vectors/fetch_gyro.sh parts
g++ -O2 -std=c++17 -Iup/ggml/include tests/exp/vectors/make_tq_vectors.cpp up/build/src/libggml.a up/build/src/libggml-cpu.a \
    up/build/src/libggml-base.a -lpthread -ldl -o make_tq_vectors
mkdir out && ./make_tq_vectors up/tests/data parts out && sha256sum out/*
```
When cmake misses `ggml/ggml.pc.in`, make an empty file with that name. Expected, x86-64 with AVX2 (another CPU may round the last bit differently):
```
28edace21fa0543691b0bbf04c341c57dd7565f194811dfcb48741ee5712050c  tq_blocks.bin
4182e81430bdef7065d7ab345c18ee8eb396285d49cf3a2ebb9d9f1b244116bd  gyro_ffn.bin
```
