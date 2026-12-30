# Expert weights in the layout of the kernels

The kernels for the Gyro experts read whole rows: one lane is one output row, 64 rows are a tile, and each 16-byte load takes 1 KiB without a gap
for the 64 lanes. The file has the blocks of a row one behind the other, each with its scale in front. So `p36x_experts_load` moves the bits once,
when the model loads (`p36x_repack_gate_up` and `p36x_repack_down` in `src/exp/qfn/p36_trellis.h`). No bit changes, there is no second quantization, and
no file is written. Tools that write this layout to a file are not needed.

All numbers are little endian. Row = tile * 64 + lane. A block is 128 weights: one fp16 scale, then the trellis bits.

## gate and up: TQK6, 640 rows of 20 blocks, 6 trellis dwords each

Both matrices are in one buffer. An expert has 665,600 bytes, as in the file. Tile `T` starts at `T * 66560`, block `b` of it at `b * 3328` behind that:

| bytes | content |
|---|---|
| 0 to 3071 | 3 chunks of 1 KiB. Chunk `c`, lane `l` at `c * 1024 + l * 16`: dwords `4c` to `4c + 3` of 12: 6 of gate, then 6 of up |
| 3072 to 3327 | lane `l` at `3072 + 4l`: scale of gate, scale of up in the upper half |

## down: TQK7, 2560 rows of 5 blocks, 7 trellis dwords each

An expert has 399,360 bytes, 384,000 in the file: the last chunk and the last scales are half empty. Tile `T` starts at `T * 9984`:

| bytes | content |
|---|---|
| 0 to 9215 | 9 chunks of 1 KiB. Chunk `c`, lane `l` at `c * 1024 + l * 16`: dwords `4c` to `4c + 3` of 35, block `b` has `7b` to `7b + 6`. The last dword is 0 |
| 9216 to 9983 | 3 chunks of 256 bytes. Chunk `k`, lane `l` at `9216 + k * 256 + 4l`: scale of block `2k`, scale of block `2k + 1` in the upper half, 0 for block 5 |

A layer of 512 experts has 545,259,520 bytes, 1.5 % more than in the file.

## The weights of a block

Step `t` (0 to 31) gives the weights `4t` to `4t + 3`. Its state is 15 bits, from bit `(31 - t) * KB` of the `32 * KB` trellis bits (KB = 6 or 7), and the
bits go round: behind the last comes the first. `h = state * 0x9e3779b1` in 32 bits, then `h >> 21` and `(h >> 10) & 2047` are two places in
`vulkan/exp/trellis_codebook.inc`, each with two weights in fp16. The scale multiplies all.
