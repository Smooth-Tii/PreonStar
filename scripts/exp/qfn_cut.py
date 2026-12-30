#!/usr/bin/env python3
"""A small QFN file for tests: the first layers of a public Gyro-S file, with the output head and a short n-gram table.

    scripts/exp/qfn_cut.py MODEL TABLE OUT.gguf [--layers 4] [--rows 2000]     (OUT - is stdout)
    scripts/exp/qfn_cut.py MODEL --list

MODEL and TABLE are paths or https links, for example
    https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF/resolve/main/Qwen3.8-Flash-Next-Gyro-S-TQ1_0-noPLE.gguf
    https://huggingface.co/Delgon/Qwen3.8-Flash-Next-PLE-GGUF/resolve/main/Qwen3.8-Flash-Next-PLE-IQ4_NL.gguf
Only the needed parts are read, about 3 GB for 4 layers. All weights are the ones of the public file. Two things are not: the number of
layers, and the size of the n-gram table. Each of its 16 heads keeps its first ROWS rows, and the header says so. Every program that reads
the sizes from the header (it must) finds the same rows. Such a file writes no sense, it is for comparing two programs layer by layer."""
import argparse
import os
import struct
import sys
import time
import urllib.request

FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}
STR, ARR = 8, 9
# type: weights and bytes of a block. F32, F16, Q8_0, Q5_K, Q6_K, IQ4_NL, BF16, TQK6, TQK7
BLOCK = {0: (1, 4), 1: (1, 2), 8: (32, 34), 13: (256, 176), 14: (256, 210), 20: (32, 18), 30: (1, 2), 145: (128, 26), 146: (128, 30)}
TABLE = "per_layer_token_embd.weight"


class Source:
    """Bytes of a file or of a link."""
    def __init__(self, name):
        self.name, self.url = name, name.startswith("https://")

    def read(self, off, n):
        if not self.url:
            with open(self.name, "rb") as f:
                f.seek(off)
                data = f.read(n)
        else:
            for attempt in range(5):
                try:
                    q = urllib.request.Request(self.name, headers={"Range": f"bytes={off}-{off + n - 1}"})
                    with urllib.request.urlopen(q, timeout=60) as r:
                        if r.status != 206:
                            sys.exit(f"{self.name}: the server sends no parts of a file (status {r.status})")
                        data = r.read()
                    if len(data) == n:
                        break
                except OSError as e:
                    if attempt == 4:
                        sys.exit(f"{self.name}: {e}")
                    time.sleep(2 ** attempt)
        return data


class Header:
    def __init__(self, src):
        self.src, self.buf, self.at = src, b"", 0
        magic, version = self.take("<I"), self.take("<I")
        if magic != 0x46554747 or version != 3:
            sys.exit(f"{src.name}: not a GGUF file of version 3")
        n_tensors, n_kv = self.take("<Q"), self.take("<Q")
        self.kv = {}
        for _ in range(n_kv):
            key = self.string()
            t = self.take("<I")
            self.kv[key] = (t, self.value(t))
        self.tensors = {}
        for _ in range(n_tensors):
            name = self.string()
            dims = [self.take("<Q") for _ in range(self.take("<I"))]
            t, off = self.take("<I"), self.take("<Q")
            self.tensors[name] = [dims, t, off]
        align = self.kv.get("general.alignment", (4, 32))[1]
        self.data = (self.at + align - 1) // align * align

    def need(self, n):
        while len(self.buf) < self.at + n:
            step = max(n, 1 << 22)
            if not self.src.url:
                step = min(step, os.path.getsize(self.src.name) - len(self.buf))
            self.buf += self.src.read(len(self.buf), step)

    def take(self, fmt):
        n = struct.calcsize(fmt)
        self.need(n)
        v = struct.unpack_from(fmt, self.buf, self.at)[0]
        self.at += n
        return v

    def string(self):
        n = self.take("<Q")
        self.need(n)
        s = self.buf[self.at:self.at + n]
        self.at += n
        return s.decode("utf-8", "surrogateescape")

    def value(self, t):
        if t == STR:
            return self.string()
        if t == ARR:
            item, n = self.take("<I"), self.take("<Q")
            return item, [self.value(item) for _ in range(n)]
        return self.take(FMT[t])


def nbytes(dims, t):
    n = 1
    for d in dims:
        n *= d
    if t not in BLOCK:
        sys.exit(f"unknown tensor type {t}")
    per, size = BLOCK[t]
    return n // per * size


def pack_string(s):
    b = s.encode("utf-8", "surrogateescape")
    return struct.pack("<Q", len(b)) + b


def pack_value(t, v):
    if t == STR:
        return pack_string(v)
    if t == ARR:
        item, vals = v
        return struct.pack("<IQ", item, len(vals)) + b"".join(pack_value(item, x) for x in vals)
    return struct.pack(FMT[t], v)


def layer_of(name):
    return int(name.split(".")[1]) if name.startswith("blk.") else -1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("table", nargs="?")
    p.add_argument("out", nargs="?")
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--rows", type=int, default=2000)
    p.add_argument("--list", action="store_true", help="print the header, without the long lists")
    a = p.parse_args()
    m = Header(Source(a.model))
    if a.list:
        for k, (t, v) in m.kv.items():
            print(k, t, (v[0], len(v[1]), v[1][:4]) if t == ARR else repr(v)[:100])
        for name, (dims, t, off) in m.tensors.items():
            print(name, dims, t, off)
        return
    if not a.out or a.layers < 4 or a.layers % 4 or a.rows < 1:
        p.error("MODEL TABLE OUT, and a number of layers that is a multiple of 4")

    n_layer = m.kv["qwen4exp.block_count"][1]
    tab = m if TABLE in m.tensors else Header(Source(a.table))
    dims, ttype, toff = tab.tensors[TABLE]
    row = nbytes([dims[0]], ttype)
    first = m.kv["qwen4exp.ple.head_offsets"]
    size = m.kv["qwen4exp.ple.head_vocab_sizes"]
    heads = len(first[1][1])
    old_first = first[1][1]
    if a.rows > min(size[1][1]):
        sys.exit("the table has fewer rows")

    kv = {}
    for k, (t, v) in m.kv.items():
        if k == "qwen4exp.block_count":
            v = a.layers
        elif t == ARR and k == "prism.hadamard.weight_names":
            v = (v[0], [n for n in v[1] if layer_of(n) < a.layers])
        elif t == ARR and k.startswith("qwen4exp.") and len(v[1]) == n_layer:   # one value per layer
            v = (v[0], v[1][:a.layers])
        elif k == "qwen4exp.ple.head_offsets":
            v = (v[0], [h * a.rows for h in range(heads)])
        elif k == "qwen4exp.ple.head_vocab_sizes":
            v = (v[0], [a.rows] * heads)
        kv[k] = (t, v)

    parts = []                                          # name, dims, type, [(source, offset, bytes)]
    for name, (d, t, off) in m.tensors.items():
        if name != TABLE and layer_of(name) < a.layers:
            parts.append((name, d, t, [(m.src, m.data + off, nbytes(d, t))]))
    parts.append((TABLE, [dims[0], heads * a.rows], ttype,
                  [(tab.src, tab.data + toff + old_first[h] * row, a.rows * row) for h in range(heads)]))

    head = struct.pack("<IIQQ", 0x46554747, 3, len(parts), len(kv))
    for k, (t, v) in kv.items():
        head += pack_string(k) + struct.pack("<I", t) + pack_value(t, v)
    at = 0
    for name, d, t, _ in parts:
        head += pack_string(name) + struct.pack("<I", len(d)) + b"".join(struct.pack("<Q", x) for x in d) + struct.pack("<IQ", t, at)
        at += (nbytes(d, t) + 31) // 32 * 32
    print(f"{len(parts)} tensors, {(len(head) + at) / 1e9:.2f} GB", file=sys.stderr)
    pipe = a.out == "-"
    with sys.stdout.buffer if pipe else open(a.out + ".part", "wb") as f:
        f.write(head + b"\0" * (-len(head) % 32))
        for i, (name, d, t, src) in enumerate(parts):
            for s, off, n in src:
                while n:
                    k = min(n, 16 << 20)
                    f.write(s.read(off, k))
                    off, n = off + k, n - k
            f.write(b"\0" * (-nbytes(d, t) % 32))
            print(f"\r{i + 1}/{len(parts)} {name:40}", end="", flush=True, file=sys.stderr)
    if not pipe:
        os.rename(a.out + ".part", a.out)
    print(file=sys.stderr)


main()
