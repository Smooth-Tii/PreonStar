#!/usr/bin/env python3
"""Write a tensor-less GGUF that points at a BCQ model directory.

UIs that drive llama.cpp (Unsloth Studio, ...) only route `.gguf` files to
llama-server; a BCQ directory goes down their PyTorch path instead.  This
writes `<dir>.gguf` (or OUT): metadata only, with `p36.bcq_dir` as the FIRST
key, which compat/llama-server reads and swaps in for `-m`.  The other keys
are the ones such UIs read for display and sizing (architecture, name,
context, layers, chat template).

Usage: scripts/bcq_gguf_pointer.py BCQ_DIR [OUT.gguf]
"""
import json
import os
import struct
import sys

GGUF_U32, GGUF_STRING = 4, 8


def kv_str(key, val):
    k, v = key.encode(), val.encode()
    return (struct.pack("<Q", len(k)) + k + struct.pack("<I", GGUF_STRING)
            + struct.pack("<Q", len(v)) + v)


def kv_u32(key, val):
    k = key.encode()
    return struct.pack("<Q", len(k)) + k + struct.pack("<II", GGUF_U32, val)


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    d = os.path.realpath(sys.argv[1])
    with open(os.path.join(d, "bcq.json")) as f:
        man = json.load(f)
    tc = man.get("text_config", {})
    arch = man.get("arch", "bcq")
    kvs = [kv_str("p36.bcq_dir", d),  # must stay first: the shim reads only key 0
           kv_str("general.architecture", arch),
           kv_str("general.name", os.path.basename(d)),
           kv_u32(arch + ".context_length", int(tc.get("max_position_embeddings", 262144))),
           kv_u32(arch + ".block_count", int(man.get("n_layers", tc.get("num_hidden_layers", 0))))]
    tpl = os.path.join(d, "chat_template.jinja")
    if os.path.exists(tpl):
        with open(tpl) as f:
            kvs.append(kv_str("tokenizer.chat_template", f.read()))
    out = sys.argv[2] if len(sys.argv) == 3 else d.rstrip("/") + ".gguf"
    with open(out, "wb") as f:
        blob = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs)
        f.write(blob + b"\0" * (-len(blob) % 32))  # pad to the default data alignment
    print(out)


if __name__ == "__main__":
    main()
