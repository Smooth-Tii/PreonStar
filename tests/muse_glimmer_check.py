#!/usr/bin/env python3
"""Muse-Glimmer on the GPU: the reference top-16 logits of golden_ref.json, and a prompt longer than the 2048-token
sliding window must give the same logits with a 256-token prefill chunk and with a 32-token chunk.
usage: muse_glimmer_check.py MODEL_DIR   (needs ./p36; about 1 minute on a BC-250)"""
import json, os, subprocess, sys, tempfile

MODEL = sys.argv[1]


def top(prompt, k, chunk=None):
    env = dict(os.environ, **({"P36_VK_PREFILL_CHUNK": str(chunk)} if chunk else {}))
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["./p36", "-m", MODEL, "-c", "4096", "--nothink", "-sys", "", "-p", prompt, "-n", "1", "--dump-logprobs",
                        d + "/o.json", "--logprobs-top-k", str(k)], env=env, check=True, capture_output=True, timeout=400)
        return {t["token"]["id"]: t["logit"] for t in json.load(open(d + "/o.json"))["steps"][0]["top_logprobs"]}


fails = 0
ref = json.load(open(MODEL + "/golden_ref.json")) if os.path.exists(MODEL + "/golden_ref.json") else None
if ref:
    got = top("What is the capital of France?", 24)   # more than 16: the last ranks are near ties
    diff = max(abs(got.get(i, 1e9) - v) for i, v in zip(ref["top16_ids"], ref["top16_logits"]))
    print(f"golden top-16: max_diff={diff:.5f}")
    fails += diff > 0.05
text = " ".join(f"Item {i} costs {i * 37 % 101} coins and is in room {i * 53 % 89}." for i in range(150))
a, b = (top(text + " Which room has item 5?", 8, c) for c in (256, 32))
diff = max(abs(a.get(i, 1e9) - v) for i, v in b.items() if v > max(b.values()) - 6)
print(f"window: chunk 256 against chunk 32: max_diff={diff:.5f}")
fails += diff > 0.05
print("FAIL" if fails else "PASS")
sys.exit(fails != 0)
