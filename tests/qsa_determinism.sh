#!/usr/bin/env bash
# qsa_determinism.sh [MODEL] [CTX] - two identical greedy runs must dump byte-identical frontier logits.
#
# Below 2K the QSA indexer has no blocks to select and prefill is deterministic, so CTX=2048 is the PASS control.
# At/above 8K the top-512 block compaction in vulkan/qsa_topk.comp picks ties in atomicAdd order, so the selected
# set changes run to run: the dump differs (measured 2026-12-10 at 8K: same argmax, top-8 order changed, mean |d|
# 0.60 / max 4.8 over the vocab, top-100 mean |d| 1.27). This script is the gate for the deterministic rewrite.
set -u
MODEL=${1:-/home/server/bcq-models/qwen4-35b-bcq-v4a-cal4a}
CTX=${2:-8192}
GUARD=${GUARD:-/home/server/bcq-eval6/bench/preserved/s/990713531489/scratchpad/guarded_run.sh}
cd "$(dirname "$0")/.." || exit 1
D=$(mktemp -d /tmp/qsa_det.XXXXXX)
trap 'rm -rf "$D"' EXIT
for d in a b; do
  mkdir -p "$D/$d"
  bash "$GUARD" "$D/run_$d" 250 -- ./p36-bench -m "$MODEL" --vulkan \
    --prompt-file tests/long_context_security_prompt.txt -n 8 \
    --ctx-start "$CTX" --ctx-max "$CTX" --step-incr "$CTX" \
    --dump-frontier-logits-dir "$D/$d" > /dev/null 2>&1
done
f=$(ls "$D"/a/*.json 2>/dev/null | head -1)
[ -n "$f" ] || { echo "FAIL: run A wrote no logits dump"; exit 1; }
b=$(basename "$f")
if cmp -s "$D/a/$b" "$D/b/$b"; then
  echo "PASS ctx=$CTX: two runs byte-identical ($b)"
  exit 0
fi
echo "FAIL ctx=$CTX: $b differs between two identical runs"
python3 - "$D/a/$b" "$D/b/$b" <<'PY'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
la, lb = a['logits'], b['logits']
d = [abs(x - y) for x, y in zip(la, lb)]
top = sorted(range(len(la)), key=lambda i: -la[i])[:100]
print(f"  argmax {a['argmax_id']} == {b['argmax_id']}: {a['argmax_id'] == b['argmax_id']}")
print(f"  differing values {sum(1 for x in d if x)}/{len(d)}, max |d| {max(d):.4g}, "
      f"top-100 mean |d| {sum(abs(la[i] - lb[i]) for i in top) / len(top):.4g}")
PY
exit 1
