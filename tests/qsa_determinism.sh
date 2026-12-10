#!/usr/bin/env bash
# qsa_determinism.sh [MODEL] [CTX] - two identical greedy runs must dump byte-identical frontier logits.
#
# Below 2K the QSA indexer has no blocks to select and prefill is deterministic, so CTX=2048 is the PASS control.
# At/above 8K the top-512 block compaction in vulkan/qsa_topk.comp used to pick ties in atomicAdd order, so the
# selected set changed run to run (measured 2026-12-10 at 8K: same argmax, top-8 order changed, mean |d| 0.60 /
# max 4.8 over the vocab, top-100 mean |d| 1.27). db0ec3e replaced that with a prefix-scan compaction.
#
# Provenance: everything runs from THIS worktree. The first version of this script borrowed a guard script that
# hardcoded `cd /home/server/q36/.worktrees/bcq`, where the fix (db0ec3e) did not exist, so the gate kept failing
# against a stale binary. Rebuild the shaders here and run ./p36-bench from the repo root, or the gate measures
# some other tree.
set -u
MODEL=${1:-/home/server/bcq-models/qwen4-35b-bcq-v4a-cal4a}
CTX=${2:-8192}
KILL_MIB=${KILL_MIB:-250}
MTP_ARGS=()
if [ "${MTP:-0}" = 1 ]; then
  [ -f "$MODEL/mtp.safetensors" ] || { echo "MTP=1 but no $MODEL/mtp.safetensors"; exit 2; }
  MTP_ARGS=(--mtp "$MODEL/mtp.safetensors" --mtp-draft 5 --mtp-margin 1.0)
fi
cd "$(dirname "$0")/.." || exit 1
make -s vulkan/qsa_topk.spv vulkan/qsa_score_m1.spv vulkan/qsa_score_m8.spv \
        vulkan/qsa_attn_sparse.spv vulkan/qsa_pool_qrope.spv >/dev/null || exit 1
echo "gate: $(git rev-parse --short HEAD 2>/dev/null || echo nogit) $PWD ./p36-bench mtp=${MTP:-0}"
run_once() { # $1 = logits dump dir
  local trace=()
  [ "${MTP:-0}" = 1 ] && trace=(P36_BENCH_SPEC_TRACE=1)
  env ${trace[@]+"${trace[@]}"} ./p36-bench -m "$MODEL" --vulkan \
    --prompt-file tests/long_context_security_prompt.txt -n 8 \
    --ctx-start "$CTX" --ctx-max "$CTX" --step-incr "$CTX" \
    --dump-frontier-logits-dir "$1" ${MTP_ARGS[@]+"${MTP_ARGS[@]}"} > "$1.log" 2>&1 &
  local pid=$!
  echo 1000 > /proc/$pid/oom_score_adj 2>/dev/null
  while kill -0 "$pid" 2>/dev/null; do
    local avail
    avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    if [ "$avail" -lt "$KILL_MIB" ]; then echo "GUARD KILL avail=${avail}MiB"; kill -9 "$pid" 2>/dev/null; fi
    sleep 0.25
  done
  wait "$pid"
}
D=$(mktemp -d /tmp/qsa_det.XXXXXX)
trap 'rm -rf "$D"' EXIT
for d in a b; do
  mkdir -p "$D/$d"
  run_once "$D/$d"
done
f=$(ls "$D"/a/*.json 2>/dev/null | head -1)
[ -n "$f" ] || { echo "FAIL: run A wrote no logits dump"; exit 1; }
b=$(basename "$f")
# With MTP on, prefill is identical either way, so the extra signal is the draft-acceptance
# histogram: QSA nondeterminism used to flip it run to run and that is what moved MTP tok/s.
if [ "${MTP:-0}" = 1 ]; then
  grep -o 'histogram=.*' "$D/a.log" > "$D/a.hist"
  grep -o 'histogram=.*' "$D/b.log" > "$D/b.hist"
  [ -s "$D/a.hist" ] || { echo "FAIL ctx=$CTX: MTP=1 but no draft-acceptance histogram in run A"; exit 1; }
  if ! cmp -s "$D/a.hist" "$D/b.hist"; then
    echo "FAIL ctx=$CTX: MTP draft-acceptance histogram differs between two identical runs"
    diff "$D/a.hist" "$D/b.hist" | head -4
    exit 1
  fi
fi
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
