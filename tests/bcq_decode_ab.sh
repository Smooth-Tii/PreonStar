#!/usr/bin/env bash
# bcq_decode_ab.sh [CANDIDATE.spv ...] - interleaved decode A/B of BCQ shader variants on the BC-250.
#
# usage: tests/bcq_decode_ab.sh <CTX> <REPS> [CANDIDATE.spv ...]
#        (no candidate = A/A calibration run; prints the noise floor of this harness)
#
# The control arm is whatever the repo's vulkan/*.spv currently holds. Each candidate arm is
# the same binary in its own CWD with that one .spv swapped in, so the only difference between
# arms is the shader under test. Arms are interleaved rep by rep (drift hits every arm equally)
# and reported as medians, because decode spread within a session is up to ~9%.
set -u
CTX=${1:?usage: bcq_decode_ab.sh CTX REPS [CANDIDATE.spv ...]}
REPS=${2:?usage: bcq_decode_ab.sh CTX REPS [CANDIDATE.spv ...]}
shift 2
MODEL=${MODEL:-/home/server/bcq-models/qwen4-35b-bcq-v4a-cal4a-u8-hb995ml995}
GEN=${GEN:-128}
cd "$(dirname "$0")/.." || exit 1
pgrep -x p36-bench >/dev/null 2>&1 && { echo "another p36-bench is running"; exit 2; }

root=$PWD
stage=/tmp/bcq_ab
rm -rf "$stage"; mkdir -p "$stage/ctl"
ln -s "$root/p36-bench" "$stage/ctl/p36-bench"
arms=("$stage/ctl")
i=0
for cand in "$@"; do
  i=$((i + 1)); a="$stage/c$i"; mkdir -p "$a"
  ln -s "$root/p36-bench" "$a/p36-bench"
  cp -a "$root/vulkan" "$a/vulkan"
  cp -f "$cand" "$a/vulkan/$(basename "$cand")"
  arms+=("$a")
done
cp -a "$root/vulkan" "$stage/ctl/vulkan"

hw=$(ls -d /sys/class/drm/card0/device/hwmon/hwmon* 2>/dev/null | head -1)
gpu_temp() { [ -n "$hw" ] && echo "$(( $(cat "$hw/temp1_input") / 1000 ))" || echo "-"; }

run_one() { # $1=arm dir, $2=rep -> prints "arm rep prefill_tps gen_tps"
  local d=$1 rep=$2 out
  out=$( cd "$d" && ./p36-bench -m "$MODEL" --vulkan --prompt-file "$root/tests/long_context_security_prompt.txt" \
        --ctx-start "$CTX" --ctx-max "$CTX" --step-incr "$CTX" --gen-tokens "$GEN" 2>/dev/null | tail -1 )
  [ -n "$out" ] || { echo "FAIL:$d:$rep"; return; }
  echo "$out" | awk -v a="$(basename "$d")" -v r="$rep" -F, '{printf "%s %s %s %s\n", a, r, $3, $5}'
}

echo "ctx=$CTX reps=$REPS model=$(basename "$MODEL") gen=$GEN temp=$(gpu_temp)C arms=${#arms[@]}"
for r in $(seq 1 "$REPS"); do
  for a in "${arms[@]}"; do run_one "$a" "$r"; done
done | tee /tmp/bcq_ab/raw.txt | awk '
{ key=$1; p[$1]=p[$1]" "$3; g[$1]=g[$1]" "$4 }
END {
  for (k in g) {
    np=split(p[k], pa, " "); ng=split(g[k], ga, " ")
    for (i=1;i<=np;i++) for (j=i+1;j<=np;j++) if (pa[i]+0>pa[j]+0) {t=pa[i];pa[i]=pa[j];pa[j]=t}
    for (i=1;i<=ng;i++) for (j=i+1;j<=ng;j++) if (ga[i]+0>ga[j]+0) {t=ga[i];ga[i]=ga[j];ga[j]=t}
    mp[k]=pa[int((np+1)/2)]; mg[k]=ga[int((ng+1)/2)]
    printf "%-6s prefill %8.2f t/s [%.1f..%.1f]   decode %7.2f t/s [%.2f..%.2f]\n",
           k, mp[k], pa[1], pa[np], mg[k], ga[1], ga[ng]
  }
}'
