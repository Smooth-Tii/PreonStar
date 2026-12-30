#!/bin/bash
# The pool on ONE board: the text of a small QFN file over two and more processes against the text of all its layers in one process.
#   tests/exp/pool_one_board.sh CUT.gguf [STEP...]          CUT.gguf comes from scripts/exp/qfn_cut.py, its text makes no sense
# Steps, one or more, default all in this order:
#   whole    all layers in one process. Writes the text the other steps compare with, so it comes first
#   repeat   the same again: does it repeat its own text?
#   two      layers [0,A) and the head in one process, [A,end) in a worker
#   drafts   the same, twice, with wrong draft rows that are dropped again: other wrong rows, the same text. By rounding it can be
#            another text than without drafts (docs/exp/README.md). That is shown and does not count
#   three    [0,A), [A,B), [B,end)
#   four, five   one and two processes more, not in the default. CUTS then has three and four numbers
# CUTS="A B ..." sets the layers, default "1 3": the layer with the n-gram table runs in a worker. The texts and logs stay in pool_one_board.out.
# Start it where p36-qstage is built (build-exp/on). The file must fit one board. Exit 0: every text is equal,
# 1: a text differs or a process failed, 2: not started.
set -u
[ $# -ge 1 ] || { sed -n 2,13p "$0"; exit 2; }
M=$1; shift; STEPS=("$@"); [ $# -gt 0 ] || STEPS=(whole repeat two drafts three)
read -ra C <<< "${CUTS:-1 3}"; A=${C[0]}
declare -A N=([whole]=1 [repeat]=1 [two]=2 [drafts]=2 [three]=3 [four]=4 [five]=5)       # processes
for s in "${STEPS[@]}"; do
  [ -n "${N[$s]:-}" ] || { echo "unknown step: $s"; exit 2; }
  [ ${#C[@]} -ge $((N[$s] - 1)) ] || { echo "$s: CUTS needs $((N[$s] - 1)) numbers"; exit 2; }
done
[ -f "$M" ] || { echo "no such file: $M"; exit 2; }
[ -x ./p36-qstage ] && [ -x tests/pool_text ] || { echo "build first: make P36_EXPERIMENTAL_POOL=1 p36-qstage tests/pool_text"; exit 2; }
D=pool_one_board.out; mkdir -p "$D"; W=(); S=
SIZE=$(stat -Lc %s "$M"); ID="$(basename "$M") $SIZE 2"

GTT=                                       # the folder of the amdgpu card that counts its memory
for c in /sys/class/drm/card*/device; do grep -qs '^DRIVER=amdgpu' "$c/uevent" && [ -r "$c/mem_info_gtt_used" ] && { GTT=$c; break; }; done
mib() { echo $(($1 / 1048576)); }
# The weights of all processes together are the file. 512 MiB for the
# caches and buffers of each process are an estimate. The memory of an ended process comes back late, so wait for it.
fits() {     # number of processes
  [ -n "$GTT" ] || { echo "no amdgpu card found: the free memory is not checked"; return 0; }
  local need=$((SIZE + $1 * 536870912)) free i
  for i in $(seq 30); do
    free=$(($(cat "$GTT/mem_info_gtt_total") - $(cat "$GTT/mem_info_gtt_used")))
    [ "$free" -ge "$need" ] && return 0
    sleep 1
  done
  echo "REFUSED: $(basename "$M") needs about $(mib "$need") MiB of GPU memory in $1 process(es), $(mib "$free") MiB are free of $(mib "$(cat "$GTT/mem_info_gtt_total")") MiB."
  echo "Use a smaller file, or stop what runs on the GPU."
  exit 2
}
peak_start() { [ -n "$GTT" ] || return 0; ( m=0; while :; do u=$(cat "$GTT/mem_info_gtt_used"); [ "$u" -gt "$m" ] && { m=$u; echo "$m" > "$D/peak"; }; sleep 0.5; done ) & S=$!; }
peak_stop() { [ -n "$S" ] || return 0; kill "$S"; wait "$S" 2>/dev/null; S=; echo "$1: at most $(mib "$(cat "$D/peak")") MiB of GPU memory in use"; }
stop() { [ ${#W[@]} = 0 ] || { kill "${W[@]}"; wait "${W[@]}"; } 2>/dev/null; W=(); }
trap 'stop; [ -z "$S" ] || kill "$S"' EXIT
worker() {   # name, arguments: start it and wait until it listens. The port is in PORT
  ./p36-qstage worker --model "$M" --listen 127.0.0.1:0 "${@:2}" 2> "$D/$1.log" & W+=($!)
  until PORT=$(sed -n 's/.*listening on 127\.0\.0\.1:\([0-9]*\).*/\1/p' "$D/$1.log") && [ -n "$PORT" ]; do
    kill -0 $! 2>/dev/null || { echo "worker $1 did not start"; tail -5 "$D/$1.log"; exit 1; }
    sleep 1
  done
}
run() {      # name, arguments of pool_text
  tests/pool_text "$M" "${@:2}" > "$D/$1.new" 2> "$D/$1.err" || { echo "$1: FAILED"; tail -5 "$D/$1.err"; [ ${#W[@]} = 0 ] || tail -n 5 "$D"/worker*.log; exit 1; }
  mv "$D/$1.new" "$D/$1"
  grep ' t/s' "$D/$1.err" | sed "s/^/$1: /"
}
bad=0
same() { if cmp -s "$D/$1" "$D/$2"; then echo "$2: EQUAL to $1"; else echo "$2: DIFFERENT from $1"; bad=1; diff "$D/$1" "$D/$2" | cut -c1-300; fi; }

for s in "${STEPS[@]}"; do
  if [ "$s" != whole ] && { [ ! -s "$D/whole" ] || [ "$(cat "$D/model" 2>/dev/null)" != "$ID" ]; }; then echo "$s: run the step whole with this file first"; exit 2; fi
  fits "${N[$s]}"
  rm -f "$D"/worker*.log; peak_start
  case $s in
    whole) rm -f "$D/model"; run whole; echo "$ID" > "$D/model"; grep '^text' "$D/whole.err" | cut -c1-160 ;;
    repeat) run repeat ;;
    two) worker worker1 --cut "$A"; run two --worker "127.0.0.1:$PORT:$A" ;;
    drafts) worker worker1 --cut "$A"; run drafts1 --worker "127.0.0.1:$PORT:$A" --drafts 1; stop; fits 2; rm "$D/worker1.log"
            worker worker1 --cut "$A"; run drafts2 --worker "127.0.0.1:$PORT:$A" --drafts 2 ;;
    *) O=(); for ((i = 1; i < N[$s]; i++)); do
         E=(); [ $((i + 1)) = "${N[$s]}" ] || E=(--end "${C[i]}")
         worker "worker$i" --cut "${C[i - 1]}" "${E[@]}"; O+=(--worker "127.0.0.1:$PORT:${C[i - 1]}")
       done; run "$s" "${O[@]}" ;;
  esac
  peak_stop "$s"; stop
  case $s in
    whole) ;;
    drafts) same drafts1 drafts2
            if cmp -s "$D/whole" "$D/drafts1"; then echo "drafts1: also equal to whole"; else echo "drafts1: not equal to whole, this does not count"; fi ;;
    *) same whole "$s" ;;
  esac
done
[ $bad = 0 ] && echo "RESULT: ok, steps: ${STEPS[*]}" || echo "RESULT: a text differs"
exit $bad
