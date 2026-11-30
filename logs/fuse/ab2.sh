#!/usr/bin/env bash
# phase-2 A/B: controls run base binary from ctl-root (base SPIR-V), candidate from repo root.
cd /home/server/q36; TAG=$1; OUT=logs/fuse/ab-$TAG.txt; : > $OUT
systemctl is-active cyan-skillfish-governor-smu >> $OUT
M=/home/server/q36/gguf/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf; P=/home/server/q36/tests/long_context_story_prompt.txt
run(){ echo "== $1" >> $OUT; (cd $2 && ./p36-bench --vulkan -m $M --prompt-file $P --ctx-start 2048 --ctx-max 2048 -n 128 --warm-weights 2>/dev/null | tail -1) >> $OUT; }
for r in 1 2 3; do run ctl1 logs/fuse/ctl-root; run cand .; run ctl2 logs/fuse/ctl-root; done
python3 - $OUT <<'PY'
import sys,statistics as st
rows={};cur=None
for l in open(sys.argv[1]):
    if l.startswith('=='): cur=l.split()[1]; continue
    p=l.strip().split(',')
    if cur and len(p)==6 and p[0].isdigit(): rows.setdefault(cur,[]).append((float(p[2]),float(p[4])))
for k,v in rows.items(): print(k,"pp med %.2f  tg med %.2f"%(st.median(x[0] for x in v),st.median(x[1] for x in v)),"tg all",[x[1] for x in v])
PY
