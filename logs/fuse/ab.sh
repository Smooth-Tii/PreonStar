#!/usr/bin/env bash
# usage: ab.sh NEWBIN TAG  -> ctl/cand/ctl x3 reps, raw CSV last lines in logs/fuse/ab-TAG.txt
cd /home/server/q36
NEW=$1; TAG=$2; OUT=logs/fuse/ab-$TAG.txt; : > $OUT
systemctl is-active cyan-skillfish-governor-smu >> $OUT
run(){ echo "== $1 $2" >> $OUT; $2 --vulkan -m gguf/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf --prompt-file tests/long_context_story_prompt.txt --ctx-start 2048 --ctx-max 2048 -n 128 --warm-weights 2>/dev/null | tail -1 >> $OUT; }
for r in 1 2 3; do run ctl1 ./p36-bench.base; run cand $NEW; run ctl2 ./p36-bench.base; done
python3 - $OUT <<'PY'
import sys,statistics as st
rows={};cur=None
for l in open(sys.argv[1]):
    if l.startswith('=='): cur=l.split()[1]; continue
    p=l.strip().split(',')
    if cur and len(p)==6 and p[0].isdigit(): rows.setdefault(cur,[]).append((float(p[2]),float(p[4])))
for k,v in rows.items(): print(k,"pp med %.2f  tg med %.2f"%(st.median(x[0] for x in v),st.median(x[1] for x in v)),"tg all",[x[1] for x in v])
PY
