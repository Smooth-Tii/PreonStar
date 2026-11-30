#!/usr/bin/env bash
# usage: parity.sh BIN TAG  [env passes through]
cd /home/server/q36
BIN=$1; TAG=$2
for M in Inkling-2-Mini-GSQ-RCO-IQ3_S Inkling-2-Mini-APEX-I-MiniPlus-V2.1 Inkling-2-Mini-APEX-I-NanoPlus-V2.1; do
  $BIN --vulkan -m gguf/$M.gguf --prompt-file logs/fuse/p_short.txt --ctx 4096 -n 48 --temp 0 --dump-logprobs logs/fuse/par-$TAG-$M-short.json >logs/fuse/par-$TAG-$M-short.out 2>&1
done
M=Inkling-2-Mini-GSQ-RCO-IQ3_S
$BIN --vulkan -m gguf/$M.gguf --prompt-file logs/fuse/p_long.txt --ctx 8192 -n 48 --temp 0 --dump-logprobs logs/fuse/par-$TAG-$M-long.json >logs/fuse/par-$TAG-$M-long.out 2>&1
