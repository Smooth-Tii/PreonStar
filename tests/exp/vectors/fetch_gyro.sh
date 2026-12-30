#!/bin/bash
# Get the few parts of the public Gyro-S file that make_tq_vectors reads: 317 KB of 29.7 GB, by byte range.
# usage: fetch_gyro.sh <output folder> [local copy of the file]
# The file is Qwen3.8-Flash-Next-Gyro-S-TQ1_0-noPLE.gguf, sha256 7623e6e5f80d2bc5e4ddc2a4c35de63b0ea75b703d800e6665e72a5f3943f1e2.
# Its name says TQ1_0. The types in it are TQK6 (gate, up) and TQK7 (down).
set -u
URL=https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF/resolve/main/Qwen3.8-Flash-Next-Gyro-S-TQ1_0-noPLE.gguf
OUT=${1:?usage: fetch_gyro.sh <output folder> [local copy of the file]}; FILE=${2:-}
mkdir -p "$OUT" || exit 1
rc=0
# name, first byte, bytes, sha256. The first 128 rows of an expert of layer 0, and prism.hadamard.sign_values from the header.
while read -r name off len sha; do
  if [ -n "$FILE" ]; then tail -c +$((off + 1)) "$FILE" | head -c "$len" > "$OUT/$name"
  else curl -sfL -r "$off-$((off + len - 1))" -o "$OUT/$name" "$URL"; fi
  got=$(sha256sum < "$OUT/$name"); got=${got%% *}
  if [ "$got" = "$sha" ]; then echo "ok   $name"; else echo "BAD  $name: $got"; rc=1; fi
done < "$(dirname "$0")/gyro_parts.txt"
exit $rc
