#!/bin/bash
# Make or refresh a folder of links to the source: tree.sh <folder>. make in it is incremental, and a program finds its own shaders beside it.
set -u
cd "$(dirname "$0")/../.." || exit 9
SRC=$PWD; mkdir -p "$1" && d=$(cd "$1" && pwd) || exit 9
case $1 in build-exp/*) echo "*" > build-exp/.gitignore ;; esac
# Compiled files of the source folder must not be linked in: git knows them. Without git (an exported tree) build only from a clean one.
files() {
  if [ -e .git ]; then git ls-files -co --exclude-standard | while IFS= read -r f; do [ -e "$f" ] && echo "$f"; done
  else find . \( -path ./.git -o -path ./build-exp \) -prune -o -type f ! -name "*.o" ! -name "*.spv" -printf "%P\n"; fi
}
find . -mindepth 1 \( -path ./.git -o -path ./build-exp \) -prune -o -type d -printf '%P\n' | (cd "$d" && xargs -r -d '\n' mkdir -p)
files | while IFS= read -r f; do [ -e "$d/$f" ] || ln -sfn "$SRC/$f" "$d/$f"; done
find "$d" -xtype l -delete          # the source file is gone
