#!/bin/bash
# see.sh NAME [x,y ...]: brings the game to the front, clicks the given places (fractions of the window), saves runs/ops/NAME.jpg
cd "$(dirname "$0")/.." || exit 1
mkdir -p runs/ops; o=$1; shift
timeout 40 sudo "$(cygpath -w .venv/Scripts/python.exe)" -X utf8 -W ignore "$(cygpath -w "$PWD/tools/see.py")" "$(cygpath -w "$PWD/runs/ops/$o.jpg")" "$@" </dev/null 2>&1 | tail -4
