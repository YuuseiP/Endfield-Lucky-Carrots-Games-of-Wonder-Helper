#!/bin/bash
# audit.sh NAME: reads every recorded frame again (five processes with one thread each) and lists where the readings contradict
# each other or the rules. Not while the helper plays. The same NAME again goes on where it was stopped; after a change to
# the reading take a new one.
cd "$(dirname "$0")/.." || exit 1
mkdir -p runs/audit
for k in 0 1 2 3 4; do OMP_NUM_THREADS=1 PYTHONUTF8=1 .venv/Scripts/python.exe scripts/audit.py read "runs/audit/$1$k.jsonl" --part $k/5 2> "runs/audit/$1$k.err" & done; wait
PYTHONUTF8=1 .venv/Scripts/python.exe scripts/audit.py check runs/audit/$1?.jsonl --show 200 > "runs/audit/$1.txt"
grep -E '^[a-z].*: [0-9]+' "runs/audit/$1.txt"
