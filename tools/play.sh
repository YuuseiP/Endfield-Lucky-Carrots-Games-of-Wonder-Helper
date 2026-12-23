#!/bin/bash
# Plays by itself: play.sh match|train [now]. Without `now` it waits for the shop or the end of a match before it replaces a
# helper that is running, because in the middle of a round the change would cost turns. GAMES=n: how many real matches.
# Pictures and logs go to runs/ops/. `match` queues against people, `train` never does.
cd "$(dirname "$0")/.." || exit 1
mkdir -p runs/ops; LOG=runs/ops/auto.log
if [ "$2" != now ] && [ -f $LOG ] && [ $(( $(date +%s) - $(stat -c %Y $LOG) )) -lt 20 ]; then
  ok=; for i in $(seq 1 300); do
    age=$(( $(date +%s) - $(stat -c %Y $LOG) )); l=$(grep -vE 'libpng|^点|^pick' $LOG | tail -1)
    echo "$l" | grep -qE '^shop .*(buy|refresh)' && [ $age -lt 6 ] && { ok=1; break; }
    echo "$l" | grep -qE '训练|大厅|结算|第 [1-4] 名' && { ok=1; break; }
    [ $age -gt 20 ] && { ok=1; break; }
    sleep 2
  done
  [ -z "$ok" ] && { echo "no shop within ten minutes, nothing changed"; exit 3; }
fi
bash tools/stop.sh
( sleep 7; bash tools/see.sh front >/dev/null 2>&1 ) &
if [ "$1" = match ]; then MODE="--match --games ${GAMES:-1}"; else MODE=--train; fi
exec sudo "$(cygpath -w .venv/Scripts/python.exe)" -X utf8 -W ignore "$(cygpath -w "$PWD/scripts/assist.py")" \
  --wait --record --interval 0.1 $MODE -v </dev/null > $LOG 2>&1
