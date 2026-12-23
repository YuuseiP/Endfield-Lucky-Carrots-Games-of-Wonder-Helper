#!/bin/bash
# Plays 环带斗牌 by itself: ddz.sh [GAMES] [train|match] [more arguments of scripts/ddz.py, such as --bombs 1 --lords 2].
# Log in runs/ops/ddz.log, matches in runs/ddz-record/games.jsonl (tools/ddz_games.py).
# `train` (the default) never queues against people; `match` does. Stop: tools/stop.sh, Ctrl+F9.
cd "$(dirname "$0")/.." || exit 1
mkdir -p runs/ops; bash tools/stop.sh
( sleep 6; bash tools/see.sh front >/dev/null 2>&1 ) &
exec sudo "$(cygpath -w .venv/Scripts/python.exe)" -X utf8 -W ignore "$(cygpath -w "$PWD/scripts/ddz.py")" \
  "--${2:-train}" --games "${1:-1}" "${@:3}" </dev/null > runs/ops/ddz.log 2>&1
