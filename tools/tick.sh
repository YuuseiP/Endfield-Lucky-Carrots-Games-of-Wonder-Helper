#!/bin/bash
# tick.sh SECONDS NAME [LINES]: what the helper did in the last SECONDS, the last round table, and a picture (runs/ops/NAME.jpg)
cd "$(dirname "$0")/.." || exit 1
LOG=runs/ops/auto.log; N=$(cat runs/ops/.at 2>/dev/null || echo 1); sleep "$1"; date +%T
grep -vE libpng $LOG | tail -n +$((N+1)) | grep -v "wait'" | cut -c1-190 | sed -e 's/ <wb.advisor.*//' -e "s/table Advice(action='/table /" \
  -e "s/', confidence=[0-9.]*, reason='/: /" -e "s/')$//" | uniq | tail -"${3:-34}"
grep -cvE libpng $LOG > runs/ops/.at
tail -1 "$(ls -d runs/record/2026*/ | tail -1)rounds.jsonl" | python -X utf8 -c "
import json, sys
d = json.loads(sys.stdin.read() or '{}'); print('last round', d.get('round'), [('me' if r['me'] else '-', r['points'], r['hp'], r['gold']) for r in d.get('rows', [])])"
bash tools/see.sh "$2" | head -1
