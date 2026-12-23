"""The kept matches of 环带斗牌 as text: ddz_games.py [HOW_MANY] (default 1), or `sum` for the score alone."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from wb.ddz.diary import text  # noqa: E402

kept = ROOT / "runs" / "ddz-record" / "games.jsonl"
if not kept.exists():
    sys.exit("还没有对局记录。")
games = [json.loads(x) for x in open(kept, encoding="utf-8")]
arg = sys.argv[1] if len(sys.argv) > 1 else "1"
for g in games[-int(arg):] if arg != "sum" else []:
    print(text(g), end="\n\n")
for mode in sorted({g["mode"] for g in games}):
    for name, mine in (("军阀", True), ("农民", False)):
        r = [g["won"] for g in games if g["mode"] == mode and (g["landlord"] == "me") == mine and g["won"] is not None]
        if r:
            print(f"{mode} {name}：{sum(r)} 胜 {len(r) - sum(r)} 负")
