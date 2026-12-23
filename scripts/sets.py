r"""What are the popular blessing sets (docs/RULES.md 5.1) worth, and does the value network know?

    .venv\Scripts\python.exe scripts\sets.py --hero rl:ppo5 --games 4000

Seat 0 plays two rounds with rl:ppo5, then its blessings are taken away and it gets a whole set, with the suit it has most
of. Every set gets the same games. Columns: how often --hero wins from there, what the value network says at that moment
and after the next shops, and how much more than for four random blessings the network is short (+: underrated).
"""
from __future__ import annotations

import argparse
import ctypes
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wb import native  # noqa: E402
from wb.arena import PEOPLE  # noqa: E402
from wb.bots import SETS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--hero", default="rl:ppo5")
    ap.add_argument("--start", default="rl:ppo5", help="who plays the first two rounds")
    ap.add_argument("--table", default=PEOPLE)
    ap.add_argument("--value", default="value5")
    ap.add_argument("--games", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--loop", action="store_true", help="with 扩军 and 汇聚 buy card packs as long as they pay for themselves")
    ap.add_argument("--only", help="names of sets that contain one of these, separated by commas")
    a = ap.parse_args()
    k32 = ctypes.windll.kernel32
    k32.SetPriorityClass(ctypes.c_void_p(k32.GetCurrentProcess()), 0x4000)  # below normal
    sets = {n: s for n, s in SETS.items() if not a.only or any(x in n for x in a.only.split(","))}
    row = lambda s: ([native.B_IDX[b] for b in s.replace("+", " ").split()] + [-1] * 8)[:8]
    out = native.deal_test(a.start, a.hero, native.seats(a.table), a.value, [[-2] * 8] + [row(s) for s in sets.values()], a.seed * 1_000_000, a.games, a.threads, a.loop)
    ok = out[0, :, 0] >= 0
    out = out[:, ok]
    base = out[0]
    print(f"主角 {a.hero}，前两轮 {a.start}，对手 {a.table}，每套 {ok.sum()} 局（同一批局面）\n"
          f"{'夺冠率':>7}{'比随机四个':>14}{'网络当时估':>8}{'逛完店估':>7}{'低估（比随机多出）':>14}{'逛完店上限':>8}   套组")
    lines = []
    for name, x in zip(["随机四个（对照）", *sets], out):
        d = x[:, 0] - base[:, 0]
        short = d - (x[:, 1] - base[:, 1])
        half = lambda v: 1.96 * v.std() / math.sqrt(len(v))
        lines.append((-x[:, 0].mean(), f"{x[:, 0].mean():>9.1%}{d.mean():>+11.1%} ±{half(d):4.1%}{x[:, 1].mean():>10.1%}{x[:, 2].mean():>10.1%}"
                      f"{short.mean():>+13.1%} ±{half(short):4.1%}{21 + x[:, 3].mean():>11.1f}   {name}  {sets.get(name, '')}"))
    for _, line in sorted(lines):
        print(line, flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
