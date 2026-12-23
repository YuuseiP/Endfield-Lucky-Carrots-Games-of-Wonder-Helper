r"""How strong is a policy? Three tables, fixed seeds, 95% confidence intervals. Runs on the C++ simulator.

    .venv\Scripts\python.exe scripts\bench.py                                  # strong, the trained runs, the search
    .venv\Scripts\python.exe scripts\bench.py --names rl:ppo4,search:ppo4,all=200,value=value1   # only these
    .venv\Scripts\python.exe scripts\bench.py --names strong --tables strong --rounds            # how high the rounds go

Tables: `basic` and `strong` seat three of those bots, `human` three opponents fitted to recorded games of people
(wb/human.py: one quarter strong, the rest basic), `mixed` is three quarters strong and one quarter basic: people better
than any recorded so far; `chase` are the `human` ones who mostly draw on when they are behind, `winner` has one opponent with
the blessings of a person who won. Policy names are explained in
wb/native.py:spec; separate several with a blank or "/". An average player comes first in 25% of the games.
Every policy plays the same deals; the last column compares it with the last policy, game by game.
Seeds: tune with --seed 1 to 99, report with the default 100 (each seed is its own block of a million games).
"""
from __future__ import annotations

import argparse
import collections
import ctypes
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wb import engine, native  # noqa: E402
from wb.arena import PEOPLE, WINNER, wilson  # noqa: E402
from wb.engine import BLESSINGS  # noqa: E402

TABLES = {"basic": ("三个 basic", ["basic"] * 3), "human": ("真人桌", ["human"] * 3), "strong": ("三个 strong", ["strong"] * 3),
          "mixed": ("混合桌", ["human:0.75"] * 3), "chase": ("真人桌，落后就追", [PEOPLE] * 3),
          "winner": ("真人桌，其中一家是真人赢家的套路", [WINNER, PEOPLE, PEOPLE]),
          "sets": ("对手都会追套组", ["sets:1,chase=75"] * 3)}


def default_names():
    return ["basic", *(f"rl:{p.parent.name}" for p in sorted((ROOT / "runs").glob("ppo?/best.pt"))), "strong"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", help="default: basic, every runs/ppo*/best.pt, strong")
    ap.add_argument("--tables", default="human,chase,basic,strong,mixed")
    ap.add_argument("--games", type=int, default=4000, help="per policy and table; 4000 gives about ±1.5%%")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4, help="threads")
    ap.add_argument("--rounds", action="store_true", help="also print the best score of every round")
    ap.add_argument("--bless", action="store_true", help="also print how many main blessings it has after every shop")
    ap.add_argument("--picks", action="store_true", help="also print the blessings it ends with most often")
    a = ap.parse_args()
    k32 = ctypes.windll.kernel32
    k32.SetPriorityClass(ctypes.c_void_p(k32.GetCurrentProcess()), 0x4000)  # below normal
    names = [n for x in a.names or default_names() for n in re.split(r"/", x)]
    M = engine.MAX_ROUNDS
    for table in a.tables.split(","):
        title, opponents = TABLES[table]
        print(f"\n{title}（{table}），每个策略 {a.games} 局\n{'夺冠率':>7}  {'95% 区间':<18}{'平均名次':>6}{'平均轮数':>8}{'CPU毫秒/局':>8}   {'比最后一个':<16}策略", flush=True)
        ref = None
        for name in reversed(names):       # the reference first; printed as they finish
            native.spec(name)              # loads networks outside the clock
            t0 = time.process_time()
            out, bless = native.play([name, *opponents], a.seed * 1_000_000, a.games, a.workers)
            ms = (time.process_time() - t0) / a.games * 1e3
            win = out[:, 0] == 1
            lo, hi = wilson(win.sum(), a.games)
            diff = "—"
            if ref is not None:
                d = win.astype(float) - ref
                half = 1.96 * d.std() / math.sqrt(a.games)
                diff = f"{d.mean():+.1%} ± {half:.1%}{'' if abs(d.mean()) > half else ' 分不出'}"
            else:
                ref = win.astype(float)
            print(f"{win.mean():>8.1%}  [{lo:.1%}, {hi:.1%}]    {out[:, 0].mean():>6.2f}{out[:, 1].mean():>9.1f}{ms:>9.1f}   {diff:<16}  {name}", flush=True)
            if a.rounds:
                print("      每轮第一名平均分：" + "  ".join(f"{r}轮 {t.mean():.1f}（{len(t)}）" for r in range(1, 13)
                                                    if len(t := out[out[:, 1 + r] >= 0, 1 + r])))
            mine = out[:, 2 + 2 * M:]
            print("      没爆且 ≥50：" + "  ".join(
                f"{r}轮 {(s >= 50).mean():.0%}（爆 {(s == -1).mean():.0%}，没爆中位 {np.median(s[s >= 0]):.0f}）"
                for r in (5, 6, 7) if len(s := mine[mine[:, r - 1] > -2, r - 1]) and (s >= 0).any()), flush=True)
            if a.bless:
                own = out[:, 2 + M:2 + 2 * M]
                print(f"      首轮就有祝福 {(own[:, 0] > 0).mean():.1%}；商店后平均祝福数：" + "  ".join(
                    f"{r}轮 {b.mean():.2f}" for r in range(1, 9) if len(b := own[own[:, r - 1] >= 0, r - 1])), flush=True)
            if a.picks:
                n = collections.Counter({b: int((bless >> np.uint64(i) & np.uint64(1)).sum()) for i, b in enumerate(native.B_IDS)})
                print("      常拿：" + " ".join(f"{BLESSINGS[b]} {c / a.games:.0%}" for b, c in n.most_common(10)))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
