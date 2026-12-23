"""How strong are the people in the recorded games? Fits wb.arena.HUMAN_STRONG, the share of opponents that play like
the strong bot (the others play like the basic one).

    .venv\\Scripts\\python.exe scripts\\calibrate_human.py            # about two minutes

For every share, simulate games of ppo4 (the recorder) against such opponents and ask how likely the opponents' scores
and busts of wb/human.py are, round by round. People upload the games they won, so a recorded game is compared with
simulated games of the same outcome. The interval comes from resampling whole games.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wb import human, native  # noqa: E402

SHARES = [0, .05, .1, .15, .2, .25, .3, .35, .4, .5, .6, .8, 1]
GAMES, LAST = 30_000, 10


def simulate(share, hero, seed=60_000_000):
    """Opponents' (round, score, bust, hp) and whether the hero won that game."""
    r = native.rows([hero] + [f"human:{share}"] * 3, seed, GAMES)
    last = np.zeros(GAMES, int)
    np.maximum.at(last, r[:, 0], r[:, 2])
    end, best, mine = r[r[:, 2] == last[r[:, 0]]], np.zeros(GAMES, int), np.full(GAMES, -1)
    np.maximum.at(best, end[end[:, 1] > 0, 0], end[end[:, 1] > 0, 5])
    me = end[end[:, 1] == 0]
    mine[me[:, 0]] = me[:, 5]
    won = (mine >= best) & (mine >= 0)
    o = r[r[:, 1] > 0]
    return o[:, 2:], won[o[:, 0]], won.mean()


def smooth(x, width):
    h = np.bincount(np.clip(x, 0, 150), minlength=151) + 0.02
    k = np.exp(-.5 * (np.arange(-15, 16) / width) ** 2)
    h = np.convolve(h, k / k.sum(), "same")
    return h / h.sum()


def main():
    data = [(g, r, s, b) for g, seat, _, r, s, b, _, _ in human.rows() if seat and s != 0]
    names = list(human.GAMES)
    ll = np.zeros((len(SHARES), len(names)))
    print("真人对手：每轮平均分（没爆的）/ 爆牌率 / 样本")
    for r in range(1, 8):
        s, b = [x[2] for x in data if x[1] == r and not x[3] and x[2] is not None], [x[3] for x in data if x[1] == r]
        print(f"  {r}轮 {np.mean(s):.1f}±{np.std(s) / max(1, len(s) - 1) ** .5:.1f} / {np.mean(b):.0%} / {len(b)}", end="")
    print()
    for i, share in enumerate(SHARES):
        o, won, rate = simulate(share, "rl:ppo4")
        table = {}
        for r in range(1, LAST + 1):
            for w in (True, False, None):
                a = o[(o[:, 0] == r) & ((won == w) if w is not None else True)]
                bust = a[:, 2] == 1
                table[r, w] = (bust.mean(), smooth(a[~bust, 1], 1 if r < 4 else 2), smooth(a[bust, 1], 1 if r < 4 else 2))
        for g, r, s, b in data:
            p, ok, over = table[min(r, LAST), human.WON[g]]
            ll[i, names.index(g)] += np.log(p if b else 1 - p) + (np.log((over if b else ok)[s]) if s is not None else 0)
        n = [o[(o[:, 0] == r) & (o[:, 2] == 0), 1].mean() for r in range(1, 8)]
        print(f"strong 占比 {share:4.0%}  对数似然 {ll[i].sum():8.2f}  ppo4 夺冠 {rate:.1%}  每轮平均分 " + " ".join(f"{x:.1f}" for x in n))
    fit = np.polyfit(SHARES[:11], ll.sum(1)[:11], 2)
    print(f"最可能的占比（对似然作二次拟合） {-fit[1] / 2 / fit[0]:.2f}")
    rng = np.random.default_rng(0)
    boot = [SHARES[int(ll[:, rng.integers(0, len(names), len(names))].sum(1).argmax())] for _ in range(4000)]
    print("按局重抽样的区间：68%", np.quantile(boot, [.16, .84]), " 95%", np.quantile(boot, [.025, .975]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
