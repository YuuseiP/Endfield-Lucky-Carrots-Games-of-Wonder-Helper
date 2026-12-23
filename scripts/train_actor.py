r"""Train the player of native/actor.hpp (shop and drawing) by playing on the C++ simulator. CPU (native/learn.hpp).

    .venv\Scripts\python.exe scripts\train_actor.py --out actor1 --teacher loop:rl:ppo5 --iters 600
    the same command again goes on from runs/actor1/state.npz
    .venv\Scripts\python.exe scripts\train_actor.py --out actor4 --init actor3 --loop --iters 300

First it imitates the teacher, then PPO: reward 1 for coming first, critics that see the same public position. The other
seats are the tables of wb/arena.py. Writes runs/<out>/actor.npz (the best by evaluation), state.npz, log.jsonl.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wb import native  # noqa: E402
from wb.arena import PEOPLE, TRAIN_TABLES  # noqa: E402

TABLES = [t for t, share in TRAIN_TABLES for _ in range(round(20 * share))]
TRAIN_SEED, EVAL_SEED = 1_000_000_000, 700_000_000      # evaluation in scripts/bench.py stays below 200 million


def advantages(val, ends, won, lam):
    """GAE without discount; the only reward is the result at the end. Returns (advantage, lambda return) per step."""
    n = np.diff(ends, prepend=0)
    adv, nxt, acc = np.zeros(len(val), np.float32), won.astype(np.float32), np.zeros(len(ends), np.float32)
    for back in range(1, n.max() + 1):
        g = np.flatnonzero(n >= back)
        at = ends[g] - back
        acc[g] = nxt[g] - val[at] + lam * acc[g]
        adv[at], nxt[g] = acc[g], val[at]
    return adv, adv + val


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", help="start from the state.npz of this run, without imitation")
    ap.add_argument("--teacher", default="loop:rl:ppo5")
    ap.add_argument("--loop", action="store_true", help="LoopBot over the player (loop=1): with 扩军 and 汇聚 it buys the packs, and those steps are not learned")
    ap.add_argument("--teach", type=int, default=30, help="iterations of imitation first")
    ap.add_argument("--led", type=float, default=0.3, help="share of games that start with the pieces of a popular set")
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--games", type=int, default=16384)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=7e-4)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--sizes", type=int, nargs=8, default=(128, 64, 128, 32, 128, 64, 128, 32), help="shop h e, draw a b; then the critics")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--eval-every", type=int, default=20)
    a = ap.parse_args()
    k32 = ctypes.windll.kernel32
    k32.SetPriorityClass(ctypes.c_void_p(k32.GetCurrentProcess()), 0x4000)  # below normal
    out = ROOT / "runs" / a.out
    out.mkdir(parents=True, exist_ok=True)
    me, it, best, ck = native.Learner(a.sizes), -a.teach, 0.0, out / "state.npz"
    if ck.exists():
        with np.load(ck) as d:      # closed again, or Windows would refuse to replace the file
            me.load(d["state"])
            it, best = int(d["iter"]), float(d["best"])
    elif a.init:
        me.load(np.load(ROOT / "runs" / a.init / "state.npz")["state"])
        it = 0
    g = a.games
    buf = [np.empty((g * 48, native.SHOP_ROW), np.float32), np.empty((g * 16, native.D_DIM), np.float32), np.empty((g * 64, 4), np.int32),
           np.empty(g * 64, np.float32), np.empty(g, np.int32), np.empty(g, np.uint8)]
    log = open(out / "log.jsonl", "a", encoding="utf-8")
    name = f"{a.out}#train"
    spec = f"loop:actor:{name}" if a.loop else f"actor:{name}"
    t_all = time.time()
    while it < a.iters:
        t0 = time.time()
        teach, frac = it < 0, max(0.0, it / a.iters)
        me.publish(name)
        shop, draw, step, logp, ends, won = native.rollout(a.teacher if teach else spec, TABLES, TRAIN_SEED + (it + 1000) * g, g, a.threads, teach, buf, a.led)
        t1 = time.time()
        kinds = [step[:, 0] == k for k in (0, 1)]
        val = np.empty(len(step), np.float32)
        for k, v in zip(kinds, me.values(shop, draw, a.threads)):
            val[k] = v[step[k, 3]]
        adv, ret = advantages(val, ends, won, 1.0 if teach else a.lam)
        for k in kinds:
            adv[k] = (adv[k] - adv[k].mean()) / (adv[k].std() + 1e-8)
        ent = a.ent * (0.05 + 0.95 * (1 - frac))
        h = native.Hyper(lr=1e-3 if teach else a.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac))), clip=a.clip, ent=0 if teach else ent,
                         ent_draw=0 if teach else 0.3 * ent, max_norm=0.5, batch=2048 if teach else a.batch, epochs=1 if teach else a.epochs,
                         threads=a.threads, teach=teach, seed=it + 1000)
        stats = me.step(shop, draw, step, logp, adv, np.clip(ret, 0, 1), h)
        it += 1
        row = {"iter": it, "first": round(float(won.mean()), 4), "steps": len(step), **{k: round(v, 4) for k, v in zip(("kl", "ent", "vloss", "ploss", "norm"), stats)},
               "sim": round(t1 - t0, 1), "learn": round(time.time() - t1, 1)}
        if it % a.eval_every == 0 or it == a.iters:
            me.publish(name)
            ev = [float(native.wins([spec] + [t] * 3, EVAL_SEED, n, a.threads).mean()) for t, n in (("human", 16000), (PEOPLE, 16000), ("basic", 4000), ("strong", 4000))]
            row |= {"eval": [round(x, 4) for x in ev], "min": round((time.time() - t_all) / 60, 1)}
            if it > 0 and ev[0] + ev[1] > best:
                best = ev[0] + ev[1]
                np.savez(out / "tmp.npz", **{f"w{k}": w for k, w in enumerate(native.actor_arrays(name))})
                os.replace(out / "tmp.npz", out / "actor.npz")
            np.savez(out / "tmp.npz", state=me.state(), iter=it, best=best)
            os.replace(out / "tmp.npz", ck)
            log.write(json.dumps(row) + "\n")
            log.flush()
        if "eval" in row or it <= 0 or it % 5 == 0:
            print(row, flush=True)


if __name__ == "__main__":
    main()
