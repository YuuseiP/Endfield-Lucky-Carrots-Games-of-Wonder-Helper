"""Learn how likely a position is to come first (the score the search gives to a simulated position). CPU, minutes.

    .venv\\Scripts\\python.exe scripts\\train_value.py --hero rl:ppo4 --out value1
    .venv\\Scripts\\python.exe scripts\\train_value.py --hero search:ppo4,all=40,value=value1 --init value1 --games 60000 --out value2

The hero plays against a mix of tables (wb.native names), every position it meets is labelled with the result of the
game. Two networks: right after a settlement, and when the shops are done. Writes runs/<out>/value.npz and log.jsonl.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wb.arena import TRAIN_TABLES as TABLES  # noqa: E402

TEST_SEED, TRAIN_SEED = 700_000_000, 800_000_000   # evaluation uses seeds below 100 million


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hero", default="rl:ppo4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", help="start from this run's networks")
    ap.add_argument("--games", type=int, default=1_500_000)
    ap.add_argument("--chunk", type=int, default=20_000)
    ap.add_argument("--reuse", type=int, default=1, help="passes over every chunk")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, nargs=2, default=(128, 64))
    ap.add_argument("--wild", type=float, default=0.45, help="share of games with some random shopping first")
    ap.add_argument("--led", type=float, default=0.3, help="share of games led to one of the popular sets first")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    k32 = ctypes.windll.kernel32
    k32.SetPriorityClass(ctypes.c_void_p(k32.GetCurrentProcess()), 0x4000)  # below normal
    import torch
    from torch import nn
    from wb import native
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    out = ROOT / "runs" / a.out
    out.mkdir(parents=True, exist_ok=True)

    def net():
        return nn.Sequential(nn.Linear(native.V_DIM, a.hidden[0]), nn.ReLU(), nn.Linear(*a.hidden), nn.ReLU(), nn.Linear(a.hidden[1], 1))

    nets = [net(), net()]
    if a.init:
        d = np.load(ROOT / "runs" / a.init / "value.npz")
        for k, m in enumerate(nets):
            for i, p in enumerate(m.parameters()):
                p.data = torch.from_numpy(d[f"{k}_{i}"]).clone()
    opts = [torch.optim.Adam(m.parameters(), a.lr) for m in nets]
    loss = nn.BCEWithLogitsLoss()

    def play(seed, games):
        parts = []
        for i, (opp, share) in enumerate(TABLES):
            parts.append(native.collect([a.hero, *native.seats(opp)], seed + i * (1 << 24), max(1, int(games * share)), a.threads, a.wild, a.led))
        return [np.concatenate(z) for z in zip(*parts)]

    def split(data):
        x, y, ph = data
        return [(torch.from_numpy(x[ph == k]), torch.from_numpy(y[ph == k].astype(np.float32))) for k in range(2)]

    test = split(play(TEST_SEED, min(a.chunk, a.games // 8)))
    chunks = max(1, a.games // a.chunk)
    t0 = time.time()
    log = open(out / "log.jsonl", "a", encoding="utf-8")

    def score():
        with torch.no_grad():
            return [float(loss(m(x)[:, 0], y)) for m, (x, y) in zip(nets, test)]

    print("start", [round(v, 4) for v in score()], "always the average:",
          [round(float(loss(torch.full_like(y, float(torch.logit(y.mean()))), y)), 4) for _, y in test], flush=True)
    for c in range(chunks):
        data = split(play(TRAIN_SEED + a.seed * 10_000_000 + c * a.chunk, a.chunk))
        t1 = time.time()
        for o in opts:
            for g in o.param_groups:
                g["lr"] = a.lr * (0.03 + 0.97 * 0.5 * (1 + np.cos(np.pi * c / chunks)))
        for m, o, (x, y) in zip(nets, opts, data):
            for _ in range(a.reuse):
                for b in torch.randperm(len(x)).split(1024):
                    o.zero_grad(set_to_none=True)
                    loss(m(x[b])[:, 0], y[b]).backward()
                    o.step()
        if (c + 1) % max(1, chunks // 15) == 0 or c + 1 == chunks:
            row = {"chunk": c + 1, "games": (c + 1) * a.chunk, "test_loss": score(), "sec": round(time.time() - t0)}
            log.write(json.dumps(row) + "\n"); log.flush()
            print(row, "train sec/chunk", round(time.time() - t1, 1), flush=True)
            np.savez(out / "value.npz", **{f"{k}_{i}": p.detach().numpy() for k, m in enumerate(nets) for i, p in enumerate(m.parameters())})
    for m, (x, y), name in zip(nets, test, ("after settlement", "shops done")):
        with torch.no_grad():
            p = torch.sigmoid(m(x)[:, 0]).numpy()
        q = np.clip((p * 10).astype(int), 0, 9)
        print(name, "predicted/actual:", " ".join(f"{p[q == i].mean():.2f}/{y.numpy()[q == i].mean():.2f}" for i in range(10) if (q == i).sum() > 50))


if __name__ == "__main__":
    main()
