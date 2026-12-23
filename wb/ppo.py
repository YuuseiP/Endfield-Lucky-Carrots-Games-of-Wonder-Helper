"""PPO for the shop policy: warm start, updates, checkpoints. Command line: scripts/train.py."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .arena import wilson
from .nets import ShopNet
from .rl import FEATURES
from .selfplay import eval_job, rollout, worker_init

ROOT = Path(__file__).resolve().parents[1]
LEAGUE = 12           # past versions of the learner kept as opponents


class InProcess:
    """--workers 0: play in the main process (tests, debugging)."""

    @staticmethod
    def map(f, tasks, chunksize=1):
        return [f(t) for t in tasks]

    def terminate(self):
        pass

    join = terminate


def chunks(n: int, size: int):
    return [(a, min(n, a + size)) for a in range(0, n, size)]


def collect(pool, actor, league, tag, games):
    """Rollouts of all workers, joined in game order."""
    parts = pool.map(rollout, [(actor, league, tag, a, b) for a, b in chunks(games, 32)], chunksize=1)
    shift = np.cumsum([0] + [len(p[3]) for p in parts])
    cols = [np.concatenate([p[k] for p in parts]) for k in range(5)]
    ends = np.concatenate([p[5] + s for p, s in zip(parts, shift)])
    return (*cols, ends, np.concatenate([p[6] for p in parts]), sum(p[7] for p in parts))


def evaluate(pool, weights, games) -> float:
    return sum(pool.map(eval_job, [(weights, a, b) for a, b in chunks(games, 50)], chunksize=1)) / games


# ------------------------------------------------------------------ learning
def advantages(val, phi, ends, final, lam):
    """GAE over one player's shop steps. Reward: change of the carrot potential, plus the placing at the end."""
    adv = np.zeros(len(val), np.float32)
    start = 0
    for end, r_end in zip(ends, final):
        acc = 0.0
        for t in range(end - 1, start - 1, -1):
            last = t == end - 1
            r = (r_end if last else phi[t + 1]) - phi[t]
            delta = r + (0.0 if last else val[t + 1]) - val[t]
            acc = delta + lam * (0.0 if last else acc)
            adv[t] = acc
        start = end
    return adv


def warm_start(net, opt, pool, args, dev):
    """Imitate the strong rule bot, so reinforcement starts from its level instead of from random play."""
    obs, mask, priv, act, phi, ends, final, wins = collect(pool, None, [], f"{args.seed}/warm", args.warm)
    ret = np.concatenate([np.full(b - a, r) for a, b, r in zip([0, *ends[:-1]], ends, final)]).astype(np.float32) - phi
    O, M, P, A, R = (torch.as_tensor(x, device=dev) for x in (obs, mask, priv, act, ret))
    n, held = len(act), len(act) // 10
    for _ in range(8):
        perm = torch.randperm(n - held, device=dev)
        for s in range(0, n - held, 1024):
            i = perm[s:s + 1024]
            logits, v = net(O[i], M[i], P[i])
            loss = torch.nn.functional.cross_entropy(logits, A[i]) + 0.5 * ((v - R[i]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
    with torch.no_grad():
        same = (net(O[-held:], M[-held:])[0].argmax(-1) == A[-held:]).float().mean().item()
    return {"steps": n, "bot_first": round(wins / args.warm, 4), "imitation": round(same, 4)}


def ppo_update(net, opt, batch, args, dev, it):
    obs, mask, priv, act, phi, ends, final, _ = batch
    O, M, P, A = (torch.as_tensor(x, device=dev) for x in (obs, mask, priv, act))
    with torch.no_grad():
        logits, v = net(O, M, P)
        old = torch.log_softmax(logits, -1).gather(1, A[:, None]).squeeze(1)
    val = v.cpu().numpy()
    adv = advantages(val, phi, ends, final, args.lam)
    ret = adv + val
    ADV = torch.as_tensor((adv - adv.mean()) / (adv.std() + 1e-8), device=dev)
    RET = torch.as_tensor(ret, device=dev)
    ent_w = max(args.ent * 0.5 ** (it / 200), args.ent * 0.2)
    n, kls, ents = len(act), [], []
    for _ in range(args.epochs):
        perm = torch.randperm(n, device=dev)
        for s in range(0, n, args.batch):
            i = perm[s:s + args.batch]
            logits, v = net(O[i], M[i], P[i])
            logp = torch.log_softmax(logits, -1)
            new = logp.gather(1, A[i][:, None]).squeeze(1)
            diff = new - old[i]
            ratio = diff.exp()
            a = ADV[i]
            pl = -torch.min(ratio * a, ratio.clamp(0.8, 1.2) * a).mean()
            vl = ((v - RET[i]) ** 2).mean()
            ent = -(logp.exp() * logp.masked_fill(~M[i], 0)).sum(-1).mean()
            loss = pl + 0.5 * vl - ent_w * ent
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            opt.step()
            kls.append(((ratio - 1) - diff).mean().item())
            ents.append(ent.item())
        if np.mean(kls[-(n // args.batch + 1):]) > args.kl:
            break
    return {"kl": round(float(np.mean(kls)), 4), "entropy": round(float(np.mean(ents)), 3),
            "value_fit": round(1 - float(np.var(ret - val) / (np.var(ret) + 1e-8)), 3)}


# ------------------------------------------------------------------ saving
def default_workers() -> int:
    """All cores on a rented Linux box; on the Windows desktop leave room for other programs."""
    n = os.cpu_count() or 1
    return n if sys.platform != "win32" else max(1, min(10, n - 2))


def save_atomic(obj, path: Path):
    """Never leaves a half-written file: write next to it, flush to disk, then swap."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    for wait in (0.1, 0.5, 2.0, None):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: somebody (the helper, a virus scanner) is reading the old file
            if wait is None:
                raise
            time.sleep(wait)


def weights_of(net) -> dict:
    return {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}


def rng_state() -> dict:
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def set_rng_state(s: dict):
    torch.set_rng_state(s["torch"])
    if s["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


# ------------------------------------------------------------------ main
FREE = ("iters", "workers", "device", "resume", "out", "patience", "init")  # may differ when a run is continued


def parse(argv=None):
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "runs" / "ppo5"))
    ap.add_argument("--resume", action="store_true", help="continue from checkpoint.pt in --out; starts anew when there is none")
    ap.add_argument("--init", help="a new run starts from the weights in this .pt instead of imitating the rule bot; use it "
                    "after the rules in wb/engine.py changed, scores start over")
    ap.add_argument("--iters", type=int, default=600, help="stop after this many iterations in total")
    ap.add_argument("--patience", type=int, default=150, help="stop when best.pt has not improved for this many (0 = never)")
    ap.add_argument("--games", type=int, default=1024, help="games per iteration")
    ap.add_argument("--warm", type=int, default=4000, help="games of the rule bot to imitate first (0 = from scratch)")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-games", type=int, default=4000, help="4000 gives about +-1.4%%")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--ent", type=float, default=0.01, help="entropy weight, halved every 200 iterations down to a fifth")
    ap.add_argument("--lam", type=float, default=0.97, help="GAE lambda")
    ap.add_argument("--kl", type=float, default=0.02, help="end the epochs early beyond this policy change")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=default_workers(), help="processes that play; 0 = play in this one")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    out = Path(args.out)
    ckpt_path, log_path = out / "checkpoint.pt", out / "log.jsonl"
    ck = None
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ck["features"] != FEATURES:
            sys.exit("wb/bots.py 或 wb/rl.py 在这次训练开始后改过，网络输入的含义变了，不能续训；请换一个 --out 重新开始")
        for k, v in ck["args"].items():
            if k not in FREE:
                setattr(args, k, v)
    elif any(out.glob("*.pt")):
        sys.exit(f"{out} 里已经有权重：续训请加 --resume，新训练请换一个 --out")
    if args.init and not ck:
        init = torch.load(args.init, map_location="cpu", weights_only=False)
        if init.get("features") != FEATURES:
            sys.exit(f"{args.init} 是用别的网络输入练的，不能拿来开头")
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    torch.manual_seed(args.seed)
    net = ShopNet().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    st = {"iter": 0, "league": [], "best": -1.0, "best_iter": 0, "bot_first": None}
    stop = {"n": 0}

    def on_stop(*_):
        stop["n"] += 1
        if stop["n"] > 1:
            raise KeyboardInterrupt
        print("收到停止信号：这一轮跑完就存盘退出（再来一次立即退出，已存的检查点不受影响）", flush=True)

    def save():
        save_atomic({"model": net.state_dict(), "opt": opt.state_dict(), "rng": rng_state(), "features": FEATURES,
                     "args": vars(args), **st}, ckpt_path)

    def write_log(rec):
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        with open(log_path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec) + "\n")

    def judge(rec, it):
        """Evaluate, and keep the weights when they are the best so far."""
        w = weights_of(net)
        ev = evaluate(pool, w, args.eval_games)
        lo, hi = wilson(ev * args.eval_games, args.eval_games)
        rec.update(eval_first=round(ev, 4), eval_ci=[round(lo, 4), round(hi, 4)], bot_first=st["bot_first"])
        if ev > st["best"]:
            st["best"], st["best_iter"] = ev, it
            save_atomic({"model": w, "features": FEATURES, "iter": it, "eval_first": ev, "bot_first": st["bot_first"]},
                        out / "best.pt")

    if ck:
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        set_rng_state(ck["rng"])
        st = {k: ck[k] for k in st}
        if log_path.exists():  # drop lines written after the checkpoint
            keep = [x for x in log_path.read_text(encoding="utf-8").splitlines() if json.loads(x)["iter"] <= st["iter"]]
            log_path.write_text("".join(x + "\n" for x in keep), encoding="utf-8", newline="\n")
    print(f"设备 {dev}，{args.workers} 个进程，从第 {st['iter'] + 1} 轮到第 {args.iters} 轮，输出 {out}", flush=True)
    previous = {s: signal.signal(s, on_stop) for s in (signal.SIGINT, signal.SIGTERM)}  # Ctrl+C, and plain `kill`
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")  # read by the workers when they start: one thread each
    pool = mp.get_context("spawn").Pool(args.workers, worker_init) if args.workers else InProcess()
    try:
        if not ck:
            t0 = time.time()
            rec = {"iter": 0}
            st["bot_first"] = round(evaluate(pool, None, args.eval_games), 4)  # the rule bot on the same deals
            if args.init:
                net.load_state_dict({k: torch.as_tensor(v) for k, v in init["model"].items()})
            elif args.warm:
                rec.update(warm_start(net, opt, pool, args, dev))
                opt = torch.optim.Adam(net.parameters(), lr=args.lr)
            judge(rec, 0)
            write_log({**rec, "sec": round(time.time() - t0, 1)})
            save()
        while st["iter"] < args.iters and not stop["n"]:
            if args.patience and st["iter"] - st["best_iter"] >= args.patience:
                print(f"{args.patience} 轮没有更好的评估，停止；最好的是第 {st['best_iter']} 轮 {st['best']:.1%}", flush=True)
                break
            it = st["iter"] + 1
            t0 = time.time()
            batch = collect(pool, weights_of(net), st["league"], f"{args.seed}/{it}", args.games)
            t1 = time.time()
            rec = {"iter": it, "train_first": round(batch[7] / args.games, 4), "steps": len(batch[3])}
            rec.update(ppo_update(net, opt, batch, args, dev, it))
            took = {"sim_sec": round(t1 - t0, 2), "learn_sec": round(time.time() - t1, 2)}
            if it % args.eval_every == 0:
                st["league"] = [*st["league"], weights_of(net)][-LEAGUE:]
                judge(rec, it)
            st["iter"] = it
            write_log({**rec, **took, "sec": round(time.time() - t0, 1)})
            save()
    finally:
        pool.terminate()
        pool.join()
        for s, h in previous.items():
            signal.signal(s, h)
    print(f"停在第 {st['iter']} 轮，检查点 {ckpt_path}；最好的评估 {st['best']:.1%}（第 {st['best_iter']} 轮），"
          f"规则 bot 在同样的牌局上 {st['bot_first']:.1%}", flush=True)
    return st
