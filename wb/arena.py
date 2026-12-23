"""Seeded four-player matches for evaluation: policies by name, parallel play, confidence intervals."""
from __future__ import annotations

import math
import random
from functools import lru_cache
from pathlib import Path

from .bots import BUILDS, BuilderPolicy
from .engine import Game
from .policies import ArchetypePolicy, HeuristicPolicy, MCPolicy

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=16)
def _net(path: str):
    from .rl import load_net
    return load_net(path)


def weights(name: str) -> Path:
    """The file behind rl:<run> or rl:<path>.pt."""
    arg = name.partition(":")[2]
    return Path(arg) if arg.endswith(".pt") else ROOT / "runs" / arg / "best.pt"


def make(name: str, seed: int = 0, nets: dict | None = None):
    """basic | basic:<build> | mc | strong | strong:<build> | human | rl:<run or .pt path> | a key of `nets`"""
    if nets and name in nets:
        from .rl import RLPolicy
        return RLPolicy(nets[name], greedy=True)
    kind, _, arg = name.partition(":")
    if kind == "basic":
        return ArchetypePolicy(arg) if arg else HeuristicPolicy()
    if kind == "strong":
        return BuilderPolicy(arg or None)
    if kind == "human":
        rng = random.Random(seed)
        kind = "strong" if rng.random() < HUMAN_STRONG else "basic"
        return make(rng.choice([n for n in FIELD if n.startswith(kind)]), seed)
    if kind == "mc":
        return MCPolicy(n=24, seed=seed)
    if kind == "rl":
        from .rl import RLPolicy
        return RLPolicy(_net(str(weights(name))), greedy=True)
    raise ValueError(f"unknown policy {name!r}")


# The fixed opponent field used to compare policies: three quarters strong builders, one quarter weak bots.
# Win rates are only comparable between runs that used the same field and the same tables in wb/bots.py.
FIELD = tuple(f"strong:{b}" for b in BUILDS) + ("strong",) * 3 + ("basic", "basic:scavenger", "basic:seven", "basic:suit")

# "human": an opponent like the people in recorded games. Each one is a strong bot of FIELD with this probability and
# a basic one otherwise; fitted to wb/human.py by scripts/calibrate_human.py.
HUMAN_STRONG = 0.25

# Tables of three opponents for wb/native.py: one policy name for all three, or three names with "/" between them.
# WINNER: the four blessings of the person who won a recorded match against people (hearts: 28, 35 and 50 points from round 4 on).
WINNER = "strong:R21+R72+R74+R27,chase=75"
PEOPLE = "human:0.25,chase=75"          # people who do not stand on a lost round, three times out of four
# What the learned players meet in training, with shares. Not used for evaluation.
TRAIN_TABLES = ((PEOPLE, 0.2), ("sets:0.3,chase=75", 0.15), ("human:0.25", 0.1), ("human:0,chase=75", 0.1), ("human:0.6,chase=75", 0.15), ("human:1,chase=75", 0.1),
                ("human:1", 0.05), (f"{WINNER}/{PEOPLE}/{PEOPLE}", 0.15))


def wilson(wins: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval of a win rate."""
    p = wins / n
    d = 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def play(names: list[str], seed: int, nets: dict | None = None) -> dict:
    g = Game([make(n, seed + i, nets) for i, n in enumerate(names)], seed=seed)
    places = g.play()
    k = places.count(1)
    return {"names": names, "places": places, "share": [(pl == 1) / k for pl in places], "rounds": g.round,
            "history": g.history, "blessings": [list(p.blessings) for p in g.players]}


def field_table(name: str, i: int, seed: int) -> tuple[list[str], int, int]:
    """Table i of a run: the same opponents, seat and deal for every candidate, so candidates can be paired."""
    rng = random.Random(f"{seed}/{i}")
    names = [rng.choice(FIELD) for _ in range(4)]
    seat = i % 4
    names[seat] = name
    return names, seat, rng.randrange(1 << 30)
