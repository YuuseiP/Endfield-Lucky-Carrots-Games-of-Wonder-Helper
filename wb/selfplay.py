"""Games played by the worker processes of training. No torch here: that keeps a worker at about 100 MB."""
from __future__ import annotations

import random
import signal

import numpy as np

from .arena import field_table, play
from .bots import BUILDS, BuilderPolicy
from .engine import Game
from .policies import ArchetypePolicy, HeuristicPolicy
from .rl import NumpyNet, Recorder, RLPolicy

EVAL_SEED = 12345     # not the seed bench.py uses: best.pt is picked on these deals, so they flatter it
WEAK = list(ArchetypePolicy.BUILDS)
STRONG = list(BUILDS)


def worker_init():
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C reaches every process; only the main one reacts
    signal.signal(signal.SIGTERM, signal.SIG_DFL)  # this is how the pool ends its workers


def opponent(rng: random.Random, league: list):
    """40% past and present selves, 40% strong builders, 20% weak bots (real lobbies are partly filled with AI)."""
    r = rng.random()
    if league and r < 0.4:
        return RLPolicy(rng.choice(league), seed=rng.randrange(1 << 30))
    if r < 0.8:
        return BuilderPolicy(rng.choice(STRONG) if rng.random() < 0.6 else None)
    if r < 0.9:
        return HeuristicPolicy(base_risk=rng.uniform(0.25, 0.5))
    return ArchetypePolicy(rng.choice(WEAK), base_risk=rng.uniform(0.25, 0.5))


def rollout(task):
    """Play some games of one iteration. actor=None: write down the rule bot instead (warm start)."""
    actor, league, tag, first, last = task
    actor = NumpyNet(actor) if actor else None
    league = [NumpyNet(s) for s in league] + ([actor] if actor else [])
    steps, ends, final, wins = [], [], [], 0
    for gi in range(first, last):
        rng = random.Random(f"{tag}/{gi}")
        me = RLPolicy(actor, record=True, seed=rng.randrange(1 << 30)) if actor else Recorder()
        pols = [opponent(rng, league) for _ in range(4)]
        seat = rng.randrange(4)
        pols[seat] = me
        place = Game(pols, seed=rng.randrange(1 << 30)).play()[seat]
        wins += place == 1
        if me.buf:
            steps += me.buf
            ends.append(len(steps))
            final.append(1.0 if place == 1 else -(place - 1) / 6)
    obs, mask, priv, act, phi = zip(*steps)
    return (np.stack(obs), np.stack(mask), np.stack(priv), np.array(act), np.array(phi, np.float32),
            np.array(ends), np.array(final, np.float32), wins)


def eval_job(task):
    weights, first, last = task
    nets = {"me": NumpyNet(weights)} if weights else None
    wins = 0
    for i in range(first, last):
        names, seat, deal = field_table("me" if weights else "strong", i, EVAL_SEED)
        wins += play(names, deal, nets)["places"][seat] == 1
    return wins
