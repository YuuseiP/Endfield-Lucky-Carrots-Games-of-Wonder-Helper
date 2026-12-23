"""The C++ simulator plays the same games as the Python one, and the search never uses hidden information."""
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wb import arena, native  # noqa: E402
from wb.engine import Game  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def nets():
    """A random value network: the runs folder is not part of the repository."""
    rng = np.random.default_rng(3)
    native.set_values("random", [[rng.normal(0, 0.2, s) for s in ((32, native.V_DIM), 32, (16, 32), 16, (1, 16), 1)] for _ in range(2)])
    native.Learner((32, 16, 32, 16, 32, 16, 32, 16), seed=5).publish("random")


def play_python(names, seed):
    g = Game([arena.make(n) for n in names], seed=seed)
    places = g.play()
    return {"places": places, "rounds": g.round, "top": [max(s for _, s, _ in h["result"].values()) for h in g.history],
            "end": [(p.hp, p.gold, p.cap_perm, p.extra_perm, len(p.deck)) for p in g.players]}


def test_same_games_as_python():
    pool = list(arena.FIELD) + ["basic:small", "basic:face"]
    for s in range(250):
        r = random.Random(s)
        names, seed = [r.choice(pool) for _ in range(4)], r.randrange(1 << 30)
        assert play_python(names, seed) == native.play_py(names, seed), (names, seed)


@pytest.mark.parametrize("value", ["", ",value=random", ",info=2", ",value=random,info=2"])
def test_search_ignores_hidden_information(value):
    got = native.probe(f"search:strong,all=24{value}", ["strong", "basic", "human"], 11, 12 if "value" in value else 4)
    for q, (asked, changed) in got.items():
        assert changed == 0, (q, asked, changed)
    assert got["draw"][0] > 50 and got["shop"][0] > 50 and got["pack"][0] + got["change"][0] > 10


def test_search_on_the_learned_player_ignores_hidden_information():
    got = native.probe("search:random,all=24,value=random,info=2", ["strong", "basic", "human"], 11, 12)
    assert all(changed == 0 for _, changed in got.values()), got
    assert got["draw"][0] > 30 and got["shop"][0] > 50


def test_learning():
    """The learner takes over the strong bot's decisions, then PPO moves it by about the step it was allowed."""
    me = native.Learner((32, 16, 32, 16, 32, 16, 32, 16), seed=5)
    h = native.Hyper(lr=3e-3, clip=0.2, max_norm=1, batch=512, epochs=4, threads=2, teach=1, seed=1)
    shop, draw, step, logp, ends, won = native.rollout("strong", ["basic"], 5, 600, 2, True)
    assert ends[-1] == len(step) == len(shop) + len(draw) and 0.2 < won.mean() < 0.9
    y = np.repeat(won, np.diff(ends, prepend=0)).astype(np.float32)
    first, *_, last = [me.step(shop, draw, step, logp, y, y, h) for _ in range(4)]
    assert last[3] < 0.6 * first[3] and last[2] < first[2]
    me.publish("copy")
    shop, draw, step, logp, ends, won = native.rollout("actor:copy", ["basic"], 5000, 300, 2, False)
    allowed = (step[:, 2][:, None] >> np.arange(7) & 1).astype(bool)
    assert allowed[np.arange(len(step)), step[:, 1]][step[:, 0] == 0].all() and (logp <= 0).all()
    y = np.repeat(won, np.diff(ends, prepend=0)).astype(np.float32)
    kl = me.step(shop, draw, step, logp, y - y.mean(), y, native.Hyper(lr=0, clip=0.2, max_norm=1, batch=512, epochs=1, threads=2, teach=0, seed=1))[0]
    assert abs(kl) < 1e-6      # the learner scores its own games as the player did
    shop, draw, step, logp, ends, won = native.rollout("loop:actor:copy", ["basic"], 5000, 300, 2, False, led=1.0)
    assert ends[-1] == len(step) == len(shop) + len(draw)
    y = np.repeat(won, np.diff(ends, prepend=0)).astype(np.float32)
    kl = me.step(shop, draw, step, logp, y - y.mean(), y, native.Hyper(lr=0, clip=0.2, max_norm=1, batch=512, epochs=1, threads=2, teach=0, seed=1))[0]
    assert abs(kl) < 1e-6      # with LoopBot over it (loop=1) only its own steps are written down


def test_a_saved_player_plays_the_same():
    ws = native.actor_arrays("random")
    native.set_actor("again", ws)
    a, b = [native.play([f"actor:{n}", "basic", "strong", "basic"], 7, 200, 2)[0] for n in ("random", "again")]
    assert (a == b).all()


def test_the_check_would_notice_a_cheat():
    """The same check on the modes that do look at the opponents or the pile."""
    got = native.probe("search:strong,all=24,cheat=2,value=random", ["strong", "basic", "human"], 11, 12)
    assert got["draw"][1] > 5
    got = native.probe("search:strong,all=24,cheat=1", ["strong", "basic", "human"], 11, 4)
    assert got["draw"][1] + got["shop"][1] > 5


def test_people_who_are_behind_draw_on():
    """chase=100: nobody stands on a lost round while there are cards left, so more of them bust."""
    a, b = native.spec("human:0.25,chase=75"), native.spec("search:ppo5,all=8,chase=75")
    assert (a.kind, a.chase, round(a.risk, 2), b.chase, native.spec("strong").chase) == (3, 75, 0.25, 75, 0)
    out = [native.play([f"strong:chase={n}"] * 4, 5_000_000, 300)[0] for n in (0, 100)]
    assert (out[0] != out[1]).any() and all(len(o) == 300 for o in out)


def test_forced_blessings_are_bought_and_my_scores_are_kept():
    """force=: for experiments, blessings bought whenever the shelf has them. play() also gives my score of every round."""
    assert native.spec("search:strong,all=0,force=R61+R72").wish == native.wish_mask(["R61", "R72"])
    assert native.spec("search:strong,all=0").wish == 0
    has = lambda m, b: (m >> np.uint64(native.B_IDX[b]) & np.uint64(1)).astype(bool).mean()
    (out, forced), (_, usual) = [native.play([name, "basic", "strong", "basic"], 3, 300, 2)
                                 for name in ("search:strong,all=0,force=R61+R35", "search:strong,all=0")]
    assert has(forced, "R61") > has(usual, "R61") + 0.2 and has(forced, "R35") > has(usual, "R35") + 0.2
    m = native.engine.MAX_ROUNDS
    mine, top = out[:, 2 + 2 * m:], out[:, 2:2 + m]
    assert out.shape[1] == 2 + 3 * m and (mine[:, 0] > -2).all()          # everybody plays round 1
    played = mine > -2
    assert (mine[played] <= np.maximum(top[played], 0)).all()              # nobody beats the best of the round
    assert ((mine == -2) | (np.arange(1, m + 1) <= out[:, 1:2])).all()      # no score after the last round


def test_forced_only_where_the_loop_pays():
    """when=1: a forced R61 or R72 only with the other half, or two suit blessings and half the deck of one suit."""
    assert native.spec("search:strong,all=0,force=R61,when=1").when == 1 and native.spec("search:strong,all=0").when == 0
    has = lambda m, b: (m >> np.uint64(native.B_IDX[b]) & np.uint64(1)).astype(bool).mean()
    got = {name: has(native.play([name, "basic", "strong", "basic"], 3, 300, 2)[1], "R61")
           for name in ("search:strong,all=0,force=R61", "search:strong,all=0,force=R61,when=1", "search:strong,all=0")}
    forced, when, usual = got.values()
    assert forced > when + 0.2 and when >= usual
