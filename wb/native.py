"""The simulator, bots and networks in C++ (native/), built on first use and called through ctypes.

About a thousand times faster than wb/engine.py, which stays the reference: tests/test_native.py plays the same seeds
through both and compares them game by game. The tables of wb/engine.py, wb/bots.py and wb/policies.py are written
into native/tables.h at build time, so numbers are only ever changed in the Python files.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from . import arena, bots, engine, policies

SRC = Path(__file__).resolve().parents[1] / "native"
OUT = SRC / "build"
B_IDS = list(engine.BLESSINGS)
B_IDX = {b: i for i, b in enumerate(B_IDS)}


def _tables() -> str:
    n = len(B_IDS)
    num = lambda xs: "{" + ", ".join(repr(x) for x in xs) + "}"
    rounds = [(0, 0, 0, 0, 0, 0)] + [(*engine.ROUND_TABLE[r][0], engine.ROUND_TABLE[r][1]) for r in range(1, 31)]
    pair = [[bots.PAIR.get((a, b), 0) for b in B_IDS] for a in B_IDS]
    k = bots.KNOB
    wishes = lambda kind, table: [sum(1 << B_IDX[b] for b in table(n.partition(":")[2])) if ":" in n else 0
                                  for n in arena.FIELD if n.split(":")[0] == kind]
    sets = [sum(1 << B_IDX[b] for b in s.split() if b in engine.MAIN_BLESSINGS) for s in bots.SETS.values()]
    strong = wishes("strong", lambda b: bots.BUILDS[b].split())
    basic = wishes("basic", lambda b: policies.ArchetypePolicy.BUILDS[b])
    return "\n".join([
        "// written by wb/native.py from the Python tables; do not edit", "#pragma once", "namespace wb {",
        "enum Bless {" + ", ".join(f"{b} = {i}" for i, b in enumerate(B_IDS)) + "};",
        f"constexpr int N_BLESS = {n}, N_MAIN = {len(engine.MAIN_BLESSINGS)};",
        f"static const int FAMILY[{n}] = {num([int(b[1]) for b in B_IDS])};",
        "static const int ROUND_TABLE[31][6] = {" + ", ".join(num(r) for r in rounds) + "};",
        f"static const double VALUE[{n}] = {num([bots.VALUE[b] for b in B_IDS])};",
        f"static const int PAIR[{n}][{n}] = {{" + ", ".join(num(r) for r in pair) + "};",
        f"static const double ITEM_V[11] = {num([bots.ITEM[i] for i in engine.SHELF_ITEMS])};",
        f"constexpr double K_GOLD_EARLY = {k['gold_early']}, K_GOLD_LATE = {k['gold_late']}, K_LOOK_BLESS = {k['look_bless']}, "
        f"K_LOOK_ITEM = {k['look_item']}, K_ITEM = {k['item']}, K_WISH = {k['wish']};",
        f"static const int BASIC_VALUE[{n}] = {num([policies.BLESSING_VALUE.get(b, 2) for b in B_IDS])};",
        f"constexpr int N_SETS = {len(sets)};",
        "static const unsigned long long SETS[] = {" + ", ".join(f"{x}ULL" for x in sets) + "};",
        f"static const int SYNERGY[{len(policies.SYNERGY)}][3] = {{" + ", ".join(f"{{{a}, {b}, {v}}}" for a, b, v in policies.SYNERGY) + "};",
        f"constexpr double HUMAN_STRONG = {arena.HUMAN_STRONG};",
        f"constexpr int N_STRONG = {len(strong)}, N_BASIC = {len(basic)};",
        "static const unsigned long long STRONG_WISH[] = {" + ", ".join(f"{x}ULL" for x in strong) + "}, BASIC_WISH[] = {"
        + ", ".join(f"{x}ULL" for x in basic) + "};",
        "}", ""])


def _build() -> Path:
    tables = _tables()
    text = tables + "".join((SRC / f).read_text(encoding="utf-8") for f in sorted(os.listdir(SRC)) if f.endswith((".hpp", ".cpp")))
    dll = OUT / f"witch-{hashlib.sha1(text.encode()).hexdigest()[:12]}.dll"
    if dll.exists():
        return dll
    gxx = shutil.which("g++") or r"C:\msys64\ucrt64\bin\g++.exe"
    OUT.mkdir(exist_ok=True)
    (OUT / "tables.h").write_text(tables, encoding="utf-8")
    tmp = OUT / f"{os.getpid()}.dll"
    cmd = [gxx, "-std=c++17", "-O3", "-mavx2", "-mfma", "-ffp-contract=off", "-shared", "-static", "-I", str(OUT), "-o", str(tmp), str(SRC / "api.cpp")]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env={**os.environ, "PATH": str(Path(gxx).parent) + os.pathsep + os.environ["PATH"]},
                       creationflags=subprocess.CREATE_NO_WINDOW)
    if r.returncode:
        raise RuntimeError(f"g++ exit {r.returncode}\n{r.stderr[-4000:]}")
    try:
        os.replace(tmp, dll)
    except PermissionError:               # another process has built and loaded the same file meanwhile
        if not dll.exists():
            raise
        tmp.unlink()
    for old in OUT.glob("witch-*.dll"):
        if old != dll:
            try:
                old.unlink()
            except OSError:
                pass  # in use by another process
    return dll


lib = C.CDLL(str(_build()))


def set_rules(pack_seconds: float = 7.0, temp_gain: bool = True) -> None:
    """For experiments: how long the assistant takes over a card pack, and whether the cards of 一即为三 count as gained."""
    lib.set_rules(round(10 * pack_seconds), int(temp_gain))


set_rules(float(os.environ.get("WITCH_PACK", 7)), os.environ.get("WITCH_TEMP", "1") == "1")


class Spec(C.Structure):
    _fields_ = [("kind", C.c_int32), ("net", C.c_int32), ("wish", C.c_uint64), ("risk", C.c_double), ("n_shop", C.c_int32),
                ("n_draw", C.c_int32), ("n_pick", C.c_int32), ("cheat", C.c_int32), ("margin", C.c_double), ("value", C.c_int32 * 2),
                ("info", C.c_int32), ("threads", C.c_int32), ("ms", C.c_int32), ("actor", C.c_int32), ("lock", C.c_int32), ("chase", C.c_int32), ("loop", C.c_int32),
                ("when", C.c_int32)]


lib.play_batch.argtypes = [C.POINTER(Spec), C.c_uint64, C.c_int, C.c_int, C.c_void_p, C.c_void_p]
lib.play_rows.argtypes = [C.POINTER(Spec), C.c_uint64, C.c_int, C.c_void_p, C.c_int]
lib.play_py.argtypes = [C.POINTER(Spec), C.c_uint64, C.POINTER(C.c_int32)]
_nets: dict[str, int] = {}
_ORDER = ("s1.weight", "s1.bias", "s2.weight", "s2.bias", "o1.weight", "o1.bias", "mix.weight", "mix.bias", "slot.weight",
          "slot.bias", "other.weight", "other.bias")


def add_net(name: str, state: dict) -> int:
    """state: the weights of a ShopNet (numpy or torch)."""
    ws = [np.ascontiguousarray(getattr(state[k], "numpy", lambda k=k: state[k])(), dtype=np.float32) for k in _ORDER]
    ptr = (C.POINTER(C.c_float) * len(ws))(*[w.ctypes.data_as(C.POINTER(C.c_float)) for w in ws])
    _nets[name] = lib.add_net(ws[1].shape[0], ws[5].shape[0], ptr)
    return _nets[name]


# ---------------------------------------------------------------- learned players (scripts/train_actor.py)
_dims = (C.c_int32 * 5)()
lib.actor_dims(_dims)
S_DIM, D_DIM, SHOP_ROW, OFFER_DIM, N_KEYS = _dims
_actors: dict[str, int] = {}


def set_actor(name: str, ws) -> int:
    """ws: 12 arrays of the shop network (order of _ORDER), then 6 of the draw network."""
    ws = [np.ascontiguousarray(w, dtype=np.float32) for w in ws]
    ptr = (C.POINTER(C.c_float) * len(ws))(*[w.ctypes.data_as(C.POINTER(C.c_float)) for w in ws])
    _actors[name] = lib.set_actor(_actors.get(name, -1), ws[1].shape[0], ws[5].shape[0], ws[13].shape[0], ws[15].shape[0], ptr)
    return _actors[name]


def actor(name: str) -> int:
    if name not in _actors:
        d = np.load(arena.ROOT / "runs" / name / "actor.npz")
        set_actor(name, [d[f"w{k}"] for k in range(18)])
    return _actors[name]


def actor_arrays(name: str) -> list[np.ndarray]:
    """What set_actor takes."""
    d = (C.c_int32 * 4)()
    lib.get_actor(_actors[name], d, None)
    h, e, a, b = d
    out = [np.zeros(s, np.float32) for s in ((h, S_DIM), h, (h, h), h, (e, OFFER_DIM), e, (e, h + 2 * e), e, (1, e), 1, (2, h + e), 2,
                                             (a, D_DIM), a, (b, a), b, (1, b), 1)]
    lib.get_actor(_actors[name], d, (C.POINTER(C.c_float) * len(out))(*[w.ctypes.data_as(C.POINTER(C.c_float)) for w in out]))
    return out


class Hyper(C.Structure):
    _fields_ = [("lr", C.c_float), ("clip", C.c_float), ("ent", C.c_float), ("ent_draw", C.c_float), ("max_norm", C.c_float), ("batch", C.c_int32),
                ("epochs", C.c_int32), ("threads", C.c_int32), ("teach", C.c_int32), ("seed", C.c_uint64)]


class Learner:
    """PPO on the CPU (native/learn.hpp). There is one per process."""

    def __init__(self, sizes=(256, 64, 128, 64, 256, 64, 256, 64), seed: int = 1):
        lib.learner_new.argtypes = [C.c_void_p, C.c_uint64]
        lib.learner_new((C.c_int32 * 8)(*sizes), seed)

    def state(self) -> np.ndarray:
        x = np.zeros(lib.learner_size(), np.uint8)
        lib.learner_save(x.ctypes.data_as(C.c_void_p))
        return x

    def load(self, x: np.ndarray) -> None:
        assert len(x) == lib.learner_size(), "saved by a version with other inputs"
        lib.learner_load(np.ascontiguousarray(x).ctypes.data_as(C.c_void_p))

    def publish(self, name: str) -> None:
        """The player as it is now becomes actor:<name>."""
        _actors[name] = lib.learner_actor(_actors.get(name, -1))

    def values(self, shop, draw, threads: int):
        a, b = np.empty(len(shop), np.float32), np.empty(len(draw), np.float32)
        lib.learner_values(*[C.c_void_p(shop.ctypes.data), len(shop), C.c_void_p(draw.ctypes.data), len(draw), threads, C.c_void_p(a.ctypes.data), C.c_void_p(b.ctypes.data)])
        return a, b

    def step(self, shop, draw, step, logp, adv, ret, h: Hyper) -> list[float]:
        """kl, entropy of the shop, value loss, policy loss, gradient norm"""
        stats = (C.c_double * 5)()
        lib.learner_step(*[C.c_void_p(np.ascontiguousarray(x).ctypes.data) for x in (shop, draw, step, logp, adv, ret)], len(step), C.byref(h), stats)
        return list(stats)


def seats(table: str) -> list[str]:
    """The three opponents of a table as wb/arena.py writes it."""
    names = table.split("/")
    return names * 3 if len(names) == 1 else names


def rollout(hero: str, tables, seed: int, games: int, threads: int, teach: bool, buf=None, led: float = 0.0):
    """The decisions of `hero` (actor:<name> exploring, or any policy when teach) in games against each table in
    turn: (shop rows, draw rows, steps of (kind 0 shop / 1 draw, action, allowed actions as bits, row), log
    probabilities, end of every game among the steps, came first). `buf`: reuse the memory of an earlier call."""
    if buf is None:
        buf = [np.empty((games * 48, SHOP_ROW), np.float32), np.empty((games * 16, D_DIM), np.float32), np.empty((games * 64, 4), np.int32),
               np.empty(games * 64, np.float32), np.empty(games, np.int32), np.empty(games, np.uint8)]
    shop, draw, step, logp, ends, won = buf
    specs = (Spec * (4 * len(tables)))(*[spec(n) for t in tables for n in [hero, *seats(t)]])
    f, v, i = lib.rollout, C.c_void_p, C.c_int
    f.argtypes = [v, i, C.c_uint64, i, i, i, C.c_double, v, i, v, i, v, v, i, v, v]
    n = f(specs, len(tables), seed, games, threads, int(teach), led, shop.ctypes.data, len(shop), draw.ctypes.data, len(draw), step.ctypes.data,
          logp.ctypes.data, len(step), ends.ctypes.data, won.ctypes.data)
    if n < 0:
        raise RuntimeError("rollout: arrays too small")
    draws = int((step[:n, 0] == 1).sum())
    return shop[:n - draws], draw[:draws], step[:n], logp[:n], ends[:games], won[:games]


def wish_mask(build) -> int:
    return sum(1 << B_IDX[b] for b in build)


# ---------------------------------------------------------------- value networks (wb/value.py trains them)
V_DIM = lib.value_dim()
_values: dict[str, tuple[int, int]] = {}


def set_values(name: str, nets) -> None:
    """nets: two lists [w1, b1, w2, b2, w3, b3], after a settlement and after the shops."""
    at = _values.get(name, (-1, -1))
    out = []
    for k, ws in zip(at, nets):
        ws = [np.asarray(w, dtype=np.float32) for w in ws]
        ws[0] = np.pad(ws[0], ((0, 0), (0, V_DIM - ws[0].shape[1])))      # an older network: the inputs added since are at the end
        ws = [np.ascontiguousarray(w) for w in ws]
        ptr = (C.POINTER(C.c_float) * 6)(*[w.ctypes.data_as(C.POINTER(C.c_float)) for w in ws])
        out.append(lib.set_value(k, ws[1].shape[0], ws[3].shape[0], ptr))
    _values[name] = tuple(out)


def value_nets(name: str) -> tuple[int, int]:
    if name not in _values:
        d = np.load(arena.ROOT / "runs" / name / "value.npz")
        set_values(name, [[d[f"{k}_{i}"] for i in range(6)] for k in range(2)])
    return _values[name]


def collect(names, seed: int, games: int, threads: int = 4, wild: float = 0.0, led: float = 0.0):
    """(states, came first, phase) that the first name met in `games` games; a share `wild` of them with random shopping, a
    share `led` with the pieces of a popular set put on its shelf."""
    cap = games * 32
    x, won, phase = np.empty((cap, V_DIM), np.float32), np.empty(cap, np.uint8), np.empty(cap, np.uint8)
    lib.collect.argtypes = [C.POINTER(Spec), C.c_uint64, C.c_int, C.c_int, C.c_double, C.c_double] + [C.c_void_p] * 3 + [C.c_int]
    n = lib.collect((Spec * 4)(*map(spec, names)), seed, games, threads, wild, led, x.ctypes.data, won.ctypes.data, phase.ctypes.data, cap)
    return x[:n], won[:n], phase[:n]


def deal_test(start: str, hero: str, opponents, value: str, sets, seed: int, games: int, threads: int, scripted: bool = False) -> np.ndarray:
    """[set, game, (came first or -1, value network then, value network after the next shops, cap)], see native/api.cpp."""
    s, out = np.asarray(sets, np.int32), np.empty((len(sets), games, 4), np.float32)
    lib.deal_test.argtypes = [C.c_void_p, C.c_void_p, C.c_uint64, C.c_int, C.c_int, C.c_void_p, C.c_int, C.c_int, C.c_void_p]
    lib.deal_test((Spec * 5)(*map(spec, [start, *opponents, hero])), (C.c_int32 * 2)(*value_nets(value)), seed, games, threads, s.ctypes.data, len(s), int(scripted), out.ctypes.data)
    return out


_pool = None


def pool(games: int = 6000, per_round: int = 3000, seed: int = 910_000_000):
    """The imagined opponents of the honest search. The seed is far from every evaluation seed."""
    global _pool
    if _pool is None:
        lib.build_pool.argtypes = [C.c_uint64, C.c_int, C.c_int]
        _pool = lib.build_pool(seed, games, per_round)
    return _pool


def spec(name: str) -> Spec:
    """The policy names of wb/arena.py (basic, strong, human, rl:<run>, with builds; also strong:R21+R72+...), human:<share of strong>,
    actor:<run> (scripts/train_actor.py), and

    search:<run of either kind, or strong>[,shop=N][,draw=N][,pick=N][,all=N][,margin=x][,cheat=1|2][,value=<run>][,info=0|1|2]
        [,threads=N][,ms=N][,lock=0|1][,chase=N][,loop=1][,look=1][,force=R61+R72[,when=1]]   N simulations per decision, at most ms milliseconds;
        info: see native/search.hpp. lock: once nobody else draws, 2 stands when alone in front, 1 when level with somebody too,
        0 never without a simulation. force: for experiments, these blessings are bought whenever the shelf has one and they can be;
        with when=1 扩军 and 汇聚 only where the loop pays (native/search.hpp fits).

    look=1: judge a visit to the shop after one more round instead of right away.
    loop:<one of these>, or loop=1 in a search: with 扩军 and 汇聚 it shops as LoopBot in native/bots.hpp.
    sets:<share>: people who go for one of the popular sets of wb/bots.py with this probability, else human:0.25.
    chase=N also after basic, strong, human or sets ("human:0.5,chase=75"): N percent of these players never stand on a lost round.
    """
    kind, _, arg = name.partition(":")
    if kind in ("basic", "strong", "human", "sets") and "chase=" in arg:
        rest, _, n = arg.rpartition("chase=")
        s = Spec.from_buffer_copy(spec(f"{kind}:{rest.rstrip(',')}"))
        s.chase = int(n)
        return s
    if kind == "loop":
        s = Spec.from_buffer_copy(spec(arg))
        s.loop = 1
        return s
    if kind == "sets":
        return Spec(6, 0, 0, float(arg))
    if kind == "basic":
        return Spec(0, 0, wish_mask(policies.ArchetypePolicy.BUILDS[arg]) if arg else 0, 0.35)
    if kind == "strong":
        return Spec(1, 0, wish_mask((bots.BUILDS.get(arg) or arg.replace("+", " ")).split()) if arg else 0, 0.0)
    if kind == "human":
        return Spec(3, 0, 0, float(arg) if arg else arena.HUMAN_STRONG)
    if kind == "rl":
        if name not in _nets:
            from .rl import load_net
            add_net(name, load_net(arena.weights(name)).w)
        return Spec(2, _nets[name], 0, 0.0)
    if kind == "actor":
        return Spec(kind=5, actor=actor(arg))
    if kind == "search":
        base, *opts = arg.split(",")
        o = {"margin": 0, "cheat": 0, "all": 200, "value": None, "info": 0, "threads": 1, "ms": 0, "lock": 2, "chase": 0, "loop": 0, "look": 0,
             "force": "", "when": 0} | dict(x.split("=") for x in opts)
        o["cheat"] = int(o["cheat"])
        if not o["cheat"]:
            pool()
        n = [int(o.get(k, o["all"])) for k in ("shop", "draw", "pick")]
        learned = base in _actors or (arena.ROOT / "runs" / base / "actor.npz").exists()
        force = wish_mask(o["force"].split("+")) if o["force"] else 0
        return Spec(4, -1 if base == "strong" or learned else spec(f"rl:{base}").net, force, 0.0, *n, o["cheat"], float(o["margin"]),
                    (C.c_int32 * 2)(*((value_nets(o["value"])[0], -1) if int(o["look"]) else value_nets(o["value"]) if o["value"] else (-1, -1))),
                    int(o["info"]), int(o["threads"]), int(o["ms"]), actor(base) if learned else -1, int(o["lock"]), int(o["chase"]), int(o["loop"]), int(o["when"]))
    raise ValueError(f"unknown policy {name!r}")


def play_py(names, seed: int) -> dict:
    out = (C.c_int32 * 40)()
    lib.play_py((Spec * 4)(*map(spec, names)), seed, out)
    n = out[4]
    return {"places": list(out[:4]), "rounds": n, "top": list(out[5:5 + n]), "end": [tuple(out[20 + 5 * i:25 + 5 * i]) for i in range(4)]}


def play(names, seed: int, games: int, threads: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Games with seeds seed, seed + 1, ... as the first name sees them: rows of (place, rounds, best score of round
    1, 2, ... with -1 for everybody bust and -2 for not played, its number of main blessings after the shops of round
    1, 2, ... or -2, its own score in round 1, 2, ... with -1 for bust and -2 for out of the game), and its final
    blessings as bit masks (B_IDS order). Who starts is drawn in every game, so the seats need no rotation."""
    out, bless = np.zeros((games, 2 + 3 * engine.MAX_ROUNDS), np.int16), np.zeros(games, np.uint64)
    lib.play_batch((Spec * 4)(*map(spec, names)), seed, games, threads, out.ctypes.data, bless.ctypes.data)
    return out, bless


def wins(names, seed: int, games: int, threads: int = 4) -> np.ndarray:
    return play(names, seed, games, threads)[0][:, 0] == 1


def rows(names, seed: int, games: int) -> np.ndarray:
    """(game, seat, round, score, bust, hp left, cap, main blessings, deck size) for every living seat of every round."""
    out = np.zeros((games * 60, 9), np.int32)
    return out[:lib.play_rows((Spec * 4)(*map(spec, names)), seed, games, out.ctypes.data, len(out))]


QUESTIONS = ("draw", "discard", "recruit", "shop", "suit", "pack", "change")


def probe(hero: str, opponents, seed: int, games: int) -> dict:
    """Ask the search on seat 0 everything twice, the second time with all hidden information replaced:
    {question: (asked, answers that changed)}."""
    out = (C.c_int64 * 14)()
    lib.probe.argtypes = [C.POINTER(Spec), C.c_uint64, C.c_int, C.POINTER(C.c_int64)]
    lib.probe((Spec * 4)(*map(spec, [hero, *opponents])), seed, games, out)
    return {q: (out[k], out[7 + k]) for k, q in enumerate(QUESTIONS)}


# ---------------------------------------------------------------- questions from the assistant (wb/brain.py)
class SeatView(C.Structure):
    _fields_ = [(k, C.c_int32) for k in ("alive", "hp", "points", "cap", "extra", "stood", "busted", "cards")] + [
        ("shown", C.c_int32 * 4), ("open_cap", C.c_int32), ("open_extra", C.c_int32), ("known", C.c_int32), ("n_bless", C.c_int32),
        ("bless", C.c_int32 * 8), ("n_cards", C.c_int32), ("card", (C.c_int32 * 4) * 96)]


class View(C.Structure):
    _fields_ = [(k, C.c_int32) for k in ("round", "turn", "gold", "cap_perm", "extra_perm", "no_gold", "n_bless")] + [
        ("bless", C.c_int32 * 8), ("suit_pick", C.c_int32 * 4), ("used_lo", C.c_int32), ("used_hi", C.c_int32),
        ("n_cards", C.c_int32), ("card", (C.c_int32 * 5) * 96), ("unknown_bust", C.c_int32), ("room", C.c_int32),
        ("seat", SeatView * 4), ("n_offers", C.c_int32), ("offer", (C.c_int32 * 4) * 5), ("bought", C.c_int32),
        ("refresh_cost", C.c_int32), ("spent", C.c_int32)]


assert C.sizeof(View) == lib.view_size()
lib.ask.argtypes = [C.POINTER(Spec), C.POINTER(View), C.c_uint64, C.c_int, C.POINTER(C.c_int32), C.POINTER(C.c_double), C.c_int]
DRAW, SHOP, PACK, CHANGE = 0, 3, 5, 6
PAGE_BLESS, PAGE_DECK, PAGE_HAND, SOME_ENCH = 1, 2, 4, 5


def ask(player: Spec, view: View, question: int, args=(), options: int = 32, seed: int = 1) -> tuple[int, list]:
    """(option, chance to come first per option, -1 where it was not looked at). Options: see native/api.cpp."""
    value = (C.c_double * options)()
    k = lib.ask(player, view, seed, question, (C.c_int32 * max(1, len(args)))(*args), value, options)
    return k, list(value)
