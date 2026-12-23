"""The player: HyperDou-Net v1.0 (github.com/ysyms/HyperDou, MIT licence, see HYPERDOU.md beside the weights), run with numpy.

A play is put together in small steps (the kind and main rank, the end of a chain, the cards carried along). At every step
the network sees 15 rows of counts, one per rank, and 30 numbers about the table, and it remembers its own earlier steps of
the deal. encode() makes exactly the numbers it was trained on; tests/test_ddz.py compares them with the original engine.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .book import Book, is_bomb
from .rules import BLACK, DECK, KINDS, LANDLORD, N, NONE, NAMES, TWO, kind, legal, ranks

WEIGHTS = Path(__file__).resolve().parents[1] / "assets" / "hyperdou_net.npz"
PASS, ROCKET, FOUR_PAIRS, PLANE, BARE = 123, 124, 131, 132, 133
SINGLE, PAIR, TRIO, TRIO1, TRIO2, BOMB, FOUR2, END, PAIRS, STRAIGHT = 0, 15, 28, 41, 54, 67, 80, 93, 105, 115
ROWS = (15, 13, 13, 13, 13, 13, 13, 12, 10, 8)      # ranks each of the ten outputs of a row exists for


def steps(mv) -> list:
    """The small steps that make up a play."""
    k = kind(mv)
    r, end = k.rank, k.rank + k.length
    carried = [x for x in range(N) if mv[x] and not r <= x < end]
    if k.name == "pass":
        return [PASS]
    if k.name == "rocket":
        return [ROCKET]
    if k.name in ("single", "pair", "trio", "bomb"):
        return [{"single": SINGLE, "pair": PAIR, "trio": TRIO, "bomb": BOMB}[k.name] + r]
    if k.name == "trio+1":
        return [TRIO1 + r, SINGLE + carried[0]]
    if k.name == "trio+2":
        return [TRIO2 + r, PAIR + carried[0]]
    if k.name in ("straight", "pairs"):
        return [(STRAIGHT if k.name == "straight" else PAIRS) + r, END + end - 1]
    if k.name == "four+2":
        return [FOUR2 + r] + [SINGLE + x for x in carried for _ in range(mv[x])]
    if k.name == "four+4":
        return [FOUR_PAIRS, BOMB + r] + [PAIR + x for x in carried for _ in range(mv[x] // 2)]
    plane = [PLANE, END + r, END + end - 1]
    if k.name == "plane":
        return plane + [BARE]
    if k.name == "plane+1":
        return plane + [SINGLE + x for x in carried for _ in range(mv[x])]
    if k.name == "plane+2":
        return plane + [PAIR + x for x in carried]
    return [PASS]          # no kind this network knows


def _partial(done):
    """(number of the state, cards put down so far, the four numbers about it) after some of the steps of a play."""
    got = [0] * N
    if not done:
        return 0, got, (15, 0, 0, 0)
    a = done[0]
    if TRIO1 <= a < FOUR2 and not BOMB <= a < FOUR2:
        main = (a - TRIO1) % 13
        got[main] = 3
        return (1 if a < TRIO2 else 2), got, (main, 1, 1, 0)
    if FOUR2 <= a < END:
        main = a - FOUR2
        got[main] = 4
        for x in done[1:]:
            got[x] += 1
        return 3, got, (main, 1, 3 - len(done), done[-1] if len(done) > 1 else 0)
    if a == FOUR_PAIRS:
        if len(done) == 1:
            return 4, got, (15, 0, 0, 0)
        main = done[1] - BOMB
        got[main] = 4
        for x in done[2:]:
            got[x - PAIR] += 2
        return 5, got, (main, 1, 4 - len(done), done[-1] - PAIR + 1 if len(done) > 2 else 0)
    if STRAIGHT <= a < PASS or PAIRS <= a < STRAIGHT:
        s = a - (STRAIGHT if a >= STRAIGHT else PAIRS)
        return (6 if a >= STRAIGHT else 7), got, (s, 0, 1, s)
    if len(done) == 1:
        return 8, got, (15, 0, 0, 0)
    s = done[1] - END
    if len(done) == 2:
        return 9, got, (s, 0, 1, s)
    k = done[2] - END - s + 1
    for x in range(s, s + k):
        got[x] = 3
    if len(done) == 3:
        return 10, got, (s, k, k, 0)
    pairs = done[3] >= PAIR
    for x in done[3:]:
        got[x - PAIR if pairs else x] += 2 if pairs else 1
    return (12 if pairs else 11), got, (s, k, k + 3 - len(done), done[-1] - PAIR + 1 if pairs else done[-1])


def encode(book: Book, at: int, done=()):
    """What the network sees at play number `at` of the book, with some steps of that play done: ((15, 8), (30,))."""
    me = at % 3
    down, up = (me + 1) % 3, (me + 2) % 3
    past = book.log[:at]
    gone = [book.played(r, at) for r in range(3)]
    hand = [s - p for s, p in zip(book.start, gone[me])]
    rival = next((m for m in past[:-3:-1] if sum(m)), NONE)
    passes = next((i for i, m in enumerate(reversed(past)) if sum(m)), 2)       # the first play of a deal counts as led after two
    state, got, about = _partial(done)
    rows = np.zeros((N, 8), np.int64)
    for r in range(N):
        seen = hand[r] + gone[0][r] + gone[1][r] + gone[2][r]
        rows[r] = (hand[r], gone[me][r], gone[down][r], gone[up][r], book.bottom[r], got[r], rival[r], max(0, DECK[r] - seen))
    bombs = [sum(is_bomb(m) for m in past[r::3]) for r in range(3)]
    size = [(20, 17, 17)[r] - sum(gone[r]) for r in range(3)]
    k = kind(rival)
    table = [0, 3 if sum(rival) else 2, state, 0, me, me, 4, 0, 0, 3, 0, 0, 0, min(7, (3 << min(5, sum(bombs))).bit_length() - 1),
             size[me], size[down], size[up], min(6, bombs[me]), min(6, bombs[down]), min(6, bombs[up]), min(8, sum(bombs)),
             KINDS.index(k.name), BLACK if k.name == "rocket" else k.rank, min(12, k.length), min(2, passes),
             min(15, about[0]), min(12, about[1]), min(8, about[2]), min(15, about[3]), min(31, at // 3)]
    return rows.clip(0, 7), np.array(table, np.int64).clip(0, 31)


class Net:
    LAYERS, D, HEADS, SHARED, WINDOW = 6, 384, 6, 2, 64

    def __init__(self, path: Path = WEIGHTS):
        with np.load(path) as z:            # float32 with the lower half cut off, as the weights were published
            self.w = {k: (z[k].astype(np.uint32) << 16).view(np.float32) for k in z.files}
        half = self.D // self.HEADS // 2
        turn = np.arange(512)[:, None] * 10000.0 ** (-np.arange(half) / half)
        self.cos, self.sin = np.cos(turn).astype(np.float32), np.sin(turn).astype(np.float32)

    def _norm(self, x, name):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * self.w[name]

    def _turn(self, x, at):
        """x: (steps, rows, heads, 64), turned by the position of its step."""
        c, s = self.cos[at % 512][:, None, None], self.sin[at % 512][:, None, None]
        a, b = x[..., 0::2], x[..., 1::2]
        out = np.empty_like(x)
        out[..., 0::2], out[..., 1::2] = a * c - b * s, a * s + b * c
        return out

    def forward(self, rows, table, at, memory=None):
        """The 134 outputs of the last step. rows (T, 15, 8), table (T, 30), at (T,): the number of each step among the
        steps of all players. memory: what an earlier call returned, to go on from there."""
        w, at = self.w, np.asarray(at)
        x = np.concatenate([w["embed.local_emb.weight"][rows + 8 * np.arange(8)].sum(-2),
                            w["embed.global_emb.weight"][table + 32 * np.arange(30)].sum(-2)[:, None]], 1) + w["embed.field_pos"]
        T, F, D = x.shape
        seen_at = at if memory is None else np.concatenate([memory[0], at])
        apart = at[:, None] - seen_at[None]
        shut = np.where((apart >= 0) & (apart < self.WINDOW), 0, -1e9).astype(np.float32)
        kept, repeat = [], self.HEADS // self.SHARED
        for i in range(self.LAYERS):
            b = f"blocks.{i}."
            y = self._norm(x, b + "norm_t.weight")
            q = self._turn((y @ w[b + "attn_t.q_proj.weight"].T).reshape(T, F, self.HEADS, 64), at)
            k = self._turn((y @ w[b + "attn_t.k_proj.weight"].T).reshape(T, F, self.SHARED, 64), at)
            v = (y @ w[b + "attn_t.v_proj.weight"].T).reshape(T, F, self.SHARED, 64)
            if memory is not None:
                k, v = np.concatenate([memory[1][i][0], k]), np.concatenate([memory[1][i][1], v])
            kept.append((k, v))
            q = q.reshape(T, F, self.SHARED, repeat, 64).transpose(1, 2, 3, 0, 4).reshape(F, self.SHARED, repeat * T, 64)
            s = q @ k.transpose(1, 2, 3, 0) / 8.0
            s = (s.reshape(F, self.SHARED, repeat, T, -1) + shut).reshape(s.shape)
            s = np.exp(s - s.max(-1, keepdims=True))
            y = (s / s.sum(-1, keepdims=True)) @ v.transpose(1, 2, 0, 3)
            y = y.reshape(F, self.SHARED, repeat, T, 64).transpose(3, 0, 1, 2, 4).reshape(T, F, D)
            x = x + y @ w[b + "attn_t.o_proj.weight"].T
            y = self._norm(x, b + "norm_f.weight")
            q, k, v = (y @ w[b + "attn_f.qkv.weight"].T).reshape(T, F, 3, self.HEADS, 64).transpose(2, 0, 3, 1, 4)
            s = q @ k.transpose(0, 1, 3, 2) / 8.0
            s = np.exp(s - s.max(-1, keepdims=True))
            y = (s / s.sum(-1, keepdims=True)) @ v
            x = x + y.transpose(0, 2, 1, 3).reshape(T, F, D) @ w[b + "attn_f.o_proj.weight"].T
            y = self._norm(x, b + "norm_ff.weight") @ w[b + "ffn.w_gate_up.weight"].T
            gate, y = y[..., :768], y[..., 768:]
            x = x + (gate / (1 + np.exp(-gate)) * y) @ w[b + "ffn.w_down.weight"].T
        x = self._norm(x[-1], "final_norm.weight")
        local = x[:15] @ w["local_head.weight"].T + w["local_head.bias"]
        out = np.concatenate([local[:n, j] for j, n in enumerate(ROWS)] + [x[15] @ w["global_head.weight"].T + w["global_head.bias"]])
        return out, (seen_at, kept)


def _soft(x):
    x = np.exp(x - x.max())
    return x / x.sum()


class Player:
    def __init__(self, net: Net | None = None):
        self.net = net or Net()

    def choose(self, book: Book, banned=()) -> list:
        """[(play, share)] for my turn, the best one first and then what else the network gave weight to at its first step.
        banned: plays the game has refused."""
        plays = [m for m in legal(book.hand, book.rival) if m not in banned]
        if len(plays) == 1:
            return [(plays[0], 1.0)]
        if not plays:
            return []
        at, now, past, mine = 0, len(book.log), [], [i for i in range(book.role, len(book.log), 3)]
        for i, mv in enumerate(book.log):
            done = steps(mv)
            if i in mine:
                past += [(*encode(book, i, done[:j]), at + j) for j in range(len(done))]
            at += len(done)
        memory = None
        if past:
            _, memory = self.net.forward(np.stack([p[0] for p in past]), np.stack([p[1] for p in past]), [p[2] for p in past])
        ways = {m: steps(m) for m in plays}

        def go(done, plays, memory):
            """The best of the plays that begin with these steps, and what the network thought of the next step."""
            rows, table = encode(book, now, done)
            out, memory = self.net.forward(rows[None], table[None], [at + len(done)], memory)
            nxt = sorted({ways[m][len(done)] for m in plays})
            share = dict(zip(nxt, _soft(out[nxt])))
            best = max(nxt, key=share.get)
            left = [m for m in plays if ways[m][len(done)] == best]
            return (left[0], share) if len(left) == 1 else (go(done + [best], left, memory)[0], share)

        best, share = go([], plays, memory)
        first = ways[best][0]
        rest = sorted((s for s in share if s != first and share[s] > 0.03), key=share.get, reverse=True)[:2]
        others = [(min((m for m in plays if ways[m][0] == s), key=lambda m: (len(ways[m]), sum(r * r for r in ranks(m)))), float(share[s]))
                  for s in rest]
        return [(best, float(share[first]))] + others


__all__ = ["Net", "Player", "encode", "steps", "LANDLORD", "NAMES", "TWO"]
