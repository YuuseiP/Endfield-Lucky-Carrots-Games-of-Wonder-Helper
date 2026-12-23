"""PPO agent for shop decisions (which blessing / item to buy, refresh, or leave).

Draw decisions and card picks use the rule-based model in wb/bots.py; the network learns the build.
Two network generations play here: `Net` (runs/ppo1..ppo3) and `ShopNet` (everything trained since 2026-12-22).
Playing uses plain numpy: for one decision at a time it is several times faster than torch, and the worker processes
of training and evaluation stay small because this module does not import torch.
"""
from __future__ import annotations

import codecs
import hashlib
import io
import pickle
import random
import sys
import zipfile

import numpy as np

from .bots import PAIR, BuilderPolicy, Need, StrongPolicy, blessing_fit
from .cards import Card
from .engine import BLESSINGS, EXTRA_BLESSINGS, ITEMS, ROUND_TABLE, SHELF_ITEMS, SUIT_CHOICE, Game, Offer, Player

B_IDS = list(BLESSINGS)
B_IDX = {b: i for i, b in enumerate(B_IDS)}
I_IDX = {k: i for i, k in enumerate(ITEMS)}
MAX_OFFERS = 6
N_ACT = MAX_OFFERS + 2  # buy slot 0..5, refresh, leave
SLOT_DIM = len(B_IDS) + len(ITEMS) + 3
OBS_DIM = len(B_IDS) + 11 + 4 + 5 + 9 + 6 + MAX_OFFERS * SLOT_DIM + 1


def action_mask(p: Player, offers, prices, refresh_cost) -> np.ndarray:
    mask = np.zeros(N_ACT, dtype=bool)
    for i, of in enumerate(offers[:MAX_OFFERS]):
        if of.sold or prices[i] > p.gold:
            continue
        if of.kind == "blessing":
            extra = of.key in EXTRA_BLESSINGS
            mask[i] = p.extra_count < 2 if extra else p.main_count < 4
        else:
            mask[i] = True
    mask[MAX_OFFERS] = p.gold >= refresh_cost
    # leaving while a free refresh is available and gold remains is dominated: force the refresh
    mask[MAX_OFFERS + 1] = not (refresh_cost == 0 and p.gold >= 1)
    return mask


# ------------------------------------------------------------------ first generation (ppo1..ppo3)
def encode(g: Game, p: Player, offers, prices, refresh_cost) -> tuple[np.ndarray, np.ndarray]:
    o = np.zeros(OBS_DIM, dtype=np.float32)
    k = 0
    for b in p.blessings:
        o[k + B_IDX[b]] = 1
    k += len(B_IDS)
    for c in p.deck:
        o[k + (0 if c.is_ace else (10 if c.is_face else c.rank - 1))] += 1 / 5
    k += 11
    for c in p.deck:
        o[k + c.suit] += 1 / 5
    k += 4
    for c in p.deck:
        o[k + c.ench] += 1 / 5
    k += 5
    o[k:k + 9] = [len(p.deck) / 15, p.gold / 20, p.hp / 10, g.round / 10, p.cap_perm / 10, p.extra_perm / 10,
                  p.main_count / 4, p.extra_count / 2, float(p.no_gold)]
    k += 9
    opp = [q for q in g.players if q is not p]
    for j, q in enumerate(opp[:3]):
        o[k + 2 * j] = (q.hp if q.alive else 0) / 10
        o[k + 2 * j + 1] = q.main_count / 4
    k += 6
    for i, of in enumerate(offers[:MAX_OFFERS]):
        base = k + i * SLOT_DIM
        if of.kind == "blessing":
            o[base + B_IDX[of.key]] = 1
        else:
            o[base + len(B_IDS) + I_IDX[of.key]] = 1
        o[base + SLOT_DIM - 3] = prices[i] / 10
        o[base + SLOT_DIM - 2] = float(of.sold)
        o[base + SLOT_DIM - 1] = float(prices[i] <= p.gold)
    k += MAX_OFFERS * SLOT_DIM
    o[k] = refresh_cost / 10
    return o, action_mask(p, offers, prices, refresh_cost)


# ------------------------------------------------------------------ second generation
KEYS = B_IDS + list(SHELF_ITEMS)
KEY_IDX = {k: i for i, k in enumerate(KEYS)}
STATE_DIM = len(B_IDS) + 11 + 4 + 5 + 16
OFFER_DIM = len(KEYS) + 8
FLAT_DIM = STATE_DIM + MAX_OFFERS * OFFER_DIM
PRIV_DIM = 3 * 6   # what the others hold: only the value network sees it, and only in training
_BUILDER = BuilderPolicy()


def encode_shop(g: Game, p: Player, offers, prices, refresh_cost) -> tuple[np.ndarray, np.ndarray]:
    """Only things the live helper can read: my own state and the shelf, nothing about the opponents."""
    o = np.zeros(FLAT_DIM, dtype=np.float32)
    for b in p.blessings:
        o[B_IDX[b]] = 1
    nb = len(B_IDS)
    for c in p.deck:
        r = c.rank
        o[nb + (0 if r == 1 else 10 if r >= 11 else r - 1)] += 0.2
        o[nb + 11 + c.suit] += 0.2
        o[nb + 15 + c.ench] += 0.2
    k = nb + 20
    n = max(1, len(p.deck))
    need = Need(p)
    avg, main = need.average(p.deck), need.main
    o[k:k + 16] = [n / 15, p.gold / 20, p.hp / 10, g.round / 10, p.cap_perm / 20, p.extra_perm / 10, p.main_count / 4,
                   p.extra_count / 2, float(p.no_gold), refresh_cost / 5, need.fill / 5, avg / 5,
                   sum(c.has_suit(main) for c in p.deck) / n, sum(c.is_face for c in p.deck) / n,
                   ROUND_TABLE[min(g.round + 1, max(ROUND_TABLE))][1] / 3, float(p.main_count < 4)]
    for i, of in enumerate(offers[:MAX_OFFERS]):
        if of.sold:
            continue
        base = STATE_DIM + i * OFFER_DIM
        bless = of.kind == "blessing"
        if of.key in KEY_IDX:
            o[base + KEY_IDX[of.key]] = 1
        j = base + len(KEYS)
        o[j] = 1.0
        o[j + 1] = prices[i] / 10
        o[j + 2] = float(prices[i] <= p.gold)
        o[j + 3] = float(bless)
        if bless:
            o[j + 4] = _BUILDER.blessing_value(p, of.key) / 10
            o[j + 5] = sum(PAIR.get((of.key, b), 0) for b in p.blessings) / 5
            o[j + 6] = blessing_fit(p, of.key) / 3
        elif of.key in KEY_IDX:
            o[j + 7] = _BUILDER.item_value(p, of.key, need, avg) / 3
    return o, action_mask(p, offers, prices, refresh_cost)


def _fingerprint() -> str:
    """Hash of what encode_shop makes of 60 fixed situations.

    The rule bot's valuations are part of the input, so weights only fit the wb/bots.py they were trained with."""
    h = hashlib.sha1()
    rng = random.Random(20261222)
    for i in range(60):
        g = Game([None] * 4, seed=i)
        p = g.players[0]
        g.round, p.gold, p.cap_perm = 2 + i % 8, rng.randint(0, 20), rng.randint(-5, 40)
        p.blessings = rng.sample(B_IDS, i % 7)
        p.suit_pick = {b: rng.randrange(4) for b in p.blessings if b in SUIT_CHOICE}
        p.deck = [Card(rng.randint(1, 13), rng.randrange(4), rng.randrange(5)) for _ in range(rng.randint(4, 24))]
        offers = [Offer("blessing", b, 6) for b in rng.sample(B_IDS, 3)] + [Offer("item", k, 2) for k in rng.sample(SHELF_ITEMS, 2)]
        obs, mask = encode_shop(g, p, offers, [o.price for o in offers], i % 4)
        h.update(np.round(obs * 1000).astype(np.int32).tobytes() + mask.tobytes())
    return h.hexdigest()[:12]


FEATURES = _fingerprint()


def privileged(g: Game, p: Player) -> np.ndarray:
    out = []
    for q in sorted((q for q in g.players if q is not p), key=lambda q: -(q.hp if q.alive else 0)):
        out += [q.hp / 10, q.main_count / 4, q.cap_perm / 20, q.extra_perm / 10, len(q.deck) / 20, 1.0] if q.alive else [0.0] * 6
    return np.array(out, dtype=np.float32)


# ------------------------------------------------------------------ playing
class NumpyNet:
    """Policy half of either network generation, from its state dict."""

    def __init__(self, state: dict):
        self.w = {k: (v.detach().cpu().numpy() if hasattr(v, "detach") else v) for k, v in state.items()
                  if not k.startswith(("critic", "v."))}
        self.old = "pi.weight" in self.w
        self.encode = encode if self.old else encode_shop
        if not self.old:  # the mixing layer sees (state, offer, best offer); the state part is the same for all slots
            m, h = self.w["mix.weight"], self.w["s2.bias"].shape[0]
            e = self.w["o1.bias"].shape[0]
            self.parts = m[:, :h], m[:, h:h + e].T, m[:, h + e:]

    def logits(self, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
        w = self.w
        if self.old:
            h = np.maximum(w["body.0.weight"] @ x + w["body.0.bias"], 0)
            h = np.maximum(w["body.2.weight"] @ h + w["body.2.bias"], 0)
            out = w["pi.weight"] @ h + w["pi.bias"]
        else:
            h = np.maximum(w["s1.weight"] @ x[:STATE_DIM] + w["s1.bias"], 0)
            h = np.maximum(w["s2.weight"] @ h + w["s2.bias"], 0)
            e = np.maximum(x[STATE_DIM:].reshape(MAX_OFFERS, OFFER_DIM) @ w["o1.weight"].T + w["o1.bias"], 0)
            top = e.max(0)
            ws, wo, wt = self.parts
            m = np.maximum(e @ wo + (ws @ h + wt @ top + w["mix.bias"]), 0)
            slots = m @ w["slot.weight"][0] + w["slot.bias"][0]
            out = np.concatenate([slots, w["other.weight"] @ np.concatenate([h, top]) + w["other.bias"]])
        return np.where(mask, out, -1e9)


class _Weights(pickle.Unpickler):
    """Reads the numpy arrays and plain values that torch.save has written, so that playing does not need PyTorch.
    Anything else is an UnpicklingError."""
    KNOWN = {("numpy._core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct, ("numpy", "ndarray"): np.ndarray,
             ("numpy", "dtype"): np.dtype, ("_codecs", "encode"): codecs.encode}

    def find_class(self, module, name):
        if (module, name) not in self.KNOWN:
            raise pickle.UnpicklingError(f"{module}.{name}")
        return self.KNOWN[module, name]


def read_weights(path) -> dict:
    try:
        with zipfile.ZipFile(path) as z:
            return _Weights(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith("data.pkl"))))).load()
    except (pickle.UnpicklingError, zipfile.BadZipFile, StopIteration):      # a checkpoint also holds the state of the training
        import torch
        return torch.load(path, map_location="cpu", weights_only=False)


def load_net(path) -> NumpyNet:
    """best.pt / checkpoint.pt of a run, or the bare weights of ppo1..ppo3."""
    d = read_weights(path)
    if "model" not in d:
        return NumpyNet(d)
    if d["features"] != FEATURES:
        print(f"{path}: trained with another wb/bots.py ({d['features']} != {FEATURES}); its advice is off until "
              "it is retrained", file=sys.stderr, flush=True)
    return NumpyNet(d["model"])


class RLPolicy(StrongPolicy):
    """Shop by network; draw and pick cards by the strong rule model."""

    def __init__(self, net: NumpyNet, greedy: bool = False, record: bool = False, seed: int = 0):
        super().__init__()
        self.net = net
        self.greedy = greedy
        self.rng = random.Random(seed)
        self.buf: list | None = [] if record else None  # (obs, mask, priv, action, potential)

    def shop_step(self, g, p, offers, prices, refresh_cost):
        obs, mask = self.net.encode(g, p, offers, prices, refresh_cost)
        z = self.net.logits(obs, mask)
        if self.greedy:
            a = int(z.argmax())
        else:
            q = np.exp(z - z.max(), dtype=np.float64)
            q /= q.sum()
            a = min(int(np.searchsorted(np.cumsum(q), self.rng.random())), N_ACT - 1)
        if self.buf is not None:
            self.buf.append((obs, mask, privileged(g, p), a, potential(g, p)))
        return a if a < MAX_OFFERS else "refresh" if a == MAX_OFFERS else None

    @classmethod
    def load(cls, path, **kw) -> "RLPolicy":
        return cls(load_net(path), greedy=True, **kw)


class Recorder(BuilderPolicy):
    """A rule bot whose shop choices are written down, to imitate before reinforcement learning starts."""

    def __init__(self, build=None):
        super().__init__(build)
        self.buf: list = []

    def shop_step(self, g, p, offers, prices, refresh_cost):
        obs, mask = encode_shop(g, p, offers, prices, refresh_cost)
        choice = super().shop_step(g, p, offers, prices, refresh_cost)
        a = MAX_OFFERS if choice == "refresh" else MAX_OFFERS + 1 if choice is None else choice
        if not mask[a]:
            a = MAX_OFFERS if mask[MAX_OFFERS] else MAX_OFFERS + 1  # leaving with a free refresh open
            choice = "refresh" if a == MAX_OFFERS else None
        self.buf.append((obs, mask, privileged(g, p), a, potential(g, p)))
        return choice


def potential(g: Game, p: Player) -> float:
    """Shaping potential: my carrots against the best opponent's. Zero-sum over a game, so it cannot change the goal."""
    rival = max((q.hp for q in g.players if q is not p and q.alive), default=0)
    return 0.05 * (p.hp - rival)
