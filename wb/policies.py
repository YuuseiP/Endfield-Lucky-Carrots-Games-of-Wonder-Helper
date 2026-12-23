"""Baseline policies: heuristic draw logic, Monte Carlo draw search, heuristic shop."""
from __future__ import annotations

import copy
import random

from .cards import BACK, COLORFUL, GOLD, NONE, ROYAL, SUITS, Card
from .engine import EXTRA_BLESSINGS, PACKS, Game, Player

# community-informed blessing values (docs/RULES.md §5); tuned later by RL / search
BLESSING_VALUE = {
    "R31": 10, "R36": 9, "R21": 8, "R74": 7, "R98": 9, "R96": 8, "R99": 6,
    "R37": 6, "R63": 6, "R24": 5, "R27": 5, "R92": 6, "R91": 6, "R65": 4,
    "R82": 5, "R83": 5, "R22": 4, "R23": 4, "R25": 5, "R54": 5, "R55": 6,
    "R44": 4, "R46": 4, "R45": 3, "R47": 3, "R41": 4, "R43": 3, "R42": 2,
    "R53": 4, "R51": 3, "R52": 3, "R56": 1, "R61": 3, "R62": 3, "R64": 4, "R66": 3,
    "R71": 3, "R72": 4, "R73": 3, "R75": 2, "R76": 4, "R77": 3, "R81": 4,
    "R84": 3, "R85": 2, "R86": 3, "R87": 3, "R93": 4, "R94": 4, "R95": 1,
    "R26": 1, "R32": 2, "R33": 4, "R34": 4, "R35": 3,
}
SYNERGY = [  # (a, b, bonus)
    ("R31", "R36", 6), ("R31", "R37", 2), ("R36", "R22", 2), ("R21", "R74", 3), ("R82", "R83", 4),
    ("R24", "R27", 3), ("R24", "R63", 3), ("R24", "R98", 2), ("R27", "R98", 2), ("R54", "R55", 4),
    ("R53", "R54", 3), ("R53", "R55", 3), ("R46", "R47", 2), ("R41", "R43", 2), ("R81", "R82", 2),
    ("R81", "R83", 2), ("R21", "R82", 2), ("R21", "R83", 2), ("R33", "R98", 2),
]


class BasePolicy:
    """Sensible defaults for every sub-decision. Subclasses override decide_draw / shop_step."""

    def __deepcopy__(self, memo):
        return self

    # ----------------------------------------------------------- draw stage
    def decide_draw(self, g: Game, p: Player) -> bool:
        return draw_heuristic(g, p)

    def choose_back_discard(self, g: Game, p: Player, card: Card) -> bool:
        return p.hand_points() > p.cap() or (p.cap() - p.hand_points() < 0)

    def choose_recruit(self, g: Game, p: Player, cards: list) -> Card:
        room = p.cap() - p.hand_points()
        fits = [c for c in cards if c.base_value <= room]
        if fits:
            return max(fits, key=lambda c: (c.ench in (GOLD, ROYAL), c.base_value))
        return min(cards, key=lambda c: c.base_value)

    # ----------------------------------------------------------- shop stage
    def shop_step(self, g: Game, p: Player, offers, prices, refresh_cost):
        return shop_heuristic(g, p, offers, prices, refresh_cost)

    def choose_suit(self, g: Game, p: Player, blessing: str) -> int:
        counts = [sum(1 for c in p.deck if c.suit == s) for s in SUITS]
        return max(SUITS, key=lambda s: counts[s])

    def choose_delete(self, g: Game, p: Player, cards: list, n: int) -> list:
        return sorted(cards, key=lambda c: card_worth(p, c))[:n]

    def choose_ench_target(self, g: Game, p: Player, cards: list, ench: int) -> Card:
        return max(cards, key=lambda c: card_worth(p, c))

    def choose_pack(self, g: Game, p: Player, cards: list):
        return max(cards, key=lambda c: card_worth(p, c))

    def choose_free_change(self, g: Game, p: Player, view: list, effects: list):
        best = None
        for c in view:
            for e in effects:
                v = effect_gain(p, c, e)
                if best is None or v > best[0]:
                    best = (v, c, e)
        return best[1], best[2]

    def choose_suit_change(self, g: Game, p: Player, view: list):
        s = main_suit(p)
        cands = [c for c in view if c.suit != s and c.ench != COLORFUL] or view
        return max(cands, key=lambda c: card_worth(p, c)), s

    def choose_ench_change(self, g: Game, p: Player, view: list):
        c = max(view, key=lambda c: card_worth(p, c) if c.ench == NONE else -99)
        return c, preferred_ench(p)

    def choose_effect_target(self, g: Game, p: Player, view: list, eff: str) -> Card:
        return max(view, key=lambda c: effect_gain(p, c, eff))


# ---------------------------------------------------------------- helpers
def main_suit(p: Player) -> int:
    for b in ("R74", "R72", "R76", "R71"):
        if b in p.suit_pick:
            return p.suit_pick[b]
    counts = [sum(1 for c in p.deck if c.suit == s) for s in SUITS]
    return max(SUITS, key=lambda s: counts[s])


def preferred_ench(p: Player) -> int:
    if p.has("R82") or p.has("R83") or p.has("R73") or p.has("R81"):
        return COLORFUL
    if p.has("R36") or p.has("R31"):
        return ROYAL
    if p.has("R98") or p.has("R33"):
        return GOLD
    return BACK


def card_worth(p: Player, c: Card) -> float:
    """How much we like having this card in our persistent deck."""
    v = 0.0
    val = c.base_value
    if p.has("R36"):
        v += 3 if (c.is_number and c.rank >= 8) else -1
    if p.has("R54") or p.has("R55") or p.has("R53"):
        v += 3 if c.rank == 7 else 0
    if p.has("R46") or p.has("R47") or p.has("R41") or p.has("R43"):
        v += 2 if c.is_face else -1
    if p.has("R24") or p.has("R27"):
        v += 1 if val <= 4 else -1
    s = main_suit(p)
    if any(p.has(b) for b in ("R74", "R72", "R73", "R75", "R76", "R77")):
        v += 1.5 if c.has_suit(s) else 0
    v += {NONE: 0, COLORFUL: 1.5, GOLD: 1.0, BACK: 2.0, ROYAL: 1.5}[c.ench]
    if c.is_ace:
        v += 1.5
    if not any(p.has(b) for b in ("R36", "R31", "R46", "R47")):
        v += (6 - abs(val - 6)) * 0.2  # mid cards help reach 21 smoothly
    return v


def effect_gain(p: Player, c: Card, e: str) -> float:
    before = card_worth(p, c)
    t = Card(c.rank, c.suit, c.ench)
    if e == "Rank7":
        t.rank = 7
    elif e == "Ace":
        t.rank = 1
    elif e == "Delete":
        return -before + 0.5 if len(p.deck) > 6 else -99
    elif e[0] == "S":
        t.suit = int(e[1])
    elif e[0] == "E":
        t.ench = int(e[1])
    return card_worth(p, t) - before


def visible_threat(g: Game, p: Player) -> int:
    """Best visible score among opponents still in this round (points + known extra)."""
    best = -1
    for q in g.alive():
        if q is p or q.busted:
            continue
        best = max(best, q.hand_points() + q.extra_perm + q.round_extra)
    return best


def quick_draw_outcome(p: Player, c: Card) -> tuple[int, int]:
    """Approximate (points_after, cap_after) if p draws c. Covers the main point/cap blessings."""
    rank = c.rank
    if p.has("R27") and c.is_number and rank >= 5:
        rank -= 1
    is_num = 2 <= rank <= 10
    cap = p.cap()
    if c.ench == ROYAL:
        cap += 3
    if p.has("R22"):
        cap += 2
    if p.has("R35"):
        cap -= 5
    if p.has("R36") and is_num and rank >= 8:
        cap += 4
    if p.has("R25"):
        val = 1 if rank == 1 else (10 if rank >= 11 else rank)
        if not any(h.base_value == val for h in p.hand):
            cap += 1
    if p.has("R74") and c.has_suit(p.suit_pick.get("R74", 0)):
        cap += 1
    if p.has("R82"):
        cap += sum(1 for s in (1, 3) if c.has_suit(s))
    if p.has("R83"):
        cap += sum(1 for s in (0, 2) if c.has_suit(s))
    if p.has("R47") and p.kings_used < 3 and c.is_face and all(h.is_face for h in p.hand):
        cap += 3
    hard = sum(h.base_value for h in p.hand) + p.pts_adj + (1 if rank == 1 else (10 if rank >= 11 else rank))
    if p.has("R32") and is_num:
        hard += 10
    aces = sum(1 for h in p.hand if h.is_ace) + (1 if rank == 1 else 0)
    pts = hard
    for _ in range(aces):
        if pts + 10 <= cap:
            pts += 10
    return pts, cap


def bust_rescue_left(p: Player) -> bool:
    return any(p.has(b) and b not in p.used for b in ("R96", "R55"))


def draw_stats(p: Player) -> tuple[float, float]:
    """(probability next draw busts, expected points gain if safe)."""
    if not p.pile:
        return 1.0, 0.0
    cur = p.hand_points()
    busts, gain = 0, 0.0
    for c in p.pile:
        pts, cap = quick_draw_outcome(p, c)
        if pts > cap and not (c.ench == BACK):
            busts += 1
        else:
            gain += max(0, pts - cur) + (cap - p.cap()) * 0.5
    n = len(p.pile)
    safe = n - busts
    return busts / n, (gain / safe if safe else 0.0)


def draw_heuristic(g: Game, p: Player, base_risk: float = 0.35) -> bool:
    pb, gain = draw_stats(p)
    if pb == 0:
        return True
    if bust_rescue_left(p):
        pb *= 0.3
    my = p.hand_points() + p.extra_perm + p.round_extra
    threat = visible_threat(g, p)
    others_active = any(q is not p and not q.stood for q in g.alive())
    risk = base_risk
    if my <= threat:
        risk = 0.65            # behind: must gamble
    elif not others_active:
        return False           # everyone else done and we lead
    if p.has("R26") and len(p.hand) >= 10:
        risk += 0.1
    return pb < risk


class HeuristicPolicy(BasePolicy):
    def __init__(self, base_risk: float = 0.35):
        self.base_risk = base_risk

    def decide_draw(self, g, p):
        return draw_heuristic(g, p, self.base_risk)


class ArchetypePolicy(HeuristicPolicy):
    """Heuristic bot that leans toward one community build."""
    BUILDS = {
        "scavenger": ("R31", "R36", "R37", "R22", "R21", "R96"),
        "seven": ("R53", "R54", "R55", "R52", "R51", "R96"),
        "small": ("R24", "R27", "R63", "R98", "R25", "R96"),
        "suit": ("R74", "R21", "R82", "R83", "R81", "R98"),
        "face": ("R46", "R47", "R41", "R43", "R45", "R96"),
    }

    def __init__(self, build: str, base_risk: float = 0.35):
        super().__init__(base_risk)
        self.build = build
        self.wish = self.BUILDS[build]

    def shop_step(self, g, p, offers, prices, refresh_cost):
        return shop_heuristic(g, p, offers, prices, refresh_cost, wish=self.wish)


def blessing_score(p: Player, b: str, wish=()) -> float:
    v = BLESSING_VALUE.get(b, 2)
    for a, c, bonus in SYNERGY:
        if (b == a and p.has(c)) or (b == c and p.has(a)):
            v += bonus
    if b in wish:
        v += 6
    if b == "R99" and p.gold > 10:
        v -= 2
    return v


def item_score(p: Player, key: str) -> float:
    if key == "FreeChange_Delete":
        return 3.0 if (p.has("R46") or p.has("R54")) else 1.0
    if key in PACKS:
        if key == "LargeCardPack" and p.has("R36"):
            return 4.0
        if key == "FaceCardPack" and (p.has("R46") or p.has("R47") or p.has("R41")):
            return 4.0
        if key == "SmallCardPack" and (p.has("R24") or p.has("R27")):
            return 3.0
        if key == "EnhancedCardPack":
            return 2.5
        return 1.0
    if key.startswith("Enhance"):
        return 2.5
    if key.startswith("Suit") and any(p.has(b) for b in ("R74", "R73", "R75", "R76", "R72")):
        return 3.0
    if key == "FreeCardChange":
        return 2.0
    if key == "FreeChange_Rank7" and (p.has("R54") or p.has("R55")):
        return 3.5
    if key == "FreeChange_Ace":
        return 2.0
    return 0.8


def shop_heuristic(g, p, offers, prices, refresh_cost, wish=()):
    best, best_v = None, 0.0
    for i, o in enumerate(offers):
        if o.sold or prices[i] > p.gold:
            continue
        if o.kind == "blessing":
            if o.key in EXTRA_BLESSINGS:
                if p.extra_count >= 2:
                    continue
            elif p.main_count >= 4:
                continue
            v = blessing_score(p, o.key, wish) / max(1, prices[i]) * 4
        else:
            v = item_score(p, o.key) / max(1, prices[i]) * 2
        if v > best_v:
            best, best_v = i, v
    if best is not None and best_v >= 1.0:
        return best
    if p.main_count < 4 and p.gold >= refresh_cost + 6 and not any(o.kind == "blessing" and not o.sold for o in offers):
        return "refresh"
    return None


class MCPolicy(HeuristicPolicy):
    """Draw decisions by Monte Carlo rollouts of the rest of the round; objective = P(first place)."""

    def __init__(self, n: int = 48, seed: int = 0, base_risk: float = 0.35):
        super().__init__(base_risk)
        self.n = n
        self.rng = random.Random(seed)

    def decide_draw(self, g, p):
        pb, _ = draw_stats(p)
        if pb == 0.0 and not p.has("R95"):
            # free card unless it hurts nothing: still check if standing already wins
            pass
        v_draw = self._value(g, p, True)
        v_stand = self._value(g, p, False)
        return v_draw > v_stand

    def _value(self, g: Game, p: Player, draw_now: bool) -> float:
        wins = 0.0
        for _ in range(self.n):
            sim = copy.deepcopy(g)
            sim.log_on = False
            sim.rng = random.Random(self.rng.random())
            me = sim.players[p.idx]
            for q in sim.alive():
                q.policy = _ROLLOUT
                self.rng.shuffle(q.pile) if q is not me else None
            sim.rng.shuffle(me.pile)
            me.policy = _Forced(draw_now)
            # resolve this turn with forced first decision, then heuristic
            sim.play_turn()
            me.policy = _ROLLOUT
            while sim.play_turn():
                pass
            wins += _round_value(sim, me)
        return wins / self.n


def _round_value(sim: Game, me: Player) -> float:
    """Score the round outcome for `me` without mutating via full settle (approximate)."""
    scores = {}
    for q in sim.alive():
        if q.busted:
            scores[q.idx] = -1
        else:
            pts = q.hand_points()
            if q.has("R46") and sorted(c.rank for c in q.hand) == [11, 12, 13]:
                pts = 66
            if q.has("R54") and pts == 21:
                pts = 42
            scores[q.idx] = pts + q.extra_perm + q.round_extra
    mine = scores[me.idx]
    if mine < 0:
        return 0.0
    top = max(scores.values())
    if mine >= top:
        return 1.0
    rank = 1 + sum(1 for v in scores.values() if v > mine)
    return 0.1 * (4 - rank) / 3  # small gold-based tie-break


class _Forced(HeuristicPolicy):
    def __init__(self, d: bool):
        super().__init__()
        self.d = d

    def decide_draw(self, g, p):
        return self.d


_ROLLOUT = HeuristicPolicy()
