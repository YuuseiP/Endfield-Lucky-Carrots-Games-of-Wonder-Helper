"""Strong rule-based players: a look-ahead draw rule, a card valuation shared by every pick, and shop builders.

wb/policies.py keeps the older, weaker bots; they stay in the opponent pool as the lower tier.
"""
from __future__ import annotations

from math import exp

from .cards import BACK, COLORFUL, GOLD, NONE, ROYAL, SUITS, Card
from .engine import EXTRA_BLESSINGS, HAND_LIMIT, MAIN_BLESSINGS, PACKS, Game, Player
from .policies import BasePolicy

DEPTH = 1             # draws looked ahead before using the projected final score; 2 and 3 win no more (8000 games)
P_BUST = 0.25         # how often my own further drawing ends in a bust, used beyond the look-ahead
# Where a player who is still drawing ends up, by distance d between the projected and the current score
# (fitted on 157k decisions of bot games): (d below, P(bust), P(stops right now)).
LIVE = ((4, 0.12, 0.75), (8, 0.28, 0.40), (22, 0.25, 0.07), (35, 0.12, 0.03), (1e9, 0.04, 0.03))


# ------------------------------------------------------------------ draw model
def card_effect(p: Player, c: Card) -> tuple:
    """What drawing `c` now does: (hard value, ace?, cap gain, extra gain, may discard?, J/Q/K bit or 8)."""
    rank, suit, ench = c.rank, c.suit, c.ench
    bl = p.blessings
    num = 2 <= rank <= 10
    if num and rank >= 5 and "R27" in bl:
        rank -= 1
    val = 10 if rank >= 11 else rank
    cap = ex = 0
    if ench == ROYAL:
        cap += 3
    wild = ench == COLORFUL
    hand = p.hand
    for b in bl:
        if b == "R22":
            cap += 2
        elif b == "R35":
            cap -= 5
        elif b == "R36":
            if num and rank >= 8:
                cap += 4
        elif b == "R32":
            if num:
                val += 10
        elif b == "R25":
            if any(h.base_value == (10 if rank >= 11 else rank) for h in hand):
                ex += 1
            else:
                cap += 1
        elif b == "R74":
            if wild or suit == p.suit_pick.get("R74", 0):
                cap += 1
        elif b == "R82":
            cap += 2 if wild else suit in (1, 3)
        elif b == "R83":
            cap += 2 if wild else suit in (0, 2)
        elif b == "R84":
            ex += wild or suit == 1
        elif b == "R85":
            ex += wild or suit == 0
        elif b == "R86":
            ex += wild or suit == 3
        elif b == "R87":
            ex += wild or suit == 2
        elif b == "R45":
            if rank >= 11 and p.last_drawn is not None and p.last_drawn.is_face:
                ex += 3
        elif b == "R47":
            if rank >= 11 and p.kings_used < 3 and all(h.is_face for h in hand):
                cap += 3
        elif b == "R77":
            q = p.last_drawn
            if q is not None and (wild or q.ench == COLORFUL or q.suit == suit):
                ex += 1
        elif b == "R73":
            ex += 6 * (_one_suit(hand + [c]) - (bool(hand) and _one_suit(hand)))
        elif b == "R81":
            if len(hand) < 4 and (wild or all(h.suit != suit for h in hand)):
                ex += 1
        elif b == "R23":
            if len(hand) % 5 == 4:
                ex += 2
        elif b == "R26":
            if len(hand) == HAND_LIMIT - 1:
                ex += 10
        elif b == "R41":
            if rank >= 11 and sum(h.is_face for h in hand) == 1:
                ex += 3
    return val, rank == 1, cap, ex, ench == BACK, (1 << (rank - 11)) if rank >= 11 else 8


def _one_suit(hand) -> bool:
    return any(all(h.has_suit(s) for h in hand) for s in SUITS)


def settle_bonus(p: Player) -> int:
    """Extra points the settlement adds for the current hand."""
    h, n, ex = p.hand, len(p.hand), 0
    for b in p.blessings:
        if b == "R23":
            ex += 2 * (n // 5)
        elif b == "R26":
            ex += 10 if n >= HAND_LIMIT else 0
        elif b == "R41":
            ex += 3 if sum(c.is_face for c in h) >= 2 else 0
        elif b == "R66":
            ex += len(p.pile) // 3
        elif b == "R73":
            ex += 6 if h and _one_suit(h) else 0
        elif b == "R81":
            wild = sum(c.ench == COLORFUL for c in h)
            ex += min(4, len({c.suit for c in h if c.ench != COLORFUL}) + wild)
    return ex


def final_points(p: Player, pts: int, faces: int) -> int:
    if faces == 7 and "R46" in p.blessings:
        return 66
    if pts == 21 and "R54" in p.blessings:
        return 42
    return pts


def face_mask(hand) -> int:
    """7 when the hand is exactly one J, one Q and one K; a value with bit 8 when that is no longer possible."""
    m = 0
    for c in hand:
        b = (1 << (c.rank - 11)) if c.rank >= 11 else 8
        if m & b:
            return 8
        m |= b
    return m


def stand_score(p: Player) -> int:
    return final_points(p, p.hand_points(), face_mask(p.hand)) + p.extra_perm + p.round_extra + settle_bonus(p)


def profile(g: Game, p: Player) -> tuple[float, float, float]:
    """Average (points, cap gain, extra gain) per draw of this player's deck, computed once per round."""
    pr = p.__dict__.get("_profile")
    if pr is None or pr[0] != g.round:
        fx = [card_effect(p, c) for c in p.pile] or [(0, False, 0, 0, False, 8)]
        n = len(fx)
        pr = (g.round, sum(f[0] + (4 if f[1] else 0) for f in fx) / n, sum(f[2] for f in fx) / n,
              sum(f[3] for f in fx) / n)
        p.__dict__["_profile"] = pr
    return pr[1], pr[2], pr[3]


def projected(g: Game, p: Player, pts: int, cap: int, ex: float, pile: int) -> float:
    """Score this player reaches when drawing up to the cap goes well."""
    a, dc, dx = profile(g, p)
    room = cap - pts
    if room <= 0 or pile <= 0:
        return pts + ex
    k = min(pile, room / max(1.5, a - dc))
    return min(pts + pile * a, cap + k * dc) + ex + k * dx


class Field:
    """P(my final score beats or ties every opponent), given what is on the table."""

    __slots__ = ("fixed", "live", "seen")

    def __init__(self, g: Game, p: Player):
        self.fixed, self.live, self.seen = -1, [], {}
        for q in g.players:
            if q is p or not q.alive or q.busted:
                continue
            now = stand_score(q)
            if q.stood:
                self.fixed = max(self.fixed, now)
            else:
                hi = projected(g, q, q.hand_points(), q.cap(), now - q.hand_points(), len(q.pile))
                gap = max(hi, now) - now
                bust, stop = next((b, w) for d, b, w in LIVE if gap < d)
                self.live.append((now, bust, stop, now + gap - 3.0, 1.8 + 0.06 * gap))

    def __call__(self, s: float) -> float:
        if s < self.fixed:
            return 0.0
        v = self.seen.get(s)
        if v is not None:
            return v
        v = 1.0
        for now, bust, stop, mid, width in self.live:
            if s < now:
                v *= bust
            else:
                x = (mid - s) / width
                below = 1.0 / (1.0 + exp(x)) if x < 30 else 0.0
                v *= bust + (1 - bust) * (stop + (1 - stop) * below)
        self.seen[s] = v
        return v


def draw_values(g: Game, p: Player, depth: int = DEPTH, full: bool = True) -> tuple[float, float, float]:
    """(P(first) if I stand now, P(first) if I draw, P(bust on this draw)).

    full=False skips the look-ahead when the choice is clear without it: (1, 0, _) stand, (_, 1, 0) draw."""
    win = Field(g, p)
    v_stand = win(stand_score(p))
    if not full and v_stand >= 1.0:
        return 1.0, 0.0, 0.0
    kinds: dict[tuple, int] = {}
    for c in p.pile:
        e = card_effect(p, c)
        kinds[e] = kinds.get(e, 0) + 1
    n = len(p.pile)
    cards = [(e, k / n) for e, k in kinds.items()]
    bl = p.blessings
    trim = "R95" in bl and len(p.hand) >= 3   # 裁军: the oldest card leaves
    rescue = tuple(b for b in ("R44", "R37", "R55", "R96") if b in bl and b not in p.used)
    goliath = "R32" in bl
    ex0 = p.extra_perm + p.round_extra + settle_bonus(p)
    hard0 = sum(c.base_value for c in p.hand) + p.pts_adj
    aces0 = sum(c.is_ace for c in p.hand)
    if trim:
        hard0 -= p.hand[0].base_value
        depth = 1
    cap0 = p.cap()
    # aces never cause a bust: counted as 1 here
    p_bust = sum(w for (val, _, dc, _, back, _), w in cards if not back and hard0 + val > cap0 + dc)
    if not full and p_bust == 0 and not any(b in bl for b in ("R46", "R54", "R73")):
        return v_stand, 1.0, 0.0
    memo: dict = {}

    def pts_of(hard, aces, cap):
        while aces > 0 and hard + 10 <= cap:
            hard, aces = hard + 10, aces - 1
        return hard

    def after(hard, aces, cap, ex, faces, resc, d):
        """Best chance from a safe state with d look-ahead draws left."""
        key = (hard, aces, cap, ex, faces, resc, d)
        v = memo.get(key)
        if v is None:
            pts = pts_of(hard, aces, cap)
            v = win(final_points(p, pts, faces) + ex)
            left = n - (depth - d)
            if v < 1.0 and left > 0:
                if d > 0:
                    v = max(v, draw(hard, aces, cap, ex, faces, resc, d))
                else:
                    v = max(v, (1 - P_BUST) * win(projected(g, p, pts, cap, ex, left) - 2.5))
            memo[key] = v
        return v

    def outcome(e, hard, aces, cap, ex, faces, resc, d):
        val, ace, dc, dx, back, bit = e
        h2, a2, c2 = hard + val, aces + ace, cap + dc
        pts = pts_of(h2, a2, c2)
        f2 = 8 if faces & bit or bit == 8 else faces | bit
        # thrown back: its triggers stay, 歌利亚's +10 included, and it cannot bust
        skip = after(hard + (10 if goliath and bit == 8 and not ace else 0), aces, c2, ex + dx, faces, resc, d - 1) if back else 0.0
        if pts <= c2:
            return max(skip, after(h2, a2, c2, ex + dx, f2, resc, d - 1))
        bonus = 0.0
        if resc:
            r = list(resc)
            if "R44" in r and pts - c2 >= 9:
                r.remove("R44")
                c2 += 10
            if "R37" in r:
                r.remove("R37")
                c2 += 2
                bonus = 0.12  # a carrot and 3 gold back
            if pts > c2:
                if "R55" in r and pts <= 24:
                    r.remove("R55")
                    return max(skip, bonus + after(21, a2, c2, ex + dx, 8, tuple(r), d - 1))
                if "R96" in r:
                    r.remove("R96")
                    return max(skip, bonus + after(h2 - c2, a2, c2, ex + dx, f2, tuple(r), d - 1))
                return max(skip, bonus)
            return max(skip, bonus + after(h2, a2, c2, ex + dx, f2, tuple(r), d - 1))
        return skip

    def draw(hard, aces, cap, ex, faces, resc, d):
        return sum(w * outcome(e, hard, aces, cap, ex, faces, resc, d) for e, w in cards)

    faces0 = face_mask(p.hand)
    if "R63" in bl and n >= 12:  # 入伍检查: the best of three random cards
        vals = sorted(((outcome(e, hard0, aces0, cap0, ex0, faces0, rescue, depth), k) for e, k in kinds.items()),
                      reverse=True)
        v_draw, left, tot = 0.0, n, n * (n - 1) * (n - 2)
        for v, k in vals:
            rest = left - k
            v_draw += v * (left * (left - 1) * (left - 2) - rest * (rest - 1) * (rest - 2)) / tot
            left = rest
    else:
        v_draw = draw(hard0, aces0, cap0, ex0, faces0, rescue, depth)
    return v_stand, v_draw, p_bust


def smart_draw(g: Game, p: Player, depth: int = DEPTH, risk: float = 0.0) -> bool:
    if not p.pile:
        return False
    v_stand, v_draw, _ = draw_values(g, p, depth, full=False)
    return v_draw > v_stand - risk + 1e-9 and v_draw > 0.01


# ------------------------------------------------------------------ card valuation
_SEVENS = frozenset(("R51", "R52", "R53", "R54", "R55", "R56"))
_COURTS = frozenset(("R41", "R42", "R43", "R45", "R46", "R47"))


def suit_of(p: Player) -> int:
    for b in ("R74", "R76", "R72", "R71"):
        if b in p.suit_pick:
            return p.suit_pick[b]
    want = [0.0] * 4
    for c in p.deck:
        want[c.suit] += 1
    for b, s in (("R84", 1), ("R85", 0), ("R86", 3), ("R87", 2)):
        if b in p.blessings:
            want[s] += 4
    return max(SUITS, key=lambda s: want[s])


class Need:
    """What this player's blessings and deck make of any card: worth = by rank + by suit + by enchantment."""

    __slots__ = ("bl", "n", "fill", "main", "rank", "net", "suit")

    def __init__(self, p: Player):
        bl = self.bl = set(p.blessings)
        n = self.n = max(1, len(p.deck))
        total = sum(c.base_value for c in p.deck)
        if "R32" in bl:
            total += 10 * sum(c.is_number for c in p.deck)
        # how many times over the deck can fill the cap: rich decks want triggers, thin decks want points
        fill = self.fill = total / max(10, p.cap())
        main = self.main = suit_of(p)
        sevens, courts = bl & _SEVENS, bl & _COURTS
        small = "R27" in bl or "R24" in bl or "R22" in bl
        face = other = 0.0
        if courts:
            face = 0.8 * len(bl & {"R41", "R43", "R47"}) + 2.0 * ("R45" in bl) + 1.5 * ("R42" in bl)
            other = -0.8
            if "R46" in bl:
                face += 1.0 if n > 6 else 0
                other -= 1.5
        held = {c.rank for c in p.deck if c.rank >= 11} if "R46" in bl else ()
        # points: in a deck that already fills the cap many times over, small steps land closer to it
        slope = -0.10 if fill > 2.0 else 0.12 if fill < 1.3 else 0.0
        self.rank, self.net = [0.0] * 14, [0.0] * 14
        for r in range(1, 14):
            num, val, v = 2 <= r <= 10, min(r, 10), 1.6 if r == 1 else 0.0
            net = val
            if num and r >= 8 and "R36" in bl:
                v += 4
                net -= 4
            if "R32" in bl:
                v += 2.0 if num else -1.0
            if small:
                v += 1.0 if val <= 4 else -0.15 * (val - 4)
            if "R25" in bl and val <= 5:
                v += 0.4
            if sevens:
                if r == 7:
                    v += 1.0 + 0.8 * len(sevens & {"R52", "R54", "R55", "R56"})
                elif "R53" in bl and num:
                    v += 0.6 - 0.2 * abs(r - 7)
            if courts:
                v += face + (3.0 if held != () and r not in held else 0) if r >= 11 else other
            self.rank[r], self.net[r] = v + slope * net, net
        self.suit = [0.0] * 5  # the last entry is 多彩, which counts as every suit
        for k in range(5):
            v = 0.0
            if "R74" in bl and k in (4, p.suit_pick.get("R74", main)):
                v += 1.6 - slope
            if "R76" in bl and k in (4, p.suit_pick.get("R76", main)):
                v += 1.2
            if k in (4, main):
                v += 1.2 * ("R77" in bl) + 1.2 * ("R73" in bl or "R75" in bl)
            if "R82" in bl:
                v += 2 if k == 4 else k in (1, 3)
            if "R83" in bl:
                v += 2 if k == 4 else k in (0, 2)
            for b, t in (("R84", 1), ("R85", 0), ("R86", 3), ("R87", 2)):
                if b in bl and k in (4, t):
                    v += 1.5
            if k == 4:
                v += 0.3 + 0.5 * ("R81" in bl)
            self.suit[k] = v

    def worth(self, rank: int, suit: int, ench: int) -> float:
        """Value of owning this card for the rest of the game, in points per draw (roughly)."""
        v = self.rank[rank] + self.suit[4 if ench == COLORFUL else suit]
        if ench == BACK:
            v += 1.2 + 0.08 * self.net[rank]
        elif ench == ROYAL:
            v += 1.3
        elif ench == GOLD:
            v += 1.4
        return v

    def average(self, deck) -> float:
        return sum(self.worth(c.rank, c.suit, c.ench) for c in deck) / self.n


def size_gain(bl: set) -> float:
    """What one more card is worth regardless of what it is."""
    return (0.5 * ("R65" in bl) + 0.35 * ("R66" in bl) + 0.6 * ("R62" in bl) + 0.3 * ("R63" in bl)
            - 2.0 * ("R46" in bl) - 0.15)


def effect_value(p: Player, c: Card, eff: str, need: Need) -> float:
    w = need.worth(c.rank, c.suit, c.ench)
    if eff == "Delete":
        floor = 3 if "R46" in need.bl else 6
        if need.n <= floor:
            return -9.0
        if "R46" in need.bl and c.is_face and sum(d.rank == c.rank for d in p.deck) == 1:
            return -9.0
        return -0.9 * w - size_gain(need.bl) + 0.2
    if eff == "Rank7":
        return need.worth(7, c.suit, c.ench) - w
    if eff == "Ace":
        return need.worth(1, c.suit, c.ench) - w
    if eff[0] == "S":
        return need.worth(c.rank, int(eff[1]), c.ench) - w
    return need.worth(c.rank, c.suit, int(eff[1])) - w


class StrongPolicy(BasePolicy):
    """Look-ahead drawing plus valuation-driven picks. Subclasses decide what to buy."""

    def __init__(self, risk: float = 0.0, depth: int = DEPTH):
        self.risk = risk
        self.depth = depth

    def decide_draw(self, g, p):
        return smart_draw(g, p, self.depth, self.risk)

    def choose_back_discard(self, g, p, card):
        cap = p.cap()
        pts = p.hand_points()
        if pts > cap:
            return True
        if final_points(p, pts, face_mask(p.hand)) > pts:
            return False
        if "R46" in p.blessings:
            rest = [c for c in p.hand if c is not card]
            return face_mask(rest) < 8 and face_mask(p.hand) >= 8
        # the card's triggers already happened; drop it when the rest of the pile can still fill the cap
        without = p.hand
        room = cap - sum(c.base_value for c in without if c is not card) - p.pts_adj
        supply = sum(c.base_value for c in p.pile)
        return card.base_value >= 8 and supply > 1.8 * room and len(p.pile) >= 4 and room > 14

    def choose_recruit(self, g, p, cards):
        cap = p.cap()
        win = Field(g, p)
        best, bv = cards[0], -1.0
        hard = sum(c.base_value for c in p.hand) + p.pts_adj
        aces = sum(c.is_ace for c in p.hand)
        ex = p.extra_perm + p.round_extra + settle_bonus(p)
        mask = face_mask(p.hand)
        for c in cards:
            val, ace, dc, dx, back, bit = card_effect(p, c)
            pts, a, c2 = hard + val, aces + ace, cap + dc
            while a > 0 and pts + 10 <= c2:
                pts, a = pts + 10, a - 1
            if pts > c2:
                v = 0.05 if back else -0.5
            else:
                f = 8 if mask & bit or bit == 8 else mask | bit
                s = final_points(p, pts, f) + ex + dx
                v = max(win(s), 0.7 * win(projected(g, p, pts, c2, ex + dx, len(p.pile) - 1) - 2.5)) + 0.002 * s
                v += 0.02 * (c.ench == GOLD)
            if v > bv:
                best, bv = c, v
        return best

    def choose_suit(self, g, p, blessing):
        return suit_of(p)

    def choose_delete(self, g, p, cards, n):
        need = Need(p)
        return sorted(cards, key=lambda c: need.worth(c.rank, c.suit, c.ench))[:n]

    def choose_ench_target(self, g, p, cards, ench):
        need = Need(p)
        return max(cards, key=lambda c: effect_value(p, c, f"E{ench}", need) + (0.05 * c.base_value if ench == BACK else 0))

    def choose_pack(self, g, p, cards):
        need = Need(p)
        best = max(cards, key=lambda c: need.worth(c.rank, c.suit, c.ench))
        return best if self.add_value(p, best, need) > -0.5 else None

    @staticmethod
    def add_value(p, card, need):
        return need.worth(card.rank, card.suit, card.ench) - 0.7 * need.average(p.deck) + size_gain(need.bl)

    def choose_free_change(self, g, p, view, effects):
        need = Need(p)
        v, c, e = max(((effect_value(p, c, e, need), c, e) for c in view for e in effects), key=lambda t: t[0])
        return (c, e) if v > 0 else (None, None)

    def choose_suit_change(self, g, p, view):
        need = Need(p)
        v, c, s = max(((effect_value(p, c, f"S{s}", need), c, s) for c in view for s in SUITS), key=lambda t: t[0])
        return (c, s) if v > 0 else (None, 0)

    def choose_ench_change(self, g, p, view):
        need = Need(p)
        v, c, e = max(((effect_value(p, c, f"E{e}", need), c, e) for c in view for e in (COLORFUL, GOLD, BACK, ROYAL)),
                      key=lambda t: t[0])
        return (c, e) if v > 0 else (None, 0)

    def choose_effect_target(self, g, p, view, eff):
        need = Need(p)
        return max(view, key=lambda c: effect_value(p, c, eff, need))


# ------------------------------------------------------------------ shopping
# Standalone value of each blessing and of each shelf item, in "points per round" (roughly).
VALUE = {
    "R21": 2.6, "R22": 0.6, "R23": 5.7, "R24": 2.7, "R25": 14.0, "R26": -2.1, "R27": 1.6, "R31": 16.2, "R32": -2.7,
    "R33": 2.3, "R34": 0.3, "R35": -1.5, "R36": 16.8, "R37": 15.1, "R41": 2.8, "R42": 2.7, "R43": 2.4, "R44": 0.7,
    "R45": 2.7, "R46": 0.2, "R47": 3.3, "R51": -0.9, "R52": -0.4, "R53": 2.8, "R54": 2.9, "R55": 1.6, "R56": 0.4,
    "R61": 1.8, "R62": 0.2, "R63": 3.1, "R64": 3.2, "R65": 13.1, "R66": 3.1, "R71": 5.3, "R72": 0.5, "R73": 3.7,
    "R74": 11.9, "R75": -1.5, "R76": 14.0, "R77": 4.9, "R81": 5.4, "R82": 7.7, "R83": 10.7, "R84": 0.9, "R85": 0.6,
    "R86": 2.6, "R87": 3.6, "R91": 9.2, "R92": 3.9, "R93": 1.6, "R94": 2.2, "R95": -0.2, "R96": 6.2, "R98": 5.6,
    "R99": 8.8,
}
PAIR = {}
for _a, _bs, _v in (
    ("R31", "R36", 5), ("R31", "R21 R63 R61 R65 R37", 2), ("R36", "R21 R63 R22 R34", 2), ("R35", "R32 R36", 3),
    ("R32", "R36 R31", 2), ("R74", "R76 R77 R71 R72 R21", 3), ("R76", "R77 R71 R61 R72", 3), ("R77", "R71 R85", 2),
    ("R82", "R83", 3), ("R21", "R82 R83 R81", 2), ("R81", "R82 R83", 1), ("R85", "R74 R76", 2),
    ("R61", "R65 R66 R72", 3), ("R65", "R66 R63", 2), ("R22", "R24 R27 R25", 3), ("R24", "R27 R63 R25 R66", 2),
    ("R27", "R25 R33", 1), ("R46", "R47 R42", 5), ("R46", "R41", 3), ("R47", "R42 R41 R45 R43", 3),
    ("R42", "R45 R43", 3), ("R45", "R95 R43 R41", 4), ("R53", "R54 R55 R56", 3), ("R54", "R55 R56 R52", 3),
    ("R55", "R52", 1), ("R95", "R23 R26 R21 R31", -4), ("R46", "R32 R31 R61 R36 R24", -5), ("R99", "R33 R93 R94", -3),
    ("R55", "R35 R32 R91", -3), ("R54", "R35 R32", -2),
):
    for _b in _bs.split():
        PAIR[_a, _b] = PAIR[_b, _a] = _v
ITEM = {  # packs: added to what their cards are worth
    "FreeCardChange": 2.37, "EnhanceCardChange": 1.79, "SuitCardChange": 1.12, "SmallCardPack": -0.16,
    "LargeCardPack": 0.56, "FaceCardPack": -1.07, "EnhancedCardPack": 0.88, "SpadesCardPack": -0.17,
    "HeartsCardPack": -0.56, "ClubsCardPack": 0.2, "DiamondsCardPack": 0.13,
}
KNOB = {
    "gold_early": 0.84,    # what a gold piece is worth while a blessing slot is open
    "gold_late": 0.13,     # and once all four are filled
    "look_bless": 9.04,     # expected best blessing (value minus price) on a fresh shelf
    "look_item": 0.56,      # expected use of a fresh shelf otherwise
    "item": 1.69,           # weight of pack values
    "wish": 5.0,           # pull towards the build a bot was told to follow
}
BUILDS = {  # community builds, captures/nga/g1..g5
    "scavenger": "R31 R36 R21 R63 R37 R65",
    "suit": "R74 R77 R76 R71 R72 R85",
    "spade": "R85 R74 R76 R77 R71",
    "colorful": "R21 R82 R83 R36 R25 R81",
    "horde": "R61 R65 R66 R63 R31 R72",
    "small": "R22 R24 R27 R25 R63 R23",
    "kings": "R47 R46 R42 R41 R45",
    "seven": "R56 R53 R54 R55 R66 R52",
    "burst": "R35 R32 R36 R31",
}
# Whole sets people name, docs/RULES.md 5.1. scripts/sets.py measures them; training deals them out (wb/native.py).
SETS = {
    "食腐夺城 基本型": "R31 R36 R21 R25", "食腐夺城 多抽": "R31 R36 R25 R23", "食腐夺城 分支后排": "R31 R36 R76 R65",
    "食腐夺城 求稳": "R31 R36 R37 R25", "食腐通用": "R31 R25 R91 R21", "大牌夺城": "R36 R31 R25 R34",
    "扩军同花": "R61 R72 R77 R76", "自由扩军": "R61 R72 R62 R77", "自由扩军 一即为三": "R61 R72 R62 R24",
    "歌利亚快攻": "R32 R35 R63 R65", "三位魔王": "R46 R47 R45 R41", "肖像裁军": "R45 R47 R42 + R95",
    "多彩红黑": "R82 R83 R77 R84", "多彩红黑 夺城": "R82 R83 R36 R21", "小牌无限": "R24 R22 R25 R26",
    "基础同花": "R74 R73 R77 R75", "同花单色": "R76 R72 R71 R74", "纯夺城": "R36 R25 R91 R65", "复生反打": "R37 R36 R76 R65",
    "虚张叠甲": "R35 R91 R92 R23", "全 7": "R54 R56 R52 R25", "真人赢家": "R21 R72 R74 R27",
    "只有 扩军+汇聚": "R61 R72", "只有 食腐+夺城": "R31 R36", "只有 魔王+列王": "R46 R47", "只有 虚张+歌利亚": "R35 R32",
    "一即为三+汇聚": "R24 R72 R62 R25",
}
_PACK_REPS = {
    "SmallCardPack": ((2, 0), (4, 1)), "LargeCardPack": ((8, 0), (9, 1)), "FaceCardPack": ((11, 0), (13, 1)),
    "SpadesCardPack": ((3, 0), (9, 0)), "HeartsCardPack": ((3, 1), (9, 1)),
    "ClubsCardPack": ((3, 2), (9, 2)), "DiamondsCardPack": ((3, 3), (9, 3)),
}
_SUITY = frozenset(("R72", "R73", "R74", "R75", "R76", "R77", "R84", "R85", "R86", "R87"))


def blessing_fit(p: Player, b: str) -> float:
    """How well the current deck already serves this blessing."""
    d = p.deck
    if b == "R36":
        return 0.6 * (sum(8 <= c.rank <= 10 for c in d) - 3)
    if b in ("R72", "R74", "R76", "R71", "R77"):
        return 0.6 * (max(sum(c.has_suit(s) for c in d) for s in SUITS) - 4)
    if b in ("R84", "R85", "R86", "R87"):
        s = {"R84": 1, "R85": 0, "R86": 3, "R87": 2}[b]
        return 0.8 * (sum(c.has_suit(s) for c in d) - 2.5)
    if b in ("R41", "R42", "R43", "R45", "R46", "R47"):
        return 0.8 * (sum(c.is_face for c in d) - 3)
    if b in ("R24", "R27", "R22", "R25"):
        return 0.4 * (sum(c.base_value <= 4 for c in d) - 3)
    if b in ("R51", "R52", "R54", "R55", "R56"):
        return 0.8 * (sum(c.rank == 7 for c in d) - 1)
    if b in ("R63", "R64"):
        return 1.0 if len(d) >= 12 else -1.0
    if b in ("R65", "R66"):
        return 0.3 * (len(d) - 11)
    return 0.0


class BuilderPolicy(StrongPolicy):
    """Buys whatever adds the most, minus what the gold could buy later. `build` adds a pull towards one community build."""

    def __init__(self, build: str | None = None, value=None, knob=None, item=None, risk: float = 0.0, depth: int = DEPTH):
        super().__init__(risk, depth)
        self.wish = frozenset(BUILDS[build].split()) if build else frozenset()
        self.value = value or VALUE
        self.knob = knob or KNOB
        self.item = item or ITEM

    def blessing_value(self, p: Player, b: str) -> float:
        v = self.value[b] + blessing_fit(p, b)
        for o in p.blessings:
            v += PAIR.get((b, o), 0)
        if b in self.wish:
            v += self.knob["wish"]
        return v

    def item_value(self, p: Player, key: str, need: Need, avg: float) -> float:
        if key == "SuitCardChange":
            off = sum(not c.has_suit(need.main) for c in p.deck) / need.n
            return self.item[key] * len(need.bl & _SUITY) * min(1.0, 2 * off)
        if key not in PACKS:
            return self.item[key]
        if key == "EnhancedCardPack":
            best = max(need.worth(4, need.main, BACK), need.worth(9, need.main, ROYAL))
        else:
            best = max(need.worth(r, s, NONE) for r, s in _PACK_REPS[key])
        return self.item[key] + self.knob["item"] * (best - 0.7 * avg + size_gain(need.bl))

    def shop_step(self, g, p, offers, prices, refresh_cost):
        knob, bl = self.knob, p.blessings
        open_slot = p.main_count < 4
        lam = knob["gold_early"] if open_slot else knob["gold_late"]
        need = avg = None
        best, bv, bless_here = None, 0.0, False
        for i, o in enumerate(offers):
            if o.sold or prices[i] > p.gold:
                continue
            if o.kind == "blessing":
                if o.key in bl or (p.extra_count >= 2 if o.key in EXTRA_BLESSINGS else not open_slot):
                    continue
                v = self.blessing_value(p, o.key) - lam * prices[i]
                # a better one is probably a refresh away
                if v < knob["look_bless"] - lam * (refresh_cost + 1) and p.gold > refresh_cost and o.key in MAIN_BLESSINGS:
                    continue
                v += 10  # blessings before goods
            else:
                if need is None:
                    need = Need(p)
                    avg = need.average(p.deck)
                v = self.item_value(p, o.key, need, avg) - lam * prices[i]
            if v > bv:
                best, bv = i, v
        if best is not None:
            return best
        if p.gold >= refresh_cost:
            can_bless = open_slot and p.gold - refresh_cost >= min((x for x, o in zip(prices, offers) if o.kind == "blessing"),
                                                                   default=3)
            gain = knob["look_bless"] * 0.35 if can_bless else knob["look_item"] if p.gold > refresh_cost else 0.0
            if refresh_cost == 0 and p.gold > 0 or gain > lam * refresh_cost + (0.5 if refresh_cost > 2 else 0):
                return "refresh"
        return None
