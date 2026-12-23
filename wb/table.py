"""The table on the screen as a position of the simulator, so that the drawing rule measured there also plays here.

Everything put in is public: points, caps, extra points, and the blessings and decks on the players' pages. The order of
the piles is not known and not used.
"""
from __future__ import annotations

from .bots import draw_values
from .cards import BACK, NONE, Card
from .engine import BASE_CAP, Player

FILL = (7, 12, 4, 10, 2, 9, 13, 5, 1, 8, 11, 3, 6)   # stands in for cards nobody has seen


class _Table:
    def __init__(self, rnd, players):
        self.round, self.players = rnd, players


def _set_points(p: Player, points: int):
    """Whatever the cards seen do not explain (歌利亚, cards hidden behind a badge) goes into pts_adj."""
    p.pts_adj = 0
    for _ in range(3):
        gap = points - p.hand_points()
        if gap == 0:
            break
        p.pts_adj += gap


def _fill(known: list[Card], n: int, room: int, bust: float | None) -> list[Card]:
    """`known` made up to n cards; the game's own bust panel tells how many of the others are too big."""
    miss = n - len(known)
    if miss <= 0:
        return known[:n]
    big = [r for r in FILL if min(r, 10) > room]
    small = [r for r in FILL if min(r, 10) <= room]
    if bust is None or not big or not small:
        return known + [Card(FILL[i % 13], i % 4, NONE) for i in range(miss)]
    k = min(miss, max(0, round(bust * n) - sum(min(c.rank, 10) > room for c in known)))
    return known + [Card(big[i % len(big)], i % 4, NONE) for i in range(k)] + \
        [Card(small[i % len(small)], i % 4, NONE) for i in range(miss - k)]


def _less(cards: list[Card], hand: list[Card]) -> list[Card]:
    left = list(cards)
    for c in hand:
        i = next((i for i, d in enumerate(left) if d.rank == c.rank and d.suit == c.suit),
                 next((i for i, d in enumerate(left) if d.rank == c.rank), None))
        if i is not None:
            del left[i]
    return left


def position(st, owned, deck, players):
    """(table, me) from advisor.Tracker, my blessings, my DeckMemory and Step.players."""
    from .picks import to_card
    seats = []
    for s in range(4):
        pts, cap = st.points.get(s), st.caps.get(s)
        if pts is None or cap is None:
            continue
        p = Player(s, None)
        p.round_cap = cap - BASE_CAP
        p.round_extra = getattr(st, "extras", {}).get(s, 0)
        if s == 0:
            hand = getattr(st, "hand", None) or []
            p.hand = [to_card(c) for c in hand]
            known = all(c.suit is not None for c in hand)
            p.blessings = [b for b in owned if known or b not in ("R73", "R81")]
            left = _less(deck.as_cards(), p.hand) if deck is not None else []
            pile = getattr(st, "pile", None)
            if pile is None:
                pile = max(0, deck.size - len(hand)) if deck is not None and deck.size else 10
            _set_points(p, pts)
            hard = sum(c.base_value for c in p.hand) + p.pts_adj
            p.pile = _fill(left, pile, cap - hard, getattr(st, "bust_prob", None))
            if "R37" in owned and "R36" not in owned and getattr(st, "cap0", None) is not None and cap - st.cap0 >= 2:
                p.used.add("R37")
            me = p
        else:
            got = (players or {}).get(s, {})
            cards = got.get("deck") or []
            p.blessings = list(got.get("bless", []))
            p.hand = [to_card(c) for c in cards if c.ench == "?"]      # drawn when the page was read
            p.pile = [to_card(c) for c in cards if c.rank and c.ench not in ("?", "gone")] or [Card(r, r % 4, NONE) for r in FILL]
            _set_points(p, pts)
            p.busted = pts > cap
            p.stood = bool(getattr(st, "stood", {}).get(s)) or p.busted
        seats.append(p)
    return _Table(getattr(st, "round", None) or 1, seats), me


def chances(st, owned=(), deck=None, players=None) -> tuple[float, float, float]:
    """(chance to come first when standing, when drawing, chance to bust on this card)."""
    table, me = position(st, owned, deck, players)
    if not me.pile:
        return 1.0, 0.0, 0.0
    return draw_values(table, me)
