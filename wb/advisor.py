"""Turn a TableState read from the screen into draw/stand advice (objective: finish this round first)."""
from __future__ import annotations

from dataclasses import dataclass

from .table import chances


@dataclass
class Advice:
    action: str        # "draw" | "stand" | "wait"
    confidence: float  # 0..1
    reason: str


def hand_total(hand, cap: int) -> int:
    """Points of these cards: every ace counts 11 as long as that does not bust."""
    hard, aces = sum(min(c.rank, 10) for c in hand), sum(c.rank == 1 for c in hand)
    return next((hard + 10 * k for k in range(aces, 0, -1) if hard + 10 * k <= cap), hard)



class Tracker:
    """Smooths flickery per-frame reads into a stable per-round table view."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.points, self.caps, self.stood, self.extras = {}, {}, {}, {}
        self.hp = {}         # carrots of all seats, latest reading
        self.drop = {}  # seat -> a reading of the points below the one before, and how many frames it has held
        self.raw = {}        # points, caps and extras of the frame before, as read
        self.hand_seen = None  # the cards of the previous frame
        self.hands = {}      # seat -> (points, ranks) of another player's cards, as read most often at these points
        self.votes = {}      # seat -> (points, {ranks: frames})
        self.bust_prob = None
        self.screen = "unknown"
        self.hand = []
        self.cap0 = None     # my cap at the start of the round (a +2 jump means 复生 was used)
        self.pile = self.pile_seen = None
        self.pile_same = 0
        self.round = None
        self.finished_hand = None  # last complete hand of the round, handed to the deck memory
        self.missing = {1: 0, 2: 0, 3: 0}  # frames of this round in which a seat has never been read

    def hand_of(self, seat) -> list | None:
        """The ranks of another player's cards, if they were read since the last one was drawn."""
        points, ranks = self.hands.get(seat, (None, None))
        return ranks if ranks and points == self.points.get(seat) else None

    def update(self, st):
        if st.screen in ("summary", "settle"):
            if self.hand:
                self.finished_hand = self.hand
            keep = self.finished_hand
            r = self.round
            self.reset()
            self.finished_hand, self.round = keep, r
            self.screen = st.screen
            return self
        if st.screen != "table":
            self.screen = st.screen
            return self
        mine = st.points.get(0)
        new_round = st.round is not None and self.round is not None and st.round != self.round
        if new_round or (st.round is None and mine is not None and mine < self.points.get(0, 0) and mine <= 11):
            r = st.round or self.round
            self.reset()  # points went down / round number changed -> new round
            self.round = r
        if st.round is not None:
            self.round = st.round
        self.screen = "table"
        self.hp.update(st.hp)
        # A new number counts when two frames agree on it, points at once when the cards in front of that seat add up to them.
        raw = {"points": dict(st.points), "caps": dict(st.caps), "extras": dict(st.extras)}
        proved = set(getattr(st, "hands", {}))
        if st.hand and hand_total(st.hand, st.caps.get(0) or self.caps.get(0, 0)) == st.points.get(0):
            proved.add(0)
        points, caps, extras = (
            {s: v for s, v in now.items() if v is not None and
             (s not in known or v == known[s] or v == self.raw.get(what, {}).get(s) or (what == "points" and s in proved))}
            for (what, now), known in zip(raw.items(), (self.points, self.caps, self.extras)))
        self.raw = raw
        for seat in range(4):
            if self._fell(seat, st.points.get(seat), st.hand):      # counts its frames itself
                self.points[seat] = st.points[seat]
        for seat, e in extras.items():
            self.extras[seat] = max(e, self.extras.get(seat, 0))  # extra points only grow within a round
        for seat in range(4):
            p, c = points.get(seat), caps.get(seat)
            if c is not None and 10 <= c <= 300:
                self.caps[seat] = c
                if seat == 0 and self.cap0 is None:
                    self.cap0 = c
            if p is not None and 0 <= p <= 400 and p >= self.points.get(seat, 0):
                self.points[seat] = p  # for a drop see _fell
        for seat, ranks in getattr(st, "hands", {}).items():
            at, votes = self.votes.get(seat, (None, {}))
            if at != st.points[seat]:
                votes = {}
            votes[tuple(ranks)] = votes.get(tuple(ranks), 0) + 1
            self.votes[seat] = (st.points[seat], votes)
            self.hands[seat] = (st.points[seat], list(max(votes, key=votes.get)))      # the first of equals
        for seat in (1, 2, 3):
            if self.points.get(seat) is None or self.caps.get(seat) is None:
                self.missing[seat] += 1
            else:
                self.missing[seat] = 0
        for seat, v in st.stood.items():
            if v:
                self.stood[seat] = True
        if st.bust_prob is not None:
            self.bust_prob = st.bust_prob
        seen, before = [(c.rank, c.red) for c in st.hand], self.hand_seen
        self.hand_seen = seen
        adds_up = bool(st.hand) and 0 in self.caps and hand_total(st.hand, self.caps[0]) == self.points.get(0)
        if adds_up or (len(st.hand) >= len(self.hand) and (not self.hand or seen == before)):   # not a card in mid-flight
            old = list(self.hand)
            for c in st.hand:  # keep a suit seen earlier if a badge now covers it
                for o in old:
                    if o.rank == c.rank and o.red == c.red:
                        if c.suit is None:
                            c.suit = o.suit
                        old.remove(o)
                        break
            self.hand = st.hand
        # A page fading out over the table makes a wrong number, in more than one frame. So another number than expected
        # has to stay for a while, and the count can go up again.
        self.pile_same = self.pile_same + 1 if st.pile is not None and st.pile == self.pile_seen else 1
        if st.pile is not None and (self.pile is None or self.pile - 3 <= st.pile <= self.pile and st.pile or self.pile_same >= 5):
            self.pile = st.pile
        self.pile_seen = st.pile
        return self

    def _fell(self, seat, now, hand) -> bool:
        """Points can go down within a round: an ace drops from 11 to 1 just after the sum was shown (28 to 18), and
        命结 cuts them (71 to 15). Believed at once when it is what my cards add up to, else after three equal frames
        unless my cards still add up to the old points."""
        old = self.points.get(seat)
        if now is None or old is None or now >= old:
            self.drop.pop(seat, None)
            return False
        was, n = self.drop.get(seat, (None, 0))
        self.drop[seat] = (now, n + 1 if now == was else 1)
        if seat == 0 and hand and 0 in self.caps:
            total = hand_total(hand, self.caps[0])
            if total in (now, old):
                return total == now
        return self.drop[seat][1] >= 3


# ---------------------------------------------------------------- draw model with blessings
def _resolve(pts, cap, owned, used):
    """Bust rescue chain, same order as the engine: 暴君, 复生, then 7的挽歌 / 命结. None = busted."""
    if pts <= cap:
        return pts, cap, used
    used = set(used)
    if "R44" in owned and "R44" not in used and pts - cap >= 9:
        used.add("R44"); cap += 10
    if "R37" in owned and "R37" not in used:
        used.add("R37"); cap += 2
    if pts <= cap:
        return pts, cap, frozenset(used)
    if "R55" in owned and "R55" not in used and pts <= 24:
        used.add("R55"); return 21, cap, frozenset(used)
    if "R96" in owned and "R96" not in used:
        used.add("R96"); return pts - cap, cap, frozenset(used)
    return None


def _after_draw(state, rank, owned):
    pts, cap, soft, used = state
    if "R35" in owned:
        cap -= 5
    if "R36" in owned and 8 <= rank <= 10:
        cap += 4
    if "R32" in owned and 2 <= rank <= 10:
        pts += 10
    if rank == 1:
        if pts + 11 <= cap:
            pts, soft = pts + 11, True
        else:
            pts += 1
    else:
        pts += min(rank, 10)
        if pts > cap and soft:
            pts, soft = pts - 10, False
    r = _resolve(pts, cap, owned, used)
    if r is None:
        return None
    return (r[0], r[1], soft, r[2])


def _final(pts, extra, owned):
    """What the round is ranked by: points (21 doubles under 7的解放) plus extra points."""
    return (42 if pts == 21 and "R54" in owned else pts) + extra


def _rescued_bust(state, dist, owned):
    return sum(pr for r, pr in dist.items() if _after_draw(state, r, owned) is None)


def _settle_extra(owned, hand, pile) -> int:
    """Extra points my blessings will add at the settlement for this hand (簇拥, 联姻, 花车游行 ...)."""
    from .bots import settle_bonus
    from .engine import Player
    from .picks import to_card
    p = Player(0, None)
    known = all(c.suit is not None for c in hand)
    p.blessings = [b for b in owned if known or b not in ("R73", "R81")]
    p.hand = [to_card(c) for c in hand]
    p.pile = [None] * (pile or 0)
    return settle_bonus(p)


SEAT_OUT = 6  # frames without any reading before a seat counts as out of the match
GENERIC_RANKS = {r: 1 / 13 for r in range(1, 14)}


def advise(st, owned=frozenset(), deck=None, players=None) -> Advice:
    """owned: blessing ids I hold; deck: DeckMemory (or None when nothing is known about my deck); players: Step.players."""
    if st.screen != "table" or 0 not in st.caps or st.points.get(0) is None:
        return Advice("wait", 0.0, "")
    me, cap = st.points[0], st.caps[0]
    if me == 0:
        return Advice("wait", 0.0, "")  # the opening cards are still being dealt
    if st.stood.get(0):
        return Advice("wait", 0.0, "")  # already stood (or busted): the choice is final
    if me > cap:
        return Advice("wait", 0.0, "已爆牌")
    # A banner can hide a seat. It is not an empty one until it has stayed unread for a while (that player is out).
    missing = getattr(st, "missing", {})
    if any(0 < missing.get(seat, 0) < SEAT_OUT for seat in (1, 2, 3)):
        return Advice("wait", 0.0, "")
    hand = getattr(st, "hand", []) or []
    used = set()
    if "R37" in owned and getattr(st, "cap0", None) is not None and cap - st.cap0 >= 2:
        used.add("R37")
    soft = any(c.rank == 1 for c in hand) and sum(min(c.rank, 10) for c in hand) + 10 == me
    dist = deck.draw_dist(hand, getattr(st, "pile", None)) if deck is not None else None
    source = "按记下的牌库"
    if dist is None:
        dist, source = dict(GENERIC_RANKS), "按标准牌组"
        pb_panel = st.bust_prob
        state0 = (me, cap, soft, frozenset(used))
        bust_ranks = [r for r in dist if _after_draw(state0, r, set()) is None]
        if pb_panel is not None and 0.01 < pb_panel < 0.99 and bust_ranks and len(bust_ranks) < len(dist):
            # calibrate to the game's own bust panel, which knows my real deck
            b = sum(dist[r] for r in bust_ranks)
            dist = {r: (pr * pb_panel / b if r in bust_ranks else pr * (1 - pb_panel) / (1 - b)) for r, pr in dist.items()}
            source = "按游戏爆牌率"
    state = (me, cap, soft, frozenset(used))
    extras = getattr(st, "extras", {})
    extra = extras.get(0, 0) + _settle_extra(owned, hand, getattr(st, "pile", None))
    fixed, live = [], []
    for seat in (1, 2, 3):
        p, c = st.points.get(seat), st.caps.get(seat)
        if p is None or c is None or p > c:
            continue
        (fixed if st.stood.get(seat) else live).append((p, c, extras.get(seat, 0)))
    best_fixed = max((p + e for p, _, e in fixed), default=-1)
    mine = _final(me, extra, owned)
    win_stand, win_draw, p_bust = chances(st, owned, deck, players)
    pb = _rescued_bust(state, dist, owned)
    pb_plain = sum(pr for r, pr in dist.items() if _after_draw(state, r, frozenset()) is None)
    rescue = ""
    if pb_plain - pb > 0.01:
        rescue = f"，有{'、'.join(BLESS_NAME[b] for b in ('R44', 'R37', 'R55', 'R96') if b in owned and b not in used)}兜底"
    if win_stand == 0.0 and win_draw > 0.01:
        who = f"已停牌的对手 {best_fixed} 点" if best_fixed > mine else "有对手点数已经"
        return Advice("draw", 0.9, f"{who}比你高，停就必输（爆牌 {pb:.0%}{rescue}）")
    if not live and win_stand >= 0.999:
        return Advice("stand", 0.95, "其他人都停了，你已经第一" if mine > best_fixed else f"和 {best_fixed} 并列第一，并列不扣萝卜点")
    # The rule measured in the simulator; a card that cannot bust is taken even when the round looks lost.
    act = "draw" if (win_draw > win_stand and win_draw > 0.01) or (p_bust == 0 and win_stand < 0.99) else "stand"
    conf = abs(win_draw - win_stand)
    return Advice(act, min(1.0, 0.5 + conf),
                  f"停: 约{win_stand:.0%}第一 / 抽: 约{win_draw:.0%}（爆牌 {pb:.0%}{rescue}；{source}）")


BLESS_NAME = {"R44": "暴君", "R37": "复生", "R55": "7的挽歌", "R96": "命结"}
