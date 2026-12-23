"""The search behind the assistant: turns what the screen shows into one question for the native library.

    brain = Brain()                                             # once; about two seconds
    brain.table(tracker, owned, deck, players)                  # Advice, like advisor.advise
    brain.shop(shop, owned, deck, players)                      # (action, slot, text), like shopvision.advise_shop
    brain.pack(cards, owned, deck, players)                     # (the card or None for none of them, text)
    brain.change(cards, effects, owned, deck, players)          # (card or None, effect or None, text)

tracker: advisor.Tracker, every frame of the table (it also keeps the public numbers of all seats over the rounds).
shop: shopvision.ShopState. owned: codes of my blessings. deck: deck.DeckMemory. cards: cardvision.SeenCard.
players: Step.players of scripts/assist.py, {seat: {"bless": [codes], "deck": [SeenCard]}}, seats 1 left, 2 top, 3 right.

What goes in is public in the game: everybody's blessings, the cards of their decks, which of them are drawn, and the
numbers on the table. The order of a draw pile never goes in: it is shuffled anew in every simulation. Whatever has not
been read of an opponent is filled from what people usually have at that point (the pool in native/search.hpp).
Nothing here clicks.
"""
from __future__ import annotations

import copy
import itertools
import json
import statistics
import time
from pathlib import Path

from .advisor import SEAT_OUT, Advice, _settle_extra
from .cards import BACK, COLORFUL, GOLD, NONE, ROYAL
from .engine import ROUND_TABLE, SHELF_ITEMS
from .shopvision import SHOP_SECONDS
from .spread import worth

CHASE = 75     # percent of people taken to draw on while somebody who is done is ahead of them
SURE = 0.005   # options closer than this (chance to come first) are called about equal
ENCH = {"back": BACK, "other": 5, "gold": GOLD, "color": COLORFUL, "king": ROYAL}   # as read from a page; 5: native SOME_ENCH
EFFECTS = ["Rank7", "Ace", "S0", "S1", "S2", "S3", "E1", "E2", "E3", "E4", "Delete"]
SEVENS = {"R51", "R52", "R53", "R54", "R55", "R56"}       # with two of these nearly every card is a 7,
FACES = {"R41", "R42", "R45", "R46", "R47"}               # with two of these most are J, Q and K
CAP_GROWS = {"R22", "R25", "R36", "R47", "R74", "R82", "R83"}   # blessings that raise my cap while I draw


def _suit(c) -> int:
    """suit of a SeenCard; when a badge covers it, one of the right colour"""
    return c.suit if c.suit is not None else int(bool(c.red))


def likely_deck(bless, size: int) -> list[tuple]:
    """(rank, suit, enchantment) of a deck nobody has looked at, by the blessings of its owner. [] if they do not tell."""
    sevens, faces = len(SEVENS & set(bless)), len(FACES & set(bless))
    if not sevens and not faces:
        return []
    kind = [7] if sevens >= faces else [11, 12, 13]
    main = round(size * (0.8 if max(sevens, faces) > 1 else 0.5))
    rest = [r for r in (3, 10, 5, 8, 1, 9, 4, 6, 2, 12) if r not in kind]
    ranks = [kind[k % len(kind)] for k in range(main)] + [rest[k % len(rest)] for k in range(size - main)]
    return [(r, k % 4, NONE) for k, r in enumerate(ranks)]


class Seats:
    """The public numbers of all four seats, kept over the rounds: how a round began and how the last one ended.
    `mine` is what my shop panel said last: lasting cap, lasting extra points, gold."""

    KEYS = ("round", "hp", "open", "now", "last", "mine")

    def __init__(self, path: Path | None = None):
        self.path = path
        self.reset()
        if path is not None and path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            for k in self.KEYS:
                if k in d:
                    setattr(self, k, {int(s): v for s, v in d[k].items()} if isinstance(d[k], dict) else d[k])

    def reset(self):
        self.round = 0
        self.hp: dict = {}     # carrots
        self.open: dict = {}   # seat -> [cap, extra] when the round began
        self.now: dict = {}    # seat -> [points, cap, extra, stood], latest
        self.last: dict = {}   # seat -> [cap, extra, score or -1, best score so far] of the last finished round
        self.mine = None

    def save(self):
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({k: getattr(self, k) for k in self.KEYS}), encoding="utf-8")

    def _ended(self) -> dict:
        """The numbers of the round in `now`, in the form of `last`."""
        out = dict(self.last)
        for s, (p, c, e, _) in self.now.items():
            score = -1 if p > c else p + e
            out[s] = [c, e, score, max(score, self.last.get(s, [0, 0, 0, 0])[3])]
        return out

    def table(self, st, my_extra: int = 0):
        """A frame of the table (the smoothed one of advisor.Tracker). my_extra: what my blessings add at the end."""
        if st.screen != "table" or st.round is None or not st.points.get(0):
            return
        if st.round < self.round:
            self.reset()
        before = (self.round, self.hp.copy(), copy.deepcopy(self.now))
        if st.round != self.round:
            self.last = self._ended() if self.now else self.last
            self.round, self.open, self.now = st.round, {}, {}
        for s, cap in st.caps.items():
            p = st.points.get(s)
            if p is None:
                continue
            e = st.extras.get(s, 0)
            self.open.setdefault(s, [cap, e])
            self.now[s] = [p, cap, e + (my_extra if s == 0 else 0), bool(st.stood.get(s))]
        for s, n in (getattr(st, "hp", None) or {}).items():
            if 0 < n <= 10:
                self.hp[s] = n
        if before != (self.round, self.hp, self.now):
            self.save()

    def views(self, shop_round: int | None = None):
        """[(alive, hp, shown[4])] per seat. shop_round: we are in the shop after that round, so it has been settled."""
        settled = shop_round is not None and bool(self.now) and shop_round == self.round
        shown = self._ended() if settled else self.last
        best = max((v[2] for s, v in shown.items() if s in self.now), default=-1)
        out = []
        for s in range(4):
            hp = self.hp.get(s, 10)
            if settled and s in self.now and (best < 0 or shown[s][2] < best):
                hp -= ROUND_TABLE[min(self.round, 30)][1]
            alive = hp > 0 and (s in self.now or not self.now)
            out.append((alive, max(0, hp), shown.get(s, [21, 0, 0, 0])))
        return out


def fit_hand(hand, deck, points: int, drawn: int | None, ten: int = 0):
    """(my cards, whether they are certain). hand: what was read, deck: all my cards or None if some are unknown, both as
    (rank, suit, enchantment); drawn: how many cards I should hold; ten: what 歌利亚 adds to every number.

    Cards lie over each other, so one is missed or read twice now and then. What is left in the pile is worked out from my
    hand, so a wrong hand makes a draw look safe that is not. The points on the table tell: the cards have to add up."""
    worth = lambda c: min(10, c[0]) + (ten if 2 <= c[0] <= 10 else 0)

    def adds_up(cards):
        over = points - sum(map(worth, cards))
        return over >= 0 and over % 10 == 0 and over // 10 <= sum(c[0] == 1 for c in cards)

    if adds_up(hand):                      # with another count than the pile says: the next card is in the air
        return list(hand), drawn is None or len(hand) == drawn
    if deck is None:
        return list(hand), False
    rest, mine = list(deck), []
    for c in hand:
        i = next((i for i, d in enumerate(rest) if d[:2] == c[:2]), next((i for i, d in enumerate(rest) if d[0] == c[0]), None))
        if i is not None:
            mine.append(rest.pop(i))
    for wrong in range(3):                 # as few cards read wrong as possible
        found = {}
        for out in itertools.combinations(range(len(mine)), min(wrong, len(mine))):
            keep = [c for i, c in enumerate(mine) if i not in out]
            for more in ((drawn - len(keep),) if drawn is not None else (0, 1, 2)):
                if 0 <= more <= 4:
                    for extra in itertools.combinations(rest, more):
                        if adds_up(keep + list(extra)):
                            found.setdefault(tuple(sorted(map(worth, keep + list(extra)))), keep + list(extra))
        if found:
            return next(iter(found.values())), len(found) == 1
    return list(hand), False


class Brain:
    def __init__(self, run: str = "actor4", value: str = "value9", threads: int = 8, table_ms: int = 2700, shop_ms: int = 4500,
                 pick_ms: int = 1500, sims: int = 60_000, shop_sims: int = 0, pick_sims: int = 0, path: Path | None = None):
        """run: the player the search starts from (actor:<run> of scripts/train_actor.py, or rl:<run>); value: its value
        network. table_ms, shop_ms, pick_ms (a card of a pack, a change): the longest a decision may take; the shop closes
        after 90 seconds. It is earlier when the choice is clear or after `sims` simulations (`shop_sims`, `pick_sims` in the
        shop; 0: the player decides by itself, without looking ahead). The defaults are what runs/eval/2026-12-23-actor4.txt
        measured: search:actor4,all=0,draw=1000,value=value9,loop=1 (loop=1: with 扩军 + 汇聚 it buys the packs), with more simulations at the table as time allows.
        path: file for the numbers of all seats, so that a restart in mid-match loses nothing."""
        from . import native
        self.n = native
        name = f"search:{run},shop={shop_sims},draw={sims},pick={pick_sims},value={value},threads={threads},chase={CHASE},loop=1"
        self.at_table, self.in_shop = native.spec(f"{name},ms={table_ms}"), native.spec(f"{name},ms={shop_ms}")
        self.at_pick = native.spec(f"{name},ms={pick_ms}")
        self.seats = Seats(path)
        self.read = {}          # seat -> (what its pages said, the round in which they first said so)
        self.suits = {}         # blessing -> suit chosen for it (shopvision.ShopMemory.suits)
        self.visit = None       # the last ShopState, for the pick screens that follow a purchase
        self.memo = (None, None)
        self.held, self.odd = [], 0       # my cards as the points on the table confirm them, frames they did not
        self.values = []        # chances of the last question, per option
        self.clock = (None, 0.0, [])     # this visit: round, when first seen, when it opened as each timer reading says

    # ------------------------------------------------------------ building the view
    def _view(self, rnd, owned, players, shop_round=None):
        v = self.n.View()
        v.round = rnd
        ids = [self.n.B_IDX[b] for b in dict.fromkeys(owned) if b in self.n.B_IDX][:6]
        v.n_bless = len(ids)
        for k, b in enumerate(ids):
            v.bless[k] = b
        v.no_gold = "R99" in owned
        for k in range(4):
            v.suit_pick[k] = self.suits.get(("R71", "R72", "R74", "R76")[k], -1)
        v.unknown_bust = -1
        for s, (alive, hp, shown) in enumerate(self.seats.views(shop_round)):
            e = v.seat[s]
            e.alive, e.hp = alive or s == 0, hp or (s == 0)
            for k in range(4):
                e.shown[k] = shown[k]
            e.open_cap, e.open_extra = self.seats.open.get(s, [21, 0])[:2]
        for s in (1, 2, 3):
            self._pages(v.seat[s], s, (players or {}).get(s) or {}, rnd, shop_round is None)
        return v

    def _pages(self, e, s, got, rnd, table):
        """What is known of an opponent's blessings and deck."""
        bless, deck = got.get("bless"), got.get("deck")
        said = (tuple(bless or ()), tuple((c.rank, _suit(c), c.ench) for c in deck or ()))
        if self.read.get(s, (None, 0))[0] != said or rnd < self.read[s][1]:
            self.read[s] = (said, rnd)
        if bless is not None:
            ids = [self.n.B_IDX[b] for b in bless if b in self.n.B_IDX][:6]
            e.known, e.n_bless = e.known | self.n.PAGE_BLESS, len(ids)
            for k, b in enumerate(ids):
                e.bless[k] = b
        if deck:
            e.known, e.n_cards = e.known | self.n.PAGE_DECK, min(96, len(deck))
            fresh = table and self.read[s][1] == rnd      # the marks for drawn cards count for the round they were read in
            deck = [c for c in deck if c.rank and not (fresh and c.ench == "gone")]
            e.n_cards = min(96, len(deck))
            for k, c in enumerate(deck[:96]):
                ench = ENCH.get(c.ench, NONE)
                e.card[k][0], e.card[k][1], e.card[k][2], e.card[k][3] = c.rank, _suit(c), ench, fresh and c.ench == "?"

    def _lay(self, e, ranks, bless, rnd: int):
        """The cards that lie in front of an opponent: they are in the hand, the rest of the deck in the pile."""
        if not e.known & self.n.PAGE_DECK:
            deck = likely_deck(bless, max(9 + rnd, len(ranks) + 4))
            if not deck:
                e.cards = len(ranks)
                return
            e.known, e.n_cards = e.known | self.n.PAGE_DECK, len(deck)
            for k, c in enumerate(deck):
                e.card[k][0], e.card[k][1], e.card[k][2], e.card[k][3] = *c, 0
        was = [e.card[k][3] for k in range(e.n_cards)]
        for k in range(e.n_cards):
            e.card[k][3] = 0
        for r in ranks:
            fits = [k for k in range(e.n_cards) if not e.card[k][3] and e.card[k][0] == r]
            k = next((k for k in fits if was[k]), fits[0] if fits else None)
            if k is None:                 # the page was older, or the deck is a guess
                k = next((k for k in range(e.n_cards) if not e.card[k][3]), 0) if e.n_cards == 96 else e.n_cards
                e.n_cards = max(e.n_cards, k + 1)
                e.card[k][0], e.card[k][1], e.card[k][2] = r, 0, NONE
            e.card[k][3] = 1
        e.cards = len(ranks)

    def _hand_of(self, e, turn: int):
        """How many cards an opponent holds. Whoever still plays has drawn once per turn, like me."""
        e.cards = turn
        drawn = [k for k in range(e.n_cards) if e.card[k][3]]
        if not drawn:
            return
        ten = 10 if any(e.bless[k] == self.n.B_IDX["R32"] for k in range(e.n_bless)) else 0
        low = sum(min(10, e.card[k][0]) + (ten if 2 <= e.card[k][0] <= 10 else 0) for k in drawn)
        aces = sum(e.card[k][0] == 1 for k in drawn)
        if low > e.points or len(drawn) > max(turn, 1) + 1:      # does not fit what is on the table: ignore the marks
            for k in drawn:
                e.card[k][3] = 0
        elif e.stood and e.points in {low + 10 * j for j in range(aces + 1)}:
            e.cards = len(drawn)

    def _mine(self, deck) -> list:
        """My deck as (rank, suit, enchantment)."""
        return [(a["rank"], a["suit"] if a["suit"] is not None else int(bool(a["red"])), ENCH.get(a["ench"], NONE)) for a in deck.cards]

    @staticmethod
    def _cards(v, known, unknown: int, hand=()):
        """known / hand: (rank, suit, enchantment); unknown: how many more cards there are that I have not seen."""
        rows = [(*c, 1, 0) for c in known] + [(13, 0, NONE, 0, 0)] * unknown + [(*c, 1, 1) for c in hand]
        rows = rows[-96:]
        v.n_cards = len(rows)
        for k, r in enumerate(rows):
            for j in range(5):
                v.card[k][j] = int(r[j])

    def _used(self, st, owned, hard, aces) -> int:
        """Which once-a-round rescues I have used, as far as the numbers tell."""
        used, me, cap, cap0 = set(), st.points[0], st.caps[0], st.cap0 if st.cap0 is not None else st.caps[0]
        steady = not CAP_GROWS & set(owned)
        if "R37" in owned and cap - cap0 >= 2 and "R36" not in owned:
            used.add("R37")
        if "R44" in owned and cap - cap0 >= 10 and steady:
            used.add("R44")
        if me < hard and me not in {hard + 10 * k for k in range(aces + 1)}:      # my points were cut: 7的挽歌 or 命结
            for b in ("R55", "R96"):
                if b in owned:
                    used.add(b)
                    break
        return sum(1 << self.n.B_IDX[b] for b in used)

    # ------------------------------------------------------------ the table
    def table(self, st, owned, deck, players=None) -> Advice:
        """Draw or stand, by the chance to win the whole game. Call it with every frame: equal frames cost nothing."""
        self.seats.table(st, _settle_extra(owned, st.hand, st.pile) if st.hand else 0)
        me, cap = st.points.get(0), st.caps.get(0)
        if st.screen != "table" or cap is None or not me or st.stood.get(0) or me > cap or not st.hand:
            return Advice("wait", 0.0, "已爆牌" if me and cap and me > cap else "")
        missing = getattr(st, "missing", None) or {}
        if any(0 < missing.get(s, 0) < SEAT_OUT for s in (1, 2, 3)):
            return Advice("wait", 0.0, "")      # a banner hides a seat
        if not self._hand(st, owned, deck):
            return Advice("wait", 0.0, "")      # a card still on its way, or one that was not read: look again
        key = repr((st.round, st.points, st.caps, st.extras, sorted(s for s in st.stood if st.stood[s]), self.held, st.pile, sorted(st.hands.items()),
                    sorted(owned), deck.cards, sorted((s, p.get("bless"), list(map(str, p.get("deck") or ()))) for s, p in (players or {}).items())))
        if key != self.memo[0]:
            self.memo = (key, self._draw(st, owned, deck, players))
        return self.memo[1]

    PATIENCE = 4      # frames

    def _hand(self, st, owned, deck) -> bool:
        """Work out what I really hold (self.held). False: wait for the next frame."""
        read = [(c.rank, _suit(c), BACK if c.ench == "back" else COLORFUL if c.ench == "other" else NONE) for c in st.hand]
        mine = self._mine(deck)
        whole = mine if deck.size and len(mine) == deck.size else None
        changing = {"R61", "R55", "R96", "R95", "R54", "R46"} & set(owned)   # they add cards, take some away or set my points
        drawn = deck.size - st.pile if whole and st.pile and not changing and 0 < deck.size - st.pile <= 15 else None
        self.held, sure = fit_hand(read, whole, st.points[0], drawn, 10 if "R32" in owned else 0)
        self.odd = 0 if sure or changing else self.odd + 1
        return self.odd == 0 or self.odd >= self.PATIENCE

    def _draw(self, st, owned, deck, players) -> Advice:
        me, cap = st.points[0], st.caps[0]
        v = self._view(st.round or self.seats.round or 1, owned, players)
        # gold and 王国 are gone once drawn, so another enchantment in my hand is 多彩
        hand = self.held
        left = self._mine(deck)
        for c in hand:   # the deck memory includes what is in my hand now
            i = next((i for i, d in enumerate(left) if d[:2] == c[:2]), next((i for i, d in enumerate(left) if d[0] == c[0]), None))
            if i is not None:
                del left[i]
        pile = st.pile or max(0, (deck.size or 10) - len(hand))      # 0 is a misreading unless the whole deck is in my hand
        left = sorted(left, key=lambda c: -min(10, c[0]))[:pile]      # one too many: a card of mine was not read. Rather count a low one
        self._cards(v, left, pile - len(left), hand)
        value = lambda c: min(10, c[0])
        hard, aces = sum(map(value, hand)), sum(c[0] == 1 for c in hand)
        if "R32" in owned:
            hard += 10 * sum(2 <= c[0] <= 10 for c in hand)
        soft = next((j for j in range(1, 1 + aces) if hard + 10 * j == me), 0)
        v.room = cap - (me - 10 * soft)
        if st.bust_prob is not None and pile > len(left):   # the game's own panel knows my deck
            seen = sum(value(c) > v.room for c in left)
            v.unknown_bust = min(pile - len(left), max(0, round(st.bust_prob * pile) - seen))
        extra = st.extras.get(0, 0)
        c0, e0, gold = self.seats.mine or (st.cap0 or cap, 0, 3)
        c0 = min(c0, cap)       # what the shop said cannot be more than what the table shows
        v.cap_perm, v.extra_perm, v.gold, v.turn = c0 - 21, min(e0, extra), gold, len(hand)
        used = self._used(st, owned, hard, aces)
        v.used_lo, v.used_hi = [x - (1 << 32) if x >> 31 else x for x in (used & 0xffffffff, used >> 32)]
        unread = []        # done, with a hand that is not known and blessings that can make much of it
        for s in range(4):
            e, p, c = v.seat[s], st.points.get(s), st.caps.get(s)
            if s and (p is None or c is None):
                e.alive = 0
                continue
            e.alive, e.points, e.cap, e.extra, e.hp = 1, p, c, st.extras.get(s, 0), max(1, e.hp)
            e.busted = p > c
            e.stood = bool(st.stood.get(s)) or p > c
            if s:
                bless = ((players or {}).get(s) or {}).get("bless") or ()
                ranks = st.hand_of(s)
                if ranks and bless and "R32" not in bless and not worth(ranks, p):
                    ranks = None          # worth these points only with 歌利亚
                if ranks:
                    self._lay(e, ranks, bless, v.round)
                else:
                    self._hand_of(e, len(hand))
                    if e.stood and not e.busted and not e.known & self.n.PAGE_DECK and (SEVENS | FACES) & set(bless):
                        unread.append(s)
            else:
                e.cards = len(hand)
        k, val = self.n.ask(self.at_table, v, self.n.DRAW, options=2)
        self.values = val
        if k < 0:
            return Advice("wait", 0.0, "")
        if val[0] > 1:
            return Advice("stand", 0.6, "都停牌了，点数领先（有人的牌没看清）") if unread else Advice("stand", 1.0, "都停牌了，已经稳拿第一")
        if val[0] < 0:
            return Advice("draw", 0.99, "剩下的牌都不会爆") if k else Advice("stand", 0.99, "抽不了了")
        gap = abs(val[1] - val[0])
        near = "，差不多" if gap < SURE else ""
        return Advice("draw" if k else "stand", min(1.0, 0.5 + gap * 3), f"整局第一的机会：停 {val[0]:.0%} / 抽 {val[1]:.0%}{near}")

    # ------------------------------------------------------------ the shop
    def _shop_view(self, shop, owned, deck, players):
        rnd = shop.round or self.seats.round or 1
        v = self._view(rnd, owned, players, rnd)
        v.gold = shop.gold or 0
        v.cap_perm, v.extra_perm = (shop.cap or 21) - 21, shop.extra or 0
        if shop.hp:
            v.seat[0].hp = shop.hp
        size = shop.deck or deck.size or 10
        known = self._mine(deck)[:size]
        self._cards(v, known, size - len(known))
        v.refresh_cost = shop.refresh if shop.refresh is not None else 0
        v.spent = self.spent()
        v.n_offers = 5
        for k in range(5):
            s = shop.slots[k] if k < len(shop.slots) else None
            o = v.offer[k]
            o[3] = 1
            if s is None or s[2] is None:
                continue
            kind, key, price = s[:3]
            if kind == "blessing" and key in self.n.B_IDX and key not in owned:
                main = self.n.B_IDX[key] < len(self.n.engine.MAIN_BLESSINGS)
                o[0], o[1], o[2], o[3] = 1, self.n.B_IDX[key], 6 if main else price, 0
                v.bought |= main and price > 3   # the first main blessing of a visit is half price
            elif kind == "item" and key in SHELF_ITEMS:
                o[0], o[1], o[2], o[3] = 0, SHELF_ITEMS.index(key), price, 0
        return v

    def _clock(self, shop):
        """When this visit began. Every reading of the timer says it; the middle one counts, as a single frame may be misread
        (a 7 read as 27 when the number shrinks to one digit). Without any, from when the shop was first seen."""
        rnd, now = shop.round or self.seats.round or 1, time.monotonic()
        was, first, starts = self.clock
        if was != rnd or now - first > SHOP_SECONDS + 30:
            first, starts = now, []
        if shop.left:
            starts.append(now - (SHOP_SECONDS - shop.left))
        self.clock = (rnd, first, starts)

    def spent(self) -> int:
        """Tenths of a second of this visit gone by (View.spent); the timer goes on while a pack is open."""
        rnd, first, starts = self.clock
        if rnd is None:
            return 0
        start = statistics.median(starts) if starts else first - 1.0     # the shop shows about a second before it is read
        return max(0, min(10 * SHOP_SECONDS, round(10 * (time.monotonic() - start))))

    def shop(self, shop, owned, deck, players=None):
        """What to do next in this visit: ("buy", slot, text), ("refresh", None, text) or ("end", None, text)."""
        from .shopvision import item_name
        if shop.round is not None and shop.round < self.seats.round:
            self.seats.reset()
        self.visit = copy.copy(shop)
        self._clock(shop)
        if shop.cap:
            self.seats.mine = [shop.cap, shop.extra or 0, shop.gold or 0]
            self.seats.save()
        k, val = self.n.ask(self.in_shop, self._shop_view(shop, owned, deck, players), self.n.SHOP, options=7)
        self.values = val
        if k < 0 or k == 6:
            return "end", None, f"结束购买（整局第一的机会 {val[6]:.0%}）" if val[6] >= 0 else "结束购买"
        rest = max((x for i, x in enumerate(val) if i != k), default=-1)
        chance = f"整局第一的机会 {val[k]:.0%}" + (f"，其次 {rest:.0%}" if rest >= 0 else "") if val[k] >= 0 else "学到的买法"
        if k == 5:
            return "refresh", None, f"刷新（{chance}）"
        s = shop.slots[k]
        return "buy", k, f"买 {item_name(s[0], s[1])}（{s[2]} 块；{chance}）"

    def _after(self, kind: str, deck):
        """The visit after paying for a pack ("pack") or a change ("change"): from the last shelf that was shown."""
        from .shopvision import ShopState
        out = copy.copy(self.visit) if self.visit is not None else ShopState(round=self.seats.round or 1)
        out.slots = list(out.slots)
        hits = [i for i, s in enumerate(out.slots) if s and s[0] == "item" and s[2] is not None and s[1].endswith("CardPack") == (kind == "pack")]
        if hits:
            out.gold = max(0, (out.gold or 0) - out.slots[hits[0]][2])
            out.slots[hits[0]] = None
        out.deck = deck.size or out.deck
        return out

    def pack(self, cards, owned, deck, players=None):
        """(one of the three cards or None to take none, text)."""
        view = [(c.rank, _suit(c), BACK if c.ench == "back" else COLORFUL if c.ench == "other" else NONE) for c in cards]
        if len(view) != 3:
            return None, "没有读全"
        v = self._shop_view(self._after("pack", deck), owned, deck, players)
        k, val = self.n.ask(self.at_pick, v, self.n.PACK, [x for c in view for x in c], options=4)
        self.values = val
        best = f"整局第一的机会 {val[k]:.0%}" if k >= 0 and val[k] >= 0 else "学到的选法"
        return (None, f"三张都不要（{best}）") if k in (3, -1) else (cards[k], f"选 {cards[k]}（{best}）")

    def change(self, cards, effects, owned, deck, players=None):
        """(card, effect, text) for a card change, (None, None, text) to give it up. effects: four codes (picks.EFFECT_NAME)."""
        from .picks import EFFECT_NAME
        if not 1 <= len(cards) <= 7 or len(effects) != 4 or any(e not in EFFECTS for e in effects):
            return None, None, "没有读全"
        v = self._shop_view(self._after("change", deck), owned, deck, players)
        known, at = self._mine(deck)[:v.n_cards], []
        for c in cards:
            row = (c.rank, _suit(c), BACK if c.ench == "back" else self.n.SOME_ENCH if c.ench == "other" else NONE)
            i = next((i for i, d in enumerate(known) if i not in at and d[:2] == row[:2]), None)
            if i is None:
                known.append(row)
                i = len(known) - 1
            at.append(i)
        self._cards(v, known, max(0, v.n_cards - len(known)))
        none = 4 * len(cards)
        k, val = self.n.ask(self.at_pick, v, self.n.CHANGE, [len(cards), *at, *(EFFECTS.index(e) for e in effects)], options=none + 1)
        self.values = val
        if k in (-1, none):
            return None, None, "没有值得做的变化"
        c, e = cards[k // 4], effects[k % 4]
        best = f"整局第一的机会 {val[k]:.0%}" if val[k] >= 0 else "学到的选法"
        return c, e, f"把 {c} {EFFECT_NAME.get(e, e)}（{best}）"


__all__ = ["Brain", "Seats"]
