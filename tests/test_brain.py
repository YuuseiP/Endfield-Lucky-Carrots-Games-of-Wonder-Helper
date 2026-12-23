"""wb/brain.py: the search asked about the screen, with little, everything and too little time."""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wb import native  # noqa: E402
from wb.advisor import Tracker  # noqa: E402
from wb.brain import Brain, fit_hand, Seats  # noqa: E402
from wb.cardvision import SeenCard  # noqa: E402
from wb.deck import DeckMemory  # noqa: E402
from wb.shopvision import ShopState  # noqa: E402
from wb.vision import TableState  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def seen(rank, suit=0, ench=None):
    return SeenCard(rank, suit, suit in (1, 3), ench, 0, 0, 0)


@pytest.fixture(scope="module")
def brain():
    if not all((ROOT / "runs" / r).exists() for r in ("value9/value.npz", "actor4/actor.npz")):
        pytest.skip("no value network")
    return Brain(threads=4, table_ms=1000, shop_ms=1000, sims=8000)


@pytest.fixture
def deck(tmp_path):
    d = DeckMemory(tmp_path / "deck.json")
    d.replace([seen(r, s) for r, s in ((2, 0), (3, 1), (5, 2), (6, 3), (7, 0), (9, 1), (10, 2), (11, 3), (12, 0), (1, 1))])
    return d


def table(hand, points, caps, round=2, stood=None, extras=None, pile=8, hp=None):
    t = Tracker()
    st = TableState(points=points, caps=caps, extras=extras or {}, stood=stood or {}, hp=hp or {i: 8 for i in caps}, screen="table",
                    round=round, pile=pile, hand=hand)
    t.update(st)
    t.missing = {s: 0 if s in caps else 9 for s in (1, 2, 3)}      # unread for long: that player is out
    return t


HAND = [seen(9, 1), seen(7, 0)]
FOUR = {"caps": {i: 21 for i in range(4)}}
PEOPLE = {s: {"bless": ["R91"], "deck": [seen(r, r % 4) for r in range(1, 11)]} for s in (1, 2, 3)}


def test_missing_information(brain, tmp_path):
    """No player page, no deck memory, seats that are out, nothing on the shelf: still a sound answer."""
    empty = DeckMemory(tmp_path / "none.json")
    low, late = [seen(9, 1), seen(5, 0)], {"round": 7, "hp": {0: 5, 1: 5}, "stood": {1: True}}
    assert brain.table(table(low, {0: 14, 1: 18}, {0: 21, 1: 21}, **late), [], empty).action == "draw"     # behind
    assert brain.table(table(low, {0: 14, 1: 13}, {0: 21, 1: 21}, **late), [], empty).action == "stand"    # ahead
    st = table(HAND, {0: 16, 1: 14, 2: 15, 3: 12}, **FOUR)
    st.bust_prob = 0.75
    assert brain.table(st, ["R91"], empty, {2: {"bless": ["R36"]}, 3: {"deck": PEOPLE[3]["deck"]}}).action in ("draw", "stand")
    assert brain.shop(ShopState(slots=[None] * 5), [], empty)[0] in ("refresh", "end")
    assert brain.table(table([], {}, {}), [], empty).action == "wait"
    cards = [seen(2), seen(3), seen(4)]
    assert brain.pack(cards, [], empty)[0] in (*cards, None)
    assert brain.pack(cards[:2], [], empty)[0] is None and brain.change([], ["Ace"], [], empty)[0] is None


def test_full_information(brain, deck):
    """The opponent's cards decide: the same table with a deck that must bust and with one that must pass me."""
    def ask(ranks):
        st = table([seen(10, 2), seen(9, 1)], {0: 19, 1: 18}, {0: 21, 1: 21}, round=9, hp={0: 3, 1: 3})
        people = {1: {"bless": [], "deck": [seen(10, 0, "?"), seen(8, 0, "?")] + [seen(r, k % 4) for k, r in enumerate(ranks)]}}
        out = brain.table(st, [], deck, people)
        return out, brain.values
    bust, passes = ask([10] * 8), ask([3] * 8)
    assert bust[0].action == "stand" and bust[1][0] > passes[1][0] + 0.2
    st = table(HAND, {0: 16, 1: 14, 2: 15, 3: 12}, **FOUR)
    adv = brain.table(st, ["R91", "R36"], deck, PEOPLE)
    assert adv.action in ("draw", "stand") and all(0 <= v <= 1 for v in brain.values)
    t0 = time.perf_counter()
    assert brain.table(st, ["R91", "R36"], deck, PEOPLE) is adv and time.perf_counter() - t0 < 0.05     # the same frame again
    shelf = ShopState(2, 9, 0, 25, 0, 8, 1, 10, [("blessing", "R92", 3, True), ("blessing", "R36", 3, True), ("blessing", "R44", 3, True),
                                                  ("item", "LargeCardPack", 1, False), ("item", "FreeCardChange", 2, False)])
    act, slot, text = brain.shop(shelf, ["R91"], deck, PEOPLE)
    assert act == "buy" and text.startswith("买 ")
    cards = [seen(7, 1), seen(8, 2), seen(10, 3)]
    pick, _ = brain.pack(cards, ["R91", "R36"], deck, PEOPLE)
    assert pick in cards or pick is None
    view = [seen(r, s) for r, s in ((2, 0), (3, 1), (5, 2), (6, 3), (7, 0), (9, 1), (10, 2))]
    card, eff, _ = brain.change(view, ["Delete", "E4", "S1", "Ace"], ["R91", "R36"], deck, PEOPLE)
    assert card in view and eff in ("Delete", "E4", "S1", "Ace")


def test_the_shop_clock(monkeypatch):
    """View.spent: from the timer at the top, a misread frame changes nothing, and the time runs on while a pack is open."""
    import wb.brain as B
    now = [1000.0]
    monkeypatch.setattr(B.time, "monotonic", lambda: now[0])
    b = Brain.__new__(Brain)
    b.seats, b.clock = Seats(), (None, 0.0, [])
    assert b.spent() == 0
    b._clock(ShopState(round=2, left=88))
    assert b.spent() == 20
    now[0] += 3
    b._clock(ShopState(round=2, left=85))
    now[0] += 1
    b._clock(ShopState(round=2, left=27))         # 84 in truth; the number had just changed
    assert b.spent() == 60
    now[0] += 10                                  # a pack is open: no timer
    assert b.spent() == 160
    now[0] += 5
    b._clock(ShopState(round=2))                  # not read
    assert b.spent() == 210
    b._clock(ShopState(round=3))                  # the next visit, never read: from when it was first seen
    assert b.spent() == 10
    now[0] += 200
    assert b.spent() == 900


def test_with_both_halves_of_the_loop_packs_of_my_suit_are_bought(brain, deck, monkeypatch):
    """扩军 + 汇聚: each pack of the 汇聚 suit pays for itself (loop=1). The learned shop alone refreshes here."""
    monkeypatch.setattr(brain, "suits", {"R72": 1})
    shop = ShopState(round=3, gold=4, cap=24, extra=0, hp=8, n_bless=2, deck=10, refresh=1, left=60,
                     slots=[None, None, None, ("item", "HeartsCardPack", 1, False), ("item", "SpadesCardPack", 1, False)])
    assert brain.shop(shop, ["R61", "R72"], deck)[:2] == ("buy", 3)


def test_no_time(deck):
    """With one millisecond it answers at once, and never overshoots a longer limit by much."""
    if not all((ROOT / "runs" / r).exists() for r in ("value9/value.npz", "actor4/actor.npz")):
        pytest.skip("no value network")
    st = table(HAND, {0: 16, 1: 14, 2: 15, 3: 12}, **FOUR)
    shelf = ShopState(3, 12, 0, 25, 0, 8, 1, 10, [("blessing", "R92", 3, True), ("blessing", "R36", 3, True), None, None, None])
    for ms in (1, 300):
        b = Brain(threads=4, table_ms=ms, shop_ms=ms, sims=10**9)
        for ask in (lambda: b.table(st, ["R91"], deck, PEOPLE).action, lambda: b.shop(shelf, ["R91"], deck, PEOPLE)[0]):
            t0 = time.perf_counter()
            assert ask() in ("draw", "stand", "buy", "refresh", "end")
            assert time.perf_counter() - t0 < ms / 1000 + 0.5


def test_pile_order_is_not_asked_for(brain, deck):
    """Neither the order in which decks were read nor the marks of an earlier round change the answer."""
    st = table(HAND, {0: 16, 1: 14, 2: 15, 3: 12}, **FOUR)
    brain.table(st, [], deck, PEOPLE)
    a = list(brain.values)
    other = {s: {"bless": p["bless"], "deck": p["deck"][::-1]} for s, p in PEOPLE.items()}
    brain.table(st, [], deck, other)
    assert np.allclose(a, brain.values, atol=0.03)


def test_seats_remember_the_match(tmp_path):
    s = Seats(tmp_path / "seats.json")
    s.table(table(HAND, {0: 16, 1: 20}, {0: 21, 1: 23}, round=1, stood={1: True}, extras={1: 2}, hp={0: 10, 1: 9}))
    s.table(table(HAND, {0: 5, 1: 6}, {0: 21, 1: 24}, round=2, hp={0: 9, 1: 9}))
    t = Seats(tmp_path / "seats.json")
    assert t.round == 2 and t.last[1] == [23, 2, 22, 22] and t.open[1] == [24, 0] and t.hp == {0: 9, 1: 9}
    assert [v[0] for v in t.views()] == [True, True, False, False]
    t.table(table(HAND, {0: 5}, {0: 21}, round=1))
    assert t.round == 1 and not t.last


def test_threads_ask_the_same_question(brain, deck):
    """The same imagined worlds on one thread and on four."""
    st = table(HAND, {0: 16, 1: 14, 2: 15, 3: 12}, **FOUR)
    got = []
    for threads in (1, 4):
        b = Brain(threads=threads, table_ms=20_000, shop_ms=20_000, sims=30_000)
        b.table(st, ["R91"], deck, PEOPLE)
        got.append(b.values)
    assert np.allclose(*got, atol=0.02)


def test_a_pile_read_as_empty_does_not_make_me_stand(brain, deck):
    hand = [seen(13, 2), seen(3, 0)]
    assert brain.table(table(hand, {0: 13, 1: 17, 2: 6, 3: 10}, {0: 25, 1: 24, 2: 21, 3: 25}, pile=0), [], deck).action == "draw"


def test_a_full_hand_with_an_ace_is_not_drawn_away(brain, tmp_path):
    """41 of 41 with the ace as 11 and everybody else done: one more card cannot bust me, but makes it 32."""
    d = DeckMemory(tmp_path / "ace.json")
    d.replace([seen(r, s) for r, s in ((1, 2), (10, 0), (10, 3), (12, 3), (2, 0), (3, 1), (4, 2), (5, 0), (9, 1), (6, 3))])
    hand = [seen(1, 2), seen(10, 0), seen(10, 3), seen(12, 3)]
    st = table(hand, {0: 41, 1: 38, 2: 24}, {0: 41, 1: 39, 2: 25}, round=6, stood={1: True, 2: True}, pile=6)
    assert brain.table(st, [], d).action == "stand"


def test_a_hand_that_does_not_add_up_is_worked_out_from_the_deck():
    """41 points, two cards left, and the 7 was not read: the pile was taken for 7 and A, a sure thing. It held A and 10."""
    c = lambda text: [({"A": 1, "J": 11, "Q": 12, "K": 13}.get(x[:-1]) or int(x[:-1]), "shcd".index(x[-1]), 0) for x in text.split()]
    deck = c("As 2s As 4s 2d 7d Ad Ah 4h 9h Kh 10h")
    read = c("4s 2s 4h As Ad As 2d 9h Kh")
    hand, sure = fit_hand(read, deck, 41, 10)
    assert sure and sorted(hand) == sorted(read + c("7d"))
    assert fit_hand(read, deck, 34, 9) == (read, True) and fit_hand(read, deck, 44, 9) == (read, True)       # an ace as 1 or 11
    assert fit_hand(read, deck, 34, 10) == (read, False)       # the pile has gone down, the card has not landed
    assert fit_hand(read, None, 41, None) == (read, False)     # my deck is not known: only that something is wrong
    assert fit_hand(c("4h 4s As"), deck, 29, 4)[1]             # one more ten, no matter which


def test_stand_when_nobody_can_pass_me(brain, deck):
    """Everybody else is done and I am in front: no card is worth the risk (it drew at 46 against 42 and lost the round)."""
    hand = [seen(10, 2), seen(9, 1)]
    done = {1: True, 2: True, 3: True}
    adv = brain.table(table(hand, {0: 19, 1: 18, 2: 15, 3: 17}, {0: 30, 1: 21, 2: 21, 3: 21}, stood=done), [], deck, PEOPLE)
    assert (adv.action, adv.confidence) == ("stand", 1.0)
    assert brain.table(table(hand, {0: 19, 1: 20, 2: 15, 3: 17}, {0: 30, 1: 21, 2: 21, 3: 21}, stood=done), [], deck, PEOPLE).action == "draw"


def test_three_sevens_are_worth_42(brain, deck):
    """Everybody has stood, I am ahead on the table, but 7的膨胀 brings two more sevens at the end."""
    names = {1: {"bless": ["R56", "R53", "R52", "R54"]}, 2: {"bless": []}, 3: {"bless": []}}
    hand = [seen(10, 2), seen(9, 1), seen(10, 0)]
    t = table(hand, {0: 29, 1: 21, 2: 18, 3: 17}, {0: 31, 1: 21, 2: 21, 3: 21}, round=5, stood={1: True, 2: True, 3: True}, extras={0: 5}, pile=7)
    t.hands = {1: (21, [7, 7, 7]), 2: (18, [10, 8]), 3: (17, [10, 7])}
    assert brain.table(t, [], deck, names).confidence < 1 and brain.values[0] < 0.9
    t.hands = {}                                   # not read: his blessings still say what he plays for
    assert "稳拿" not in brain.table(t, [], deck, names).reason
    t.hands = {1: (21, [10, 5, 6]), 2: (18, [10, 8]), 3: (17, [10, 7])}      # they are thrown away at the end
    assert "稳拿" in brain.table(t, [], deck, names).reason
    t.hands[1] = (21, [1, 10])                     # as good as 21 with 歌利亚 only through the ace: no reason to doubt it
    assert "稳拿" in brain.table(t, [], deck, names).reason
    t.hands[1] = (21, [6, 5])                      # 21 only with 歌利亚, which he does not have: not believed
    assert "稳拿" not in brain.table(t, [], deck, names).reason


def test_an_opponent_with_ten_cards(brain, deck):
    """Two rows on the table (match of 21:13, round 6). He is ahead and at 45 of 47, so he will not draw on."""
    t = table([seen(10, 2), seen(9, 1), seen(10, 0)], {0: 29, 1: 17, 2: 45, 3: 18}, {0: 47, 1: 21, 2: 47, 3: 21}, round=6, stood={1: True, 2: True, 3: True}, pile=7)
    t.hands = {1: (17, [10, 7]), 2: (45, [6, 4, 2, 4, 6, 4, 2, 5, 8, 4]), 3: (18, [10, 8])}
    assert brain.table(t, [], deck, {s: {"bless": []} for s in (1, 2, 3)}).action == "draw"


def test_level_with_somebody_a_card_that_cannot_bust_is_drawn(brain, tmp_path):
    """Match of 2026-12-23, round 5: 42 to 42 and the last card an ace. Alone in front, the other one loses three points."""
    hand = [seen(r, s) for r, s in ((12, 3), (1, 1), (1, 2), (1, 1), (1, 2), (12, 2), (3, 1), (2, 3), (4, 2), (1, 2))]
    d = DeckMemory(tmp_path / "clubs.json")
    d.replace(hand + [seen(1, 2)])
    brain.suits.update(R74=2, R76=2)
    own, seats = ["R91", "R25", "R74", "R76"], {"round": 5, "stood": {1: True, 2: True, 3: True}, "hp": {0: 7, 1: 4, 2: 5, 3: 3}}
    caps = {0: 38, 1: 28, 2: 39, 3: 26}
    level = table(hand, {0: 34, 1: 28, 2: 33, 3: 25}, caps, extras={0: 8, 2: 9, 3: 3}, pile=1, **seats)
    assert brain.table(level, own, d, PEOPLE).action == "draw"
    ahead = table(hand, {0: 34, 1: 20, 2: 20, 3: 20}, caps, extras={0: 8, 2: 9, 3: 3}, pile=1, **seats)
    assert brain.table(ahead, own, d, PEOPLE).reason == "都停牌了，已经稳拿第一"
