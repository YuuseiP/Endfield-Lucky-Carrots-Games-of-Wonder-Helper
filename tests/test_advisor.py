from pathlib import Path

from wb.advisor import Tracker, advise
from wb.cardvision import SeenCard
from wb.engine import EXTRA_BLESSINGS
from wb.picks import advise_change, advise_pack
from wb.shopvision import ShopMemory, ShopState, advise_shop
from wb.vision import TableState


def table(points, caps, stood=None, cap0=None):
    t = Tracker()
    t.screen = "table"
    t.points, t.caps, t.stood = points, caps, stood or {}
    t.cap0 = cap0 if cap0 is not None else caps[0]
    return t


def test_no_advice_after_standing():
    assert advise(table({0: 21, 2: 23}, {0: 25, 2: 25}, {0: True, 2: True})).action == "wait"


def test_revive_makes_drawing_at_cap_worth_it_when_behind():
    t = table({0: 21, 1: 22, 2: 18, 3: 12}, {0: 21, 1: 25, 2: 21, 3: 21}, {1: True})
    assert advise(t, {"R37"}).action == "draw"
    a = advise(t, set())
    assert a.action == "stand" or "0%" in a.reason  # without a rescue every card busts


def test_revive_used_this_round_is_not_counted():
    t = table({0: 21, 1: 22, 2: 18, 3: 12}, {0: 23, 1: 25, 2: 21, 3: 21}, {1: True}, cap0=21)
    a = advise(t, {"R37"})
    assert "复生" not in a.reason


def test_stand_at_cap_when_leading():
    t = table({0: 21, 1: 15, 2: 18, 3: 12}, {0: 21, 1: 21, 2: 21, 3: 21})
    assert advise(t, {"R37"}).action == "stand"


def test_extra_points_decide_who_is_ahead():
    """39+17 against a finished 48+4: ahead by 4, although the points alone look 9 behind."""
    t = table({0: 39, 2: 48}, {0: 50, 2: 55}, {2: True})
    assert advise(t).action == "draw"
    t.extras = {0: 17, 2: 4}
    assert advise(t).action == "stand"
    t.points, t.caps, t.extras = {0: 20, 2: 19}, {0: 22, 2: 21}, {2: 3}
    assert advise(t).action == "draw"  # 19+3 beats 20


def test_settlement_blessings_count_for_the_final_score():
    t = table({0: 19, 2: 20}, {0: 21, 2: 21}, {2: True})
    t.hand = [seen(11), seen(9)]
    assert advise(t, {"R73"}).action == "stand"  # one suit: +6 at the settlement
    t.hand = [seen(11), seen(9, suit=None)]
    assert advise(t, {"R73"}).action == "draw"   # a covered suit is not counted on


def test_no_advice_while_the_opening_cards_are_dealt():
    assert advise(table({0: 0, 1: 8}, {0: 21, 1: 21})).action == "wait"


def seen(rank, suit=1, x=0):
    return SeenCard(rank, suit, suit in (1, 3), None, x, 100, 40)


def frame(points, cap=71, hand=()):
    return TableState(points={0: points}, caps={0: cap}, hand=list(hand), screen="table", round=7)


def test_tracker_follows_fate_knot_but_not_a_misread():
    old = [seen(r) for r in (7, 4, 2, 10, 7, 1, 13, 6, 5, 7, 7)]  # 66
    t = Tracker()
    t.update(frame(66, hand=old))
    for _ in range(5):
        t.update(frame(16, hand=old))  # the first digit lost: the hand still adds up to 66
    assert t.points[0] == 66
    for _ in range(3):
        t.update(frame(15, hand=old + [seen(12)]))
    assert t.points[0] == 15


def test_the_cards_of_an_opponent_are_what_most_frames_say():
    t = Tracker()
    for ranks in ([11, 11, 13], [11, 11, 13], [8, 2], [8, 2], [11, 11, 13]):      # a banner on its way over the cards
        f = frame(15)
        f.points[2], f.caps[2], f.hands = 30, 30, {2: ranks}
        t.update(f)
        assert t.hand_of(2) == [11, 11, 13]
    f = frame(15)
    f.points[2], f.caps[2], f.hands = 37, 40, {2: [11, 11, 13, 7]}
    for _ in range(2):
        t.update(f)
    assert t.hand_of(2) == [11, 11, 13, 7]


def shop(gold, slots, n_bless=4, rnd=5):
    return ShopState(round=rnd, gold=gold, refresh=0, cap=25, extra=0, hp=5, n_bless=n_bless, deck=12, slots=slots)


GOODS = [("item", "LargeCardPack", 1, False), ("item", "FreeCardChange", 2, False), ("item", "SmallCardPack", 1, False),
         ("item", "SuitCardChange", 2, False)]


def test_shop_memory_learns_extra_blessings_that_the_counter_leaves_out(tmp_path):
    mem = ShopMemory(tmp_path / "m.json")
    mem.owned, mem.last_count = ["R23", "R31", "R41", "R51"], 4
    mem.update(shop(12, [("blessing", "R96", 10, False), *GOODS]))
    mem.update(shop(11, [("blessing", "R96", 10, False), None, *GOODS[1:]]))  # bought a pack
    mem.update(shop(1, [None, None, *GOODS[1:]]))
    assert mem.owned[-1] == "R96"
    again = ShopMemory(tmp_path / "m.json")
    assert again.owned == mem.owned and again.last_count == 4  # extras do not fill the four slots


def test_shop_memory_does_not_count_a_refresh_as_a_purchase(tmp_path):
    mem = ShopMemory(tmp_path / "m.json")
    mem.update(shop(12, [("blessing", "R96", 6, True), *GOODS]))
    mem.update(shop(11, [GOODS[0], *GOODS]))
    assert not set(mem.owned) & set(EXTRA_BLESSINGS)


def test_shop_advice_is_affordable(tmp_path):
    mem = ShopMemory(tmp_path / "m.json")
    slots = [("blessing", "R91", 3, True), ("blessing", "R36", 3, True), ("blessing", "R94", 3, True), *GOODS[:2]]
    for gold in range(12):
        act, slot, text = advise_shop(shop(gold, slots, n_bless=0, rnd=2), mem)
        assert act in ("buy", "refresh", "end") and text
        assert act != "buy" or slots[slot][2] <= gold
    assert advise_shop(shop(9, [None] * 5), mem)[0] == "end"


def test_pack_and_change_advice_point_at_a_card_or_at_give_up():
    cards = [seen(5, 1, 600), seen(3, 1, 900), seen(4, 0, 1200)]
    x, y, title, why = advise_pack(cards, {"R27", "R24"}, [], 2000, 1125)
    assert 0 < x < 1 and 0 < y < 1 and "选" in title and why
    heavy = [seen(9, 2, 600), seen(11, 2, 900), seen(10, 2, 1200)]
    assert "放弃" in advise_pack(heavy, set(), [], 2000, 1125)[2]
    assert advise_pack([], set(), [], 2000, 1125) is None
    tip = advise_change(cards, [("Ace", 0.2), ("S0", 0.3)], {"R74"}, [], 2000, 1125)
    assert tip[2] and tip[3]
    assert advise_change(cards, [], set(), [], 2000, 1125) is None
