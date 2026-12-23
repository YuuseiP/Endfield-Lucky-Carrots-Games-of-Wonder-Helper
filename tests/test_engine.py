import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wb.cards import BACK, CLUB, DIAMOND, HEART, NONE, SPADE, Card  # noqa: E402
from wb.engine import (BLESSINGS, CHANGES, EXTRA_BLESSINGS, MAX_HP, PACKS, PACKS_SOLD, START_GOLD, Game)  # noqa: E402
from wb.policies import HeuristicPolicy  # noqa: E402


class Always(HeuristicPolicy):
    def __init__(self, draw=True):
        super().__init__()
        self.d = draw

    def decide_draw(self, g, p):
        return self.d


def game(draw=True):
    g = Game([Always(draw) for _ in range(4)], seed=1)
    g.start_round()
    return g


def test_ace_soft_then_hard():
    g = game()
    p = g.players[0]
    p.hand = [Card(1, SPADE), Card(9, SPADE)]
    assert p.hand_points() == 20
    p.hand.append(Card(5, HEART))
    assert p.hand_points() == 15


def test_bust_and_dragon_city_cap():
    g = game()
    p = g.players[0]
    p.blessings = ["R36"]
    p.hand = [Card(10, SPADE), Card(9, SPADE)]
    p.pile = [Card(8, HEART)]
    g.draw(p)  # 27 points, cap 21+4 = 25 -> bust
    assert p.cap() == 25 and p.busted


def test_fate_knot_prevents_bust():
    g = game()
    p = g.players[0]
    p.blessings = ["R96"]
    p.hand = [Card(10, SPADE), Card(9, SPADE)]
    p.pile = [Card(8, HEART)]
    g.draw(p)  # 27 > 21 -> points become overflow 6
    assert not p.busted and p.hand_points() == 6


def test_seven_liberation_and_three_kings():
    g = game(draw=False)
    a, b = g.players[0], g.players[1]
    a.blessings = ["R54"]
    a.hand = [Card(7, SPADE), Card(7, HEART), Card(7, SPADE)]
    b.blessings = ["R46"]
    b.hand = [Card(11, SPADE), Card(12, SPADE), Card(13, SPADE)]
    for q in g.players[2:]:
        q.hand = [Card(5, SPADE)]
    b.hp = 5
    g.settle()
    assert a.score == 42 and b.score == 66
    assert b.hp == 5 + 2  # winner: no penalty, +2 from 三位魔王
    assert a.hp == 10 - 1


def test_back_enchant_discard():
    g = game()
    p = g.players[0]
    p.hand = [Card(10, SPADE), Card(9, SPADE)]
    p.pile = [Card(10, HEART, BACK)]
    g.draw(p)
    assert not p.busted and p.hand_points() == 19


def test_full_game_runs():
    for s in range(30):
        g = Game([HeuristicPolicy() for _ in range(4)], seed=s)
        pl = g.play()
        assert min(pl) == 1


# ---------------------------------------------------- rules corrected against screenshots, 2026-12-22
def test_everyone_starts_with_three_gold():
    g = Game([HeuristicPolicy() for _ in range(4)], seed=1)
    assert START_GOLD == 3 and [p.gold for p in g.players] == [3] * 4


def test_first_card_is_dealt_even_to_a_player_who_never_draws():
    g = Game([Always(False) for _ in range(4)], seed=1)
    g.play_round()
    assert [len(p.hand) for p in g.players] == [1] * 4
    assert max(p.score for p in g.players) > 0


def test_healing_stops_at_ten():
    g = game(draw=False)
    b = g.players[0]
    b.blessings = ["R46"]
    b.hand = [Card(11, SPADE), Card(12, SPADE), Card(13, SPADE)]
    for q in g.players[1:]:
        q.hand = [Card(5, SPADE)]
    b.hp = MAX_HP - 1
    g.settle()
    assert b.hp == MAX_HP


def test_shelf_sells_packs_and_the_three_change_items_only():
    g = Game([HeuristicPolicy() for _ in range(4)], seed=3)
    g.round = 2
    p = g.players[0]
    p.blessings = ["R23", "R31", "R41", "R51"]
    seen = {o.key for _ in range(400) for o in g.make_offers(p) if o.kind == "item"}
    assert seen == set(PACKS_SOLD) | {"SuitCardChange", "EnhanceCardChange", "FreeCardChange"}
    assert set(PACKS) - set(PACKS_SOLD) == {"EnhancedCardPack"}
    assert not any(k.startswith(("SuitChange_", "EnhanceChange_", "FreeChange_")) for k in seen)
    assert any(k.startswith("FreeChange_") for k in CHANGES)  # ids stay known to the readers


def test_fate_knot_leaves_the_ace_in_hand_soft():
    """BV1dZUjz7E2K 2:25: 7 4 2 10 7 A K 6 5 7 7 + Q = 76 against 71. Points -71 -> 5, then the ace adds 10."""
    g = game()
    p = g.players[0]
    p.blessings = ["R96"]
    p.cap_perm = 71 - 21
    p.hand = [Card(r, DIAMOND) for r in (7, 4, 2, 10, 7, 1, 13, 6, 5, 7, 7)]
    p.pile = [Card(12, DIAMOND)]
    assert p.hand_points() == 66
    g.draw(p)
    assert not p.busted and p.hand_points() == 15


def test_fate_knot_with_a_small_cap():
    g = game()
    p = g.players[0]
    p.blessings = ["R96"]
    p.hand = [Card(1, SPADE), Card(9, SPADE), Card(9, HEART)]
    p.pile = [Card(8, HEART)]
    g.draw(p)  # 27 > 21 -> 6, and the ace counts 11 again
    assert not p.busted and p.hand_points() == 16
    p.hand.append(Card(1, HEART))  # 7 with both aces at 1
    assert p.hand_points() == 17


def test_giving_up_a_change_leaves_the_deck_alone():
    class GiveUp(HeuristicPolicy):
        def choose_suit_change(self, g, p, view):
            return None, 0

        def choose_ench_change(self, g, p, view):
            return None, 0

        def choose_free_change(self, g, p, view, effects):
            return None, None

    g = Game([GiveUp() for _ in range(4)], seed=1)
    p = g.players[0]
    before = [(c.rank, c.suit, c.ench) for c in p.deck]
    for key in ("SuitCardChange", "EnhanceCardChange", "FreeCardChange"):
        g.apply_item(p, key)
    assert [(c.rank, c.suit, c.ench) for c in p.deck] == before


# ---------------------------------------------------- rules settled from recorded games, 2026-12-22 (docs/RULES.md 7.1)
def owner(*blessings, hand=(), pile=()):
    g = game(draw=False)
    p = g.players[0]
    p.blessings = list(blessings)
    p.hand, p.pile = list(hand), list(pile)
    return g, p


def test_a_busted_player_still_gets_settlement_blessings():
    """BV1tTUszsEXX 16:46: bust at 26/25 with 金块增殖 and 花车游行 -> +3 gold, +2 extra points, then the bust reward."""
    g, p = owner("R93", "R81", hand=[Card(10, HEART), Card(9, DIAMOND), Card(7, HEART)])
    p.busted = p.stood = True
    for q in g.players[1:]:
        q.hand = [Card(5, SPADE)]
    gold = p.gold
    g.settle()
    assert p.gold == gold + 3 + 3 and p.round_extra == 2
    assert p.score == -1 and p.hp == 10 - 1


def test_sevens_that_swell_leave_only_sevens_to_count():
    """2026-12-22, match of 20:32: the owner of 7的膨胀 stood at 25, 42 and 30 points and was given 0, 0 and 3 (3 extra)."""
    def ends(*ranks, extra=0):
        g, p = owner("R56", hand=[Card(r, HEART) for r in ranks])
        for q in g.players[1:]:
            q.hand = [Card(5, SPADE)]
        p.round_extra = extra
        g.settle()
        return p.score
    assert ends(10, 8, 7) == 7 and ends(10, 9) == 0 and ends(10, 9, extra=3) == 3 and ends(7, 7) == 14


def test_everyone_busting_costs_everyone_the_same():
    g = game(draw=False)
    for p in g.players:
        p.busted = p.stood = True
        p.hp = 1
    gold = [p.gold for p in g.players]
    g.settle()
    assert [p.gold for p in g.players] == [x + 3 for x in gold]
    assert not g.alive() and g.placings() == [1, 1, 1, 1]


def test_discarding_with_back_never_busts():
    """歌利亚 adds 10 and 虚张声势 takes 5 off the cap even when the card is thrown back."""
    class Discard(Always):
        def choose_back_discard(self, g, p, card):
            return True

    g = Game([Discard() for _ in range(4)], seed=1)
    g.start_round()
    p = g.players[0]
    p.blessings = ["R32"]
    p.hand, p.pile = [Card(10, SPADE), Card(9, SPADE)], [Card(8, HEART, BACK)]
    g.draw(p)
    assert not p.busted and len(p.hand) == 2 and p.hand_points() == 29 > p.cap()


def test_temporary_cards_count_as_gained():
    g, p = owner("R24", "R61", "R72", pile=[Card(2, CLUB) for _ in range(3)])
    n = len(p.deck)
    p.suit_pick["R72"] = SPADE
    g.rng.choice = lambda seq, _c=g.rng.choice: SPADE if tuple(seq) == (0, 1, 2, 3) else _c(seq)
    cap, gold = p.cap_perm, p.gold
    g.draw(p)
    assert len(p.pile) == 2 + 2 and sum(c.temp for c in p.pile) == 2  # the 3 and the copy 扩军 makes of it
    assert p.cap_perm == cap + 2 and p.gold == gold + 2               # 汇聚 pays for both spades
    assert len(p.deck) == n                                          # they are gone after the round


def test_changing_a_suit_is_not_gaining_a_card():
    """BV1rrmSz5EqA 21:25: two cards turned into spades with 汇聚 on spades, the cap stayed 32 and 35."""
    class ToSpade(Always):
        def choose_suit_change(self, g, p, view):
            return view[0], SPADE

    g = Game([ToSpade() for _ in range(4)], seed=1)
    p = g.players[0]
    p.deck = [Card(5, HEART)]
    p.blessings, p.suit_pick = ["R72"], {"R72": SPADE}
    cap, gold = p.cap_perm, p.gold
    g.apply_item(p, "SuitCardChange")
    assert p.deck[0].suit == SPADE and (p.cap_perm, p.gold) == (cap, gold)


def test_the_first_dealt_card_triggers_draw_blessings():
    """BV1y6m9zhETK 3:30: 虚张声势 took the cap from 50 to 45 on the opening card."""
    g, p = owner("R35", pile=[Card(12, DIAMOND)])
    cap = p.cap()
    g.deal_first()
    assert p.cap() == cap - 5


def test_zhonghun_keeps_enchantments_that_are_already_there():
    """BV1x7SczWEkq 16:20: two aces with 回溯 were skipped while the other cards got one."""
    g, p = owner("R21", hand=[Card(1, SPADE, BACK), Card(1, SPADE, BACK), Card(4, SPADE), Card(2, SPADE)])
    g.settle()
    assert [c.ench for c in p.hand[:2]] == [BACK, BACK] and NONE not in [c.ench for c in p.hand]


def shelves(blessings, rnd, n=600, seed=5):
    g = Game([HeuristicPolicy() for _ in range(4)], seed=seed)
    g.round = rnd
    p = g.players[0]
    p.blessings = list(blessings)
    return [g.make_offers(p) for _ in range(n)]


def family(o):
    return o.key[:2]


def test_first_shelf_has_one_blessing_of_each_group():
    for a, b, c in shelves((), 1):
        assert family(a) in ("R2", "R5", "R7") and family(b) in ("R3", "R4", "R6", "R8") and family(c) == "R9"
        assert {o.price for o in (a, b, c)} == {6}


def test_later_shelves_follow_the_families_already_held():
    for s in shelves(("R37",), 2):
        assert [o.kind for o in s] == ["blessing"] * 3 + ["item"] * 2 and len({o.key for o in s[:3]}) == 3
        assert family(s[0]) == "R9" and family(s[1]) == "R3"
        assert s[3].key in PACKS_SOLD and s[3].price == 1
        assert s[4].key in ("SuitCardChange", "FreeCardChange") and s[4].price == 2
        assert all(o.key != "R37" and o.key not in EXTRA_BLESSINGS for o in s)
    got = shelves(("R37", "R72", "R91"), 3)
    assert {family(s[1]) for s in got} == {"R3", "R7"}
    assert len({family(s[0]) for s in got}) == len({b[:2] for b in BLESSINGS})  # nothing special about slot 1 now
    assert len({family(s[1]) for s in shelves(("R91",), 3)}) > 4                # general blessings have no family


def test_full_shelves_sell_goods_and_at_most_one_extra_blessing():
    four = ("R23", "R31", "R41", "R51")
    got = shelves(four, 5, 3000)
    extras = [o for s in got for o in s if o.kind == "blessing"]
    assert all(sum(o.kind == "blessing" for o in s) <= 1 and len(s) == 5 for s in got)
    assert {o.key for o in extras} == set(EXTRA_BLESSINGS) and {o.price for o in extras} == {6, 10}
    assert 0.63 < len(extras) / len(got) < 0.71
    assert 0.45 < sum(o.price == 6 for o in extras) / len(extras) < 0.55
    for s in got:
        assert s[3].key in PACKS_SOLD and s[4].key in ("SuitCardChange", "FreeCardChange")
    # two extra blessings are the limit
    assert not any(o.kind == "blessing" for s in shelves(four + ("R96", "R98"), 6) for o in s)


def test_refresh_price_stops_at_three():
    class Refresher(HeuristicPolicy):
        def __init__(self):
            super().__init__()
            self.costs = []

        def shop_step(self, g, p, offers, prices, refresh_cost):
            self.costs.append(refresh_cost)
            return "refresh" if len(self.costs) < 7 else None

    g = Game([Refresher() for _ in range(4)], seed=1)
    g.round = 4
    p = g.players[0]
    p.gold = 30
    g.run_shop(p)
    assert p.policy.costs == [0, 1, 2, 3, 3, 3, 3] and p.gold == 30 - 12


def test_the_shop_shows_the_lasting_cap():
    """What a round added to the cap is gone when the shop opens; the game's shop panel shows 21 + the lasting part."""
    from wb.bots import BuilderPolicy
    seen = []

    class Look(BuilderPolicy):
        def shop_step(self, game, p, *args):
            seen.append((p.cap(), 21 + p.cap_perm, p.round_extra))
            return super().shop_step(game, p, *args)

    for seed in range(6):
        Game([Look() for _ in range(4)], seed=seed).play()
    assert len(seen) > 100 and all(cap == lasting and extra == 0 for cap, lasting, extra in seen)
