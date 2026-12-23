"""环带斗牌: rules, card counter, network, table reading and clicks."""
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wb.ddz import rules as R  # noqa: E402
from wb.ddz.bid import Bidder  # noqa: E402
from wb.ddz.book import Book  # noqa: E402
from wb.ddz.helper import Advice, Helper, toggles  # noqa: E402
from wb.ddz.net import Player, encode, steps  # noqa: E402
from wb.ddz.table import PASS, Card, Eyes, View  # noqa: E402
from wb.ddz.watch import Watch  # noqa: E402
from wb.glyphs import Glyphs  # noqa: E402

C = R.cards


def deal(seed):
    d = [r for r in range(15) for _ in range(R.DECK[r])]
    random.Random(seed).shuffle(d)
    h = [R.counts(d[i:i + 17]) for i in (0, 17, 34)]
    bottom = R.counts(d[51:])
    return [R.add(h[0], bottom), h[1], h[2]], bottom


@pytest.mark.parametrize("text, name, rank, length", [
    ("3", "single", 0, 1), ("2 2", "pair", 12, 1), ("小王 大王", "rocket", 13, 1), ("7 7 7", "trio", 4, 1),
    ("7 7 7 3", "trio+1", 4, 1), ("7 7 7 3 3", "trio+2", 4, 1), ("5 5 5 5", "bomb", 2, 1), ("3 4 5 6 7", "straight", 0, 5),
    ("10 J Q K A", "straight", 7, 5), ("3 3 4 4 5 5", "pairs", 0, 3), ("3 3 3 4 4 4", "plane", 0, 2),
    ("3 3 3 4 4 4 5 6", "plane+1", 0, 2), ("3 3 3 4 4 4 5 5 6 6", "plane+2", 0, 2), ("5 5 5 5 3 4", "four+2", 2, 1),
    ("5 5 5 5 3 3 4 4", "four+4", 2, 1), ("J Q K A 2", "odd", 0, 0), ("3 3 4 4", "odd", 0, 0), ("A A A 2 2 2", "odd", 0, 0)])
def test_kinds(text, name, rank, length):
    assert tuple(R.kind(C(text))) == (name, rank, length)


def test_what_beats_what():
    assert R.beats(C("4 4"), C("3 3")) and not R.beats(C("3 3"), C("4 4")) and not R.beats(C("4 4 4"), C("3 3"))
    assert R.beats(C("3 3 3 3"), C("A A")) and R.beats(C("4 4 4 4"), C("3 3 3 3")) and R.beats(C("小王 大王"), C("2 2 2 2"))
    assert not R.beats(C("2 2 2 2"), C("小王 大王")) and not R.beats(C("4 5 6 7 8 9"), C("3 4 5 6 7"))


def test_a_bomb_does_not_carry_a_pair_as_two_single_cards():
    plays = R.leads(C("5 5 5 5 3 3 4"))
    assert C("5 5 5 5 3 4") in plays and C("5 5 5 5 3 3") not in plays


def test_a_whole_deal_with_the_network():
    """Every play is legal, somebody runs out of cards, and the counter agrees with the hands at every step."""
    hands, bottom = deal(5)
    start, log, player = hands[:], [], Player()
    while all(sum(h) for h in hands):
        r = len(log) % 3
        b = Book(r, start[r], bottom, log)
        assert b.hand == hands[r] and b.unseen == R.add(hands[(r + 1) % 3], hands[(r + 2) % 3])
        mv, share = player.choose(b)[0]
        assert mv in R.legal(hands[r], b.rival) and 0 < share <= 1
        other = player.choose(b, {mv})
        assert not other or other[0][0] != mv
        log.append(mv)
        hands[r] = R.sub(hands[r], mv)
    assert Book(0, start[0], bottom, log).over == (len(log) - 1) % 3


def test_the_network_sees_what_it_was_trained_on():
    """The numbers of the original engine for one position (made once with HyperDou's own code)."""
    b = Book(1, C("3 3 4 5 6 6 6 8 10 10 J Q Q K A 2 小王"), C("4 J A"), [C("4")])
    rows, table = encode(b, 1)
    assert rows.shape == (15, 8) and table.shape == (30,)
    assert rows[0].tolist() == [2, 0, 0, 0, 0, 0, 0, 2] and rows[1].tolist() == [1, 0, 0, 1, 1, 0, 1, 2]
    assert table[:6].tolist() == [0, 3, 0, 0, 1, 1] and table[14:17].tolist() == [17, 17, 19]
    assert steps(C("3 3 3 4 4 4 5 6")) == [132, 93, 94, 2, 3] and steps(R.NONE) == [123]


def test_bidding():
    take, lord, farmer = Bidder()(C("大王 小王 2 2 A A A K K Q J 10 9 8 7 6 5"))
    assert take and lord > 0.8 and lord > farmer
    assert not Bidder()(C("3 3 4 4 5 6 6 7 8 8 9 10 J J Q K K"))[0]


@pytest.fixture(scope="module")
def eyes():
    return Eyes(Glyphs(threads=1))


def look(eyes, name):
    return eyes(cv2.imdecode(np.fromfile(ROOT / "tests" / "ddz" / f"{name}.jpg", np.uint8), cv2.IMREAD_COLOR))


def test_reads_the_bidding(eyes):
    v = look(eyes, "00276")
    assert v.my_bid and v.hidden and v.turn == 0 and v.landlord is None and v.left == {0: 17, 1: 17, 2: 17}
    assert v.cards == C("大王 2 A K Q Q J 10 10 8 6 6 6 5 4 3 3")


def test_reads_chosen_cards(eyes):
    v = look(eyes, "00342")
    assert [R.NAMES[c.rank] for c in v.hand if c.up] == ["5"] and v.can_play and v.my_play and v.can_pass
    assert v.plays[2] == C("4") and v.landlord == 2 and v.bottom == C("A J 4")
    v = look(eyes, "02496")
    assert [R.NAMES[c.rank] for c in v.hand if c.up] == ["9"] * 4 and v.plays[1] == C("J 10 10 10") and v.plays[2] == PASS


def test_reads_jokers_and_what_lies_under_a_banner(eyes):
    assert look(eyes, "01052").cards == C("大王 小王 2 A Q Q Q 9 7 7 7")
    assert look(eyes, "01174").cards == C("2")                 # 「无牌可出」 lies over the card
    assert look(eyes, "02058").plays[1] == C("小王")
    assert look(eyes, "03089").plays[2] == C("10 10 9 9 9")


def test_no_table_elsewhere(eyes):
    assert eyes(np.full((720, 1280, 3), 200, np.uint8)) is None


def picture(start, lord, bottom, left, plays, turn=None, hand=None):
    v = View(landlord=lord, bottom=bottom, left=dict(enumerate(left)), plays=dict(enumerate(plays)), turn=turn)
    v.hand = [Card(r, 0.5, 0.7, False) for r in reversed(R.ranks(start if hand is None else hand))]
    return v


def test_follows_plays_that_were_seen_late():
    """The left player passed and the right one played between two pictures."""
    me, bottom = C("3 3 4 5 6 6 6 8 10 10 J Q Q K A 2 小王"), C("4 J A")
    w = Watch()
    for _ in range(2):
        w(picture(me, 2, bottom, (17, 17, 20), (None,) * 3, 2))
    for _ in range(2):
        w(picture(me, 2, bottom, (17, 17, 19), (None, None, C("4")), 0))
    after = R.sub(me, C("5"))
    for _ in range(2):
        w(picture(me, 2, bottom, (16, 17, 18), (C("5"), PASS, C("9")), 0, after))
    assert w.book.log == [C("4"), C("5"), R.NONE, C("9")] and w.book.turn == w.book.role == 1 and w.book.hand == after
    assert not w.notes


def test_toggles_only_what_is_wrong():
    v = View(hand=[Card(4, 0.4, 0.7, True), Card(4, 0.45, 0.7, False), Card(3, 0.5, 0.7, True)])
    assert [(c.rank, c.x) for c in toggles(v, C("7 7"))] == [(3, 0.5), (4, 0.45)]


class Mouse:
    def __init__(self):
        self.at, self.clicks = (0, 0), []

    def pos(self):
        return self.at

    def click(self, x, y, park):
        self.clicks.append((x, y))
        self.at = park


def test_clicks_the_cards_and_then_the_button(eyes, monkeypatch):
    from wb.ddz import pilot as P
    monkeypatch.setattr(P.time, "sleep", lambda s: None)
    helper = Helper.__new__(Helper)
    helper.watch, helper.banned, helper.eyes = Watch(), {}, None
    down, up = look(eyes, "00342"), look(eyes, "00342")
    for c in down.hand:
        c.up = False
    views = [down, up]
    helper.eyes = lambda img: views.pop(0)
    m = Mouse()
    p = P.Pilot(helper, m, None, "train", log=lambda t: None)
    adv = Advice("play", C("5"), "出 5", "")
    clock = iter([100.0 + i for i in range(50)])
    monkeypatch.setattr(P.time, "time", lambda: next(clock))
    p.step((0, 0, 1280, 720), None, down, adv, lambda: None)
    p.step((0, 0, 1280, 720), None, down, adv, lambda: None)
    five = next(c for c in up.hand if c.up)
    assert m.clicks == [(int(five.x * 1280), int(five.y * 720)), (int(P.PLAY[0] * 1280), int(P.PLAY[1] * 720))]


def test_reads_a_full_hand_with_eight_cards_chosen(eyes):
    """The last card is not chosen: the end of a chosen card further left stands above it."""
    eyes.seen = None
    v = look(eyes, "live-chosen-8")
    assert v.cards == C("小王 2 A A A Q Q Q J 10 9 8 8 7 6 6 5 4 3 3") and v.can_play
    assert [R.NAMES[c.rank] for c in v.hand if c.up] == ["J", "10", "9", "8", "7", "6", "5", "4"]


def test_a_single_card_is_no_clock(eyes):
    v = look(eyes, "live-white-k")
    assert v.plays[0] == C("K") and v.turn is None


def test_the_table_puts_the_book_right():
    """Two passes were written down where the left player had answered with the big joker."""
    me, bottom = C("2 2 A K 10 10 10 9 9 8 8 6 6 4 4 4 3"), C("A 7 3")
    w = Watch()
    w.lord = 1
    w.book = Book(2, me, bottom, [C("8 8 7 7 6 6"), R.NONE, C("10 10 9 9 8 8"), R.NONE, R.NONE, C("K"), R.NONE, R.NONE])
    v = picture(me, 1, bottom, (10, 13, 17), (None, C("大王"), PASS), 0, w.book.hand)
    v.my_play = True
    for _ in range(3):
        w(v)
    assert w.book.log[-3:] == [C("K"), C("大王"), R.NONE] and w.book.rival == C("大王")


def end(mine, outside_plays, rival="", role=0):
    """A landlord with these cards left; the others have played everything but `outside_plays`."""
    class B:
        hand, unseen = C(mine), C(outside_plays)
        def left(self, r): return sum(self.unseen) if r else sum(self.hand)
    b = B()
    b.role, b.rival = role, C(rival) if rival else R.NONE
    return b


def test_goes_out_at_once_when_it_can():
    from wb.ddz.endgame import sure_win
    assert sure_win(end("A A A 6", "3 4 4 5 5 5 5 K K")) == [C("A A A 6")]
    assert sure_win(end("2 6", "3 4 A K")) == [C("2"), C("6")]
    assert sure_win(end("2 6", "3 4 A 小王")) is None                   # the joker beats the 2
    assert sure_win(end("2 2 6", "5 5 5 5 K")) is None                  # so does the bomb
    assert sure_win(end("K 6", "3 4 A")) is None and sure_win(end("A A 6", "K K 3", "Q Q")) == [C("A A"), C("6")]


def test_plays_when_the_button_is_lit_and_the_hand_cannot_be_read(eyes, monkeypatch):
    from wb.ddz import pilot as P
    monkeypatch.setattr(P.time, "sleep", lambda s: None)
    down, blind = look(eyes, "00342"), look(eyes, "00342")
    for c in down.hand:
        c.up = False
    blind.hand = None
    helper = Helper.__new__(Helper)
    helper.watch, helper.banned = Watch(), {}
    views = [down, blind, blind]
    helper.eyes = lambda img: views.pop(0)
    m = Mouse()
    p = P.Pilot(helper, m, None, "train", log=lambda t: None)
    clock = iter([100.0 + i for i in range(50)])
    monkeypatch.setattr(P.time, "time", lambda: next(clock))
    for _ in range(2):
        p.step((0, 0, 1280, 720), None, down, Advice("play", C("5"), "出 5", ""), lambda: None)
    assert len(m.clicks) == 2 and m.clicks[-1] == (int(P.PLAY[0] * 1280), int(P.PLAY[1] * 720)) and p.stuck


def test_reads_a_play_in_two_rows(eyes):
    assert look(eyes, "live-two-rows").plays[2] == C("Q J 10 9 8 7 6 5")
    assert look(eyes, "live-two-rows-mine").plays[0] == C("Q J 10 9 8 7 6 5 4 3")
    assert look(eyes, "live-two-rows-ace").plays[0] == C("A K Q J 10 9 8 7")
    assert look(eyes, "live-two-rows-one").plays[1] == C("9 8 7 6 5 4 3")


def test_takes_a_wrong_guess_back():
    me, bottom = C("小王 2 2 A A Q J J 10 9 7 6 6 6 5 5 4 4 4 3"), C("6 4 4")
    w = Watch()
    w.lord, w.guessed = 0, {2}
    w.book = Book(0, me, bottom, [C("3"), R.NONE, C("3 3 5 5 7 7 7 8"), R.NONE, R.NONE])
    hand = w.book.hand
    for _ in range(3):
        w(picture(me, 0, bottom, (19, 17, 8), (None, None, C("5")), 0, hand))
    assert w.book.log[-1] == C("5") and sum(w.book.log[2]) == 8 and w.book.log[2][2] < 2 and min(w.book.unseen) >= 0


def test_bidding_listens_to_the_others():
    b, hand = Bidder(), C("小王 2 2 A A Q J J 10 9 7 6 6 5 5 4 3")
    alone, contested = b(hand), b(hand, "TT")
    assert alone[0] and not contested[0] and contested[1] < alone[1] and contested[2] > alone[2]


def a_book(hand, log=(), role=0, start=None):
    """My cards are `hand` after `log`; the bottom does not matter here."""
    full = R.add(C(hand), R.NONE)
    for m in list(log)[role::3]:
        full = R.add(full, m)
    b = Book.__new__(Book)
    b.role, b.start, b.bottom, b.log = role, full, C("3 4 5"), list(log)
    return b


def test_a_wanted_bomb_is_kept_whole_and_answers_the_other_side(tmp_path):
    from wb.ddz.tasks import Tasks
    t = Tasks(tmp_path / "none.jsonl", "2026", bombs=1, lords=2)
    asked = []

    def choose(book, banned):
        asked.append(set(banned))
        ok = [m for m in R.legal(book.hand, book.rival) if m not in banned]
        return [(ok[0], 0.9)]
    lead = a_book("7 7 7 7 8 9 10 J 3 3 5 K A")
    assert t.wants_bomb(lead)
    mv, _ = t.pick(lead, (), choose)
    assert mv[4] == 0 and C("7 8 9 10 J") in asked[-1] and C("7 7 7 7") in asked[-1]       # neither broken up nor led too soon
    beaten = a_book("7 7 7 7 8 9 3 3 5 K", [C("3"), C("2"), R.NONE])
    assert t.pick(beaten, (), choose)[0] == C("7 7 7 7")
    mate = a_book("7 7 7 7 8 9 3 3 5 K", [R.NONE, C("2")], role=2)
    assert t.pick(mate, (), choose)[0] == R.NONE                                          # my partner's play stays
    b = a_book("7 7 7 7 8 9 3 3 5 K", [C("3"), C("7 7 7 7"), R.NONE])
    b.log[1] = C("8 8 8 8")
    assert t.pick(b, (), choose)[0] == R.NONE
    done = a_book("8 9", [C("7 7 7 7"), R.NONE, R.NONE])
    assert not t.wants_bomb(done) and t.wants_bomb(a_book("8 9", [R.NONE, C("7 7 7 7")]))


def test_tasks_are_counted_from_the_matches_against_people(tmp_path):
    import json
    from wb.ddz.tasks import Tasks
    g = {"start": "2026-12-23 17:00:00", "mode": "match", "won": True, "landlord": "me",
         "plays": [{"by": "me", "cards": "大王 小王"}, {"by": "left", "cards": "5 5 5 5"}, {"by": "me", "cards": R.show(R.NONE)}, {"by": "me", "cards": R.show(C("9 9 9 3"))}]}
    rows = [g, {**g, "mode": "train"}, {**g, "start": "2026-12-23 16:00:00"}, {**g, "won": False, "plays": []}, {**g, "landlord": "left", "plays": []}]
    (tmp_path / "g.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    t = Tasks(tmp_path / "g.jsonl", "2026-12-23 16:45", 1, 2)
    assert t.count() == (1, 1) and t.wants_lord() and not t.done() and Tasks(t.path, t.since, 1, 1).done()


def test_a_guessed_play_keeps_to_the_rules():
    from wb.ddz.watch import Watch
    pool = R.sub(R.DECK, C("2 2 K Q J J 10 10 9 9 8 8 8 7 6 6 5 4 3 3 7 10 2"))
    for n in (7, 8, 10, 12):
        got = Watch._some(pool, R.NONE, n)
        assert sum(got) == n and got in R.legal(pool)
    assert R.beats(Watch._some(pool, C("7 6 5 4 3"), 5), C("7 6 5 4 3"))
    assert sum(Watch._some(C("3 4 6 8 9 J Q"), R.NONE, 7)) == 7                    # no play by the rules: still so many cards
