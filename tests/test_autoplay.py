"""Autoplay on frames of real matches with a stand-in mouse: what it would click, and when it keeps its hands off."""
import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import assist  # noqa: E402
from wb import autoplay, deckpage  # noqa: E402
from wb.advisor import Advice, Tracker, advise  # noqa: E402
from wb.deck import DeckMemory  # noqa: E402
from wb.summary import read_summary  # noqa: E402
from wb.shopvision import ShopState  # noqa: E402
from wb.vision import Reader, round_number  # noqa: E402

CAP = ROOT / "captures"
pytestmark = pytest.mark.skipif(not (CAP / "turn").exists(), reason="no captures/turn")
RECT = (0, 0, 2560, 1440)


def load(name):
    from PIL import Image
    img = cv2.cvtColor(np.array(Image.open(CAP / name).convert("RGB")), cv2.COLOR_RGB2BGR)
    return cv2.resize(img, (2560, 1440), interpolation=cv2.INTER_CUBIC)


@pytest.fixture(scope="module")
def reader():
    return Reader()


def new_step(reader, tmp_path, net=None):
    return assist.Step(reader, Tracker(), assist.ShopMemory(tmp_path / "m.json"), net, DeckMemory(tmp_path / "d.json"))


class FakeMouse:
    def __init__(self):
        self.at, self.clicks = (0, 0), []

    def pos(self):
        return self.at

    def click(self, x, y, park):
        self.clicks.append((x / 2560, y / 1440))
        self.at = park

    def wheel(self, x, y, park):
        self.clicks.append(("wheel", x / 2560, y / 1440))
        self.at = park


def make_pilot():
    now, log = {"t": 100.0}, []
    p = autoplay.Pilot(FakeMouse(), clock=lambda: now["t"], log=log.append)
    return p, now, log


def test_my_turn_only_while_both_buttons_are_lit():
    got = {p.name: autoplay.my_turn(load(f"turn/{p.name}")) for p in sorted((CAP / "turn").glob("*.jpg"))}
    assert got == {"185806_00005.jpg": True, "185806_00007.jpg": False, "190144_00061.jpg": False, "190452_00038.jpg": False}
    assert not autoplay.my_turn(load("table/not_first.webp"))
    others = [p for d in ("shop", "pet", "pick", "deckview") for p in (CAP / d).glob("*.*") if p.suffix != ".txt"]
    assert not [p.name for p in others if autoplay.my_turn(load(p.relative_to(CAP)))]


def test_shop_selects_then_buys():
    img = load("shop/r1_selected.png")   # the fourth place is selected
    assert autoplay.next_click("shop", ("buy", 3, ""), None, img) == ("buy", *autoplay.CONFIRM)
    assert autoplay.next_click("shop", ("buy", 2, ""), None, img)[0] == "slot2"
    assert autoplay.next_click("shop", None, None, img) is None


def test_change_picks_effect_card_and_confirms(reader, tmp_path):
    step, names = new_step(reader, tmp_path), []
    for f in ("pet/change_05.jpg", "pet/change_07.jpg"):
        img = load(f)
        step(img)
        kind, adv, _ = step(img)
        names.append(autoplay.next_click(kind, adv, step.plan, img)[0])
    effect = step.plan[2] / 1440
    assert names[0] == "effect" or autoplay.effect_selected(load("pet/change_05.jpg"), effect)
    assert names[1] in ("effect", "confirm")
    img = load("pick/pack.png")
    kind, adv, _ = step(img)
    assert autoplay.next_click(kind, adv, step.plan, img)[0] in ("card", "giveup")


def test_a_change_waits_for_a_steady_reading(reader, tmp_path):
    """The first frame of a change screen may be read while its cards are still coming in."""
    step = new_step(reader, tmp_path)
    a, b = load("pet/change_05.jpg"), load("live/refused_0566.jpg")
    assert step(a)[1] is None and step.plan is None
    assert step(b)[1] is None and step.plan is None
    assert step(b)[1] is not None and step.change[0][0].rank == 12        # Q♥ of the second screen
    step2 = new_step(reader, tmp_path / "x")
    for k in range(assist.Step.PATIENCE):                                 # never steady: decided on the last reading
        assert (step2((a, b)[k % 2])[1] is None) == (k < assist.Step.PATIENCE - 1)


def test_a_refused_change_is_put_right(reader, tmp_path, monkeypatch):
    """Seen live: a 7♥ was read as 7♦ and 「变为红桃」 chosen for it. The game said 「当前卡牌不可应用」 and the same clicks
    went on for 52 seconds, till the shop was nearly over. Now the card is put right and the choice made again; another
    card is chosen only after the refused one has been let go of. Refused once more, the change is given up."""
    read = assist.picks.read_change
    seven = lambda c: c.rank == 7 and c.ench is None
    monkeypatch.setattr(assist.picks, "read_change",
                        lambda r, img: [dataclasses.replace(c, suit=3) if seven(c) else c for c in read(r, img)])
    free, refused = load("live/refused_0566.jpg"), load("live/refused_0568.jpg")
    for again in (False, True):
        step, asked = new_step(reader, tmp_path / str(again)), []

        def choose(cards, effects, owned):
            asked.append(cards)
            if len(asked) == 1 or again:
                return next(c for c in cards if seven(c)), "S1", ""
            return cards[0], "S3", ""

        monkeypatch.setattr(step, "_change", choose)
        step(free)
        kind, adv, _ = step(free)
        assert str(step.plan[1]) == "7♦" and step.plan[3] is None
        kind, adv, _ = step(refused)
        assert [str(c) for c in asked[1]] == ["Q♥", "K♥(回溯)", "4♥", "Q♠", "7♦(附术)", "7♥", "2♥"]
        if again:                                   # 7♥ to hearts once more: nothing to change
            assert step.plan[0] == "giveup" and autoplay.next_click(kind, adv, step.plan, refused)[0] == "giveup"
            continue
        assert str(step.plan[1]) == "Q♥" and str(step.plan[3]) == "7♦"
        act = autoplay.next_click(kind, adv, step.plan, refused)
        assert act[0] == "card" and abs(act[1] - (step.plan[3].x + 0.8 * step.plan[3].h) / 2560) < 1e-9
        kind, adv, _ = step(free)                   # let go of: the refusal is gone
        assert step.plan[3] is None and autoplay.next_click(kind, adv, step.plan, free)[0] == "effect"
        assert len(asked) == 2


def test_switch_mouse_and_dead_clicks():
    img, info = load("turn/185806_00005.jpg"), NS(round=1, points={0: 10}, screen="table", missing={}, caps={0: 21}, stood={})
    p, now, log = make_pilot()
    p.survey.round = 1   # pages already seen
    go = lambda: p.step(RECT, "table", Advice("draw", 0.9, ""), info, None, img)
    go(), go()
    assert not p.mouse.clicks                         # off until asked
    p.toggle()
    go()
    assert not p.mouse.clicks                         # one reading is not enough
    go()
    assert p.mouse.clicks == [pytest.approx(autoplay.DRAW, abs=0.001)]
    p.mouse.at = (900, 900)                           # the player takes the mouse
    now["t"] += 2
    assert "您在用鼠标" in go() and len(p.mouse.clicks) == 1
    now["t"] += 5
    for _ in range(30):
        go()
        now["t"] += 1
    assert len(p.mouse.clicks) <= 2 * autoplay.Pilot.TRIES and not p.on and "没有反应" in log[-1]


def test_survey_reads_everybody_once(reader, tmp_path):
    """The game answered by screenshots: icon -> blessings -> deck tab -> close, first me, then the others."""
    step = new_step(reader, tmp_path)
    p, now, log = make_pilot()
    p.toggle()
    turn, wait = load("turn/185806_00005.jpg"), load("turn/185806_00007.jpg")
    look = lambda points, img: autoplay.Survey().next_click(
        "table", NS(round=5, points={0: points}, caps={i: 21 for i in range(4)}, screen="table", missing={}, stood={}), None, img)
    assert look(6, turn) is None and look(15, turn)[0] == "open0" and look(6, wait)[0] == "open0"
    pages = {(True, "bless"): load("deckview/self_bless.webp"), (True, "deck"): load("deckview/self_r1.webp"),
             (False, "bless"): load("deckview/other_bless.webp"), (False, "deck"): load("deckview/other_deck14.webp")}
    icon = {v: k for k, v in autoplay.ICONS.items()}
    screen, opened, table = None, [], wait
    rec = assist.Recorder(tmp_path / "rec")
    for _ in range(90):
        step.seat = p.survey.seat
        img = table if screen is None else pages[screen]
        kind, adv, info = step(img)
        rec(kind, adv, info, img)
        if kind == "deck":
            rec.page(step.found)
        if kind == "table":
            info = NS(round=5, points={0: 6}, caps={i: 21 for i in range(4)}, screen="table", missing={}, stood={})
            adv = Advice("wait", 0, "")
        n = len(p.mouse.clicks)
        p.step(RECT, kind, adv, info, step.plan, img, step.page)
        now["t"] += 2
        if len(p.mouse.clicks) == n:
            continue
        x, y = p.mouse.clicks[-1]
        seat = next((s for (a, b), s in icon.items() if abs(a - x) + abs(b - y) < 0.004), None)
        if screen is None:
            assert seat is not None
            opened.append(seat)
            screen = (seat == 0, "bless")
        elif abs(x - autoplay.CLOSE[0]) < 0.004:
            screen = None
        else:
            screen = (screen[0], "deck")
        if opened == [0, 1, 2, 3] and screen is None:
            break
    assert opened == [0, 1, 2, 3] and screen is None and p.on
    assert step.mem.owned == ["R31", "R34"] and step.deck.size == 10
    assert sorted(step.players) == [0, 1, 2, 3] and all(len(x["deck"]) and x["bless"] for x in step.players.values())
    rec.log.close()
    pages = [__import__("json").loads(x) for x in (rec.dir / "players.jsonl").read_text("utf-8").splitlines()]
    assert {(x["me"], x["page"]) for x in pages} == {(True, "bless"), (True, "deck"), (False, "bless"), (False, "deck")}


def test_public_pages(reader):
    own, other = load("deckview/self_bless.webp"), load("deckview/other_bless.webp")
    assert deckpage.read_blessings(reader, own) == ["R31", "R34"] and deckpage.is_mine(own)
    four = load("train/bless4.jpg")      # the fourth one runs off the page
    assert deckpage.read_blessings(reader, four) == ["R37", "R36", "R74", "R23"]
    from wb.engine import BLESSINGS
    assert [BLESSINGS[b] for b in deckpage.read_blessings(reader, other)] == ["歌利亚", "数值膨胀", "金块增殖", "入伍检查"]
    assert [deckpage.tab(load(f"deckview/{f}")) for f in ("other_hand.webp", "other_deck14.webp")] == ["hand", "deck"]
    deck = deckpage.read(reader, load("deckview/other_deck14.webp"))
    assert len(deck) == 14 and sum(c.ench == "back" for c in deck) == 1
    who = {deckpage.player(reader, load(f"deckview/{f}")) for f in ("other_bless.webp", "other_hand.webp", "other_deck14.webp")}
    assert len(who) == 1 and None not in who and deckpage.player(reader, own) not in who


def test_a_hidden_seat_is_not_an_empty_one(reader):
    st = reader.read_table(load("table/not_first.webp"))   # the banner covers two seats
    tr = Tracker()
    assert advise(tr.update(st)).action == "wait"


def test_round_summary(reader):
    r = read_summary(reader, load("deckview/summary_r1.jpg"))
    assert r["round"] == 1
    assert [(x["points"], x["hp"], x["gold"]) for x in r["rows"]] == [(21, 10, 6), (18, 9, 5), (17, 9, 4), (23, 9, 3)]
    assert [x["me"] for x in r["rows"]] == [False, False, True, False]


def test_round_summary_with_a_player_out(reader):
    got = read_summary(reader, load("deckview/summary_r5b.jpg"))
    assert got["round"] == 5
    assert [(x["points"], x["hp"], x["gold"], x["out"], x["me"]) for x in got["rows"]] == [
        (45, 8, 6, False, False), (28, 2, 5, False, False), (28, 0, None, True, True), (24, 1, 4, False, False)]


def test_between_matches(reader):
    lobby, ask = load("end/00086.jpg"), load("end/00084.jpg")
    assert autoplay.menu_click(reader, lobby, False)[0] == "start"
    mode = load("end/mode.jpg")
    assert autoplay.menu_click(reader, mode, False)[0] == "match" and autoplay.menu_click(reader, mode, False, True)[0] == "train"
    assert autoplay.menu_click(reader, ask, False) is None          # never leaves a match that can still be won
    assert autoplay.menu_click(reader, ask, True)[0] == "yes, leave"
    two = load("end/mode_two_games.jpg")          # since 2026-12-23 there is a second game to choose from
    assert autoplay.menu_click(reader, two, False)[0] == "match" and autoplay.menu_click(reader, two, False, True)[0] == "train"
    names = {"训练模式": "训练模式", "巫数乱斗": "环带斗牌"}
    other = NS(text=lambda img: names.get(reader.text(img), reader.text(img)))
    assert autoplay.menu_click(other, two, False) == autoplay.menu_click(other, two, False, True) == ("game", *autoplay.CARDS_21)
    names["巫数乱斗"] = ""
    assert autoplay.menu_click(other, two, False) is None          # not sure which one it is
    ask = load("end/train_ask.jpg")
    assert autoplay.menu_click(reader, ask, False) is None and autoplay.menu_click(reader, ask, False, True)[0] == "yes, train"
    table = load("turn/185806_00005.jpg")
    assert autoplay.menu_click(reader, table, False) is None and autoplay.menu_click(reader, table, True)[0] == "leave"


def test_places_are_written_for_every_match(tmp_path, monkeypatch):
    import json
    row = lambda i, me, hp: {"id": f"p{i}", "me": me, "out": hp == 0, "points": 20, "hp": hp, "gold": 4}
    script = [(1, [9, 10, 9, 9]), (5, [0, 8, 2, 1]), (1, [10, 9, 9, 9]), (6, [3, 0, 0, 0])]
    rec = assist.Recorder(tmp_path)
    rec.dir.mkdir(parents=True)
    rec.log = open(rec.dir / "advice.jsonl", "w")
    shown = {}
    monkeypatch.setattr(assist, "read_summary", lambda *a: shown)
    for n, hps in script:
        rows = [row(i, i == 0, h) for i, h in enumerate(hps)]
        shown = {"round": n, "rows": rows[:1]}           # the other rows are still coming
        assert rec.round_result(None, None) is None and rec.round_result(None, None) is None
        shown = {"round": n, "rows": rows}
        assert [rec.round_result(None, None) is not None for _ in range(4)] == [True, False, False, False]
    rec.log.close()
    got = [json.loads(x) for x in (tmp_path / "matches.jsonl").read_text().splitlines()]
    assert [(x["match"], x["place"], x["rounds"]) for x in got] == [(1, 4, 5), (2, 1, 6)]


def test_the_public_pages_reach_the_drawing_rule():
    from wb.cardvision import SeenCard
    from wb.table import position
    st = NS(screen="table", round=3, points={0: 18, 1: 15}, caps={0: 21, 1: 24}, extras={1: 3}, stood={1: True}, missing={}, bust_prob=None, hand=[], pile=9)
    card = lambda r, ench=None: SeenCard(r, 0, False, ench, 0, 0, 0)
    table, me = position(st, {"R91"}, None, {1: {"deck": [card(10), card(5, "?"), card(4)], "bless": ["R53"]}})
    him = table.players[1]
    assert (me.hand_points(), me.cap(), len(me.pile), me.blessings) == (18, 21, 9, ["R91"])
    assert (him.hand_points(), him.cap(), him.round_extra, him.stood, him.blessings) == (15, 24, 3, True, ["R53"])
    assert [c.rank for c in him.pile] == [10, 4] and [c.rank for c in him.hand] == [5]
    assert advise(st).action == "stand"         # level with the only other player, who has stood


def test_ai_players_have_ids_too(reader):
    got = read_summary(reader, load("train/00058.jpg"))
    assert got["round"] == 2 and [(x["points"], x["hp"], x["gold"], x["me"]) for x in got["rows"]] == [
        (23, 9, 6, True), (18, 7, 5, False), (13, 8, 4, False), (23, 7, 3, False)]
    assert len({x["id"] for x in got["rows"]}) == 4


def test_a_frame_from_before_the_click_is_not_used():
    """Seen live: the fifth card flashes yellow when clicked; clicking it again unselected it, four times over."""
    flash, shelf = load("train/flash.jpg"), load("shop/r2.png")
    assert autoplay.next_click("shop", ("buy", 4, ""), None, flash) is None
    p, now, _ = make_pilot()
    p.toggle()
    go = lambda img, shot: p.step(RECT, "shop", ("buy", 4, ""), "shelf", None, img, None, shot)
    go(shelf, 100.0), go(shelf, 100.0)
    assert len(p.mouse.clicks) == 1
    now["t"] = 102.0                       # reading took two seconds
    go(shelf, 100.1), go(shelf, 101.0)     # frames of 0.1 and 1.0 seconds after the click
    assert len(p.mouse.clicks) == 1
    go(shelf, 101.9)
    assert len(p.mouse.clicks) == 2


def test_a_purchase_is_finished_without_reading_the_screen_again():
    shelf, flash, chosen = load("shop/r2.png"), load("train/flash.jpg"), load("shop/r1_selected.png")
    now = {"t": 100.0}
    p = autoplay.Pilot(FakeMouse(), clock=lambda: now["t"], sleep=lambda s: now.__setitem__("t", now["t"] + s), log=lambda x: None)
    p.toggle()
    frames = iter([shelf, flash, chosen, chosen])
    for _ in range(2):
        p.step(RECT, "shop", ("buy", 3, ""), "shelf", None, shelf, None, now["t"], lambda: next(frames))
    assert [round(x, 3) for x, _ in p.mouse.clicks] == [round(autoplay.SLOT_X[3], 3), autoplay.CONFIRM[0]]
    p.mouse.clicks.clear()
    now["t"] += 9
    def moved():
        p.mouse.at = (5, 5)
        return shelf
    for _ in range(2):
        p.step(RECT, "shop", ("buy", 3, ""), "shelf", None, shelf, None, now["t"], moved)
    assert len(p.mouse.clicks) == 1       # the player took the mouse


def test_an_ace_that_falls_from_eleven_to_one_is_not_a_bust():
    """Seen live: 7 A K showed 28 for a moment before it became 18, and the helper took it for a bust for good."""
    from wb.cardvision import SeenCard
    from wb.vision import TableState
    card = lambda r: SeenCard(r, 0, False, None, 0, 0, 0)
    def frame(points, *ranks, other=15):
        st = TableState()
        st.screen, st.round, st.hand = "table", 5, [card(r) for r in ranks]
        st.points, st.caps = {0: points, 1: other, 2: 12, 3: 14}, {0: 27, 1: 25, 2: 26, 3: 28}
        return st
    tr = Tracker()
    for st in (frame(18, 7, 1), frame(18, 7, 1), frame(28, 7, 1), frame(28, 7, 1, 13), frame(18, 7, 1, 13)):
        tr.update(st)
    assert tr.points[0] == 18 and advise(tr).action in ("draw", "stand")
    for p in (24, 14, 14, 14):          # an opponent's ace: believed after three frames
        tr.update(frame(18, 7, 1, 13, other=p))
    assert tr.points[1] == 14
    tr.update(frame(1, 7, 1, 13))       # a misread of my own is not
    assert tr.points[0] == 18
    tr.update(frame(18, 7, 1, 13, 3))   # neither is a card in mid-flight
    assert len(tr.hand) == 3


def test_the_page_after_a_match_gives_the_place_and_leads_back_to_the_lobby(tmp_path):
    from wb.summary import read_result
    reader, page = Reader(), load("end/result.jpg")
    small = cv2.resize(load("end/result2.jpg"), (2560, 1440))
    assert read_result(reader, page) == read_result(reader, small) == 3
    assert autoplay.menu_click(reader, page, False, True) == autoplay.menu_click(reader, page, True) == ("lobby", *autoplay.LOBBY)
    others = ("end/00086.jpg", "end/00084.jpg", "end/mode.jpg", "end/train_ask.jpg", "end/summary_r7.jpg", "turn/185806_00005.jpg",
              "shop/r2.png", "train/summary_ai_out.jpg", "train/r5_00080.jpg")
    assert [read_result(reader, load(f)) for f in others] == [None] * len(others)
    rec = assist.Recorder(tmp_path)
    rec("shop", None, "x", page)
    rec.match_result(reader, page)                  # nothing of a match seen yet: not written down
    rec.result = (6, {"a"}, 2)
    for _ in range(3):
        rec.match_result(reader, page)
    lines = [json.loads(x) for x in (tmp_path / "matches.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(x["place"], x["rounds"], x["match"]) for x in lines] == [(3, 6, 1)] and rec.match == 2


def test_two_points_and_no_way_to_bust_is_never_a_reason_to_stop():
    """Seen live in round 6: it stood on 2 points because no single line of play looked like winning."""
    from wb.cardvision import SeenCard
    from wb.vision import TableState
    st = TableState()
    st.screen, st.round, st.hand, st.pile = "table", 6, [SeenCard(2, 2, False, None, 0, 0, 0)], 12
    st.points, st.caps, st.extras = {0: 2, 1: 7, 3: 8}, {0: 27, 1: 25, 3: 31}, {3: 9}
    tr = Tracker()
    for _ in range(40):                 # seat 2 is out: unread for a long time
        tr.update(st)
    a = advise(tr, {"R91", "R37", "R36"}, None, {})
    assert a.action == "draw", a


def test_nothing_is_decided_while_cards_are_being_dealt(monkeypatch, tmp_path):
    from wb.cardvision import SeenCard
    from wb.shopvision import ShopMemory, ShopState
    card = lambda r: SeenCard(r, 1, True, None, 100 * r, 300, 90)
    step = assist.Step(None, Tracker(), ShopMemory(tmp_path / "m.json"), None, DeckMemory(tmp_path / "d.json"))
    img = np.zeros((1440, 2560, 3), np.uint8)
    shop, cards = None, [card(11)]
    monkeypatch.setattr(assist.deckpage, "is_open", lambda i: False)
    monkeypatch.setattr(assist, "read_shop", lambda r, i: shop)
    monkeypatch.setattr(assist.picks, "screen_kind", lambda r, i: "pack")
    monkeypatch.setattr(assist.picks, "read_pack", lambda r, i: cards)
    monkeypatch.setattr(assist.picks, "selected_count", lambda r, i: 0)
    seen = []
    for _ in range(5):
        step(img)
        seen.append(step.plan is not None)
    assert seen == [False, False, False, True, True]
    cards = [card(4), card(10), card(11)]
    step(img)
    assert step.plan is not None
    shop = ShopState(round=3, gold=5, slots=[None] * 5)
    assert [step(img)[1] is not None for _ in range(5)] == [False, False, False, True, True]


def test_points_never_have_three_digits(monkeypatch):
    """Seen live: 21 was read as 211, which counts as a bust, for a whole round."""
    reader, img = Reader(), load("turn/185806_00005.jpg")
    answers = iter([211, 21, 211, 121, 211, 7])
    monkeypatch.setattr(reader, "number", lambda c: next(answers))
    assert [reader.small(img, (0.5, 0.5, 0.05, 0.04)) for _ in range(3)] == [21, None, 7]


def test_an_unchanged_picture_is_read_once():
    reader, img = Reader(), load("turn/185806_00005.jpg")
    calls, engine = [], reader.engine
    reader.engine = lambda *a, **k: calls.append(1) or engine(*a, **k)
    first, n = reader.read_table(img), len(calls)
    again = reader.read_table(img.copy())
    assert n and len(calls) == n and repr(first) == repr(again)
    img[:, :, 0] ^= 1
    reader.read_table(img)
    assert len(calls) > n


def test_a_player_who_gets_no_gold_does_not_hide_the_table():
    from wb.summary import read_summary
    r = read_summary(Reader(), cv2.resize(load("train/summary_gold0.jpg"), (2560, 1440)))
    assert [(x["points"], x["hp"], x["gold"], x["me"], x["out"]) for x in r["rows"]] == [
        (26, 8, 0, False, False), (19, 3, 5, True, False), (19, 0, None, False, True), (26, 0, None, False, True)]


def test_the_numbers_of_the_shop(reader):
    """Seen live: a cap of 211, extra points of 21 for 2, and no gold at all when it was 0."""
    from wb.shopvision import read_shop
    got = [read_shop(reader, load(f"train/shop_{k}.jpg")) for k in ("zero", "ten", "extra")]
    assert [(s.gold, s.refresh, s.cap, s.extra, s.deck) for s in got] == [
        (0, 2, 23, 0, 11), (7, 0, 26, 0, 13), (13, 2, 29, 2, 17)]
    assert [s.left for s in got] == [64, 31, 53]           # the timer at the top
    assert [s[2] for s in got[1].slots if s and s[1] == "R96"] == [10]


def test_a_blessing_is_mine_also_when_the_counter_is_a_frame_late(tmp_path):
    from wb.shopvision import ShopMemory, ShopState
    def visit(*frames):
        mem = ShopMemory(tmp_path / f"{len(list(tmp_path.iterdir()))}.json")
        for n, names in frames:
            mem.update(ShopState(round=2, gold=5, n_bless=n, slots=[("blessing", b, 3, False) for b in names]))
        return mem.owned
    a, b, c, d = "R21", "R36", "R91", "R65"
    assert visit((0, [a, b, c]), (0, [a, c]), (1, [a, c])) == [b]
    assert visit((0, [a, b, c]), (1, [a, c])) == [b]
    assert visit((0, [b]), (0, []), (1, [])) == [b]
    assert visit((0, [a, b, c]), (0, [d]), (0, [d]), (1, [])) == [d]
    assert visit((0, [a, b, c]), (0, [d, c]), (1, [d, c])) == []         # another shelf: not known which one
    assert visit((0, [a, b, c]), (1, [a, b, c]), (1, [a, c])) == [b]     # the counter first
    assert visit((0, [a, b, c]), (1, [a, b, c]), (1, [a, c]), (1, [c])) == [b]


def test_a_blessing_counts_from_the_very_next_decision(tmp_path, monkeypatch):
    """It was left out of the first decision after every purchase: the best shop action was worked out without it."""
    from wb.shopvision import ShopMemory, ShopState
    asked = []
    brain = NS(suits={}, shop=lambda shop, owned, deck, players: asked.append(sorted(owned)) or ("end", None, "x"),
               table=lambda st, owned, deck, players: asked.append(sorted(owned)) or Advice("wait", 0.0, ""))
    shelf = lambda n, gold, names: ShopState(round=2, gold=gold, n_bless=n, refresh=1, cap=21, extra=0, hp=9, deck=10,
                                             slots=[("blessing", b, 3, False) for b in names])
    frames = [shelf(0, 8, ["R21", "R81"]), shelf(1, 5, ["R21"])]
    monkeypatch.setattr(assist, "read_shop", lambda reader, img: frames.pop(0) if frames else None)
    monkeypatch.setattr(assist.picks, "screen_kind", lambda reader, img: None)
    monkeypatch.setattr(assist.deckpage, "is_open", lambda img: False)
    mem = ShopMemory(tmp_path / "m.json")
    seen = lambda n: NS(screen="table", round=n, finished_hand=None, hand=[1], points={0: 5}, caps={0: 21}, extras={}, stood={})
    rounds = [seen(3), seen(1), seen(3), seen(1), seen(1), seen(1)]      # the first 1 is misread
    step = assist.Step(NS(read_table=lambda img: None), NS(update=lambda _: rounds.pop(0)), mem, None, DeckMemory(tmp_path / "d.json"), brain=brain)
    monkeypatch.setattr(step, "_stable", lambda shop: shop)
    for _ in range(8):
        step(np.zeros((90, 160, 3), np.uint8))
    assert asked == [[], ["R81"], ["R81"], ["R81"], []]      # shop, shop after buying, table twice, first round of the next match


def test_a_suit_is_chosen_and_remembered(tmp_path):
    from wb import picks
    from wb.shopvision import ShopMemory
    reader, img = Reader(), load("train/suit.jpg")
    assert picks.screen_kind(reader, img) == "suit" and picks.read_suits(reader, img) == ("R74", [3, 0, 4, 4])
    assert picks.choose_suit([3, 0, 4, 4], []) == 2 and picks.choose_suit([None, 0, 1, 1], [NS(suit=0)] * 3) == 0
    mem = ShopMemory(tmp_path / "m.json")
    step = assist.Step(reader, Tracker(), mem, None, DeckMemory(tmp_path / "d.json"))
    for _ in range(2):
        assert step(img)[0] == "pick" and step.plan == ("suit", 2, None)
    assert (mem.owned, mem.suits, mem.last_count) == (["R74"], {"R74": 2}, 1) and ShopMemory(tmp_path / "m.json").suits == {"R74": 2}
    assert autoplay.next_click("pick", None, step.plan, img)[:2] == ("suit", picks.SUIT_X[2])
    for f in ("shop/r2.png", "train/flash.jpg", "turn/185806_00005.jpg", "end/result.jpg"):
        assert picks.screen_kind(reader, load(f)) != "suit"


def test_a_fading_page_does_not_empty_my_draw_pile():
    def seen(*piles):
        tr = Tracker()
        for n in piles:
            tr.update(NS(screen="table", round=4, points={0: 20}, caps={0: 25}, extras={}, stood={}, hp={}, hand=[], pile=n, bust_prob=None))
        return tr.pile
    assert seen(10, 9, 0, 0, 0) == 9 and seen(10, 9, 0, 0, 8) == 8 and seen(10, 9, None) == 9
    assert seen(2, *[9] * 5) == 9 and seen(9, 9, *[11] * 5) == 11        # a wrong start, and cards added to the pile


def test_blessings_further_down_the_page(reader):
    """Extra blessings, and what long texts push down, are only in view after scrolling. The labels tell how many there are."""
    see = lambda f: deckpage.blessings_in_view(reader, load(f"train/{f}.jpg"))
    assert see("bless_4_2") == ((4, 2), ["R72", "R31", "R91", "R56"])
    assert see("bless_4_long") == ((4, 0), ["R71", "R66", "R93"]) and see("bless_2") == ((2, 0), ["R71", "R66"])
    assert see("bless_23") == ((4, 0), ["R37", "R36", "R74", "R23"])      # 簇拥 reads as 筋拥電
    assert deckpage.read_blessings(reader, load("train/bless_4_2.jpg")) is None


def test_the_page_of_somebody_who_stood_is_opened_only_if_his_cards_are_not_read():
    """Match of 21:50, round 5: three sevens on the table were 42 at the end, and nobody looked."""
    now, turn = {"t": 0.0}, load("turn/185806_00005.jpg")
    survey, st = autoplay.Survey(lambda: now["t"]), Tracker()
    st.screen, st.round, st.points, st.caps = "table", 5, {0: 25, 1: 21, 2: 33, 3: 12}, {0: 31, 1: 21, 2: 30, 3: 25}
    survey.round, survey.todo = 5, []
    look = lambda: survey.next_click("table", st, None, turn)
    assert look() is None
    st.stood = {1: True, 2: True}                    # the second one is bust: nothing to know
    st.hands = {1: (21, [7, 7, 7])}
    assert look() is None
    st.hands = {1: (14, [7, 7])}                     # read before his last card
    assert look()[0] == "open1"
    survey.need = {"open"}
    assert look() is None and survey.final == {1}    # once is enough
    st.stood[3] = True
    assert look()[0] == "open3"
    now["t"] = 9.5                                   # my own turn runs out
    assert look() is None


def test_it_scrolls_until_all_blessings_were_seen(tmp_path, monkeypatch):
    views = [((4, 1), ["R81", "R82", "R23"])] * 2 + [((4, 1), ["R82", "R23", "R22", "R96"])] * 2
    monkeypatch.setattr(deckpage, "is_mine", lambda img: True)
    monkeypatch.setattr(deckpage, "tab", lambda img: "bless")
    monkeypatch.setattr(deckpage, "player", lambda reader, img: "x")
    monkeypatch.setattr(deckpage, "blessings_in_view", lambda reader, img: views.pop(0))
    step, survey = new_step(None, tmp_path), autoplay.Survey()
    survey.todo, survey.need, survey.looks = [0], {"bless", "deck", "open"}, 1
    clicks = []
    for _ in range(4):
        step._page(None)
        clicks.append(survey.next_click("deck", None, step.page, None))
    assert [c and c[0] for c in clicks] == [None, "scroll", None, "tab deck"]
    assert step.mem.owned == ["R81", "R82", "R23", "R22", "R96"] and step.players[0]["bless"] == step.mem.owned
    p, now, _ = make_pilot()
    p._click(RECT, clicks[1])
    assert p.mouse.clicks[0][0] == "wheel" and p.mouse.clicks[0][1:] == pytest.approx(autoplay.LIST_AT, abs=0.001)


def test_a_misread_round_does_not_forget_my_blessings(tmp_path):
    """The round was misread once while the shop faded out: the last round was played as if I had no blessings."""
    from wb.shopvision import ShopMemory, ShopState
    mem = ShopMemory(tmp_path / "m.json")
    mem.set_owned(["R81", "R82", "R23", "R22"])
    shop = lambda r, n: mem.update(ShopState(round=r, gold=5, n_bless=n, slots=[]))
    for r, n in ((5, 4), (3, 4), (3, None), (3, 4), (1, 1), (5, 4)):
        shop(r, n)
    assert (len(mem.owned), mem.last_round) == (4, 5)
    shop(1, 0), shop(1, 0)
    assert (mem.owned, mem.last_round) == ([], 1)
    deck = DeckMemory(tmp_path / "d.json")
    deck.set_round(5)
    deck.cards = [1]
    for r in (2, 5, 1, 1):
        deck.set_round(r)
    assert deck.cards and deck.round == 5
    deck.set_round(1)
    assert not deck.cards and deck.round == 1


def test_it_stands_when_it_has_won_the_round_and_a_card_was_misread(reader, tmp_path):
    """Match of 20:32, round 5: all others were done, 41 points and +8 at the end against 42. It took a sure win for a sure
    draw, because the 7 (then the ace) was not read, and drew a ten: 51 of 49, three carrots lost."""
    from wb.brain import Brain
    from wb.cardvision import SeenCard
    rank = {"A": 1, "J": 11, "Q": 12, "K": 13}
    cards = lambda text: [SeenCard(rank.get(c[:-1]) or int(c[:-1]), "shcd".index(c[-1]), c[-1] in "hd", None, 0, 0, 0) for c in text.split()]
    step = assist.Step(reader, Tracker(), assist.ShopMemory(tmp_path / "m.json"), None, DeckMemory(tmp_path / "d.json"), brain=Brain(threads=2))
    step.mem.set_owned(["R81", "R82", "R23", "R22"], all=True)
    step.deck.round = 5
    step.deck.replace(cards("As 2s As 4s 2d 7d Ad Ah 4h 9h Kh 10h"))
    step.players = {1: {"bless": ["R27", "R94", "R66", "R75"], "deck": cards("7s 9s 9d Jd Ad 10c Jc Kc 7c 7h")},
                    2: {"bless": ["R72", "R93", "R74", "R47"], "deck": cards("3s 6s 7s 10s Ks 3c 5c 3h 7h Jh")},
                    3: {"bless": ["R72", "R31", "R91", "R56"], "deck": cards("10s 10s 10d Qd 10d 4c 6c 8c Qc 8h Qh 10h")}}
    said = [step(load(f"train/m4_00{k}.jpg"))[1] for k in (204, 206, 207, 207, 208, 208)]
    assert {a.action for a in said} <= {"wait", "stand"} and said[-1].action == "stand"


def test_the_card_that_may_be_thrown_away(reader, tmp_path):
    """It waited ten seconds before this question each time, and always got the card."""
    from wb import picks
    assert [picks.read_back(reader, load(f"train/back_{k}.jpg")) for k in ("00074", "00083", "human")] == [(True, 2), (True, 13), (True, 10)]
    for f in ("turn/185806_00005.jpg", "train/suit.jpg", "shop/r2.png", "end/train_ask.jpg", "wait/shop_done.jpg"):
        assert picks.read_back(reader, load(f)) == (False, None)
    keep = picks.keep_back
    assert keep(12, 32, [5, 5, 2], 2) and not keep(24, 32, [5, 5, 2, 2, 10], 13)
    assert not keep(21, 21, [1, 13], 5)                  # 21 would become 16
    assert keep(19, 28, [1, 7, 1], 10) and keep(10, 21, [10], 1) and keep(20, 21, [10, 10], None)
    step = new_step(reader, tmp_path)
    step.tracker.points, step.tracker.caps, step.tracker.hand = {0: 25}, {0: 32}, [NS(rank=r) for r in (5, 10, 10)]
    img = load("train/back_00083.jpg")
    kind, adv, info = step(img)
    assert (kind, step.plan) == ("pick", ("back", False, None)) and autoplay.next_click(kind, adv, step.plan, img) == ("throw", *autoplay.THROW)


def test_it_waits_for_people(reader, tmp_path):
    """People take their time: nothing to click after my choice, after the shop, or while the game looks for players."""
    for f in ("wait/chosen.jpg", "wait/shop_done.jpg"):
        step, img = new_step(reader, tmp_path), load(f)
        kind, adv, info = step(img)
        assert kind == "table" and autoplay.next_click(kind, Advice("stand", 1.0, ""), step.plan, img) is None
        assert autoplay.menu_click(reader, img, False) is None
    assert autoplay.my_turn(load("wait/others_done.jpg"))         # the others are done, I am not
    mode = load("end/mode.jpg")
    assert autoplay.menu_click(reader, mode, False)[0] == "match" and autoplay.menu_click(reader, load("wait/lobby.jpg"), False)[0] == "start"
    H, W = mode.shape[:2]
    mode[int(0.86 * H):int(0.95 * H), int(0.72 * W):] = 128        # whatever the button says while it is looking
    assert autoplay.menu_click(reader, mode, False) is None


def test_a_slow_connection_does_not_switch_it_off_among_people(reader):
    now, log = {"t": 100.0}, []
    p = autoplay.Pilot(FakeMouse(), None, match=True, games=1, clock=lambda: now["t"], log=log.append)
    p.survey.next_click = lambda *a: None
    img, info = load("turn/185806_00005.jpg"), NS(screen="table", points={0: 10}, caps={0: 21}, missing={}, stood={})
    def play(seconds):
        until = now["t"] + seconds
        while now["t"] < until:
            now["t"] += 0.7
            p.step(RECT, "table", Advice("draw", 1.0, ""), info, None, img)
    play(12)
    assert p.on and len(p.mouse.clicks) == p.TRIES
    play(12)
    assert p.on and len(p.mouse.clicks) > p.TRIES


def test_matches_are_counted(reader):
    """Also those I leave once I am out: the game shows no page with my place then."""
    now = {"t": 100.0}
    p = autoplay.Pilot(FakeMouse(), reader, match=True, games=2, clock=lambda: now["t"], log=lambda text: None)
    def show(f, kind="table", frames=3):
        img = load(f)
        for _ in range(frames):
            now["t"] += 2
            badge = p.step(RECT, kind, None, NS(screen="unknown", points={}, caps={}, missing={}), None, img)
        return badge
    show("wait/lobby.jpg")
    assert p.games == 2 and p.mouse.clicks
    show("shop/r2.png", "shop")
    show("end/result.jpg"), show("wait/lobby.jpg"), show("end/mode.jpg")
    assert p.games == 1
    show("shop/r2.png", "shop")
    clicks = len(p.mouse.clicks)
    assert show("wait/lobby.jpg") == "自动：打完了" and p.games == 0 and len(p.mouse.clicks) == clicks


def test_the_seventh_round_is_seen(reader):
    """The 7 of the label is read as a slash. For a whole round nobody's pages were opened, as if it were still the sixth."""
    assert [round_number(t) for t in ("7轮第2回合", "/轮△", "10轮", "1/轮", "第2回合", "")] == [7, 7, 10, 17, None, None]
    assert [reader.read_table(load(f"train/round7_{n}.jpg")).round for n in ("00679", "00686")] == [7, 7]


def test_a_pack_is_decided_when_all_suits_are_read(reader, tmp_path, monkeypatch):
    step, img = new_step(reader, tmp_path), load("train/flash.jpg")
    card = lambda r, s: NS(rank=r, suit=s, red=s in (1, 3), ench=None, x=0, y=0, h=80)
    now = [card(7, 1), card(9, 1), card(7, None)]
    monkeypatch.setattr(assist.picks, "read_back", lambda r, i: (False, None))
    monkeypatch.setattr(assist, "read_shop", lambda r, i: None)
    monkeypatch.setattr(assist.deckpage, "is_open", lambda i: False)
    monkeypatch.setattr(assist.picks, "screen_kind", lambda r, i: "pack")
    monkeypatch.setattr(assist.picks, "read_pack", lambda r, i: now)
    monkeypatch.setattr(assist.picks, "selected_count", lambda r, i: 0)
    monkeypatch.setattr(step, "_pack", lambda cards, owned: (cards[2], ""))
    assert step(img)[1] is None and step.plan is None
    now = [card(7, 1), card(9, 1), card(7, 2)]
    assert step(img)[1] is not None and step.plan[1].suit == 2


def test_gold_left_at_an_empty_shelf_is_the_brains_to_spend(reader, tmp_path):
    step = new_step(reader, tmp_path)
    step.brain = NS(shop=lambda shop, *_: ("refresh", None, str(shop.gold)))
    assert step._shop(ShopState(round=5, gold=5, refresh=2, slots=[None] * 5), set()) == ("refresh", None, "5")
