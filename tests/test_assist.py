"""The helper offline: real screenshots through Reader and Step, no window. Screenshots stay out of git, so a clone
without captures/ skips these."""
import sys
from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import assist  # noqa: E402
from wb.advisor import SEAT_OUT, Tracker  # noqa: E402
from wb.deck import DeckMemory  # noqa: E402
from wb.engine import NAME_TO_ID  # noqa: E402
from wb.shopvision import ShopMemory, advise_shop, read_shop  # noqa: E402


def image(name):
    path = ROOT / "captures" / f"{name}.png"
    if not path.exists():
        pytest.skip(f"no {path}")
    return cv2.imread(str(path))


@pytest.fixture(scope="module")
def reader():
    from wb.vision import Reader
    return Reader()


@pytest.fixture
def step(reader, tmp_path):
    return assist.Step(reader, Tracker(), ShopMemory(tmp_path / "m.json"), None, DeckMemory(tmp_path / "d.json"))


def test_table_frame(step):
    img = image("live/211427_11")
    assert step(img)[1].action == "wait"        # a seat is not read: hidden, or out?
    for _ in range(SEAT_OUT):
        kind, adv, st = step(img)
    assert kind == "table" and adv.action in ("draw", "stand")
    assert (st.points[0], st.caps[0], st.round, st.pile, st.bust_prob) == (14, 21, 1, 8, 0.75)
    assert [c.rank for c in st.hand] == [4, 12] and not st.extras


@pytest.mark.parametrize("name, points, caps, extras", [
    ("table/r_a", {0: 31, 1: 29, 2: 27, 3: 30}, {0: 34, 1: 30, 2: 31, 3: 31}, {1: 2, 2: 4}),
    ("table/r_b", {0: 39, 2: 48}, {0: 42, 2: 55}, {0: 17, 2: 4}),
    ("table/bust", {0: 26, 1: 32, 2: 25, 3: 33}, {0: 25, 1: 34, 2: 25, 3: 38}, {0: 5, 2: 5, 3: 4}),
    ("table/late", {0: 66, 3: 10}, {0: 70, 3: 62}, {0: 15, 3: 10}),
])
def test_late_round_scores_and_extra_points(step, name, points, caps, extras):
    img = image(name)
    for _ in range(SEAT_OUT + 1):               # players who are out stay unread
        _, adv, st = step(img)
    assert (st.points, st.caps, st.extras) == (points, caps, extras)
    assert (adv.action == "wait") == (name in ("table/r_a", "table/bust"))  # stood or busted: nothing to decide


@pytest.mark.parametrize("name", ["live/211401_3", "live/settle_me_stood"])
def test_no_advice_when_there_is_nothing_to_press(step, name):
    kind, adv, _ = step(image(name))
    assert kind == "table" and adv.action == "wait"


SHOPS = {
    "shop/r1_selected": ([None, ("换血", 3), ("复生", 3), ("永续支票", 3), None], 1, 6, 0),
    "shop/r2": ([("容器扩张", 3), ("虚张声势", 3), ("金块增殖", 3), ("HeartsCardPack", 1), ("SuitCardChange", 2)], 2, 9, 1),
    "shop/r6": ([("命结", 10), ("LargeCardPack", 1), ("EnhanceCardChange", 2), ("LargeCardPack", 1),
                 ("FreeCardChange", 2)], 6, 23, 4),
}


@pytest.mark.parametrize("name", SHOPS)
def test_shop_frame(step, reader, name):
    slots, rnd, gold, n_bless = SHOPS[name]
    img = image(name)
    st = read_shop(reader, img)
    assert [s and (s[1], s[2]) for s in st.slots] == [s and (NAME_TO_ID.get(s[0], s[0]), s[1]) for s in slots]
    assert (st.round, st.gold, st.refresh) == (rnd, gold, 0)
    assert n_bless in (st.n_bless, 1)  # the mouse pointer covers the counter on the round 1 and 2 shots
    kind, (act, slot, text), _ = step(img)
    assert kind == "shop" and act in ("buy", "refresh", "end") and text
    assert act != "buy" or slots[slot][1] <= gold


def test_shop_frame_with_a_network(reader, tmp_path):
    if not (ROOT / "runs" / "ppo3" / "best.pt").exists():
        pytest.skip("no trained run")
    net, label = assist.load_net("ppo3")
    act, slot, text = advise_shop(read_shop(reader, image("shop/r6")), ShopMemory(tmp_path / "m.json"), net)
    assert label == "ppo3" and act in ("buy", "refresh", "end") and text


def test_the_default_policy_loads():
    if assist.SHOP_POLICY != "strong" and not (ROOT / "runs" / assist.SHOP_POLICY / "best.pt").exists():
        pytest.skip(f"no runs/{assist.SHOP_POLICY}")
    assert assist.load_net()[1]


def test_pack_and_change_screens(step):
    kind, adv, cards = step(image("pick/pack"))
    assert kind == "pick" and cards == "9♣ J♣ 10♣" and len(adv) == 4
    step(image("pick/change_a"))
    kind, adv, seen = step(image("pick/change_a"))      # decided once two frames agree
    cards, effects = seen.split(" | ")
    assert kind == "pick" and cards == "6♦ 6♣ 8♦ J♣ 10♣ 10♠(回溯) J♦" and effects == "E3,Rank7,Delete,E1"
    assert "↓" in adv[2] or "放弃" in adv[2]


def test_one_round_from_table_to_shop(step):
    """Table, settlement, pack, change, shop in the order they appear; the deck memory fills along the way."""
    names = ("211427_11", "211460_settle", "211470_pack", "211480_change", "211490_shop")
    kinds = []
    for n in names:
        for _ in range(1 + n.endswith("change")):          # a change is decided once two frames agree
            kind, adv, _ = step(image(f"seq/{n}"))
        assert adv is not None
        kinds.append(kind)
    assert kinds == ["table", "table", "pick", "pick", "shop"]
    ranks = [a["rank"] for a in step.deck.cards]
    assert len(ranks) >= 7 and {4, 12} <= set(ranks) and step.deck.size == 10


def test_the_last_match_does_not_block_the_memory(tmp_path):
    """A match that ended in round 8 left its number, and no purchase was noticed all through the next one."""
    from wb.shopvision import ShopMemory, ShopState
    state = lambda rnd, n, slots, gold=9: ShopState(round=rnd, n_bless=n, slots=[("blessing", b, 3) for b in slots], gold=gold)
    mem = ShopMemory(tmp_path / "m.json")
    mem.owned, mem.last_count, mem.last_round, mem.suits = ["R1", "R2"], 2, 8, {"R76": 0}
    mem.set_owned([], True)                                  # my own page in round 1
    assert (mem.last_round, mem.suits) == (0, {})
    mem.update(state(1, 0, ["R71", "R5"])), mem.set_suit("R71", 1)
    mem.update(state(1, 1, ["R5"])), mem.update(state(1, 2, []))
    assert mem.owned == ["R71", "R5"]
    mem.last_round = 8                                       # only the number is wrong: the blessings stay
    for _ in range(4):
        mem.update(state(2, 2, ["R77", "R9"]))
    assert mem.last_round == 2 and mem.owned == ["R71", "R5"]
    mem.update(state(2, 3, ["R9"]))
    assert mem.owned == ["R71", "R5", "R77"]
    mem.set_suit(None, 3)                                    # its name was not up yet
    mem.set_owned(["R71", "R5", "R77", "R76"], True)
    assert mem.suits == {"R71": 1, "R76": 3}


def test_the_picture_on_a_taller_screen():
    assert assist.picture(0, 0, 2560, 1440) == (0, 0, 2560, 1440)
    assert assist.picture(0, 0, 2560, 1600) == (0, 80, 2560, 1440)
    assert assist.picture(10, 5, 3440, 1440) == (450, 5, 2560, 1440)
    assert assist.picture(0, 0, 1366, 768) == (0, 0, 1366, 768)
