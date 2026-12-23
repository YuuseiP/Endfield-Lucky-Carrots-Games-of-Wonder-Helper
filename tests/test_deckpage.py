"""The player page and the change screen, on frames of a real match (2026-12-22)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import assist  # noqa: E402
from wb import deckpage  # noqa: E402
from wb.deck import DeckMemory  # noqa: E402
from wb.vision import Reader  # noqa: E402

DIR = ROOT / "captures" / "deckview"
PET = ROOT / "captures" / "pet"
pytestmark = pytest.mark.skipif(not DIR.exists(), reason="no captures/deckview")
MINE = "2♠ 8♠ 10♠ 7♦ 10♦ A♣ K♣ 6♥ 8♥ 9♥"


def load(p):
    from PIL import Image
    img = cv2.cvtColor(np.array(Image.open(p).convert("RGB")), cv2.COLOR_RGB2BGR)
    return cv2.resize(img, (2560, 1440), interpolation=cv2.INTER_CUBIC)


@pytest.fixture(scope="module")
def reader():
    return Reader()


@pytest.mark.parametrize("name", ["self_r1.webp", "mine.jpg"])
def test_my_deck(reader, name):
    img = load(DIR / name)
    assert deckpage.is_open(img) and deckpage.is_mine(img) and deckpage.shows_deck(img)
    assert " ".join(map(str, deckpage.read(reader, img))) == MINE


def test_opponent_page(reader):
    img = load(DIR / "other_drawn.jpg")
    assert deckpage.is_open(img) and not deckpage.is_mine(img)
    assert [(c.rank, c.suit) for c in deckpage.read(reader, img)] == [
        (4, 0), (9, 0), (1, 0), (2, 3), (3, 3), (1, 3), (12, 2), (2, 1), (3, 1), (7, 1)]
    assert deckpage.read(reader, load(DIR / "other_tooltip.jpg")) is None  # a tooltip covers a row


def test_other_screens_are_not_the_page():
    frames = [p for d in ("seq", "live", "pet") for p in sorted((ROOT / "captures" / d).glob("*.[pj][np]g"))]
    assert frames and not [p.name for p in frames if deckpage.is_open(load(p))]
    assert not deckpage.is_open(load(DIR / "deal_r1.webp"))


def test_step_learns_my_deck_and_leaves_the_table_alone(reader, tmp_path):
    deck = DeckMemory(tmp_path / "d.json")
    step = assist.Step(reader, assist.Tracker(), assist.ShopMemory(tmp_path / "m.json"), None, deck)
    step.tracker.points = {"me": 12}
    assert step(load(DIR / "other_drawn.jpg"))[:2] == ("deck", None) and not deck.cards
    assert step(load(DIR / "self_r1.webp"))[1] is None and not deck.cards      # one reading is not enough
    kind, adv, _ = step(load(DIR / "self_r1.webp"))
    assert kind == "deck" and "10" in adv[3]
    assert deck.size == 10 and DeckMemory(tmp_path / "d.json").summary().startswith("10/10")
    assert step.tracker.points == {"me": 12}


def test_replace_keeps_known_enchants(tmp_path):
    from wb.cardvision import SeenCard
    deck = DeckMemory(tmp_path / "d.json")
    deck.replace([SeenCard(10, 3, True, "back", 0, 0, 1), SeenCard(10, 3, True, None, 0, 0, 1)])
    deck.replace([SeenCard(10, 3, True, "?", 0, 0, 1), SeenCard(5, 0, False, "?", 0, 0, 1)])
    assert [(a["rank"], a["ench"]) for a in deck.cards] == [(10, "back"), (5, None)]


def test_change_advice_holds_while_a_card_is_selected(reader, tmp_path):
    step = assist.Step(reader, assist.Tracker(), assist.ShopMemory(tmp_path / "m.json"), None, DeckMemory(tmp_path / "d.json"))
    step(load(PET / "change_05.jpg"))          # decided once two frames agree
    got = [step(load(PET / f"change_{i}.jpg"))[1] for i in ("05", "06", "07")]
    assert got[0] == got[1] == got[2] and "10♦" in got[0][3]


@pytest.mark.parametrize("name, cards, total", [
    ("eleven", "3♠ 4♠ 5♠ 8♠ 9♠ J♠ K♠ 9♦ A♦ 6♣ 6♥", 11),
    ("thrown", "7♠(黄金) 2♠(弃) 8♣(多彩) 2♥ 4♥ A♥(多彩) 7♥(黄金) 2♥(回溯) 7♥(回溯) 7♥(回溯) 3♥(王国) 5♥(王国) 9♥(王国)", 13),
    ("thrown2", "2♠(多彩) 5♥ 5♥ 2♥(多彩) 7♥(多彩) 4♥(黄金) 7♥(黄金) A♥(回溯) 2♥(回溯) 6♥(回溯) 6♥(回溯) 6♥(回溯) 5♥(王国)", 15)])
def test_the_decks_that_cost_a_match(reader, tmp_path, name, cards, total):
    """Against people it did not know these decks, stood on 40 and lost to 50: 11 was read as 111, a card thrown away is
    nearly black, and a row shows no more than twelve cards."""
    img = load(ROOT / "captures" / "deck" / f"{name}.jpg")
    got, n = deckpage.read_all(reader, img)
    assert (" ".join(map(str, got)), n) == (cards, total)
    assert (deckpage.read(reader, img) is None) == (len(got) != total)
    from wb.advisor import Tracker
    from wb.shopvision import ShopMemory
    step = assist.Step(reader, Tracker(), ShopMemory(tmp_path / "m.json"), None, DeckMemory(tmp_path / "d.json"))
    step.seat = 2
    step(img), step(img)
    assert " ".join(map(str, step.players[2]["deck"])) == cards and step.page[3]
