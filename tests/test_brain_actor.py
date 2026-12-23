"""wb/brain.py with the learned player: it decides alone in the shop, the search only decides about drawing."""
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wb import native  # noqa: E402
from wb.brain import Brain  # noqa: E402
from wb.cardvision import SeenCard  # noqa: E402
from wb.deck import DeckMemory  # noqa: E402
from wb.shopvision import ShopState  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SHELF = [("blessing", "R92", 3, True), ("blessing", "R36", 3, True), ("blessing", "R44", 3, True),
         ("item", "LargeCardPack", 1, False), ("item", "FreeCardChange", 2, False)]


def seen(rank, suit=0, ench=None):
    return SeenCard(rank, suit, suit in (1, 3), ench, 0, 0, 0)


@pytest.fixture(scope="module")
def brain():
    if not all((ROOT / "runs" / p).exists() for p in ("actor4/actor.npz", "value9/value.npz", "value5/value.npz")):
        pytest.skip("no weights")
    b = Brain(threads=4, table_ms=1000, shop_ms=1000, sims=8000)
    b.at_table = b.in_shop = b.at_pick = native.spec("search:actor4,all=0,draw=8000,value=value9,threads=4,chase=75,loop=1,ms=1000")
    return b


@pytest.fixture
def deck(tmp_path):
    d = DeckMemory(tmp_path / "deck.json")
    d.replace([seen(r, s) for r, s in ((2, 0), (3, 1), (5, 2), (6, 3), (7, 0), (9, 1), (10, 2), (11, 3), (12, 0), (1, 1))])
    return d


def test_shop_is_not_simulated(brain, deck):
    """An answer at once, without chances, and the same one again."""
    people = {s: {"bless": ["R91"], "deck": [seen(r, r % 4) for r in range(1, 11)]} for s in (1, 2, 3)}
    shelf = ShopState(2, 9, 0, 25, 0, 8, 1, 10, list(SHELF))
    t0 = time.perf_counter()
    got = [brain.shop(shelf, ["R91"], deck, people)[:2] for _ in range(5)]
    assert time.perf_counter() - t0 < 0.5
    assert got[0][0] == "buy" and got == got[:1] * 5 and max(brain.values) == -1


def test_shop_without_pages_or_deck(brain, tmp_path):
    """Nothing known of the others and of my deck: filled in with usual ones, so a first blessing is still bought."""
    empty = DeckMemory(tmp_path / "none.json")
    for people in (None, {}, {1: {"bless": ["R36"]}, 2: {"deck": [seen(5), seen(9)]}}):
        act, slot, _ = brain.shop(ShopState(1, 6, 0, 21, 0, 10, 1, 10, list(SHELF)), [], empty, people)
        assert act == "buy" and slot in (0, 1, 2)
    assert brain.shop(ShopState(slots=[None] * 5), [], empty)[0] in ("refresh", "end")
