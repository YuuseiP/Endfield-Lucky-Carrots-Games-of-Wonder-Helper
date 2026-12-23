"""A desktop pet covers part of the carrot points in the shop. Frames from a real match, 2026-12-22."""
import sys
from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import assist  # noqa: E402
from wb.deck import DeckMemory  # noqa: E402
from wb.shopvision import _carrots  # noqa: E402
from wb.vision import Reader  # noqa: E402

DIR = ROOT / "captures" / "pet"


@pytest.mark.parametrize("read, real", [(None, None), (0, 0), (9, 9), (10, 10), (90, 9), (96, 9), (900, 9), (910, 9), (100, 10)])
def test_carrots_stay_in_range(read, real):
    assert _carrots(read) == real


def test_covered_carrots_and_unpriced_shelf(tmp_path):
    if not DIR.exists():
        pytest.skip("no captures/pet")
    net, _ = assist.load_net()
    step = assist.Step(Reader(), assist.Tracker(), assist.ShopMemory(tmp_path / "m.json"), net, DeckMemory(tmp_path / "d.json"))
    got = {}
    for n in (14, 15, 16, 17):
        img = cv2.resize(cv2.imread(str(DIR / f"shop_{n}.jpg")), (2560, 1440), interpolation=cv2.INTER_CUBIC)
        got[n] = step(img)
    assert all(kind == "shop" for kind, _, _ in got.values())
    assert got[15][1] is None                      # prices not dealt yet: no hint instead of "nothing to buy"
    assert all(got[n][1][0] != "end" for n in (14, 16, 17))   # 7 gold, four free places, half price: never leave
