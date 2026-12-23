"""wb/glyphs.py and wb/spread.py: numbers and cards on frames that used to be read wrong."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wb import deckpage, spread  # noqa: E402
from wb.brain import likely_deck  # noqa: E402

DIR = Path(__file__).resolve().parents[1] / "captures" / "spread"
frames = pytest.mark.skipif(not DIR.exists(), reason="no captures/spread")


def load(name):
    img = cv2.imdecode(np.fromfile(DIR / f"{name}.jpg", np.uint8), cv2.IMREAD_COLOR)
    return cv2.resize(img, (2560, 1440), interpolation=cv2.INTER_CUBIC)


@pytest.fixture(scope="module")
def reader():
    from wb.vision import Reader
    return Reader()


@frames
@pytest.mark.parametrize("name, hands", [
    ("215051_00459", {1: [7, 7, 7], 2: [11, 11, 13], 3: [2, 6, 8, 7]}),
    ("215051_00467", {1: [7, 7, 7], 2: [11, 11, 13], 3: [2, 6, 8, 7]}),     # 停牌 lies over the middle cards
    ("190144_00050", {3: [6, 9]}),                                          # 歌利亚: 16 + 19
    ("195930_00067", {3: [3, 1, 1]}),
    ("211359_00732", {2: [6, 4, 2, 4, 6, 4, 2, 5, 8, 4], 3: [4, 6]}),       # two rows
])
def test_the_cards_of_the_others(reader, name, hands):
    st = reader.read_table(load(name))
    assert {s: st.hands.get(s) for s in hands} == hands


@frames
def test_nothing_is_said_while_a_card_is_landing(reader):
    st = reader.read_table(load("201154_00065"))          # 3 10 4 4 2, and the points still say 21
    assert st.points[2] == 21 and 2 not in st.hands


@frames
def test_a_deck_of_sevens(reader):
    """The page that was not read in the match of 2026-12-22: 「都停牌了，已经稳拿第一」, and three sevens became 42."""
    cards, total = deckpage.read_all(reader, load("left_deck"))
    assert total == len(cards) == 14 and sum(c.rank == 7 for c in cards) == 12


@frames
def test_a_limit_under_a_banner_is_not_made_up(reader):
    st = reader.read_table(load("banner"))
    assert st.caps[0] == st.caps[2] == 21 and all(c == 21 for c in st.caps.values())


@frames
def test_two_rows_are_read_while_the_points_lag_behind(reader):
    st = reader.read_table(load("203231_00199"))          # 41 by the cards, 44 on the table: the seven is still on its way
    assert st.points[0] == 44 and [c.rank for c in st.hand] == [4, 1, 2, 4, 9, 1, 13, 1, 2, 7]


@frames
def test_my_cards_in_two_rows(reader):
    st = reader.read_table(load("two_rows"))
    assert [c.rank for c in st.hand] == [10, 4, 4, 3, 3, 2, 3, 3, 4, 1, 3] and st.points[0] == 50


def test_what_a_hidden_card_must_be():
    assert spread.solve([7, None, 7], 21) == [7, 7, 7]
    assert spread.solve([6, None], 35) == [6, 9]           # each ten more
    assert spread.solve([6, None], 40) is None             # nothing fits
    assert spread.solve([1, None], 13) == [1, 2]
    assert spread.solve([None, None, 7], 21) is None


def test_a_deck_nobody_looked_at():
    seven, face = likely_deck(["R56", "R54"], 15), likely_deck(["R46", "R41", "R31"], 10)
    assert len(seven) == 15 and sum(c[0] == 7 for c in seven) == 12
    assert len(face) == 10 and sum(c[0] > 10 for c in face) == 8
    assert likely_deck(["R31", "R36"], 12) == []
