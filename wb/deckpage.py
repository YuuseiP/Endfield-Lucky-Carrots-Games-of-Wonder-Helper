"""The player page: a click on the round icon beside anybody's carrots shows that player's 巫术祝福, 手牌 and 牌库.

Everything on it is public in the game, for all four players; only my own page has the yellow marker beside the name.
The layout is fixed, so each place is read directly."""
from __future__ import annotations

import hashlib
import re

import cv2
import numpy as np

from .cardvision import SeenCard
from .engine import BLESSINGS
from .shopvision import match_name
from . import glyphs as G
from .vision import SURE, crop

ROW_SUITS = (0, 3, 2, 1)                       # ♠ ♦ ♣ ♥ from top to bottom
X0, DX, Y0, DY = 0.4035, 0.0415, 0.3570, 0.1014   # top-left of the first card's rank, step between cards and rows
GLYPH_W, GLYPH_H = 0.0195, 0.0345
MAX_IN_ROW = 12
TOTAL = (0.9115, 0.3325, 0.020, 0.026)          # 「总计」
TOTAL_LEFT = (0.7800, 0.3325, 0.020, 0.026)     # the same with temporary cards in the deck
PANEL = ((0.030, 0.450), (0.275, 0.600), (0.030, 0.800), (0.275, 0.800))  # points of the cyan panel on the left


def _median(img, x, y, w, h):
    H, W = img.shape[:2]
    c = img[int(y * H):int((y + h) * H), int(x * W):int((x + w) * W)]
    return np.median(cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3), axis=0)


def is_open(img) -> bool:
    for x, y in PANEL:
        h, s, v = _median(img, x - 0.004, y - 0.004, 0.008, 0.008)
        if not (90 <= h <= 105 and s > 170 and v > 140):
            return False
    return True


def is_mine(img) -> bool:
    H, W = img.shape[:2]
    b, g, r = img[int(0.250 * H):int(0.254 * H), int(0.131 * W):int(0.142 * W)].reshape(-1, 3).mean(0)
    return bool(g - b > 40 and r - b > 40)


TABS = {"bless": 0.622, "hand": 0.740, "deck": 0.860}   # a strip in the upper part of each tab
BLESS_X, LIST = 0.452, (0.3500, 0.7560)                  # the names; top and bottom of the list, which scrolls


def tab(img) -> str | None:
    """The selected (white) one of the three tabs."""
    return next((name for name, x in TABS.items() if _median(img, x, 0.232, 0.030, 0.004)[2] > 220), None)


def shows_deck(img) -> bool:
    return tab(img) == "deck"


def name_id(text: str) -> str | None:
    """A hash of the number behind a player's name (the name itself for the game's AI, which has no number), so that no
    names are stored."""
    m = re.search(r"\d{4}", text)
    name = m.group(0) if m else "".join(re.findall(r"[\u4e00-\u9fff]", text))
    return hashlib.sha1(name.encode()).hexdigest()[:6] if len(name) >= 2 else None


def player(reader, img) -> str | None:
    return name_id(reader.text(crop(img, (0.182, 0.258, 0.080, 0.034), 2.0)))


def _count(reader, img) -> tuple[int, int] | None:
    """(main, extra) blessings as the labels above the list say: 「常规祝福 4/4」, and 「附加祝福 2」 to the right of it if there are any."""
    right = reader.text(crop(img, (0.923, 0.332, 0.030, 0.028), 3.0))
    m = re.search(r"(\d)\s*/\s*4", right)
    if m:
        return int(m.group(1)), 0
    left = re.search(r"(\d)\s*/\s*4", reader.text(crop(img, (0.784, 0.332, 0.030, 0.028), 3.0)))
    extra = re.search(r"\d", right)
    return (int(left.group(1)), int(extra.group())) if left and extra else None


def _rows(img) -> list[tuple[float, float]]:
    """Top and bottom of the blessings in view. Their heights differ with the length of the text; empty places are darker."""
    H, W = img.shape[:2]
    grey = np.median(cv2.cvtColor(img[int(LIST[0] * H):int(LIST[1] * H), int(0.910 * W):int(0.926 * W)], cv2.COLOR_BGR2GRAY), axis=1)
    on = np.concatenate(([0], ((grey > 46) & (grey < 90)).astype(int), [0]))
    return [(LIST[0] + a / H, LIST[0] + b / H) for a, b in zip(np.where(np.diff(on) == 1)[0], np.where(np.diff(on) == -1)[0]) if (b - a) / H > 0.044]


def _name(reader, img, y) -> str | None:
    texts = []
    for scale in (2.0, 1.0, 1.5):      # a rare character is read at one size and not at another
        texts.append(reader.text(crop(img, (BLESS_X, y, 0.124, 0.034), scale)))
        hit = match_name(texts[-1])
        if hit and hit[0] == "blessing":
            return hit[1]
    for t in texts:                    # 簇拥 as 筋拥電: one character that no other blessing has
        for c in t:
            who = [b for b, name in BLESSINGS.items() if c in name]
            if len(who) == 1 and "\u4e00" <= c <= "\u9fff":
                return who[0]
    reader.unread = texts              # shown by scripts/assist.py -v
    return None


def blessings_in_view(reader, img) -> tuple[tuple[int, int], list[str]] | None:
    """((main, extra) in all, codes of those that can be seen now). None if a count or a name could not be read."""
    count = _count(reader, img)
    if count is None:
        return None
    out, rows = [], _rows(img) if sum(count) else []
    for k, (top, bottom) in enumerate(rows):
        if k == 0 and len(rows) > 1 and bottom - top < 0.090:
            continue                   # scrolled down: the upper part of this one is cut off
        code = _name(reader, img, top + 0.0255)
        if code is None:
            return None
        out.append(code)
    return count, out


def read_blessings(reader, img) -> list[str] | None:
    """Codes of all blessings, or None if they do not all fit on the page."""
    got = blessings_in_view(reader, img)
    return got[1] if got and len(got[1]) == sum(got[0]) else None


def _enchantment(img, x, y) -> str:
    """Which of the coloured faces. Right of the rank 黄金 is yellow, 王国 light blue and 多彩 violet, always."""
    hues = sorted(_median(img, x + dx, y + dy, 0.006, 0.010)[0] for dx, dy in ((0.024, 0.004), (0.028, 0.020), (0.022, 0.030)))
    return next((e for e, lo, hi in (("gold", 14, 30), ("king", 94, 107), ("color", 122, 160)) if lo <= hues[1] <= hi), "other")


def _total(reader, pic) -> int | None:
    """How many cards the page counts, temporary ones included: 「总计 26」, moved to the left when 「临时牌 11」 follows it."""
    first, second = (G.number(t) for t in reader.glyphs.read(pic, [TOTAL_LEFT, TOTAL], SURE))
    return first if first is not None and second is not None and first >= second else second


def read_all(reader, img) -> tuple[list[SeenCard], int] | None:
    """(the cards in view, how many the page counts). A row shows twelve and has to be moved sideways for more.
    None while a rank cannot be read. Cards already drawn this round are dimmed; their enchantment cannot be told, so it
    is "?". Cards thrown away this round are dark red, "gone"."""
    pic, scale = G.small(img), img.shape[0] / G.H
    found, boxes = [], []
    for row, suit in enumerate(ROW_SUITS):
        for k in range(MAX_IN_ROW):
            x, y = X0 + DX * k, Y0 + DY * row
            _, s, v = _median(pic, x + 0.022, y + 0.005, 0.010, 0.020)
            gone = False
            if v < 100:
                _, red, light = _median(pic, x + 0.012, y + 0.060, 0.010, 0.020)
                gone = red > 150 and 55 < light < 140
                if not gone:
                    break
            dim = 140 <= v <= 165
            ench = "gone" if gone else "?" if dim else None if v > 225 and s < 30 else "back" if s < 30 else _enchantment(pic, x, y)
            found.append((x, y, suit, ench))
            boxes.append((x + GLYPH_W / 2, y + GLYPH_H / 2, GLYPH_W, GLYPH_H))
    out = []
    for (x, y, suit, ench), text in zip(found, reader.glyphs.read(pic, boxes, SURE)):
        rank = G.rank(text)
        if rank is None and ench != "gone":
            return None
        out.append(SeenCard(rank or 0, suit, suit in (1, 3), ench, int(x * G.W * scale), int(y * G.H * scale), int(GLYPH_H * G.H * scale)))
    total = _total(reader, pic)
    return (out, total) if out and total else None


def read(reader, img) -> list[SeenCard] | None:
    """All cards of the page, or None unless as many were read as the page counts (a tooltip can cover some)."""
    got = read_all(reader, img)
    return got[0] if got and len(got[0]) == got[1] and all(c.rank for c in got[0]) else None
