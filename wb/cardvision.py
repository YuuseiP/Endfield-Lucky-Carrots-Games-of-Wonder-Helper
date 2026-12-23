"""Read playing cards (rank, suit, enchant) from the table hand, pack picks and the card-change view."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import glyphs as G
from .cards import CLUB, DIAMOND, HEART, SPADE

TPL_SIZE = 32
ASSETS = Path(__file__).parent / "assets"
RANK_OF = {"A": 1, "J": 11, "Q": 12, "K": 13, **{str(i): i for i in range(2, 11)}}
SUIT_ID = {"spade": SPADE, "heart": HEART, "club": CLUB, "diamond": DIAMOND}
SUIT_CHAR = {SPADE: "♠", HEART: "♥", CLUB: "♣", DIAMOND: "♦"}
RANK_CHAR = {1: "A", 11: "J", 12: "Q", 13: "K"}

# regions (x0, y0, x1, y1) as fractions of a 16:9 frame
ROI_HAND = (0.30, 0.66, 0.70, 0.88)
ROI_PACK = (0.20, 0.30, 0.80, 0.72)
ROI_CHANGE = (0.43, 0.27, 0.93, 0.70)


@dataclass
class SeenCard:
    rank: int
    suit: int | None      # None: symbol covered; red tells hearts/diamonds apart from spades/clubs
    red: bool
    ench: str | None      # None plain, "back" (gray 回溯 face), "other" (some other enchant face); on a deck page also
    #                       "gold", "color", "king", "?" (drawn this round, face dimmed) and "gone" (thrown away this round)
    x: int
    y: int
    h: int

    def __str__(self):
        r = RANK_CHAR.get(self.rank, str(self.rank))
        s = SUIT_CHAR[self.suit] if self.suit is not None else ("红" if self.red else "黑")
        e = {"back": "(回溯)", "other": "(附术)", "gold": "(黄金)", "color": "(多彩)", "king": "(王国)", "gone": "(弃)"}.get(self.ench, "")
        return f"{r}{s}{e}"


def parse_rank(t: str) -> int | None:
    t = t.upper().replace("O", "0").replace("I", "1").replace("L", "1")
    t = re.sub(r"[^0-9AJQK]", "", t)
    if not t:
        return None
    if re.fullmatch(r"1\d", t) or t.endswith("10"):
        return 10  # "10", or "18"/"C10" when a badge or neighbour bleeds into the glyph
    if len(t) == 1 and t in RANK_OF:
        return RANK_OF[t]
    if t[-1] in "AJQK":
        return RANK_OF[t[-1]]
    return None


def _ink(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    red = ((hsv[..., 1] > 90) & (hsv[..., 2] > 120) & ((hsv[..., 0] > 150) | (hsv[..., 0] < 8)))
    black = (hsv[..., 2] < 90) & (hsv[..., 1] < 80)
    return red, black


def rank_color(img, x, y, h) -> bool:
    """True if the rank glyph is red/pink (hearts, diamonds)."""
    c = img[y:y + h, x:x + int(0.9 * h)]
    red, black = _ink(c)
    return int(red.sum()) > int(black.sum())


def _background(img, x, y, h) -> str | None:
    """Card face colour beside the rank glyph: white = plain, gray = 回溯, other = some enchant."""
    c = img[y + int(0.1 * h):y + int(0.9 * h), x + int(1.1 * h):x + int(1.5 * h)]
    if c.size == 0:
        return None
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    v = np.median(hsv[:, 2]); s = np.median(hsv[:, 1])
    if v > 225 and s < 30:
        return None
    if s < 30 and 150 < v <= 225:
        return "back"
    return "other"


def is_card_glyph(img, x, y, h) -> bool:
    """Rank glyphs sit on a light card face; the deck-pile counters are light text on a dark pile."""
    c = img[y:y + h, x + int(1.05 * h):x + int(1.5 * h)]
    if c.size == 0:
        return False
    return float(np.median(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY))) > 150


def suit_blob(img, x, y, h, red: bool):
    """Binary mask (TPL_SIZE square) of the small suit symbol printed under the rank glyph."""
    H, W = img.shape[:2]
    x0, y0 = max(0, x - int(0.3 * h)), min(H, y + int(0.95 * h))
    x1, y1 = min(W, x + int(1.2 * h)), min(H, y + int(2.4 * h))
    c = img[y0:y1, x0:x1]
    if c.size == 0:
        return None
    rm, bm = _ink(c)
    m = (rm if red else bm).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    want = np.array([x + 0.4 * h - x0, y + 1.5 * h - y0])
    keep = []
    for i in range(1, n):
        a = stats[i, cv2.CC_STAT_AREA]
        if a < 0.01 * h * h or a > 1.6 * h * h:
            continue
        if stats[i, cv2.CC_STAT_LEFT] == 0 and x0 > 0:
            continue  # table / screen background beside the card, not the printed symbol
        if np.linalg.norm(cent[i] - want) > 0.7 * h:
            continue  # the large centre artwork
        keep.append(i)
    if not keep:
        return None
    sel = np.isin(lab, keep)
    ys, xs = np.nonzero(sel)
    if sel.sum() < 0.12 * h * h:
        return None
    blob = sel[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8) * 255  # symbols can be several pieces
    return cv2.resize(blob, (TPL_SIZE, TPL_SIZE), interpolation=cv2.INTER_AREA)


_TPL = None


def _templates():
    global _TPL
    if _TPL is None:
        _TPL = {}
        for name in SUIT_ID:
            p = ASSETS / f"suit_{name}.png"
            if p.exists():
                _TPL[name] = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 127
    return _TPL


def classify_suit(blob, red: bool) -> int | None:
    if blob is None:
        return None
    m = blob > 127
    cands = ("heart", "diamond") if red else ("spade", "club")
    best, bs = None, -1.0
    for name in cands:
        t = _templates().get(name)
        if t is None:
            continue
        iou = (m & t).sum() / max(1, (m | t).sum())
        if iou > bs:
            best, bs = name, iou
    return SUIT_ID[best] if best and bs > 0.45 else None


def read_cards(reader, img, roi, min_h=0.03) -> list[SeenCard]:
    """Detect rank glyphs in roi with OCR detection, then classify colour, suit and face."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = int(roi[0] * W), int(roi[1] * H), int(roi[2] * W), int(roi[3] * H)
    res, _ = reader.ocr(img[y0:y1, x0:x1])
    out = []
    for box, text, score in res or []:
        xs = [p[0] + x0 for p in box]; ys = [p[1] + y0 for p in box]
        x, y, h = int(min(xs)), int(min(ys)), int(max(ys) - min(ys))
        if h < min_h * H:
            continue
        rank = parse_rank(text)
        if rank is None:
            continue
        if text.upper().startswith("C") and rank == 10:  # glyph merged with a neighbour's edge: realign on the "10"
            x = int(max(xs)) - int(0.75 * h)
        if not is_card_glyph(img, x, y, h):
            continue
        red = rank_color(img, x, y, h)
        suit = classify_suit(suit_blob(img, x, y, h, red), red)
        out.append(SeenCard(rank, suit, red, _background(img, x, y, h), x, y, h))
    out.sort(key=lambda c: (round(c.y / (2 * c.h)), c.x))
    return out


def adds_up(ranks, points) -> bool:
    low = sum(min(10, r) for r in ranks)
    return any(low + 10 * k == points for k in range(ranks.count(1) + 1))


def _row(reader, pic, counts, points):
    """([(n, i, rank)], (adds up to points, n)) for the most likely number of cards in `counts`."""
    places = {G.hand_place(n, i): None for n in counts for i in range(n)}
    places = dict(zip(places, reader.glyphs.strips([G.strip(pic, G.rank_box(*p)) for p in places])))
    best, how = [], (False, 0)
    for n in counts:
        cards = [places[G.hand_place(n, i)] for i in range(n)]
        ranks = [G.rank(text) for text, _, _ in cards]
        if None in ranks or min(sure for _, sure, _ in cards) < 0.5:
            continue
        now = (points is not None and adds_up(ranks, points), n)      # one card alone lies where the middle one of three does
        if now > how:
            how, best = now, [(n, i, r) for i, r in enumerate(ranks)]
    return best, how


def read_hand(reader, img, points: int | None = None, cap: int | None = None) -> list[SeenCard]:
    """My cards on the table, left to right. Their places depend only on how many there are, so every number of cards is
    tried and the one whose places all hold a card wins, the one that is worth `points` first."""
    pic, k = G.small(img), img.shape[0] / G.H
    best, how = _row(reader, pic, range(1, G.ROW_CARDS + 1), points)
    if not how[0] and (points or 0) > 15:
        more, better = _row(reader, pic, range(G.ROW_CARDS + 1, G.HAND_CARDS + 1), points)
        if more:                                   # nine ranks in their places are no accident, even if the points lag behind
            best, how = more, better
    if not how[0] and (points or 0) > 0:           # a second row, 歌利亚, or cards on their way
        seen = read_cards(reader, img, ROI_HAND)
        if len(seen) > len(best):
            return seen
    out = []
    for n, i, r in best:
        x, y, h = (int(round(v * k)) for v in G.hand_place(n, i))
        red = rank_color(img, x, y, h)
        out.append(SeenCard(r, classify_suit(suit_blob(img, x, y, h, red), red), red, _background(img, x, y, h), x, y, h))
    return out


# ---------------------------------------------------------------- pick screens
CHANGE_SLOTS = [(0.4465, 0.290, 0.070), (0.5715, 0.290, 0.070), (0.6965, 0.290, 0.070), (0.8215, 0.290, 0.070),
                (0.505, 0.438, 0.078), (0.630, 0.438, 0.078), (0.756, 0.438, 0.078)]  # glyph top-left x, y, height
SUIT_COUNT_X = (0.839, 0.867, 0.896, 0.924)  # 「当前牌库数量」 ♠ ♥ ♣ ♦ digits
SUIT_COUNT_Y = 0.790
EFFECT_OF = {"附术·回溯": "E3", "附术·多彩": "E1", "附术·黄金": "E2", "附术·王国": "E4", "变为7点": "Rank7",
             "变为A": "Ace", "删除": "Delete", "变为黑桃": "S0", "变为红桃": "S1", "变为梅花": "S2", "变为方片": "S3"}


def read_change(reader, img) -> list[SeenCard]:
    """The 7 random deck cards of a change item. Fixed layout, so glyphs OCR detection misses are read in place."""
    H, W = img.shape[:2]
    cards = read_cards(reader, img, ROI_CHANGE)
    for sx, sy, sh in CHANGE_SLOTS:
        x, y, h = int(sx * W), int(sy * H), int(sh * H)
        if any(abs(c.x - x) < 0.5 * h and abs(c.y - y) < 0.5 * h for c in cards):
            continue
        if not is_card_glyph(img, x, y, h):
            continue
        res, _ = reader.ocr(img[y:y + h, x:x + int(0.95 * h)], use_det=False, use_cls=False)
        rank = parse_rank("".join(r[0] for r in res or [] if r and r[1] > 0.3))
        if rank is None:
            continue
        red = rank_color(img, x, y, h)
        cards.append(SeenCard(rank, classify_suit(suit_blob(img, x, y, h, red), red), red, _background(img, x, y, h),
                              x, y, h))
    # one card per slot: a glyph merged with its neighbour gives an oversized box next to the real one
    by_slot: dict[int, SeenCard] = {}
    for c in cards:
        d = [((c.x - sx * W) ** 2 + (c.y - sy * H) ** 2, i) for i, (sx, sy, sh) in enumerate(CHANGE_SLOTS)]
        i = min(d)[1]
        sh = CHANGE_SLOTS[i][2] * H
        if i not in by_slot or abs(c.h - sh) < abs(by_slot[i].h - sh):
            by_slot[i] = c
    return [by_slot[i] for i in sorted(by_slot)]


def read_effects(reader, img) -> list[tuple[str, int]]:
    """Option buttons on the left of the change view: [(effect code, y pixel)]."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = 0, int(0.22 * H), int(0.21 * W), int(0.53 * H)
    res, _ = reader.ocr(img[y0:y1, x0:x1])
    out = []
    for box, text, score in res or []:
        t = text.replace(" ", "").replace("・", "·").replace(".", "·")
        for name, code in EFFECT_OF.items():
            if name.replace("·", "") == t.replace("·", ""):
                out.append((code, int(y0 + sum(p[1] for p in box) / 4)))
    return out


def card_region(c: SeenCard):
    """Whole card face around a rank glyph (for change detection between frames)."""
    return (c.x - int(0.2 * c.h), c.y - int(0.15 * c.h), c.x + int(2.0 * c.h), c.y + int(2.8 * c.h))
