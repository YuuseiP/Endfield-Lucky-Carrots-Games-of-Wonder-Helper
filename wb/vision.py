"""Screen reading for the Witch Brawl table.

Coordinates are normalized to the game client area (16:9). Calibrated from 1080p gameplay footage;
re-check with captures from the live client (scripts/calibrate.py).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

import cv2
import numpy as np

# (cx, cy, w, h) normalized; seat 0 = me (bottom), 1 = left, 2 = top, 3 = right (clockwise)
POINT_BOX = {0: (0.500, 0.600, 0.050, 0.036), 1: (0.406, 0.469, 0.050, 0.036),
             2: (0.501, 0.323, 0.050, 0.036), 3: (0.595, 0.469, 0.050, 0.036)}
CAP_BOX = {0: (0.500, 0.649, 0.090, 0.030), 1: (0.406, 0.518, 0.090, 0.030),
           2: (0.501, 0.372, 0.090, 0.030), 3: (0.595, 0.518, 0.090, 0.030)}
# only the digits of 「点数上限25」, with the gap between two digits in the middle
CAP_DIGITS = {0: (0.5324, 0.648, 0.040, 0.0285), 1: (0.4363, 0.517, 0.040, 0.0270),
              2: (0.5290, 0.3705, 0.038, 0.0270), 3: (0.6258, 0.517, 0.040, 0.0270)}
# the "+15" tag at the upper right corner of a score: extra points so far, shown for every seat
EXTRA_BOX = {0: (0.530, 0.567, 0.040, 0.030), 1: (0.436, 0.440, 0.040, 0.030),
             2: (0.530, 0.304, 0.040, 0.030), 3: (0.6255, 0.442, 0.040, 0.030)}
BUST_PROB_BOX = (0.916, 0.864, 0.045, 0.032)
STATUS_BOX = {0: (0.505, 0.764, 0.110, 0.035), 1: (0.310, 0.477, 0.070, 0.030), 2: (0.514, 0.231, 0.070, 0.030), 3: (0.713, 0.477, 0.070, 0.030)}
TURN_BOX = (0.152, 0.045, 0.080, 0.030)
GOLD_BOX = (0.932, 0.039, 0.040, 0.030)
DRAW_BUTTON = (0.86, 0.945)
STAND_BUTTON = (0.11, 0.945)
SETTLE_BANNER = (0.512, 0.472, 0.110, 0.045)  # 「结算阶段」 banner across the table
PILE_BOX = (0.727, 0.836, 0.030, 0.045)  # remaining cards on my draw pile
SUMMARY_TITLE = (0.113, 0.228, 0.20, 0.05)
# the ten carrots of every seat: centres of the first and the last one along the edge of the table
HP_BAR = {0: ((0.4475, 0.908), (0.6013, 0.908)), 1: ((0.2350, 0.398), (0.2131, 0.570)),
          2: ((0.4613, 0.142), (0.5713, 0.142)), 3: ((0.7581, 0.348), (0.7794, 0.512))}


SURE = 0.6      # a number the network is less sure of is not used; the next frame comes in a moment


@dataclass
class TableState:
    points: dict = field(default_factory=dict)
    caps: dict = field(default_factory=dict)
    extras: dict = field(default_factory=dict)
    stood: dict = field(default_factory=dict)
    hp: dict = field(default_factory=dict)      # carrots left; seats that are out read 0
    bust_prob: float | None = None
    turn_text: str = ""
    gold: int | None = None
    screen: str = "unknown"  # table | summary | settle | unknown
    round: int | None = None
    pile: int | None = None   # cards left in my draw pile
    hand: list = field(default_factory=list)  # my hand cards (cardvision.SeenCard)
    hands: dict = field(default_factory=dict)   # seat -> ranks of another player's cards (spread.read_spread)


def crop(img: np.ndarray, box, scale: float = 3.0) -> np.ndarray:
    h, w = img.shape[:2]
    cx, cy, bw, bh = box
    x0, x1 = int((cx - bw / 2) * w), int((cx + bw / 2) * w)
    y0, y1 = int((cy - bh / 2) * h), int((cy + bh / 2) * h)
    c = img[max(0, y0):y1, max(0, x0):x1]
    return cv2.resize(c, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def read_hp(img: np.ndarray) -> dict[int, int]:
    """Carrots left at every seat: position of the last lit (orange) one. A character's arm may hide the first few."""
    h, w = img.shape[:2]
    r = 0.0045 * w
    out = {}
    for seat, ((x0, y0), (x1, y1)) in HP_BAR.items():
        n = 0
        for k in range(10):
            x, y = (x0 + (x1 - x0) * k / 9) * w, (y0 + (y1 - y0) * k / 9) * h
            c = img[int(y - r):int(y + r), int(x - r):int(x + r)].reshape(-1, 3).astype(int)
            if ((c[:, 2] > 150) & (c[:, 2] - c[:, 0] > 90)).mean() > 0.25:
                n = k + 1
        out[seat] = n
    return out


def round_number(text: str) -> int | None:
    """The round from a label such as 7轮第2回合. The slanted 7 of this font is read as a slash nearly every time."""
    m = re.search(r"([\d/]+)\s*轮", text)
    return int(m.group(1).replace("/", "7")) if m else None


class Reader:
    def __init__(self, use_cuda: bool = False, threads: int = 4):
        from rapidocr_onnxruntime import RapidOCR
        from rapidocr_onnxruntime.utils import infer_engine

        from .glyphs import Glyphs, options
        infer_engine.SessionOptions = options           # it has no setting for this
        kw = {"det_use_cuda": use_cuda, "rec_use_cuda": use_cuda, "cls_use_cuda": use_cuda} if use_cuda else {}
        # One thread per core makes these tiny networks wait for each other whenever the PC is busy: 2.2 s a frame against
        # 0.7 s with four threads. DirectML was no faster (0.7 to 0.9 s) and would share the GPU with the game.
        self.engine = RapidOCR(intra_op_num_threads=threads, **kw)
        self.known = {}      # picture -> what it says; most of the screen is the same in the next frame
        self.glyphs = Glyphs(threads=min(threads, 2))       # digits, ranks and suits; the general OCR is for words

    def ocr(self, img: np.ndarray, **kw):
        key = (img.shape, tuple(sorted(kw.items())), hashlib.blake2b(np.ascontiguousarray(img), digest_size=16).digest())
        if key in self.known:
            self.known[key] = self.known.pop(key)      # the oldest ones are dropped first
        else:
            self.known[key] = self.engine(img, **kw)
            if len(self.known) > 2000:
                del self.known[next(iter(self.known))]
        return self.known[key]

    def text(self, img: np.ndarray) -> str:
        """Recognition only (no detection) - crops are already tight around one text line."""
        res, _ = self.ocr(img, use_det=False, use_cls=False)
        return "".join(r[0] for r in res or [] if r and r[1] > 0.3)

    def text_det(self, img: np.ndarray) -> str:
        res, _ = self.ocr(img)
        return "".join(t for _, t, _ in res or [])

    def number(self, img: np.ndarray) -> int | None:
        """Digits only. Tries the raw crop, then padded grayscale / inverted / binarized variants."""
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        pad = lambda m: cv2.copyMakeBorder(m, 12, 12, 12, 12, cv2.BORDER_REPLICATE)
        _, otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants = [img, cv2.cvtColor(pad(g), cv2.COLOR_GRAY2BGR), cv2.cvtColor(pad(255 - g), cv2.COLOR_GRAY2BGR),
                    cv2.cvtColor(pad(otsu), cv2.COLOR_GRAY2BGR), cv2.cvtColor(pad(255 - otsu), cv2.COLOR_GRAY2BGR)]
        for v in variants:
            res, _ = self.ocr(v, use_det=False, use_cls=False)
            t = "".join(r[0] for r in res or [] if r and r[1] > 0.15)
            t = t.replace("O", "0").replace("o", "0")
            m = re.search(r"\d+", t)
            if m:
                return int(m.group())
        return None

    def small(self, img, box, scale: float = 3.0) -> int | None:
        """A number of two digits at most: points, caps, gold. The frame around it is read as a 1 now and then (21 as 211)."""
        x, y, w, h = box
        for k in (1.0, 0.75, 0.6):
            n = self.number(crop(img, (x, y, w * k, h), scale))
            if n is None or n < 100:
                return n
        return None

    def read_table(self, img: np.ndarray) -> TableState:
        st = TableState()
        title = self.text(crop(img, SUMMARY_TITLE, 1.5))
        if "小结" in title:
            st.screen = "summary"
            return st
        if "结算" in self.text(crop(img, SETTLE_BANNER, 1.5)):
            st.screen = "settle"  # round is over, nothing left to decide
            return st
        from .glyphs import number, small
        if any("上限" in self.text(crop(img, CAP_BOX[seat], 2.0)) for seat in (0, 2, 1, 3)):      # the first one is enough
            st.screen = "table"
            pic = small(img)
            read = self.glyphs.read(pic, [b[s] for b in (CAP_DIGITS, POINT_BOX, EXTRA_BOX) for s in range(4)] + [PILE_BOX], SURE)
            for seat in range(4):
                cap, points, extra = (number(read[4 * k + seat]) for k in range(3))
                if cap is None:          # not sure, or nobody there: ask the general OCR
                    m = re.search(r"上限\s*(\d+)", self.text(crop(img, CAP_BOX[seat], 2.0)))
                    cap = int(m.group(1)) if m else None
                if cap is not None and cap >= 5:
                    st.caps[seat], st.points[seat] = cap, points
                    if extra:
                        st.extras[seat] = extra
            st.pile = number(read[12])
        for seat, box in STATUS_BOX.items():
            t = self.text(crop(img, box, 2.0))
            st.stood[seat] = "停" in t or "爆" in t
        bp = self.text(crop(img, BUST_PROB_BOX, 3.0))
        m = re.search(r"(\d+)\s*%", bp)
        if m:
            st.bust_prob = int(m.group(1)) / 100
        st.turn_text = self.text(crop(img, TURN_BOX, 2.0))
        st.round = round_number(st.turn_text)
        if st.screen == "table":
            st.hp = read_hp(img)
            from .cardvision import read_hand
            from .spread import read_spread
            st.hands = read_spread(self, img, st.points, {s for s, v in st.stood.items() if v})
            st.hand = read_hand(self, img, st.points.get(0), st.caps.get(0))
        return st
