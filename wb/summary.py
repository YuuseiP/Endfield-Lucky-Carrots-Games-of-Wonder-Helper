"""The table shown after every round (「N轮点数小结」): points, carrot points and gold of all players, best first."""
from __future__ import annotations

import re

import cv2

from .deckpage import name_id
from .vision import crop

ROW_Y = (0.361, 0.480, 0.600, 0.719)   # the big number at the left of each row


def _first(text: str, pattern: str) -> int | None:
    m = re.search(pattern, text)
    return int(m.group(1)) if m else None


def read_summary(reader, img) -> dict | None:
    """{"round": n, "rows": [{"id", "me", "out", "points", "hp", "gold"}]}, or None until the gold column is there.
    Players are told apart by a hash of the name, so that no names are stored."""
    H, W = img.shape[:2]
    head = re.search(r"(\d+)\s*轮", reader.text(crop(img, (0.115, 0.228, 0.150, 0.046), 1.5)))
    if not head:
        return None
    rows = []
    for y in ROW_Y:
        who = name_id(reader.text(crop(img, (0.213, y - 0.023, 0.084, 0.032), 2.5)))
        if not who:
            continue
        hp = _first(reader.text(crop(img, (0.274, y + 0.016, 0.040, 0.030), 2.0)), r"(\d{1,2})\s*/")
        last = reader.text(crop(img, (0.930, y, 0.085, 0.044), 2.0))
        zero = lambda s: s.replace("o", "0").replace("O", "0")
        near = zero(reader.text(crop(img, (0.930, y, 0.034, 0.040), 3.0)))
        gold = re.search(r"\+\s*(\d+)", zero(last)) or re.search(r"\+?\s*(\d+)", near)
        out = "汰" in last or "淘" in last      # shown in place of the gold
        if gold is None and not out:
            return None
        mark = cv2.cvtColor(img[int((y - 0.034) * H):int((y - 0.012) * H), int(0.158 * W):int(0.171 * W)], cv2.COLOR_BGR2HSV)
        me = float(((mark[..., 0] > 20) & (mark[..., 0] < 34) & (mark[..., 1] > 180) & (mark[..., 2] > 180)).mean()) > 0.15
        rows.append({"id": who, "me": me, "out": out,
                     "points": _first(reader.text(crop(img, (0.0585, y, 0.046, 0.050), 1.5)), r"(\d+)"),
                     "hp": hp if hp is None or hp <= 10 else None, "gold": None if out else int(gold.group(1))})
    return {"round": int(head.group(1)), "rows": rows} if rows else None


RESULT_SIGNS = (("巫数", (0.222, 0.185, 0.075, 0.046)), ("前往", (0.722, 0.890, 0.066, 0.042)), ("来", (0.905, 0.890, 0.072, 0.042)))


def read_result(reader, img) -> int | None:
    """My place from the page 「终局结算」 that ends a match (0 when the page is there but the number is not readable)."""
    signs = sum(any(c in reader.text(crop(img, box, 1.0)) for c in chars) for chars, box in RESULT_SIGNS)
    if signs < 2:        # each of these large words is misread now and then
        return None
    digits = [c for c in reader.text(crop(img, (0.222, 0.325, 0.060, 0.075), 1.0)) if c in "1234"]
    return int(digits[0]) if digits else 0
