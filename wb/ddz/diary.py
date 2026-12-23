"""One line of JSON for every match: the deal, the bids, each play with its time, what was advised and why, and who won."""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from .rules import show
from .table import SEATS, small

SEAT = {0: "me", 1: "left", 2: "right"}


def settled(img):
    """None when this is not the page after a match, else whether I won: the player with my mark wears a crown."""
    pic = cv2.cvtColor(small(img), cv2.COLOR_BGR2HSV)

    def yellow(x0, y0, x1, y1):
        h, sat, v = np.moveaxis(pic[y0:y1, x0:x1], 2, 0)
        return ((h >= 22) & (h <= 34) & (sat > 120) & (v > 150)).mean()
    if yellow(300, 70, 1000, 75) < 0.95 or yellow(300, 95, 1000, 100) > 0.05:
        return None
    return any(yellow(75 + dx, 145, 135 + dx, 200) > 0.12 and yellow(268 + dx, 167, 298 + dx, 194) > 0.5 for dx in (0, 258))


class Diary:
    def __init__(self, path, mode: str):
        self.path, self.mode = Path(path), mode
        self.closed = None       # the last book written down: it stays open in the helper until the next deal is seen
        self.clear()

    def clear(self):
        self.book, self.times, self.advice, self.start = None, [], {}, None
        self.bids, self.seen, self.lord, self.bid = [], {}, None, None
        self.notes, self.known_notes, self.result = [], 0, None

    def __call__(self, img, v, adv, watch):
        """After every picture. Returns the line that was written when a match has just ended, else None."""
        now = time.time()
        if v is None:
            won = settled(img) if self.book is not None else None
            if won is None:
                return self.close() if self.result is not None else None
            self.result = bool(self.result or won)          # the crown comes a moment after the page
            return None
        line = None
        if watch.book is not None and watch.book is self.closed:
            return None
        if self.book is not None and watch.book is not self.book:
            line = self.close()
        if watch.book is None:
            self.known_notes = len(watch.notes)
            if v.landlord is not None:
                return line
            if v.cards and sum(v.cards) == 17:
                self.start = self.start or now
            for s in SEATS:
                b = v.plays.get(s)
                if b in ("take", "pass") and self.seen.get(s) is None:
                    self.bids.append([SEAT[s], b, round(now - (self.start or now), 1)])
                self.seen[s] = b
            if adv is not None and v.my_bid:
                self.bid = adv.text
            return line
        self.book, self.lord, self.start = watch.book, watch.lord, self.start or now
        while len(self.times) < len(self.book.log):
            self.times.append(round(now - self.start, 1))
        n = len(self.book.log)
        if adv is not None and n not in self.advice:
            self.advice[n] = [round(now - self.start, 1), adv.title, adv.text.splitlines()[0]]
        self.notes = watch.notes[self.known_notes:]
        return line

    def close(self):
        """Writes the match down, also one that was left before its end (won: null)."""
        b = self.book
        if b is None:
            return None
        plays = []
        for i, (mv, t) in enumerate(zip(b.log, self.times)):
            p = {"n": i + 1, "t": t, "by": SEAT[(self.lord + i) % 3], "cards": show(mv) or "-"}
            if i in self.advice:
                p["advice"] = self.advice[i]
            plays.append(p)
        line = {"start": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.start)), "mode": self.mode, "won": self.result,
                "landlord": SEAT[self.lord], "hand": show(b.start), "bottom": show(b.bottom), "bids": self.bids, "bid": self.bid,
                "left": {SEAT[(self.lord + r) % 3]: b.left(r) for r in range(3)}, "unseen": show(b.unseen), "plays": plays, "notes": self.notes}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        known = self.known_notes + len(self.notes)
        self.clear()
        self.known_notes, self.closed = known, b
        return line


def text(g: dict) -> str:
    """A match as a few lines to read."""
    who = {"me": "我", "left": "左", "right": "右"}
    out = [f"{g['start']} {g['mode']} {'赢' if g['won'] else '没打完' if g['won'] is None else '输'}  军阀 {who[g['landlord']]}  底牌 {g['bottom']}",
           f"  手牌 {g['hand']}", f"  叫牌 {' '.join(who[s] + ('抢' if b == 'take' else '不抢') for s, b, _ in g['bids'])}  {g['bid'] or ''}"]
    last = 0.0
    for p in g["plays"]:
        a = p.get("advice")
        slow = f"  ({p['t'] - last:.0f} 秒)" if p["t"] - last > 6 else ""
        out.append(f"  {p['n']:3d} {who[p['by']]} {p['cards']}{slow}" + (f"   ← {a[1]} | {a[2]}" if a else ""))
        last = p["t"]
    out.append(f"  剩 {' '.join(who[s] + str(n) for s, n in g['left'].items())}  外面 {g['unseen']}" + "".join(f"\n  注意 {n}" for n in g["notes"]))
    return "\n".join(out)


__all__ = ["Diary", "settled", "text"]
