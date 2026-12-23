"""Carries out the advice for 环带斗牌 with ordinary mouse clicks, and starts the next match.

Nothing is clicked while the player is moving the mouse or the game is not in front; Ctrl+F9 switches it on and off.
"""
from __future__ import annotations

import time

from ..autoplay import START, TRAIN, YES, MATCH
from ..vision import crop
from .diary import settled
from .helper import HINT, NO, PLAY, toggles

PARK = (0.300, 0.020)
CARDS_3, GAME = (0.833, 0.630), (0.150, 0.849, 0.110, 0.050)       # the picture of 环带斗牌, and the name of the chosen game
LOBBY = (0.667, 0.911)             # 「前往大厅」 on the page after a match; 「再来一局」 beside it may look for real players


def menu_click(reader, img, mode):
    """(name, x, y) of the click that leads on to the next match, or None. mode: train | match."""
    if "训练" in reader.text(crop(img, (0.655, 0.915, 0.090, 0.050), 1.5)):          # the page after the lobby
        game = reader.text(crop(img, GAME, 1.0))
        if "巫" in game or "乱斗" in game:
            return "game", *CARDS_3
        if "环带" not in game and "斗牌" not in game:
            return None
        if mode == "train":
            return "train", *TRAIN
        ready = "开始" in reader.text(crop(img, (0.835, 0.890, 0.075, 0.050), 1.0))      # not while it looks for players
        return ("match", *MATCH) if ready else None
    if "大厅" in reader.text(crop(img, (0.672, 0.911, 0.110, 0.050), 1.5)):
        return "lobby", *LOBBY
    if "匹配" in reader.text(crop(img, (0.930, 0.905, 0.080, 0.050), 1.5)):
        return "start", *START
    if mode == "train" and "进入训练" in reader.text(crop(img, (0.500, 0.513, 0.200, 0.030), 1.0)):
        return "yes, train", *YES
    return None


class Pilot:
    AWAY, MOVED = 4.0, 6       # seconds the player's own use of the mouse holds it off, pixels
    THINK = 0.6                # seconds between the start of my turn and the first click
    AGAIN = 2.5                # seconds before a click without effect is made again

    def __init__(self, helper, mouse, reader, mode=None, games=None, done=None, log=lambda t: print(t, flush=True)):
        self.helper, self.mouse, self.reader, self.mode, self.games, self.log = helper, mouse, reader, mode, games, log
        self.done = done           # () -> True when no further match is wanted
        self.on = mode is not None
        self.left_at, self.held_until = None, 0.0
        self.key, self.since, self.at, self.count = None, 0.0, -1e9, 0
        self.chosen = None         # the turn whose cards have been clicked
        self.menu, self.menu_at = None, -1e9
        self.playing = False
        self.wins, self.losses = 0, 0
        self.stuck = False         # nothing it knows to do about this screen: the caller keeps a picture

    def toggle(self):
        self.on = not self.on
        self.left_at, self.held_until, self.key, self.count = None, 0.0, None, 0
        self.log("自动：开" if self.on else "自动：关")

    def _held(self) -> bool:
        now, pos = time.time(), self.mouse.pos()
        if self.left_at is not None and max(abs(pos[0] - self.left_at[0]), abs(pos[1] - self.left_at[1])) > self.MOVED:
            self.held_until = now + self.AWAY
        self.left_at = pos
        return now < self.held_until

    def _click(self, rect, x, y, name=None):
        a, b, w, h = rect
        self.mouse.click(a + int(x * w), b + int(y * h), (a + int(PARK[0] * w), b + int(PARK[1] * h)))
        self.left_at, self.at = self.mouse.pos(), time.time()
        if name:
            self.log(f"点 {name}")

    def step(self, rect, img, v, adv, grab) -> str:
        """At most one play, bid or menu click for this picture. Returns the text of the status badge."""
        self.stuck = False
        if not self.on:
            return "自动：关（Ctrl+F9 开）"
        if self._held():
            return "自动：您在用鼠标，先停"
        now = time.time()
        if v is None:
            return self._menu(rect, img, now)
        self.playing, self.menu = True, None
        if adv is None:
            self.key = None
            self.stuck = bool(v.my_play or v.my_bid) and now - self.at > 6
            return "自动：开"
        book = self.helper.watch.book
        key = (adv.what, adv.move, None if book is None else len(book.log))
        if key != self.key:
            self.key, self.since, self.count = key, now, 0
        if now - self.since < self.THINK or now - self.at < (self.AGAIN if self.count else 0.5):
            return "自动：开"
        self.count += 1
        self.stuck = self.count in (3, 6)
        if adv.what == "take":
            self._click(rect, *PLAY, "夺权")
        elif adv.what == "give up":
            self._click(rect, *NO, "放弃")
        elif adv.what == "pass" or (adv.what == "hint" and self.count > 2 and v.can_pass):
            self._click(rect, *NO, "不出")
        elif adv.what == "hint":
            self._click(rect, *(PLAY if v.can_play else HINT), "提示" if not v.can_play else "出牌（提示）")
        else:
            self._play(rect, adv, grab)
        return "自动：开"

    def _play(self, rect, adv, grab):
        chosen = blind = 0
        for _ in range(6):
            v = self.helper.eyes(grab())
            if v is None or v.hand is None or not v.my_play:
                blind += 1
                if v is not None and v.my_play and v.can_play and blind >= 2 and (chosen or self.chosen == self.key):
                    # Every card was clicked and the button is lit: better than to wait until the time is up.
                    self.stuck = True
                    return self._click(rect, *PLAY, "出牌（手牌没读清） " + adv.title)
                time.sleep(0.2)
                continue
            todo = toggles(v, adv.move)
            if not todo:
                if v.can_play:
                    return self._click(rect, *PLAY, "出牌 " + adv.title)
                time.sleep(0.3)               # the button lights a moment later
                v = self.helper.eyes(grab())
                if v is not None and v.my_play and not v.can_play and v.hand is not None and not toggles(v, adv.move):
                    self.log(f"游戏不收这手：{adv.title}")
                    self.stuck = True
                    return self.helper.refused(adv.move)
                continue
            for c in todo:
                if self._held():
                    return None
                self._click(rect, c.x, c.y)
                time.sleep(0.05)
            chosen, self.chosen = 1, self.key
            time.sleep(0.25)
        return None

    def _menu(self, rect, img, now) -> str:
        if self.mode is None or now - self.at < 1.2:
            return "自动：开"
        act = menu_click(self.reader, img, self.mode)
        if act is None:
            self.menu = None
            return "自动：开"
        if act[0] != self.menu:                # the same page twice in a row before anything is clicked
            self.menu, self.menu_at = act[0], now
            return "自动：开"
        if self.playing and act[0] in ("lobby", "start"):
            self.playing = False
            if self.games is not None:
                self.games -= 1
            if act[0] == "lobby":
                win = bool(settled(img))
                self.wins, self.losses = self.wins + win, self.losses + (not win)
            self.log(f"打完一局，{self.wins} 胜 {self.losses} 负" + (f"，还剩 {self.games} 局" if self.games is not None else ""))
        if self.games is not None and self.games <= 0 and act[0] in ("start", "match", "train"):
            return "自动：打完了"
        if self.done and act[0] in ("start", "match", "train") and self.done():
            return "自动：任务做完了"
        if now - self.menu_at > 25:
            self.stuck, self.menu_at = True, now
        self._click(rect, act[1], act[2], act[0])
        return "自动：开"
