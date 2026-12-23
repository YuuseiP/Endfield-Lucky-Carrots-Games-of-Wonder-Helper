"""Carries out the helper's own advice with ordinary mouse clicks.

Nothing is clicked until the player switches it on (Ctrl+F9, the same keys switch it off), only while the game is in front,
and never while the player is moving the mouse. A step is clicked after two equal readings; four clicks without any effect
switch it off. A screen it does not know is left to the game's own timer.
"""
from __future__ import annotations

import ctypes
import threading
import time
from ctypes import wintypes

import cv2
import numpy as np

from .picks import SUIT_X
from .shopvision import SLOT_X
from .summary import read_result
from .vision import crop

DRAW, STAND = (0.900, 0.945), (0.135, 0.945)
REFRESH, END = (0.785, 0.142), (0.930, 0.142)
CONFIRM, GIVE_UP = (0.883, 0.902), (0.945, 0.105)   # the same button buys in the shop and confirms a pick
START, LEAVE, YES = (0.880, 0.890), (0.055, 0.038), (0.589, 0.644)   # lobby, top left corner, its question
TRAIN, MATCH = (0.653, 0.905), (0.880, 0.910)
CARDS_21, GAME = (0.600, 0.630), (0.150, 0.849, 0.110, 0.050)      # the picture of 巫数乱斗, and the name of the chosen game
KEEP, THROW = (0.781, 0.770), (0.625, 0.770)            # the 回溯 card just drawn
LOBBY = (0.738, 0.897)      # on the page 「终局结算」; 「再来一局」 beside it may look for real players
CARD_Y, EFFECT_X = 0.450, 0.090
ICONS = {0: (0.4100, 0.9020), 1: (0.2400, 0.3530), 2: (0.4350, 0.1400), 3: (0.7850, 0.5560)}  # me, left, top, right
LIST_AT = (0.620, 0.560)       # over the list of blessings
TAB_X, TAB_Y, CLOSE = {"bless": 0.660, "deck": 0.895}, 0.250, (0.9625, 0.0390)
PARK = (0.300, 0.020)                               # out of the way: a cursor on a card opens a tooltip over the table


def _hsv(img, x, y, r=0.004):
    H, W = img.shape[:2]
    c = img[int((y - r) * H):int((y + r) * H), int((x - r) * W):int((x + r) * W)]
    return np.median(cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3), axis=0)


def _yellow(img, x, y) -> bool:
    h, s, v = _hsv(img, x, y)
    return 20 <= h <= 34 and s > 180 and v > 195


def my_turn(img) -> bool:
    """Both buttons are lit. Once a choice is made the other one goes dark and the chosen one turns white."""
    h, s, v = _hsv(img, 0.170, 0.918)
    return _yellow(img, 0.970, 0.925) and 98 <= h <= 112 and s > 130 and v > 215


def slot_selected(img, slot: int) -> bool:
    return _yellow(img, SLOT_X[slot] - 0.03, 0.695)


def can_confirm(img) -> bool:
    return _yellow(img, 0.883, 0.880)


def effect_selected(img, y: float) -> bool:
    h, s, v = _hsv(img, 0.020, y)
    return 90 <= h <= 102 and s > 200 and v > 200


def card_selected(img, card) -> bool:
    """A chosen card of the change screen is lifted into a yellow frame with a corner to its upper left."""
    x0, x1 = card.x - int(0.6 * card.h), card.x + int(2.2 * card.h)
    y0, y1 = card.y - int(0.9 * card.h), card.y + int(2.8 * card.h)
    hsv = cv2.cvtColor(img[max(0, y0):y1, max(0, x0):x1], cv2.COLOR_BGR2HSV)
    side = hsv[:, :int(0.55 * card.h)]
    return float(((side[..., 0] > 20) & (side[..., 0] < 34) & (side[..., 1] > 180) & (side[..., 2] > 180)).mean()) > 0.02


def next_click(kind, adv, plan, img):
    """(name, x, y) of the one click the current screen needs, or None."""
    H, W = img.shape[:2]
    if kind == "table":
        if adv is not None and adv.action in ("draw", "stand") and my_turn(img):
            return (adv.action, *(DRAW if adv.action == "draw" else STAND))
    elif kind == "shop" and adv is not None:
        act, slot, _ = adv
        if act == "refresh":
            return "refresh", *REFRESH
        if act == "end":
            return "end", *END
        if slot_selected(img, slot):
            return ("buy", *CONFIRM) if can_confirm(img) else None
        if can_confirm(img) and not any(slot_selected(img, i) for i in range(5)):
            return None      # the card just clicked is still flashing; another click would unselect it
        return f"slot{slot}", SLOT_X[slot], CARD_Y
    elif kind == "pick" and plan is not None:
        what, card, effect_y, *drop = plan
        if what == "back":
            return ("keep", *KEEP) if card else ("throw", *THROW)
        if what == "suit":
            return ("confirm", *CONFIRM) if can_confirm(img) else ("suit", SUIT_X[card], 0.47)
        if what == "giveup":
            return "giveup", *GIVE_UP
        if what == "change" and drop and drop[0] is not None:    # a card the game refused, still chosen: let go of it first
            return "card", (drop[0].x + 0.8 * drop[0].h) / W, (drop[0].y + 0.6 * drop[0].h) / H
        if effect_y is not None and not effect_selected(img, effect_y / H):
            return "effect", EFFECT_X, effect_y / H
        chosen = card_selected(img, card) if what == "change" else True
        if can_confirm(img) and chosen:
            return "confirm", *CONFIRM
        return "card", (card.x + 0.8 * card.h) / W, (card.y + 0.6 * card.h) / H
    return None


def menu_click(reader, img, out: bool, train: bool = False):
    """Between matches: start the next one from the lobby, and leave a match only once I am out of it."""
    if "训练" in reader.text(crop(img, (0.655, 0.915, 0.090, 0.050), 1.5)):   # the page after the lobby
        game = reader.text(crop(img, GAME, 1.0))
        if "环带" in game:            # the other game of the event is chosen
            return "game", *CARDS_21
        if "巫" not in game and "乱斗" not in game:
            return None
        if train:
            return "train", *TRAIN
        ready = "开始" in reader.text(crop(img, (0.835, 0.890, 0.075, 0.050), 1.0))      # not while it looks for players
        return ("match", *MATCH) if ready else None
    if "匹配" in reader.text(crop(img, (0.930, 0.905, 0.080, 0.050), 1.5)):
        return "start", *START
    if train and "进入训练" in reader.text(crop(img, (0.500, 0.513, 0.200, 0.030), 1.0)):   # second of two lines
        return "yes, train", *YES
    if read_result(reader, img) is not None:
        return "lobby", *LOBBY
    if not out:
        return None
    if "离场" in reader.text(crop(img, (0.500, 0.496, 0.460, 0.040), 1.0)):
        return "yes, leave", *YES
    if "离场" in reader.text(crop(img, (0.062, 0.038, 0.060, 0.040), 1.5)):
        return "leave", *LEAVE
    return None


class Survey:
    """Opens the players' public pages once a round, mine first, while cards are dealt and others think. It takes time
    from my own choice only if that choice can bust and my deck is not known yet, or to see the final hand of somebody
    who has stood and whose cards on the table could not be read: what blessings make of it at the settlement decides
    whether my points are enough."""

    SCROLLS = 4
    LOOKS = 5   # frames spent on one page before giving up on it
    SPARE = 9.0  # seconds of my own turn that may go into looking at final hands

    def __init__(self, clock=time.time):
        self.clock, self.since = clock, None     # when my turn began
        self.final, self.only = set(), False     # seats whose final hand has been looked at; the open page is for that
        self.round, self.todo, self.need, self.looks = None, [], set(), 0
        self.seat = None    # whose page is open
        self.scrolls = 0

    def next_click(self, kind, info, page, img):
        if kind == "table":
            r = getattr(info, "round", None)
            if r is not None and r != self.round and getattr(info, "points", {}).get(0):
                self.round, self.todo, self.need, self.final, self.only = r, [0, 1, 2, 3], set(), set(), False
            if self.need:                       # the page is closed again
                self.need = set()
                (self.final.add(self.seat) if self.only else self.todo.pop(0))
                self.only = False
            if getattr(info, "screen", "") != "table":
                return None
            mine = my_turn(img)
            self.since = None if not mine else self.since if self.since is not None else self.clock()
            stood = [s for s in (1, 2, 3) if info.stood.get(s) and s not in self.final and info.caps.get(s) is not None
                     and (info.points.get(s) or 0) <= info.caps[s] and not info.hand_of(s)]
            if stood and not info.stood.get(0) and (not mine or self.clock() - self.since < self.SPARE):
                self.looks, self.scrolls, self.seat, self.only = 0, 0, stood[0], True
                return f"open{stood[0]}", *ICONS[stood[0]]
            if not self.todo:
                return None
            seat = self.todo[0]
            if (mine and (seat or info.points[0] <= 11)) or info.caps.get(seat) is None:
                if seat and not mine and info.missing.get(seat, 0) > 6:
                    self.todo.pop(0)            # that player is out
                return None
            self.looks, self.scrolls, self.seat = 0, 0, seat
            return f"open{seat}", *ICONS[seat]
        if kind != "deck" or page is None:
            return None
        if not self.need and (self.todo or self.only) and self.looks == 0:
            self.need = {"deck", "open"} if self.only and self.seat not in self.todo else {"bless", "deck", "open"}
            if self.only and self.seat in self.todo:
                self.todo.remove(self.seat)      # both pages are read now
        self.looks += 1
        _, _, tab, ok = page
        if tab is None and self.looks <= self.LOOKS:
            return None                         # still opening, or no such page at all
        if ok == "more":                        # the rest of the list is further down
            self.scrolls += 1
            if self.scrolls <= self.SCROLLS:
                self.looks = min(self.looks, self.LOOKS)
                return "scroll", *LIST_AT
        if ok:
            self.need.discard(tab)
        left = [t for t in ("bless", "deck") if t in self.need]
        if not left or self.looks > 2 * self.LOOKS:
            return "close", *CLOSE
        if tab not in left:
            return f"tab {left[0]}", TAB_X[left[0]], TAB_Y
        if self.looks > self.LOOKS and len(left) > 1:
            self.need.discard(tab)
        return None


class _MouseInput(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("data", wintypes.DWORD), ("flags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("extra", ctypes.c_size_t)]


class _Input(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("mi", _MouseInput)]


class Mouse:
    """Plain Windows input."""

    def __init__(self):
        self.u = ctypes.windll.user32

    def pos(self):
        p = wintypes.POINT()
        self.u.GetCursorPos(ctypes.byref(p))
        return p.x, p.y

    def _button(self, flag):
        i = _Input(0, _MouseInput(0, 0, 0, flag, 0, 0))
        self.u.SendInput(1, ctypes.byref(i), ctypes.sizeof(i))

    def click(self, x, y, park):
        self.u.SetCursorPos(x, y)
        time.sleep(0.08)
        self._button(0x0002)
        time.sleep(0.06)
        self._button(0x0004)
        time.sleep(0.08)
        self.u.SetCursorPos(*park)

    def wheel(self, x, y, park, notches: int = 5):
        self.u.SetCursorPos(x, y)
        time.sleep(0.08)
        for _ in range(notches):       # one at a time: games drop a big jump
            i = _Input(0, _MouseInput(0, 0, -120 & 0xFFFFFFFF, 0x0800, 0, 0))
            self.u.SendInput(1, ctypes.byref(i), ctypes.sizeof(i))
            time.sleep(0.03)
        time.sleep(0.08)
        self.u.SetCursorPos(*park)


class Pilot:
    AWAY, AGAIN, TRIES, MOVED = 4.0, 1.5, 4, 6   # seconds the player's own mouse use holds it off, seconds, clicks, pixels
    REST = 10.0
    SETTLE = 0.4   # seconds after a click before a frame counts

    def __init__(self, mouse, reader=None, train=False, match=False, games=None, clock=time.time, sleep=time.sleep,
                 log=lambda text: print(text, flush=True)):
        self.mouse, self.reader, self.clock, self.sleep, self.log = mouse, reader, clock, sleep, log
        self.out = False          # I am out of the current match (set by the live loop from the round summary)
        self.train = train        # only ever plays the game's own training mode, and starts right away
        self.match = match        # plays against people right away: there it never gives up while a match is on
        self.games = games        # matches left to play, None: no limit
        self.playing = False      # a match has been on since the last visit to the lobby
        self.on = train or match
        self.survey = Survey(clock)
        self.left_at = None       # where the cursor was last seen
        self.held_until = 0.0
        self.seen = None          # the step of the previous frame
        self.clicked, self.count, self.at = None, 0, -1e9

    def toggle(self):
        self.on = not self.on
        self.left_at, self.held_until, self.seen, self.clicked, self.count = None, 0.0, None, None, 0
        self.log("自动：开" if self.on else "自动：关")

    def finished(self):
        """A match is over, to the end or because I was out and left."""
        self.playing = False
        if self.games is not None:
            self.games -= 1
            self.log(f"打完一局，还剩 {self.games} 局")

    def step(self, rect, kind, adv, info, plan, img, page=None, shot=None, grab=None) -> str:
        """Do at most one click for this frame, which was taken at `shot` (and those it leads to, seen through `grab`). Returns the text of the status badge."""
        if not self.on:
            return "自动：关（Ctrl+F9 开）"
        now, pos = self.clock(), self.mouse.pos()
        if self.left_at is not None and max(abs(pos[0] - self.left_at[0]), abs(pos[1] - self.left_at[1])) > self.MOVED:
            self.held_until = now + self.AWAY
        self.left_at = pos
        if now < self.held_until:
            self.seen = None
            return "自动：您在用鼠标，先停"
        shot = now if shot is None else shot      # reading a frame takes a second or two
        if shot - self.at < self.SETTLE:
            return "自动：开"                      # it may show the screen as it was before the last click
        self.playing = self.playing or kind in ("shop", "deck")
        look = self.survey.next_click(kind, info, page, img)
        act = look or next_click(kind, adv, plan, img)
        if act is None and kind == "table" and self.reader is not None and (self.out or getattr(info, "screen", "") == "unknown"):
            act = menu_click(self.reader, img, self.out, self.train)
            if act and self.playing and act[0] in ("lobby", "start"):
                self.finished()
            if act and self.games is not None and self.games <= 0 and act[0] in ("start", "match", "train"):
                return "自动：打完了"
            if act and act[0] == "start":
                self.out = False
        key = None if act is None else (act[0], str(info) if kind == "shop" else kind)
        if key is None or key != self.clicked:
            self.clicked, self.count = None, 0
        same, self.seen = key is not None and (look is not None or key == self.seen), key
        if not same or (self.clicked == key and shot - self.at < self.AGAIN):
            return "自动：开"
        if self.count >= self.TRIES and self.match:      # a slow connection: try again later
            self.held_until, self.clicked, self.count = now + self.REST, None, 0
            self.log(f"点了 {self.TRIES} 次「{act[0]}」都没有反应，{self.REST:.0f} 秒后再试")
            return "自动：点了没反应，等一下再试"
        if self.count >= self.TRIES:
            self.toggle()
            self.log(f"点了 {self.TRIES} 次「{act[0]}」都没有反应，自动已关")
            return "自动：点了没反应，已关"
        self._click(rect, act)
        self.clicked, self.count = key, self.count + 1
        if grab is not None and act[0] in self.CHAIN:
            self._finish(rect, kind, adv, plan, act[0], grab)
        return "自动：开"

    def _click(self, rect, act):
        x, y, w, h = rect
        park = (x + int(PARK[0] * w), y + int(PARK[1] * h))
        (self.mouse.wheel if act[0] == "scroll" else self.mouse.click)(x + int(act[1] * w), y + int(act[2] * h), park)
        self.left_at, self.at = self.mouse.pos(), self.clock()
        self.log(f"点 {act[0]}")

    # What was decided on a shop or pick screen takes several clicks. The later ones only need the colours of the buttons.
    CHAIN = {**{f"slot{i}": ("buy",) for i in range(5)}, "effect": ("card", "confirm"), "card": ("confirm",), "suit": ("confirm",)}
    CHAIN_TIME = 2.5

    def _finish(self, rect, kind, adv, plan, last, grab):
        until = self.clock() + self.CHAIN_TIME
        while last in self.CHAIN and self.clock() < until:
            self.sleep(0.15)
            if self.clock() - self.at < self.SETTLE:
                continue
            pos = self.mouse.pos()
            if max(abs(pos[0] - self.left_at[0]), abs(pos[1] - self.left_at[1])) > self.MOVED:
                return                       # the player takes over
            act = next_click(kind, adv, plan, grab())
            if act is not None and act[0] in self.CHAIN[last]:
                self._click(rect, act)
                last, until = act[0], self.clock() + self.CHAIN_TIME
        self.clicked, self.count = None, 0


def watch_hotkey(callback, stop: threading.Event):
    """Ctrl+F9 from any window, without taking the keys away from the game."""
    def loop():
        down = False
        state = ctypes.windll.user32.GetAsyncKeyState
        while not stop.wait(0.03):
            now = bool(state(0x11) & 0x8000 and state(0x78) & 0x8000)
            if now and not down:
                callback()
            down = now
    threading.Thread(target=loop, daemon=True).start()
