"""Live helper for Witch Brawl: advice over the game window, and with --auto or --train it plays by itself.

    .venv\\Scripts\\python.exe scripts\\assist.py              # live overlay on the game window
    .venv\\Scripts\\python.exe scripts\\assist.py --wait --record   # wait for the game; keep frames and advice in runs/record/
    .venv\\Scripts\\python.exe scripts\\assist.py --replay V   # print advice for a recorded video
    .venv\\Scripts\\python.exe scripts\\assist.py --shot       # save one capture to captures/ for calibration
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wb import deckpage, picks  # noqa: E402
from wb.advisor import Advice, Tracker, advise  # noqa: E402
from wb.autoplay import Mouse, Pilot, watch_hotkey  # noqa: E402
from wb.deck import DeckMemory  # noqa: E402
from wb.summary import read_result, read_summary  # noqa: E402
from wb.engine import EXTRA_BLESSINGS  # noqa: E402
from wb.shopvision import SLOT_X, ShopMemory, advise_shop, describe, read_shop  # noqa: E402
from wb.vision import Reader  # noqa: E402

# Shop policy of the helper: "strong" (the rule bot) or the name of a run, e.g. "ppo4" for runs/ppo4/best.pt.
# This line is the only place to change. Choose it with: scripts\bench.py --names rl:ppo4,strong
SHOP_POLICY = "ppo5"
MEMORY = ROOT / "runs" / "assist_memory.json"
DECK = ROOT / "runs" / "assist_deck.json"


def load_net(name: str = SHOP_POLICY):
    """(network or None for the strong rule bot, label)."""
    if name == "strong":
        return None, "规则 bot（strong）"
    from wb.rl import load_net as load
    return load(ROOT / "runs" / name / "best.pt"), name


def load_brain():
    """The search that looks ahead, or None where its library cannot be built."""
    try:
        from wb.brain import Brain
        brain = Brain(path=ROOT / "runs" / "assist_seats.json")
    except (OSError, RuntimeError, ImportError, subprocess.CalledProcessError) as e:
        print("往后模拟用不了，改用规则和网络：", e, flush=True)
        return None
    print("往后模拟：开", flush=True)
    return brain


class Step:
    """One frame of advice, from either the shop or the table."""

    PATIENCE = 4   # frames to wait for a screen that is still being dealt

    def __init__(self, reader, tracker, mem, net, deck=None, brain=None):
        self.reader, self.tracker, self.mem, self.net = reader, tracker, mem, net
        self.brain = brain     # wb.brain.Brain: looks ahead by simulation; without it the network and the rules decide
        self.blind = 0         # frames in a row on which my cards could not be read
        self.nameless = 0      # frames in a row on which the suit screen did not name its blessing
        self.partly = 0        # frames in a row on which the shelf was empty or a pack did not show its three cards
        if brain is not None:
            brain.suits = mem.suits
        self.picked = (None, None, None)   # (what the pick screen showed, card, text) of the last pack
        self.deck = deck if deck is not None else DeckMemory(ROOT / "runs" / "replay_deck.json")
        self.last_shop = None
        self.last_key = None
        self.last_adv = None
        self.pack_base = None  # (frame, cards) while nothing is selected on a pack pick
        self.change = None     # (cards, advice, (card, effect)) of the best reading of the change screen that is up
        self._new_change()
        self.page = None       # (player, mine, tab, was it read) while a player page is open
        self.found = None      # what the last page said, for the record
        self.reading = None    # the page as the previous frame read it
        self.seat = None       # whose page is open, when autoplay has opened it (0 me, 1 left, 2 top, 3 right)
        self.listed = (None, {})   # the page that is open, and the blessings seen on it so far
        self.players = {}      # seat -> {"bless": [codes], "deck": [SeenCard]}, from the pages of this match
        self.match_round, self.lower = 0, 0      # the round, and frames in a row that say an earlier one
        self.plan = None       # what the pick screen's advice means for wb.autoplay: (what, card, y of the effect row)

    def _page(self, img):
        """Somebody's public page. Mine corrects what is remembered of my deck and blessings."""
        tab, mine = deckpage.tab(img), deckpage.is_mine(img)
        who = deckpage.player(self.reader, img)
        if (who, tab) != self.listed[0]:
            self.listed = ((who, tab), {})
        if tab == "bless":
            return self._blessings(img, who, mine)
        got, total = deckpage.read_all(self.reader, img) or (None, 0) if tab == "deck" else (None, 0)
        data = None if got is None else " ".join(map(str, got))
        steady, self.reading = got is not None and (tab, data) == self.reading, (tab, data)
        if got is not None and (len(got) != total or not all(c.rank for c in got)):
            # A row with more than twelve cards, or a card nobody can read. Of an opponent most cards are much better than none.
            steady = steady and not mine and 0 <= total - len(got) <= 6
            data += f"（共 {total} 张）"
        self.page = (who, mine, tab, steady)
        if not steady:       # a light runs over the cards while the page opens
            return None, f"{tab}：没有读全"
        self._note(who, mine, tab, got, data)
        if mine:
            self.deck.replace(got)
        return ((0.80, 0.17, "", f"牌库 {len(got)} 张已记下") if mine else None), data

    def _note(self, who, mine, tab, got, data):
        seat = 0 if mine else self.seat
        if seat is not None:
            self.players.setdefault(seat, {})[tab] = got
        self.found = {"player": who, "me": mine, "seat": seat, "round": self.tracker.round, "page": tab, "data": data}

    def _blessings(self, img, who, mine):
        """The list holds about four; the extra ones, and what long texts push down, come into view by scrolling."""
        view = deckpage.blessings_in_view(self.reader, img)
        same, self.reading = view is not None and ("bless", view) == self.reading, ("bless", view)
        if not same:
            odd = getattr(self.reader, "unread", None) if view is None else None
            self.page = (who, mine, "bless", False)
            return None, "bless：没有读全" + (f"（{' / '.join(odd)}）" if odd else "")
        (main, extra), codes = view
        seen = self.listed[1]
        seen.update(dict.fromkeys(codes))
        got = sorted(seen, key=lambda b: b in EXTRA_BLESSINGS)       # main ones first, in the order of the page
        n_extra = sum(b in EXTRA_BLESSINGS for b in got)
        done = len(got) - n_extra >= main and n_extra >= extra
        self.page = (who, mine, "bless", True if done else "more")
        data = " ".join(got)
        if len(got) - n_extra >= main:       # the main ones are worth having also while the extra ones are out of view
            self._note(who, mine, "bless", got, data)
            if mine:
                self.mem.set_owned(got, all=done)
        return ((0.80, 0.17, "", f"祝福 {len(got)} 个已记下") if mine else None), data + ("" if done else f"（共 {main}+{extra} 个，往下翻）")

    def _stable(self, shop):
        """Fill slots that failed to read this frame (hover / click animations) from the previous
        frame while gold is unchanged, so one shelf keeps one recommendation."""
        prev = self.last_shop
        if prev is not None and shop.gold == prev.gold and len(prev.slots) == len(shop.slots):
            shop.slots = [s if s is not None else q for s, q in zip(shop.slots, prev.slots)]
        self.last_shop = shop
        return shop

    def _shop(self, shop, owned):
        if self.brain is not None:           # an empty shelf too: there may be gold for a refresh
            return self.brain.shop(shop, owned, self.deck, self.players)
        return advise_shop(shop, self.mem, self.net, self.deck.as_cards())

    def _pack(self, cards, owned):
        key = " ".join(map(str, cards))
        if key != self.picked[0]:
            if self.brain is not None and len(cards) == 3:
                card, text = self.brain.pack(cards, owned, self.deck, self.players)
            else:
                card, text = picks.choose_pack(cards, owned, self.deck.as_cards()), None
            self.picked = (key, card, text)
        return self.picked[1:]

    def _new_change(self):
        self.change = None
        self.change_read = None    # what the previous frame of the change screen showed
        self.change_frames = 0     # frames of the change screen so far
        self.refusals = 0          # times the game refused the chosen card and effect
        self.drop = None           # a refused card that is still chosen, to be let go of before another one is chosen

    def _refused(self, img, effects, owned, W, H):
        """The game will not apply the chosen effect to the chosen card: the card is that already and was read wrong.
        It is put right and the choice made again, once; refused again, the change is given up."""
        from wb.autoplay import card_selected
        cards, _, (card, eff), n = self.change
        if not card_selected(img, card):
            return                       # it is about a card the player has clicked
        self.refusals += 1
        fixed = picks.as_changed(card, eff) if self.refusals == 1 and len(effects) == 4 else None
        choice, text = (None, None), "游戏不让这样变，放弃"
        if fixed is not None:
            cards = [fixed if c is card else c for c in cards]
            self.deck.observe(cards)
            *got, said = self._change(cards, effects, owned)
            if got[0] is not None and not (got[0] is fixed and got[1] == eff):
                choice, text = tuple(got), f"{card} 其实是 {fixed}，改为：{said}"
        self.drop = card if choice[0] is not None and choice[0] is not fixed else None
        self.change = (cards, picks.show_change(*choice, W, H, text), choice, n)

    def _change(self, cards, effects, owned):
        if self.brain is not None and len(effects) == 4:
            return self.brain.change(cards, [e for e, _ in effects], owned, self.deck, self.players)
        return *picks.choose_change(cards, effects, owned, self.deck.as_cards()), None

    def _table(self, st, owned):
        if self.brain is not None:
            adv = self.brain.table(st, owned, self.deck, self.players)
            self.blind = 0 if st.hand else self.blind + 1
            if adv.action != "wait" or self.blind < self.PATIENCE:
                return adv
        return advise(st, owned, self.deck, self.players)      # also when my cards cannot be read

    def __call__(self, img):
        H, W = img.shape[:2]
        self.plan = None
        owned = set(self.mem.owned)
        if deckpage.is_open(img):  # the player page covers the shop or the table: nothing to decide, but my deck is on it
            return "deck", *self._page(img)
        self.page = self.reading = None
        shop = read_shop(self.reader, img)
        if shop is not None:
            self._new_change()
            shop = self._stable(shop)
            self.mem.update(shop)
            self.deck.set_round(shop.round)
            self.deck.set_size(shop.deck)
            owned = set(self.mem.owned)      # with what was bought a moment ago
            key = (shop.gold, shop.n_bless, shop.refresh, tuple(sorted(owned)), tuple(s[:3] if s else None for s in shop.slots))
            if shop.gold is None or any(s and s[2] is None for s in shop.slots):
                return "shop", None, describe(shop)  # the shelf is still being dealt: names are up, prices are not
            self.partly = 0 if any(shop.slots) else self.partly + 1
            if 0 < self.partly < self.PATIENCE:
                return "shop", None, describe(shop)  # cleared for a moment by a refresh, or everything is bought
            if key != self.last_key:  # same shelf + same gold -> same advice; recompute only after a buy/refresh
                self.last_key, self.last_adv = key, self._shop(shop, owned)
            return "shop", self.last_adv, describe(shop)
        self.last_shop = self.last_key = None
        asked, rank = picks.read_back(self.reader, img)
        if asked:
            t = self.tracker
            held = getattr(self.brain, "held", None) or [(c.rank,) for c in t.hand]
            keep = picks.keep_back(t.points.get(0, 0), t.caps.get(0, 21), [c[0] for c in held], rank, owned)
            self.plan = ("back", keep, None)
            text = f"回溯 {rank}：{'留下' if keep else '丢弃'}（{t.points.get(0)}/{t.caps.get(0)}）"
            return "pick", (0.781 if keep else 0.625, 0.700, "留下 ↓" if keep else "丢弃 ↓", ""), text
        kind = picks.screen_kind(self.reader, img)
        if kind != "change":
            self._new_change()
        if kind == "pack":
            cards = picks.read_pack(self.reader, img)
            n = picks.selected_count(self.reader, img)
            if n == 0:
                self.pack_base = (img.copy(), cards)
            elif n == 1 and self.pack_base is not None:
                pick = picks.changed_card(self.pack_base[0], img, self.pack_base[1])
                if pick is not None:
                    self.deck.pack_pick = pick
            shown = self.pack_base[1] if self.pack_base and self.pack_base[1] else cards
            adv = None
            whole = len(shown or ()) == 3 and all(c.suit is not None for c in shown)      # not while they still fade in
            self.partly = 0 if whole else self.partly + 1
            if shown and (self.partly == 0 or self.partly >= self.PATIENCE):
                card, text = self._pack(shown, owned)
                adv = picks.show_pack(card, W, H, text)
                self.plan = ("giveup", None, None) if card is None else ("pack", card, None)
            return "pick", adv, " ".join(map(str, cards))
        self.partly = 0
        if kind == "suit":
            who, counts = picks.read_suits(self.reader, img)
            self.nameless = self.nameless + 1 if who is None else 0
            if 0 < self.nameless < self.PATIENCE:
                return "pick", None, "花色"           # the name comes up a moment later
            suit = picks.choose_suit(counts, self.deck.as_cards())
            self.mem.set_suit(who, suit)
            self.plan = ("suit", suit, None)
            return "pick", (picks.SUIT_X[suit], 0.24, "选这个 ↓", f"选{'黑桃 红桃 梅花 方片'.split()[suit]}（牌库里最多）"), f"花色 {who} {counts}"
        if kind == "change":
            cards = picks.read_change(self.reader, img)
            effects = picks.read_effects(self.reader, img)
            shown = " ".join(map(str, cards)) + " | " + ",".join(e for e, _ in effects)
            read = (tuple((c.rank, c.suit, c.ench) for c in cards), tuple(e for e, _ in effects))
            steady, self.change_read = read == self.change_read, read
            self.change_frames += 1
            if len(cards) >= 2 and steady:
                self.deck.observe(cards)  # cards shown together are distinct cards of my deck
            self.deck.set_size(self.reader.small(img, picks.DECK_BOX))
            # Decided on a reading that two frames in a row agree on, as the cards come in with a moment of animation, or
            # on the last one when that takes too long. A clicked card is lifted and tinted and may not be read: the advice
            # given on the full set is kept.
            if self.change is None or len(cards) > len(self.change[0]) or (len(cards) == len(self.change[0]) and len(effects) > self.change[3]):
                if steady or self.change_frames >= self.PATIENCE:
                    adv = choice = None
                    if cards and effects:
                        *choice, text = self._change(cards, effects, owned)
                        adv = picks.show_change(*choice, W, H, text)
                    self.change = (cards, adv, choice, len(effects))
            else:
                refused = bool(self.change[2]) and self.change[2][0] is not None and picks.refused(self.reader, img)
                if self.drop is not None:
                    self.drop = self.drop if refused else None   # the refused card stays chosen while the game says so
                elif refused:
                    self._refused(img, effects, owned, W, H)
            if self.change is None:
                return "pick", None, shown
            adv = self.change[1]
            if self.change[2] is not None:
                card, eff = self.change[2]
                row = next((y for e, y in effects if e == eff), None)  # the rows move when another one opens
                if card is None:
                    self.plan = ("giveup", None, None)
                elif row is not None:
                    self.plan = ("change", card, row, self.drop)
            return "pick", adv, shown
        self.pack_base = None
        st = self.tracker.update(self.reader.read_table(img))
        self.deck.set_round(st.round)
        if st.finished_hand:
            self.deck.observe(st.finished_hand)
            st.finished_hand = None
        earlier = st.screen == "table" and st.round is not None and st.round < self.match_round
        self.lower = self.lower + 1 if earlier else 0
        if self.lower >= 3:         # one misread number is no new match
            self.players = {}
            self.mem.new_match()
            owned = set()
        if st.round is not None and (not earlier or self.lower >= 3):
            self.match_round, self.lower = st.round, 0
        if self.lower:
            return "table", Advice("wait", 0.0, ""), st
        return "table", self._table(st, owned), st


TITLES = ("Endfield", "明日方舟：终末地", "明日方舟:终末地")  # exact window titles


def find_window(titles=TITLES):
    import win32gui
    hits = []

    def cb(h, _):
        t = win32gui.GetWindowText(h)
        if win32gui.IsWindowVisible(h) and t.strip() in titles:
            hits.append((h, t))
    win32gui.EnumWindows(cb, None)
    return hits[0] if hits else (None, None)


def picture(x, y, w, h):
    """The 16:9 picture inside a window: on a 16:10 screen (2560x1600) the game puts black bars above and below it."""
    pw, ph = min(w, round(h * 16 / 9)), min(h, round(w * 9 / 16))
    return (x, y, w, h) if w - pw < 3 and h - ph < 3 else (x + (w - pw) // 2, y + (h - ph) // 2, pw, ph)


def client_rect(hwnd):
    import win32gui
    l, t, r, b = win32gui.GetClientRect(hwnd)
    x, y = win32gui.ClientToScreen(hwnd, (l, t))
    return picture(x, y, r - l, b - t)


def grab(sct, rect) -> np.ndarray:
    x, y, w, h = rect
    img = np.array(sct.grab({"left": x, "top": y, "width": w, "height": h}))
    return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)


class Overlay:
    """Topmost, click-through, non-activating text panel (never takes focus from the game)."""

    COLORS = {"draw": "#f5d000", "stand": "#4fc3f7", "wait": "#9e9e9e"}

    def __init__(self):
        import tkinter as tk
        self.tk = tk
        self.root = tk.Tk()
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.configure(bg="black")
        self.root.attributes("-transparentcolor", "black")
        self.label = tk.Label(self.root, text="", fg="white", bg="black", font=("Microsoft YaHei UI", 20, "bold"),
                              justify="right")
        self.label.pack()
        self.sub = tk.Label(self.root, text="", fg="#dddddd", bg="black", font=("Microsoft YaHei UI", 11),
                            justify="right")
        self.sub.pack()
        self._pass_through(self.root)
        self.corner = None  # the autoplay status, only made when asked for

    @staticmethod
    def _pass_through(win):
        win.update_idletasks()
        import win32con
        import win32gui
        hwnd = int(win.wm_frame(), 16)
        ex = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
        ex |= win32con.WS_EX_LAYERED | win32con.WS_EX_TRANSPARENT | win32con.WS_EX_NOACTIVATE | win32con.WS_EX_TOOLWINDOW
        win32gui.SetWindowLong(hwnd, win32con.GWL_EXSTYLE, ex)

    def badge(self, rect, text):
        """A small status line at the top of the game, left of the timer; empty text hides it."""
        if self.corner is None:
            top = self.tk.Toplevel(self.root)
            top.overrideredirect(True)
            top.attributes("-topmost", True)
            top.configure(bg="black")
            top.attributes("-transparentcolor", "black")
            self.corner_text = self.tk.Label(top, fg="#ffffff", bg="#202020", font=("Microsoft YaHei UI", 11), padx=8, pady=2)
            self.corner_text.pack()
            self._pass_through(top)
            self.corner = top
        if not text:
            self.corner.withdraw()
        else:
            self.corner_text.config(text=text)
            self.corner.geometry(f"+{rect[0] + int(rect[2] * 0.52)}+{rect[1] + int(rect[3] * 0.965)}")
            self.corner.deiconify()
        self.corner.update()

    def show(self, rect, adv):
        x, y, w, h = rect
        text = {"draw": "建议：抽牌", "stand": "建议：停牌", "wait": ""}[adv.action]
        self.label.config(text=text, fg=self.COLORS[adv.action])
        self.sub.config(text=adv.reason)
        self.root.update_idletasks()
        ow = self.root.winfo_reqwidth()
        self.root.geometry(f"+{x + int(w * 0.97) - ow}+{y + int(h * 0.72)}")
        self.root.update()

    def hide(self):
        self.label.config(text="")
        self.sub.config(text="")
        self.root.update()

    def show_at(self, rect, cx, cy, title, sub):
        x, y, w, h = rect
        self.label.config(text=title, fg="#f5d000")
        self.sub.config(text=sub)
        self.root.update_idletasks()
        ow = self.root.winfo_reqwidth()
        self.root.geometry(f"+{x + int(w * cx) - ow // 2}+{y + int(h * cy)}")
        self.root.update()

    def show_shop(self, rect, act, slot, text):
        x, y, w, h = rect
        self.label.config(text={"buy": "买这个 ↓", "refresh": "刷新 ↑", "end": "结束购买 ↑"}[act], fg="#f5d000")
        self.sub.config(text=text)
        self.root.update_idletasks()
        ow = self.root.winfo_reqwidth()
        if act == "buy":
            cx, cy = SLOT_X[slot], 0.19  # above the card even when it is lifted by a click
        elif act == "refresh":
            cx, cy = 0.79, 0.20
        else:
            cx, cy = 0.90, 0.20
        self.root.geometry(f"+{x + int(w * cx) - ow // 2}+{y + int(h * cy)}")
        self.root.update()


class Recorder:
    """What the helper saw and said, to work out results and mistakes afterwards: small frames and one line per new advice.

    Only the mini-game is kept. Its result screens are not recognised, so frames go on for a while after the last known one.
    """

    EVERY, AFTER, WIDTH, LIMIT = 2.0, 60.0, 1280, 12000  # seconds, seconds, pixels, frames (about 1.5 GB)

    def __init__(self, folder: Path, clock=time.time):
        self.dir = folder / time.strftime("%Y%m%d-%H%M%S")
        self.clock, self.log = clock, None
        self.last, self.seen, self.saved, self.count = None, -1e9, -1e9, 0
        self.match = 1
        self.rounds = 0           # the last round of this match that was seen on the table
        self.placed = False       # the place in this match is written down
        self.table, self.result, self.reading = None, None, None  # the last player page; the last round and who else played it

    def __call__(self, kind, adv, info, img, panel=None):
        now = self.clock()
        screen = getattr(info, "screen", kind)
        if screen == "table":  # what was read, so that a match can be replayed without its pictures
            self.rounds = info.round or self.rounds
            info = json.dumps({"round": info.round, "points": info.points, "caps": info.caps, "extras": info.extras,
                               "stood": sorted(info.stood), "hand": " ".join(map(str, info.hand)), "pile": info.pile},
                              ensure_ascii=False)
        elif kind == "table":
            info = screen
        if screen != "unknown":
            self.seen = now
        if now - self.seen > self.AFTER or self.count >= self.LIMIT:
            return
        line = (kind, repr(adv), str(info))
        fresh = line != self.last
        if not fresh and now - self.saved < self.EVERY:
            return
        if self.log is None:
            self.dir.mkdir(parents=True, exist_ok=True)
            self.log = open(self.dir / "advice.jsonl", "a", encoding="utf-8")
        name = f"{self.count:05d}.jpg"
        small = cv2.resize(img, (self.WIDTH, round(img.shape[0] * self.WIDTH / img.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tofile(str(self.dir / name))
        self.count, self.saved = self.count + 1, now
        if fresh:
            self.last = line
            entry = {"t": round(now, 1), "frame": name, "kind": kind, "screen": screen, "advice": line[1], "info": line[2]}
            if kind == "shop" and panel is not None:
                entry["panel"] = {k: getattr(panel, k) for k in ("round", "gold", "cap", "extra", "hp", "n_bless", "deck", "refresh")}
            self.log.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self.log.flush()


    def page(self, found):
        """Decks and blessings of all players, as their public pages show them, into players.jsonl."""
        if self.log is None or found is None or found == self.table:
            return
        self.table = found
        with open(self.dir / "players.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": round(self.clock(), 1), **found}, ensure_ascii=False) + "\n")

    def round_result(self, reader, img):
        """Points, carrots and gold of everybody, once a round, into rounds.jsonl."""
        r = read_summary(reader, img) if self.log is not None else None
        twice, self.reading = r is not None and r == self.reading, r
        whole = r is not None and len(r["rows"]) >= (self.result[2] if self.result and self.result[0] < r["round"] else 4)
        if not (twice or whole):      # the rows come in one after another
            return None
        if len(r["rows"]) < (4 if r["round"] == 1 else 2):
            return None
        ids = {x["id"] for x in r["rows"] if not x["me"]}
        if self.result is not None:
            rnd, others, alive = self.result
            if ids & others and r["round"] >= rnd:       # still the same match; names are misread now and then
                if r["round"] == rnd or len(r["rows"]) < alive:
                    return None
            else:
                self.next_match()
        self.result = (r["round"], ids, sum(not x["out"] for x in r["rows"]))
        line = {"t": round(self.clock(), 1), "match": self.match, **r}
        with open(self.dir / "rounds.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        me = next((x for x in r["rows"] if x["me"]), None)
        others = sum(not x["out"] and x["hp"] != 0 for x in r["rows"] if not x["me"])
        if me and (me["out"] or (others == 0)):
            self.place(1 + others if me["out"] else 1, r["round"])
        return r

    def next_match(self):
        self.match, self.placed, self.result, self.reading, self.rounds = self.match + 1, False, None, None, 0

    def place(self, place, rounds):
        if self.placed or self.log is None:
            return
        self.placed = True
        print(f"第 {self.match} 局：第 {place} 名（打到第 {rounds} 轮）", flush=True)
        with open(self.dir.parent / "matches.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": round(self.clock(), 1), "run": self.dir.name, "match": self.match, "place": place,
                                "rounds": rounds}) + "\n")

    def match_result(self, reader, img):
        """The page after a match: it has the last word on the place, and what follows is another match."""
        place = read_result(reader, img) if self.rounds or self.result or self.placed else None
        if place:
            self.place(place, max(self.rounds, self.result[0] if self.result else 0))
        if place is not None:
            self.next_match()
        return place


def run_live(args):
    import mss
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    reader = Reader()
    net, src = load_net(args.policy)
    print("商店策略：", src, flush=True)
    hwnd, title = find_window()
    if not hwnd and args.wait:
        print("等游戏窗口出现……", flush=True)
        while not hwnd:
            time.sleep(2)
            hwnd, title = find_window()
    if not hwnd:
        print("没找到游戏窗口（标题含：" + " / ".join(TITLES) + "）。用 --title 指定。")
        return 1
    print("跟随窗口：", title, flush=True)
    record = Recorder(ROOT / "runs" / "record") if args.record else None
    step = Step(reader, Tracker(), ShopMemory(MEMORY), net, DeckMemory(DECK), load_brain())
    ov = Overlay()
    pilot = Pilot(Mouse(), reader, args.train, args.match, args.games) if args.auto or args.train or args.match else None
    if pilot:
        watch_hotkey(pilot.toggle, threading.Event())
        print("自动打：按 Ctrl+F9 开始，再按一次停。", flush=True)
    said = ""
    with mss.mss() as sct:
        import win32gui
        while True:
            if not win32gui.IsWindow(hwnd):
                print("游戏窗口已关闭")
                return 0
            if win32gui.GetForegroundWindow() != hwnd:
                ov.hide()  # game not in front: the screen region shows another window
                if pilot:
                    ov.badge((0, 0, 0, 0), "")
                time.sleep(args.interval)
                continue
            rect, shot = client_rect(hwnd), time.time()
            img = grab(sct, rect)
            if img.shape[1] / img.shape[0] < 1.70:
                print("警告：画面不是 16:9，识别位置会偏", flush=True)
            step.seat = pilot.survey.seat if pilot else None
            kind, adv, info = step(img)
            if record:
                record(kind, adv, info, img, step.last_shop)
                if kind == "deck":
                    record.page(step.found)
                if getattr(info, "screen", kind) == "summary":
                    result = record.round_result(reader, img)
                elif getattr(info, "screen", kind) == "unknown":
                    if record.match_result(reader, img):
                        step.mem.new_match()
                if getattr(info, "screen", kind) == "summary":
                    if pilot and result and any(r["me"] and r["out"] for r in result["rows"]):
                        pilot.out = True
            if pilot:
                ov.badge(rect, pilot.step(rect, kind, adv, info, step.plan, img, step.page, shot,
                                          lambda: grab(sct, rect)))
            if adv is None:
                ov.hide()
            elif kind == "shop":
                ov.show_shop(rect, *adv)
            elif kind in ("pick", "deck"):
                ov.show_at(rect, *adv)
            else:
                ov.show(rect, adv)
            if args.verbose and kind + repr(adv) != said:
                said = kind + repr(adv)
                print(kind, adv, info, flush=True)
            time.sleep(args.interval)


def run_replay(args):
    reader = Reader()
    tr = Tracker()
    if args.replay.lower().endswith((".png", ".jpg", ".webp")) or Path(args.replay).is_dir():
        net, src = load_net(args.policy)
        print("商店策略：", src)
        step = Step(reader, tr, ShopMemory(ROOT / "runs" / "replay_memory.json"), net)
        files = sorted(Path(args.replay).glob("*.png")) if Path(args.replay).is_dir() else [Path(args.replay)]
        for f in files:
            kind, adv, info = step(cv2.imread(str(f)))
            if kind == "table":
                print(f.name, kind, adv.action, adv.reason)
            else:
                print(f.name, kind, adv, info)
        print("牌库记录：", step.deck.summary())
        return
    cap = cv2.VideoCapture(args.replay)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    t = args.start
    while True:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, img = cap.read()
        if not ok:
            break
        st = tr.update(reader.read_table(img))
        adv = advise(st)
        if st.screen == "table":
            print(f"{t:6.1f}s pts={st.points} cap={st.caps} stood={st.stood} pb={st.bust_prob} -> "
                  f"{adv.action} | {adv.reason}", flush=True)
        t += args.step
        if args.end and t > args.end:
            break


def run_shot(args):
    import mss
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    hwnd, title = find_window()
    if not hwnd:
        print("没找到游戏窗口")
        return 1
    out = ROOT / "captures" / "live"
    out.mkdir(parents=True, exist_ok=True)
    with mss.mss() as sct:
        for i in range(args.count):
            img = grab(sct, client_rect(hwnd))
            path = out / f"{time.strftime('%H%M%S')}_{i}.png"
            cv2.imwrite(str(path), img)
            print(path, img.shape)
            time.sleep(args.interval)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay")
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--end", type=float, default=0)
    ap.add_argument("--step", type=float, default=2.0)
    ap.add_argument("--shot", action="store_true")
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--interval", type=float, default=0.7)
    ap.add_argument("--title", action="append")
    ap.add_argument("--policy", default=SHOP_POLICY, help="strong (rule bot) or a run name such as ppo4")
    ap.add_argument("--wait", action="store_true", help="wait for the game window instead of giving up")
    ap.add_argument("--record", action="store_true", help="keep frames and advice in runs/record/")
    ap.add_argument("--auto", action="store_true", help="let Ctrl+F9 hand the mouse to the helper (needs administrator rights)")
    ap.add_argument("--train", action="store_true", help="play match after match in the training mode, at once")
    ap.add_argument("--match", action="store_true", help="play match after match against people, at once")
    ap.add_argument("--games", type=int, help="with --train or --match: stop after so many matches")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    if args.title:
        global TITLES
        TITLES = tuple(args.title)
    if args.replay:
        return run_replay(args)
    if args.shot:
        return run_shot(args)
    return run_live(args)


if __name__ == "__main__":
    # Before wb/native.py is loaded: actor4 and value9 learned, and were measured, with the cards of 一即为三 not counting
    # as gained (docs/RULES.md 7.1 has no proof either way). Not on import, which would change the rules for whoever imports.
    os.environ.setdefault("WITCH_TEMP", "0")
    sys.exit(main() or 0)
