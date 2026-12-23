"""Advice for the picture on the screen, and the clicks that carry it out."""
from __future__ import annotations

from dataclasses import dataclass

from .bid import Bidder
from .endgame import sure_win
from .net import Player
from .rules import CHINESE, LANDLORD, NAMES, NONE, kind, show
from .table import ME, PASS, TAKE, Eyes, View
from .watch import Watch

PLAY, NO, HINT = (0.875, 0.913), (0.080, 0.913), (0.696, 0.914)      # right button, left button, the lamp


@dataclass
class Advice:
    what: str              # take | give up | play | pass | hint
    move: tuple | None     # the cards of a play
    title: str
    text: str


def outside(book) -> str:
    """The card counter: what the other two still hold, high cards first."""
    u = book.unseen
    return " ".join(NAMES[r] + (f"×{u[r]}" if u[r] > 1 else "") for r in range(14, -1, -1) if u[r])


class Helper:
    def __init__(self, glyphs, player=None, bidder=None, tasks=None):
        self.tasks = tasks              # what is wanted more than to win, see tasks.py
        self.eyes, self.watch = Eyes(glyphs), Watch()
        self.player, self.bidder = player or Player(), bidder or Bidder()
        self.known = (None, None)       # (situation, its advice)
        self.banned = {}                # number of the play -> plays the game would not take
        self.puzzled = 0                # pictures of my turn in a row that could not be made out

    def __call__(self, img) -> tuple[View | None, Advice | None]:
        v = self.eyes(img)
        if v is None:
            return None, None
        self.watch(v)
        b = self.watch.book
        if b is None:
            self.banned = {}
        if v.my_bid:
            hand = v.cards if v.cards and sum(v.cards) == 17 else self.watch.first
            if hand is None:
                return v, None
            said = "".join(sorted({TAKE: "T", PASS: "P"}[self.watch.bids[s]] for s in (1, 2) if s in self.watch.bids))
            take, a, f = self.bidder(hand, said)
            text = f"当军阀胜率约 {a:.0%}，当农民约 {f:.0%}"
            if not take and self.tasks and self.tasks.wants_lord():
                take, text = True, text + "，任务要当军阀"
            return v, Advice("take" if take else "give up", None, "夺权" if take else "放弃", text)
        if not v.my_play:
            self.puzzled = 0
            return v, None
        if v.no_play:
            return v, Advice("pass", NONE, "不出", "游戏提示：无牌可出")
        if b is None or b.turn != b.role or b.over is not None or (v.cards and sum(v.cards) != sum(b.hand)):
            self.puzzled += 1
            return v, Advice("hint", None, "看游戏提示", "这一局没记全") if self.puzzled > 10 else None
        self.puzzled = 0
        n = len(b.log)
        key = (n, b.start, len(self.banned.get(n, ())))
        if key != self.known[0]:
            self.known = key, self._decide(b, self.banned.get(n, ()))
        return v, self.known[1]

    def _decide(self, b, banned):
        if self.tasks and self.tasks.wants_bomb(b):
            got = self.tasks.pick(b, banned, self.player.choose)
            if got:
                mv, why = got
                name = f"出 {show(mv)}（{CHINESE[kind(mv).name]}）" if sum(mv) else "不出"
                return Advice("play" if sum(mv) else "pass", mv, name, why + "\n外面还有 " + outside(b))
        row = sure_win(b)
        if row and row[0] not in banned:
            mv = row[0]
            text = "必赢：" + " → ".join(show(m) for m in row) if len(row) > 1 else "一手出完"
            return Advice("play", mv, f"出 {show(mv)}（{CHINESE[kind(mv).name]}）", text + "\n外面还有 " + outside(b))
        got = self.player.choose(b, banned)
        if not got:
            return Advice("hint", None, "看游戏提示", "没有可出的牌型")
        (mv, share), rest = got[0], got[1:]
        lines = [f"{share:.0%}" + "".join(f"，{show(m)} {p:.0%}" for m, p in rest)]
        lines.append("外面还有 " + outside(b))
        if b.role != LANDLORD and sum(b.landlord_has):
            lines.append("军阀还拿着底牌 " + show(b.landlord_has))
        if not sum(mv):
            return Advice("pass", mv, "不出", "\n".join(lines))
        return Advice("play", mv, f"出 {show(mv)}（{CHINESE[kind(mv).name]}）", "\n".join(lines))

    def refused(self, mv):
        self.banned.setdefault(len(self.watch.book.log), set()).add(mv)


def toggles(v: View, move) -> list:
    """The cards to click so that exactly this play is chosen."""
    out = []
    for r in range(15):
        same = [c for c in v.hand if c.rank == r]
        up = [c for c in same if c.up]
        out += up[move[r]:] if len(up) > move[r] else [c for c in same if not c.up][:move[r] - len(up)]
    return out


__all__ = ["Advice", "Helper", "toggles", "PLAY", "NO", "HINT", "ME"]
