"""Plays for the event's tasks before it plays to win: a number of bombs or rockets, and a number of wins as the landlord.
What has been done is counted in the matches that were written down (games.jsonl), only those against people: the training mode
does not count in the game either."""
from __future__ import annotations

import json
from pathlib import Path

from .book import Book, is_bomb
from .endgame import sure_win
from .rules import LANDLORD, NONE, cards, legal, show


class Tasks:
    NEAR = 7            # a player with so few cards may go out with the next play

    def __init__(self, path, since: str, bombs: int = 0, lords: int = 0, mode: str = "match"):
        self.path, self.since, self.bombs, self.lords, self.mode = Path(path), since, bombs, lords, mode

    def count(self) -> tuple[int, int]:
        """(bombs and rockets I have played, matches I have won as the landlord) since then."""
        games = [json.loads(x) for x in open(self.path, encoding="utf-8")] if self.path.exists() else []
        games = [g for g in games if g["mode"] == self.mode and g["start"] >= self.since]
        return (sum(is_bomb(cards(p["cards"])) for g in games for p in g["plays"] if p["by"] == "me" and p["cards"] not in ("-", "不出")),
                sum(bool(g["won"]) and g["landlord"] == "me" for g in games))

    def done(self) -> bool:
        bombs, lords = self.count()
        return bombs >= self.bombs and lords >= self.lords

    def text(self) -> str:
        bombs, lords = self.count()
        return "，".join(t for t, n in ((f"炸弹 {min(bombs, self.bombs)}/{self.bombs}", self.bombs),
                                       (f"军阀获胜 {min(lords, self.lords)}/{self.lords}", self.lords)) if n)

    def wants_lord(self) -> bool:
        return self.count()[1] < self.lords

    def wants_bomb(self, book: Book) -> bool:
        return self.count()[0] + sum(is_bomb(m) for m in book.log[book.role::3] if sum(m)) < self.bombs

    def pick(self, book: Book, banned, choose):
        """(play, why) while a bomb is still wanted and I hold one, else None: the bomb is not broken up, it answers every play
        of the other side that nothing else beats, and it goes out in time before the match can end."""
        hand, rival = book.hand, book.rival
        held = [m for m in legal(hand) if is_bomb(m)]
        if not held:
            return None
        now = [m for m in legal(hand, rival) if sum(m) and is_bomb(m) and m not in banned]
        now.sort(key=lambda m: (sum(m) == 2, m[::-1]))        # the smallest one first, the two jokers last
        row = sure_win(book)
        if row and row[0] not in banned and any(is_bomb(m) for m in row):
            return row[0], "必赢，带着炸弹走完：" + " → ".join(show(m) for m in row)
        last = next((i for i in range(len(book.log) - 1, max(-1, len(book.log) - 3), -1) if sum(book.log[i])), None)
        enemy = last is not None and sum(rival) and (book.role == LANDLORD or last % 3 == LANDLORD)
        near = min(book.left(r) for r in range(3) if r != book.role) <= self.NEAR or sum(hand) - min(map(sum, held)) <= 2
        if now and near:
            return now[0], "任务：这局快完了，先把炸弹打出去"
        broken = {m for m in legal(hand, rival) if sum(m) and not is_bomb(m)
                  and not any(all(h - x >= y for h, x, y in zip(hand, m, k)) for k in held)}
        got = choose(book, set(banned) | broken | set(now))
        if now and enemy and (not got or got[0][0] == NONE):
            return now[0], "任务：炸掉对手这手"
        return (got[0][0], f"{got[0][1]:.0%}，留着炸弹做任务") if got else None
