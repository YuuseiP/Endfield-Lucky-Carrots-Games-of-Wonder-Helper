"""Wins that nobody can stop: the hand goes out in plays that the cards still outside cannot beat, bombs included.

The network only learned to win, not to win at once: with A A A 6 it may play the three aces first and the 6 afterwards."""
from __future__ import annotations

from .rules import legal, sub


def sure_win(book, budget: int = 4000):
    """The plays that empty my hand, the first one to be played now, or None when no such row is known."""
    unseen, most = book.unseen, max(book.left(r) for r in range(3) if r != book.role)
    safe, lost, left = {}, set(), [budget]

    def unbeaten(mv) -> bool:
        if mv not in safe:
            safe[mv] = not any(0 < sum(m) <= most for m in legal(unseen, mv))
        return safe[mv]

    def row(hand, rival):
        key = hand, rival
        if key in lost or left[0] <= 0:
            return None
        left[0] -= 1
        plays = sorted((m for m in legal(hand, rival) if sum(m)), key=sum, reverse=True)
        for m in plays:
            if sum(m) == sum(hand):
                return [m]
        for m in plays:
            if unbeaten(m):
                rest = row(sub(hand, m), NOTHING)
                if rest:
                    return [m, *rest]
        lost.add(key)
        return None
    return row(book.hand, book.rival)


NOTHING = (0,) * 15
