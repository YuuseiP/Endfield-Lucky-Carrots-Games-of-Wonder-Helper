"""Remember my persistent deck across a match from everything the screen shows.

Sources: my hand on the table each round, the 7-card view of change items, pack picks, deck-size counters.
Identity of a card is (rank, colour, suit, enchant); suit may be unknown when a badge covers it.
"""
from __future__ import annotations

import json
from pathlib import Path

from .cards import BACK, NONE, Card
from .cardvision import SeenCard

GENERIC = {r: 4 for r in range(1, 14)}  # rank distribution of a fresh 52-card deck


def _same(a: dict, c: SeenCard) -> bool:
    if a["rank"] != c.rank or a["red"] != c.red:
        return False
    return a["suit"] is None or c.suit is None or a["suit"] == c.suit


class DeckMemory:
    def __init__(self, path: Path):
        self.path = path
        self.cards: list[dict] = []   # {rank, suit, red, ench, seen}
        self.size: int | None = None
        self.round = 0
        self.lower = 0          # frames in a row that say an earlier round
        self.pack_view: list[SeenCard] = []
        self.pack_pick: SeenCard | None = None
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            self.cards, self.size, self.round = d.get("cards", []), d.get("size"), d.get("round", 0)

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"cards": self.cards, "size": self.size, "round": self.round},
                                        ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------ lifecycle
    def set_round(self, r: int | None):
        if r is None:
            return
        self.lower = self.lower + 1 if r < self.round else 0
        if 0 < self.lower < 3:      # one misread number is no new match
            return
        if self.lower:
            self.cards, self.size = [], None
        self.round, self.lower = r, 0

    def set_size(self, n: int | None):
        if n is None or not (1 <= n <= 80) or n == self.size:
            return
        if self.size is not None and n == self.size + 1 and self.pack_pick is not None:
            self.observe([self.pack_pick])  # the pack pick just landed in the deck
        self.pack_pick = None
        self.size = n
        self._trim()
        self.save()

    # ------------------------------------------------------------ observations
    def replace(self, seen: list[SeenCard]):
        """The whole deck, read from my own deck page. "?" keeps the enchantment remembered for that card."""
        old, cards = list(self.cards), []
        for c in seen:
            hit = next((a for a in old if _same(a, c)), None)
            if hit is not None:
                old.remove(hit)
            ench = (hit["ench"] if hit is not None else None) if c.ench in ("?", "gone") else c.ench
            cards.append({"rank": c.rank, "suit": c.suit, "red": c.red, "ench": ench, "seen": self.round})
        self.cards, self.size, self.pack_pick = cards, len(cards), None
        self.save()

    def observe(self, seen: list[SeenCard]):
        """Cards seen together are distinct physical cards of my deck."""
        used: set[int] = set()
        for c in seen:
            hit = None
            for i, a in enumerate(self.cards):
                if i not in used and _same(a, c):
                    hit = i
                    break
            if hit is None:
                self.cards.append({"rank": c.rank, "suit": c.suit, "red": c.red, "ench": c.ench, "seen": self.round})
                used.add(len(self.cards) - 1)
            else:
                a = self.cards[hit]
                if a["suit"] is None and c.suit is not None:
                    a["suit"] = c.suit
                if c.ench is not None:
                    a["ench"] = c.ench
                a["seen"] = self.round
                used.add(hit)
        self._trim()
        self.save()

    def _trim(self):
        """A changed or deleted card leaves a stale entry; drop the least recently seen ones beyond the size."""
        if self.size is not None and len(self.cards) > self.size:
            self.cards.sort(key=lambda a: a["seen"], reverse=True)
            del self.cards[self.size:]

    # ------------------------------------------------------------ queries
    def as_cards(self) -> list[Card]:
        out = []
        for a in self.cards:
            suit = a["suit"] if a["suit"] is not None else (1 if a["red"] else 0)
            ench = BACK if a["ench"] == "back" else NONE
            out.append(Card(a["rank"], suit, ench))
        return out

    def draw_dist(self, hand: list[SeenCard], remaining: int | None) -> dict[int, float] | None:
        """Distribution of the next card's rank given the cards already in my hand this round.
        Unknown cards are filled from a fresh deck's distribution. None when nothing is known yet."""
        left = [a["rank"] for a in self.cards]
        for c in hand:
            for i, r in enumerate(left):
                if r == c.rank:
                    del left[i]
                    break
        if remaining is None:
            remaining = (self.size - len(hand)) if self.size is not None else None
        if not left:
            return None  # nothing known: the caller falls back to the game's own bust panel
        n_known = len(left) if remaining is None else min(len(left), remaining)
        n_unknown = 0 if remaining is None else max(0, remaining - n_known)
        if n_known + n_unknown == 0:
            return None
        dist: dict[int, float] = {}
        for r in left[:n_known]:
            dist[r] = dist.get(r, 0) + 1
        if n_unknown:
            tot = sum(GENERIC.values())
            for v, k in GENERIC.items():
                dist[v] = dist.get(v, 0) + n_unknown * k / tot
        s = sum(dist.values())
        return {v: k / s for v, k in dist.items()}

    def summary(self) -> str:
        from .cardvision import RANK_CHAR, SUIT_CHAR
        parts = []
        for a in sorted(self.cards, key=lambda a: a["rank"]):
            r = RANK_CHAR.get(a["rank"], str(a["rank"]))
            s = SUIT_CHAR[a["suit"]] if a["suit"] is not None else ("红" if a["red"] else "黑")
            parts.append(r + s)
        return f"{len(self.cards)}/{self.size if self.size else '?'} 张已知: " + " ".join(parts)
