"""Card model for Witch Brawl (巫数乱斗)."""
from __future__ import annotations

import random
from dataclasses import dataclass, field

SPADE, HEART, CLUB, DIAMOND = range(4)
SUITS = (SPADE, HEART, CLUB, DIAMOND)
SUIT_NAMES = ("黑桃", "红桃", "梅花", "方片")
RED = (HEART, DIAMOND)
BLACK = (SPADE, CLUB)

# enchantments
NONE, COLORFUL, GOLD, BACK, ROYAL = range(5)
ENCH_NAMES = ("", "多彩", "黄金", "回溯", "王国")
ENCHANTS = (COLORFUL, GOLD, BACK, ROYAL)

RANK_NAMES = {1: "A", 11: "J", 12: "Q", 13: "K"}

_uid = 0


def _next_uid() -> int:
    global _uid
    _uid += 1
    return _uid


@dataclass(eq=False)
class Card:
    rank: int  # 1 = A, 2..10 number, 11..13 face
    suit: int
    ench: int = NONE
    temp: bool = False  # 一即为三 temporary card, removed at round end
    uid: int = field(default_factory=_next_uid)

    @property
    def is_ace(self) -> bool:
        return self.rank == 1

    @property
    def is_number(self) -> bool:
        return 2 <= self.rank <= 10

    @property
    def is_face(self) -> bool:
        return self.rank >= 11

    @property
    def base_value(self) -> int:
        """Value with A counted as 1."""
        if self.rank == 1:
            return 1
        if self.rank >= 11:
            return 10
        return self.rank

    def has_suit(self, s: int) -> bool:
        return self.ench == COLORFUL or self.suit == s

    def copy(self) -> "Card":
        return Card(self.rank, self.suit, self.ench, self.temp)

    def __repr__(self) -> str:
        r = RANK_NAMES.get(self.rank, str(self.rank))
        e = ENCH_NAMES[self.ench]
        return f"{SUIT_NAMES[self.suit]}{r}{'[' + e + ']' if e else ''}{'(临)' if self.temp else ''}"


def full_deck() -> list[Card]:
    return [Card(r, s) for s in SUITS for r in range(1, 14)]


def random_card(rng: random.Random, ranks=range(1, 14), suits=SUITS, ench: int | None = None) -> Card:
    c = Card(rng.choice(list(ranks)), rng.choice(list(suits)))
    if ench is not None:
        c.ench = ench
    return c


def set_number(card: Card, value: int) -> None:
    """Change a number card's value (2..10). Faces/Aces untouched unless explicitly made a number."""
    card.rank = max(2, min(10, value))
