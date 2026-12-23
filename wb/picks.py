"""Pack picks (choose 1 of 3 cards) and card changes (choose 1 of 7 cards + 1 effect): reading and advice."""
from __future__ import annotations

import dataclasses
import re

import numpy as np

from .cardvision import (ROI_PACK, SeenCard, card_region, parse_rank, read_cards, read_change, read_effects)
from .cards import BACK, NONE, Card
from .vision import crop

SUIT_TITLE = (0.500, 0.131, 0.080, 0.030)      # 「请选择1个花色」, after buying “变形”, “汇聚”, “壮大” or “分支”
SUIT_X = (0.2365, 0.412, 0.5875, 0.763)         # the four cards: spades, hearts, clubs, diamonds
SUIT_COUNT_X = (0.501, 0.529, 0.559, 0.587)     # how many of each my deck has
PACK_TITLE = (0.500, 0.143, 0.200, 0.035)      # 「请选择1张牌放入牌库」
PACK_COUNT = (0.500, 0.183, 0.120, 0.040)      # 「已选择 0/1」
CHANGE_TITLE = (0.140, 0.165, 0.170, 0.040)    # 「卡牌变化（4选1）」
DECK_BOX = (0.480, 0.889, 0.035, 0.040)        # 牌库 counter, bottom bar
EFFECT_NAME = {"E1": "附术·多彩", "E2": "附术·黄金", "E3": "附术·回溯", "E4": "附术·王国", "Rank7": "变为7点",
               "Ace": "变为A", "Delete": "删除", "S0": "变为黑桃", "S1": "变为红桃", "S2": "变为梅花", "S3": "变为方片"}


def screen_kind(reader, img) -> str | None:
    if "牌库" in reader.text(crop(img, PACK_TITLE, 1.5)):
        return "pack"
    if "变化" in reader.text(crop(img, CHANGE_TITLE, 1.5)):
        return "change"
    if "花色" in reader.text(crop(img, SUIT_TITLE, 1.5)):
        return "suit"
    return None


def read_back(reader, img) -> tuple[bool, int | None]:
    """(whether the game asks to keep or throw away the 回溯 card I just drew, its rank). It asks for about ten seconds."""
    H, W = img.shape[:2]
    part = lambda x0, x1, y0, y1: np.median(img[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)].reshape(-1, 3), axis=0)
    left, right = part(0.155, 0.185, 0.30, 0.70), part(0.60, 0.80, 0.60, 0.70)      # a grey half and a black one
    if not (150 < left.mean() < 200 and np.ptp(left) < 12 and right.mean() < 30):
        return False, None
    if "附术" not in reader.text(crop(img, (0.155, 0.552, 0.118, 0.040), 1.5)):
        return False, None
    ranks = (parse_rank(reader.text(crop(img, (0.4530, 0.467, 0.052, 0.088), s))) for s in (0.6, 1.0, 0.4))
    return True, next((r for r in ranks if r), None)


def keep_back(points: int, cap: int, hand, rank: int | None, owned=()) -> bool:
    """Keep the 回溯 card? hand: ranks I held before, worth `points`. Not if it busts me, and not if an ace falls from
    11 to 1 and I end up with less. Unknown: keep it, as the game does when the time is over."""
    if rank is None:
        return True
    ten = 10 if "R32" in owned and rank <= 10 else 0
    low = sum(min(10, r) for r in hand)
    aces = sum(r == 1 for r in hand)
    if points < low or (points - low) % 10 or (points - low) // 10 > aces and "R32" not in owned:
        low, aces = points, 0                   # the hand was not read right
    low, aces = low + min(10, rank) + ten, aces + (rank == 1)
    if "R32" in owned:                          # ten more for every number, also for those before
        low = max(low, points + min(10, rank) + ten - 10 * aces)
    if low > cap:
        return False
    return low + 10 * min(aces, (cap - low) // 10) >= points


def read_suits(reader, img) -> tuple[str | None, list[int | None]]:
    """(the blessing that asks for a suit, cards of each suit in my deck)."""
    from .engine import BLESSINGS, SUIT_CHOICE
    name = reader.text(crop(img, (0.076, 0.092, 0.040, 0.028), 1.5))
    who = next((b for b in SUIT_CHOICE if BLESSINGS[b].strip("“”") in name), None)
    return who, [reader.small(img, (x, 0.780, 0.012, 0.034)) for x in SUIT_COUNT_X]


def choose_suit(counts, deck_cards) -> int:
    """The suit my deck has most of. deck_cards: used for counts that could not be read."""
    known = [sum(c.suit == s for c in deck_cards) for s in range(4)]
    return max(range(4), key=lambda s: (known[s] if counts[s] is None else counts[s], known[s]))


def to_card(c: SeenCard) -> Card:
    suit = c.suit if c.suit is not None else (1 if c.red else 0)
    return Card(c.rank, suit, BACK if c.ench == "back" else NONE)


def _player(owned, deck_cards):
    from .bots import suit_of
    from .engine import SUIT_CHOICE, Game
    g = Game([None] * 4, seed=0)
    p = g.players[0]
    p.blessings = list(owned)
    p.deck = list(deck_cards) or [Card(2 + i % 9, i % 4) for i in range(10)]
    for b in SUIT_CHOICE:
        if b in p.blessings:
            p.suit_pick[b] = suit_of(p)
    return g, p


def selected_count(reader, img) -> int | None:
    m = re.search(r"(\d)\s*/\s*\d", reader.text(crop(img, PACK_COUNT, 2.0)))
    return int(m.group(1)) if m else None


def changed_card(base_img, img, cards: list[SeenCard]) -> SeenCard | None:
    """The card whose face changed most between the 0/1 frame and the 1/1 frame is the one the user picked."""
    best, bd = None, 0.0
    for c in cards:
        x0, y0, x1, y1 = card_region(c)
        a = base_img[max(0, y0):y1, max(0, x0):x1].astype(np.int16)
        b = img[max(0, y0):y1, max(0, x0):x1].astype(np.int16)
        if a.size == 0 or a.shape != b.shape:
            continue
        d = float(np.abs(a - b).mean())
        if d > bd:
            best, bd = c, d
    return best if bd > 4 else None


GIVE_UP = (0.942, 0.15, "放弃 ↑")  # just below the 「放弃」 button


def choose_pack(cards: list[SeenCard], owned, deck_cards) -> SeenCard | None:
    from .bots import StrongPolicy
    g, p = _player(owned, deck_cards)
    view = [to_card(c) for c in cards]
    pick = StrongPolicy().choose_pack(g, p, view)
    return next((c for c, v in zip(cards, view) if v is pick), None)


def advise_pack(cards: list[SeenCard], owned, deck_cards, W, H):
    if not cards:
        return None
    return show_pack(choose_pack(cards, owned, deck_cards), W, H)


def show_pack(best: SeenCard | None, W, H, text=None):
    """Where on the screen to put the advice on a pack, and its words."""
    if best is None:
        return *GIVE_UP, text or "三张都会拖累牌库"
    cx = (best.x + 0.8 * best.h) / W
    cy = max(0.02, (best.y - 0.9 * best.h) / H)
    return cx, cy, "选这张 ↓", text or f"选 {best}"


def choose_change(cards: list[SeenCard], effects, owned, deck_cards) -> tuple[SeenCard | None, str | None]:
    from .bots import StrongPolicy
    g, p = _player(owned, deck_cards)
    view = [to_card(c) for c in cards]
    card, eff = StrongPolicy().choose_free_change(g, p, view, [e for e, _ in effects])
    return next((c for c, v in zip(cards, view) if v is card), None), eff


def advise_change(cards: list[SeenCard], effects, owned, deck_cards, W, H):
    if not cards or not effects:
        return None
    return show_change(*choose_change(cards, effects, owned, deck_cards), W, H)


REFUSED = (0.883, 0.840, 0.18, 0.035)   # 「当前卡牌不可应用」 over the confirm button


def refused(reader, img) -> bool:
    """The game will not apply the chosen effect to the chosen card."""
    return "不可" in reader.text(crop(img, REFUSED, 1.5))


def as_changed(c: SeenCard, eff: str) -> SeenCard | None:
    """The card as it must be when the game refuses `eff` on it: it is that already, and was read wrong. None when a
    refusal says nothing about the card (a deletion)."""
    if eff in ("S0", "S1", "S2", "S3"):
        suit = int(eff[1])
        return dataclasses.replace(c, suit=suit, red=suit in (1, 3))
    if eff in ("E1", "E2", "E3", "E4"):
        return dataclasses.replace(c, ench="back" if eff == "E3" else "other")
    if eff in ("Rank7", "Ace"):
        return dataclasses.replace(c, rank=7 if eff == "Rank7" else 1)
    return None


def show_change(c: SeenCard | None, eff, W, H, text=None):
    if c is None:
        return *GIVE_UP, text or "没有值得做的变化"
    cx = (c.x + 0.8 * c.h) / W
    cy = max(0.02, (c.y - 0.75 * c.h) / H)
    return cx, cy, f"选这张 ↓ + {EFFECT_NAME.get(eff, eff)}", text or f"把 {c} {EFFECT_NAME.get(eff, eff)}"


def read_pack(reader, img):
    return read_cards(reader, img, ROI_PACK)


__all__ = ["screen_kind", "read_pack", "read_change", "read_effects", "advise_pack", "advise_change",
           "selected_count", "changed_card", "DECK_BOX"]
