"""Shop screen reading + purchase advice.

Layout calibrated on 16:9 captures (2000x1125 and 2560x1440 scale identically).
"""
from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .engine import BLESSINGS, EXTRA_BLESSINGS, SUIT_CHOICE, Offer
from . import glyphs as G
from .vision import SURE, crop, round_number

SLOT_X = (0.241, 0.404, 0.5675, 0.731, 0.894)
NAME_Y, NAME_W, NAME_H = 0.520, 0.135, 0.036
PRICES = {1, 2, 3, 6, 10}        # goods 1 or 2, main blessings 6 or 3, extra ones 10 or 6
PRICE_DX, PRICE_Y, PRICE_W, PRICE_H = 0.056, 0.682, 0.034, 0.040
DISCOUNT_DX, DISCOUNT_Y = 0.064, 0.310
MAX_HP = 10
SHOP_SECONDS = 90  # a visit closes after this; the timer at the top counts it down, also while a pack is open
LIFT_DY = -0.055  # selected card is drawn ~62px (of 1125) higher
BOXES = {
    "end": (0.946, 0.142, 0.08, 0.035),
    "round": (0.125, 0.041, 0.04, 0.035),
    "gold": (0.925, 0.039, 0.035, 0.035),
    "refresh": (0.758, 0.143, 0.025, 0.035),
    "cap": (0.095, 0.742, 0.03, 0.032),
    "extra": (0.094, 0.784, 0.03, 0.032),
    "hp": (0.035, 0.889, 0.05, 0.040),
    "bless": (0.155, 0.889, 0.015, 0.040),
    "deck": (0.480, 0.889, 0.035, 0.040),
    "timer": (0.442, 0.053, 0.035, 0.035),   # seconds until the shop closes; not shown while a pack is open
}

ITEM_NAMES = {
    "小牌牌包": "SmallCardPack", "大牌牌包": "LargeCardPack", "肖像牌牌包": "FaceCardPack",
    "附术牌包": "EnhancedCardPack", "黑桃牌牌包": "SpadesCardPack", "红桃牌牌包": "HeartsCardPack",
    "梅花牌牌包": "ClubsCardPack", "方片牌牌包": "DiamondsCardPack", "花色变化": "SuitCardChange",
    "变为黑桃": "SuitChange_Spades", "变为红桃": "SuitChange_Hearts", "变为梅花": "SuitChange_Clubs",
    "变为方片": "SuitChange_Diamonds", "附术变化": "EnhanceCardChange", "附术·多彩": "EnhanceChange_Colorful",
    "附术·黄金": "EnhanceChange_Mining", "附术·回溯": "EnhanceChange_TransBack", "附术·王国": "EnhanceChange_Royal",
    "随机变化": "FreeCardChange", "变为7点": "FreeChange_Rank7", "变为A": "FreeChange_Ace", "删除": "FreeChange_Delete",
}
BLESS_NAMES = {v.strip("“”\""): k for k, v in BLESSINGS.items()}
ALL_NAMES = {**{n: ("blessing", k) for n, k in BLESS_NAMES.items()}, **{n: ("item", k) for n, k in ITEM_NAMES.items()}}


def match_name(text: str):
    t = re.sub(r"[\s“”\"\[\]]", "", text)
    if not t:
        return None
    if t in ALL_NAMES:
        return ALL_NAMES[t]
    best = difflib.get_close_matches(t, list(ALL_NAMES), n=1, cutoff=0.5)
    return ALL_NAMES[best[0]] if best else None


@dataclass
class ShopState:
    round: int | None = None
    gold: int | None = None
    refresh: int | None = None
    cap: int | None = None
    extra: int | None = None
    hp: int | None = None
    n_bless: int | None = None
    deck: int | None = None
    slots: list = field(default_factory=list)  # [(kind, key, price, discounted) | None]
    left: int | None = None    # seconds on the timer at the top (SHOP_SECONDS when the shop opens)


def _int(t: str):
    m = re.search(r"\d+", t or "")
    return int(m.group()) if m else None


def _carrots(n: int | None) -> int | None:
    """Carrot points run from 0 to 10. A desktop pet over the row of carrots adds digits behind the real ones ("9" read
    as 96 or 900), and a value like that throws the shop policy off completely, so only the leading number is kept."""
    if n is None or n <= MAX_HP:
        return n
    first = int(str(n)[0])
    return MAX_HP if first == 1 else first


def _numbers(reader, img, *names) -> list[int | None]:
    return [G.number(t) for t in reader.glyphs.read(img, [BOXES[k] for k in names], SURE)]


def read_shop(reader, img) -> ShopState | None:
    if "结束" not in reader.text(crop(img, BOXES["end"], 1.5)):
        return None
    st = ShopState()
    label = reader.text(crop(img, BOXES["round"], 2.5))
    st.round = round_number(label) or _int(label)
    st.gold, st.refresh, st.cap, st.extra, st.n_bless, st.deck, left = _numbers(reader, img, "gold", "refresh", "cap", "extra", "bless", "deck",
                                                                                "timer")
    st.left = left if left is not None and left <= SHOP_SECONDS else None
    st.hp = _carrots(_int(reader.text(crop(img, BOXES["hp"], 2.5))))
    for x in SLOT_X:
        for dy in (0.0, LIFT_DY):  # a clicked (selected) card floats up by LIFT_DY
            hit = match_name(reader.text(crop(img, (x, NAME_Y + dy, NAME_W, NAME_H), 2.0)))
            if hit:
                break
        if not hit:
            st.slots.append(None)
            continue
        disc = "%" in reader.text(crop(img, (x + DISCOUNT_DX, DISCOUNT_Y + dy, 0.045, 0.032), 2.5))
        price = G.number(reader.glyphs.read(img, [(x + PRICE_DX, PRICE_Y + dy, PRICE_W, PRICE_H)], SURE)[0])
        price = price if price in PRICES else None        # it is on its way in; the next frame comes in a moment
        st.slots.append((hit[0], hit[1], price, disc))
    return st


class ShopMemory:
    """Remembers owned blessings across shop visits by watching which offered blessing disappears
    when the blessing count goes up. Persisted to disk so restarting the helper keeps the run."""

    def __init__(self, path: Path):
        self.path = path
        self.owned: list[str] = []
        self.suits: dict = {}   # blessing -> the suit chosen for it
        self.last_offers: list[str] = []
        self.due = False
        self.sold: list[str] = []   # the blessing that left the shelf alone; the counter may go up a frame later
        self.last_extra = None  # (extra blessing on the shelf, price, gold); the "4/4" counter leaves extras out
        self.last_count = 0
        self.last_round = 0
        self.lower = (0, None)  # frames in a row that say an earlier round, and whether with fewer blessings
        self.asked = None       # a suit chosen for a blessing whose name could not be read
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            self.owned, self.last_round, self.suits = d.get("owned", []), d.get("round", 0), d.get("suits", {})
            self.last_count = sum(b not in EXTRA_BLESSINGS for b in self.owned)

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"owned": self.owned, "round": self.last_round, "suits": self.suits}, ensure_ascii=False),
                             encoding="utf-8")

    def set_suit(self, blessing: str | None, suit: int):
        """The game asks for a suit right after the purchase, so the blessing is mine."""
        if blessing is None:
            self.asked = suit
            return
        if self.suits.get(blessing) == suit and blessing in self.owned:
            return
        self.suits[blessing] = suit
        if blessing not in self.owned:
            self.owned.append(blessing)
            self.last_count, self.sold = self.last_count + 1, []
        self.save()

    def set_owned(self, codes: list[str], all: bool = False):
        """My blessings as my own page lists them. Unless it was all of them, extra ones known before are kept."""
        kept = [] if all else [b for b in self.owned if b in EXTRA_BLESSINGS and b not in codes]
        self.owned = list(codes) + kept
        self.last_count = sum(b not in EXTRA_BLESSINGS for b in codes)
        if not self.owned:          # a match that has just begun: what the last one left would block update()
            self.last_round, self.asked = 0, None
            self.suits.clear()
        new = [b for b in codes if b in SUIT_CHOICE and b not in self.suits]
        if self.asked is not None and len(new) == 1:
            self.suits[new[0]], self.asked = self.asked, None
        self.save()

    def new_match(self):
        self.owned, self.last_count, self.last_offers, self.last_extra, self.sold = [], 0, [], None, []
        self.due, self.last_round, self.asked = False, 0, None
        self.suits.clear()          # the same dict is used by wb/brain.py
        self.save()

    def update(self, st: ShopState):
        if st.round is not None and st.round < self.last_round:
            # A new match, unless the number was misread while the shop faded out: then all my blessings would be forgotten.
            fewer = not self.owned or st.n_bless is not None and st.n_bless < self.last_count
            n, same = self.lower
            self.lower = (n + 1 if same == fewer else 1, fewer) if fewer or st.n_bless is not None else (0, None)
            if self.lower[0] < (2 if fewer else 4):
                return
            if fewer:
                self.new_match()    # else only the round was wrong
        self.lower = (0, None)
        if st.round is not None:
            self.last_round = st.round
        offered = [s[1] for s in st.slots if s and s[0] == "blessing"]
        gone = [b for b in self.last_offers if b not in offered and b not in self.owned]
        if gone and (offered or len(gone) == 1):       # one: sold; more: another shelf, or still being dealt
            self.sold = [b for b in gone if b not in EXTRA_BLESSINGS] if len(gone) == 1 else []
        if st.n_bless is not None and st.n_bless > self.last_count:
            if len(gone) == 1 or self.sold:
                self.owned += [b for b in (self.sold or gone) if b not in self.owned]
            else:
                self.due = st.n_bless - self.last_count == 1      # the counter went up first, the shelf follows
            self.last_count, self.sold = st.n_bless, []
        elif gone and self.due:
            self.owned += self.sold
            self.sold, self.due = [], False
        self.last_offers = offered or self.last_offers
        extra = next(((s[1], s[2], st.gold) for s in st.slots if s and s[1] in EXTRA_BLESSINGS), None)
        if self.last_extra is not None and extra is None and st.gold is not None:
            key, price, gold = self.last_extra
            if None not in (price, gold) and st.gold == gold - price and key not in self.owned:
                self.owned.append(key)  # it left the shelf and exactly its price is gone
        if extra is not None or st.gold is not None:
            self.last_extra = extra
        self.save()


def advise_shop(st: ShopState, mem: ShopMemory, net=None, deck_cards=()):
    """Return (action, slot_index_or_None, text). `net` is a wb.rl.NumpyNet; without one the strong rule bot decides."""
    import numpy as np

    from .bots import BuilderPolicy, suit_of
    from .cards import Card
    from .engine import Game

    g = Game([None] * 4, seed=0)
    g.round = st.round or 1
    p = g.players[0]
    p.blessings = list(mem.owned)
    p.gold = st.gold or 0
    p.hp = st.hp or 10
    p.cap_perm = (st.cap or 21) - 21
    p.extra_perm = st.extra or 0
    n = st.deck or 10
    p.deck = list(deck_cards)[:n]
    p.deck += [Card(1 + (i * 5) % 13, i % 4) for i in range(n - len(p.deck))]  # cards not seen yet: an even spread
    for b in SUIT_CHOICE:
        if b in p.blessings:
            p.suit_pick[b] = suit_of(p)
    offers, prices, idx = [], [], []
    for i, s in enumerate(st.slots):
        if s is None or s[2] is None:
            continue
        offers.append(Offer(s[0], s[1], s[2]))
        prices.append(s[2])
        idx.append(i)
    refresh = st.refresh if st.refresh is not None else 0
    if not offers:
        return "end", None, "没有可买的"
    if net is not None:
        from .rl import MAX_OFFERS
        z = net.logits(*net.encode(g, p, offers, prices, refresh))
        prob = np.exp(z - z.max())
        a = int(prob.argmax())
        conf = float(prob[a] / prob.sum())
        # The network hardly ever has to catch up from no blessings, and then prefers goods. A cap blessing at half price
        # costs nothing in the simulator (-0.7% +- 2.2% over 1200 games) and is what real opponents are ahead by.
        cap = next((i for i, o in enumerate(offers) if o.key == "R91" and o.price <= min(3, p.gold)), None)
        if cap is not None and p.main_count < 4 and not (a < len(offers) and offers[a].kind == "blessing"):
            return "buy", idx[cap], f"买 {item_name('blessing', 'R91')}（{offers[cap].price} 块，先补上限）"
        if a < len(offers):
            o = offers[a]
            return "buy", idx[a], f"买 {item_name(o.kind, o.key)}（{o.price} 块，把握 {conf:.0%}）"
        if a == MAX_OFFERS:
            return "refresh", None, f"刷新（{conf:.0%}）"
        return "end", None, f"结束购买（{conf:.0%}）"
    c = BuilderPolicy().shop_step(g, p, offers, prices, refresh)
    if c is None:
        return "end", None, "结束购买"
    if c == "refresh":
        return "refresh", None, "刷新"
    o = offers[c]
    return "buy", idx[c], f"买 {item_name(o.kind, o.key)}（{o.price} 块）"


def item_name(kind: str, key: str) -> str:
    if kind == "blessing":
        return BLESSINGS[key].strip("“”\"")
    return next(k for k, v in ITEM_NAMES.items() if v == key)


def describe(st: ShopState) -> str:
    names = []
    for s in st.slots:
        if s is None:
            names.append("—")
            continue
        kind, key, price, disc = s
        nm = BLESSINGS[key] if kind == "blessing" else next(k for k, v in ITEM_NAMES.items() if v == key)
        names.append(f"{nm}{'(附加)' if key in EXTRA_BLESSINGS else ''}:{price}")
    return " | ".join(names)
