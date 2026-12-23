"""Witch Brawl (巫数乱斗) game simulator.

Rules, blessing texts and the footage behind every measured number: docs/RULES.md.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

from .cards import (BACK, BLACK, CLUB, COLORFUL, DIAMOND, ENCHANTS, GOLD, HEART, NONE, RED, ROYAL, SPADE, SUITS,
                    Card, full_deck, set_number)

BASE_CAP = 21
HAND_LIMIT = 15
START_HP = 10
MAX_HP = 10             # every HP readout is "x/10" (captures/shop, captures/live); healing stops there
START_GOLD = 3          # all four players hold 3 gold during round 1 (captures/live, captures/ref/t260.png)
MAX_TURNS = 19          # turn 19 ends the round for everyone (BV1dZUjz7E2K 3:15)
MAX_ROUNDS = 15         # the game's reward table has 15 rounds

# round -> (gold #1, #2, #3, #4, bust), hp penalty for non-first
ROUND_TABLE = {
    1: ((6, 5, 4, 4, 3), 1), 2: ((6, 5, 4, 4, 3), 2), 3: ((6, 5, 4, 4, 3), 2),
    4: ((6, 5, 4, 4, 3), 3), 5: ((6, 5, 4, 4, 3), 3), 6: ((8, 7, 6, 6, 5), 3),
    7: ((9, 8, 7, 7, 6), 3),
}
for _r in range(8, 31):
    ROUND_TABLE[_r] = ((10, 9, 8, 8, 7), 3)

BLESSINGS = {
    "R21": "众魂", "R22": "忌惮", "R23": "簇拥", "R24": "一即为三", "R25": "双生子", "R26": "末位之金", "R27": "换血",
    "R31": "食腐者", "R32": "歌利亚", "R33": "不义之财", "R34": "玫瑰回应", "R35": "虚张声势", "R36": "夺城", "R37": "复生",
    "R41": "联姻", "R42": "授勋", "R43": "众王之礼", "R44": "暴君", "R45": "传承", "R46": "三位魔王", "R47": "列王",
    "R51": "7的执着", "R52": "7的赠物", "R53": "7的引力", "R54": "7的解放", "R55": "7的挽歌", "R56": "7的膨胀",
    "R61": "扩军", "R62": "新兵训练", "R63": "入伍检查", "R64": "精英化", "R65": "兵源完备", "R66": "消耗战",
    "R71": "“变形”", "R72": "“汇聚”", "R73": "“集群”", "R74": "“壮大”", "R75": "“同化”", "R76": "“分支”", "R77": "“积累”",
    "R81": "花车游行", "R82": "绯色之形", "R83": "黑色幽默", "R84": "昭示赤诚", "R85": "昭示哀悼", "R86": "昭示规则",
    "R87": "昭示奔放", "R91": "容器扩张", "R92": "数值膨胀", "R93": "金块增殖", "R94": "永续支票",
    "R95": "裁军", "R96": "命结", "R98": "消费主义", "R99": "孤注一掷",
}
EXTRA_BLESSINGS = ("R95", "R96", "R98", "R99")       # 附加祝福, no slot
MAIN_BLESSINGS = tuple(b for b in BLESSINGS if b not in EXTRA_BLESSINGS)
SUIT_CHOICE = ("R71", "R72", "R74", "R76")
NAME_TO_ID = {v.strip("“”"): k for k, v in BLESSINGS.items()}

PACKS = ("SmallCardPack", "LargeCardPack", "FaceCardPack", "EnhancedCardPack",
         "SpadesCardPack", "HeartsCardPack", "ClubsCardPack", "DiamondsCardPack")
CHANGES = ("SuitCardChange", "SuitChange_Spades", "SuitChange_Hearts", "SuitChange_Clubs", "SuitChange_Diamonds",
           "EnhanceCardChange", "EnhanceChange_Colorful", "EnhanceChange_Mining", "EnhanceChange_TransBack",
           "EnhanceChange_Royal", "FreeCardChange", "FreeChange_Rank7", "FreeChange_Ace", "FreeChange_Delete")
ITEMS = PACKS + CHANGES  # every id in the wiki table, kept for name reading and network encoding
# What a shelf can actually hold. SuitChange_* / EnhanceChange_* / FreeChange_* are the options inside the three
# "变化" screens (captures/pick/change_a.png), not goods of their own.
SHELF_ITEMS = PACKS + ("SuitCardChange", "EnhanceCardChange", "FreeCardChange")
PACKS_SOLD = tuple(k for k in PACKS if k != "EnhancedCardPack")  # never seen in about 170 pack slots
# Blessing families by the first digit of the id. The three blessing slots are not alike (docs/RULES.md 4.1).
FAMILY_LOW = ("R2", "R5", "R7")           # round 1, slot 1: small cards, sevens, one suit
FAMILY_HIGH = ("R3", "R4", "R6", "R8")    # round 1, slot 2: big cards, faces, deck size, colours
FAMILY_GENERAL = ("R9",)                  # round 1 slot 3 and round 2 slot 1: 容器扩张, 数值膨胀, 金块增殖, 永续支票


@dataclass
class ShopConfig:
    # measured on the owner's screenshots and on shelves of 9 recorded games (docs/RULES.md 4.1)
    blessing_price: int = 6
    first_blessing_discount: float = 0.5   # every blessing shows -50% until one is bought this visit
    extra_blessing_price: int = 10         # 附加祝福
    extra_sale_price: int = 6              # ... with its "-40%" tag,
    extra_sale_chance: float = 0.5         # on 16 of 33
    extra_chance: float = 0.67             # shelves with an extra blessing once 4 main ones are owned: 33 of 49
    pack_price: int = 1
    change_price: int = 2
    seconds: float = 90                    # the shop closes; people get 9 to 10 packs done (NGA 48128866)
    blessing_seconds: float = 2.5
    refresh_seconds: float = 1.5
    pack_seconds: float = 9
    my_pack_seconds: float = 7             # seat 0, the assistant
    refresh_base: int = 0                  # 0, 1, 2, 3, 3, 3 ...
    refresh_step: int = 1
    refresh_cap: int = 3


@dataclass
class Offer:
    kind: str      # "blessing" | "item"
    key: str
    price: int
    sold: bool = False


@dataclass
class Player:
    idx: int
    policy: object
    deck: list = field(default_factory=list)
    hp: int = START_HP
    gold: int = START_GOLD
    blessings: list = field(default_factory=list)
    suit_pick: dict = field(default_factory=dict)
    cap_perm: int = 0
    extra_perm: int = 0
    no_gold: bool = False
    alive: bool = True
    elim_round: int = 0
    # round state
    pile: list = field(default_factory=list)
    hand: list = field(default_factory=list)
    stood: bool = False
    busted: bool = False
    round_cap: int = 0
    round_extra: int = 0
    pts_adj: int = 0
    last_drawn: Card | None = None
    used: set = field(default_factory=set)
    kings_used: int = 0
    score: int = 0
    points_final: int = 0

    def has(self, b: str) -> bool:
        return b in self.blessings

    @property
    def main_count(self) -> int:
        return sum(1 for b in self.blessings if b not in EXTRA_BLESSINGS)

    @property
    def extra_count(self) -> int:
        return sum(1 for b in self.blessings if b in EXTRA_BLESSINGS)

    def cap(self) -> int:
        return BASE_CAP + self.cap_perm + self.round_cap

    def hand_points(self, cap: int | None = None) -> int:
        cap = self.cap() if cap is None else cap
        total, aces = self.pts_adj, 0
        for c in self.hand:
            r = c.rank
            if r == 1:
                aces += 1
            total += r if r < 10 else 10
        while aces > 0 and total + 10 <= cap:
            total, aces = total + 10, aces - 1
        return total

    def add_gold(self, n: int) -> None:
        if n > 0 and self.no_gold:
            return
        self.gold = max(0, self.gold + n)

    def heal(self, n: int) -> None:
        self.hp = max(self.hp, min(MAX_HP, self.hp + n))

    def set_points(self, target: int) -> None:
        """Make the current points `target` with every ace counted as 1. The aces stay soft: right after 命结 left 5
        points (「点数-71」) the game itself turned the ace in hand back into 11 (「点数+10」), BV1dZUjz7E2K 2:25."""
        self.pts_adj = target - sum(c.base_value for c in self.hand)


class Game:
    def __init__(self, policies, seed: int | None = None, shop: ShopConfig | None = None, log: bool = False):
        self.rng = random.Random(seed)
        self.shop_cfg = shop or ShopConfig()
        self.players = [Player(i, pol) for i, pol in enumerate(policies)]
        self.round = 0
        self.turn = 0
        self.token = self.rng.randrange(len(self.players))
        self.log_on = log
        self.logs: list[str] = []
        self.offers: dict[int, list[Offer]] = {}
        self.history: list[dict] = []
        deck = full_deck()
        self.rng.shuffle(deck)
        for i, p in enumerate(self.players):
            p.deck = deck[i * 10:(i + 1) * 10]

    # ------------------------------------------------------------------ utils
    def log(self, msg: str) -> None:
        if self.log_on:
            self.logs.append(msg)

    def alive(self) -> list[Player]:
        return [p for p in self.players if p.alive]

    def order_from_token(self) -> list[Player]:
        n = len(self.players)
        return [self.players[(self.token + k) % n] for k in range(n) if self.players[(self.token + k) % n].alive]

    def gain_card(self, p: Player, card: Card, _copy: bool = False) -> None:
        """「获得」 a card. Temporary cards count too: they go to the draw pile only, but 扩军 copies them and
        新兵训练 / 汇聚 pay for them (players' reports, docs/RULES.md 7.1)."""
        if card.temp:
            p.pile.insert(self.rng.randrange(len(p.pile) + 1), card)
        else:
            p.deck.append(card)
        if p.has("R62") and self.rng.random() < 0.5:
            p.cap_perm += 1
        if p.has("R72") and card.has_suit(p.suit_pick.get("R72", SPADE)):
            p.cap_perm += 1
            p.add_gold(1)
        if p.has("R61") and not _copy:
            self.gain_card(p, card.copy(), _copy=True)

    def delete_card(self, p: Player, card: Card) -> None:
        if card in p.deck:
            p.deck.remove(card)

    def rand_ench(self) -> int:
        return self.rng.choice(ENCHANTS)

    # ---------------------------------------------------------- blessings
    def acquire_blessing(self, p: Player, b: str) -> None:
        p.blessings.append(b)
        pol = p.policy
        if b in SUIT_CHOICE:
            p.suit_pick[b] = pol.choose_suit(self, p, b)
        if b == "R22":
            p.cap_perm -= 5
        elif b == "R23":
            p.extra_perm += 2
        elif b == "R31":
            self._scavenger(p)
        elif b == "R32":
            p.cap_perm += 5
        elif b == "R34":
            p.cap_perm += 3
        elif b == "R35":
            p.cap_perm += 25
        elif b == "R42":
            non_face = [c for c in p.deck if not c.is_face]
            for c in pol.choose_delete(self, p, non_face, 2):
                self.delete_card(p, c)
        elif b == "R43":
            for _ in range(2):
                self.gain_card(p, Card(self.rng.choice((11, 12, 13)), self.rng.choice(SUITS), self.rand_ench()))
        elif b == "R53":
            self._gravity(p)
        elif b == "R61":
            self.gain_card(p, Card(1, self.rng.choice(SUITS), BACK))
        elif b == "R62":
            p.cap_perm -= 4
        elif b == "R64":
            if len(p.deck) >= 12:
                for c in pol.choose_delete(self, p, list(p.deck), 3):
                    self.delete_card(p, c)
                for _ in range(3):
                    self.gain_card(p, Card(1, self.rng.choice(SUITS), self.rand_ench()))
        elif b == "R71":
            self._transform(p)
        elif b == "R91":
            p.cap_perm += 4
        elif b == "R92":
            p.extra_perm += 3
        elif b == "R94":
            self._give_ench(p, GOLD)
        elif b == "R96":
            p.cap_perm += 3
        elif b == "R99":
            p.cap_perm += 6
            p.extra_perm += 6
            p.no_gold = True
        self.log(f"P{p.idx} 获得祝福 {BLESSINGS[b]}")

    def _scavenger(self, p: Player) -> None:
        p.cap_perm += 2
        self.gain_card(p, Card(10, self.rng.choice(SUITS), self.rand_ench()))

    def _gravity(self, p: Player) -> None:
        for c in p.deck:
            if c.is_number:
                if c.rank < 7:
                    c.rank += 1
                elif c.rank > 7:
                    c.rank -= 1

    def _transform(self, p: Player) -> None:
        s = p.suit_pick.get("R71", SPADE)
        cands = [c for c in p.deck if c.suit != s and c.ench != COLORFUL]
        if cands:
            self.rng.choice(cands).suit = s
        p.cap_perm += 1

    def _give_ench(self, p: Player, ench: int) -> None:
        cands = [c for c in p.deck if c.ench == NONE] or list(p.deck)
        if cands:
            target = p.policy.choose_ench_target(self, p, cands, ench)
            target.ench = ench

    # --------------------------------------------------------------- round
    def start_round(self) -> None:
        self.round += 1
        self.turn = 0
        for p in self.alive():
            p.hand, p.stood, p.busted = [], False, False
            p.round_cap = p.round_extra = p.pts_adj = 0
            p.last_drawn = None
            p.used = set()
            p.kings_used = 0
            p.pile = list(p.deck)
            self.rng.shuffle(p.pile)
        for p in self.order_from_token():
            if p.has("R33"):
                p.add_gold(9)
            if p.has("R34"):
                nums = [c for c in p.deck if c.is_number]
                if nums:
                    big = max(nums, key=lambda c: c.rank)
                    for q in self.alive():
                        if q is not p:
                            cp = big.copy()
                            q.deck.append(cp)
                            q.pile.insert(self.rng.randrange(len(q.pile) + 1), cp)
            if p.has("R42") and p.deck and all(c.is_face for c in p.deck):
                p.round_extra += len(p.deck)
            if p.has("R65"):
                p.round_cap += 2 * (len(p.deck) // 5)
            if p.has("R75") and p.deck and len({c.suit for c in p.deck if c.ench != COLORFUL}) <= 1:
                p.round_extra += 8
            if p.has("R76"):
                s = p.suit_pick.get("R76", SPADE)
                n = sum(1 for c in p.deck if c.has_suit(s)) // 2
                p.round_cap += n
                p.round_extra += n
        self.log(f"=== 第 {self.round} 轮 ===")

    def deal_first(self) -> None:
        """「首张牌发牌」: everyone gets one card, token holder first, before the first draw/stand choice."""
        for p in self.order_from_token():
            if p.pile:
                self.draw(p)

    def active(self) -> list[Player]:
        return [p for p in self.order_from_token() if not p.stood]

    def play_turn(self) -> bool:
        """One simultaneous decision turn. Returns False when the round is over."""
        act = self.active()
        if not act:
            return False
        self.turn += 1
        decisions = {p.idx: (bool(p.pile) and len(p.hand) < self._hand_cap(p) and p.policy.decide_draw(self, p))
                     for p in act}
        for p in act:
            if not decisions[p.idx]:
                p.stood = True
        for p in act:
            if decisions[p.idx]:
                self.draw(p)
        if self.turn >= MAX_TURNS:
            for p in self.alive():
                p.stood = True
        return bool(self.active())

    def _hand_cap(self, p: Player) -> int:
        return 99 if p.has("R95") else HAND_LIMIT

    def draw(self, p: Player) -> None:
        pol = p.policy
        if p.has("R63") and len(p.pile) >= 12:
            look = p.pile[-3:]
            pick = pol.choose_recruit(self, p, look)
            p.pile.remove(pick)
            card = pick
            self.rng.shuffle(p.pile)
        else:
            card = p.pile.pop()
        prev = p.last_drawn
        # enchant on draw
        if card.ench == GOLD:
            p.add_gold(5)
            card.ench = NONE
        elif card.ench == ROYAL:
            p.round_cap += 3
            card.ench = NONE
        # blessing effects that modify the card first
        if p.has("R27") and card.is_number:
            if card.rank < 5:
                p.add_gold(1)
            else:
                set_number(card, card.rank - 1)
        p.hand.append(card)
        if p.has("R95") and len(p.hand) > 3:
            p.hand.pop(0)
        for q in self.alive():
            if p.has("R22"):
                q.round_cap += 2
        if p.has("R24"):
            self.gain_card(p, Card(3, self.rng.choice(SUITS), self.rand_ench(), temp=True))
        if p.has("R25"):
            if any(c.base_value == card.base_value for c in p.hand[:-1]):
                p.round_extra += 1
            else:
                p.round_cap += 1
        if p.has("R32") and card.is_number:
            p.pts_adj += 10
        if p.has("R33"):
            p.add_gold(-2)
        if p.has("R35"):
            p.round_cap -= 5
        if p.has("R36") and card.is_number and card.rank >= 8:
            p.round_cap += 4
        if p.has("R45") and card.is_face and prev is not None and prev.is_face:
            p.round_extra += 3
            if card.ench == NONE:
                card.ench = GOLD
        if p.has("R47") and p.kings_used < 3 and all(c.is_face for c in p.hand):
            p.kings_used += 1
            p.round_cap += 3
            p.add_gold(1)
        if p.has("R74") and card.has_suit(p.suit_pick.get("R74", SPADE)):
            p.round_cap += 1
            p.add_gold(1)
        if p.has("R77") and prev is not None and any(card.has_suit(s) and prev.has_suit(s) for s in SUITS):
            p.round_extra += 1
            p.add_gold(1)
        if p.has("R82"):
            p.round_cap += sum(1 for s in RED if card.has_suit(s))
        if p.has("R83"):
            p.round_cap += sum(1 for s in BLACK if card.has_suit(s))
        for b, s in (("R84", HEART), ("R85", SPADE), ("R86", DIAMOND), ("R87", CLUB)):
            if p.has(b) and card.has_suit(s):
                p.round_extra += 1
        p.last_drawn = card
        # 回溯: optional discard
        if card.ench == BACK and pol.choose_back_discard(self, p, card):
            p.hand.remove(card)  # a discarded card never busts, whatever 歌利亚 / 虚张声势 did on the way
        else:
            self._check_bust(p)
        if not p.busted and len(p.hand) >= self._hand_cap(p):
            p.stood = True

    def _check_bust(self, p: Player) -> None:
        if p.hand_points() <= p.cap():
            return
        over = p.hand_points() - p.cap()
        if p.has("R44") and "R44" not in p.used and over >= 9:
            p.used.add("R44")
            p.round_cap += 10
        if p.has("R37") and "R37" not in p.used:
            p.used.add("R37")
            p.heal(1)
            p.cap_perm += 2
            p.add_gold(3)
        if p.hand_points() <= p.cap():
            return
        pts = p.hand_points()
        if p.has("R55") and "R55" not in p.used and pts <= 24:
            p.used.add("R55")
            p.set_points(21)
            cands = [c for c in p.deck if c.rank != 7]
            if cands:
                c = self.rng.choice(cands)
                c.rank = 7
            return
        if p.has("R96") and "R96" not in p.used:
            p.used.add("R96")
            p.set_points(pts - p.cap())
            return
        p.busted = True
        p.stood = True
        self.log(f"P{p.idx} 爆牌 {pts}/{p.cap()} 手牌{p.hand}")

    # ------------------------------------------------------------ settle
    def settle(self) -> None:
        """「结算时」 blessings work for a busted player too: at 26/25 金块增殖 still paid 3 gold and 花车游行 still
        added 2 extra points (BV1tTUszsEXX 16:46). Only the score is lost."""
        for p in self.order_from_token():
            pts = p.hand_points()
            h = p.hand
            faces = sum(1 for c in h if c.is_face)
            sevens = [c for c in h if c.rank == 7]
            if p.has("R21") and len(h) >= 4:
                for c in h:
                    if c.ench == NONE:
                        c.ench = self.rand_ench()
            if p.has("R23"):
                n = len(h) // 5
                p.round_extra += 2 * n
                p.add_gold(2 * n)
            if p.has("R26") and len(h) >= HAND_LIMIT:
                p.round_extra += 10
            if p.has("R41"):
                if faces >= 2:
                    p.round_extra += 3
                    p.add_gold(3)
                elif p.deck:
                    self.rng.choice(p.deck).rank = self.rng.choice((11, 12, 13))
            if p.has("R43"):
                p.add_gold(2 * faces)
            if p.has("R46") and sorted(c.rank for c in h) == [11, 12, 13]:
                pts = 66
                p.heal(2)
            if p.has("R51") and sevens and p.deck:
                self.rng.choice(p.deck).ench = BACK
            if p.has("R52") and sevens:
                p.add_gold(2)
                if len(sevens) >= 2:
                    for c in sevens:
                        c.ench = GOLD
            if p.has("R54") and pts == 21:
                pts = 42
                p.add_gold(3)
            if p.has("R56"):
                if h and all(c.rank == 7 for c in h):
                    for _ in range(2):
                        self.gain_card(p, Card(7, self.rng.choice(SUITS), self.rand_ench()))
                else:
                    for c in h:              # and only what is left counts (seen in 3 of 3 rounds: 25, 42 and 30 points became 0)
                        if c.rank != 7:
                            self.delete_card(p, c)
                    pts = len(sevens) * (17 if p.has("R32") else 7)
            if p.has("R66"):
                p.round_extra += len(p.pile) // 3
            if p.has("R73") and h and any(all(c.has_suit(s) for c in h) for s in SUITS):
                p.round_extra += 6
                p.add_gold(4)
            if p.has("R81"):
                fixed = {c.suit for c in h if c.ench != COLORFUL}
                wild = sum(1 for c in h if c.ench == COLORFUL)
                p.round_extra += min(4, len(fixed) + wild)
            for b, s in (("R84", HEART), ("R85", SPADE), ("R86", DIAMOND), ("R87", CLUB)):
                if p.has(b) and sum(1 for c in h if c.has_suit(s)) >= 3:
                    if b == "R84" and p.deck:
                        self.rng.choice(p.deck).ench = COLORFUL
                    elif b == "R85":
                        nums = [c for c in p.deck if c.is_number]
                        for c in self.rng.sample(nums, min(2, len(nums))):
                            set_number(c, c.rank - 1)
                    elif b == "R86":
                        p.cap_perm += 1
                    elif b == "R87":
                        self.gain_card(p, Card(1, self.rng.choice(SUITS), COLORFUL))
            if p.has("R93"):
                p.add_gold(3)
            p.points_final = pts
            p.score = -1 if p.busted else pts + p.extra_perm + p.round_extra
        # rank
        alive = self.alive()
        gold_tab, penalty = ROUND_TABLE[min(self.round, max(ROUND_TABLE))]
        ok = sorted({p.score for p in alive if not p.busted}, reverse=True)
        top = ok[0] if ok else None
        result = {}
        for p in alive:
            if p.busted:
                p.add_gold(gold_tab[4])
                rank = 5
            else:
                rank = 1 + sum(1 for q in alive if not q.busted and q.score > p.score)
                p.add_gold(gold_tab[min(rank, 4) - 1])
            if top is None or p.busted or p.score < top:
                p.hp -= penalty
            result[p.idx] = (rank, p.score, p.points_final)
        for p in alive:
            if p.hp <= 0:
                p.alive = False
                p.elim_round = self.round
                self.log(f"P{p.idx} 被淘汰")
        self.history.append({"round": self.round, "result": result})
        self.log(f"结算 {result}")
        self.token = (self.token + 1) % len(self.players)
        while not self.players[self.token].alive and self.alive():
            self.token = (self.token + 1) % len(self.players)

    # -------------------------------------------------------------- shop
    def make_offers(self, p: Player) -> list[Offer]:
        """One shelf. Round 1: three blessings. Later: blessing x3, pack, change; with 4 main blessings owned
        pack, pack, change, pack, change, one of the first three often giving way to an extra blessing."""
        cfg, rng = self.shop_cfg, self.rng

        def pack():
            return Offer("item", rng.choice(PACKS_SOLD), cfg.pack_price)

        def change(kinds):
            return Offer("item", rng.choice(kinds), cfg.change_price)

        last = ("SuitCardChange", "FreeCardChange")  # the fifth slot never held 附术变化
        if self.round == 1 or p.main_count < 4:
            shelf = [Offer("blessing", b, cfg.blessing_price) for b in self._shelf_blessings(p)]
            return shelf if self.round == 1 else shelf + [pack(), change(last)]
        shelf = [pack(), pack(), change(SHELF_ITEMS[-3:]), pack(), change(last)]
        pool = [b for b in EXTRA_BLESSINGS if b not in p.blessings]
        if p.extra_count < 2 and rng.random() < cfg.extra_chance:
            price = cfg.extra_sale_price if rng.random() < cfg.extra_sale_chance else cfg.extra_blessing_price
            shelf[rng.choices((0, 1, 2), (18, 9, 6))[0]] = Offer("blessing", rng.choice(pool), price)
        return shelf

    def _shelf_blessings(self, p: Player) -> list[str]:
        rng = self.rng
        pool = [b for b in MAIN_BLESSINGS if b not in p.blessings]
        if self.round == 1:
            slots = (FAMILY_LOW, FAMILY_HIGH, FAMILY_GENERAL)
        else:  # the second slot follows a family the player already holds
            own = [b[:2] for b in p.blessings if b in MAIN_BLESSINGS and b[:2] not in FAMILY_GENERAL]
            slots = (FAMILY_GENERAL if self.round == 2 else None, (rng.choice(own),) if own else None, None)
        out = []
        for families in slots:
            fit = [b for b in pool if families is None or b[:2] in families] or pool
            out.append(rng.choice(fit))
            pool.remove(out[-1])
        return out

    def run_shop(self, p: Player) -> None:
        # enter-shop triggers
        for b in list(p.blessings):
            if b == "R31":
                self._scavenger(p)
            elif b == "R51":
                nums = [c for c in p.deck if c.rank != 7]
                if nums:
                    set_number(self.rng.choice(nums), 7)
            elif b == "R53":
                self._gravity(p)
            elif b == "R71":
                self._transform(p)
            elif b == "R81":
                self._give_ench(p, COLORFUL)
            elif b == "R94":
                self._give_ench(p, GOLD)
        cfg = self.shop_cfg
        offers = self.make_offers(p)
        bought_blessing = False
        refresh_cost = cfg.refresh_base
        spent = 0.0
        for _ in range(60):
            prices = [self._price(o, bought_blessing) for o in offers]
            choice = p.policy.shop_step(self, p, offers, prices, refresh_cost)
            if choice is None:
                break
            spent += (cfg.refresh_seconds if choice == "refresh" else cfg.blessing_seconds if offers[choice].kind == "blessing"
                      else cfg.pack_seconds if p is not self.players[0] else cfg.my_pack_seconds)
            if spent > cfg.seconds:
                break
            if choice == "refresh":
                if p.gold < refresh_cost:
                    break
                p.gold -= refresh_cost
                refresh_cost = min(cfg.refresh_cap, refresh_cost + cfg.refresh_step)
                offers = self.make_offers(p)
                continue
            o = offers[choice]
            price = prices[choice]
            if o.sold or p.gold < price:
                break
            if o.kind == "blessing":
                is_extra = o.key in EXTRA_BLESSINGS
                if (not is_extra and p.main_count >= 4) or (is_extra and p.extra_count >= 2) or o.key in p.blessings:
                    o.sold = True
                    continue
                p.gold -= price
                o.sold = True
                if not is_extra:
                    bought_blessing = True
                self.acquire_blessing(p, o.key)
            else:
                p.gold -= price
                o.sold = True
                self.apply_item(p, o.key)
            if p.has("R98") and self.rng.random() < 0.5:
                p.extra_perm += 1

    def _price(self, o: Offer, bought_blessing: bool) -> int:
        if o.kind == "blessing" and o.key not in EXTRA_BLESSINGS and not bought_blessing:
            return max(1, int(o.price * self.shop_cfg.first_blessing_discount))
        return o.price

    def apply_item(self, p: Player, key: str) -> None:
        rng, pol = self.rng, p.policy
        if key in PACKS:
            if key == "SmallCardPack":
                cards = [Card(rng.randint(2, 6), rng.choice(SUITS)) for _ in range(3)]
            elif key == "LargeCardPack":
                cards = [Card(rng.randint(7, 10), rng.choice(SUITS)) for _ in range(3)]
            elif key == "FaceCardPack":
                cards = [Card(rng.choice((11, 12, 13)), rng.choice(SUITS)) for _ in range(3)]
            elif key == "EnhancedCardPack":
                cards = [Card(rng.randint(1, 13), rng.choice(SUITS), self.rand_ench()) for _ in range(3)]
            else:
                s = {"SpadesCardPack": SPADE, "HeartsCardPack": HEART,
                     "ClubsCardPack": CLUB, "DiamondsCardPack": DIAMOND}[key]
                cards = [Card(rng.randint(1, 13), s) for _ in range(3)]
            pick = pol.choose_pack(self, p, cards)
            if pick is not None:
                self.gain_card(p, pick)
            return
        if not p.deck:
            return
        view = rng.sample(p.deck, min(7, len(p.deck))) if key in ("SuitCardChange", "EnhanceCardChange",
                                                                    "FreeCardChange") else list(p.deck)
        if key == "FreeCardChange":
            effects = rng.sample(["Rank7", "Ace", "S0", "S1", "S2", "S3", "E1", "E2", "E3", "E4", "Delete"], 4)
            card, eff = pol.choose_free_change(self, p, view, effects)
            self._apply_effect(p, card, eff)
            return
        if key == "SuitCardChange":
            card, s = pol.choose_suit_change(self, p, view)
            if card is not None:  # every pick screen has a 「放弃」 button
                card.suit = s
            return
        if key == "EnhanceCardChange":
            card, e = pol.choose_ench_change(self, p, view)
            if card is not None:
                card.ench = e
            return
        eff = {"SuitChange_Spades": "S0", "SuitChange_Hearts": "S1", "SuitChange_Clubs": "S2",
               "SuitChange_Diamonds": "S3", "EnhanceChange_Colorful": "E1", "EnhanceChange_Mining": "E2",
               "EnhanceChange_TransBack": "E3", "EnhanceChange_Royal": "E4", "FreeChange_Rank7": "Rank7",
               "FreeChange_Ace": "Ace", "FreeChange_Delete": "Delete"}[key]
        card = pol.choose_effect_target(self, p, view, eff)
        self._apply_effect(p, card, eff)

    def _apply_effect(self, p: Player, card: Card, eff: str) -> None:
        if card is None:
            return
        if eff == "Rank7":
            card.rank = 7
        elif eff == "Ace":
            card.rank = 1
        elif eff == "Delete":
            if len(p.deck) > 1:
                self.delete_card(p, card)
        elif eff[0] == "S":
            card.suit = int(eff[1])
        elif eff[0] == "E":
            card.ench = int(eff[1])

    # -------------------------------------------------------------- loop
    def play_round(self) -> None:
        self.start_round()
        self.deal_first()
        while self.play_turn():
            pass
        self.settle()

    def finished(self) -> bool:
        return len(self.alive()) <= 1 or self.round >= MAX_ROUNDS

    def play(self) -> list[int]:
        """Play a full game. Returns final placing per player (1 = winner, ties allowed)."""
        while not self.finished():
            self.play_round()
            if self.finished():
                break
            for p in self.players:
                p.round_cap = p.round_extra = 0  # the shop shows the lasting cap only
            for p in self.order_from_token():
                self.run_shop(p)
        return self.placings()

    def placings(self) -> list[int]:
        """Alive players rank above eliminated ones; then higher hp; then later elimination."""
        key = {p.idx: (1 if p.alive else 0, p.hp if p.alive else p.elim_round) for p in self.players}
        return [1 + sum(1 for q in self.players if key[q.idx] > key[p.idx]) for p in self.players]
