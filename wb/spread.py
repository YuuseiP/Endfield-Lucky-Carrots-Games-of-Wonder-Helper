"""The cards in front of the other players. They lie open on the table, so nobody's page has to be opened for them.

The table is a square seen from my side: every seat's cards lie like mine, turned by 90 degrees. UPRIGHT takes a small
upright picture of a seat's cards to its place on the 1280x720 screen; it was fitted to the corners of 380 cards from
recordings (off by 1.9 pixels in the mean). On the upright picture a card is as large as one of mine on the screen.

What is read counts only if it is worth the points the table shows for that seat."""
from __future__ import annotations

import cv2
import numpy as np

from . import glyphs as G

UPRIGHT = {1: ((-0.218533, -0.944097, 452.317), (0.522373, -0.006003, 200.547), (-0.000352873, -1.57084e-05, 1)),
           2: ((0.783608, -0.241421, 460.127), (0.00498254, 0.577084, 129.25), (1.30381e-05, -0.000389832, 1)),
           3: ((0.258935, 1.11864, 864.671), (-0.618949, 0.00711283, 525.188), (0.000418112, 1.86126e-05, 1))}      # left, top, right
WIDTH, HEIGHT = 460, 110               # of the upright picture
CARD, TOP = 77, 4                      # width of a card on it, where the cards begin
STEP, SPAN = 102.2, 342.0              # up to four cards keep their distance, more share the same width
ROW, MOST = 8, 15                      # from the ninth card on a second row lies over the first, which moves up for it
UPPER, LOWER = -18.0, 13.5             # how far the two rows are from the place of a single one
HEAD = 20                              # room above the upright picture for the upper row
SURE = 0.35                            # low, because the cards also have to add up


def upright(pic, seat, head=0):
    """head: how much more to show above the cards."""
    m = np.array(UPRIGHT[seat]) @ np.array([[1, 0, 0], [0, 1, -head], [0, 0, 1.0]])
    return cv2.warpPerspective(pic, m, (WIDTH, HEIGHT + head), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def place(n: int, i: int) -> tuple[float, float]:
    """Left and upper edge of card i of n on the upright picture."""
    if n > ROW:
        return (place(ROW, i)[0], TOP + UPPER) if i < ROW else (
            round(WIDTH / 2 + (i - ROW - (n - ROW - 1) / 2) * SPAN / (ROW - 1) - CARD / 2, 2), TOP + LOWER)
    return round(WIDTH / 2 + (i - (n - 1) / 2) * min(STEP, SPAN / max(1, n - 1)) - CARD / 2, 2), TOP


def middle(n: int) -> tuple[int, int]:
    """The cards the banner 停牌 can lie over: the ones in the middle, of the lower row if there are two."""
    first, k = (0, n) if n <= ROW else (ROW, n - ROW)
    return first + (k - 1) // 2, first + k // 2


def worth(ranks, points: int, ten: int = 0) -> bool:
    """Whether these cards are worth `points`, aces as 1 or 11. ten: what 歌利亚 adds to every number."""
    low = sum(min(10, r) + (ten if 2 <= r <= 10 else 0) for r in ranks)
    return points in range(low, low + 10 * ranks.count(1) + 1, 10)


def solve(ranks, points: int) -> list[int] | None:
    """The hand, if it explains the points. One card may be None (the banner 停牌 lies over the middle one): then it is what
    is missing to the points, and None if that could be more than one kind of card; a missing 10 is reported as 10."""
    if None not in ranks:
        return list(ranks) if any(worth(ranks, points, ten) for ten in (0, 10)) else None
    if ranks.count(None) > 1 or len(ranks) < 2:
        return None
    fits = [r for r in range(1, 11) if any(worth([r if x is None else x for x in ranks], points, ten) for ten in (0, 10))]
    return [fits[0] if x is None else x for x in ranks] if len(fits) == 1 else None


def read_spread(reader, img, points: dict, stood=()) -> dict[int, list[int]]:
    """{seat: ranks} for every opponent whose cards could be read and are worth the points shown. stood: seats that are done;
    a banner lies over the middle of their cards, and no other card will come."""
    pic, out = G.small(img), {}
    for sizes in (range(1, ROW + 1), range(ROW + 1, MOST + 1)):
        seats = [s for s in (1, 2, 3) if points.get(s) and s not in out and (sizes[0] == 1 or points[s] > 15)]
        spots = sorted({place(n, i) for n in sizes for i in range(n)})
        strips = []
        for s in seats:
            full = np.zeros((G.H, G.W, 3), np.uint8)
            full[:HEIGHT + HEAD, :WIDTH] = upright(pic, s, HEAD)
            strips += [G.strip(full, G.rank_box(x + 3, y + HEAD, 34)) for x, y in spots]
        got = reader.glyphs.strips(strips) if strips else []
        for k, s in enumerate(seats):
            at = {x: G.rank("10" if t == "1" else t) if p >= SURE else None for x, (t, p, _) in zip(spots, got[k * len(spots):])}
            hands, seen = [], False         # seen: every card of some hand is in sight, so none is under a banner
            for n in sizes:
                ranks, hidden = [at[place(n, i)] for i in range(n)], middle(n)
                if None in ranks and None not in (ranks[i] for i in hidden):
                    continue
                seen |= n > 1 and None not in ranks and s not in stood
                hand = solve(ranks, points[s])
                if not hand and s in stood and None not in ranks:       # the card under the banner was taken for another one
                    ranks[hidden[1]] = None
                    hand = solve(ranks, points[s])
                if hand:
                    hands.append((None not in ranks, n, hand))
            if hands and max(hands)[0] >= seen:      # else the last card has not been counted yet
                out[s] = max(hands)[2]
    return out
