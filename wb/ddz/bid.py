"""「夺权」 or 「放弃」: is my chance to win larger as the landlord with these 17 cards, or as a farmer against somebody who
took it? Small formulas, fitted to 31,588 deals played out by strong play against play learned from people, one pair for each
thing the others may have said: T took it, P gave up. Somebody who takes it has good cards, as a rival or as a partner."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .rules import BLACK, RED, TWO

WEIGHTS = Path(__file__).resolve().parents[1] / "assets" / "ddz_bid.npz"


def features(hand) -> np.ndarray:
    h = hand
    x = [float(h[r] >= k) for r in range(15) for k in range(1, 5 if r <= TWO else 2)]
    run = best = 0
    for r in range(TWO):
        run = run + 1 if h[r] else 0
        best = max(best, run)
    pairs, trios, fours = (sum(c == k for c in h[:13]) for k in (2, 3, 4))
    rocket = float(bool(h[BLACK] and h[RED]))
    return np.array(x + [pairs / 4, trios / 2, fours, sum(c == 1 for c in h[:12]) / 6, rocket, (h[BLACK] + h[RED] + h[TWO]) / 3,
                         max(0, best - 4) / 4, (fours + rocket) ** 2 / 2])


class Bidder:
    def __init__(self, path: Path = WEIGHTS):
        with np.load(path) as z:
            self.weights = {k: z[k] for k in z.files}

    def __call__(self, hand, others=""):
        """(take it?, chance to win as the landlord, chance as a farmer). others: "", "T", "P", "TT", "PT" or "PP"."""
        x = features(hand)
        a, b = (float(1 / (1 + np.exp(-(x @ w[1:] + w[0])))) for w in (self.weights[k + others] for k in "LF"))
        return a > b, a, b
