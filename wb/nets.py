"""The networks as torch modules, for training. Playing uses the numpy twin in wb/rl.py."""
from __future__ import annotations

import torch
import torch.nn as nn

from .rl import MAX_OFFERS, N_ACT, OBS_DIM, OFFER_DIM, PRIV_DIM, STATE_DIM


class Net(nn.Module):
    """First generation: runs/ppo1..ppo3."""

    def __init__(self, hidden: int = 256):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.pi = nn.Linear(hidden, N_ACT)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x, mask):
        h = self.body(x)
        logits = self.pi(h).masked_fill(~mask, -1e9)
        return logits, self.v(h).squeeze(-1)


class ShopNet(nn.Module):
    """Scores every slot with the same small network, so what it learns about an offer holds in any slot."""

    def __init__(self, hidden: int = 192, offer: int = 64):
        super().__init__()
        self.s1 = nn.Linear(STATE_DIM, hidden)
        self.s2 = nn.Linear(hidden, hidden)
        self.o1 = nn.Linear(OFFER_DIM, offer)
        self.mix = nn.Linear(hidden + 2 * offer, offer)   # state, this offer, best of the shelf
        self.slot = nn.Linear(offer, 1)
        self.other = nn.Linear(hidden + offer, 2)         # refresh, leave
        self.critic = nn.Sequential(nn.Linear(STATE_DIM + PRIV_DIM + offer, hidden), nn.ReLU(),
                                    nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x, mask, priv=None):
        s = x[:, :STATE_DIM]
        offers = x[:, STATE_DIM:].view(-1, MAX_OFFERS, OFFER_DIM)
        h = torch.relu(self.s2(torch.relu(self.s1(s))))
        e = torch.relu(self.o1(offers))
        top = e.max(1).values
        wide = torch.cat([h[:, None].expand(-1, MAX_OFFERS, -1), e, top[:, None].expand(-1, MAX_OFFERS, -1)], -1)
        slots = self.slot(torch.relu(self.mix(wide))).squeeze(-1)
        logits = torch.cat([slots, self.other(torch.cat([h, top], -1))], -1).masked_fill(~mask, -1e9)
        if priv is None:
            return logits, None
        return logits, self.critic(torch.cat([s, priv, top.detach()], -1)).squeeze(-1)
