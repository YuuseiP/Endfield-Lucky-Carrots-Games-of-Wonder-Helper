"""Trains wb/assets/glyphs.onnx on labelled frames of the game.

    python scripts/train_glyphs.py LABELS.jsonl [--minutes 5]

LABELS: {"img": path, "box": [cx, cy, w, h], "text": "25", "long": false, "seat": 1} per line, seat only for cards of others (wb/spread.py).
Three recordings are held out (--hold). Keep the "long" ones (whole hands): without them the loss stays at 1.7. Numbers that
were never recorded are made from digits that were: halves (limits), retag (extra points), repanel (my panel in the shop)."""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
from wb import vision, glyphs as G, spread        # noqa: E402


class Net(nn.Module):
    def __init__(self, c=(24, 48, 96, 128)):
        super().__init__()
        def b(i, o, s):
            return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))
        self.f = nn.Sequential(b(3, c[0], 1), b(c[0], c[1], 2), b(c[1], c[1], 1), b(c[1], c[2], 2), b(c[2], c[2], 1),
                               b(c[2], c[3], (2, 1)), b(c[3], c[3], 1))
        self.t = nn.Sequential(nn.Conv1d(c[3] * 4, 128, 3, 1, 1), nn.ReLU(True), nn.Dropout(0.1), nn.Conv1d(128, len(G.ALPHABET) + 1, 3, 1, 1))

    def forward(self, x):
        y = self.f(x)
        return self.t(y.flatten(1, 2)).transpose(1, 2)


MX, MY = 12, 8          # room around the strip, so that the box can be moved a little in training


# where the first digit of a "+3" tag stands on the small picture: left, right, top, bottom
TAG = {0: (681, 691, 398, 411), 1: (561, 571, 311, 323), 2: (675, 685, 213, 224), 3: (796, 806, 311, 322)}


def retag(img, seat, caps, rng, used):
    """The picture with another number in the tag of a seat, made of the digits of the limits in the same frame: people had
    few different extra points in the recordings. caps: [(box, text)]; used: how often each digit was taken, so that the
    rare ones come first. Returns (picture, text)."""
    digits = []
    for (cx, cy, _, _), text in caps:
        x, y = cx * G.W, int(cy * G.H)
        for c, a in zip(text, (int(x) - 14, int(x) + 1)):
            digits.append((c, img[y - 8:y + 9, a:a + 14]))
    rng.shuffle(digits)
    digits = sorted(digits, key=lambda d: used[d[0]])[:rng.choice((1, 1, 2))]
    used.update(c for c, _ in digits)
    rng.shuffle(digits)
    x0, x1, y0, y1 = TAG[seat]
    out, black = img.copy(), img[y0 + 1:y1 - 1, x0 - 14:x1].reshape(-1, 3).min(0)
    out[y0:y1, x0 - 1:x1 + 11 * (len(digits) - 1)] = black
    for k, (_, d) in enumerate(digits):
        d = cv2.resize(d, (x1 - x0 + 2, y1 - y0 + 2), interpolation=cv2.INTER_AREA)[1:-1]
        at = x0 - 1 + k * (x1 - x0)
        out[y0:y1, at:at + d.shape[1]] = np.maximum(d, black)
    return out, "".join(c for c, _ in digits)


def cut_digit(img, box):
    """The last digit of the gold in the shop, as a mask: the panel of my limit has the same font."""
    cx, cy, w, h = box
    y0, x0 = int((cy - h / 2) * G.H) + 2, int((cx - w / 2) * G.W)
    g = cv2.cvtColor(img[y0:y0 + 21, x0:x0 + int(w * G.W)], cv2.COLOR_BGR2GRAY).astype(np.float32)
    m = np.clip((g - np.median(g)) / max(1.0, g.max() - np.median(g)), 0, 1)
    on = np.flatnonzero((m > 0.35).any(0))
    if not len(on):
        return None
    first = on[-1]
    while first - 1 in on:
        first -= 1
    rows = np.flatnonzero((m[:, first:on[-1] + 1] > 0.35).any(1))
    m = m[max(0, rows[0] - 1):rows[-1] + 2, max(0, first - 1):on[-1] + 2]
    return m if 11 <= m.shape[0] <= 15 and m.shape[1] <= 13 else None


def repanel(img, box, digits, rng):
    """The shop with another number in my panel: only limits from 21 to 29 and extra points of 0 and 2 were recorded."""
    text = rng.choice("123456789" if rng.random() < 0.3 else "23456") + (rng.choice("0123456789") if rng.random() < 0.8 else "")
    if any(not digits[c] for c in text):
        return None, None
    masks = [rng.choice(digits[c]) for c in text]
    cx, cy = box[0] * G.W, box[1] * G.H
    y0, x0 = int(cy - 9), int(cx - 14)
    out, part = img.copy(), img[y0:y0 + 19, x0:x0 + 28].astype(np.float32)
    dark, bright = np.median(part.reshape(-1, 3), 0), part.reshape(-1, 3)[part.reshape(-1, 3).sum(1).argmax()]
    area = np.tile(dark, (19, 28, 1))
    at = 14 - (sum(m.shape[1] - 1 for m in masks)) / 2
    for m in masks:
        h, w = m.shape
        a, y = int(round(at)), (19 - h) // 2
        area[y:y + h, a:a + w] += (m[..., None] * (bright - dark))[:, :area[y:y + h, a:a + w].shape[1]]
        at += w - 1
    out[y0:y0 + 19, x0:x0 + 28] = np.clip(area, 0, 255).astype(np.uint8)
    return out, text


def load(files):
    """[(canvas, width of the content, text, long, path, box, kind)]: the strip with MX, MY pixels more on each side."""
    by = {}
    for f in files:
        for x in open(f, encoding="utf-8"):
            d = json.loads(x)
            by.setdefault((d["img"], d.get("seat")), []).append(d)
    out, rng, used, digits = [], random.Random(1), collections.Counter(), collections.defaultdict(list)
    place = lambda d: min(TAG, key=lambda s: abs(vision.EXTRA_BOX[s][0] - d["box"][0]) + abs(vision.EXTRA_BOX[s][1] - d["box"][1]))
    tags = collections.Counter(place(d) for L in by.values() for d in L if d.get("kind") == "extras")
    for (path, seat), L in by.items():
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        img = G.small(img)
        if seat:                      # the box is a place on the upright picture of that seat's cards
            up, img = spread.upright(img, seat), np.zeros_like(img)
            img[:up.shape[0], :up.shape[1]] = up
        jobs = [(img, d) for d in L]
        caps = [(d["box"], d["text"]) for d in L if d.get("kind") == "caps" and len(d["text"]) == 2]
        for d in L:
            if d.get("kind") == "extras" and caps:
                for _ in range(1 + 700 // tags[place(d)]):
                    pic, text = retag(img, place(d), caps, rng, used)
                    jobs.append((pic, {**d, "text": text, "kind": "made"}))
        gold = next((d for d in L if d.get("kind") in ("shop gold", "shop gold none")), None)
        if gold and (m := cut_digit(img, gold["box"])) is not None:
            digits[gold["text"][-1]].append(m)
        for d in L:
            if d.get("kind") in ("shop cap", "shop extra"):
                for _ in range(3):
                    pic, text = repanel(img, d["box"], digits, rng)
                    if text:
                        jobs.append((pic, {**d, "text": text, "kind": "made"}))
        for img, d in jobs:
            cx, cy, w, h = d["box"]
            width = G.LONG if d.get("long") else G.WIDTH
            k = min(G.HEIGHT / (h * G.H), width / (w * G.W))
            m = np.float32([[k, 0, MX - (cx - w / 2) * G.W * k], [0, k, MY - (cy - h / 2) * G.H * k]])
            c = cv2.warpAffine(img, m, (width + 2 * MX, G.HEIGHT + 2 * MY), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            out.append((c, min(width, int(round(w * G.W * k))), d["text"], bool(d.get("long")), path, d["box"], d.get("kind", "")))
    return out


def views(x, wide, train, width):
    """Strips of a batch of canvases: moved, stretched, blurred, brighter or darker, in other colours."""
    n, dev = len(x), x.device
    u = lambda lo, hi: torch.rand(n, device=dev) * (hi - lo) + lo
    if train:
        sx, sy, dx, dy = u(0.90, 1.10), u(0.90, 1.12), u(-7, 7), u(-4.5, 4.5)
    else:
        sx = sy = torch.ones(n, device=dev); dx = dy = torch.zeros(n, device=dev)
    H, W = x.shape[2:]
    xs, ys = torch.arange(width, device=dev) + 0.5, torch.arange(G.HEIGHT, device=dev) + 0.5
    mid = (wide / 2).float()
    gx = (xs[None] - mid[:, None]) * sx[:, None] + mid[:, None] + dx[:, None] + MX
    gy = (ys[None] - G.HEIGHT / 2) * sy[:, None] + G.HEIGHT / 2 + dy[:, None] + MY
    grid = torch.stack([(gx / W * 2 - 1)[:, None].expand(-1, G.HEIGHT, -1), (gy / H * 2 - 1)[:, :, None].expand(-1, -1, width)], -1)
    y = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    if train:
        soft = F.avg_pool2d(F.pad(y, (1, 1, 1, 1), mode="replicate"), 3, 1)
        a = (u(0, 1) * (u(0, 1) < 0.4))[:, None, None, None]
        y = y * (1 - a) + soft * a
        y = y * u(0.5, 1.15)[:, None, None, None] + u(-0.25, 0.25)[:, None, None, None]
        y = y + torch.randn_like(y) * (u(0, 0.07) * (u(0, 1) < 0.4))[:, None, None, None]
        other = u(0, 1) < 0.15
        y = torch.where(other[:, None, None, None], y[:, torch.randperm(3, device=dev)], y).clamp(-1, 1)
    return torch.where((xs[None] < wide[:, None])[:, None, None], y, torch.full_like(y, -1.0))


def pairs(x, wide, i, j):
    """Two numbers side by side: values that never came up in the recordings."""
    y = views(x, wide, True, G.WIDTH)
    out = torch.full((len(i), 3, G.HEIGHT, G.WIDTH), -1.0, device=x.device)
    for n, (a, b) in enumerate(zip(i, j)):
        at = 0
        for e in (a, b):
            w = int(wide[e]); s = min(w, 64)
            out[n, :, :, at:at + s] = F.interpolate(y[e:e + 1, :, :, :w], (G.HEIGHT, s), mode="bilinear", align_corners=False)[0]
            at += s
    return out


def halves(X, wide, groups, rng, n):
    """The first digit of one limit and the second of another at the same place of the screen: (canvases, widths, texts).
    The gap between the digits is in the middle of those boxes, so this makes limits that nobody has had yet, and every digit
    as often as any other. groups: for each place {first digit: [(index, text)]} and {second digit: [(index, text)]}."""
    one = lambda by: rng.choice(by[rng.choice(sorted(by))])
    two = [(one(first), one(second)) for first, second in (rng.choice(groups) for _ in range(n))]
    a, b = (torch.tensor([p[k][0] for p in two], device=X.device) for k in (0, 1))
    left = torch.arange(X.shape[2], device=X.device)[None] < MX + wide[a][:, None] // 2
    return torch.where(left[:, None, :, None], X[a], X[b]), wide[a], [p[0][1][0] + p[1][1][1] for p in two]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", nargs="+")
    ap.add_argument("--minutes", type=float, default=5)
    ap.add_argument("--out", default=str(G.MODEL))
    ap.add_argument("--hold", nargs="*", default=["20261222-201706", "20261222-200334", "20261222-215051"], help="recordings kept for the test")
    ap.add_argument("--start", help="weights (.pt) to go on from")
    ap.add_argument("--all", action="store_true", help="train on the held out recordings too")
    a = ap.parse_args()
    data = load(a.labels)
    held = lambda e: Path(e[4]).parent.name in a.hold and e[6] != "made"
    train, test = [e for e in data if a.all or Path(e[4]).parent.name not in a.hold], [e for e in data if held(e)]
    print(len(train), "strips to learn from,", len(test), "held out")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng, ctc = random.Random(0), nn.CTCLoss(blank=0, zero_infinity=True)
    sets = {}
    for long in (False, True):
        L = [e for e in train if e[3] == long]
        if L:
            by = {}
            for i, e in enumerate(L):
                by.setdefault(e[2], []).append(i)         # rare values nearly as often as common ones
            keys = list(by)
            sets[long] = (torch.from_numpy(np.stack([e[0] for e in L])).to(dev), torch.tensor([e[1] for e in L], device=dev), by, keys,
                          [len(by[k]) ** 0.4 for k in keys])
    places = {}
    for i, e in enumerate(e for e in train if not e[3]):
        if e[6] == "caps" and len(e[2]) == 2:
            for by, digit in zip(places.setdefault(tuple(e[5]), ({}, {})), e[2]):
                by.setdefault(digit, []).append((i, e[2]))
    places = list(places.values())
    net = Net().to(dev)
    if a.start:
        net.load_state_dict(torch.load(a.start, map_location=dev, weights_only=True))
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-4)
    t0, step = time.time(), 0
    while (used := (time.time() - t0) / 60 / a.minutes) < 1:
        for g in opt.param_groups:
            g["lr"] = 3e-3 * min(1, (step + 1) / 200) * (0.5 + 0.5 * np.cos(np.pi * used)) + 1e-5
        long = step % 3 == 2 and True in sets
        X, wide, by, keys, weight = sets[long]
        T = rng.choices(keys, weight, k=96 if long else 256)
        at = torch.tensor([rng.choice(by[k]) for k in T], device=dev)
        x = X[at].permute(0, 3, 1, 2).float() / 127.5 - 1
        y = views(x, wide[at], True, G.LONG if long else G.WIDTH)
        if not long:
            two = [(i, j) for i, j in (rng.sample(range(256), 2) for _ in range(64)) if T[i].isdigit() and T[j].isdigit() and len(T[i] + T[j]) < 4]
            if two:
                y = torch.cat([y, pairs(x, wide[at], *zip(*two))]); T = T + [T[i] + T[j] for i, j in two]
            if places:
                hx, hw, ht = halves(X, wide, places, rng, 96)
                y, T = torch.cat([y, views(hx.permute(0, 3, 1, 2).float() / 127.5 - 1, hw, True, G.WIDTH)]), T + ht
        out = net(y).log_softmax(-1).transpose(0, 1).float()
        tgt = torch.tensor([G.ALPHABET.index(c) + 1 for s in T for c in s], device=dev)
        loss = ctc(out, tgt, torch.full((len(T),), out.shape[0]), torch.tensor([len(s) for s in T]))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        step += 1
        if step % 250 == 0:
            print(step, f"{(time.time() - t0) / 60:.1f} min", round(loss.item(), 4), flush=True)
    print(step, "steps, loss", round(loss.item(), 4))
    net.eval().cpu()
    torch.save(net.state_dict(), Path(a.out).with_suffix(".pt"))
    torch.onnx.export(net, torch.zeros(2, 3, G.HEIGHT, G.WIDTH), a.out, input_names=["x"], output_names=["y"],
                      dynamic_axes={"x": {0: "n", 3: "w"}, "y": {0: "n", 1: "t"}}, opset_version=17, dynamo=False)
    r = G.Glyphs(a.out, threads=4)
    for name, part in (("held", test), ("learned", train)):
        wrong = []
        for long in (False, True):
            L = [e for e in part if e[3] == long]
            width = G.LONG if long else G.WIDTH
            for i in range(0, len(L), 128):
                S = [e[0][MY:-MY, MX:MX + width] * (np.arange(width) < e[1])[None, :, None].astype(np.uint8) for e in L[i:i + 128]]
                wrong += [(e, g) for e, g in zip(L[i:i + 128], r.strips(S)) if g[0] != e[2]]
        print(name, len(part), "strips,", len(wrong), "read differently")
        with open(Path(a.labels[0]).with_name(f"wrong_{name}.jsonl"), "w", encoding="utf-8") as f:
            for e, g in wrong:
                f.write(json.dumps({"img": e[4], "box": e[5], "text": e[2], "got": g[0], "sure": round(g[1], 3), "long": e[3]}) + "\n")


if __name__ == "__main__":
    main()
