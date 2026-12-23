"""Labels for scripts/train_glyphs.py from recordings: labels.py OUT.jsonl AUDIT.jsonl [AUDIT.jsonl ...]

AUDIT: what `tools/audit.sh NAME` wrote (runs/audit/NAME?.jsonl). Nothing is labelled because it was read, only because
the game confirms it: cards that add up to the points beside them, a deck page with as many cards as it counts, numbers that
the frames before and after agree on, numbers of the shop that hold for a whole visit. Limits under a banner become "".
Look through a sample with tools/sheet.py, then train on all files of captures/labels/ together: the one of 2026-12-22 also has
whole hands ("long") and empty places, which this script does not make. tools/wrong.py says what the network did not learn."""
import collections
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
from wb import deckpage as D, glyphs as G, shopvision as SV, spread as P, vision as V  # noqa: E402
from wb.cardvision import adds_up  # noqa: E402

NAME = {v: k for k, v in G.RANKS.items()}


def main(out, files):
    rows = {(d["run"], d["frame"]): d for f in files for d in map(json.loads, open(f, encoding="utf-8"))}
    labels, reader = [], V.Reader(threads=4)
    path = lambda k: f"runs/record/{k[0]}/{k[1]}.jpg"
    load = lambda k: G.small(cv2.imdecode(np.fromfile(path(k), np.uint8), cv2.IMREAD_COLOR))

    def put(k, box, text, kind, **more):
        labels.append({"img": path(k), "box": [float(b) for b in box], "text": str(text), "long": False, "kind": kind, **more})

    keys = sorted(k for k in rows if rows[k]["kind"] == "table")
    for i, k in enumerate(keys):
        d, img = rows[k], load(k)
        h, s, v = (c.astype(int) for c in cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)))
        orange = (abs(h - 12) < 9) & (s > 140) & (v > 200)
        near = [rows[keys[j]] for j in (i - 1, i + 1) if 0 <= j < len(keys) and keys[j][0] == k[0] and rows[keys[j]]["round"] == d["round"]]
        for seat in range(4):
            cx, cy, w, hh = V.CAP_DIGITS[seat]
            digits = orange[int((cy - hh / 2) * G.H):int((cy + hh / 2) * G.H) + 1, int((cx - w / 2) * G.W):int((cx + w / 2) * G.W) + 1]
            if digits.mean() > .12:
                put(k, V.CAP_DIGITS[seat], "", "cap hidden")
                continue
            for what, boxes in (("caps", V.CAP_DIGITS), ("points", V.POINT_BOX), ("extras", V.EXTRA_BOX)):
                n = d[what].get(str(seat))
                if n is not None and n < 100 and (n or what == "points") and sum(m[what].get(str(seat)) == n for m in near) == 2:
                    put(k, boxes[seat], n, what)
        points = {int(a): b for a, b in d["points"].items() if b}
        mine = [c[0] for c in d["hand"]]
        if mine and points.get(0) and adds_up(mine, points[0]):
            for j, r in enumerate(mine):
                put(k, G.rank_box(*G.hand_place(len(mine), j)), NAME[r], "hand rank")
        if i % 2 == 0:
            for seat, ranks in P.read_spread(reader, img, points).items():
                up = np.zeros_like(img)
                up[:P.HEIGHT, :P.WIDTH] = P.upright(img, seat)
                if len(ranks) > P.ROW:          # two rows: the upper one is above the picture
                    continue
                boxes = [G.rank_box(P.place(len(ranks), j)[0] + 3, P.TOP, 34) for j in range(len(ranks))]
                for box, r, (text, _, _) in zip(boxes, ranks, reader.glyphs.strips([G.strip(up, b) for b in boxes])):
                    if G.rank(text) == r:       # not the card under a banner
                        put(k, box, NAME[r], "seat rank", seat=seat)
    visit = collections.defaultdict(collections.Counter)
    shops = [k for k in rows if rows[k]["kind"] == "shop"]
    names = {"cap": "cap", "extra": "extra", "n_bless": "bless", "deck": "deck", "refresh": "refresh"}
    for k in shops:
        for f in names:
            visit[k[0], rows[k]["round"], f][rows[k][f]] += 1
    for k in shops:
        d, img = rows[k], load(k)
        if img[20:35, 700:760].max() < 90:      # still fading in
            continue
        for f, box in names.items():
            if d[f] is not None and visit[k[0], d["round"], f][d[f]] >= 3:
                put(k, SV.BOXES[box], d[f], "shop " + f)
        if d["gold"] is not None:
            put(k, SV.BOXES["gold"], d["gold"], "shop gold")
        for x, q in zip(SV.SLOT_X, d["slots"]):
            if q and q[2] in SV.PRICES and SV.match_name(reader.text(V.crop(img, (x, SV.NAME_Y, SV.NAME_W, SV.NAME_H), 2.0))):
                put(k, (x + SV.PRICE_DX, SV.PRICE_Y, SV.PRICE_W, SV.PRICE_H), q[2], "shop price")
    for k in rows:
        d = rows[k]
        if d["kind"] == "deck" and d["cards"] and len(d["cards"]) == d["total"]:
            put(k, D.TOTAL, d["total"], "deck total")
            at = collections.Counter()
            for r, suit, ench in d["cards"]:
                row = D.ROW_SUITS.index(suit)
                x, y = D.X0 + D.DX * at[row], D.Y0 + D.DY * row
                at[row] += 1
                if r and ench != "gone":
                    put(k, (x + D.GLYPH_W / 2, y + D.GLYPH_H / 2, D.GLYPH_W, D.GLYPH_H), NAME[r], "deck rank")
    Path(out).write_text("".join(json.dumps(x) + "\n" for x in labels), encoding="utf-8")
    print(len(labels), dict(collections.Counter(x["kind"] for x in labels)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
