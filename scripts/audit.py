"""Reads every recorded frame again and lists what cannot be right.

    python scripts/audit.py read  OUT.jsonl [--part k/n]     # what the reader makes of every frame
    python scripts/audit.py check OUT.jsonl...               # contradictions, by kind

The game itself tells what is wrong: the cards of a hand add up to the points, a deck page counts its cards, points and
caps stay the same between two equal frames, every shelf has five places.
"""
from __future__ import annotations

import argparse
import collections
import ctypes
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
from wb import deckpage, picks, shopvision, summary        # noqa: E402
from wb.advisor import Tracker                              # noqa: E402
from wb.vision import Reader                               # noqa: E402

FRAMES = ROOT / "runs" / "record"


def frames():
    return sorted(FRAMES.glob("2026*/*.jpg"))


def look(r, img) -> dict:
    """The same order of questions as scripts/assist.py asks."""
    if deckpage.is_open(img):
        tab = deckpage.tab(img)
        d = {"kind": tab or "page", "who": deckpage.player(r, img), "mine": bool(deckpage.is_mine(img))}
        if tab == "deck":
            got = deckpage.read_all(r, img)
            d.update(cards=got and [[c.rank, c.suit, c.ench] for c in got[0]], total=got and got[1])
        elif tab == "bless":
            got = deckpage.blessings_in_view(r, img)
            d.update(count=got and got[0], codes=got and got[1], unread=None if got else getattr(r, "unread", None))
        return d
    shop = shopvision.read_shop(r, img)
    if shop:
        return {"kind": "shop", **{k: getattr(shop, k) for k in ("round", "gold", "refresh", "cap", "extra", "hp", "n_bless", "deck")}, "slots": shop.slots}
    if picks.read_back(r, img)[0]:
        return {"kind": "back", "rank": picks.read_back(r, img)[1]}
    pick = picks.screen_kind(r, img)
    if pick:
        cards = {"pack": picks.read_pack, "change": picks.read_change}.get(pick, lambda *_: [])(r, img)
        return {"kind": pick, "cards": [[c.rank, c.suit, c.red, c.ench, c.x, c.y, c.h] for c in cards],
                "effects": len(picks.read_effects(r, img)) if pick == "change" else None}
    st = r.read_table(img)
    if st.screen == "table":
        return {"kind": "table", "points": st.points, "caps": st.caps, "extras": st.extras, "stood": [s for s in range(4) if st.stood.get(s)],
                "hp": st.hp, "round": st.round, "turn": st.turn_text, "pile": st.pile, "hands": st.hands, "hand": [[c.rank, c.suit, c.red, c.ench, c.x, c.y, c.h] for c in st.hand]}
    if st.screen == "summary":
        return {"kind": "summary", "sum": summary.read_summary(r, img)}
    return {"kind": st.screen}


def whole(path):
    """The rows of a file. One may have been cut off when the program was stopped."""
    for line in open(path, encoding="utf-8"):
        if line.endswith("}\n"):
            yield json.loads(line)


def read(args):
    k, n = map(int, args.part.split("/"))
    cv2.setNumThreads(1)
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)      # below normal
    r, mine = Reader(threads=args.threads), Path(args.files[0])
    done = {(d["run"], d["frame"]) for p in mine.parent.glob(mine.stem[:-1] + "?.jsonl") for d in whole(p)}      # goes on where it was stopped
    with open(mine, "a", encoding="utf-8") as out:
        out.write("\n" * bool(done))           # in case the last line was cut off
        for f in frames()[k::n]:
            if (f.parent.name, f.stem) in done:
                continue
            img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
            out.write(json.dumps({"run": f.parent.name, "frame": f.stem, **look(r, img)}, ensure_ascii=False) + "\n")
            out.flush()


def total(hand, target):
    """Whether these ranks can be worth target points."""
    low, aces = sum(min(10, c[0]) for c in hand), sum(c[0] == 1 for c in hand)
    return any(low + 10 * k == target for k in range(aces + 1))


def tracked(rows):
    """What the tracker of the helper believes after each frame: {index: (points, caps, extras)}."""
    out, run, tr = {}, None, None
    ints = lambda d: {int(s): v for s, v in d.items()}
    for k, d in enumerate(rows):
        if d["run"] != run:
            run, tr = d["run"], Tracker()
        if d["kind"] == "summary":
            tr.update(SimpleNamespace(screen="summary"))
        if d["kind"] != "table":
            continue
        tr.update(SimpleNamespace(
            screen="table", round=d["round"], points=ints(d["points"]), caps=ints(d["caps"]), extras=ints(d["extras"]), hp=ints(d["hp"]),
            stood={s: True for s in d["stood"]}, pile=d["pile"], bust_prob=None, hands=ints(d.get("hands", {})),
            hand=[SimpleNamespace(rank=c[0], suit=c[1], red=c[2]) for c in d["hand"]]))
        out[k] = {"points": dict(tr.points), "caps": dict(tr.caps), "extras": dict(tr.extras)}
    return out


def check(args):
    rows = sorted((d for f in args.files for d in whole(f)), key=lambda d: (d["run"], d["frame"]))
    bad = collections.defaultdict(list)
    n = collections.Counter(d["kind"] for d in rows)
    belief, spread = tracked(rows), collections.Counter()
    for k, d in enumerate(rows):
        key = f"{d['run'][-6:]}/{d['frame']}"
        near = [e for e in rows[max(0, k - 1):k + 2] if e is not d and e["run"] == d["run"] and e["kind"] == d["kind"]]
        if d["kind"] == "deck":
            if d["cards"] is None:
                bad["deck unread"].append(key)
            elif len(d["cards"]) != d["total"]:
                bad["deck count"].append((key, len(d["cards"]), d["total"]))
        elif d["kind"] == "bless" and not d["codes"] and d["count"] != [0, 0]:
            bad["bless unread"].append((key, d["unread"]))
        elif d["kind"] == "shop":
            if None in (d["gold"], d["refresh"], d["round"]):
                bad["shop numbers"].append((key, d["gold"], d["refresh"], d["round"]))
            for s in d["slots"]:
                if s and s[2] not in shopvision.PRICES:
                    bad["shop price"].append((key, s))
        elif d["kind"] == "table":
            for what in ("points", "caps"):
                miss = [s for s in "0123" if d[what].get(s) is None and d["hp"].get(s)]
                if miss:
                    bad[what + " missing"].append((key, miss))
            p = d["points"].get("0")
            if p is not None and (d["hand"] or p) and not total(d["hand"], p):
                bad["hand against points"].append((key, p, [c[0] for c in d["hand"]]))
            for s in "0123":
                for what in ("points", "caps", "extras"):
                    v, both = d[what].get(s), near[0][what].get(s) if len(near) == 2 else None
                    if len(near) == 2 and both == near[1][what].get(s) != v:
                        bad[what + " flicker"].append((key, s, both, v))
                    if both is not None and both == near[1][what].get(s) and belief[k][what].get(int(s)) != both:
                        bad[what + " still wrong after tracking"].append((key, s, both, belief[k][what].get(int(s))))
                if s != "0" and d["points"].get(s) and len(near) == 2 and all(e["points"].get(s) == d["points"][s] for e in near):
                    spread[s in d.get("hands", {})] += 1
                    if s not in d.get("hands", {}):
                        bad["opponent's hand unread"].append((key, s, d["points"][s]))
        elif d["kind"] in ("pack", "change") and len(d["cards"]) != (3 if d["kind"] == "pack" else 7):
            bad[d["kind"] + " cards"].append((key, len(d["cards"])))
        elif d["kind"] == "summary" and not d["sum"]:
            bad["summary unread"].append(key)
    print(dict(n), "hands of others read:", spread[True], "of", sum(spread.values()))
    for what, L in sorted(bad.items()):
        print(f"{what}: {len(L)}", *L[:args.show], sep="\n   " if args.show else " ")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("job", choices=("read", "check"))
    ap.add_argument("files", nargs="+")
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--show", type=int, default=6)
    a = ap.parse_args()
    (read if a.job == "read" else check)(a)
