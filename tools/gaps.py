"""Where a reading stays away for many frames in a row, which is what the helper really suffers from.

    python tools/gaps.py runs/audit/NAME?.jsonl [--least 4]"""
import argparse
import collections
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "scripts")]
from audit import total, whole                             # noqa: E402

from wb import shopvision                                  # noqa: E402


def gaps(d):
    """The names of what could not be read on this frame."""
    k = d["kind"]
    if k == "table":
        for s in "0123":
            if d["hp"].get(s):
                yield from (f"{what} {s}" for what in ("points", "caps") if d[what].get(s) is None)
            if s != "0" and d["points"].get(s) and s not in d["hands"]:
                yield f"hand of {s}"
        if d["points"].get("0") and not total(d["hand"], d["points"]["0"]):
            yield "my hand"
    elif k == "shop":
        if None in (d["gold"], d["refresh"], d["round"]):
            yield "shop numbers"
        yield from (f"price {n}" for n, s in enumerate(d["slots"]) if s and s[2] not in shopvision.PRICES)
    elif k == "deck" and d["cards"] is None or k == "bless" and not d["codes"] and d["count"] != [0, 0] or k == "summary" and not d["sum"]:
        yield k
    elif k in ("pack", "change") and len(d["cards"]) != (3 if k == "pack" else 7):
        yield k


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--least", type=int, default=4)
    a = ap.parse_args()
    rows = sorted((d for f in a.files for d in whole(f)), key=lambda d: (d["run"], d["frame"]))
    lost, found, n = {}, [], collections.Counter()
    for d in rows + [{"run": "", "frame": "", "kind": None}]:
        now = set(gaps(d))
        for g in [g for g in lost if g not in now or lost[g][0] != d["run"]]:
            run, first, last, many = lost.pop(g)
            n[g.rstrip(" 0123456789"), min(many, a.least)] += 1
            if many >= a.least:
                found.append((many, g, run, first, last))
        for g in now:
            old = lost.get(g, (d["run"], d["frame"], None, 0))
            lost[g] = (*old[:2], d["frame"], old[3] + 1)
    for what in sorted({w for w, _ in n}):
        print(f"{what:14}", "  ".join(f"{k}{'+' * (k == a.least)} frames: {n[what, k]}" for k in range(1, a.least + 1)))
    for many, g, run, first, last in sorted(found, reverse=True):
        print(f"{many:4} {g:12} {run} {first}-{last}")
