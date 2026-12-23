"""What the network of scripts/train_glyphs.py read differently from the labels, by kind: wrong.py LABELS.jsonl [held|learned]"""
import collections
import json
import sys
from pathlib import Path

labels, part = Path(sys.argv[1]), (sys.argv[2:] or ["held"])[0]
key = lambda d: (d["img"], tuple(d["box"]))
kind = {key(d): d["kind"] for d in map(json.loads, open(labels, encoding="utf-8"))}
wrong = [json.loads(x) for x in open(labels.with_name(f"wrong_{part}.jsonl"), encoding="utf-8")]
print(len(wrong), dict(collections.Counter(kind[key(d)] for d in wrong).most_common()))
for (k, text, got, sure), n in collections.Counter((kind[key(d)], d["text"], d["got"], d["sure"] >= 0.6) for d in wrong).most_common(40):
    print(f"{n:4} {k}: {text or '-'} read as {got or '-'}{'' if sure else ' (not sure)'}")
