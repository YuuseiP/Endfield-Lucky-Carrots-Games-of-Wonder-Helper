"""The live loop without a game: the window, the focus check and the screen grab are stand-ins, the hint window is off screen."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import assist  # noqa: E402

FRAMES = sorted((ROOT / "captures" / "seq").glob("*.png"))


def test_live_loop_waits_records_and_ends(monkeypatch, tmp_path):
    if not FRAMES:
        pytest.skip("no captures/seq")
    import win32gui
    shown, looks, at = [], [], {"i": 0}

    def find():
        looks.append(1)
        return (1, "Endfield") if len(looks) > 2 else (None, None)
    monkeypatch.setattr(assist, "find_window", find)
    monkeypatch.setattr(assist, "client_rect", lambda h: (-9000, 0, 2560, 1440))
    monkeypatch.setattr(assist.time, "sleep", lambda s: None)
    monkeypatch.setattr(assist, "ROOT", tmp_path)
    monkeypatch.setattr(assist, "MEMORY", tmp_path / "memory.json")
    monkeypatch.setattr(assist, "DECK", tmp_path / "deck.json")
    monkeypatch.setattr(assist, "load_net", lambda name, real=assist.load_net: (load(ROOT / "runs" / name / "best.pt"), name))
    from wb.rl import load_net as load
    monkeypatch.setattr(win32gui, "IsWindow", lambda h: at["i"] < len(FRAMES))
    monkeypatch.setattr(win32gui, "GetForegroundWindow", lambda: 1)

    def grab(sct, rect):
        at["i"] += 1
        return cv2.imread(str(FRAMES[at["i"] - 1]))
    monkeypatch.setattr(assist, "grab", grab)
    for name in ("show", "show_at", "show_shop"):
        def spy(self, *a, name=name, real=getattr(assist.Overlay, name)):
            shown.append((name, a[1:]))
            real(self, *a)
        monkeypatch.setattr(assist.Overlay, name, spy)

    args = SimpleNamespace(policy=assist.SHOP_POLICY, wait=True, record=True, interval=0, verbose=False, auto=False, train=False, match=False, games=None)
    assert assist.run_live(args) == 0
    assert len(looks) == 3
    assert {n for n, _ in shown} == {"show", "show_at", "show_shop"}
    run, = (p for p in (tmp_path / "runs" / "record").iterdir() if p.is_dir())
    assert not (tmp_path / "runs" / "record" / "matches.jsonl").exists()   # no match ends in these frames
    lines = [json.loads(x) for x in (run / "advice.jsonl").read_text("utf-8").splitlines()]
    assert {"table", "shop", "pick"} <= {x["kind"] for x in lines}
    assert all((run / x["frame"]).stat().st_size > 10000 for x in lines)


def test_recorder_stops_after_the_minigame(tmp_path):
    import numpy as np
    now = {"t": 0.0}
    rec = assist.Recorder(tmp_path, clock=lambda: now["t"])
    img = np.zeros((144, 256, 3), np.uint8)
    unknown, table = (SimpleNamespace(screen=s, round=1, points={}, caps={}, extras={}, stood={}, hand=[], pile=None) for s in ("unknown", "table"))
    rec("table", None, unknown, img)
    assert not rec.dir.exists()  # nothing of the rest of the game
    rec("table", None, table, img)
    rec("table", None, table, img)
    assert rec.count == 1  # same advice, too soon
    for t in range(1, 200):
        now["t"] = float(t)
        rec("table", None, unknown, img)
    kept = rec.count
    assert 25 <= kept <= 35  # one every 2 s for the 60 s in which the result screen comes up
