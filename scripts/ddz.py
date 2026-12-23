"""Live helper for 环带斗牌: advice and card counter over the game window, and with --auto or --train it plays by itself.

    .venv\\Scripts\\python.exe scripts\\ddz.py            # advice only
    .venv\\Scripts\\python.exe scripts\\ddz.py --auto     # Ctrl+F9 hands the mouse over and takes it back
    .venv\\Scripts\\python.exe scripts\\ddz.py --train    # plays match after match in the training mode
    .venv\\Scripts\\python.exe scripts\\ddz.py --match    # the same against people
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")      # before numpy: more threads only wait for each other here

import argparse
import ctypes
import json
import sys
import threading
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from assist import Overlay, client_rect, find_window, grab  # noqa: E402

from wb.autoplay import Mouse, watch_hotkey  # noqa: E402
from wb.ddz.diary import Diary  # noqa: E402
from wb.ddz.helper import Helper  # noqa: E402
from wb.ddz.pilot import Pilot  # noqa: E402
from wb.ddz.rules import NAMES, show  # noqa: E402
from wb.ddz.tasks import Tasks  # noqa: E402
from wb.vision import Reader  # noqa: E402


class Record:
    """What is kept in runs/ddz-record/: every match as one line of games.jsonl (tools/ddz_games.py shows them), and pictures only
    of trouble, with the ones just before it: something had to be guessed or put right, or nothing could be done."""

    BEFORE, LIMIT = 4, 600

    def __init__(self, mode, everything=False):
        self.dir = ROOT / "runs" / "ddz-record" / time.strftime("%Y%m%d-%H%M%S")
        self.diary = Diary(ROOT / "runs" / "ddz-record" / "games.jsonl", mode)
        self.everything, self.recent, self.last, self.count, self.notes, self.blind = everything, [], None, 0, 0, 0

    def __call__(self, img, v, adv, watch, stuck=False):
        done = self.diary(img, v, adv, watch)
        if done:
            print("记下一局：" + {True: "赢", False: "输", None: "没打完"}[done["won"]] + f"，{len(done['plays'])} 手，{len(done['notes'])} 处要留意", flush=True)
        say = lambda p: p if isinstance(p, str) or p is None else show(p) if p else "?"
        line = None if v is None else {
            "left": [v.left.get(s) for s in range(3)], "landlord": v.landlord, "turn": v.turn,
            "bottom": show(v.bottom) if v.bottom else None, "plays": [say(v.plays.get(s)) for s in range(3)],
            "hand": None if v.hand is None else " ".join(("^" if c.up else "") + NAMES[c.rank] for c in v.hand),
            "buttons": [k for k in ("my_bid", "my_play", "can_play", "can_pass", "no_play") if getattr(v, k)],
            "advice": None if adv is None else adv.title, "log": None if watch.book is None else len(watch.book.log)}
        why = "stuck" if stuck else "note" if len(watch.notes) > self.notes else None
        self.notes = len(watch.notes)
        # cards on the table that stay unread, or my own hand in my turn
        unread = v is not None and v.landlord is not None and ("?" in line["plays"] or (v.my_play and v.hand is None))
        self.blind = self.blind + 1 if unread else 0
        if self.blind == 5:
            why = why or "unread"
        if line is not None and line != self.last:
            jpg = cv2.imencode(".jpg", cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
            self.recent = (self.recent + [(round(time.time(), 2), jpg, line, None)])[-self.BEFORE - 1:]
            self.last = line
        if why and line is None:
            jpg = cv2.imencode(".jpg", cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA))[1]
            self.recent.append((round(time.time(), 2), jpg, {}, None))
        if why or self.everything:
            for t, jpg, d, _ in self.recent:
                self._keep(t, jpg, d, why)
            self.recent = []
        return done

    def _keep(self, t, jpg, d, why):
        if self.count >= self.LIMIT and not self.everything:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        name = f"{self.count:05d}{'-' + why if why else ''}.jpg"
        jpg.tofile(str(self.dir / name))
        with open(self.dir / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": t, "frame": name, **d}, ensure_ascii=False) + "\n")
        self.count += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--match", action="store_true")
    ap.add_argument("--games", type=int, help="with --train or --match: stop after so many matches")
    ap.add_argument("--bombs", type=int, default=0, help="task: play so many bombs or rockets, before winning")
    ap.add_argument("--lords", type=int, default=0, help="task: win so many matches as the landlord")
    ap.add_argument("--since", default=time.strftime("%Y-%m-%d %H:%M:%S"), help="tasks count from this time on")
    ap.add_argument("--pictures", action="store_true", help="keep a picture of every change, not only of trouble")
    ap.add_argument("--interval", type=float, default=0.15)
    args = ap.parse_args()
    import mss
    import mss.exception
    import win32gui
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    reader = Reader()
    helper, record, ov = Helper(reader.glyphs), Record("train" if args.train else "match" if args.match else "helper", args.pictures), Overlay()
    pilot = tasks = None
    if args.bombs or args.lords:
        tasks = helper.tasks = Tasks(record.diary.path, args.since, args.bombs, args.lords)
        print("任务：" + tasks.text(), flush=True)
    if args.auto or args.train or args.match:
        pilot = Pilot(helper, Mouse(), reader, "train" if args.train else "match" if args.match else None, args.games, tasks and tasks.done)
        watch_hotkey(pilot.toggle, threading.Event())
        print("Ctrl+F9 开始或停止自动打。", flush=True)
    hwnd, _ = find_window()
    if not hwnd:
        print("等游戏窗口出现……", flush=True)
    while not hwnd:
        time.sleep(2)
        hwnd, _ = find_window()
    print("斗牌助手已开。", flush=True)
    said = None
    with mss.mss() as sct:
        while win32gui.IsWindow(hwnd):
            rect = client_rect(hwnd)
            if win32gui.GetForegroundWindow() != hwnd or win32gui.IsIconic(hwnd) or min(rect[2:]) < 100:
                ov.hide()
                if pilot:
                    ov.badge((0, 0, 0, 0), "")
                time.sleep(0.4)
                continue
            try:
                img = grab(sct, rect)
            except mss.exception.ScreenShotError:         # minimized just now
                continue
            v, adv = helper(img)
            if adv is None:
                ov.hide()
            else:
                ov.show_at(rect, 0.5, 0.835, adv.title, adv.text)
                if (adv.title, adv.text) != said:
                    said = adv.title, adv.text
                    print(adv.title, "|", adv.text.splitlines()[0], flush=True)
            if pilot:
                ov.badge(rect, pilot.step(rect, img, v, adv, lambda: grab(sct, client_rect(hwnd))))
            if record(img, v, adv, helper.watch, bool(pilot and pilot.stuck)) and tasks:
                print(("任务做满：" if tasks.done() else "任务：") + tasks.text(), flush=True)
            time.sleep(args.interval)
    print("游戏窗口已关闭", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
