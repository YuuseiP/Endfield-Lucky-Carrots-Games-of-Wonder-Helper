"""One look at the game, after optional clicks (fractions of the window). Brings the game to the front."""
import ctypes
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import cv2  # noqa: E402
import mss  # noqa: E402
import win32gui  # noqa: E402

import assist  # noqa: E402
from wb.autoplay import Mouse  # noqa: E402

ctypes.windll.shcore.SetProcessDpiAwareness(2)
h, _ = assist.find_window()
if not h:
    sys.exit("no game window")
if win32gui.IsIconic(h):
    win32gui.ShowWindow(h, 9)                              # SW_RESTORE
    time.sleep(0.8)
if win32gui.GetForegroundWindow() != h:
    ctypes.windll.user32.keybd_event(0x12, 0, 0, 0)      # Alt: Windows lets a window come to the front after a key
    try:
        win32gui.SetForegroundWindow(h)
    finally:
        ctypes.windll.user32.keybd_event(0x12, 0, 2, 0)
    time.sleep(1.2)
front = win32gui.GetForegroundWindow() == h
print("in front:", front)
if front:
    r, m = assist.client_rect(h), Mouse()
    for a in sys.argv[2:]:
        x, y = map(float, a.split(","))
        m.click(r[0] + int(x * r[2]), r[1] + int(y * r[3]), (r[0] + int(.3 * r[2]), r[1] + int(.02 * r[3])))
        time.sleep(2.6)
    with mss.mss() as s:
        img = assist.grab(s, r)
    cv2.imencode(".jpg", cv2.resize(img, (1280, 720), interpolation=cv2.INTER_AREA))[1].tofile(sys.argv[1])
