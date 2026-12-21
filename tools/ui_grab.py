"""Screenshot a Deepline window (the real pywebview window, not a browser) for UI checks.

    python tools/ui_grab.py <name> [--title Deepline] [--out docs/ui-check]

Saves <out>/<name>.png cropped to the window. Windows only.
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import sys
from pathlib import Path


def window_rect(title: str) -> tuple[int, int, int, int] | None:
    u = ctypes.windll.user32
    u.FindWindowW.restype = ctypes.c_void_p
    hwnd = u.FindWindowW(None, title)
    if not hwnd:
        return None
    r = wt.RECT()
    ctypes.windll.user32.GetWindowRect(ctypes.c_void_p(hwnd), ctypes.byref(r))
    return r.left, r.top, r.right, r.bottom


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--title", default="Deepline")
    ap.add_argument("--out", default="docs/ui-check")
    a = ap.parse_args()
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    rect = window_rect(a.title)
    if not rect:
        print(f"no window titled {a.title!r}")
        return 1
    from PIL import ImageGrab
    img = ImageGrab.grab(bbox=rect, all_screens=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{a.name}.png"
    img.save(path)
    print(path, img.size, rect)
    return 0


if __name__ == "__main__":
    sys.exit(main())
