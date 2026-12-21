"""Auto setup before fishing. Each step can be turned off in Settings.

1. focus   - bring the Roblox window to the front
2. layout  - move/resize it to the saved layout (Settings > Save window layout)
3. zoom    - scroll fully in (first person-ish view, steadier UI)
4. look    - hold right mouse and drag down so the camera looks at the water
5. equip   - press the rod's hotbar key; if a cast bar is calibrated, verify
             with a short test hold and press again if the rod isn't out

Only keyboard/mouse input and standard Win32 window calls (find, focus, move).
Nothing here reads or writes Roblox's memory or files.
"""
from __future__ import annotations

import logging
import sys
import time

log = logging.getLogger(__name__)


def find_roblox(title: str = "Roblox"):
    """HWND of the top-level window whose title contains `title`, or None."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes
    u = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _):
        if not u.IsWindowVisible(hwnd):
            return True
        n = u.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(n + 1)
        u.GetWindowTextW(hwnd, buf, n + 1)
        if title.lower() in buf.value.lower() and "deepline" not in buf.value.lower():
            found.append(hwnd)
            return False
        return True

    u.EnumWindows(cb, 0)
    return found[0] if found else None


def window_rect(hwnd) -> tuple[int, int, int, int] | None:
    if hwnd is None:
        return None
    import ctypes
    from ctypes import wintypes
    r = wintypes.RECT()
    ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(r))
    return r.left, r.top, r.right - r.left, r.bottom - r.top


def focus(hwnd, inp=None, maximise: bool = False) -> bool:
    """Bring Roblox to the front (and maximise it) with window calls only: no key or mouse
    input. Windows lets a background process take the foreground when it attaches to the
    foreground window's input queue for the call."""
    import ctypes
    u, k = ctypes.windll.user32, ctypes.windll.kernel32
    u.ShowWindow(hwnd, 3 if maximise else 9)   # SW_MAXIMIZE / SW_RESTORE
    fg = u.GetForegroundWindow()
    if fg == hwnd:
        time.sleep(0.3)
        return True
    me = k.GetCurrentThreadId()
    other = u.GetWindowThreadProcessId(fg, None) if fg else 0
    attached = bool(other and other != me and u.AttachThreadInput(me, other, True))
    try:
        u.BringWindowToTop(hwnd)
        ok = bool(u.SetForegroundWindow(hwnd))
    finally:
        if attached:
            u.AttachThreadInput(me, other, False)
    time.sleep(0.4)
    return ok or u.GetForegroundWindow() == hwnd


def is_maximised(hwnd) -> bool:
    import ctypes
    return bool(hwnd) and bool(ctypes.windll.user32.IsZoomed(hwnd))


def save_layout(cfg, title: str = "Roblox") -> dict | None:
    r = window_rect(find_roblox(title))
    if not r:
        return None
    layout = {"x": r[0], "y": r[1], "w": r[2], "h": r[3]}
    cfg.set("setup.layout", layout)
    return layout


def run(cfg, inp, cast_check=None, say=lambda m: None) -> list[str]:
    """Run the enabled steps. Returns a list of what happened (for the log/UI)."""
    done: list[str] = []
    steps = cfg.get("setup") or {}
    if not steps.get("enabled", True):
        return done
    title = cfg.get("watchdog.window_title") or "Roblox"
    hwnd = find_roblox(title)
    if hwnd is None:
        done.append("Roblox window not found (setup skipped)")
        return done
    import ctypes
    if steps.get("focus", True):
        mx = bool(steps.get("maximise", True))
        say("Focusing Roblox")
        done.append(("focused" if focus(hwnd, inp, mx) else "focus refused by Windows") +
                    (" + maximised" if mx and is_maximised(hwnd) else ""))
    lay = steps.get("layout")
    if steps.get("apply_layout") and lay:
        ctypes.windll.user32.MoveWindow(hwnd, lay["x"], lay["y"], lay["w"], lay["h"], True)
        time.sleep(0.5)
        done.append("window moved to saved layout")
    x, y, w, h = window_rect(hwnd)
    cx, cy = x + w // 2, y + h // 2
    if steps.get("zoom", True):
        say("Zooming in")
        inp.move(cx, cy)
        for _ in range(int(steps.get("zoom_notches", 25))):
            inp.wheel(1)
            time.sleep(0.02)
        done.append("zoomed in")
    if steps.get("look_down", True):
        say("Looking at the water")
        inp.move(cx, cy)
        inp.mouse_down("right")
        try:
            for _ in range(int(steps.get("look_steps", 20))):
                inp.move_rel(0, int(steps.get("look_px", 25)))
                time.sleep(0.015)
        finally:
            inp.mouse_up("right")
        done.append("looked down")
    if steps.get("equip", True):
        say("Equipping rod")
        slot = str(cfg.get("totems.rod_slot", 1))
        inp.tap(slot)
        time.sleep(0.6)
        if cast_check is not None:
            ok = cast_check()
            if ok is False:
                # Hotbar keys toggle: it was already out and we just put it away.
                inp.tap(slot)
                time.sleep(0.6)
                done.append("rod re-equipped after check")
            else:
                done.append("rod equipped" if ok else "rod pressed (unverified)")
        else:
            done.append("rod key pressed (unverified, no cast bar calibrated)")
    log.info("auto setup: %s", "; ".join(done))
    return done
