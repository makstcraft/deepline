"""Regions stored relative to the Roblox client area.

A stored rect is either
    relative: {"rx": .., "ry": .., "rw": .., "rh": ..}   fractions of the client area
    absolute: {"x": .., "y": .., "w": .., "h": ..}       screen pixels (old configs)
`resolve()` turns either into screen pixels for the current window position and size,
so moving or resizing Roblox never breaks calibration.

Only standard Win32 window queries (find window, client rect). Nothing touches the
Roblox process itself.
"""
from __future__ import annotations

import copy
import logging
import sys
import time

log = logging.getLogger(__name__)

RECT_KEYS = ("rect", "progress_rect", "start_rect", "name_rect")
_cache: dict = {"t": 0.0, "title": None, "rect": None}
_fallback: tuple[int, int, int, int] | None = None


def set_fallback(w: int, h: int) -> None:
    """Client rect used when Roblox isn't found: the whole primary screen."""
    global _fallback
    _fallback = (0, 0, int(w), int(h))


def find_client(title: str = "Roblox") -> tuple[int, int, int, int] | None:
    """(x, y, w, h) in screen pixels of the Roblox window's client area, or None."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    from .autosetup import find_roblox
    hwnd = find_roblox(title)
    if not hwnd:
        return None
    u = ctypes.windll.user32
    if u.IsIconic(hwnd):
        return None
    r = wintypes.RECT()
    if not u.GetClientRect(hwnd, ctypes.byref(r)) or r.right < 50 or r.bottom < 50:
        return None
    pt = wintypes.POINT(0, 0)
    u.ClientToScreen(hwnd, ctypes.byref(pt))
    return pt.x, pt.y, r.right, r.bottom


def client(title: str = "Roblox", max_age: float = 0.5) -> tuple[int, int, int, int]:
    """Cached client rect; falls back to the full screen."""
    now = time.time()
    if _cache["title"] != title or now - _cache["t"] > max_age:
        _cache.update(t=now, title=title, rect=find_client(title))
    return _cache["rect"] or _fallback or (0, 0, 1920, 1080)


def is_rel(r) -> bool:
    return isinstance(r, dict) and "rx" in r


def to_rel(r: dict, c: tuple[int, int, int, int]) -> dict:
    """Absolute screen rect -> fractions of client rect c."""
    cx, cy, cw, ch = c
    return {"rx": round((r["x"] - cx) / cw, 5), "ry": round((r["y"] - cy) / ch, 5),
            "rw": round(r["w"] / cw, 5), "rh": round(r["h"] / ch, 5)}


def to_abs(r: dict, c: tuple[int, int, int, int]) -> dict:
    cx, cy, cw, ch = c
    w, h = max(1, round(r["rw"] * cw)), max(1, round(r["rh"] * ch))
    return {"x": cx + round(r["rx"] * cw), "y": cy + round(r["ry"] * ch), "w": w, "h": h}


def resolve(r, c: tuple[int, int, int, int] | None = None):
    """Screen-pixel rect for a stored rect (relative or absolute); None stays None."""
    if not is_rel(r):
        return r
    return to_abs(r, c or client())


def resolve_tree(obj, c: tuple[int, int, int, int] | None = None):
    """Deep copy of a calibration / rod-profile dict with every stored rect resolved.
    A reel calib's `band_f` (band rows as fractions of the outer box height) becomes
    `band` in pixels of the resolved box."""
    c = c or client()
    out = copy.deepcopy(obj)

    def walk(o):
        if isinstance(o, dict):
            for k in list(o):
                v = o[k]
                if k in RECT_KEYS or (k in ("cash",) and is_rel(v)):
                    o[k] = resolve(v, c)
                else:
                    walk(v)
            if "band_f" in o and isinstance(o.get("rect"), dict):
                h = o["rect"]["h"]
                o["band"] = [round(o["band_f"][0] * h), round(o["band_f"][1] * h)]
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(out)
    return out


def migrate(cfg_data: dict, c: tuple[int, int, int, int] | None = None) -> bool:
    """Convert absolute rects in a config dict to client-relative, in place.
    Old configs were calibrated on a full-screen Roblox, so without a live window we
    assume the client was the whole screen saved in calibration.screen."""
    cal = cfg_data.setdefault("calibration", {})
    if cal.get("coords") == "client":
        return False
    if c is None:
        scr = cal.get("screen")
        c = find_client() or ((0, 0, int(scr[0]), int(scr[1])) if scr else None) or _fallback
    if c is None:
        return False
    changed = False

    def conv(holder: dict, key: str) -> None:
        nonlocal changed
        r = holder.get(key)
        if isinstance(r, dict) and "x" in r and "w" in r:
            holder[key] = to_rel(r, c)
            changed = True

    for reg in (cal.get("regions") or {}).values():
        if isinstance(reg, dict):
            conv(reg, "rect")
    for k in list((cal.get("boxes") or {})):
        conv(cal["boxes"], k)
    for prof in ((cfg_data.get("reel") or {}).get("profiles") or {}).values():
        calib = isinstance(prof, dict) and prof.get("calib")
        if not calib:
            continue
        h = (calib.get("rect") or {}).get("h")
        if calib.get("band") and h and "band_f" not in calib:
            calib["band_f"] = [round(calib["band"][0] / h, 5), round(calib["band"][1] / h, 5)]
        for k in RECT_KEYS:
            conv(calib, k)
    cal["coords"] = "client"
    if changed:
        log.info("calibration migrated to client-relative coordinates (client %s)", c)
    return True
