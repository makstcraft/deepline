"""Screen capture: dxcam (Desktop Duplication, fast) with an mss fallback.

grab(rect) returns a BGR numpy array of that screen rectangle. Rects are absolute
pixels on the primary monitor: {"x","y","w","h"}.
"""
from __future__ import annotations

import logging
import sys
import threading
import time

import numpy as np

log = logging.getLogger(__name__)


def set_dpi_aware() -> None:
    """Make Windows report physical pixels, so capture and clicks line up at 125%/150% scale."""
    if sys.platform != "win32":
        return
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            log.warning("could not set DPI awareness")


class Capture:
    def __init__(self, backend: str = "auto", monitor: int = 0):
        self.name = "none"
        self._dx = None
        self._mss = None
        self._local = threading.local()
        # dxcam is ONE desktop-duplication stream and is not thread-safe: concurrent grabs
        # (reel loop + locate thread) raise COMError -2005270527 and kill the backend
        # (Dec 12 live autotest, reproduced offline). Every grab holds this lock.
        self._lock = threading.Lock()
        self._last: dict[tuple, np.ndarray] = {}
        self.monitor = monitor
        if backend in ("auto", "dxcam") and sys.platform == "win32":
            try:
                import dxcam
                self._dx = dxcam.create(output_idx=monitor, output_color="BGR")
                if self._dx is None:
                    raise RuntimeError("dxcam.create returned None")
                self.name = "dxcam"
            except Exception as e:
                log.warning("dxcam unavailable (%s), falling back to mss", e)
                self._dx = None
        if self._dx is None:
            self.name = "mss"
        log.info("capture backend: %s", self.name)

    def _get_mss(self):
        # mss instances are not thread-safe; keep one per thread.
        sct = getattr(self._local, "sct", None)
        if sct is None:
            import mss
            sct = mss.mss()
            self._local.sct = sct
        return sct

    def screen_size(self) -> tuple[int, int]:
        sct = self._get_mss()
        mon = sct.monitors[self.monitor + 1]
        return mon["width"], mon["height"]

    def grab(self, rect: dict, fresh: bool = False) -> np.ndarray | None:
        """fresh: never serve the cached frame (dxcam returns None when it sees no new
        desktop frame); fall back to an mss grab instead. Used for the catch-line OCR, where
        a cached frame made 3 catches read the previous catch's line."""
        with self._lock:
            return self._grab(rect, fresh)

    def _grab(self, rect: dict, fresh: bool = False) -> np.ndarray | None:
        from .winrel import resolve
        rect = resolve(rect)  # client-relative rects follow the Roblox window
        x, y, w, h = int(rect["x"]), int(rect["y"]), int(rect["w"]), int(rect["h"])
        key = (x, y, w, h)
        if self._dx is not None:
            try:
                frame = self._dx.grab(region=(x, y, x + w, y + h))
            except Exception:
                log.exception("dxcam grab failed, switching to mss")
                self._dx = None
                self.name = "mss"
                frame = None
            else:
                # dxcam returns None when the screen has not changed since the last grab.
                if frame is None and not fresh:
                    return self._last.get(key)
                if frame is not None:
                    self._last[key] = frame
                    return frame
        try:
            sct = self._get_mss()
            mon = sct.monitors[self.monitor + 1]
            shot = sct.grab({"left": mon["left"] + x, "top": mon["top"] + y,
                             "width": w, "height": h})
            frame = np.asarray(shot)[:, :, :3]
            self._last[key] = frame
            return frame
        except Exception:
            log.exception("mss grab failed")
            return None

    def grab_full(self) -> np.ndarray | None:
        w, h = self.screen_size()
        if self._dx is not None:
            # dxcam may return None on an unchanged screen; retry briefly.
            for _ in range(20):
                try:
                    with self._lock:
                        f = self._dx.grab()
                except Exception:
                    break
                if f is not None:
                    return f
                time.sleep(0.02)
        return self.grab({"x": 0, "y": 0, "w": w, "h": h})
