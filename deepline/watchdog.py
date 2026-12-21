"""Watchdog: notices when the macro is stuck and acts (retry / stop / stop + ping)."""
from __future__ import annotations

import logging
import sys
import threading
import time

log = logging.getLogger(__name__)


def foreground_title() -> str | None:
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        u = ctypes.windll.user32
        hwnd = u.GetForegroundWindow()
        n = u.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(n + 1)
        u.GetWindowTextW(hwnd, buf, n + 1)
        return buf.value
    except Exception:
        return None


def roblox_rect(title_part: str = "Roblox") -> tuple[int, int, int, int] | None:
    """Screen rect (l, t, r, b) of the foreground window if it is Roblox, else None.
    Off Windows always None (no window guard possible)."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes
        t = foreground_title()
        if not t or title_part.lower() not in t.lower():
            return (0, 0, 0, 0)  # empty rect: nothing is "inside Roblox" right now
        hwnd = ctypes.windll.user32.GetForegroundWindow()
        r = wintypes.RECT()
        ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(r))
        return r.left, r.top, r.right, r.bottom
    except Exception:
        return None


class Watchdog:
    def __init__(self, cfg, engine, discord):
        self.cfg, self.engine, self.discord = cfg, engine, discord
        self.checked_at = 0.0
        self.checks: dict = {}
        self.status = "idle"
        self.unfocused_since: float | None = None
        self.on_fire = None  # set by App: snapshots every region in debug mode
        threading.Thread(target=self._loop, daemon=True, name="watchdog").start()

    def _loop(self) -> None:
        while True:
            try:
                self._tick()
            except Exception:
                log.exception("watchdog tick failed")
            time.sleep(0.2)

    def _tick(self) -> None:
        e = self.engine
        now = time.time()
        self.checked_at = now
        title = foreground_title()
        want = (self.cfg.get("watchdog.window_title") or "Roblox").lower()
        focused = None if title is None else (want in title.lower())
        ui_seen = max(e.last_seen.values()) if e.last_seen else 0
        stuck_s = float(self.cfg.get("watchdog.stuck_s", 45))
        idle_for = now - e.last_progress
        self.checks = {
            "focused": focused,
            "rod": e.rod_ok,
            "ui": (now - ui_seen) < 90 if ui_seen else None,
            "stuck_s": round(idle_for, 1) if e.running else 0,
            "stuck_limit": stuck_s,
        }
        if not e.running or not self.cfg.get("watchdog.enabled"):
            self.status = "idle"
            self.unfocused_since = None
            return
        # Never send input into another window: pause while Roblox isn't focused,
        # resume by itself when it is again. (A popup over the reel is handled inside the
        # engine's reel loop: it lets go of the mouse until the bar is visible again.)
        if focused is False and self.cfg.get("watchdog.check_window"):
            self.unfocused_since = self.unfocused_since or now
            self.status = "Roblox not focused"
            e.pause("Roblox not focused")
            return
        if self.unfocused_since is not None or e.pause_reason in ("Roblox not focused",
                                                                    "region covered"):
            self.unfocused_since = None
            if e.paused and e.pause_reason in ("Roblox not focused", "region covered"):
                e.resume()
        if e.paused:
            self.status = f"Paused: {e.pause_reason}"
            return
        if idle_for > stuck_s:
            action = self.cfg.get("watchdog.action", "stop_ping")
            reason = f"Stuck in {e.state.value} for {int(idle_for)} s"
            log.warning("watchdog: %s -> %s", reason, action)
            e.debug.event("watchdog", reason=reason, action=action)
            if self.on_fire:
                self.on_fire(reason)
            self.fires = getattr(self, "fires", 0) + 1
            if self.fires >= int(self.cfg.get("watchdog.max_fires", 0) or 10 ** 9):
                e.debug.event("safety_stop", reason=f"watchdog fired {self.fires} times")
                e.stop(f"safety: watchdog fired {self.fires} times ({reason})")
                self.status = "stopped"
                return
            if action == "retry":
                e.request_retry(f"Stuck in {e.state.value}, retried")
                e.last_progress = now
            else:
                e.store.add_recovery(f"{reason}, stopped")
                e.stop(reason)
                if action == "stop_ping":
                    self.discord.stuck(reason)
            self.status = "recovered"
        else:
            self.status = "clear" if idle_for < stuck_s * 0.5 else "warn"
