"""The js_api object pywebview exposes to the frontend (window.pywebview.api.*).

Every method returns plain JSON-able data and never raises into JS.
"""
from __future__ import annotations

import functools
import logging
import threading
import time

from . import calibration
from .discord import valid_webhook

log = logging.getLogger(__name__)

# Window layout in CSS/logical px (matches app.css): pad + panel + gap + rail + pad.
PAD = 6
RAIL_W = 64
PANEL_W = 404
GAP = 12
UI_H = 660
WIN_W = PAD + PANEL_W + GAP + RAIL_W + PAD
WIN_H = PAD + UI_H + PAD

# Config paths the UI may write. Anything else is refused.
WRITABLE = (
    "hotkeys.", "window.", "shake.mode", "reel.aim_ahead_s", "reel.bar_control",
    "reel.smoothing", "reel.mode", "reel.active_profile", "cast.perfect_cast", "cast.hold_s",
    "watchdog.action", "watchdog.stuck_s", "watchdog.enabled", "discord.rare_catch",
    "discord.any_mutation", "discord.stuck", "discord.hourly", "totems.", "bait.",
    "experimental.", "autotune.catches", "ui.panel", "debug.enabled", "debug.snapshots",
    "debug.record_s", "watchdog.check_window", "detect.", "setup.", "shake.interval_s",
    "reel.profiles.",
    "reel.max_coast_s", "reel.controller",
)


def safe(fn):
    @functools.wraps(fn)
    def wrap(*a, **kw):
        try:
            return fn(*a, **kw)
        except Exception as e:
            log.exception("api %s failed", fn.__name__)
            return {"ok": False, "error": str(e)}
    return wrap


class Api:
    def __init__(self, app):
        self._app = app
        self._seen_catches = 0
        self._seen_recoveries = 0
        self.calib_msg = ""
        self.calibrating = False

    # pywebview walks public attributes; keep internals underscored.
    @property
    def _e(self):
        return self._app.engine

    def js_error(self, msg: str) -> dict:
        """Uncaught frontend error, forwarded by app.js. Logged only."""
        log.warning("js error: %s", str(msg)[:2000])
        return {"ok": True}

    @safe
    def _fathom(self) -> dict:
        """Fathom status for the rail mark and the reel header.
        locked = a reel is being read with confidence; searching = running, no confident reel;
        idle = not running."""
        e = self._app.engine
        det = getattr(e, "d_reel", None)
        p = e.reel_preview or {}
        fresh = bool(p) and time.time() - float(p.get("t", 0)) < 0.6
        conf = p.get("conf_bar") if fresh else None
        status = "idle"
        if e.running:
            status = "locked" if (fresh and e.state.value == "reel" and (conf or 0) >= 0.55) else "searching"
        if self._finfo is None:
            try:
                from .ai.fusion import fathom_info
                self._finfo = fathom_info()
            except Exception:
                self._finfo = {"installed": False}
        ms = getattr(det, "model_ms", None)
        return {"status": status, "conf": round(conf, 3) if conf is not None else None,
                "ms": round(ms, 1) if ms is not None else None,
                "on": hasattr(det, "model_ms"), "source": self._app.cfg.get("detect.source", "auto"),
                **self._finfo}

    _finfo = None

    def state(self) -> dict:
        a, e = self._app, self._app.engine
        store = a.store
        sess = store.session() or {}
        caught = store.catch_count()
        recs = store.recoveries(10)
        run_s = e.run_seconds()
        prev = store.previous_session()
        fph = caught / (run_s / 3600) if run_s > 60 else 0.0
        prev_fph = None
        if prev and prev.get("run_s", 0) > 60:
            n = store.catch_count(prev["id"])
            prev_fph = n / (prev["run_s"] / 3600)
        reels = sess.get("reels", 0) or 0
        lost = sess.get("lost", 0) or 0
        return {
            "ok": True,
            "running": e.running, "killed": e.killed, "state": e.state.value,
            "message": e.message, "run_s": run_s, "fps": round(e.fps),
            "preview": e.reel_preview, "quality": e._last_reel_quality,
            "progress": e.reel_progress, "reel_name": e._reel_name,
            "money": {"per_hour": e.money_per_hour(), "now": e.money_last},
            "watchdog": {"status": a.watchdog.status, "checks": a.watchdog.checks,
                         "age": round(time.time() - a.watchdog.checked_at, 1)},
            "recoveries": recs,
            "badges": {"catches": max(0, caught - self._seen_catches),
                       "alerts": max(0, len(recs) - self._seen_recoveries) if recs else 0},
            "stats": {"fph": round(fph), "prev_fph": round(prev_fph) if prev_fph else None,
                      "caught": caught, "lost": lost,
                      "success": round(100 * (reels - lost) / reels) if reels else None,
                      "mythical": store.count_rarity("Mythical"),
                      "started": sess.get("started"),
                      "buckets": store.buckets(int(a.cfg.get("stats.bucket_min", 10)),
                                               float(a.cfg.get("stats.window_h", 2)))},
            "calibration": calibration.status(a.cfg),
            "calib_msg": self.calib_msg, "calibrating": self.calibrating,
            "autotune": e.autotune.status(),
            "totems": e.extras.totem_timers(),
            "capture": a.cap.name,
            "paused": e.paused, "pause_reason": e.pause_reason,
            "fathom": self._fathom(),
            "debug": {"on": a.debug.on, "forced": a.debug.forced, "recording": a.debug.recording,
                      "control": bool(a.control)},
        }

    @safe
    def doctor(self) -> dict:
        from . import doctor, __version__
        res = doctor.run()
        first = not self._app.cfg.get("doctor.first_run_done", False)
        self._app.cfg.set("doctor.first_run_done", True)
        return {"results": res, "version": __version__, "first": first}

    @safe
    def save_diagnostics(self) -> dict:
        from . import doctor
        p = doctor.save()
        return {"ok": True, "file": doctor.scrub(str(p))}

    @safe
    def version(self) -> dict:
        from . import __version__
        return {"version": __version__, "first_run": not self._app.cfg.get("doctor.first_run_done", False)}

    @safe
    def config(self) -> dict:
        return self._app.cfg.public_snapshot()

    @safe
    def set(self, path: str, value) -> dict:
        if not any(path == p or (p.endswith(".") and path.startswith(p)) for p in WRITABLE):
            return {"ok": False, "error": f"not writable: {path}"}
        self._app.cfg.set(path, value)
        if path.startswith("hotkeys."):
            self._app.hotkeys.rebind(self._app.cfg.get("hotkeys"))
        if path.startswith("detect.") or path.startswith("reel.profiles.") or \
                path == "reel.active_profile":
            self._e.reload()
        if path == "debug.enabled":
            self._app.apply_debug()
        if path == "window.always_on_top":
            self._app.set_on_top(bool(value))
        return {"ok": True}

    @safe
    def set_webhook(self, url: str) -> dict:
        url = (url or "").strip()
        if url and not valid_webhook(url):
            return {"ok": False, "error": "Not a Discord webhook URL"}
        self._app.cfg.set("discord.webhook", url)
        return {"ok": True}

    @safe
    def test_webhook(self) -> dict:
        ok, msg = self._app.discord.test()
        return {"ok": ok, "msg": msg}

    @safe
    def toggle(self) -> dict:
        self._e.toggle()
        self._app.on_run_change()
        return {"ok": True, "running": self._e.running, "msg": self._e.message}

    @safe
    def kill(self) -> dict:
        self._app.kill()
        return {"ok": True}

    @safe
    def recalibrate(self, region: str | None = None) -> dict:
        if self.calibrating:
            return {"ok": False, "error": "already calibrating"}
        if self._e.running:
            self._e.stop("recalibrating")
        regions = [region] if region in calibration.STEPS else None
        threading.Thread(target=self._calibrate, args=(regions,), daemon=True).start()
        return {"ok": True}

    @safe
    def auto_calibrate(self) -> dict:
        """Watch the user catch one fish by hand and find every region (no input sent)."""
        if self.calibrating:
            return {"ok": False, "error": "already calibrating"}
        if self._e.running:
            self._e.stop("auto-calibrating")
        self._app.cfg.set("ui.autocal_prompted", True)

        def work():
            from . import autocal
            self.calibrating = True
            self._autocal_stop = False
            try:
                ok = autocal.auto_calibrate(
                    self._app.cfg, self._app.cap, self._app.cfg.get("reel.active_profile"),
                    say=lambda m: setattr(self, "calib_msg", m),
                    stop=lambda: self._autocal_stop, before_review=self._app.hide_window)
                if ok:
                    self._e.reload()
            except Exception as e:
                log.exception("auto-calibration failed")
                self.calib_msg = f"Auto-calibration failed: {e}"
            finally:
                self.calibrating = False
                self._app.show_window()
        threading.Thread(target=work, daemon=True).start()
        return {"ok": True}

    @safe
    def cancel_calibration(self) -> dict:
        self._autocal_stop = True
        return {"ok": True}

    @safe
    def dismiss_autocal(self) -> dict:
        self._app.cfg.set("ui.autocal_prompted", True)
        return {"ok": True}

    @safe
    def calibrate_rod(self, profile: str | None = None) -> dict:
        if self.calibrating:
            return {"ok": False, "error": "already calibrating"}
        if self._e.running:
            self._e.stop("recalibrating")
        name = profile or self._app.cfg.get("reel.active_profile")

        def work():
            self.calibrating = True
            try:
                self._app.hide_window()
                calibration.calibrate_rod(self._app.cfg, self._app.cap, name,
                                          on_status=lambda m: setattr(self, "calib_msg", m))
                self._e.reload()
            except Exception as e:
                log.exception("rod calibration failed")
                self.calib_msg = f"Calibration failed: {e}"
            finally:
                self.calibrating = False
                self._app.show_window()
        threading.Thread(target=work, daemon=True).start()
        return {"ok": True}

    @safe
    def set_tol(self, region: str, tol: int) -> dict:
        """Colour tolerance for a colour-based detector (shake / catch / cast)."""
        if region not in ("shake", "catch", "cast"):
            return {"ok": False, "error": "no colour tolerance for that"}
        reg = self._app.cfg.get(f"calibration.regions.{region}")
        if not reg:
            return {"ok": False, "error": "calibrate it first"}
        for c in reg.get("colors", {}).values():
            c["tol"] = int(max(2, min(120, tol)))
        self._app.cfg.set(f"calibration.regions.{region}", reg)
        self._e.reload()
        return {"ok": True}

    @safe
    def save_layout(self) -> dict:
        from . import autosetup
        lay = autosetup.save_layout(self._app.cfg, self._app.cfg.get("watchdog.window_title")
                                    or "Roblox")
        return {"ok": bool(lay), "layout": lay,
                "error": None if lay else "Roblox window not found"}

    @safe
    def calibrate_box(self, key: str) -> dict:
        boxes = {"cash": ("Cash display", "box the money counter (just the number)")}
        if key not in boxes or self.calibrating:
            return {"ok": False, "error": "can't calibrate that now"}

        def work():
            self.calibrating = True
            try:
                self._app.hide_window()
                calibration.calibrate_box(self._app.cfg, self._app.cap, key, *boxes[key],
                                          on_status=lambda m: setattr(self, "calib_msg", m))
            finally:
                self.calibrating = False
                self._app.show_window()
        threading.Thread(target=work, daemon=True).start()
        return {"ok": True}

    def _calibrate(self, regions) -> None:
        self.calibrating = True
        try:
            self._app.hide_window()
            say = lambda m: setattr(self, "calib_msg", m)  # noqa: E731
            calibration.calibrate(self._app.cfg, self._app.cap, regions, on_status=say)
            if regions is None:  # full recalibration also covers the active rod's reel
                calibration.calibrate_rod(self._app.cfg, self._app.cap,
                                          self._app.cfg.get("reel.active_profile"),
                                          on_status=say)
            self._e.reload()
        except Exception as e:
            log.exception("calibration failed")
            self.calib_msg = f"Calibration failed: {e}"
        finally:
            self.calibrating = False
            self._app.show_window()

    @safe
    def catches(self, limit: int = 50) -> dict:
        self._seen_catches = self._app.store.catch_count()
        return {"ok": True, "rows": self._app.store.catches(int(limit))}

    @safe
    def seen_alerts(self) -> dict:
        self._seen_recoveries = len(self._app.store.recoveries(10))
        return {"ok": True}

    @safe
    def reset_session(self) -> dict:
        e = self._e
        was = e.running
        if was:
            e.stop("session reset")
        self._app.store.new_session()
        e.run_s_total = 0.0
        self._seen_catches = 0
        return {"ok": True}

    @safe
    def autotune(self, start: bool = True) -> dict:
        if start:
            self._e.autotune.start()
        else:
            self._e.autotune.cancel()
        return {"ok": True, **self._e.autotune.status()}

    @safe
    def panel(self, open_: bool) -> dict:
        self._app.set_panel_open(bool(open_))
        return {"ok": True}

    @safe
    def add_totem(self, name: str = "Totem", every_min: float = 15) -> dict:
        items = self._app.cfg.get("totems.items") or []
        items.append({"name": name or "Totem", "every_min": float(every_min),
                      "night_only": False, "enabled": False})
        self._app.cfg.set("totems.items", items)
        return {"ok": True}

    @safe
    def add_bait(self, name: str = "Bait", count: int = 0) -> dict:
        items = self._app.cfg.get("bait.items") or []
        items.append({"name": name or "Bait", "count": int(count), "capacity": int(count)})
        self._app.cfg.set("bait.items", items)
        return {"ok": True}

    @safe
    def move_window(self, dx: int, dy: int) -> dict:
        self._app.nudge(int(dx), int(dy))
        return {"ok": True}

    @safe
    def record(self) -> dict:
        if not self._app.debug.on:
            return {"ok": False, "error": "Turn on debug mode first"}
        d = self._app.start_recording(float(self._app.cfg.get("debug.record_s", 30)))
        return {"ok": True, "dir": d.name}

    @safe
    def snapshot(self) -> dict:
        if not self._app.debug.on:
            return {"ok": False, "error": "Turn on debug mode first"}
        return {"ok": True, "n": len(self._app.snapshot_all("manual"))}

    @safe
    def pause(self, on: bool = True) -> dict:
        self._e.pause("paused by user") if on else self._e.resume()
        return {"ok": True}

    @safe
    def quit(self) -> dict:
        self._app.quit()
        return {"ok": True}
