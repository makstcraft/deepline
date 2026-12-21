"""The fishing state machine.

Idle -> Cast -> Shake -> Reel -> Catch -> Cast ...

Every state has a timeout. Leaving a state always releases the mouse. The kill
switch flips input off and releases everything, from any thread.
"""
from __future__ import annotations

import logging
import threading

import numpy as np
import time
from collections import deque
from enum import Enum

from . import ocr
from .autotune import AutoTune
from .capture import Capture
from .boxguard import BoxGuard, LocateJob
from .controller import Gains, ReelController
from .db import Store
import cv2

from . import reel as reelmod
from .detectors import CastDetector, CatchDetector, ShakeDetector
from .reel import RodReelDetector
from .watchdog import roblox_rect
from .discord import Discord
from .extras import Extras
from .inputs import InputBackend

log = logging.getLogger(__name__)


def build_detectors(calibration: dict, profile: dict | None, min_blob_px: int = 60,
                    profile_name: str | None = None, sens: dict | None = None,
                    ref: dict | None = None) -> dict:
    """Detectors from a calibration dict + rod profile. Shared by the engine and replay."""
    regs = calibration.get("regions") or {}
    return {"shake": ShakeDetector(regs.get("shake"), min_blob_px),
            "reel": _reel_detector(profile, profile_name, sens, ref),
            "catch": CatchDetector(regs.get("catch")),
            "cast": CastDetector(regs.get("cast"))}


def rod_mismatch(expected: float | None, seen: float, tol: float = 0.25) -> str | None:
    """Bar width this reel vs the profile's learned one (both fractions of the strip)."""
    if expected is None or expected <= 0:
        return None
    if abs(seen - expected) > tol * expected:
        return f"bar width {seen:.3f} vs {expected:.3f} learned for this profile: another rod equipped?"
    return None


def _reel_detector(profile, profile_name, sens, ref):
    """Classical per-rod detector, wrapped with the AI model when enabled
    (detect.source: auto / ai / classical)."""
    classical = RodReelDetector(profile, profile_name, sens, ref)
    try:
        from .ai.fusion import wrap
        return wrap(classical, sens, profile_name)
    except Exception:
        log.exception("AI reel detector unavailable; using classical")
        return classical


class S(str, Enum):
    IDLE = "idle"
    CAST = "cast"
    SHAKE = "shake"
    REEL = "reel"
    CATCH = "catch"


def shape_changed(calib_screen, client) -> str | None:
    """The reel box is stored relative to the client area, which survives resizing at the same
    aspect ratio. Across aspect ratios the strip's relative width depends on how Fisch scales
    its UI (unknown): offline replay (tools/setup_matrix.py) found a 3440x1417 box carried to
    16:9 comes back 0.70-0.90x the strip's width, cutting its ends, yet passing the
    whole-strip check. So a changed shape asks for a new auto-calibration instead."""
    if not calib_screen or not client or len(calib_screen) < 2:
        return None
    a0 = calib_screen[0] / max(1, calib_screen[1])
    a1 = client[2] / max(1, client[3])
    if abs(a1 / a0 - 1) > 0.05:
        return (f"The Roblox window shape changed since this rod was calibrated "
                f"({calib_screen[0]}x{calib_screen[1]} -> {client[2]}x{client[3]}): "
                f"run Auto-calibrate again (catch one fish by hand)")
    return None


def reelfind_scales():
    from .reelfind import SCALES
    return SCALES


class Engine:
    def __init__(self, cfg, cap: Capture, inp: InputBackend, store: Store, discord: Discord,
                 debug=None):
        self.cfg, self.cap, self.inp, self.store, self.discord = cfg, cap, inp, store, discord
        if debug is None:
            from .debug import Debug
            debug = Debug(cfg)
        self.debug = debug
        self.paused = False
        self.pause_reason = ""
        self.state = S.IDLE
        self.running = False
        self.killed = False
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.autotune = AutoTune(cfg)
        self.extras = Extras(cfg, inp, click=self._click_center)
        self.last_progress = time.time()
        self.run_started: float | None = None
        self.run_s_total = 0.0
        self.fps = 0.0
        self.message = "Idle"
        self.reel_preview: dict = {}
        self.last_seen = {"cast": 0.0, "shake": 0.0, "reel": 0.0, "catch": 0.0}
        self.rod_ok: bool | None = None
        self.recent_catch: deque = deque(maxlen=20)
        self.retry_requested = False
        self.last_detect: dict = {}
        self.region_covered = False
        self._load_detectors()

    # ---------------------------------------------------------------- control
    def _build_detectors(self, calib_override: dict | None = None) -> tuple[dict, tuple]:
        """Detectors for the stored boxes (or for the active rod with calib_override), plus
        the client rect they were resolved against. Pure: assigns nothing, so it can run in
        the locate thread."""
        from . import winrel
        name = self.cfg.get("reel.active_profile")
        client = winrel.client(self.cfg.get("watchdog.window_title") or "Roblox", 0)
        prof = self.cfg.get(f"reel.profiles.{name}")
        if calib_override is not None:
            prof = dict(prof or {})
            prof["calib"] = calib_override
        dets = build_detectors(winrel.resolve_tree(self.cfg.get("calibration") or {}, client),
                               winrel.resolve_tree(prof, client),
                               self.cfg.get("shake.min_blob_px", 60), name,
                               self.cfg.get("detect") or {})
        return dets, client

    def _load_detectors(self) -> None:
        # Stored rects are relative to the Roblox client area; detectors get pixels
        # for where the window is right now (reloaded when it moves or resizes).
        dets, self._client = self._build_detectors()
        self._set_detectors(dets)

    def _set_detectors(self, dets: dict) -> None:
        self.d_shake, self.d_reel = dets["shake"], dets["reel"]
        self.d_catch, self.d_cast = dets["catch"], dets["cast"]

    def region_rects(self) -> dict:
        out = {}
        for name in ("cast", "shake", "reel", "catch"):
            d = getattr(self, f"d_{name}", None)
            if d is not None and d.rect:
                out[name] = d.rect
        for extra in ("progress_rect", "start_rect", "name_rect"):
            r = getattr(self.d_reel, extra, None)
            if r:
                out[extra.replace("_rect", "")] = r
        return out

    def reload(self) -> None:
        self._load_detectors()

    def _follow_window(self) -> None:
        """Rebuild detectors when the Roblox client area moved or changed size."""
        from . import winrel
        c = winrel.client(self.cfg.get("watchdog.window_title") or "Roblox")
        if c != getattr(self, "_client", None):
            log.info("Roblox window moved/resized to %s, re-resolving regions", c)
            self.debug.event("window", client=list(c))
            self._load_detectors()

    def start(self) -> tuple[bool, str]:
        if self.running:
            return True, "already running"
        self._load_detectors()
        calib = self.cfg.get(f"reel.profiles.{self.cfg.get('reel.active_profile')}.calib") or {}
        msg = shape_changed(calib.get("screen"), getattr(self, "_client", None))
        if msg:
            return False, msg
        needs_shake = self.cfg.get("shake.mode", "nav") != "nav" or self.cfg.get("shake.color_hint", False)
        if not self.d_reel.ok or (needs_shake and not self.d_shake.ok):
            return False, ("Calibrate this rod's reel bar (Reel tuning > Calibrate rod)"
                           + (" and the shake area (Settings)" if needs_shake else "") + " first")
        self.killed = False
        self.inp.enabled = True
        self.running = True
        self._stop.clear()
        self.store.ensure_session()
        self.run_started = time.time()
        self.last_progress = time.time()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="engine")
        self._thread.start()
        log.info("started")
        return True, "running"

    def stop(self, reason: str = "stopped") -> None:
        if not self.running:
            self.inp.release_all()
            return
        self.running = False
        self._stop.set()
        self.inp.release_all()
        if self._nav_on:
            self._toggle_nav(False)
        if self.run_started:
            dt = time.time() - self.run_started
            self.run_s_total += dt
            self.store.add_run_time(dt)
            self.run_started = None
        self._set(S.IDLE, reason)
        log.info("stopped: %s", reason)

    def kill(self) -> None:
        """Emergency stop. Must never raise or block.
        Also called on every shutdown path (App.quit, window closing, after webview exits),
        so only a kill that actually stops a running engine is logged as an emergency."""
        was_running, was_killed = self.running, self.killed
        self.killed = True
        self.running = False
        self._stop.set()
        self.inp.enabled = False
        self.inp.release_all()
        self.state = S.IDLE
        if was_running:
            self.message = "Killed (F8)"
            log.warning("EMERGENCY KILL: engine stopped, input released")
        elif not was_killed:
            log.info("kill: engine was not running (shutdown); input released")
        else:
            log.debug("kill: already stopped; input released again")
        if self.run_started:
            self.run_s_total += time.time() - self.run_started
            self.run_started = None

    def toggle(self) -> None:
        if self.running:
            self.stop("stopped by user")
        else:
            ok, msg = self.start()
            if not ok:
                self.message = msg

    def pause(self, reason: str = "paused") -> None:
        """Stop sending input but keep the session. The loop waits until resume()."""
        if not self.paused:
            self.paused = True
            self.pause_reason = reason
            self.inp.release_all()
            self.debug.event("pause", reason=reason, state=self.state.value)
            log.info("paused: %s", reason)

    def resume(self) -> None:
        if self.paused:
            self.paused = False
            self.pause_reason = ""
            self.last_progress = time.time()
            self.debug.event("resume", state=self.state.value)
            log.info("resumed")

    def _grab(self, region: str, rect, fresh: bool = False):
        img = (self.cap.grab(rect, fresh=True) if fresh else self.cap.grab(rect)) if rect else None
        self.debug.record_frame(region, img)
        return img

    def run_seconds(self) -> float:
        return self.run_s_total + ((time.time() - self.run_started) if self.run_started else 0)

    def request_retry(self, why: str) -> None:
        self.retry_requested = True
        self.store.add_recovery(why)

    # ---------------------------------------------------------------- helpers
    _nav_on = False

    def _set(self, st: S, msg: str = "") -> None:
        if st != self.state:
            log.debug("state %s -> %s", self.state.value, st.value)
            self.debug.event("state", frm=self.state.value, to=st.value, msg=msg)
        self.state = st
        self.message = msg or st.value
        self.last_progress = time.time()

    def _sleep(self, s: float) -> bool:
        """Sleep that wakes on stop. Returns False if we should stop."""
        return not self._stop.wait(s)

    def _alive(self) -> bool:
        """True while the current state should keep going (False also when paused)."""
        return self.running and not self._stop.is_set() and not self.paused

    def _toggle_nav(self, on: bool) -> None:
        key = self.cfg.get("shake.nav_toggle_key", "\\")
        if self._nav_on != on:
            self.inp.tap(key)
            self._nav_on = on

    # ---------------------------------------------------------------- loop
    def _loop(self) -> None:
        try:
            if self.cfg.get("setup.enabled", True):
                from . import autosetup
                self._set(S.IDLE, "auto setup")
                done = autosetup.run(self.cfg, self.inp, None,
                                     say=lambda m: setattr(self, "message", m))
                self.debug.event("setup", done=done)
            threading.Thread(target=self._money_loop, daemon=True, name="money").start()
            self._set(S.CAST)
            while self.running and not self._stop.is_set():
                self._follow_window()
                if self.paused:
                    self.inp.release_all()
                    self.last_progress = time.time()
                    self._sleep(0.1)
                    continue
                if self.retry_requested:
                    self.retry_requested = False
                    self.inp.release_all()
                    self._toggle_nav(False)
                    self.inp.tap(str(self.cfg.get("totems.rod_slot", 1)))
                    self._sleep(0.3)
                    self.inp.tap(str(self.cfg.get("totems.rod_slot", 1)))
                    self._sleep(0.6)
                    self._set(S.CAST, "recovering")
                st = self.state
                if st == S.CAST:
                    self._do_cast()
                elif st == S.SHAKE:
                    self._do_shake()
                elif st == S.REEL:
                    self._do_reel()
                elif st == S.CATCH:
                    self._do_catch()
                else:
                    break
        except Exception:
            log.exception("engine crashed")
            self.message = "Crashed, see log"
            self.discord.stuck("Engine crashed, see log")
        finally:
            self.inp.release_all()
            if self.running:
                self.stop("engine ended")

    def _do_cast(self) -> None:
        if self.reload_after_reel:
            self.reload_after_reel = False
            self._load_detectors()
        for i in self.extras.due_totems():
            self.extras.use_totem(i)
            if not self._alive():
                return
        bait = self.extras.on_cast()
        if bait == "empty" and self.cfg.get("experimental.bait") and \
                self.cfg.get("bait.stop_when_empty"):
            self.discord.stuck("Out of bait")
            self.stop("out of bait")
            return
        self._set(S.CAST, "casting")
        max_hold = float(self.cfg.get("cast.max_hold_s", 2.5))
        perfect = bool(self.cfg.get("cast.perfect_cast", True))
        release_at = float(self.cfg.get("cast.release_at", 0.95))
        hold_s = float(self.cfg.get("cast.hold_s", 0.94))
        self.inp.mouse_down()
        t0 = time.perf_counter()
        seen = False
        try:
            if self.d_cast.ok and perfect:
                while self._alive() and time.perf_counter() - t0 < max_hold:
                    p = self.d_cast.power(self._grab("cast", self.d_cast.rect))
                    if p is not None:
                        seen = True
                        self.last_seen["cast"] = time.time()
                        if p >= release_at:
                            break
                    time.sleep(0.004)
            else:
                self._sleep(hold_s if perfect else 0.3)
        finally:
            self.inp.mouse_up()
        if self.d_cast.ok:
            self.rod_ok = seen
            if not seen:
                log.info("cast bar never showed: rod probably not equipped")
                self.request_retry("Re-equipped rod")
                return
        self._sleep(float(self.cfg.get("cast.after_cast_wait_s", 0.4)))
        self._set(S.SHAKE, "waiting for a bite")

    def _click(self, pt) -> bool:
        """Click only if the point is inside the Roblox window (never anywhere else)."""
        rect = roblox_rect(self.cfg.get("watchdog.window_title") or "Roblox")
        if rect is not None:
            l, t, r, b = rect
            if not (l <= pt[0] < r and t <= pt[1] < b):
                self.debug.event("click_blocked", pt=pt, window=rect)
                log.warning("click outside Roblox blocked at %s: stopping", pt)
                self.stop("safety: a click outside the Roblox window was blocked")
                return False
        self.inp.click(*pt)
        return True

    def _click_center(self, pt=None) -> bool:
        """Click at pt, or the Roblox window centre; never outside Roblox."""
        if pt is None:
            rect = roblox_rect(self.cfg.get("watchdog.window_title") or "Roblox")
            if rect is None:  # not Windows: nothing to guard
                self.inp.click()
                return True
            l, t, r, b = rect
            if r <= l:
                return False
            pt = ((l + r) // 2, (t + b) // 2)
        return self._click(pt)

    START_FRAMES = 4      # consecutive confirming frames before a reel counts as started
    START_GATE_S = 1.0    # no reel start this soon after shaking/waiting began
    _shake_t0 = 0.0

    def _reel_started(self) -> tuple[bool, dict]:
        """Has the reel UI appeared in the stored box?
        Live autotests (Dec 12): one fused reading at conf >= 0.4 "started" reels 0.01-0.1 s
        after shaking began (no bite yet): the classical detector reads wood texture as a
        bar. Now a frame only confirms if the model itself judges the crop a real reel
        (reelfind.valid), or, without a model, classical conf >= 0.6; START_FRAMES such
        frames in a row are needed. The calibrated start-text template still counts alone."""
        from .reelfind import valid
        img = self._grab("reel", self.d_reel.rect)
        r = self.d_reel.read(img, time.perf_counter())
        d = self.d_reel
        use_model = getattr(d, "m", None) is not None and getattr(d, "source", "classical") != "classical"
        if img is None:
            ok = False
        elif use_model:
            ok = bool(r.present) and valid(getattr(d, "last_model", None))
        else:
            ok = bool(r.present) and r.conf_bar >= 0.6
        prog = None
        pr = getattr(d, "progress_rect", None)
        if ok and pr:
            # a real reel always shows its progress bar (recordings: 31/32 reel frames vs
            # 3/84 non-reel); Fathom alone read wood texture as a reel at conf 0.87
            from .reelfind import progress_visible
            pimg = self.cap.grab({"x": pr["x"], "y": pr["y"] - pr["h"] // 2,
                                  "w": pr["w"], "h": pr["h"] * 2})
            prog = progress_visible(pimg)
            ok = prog
        if time.time() - self._shake_t0 < self.START_GATE_S:
            ok = False            # no bite lands this soon after the cast
        self._start_streak = self._start_streak + 1 if ok else 0
        tpl = 0.0
        if not ok and self.d_reel.start_rect:
            simg = self.cap.grab(self.d_reel.start_rect)
            if simg is not None:
                tpl = self.d_reel.start_seen(cv2.cvtColor(simg, cv2.COLOR_BGR2GRAY))
        info = {"bar": bool(r.present), "conf_bar": round(float(r.conf_bar), 3),
                "confirmed": bool(ok), "progress_seen": prog, "streak": self._start_streak, "start_tpl": round(tpl, 3)}
        return self._start_streak >= self.START_FRAMES or tpl >= 0.65, info

    _start_streak = 0
    _last_catch_text = None

    def _do_shake(self) -> None:
        """Wait for the bite and shake until the reel starts.

        nav (default): Enter on Roblox's own UI-navigation selection every `nav_press_every_s`,
        navigation re-toggled every `nav_retoggle_s` (reselects the current shake button),
        until the reel-start check fires; bounded by wait_bite_s + shake_s from the cast. The
        shake-colour detector is NOT used (its calibrated dark grey matched the game world on
        every frame, live Dec 12), unless `shake.color_hint` is on: then Enter is pressed only
        while it sees a button. Never clicks.
        click / click_gone: the user's choice; these need the colour detector and click it."""
        mode = self.cfg.get("shake.mode", "nav")
        interval = float(self.cfg.get("shake.interval_s", 0.05))
        wait_bite = float(self.cfg.get("timeouts.wait_bite_s", 60))
        shake_to = float(self.cfg.get("timeouts.shake_s", 25))
        press = self.cfg.get("shake.nav_press_key", "enter")
        press_every = float(self.cfg.get("shake.nav_press_every_s", 0.3))
        retoggle = float(self.cfg.get("shake.nav_retoggle_s", 3.0))
        hint = bool(self.cfg.get("shake.color_hint", False))
        t0 = time.time()
        self._start_streak = 0
        self._shake_t0 = t0
        last_press = last_toggle = 0.0
        first_shake: float | None = None
        located = False
        self.message = "waiting for a bite"
        while self._alive() and not self.retry_requested:
            now = time.time()
            started, info = self._reel_started()
            if not started and not located and mode != "nav" and first_shake is not None and \
                    now - self.last_seen.get("shake", now) > 2.5:
                # click modes only: shaking stopped but the stored box shows no reel: search
                located = True
                if self._locate_reel("shakes ended, no reel in the stored box"):
                    started, info = self._reel_started()
            if started:
                self._toggle_nav(False)
                self.last_seen["reel"] = now
                self.debug.event("reel_start", **info)
                self._set(S.REEL, "reeling")
                return
            if now - t0 > wait_bite + shake_to:
                self._toggle_nav(False)
                self.store.add_recovery("No reel after cast, recast")
                self._set(S.CAST, "shake timed out")
                return
            if mode == "nav":
                see = True
                if hint:
                    pt = self.d_shake.find(self._grab("shake", self.d_shake.rect))
                    see = pt is not None
                    if pt:
                        self.last_seen["shake"] = now
                if see and now - last_press >= press_every:
                    if self._nav_on and now - last_toggle >= retoggle:
                        self._toggle_nav(False)            # periodic re-toggle: reselects
                        self._sleep(0.05)
                    if not self._nav_on:
                        self._toggle_nav(True)
                        last_toggle = time.time()
                    self.inp.tap(press, 0.02)
                    last_press = time.time()
                    self.last_progress = now
            else:
                pt = self.d_shake.find(self._grab("shake", self.d_shake.rect))
                if pt:
                    self.last_seen["shake"] = now
                    self.last_progress = now
                    self.debug.event("shake", pt=pt, mode=mode)
                    if first_shake is None:
                        first_shake = now
                        self.message = "shaking"
                    if mode == "click_gone":
                        # Hammer the same spot until the button there is gone (max 1 s).
                        t1 = time.time()
                        while self._alive() and time.time() - t1 < 1.0:
                            if not self._click(pt):
                                break
                            self._sleep(interval)
                            nxt = self.d_shake.find(self._grab("shake", self.d_shake.rect))
                            if not nxt or abs(nxt[0] - pt[0]) + abs(nxt[1] - pt[1]) > 40:
                                break
                    else:
                        self._click(pt)
            self._sleep(interval)
        self._toggle_nav(False)

    # ---------------------------------------------------------------- money
    money_start: float | None = None
    money_last: float | None = None
    money_t0: float | None = None

    def _money_loop(self) -> None:
        """OCR the calibrated cash box every N seconds while running."""
        box = (self.cfg.get("calibration.boxes") or {}).get("cash")
        if not box:
            return
        every = float(self.cfg.get("stats.money_every_s", 30))
        while self.running:
            if not self.paused:
                v = ocr.parse_money(ocr.read_text(self.cap.grab(box)))
                if v is not None:
                    if self.money_start is None or v < self.money_start:
                        # first read, or money went down (spent/sold elsewhere): rebase
                        self.money_start, self.money_t0 = v, time.time()
                    self.money_last = v
                    self.debug.event("money", value=v)
            self._stop.wait(every)

    def money_per_hour(self) -> float | None:
        if self.money_start is None or self.money_last is None or not self.money_t0:
            return None
        h = (time.time() - self.money_t0) / 3600
        return (self.money_last - self.money_start) / h if h > 0.05 else None

    def _read_reel_name(self) -> None:
        """OCR 'A <fish>!' once, in the background, so the reel loop never waits on it."""
        rect = self.d_reel.name_rect
        self._reel_name = None
        if not rect:
            return

        def work():
            for _ in range(3):
                img = self.cap.grab(rect)
                name = reelmod.parse_reel_name(ocr.read_text(img))
                if name:
                    self._reel_name = name
                    self.debug.event("reel_name", name=name)
                    return
                time.sleep(0.4)
        threading.Thread(target=work, daemon=True).start()

    def _do_reel(self) -> None:
        tuning = self.autotune.gains_for_next_reel()
        base = tuning or {"aim_ahead_s": self.cfg.get("reel.aim_ahead_s"),
                          "bar_control": self.cfg.get("reel.bar_control"),
                          "smoothing": self.cfg.get("reel.smoothing")}
        ctl = ReelController(Gains(float(base["aim_ahead_s"]), float(base["bar_control"]),
                                   float(base["smoothing"]),
                                   float(self.cfg.get("reel.deadzone", 0.01)),
                                   str(self.cfg.get("reel.target", "inside")),
                                   float(self.cfg.get("reel.centre_dz", 0.1)),
                                   bool(self.cfg.get("reel.edge_guard", False))),
                             self.cfg.get("reel.mode", "predictive"),
                             max_coast_s=float(self.cfg.get("reel.max_coast_s", 0.35)))
        if self.cfg.get("reel.controller", "nudge") == "rl":
            try:
                from .ai.rlcontrol import RLController, model_path
                if model_path():
                    ctl = RLController(max_coast_s=float(self.cfg.get("reel.max_coast_s", 0.35)))
                else:
                    log.warning("reel.controller = rl but models/reelrl.onnx is missing: using predictive")
            except Exception:
                log.exception("RL controller failed to load: using predictive")
        if self.cfg.get("reel.controller", "nudge") == "nudge":
            # opt-in (not default: see REPORT): hold / release / 10-20-40 ms taps, learns the
            # bar's dynamics online from its own inputs, centre target with a dead zone
            from .nudge import NudgeController, NudgeGains
            ctl = NudgeController(NudgeGains(taps=bool(self.cfg.get("reel.nudge_taps", False)),
                                             target=str(self.cfg.get("reel.nudge_target", "centre"))),
                                  max_coast_s=float(self.cfg.get("reel.max_coast_s", 0.35)))
        lost_limit = int(self.cfg.get("reel.lost_frames", 45))
        # hard cap: no Fisch reel lasts a minute; the Dec 12 autotest ran reels for 80+ s on a
        # box that cut the bar (progress stuck at 0.04-0.17)
        timeout = min(float(self.cfg.get("timeouts.reel_s", 60)),
                      float(self.cfg.get("timeouts.reel_hard_s", 60)))
        low = float(self.cfg.get("debug.low_conf", 0.35))
        self._reel_end = "reel ended"
        det = self.d_reel
        det.reset()
        self._read_reel_name()
        t0 = time.time()
        crop0, valid0 = self.crop_frames, self.crop_valid
        prog_peak, valid_run, bad_since = 0.0, 0, None
        guard = BoxGuard(t0, verify=not self._box_verified)
        if self._loc_job is not None and self._loc_job.done:      # finished after last reel
            job, self._loc_job = self._loc_job, None
            if job.error is None and self._apply_locate(job.result):
                guard.found = self._box_verified = True
                det = self.d_reel
                det.reset()
        self._reel_w = []
        self._nv_t = time.time()
        missing = 0
        frames = inside = seen = 0
        confs: list[float] = []
        prog_first = prog_last = None
        prog_t0 = prog_t1 = None
        fps_t, fps_n = time.perf_counter(), 0
        self.store.bump("reels")
        self.reel_progress = None
        last_r = None
        last_img = None
        try:
            while self._alive() and not self.retry_requested:
                t_frame = time.perf_counter()        # frame grabbed -> input sent latency
                img = self._grab("reel", det.rect)
                r = det.read(img, time.perf_counter())
                ok_crop = self._crop_check(det)
                if ok_crop is not None:
                    vt = time.time()
                    if ok_crop:
                        self.no_valid_s = 0.0
                    else:
                        self.no_valid_s += vt - getattr(self, "_nv_t", vt)
                    self._nv_t = vt
                    if self.no_valid_s >= 30:
                        self.debug.event("safety_stop", reason="no valid reel for 30 s")
                        self.stop("safety: no valid reel crop for 30 s")
                        break
                    guard.note(vt, ok_crop)
                # box guard: the locator runs in its own thread (LocateJob); this loop never
                # waits on it and keeps steering on the current box meanwhile
                now = time.time()
                job = self._loc_job
                if job is not None and job.done:
                    self._loc_job = None
                    res = job.result if job.error is None else \
                        {"why": job.why, "ok": False, "conf": 0.0, "reason": f"error: {job.error}"}
                    if self._apply_locate(res):
                        guard.found = True
                        self._box_verified = True
                        if not res.get("kept"):
                            det = self.d_reel
                            det.reset()
                why_loc = guard.want(now, self._loc_job is not None)
                if why_loc:
                    guard.started(now)
                    verify = why_loc.startswith("first reel")
                    self._loc_job = LocateJob(lambda w=why_loc, v=verify: self._locate_work(w, v), why_loc)
                if guard.start_window_over(now):
                    log.warning("reel box: no valid reel crop after %.0f s of re-locating; "
                                "steering on the stored box (unverified)", now - t0)
                    self.debug.event("box_unverified", s=round(now - t0, 1),
                                     tries=guard.tries)
                if guard.abort(now):
                    self._reel_end = "no valid crop"
                    log.warning("reel aborted: no valid reel crop for %.0f s after re-locating",
                                now - guard.last_valid)
                    self.debug.event("reel_abort", reason="no valid crop",
                                     s=round(now - t0, 1), tries=guard.tries)
                    break
                prog = None
                if det.progress_rect:
                    prog = det.progress(self._grab("progress", det.progress_rect))
                    if prog is not None:
                        self.reel_progress = prog
                        if prog_first is None:
                            prog_first, prog_t0 = prog, time.time()
                        prog_last, prog_t1 = prog, time.time()
                r.progress = prog
                # Reel over? Live autotest 12:44: progress climbed to ~0.9 and dropped to 0.01
                # in one step (bar full -> UI gone = caught), but the crop still "read" junk, so
                # the loop ran 10 s more and the catch line was gone before the OCR looked.
                if prog is not None:
                    if prog_peak >= 0.75 and prog <= 0.05:
                        self._reel_end = "reel ended (progress full)"
                        log.info("reel ended: progress %.2f -> %.2f", prog_peak, prog)
                        break
                    prog_peak = prog if prog > 0.05 else prog_peak
                if ok_crop is not None:
                    if ok_crop:
                        valid_run += 1
                        bad_since = None
                    elif valid_run >= 60:
                        bad_since = bad_since or time.time()
                        if time.time() - bad_since >= 0.75:
                            self._reel_end = "reel ended (crop lost)"
                            log.info("reel ended: no valid crop for 0.75 s after %d valid", valid_run)
                            break
                fps_n += 1
                pc = time.perf_counter()
                if pc - fps_t >= 0.5:
                    self.fps = fps_n / (pc - fps_t)
                    fps_t, fps_n = pc, 0
                self.region_covered = r.covered
                if r.covered:
                    # Popup / menu over the track (or the reel just ended): let go, wait.
                    self.inp.mouse_up()
                    self.debug.event("covered", state="reel")
                if not r.present:
                    missing += 1
                    if missing == 1 and last_r is not None and last_r.fish is not None and \
                            last_r.bar_l is not None and not (last_r.bar_l <= last_r.fish <= last_r.bar_r):
                        self.debug.snapshot("lost_fish", last_img, self._marks(last_r),
                                            {"state": "reel", "conf_bar": last_r.conf_bar})
                    if missing >= lost_limit:
                        self._reel_end = "reel ended"
                        break
                    continue
                missing = 0
                frames += 1
                confs.append(r.conf_bar)
                self.last_seen["reel"] = time.time()
                self.last_progress = time.time()
                d = ctl.step(r)
                if hasattr(det, "note_input"):
                    det.note_input(d.hold)   # passive input check (no extra input)
                self.last_detect["reel"] = {"fish": r.fish, "bar_l": r.bar_l, "bar_r": r.bar_r,
                                            "conf_bar": r.conf_bar, "conf_fish": r.conf_fish,
                                            "progress": prog, "method": r.method}
                if self.debug.on:
                    t_ms = round((time.perf_counter() - pc) * 1000, 2)
                    self.debug.event("reel", fish=r.fish, bar_l=r.bar_l, bar_r=r.bar_r,
                                     conf_bar=r.conf_bar, conf_fish=r.conf_fish,
                                     method=r.method, progress=prog, hold=d.hold,
                                     target=d.target, err=d.error, coast=d.coasting,
                                     fps=round(self.fps), ms=t_ms,
                                     lat_ms=round((time.perf_counter() - t_frame) * 1000, 2))
                    if min(r.conf_bar, r.conf_fish) < low:
                        self.debug.snapshot("low_conf", img, self._marks(r, d.target),
                                            {"conf_bar": r.conf_bar, "conf_fish": r.conf_fish})
                if d.tap_ms:
                    self.inp.mouse_tap(d.tap_ms)          # timed press, released by the tap thread
                elif d.hold:
                    self.inp.cancel_tap()
                    self.inp.mouse_down()
                else:
                    self.inp.cancel_tap()
                    self.inp.mouse_up()
                if r.fish is not None and r.bar_l is not None:
                    seen += 1
                    inside += r.bar_l <= r.fish <= r.bar_r
                self.reel_preview = {"fish": r.fish if r.fish is not None else d.target,
                                     "bar_l": r.bar_l, "bar_r": r.bar_r,
                                     "target": d.target, "progress": prog,
                                     "conf_bar": r.conf_bar, "conf_fish": r.conf_fish,
                                     "t": time.time()}
                last_r, last_img = r, img
                if time.time() - t0 > timeout:
                    self._reel_end = "timeout"
                    why = self._why_long(frames, inside, seen, confs, prog_first, prog_last,
                                         self.crop_frames - crop0, self.crop_valid - valid0)
                    self.store.add_recovery("Reel timed out")
                    log.warning("reel timed out after %.0f s: %s", time.time() - t0, why)
                    self.debug.event("reel_timeout", s=round(time.time() - t0, 1), why=why,
                                     frames=frames, progress_first=prog_first, progress_last=prog_last)
                    break
        finally:
            self.inp.cancel_tap()
            self.inp.mouse_up()
            self.region_covered = False
        if hasattr(ctl, "dynamics"):
            log.info("bar dynamics learned this reel: %s", ctl.dynamics())
            self.debug.event("bar_dynamics", **ctl.dynamics())
        self._last_reel_quality = (inside / seen) if seen else 0.0
        # Progress gained per second during the fight: a much richer tuning signal
        # than win/lose. None if we never read the progress bar.
        self._last_progress_rate = None
        if prog_first is not None and prog_t1 and prog_t1 - prog_t0 > 0.5:
            self._last_progress_rate = (prog_last - prog_first) / (prog_t1 - prog_t0)
        if frames == 0:
            self.debug.snapshot("reel_nothing", self._grab("reel", det.rect),
                                {"text": ["no reel frames"]}, {"state": "reel"})
        self._last_prog = prog_last
        self._rod_check(getattr(self, "_reel_w", []))
        self._check_heal(frames, confs)
        self._set(S.CATCH, "checking catch")

    def _rod_check(self, widths: list) -> str | None:
        """Sanity check only, never routes: the bar width (fraction of the strip) seen this
        reel vs the width learned for the active profile. A big difference usually means a
        different rod is equipped than the profile is named for. Logs a warning."""
        if len(widths) < 30:
            return None
        name = self.cfg.get("reel.active_profile")
        w = float(np.median(widths))
        key = f"reel.profiles.{name}.bar_w_seen"
        ref = self.cfg.get(key)
        msg = rod_mismatch(ref, w)
        if ref is None:
            self.cfg.set(key, round(w, 4))
        elif msg:
            log.warning("rod check (profile %s): %s", name, msg)
            self.debug.event("rod_mismatch", profile=name, expected=ref, seen=round(w, 4), msg=msg)
        return msg

    @staticmethod
    def _why_long(frames, inside, seen, confs, prog_first, prog_last, crop_n, crop_ok) -> str:
        """Best guess at why a reel ran into the timeout, from what the reel loop saw."""
        parts = []
        if crop_n and crop_ok / crop_n < 0.5:
            parts.append(f"reel crop valid only {crop_ok / crop_n:.0%} of frames (box off the strip?)")
        med = float(np.median(confs)) if confs else 0.0
        if med < 0.5:
            parts.append(f"low bar confidence (median {med:.2f})")
        if prog_first is not None and prog_last is not None and prog_last - prog_first < 0.1:
            parts.append(f"progress stuck ({prog_first:.2f} -> {prog_last:.2f})")
        if seen and inside / seen < 0.5:
            parts.append(f"fish in bar only {inside / seen:.0%}")
        if frames == 0:
            parts.append("no tracked frames")
        return "; ".join(parts) or "no clear cause (tracked, progress moving)"

    _low_reels = 0
    _low_total = 0
    _healing = False
    # crop check / auto-locate bookkeeping
    crop_frames = 0
    crop_valid = 0
    no_valid_s = 0.0
    _rod_w: list | None = None
    reload_after_reel = False
    _loc_job = None
    record_only = False
    _box_verified = False    # stored reel box passed the whole-bar check this session

    def _check_heal(self, frames: int, confs: list[float]) -> None:
        """Self-healing: if the bar detector stays unsure for 2 reels in a row (new rod
        skin, moved UI), re-learn the reel bar from the next fish in the background."""
        if not self.cfg.get("detect.self_heal", True):
            return
        thr = float(self.cfg.get("detect.heal_conf", 0.5))
        med = float(np.median(confs)) if confs else 0.0
        low = frames < 5 or med < thr
        self._low_reels = self._low_reels + 1 if low else 0
        if self.debug.on:
            self.debug.event("reel_conf", median=round(med, 3), frames=frames, low=low,
                             streak=self._low_reels)
        self._low_total = self._low_total + 1 if low else 0
        if self.record_only:
            return            # record-only autotest: collect reels, don't stop or self-heal
        if self._low_total >= 3:
            log.warning("reel confidence low for 3 reels in a row: stopping")
            self.debug.event("safety_stop", reason="low confidence 3 reels")
            self.stop("safety: reel confidence low for 3 reels")
            return
        if self._low_reels >= 2 and not self._healing:
            self._low_reels = 0
            self._healing = True
            name = self.cfg.get("reel.active_profile")
            log.info("reel confidence low twice (median %.2f): re-locating the reel bar", med)
            if self.debug.on:
                self.debug.event("recalibrate", start=True, profile=name, median=round(med, 3))

            def work():
                from . import autocal
                try:
                    autocal.relocate_reel(self, name)
                except Exception:
                    log.exception("self-heal failed")
                finally:
                    self._healing = False
            threading.Thread(target=work, daemon=True, name="self-heal").start()

    def _crop_check(self, det) -> bool | None:
        """Was the last frame's crop a real reel (judged by the model)? None = no model."""
        o = getattr(det, "last_model", None)
        if o is None:
            return None
        from .reelfind import valid
        ok = valid(o, float(np.median(self._rod_w)) if self._rod_w and len(self._rod_w) >= 30 else None)
        self.crop_frames += 1
        self.crop_valid += ok
        if ok:
            w = abs(float(o[1]) - float(o[0]))
            self._rod_w = (self._rod_w or [])[-300:] + [w]
            if isinstance(getattr(self, "_reel_w", None), list):
                self._reel_w.append(w)
        return ok

    def _locate_work(self, why: str, verify: bool = False) -> dict:
        """The slow part of locating (grab the client, slide the model over it, build the new
        detectors). Touches no engine state, so it runs in a LocateJob thread while the
        control loop keeps going on the old box. verify: first check the stored box itself
        (whole-bar check) and keep it if it passes."""
        from . import reelfind, winrel
        out = {"why": why, "ok": False, "kept": False, "new": None, "conf": 0.0, "dets": None,
               "calib": None, "old": None, "reason": ""}
        m = getattr(self.d_reel, "m", None)
        name = self.cfg.get("reel.active_profile")
        calib = self.cfg.get(f"reel.profiles.{name}.calib")
        if m is None or not isinstance(calib, dict) or not winrel.is_rel(calib.get("rect")):
            out["reason"] = "no model or no stored box"
            return out
        out["old"] = calib["rect"]
        c = winrel.client(self.cfg.get("watchdog.window_title") or "Roblox", 0)
        full = self._grab_search_area(c, calib["rect"])
        if full is None:
            out["reason"] = "capture failed"
            return out
        ew = float(np.median(self._rod_w)) if self._rod_w and len(self._rod_w) >= 30 else None
        if verify:
            ok, why_, conf = reelfind.box_ok(full, calib["rect"], m, ew,
                                            reelfind._progress_box(calib["rect"], calib["rect"],
                                                                   calib.get("progress_rect")))
            if ok:
                out.update(ok=True, kept=True, conf=conf, reason="stored box passes the whole-bar check")
                return out
            out["reason"] = f"stored box failed: {why_}"
        new, conf = reelfind.locate(full, calib["rect"], m, ew, calib.get("progress_rect"))
        out["conf"] = conf
        if new is None:
            return out
        nc = reelfind.move_calib(calib, new)
        out.update(ok=True, new=new, calib=nc, dets=self._build_detectors(nc)[0])
        return out

    def _grab_search_area(self, c, rel) -> np.ndarray | None:
        """Client-sized image holding only the area reelfind.locate searches (rows 0.38-1.0,
        the strip's centre +- 0.65 of its width at the largest scale); the rest is black.
        A full-client grab holds the capture lock ~21 ms (100 ms cold), which the reel loop
        would wait on; this area is about a third of it."""
        cx = rel["rx"] + rel["rw"] / 2
        half = min(0.5, 0.65 * rel["rw"] * max(reelfind_scales()))
        x0, x1 = max(0.0, cx - half), min(1.0, cx + half)
        y0 = 0.38
        X0, X1 = int(x0 * c[2]), int(x1 * c[2])
        Y0 = int(y0 * c[3])
        part = self.cap.grab({"x": c[0] + X0, "y": c[1] + Y0, "w": X1 - X0, "h": c[3] - Y0})
        if part is None:
            return None
        full = np.zeros((c[3], c[2], 3), np.uint8)
        full[Y0:Y0 + part.shape[0], X0:X0 + part.shape[1]] = part[:, :, :3]
        return full

    def _apply_locate(self, res: dict) -> bool:
        """Control thread: log the job's result and swap in the new box/detectors (cheap)."""
        self.debug.event("relocate", why=res["why"], ok=res["ok"], kept=res.get("kept", False),
                         conf=round(float(res["conf"]), 3), old=res.get("old"), new=res.get("new"),
                         reason=res.get("reason", ""))
        if not res["ok"]:
            log.info("reel strip not found (%s; best conf %.2f%s)", res["why"], res["conf"],
                     f"; {res['reason']}" if res.get("reason") else "")
            return False
        if res.get("kept"):
            log.info("reel box verified (%s): conf %.2f", res["why"], res["conf"])
            return True
        name = self.cfg.get("reel.active_profile")
        self.cfg.set(f"reel.profiles.{name}.calib", res["calib"])
        self._set_detectors(res["dets"])
        log.info("reel strip re-located (%s): %s conf %.2f", res["why"], res["new"], res["conf"])
        return True

    def _locate_reel(self, why: str) -> bool:
        """Synchronous locate (outside the reel loop only, e.g. between shakes)."""
        return self._apply_locate(self._locate_work(why))

    @staticmethod
    def _marks(r, target=None) -> dict:
        return {"fish": r.fish, "bar_l": r.bar_l, "bar_r": r.bar_r, "target": target,
                "progress": r.progress,
                "text": [f"bar {r.conf_bar:.2f} fish {r.conf_fish:.2f} {r.method}"]}

    _last_reel_quality = 0.0
    _last_progress_rate = None
    _reel_name = None
    reel_progress = None

    def _catch_areas(self) -> list[tuple[str, dict]]:
        """Where to OCR for the catch line, as screen rects: the learned line box first,
        then the area derived from the reel strip (both stored relative to the client)."""
        from . import catchtext, winrel
        c = winrel.client(self.cfg.get("watchdog.window_title") or "Roblox", 0.5)
        out = []
        learned = self.cfg.get("catch.text_rect")
        if winrel.is_rel(learned):
            out.append(("learned", learned))
        name = self.cfg.get("reel.active_profile")
        strip = self.cfg.get(f"reel.profiles.{name}.calib.rect")
        if winrel.is_rel(strip):
            out.append(("strip", catchtext.search_rect(strip)))
        return [(k, r, winrel.to_abs(r, c)) for k, r in out]

    def _do_catch(self) -> None:
        """A catch counts ONLY when Windows OCR reads "You just caught". Everything else is a
        loss with a logged reason: fish escaped / timeout / unknown."""
        from . import catchtext
        t0 = time.time()
        timeout = float(self.cfg.get("timeouts.catch_s", 4))
        caught = False
        img = None
        text = ""
        kind = "none"
        areas = self._catch_areas()
        if not areas:
            log.warning("catch check: no reel strip box to derive the catch-text area from")
        if ocr._load() is None:
            log.warning("catch check: Windows OCR unavailable, cannot confirm catches")
        else:
            while self._alive() and time.time() - t0 < timeout and areas:
                for key, rel, rect in areas:
                    img = self._grab("catch", rect, fresh=True)
                    kind, text, box = catchtext.read(img)
                    if kind == "caught":
                        caught = True
                        self.last_seen["catch"] = time.time()
                        if key == "strip" and box is not None:
                            # calibrate: remember where the line is, relative to the client
                            new = catchtext.learned_rect(rel, box, (img.shape[1], img.shape[0]))
                            self.cfg.set("catch.text_rect", new)
                            log.info("catch text area learned: %s", new)
                        break
                    if kind == "escaped":
                        break
                if kind != "none":
                    break
                time.sleep(0.15)
        stale = caught and text.strip() == (self._last_catch_text or "").strip()
        if caught and (stale or catchtext.parse(text)[1] is None) and img is not None:
            # The line types itself in: early reads give "You just caught a" (12:51-13:01:
            # 9 of 16 names unknown). Re-read the same area for up to 1.5 s for the full line.
            t1 = time.time()
            while self._alive() and time.time() - t1 < 2.5:
                time.sleep(0.2)
                img2 = self._grab("catch", rect, fresh=True)
                k2, text2, _ = catchtext.read(img2)
                n2, kg2 = catchtext.parse(text2) if k2 == "caught" else (None, None)
                if n2 and text2.strip() != (self._last_catch_text or "").strip():
                    # keep the best read so far: a name, then name + weight
                    if stale or catchtext.parse(text)[0] is None or kg2 is not None:
                        text, img, stale = text2, img2, False
                    if kg2 is not None:
                        break
        if caught:
            # 13:06-13:07: three catches in a row read the identical line ("Sockeye Salmon
            # 5.1kg! (23.5401"): an old line or cached frame. Still a catch (the line was
            # there and the bar filled) but its name/weight can't be trusted.
            self._last_catch_text = text
            name, kg = (None, None) if stale else catchtext.parse(text)
            info = ocr.CatchInfo(name=name or self._reel_name or "unknown", weight_kg=kg, raw=text)
            parsed = ocr.read_catch(img) if img is not None else ocr.CatchInfo()
            # the old popup parser guesses a mutation from the first word ("You"): rarity only
            info.rarity = parsed.rarity
            prof = self.cfg.get("reel.active_profile", "default")
            self.store.add_catch(name=info.name, weight=info.weight_kg, rarity=info.rarity,
                                 mutation=info.mutation, spot=None, raw=info.raw[:500],
                                 rod=prof, reel_s=time.time() - t0,
                                 track=self._last_reel_quality)
            self.debug.event("catch", name=info.name, rarity=info.rarity, weight=info.weight_kg,
                             mutation=info.mutation, raw=info.raw[:200])
            c = {"name": info.name, "weight": info.weight_kg, "rarity": info.rarity,
                 "mutation": info.mutation, "rare": ocr.is_rare(info.rarity), "t": time.time()}
            self.recent_catch.appendleft(c)
            self.discord.catch(c, self.run_seconds())
            log.info("caught %s (%s, %s kg, %s)", info.name, info.rarity, info.weight_kg,
                     info.mutation)
        else:
            end = getattr(self, "_reel_end", "reel ended")
            prog = getattr(self, "_last_prog", None)
            if kind == "escaped":
                reason = "fish escaped"
            elif end in ("timeout", "no valid crop"):
                reason = end
            elif end == "reel ended (progress full)":
                # the bar filled: in Fisch that is a catch, but only OCR confirms one
                reason = "not confirmed (progress full, catch line not read)"
            elif prog is not None and prog <= 0.05:
                reason = "fish escaped (progress fell to 0)"
            elif ocr._load() is None:
                reason = "unknown (OCR unavailable)"
            else:
                reason = "unknown"
            self.store.bump("lost")
            log.info("no 'You just caught' line: counted as lost (%s)", reason)
            self.debug.event("lost", quality=self._last_reel_quality, reason=reason,
                             ocr=text[:200], reel_end=end, progress=prog)
            if img is not None:
                self.debug.snapshot("catch_missing", img, {"text": [f"lost: {reason}"]},
                                    {"state": "catch"})
        self.autotune.report(self._last_reel_quality, caught, self._last_progress_rate)
        self._sleep(0.6)
        self._set(S.CAST)
