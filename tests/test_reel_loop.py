"""Engine reel loop offline: hard reel timeout, safety stops, and the controller switch.

Run: .venv\\Scripts\\python -m tests.test_reel_loop

The real Engine._do_reel / _check_heal run against a fake detector (scripted readings),
a fake clock (each frame = 1/60 s, so a 60 s reel runs in well under a second) and a
recording input backend that sends nothing anywhere.
"""
from __future__ import annotations

import json
import sys
import types
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deepline import engine as E  # noqa: E402
from deepline.inputs import NullBackend  # noqa: E402
from deepline.reel import ReelReading  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def time(self):
        return self.t

    def perf_counter(self):
        return self.t

    def sleep(self, s):
        self.t += s


class Inp(NullBackend):
    def __init__(self):
        super().__init__()
        self.ev = []

    def _button(self, b, down):
        self.ev.append(down)

    def mouse_tap(self, ms, button="left"):
        self.ev.append(("tap", ms))


class Det:
    """Scripted reel detector: present for `frames` frames (fish inside the bar), then gone."""
    rect = {"x": 0, "y": 0, "w": 100, "h": 20}
    progress_rect = None
    name_rect = None

    def __init__(self, clock, frames=10 ** 9, conf=0.9, model_ok=None):
        self.clock, self.n, self.frames, self.conf = clock, 0, frames, conf
        self.last_model = None if model_ok is None else (0.4, 0.6, 0.5, 1.0, 0.95 if model_ok else 0.1)

    def reset(self):
        pass

    def read(self, img, t=None):
        self.clock.t += 1 / 60
        self.n += 1
        if self.n > self.frames:
            return ReelReading(False, t=self.clock.t)
        return ReelReading(True, fish=0.5, bar_l=0.4, bar_r=0.6, t=self.clock.t,
                           conf_bar=self.conf, conf_fish=self.conf)


class Rec:
    def __init__(self):
        self.ev, self.rec = [], []

    def event(self, kind, **kw):
        self.ev.append((kind, kw))

    def snapshot(self, *a, **k):
        pass

    def bump(self, *a):
        pass

    def add_recovery(self, what):
        self.rec.append(what)

    def add_run_time(self, *a):
        pass

    def gains_for_next_reel(self):
        return None

    on = True


def engine(det, cfg_extra=None):
    e = E.Engine.__new__(E.Engine)
    rec = Rec()
    d = {"reel.aim_ahead_s": 0.18, "reel.bar_control": 0.64, "reel.smoothing": 0.25,
         "reel.active_profile": "default", "detect.self_heal": True}
    d.update(cfg_extra or {})
    e.cfg = types.SimpleNamespace(get=lambda k, dflt=None: d.get(k, dflt), set=lambda k, v, save=True: d.__setitem__(k, v))
    e.debug = e.store = e.autotune = rec
    e.inp = Inp()
    e.d_reel = det
    e._grab = lambda region, rect: None
    e._alive = lambda: e.running
    e.running, e.retry_requested, e.killed = True, False, False
    e.last_seen, e.last_detect = {"reel": 0.0}, {}
    e.state = E.S.REEL
    e._stop = types.SimpleNamespace(set=lambda: None)
    e._nav_on, e.run_started = False, None
    e._set = lambda st, msg="": setattr(e, "message", msg)
    e.message = ""
    e.fps, e.region_covered, e.reel_preview = 0.0, False, None
    e._read_reel_name = lambda: None
    e._loc_job, e._box_verified, e._rod_w = None, True, None
    e.loc_calls = []

    def work(why, verify=False):
        e.loc_calls.append(why)
        return {"why": why, "ok": False, "conf": 0.0, "reason": "test: nothing found"}
    e._locate_work = work
    return e, rec


def patch_clock():
    c = Clock()
    E.time = types.SimpleNamespace(time=c.time, perf_counter=c.perf_counter, sleep=c.sleep)
    return c


def test_hard_timeout():
    c = patch_clock()
    e, rec = engine(Det(c), {"timeouts.reel_s": 90})       # stored 90 s: hard cap must win
    t0 = c.t
    e._do_reel()
    secs = c.t - t0
    assert 59 <= secs <= 62, f"reel ran {secs:.1f} s"
    assert e._reel_end == "timeout"
    ev = [kw for k, kw in rec.ev if k == "reel_timeout"]
    assert ev and ev[0]["why"], "no reel_timeout event with a reason"
    assert rec.rec == ["Reel timed out"]
    assert not e.inp.is_held(), "mouse still held after the reel"
    return f"stopped at {secs:.1f} s, why: {ev[0]['why']}"


def test_normal_end():
    c = patch_clock()
    e, _ = engine(Det(c, frames=300))
    e._do_reel()
    assert e._reel_end == "reel ended"
    return "ended by lost frames"


def test_low_conf_safety_stop():
    c = patch_clock()
    stops = []
    e, rec = engine(Det(c, frames=100, conf=0.1))
    e.stop = lambda reason="": stops.append(reason)
    E.threading = types.SimpleNamespace(Thread=lambda **k: types.SimpleNamespace(start=lambda: None))
    for _ in range(3):
        e.d_reel = Det(c, frames=100, conf=0.1)
        e._do_reel()
    assert stops and "low for 3 reels" in stops[0], stops
    return stops[0]


def test_no_valid_crop_abort():
    """Box never valid: the locator is retried (start window + stale guard), then the reel is
    given up at ~10 s with reason 'no valid crop' (not run to the 60 s cap)."""
    import time as _t
    c = patch_clock()
    e, rec = engine(Det(c, model_ok=False))

    def slow_read(img, t=None, _r=e.d_reel.read):
        _t.sleep(0.0005)          # let the (real) locate threads finish between frames
        return _r(img, t)
    e.d_reel.read = slow_read
    t0 = c.t
    e._do_reel()
    secs = c.t - t0
    assert e._reel_end == "no valid crop", e._reel_end
    assert 9.5 <= secs <= 11.5, f"aborted at {secs:.1f} s"
    assert len(e.loc_calls) >= 2, e.loc_calls
    assert any(k == "box_unverified" for k, _ in rec.ev), "no warning after the 3 s start window"
    assert any(k == "reel_abort" for k, _ in rec.ev)
    assert not e.inp.is_held(), "mouse still held after the abort"
    return f"aborted at {secs:.1f} s after {len(e.loc_calls)} locate tries: {e.loc_calls[:3]}"


def test_locate_swaps_box():
    """Crops invalid at reel start; the (background) locator finds a box; the loop swaps in
    the new detector and the reel carries on to its normal end."""
    import time as _t
    c = patch_clock()
    bad = Det(c, model_ok=False)
    good = Det(c, frames=400, model_ok=True)
    e, rec = engine(bad)
    e.cfg.set("reel.profiles.default.calib", {"rect": {"rx": 0, "ry": 0, "rw": 1, "rh": 1}})

    def work(why, verify=False):
        e.loc_calls.append(why)
        return {"why": why, "ok": True, "kept": False, "conf": 0.9, "new": {"rx": 0.1},
                "calib": {"rect": {"rx": 0.1}}, "dets": {"shake": None, "reel": good,
                                                         "catch": None, "cast": None}, "old": None}
    e._locate_work = work

    def slow_read(img, t=None, _r=bad.read):
        _t.sleep(0.0005)
        return _r(img, t)
    bad.read = slow_read
    e._do_reel()
    assert e.d_reel is good, "detector not swapped"
    assert e._reel_end == "reel ended", e._reel_end
    assert e._box_verified
    return f"swapped after {len(e.loc_calls)} try, reel ended normally"


def test_first_reel_verifies_box():
    c = patch_clock()
    e, _ = engine(Det(c, frames=120, model_ok=True))
    e._box_verified = False
    import time as _t
    r0 = e.d_reel.read

    def slow_read(img, t=None):
        _t.sleep(0.0005)
        return r0(img, t)
    e.d_reel.read = slow_read
    e._do_reel()
    assert e.loc_calls and e.loc_calls[0].startswith("first reel"), e.loc_calls
    return e.loc_calls[0]


def test_loop_never_blocks_on_locator():
    """Real time: the locator takes 0.8 s in its thread; the control loop must keep its frame
    rhythm (no gap > 30 ms beyond the frame time) while it runs."""
    import time as _t
    E.time = _t
    gaps, ts = [], []

    class RealDet(Det):
        def read(self, img, t=None):
            _t.sleep(1 / 60)
            ts.append(_t.perf_counter())
            self.n += 1
            if self.n > 120:                      # 2 s of reel
                return ReelReading(False, t=_t.time())
            return ReelReading(True, fish=0.5, bar_l=0.4, bar_r=0.6, t=_t.time(),
                               conf_bar=0.9, conf_fish=0.9)
    det = RealDet(None, model_ok=False)
    e, _ = engine(det, {"reel.lost_frames": 3})

    from tests import test_reelfind as RF
    if not RF.FIXTURES_OK:
        return "SKIP (tests/fixtures not in this repository)"
    m = RF._model()
    if m is None:
        return "SKIP (no model file)"
    full = RF.scene()
    from deepline import reelfind
    reelfind.locate(full, RF.STORED, m, None, RF.PROGRESS)    # warm-up (first ORT runs allocate)

    def work(why, verify=False):
        # the REAL locator (model inference over ~150 boxes), as the engine's job runs it
        e.loc_calls.append((why, _t.perf_counter()))
        from deepline import reelfind
        reelfind.locate(full, RF.STORED, m, None, RF.PROGRESS)
        e.loc_calls.append(("done", _t.perf_counter()))
        return {"why": why, "ok": False, "conf": 0.0}
    e._locate_work = work
    e._do_reel()
    assert e.loc_calls, "locator never started"
    t_loc = e.loc_calls[0][1]
    t_end = next((t for w, t in e.loc_calls if w == "done"), ts[-1])
    d = [b - a - 1 / 60 for a, b in zip(ts, ts[1:]) if t_loc - 0.02 <= a <= t_end]
    assert d, "no frames while the locator ran"
    worst = max(d) * 1000
    assert worst < 30, f"control loop stalled {worst:.1f} ms while the locator ran"
    return f"worst extra gap {worst:.1f} ms over {len(d)} frames during a {t_end - t_loc:.2f} s locate"


def test_nudge_switch_taps():
    c = patch_clock()
    e, rec = engine(Det(c, frames=200), {"reel.controller": "nudge"})
    e._do_reel()
    dyn = [kw for k, kw in rec.ev if k == "bar_dynamics"]
    assert dyn, "nudge controller did not run"
    return f"inputs {len(e.inp.ev)}, taps {sum(isinstance(x, tuple) for x in e.inp.ev)}"


def test_default_controller_hold_only_centre():
    """Default = Hold-only centre (nudge, no taps); old installs saved with Predictive migrate once."""
    from deepline.config import DEFAULTS, _migrate_controller
    r = DEFAULTS["reel"]
    assert r["controller"] == "nudge" and r["nudge_taps"] is False and r["nudge_target"] == "centre"
    old = {"reel": {"controller": "predictive"}}
    _migrate_controller(old)
    assert old["reel"]["controller"] == "nudge" and old["reel"]["nudge_taps"] is False
    again = {"reel": {"controller": "predictive"}, "migrated_hold_centre": True}
    _migrate_controller(again)
    assert again["reel"]["controller"] == "predictive", "a later pick of Predictive must stick"
    c = patch_clock()
    e, rec = engine(Det(c, frames=200), {})
    e._do_reel()
    assert [kw for k, kw in rec.ev if k == "bar_dynamics"], "default did not run the nudge controller"
    assert not any(isinstance(x, tuple) for x in e.inp.ev), "hold-only default sent taps"
    return "default nudge/hold-only/centre, migration once"


def test_progress_full_ends_reel():
    """Live 12:44: progress 0.15 -> 0.9 then 0.01 in one step = reel complete (caught).
    The loop must end at once, not keep reading junk until an abort."""
    c = patch_clock()
    det = Det(c, model_ok=True)
    det.progress_rect = {"x": 0, "y": 0, "w": 10, "h": 2}
    seq = iter([0.15 + 0.003 * k for k in range(250)] + [0.01] * 2000)
    det.progress = lambda img: next(seq)
    e, rec = engine(det)
    t0 = c.t
    e._do_reel()
    assert e._reel_end == "reel ended (progress full)", e._reel_end
    secs = c.t - t0
    assert secs < 4.5, f"ended after {secs:.1f} s"
    assert not e.inp.is_held()
    return f"ended {secs:.2f} s in, at the drop"


def test_crop_lost_ends_reel():
    """After >= 60 valid crops, 0.75 s of invalid crops ends the reel (UI gone)."""
    c = patch_clock()
    det = Det(c, model_ok=True)
    good, bad = det.last_model, (0.4, 0.6, 0.5, 1.0, 0.1)
    r0 = det.read

    def read(img, t=None):
        det.last_model = good if det.n < 200 else bad
        return r0(img, t)
    det.read = read
    e, rec = engine(det)
    t0 = c.t
    e._do_reel()
    assert e._reel_end == "reel ended (crop lost)", e._reel_end
    secs = c.t - t0
    assert 3.9 < secs < 4.5, f"ended after {secs:.2f} s"
    return f"ended {secs:.2f} s in (invalid from 3.33 s)"


def test_shake_enter_until_reel():
    """Nav mode, default: no colour detector (it must not even be called), Enter every 0.3 s,
    navigation re-toggled every 3 s, never a click, reel start ends the phase."""
    c = patch_clock()
    e, rec = engine(Det(c))
    calls = []
    e.d_shake = types.SimpleNamespace(rect={"x": 0}, find=lambda img: calls.append(1) or (500, 400))
    n = {"k": 0}

    def started():
        n["k"] += 1
        return (c.t - 1_000_000.0 > 9.0), {}
    e._reel_started = started
    e._sleep = c.sleep
    clicks, taps = [], []
    e._click = lambda pt: clicks.append(pt) or True
    e.inp.tap = lambda key, dur=0.0: taps.append(key)
    e._nav_on = False
    e._do_shake()
    enters = taps.count("enter")
    toggles = taps.count("\\")
    assert not calls, "colour detector used with color_hint off"
    assert not clicks, clicks
    assert e.message == "reeling", e.message
    assert 25 <= enters <= 32, enters             # 9 s / 0.3 s
    assert toggles >= 5, toggles                  # on + (off,on) every 3 s + off at the end
    return f"{enters} Enter, {toggles} nav toggles, 0 clicks, detector unused"


def test_shake_timeout_from_cast():
    """No reel ever: the phase ends at wait_bite + shake (85 s) from the cast, no clicks."""
    c = patch_clock()
    e, rec = engine(Det(c))
    e.d_shake = types.SimpleNamespace(rect={"x": 0}, find=lambda img: None)
    e._reel_started = lambda: (False, {})
    e._sleep = c.sleep
    clicks = []
    e._click = lambda pt: clicks.append(pt) or True
    e.inp.tap = lambda key, dur=0.0: None
    e._nav_on = False
    t0 = c.t
    e._do_shake()
    secs = c.t - t0
    assert 84 <= secs <= 87, secs
    assert e.message == "shake timed out" and not clicks
    return f"recast after {secs:.0f} s, 0 clicks"


def test_shake_color_hint_optional():
    """color_hint on: Enter only while the detector sees a button."""
    c = patch_clock()
    e, rec = engine(Det(c), {"shake.color_hint": True})
    seen = {"on": False}
    e.d_shake = types.SimpleNamespace(rect={"x": 0}, find=lambda img: (1, 1) if seen["on"] else None)

    def started():
        t = c.t - 1_000_000.0
        seen["on"] = 3.0 < t < 6.0
        return t > 8.0, {}
    e._reel_started = started
    e._sleep = c.sleep
    taps = []
    e.inp.tap = lambda key, dur=0.0: taps.append((round(c.t - 1_000_000.0, 2), key))
    e._click = lambda pt: True
    e._nav_on = False
    e._do_shake()
    ent = [t for t, k in taps if k == "enter"]
    assert ent and min(ent) >= 2.9 and max(ent) <= 6.1, (min(ent), max(ent))
    return f"{len(ent)} Enter, all while the hint saw a button"


def test_shape_changed():
    f = E.shape_changed
    assert f([3440, 1417], (0, 23, 3440, 1417)) is None
    assert f([3440, 1417], (0, 0, 1720, 708)) is None          # same shape, smaller window
    assert f([3440, 1417], (0, 0, 1920, 1080)), "21:9 -> 16:9 not flagged"
    assert f([1920, 1080], (0, 0, 1280, 720)) is None
    assert f(None, (0, 0, 1920, 1080)) is None                  # old calib without screen
    return "aspect change >5 % asks for auto-calibrate; same shape passes"


def test_kill_logging():
    """Shutdown calls kill() 3 times (App.quit, window closing, after webview exits): an
    engine that was already stopped must not log EMERGENCY KILL; a running one must, once."""
    import logging
    msgs = []

    class H(logging.Handler):
        def emit(self, r):
            msgs.append((r.levelname, r.getMessage()))
    h = H(level=logging.DEBUG)
    E.log.addHandler(h)
    old_level = E.log.level
    E.log.setLevel(logging.DEBUG)
    try:
        c = patch_clock()
        e, _ = engine(Det(c))
        e._stop = types.SimpleNamespace(set=lambda: None)
        e.running = False                      # autotest already stopped the engine
        for _ in range(3):
            e.kill()
        assert not [m for lv, m in msgs if "EMERGENCY" in m], msgs
        assert not e.inp.is_held()
        msgs.clear()
        e.killed, e.running = False, True      # F8 during a run
        e.kill()
        e.kill()
        em = [m for lv, m in msgs if "EMERGENCY" in m]
        assert len(em) == 1, msgs
    finally:
        E.log.removeHandler(h)
        E.log.setLevel(old_level)
    return "shutdown: no emergency line; F8 while running: one"


def main() -> int:
    real_time, real_thr = E.time, E.threading
    fails = 0
    for fn in (test_hard_timeout, test_normal_end, test_low_conf_safety_stop, test_no_valid_crop_abort,
               test_locate_swaps_box, test_first_reel_verifies_box, test_loop_never_blocks_on_locator,
               test_nudge_switch_taps, test_default_controller_hold_only_centre, test_kill_logging,
               test_progress_full_ends_reel, test_crop_lost_ends_reel, test_shake_enter_until_reel,
               test_shake_timeout_from_cast, test_shake_color_hint_optional, test_shape_changed):
        try:
            print(f"ok   {fn.__name__}: {fn()}")
        except Exception as ex:   # noqa: BLE001
            fails += 1
            print(f"FAIL {fn.__name__}: {type(ex).__name__}: {ex}")
        finally:
            E.time, E.threading = real_time, real_thr
    print(json.dumps({"failed": fails}))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
