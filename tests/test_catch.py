"""Engine catch path, offline: real Engine._do_catch with a fake frame feed (no game, no input).

Run: .venv\\Scripts\\python -m tests.test_catch

Frames are recorded reel strips: one showing the game's "You just caught ..." line, one
mid-reel without it. Windows OCR (winocr) does the reading, as in the app.
"""
from __future__ import annotations

import json
import sys
from collections import deque
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deepline import engine as E, ocr, winrel  # noqa: E402

REAL = ROOT / "data" / "ai" / "real"
CAUGHT_FRAME = REAL / "Cerebra" / "20261210-211057_Cerebra" / "r_00000.jpg"     # catch line visible
REEL_FRAME = REAL / "Flimsy_Rod" / "20261210-164913" / "r_00300.jpg"           # mid-reel, no line
STRIP = {"rx": 0.3, "ry": 0.4, "rw": 0.4, "rh": 0.2}
CLIENT = (0, 0, 1000, 1000)


class Cfg:
    def __init__(self):
        self.d = {"reel.active_profile": "default", "reel.profiles.default.calib.rect": STRIP,
                  "timeouts.catch_s": 1.0}

    def get(self, k, default=None):
        return self.d.get(k, default)

    def set(self, k, v, save=True):
        self.d[k] = v


class Rec:
    def __init__(self):
        self.ev, self.catches, self.bumps = [], [], []

    def event(self, kind, **kw):
        self.ev.append((kind, kw))

    def snapshot(self, *a, **k):
        pass

    def add_catch(self, **kw):
        self.catches.append(kw)

    def bump(self, k):
        self.bumps.append(k)

    def catch(self, *a):
        pass

    def report(self, *a):
        pass


def make_engine(frame, reel_end="reel ended", prog=0.5):
    e = E.Engine.__new__(E.Engine)
    rec = Rec()
    e.cfg, e.debug, e.store, e.discord, e.autotune = Cfg(), rec, rec, rec, rec
    e.recent_catch, e.last_seen = deque(maxlen=20), {"catch": 0.0}
    e._reel_name, e._last_reel_quality, e._last_progress_rate = None, 0.8, None
    e._reel_end, e._last_prog = reel_end, prog
    e._alive = lambda: True
    e._sleep = lambda s: True
    e._set = lambda *a, **k: None
    e.run_seconds = lambda: 0.0
    grabs = []

    def grab(region, rect, fresh=False):
        grabs.append(rect)
        return frame.copy()
    e._grab = grab
    return e, rec, grabs


def main() -> int:
    if not (CAUGHT_FRAME.exists() and REEL_FRAME.exists()):
        print("SKIP: recorded game frames (data/ai/real) are not in this repository")
        return 0
    if ocr._load() is None:
        print("SKIP: Windows OCR unavailable")
        return 0
    winrel.client = lambda *a, **k: CLIENT
    fails = 0

    e, rec, grabs = make_engine(cv2.imread(str(CAUGHT_FRAME)))
    e._do_catch()
    ok = len(rec.catches) == 1 and "lost" not in rec.bumps
    learned = e.cfg.get("catch.text_rect")
    print(("ok  " if ok else "FAIL") + f" catch line -> catch {rec.catches[:1]}; learned area {learned}")
    fails += not ok
    if not winrel.is_rel(learned):
        print("FAIL catch area not learned"); fails += 1

    # the same line again on the next catch (old line / cached frame): counted, name not trusted
    e._last_catch_text = rec.catches[0]["raw"] if rec.catches else None
    import time as _t
    rec.catches.clear()
    e._do_catch()
    ok = len(rec.catches) == 1 and rec.catches[0]["name"] == "unknown"
    print(("ok  " if ok else "FAIL") + f" identical line twice -> second catch named {rec.catches[0]['name'] if rec.catches else None}")
    fails += not ok

    # the line typing itself in: partial reads first, the full line on the third read
    from deepline import catchtext as CT
    real_read = CT.read
    seq = iter(["You just caught a", "You just caught a Sockeye Salmon at",
                "You just caught a Sockeye Salmon at 6.8kg! (20%)"])
    CT.read = lambda img, ocr_lines=None: ("caught", next(seq, "You just caught a Sockeye Salmon at 6.8kg! (20%)"), None)
    try:
        e, rec, _ = make_engine(cv2.imread(str(CAUGHT_FRAME)))
        e._do_catch()
    finally:
        CT.read = real_read
    c0 = rec.catches[0] if rec.catches else {}
    ok = c0.get("name") == "Sockeye Salmon" and c0.get("weight") == 6.8
    print(("ok  " if ok else "FAIL") + f" line typing in -> {c0.get('name')} {c0.get('weight')} kg")
    fails += not ok

    for end, prog, want in (("reel ended", 0.5, "unknown"), ("timeout", 0.3, "timeout"),
                            ("reel ended", 0.02, "fish escaped (progress fell to 0)")):
        e, rec, _ = make_engine(cv2.imread(str(REEL_FRAME)), end, prog)
        e._do_catch()
        lost = [kw for k, kw in rec.ev if k == "lost"]
        ok = not rec.catches and rec.bumps == ["lost"] and lost and lost[0]["reason"] == want
        print(("ok  " if ok else "FAIL") + f" no line, end={end}, progress={prog} -> {lost[0]['reason'] if lost else None}")
        fails += not ok

    e, rec, _ = make_engine(cv2.imread(str(REEL_FRAME)), "reel ended (progress full)", 0.04)
    e._do_catch()
    lost = [kw for k, kw in rec.ev if k == "lost"]
    ok = lost and lost[0]["reason"].startswith("not confirmed")
    print(("ok  " if ok else "FAIL") + f" no line after progress full -> {lost[0]['reason'] if lost else None}")
    fails += not ok

    from deepline import catchtext
    # real OCR text from the 12:58 live autotest (all three were catches, scored as losses)
    for t in (";GfjClFt caught a Sockeye Salmon at 2.7kg | x1383",
              "Oh'! The Sotkeye Salmon was wearing a | CUICap;jt0s yours now! | J hook",
              "YOU just caught a", "au {irid! You just caught a"):
        k = catchtext.classify([(x, (0, 0, 1, 1)) for x in t.split(" | ")])[0]
        print(("ok  " if k == "caught" else "FAIL") + f" garbled line {t[:40]!r} -> {k}")
        fails += k != "caught"
    for t in ("Click & Hold Anywhere!", "Current Bait: Bagel [x1.935] | Press G", "g. | YO Salmon | ' Bt/iii | x1383"):
        k = catchtext.classify([(x, (0, 0, 1, 1)) for x in t.split(" | ")])[0]
        print(("ok  " if k == "none" else "FAIL") + f" non-catch {t[:40]!r} -> {k}")
        fails += k != "none"

    for exp, seen, bad in ((0.20, 0.21, False), (0.20, 0.70, True), (None, 0.5, False)):
        r = E.rod_mismatch(exp, seen)
        ok = bool(r) == bad
        print(("ok  " if ok else "FAIL") + f" rod check {exp} vs {seen} -> {r}")
        fails += not ok
    print(json.dumps({"failed": fails}))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
