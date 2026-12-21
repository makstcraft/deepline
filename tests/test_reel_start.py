"""Reel-start check offline (no input anywhere).

Run: .venv\\Scripts\\python -m tests.test_reel_start

Dec 12 live autotests: reels "started" 0.01-0.1 s after shaking began, with no bite: one
fused reading at conf >= 0.4 was enough, and Fathom itself reads the world in the stored box
as a reel (fixture world_false_start.png: the box at the 12:29:24 false start, conf 0.87).
Engine._reel_started now needs, START_FRAMES times in a row and not within START_GATE_S of
the cast: the model's own validity check AND a visible progress bar.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deepline import engine as E  # noqa: E402
from deepline import reelfind  # noqa: E402
from deepline.ai.fusion import FusedReelDetector  # noqa: E402
from tests import test_reelfind as RF  # noqa: E402

FIX = ROOT / "tests" / "fixtures"
FIXTURES_OK = (FIX / "world_false_start.png").exists()


class Clock:
    t = 1_000_000.0

    def time(self):
        return self.t

    def perf_counter(self):
        return self.t


class Classical:
    ok = False
    start_rect = None

    def __init__(self, rect, prog):
        self.rect, self.progress_rect = rect, prog

    def reset(self):
        pass


def make(m, box_img, prog_img):
    """Engine with a real Fathom detector; reel grabs return box_img, progress grabs prog_img."""
    e = E.Engine.__new__(E.Engine)
    rect = {"x": 0, "y": 0, "w": box_img.shape[1], "h": box_img.shape[0]}
    prog = {"x": 0, "y": 1000, "w": 200, "h": 6}
    e.d_reel = FusedReelDetector(Classical(rect, prog), m, "ai")
    e.debug = types.SimpleNamespace(record_frame=lambda *a: None)
    e.cap = types.SimpleNamespace(grab=lambda r: prog_img if r["y"] >= 990 else box_img)
    e._start_streak = 0
    return e


def frames_to_start(e, clock, n=12, t_after_cast=2.0):
    e._shake_t0 = clock.t - t_after_cast
    for k in range(1, n + 1):
        clock.t += 1 / 60
        ok, info = e._reel_started()
        if ok:
            return k, info
    return None, info


def main() -> int:
    if not FIXTURES_OK:
        print("SKIP: tests/fixtures (game screenshots) are not in this repository")
        return 0
    m = RF._model()
    if m is None:
        print("SKIP (no model file)")
        print(json.dumps({"failed": 0}))
        return 0
    clock = Clock()
    E.time = types.SimpleNamespace(time=clock.time, perf_counter=clock.perf_counter, sleep=lambda s: None)
    world = cv2.imread(str(FIX / "world_false_start.png"))
    reel = reelfind._crop(RF.scene(300), 0, 0, RF.STORED)
    clip = RF.CLIP
    bar = cv2.imread(str(clip / "p_00300.jpg"))
    bar = cv2.copyMakeBorder(bar, bar.shape[0] // 2, bar.shape[0] // 2, 0, 0, cv2.BORDER_REPLICATE)
    no_bar = cv2.imread(str(FIX / "world_false_start.png"))[150:170, 400:800]
    fails = 0

    def check(name, cond, msg):
        nonlocal fails
        print(("ok   " if cond else "FAIL ") + name + ": " + msg)
        fails += not cond

    o = m(world)
    check("fixture_fools_model", reelfind.valid(o), f"Fathom on the world crop: conf {o[4]:.2f} (valid={reelfind.valid(o)})")
    k, info = frames_to_start(make(m, world, no_bar), clock)
    check("world_no_start", k is None, f"world crop, no progress bar: started={k} {info}")
    k, info = frames_to_start(make(m, reel, bar), clock)
    check("reel_starts", k == E.Engine.START_FRAMES, f"recorded reel + progress bar: started at frame {k}")
    k, info = frames_to_start(make(m, reel, bar), clock, t_after_cast=0.05)
    check("gate_after_cast", k is None or k > 50, f"reel-looking frames 0.05 s after cast: started={k}")
    k, info = frames_to_start(make(m, reel, no_bar), clock)
    check("needs_progress", k is None, f"reel crop but no progress bar: started={k}")
    print(json.dumps({"failed": fails}))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
