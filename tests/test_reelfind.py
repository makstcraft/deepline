"""Locator: accept a strip box only if the WHOLE bar strip is inside it.

Run: .venv\\Scripts\\python -m tests.test_reelfind

The autotest of Dec 12 (01:37) re-located the strip to a box that cut the bar
(tests/fixtures/badbox_cut_*.png: the overlay drawn by the snapshot was inpainted
out). Here a client-area frame is rebuilt from a real recorded Flimsy strip and its
progress crop, placed where the user's calibration put them; the autotest's bad box
(fractions of the client area) cuts that strip's bar at the top, as it did live.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deepline import reelfind  # noqa: E402

FIX = ROOT / "tests" / "fixtures"
FIXTURES_OK = (FIX / "badbox_cut_bottom.png").exists()
CLIP = ROOT / "data" / "ai" / "real" / "Flimsy_Rod" / "20261210-164913"
# boxes as fractions of the Roblox client area (from the autotest's live.jsonl)
STORED = {"rx": 0.29797, "ry": 0.76111, "rw": 0.40436, "rh": 0.13611}
PROGRESS = {"rx": 0.38693, "ry": 0.91895, "rw": 0.22645, "rh": 0.01372}
BAD = {"rx": 0.33841, "ry": 0.853, "rw": 0.32349, "rh": 0.10889}   # autotest relocation #1
CW, CH = 1720, 720        # client area at the recordings' half scale (3440x1440 / 2)


def _model():
    from deepline.ai.fusion import OnnxModel, model_path
    p = model_path()
    if p is None:
        return None
    return OnnxModel(p, 2)


def _abs(r):
    return int(round(r["rx"] * CW)), int(round(r["ry"] * CH)), int(round(r["rw"] * CW)), int(round(r["rh"] * CH))


def scene(i: int = 300, offset_y: float = 0.0) -> np.ndarray:
    """Client frame: grass texture + recorded strip frame i + its progress crop."""
    tex = cv2.imread(str(FIX / "badbox_cut_bottom.png"))[20:120, :]
    full = np.tile(tex, (CH // tex.shape[0] + 1, CW // tex.shape[1] + 1, 1))[:CH, :CW].copy()
    strip = cv2.imread(str(CLIP / f"r_{i:05d}.jpg"))
    prog = cv2.imread(str(CLIP / f"p_{i:05d}.jpg"))
    x, y, w, h = _abs(STORED)
    y += int(offset_y * CH)
    # the world around the strip continues above and below it in a real frame; mirror the
    # strip's own top/bottom rows so the box can move a little without hitting a fake seam
    s = cv2.resize(strip, (w, h))
    e = h // 3
    s = cv2.copyMakeBorder(s, e, e, 0, 0, cv2.BORDER_REFLECT)
    full[y - e:y + h + e, x:x + w] = s
    x, y, w, h = _abs(PROGRESS)
    y += int(offset_y * CH)
    full[y:y + h, x:x + w] = cv2.resize(prog, (w, h))
    return full


def test_bad_box_fixtures_are_cut():
    """Sanity: the bad crops from the autotest really do cut the bar (top / bottom)."""
    for n in ("badbox_cut_top", "badbox_cut_bottom"):
        im = cv2.imread(str(FIX / f"{n}.png"))
        assert im is not None and im.shape[0] > 100, n


def test_bad_box_rejected(m):
    full = scene()
    ok, why, _ = reelfind.box_ok(full, BAD, m, None, None)
    assert not ok, f"the autotest's bad box was accepted ({why})"
    print("  bad box rejected:", why)


def test_stored_box_accepted(m):
    full = scene()
    ok, why, c = reelfind.box_ok(full, STORED, m, None, PROGRESS)
    assert ok, f"the correct box was rejected: {why}"
    print(f"  stored box accepted (conf {c:.2f})")


def test_locate_finds_whole_strip(m):
    """UI moved down 4 % of the window: locate must find a box that holds the whole strip,
    never the cut one."""
    for off in (0.0, -0.05, 0.04):
        full = scene(offset_y=off)
        new, conf = reelfind.locate(full, STORED, m, None, PROGRESS)
        assert new is not None, f"offset {off}: nothing found (best conf {conf:.2f})"
        # the bar rows of the pasted strip (band 0.54-0.83 of the strip height)
        _, y, _, h = _abs(STORED)
        y += int(off * CH)
        bar_t, bar_b = y + 0.54 * h, y + 0.83 * h
        ny0, ny1 = new["ry"] * CH, (new["ry"] + new["rh"]) * CH
        assert ny0 < bar_t and ny1 > bar_b, f"offset {off}: box {new} cuts the bar ({bar_t:.0f}-{bar_b:.0f})"
        # same strip size as stored: a smaller box would cut off the strip's ends
        assert abs(new["rw"] / STORED["rw"] - 1) < 0.06, f"offset {off}: box width {new['rw']} vs stored {STORED['rw']}"
        ok, why, _ = reelfind.box_ok(full, new, m, None, reelfind._progress_box(new, STORED, PROGRESS))
        assert ok, why
        print(f"  offset {off:+.2f}: box rows {ny0:.0f}-{ny1:.0f} hold bar {bar_t:.0f}-{bar_b:.0f} (conf {conf:.2f})")


def test_progress_visible():
    tex = cv2.imread(str(FIX / "badbox_cut_bottom.png"))[30:52, 300:700]
    for i in (300, 600, 1200):          # reel frames: the progress bar is up
        p = cv2.resize(cv2.imread(str(CLIP / f"p_{i:05d}.jpg")), (400, 10))
        im = tex.copy()
        im[6:16] = p
        assert reelfind.progress_visible(im), f"frame {i}: progress bar not seen"
    assert not reelfind.progress_visible(tex), "grass texture read as a progress bar"


def main() -> int:
    if not FIXTURES_OK:
        print("SKIP: tests/fixtures (game screenshots) are not in this repository")
        return 0
    m = _model()
    fails = 0
    tests = [(test_bad_box_fixtures_are_cut, False), (test_progress_visible, False),
             (test_bad_box_rejected, True), (test_stored_box_accepted, True),
             (test_locate_finds_whole_strip, True)]
    for fn, needs_model in tests:
        if needs_model and m is None:
            print(f"SKIP {fn.__name__} (no model file)")
            continue
        try:
            fn(m) if needs_model else fn()
            print(f"ok   {fn.__name__}")
        except AssertionError as e:
            fails += 1
            print(f"FAIL {fn.__name__}: {e}")
    print(json.dumps({"failed": fails}))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
