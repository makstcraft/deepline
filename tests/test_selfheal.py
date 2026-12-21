"""Self-heal never saves a reel box that fails Fathom's whole-strip check.

Run: .venv\\Scripts\\python -m tests.test_selfheal

Live 12:11 (Dec 12): self-heal re-learned a box above the reel strip and rated it "good".
autocal.relocate_reel now runs reel_box_ok (reelfind.box_ok, the locator's own check) on the
found box against the frame it came from and skips the save if it fails.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deepline import autocal  # noqa: E402
from tests import test_reelfind as RF  # noqa: E402


def px(r):
    x, y, w, h = RF._abs(r)
    return {"x": x, "y": y, "w": w, "h": h}


def run(m, rect_rel, shot):
    """relocate_reel with a fake watcher that 'found' rect_rel; returns (saved, events)."""
    ev, saved = [], []
    res = autocal.Result(reel={"rect": px(rect_rel), "band": [10, 20]}, shot=shot, frames=[shot] * 12)
    real_watch, real_save = autocal.watch, autocal.save_reel
    autocal.watch = lambda *a, **k: (types.SimpleNamespace(res=res), (0, 0, RF.CW, RF.CH))
    autocal.save_reel = lambda *a, **k: saved.append(1) or "good"
    try:
        eng = types.SimpleNamespace(cfg=types.SimpleNamespace(get=lambda k, d=None: d), cap=None,
                                    running=True, d_reel=types.SimpleNamespace(m=m),
                                    debug=types.SimpleNamespace(event=lambda k, **kw: ev.append((k, kw))),
                                    reload_after_reel=False)
        autocal.relocate_reel(eng, "default")
    finally:
        autocal.watch, autocal.save_reel = real_watch, real_save
    return bool(saved), ev


def main() -> int:
    if not RF.FIXTURES_OK:
        print("SKIP: tests/fixtures (game screenshots) are not in this repository")
        return 0
    m = RF._model()
    if m is None:
        print("SKIP (no model file)")
        print(json.dumps({"failed": 0}))
        return 0
    shot = RF.scene(300)
    fails = 0
    saved, ev = run(m, RF.BAD, shot)
    ok = not saved and any(k == "recalibrate" and kw.get("ok") is False for k, kw in ev)
    print(("ok   " if ok else "FAIL ") + f"box that cuts the bar: saved={saved} {ev[-1][1] if ev else ''}")
    fails += not ok
    saved, ev = run(m, RF.STORED, shot)
    ok = saved
    print(("ok   " if ok else "FAIL ") + f"whole-strip box: saved={saved}")
    fails += not ok
    above = dict(RF.STORED, ry=RF.STORED["ry"] - 0.12)          # the live failure: box above the strip
    saved, ev = run(m, above, shot)
    ok = not saved
    print(("ok   " if ok else "FAIL ") + f"box above the strip: saved={saved}")
    fails += not ok
    print(json.dumps({"failed": fails}))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
