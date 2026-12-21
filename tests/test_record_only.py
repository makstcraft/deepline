"""Record-only autotest pieces offline: the Recorder grabs ONLY the reel box and progress box,
only while allowed (engine reeling, Roblox in front), writes r_/p_ + meta in a clip folder the
labelling tab accepts; the engine's low-confidence safety stop is off in record-only mode.

Run: .venv\\Scripts\\python -m tests.test_record_only
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deepline.ai import record as R  # noqa: E402
from deepline import engine as E  # noqa: E402
from deepline import watchdog  # noqa: E402


def main() -> int:
    fails = 0
    tmp = Path(tempfile.mkdtemp(prefix="dl_rec_"))
    old_data, old_fg = R.DATA, watchdog.foreground_title
    R.DATA = tmp
    calib = {"rect": {"rx": 0.3, "ry": 0.76, "rw": 0.4, "rh": 0.13},
             "progress_rect": {"rx": 0.39, "ry": 0.92, "rw": 0.21, "rh": 0.013}, "band_f": [0.54, 0.83]}
    cfg = types.SimpleNamespace(get=lambda k, d=None: {"watchdog.window_title": "Roblox",
                                                       "reel.active_profile": "default",
                                                       "reel.profiles.default": {"calib": calib}}.get(k, d))
    grabs = []
    cap = types.SimpleNamespace(grab=lambda r: grabs.append(r) or np.full((r["h"], r["w"], 3), 128, np.uint8))
    state = {"reel": False, "fg": "Roblox"}
    watchdog.foreground_title = lambda: state["fg"]
    import deepline.winrel as W
    old_client = W.client
    W.client = lambda *a, **k: (0, 0, 1920, 1080)
    try:
        rec = R.Recorder(cfg, cap, "Onirifalx", when=lambda: state["reel"])
        a = [rec.step() for _ in range(5)]                    # not reeling
        state["reel"] = True
        b = [rec.step() for _ in range(5)]                    # reeling
        state["fg"] = "Discord"
        c = [rec.step() for _ in range(3)]                    # Roblox not in front
        rec.flush()
        ok = not any(a) and all(b) and not any(c)
        print(("ok   " if ok else "FAIL ") + f"frames only while reeling and Roblox in front: {a} {b} {c}")
        fails += not ok
        sizes = {(g["w"], g["h"]) for g in grabs}
        ok = sizes == {(768, 140), (403, 14)}
        print(("ok   " if ok else "FAIL ") + f"only the reel box and progress box are grabbed: {sorted(sizes)}")
        fails += not ok
        clips = list((tmp / "real" / "Onirifalx").iterdir())
        files = sorted(p.name for p in clips[0].iterdir())
        from deepline.ai import labweb
        ok = len(clips) == 1 and labweb._CLIP.match(clips[0].name) and "meta.json" in files and \
            sum(f.startswith("r_") for f in files) == 5 and sum(f.startswith("p_") for f in files) == 5
        print(("ok   " if ok else "FAIL ") + f"clip {clips[0].name}: {len(files)} files, labeller accepts the name")
        fails += not ok
    finally:
        R.DATA, watchdog.foreground_title, W.client = old_data, old_fg, old_client
        shutil.rmtree(tmp, ignore_errors=True)
    # engine: record-only skips the low-confidence stop
    e = E.Engine.__new__(E.Engine)
    stops = []
    e.cfg = types.SimpleNamespace(get=lambda k, d=None: d)
    e.debug = types.SimpleNamespace(on=False, event=lambda *a, **k: None)
    e.stop = lambda reason="": stops.append(reason)
    e.record_only = True
    for _ in range(4):
        e._check_heal(100, [0.1] * 100)
    ok = not stops
    print(("ok   " if ok else "FAIL ") + f"record-only: no low-confidence stop after 4 low reels ({stops})")
    fails += not ok
    print(json.dumps({"failed": fails}))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
