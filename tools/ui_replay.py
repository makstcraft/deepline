"""Screenshot the REAL Deepline window while a recorded reel is replayed through Fathom.

Run: .venv\\Scripts\\python tools\\ui_replay.py [out_dir]

Dry run: NullBackend (no input anywhere), APPDATA pointed at a temp folder (the real
settings are never read or written), the watchdog is off and the engine loop is never
started. A replay thread drives the engine's public state the way the reel loop does:

  idle      engine not running                              -> dot grey
  searching running, waiting for a bite (no reel reading)    -> dot amber
  locked    a recorded Flimsy reel fed frame by frame through the real
            FusedReelDetector (Fathom INT8) at 30 fps        -> dot green

Only this app's own window is captured (its screen rect, found by its window handle).
Checks the dot's state attribute in the page (evaluate_js) as well as the pixels.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["APPDATA"] = tempfile.mkdtemp(prefix="dl_uireplay_")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

CLIP = ROOT / "data" / "ai" / "real" / "Flimsy_Rod" / "20261210-164913"


class _Classical:
    ok = False
    rect = {"x": 0, "y": 0, "w": 1391, "h": 196}
    progress_rect = None
    name_rect = None

    def reset(self):
        pass


def grab_window(hwnd: int, path: Path) -> None:
    import ctypes
    import mss
    from ctypes import wintypes
    r = wintypes.RECT()
    ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(r))
    with mss.MSS() as s:
        im = np.array(s.grab({"left": r.left, "top": r.top, "width": r.right - r.left,
                              "height": r.bottom - r.top}))[:, :, :3]
    # The window is colour-keyed transparent: its corners and the gap between panel and
    # rail show whatever is behind it. Keep only the rail footer (Fathom mark + dot), which
    # is fully inside the opaque rail, so no screen content ends up in the repo.
    h, w = im.shape[:2]
    im = im[h - 62:h - 26, w - 58:w - 14]
    cv2.imwrite(str(path), cv2.resize(im, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "ui-check"
    out.mkdir(parents=True, exist_ok=True)
    from deepline.app import App
    from deepline.engine import S
    from deepline.ai.fusion import FusedReelDetector, OnnxModel, model_path
    from deepline.inputs import NullBackend
    from deepline.reel import ReelReading  # noqa: F401
    app = App(dry_run=True)
    assert isinstance(app.inp, NullBackend)
    app.cfg.set("watchdog.enabled", False, save=False)
    app.cfg.set("window.collapse_when_running", False, save=False)
    e = app.engine
    det = FusedReelDetector(_Classical(), OnnxModel(model_path(), 2), "ai")
    frames = sorted(CLIP.glob("r_*.jpg"))
    labels = {}
    for line in (CLIP.parent / "labels.jsonl").read_text().splitlines():
        d = json.loads(line)
        if d["clip"] == CLIP.name:
            labels[d["i"]] = d.get("reel")
    reel_idx = [i for i in range(len(frames)) if labels.get(i)]
    result = {"shots": [], "dot": {}}

    def dot():
        try:
            return app.window.evaluate_js("document.getElementById('fdot').dataset.s || ''")
        except Exception as ex:   # noqa: BLE001
            return f"error {ex}"

    def shot(name):
        time.sleep(1.2)                   # UI polls state; let it settle
        p = out / f"live_dot_{name}.png"
        grab_window(app.hwnd, p)
        result["shots"].append(p.name)
        result["dot"][name] = dot()

    def drive():
        try:
            t_end = time.time() + 20
            while getattr(app, "hwnd", None) is None and time.time() < t_end:
                time.sleep(0.2)
            time.sleep(2.0)
            e.running = False
            e.state = S.IDLE
            shot("1_idle")
            e.d_reel = det
            e.running = True
            e.state = S.SHAKE
            e.reel_preview = None
            shot("2_searching")
            e.state = S.REEL
            confs = []
            t0 = time.time()
            k = 0
            while time.time() - t0 < 4.0:
                i = reel_idx[min(k, len(reel_idx) - 1)]
                k += 1
                img = cv2.imread(str(frames[i]))
                r = det.read(img, time.perf_counter())
                confs.append(r.conf_bar)
                e.reel_preview = {"fish": r.fish, "bar_l": r.bar_l, "bar_r": r.bar_r,
                                  "target": r.fish, "progress": None, "conf_bar": r.conf_bar,
                                  "conf_fish": r.conf_fish, "t": time.time()}
                if 2.4 < time.time() - t0 < 2.5 and "3_locked" not in result["dot"]:
                    p = out / "live_dot_3_locked.png"
                    grab_window(app.hwnd, p)
                    result["shots"].append(p.name)
                    result["dot"]["3_locked"] = dot()
                    result["api_fathom"] = {k2: v for k2, v in app.api.state()["fathom"].items()
                                            if k2 in ("status", "conf", "ms", "on")}
                time.sleep(1 / 30)
            result["replayed_frames"] = k
            result["median_conf"] = round(float(np.median(confs)), 3)
        except Exception as ex:   # noqa: BLE001
            result["error"] = repr(ex)
        finally:
            e.running = False
            e.state = S.IDLE
            try:
                app.quit()
            except Exception:
                pass
    threading.Thread(target=drive, daemon=True).start()
    app.run()
    shots = [cv2.imread(str(out / n)) for n in result["shots"]]
    if len(shots) == 3 and all(x is not None for x in shots):
        sep = np.full((shots[0].shape[0], 8, 3), 40, np.uint8)
        cv2.imwrite(str(out / "live_dot_sequence.png"), np.hstack([shots[0], sep, shots[1], sep, shots[2]]))
    print(json.dumps(result, indent=1))
    return 0 if "error" not in result else 1


if __name__ == "__main__":
    sys.exit(main())
