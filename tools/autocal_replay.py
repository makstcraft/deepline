"""Run auto-calibration on a recording from tools/rec_client.py (offline, no input).

    python tools/autocal_replay.py REC_DIR [--start-ms 0] [--out overlay.jpg]

Prints every fish it found and the located regions (client px).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("--start-ms", type=int, default=0)
    ap.add_argument("--fish", type=int, default=99, help="stop after this many fish")
    ap.add_argument("--out")
    a = ap.parse_args()
    import cv2

    from deepline import autocal
    frames = sorted((Path(a.rec) / "frames").glob("*.jpg"))
    frames = [f for f in frames if int(f.stem) >= a.start_ms]
    n = 0
    w = None
    results = []
    for f in frames:
        if w is None:
            w = autocal.Watcher(say=lambda m: None)
            w._ocr_async = lambda fn: fn()     # offline: run OCR inline
        w.feed(int(f.stem) / 1000, cv2.imread(str(f)))
        if w.phase == "done":
            r = w.res
            n += 1
            d = {k: getattr(r, k) for k in ("reel", "progress", "start", "name", "catch", "shake")}
            d["t_end"] = f.stem
            d["ref_frames"] = len(r.frames)
            d["notes"] = r.notes
            print(json.dumps(d, default=str))
            results.append((r, f))
            w = None
            if n >= a.fish:
                break
    if a.out and results:
        r, _ = results[0]
        cv2.imwrite(a.out, autocal.overlay(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
