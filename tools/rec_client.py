"""Record the Roblox client area to JPEG frames (screen capture only, no input).

    python tools/rec_client.py OUT_DIR --seconds 90 --fps 12

Used to develop / test auto-calibration offline. Writes frames/<ms>.jpg and meta.json.
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=90)
    ap.add_argument("--fps", type=float, default=12)
    a = ap.parse_args()
    import cv2

    from deepline import winrel
    from deepline.capture import Capture, set_dpi_aware
    set_dpi_aware()
    cap = Capture()
    c = winrel.find_client()
    if not c:
        print("Roblox window not found")
        return 1
    rect = {"x": c[0], "y": c[1], "w": c[2], "h": c[3]}
    out = Path(a.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps({"client": c, "fps": a.fps}), encoding="utf-8")
    q: queue.Queue = queue.Queue(maxsize=64)

    def writer():
        while True:
            item = q.get()
            if item is None:
                return
            t, img = item
            cv2.imwrite(str(out / "frames" / f"{t:08d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])

    th = threading.Thread(target=writer)
    th.start()
    t0 = time.perf_counter()
    n = 0
    while (now := time.perf_counter()) - t0 < a.seconds:
        img = cap.grab(rect)
        if img is not None:
            try:
                q.put_nowait((int((now - t0) * 1000), img.copy()))
                n += 1
            except queue.Full:
                pass
        time.sleep(max(0.0, 1 / a.fps - (time.perf_counter() - now)))
    q.put(None)
    th.join()
    print(f"{n} frames -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
