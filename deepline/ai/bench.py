"""Detector fps on replayed recordings (no game, no input).

    python -m deepline.ai.bench [--rod Flimsy_Rod] [--scale 2]

Frames are upscaled by --scale (recordings are stored at half size) so the
detectors see the real crop size. Measures read() per frame for the classical
detector and the fused detector (classical + ONNX model), single thread loop,
like the engine's reel loop (capture time not included).
"""
from __future__ import annotations

import argparse
import json
import time

import cv2
import numpy as np

from . import dataset as ds
from .fusion import FusedReelDetector, OnnxModel, model_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rod", default="Flimsy_Rod")
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--frames", type=int, default=600)
    a = ap.parse_args(argv)
    cl = ds.clips(a.rod)
    labels = ds.load_labels(a.rod)
    keys = [k for k, r in sorted(labels.items()) if r.get("status") != "noreel"][:a.frames]
    cm = {c.path.name: c for c in cl}
    frames = [cv2.resize(cm[k[0]].frame(k[1]), None, fx=a.scale, fy=a.scale) for k in keys]
    band = cl[0].band_px(frames[0].shape[0])
    det = ds.classical_for(a.rod, frames[::3], band)
    out = {"rod": a.rod, "crop": list(frames[0].shape[1::-1]), "frames": len(frames)}
    for name in ("classical", "fused_auto"):
        if name == "classical":
            d = det
        else:
            d = FusedReelDetector(det, OnnxModel(model_path()), "auto")
        d.reset()
        t = time.perf_counter()
        for f in frames:
            r = d.read(f)
            if hasattr(d, "note_input"):
                d.note_input(True)
        dt = time.perf_counter() - t
        out[name + "_fps"] = round(len(frames) / dt)
        if name != "classical":
            out["source_wins"] = d.wins
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
