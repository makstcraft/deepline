"""Unified-model helpers: INT8 quantisation, speed, and an Onirifalx PROXY check.

    python -m deepline.ai.unify quant models/reelnet_uni1.onnx models/reelnet_uni1.int8.onnx
    python -m deepline.ai.unify speed models/reelnet_uni1.int8.onnx
    python -m deepline.ai.unify proxy models/reelnet_uni1.int8.onnx [--rod Onirifalx]

quant: static QDQ INT8 (the app model's format), calibrated on TRAINING frames only
(Flimsy train reels + Astraeus), never on Flimsy validation or a hold-out rod.

proxy: the rod has no hand labels, so this is NOT accuracy. Per reel: bar-width
consistency (std/mean of the model's bar width), model-vs-classical bar agreement (both
edges within 2 %), % reel frames with a valid reading and with the fish found.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import dataset as ds
from .fusion import FusedReelDetector, OnnxModel
from ..reelfind import valid

ROOT = Path(__file__).resolve().parents[2]


def calib_frames(n: int = 300) -> list[np.ndarray]:
    sp = ds.split()
    out = []
    for img, rec, rod, clip, i in ds.iter_labelled(sp.get("train", []), with_noreel=True, part="train"):
        if (i % 7) == 0:
            out.append(img)
        if len(out) >= n:
            break
    return out


# Only convolutions are quantised; these stay float (1-column errors come from them).
# Measured on loop038 (Dec 12): head-only float lost 1.3 / 1.9 points (Flimsy val / Blade);
# also keeping the input conv and the last residual block float: 0.7 / 0.5 points.
KEEP_FLOAT = ["/net/heat/Conv", "/net/glob/Gemm", "/net/enc/enc.0/enc.0.0/Conv",
              "/net/seq/seq.4/c1/Conv", "/net/seq/seq.4/c2/Conv"]


def quant(src: str, dst: str, method: str = "minmax", keep_float: list | None = None) -> None:
    import cv2
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                          QuantType, quantize_static)
    m = OnnxModel(Path(src))

    class Reader(CalibrationDataReader):
        def __init__(self):
            xs = []
            for f in calib_frames():
                x = cv2.resize(f, (m.w, m.h), interpolation=cv2.INTER_AREA)
                xs.append(x.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
            self.it = iter([{m.inp: x} for x in xs])

        def get_next(self):
            return next(self.it, None)

    cm = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
          "entropy": CalibrationMethod.Entropy}[method]
    quantize_static(src, dst, Reader(), quant_format=QuantFormat.QDQ, calibrate_method=cm,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                    op_types_to_quantize=["Conv"],
                    nodes_to_exclude=KEEP_FLOAT if keep_float is None else keep_float)
    print(json.dumps({"int8": dst, "kb": round(Path(dst).stat().st_size / 1024, 1),
                      "fp32_kb": round(Path(src).stat().st_size / 1024, 1)}))


def speed(path: str, rod: str = "Flimsy_Rod", n: int = 600) -> dict:
    """Model inferences/s (2 threads, as the app) and fused Auto detector fps on replayed
    full-size crops (2x the half-scale recordings)."""
    import cv2
    cl = ds.clips(rod)
    L = ds.load_labels(rod)
    cm = {c.path.name: c for c in cl}
    keys = [k for k, r in sorted(L.items()) if r.get("status") != "noreel"][:n]
    frames = [cv2.resize(cm[k[0]].frame(k[1]), None, fx=2.0, fy=2.0) for k in keys]
    m = OnnxModel(Path(path), 2)
    for f in frames[:20]:
        m(f)
    t = time.perf_counter()
    for f in frames:
        m(f)
    inf = len(frames) / (time.perf_counter() - t)
    band = cl[0].band_px(frames[0].shape[0])
    det = ds.classical_for(rod, frames[::3], band)
    d = FusedReelDetector(det, m, "auto")
    d.reset()
    t = time.perf_counter()
    for f in frames:
        d.read(f)
        d.note_input(True)
    fps = len(frames) / (time.perf_counter() - t)
    out = {"model": Path(path).name, "kb": round(Path(path).stat().st_size / 1024, 1),
           "inf_per_s": round(inf), "fused_fps": round(fps), "crop": list(frames[0].shape[1::-1])}
    print(json.dumps(out))
    return out


def proxy(path: str, rod: str = "Onirifalx") -> dict:
    cl = ds.clips(rod)
    L = ds.load_labels(rod)
    cm = {c.path.name: c for c in cl}
    rid = ds.reel_ids(L)
    m = OnnxModel(Path(path), 4)
    keys = [k for k, r in sorted(L.items()) if r.get("status") != "noreel"]
    reel_frames = [cm[k[0]].frame(k[1]) for k in keys[::5]]
    band = cl[0].band_px(reel_frames[0].shape[0])
    det = ds.classical_for(rod, reel_frames, band)
    per_reel: dict = {}
    n = n_valid = n_fish = n_cmp = n_agree = 0
    for k in keys:
        img = cm[k[0]].frame(k[1])
        o = m(img)
        n += 1
        if not valid(o):
            continue
        n_valid += 1
        n_fish += float(o[3]) > 0.5
        per_reel.setdefault(rid.get(k), []).append(abs(float(o[1]) - float(o[0])))
        c = det.read(img)
        if c.bar_l is not None and c.conf_bar >= 0.5:
            n_cmp += 1
            n_agree += abs(c.bar_l - float(o[0])) <= 0.02 and abs(c.bar_r - float(o[1])) <= 0.02
    cv = [float(np.std(w) / np.mean(w)) for w in per_reel.values() if len(w) >= 10]
    out = {"PROXY_not_accuracy": True, "rod": rod, "model": Path(path).name, "reel_frames": n,
           "valid_pct": round(100 * n_valid / max(1, n), 1),
           "fish_found_pct": round(100 * n_fish / max(1, n), 1),
           "bar_width_cv_median": round(float(np.median(cv)), 3) if cv else None, "reels": len(cv),
           "model_vs_classical_agree_pct": round(100 * n_agree / n_cmp, 1) if n_cmp else None,
           "classical_confident_frames": n_cmp}
    print(json.dumps(out))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m deepline.ai.unify")
    ap.add_argument("cmd", choices=["quant", "speed", "proxy"])
    ap.add_argument("model")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--rod", default=None)
    ap.add_argument("--method", default="minmax", choices=["minmax", "percentile", "entropy"])
    a = ap.parse_args(argv)
    if a.cmd == "quant":
        quant(a.model, a.out, a.method)
    elif a.cmd == "speed":
        speed(a.model, a.rod or "Flimsy_Rod")
    else:
        proxy(a.model, a.rod or "Onirifalx")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
