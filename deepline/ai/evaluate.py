"""Held-out evaluation: classical vs model vs fusion on the hold-out rods.

    python -m deepline.ai.evaluate [--model models/reelnet.onnx] [--auto-ok]

Uses only MANUAL labels of the hold-out rods (split.json), unless --auto-ok.
Classical = the per-rod detector built from that rod's own recording (what a
calibrated user would have). Model = ONNX. Fusion = per frame, the source with
the higher confidence. Writes docs/ai-eval/results.json and the worst 10 frames
as annotated PNGs (green = label, teal = classical, magenta = model).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from . import dataset as ds
from .train import TOL, prep

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "ai-eval"


class OnnxReel:
    def __init__(self, path, threads: int = 2):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])

    def __call__(self, img: np.ndarray) -> np.ndarray:
        x = prep(img).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        return self.s.run(None, {"strip": x})[0][0]   # bar_l bar_r fish vis conf


def errs(p, y):
    """p, y: dicts with bar_l bar_r fish (fish None = not visible)."""
    if p.get("bar_l") is None:
        return 1.0, 1.0, False
    eb = max(abs(p["bar_l"] - y["bar_l"]), abs(p["bar_r"] - y["bar_r"]))
    if y.get("fish") is None:
        ef = 0.0 if p.get("fish") is None else 1.0
    else:
        ef = 1.0 if p.get("fish") is None else abs(p["fish"] - y["fish"])
    return eb, ef, (eb <= TOL and ef <= TOL)


def summarise(rows, W_px):
    eb = np.array([r[0] for r in rows])
    ef = np.array([r[1] for r in rows])
    ok = np.array([r[2] for r in rows])
    ff = np.array([r[3] for r in rows])
    vis = ~np.array([r[4] for r in rows])
    return {"frames": len(rows), "within_tol": round(float(ok.mean()), 3),
            "bar_edge_err_pct": round(float(np.median(eb)) * 100, 2),
            "bar_edge_err_px": round(float(np.median(eb)) * W_px, 1),
            "fish_err_pct": round(float(np.median(ef[vis])) * 100, 2) if vis.any() else None,
            "fish_err_px": round(float(np.median(ef[vis])) * W_px, 1) if vis.any() else None,
            "false_fish": int(ff.sum())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m deepline.ai.evaluate")
    ap.add_argument("--model", default=str(ROOT / "models" / "reelnet.onnx"))
    ap.add_argument("--auto-ok", action="store_true")
    a = ap.parse_args(argv)
    model = OnnxReel(a.model)
    from .fusion import OnnxModel
    model_runtime = OnnxModel(Path(a.model))
    OUT.mkdir(parents=True, exist_ok=True)
    results, fails = {}, []
    for rod in ds.split().get("holdout", []):
        labels = ds.load_labels(rod)
        cl = ds.clips(rod)
        cmap = {c.path.name: c for c in cl}
        pres = ds.presence_all(cl)
        reel_frames = [c.frame(int(i)) for c in cl for i in np.flatnonzero(pres[c.path.name])[::5]]
        band = cl[0].band_px(reel_frames[0].shape[0])
        det = ds.classical_for(rod, reel_frames, band)
        want = {k: r for k, r in labels.items()
                if r.get("reel") and r.get("bar_l") is not None and
                (r.get("src") == "manual" or a.auto_ok)}
        if not want:
            print(rod, "no usable labels")
            continue
        rows = {"classical": [], "model": [], "fusion": []}
        from .fusion import FusedReelDetector
        det2 = ds.classical_for(rod, reel_frames, band)
        fused = FusedReelDetector(det2, model_runtime, "auto")
        tms = []
        for c in cl:
            det.reset()
            fused.reset()
            for i in range(c.n):
                f = c.frame(i)
                if f is None:
                    continue
                r = det.read(f)   # run every frame so its temporal state is right
                rfz = fused.read(f)
                bf, bfc = None, 0.0
                k = (c.path.name, i)
                if k not in want:
                    continue
                y = want[k]
                y = {"bar_l": y["bar_l"], "bar_r": y["bar_r"],
                     "fish": y.get("fish") if y.get("fish_vis", True) else None}
                pc = {"bar_l": r.bar_l, "bar_r": r.bar_r, "fish": r.fish}
                cc = min(r.conf_bar, r.conf_fish if r.fish is not None else r.conf_bar)
                t0 = time.perf_counter()
                o = model(f)
                tms.append(time.perf_counter() - t0)
                pm = {"bar_l": float(o[0]), "bar_r": float(o[1]),
                      "fish": float(o[2]) if o[3] > 0.5 else None}
                pf = {"bar_l": rfz.bar_l, "bar_r": rfz.bar_r, "fish": rfz.fish}
                for name, p in (("classical", pc), ("model", pm), ("fusion", pf)):
                    eb, ef, ok = errs(p, y)
                    rows[name].append((eb, ef, ok, p.get("fish") is not None and y["fish"] is None,
                                       y["fish"] is None))
                fails.append((errs(pm, y)[0] + errs(pm, y)[1], rod, k, y, pc, pm, f))
        W = cmap[cl[0].path.name].meta.get("crop_px", [cl[0].frame(0).shape[1]])[0]
        results[rod] = {n: summarise(v, W) for n, v in rows.items()}
        results[rod]["model_ms"] = round(float(np.median(tms)) * 1000, 2)
        results[rod]["model_inf_per_s"] = round(1 / float(np.median(tms)))
        nman = sum(1 for r in want.values() if r.get("src") == "manual")
        results[rod]["labels"] = f"{nman} manual, {len(want) - nman} auto"
        if nman < len(want):
            results[rod]["PROVISIONAL"] = ("scored against AUTO labels from the classical-based "
                                           "auto-labeller: biased toward classical; redo with hand labels")
    results["_model"] = str(a.model)
    (OUT / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    fails.sort(key=lambda z: -z[0])
    for old in OUT.glob("worst_*.png"):
        old.unlink()
    for n, (_, rod, k, y, pc, pm, f) in enumerate(fails[:12]):
        img = cv2.resize(f, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        h, w = img.shape[:2]
        X = lambda v: int(v * w)  # noqa: E731
        cv2.rectangle(img, (X(y["bar_l"]), 2), (X(y["bar_r"]), h - 3), (0, 255, 0), 2)
        if y["fish"] is not None:
            cv2.line(img, (X(y["fish"]), 0), (X(y["fish"]), h), (0, 255, 0), 2)
        for p, col, yy in ((pc, (214, 227, 126), 6), (pm, (255, 0, 255), 12)):
            if p.get("bar_l") is not None:
                cv2.line(img, (X(p["bar_l"]), yy), (X(p["bar_r"]), yy), col, 3)
            if p.get("fish") is not None:
                cv2.line(img, (X(p["fish"]), h - 20), (X(p["fish"]), h), col, 3)
        cv2.imwrite(str(OUT / f"worst_{n:02d}_{rod}_{k[0]}_{k[1]}.png"), img)
    print(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
