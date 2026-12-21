"""Offline replay of a debug recording.

    python -m deepline.replay <recording folder> [--out <folder>] [--profile <rod>]

Reruns the detectors on every recorded frame (no game, no input) and writes:
  <out>/annotated/<frame>.png   frame with detections drawn on top
  <out>/results.jsonl           one line per frame with every detector's output
  <out>/summary.json            hit rates and mean confidences per region
Default <out> is <recording folder>/replay. The calibration saved in the
recording's meta.json is used unless --use-current-config is given, so you can
tweak config.json and compare.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from .debug import annotate


def _marks_for(region: str, det, img) -> dict:
    if region == "reel":
        r = det.read(img)
        m = {k: getattr(r, k, None) for k in ("fish", "bar_l", "bar_r", "progress",
                                               "conf_bar", "conf_fish", "present")}
        band = getattr(det, "band_px", None)
        if band:
            m["band"] = band
        m["text"] = [f"bar {m.get('conf_bar')}  fish {m.get('conf_fish')}  prog {m.get('progress')}"]
        return m
    if region == "shake":
        pt = det.find(img)
        return {"point": pt, "text": [f"shake {pt}"]}
    if region == "catch":
        v = det.visible(img)
        return {"visible": v, "text": [f"popup {v}"]}
    if region == "cast":
        p = det.power(img)
        return {"progress": p, "text": [f"power {p}"]}
    return {}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m deepline.replay")
    ap.add_argument("folder")
    ap.add_argument("--out")
    ap.add_argument("--profile", help="rod profile name to use from the current config")
    ap.add_argument("--use-current-config", action="store_true")
    a = ap.parse_args(argv)
    src = Path(a.folder)
    meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
    from .engine import build_detectors
    calib, profile = meta.get("calibration") or {}, meta.get("profile")
    from .winrel import resolve_tree
    cl = tuple(meta["client"]) if meta.get("client") else None
    calib, profile = resolve_tree(calib, cl), resolve_tree(profile, cl)
    if a.use_current_config or a.profile:
        from .config import Config
        cfg = Config()
        calib = cfg.get("calibration")
        name = a.profile or cfg.get("reel.active_profile")
        profile = cfg.get(f"reel.profiles.{name}")
        calib, profile = resolve_tree(calib, cl), resolve_tree(profile, cl)
    name = a.profile or meta.get("reel_profile")
    if a.use_current_config and not a.profile:
        name = cfg.get("reel.active_profile")
    dets = build_detectors(calib, profile, profile_name=name)
    out = Path(a.out) if a.out else src / "replay"
    (out / "annotated").mkdir(parents=True, exist_ok=True)
    frames = sorted(src.glob("*.png"))
    if not frames:
        print("no frames in", src)
        return 1
    stats: dict[str, dict] = {}
    with open(out / "results.jsonl", "w", encoding="utf-8") as fh:
        for f in frames:
            parts = f.stem.split("_")
            region = parts[1] if len(parts) >= 3 else "reel"
            if region == "progress":
                img = cv2.imread(str(f))
                p = dets["reel"].progress(img)
                fh.write(json.dumps({"frame": f.name, "region": region, "progress": p}) + "\n")
                cv2.imwrite(str(out / "annotated" / f.name), annotate(img, {"progress": p}))
                continue
            det = dets.get(region)
            img = cv2.imread(str(f))
            if det is None or img is None or not getattr(det, "ok", False):
                continue
            m = _marks_for(region, det, img)
            s = stats.setdefault(region, {"frames": 0, "hits": 0})
            s["frames"] += 1
            hit = m.get("present") or m.get("point") or m.get("visible") or \
                (m.get("progress") is not None and region == "cast")
            s["hits"] += bool(hit)
            fh.write(json.dumps({"frame": f.name, "region": region, **m}, default=str) + "\n")
            cv2.imwrite(str(out / "annotated" / f.name), annotate(img, m))
    (out / "summary.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(json.dumps(stats, indent=1))
    print("annotated frames:", out / "annotated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
