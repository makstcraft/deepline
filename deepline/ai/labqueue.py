"""Build the labelling tab's "uncertain first" queue for a rod.

    python -m deepline.ai.labqueue --rod Onirifalx [--n 100]

Runs the app model (Fathom) over the rod's recorded strips (every 3rd frame) and ranks them
by how unsure it is: confidence near 0.5 and fish visibility near 0.5 score highest. Picks
are kept >= 6 frames apart in a clip (one frame per moment) and frames that already have a
hand label are skipped. Writes data/ai/real/<rod>/queue.json; the Labelling tab's
"uncertain first" set reads it. Nothing leaves the machine.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from . import dataset as ds


def score(o) -> float:
    conf, vis = float(o[4]), float(o[3])
    return (1 - abs(2 * conf - 1)) + 0.5 * (1 - abs(2 * vis - 1))


def build(rod: str, n: int = 100, every: int = 3, model=None, since: str | None = None) -> dict:
    if model is None:
        from .fusion import OnnxModel, model_path
        model = OnnxModel(model_path(), 2)
    L = ds.load_labels(rod)
    cands = []
    for clip in sorted(p for p in (ds.REAL / rod).iterdir() if p.is_dir()):
        if since and clip.name[:15] < since:
            continue
        files = sorted(clip.glob("r_*.jpg"))
        for f in files[::every]:
            i = int(f.stem[2:])
            if L.get((clip.name, i), {}).get("src") == "manual":
                continue
            img = cv2.imread(str(f))
            if img is None:
                continue
            cands.append((score(model(img)), clip.name, i))
    cands.sort(key=lambda z: -z[0])
    picks: list[tuple[float, str, int]] = []
    for s, clip, i in cands:
        if all(not (c == clip and abs(i - j) < 6) for _, c, j in picks):
            picks.append((s, clip, i))
        if len(picks) >= n:
            break
    q = {"rod": rod, "keys": [[c, i] for _, c, i in picks], "score": [round(s, 3) for s, _, _ in picks],
         "candidates": len(cands), "note": "most uncertain first (Fathom confidence / fish visibility near 0.5)"}
    (ds.REAL / rod / "queue.json").write_text(json.dumps(q, indent=0), encoding="utf-8")
    return q


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m deepline.ai.labqueue")
    ap.add_argument("--rod", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--since", help="only clips named >= this (e.g. 20261212-000000)")
    a = ap.parse_args(argv)
    q = build(a.rod, a.n, since=a.since)
    print(f"{a.rod}: {len(q['keys'])} frames queued from {q['candidates']} candidates")
    return 0


if __name__ == "__main__":
    sys.exit(main())
