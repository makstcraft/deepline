"""Offline replay of recorded reels through the reel-box logic: % valid crops before vs after.

Run: .venv\\Scripts\\python tools\\replay_locator.py [--max-reels N]

Recordings keep only the reel strip (+ progress crop), never the full screen, so each
reel is replayed inside a synthetic client frame (texture + the recorded strip + its
progress crop), placed like the Dec 12 live autotest found it:
  * the strip sits LOWER than the stored box (by `--drop` of the window height; live
    snapshots showed it at/below the box's bottom edge);
  * the progress bar is hidden for the first `--prog-delay` s of the reel (it appears
    about 1 s in).

Variants, per reel (every frame: crop at the current box -> Fathom -> reelfind.valid):
  none  stored box, never re-located
  old   pre-fix engine: one synchronous locate at crop frame 12 if <=3 of 12 were valid
  new   BoxGuard: retries every 0.4 s for 3 s, stale-box guard, first-reel verify,
        abort after 10 s without a valid crop; a locate's result lands LOCATE_FRAMES later
        (it runs in a thread in the app)
Writes docs/ai-eval/locator_replay.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deepline import reelfind  # noqa: E402
from deepline.boxguard import BoxGuard  # noqa: E402

REAL = ROOT / "data" / "ai" / "real"
STORED = {"rx": 0.29797, "ry": 0.76111, "rw": 0.40436, "rh": 0.13611}
PROGRESS = {"rx": 0.38693, "ry": 0.91895, "rw": 0.22645, "rh": 0.01372}
CW, CH = 1720, 720
FPS = 30
LOCATE_FRAMES = 30          # ~1 s for a locate at this scale


def _abs(r):
    return int(round(r["rx"] * CW)), int(round(r["ry"] * CH)), int(round(r["rw"] * CW)), int(round(r["rh"] * CH))


TEX = None


def scene(strip, prog, drop, show_prog):
    global TEX
    if TEX is None:
        t = cv2.imread(str(ROOT / "tests" / "fixtures" / "badbox_cut_bottom.png"))[20:120, :]
        TEX = np.tile(t, (CH // t.shape[0] + 1, CW // t.shape[1] + 1, 1))[:CH, :CW].copy()
    full = TEX.copy()
    x, y, w, h = _abs(STORED)
    y += int(drop * CH)
    s = cv2.resize(strip, (w, h))
    e = h // 3
    s = cv2.copyMakeBorder(s, e, e, 0, 0, cv2.BORDER_REFLECT)
    y0 = max(0, y - e)
    full[y0:y + h + e, x:x + w] = s[(y0 - (y - e)):][: CH - y0]
    if show_prog and prog is not None:
        x, y, w, h = _abs(PROGRESS)
        y += int(drop * CH)
        if y + h <= CH:
            full[y:y + h, x:x + w] = cv2.resize(prog, (w, h))
    return full


def reels(max_reels):
    """Runs of >= 90 reel-labelled frames (3 s; gaps of up to 5 unlabelled frames bridged),
    capped at 600 frames (20 s)."""
    out = []
    for rod in sorted(p for p in REAL.iterdir() if p.is_dir()):
        lab = rod / "labels.jsonl"
        if not lab.exists():
            continue
        by = {}
        for line in lab.read_text().splitlines():
            d = json.loads(line)
            by.setdefault(d["clip"], {})[d["i"]] = bool(d.get("reel"))
        for clip, m in sorted(by.items()):
            idx = sorted(i for i, v in m.items() if v)
            run = []
            for i in idx + [None]:
                if i is not None and run and i - run[-1] <= 6:
                    run.extend(range(run[-1] + 1, i + 1))
                    continue
                if len(run) >= 90:
                    out.append((rod.name, clip, run[:600]))
                run = [i] if i is not None else []
    per = {}
    keep = []
    for r in out:
        if per.get(r[0], 0) < max_reels:
            per[r[0]] = per.get(r[0], 0) + 1
            keep.append(r)
    return keep


def run(model, rod, clip, idx, variant, drop, prog_delay):
    d = REAL / rod / clip
    box = dict(STORED)
    prog_rel = dict(PROGRESS)
    n_ok = 0
    hist = []
    guard = BoxGuard(0.0, verify=True)
    pending = None          # (apply_at_frame, result)
    tries = 0
    aborted_at = None
    late = []
    for k, i in enumerate(idx):
        t = k / FPS
        strip = cv2.imread(str(d / f"r_{i:05d}.jpg"))
        prog = cv2.imread(str(d / f"p_{i:05d}.jpg"))
        if strip is None:
            continue
        full = scene(strip, prog, drop, t >= prog_delay)
        crop = reelfind._crop(full, 0, 0, box)
        ok = crop is not None and reelfind.valid(model(crop))
        n_ok += ok
        hist.append(ok)
        if t >= 3.0:
            late.append(ok)
        if variant == "old" and k == 11 and sum(hist) <= 3:
            tries += 1
            new, _ = reelfind.locate(full, box, model, None, prog_rel)
            if new is not None:
                prog_rel = reelfind._progress_box(new, box, prog_rel)
                box = new
        if variant == "new":
            if pending and k >= pending[0]:
                res = pending[1]
                pending = None
                if res is not None:
                    prog_rel = reelfind._progress_box(res, box, prog_rel)
                    box = res
                    guard.found = True
                elif res is None and guard.verify and tries == 1:
                    pass
            guard.note(t, ok)
            why = guard.want(t, pending is not None)
            if why:
                guard.started(t)
                tries += 1
                if why.startswith("first reel"):
                    good, _, _ = reelfind.box_ok(full, box, model, None, prog_rel if t >= prog_delay else prog_rel)
                    res = None if good else reelfind.locate(full, box, model, None, prog_rel)[0]
                    if good:
                        guard.found = True
                else:
                    res = reelfind.locate(full, box, model, None, prog_rel)[0]
                pending = (k + LOCATE_FRAMES, res)
            if guard.abort(t):
                aborted_at = round(t, 1)
                break
    n = len(hist)
    return {"valid_pct": round(100 * n_ok / n, 1) if n else None, "frames": n, "tries": tries,
            "valid_pct_after_3s": round(100 * sum(late) / len(late), 1) if late else None,
            "aborted_at_s": aborted_at, "final_box_ry": round(box["ry"], 4)}


def main() -> int:
    if not (ROOT / "tests" / "fixtures" / "badbox_cut_bottom.png").exists():
        print("SKIP: tests/fixtures (game screenshots) are not in this repository")
        return 1
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-reels", type=int, default=20)
    ap.add_argument("--rods", default="Flimsy_Rod",
                    help="comma list; default Flimsy only: the stored strip/progress boxes are "
                         "Flimsy's, other rods' progress bars sit elsewhere (not comparable)")
    ap.add_argument("--drop", type=float, default=0.06)
    ap.add_argument("--prog-delay", type=float, default=1.0)
    a = ap.parse_args()
    from tests.test_reelfind import _model
    m = _model()
    if m is None:
        print("no model file")
        return 1
    rods = set(a.rods.split(","))
    rs = [r for r in reels(a.max_reels) if a.rods == "all" or r[0] in rods]
    out = {"rods": a.rods, "drop": a.drop, "prog_delay_s": a.prog_delay, "reels": [], "summary": {}}
    t0 = time.time()
    for rod, clip, idx in rs:
        row = {"rod": rod, "clip": clip, "first": idx[0], "frames": len(idx)}
        # ceiling: the recorded strip fed straight to the model (a perfect box)
        dd = REAL / rod / clip
        cl = [reelfind.valid(m(cv2.resize(im, (695, 98)))) for im in
              (cv2.imread(str(dd / f"r_{i:05d}.jpg")) for i in idx[::5]) if im is not None]
        row["clean"] = round(100 * sum(cl) / len(cl), 1) if cl else 0.0
        for v in ("none", "old", "new"):
            row[v] = run(m, rod, clip, idx, v, a.drop, a.prog_delay)
        out["reels"].append(row)
        print(rod, clip, len(idx), {v: (row[v]["valid_pct"], row[v]["valid_pct_after_3s"]) for v in ("none", "old", "new")},
              "new tries", row["new"]["tries"], "abort", row["new"]["aborted_at_s"], flush=True)
    for v in ("none", "old", "new"):
        tot = sum(r[v]["frames"] for r in out["reels"])
        ok = sum(r[v]["valid_pct"] * r[v]["frames"] / 100 for r in out["reels"] if r[v]["valid_pct"] is not None)
        out["summary"][v] = round(100 * ok / tot, 1) if tot else None
        L = [(r[v]["valid_pct_after_3s"], r[v]["frames"] - 90) for r in out["reels"]
             if r[v]["valid_pct_after_3s"] is not None]
        out["summary"][v + "_after_3s"] = round(sum(a * b for a, b in L) / sum(b for _, b in L), 1) if L else None
    # the same, without the reels the model can't read even on a perfect box
    good = [r for r in out["reels"] if r["clean"] >= 50]
    for v in ("none", "old", "new"):
        tot = sum(r[v]["frames"] for r in good)
        ok = sum(r[v]["valid_pct"] * r[v]["frames"] / 100 for r in good if r[v]["valid_pct"] is not None)
        out["summary"][v + "_readable_reels"] = round(100 * ok / tot, 1) if tot else None
    out["seconds"] = round(time.time() - t0)
    print(json.dumps(out["summary"]))
    (ROOT / "docs" / "ai-eval" / "locator_replay.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
