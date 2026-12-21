"""Physics auto-labeller for recorded reel strips (offline, no model).

    python -m deepline.ai.autolabel --validate          score against every hand label
    python -m deepline.ai.autolabel --rod Onirifalx     write auto labels (only if validated)

Per clip:
  1. Track rows: the rows where the picture changes most over time along the strip (the bar
     slides there), found per clip, so a box that sits too high or low still works.
  2. Bar: in those rows, columns brighter than the clip's own track (20th percentile over
     time) form the bar. Its width is constant for a rod, so the clip's median run width is
     fixed and each frame's bar is the window of that width holding the most bright columns.
  3. Physics: the bar's centre moves smoothly (second differences small); frames where the
     window match is weak or the centre jumps are low confidence.
  4. Fish: the independent small mover: the sharpest dark column (high-pass) in the track
     rows, tracked with a speed limit.
  5. Input timeline (when the macro was fishing, from live.jsonl): the bar's acceleration
     must follow hold (+) / release (-); disagreement lowers confidence.
Low-confidence frames are dropped. Output per frame: bar_l, bar_r, fish, fish_vis, conf.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from . import dataset as ds

TOL = 0.02


def _load(clip_dir: Path):
    files = sorted(clip_dir.glob("r_*.jpg"))
    idx = [int(f.stem[2:]) for f in files]
    imgs = [cv2.imread(str(f)) for f in files]
    return idx, imgs


def track_rows(G: np.ndarray) -> tuple[int, int]:
    """G: (T, H, W) gray. Rows with the most temporal change, as one contiguous band."""
    s = G.astype(np.float32).std(axis=0).mean(axis=1)            # per row
    s = np.convolve(s, np.ones(3) / 3, mode="same")
    top = int(np.argmax(s))
    thr = 0.5 * s[top]
    a = top
    while a > 0 and s[a - 1] >= thr:
        a -= 1
    b = top
    while b < len(s) - 1 and s[b + 1] >= thr:
        b += 1
    return a, b + 1


def label_clip(clip_dir: Path, hold: dict | None = None) -> dict:
    """-> {i: {"bar_l","bar_r","fish","fish_vis","conf"}} for every frame of the clip."""
    idx, imgs = _load(clip_dir)
    if len(imgs) < 20:
        return {}
    G = np.stack([cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in imgs]).astype(np.float32)
    T, H, W = G.shape
    r0, r1 = track_rows(G)
    P = G[:, r0:r1, :].mean(axis=1)                               # (T, W) profiles
    # bar = two vertical edges of opposite sign, a constant distance apart (the bar's width
    # is fixed for a rod). Width = the clip's most common spacing between strong opposite
    # edges; each frame's bar = the pair at that spacing with the strongest edges.
    Pc = cv2.GaussianBlur(P, (5, 1), 0)
    gx = np.zeros_like(Pc)
    gx[:, 1:-1] = (Pc[:, 2:] - Pc[:, :-2]) / 2
    lo, hi = int(0.05 * W), int(0.92 * W)
    hist = np.zeros(W)
    for t in range(0, T, 2):
        g = gx[t]
        top = np.argsort(-np.abs(g))[:8]
        for p1 in top:
            for p2 in top:
                d = p2 - p1
                if lo <= d <= hi and g[p1] * g[p2] < 0:
                    hist[d] += abs(g[p1]) + abs(g[p2])
    hist = np.convolve(hist, np.ones(5), mode="same")
    # wide bars also show a strong inner spacing (gradient, fish line) at ~half the width:
    # take the widest local peak with at least half the support of the strongest
    peaks = [d for d in range(lo + 2, hi - 2) if hist[d] == hist[d - 2:d + 3].max() and hist[d] > 0]
    strong = [d for d in peaks if hist[d] >= 0.25 * hist.max()]
    w0 = int(max(strong)) if strong else int(np.argmax(hist))
    if w0 < lo:
        return {}
    cs, match = np.zeros(T), np.zeros(T)
    for t in range(T):
        g = gx[t]
        # bar may hang over an end: allow a missing edge outside the strip (score from one edge)
        gp = np.concatenate([np.zeros(w0), g, np.zeros(w0)])
        sc = np.abs(gp[:-w0] - gp[w0:])          # left edge rises/falls opposite to right edge
        j = int(np.argmax(sc))
        cs[t] = j - w0 + w0 / 2.0
        match[t] = sc[j]
    ref = np.percentile(match, 75) + 1e-6
    match = np.clip(match / ref, 0, 1)
    # physics: smooth centre; second difference relative to width
    acc = np.zeros(T)
    acc[1:-1] = np.abs(cs[2:] - 2 * cs[1:-1] + cs[:-2]) / w0
    # fish: sharpest dark column (high-pass) in the track rows
    hp = P - cv2.blur(P, (31, 1))
    fx = np.argmin(hp, axis=1).astype(float)
    depth = -hp[np.arange(T), fx.astype(int)]
    fish_ok = depth > max(8.0, 0.4 * np.percentile(depth, 90))
    jump = np.zeros(T)
    jump[1:] = np.abs(np.diff(fx)) / W
    # input timeline check (optional): sign of bar acceleration vs hold
    agree = np.ones(T)
    if hold:
        a2 = np.zeros(T)
        a2[1:-1] = cs[2:] - 2 * cs[1:-1] + cs[:-2]
        for t, i in enumerate(idx):
            h = hold.get(i)
            if h is not None and abs(a2[t]) > 0.002 * W:
                agree[t] = 1.0 if (a2[t] > 0) == bool(h) else 0.0
    out = {}
    for t, i in enumerate(idx):
        conf = float(np.clip(match[t], 0, 1)) * (1.0 if acc[t] < 0.08 else 0.3) * (0.5 + 0.5 * agree[t])
        bl, br = (cs[t] - w0 / 2) / W, (cs[t] + w0 / 2) / W
        fv = bool(fish_ok[t])
        fconf = 1.0 if (fv and jump[t] < 0.08) or not fv else 0.4
        out[i] = {"bar_l": round(float(np.clip(bl, 0, 1)), 5), "bar_r": round(float(np.clip(br, 0, 1)), 5),
                  "fish": round(float(fx[t] / W), 5) if fv else None, "fish_vis": fv,
                  "conf": round(conf * fconf, 3), "rows": [int(r0), int(r1)]}
    return out


def _longest(b: np.ndarray) -> tuple[int, int]:
    best, s = (0, 0), None
    for x, v in enumerate(list(b) + [False]):
        if v and s is None:
            s = x
        elif not v and s is not None:
            if x - s > best[1] - best[0]:
                best = (s, x)
            s = None
    return best


def within(lab: dict, rec: dict) -> bool:
    ok = abs(lab["bar_l"] - rec["bar_l"]) <= TOL and abs(lab["bar_r"] - rec["bar_r"]) <= TOL
    if rec.get("fish_vis", True) and rec.get("fish") is not None:
        ok = ok and lab["fish"] is not None and abs(lab["fish"] - rec["fish"]) <= TOL
    return ok


def validate(min_conf: float = 0.5) -> dict:
    res = {}
    for rod in ("Flimsy_Rod", "Astraeus_Serenade", "Blade_of_Glop", "Onirifalx"):
        L = ds.load_labels(rod)
        hand = {k: r for k, r in L.items() if r.get("src") == "manual" and r.get("reel") and r.get("bar_l") is not None}
        clips = sorted({c for c, _ in hand})
        n = kept = ok = ok_all = 0
        for c in clips:
            lab = label_clip(ds.REAL / rod / c)
            for (cc, i), rec in hand.items():
                if cc != c or i not in lab:
                    continue
                n += 1
                good = within(lab[i], rec)
                ok_all += good
                if lab[i]["conf"] >= min_conf:
                    kept += 1
                    ok += good
        res[rod] = {"hand_frames": n, "kept": kept, "within_kept_pct": round(100 * ok / kept, 1) if kept else None,
                    "within_all_pct": round(100 * ok_all / n, 1) if n else None}
        print(rod, res[rod], flush=True)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m deepline.ai.autolabel")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--min-conf", type=float, default=0.5)
    a = ap.parse_args(argv)
    if a.validate:
        r = validate(a.min_conf)
        out = Path(__file__).resolve().parents[2] / "docs" / "ai-eval" / "autolabel_validation.json"
        out.write_text(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
