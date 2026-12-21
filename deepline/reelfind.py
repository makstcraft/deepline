"""Find the reel strip on screen automatically, and check a crop really shows a reel.

The vision model doubles as the judge: on a real reel strip it is confident and reads a bar
of sensible width; on grass, menus or tooltips it is not. Locating = sliding the stored
strip box (relative to the Roblox client area) up/down and scaling it, over the lower part
of the window, and keeping the box the model is most sure about. Nothing is clicked.
"""
from __future__ import annotations

import logging
import time

import numpy as np

log = logging.getLogger(__name__)

MIN_CONF = 0.55


def valid(o, expect_w: float | None = None) -> bool:
    """Model output (bar_l, bar_r, fish, vis, conf) -> does the crop show a real reel?"""
    if o is None:
        return False
    w = abs(float(o[1]) - float(o[0]))
    if float(o[4]) < MIN_CONF or not (0.04 < w < 0.95):
        return False
    return expect_w is None or abs(w - expect_w) <= max(0.06, expect_w * 0.3)


SCALES = (1.0, 0.9, 1.12, 0.8, 1.25)   # box sizes tried by locate, likeliest first

SHIFT = 0.06         # a box is "whole" if the same bar is still read with the box moved this
                     # fraction of its height up AND down (= free rows above and below the bar)
SAME = 0.03          # bar edges must agree within this fraction of the width


def _same_bar(a, b) -> bool:
    return abs(float(a[0]) - float(b[0])) <= SAME and abs(float(a[1]) - float(b[1])) <= SAME


def progress_visible(img: np.ndarray | None) -> bool:
    """A progress bar is a long thin horizontal band: two strong row edges (top and bottom),
    each spanning most of the width, close together. img = the area where it should be."""
    if img is None or img.size == 0 or img.shape[0] < 4 or img.shape[1] < 20:
        return False
    g = img.astype(np.float32).mean(axis=2)
    W = g.shape[1]
    core = g[:, int(0.15 * W):int(0.85 * W)]
    d = np.abs(np.diff(core, axis=0))                 # (H-1, W')
    strong = (d > 18.0).mean(axis=1)                  # fraction of columns with an edge
    rows = np.where(strong > 0.5)[0]
    if rows.size < 2:
        return False
    return int(rows[-1] - rows[0]) <= max(3, int(0.8 * g.shape[0]))


def _crop(full, fx, fy, r):
    """r = relative box; full = image of the whole client area."""
    H, W = full.shape[:2]
    x0, y0 = int(round(r["rx"] * W)), int(round(r["ry"] * H))
    x1, y1 = x0 + max(8, int(round(r["rw"] * W))), y0 + max(4, int(round(r["rh"] * H)))
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
        return None
    return full[y0:y1, x0:x1]


def _shift(r: dict, dy: float) -> dict:
    return {"rx": r["rx"], "ry": r["ry"] + dy * r["rh"], "rw": r["rw"], "rh": r["rh"]}


def _progress_box(r: dict, rel: dict, prog_rel: dict | None) -> dict | None:
    """Where the progress bar should be for strip box r, given the stored strip `rel` and its
    stored progress box (same offset/scale as move_calib uses)."""
    if not prog_rel:
        return None
    return move_calib({"rect": rel, "progress_rect": prog_rel}, r)["progress_rect"]


def box_ok(full: np.ndarray, r: dict, model, expect_w: float | None = None,
           prog: dict | None = None) -> tuple[bool, str, float]:
    """Accept a strip box only if it holds the WHOLE bar strip:
      1. the model reads a valid reel in it;
      2. moved SHIFT of its height up and down, the model still reads the same bar, so the
         bar has free rows above and below (a box that cuts the bar loses it on one side);
      3. if a progress box is known, a progress bar is visible there.
    Returns (ok, reason, confidence)."""
    img = _crop(full, 0, 0, r)
    if img is None or img.size == 0:
        return False, "box outside the window", 0.0
    o = model(img)
    if not valid(o, expect_w):
        return False, "no valid reel in the box", 0.0
    for dy, side in ((-SHIFT, "top"), (SHIFT, "bottom")):
        im2 = _crop(full, 0, 0, _shift(r, dy))
        if im2 is None or im2.size == 0:
            return False, f"no room to check the {side} margin", 0.0
        o2 = model(im2)
        if not (valid(o2, expect_w) and _same_bar(o, o2)):
            return False, f"bar cut or too close to the {side} edge", 0.0
    if prog is not None:
        pim = _crop(full, 0, 0, {"rx": prog["rx"], "ry": prog["ry"] - prog["rh"] * 0.5,
                                 "rw": prog["rw"], "rh": prog["rh"] * 2.0})
        if not progress_visible(pim):
            return False, "progress bar not visible", 0.0
    return True, "whole strip", float(o[4])


def locate(full: np.ndarray, rel: dict, model, expect_w: float | None = None,
           prog_rel: dict | None = None) -> tuple[dict | None, float]:
    """full: BGR image of the Roblox client area. rel: the stored strip box (fractions).
    prog_rel: the stored progress box (optional; checked if given).
    Returns (best box, its confidence) or (None, best confidence) if nothing valid.

    Per scale, boxes are slid down the lower part of the window. The boxes in which the
    model reads the same reel form a run; a box that holds the whole strip sits in the
    MIDDLE of that run (at the run's ends the box cuts the bar), so candidates are run
    centres, and every candidate must pass box_ok."""
    t0 = time.perf_counter()
    cx = rel["rx"] + rel["rw"] / 2
    best = (None, 0.0)
    best_si = None
    cands = []
    step = 0.015
    top_conf = 0.0
    for s in SCALES:
        rw, rh = rel["rw"] * s, rel["rh"] * s
        run: list[tuple[dict, np.ndarray]] = []
        rys = list(np.arange(0.40, 1.0 - rh, step)) + [None]
        for ry in rys:
            o = None
            if ry is not None:
                r = {"rx": cx - rw / 2, "ry": float(ry), "rw": rw, "rh": rh}
                img = _crop(full, 0, 0, r)
                if img is not None and img.size:
                    o = model(img)
                    if valid(o, expect_w):
                        top_conf = max(top_conf, float(o[4]))
                    else:
                        o = None
            if o is not None and (not run or _same_bar(run[-1][1], o)):
                run.append((r, o))
                continue
            if len(run) >= 3:
                mid = run[len(run) // 2][0]
                cands.append((SCALES.index(s), float(np.mean([z[1][4] for z in run])), mid))
            run = [(r, o)] if o is not None else []
    # The strip's size only changes with the window, and stored boxes are relative to the
    # client area, so the stored scale is by far the likeliest. A smaller box can still read
    # a confident bar while it cuts off the strip's ends (replay: 0.8x won a conf tie and
    # was valid only while the bar stayed mid-track), so scales are tried in SCALES order
    # and the first scale with a box that passes the whole-bar check wins.
    cands.sort(key=lambda z: (z[0], -z[1]))
    why = "no run of valid boxes"
    for si, c0, r0 in cands[:8]:
        if best[0] is not None and si != best_si:
            break
        for dy in np.arange(-0.006, 0.0061, 0.003):
            for ds in (0.96, 1.0, 1.04):
                rw, rh = r0["rw"] * ds, r0["rh"] * ds
                r = {"rx": cx - rw / 2, "ry": r0["ry"] + float(dy) + (r0["rh"] - rh) / 2, "rw": rw, "rh": rh}
                ok, why_, c = box_ok(full, r, model, expect_w, _progress_box(r, rel, prog_rel))
                if ok and c > best[1]:
                    best = (r, c)
                    best_si = si
                elif not ok:
                    why = why_
    log.info("reel strip search: best conf %.2f in %.2f s%s", best[1], time.perf_counter() - t0,
             "" if best[0] else f" (rejected: {why})")
    if best[0] is None:
        return None, top_conf
    return {k: round(v, 5) for k, v in best[0].items()}, best[1]


def move_calib(calib: dict, new: dict) -> dict:
    """Shift/scale every stored box of a reel calib (strip, progress bar, start text, fish
    name) the same way the strip moved; band fractions stay (they are relative to the strip)."""
    old = calib["rect"]
    s = new["rh"] / old["rh"]
    ocx, ocy = old["rx"] + old["rw"] / 2, old["ry"] + old["rh"] / 2
    ncx, ncy = new["rx"] + new["rw"] / 2, new["ry"] + new["rh"] / 2
    out = dict(calib)
    out["rect"] = new
    for k in ("progress_rect", "start_rect", "name_rect"):
        r = calib.get(k)
        if isinstance(r, dict) and "rx" in r:
            rcx, rcy = r["rx"] + r["rw"] / 2, r["ry"] + r["rh"] / 2
            rw, rh = r["rw"] * s, r["rh"] * s
            out[k] = {"rx": round(ncx + (rcx - ocx) * s - rw / 2, 5), "ry": round(ncy + (rcy - ocy) * s - rh / 2, 5),
                      "rw": round(rw, 5), "rh": round(rh, 5)}
    return out
