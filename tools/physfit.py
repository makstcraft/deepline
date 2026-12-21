"""Fit Fisch's reel-bar physics from our own live autotest logs (offline).

    .venv\\Scripts\\python tools\\physfit.py            -> docs/ai-eval/physfit.json, data/rl/phys_fit.json

Source: %APPDATA%/Deepline/debug/live.jsonl "reel" events (bar_l, bar_r, fish, progress and
OUR hold decision per frame) inside the autotest windows (autotest_*.json). Each reel is
resampled to 60 Hz. Model, per rod:
    a = +acc_hold if held(t - latency) else -acc_release;  a -= drag * v;  |v| <= vmax
    bar centre stays in [w/2, 1 - w/2]; at a wall v -> -bounce * v
Fit: many 0.5 s open-loop rollouts started from the measured position/velocity, mean |error|
minimised by coordinate descent (latency on a frame grid). Every 3rd reel is held out for
validation, also scored with the old sim's physics (data/rl/sim.json).
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DBG = Path(os.path.expandvars(r"%APPDATA%")) / "Deepline" / "debug"
FPS = 60
DT = 1 / FPS
H_FIT = 30             # 0.5 s rollouts
RECORD_ONLY = {"2026-12-12 13:37:44": "Onirifalx"}   # record-only run; all others Flimsy


def windows():
    out = []
    for f in sorted(glob.glob(str(DBG / "autotest_*.json"))):
        r = json.load(open(f, encoding="utf-8"))
        t0 = time.mktime(time.strptime(r["started"], "%Y-%m-%d %H:%M:%S"))
        out.append((t0, t0 + r["ran_s"], RECORD_ONLY.get(r["started"], "Flimsy_Rod"), r["started"]))
    return out


def load_reels() -> list[dict]:
    W = windows()
    ev = []
    for line in open(DBG / "live.jsonl", encoding="utf-8"):
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("kind") == "reel":
            ev.append(e)
    ev.sort(key=lambda e: e["t"])
    reels = []
    for a, b, rod, name in W:
        seg = [e for e in ev if a <= e["t"] <= b]
        cur: list = []
        for e in seg + [None]:
            if e is None or (cur and e["t"] - cur[-1]["t"] > 1.0):
                if len(cur) > 120:
                    reels.append(_resample(cur, rod, name))
                cur = []
            if e is not None:
                cur.append(e)
    return [r for r in reels if r is not None]


def _resample(evs, rod, name):
    t = np.array([e["t"] for e in evs])
    bl = np.array([np.nan if e.get("bar_l") is None else e["bar_l"] for e in evs])
    br = np.array([np.nan if e.get("bar_r") is None else e["bar_r"] for e in evs])
    w = br - bl
    wm = np.nanmedian(w)
    ok = np.isfinite(w) & (np.abs(w - wm) < 0.15 * wm)      # drop misreads (wrong width)
    if ok.mean() < 0.6:
        return None
    hold = np.array([bool(e.get("hold")) for e in evs])
    fish = np.array([np.nan if e.get("fish") is None else e["fish"] for e in evs])
    prog = np.array([np.nan if e.get("progress") is None else e["progress"] for e in evs])
    g = np.arange(t[0], t[-1], DT)
    idx = np.clip(np.searchsorted(t, g, side="right") - 1, 0, len(t) - 1)
    c = (bl + br) / 2
    xc = np.interp(g, t[ok], c[ok])
    # mark grid points whose nearest valid sample is > 2 frames away
    tv = t[ok]
    j = np.clip(np.searchsorted(tv, g), 1, len(tv) - 1)
    near = np.minimum(np.abs(g - tv[j - 1]), np.abs(tv[j] - g))
    xc[near > 2.5 * DT] = np.nan
    fo = np.isfinite(fish)
    fg = np.interp(g, t[fo], fish[fo]) if fo.sum() > 2 else np.full(len(g), np.nan)
    po = np.isfinite(prog)
    pg = np.interp(g, t[po], prog[po]) if po.sum() > 2 else np.full(len(g), np.nan)
    return {"rod": rod, "run": name, "x": xc, "w": float(wm), "hold": hold[idx], "fish": fg, "prog": pg,
            "bl": np.interp(g, t[ok], bl[ok]), "br": np.interp(g, t[ok], br[ok])}


def starts(r, H, step=6):
    x = r["x"]
    out = []
    for s in range(3, len(x) - H - 1, step):
        if np.isfinite(x[s - 3:s + H + 1]).all():
            out.append(s)
    return out


def rollout(p, reels, H, lag_max=8):
    """mean |sim - real| (strip fraction) over all rollouts; p = dict of params."""
    errs = []
    L = int(p["lag"])
    for r in reels:
        S = starts(r, H)
        if not S:
            continue
        S = np.array(S)
        x = r["x"]
        hw = r["w"] / 2
        X = x[S].copy()
        V = (x[S] - x[S - 3]) / (3 * DT)
        E = np.zeros(len(S))
        for k in range(H):
            hi = np.clip(S + k - L, 0, len(x) - 1)
            on = r["hold"][hi]
            a = np.where(on, p["ah"], -p["ar"]) - p["k"] * V
            V = np.clip(V + a * DT, -p["vmax"], p["vmax"])
            X = X + V * DT
            lo, up = X < hw, X > 1 - hw
            X = np.where(lo, hw, np.where(up, 1 - hw, X))
            V = np.where(lo | up, -p["e"] * V, V)
            E += np.abs(X - x[S + k + 1])
        errs.append(E / H)
    return float(np.mean(np.concatenate(errs))) if errs else np.nan


GRID = {"ah": (0.2, 6.0), "ar": (0.2, 6.0), "k": (0.0, 8.0), "vmax": (0.2, 3.0), "e": (0.0, 0.9)}


def fit(reels) -> dict:
    best = {"ah": 1.13, "ar": 1.13, "k": 0.0, "vmax": 0.6, "e": 0.0, "lag": 2}
    berr = rollout(best, reels, H_FIT)
    for lag in range(0, 21):
        q = dict(best, lag=lag)
        e = rollout(q, reels, H_FIT)
        if e < berr:
            best, berr = q, e
    step = {k: (v[1] - v[0]) / 4 for k, v in GRID.items()}
    for it in range(40):
        improved = False
        for k in GRID:
            for d in (-1, 1):
                q = dict(best)
                q[k] = float(np.clip(best[k] + d * step[k], *GRID[k]))
                e = rollout(q, reels, H_FIT)
                if e < berr - 1e-7:
                    best, berr, improved = q, e, True
        for lag in (best["lag"] - 1, best["lag"] + 1):
            if 0 <= lag <= 20:
                e = rollout(dict(best, lag=lag), reels, H_FIT)
                if e < berr - 1e-7:
                    best, berr, improved = dict(best, lag=lag), e, True
        if not improved:
            step = {k: s / 2 for k, s in step.items()}
            if max(step[k] / (GRID[k][1] - GRID[k][0]) for k in step) < 0.002:
                break
    return {**{k: round(v, 4) for k, v in best.items()}, "fit_err": round(berr, 5)}


def progress_rule(reels) -> dict:
    gin, gout = [], []
    for r in reels:
        p, f = r["prog"], r["fish"]
        dp = (p[6:] - p[:-6]) / (6 * DT)
        ins = (f >= r["bl"]) & (f <= r["br"])
        ins = ins[3:-3]
        ok = np.isfinite(dp) & np.isfinite(f[3:-3]) & (p[3:-3] > 0.03) & (p[3:-3] < 0.97)
        gin.extend(dp[ok & ins])
        gout.extend(dp[ok & ~ins])
    return {"gain_per_s_in_bar": round(float(np.median(gin)), 3) if gin else None,
            "loss_per_s_outside": round(-float(np.median(gout)), 3) if gout else None,
            "n_in": len(gin), "n_out": len(gout)}


def edges(reels) -> dict:
    hits, frames, tot, dprog_hit, dprog_all, fish_out_hit = 0, 0, 0, [], [], []
    for r in reels:
        at = (r["bl"] <= 0.004) | (r["br"] >= 0.996)
        tot += len(at)
        frames += int(at.sum())
        p = r["prog"]
        ins = (r["fish"] >= r["bl"]) & (r["fish"] <= r["br"])
        on = np.flatnonzero(at[1:] & ~at[:-1]) + 1
        hits += len(on)
        for i in on:
            a, b = max(0, i - 15), min(len(p) - 1, i + 30)
            if np.isfinite(p[a]) and np.isfinite(p[b]):
                dprog_hit.append((p[b] - p[a]) / ((b - a) * DT))
                fish_out_hit.append(float(np.mean(~ins[i:b])))
        dp = (p[45:] - p[:-45]) / (45 * DT)
        dprog_all.extend(dp[np.isfinite(dp)])
    return {"hits": hits, "pct_frames_at_wall": round(100 * frames / max(1, tot), 2),
            "prog_rate_around_hits": round(float(np.mean(dprog_hit)), 3) if dprog_hit else None,
            "prog_rate_overall": round(float(np.mean(dprog_all)), 3) if dprog_all else None,
            "fish_outside_after_hit": round(float(np.mean(fish_out_hit)), 3) if fish_out_hit else None}


def main() -> int:
    reels = load_reels()
    old = json.loads((ROOT / "data" / "rl" / "sim.json").read_text())["phys"]
    oldp = {"ah": old["acc_hold"], "ar": old["acc_release"], "k": 0.0, "vmax": old["vmax"],
            "e": old["bounce"], "lag": 2}
    res = {"reels": {}, "old_sim": {k: round(v, 4) for k, v in oldp.items()}}
    for rod in sorted({r["rod"] for r in reels}):
        R = [r for r in reels if r["rod"] == rod]
        tr = [r for i, r in enumerate(R) if i % 3 != 2]
        te = [r for i, r in enumerate(R) if i % 3 == 2] or tr
        p = fit(tr)
        v = {}
        for H, lab in ((30, "0.5s"), (60, "1.0s")):
            v[lab] = {"fitted_pct": round(100 * rollout(p, te, H), 2), "old_pct": round(100 * rollout(oldp, te, H), 2)}
        res["reels"][rod] = {"n_reels": len(R), "train": len(tr), "heldout": len(te),
                             "width": round(float(np.median([r["w"] for r in R])), 3),
                             "seconds": round(sum(len(r["x"]) for r in R) / FPS, 1),
                             "fit": p, "validate_mean_abs_err": v,
                             "progress": progress_rule(R), "edges": edges(R)}
        print(rod, json.dumps(res["reels"][rod]), flush=True)
    (ROOT / "docs" / "ai-eval" / "physfit.json").write_text(json.dumps(res, indent=1))
    (ROOT / "data" / "rl" / "phys_fit.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
