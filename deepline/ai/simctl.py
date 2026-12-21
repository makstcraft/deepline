"""Reel controller curriculum in simulation + parameter optimisation (CMA-ES).

    python -m deepline.ai.simctl [--budget-min 20]

Physics (fractions of track width, 60 Hz): holding accelerates the bar right,
releasing lets it fall left, both with magnitude `acc` (estimated from the
real recordings: see estimate_acc); walls stop it. Our input reaches the game
`lag` frames late. Fish behaviour levels:
    1 steady    slow smooth wander
    2 bursts    steady + sudden fast dashes
    3 fakes     dashes that reverse half way
    4 erratic   "mythical": frequent random jumps, fast
    5 noisy     erratic + detector noise (jitter, dropouts, rare wrong fish)
Score per run: fraction of frames with the fish inside the bar, and whether a
simulated progress meter (+0.3/s inside, -0.2/s outside, start 0.3) reaches 1
before 0 ("caught"). No reinforcement learning: a plain CMA-ES over the
controller's parameters, scored on the whole curriculum with common random
numbers. Writes docs/ai-eval/controller.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..controller import Gains, ReelController
from ..reel import ReelReading

ROOT = Path(__file__).resolve().parents[2]
FPS = 60
NAMES = {1: "steady", 2: "bursts", 3: "fakes", 4: "erratic", 5: "erratic+noise"}


def estimate_acc(default: float = 1.6) -> float:
    """Typical bar acceleration (widths/s^2) from labelled real bar tracks."""
    try:
        from . import dataset as ds
        accs = []
        for rod in ds.split().get("train", []):
            labs = ds.load_labels(rod)
            for clip in {k[0] for k in labs}:
                c = ds.clips(rod)
                fps = next((x.meta.get("fps", 30) for x in c if x.path.name == clip), 30)
                xs = [((labs[(clip, i)]["bar_l"] + labs[(clip, i)]["bar_r"]) / 2)
                      if labs.get((clip, i), {}).get("status") in ("auto", "manual") and
                      labs[(clip, i)].get("bar_l") is not None else np.nan
                      for i in range(max(i for (cc, i) in labs if cc == clip) + 1)]
                x = np.array(xs)
                v = (x[2:] - x[:-2]) / 2 * fps
                a = (v[2:] - v[:-2]) / 2 * fps
                a = a[np.isfinite(a)]
                accs.extend(np.abs(a).tolist())
        if len(accs) > 50:
            return float(np.clip(np.percentile(accs, 75), 0.5, 6.0))
    except Exception:
        pass
    return default


def fish_path(level: int, n: int, rng) -> np.ndarray:
    x, v, tgt = rng.uniform(0.3, 0.7), 0.0, rng.uniform(0.2, 0.8)
    out = np.zeros(n)
    dash, dash_t, fake_at = 0.0, 0, -1
    for i in range(n):
        if rng.random() < 0.006:
            tgt = rng.uniform(0.1, 0.9)
        k, damp = 1.5, 2.2
        if level >= 2 and dash_t <= 0 and rng.random() < (0.01 if level < 4 else 0.03):
            dash = rng.choice([-1, 1]) * rng.uniform(0.6, 1.4)
            dash_t = int(rng.integers(10, 30))
            fake_at = dash_t // 2 if (level >= 3 and rng.random() < 0.6) else -1
        if dash_t > 0:
            if dash_t == fake_at:
                dash = -dash
            v = dash
            dash_t -= 1
        else:
            if level >= 4 and rng.random() < 0.05:
                tgt = rng.uniform(0.05, 0.95)
                k = 6
            v += (k * (tgt - x) - damp * v) / FPS * 3
        x += v / FPS
        if x < 0.02 or x > 0.98:
            x = float(np.clip(x, 0.02, 0.98))
            v = -v * 0.3
            tgt = rng.uniform(0.2, 0.8)
        out[i] = x
    return out


def run(controller_fn, level: int, seed: int, acc: float, secs: float = 20, lag: int = 2,
        bar_w: float | None = None) -> dict:
    rng = np.random.default_rng(seed)
    n = int(secs * FPS)
    fish = fish_path(level, n, rng)
    w = bar_w or rng.uniform(0.18, 0.35)
    x, v = 0.5 - w / 2, 0.0
    ctl = controller_fn()
    pending = [False] * lag
    inside, prog, caught, t_end = 0, 0.3, False, n
    for i in range(n):
        t = i / FPS
        hold = pending.pop(0)
        v += (acc if hold else -acc) / FPS
        x += v / FPS
        if x < 0:
            x, v = 0.0, 0.0
        if x > 1 - w:
            x, v = 1 - w, 0.0
        f = fish[i]
        ins = x <= f <= x + w
        inside += ins
        prog += (0.3 if ins else -0.2) / FPS
        if prog >= 1:
            caught, t_end = True, i + 1
            break
        if prog <= 0:
            t_end = i + 1
            break
        # what the detector reports
        fo, bl, br = f, x, x + w
        if level >= 5:
            fo = f + rng.normal(0, 0.008)
            bl, br = bl + rng.normal(0, 0.006), br + rng.normal(0, 0.006)
            if rng.random() < 0.06:
                fo = None
            elif rng.random() < 0.01:
                fo = rng.uniform(0, 1)
        r = ReelReading(True, fish=fo, bar_l=bl, bar_r=br, t=t, conf_bar=1, conf_fish=1)
        pending.append(ctl.step(r).hold)
    return {"inside": inside / t_end, "caught": caught, "secs": t_end / FPS}


def make(params, mode="predictive"):
    a, bc, sm, dz = params
    return lambda: ReelController(Gains(float(a), float(bc), float(sm), float(dz)), mode)


def evaluate(fn, levels=(1, 2, 3, 4, 5), seeds=range(12), acc=1.6) -> dict:
    out = {}
    for lv in levels:
        rs = [run(fn, lv, 1000 * lv + s, acc) for s in seeds]
        out[lv] = {"inside": round(float(np.mean([r["inside"] for r in rs])), 3),
                   "caught": round(float(np.mean([r["caught"] for r in rs])), 3)}
    return out


def fitness(out: dict) -> float:
    return float(np.mean([v["caught"] + 0.5 * v["inside"] for v in out.values()]))


LO = np.array([0.0, 0.0, 0.0, 0.0])
HI = np.array([0.5, 1.5, 0.9, 0.05])


def cma(f, x0, sigma=0.25, budget_s=600, lam=10, seed=0):
    """Minimal CMA-ES (maximising f) on [0,1]^d, mapped to [LO, HI]."""
    rng = np.random.default_rng(seed)
    d = len(x0)
    m = np.array(x0, float)
    C = np.eye(d)
    ps = np.zeros(d)
    pc = np.zeros(d)
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1 / (w ** 2).sum()
    cs = (mueff + 2) / (d + mueff + 5)
    ds_ = 1 + cs + 2 * max(0, np.sqrt((mueff - 1) / (d + 1)) - 1)
    cc = (4 + mueff / d) / (d + 4 + 2 * mueff / d)
    c1 = 2 / ((d + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((d + 2) ** 2 + mueff))
    chi = np.sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d * d))
    best, bx, gen, hist = -1e9, m.copy(), 0, []
    t0 = time.time()
    while time.time() - t0 < budget_s:
        gen += 1
        evals, vals = np.linalg.eigh(C)
        B, D = vals, np.sqrt(np.maximum(evals, 1e-12))
        z = rng.standard_normal((lam, d))
        y = z @ np.diag(D) @ B.T
        X = np.clip(m + sigma * y, 0, 1)
        fit = np.array([f(x) for x in X])
        order = np.argsort(-fit)
        if fit[order[0]] > best:
            best, bx = float(fit[order[0]]), X[order[0]].copy()
        hist.append(round(float(fit[order[0]]), 4))
        yw = (w[:, None] * y[order[:mu]]).sum(0)
        m = np.clip(m + sigma * yw, 0, 1)
        Cinv = B @ np.diag(1 / D) @ B.T
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * Cinv @ yw
        hs = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * gen)) < (1.4 + 2 / (d + 1)) * chi
        pc = (1 - cc) * pc + hs * np.sqrt(cc * (2 - cc) * mueff) * yw
        C = (1 - c1 - cmu) * C + c1 * np.outer(pc, pc) + cmu * (w[:, None, None] *
                                                              np.einsum("ki,kj->kij", y[order[:mu]], y[order[:mu]])).sum(0)
        sigma *= np.exp((cs / ds_) * (np.linalg.norm(ps) / chi - 1))
        sigma = float(np.clip(sigma, 0.01, 0.5))
    return bx, best, hist


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-min", type=float, default=20)
    a = ap.parse_args(argv)
    acc = estimate_acc()
    to01 = lambda p: (np.array(p) - LO) / (HI - LO)  # noqa: E731
    from01 = lambda x: LO + np.asarray(x) * (HI - LO)  # noqa: E731
    cur = [0.18, 0.64, 0.25, 0.01]
    train_seeds = range(8)
    f = lambda x: fitness(evaluate(make(from01(x)), seeds=train_seeds, acc=acc))  # noqa: E731
    bx, best, hist = cma(f, to01(cur), budget_s=a.budget_min * 60)
    opt = [round(float(v), 4) for v in from01(bx)]
    test = range(100, 130)   # unseen seeds for the benchmark
    res = {"acc_widths_per_s2": round(acc, 3), "levels": NAMES,
           "naive_follow": evaluate(make(cur, "follow"), seeds=test, acc=acc),
           "current": evaluate(make(cur), seeds=test, acc=acc),
           "optimised": evaluate(make(opt), seeds=test, acc=acc),
           "params": {"current": dict(zip(["aim_ahead_s", "bar_control", "smoothing", "deadzone"], cur)),
                      "optimised": dict(zip(["aim_ahead_s", "bar_control", "smoothing", "deadzone"], opt))},
           "cma_best_per_gen": hist}
    for k in ("naive_follow", "current", "optimised"):
        res[k]["score"] = round(fitness({lv: res[k][lv] for lv in range(1, 6)}), 4)
    p = ROOT / "docs" / "ai-eval" / "controller.json"
    p.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("acc_widths_per_s2", "naive_follow", "current", "optimised", "params")}, indent=1))
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
