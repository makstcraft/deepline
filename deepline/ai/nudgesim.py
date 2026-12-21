"""Controller benchmark: hold-only vs nudge (taps), centre vs edge target, current Predictive.

    python -m deepline.ai.nudgesim [--seeds 16]

Physics runs at 1 kHz inside each 60 Hz game frame, so a 10 ms tap moves the bar by
exactly what 10 ms of holding does, with drag and a speed limit:
    dv/dt = A_hold (held) or -A_release (released) - k v,  |v| <= vmax,  walls stop the bar.
Two game models, because we do not know how Roblox/Fisch turns a short press into bar
motion:
    exact      the game integrates the true press time (best case for taps)
    sampled60  the game reads the button once per frame and applies it for the whole frame
               (worst case: a tap shorter than the gap to the next frame start can vanish)
Detector frames arrive at 60 Hz with 1-3 frames of input lag (random per reel).

Fish: synthetic levels steady / bursts / fakes / erratic / erratic + detector noise
(simctl.fish_path), and REAL recorded fish tracks (data/rl/paths_*.json from the labelled
recordings: Flimsy reels and the Blade of Glop hold-out) with the physics fitted from the
recordings (data/rl/sim.json) and that rod's bar width.

Metrics: % frames fish inside the bar, clicks (presses) per second, mean margin while inside
(distance to the nearest bar edge / half-width), catch rate (simulated progress meter), and
reward = in_bar + 0.5 * margin - 0.01 * clicks/s.
Writes docs/ai-eval/nudge.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..controller import Gains, ReelController
from ..nudge import NudgeController, NudgeGains
from ..reel import ReelReading
from .simctl import fish_path

ROOT = Path(__file__).resolve().parents[2]
FPS = 60
SUB = 1000 // FPS + 1   # ~1 ms physics steps per frame (17)
PHYS = "fit"   # "fit": tools/physfit.py numbers (data/rl/phys_fit.json); "old": data/rl/sim.json
LEVELS = {1: "steady", 2: "bursts", 3: "fakes", 4: "erratic", 5: "erratic+noise"}


def episode(make_ctl, fish: np.ndarray, phys: dict, game: str, seed: int, noise: bool,
            max_s: float = 30.0) -> dict:
    rng = np.random.default_rng(seed)
    ah, ar, k, vmax, w, lag = (phys[x] for x in ("ah", "ar", "k", "vmax", "w", "lag"))
    gain, loss = phys.get("gain", 0.3), phys.get("loss", 0.2)
    bounce = phys.get("e", 0.0)
    ctl = make_ctl()
    x, v = 0.5 - w / 2, 0.0
    queue = [(0.0, False)] * lag          # (press ms within frame, hold) arriving `lag` frames late
    held_tail = 0.0                       # ms of an earlier tap still running into this frame
    n = min(len(fish), int(max_s * FPS))
    inside = clicks = 0
    margins, cd = [], []
    prog, caught, t_end = 0.3, False, n
    dt = (1000.0 / FPS) / SUB / 1000.0
    for i in range(n):
        tap_ms, hold = queue.pop(0)
        frame_ms = 1000.0 / FPS
        if hold:
            press_ms = frame_ms
            held_tail = 0.0
        elif tap_ms > 0:
            press_ms = min(tap_ms, frame_ms)
            held_tail = max(0.0, tap_ms - frame_ms)
        else:
            press_ms = min(held_tail, frame_ms)
            held_tail = max(0.0, held_tail - frame_ms)
        if game == "sampled60":
            press_ms = frame_ms if press_ms > 0 else 0.0   # state at frame start, whole frame
        for s in range(SUB):
            on = (s + 0.5) * (frame_ms / SUB) < press_ms
            v += ((ah if on else -ar) - k * v) * dt
            v = max(-vmax, min(vmax, v))
            x += v * dt
            if x < 0:
                x, v = 0.0, -bounce * v
            elif x > 1 - w:
                x, v = 1 - w, -bounce * v
        f = float(fish[i])
        ins = x <= f <= x + w
        cd.append(abs(f - (x + w / 2)) / (w / 2))
        inside += ins
        if ins:
            margins.append(min(f - x, x + w - f) / (w / 2))
        prog += (gain if ins else -loss) / FPS
        if prog >= 1:
            caught, t_end = True, i + 1
            break
        if prog <= 0:
            t_end = i + 1
            break
        fo, bl, br = f, x, x + w
        if noise:
            fo = f + rng.normal(0, 0.008)
            bl, br = bl + rng.normal(0, 0.006), br + rng.normal(0, 0.006)
            if rng.random() < 0.06:
                fo = None
            elif rng.random() < 0.01:
                fo = float(rng.uniform(0, 1))
        d = ctl.step(ReelReading(True, fish=fo, bar_l=bl, bar_r=br, t=i / FPS, conf_bar=1, conf_fish=1))
        tap = getattr(d, "tap_ms", None) or 0.0
        prev = queue[-1] if queue else (0.0, False)
        pressed_now = d.hold or tap > 0
        pressed_before = prev[1] or prev[0] > 0
        clicks += pressed_now and not (pressed_before and prev[1] and d.hold)
        queue.append((tap, d.hold))
    secs = t_end / FPS
    return {"inside": inside / t_end, "clicks_s": clicks / secs, "margin": float(np.mean(margins)) if margins else 0.0,
            "caught": caught, "secs": secs,
            "cdist": float(np.mean(cd)) if cd else 0.0, "near": float(np.mean(np.array(cd) <= 0.5)) if cd else 0.0}


def fitted() -> dict | None:
    p = ROOT / "docs" / "ai-eval" / "physfit.json"   # committed copy (data/ is ignored)
    if PHYS != "fit" or not p.exists():
        return None
    return json.loads(p.read_text())["reels"]["Flimsy_Rod"]


def synth_phys(rng) -> dict:
    f = fitted()
    if f:   # around the fitted Flimsy physics, width over the rod range
        q = f["fit"]
        s = lambda: float(rng.uniform(0.8, 1.25))  # noqa: E731
        return {"ah": q["ah"] * s(), "ar": q["ar"] * s(), "k": q["k"] * s(), "vmax": q["vmax"] * s(),
                "e": q["e"], "w": float(rng.uniform(0.15, 0.7)), "lag": int(q["lag"]) + int(rng.integers(-2, 3)),
                "gain": f["progress_fit"]["gain"], "loss": f["progress_fit"]["loss"]}
    ah = float(rng.uniform(0.6, 2.2))
    return {"ah": ah, "ar": float(ah * rng.uniform(0.7, 1.4)), "k": float(rng.uniform(0.0, 1.5)),
            "vmax": float(rng.uniform(0.45, 1.2)), "w": float(rng.uniform(0.15, 0.7)),
            "lag": int(rng.integers(1, 4)), "gain": 0.3, "loss": 0.2}


CONTROLLERS = {
    "current (Predictive)": lambda: ReelController(Gains(), "predictive"),
    "hold-only centre": lambda: NudgeController(NudgeGains(taps=False, target="centre")),
    "hold-only edge": lambda: NudgeController(NudgeGains(taps=False, target="edge")),
    "nudge centre": lambda: NudgeController(NudgeGains(taps=True, target="centre")),
    "nudge edge": lambda: NudgeController(NudgeGains(taps=True, target="edge")),
}


def summarise(rows: list[dict]) -> dict:
    a = lambda k: float(np.mean([r[k] for r in rows]))  # noqa: E731
    out = {"in_bar": round(a("inside"), 3), "clicks_s": round(a("clicks_s"), 2),
           "margin": round(a("margin"), 3), "caught": round(a("caught"), 3), "n": len(rows),
           "cdist": round(a("cdist"), 3), "near": round(a("near"), 3)}
    out["reward"] = round(out["in_bar"] + 0.5 * out["margin"] - 0.01 * out["clicks_s"], 3)
    return out


def real_paths():
    from .rlsim import load
    phys, tr, te = load()
    return phys, tr, te


def bench(seeds: int, games=("exact", "sampled60")) -> dict:
    res = {"synthetic": {}, "real": {}}
    for game in games:
        for name, mk in CONTROLLERS.items():
            for lv in LEVELS:
                rows = []
                for s in range(seeds):
                    rng = np.random.default_rng(10_000 + 97 * lv + s)
                    ph = synth_phys(rng)
                    fish = fish_path(min(lv, 4), 30 * FPS, rng)
                    rows.append(episode(mk, fish, ph, game, 5000 + s, noise=(lv == 5)))
                res["synthetic"].setdefault(game, {}).setdefault(name, {})[LEVELS[lv]] = summarise(rows)
    # real recorded fish: fitted physics, that rod's bar width, light detector noise
    fp, tr, te = real_paths()
    for game in games:
        for name, mk in CONTROLLERS.items():
            out = {}
            for label, paths, w in (("Flimsy reels", tr, 0.20), ("Blade of Glop (hold-out)", te, 0.35)):
                rows = []
                for j, p in enumerate(paths):
                    if len(p) < 120:
                        continue
                    f = fitted()
                    for dl in (-1, 0, 1):
                        if f:
                            q = f["fit"]
                            ph = {"ah": q["ah"], "ar": q["ar"], "k": q["k"], "vmax": q["vmax"], "e": q["e"],
                                  "w": w, "lag": int(q["lag"]) + dl, "gain": f["progress_fit"]["gain"],
                                  "loss": f["progress_fit"]["loss"]}
                        else:
                            ph = {"ah": fp["acc_hold"], "ar": fp["acc_release"], "k": 0.0, "vmax": fp["vmax"],
                                  "w": w, "lag": 2 + dl, "gain": fp["prog_gain_s"], "loss": fp["prog_loss_s"]}
                        rows.append(episode(mk, np.asarray(p), ph, game, 7000 + j, noise=False))
                out[label] = summarise(rows) if rows else None
            res["real"].setdefault(game, {})[name] = out
    return res


def learn_check(seeds: int = 30) -> dict:
    """How well the online estimator recovers the bar dynamics in the first second."""
    errs = {"acc_hold": [], "acc_release": [], "drag": []}
    for s in range(seeds):
        rng = np.random.default_rng(20_000 + s)
        ph = synth_phys(rng)
        holder = {}

        def mk():
            holder["c"] = NudgeController(NudgeGains())
            return holder["c"]
        episode(mk, fish_path(2, 2 * FPS, rng), ph, "exact", s, noise=False, max_s=1.5)
        d = holder["c"].dynamics()
        errs["acc_hold"].append(abs(d["acc_hold"] - ph["ah"]) / ph["ah"])
        errs["acc_release"].append(abs(d["acc_release"] - ph["ar"]) / ph["ar"])
        errs["drag"].append(abs(d["drag"] - ph["k"]))
    return {k: round(float(np.median(v)), 3) for k, v in errs.items()} | {"note": "median relative error (drag: absolute) after 1.5 s"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=16)
    a = ap.parse_args(argv)
    t = time.time()
    res = bench(a.seeds)
    res["learn"] = learn_check()
    res["seconds"] = round(time.time() - t)
    p = ROOT / "docs" / "ai-eval" / "nudge.json"
    p.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
