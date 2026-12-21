"""Reel simulator built from real recordings, vectorised for RL.

    python -m deepline.ai.rlsim fit        extract trajectories + fit physics -> data/rl/sim.json
    python -m deepline.ai.rlsim check      realism check -> docs/rl/sim_check.json + png

Real data (labelled frames, 30 fps, resampled to 60 Hz):
  * fish paths per reel: train rods -> training paths, hold-out rods -> test paths only
  * bar centre tracks (the user fishing by hand) -> acceleration on hold / release,
    max speed, edge bounce, bar width per rod
  * progress bar fill -> gain / loss rate per second, inside vs outside
  * label jitter and fish dropouts -> detector noise model
Rods whose bar labels are known wrong (split.json no_bar_labels) contribute fish
paths only where the fish label is trusted (none for now).

Env: N parallel reels. Action 1 = hold, 0 = release, at 60 Hz, applied after a
per-episode latency of 1-3 frames. Fish = replayed real path or a generated one
(levels 1-5). Observation (9): bar centre, bar velocity, fish x, fish velocity,
fish - bar offset, bar width, progress, progress change, previous action; all from
the noisy, delayed "detector" view, never the true state.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from . import dataset as ds

ROOT = Path(__file__).resolve().parents[2]
RL = ROOT / "data" / "rl"
SIM = RL / "sim.json"
FPS = 60
OBS_NAMES = ["bar pos", "bar vel", "fish pos", "fish vel", "offset", "width", "progress", "Δprogress",
             "prev act"]
LEVEL_NAMES = {1: "slow", 2: "bursts", 3: "fakes", 4: "erratic", 5: "mythical"}


# ---------------------------------------------------------------- extraction
def _interp(x, max_gap=6):
    x = x.astype(float).copy()
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return x
    idx = np.arange(len(x))
    filled = np.interp(idx, idx[ok], x[ok])
    # only fill short gaps
    gap = np.zeros(len(x), int)
    run = 0
    for i in range(len(x)):
        run = 0 if ok[i] else run + 1
        gap[i] = run
    for i in range(len(x) - 2, -1, -1):
        if not ok[i] and not ok[i + 1]:
            gap[i] = max(gap[i], gap[i + 1])
    x[~ok & (gap <= max_gap)] = filled[~ok & (gap <= max_gap)]
    return x


def reels_of(rod: str, want_bar: bool = True) -> list[dict]:
    """[{fish, bar_c, bar_w, prog, fps}] per reel segment, 30 fps raw."""
    from ..reel import RodReelDetector
    lab = ds.load_labels(rod)
    if not lab:
        return []
    no_bar = rod in ds.split().get("no_bar_labels", [])
    rid = ds.reel_ids(lab)
    cm = {c.path.name: c for c in ds.clips(rod)}
    by: dict = {}
    for k, r in lab.items():
        if r.get("status") == "noreel":
            continue
        by.setdefault(rid[k], []).append(k)
    out = []
    for keys in by.values():
        keys.sort()
        clip = keys[0][0]
        c = cm[clip]
        i0, i1 = keys[0][1], keys[-1][1]
        n = i1 - i0 + 1
        if n < 45:
            continue
        fish = np.full(n, np.nan)
        bl = np.full(n, np.nan)
        br = np.full(n, np.nan)
        prog = np.full(n, np.nan)
        for (cl, i) in keys:
            if cl != clip:
                continue
            r = lab[(cl, i)]
            good = r.get("status") in ("auto", "manual") and (not no_bar or r.get("src") == "manual")
            if good and r.get("fish") is not None:
                fish[i - i0] = r["fish"]
            if good and r.get("bar_l") is not None:
                bl[i - i0], br[i - i0] = r["bar_l"], r["bar_r"]
        for i in range(i0, i1 + 1, 2):
            p = c.path / f"p_{i:05d}.jpg"
            if p.exists():
                import cv2
                v = RodReelDetector.progress(cv2.imread(str(p)))
                if v is not None:
                    prog[i - i0] = v
        if np.isfinite(fish).mean() < 0.25:
            continue
        out.append({"rod": rod, "clip": clip, "i0": int(i0), "fps": int(c.meta.get("fps", 30)),
                    "fish": _interp(fish), "bar_l": _interp(bl), "bar_r": _interp(br),
                    "prog": _interp(prog, 12), "raw_fish_ok": np.isfinite(fish)})
    return out


def resample(x, fps_in, fps_out=FPS):
    n = len(x)
    t_in = np.arange(n) / fps_in
    t_out = np.arange(int((n - 1) / fps_in * fps_out) + 1) / fps_out
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return np.full(len(t_out), np.nan)
    y = np.interp(t_out, t_in[ok], x[ok])
    # keep NaN where the source had a long gap
    src_ok = np.interp(t_out, t_in, ok.astype(float)) > 0.5
    y[~src_ok] = np.nan
    return y


def _segments(x, min_len=60):
    """Split at NaN into finite runs of at least min_len."""
    out, start = [], None
    for i, v in enumerate(np.append(x, np.nan)):
        if np.isfinite(v):
            start = i if start is None else start
        elif start is not None:
            if i - start >= min_len:
                out.append(x[start:i])
            start = None
    return out


# ---------------------------------------------------------------- physics fit
def fit() -> dict:
    sp = ds.split()
    hold = sp.get("holdout", [])
    rods = [r for r in ds.rods() if (ds.ROOT / "data" / "ai" / "real" / r / "labels.jsonl").exists()]
    train_paths, test_paths = [], []
    acc_up, acc_dn, speeds, bounce, widths, gain, loss = [], [], [], [], [], [], []
    jitter, drop = [], []
    per_rod = {}
    for rod in rods:
        reels = reels_of(rod)
        nb = rod in sp.get("no_bar_labels", [])
        per_rod[rod] = {"reels": len(reels), "bar_used": rod not in hold, "hand_labelled_only": nb}
        for r in reels:
            fps = r["fps"]
            f60 = resample(r["fish"], fps)
            segs = [s.tolist() for s in _segments(f60)]
            (test_paths if rod in hold else train_paths).extend(
                {"rod": rod, "x": [round(v, 4) for v in s]} for s in segs)
            # detector noise: residual of raw fish labels vs a 5-frame median
            f = r["fish"]
            ok = r["raw_fish_ok"]
            drop.append(1 - ok.mean())
            if rod in hold:
                continue   # (rods with wrong auto bar labels only contribute hand-labelled frames)
            bc = (r["bar_l"] + r["bar_r"]) / 2
            w = r["bar_r"] - r["bar_l"]
            widths.extend(w[np.isfinite(w)].tolist())
            # bar dynamics at the native rate, lightly smoothed
            v = np.gradient(bc) * fps
            a = np.gradient(v) * fps
            ok2 = np.isfinite(a)
            # a bar that is not touching a wall is always accelerating one way
            free = ok2 & (r["bar_l"] > 0.02) & (r["bar_r"] < 0.98)
            acc_up.extend(a[free & (a > 0)].tolist())
            acc_dn.extend((-a[free & (a < 0)]).tolist())
            speeds.extend(np.abs(v[np.isfinite(v)]).tolist())
            # bounce: velocity right after touching a wall vs right before
            for i in range(2, len(bc) - 3):
                if not np.isfinite(bc[i - 2:i + 3]).all():
                    continue
                if (r["bar_l"][i] <= 0.01 and r["bar_l"][i - 1] > 0.01) or \
                        (r["bar_r"][i] >= 0.99 and r["bar_r"][i - 1] < 0.99):
                    vin = v[i - 2]
                    vout = v[i + 2]
                    if abs(vin) > 0.05:
                        bounce.append(float(-vout / vin))
            # progress rates
            p = r["prog"]
            dp = np.gradient(p) * fps
            ins = (r["fish"] >= r["bar_l"]) & (r["fish"] <= r["bar_r"])
            okp = np.isfinite(dp) & np.isfinite(r["fish"]) & np.isfinite(bc)
            gain.extend(dp[okp & ins].tolist())
            loss.extend(dp[okp & ~ins].tolist())
            # label jitter: second difference of fish at native rate
            d2 = f[2:] - 2 * f[1:-1] + f[:-2]
            jitter.extend(np.abs(d2[np.isfinite(d2)]).tolist())

    def med(x, q=50, d=0.0):
        return float(np.percentile(x, q)) if len(x) > 20 else d
    phys = {
        "acc_hold": med(acc_up, 70, 1.6), "acc_release": med(acc_dn, 70, 1.6),
        "vmax": med(speeds, 99, 1.2),
        "bounce": float(np.clip(med(bounce, 50, 0.0), 0, 0.9)) if bounce else 0.0,
        "n_bounce": len(bounce),
        "width_median": med(widths, 50, 0.25), "width_p10": med(widths, 10, 0.18),
        "width_p90": med(widths, 90, 0.35),
        "prog_gain_s": med(gain, 50, 0.3), "prog_loss_s": -med(loss, 50, -0.2),
        "fish_jitter": med(jitter, 50, 0.003) / 2, "fish_dropout": float(np.mean(drop)) if drop else 0.05,
        "latency_frames": [1, 3],
        # bar widths seen across rods (Flimsy 0.20, Blade of Glop ~0.35, Astraeus ~0.70);
        # one hand-fished rod alone would pin the width at 0.20
        "width_train": [0.15, 0.70],
    }
    out = {"phys": phys, "per_rod": per_rod, "n_train_paths": len(train_paths),
           "n_test_paths": len(test_paths),
           "train_s": round(sum(len(p["x"]) for p in train_paths) / FPS, 1),
           "test_s": round(sum(len(p["x"]) for p in test_paths) / FPS, 1)}
    RL.mkdir(parents=True, exist_ok=True)
    SIM.write_text(json.dumps(out, indent=1))
    (RL / "paths_train.json").write_text(json.dumps(train_paths))
    (RL / "paths_test.json").write_text(json.dumps(test_paths))
    return out


def load():
    s = json.loads(SIM.read_text())
    tr = json.loads((RL / "paths_train.json").read_text())
    te = json.loads((RL / "paths_test.json").read_text())
    return s["phys"], [np.array(p["x"]) for p in tr], [np.array(p["x"]) for p in te]


# ---------------------------------------------------------------- fish generator
def fish_path(level: int, n: int, rng) -> np.ndarray:
    """L1 slow smooth wander ... L5 mythical: fakes, bursts, direction snaps."""
    speed = [0, 0.6, 0.9, 1.1, 1.4, 1.8][level]
    x, v, tgt = rng.uniform(0.3, 0.7), 0.0, rng.uniform(0.2, 0.8)
    out = np.zeros(n)
    dash, dash_t, fake_at = 0.0, 0, -1
    p_dash = [0, 0, 0.008, 0.012, 0.02, 0.035][level]
    p_snap = [0, 0, 0, 0, 0.02, 0.04][level]
    for i in range(n):
        if rng.random() < 0.006 * speed:
            tgt = rng.uniform(0.1, 0.9)
        k, damp = 1.5 * speed, 2.2
        if dash_t <= 0 and rng.random() < p_dash:
            dash = rng.choice([-1, 1]) * rng.uniform(0.5, 1.3) * speed
            dash_t = int(rng.integers(8, 28))
            fake_at = dash_t // 2 if (level >= 3 and rng.random() < 0.5) else -1
        if dash_t > 0:
            if dash_t == fake_at:
                dash = -dash
            v = dash
            dash_t -= 1
        else:
            if rng.random() < p_snap:
                v = -v * 1.5
                tgt = 1 - tgt
            v += (k * (tgt - x) - damp * v) / FPS * 3
        x += v / FPS
        if x < 0.02 or x > 0.98:
            x = float(np.clip(x, 0.02, 0.98))
            v = -v * 0.3
            tgt = rng.uniform(0.2, 0.8)
        out[i] = x
    return out


def pingpong(path, n, rng, mirror=None):
    """Extend a short real path to n frames by playing it forward and backward
    (continuous), from a random start; optionally mirrored (x -> 1 - x)."""
    p = np.asarray(path, float)
    loop = np.concatenate([p, p[-2:0:-1]]) if len(p) > 2 else np.repeat(p, 2)
    s0 = int(rng.integers(len(loop)))
    out = np.resize(np.roll(loop, -s0), n)
    if mirror if mirror is not None else rng.random() < 0.5:
        out = 1 - out
    return out


# ---------------------------------------------------------------- vector env
class ReelEnv:
    """N reels in parallel. step(actions) -> obs, reward, done, info."""

    W = {"inside": 0.01, "progress": 3.0, "catch": 5.0, "leave": 0.05, "lost": 5.0, "switch": 0.010}

    def __init__(self, n: int, phys: dict, train_paths, seed=0, max_s=40.0, p_real=0.35):
        self.n, self.ph, self.paths = n, phys, train_paths
        self.rng = np.random.default_rng(seed)
        self.max_t = int(max_s * FPS)
        self.p_real = p_real
        self.w = dict(self.W)
        self.levels = np.ones(n, int)
        self.level_probs = {1: 1.0}
        self.fish = [None] * n
        self.real = np.zeros(n, bool)
        self.lag = np.ones(n, int)
        self.queue = np.zeros((n, 4), np.int8)
        self.x = np.zeros(n)
        self.v = np.zeros(n)
        self.bw = np.zeros(n)
        self.prog = np.zeros(n)
        self.t = np.zeros(n, int)
        self.prev_a = np.zeros(n)
        self.prev_in = np.zeros(n, bool)
        self.prev_prog = np.zeros(n)
        self.seen_f = np.zeros(n)
        self.seen_fv = np.zeros(n)
        self.seen_b = np.zeros(n)
        self.seen_bv = np.zeros(n)
        for i in range(n):
            self._reset(i)

    def set_levels(self, probs: dict):
        self.level_probs = {int(k): float(v) for k, v in probs.items() if v > 0}

    def _reset(self, i, level=None, path=None):
        r = self.rng
        lv = list(self.level_probs)
        pr = np.array([self.level_probs[k] for k in lv])
        self.levels[i] = level or int(r.choice(lv, p=pr / pr.sum()))
        if path is not None:
            f = path
            self.real[i] = True
        elif self.paths and r.random() < self.p_real:
            f = pingpong(self.paths[r.integers(len(self.paths))], self.max_t + 8, r)
            self.real[i] = True
        else:
            f = fish_path(int(self.levels[i]), self.max_t + 8, r)
            self.real[i] = False
        self.fish[i] = np.asarray(f, float)
        ph = self.ph
        self.bw[i] = r.uniform(*ph.get("width_train", [ph["width_p10"], ph["width_p90"]]))
        self.x[i] = r.uniform(0.0, 1 - self.bw[i])
        self.v[i] = 0.0
        self.prog[i] = 0.3
        self.t[i] = 0
        self.lag[i] = r.integers(ph["latency_frames"][0], ph["latency_frames"][1] + 1)
        self.queue[i] = 0
        self.prev_a[i] = 0
        self.prev_prog[i] = 0.3
        f0 = self.fish[i][0]
        self.seen_f[i], self.seen_fv[i] = f0, 0.0
        self.seen_b[i], self.seen_bv[i] = self.x[i] + self.bw[i] / 2, 0.0
        self.prev_in[i] = self.x[i] <= f0 <= self.x[i] + self.bw[i]

    def true_fish(self):
        idx = np.array([min(int(self.t[i]), len(self.fish[i]) - 1) for i in range(self.n)])
        return np.array([self.fish[i][idx[i]] for i in range(self.n)])

    def obs(self):
        ph = self.ph
        f = self.true_fish()
        # detector view: noise, occasional dropout (fish then = last seen + velocity)
        noise_f = self.rng.normal(0, ph["fish_jitter"] + 0.002, self.n)
        noise_b = self.rng.normal(0, 0.003, self.n)
        drop = self.rng.random(self.n) < ph["fish_dropout"] * (0.5 + 0.25 * self.levels)
        fs = np.where(drop, self.seen_f + self.seen_fv / FPS, f + noise_f)
        bc = self.x + self.bw / 2 + noise_b
        self.seen_fv = 0.7 * self.seen_fv + 0.3 * (fs - self.seen_f) * FPS
        self.seen_bv = 0.6 * self.seen_bv + 0.4 * (bc - self.seen_b) * FPS
        self.seen_f, self.seen_b = fs, bc
        dprog = (self.prog - self.prev_prog) * FPS
        o = np.stack([bc, self.seen_bv, fs, self.seen_fv, fs - bc, self.bw, self.prog, dprog, self.prev_a], 1)
        return o.astype(np.float32)

    def step(self, a):
        ph, w = self.ph, self.w
        a = np.asarray(a).astype(np.int8)
        self.queue = np.roll(self.queue, -1, axis=1)
        for i in range(self.n):
            self.queue[i, self.lag[i] - 1] = a[i]
        hold = self.queue[:, 0] == 1
        self.queue[:, 0] = a  # keep column 0 meaningful when lag == 1
        acc = np.where(hold, ph["acc_hold"], -ph["acc_release"])
        self.v = np.clip(self.v + acc / FPS, -ph["vmax"], ph["vmax"])
        self.x = self.x + self.v / FPS
        lo = self.x < 0
        hi = self.x > 1 - self.bw
        self.x = np.where(lo, 0.0, np.where(hi, 1 - self.bw, self.x))
        self.v = np.where(lo | hi, -self.v * ph["bounce"], self.v)
        self.t += 1
        f = self.true_fish()
        ins = (f >= self.x) & (f <= self.x + self.bw)
        self.prev_prog = self.prog.copy()
        self.prog = self.prog + np.where(ins, ph["prog_gain_s"], -ph["prog_loss_s"]) / FPS
        caught = self.prog >= 1
        lost = self.prog <= 0
        timeout = np.array([self.t[i] >= min(self.max_t, len(self.fish[i]) - 1) for i in range(self.n)])
        dp = self.prog - self.prev_prog
        sw = a != self.prev_a.astype(np.int8)
        r = (w["inside"] * ins + w["progress"] * np.maximum(dp, 0) + w["progress"] * np.minimum(dp, 0)
             - w["leave"] * (self.prev_in & ~ins) - w["switch"] * sw
             + w["catch"] * caught - w["lost"] * lost)
        parts = {"inside": w["inside"] * ins, "leave": -w["leave"] * (self.prev_in & ~ins),
                 "switch": -w["switch"] * sw, "catch": w["catch"] * caught, "lost": -w["lost"] * lost}
        self.prev_in = ins
        self.prev_a = a.astype(float)
        done = caught | lost | timeout
        info = {"caught": caught.copy(), "lost": lost.copy(), "timeout": timeout & ~caught & ~lost,
                "level": self.levels.copy(), "real": self.real.copy(), "inside": ins, "switch": sw,
                "parts": parts, "true_fish": f, "prog": self.prog.copy()}
        for i in np.flatnonzero(done):
            self._reset(i)
        return self.obs(), r.astype(np.float32), done, info


# ---------------------------------------------------------------- rollouts for evaluation
def run_policy(policy, phys, path, seed=0, lag=2, max_s=40.0):
    """One episode on a fixed fish path. policy(obs[1,9]) -> 0/1. Returns stats."""
    env = ReelEnv(1, phys, [], seed=seed, max_s=max_s)
    env._reset(0, level=3, path=path)
    env.lag[0] = lag
    env.x[0] = 0.5 - env.bw[0] / 2
    env.bw[0] = phys["width_median"]
    o = env.obs()
    clicks, ins, n = 0, 0, 0
    prog_max = 0.3
    while True:
        a = policy(o)
        o, r, d, info = env.step(np.array([a]))
        clicks += int(info["switch"][0] and a == 1)
        ins += int(info["inside"][0])
        n += 1
        prog_max = max(prog_max, float(info["prog"][0]))
        if d[0]:
            return {"caught": bool(info["caught"][0]), "lost": bool(info["lost"][0]),
                    "inside": ins / n, "secs": n / FPS, "clicks_s": clicks / (n / FPS),
                    "prog_end": 1.0 if info["caught"][0] else float(min(prog_max, info["prog"][0])) if info["lost"][0] else float(info["prog"][0])}


def controller_policy(mode="predictive", gains=None):
    """The app's ReelController as a policy on observations."""
    from ..controller import Gains, ReelController
    from ..reel import ReelReading
    ctl = ReelController(gains or Gains(), mode)
    t = [0.0]

    def pol(o):
        bc, fx, w = float(o[0, 0]), float(o[0, 2]), float(o[0, 5])
        t[0] += 1 / FPS
        r = ReelReading(True, fish=fx, bar_l=bc - w / 2, bar_r=bc + w / 2, t=t[0], conf_bar=1, conf_fish=1)
        return int(ctl.step(r).hold)
    return pol


def main(argv=None) -> int:
    a = argv or sys.argv[1:]
    if a and a[0] == "fit":
        print(json.dumps(fit(), indent=1))
    return 0




# ---------------------------------------------------------------- realism check
def _path_stats(paths):
    v = np.concatenate([np.diff(p) * FPS for p in paths])
    a = np.concatenate([np.diff(p, 2) * FPS * FPS for p in paths if len(p) > 3])
    rev = []
    for p in paths:
        s = np.sign(np.diff(p))
        s = s[s != 0]
        rev.append((np.diff(s) != 0).sum() / max(1e-9, len(p) / FPS))
    q = lambda x, k: round(float(np.percentile(np.abs(x), k)), 3)
    return {"speed_p50": q(v, 50), "speed_p90": q(v, 90), "speed_p99": q(v, 99), "acc_p90": q(a, 90),
            "reversals_per_s": round(float(np.mean(rev)), 2), "range_p90": round(float(np.mean([np.ptp(p) for p in paths])), 3)}


def check() -> dict:
    phys, tr, te = load()
    rng = np.random.default_rng(1)
    out = {"real_train": _path_stats(tr), "real_holdout": _path_stats(te)}
    for lv in range(1, 6):
        out[f"sim_L{lv}"] = _path_stats([fish_path(lv, 600, rng) for _ in range(40)])
    # bar: real hand-fished bar speeds vs sim bar driven by the app's controller on real fish
    real_v = []
    for r in reels_of("Flimsy_Rod"):
        bc = (r["bar_l"] + r["bar_r"]) / 2
        v = np.diff(bc) * r["fps"]
        real_v.extend(np.abs(v[np.isfinite(v)]).tolist())
    env = ReelEnv(1, phys, [], seed=3)
    sim_v = []
    pol = controller_policy()
    for p in tr:
        env._reset(0, level=2, path=pingpong(p, 1200, rng, mirror=False))
        env.bw[0] = phys["width_median"]
        o = env.obs()
        for _ in range(600):
            x0 = env.x[0]
            o, _, d, _ = env.step(np.array([pol(o)]))
            if d[0]:
                break
            sim_v.append(abs(env.x[0] - x0) * FPS)
    q = lambda x: [round(float(np.percentile(x, k)), 3) for k in (50, 90, 99)]
    out["bar_speed_p50_p90_p99"] = {"real_hand": q(real_v), "sim_controller": q(sim_v)}
    out["phys"] = phys
    d = ROOT / "docs" / "rl"
    d.mkdir(parents=True, exist_ok=True)
    (d / "sim_check.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        print(json.dumps(check(), indent=1))
    else:
        sys.exit(main())
