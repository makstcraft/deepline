"""PPO for the reel controller, in the real-data simulator (deepline.ai.rlsim).

    python -m deepline.ai.rltrain --minutes 50 [--run NAME]
    python -m deepline.ai.rltrain eval --ckpt data/rl/runs/<run>/best.pt

Policy: MLP 9 -> 64 -> 64 -> 2 (logits hold / release), tanh. A separate value
MLP of the same shape (not exported). 64 vectorised envs on CPU.

Run folder data/rl/runs/<run>/:
  metrics.jsonl   one line per PPO iteration
  state.json      live dashboard state (weights, curves, a replayed demo episode)
  control.json    written by the overseer / dashboard: pause, stop, snapshot,
                  reward weights, level, p_real. Read every iteration.
  overseer.md     reviews (written by Claude Code during the run)
  snap_*.json     episode traces for review GIFs (rlviz.py)
  best.pt         best policy by catch rate on the hardest level reached
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import rlsim as S

ROOT = S.ROOT
RUNS = S.RL / "runs"
# observation scale: velocities and progress change are small numbers
SCALE = np.array([1, 2, 1, 2, 2, 2, 1, 5, 1], np.float32)
SHIFT = np.array([0.5, 0, 0.5, 0, 0, 0.3, 0.5, 0, 0.5], np.float32)


class Policy(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        self.l1, self.l2, self.out = nn.Linear(9, h), nn.Linear(h, h), nn.Linear(h, 2)
        self.register_buffer("shift", torch.tensor(SHIFT))
        self.register_buffer("scale", torch.tensor(SCALE))

    def forward(self, o, acts=False):
        x = (o - self.shift) * self.scale
        h1 = torch.tanh(self.l1(x))
        h2 = torch.tanh(self.l2(h1))
        lo = self.out(h2)
        return (lo, h1, h2) if acts else lo


class Value(nn.Module):
    def __init__(self, h=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(9, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))
        self.register_buffer("shift", torch.tensor(SHIFT))
        self.register_buffer("scale", torch.tensor(SCALE))

    def forward(self, o):
        return self.net((o - self.shift) * self.scale).squeeze(-1)


def atomic_json(p: Path, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, separators=(",", ":")))
    # Windows: os.replace fails while a reader (the dashboard) has the file open
    for k in range(20):
        try:
            os.replace(tmp, p)
            return
        except PermissionError:
            time.sleep(0.05 * (k + 1))
    # give up quietly for this write; training must never die over the dashboard


def rl_policy(pi: Policy):
    """Greedy policy for evaluation: index 1 = hold."""
    def f(o):
        with torch.no_grad():
            return int(pi(torch.from_numpy(o)).argmax(-1)[0])
    return f


# ---------------------------------------------------------------- demo episode for the dashboard
def demo(pi: Policy, phys, level, paths, seed, secs=12.0, real=False):
    env = S.ReelEnv(1, phys, paths if real else [], seed=seed, p_real=1.0 if real else 0.0)
    env.set_levels({level: 1})
    env._reset(0, level=level)
    o = env.obs()
    frames = []
    for i in range(int(secs * S.FPS)):
        with torch.no_grad():
            lo, h1, h2 = pi(torch.from_numpy(o), acts=True)
        p = torch.softmax(lo, -1)[0]
        a = int(p.argmax())
        seen_f, seen_fv = float(o[0, 2]), float(o[0, 3])
        o2, r, d, info = env.step(np.array([a]))
        if i % 2 == 0:
            ev = [k for k, v in info["parts"].items() if abs(float(v[0])) > 1e-9 and k != "inside"]
            frames.append({
                "bl": round(float(env.x[0]), 4), "bw": round(float(env.bw[0]), 4),
                "f": round(float(info["true_fish"][0]), 4), "fs": round(seen_f, 4),
                "fp": round(min(1, max(0, seen_f + seen_fv * 0.25)), 4),
                "a": a, "p": round(float(p[1]), 3), "in": int(info["inside"][0]),
                "pr": round(float(info["prog"][0]), 3), "r": round(float(r[0]), 4), "ev": ev,
                "x": [round(float(v), 2) for v in o[0]],
                "h1": [round(float(v), 2) for v in h1[0]], "h2": [round(float(v), 2) for v in h2[0]],
                "o": [round(float(v), 2) for v in lo[0]],
            })
        o = o2
        if d[0]:
            frames.append({**frames[-1], "end": "caught" if info["caught"][0] else "lost" if info["lost"][0] else "timeout"})
            break
    return {"level": level, "real": real, "frames": frames}


def weights_of(pi: Policy):
    r = lambda t: np.round(t.detach().numpy(), 3).tolist()
    # Output column 0 = release logit, 1 = hold: dashboard shows Hold, Release
    return {"w1": r(pi.l1.weight), "b1": r(pi.l1.bias), "w2": r(pi.l2.weight), "b2": r(pi.l2.bias),
            "w3": r(pi.out.weight[[1, 0]]), "b3": r(pi.out.bias[[1, 0]])}


# ---------------------------------------------------------------- evaluation on hold-out real fish
def holdout_eval(policies: dict, phys, test_paths, starts=8, secs=40.0, widths=(0.20, 0.35), stress=None):
    """Hold-out real fish paths (or, with stress=level, generated paths of that level)."""
    rng = np.random.default_rng(123)
    eps = []
    n = int(secs * S.FPS) + 8
    if stress:
        for s in range(starts * 6):
            for w in widths:
                eps.append((S.fish_path(stress, n, rng), int(rng.integers(1, 4)), w))
    else:
        for k, p in enumerate(test_paths):
            for s in range(starts):
                for m in (False, True):
                    for w in widths:
                        eps.append((S.pingpong(p, n, rng, mirror=m), int(rng.integers(1, 4)), w))
    out = {}
    for name, mk in policies.items():
        res = []
        for j, (path, lag, w) in enumerate(eps):
            env = S.ReelEnv(1, phys, [], seed=1000 + j, max_s=secs)
            env._reset(0, level=1, path=path)
            env.lag[0] = lag
            env.bw[0] = w
            env.x[0] = 0.5 - w / 2
            pol = mk()
            o = env.obs()
            n = ins = clicks = 0
            while True:
                a = pol(o)
                o, _, d, info = env.step(np.array([a]))
                n += 1
                ins += int(info["inside"][0])
                clicks += int(info["switch"][0] and a == 1)
                if d[0]:
                    res.append({"caught": bool(info["caught"][0]), "inside": ins / n,
                                "prog": 1.0 if info["caught"][0] else float(info["prog"][0]),
                                "clicks_s": clicks / (n / S.FPS), "secs": n / S.FPS})
                    break
        out[name] = {"episodes": len(res), "catch_rate": round(np.mean([r["caught"] for r in res]), 3),
                     "avg_progress": round(float(np.mean([r["prog"] for r in res])), 3),
                     "inside": round(float(np.mean([r["inside"] for r in res])), 3),
                     "clicks_per_s": round(float(np.mean([r["clicks_s"] for r in res])), 2),
                     "secs_to_end": round(float(np.mean([r["secs"] for r in res])), 1)}
    return out


def baselines():
    from ..controller import Gains
    try:
        from ..config import Config
        c = Config.load() if hasattr(Config, "load") else None
        g = Gains(*(float(c.get(f"reel.{k}")) for k in ("aim_ahead_s", "bar_control", "smoothing", "deadzone"))) if c else Gains()
    except Exception:
        g = Gains()
    return {"naive (follow)": lambda: S.controller_policy("follow"),
            "tuned predictive": lambda: S.controller_policy("predictive", g)}


# ---------------------------------------------------------------- training
def train(a):
    torch.set_num_threads(a.threads)
    phys, tr, te = S.load()
    run = a.run or time.strftime("%Y%m%d-%H%M%S")
    d = RUNS / run
    d.mkdir(parents=True, exist_ok=True)
    ctl_p = d / "control.json"
    if not ctl_p.exists():
        atomic_json(ctl_p, {"pause": False, "stop": False, "snapshot": False})
    (d / "overseer.md").touch()
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    env = S.ReelEnv(a.envs, phys, tr, seed=a.seed, p_real=a.p_real)
    pi, vf = Policy(), Value()
    if a.ckpt and Path(a.ckpt).exists():   # warm start
        ck = torch.load(a.ckpt)
        pi.load_state_dict(ck["pi"])
        if "vf" in ck:
            vf.load_state_dict(ck["vf"])
    opt = torch.optim.Adam(list(pi.parameters()) + list(vf.parameters()), lr=a.lr)
    level, best_lv, best_score = 1, 1, -1.0
    if a.ckpt and Path(a.ckpt).exists():
        level = int(torch.load(a.ckpt).get("level", 1))   # warm start keeps its curriculum level
    hist = collections.defaultdict(lambda: collections.deque(maxlen=200))
    real_hist = collections.deque(maxlen=200)
    at_level_eps = 0
    level_changes = []
    curve = []
    ep_ret = np.zeros(a.envs)
    ep_len = np.zeros(a.envs)
    ep_sw = np.zeros(a.envs)
    done_rets = collections.deque(maxlen=200)
    done_clicks = collections.deque(maxlen=200)
    applied = {}

    def set_level(lv):
        probs = {lv: 0.75}
        lower = list(range(1, lv))
        for k in lower:
            probs[k] = 0.25 / len(lower)
        if not lower:
            probs[lv] = 1.0
        env.set_levels(probs)
    set_level(level)
    o = env.obs()
    t0 = time.time()
    steps, it = 0, 0
    paused_s = 0.0
    last_snap = time.time()
    demo_state = None
    meta = {"run": run, "phys": phys, "obs_names": S.OBS_NAMES, "levels": S.LEVEL_NAMES,
            "weights_reward": env.w, "started": time.strftime("%H:%M:%S")}
    while True:
        # ---- control from overseer / dashboard
        try:
            ctl = json.loads(ctl_p.read_text())
        except Exception:
            ctl = {}
        for k, v in (ctl.get("weights") or {}).items():
            if env.w.get(k) != v:
                env.w[k] = float(v)
                applied[f"w.{k}"] = v
        if ctl.get("level") and int(ctl["level"]) != level:
            level = int(ctl["level"])
            at_level_eps = 0
            set_level(level)
            level_changes.append({"steps": steps, "to": level, "why": "overseer"})
            ctl["level"] = None
            atomic_json(ctl_p, ctl)
        if ctl.get("p_real") is not None and env.p_real != float(ctl["p_real"]):
            env.p_real = float(ctl["p_real"])
            applied["p_real"] = env.p_real
        if ctl.get("stop"):
            break
        el = time.time() - t0 - paused_s
        if el > a.minutes * 60:
            break
        if ctl.get("pause"):
            time.sleep(0.5)
            paused_s += 0.5
            st = json.loads((d / "state.json").read_text()) if (d / "state.json").exists() else {}
            if st and not st.get("paused"):
                st["paused"] = True
                atomic_json(d / "state.json", st)
            continue
        # ---- rollout
        T = a.horizon
        O = np.zeros((T, a.envs, 9), np.float32)
        A = np.zeros((T, a.envs), np.int64)
        LP = np.zeros((T, a.envs), np.float32)
        R = np.zeros((T, a.envs), np.float32)
        D = np.zeros((T, a.envs), np.float32)
        V = np.zeros((T + 1, a.envs), np.float32)
        for t in range(T):
            ot = torch.from_numpy(o)
            with torch.no_grad():
                lo = pi(ot)
                v = vf(ot)
            dist = torch.distributions.Categorical(logits=lo)
            act = dist.sample()
            O[t], A[t], LP[t], V[t] = o, act.numpy(), dist.log_prob(act).numpy(), v.numpy()
            o, r, dn, info = env.step(act.numpy())
            R[t], D[t] = r, dn
            ep_ret += r
            ep_len += 1
            ep_sw += info["switch"] & (act.numpy() == 1)
            for i in np.flatnonzero(dn):
                lv = int(info["level"][i])
                c = bool(info["caught"][i])
                if info["real"][i]:
                    real_hist.append(c)
                else:
                    hist[lv].append(c)
                    if lv == level:
                        at_level_eps += 1
                done_rets.append(ep_ret[i])
                done_clicks.append(ep_sw[i] / (ep_len[i] / S.FPS))
                ep_ret[i] = ep_len[i] = ep_sw[i] = 0
        with torch.no_grad():
            V[T] = vf(torch.from_numpy(o)).numpy()
        # ---- GAE
        adv = np.zeros_like(R)
        g = 0
        for t in reversed(range(T)):
            nd = 1 - D[t]
            delta = R[t] + a.gamma * V[t + 1] * nd - V[t]
            g = delta + a.gamma * a.lam * nd * g
            adv[t] = g
        ret = adv + V[:T]
        bo = torch.from_numpy(O.reshape(-1, 9))
        ba = torch.from_numpy(A.reshape(-1))
        blp = torch.from_numpy(LP.reshape(-1))
        badv = torch.from_numpy(adv.reshape(-1))
        badv = (badv - badv.mean()) / (badv.std() + 1e-8)
        bret = torch.from_numpy(ret.reshape(-1))
        N = bo.shape[0]
        for _ in range(a.epochs):
            perm = torch.randperm(N)
            for s in range(0, N, a.mb):
                idx = perm[s:s + a.mb]
                lo = pi(bo[idx])
                dist = torch.distributions.Categorical(logits=lo)
                lp = dist.log_prob(ba[idx])
                ratio = torch.exp(lp - blp[idx])
                s1 = ratio * badv[idx]
                s2 = torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * badv[idx]
                loss = -torch.min(s1, s2).mean() + 0.5 * ((vf(bo[idx]) - bret[idx]) ** 2).mean() \
                    - a.ent * dist.entropy().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(pi.parameters()) + list(vf.parameters()), 0.5)
                opt.step()
        steps += T * a.envs
        it += 1
        # ---- curriculum
        cr = {lv: (round(float(np.mean(h)), 3) if len(h) >= 20 else None) for lv, h in sorted(hist.items())}
        cur = cr.get(level)
        why = None
        if cur is not None and at_level_eps >= 100 and cur >= a.advance and level < 5:
            level += 1
            why = "advance"
        elif cur is not None and at_level_eps >= 200 and cur < a.back and level > 1:
            level -= 1
            why = "step back"
        if why:
            at_level_eps = 0
            set_level(level)
            hist[level].clear()
            level_changes.append({"steps": steps, "to": level, "why": why})
        # best checkpoint: hardest level reached, then catch rate there
        sc = level + (cur or 0)
        if sc > best_score and cur is not None:
            best_score, best_lv = sc, level
            torch.save({"pi": pi.state_dict(), "vf": vf.state_dict(), "level": level, "catch": cur, "steps": steps}, d / "best.pt")
        torch.save({"pi": pi.state_dict(), "vf": vf.state_dict(), "level": level, "steps": steps}, d / "last.pt")
        rr = round(float(np.mean(real_hist)), 3) if len(real_hist) >= 20 else None
        m = {"it": it, "steps": steps, "min": round(el / 60, 2), "level": level, "catch": cr,
             "catch_real_train": rr, "ep_reward": round(float(np.mean(done_rets)), 3) if done_rets else None,
             "clicks_s": round(float(np.mean(done_clicks)), 2) if done_clicks else None,
             "hold_frac": round(float(A.mean()), 3), "weights": dict(env.w), "p_real": env.p_real,
             "level_change": why}
        with open(d / "metrics.jsonl", "a") as f:
            f.write(json.dumps(m) + "\n")
        curve.append({"s": steps, "r": m["ep_reward"], "c": cur, "l": level, "cl": m["clicks_s"]})
        if it % 3 == 1 or why:
            demo_state = demo(pi, phys, level, tr, seed=it, real=(it // 3) % 3 == 2)
        snap = ctl.get("snapshot") or time.time() - last_snap > 600
        if snap:
            last_snap = time.time()
            for k, lv in enumerate(sorted({1, level, min(5, level + 1)})):
                atomic_json(d / f"snap_{steps:09d}_L{lv}.json", demo(pi, phys, lv, tr, seed=900 + k, secs=15))
            atomic_json(d / f"snap_{steps:09d}_real.json", demo(pi, phys, level, tr, seed=950, secs=15, real=True))
            if ctl.get("snapshot"):
                ctl["snapshot"] = False
                atomic_json(ctl_p, ctl)
        notes = (d / "overseer.md").read_text(encoding="utf-8")
        atomic_json(d / "state.json", {**meta, "v": it, "steps": steps, "min": m["min"], "level": level,
                                       "catch": cur, "catch_by_level": cr, "catch_real": rr,
                                       "clicks_s": m["clicks_s"], "ep_reward": m["ep_reward"],
                                       "paused": False, "weights": weights_of(pi), "curve": curve[-600:],
                                       "level_changes": level_changes, "demo": demo_state,
                                       "weights_reward": env.w, "overseer": notes[-6000:]})
        print(f"it {it} steps {steps} L{level} catch {cr} real {rr} R {m['ep_reward']} clicks/s {m['clicks_s']} "
              f"{m['min']:.1f}min", flush=True)
        if a.stop_at and level == 5 and cur is not None and cur >= a.stop_at and at_level_eps >= 300:
            break
    print(json.dumps({"event": "done", "run": run, "steps": steps, "level": level}), flush=True)
    return d


def export(ckpt: Path, out: Path):
    pi = Policy()
    pi.load_state_dict(torch.load(ckpt)["pi"])
    pi.eval()

    class Exp(nn.Module):
        def __init__(s, p):
            super().__init__()
            s.p = p

        def forward(s, obs):
            return torch.softmax(s.p(obs), -1)[:, 1:2]   # P(hold)
    torch.onnx.export(Exp(pi), torch.zeros(1, 9), str(out), input_names=["obs"], output_names=["p_hold"],
                      dynamic_axes={"obs": {0: "n"}, "p_hold": {0: "n"}}, opset_version=17, dynamo=False)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", nargs="?", default="train")
    p.add_argument("--minutes", type=float, default=50)
    p.add_argument("--run", default=None)
    p.add_argument("--envs", type=int, default=64)
    p.add_argument("--horizon", type=int, default=128)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--mb", type=int, default=2048)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent", type=float, default=0.01)
    p.add_argument("--p-real", type=float, default=0.35)
    p.add_argument("--advance", type=float, default=0.85)
    p.add_argument("--back", type=float, default=0.4)
    p.add_argument("--stop-at", type=float, default=0.0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt", default=None)
    a = p.parse_args(argv)
    if a.cmd == "train":
        train(a)
    elif a.cmd == "eval":
        phys, tr, te = S.load()
        pi = Policy()
        pi.load_state_dict(torch.load(a.ckpt)["pi"])
        pols = {"RL policy": lambda: rl_policy(pi), **baselines()}
        res = {"holdout_real": holdout_eval(pols, phys, te),
               "stress_L4": holdout_eval(pols, phys, te, starts=4, stress=4),
               "stress_L5": holdout_eval(pols, phys, te, starts=4, stress=5)}
        res["_note"] = (f"holdout_real: {len(te)} hold-out real fish paths (Blade of Glop, auto labels: PROVISIONAL), "
                        "ping-pong extended to 40 s, 8 starts x mirrored x bar width 0.20/0.35, latency 1-3 frames. "
                        "stress_L4/L5: generated fish, 48 episodes per width.")
        (ROOT / "docs" / "rl").mkdir(parents=True, exist_ok=True)
        (ROOT / "docs" / "rl" / "holdout_eval.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
