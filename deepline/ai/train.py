"""Curriculum training of the tiny reel model (dev machine only, needs PyTorch).

    python -m deepline.ai.train [--minutes 60] [--per-level 3000]

* Synthetic cache per level (data/ai/synth/cache_L<n>.npz), built in parallel.
* Curriculum: start at L1; advance when that level's synthetic validation is
  >= 95 % within tolerance (fish and both bar edges within 2 % of width).
  ~20 % of each batch replays earlier levels; if an earlier level drops by more
  than 10 points after advancing, step back one level.
* Real frames from TRAINING rods only (split.json "train") are mixed in, share
  growing from 10 % to 40 %. Held-out rods are never trained on.
* Augmentation on the fly: hue rotation, brightness/contrast, noise, blur,
  horizontal scale/shift (labels moved with it).
* After every epoch: per-level synthetic accuracy and the held-out real score.
  The checkpoint with the best REAL held-out score is kept (not best synthetic).
* Early stop: no held-out improvement for --patience epochs, or the time limit.
Outputs: checkpoints/best.pt, runs/<time>/log.jsonl, models/reelnet.onnx
"""
from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from . import dataset as ds
from . import synth
from .model import IN_H, IN_W, Exported, ReelNet, readout

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "ai" / "synth"
TOL = 0.02


def prep(img: np.ndarray) -> np.ndarray:
    return cv2.resize(img, (IN_W, IN_H), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------- data
def _gen(args):
    level, seed, n = args
    rng = np.random.default_rng(seed)
    X = np.zeros((n, IN_H, IN_W, 3), np.uint8)
    Y = np.zeros((n, 5), np.float32)  # bar_l, bar_r, fish, fish_vis, reel
    for i in range(n):
        img, lab = synth.sample(rng, level)
        X[i] = prep(img)
        Y[i] = [lab["bar_l"], lab["bar_r"], lab["fish"] if lab["fish"] is not None else 0.5,
                float(lab["fish_vis"]), 1.0]
    return X, Y


def _gen_g(args):
    X, Y = _gen(args)
    return args[0], X, Y


def synth_cache(level: int, n: int, seed: int, workers: int = 6, tag: str = "") -> tuple:
    """Memory-mapped .npy cache (too big for RAM at 36k/level). Built in chunks."""
    from numpy.lib.format import open_memmap
    px, py = CACHE / f"L{level}{tag}_{n}_X.npy", CACHE / f"L{level}{tag}_{n}_Y.npy"
    if px.exists() and py.exists():
        return np.load(px, mmap_mode="r"), np.load(py)
    CACHE.mkdir(parents=True, exist_ok=True)
    X = open_memmap(px.with_suffix(".tmp.npy"), mode="w+", dtype=np.uint8, shape=(n, IN_H, IN_W, 3))
    Y = np.zeros((n, 5), np.float32)
    chunk = 500
    jobs = [(level, seed * 100000 + k, min(chunk, n - k * chunk)) for k in range((n + chunk - 1) // chunk)]
    with Pool(workers) as pool:
        for k, (xa, ya) in enumerate(pool.imap(_gen, jobs)):
            X[k * chunk:k * chunk + len(xa)] = xa
            Y[k * chunk:k * chunk + len(ya)] = ya
            if k % 10 == 0:
                print(f"  L{level}{tag}: {min(n, (k + 1) * chunk)}/{n}", flush=True)
    X.flush()
    del X
    px.with_suffix(".tmp.npy").replace(px)
    np.save(py, Y)
    return np.load(px, mmap_mode="r"), Y


def real_set(rods: list[str], manual_only: bool = False, noreel_every: int = 1,
             part: str = "all") -> tuple:
    X, Y, meta = [], [], []
    nr = 0
    no_bar = set(ds.split().get("no_bar_labels", []))
    for img, rec, rod, clip, i in ds.iter_labelled(rods, with_noreel=True, part=part):
        if rod in no_bar and rec.get("status") != "noreel" and rec.get("src") != "manual":
            continue   # auto bar labels known wrong for this rod (see split.json note)
        if manual_only and rec.get("src") != "manual":
            continue
        if rec.get("status") == "noreel":
            nr += 1
            if nr % noreel_every:
                continue
        reel = bool(rec.get("reel", rec.get("status") != "noreel"))
        if rec.get("status") == "noreel":
            reel = False
        y = [rec.get("bar_l") or 0.0, rec.get("bar_r") or 0.0,
             rec.get("fish") if rec.get("fish") is not None else 0.5,
             float(bool(rec.get("fish_vis", rec.get("fish") is not None)) and reel), float(reel)]
        X.append(prep(img))
        Y.append(y)
        meta.append((rod, clip, i, rec.get("src")))
    if not X:
        return np.zeros((0, IN_H, IN_W, 3), np.uint8), np.zeros((0, 5), np.float32), []
    return np.stack(X), np.array(Y, np.float32), meta


# ----------------------------------------------------------------- augment
def to_tensor(X: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255.0


AUG = 1.0  # augmentation strength multiplier (variant setting)


def augment(x: torch.Tensor, y: torch.Tensor, g: torch.Generator) -> tuple:
    N, dev = x.shape[0], x.device
    r = lambda *s: torch.rand(*s, generator=g, device=dev)  # noqa: E731
    # hue rotation: random channel permutation + mixing
    if True:
        perm = torch.argsort(r(N, 3), 1)
        x = torch.gather(x, 1, perm.view(N, 3, 1, 1).expand_as(x))
        mix = r(N, 1, 1, 1) * 0.5
        x = x * (1 - mix) + x.mean(1, keepdim=True) * mix * (r(N, 1, 1, 1) < 0.3)
    # brightness / contrast
    x = (x - 0.5) * (1 + (r(N, 1, 1, 1) - 0.5) * 0.8 * AUG) + 0.5 + (r(N, 1, 1, 1) - 0.5) * 0.3 * AUG
    # noise
    x = x + torch.randn(x.shape, generator=g, device=dev) * (r(N, 1, 1, 1) * 0.06 * AUG)
    # blur (horizontal box) on some
    b = r(N) < 0.25 * AUG
    if b.any():
        xb = F.avg_pool2d(x[b], (1, 3), stride=1, padding=(0, 1), count_include_pad=False)
        x[b] = xb
    # horizontal scale / shift with labels
    s = 0.9 + 0.2 * r(N)
    t = (r(N) - 0.5) * 0.1
    xs = torch.linspace(0, 1, IN_W, device=dev).view(1, IN_W)
    src = (xs - 0.5 - t.view(N, 1)) / s.view(N, 1) + 0.5
    grid_x = (src * 2 - 1).view(N, 1, IN_W, 1).expand(N, IN_H, IN_W, 1)
    grid_y = torch.linspace(-1, 1, IN_H, device=dev).view(1, IN_H, 1, 1).expand(N, IN_H, IN_W, 1)
    x = F.grid_sample(x, torch.cat([grid_x, grid_y], 3), align_corners=True, padding_mode="border")
    y = y.clone()
    for k in range(3):
        y[:, k] = (y[:, k] - 0.5) * s + 0.5 + t
    # an edge pushed off the image can't be found: drop the reel flag's position losses there
    out = (y[:, :3] < 0) | (y[:, :3] > 1)
    y[:, :3] = y[:, :3].clamp(0, 1)
    return x.clamp(0, 1), y, out


# ----------------------------------------------------------------- loss
def soft_target(pos: torch.Tensor, W: int, sigma: float = 1.5) -> torch.Tensor:
    c = torch.arange(W, dtype=torch.float32, device=pos.device).view(1, W) + 0.5
    t = torch.exp(-0.5 * ((c - pos.view(-1, 1) * W) / sigma) ** 2)
    return t / t.sum(1, keepdim=True)


def loss_fn(logits, glob, y, out, per_sample: bool = False):
    """Heatmap CE + position L1, weighted: fish x2, bar edges x1, extra weight on off-centre
    frames and narrow bars; plus confidence calibration (confident AND wrong costs extra).
    per_sample=True also returns each frame's error in tolerances (for hard-example mining)."""
    W = logits.shape[2]
    reel = y[:, 4] > 0.5
    vis = (y[:, 3] > 0.5) & reel
    logp = F.log_softmax(logits, dim=2)
    zero = torch.zeros_like(y[:, 0])
    ls = F.binary_cross_entropy_with_logits(glob[:, 1], y[:, 4], reduction="none")
    ls = ls + torch.where(reel, F.binary_cross_entropy_with_logits(glob[:, 0], y[:, 3], reduction="none"), zero)
    ro = readout(logits, glob)
    errs = []
    for k, m, wk in ((0, reel, 1.0), (1, reel, 1.0), (2, vis, 2.0)):
        m = m & ~out[:, k]
        tgt = soft_target(y[:, k].clamp(0, 1), W)
        ce = -(tgt * logp[:, k]).sum(1)
        ae = (ro[:, k] - y[:, k]).abs()
        ls = ls + wk * torch.where(m, ce + 10 * ae, zero)
        errs.append(torch.where(m, ae, zero))
    centre, width = (y[:, 0] + y[:, 1]) / 2, (y[:, 1] - y[:, 0]).clamp(min=0)
    offc = ((centre - 0.5).abs() * 2).clamp(0, 1)
    narrow = ((0.3 - width) / 0.2).clamp(0, 1)
    w = 1 + torch.where(reel, offc + narrow, zero)
    e = torch.maximum(torch.maximum(errs[0], errs[1]), errs[2])
    correct = (e <= TOL).float()
    conf = ro[:, 4].clamp(1e-4, 1 - 1e-4)
    lc = F.binary_cross_entropy(conf, correct, reduction="none") * (1 + 2 * conf.detach() * (1 - correct))
    loss = (ls * w).mean() + 0.5 * torch.where(reel, lc, zero).mean()
    if not per_sample:
        return loss
    hard_err = torch.maximum(torch.maximum(errs[0], errs[1]), 2 * errs[2]) / TOL
    return loss, hard_err


# ----------------------------------------------------------------- pool / hard examples
def _pool_paths(gi: int, n: int):
    return CACHE / f"pool_G{gi}_{n}_X.npy", CACHE / f"pool_G{gi}_{n}_Y.npy"


def pool_cache(gi: int, n: int, workers: int) -> tuple:
    """RAM copy of group gi's pool (n samples). Built once: levels reuse the old big cache
    if it still exists, themes are generated."""
    px, py = _pool_paths(gi, n)
    if px.exists() and py.exists():
        return np.load(px), np.load(py)
    CACHE.mkdir(parents=True, exist_ok=True)
    for ox in sorted(CACHE.glob(f"pool_G{gi}_*_X.npy")):   # pool size changed: reuse the old one
        oy = ox.with_name(ox.name.replace("_X.npy", "_Y.npy"))
        X0, Y0 = np.load(ox), np.load(oy)
        if len(Y0) >= n:
            X, Y = np.ascontiguousarray(X0[:n]), np.ascontiguousarray(Y0[:n])
            save_pool(gi, X, Y)
            ox.unlink(); oy.unlink()
            return X, Y
    old = CACHE / f"L{gi}_36000_X.npy"
    if old.exists():
        X0, Y0 = np.load(old, mmap_mode="r"), np.load(CACHE / f"L{gi}_36000_Y.npy")
        idx = np.sort(np.random.default_rng(gi).choice(len(Y0), n, replace=False))
        X, Y = np.ascontiguousarray(X0[idx]), np.ascontiguousarray(Y0[idx])
    else:
        X = np.zeros((n, IN_H, IN_W, 3), np.uint8)
        Y = np.zeros((n, 5), np.float32)
        jobs = [(gi, 7_000_000 + gi * 10_000 + k, 250) for k in range(n // 250)]
        with Pool(workers) as pool:
            for k, (xa, ya) in enumerate(pool.imap(_gen, jobs)):
                X[k * 250:(k + 1) * 250], Y[k * 250:(k + 1) * 250] = xa, ya
                if k % 4 == 0:
                    print(f"  G{gi}: {(k + 1) * 250}/{n}", flush=True)
    save_pool(gi, X, Y)
    return X, Y


def save_pool(gi: int, X: np.ndarray, Y: np.ndarray) -> None:
    px, py = _pool_paths(gi, len(Y))
    np.save(px.with_suffix(".tmp.npy"), X)
    px.with_suffix(".tmp.npy").replace(px)
    np.save(py, Y)


class Refresher:
    """CPU workers render new synthetic samples all the time and overwrite random 250-sample
    blocks of the RAM pool (current level/theme favoured, T0 kept fresh too)."""
    def __init__(self, SX, SY, groups, workers, current):
        import threading
        self.SX, self.SY, self.groups, self.workers, self.current = SX, SY, groups, workers, current
        self.done, self._stop = 0, threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)

    def _jobs(self):
        rng = np.random.default_rng(int(time.time()))
        k = 0
        while not self._stop.is_set():
            lv, th = self.current()
            r = rng.random()
            gi = (int(rng.choice(self.groups[-14:])) if r > 0.75 else
                  lv if r < 0.2 else synth.THEME_BASE + th if r < 0.35 else synth.MAKER_BASE + th if r < 0.5
                  else synth.MAKER_BASE if r < 0.7 else synth.THEME_BASE if r < 0.75
                  else int(rng.choice(self.groups)))
            k += 1
            yield (gi, 20_000_000 + int(rng.integers(1 << 30)), 250)

    def _run(self):
        rng = np.random.default_rng(7)
        self.pool = Pool(self.workers)
        try:
            for gi, xa, ya in self.pool.imap_unordered(_gen_g, self._jobs()):
                if self._stop.is_set():
                    break
                n = len(self.SY[gi])
                j = int(rng.integers(0, n // 250)) * 250
                self.SX[gi][j:j + 250], self.SY[gi][j:j + 250] = xa, ya
                self.done += 250
        except Exception:
            pass

    def start(self):
        self.th.start()

    def stop(self):
        self._stop.set()
        try:
            self.pool.terminate()
        except Exception:
            pass


class HardPool:
    """The frames with the largest recent error (synthetic pool slots and real frames)."""
    def __init__(self, cap: int):
        self.cap, self.d = cap, {}

    def add(self, ids, err):
        for (gi, i), e in zip(ids.tolist(), err.tolist()):
            if e > 0.5:
                self.d[(gi, i)] = e
            else:
                self.d.pop((gi, i), None)
        if len(self.d) > self.cap:
            keep = sorted(self.d.items(), key=lambda kv: -kv[1])[:self.cap]
            self.d = dict(keep)

    def draw(self, prng, n):
        if len(self.d) < 256 or n <= 0:
            return None
        keys = list(self.d)
        w = np.array([self.d[k] for k in keys], np.float64)
        sel = prng.choice(len(keys), n, p=w / w.sum())
        return [keys[i] for i in sel]

    def top(self, n):
        return sorted(self.d.items(), key=lambda kv: -kv[1])[:n]

    def stats(self):
        v = list(self.d.values())
        return {"size": len(v), "mean_err_tol": round(float(np.mean(v)), 2) if v else 0}


def write_hard_frames(net, hard, SX, SY, RX, RY, n: int = 8) -> None:
    """Hardest frames right now, with label (white) and prediction (orange), for the dashboard."""
    top = hard.top(64)
    if not top:
        return
    imgs, labs, meta = [], [], []
    for (gi, i), e in top:
        X, Y = (RX, RY) if gi == -1 else (SX[gi], SY[gi])
        if i >= len(Y):
            continue
        imgs.append(X[i]); labs.append(Y[i])
        meta.append({"src": "real" if gi == -1 else (f"twin:{synth.twin_rods()[gi - synth.TWIN_BASE][:10]}" if synth.TWIN_BASE <= gi < synth.TWIN_THEME
                                         else f"twinT{gi - synth.TWIN_THEME}" if gi >= synth.TWIN_THEME else
                                         f"M{gi - synth.MAKER_BASE}" if gi >= synth.MAKER_BASE else
                                         f"T{gi - synth.THEME_BASE}" if gi >= synth.THEME_BASE else f"L{gi}"),
                     "err_tol": round(e, 1)})
    pred = predict(net, np.stack(imgs), 64)
    for y, p_, m in zip(labs, pred, meta):   # error on the clean frame (the pool error was augmented)
        e = max(abs(p_[0] - y[0]), abs(p_[1] - y[1]), 2 * abs(p_[2] - y[2]) if y[3] > 0.5 else 0)
        m["err_tol"] = round(float(e) / TOL, 1)
    order = sorted(range(len(meta)), key=lambda i: -meta[i]["err_tol"])[:n]
    imgs, labs, pred, meta = [imgs[i] for i in order], [labs[i] for i in order], pred[order], [meta[i] for i in order]
    rows = []
    for im, y, p_, m in zip(imgs, labs, pred, meta):
        big = cv2.resize(im, (IN_W * 2, IN_H * 2), interpolation=cv2.INTER_NEAREST)
        for v, col in ((y[0], (255, 255, 255)), (y[1], (255, 255, 255)), (p_[0], (69, 122, 255)), (p_[1], (69, 122, 255))):
            xx = int(v * IN_W * 2)
            cv2.line(big, (xx, 0), (xx, IN_H * 2 - 1), col, 1)
        if y[3] > 0.5:
            cv2.circle(big, (int(y[2] * IN_W * 2), 6), 4, (255, 255, 255), 1)
        cv2.circle(big, (int(p_[2] * IN_W * 2), IN_H * 2 - 7), 4, (69, 122, 255), -1)
        m.update(label=[round(float(v), 3) for v in y[:3]], pred=[round(float(v), 3) for v in p_[:3]])
        rows.append(big)
    out = ROOT / "data" / "ai"
    cv2.imwrite(str(out / "hard_frames.png"), np.vstack(rows))
    (out / "hard_frames.json").write_text(json.dumps({"time": time.strftime("%H:%M:%S"), "frames": meta}))


# ----------------------------------------------------------------- eval
@torch.no_grad()
def predict(net, X: np.ndarray, bs: int = 256) -> np.ndarray:
    net.eval()
    dev = next(net.parameters()).device
    out = []
    for i in range(0, len(X), bs):
        lg, g = net(to_tensor(X[i:i + bs]).to(dev))
        o = readout(lg, g)
        reel = torch.sigmoid(g[:, 1:2])
        out.append(torch.cat([o, reel], 1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 6), np.float32)


def score(pred: np.ndarray, Y: np.ndarray, tol: float = TOL) -> dict:
    """pred: (N,6) bar_l bar_r fish vis conf reel; Y: (N,5)."""
    reel = Y[:, 4] > 0.5
    if not reel.any():
        return {"n": 0}
    p, y = pred[reel], Y[reel]
    vis = y[:, 3] > 0.5
    eb = np.maximum(np.abs(p[:, 0] - y[:, 0]), np.abs(p[:, 1] - y[:, 1]))
    ef = np.abs(p[:, 2] - y[:, 2])
    ok_bar = eb <= tol
    ok_fish = np.where(vis, (ef <= tol) & (p[:, 3] > 0.5), p[:, 3] <= 0.5)
    return {"n": int(reel.sum()), "within": round(float((ok_bar & ok_fish).mean()), 4),
            "bar_ok": round(float(ok_bar.mean()), 4), "fish_ok": round(float(ok_fish.mean()), 4),
            "fish_err": round(float(np.median(ef[vis])) if vis.any() else -1, 4),
            "bar_err": round(float(np.median(eb)), 4),
            "false_fish": round(float(((p[:, 3] > 0.5) & ~vis).mean()), 4)}


# ----------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m deepline.ai.train")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--per-level", type=int, default=36000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--steps", type=int, default=120, help="batches per epoch")
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--tag", default="A")
    ap.add_argument("--plateau-min", type=float, default=2.0,
                    help="also advance when a level stopped improving for 3 epochs at >= this accuracy")
    ap.add_argument("--real-max", type=float, default=0.4, help="max real share of a batch")
    ap.add_argument("--aug", type=float, default=1.0, help="augmentation strength")
    ap.add_argument("--init", default=None, help="warm start from this checkpoint")
    ap.add_argument("--fresh-level", type=int, default=0,
                    help="regenerate this level's synthetic cache with --fresh-seed (endless feed, same disk)")
    ap.add_argument("--fresh-seed", type=int, default=0)
    ap.add_argument("--extra-noreel", nargs="*", default=[],
                    help="rods whose NO-reel frames join training as negatives only (bar labels never used)")
    ap.add_argument("--hard", action="store_true", help="add the hard group (wide bars, tilted tracks)")
    ap.add_argument("--oversample", nargs="*", default=[], metavar="ROD:N",
                    help="repeat a rod's hand-labelled REEL frames N times in the real training set")
    ap.add_argument("--width", type=int, default=32, help="ReelNet channel width (32 = app model)")
    ap.add_argument("--fresh-n", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--val-every", type=float, default=150, help="validate every N seconds (one 'epoch')")
    ap.add_argument("--pool-gb", type=float, default=0, help="RAM for the synthetic pool (0 = 25 %% of RAM, max 6)")
    ap.add_argument("--vram-free", type=float, default=1.5, help="GB of VRAM to leave free")
    a = ap.parse_args(argv)
    global AUG
    AUG = a.aug
    torch.set_num_threads(a.threads)
    t_start = time.time()
    run = ROOT / "runs" / (time.strftime("%Y%m%d-%H%M%S") + "_" + a.tag)
    run.mkdir(parents=True, exist_ok=True)
    (ROOT / "checkpoints").mkdir(exist_ok=True)
    logf = open(run / "log.jsonl", "w", encoding="utf-8")

    def log(**k):
        k["min"] = round((time.time() - t_start) / 60, 2)
        logf.write(json.dumps(k) + "\n")
        logf.flush()
        print(json.dumps(k), flush=True)

    levels = sorted(synth.LEVELS)
    themes = [synth.THEME_BASE + t for t in synth.THEMES]
    makers = [synth.MAKER_BASE + t for t in synth.THEMES]
    twin_g = [synth.TWIN_BASE + i for i in range(len(synth.twin_rods()))]
    twin_t = [synth.TWIN_THEME + t for t in synth.THEMES if t > 0]
    groups = levels + themes + makers + twin_g + twin_t
    if a.hard:
        groups = groups + [synth.HARD_BASE]
    dev = torch.device("cuda" if a.device in ("auto", "cuda") and torch.cuda.is_available() else "cpu")
    # ---- streaming synthetic pool: <= pool_gb on disk AND in RAM, refreshed on the fly by
    # CPU workers while training; written back at the end so the rotation persists.
    total_ram = _total_ram_gb()
    per_sample = IN_H * IN_W * 3
    budget = a.pool_gb or 2.0
    n_g = int(budget * 1024 ** 3 / per_sample / len(groups)) // 250 * 250
    print("building synthetic pool ...", flush=True)
    SX, SY, VX, VY = {}, {}, {}, {}
    for gi in groups:
        SX[gi], SY[gi] = pool_cache(gi, n_g, a.workers)
    for gi in groups:
        VX[gi], VY[gi] = synth_cache(gi, 300, seed=100 + gi, tag="val")
    log(event="pool", per_group=n_g, groups=groups, gb=round(n_g * per_sample * len(groups) / 1024 ** 3, 2),
        ram_total_gb=round(total_ram, 1), device=str(dev))
    t_start = time.time()   # the time budget is for training, not for building caches
    sp = ds.split()
    # Real training mix: every training rod, minus its validation reels.
    RX, RY, _ = real_set(sp.get("train", []), noreel_every=4, part="train")
    for spec in a.oversample:
        rod, n = spec.split(":")
        OX, OY, om = real_set([rod], manual_only=True, part="train")
        keep = OY[:, 4] > 0.5
        if keep.any():
            RX = np.concatenate([RX] + [OX[keep]] * int(n))
            RY = np.concatenate([RY] + [OY[keep]] * int(n))
        log(event="oversample", rod=rod, frames=int(keep.sum()), times=int(n))
    held = set(sp.get("holdout", [])) | set(sp.get("train", []))
    neg = [r for r in a.extra_noreel if r not in held]      # hold-outs never, even as negatives
    if neg:
        NX, NY, nmeta = real_set(neg, noreel_every=4, part="all")
        keep = NY[:, 4] < 0.5                                # no-reel frames only
        RX, RY = np.concatenate([RX, NX[keep]]), np.concatenate([RY, NY[keep]])
        log(event="negatives", rods=neg, frames=int(keep.sum()))
    # Validation (checkpoint selection + curriculum): the held-back reels of the
    # training rods. The hold-out rods (split "holdout") are NOT loaded here at all.
    vrods = list(sp.get("val_reels", {}))
    HX, HY, hmeta = real_set(vrods, part="val")
    hman = np.array([m[3] == "manual" for m in hmeta], bool)
    if hman.any():   # validation reels with hand labels: score only those frames (auto labels there are wrong ~15 %)
        HX, HY = HX[hman], HY[hman]
    log(event="data", synth_per_group=n_g, real_train=len(RX), val=len(HX),
        val_reels=sp.get("val_reels"), holdout_untouched=sp.get("holdout"))

    net = ReelNet(a.width)
    if a.init and Path(a.init).exists():
        net.load_state_dict(torch.load(a.init, map_location="cpu")["state"])
        log(event="warm_start", init=a.init)
    net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    g = torch.Generator(device=dev).manual_seed(0)
    rng = np.random.default_rng(0)
    amp = dev.type == "cuda"

    # ---- batch size: normal vs Full blast (re-read live; shrinks if Full blast turns off)
    max_bs = _max_batch(net, dev, a.vram_free) if amp else a.batch
    log(event="batch_probe", max_batch=max_bs)

    def batch_size():
        if not amp:
            return a.batch
        return max_bs if _fullblast() else min(256, max_bs)

    state = {"level": 1, "theme": 1, "real_share": 0.0, "bs": batch_size()}
    import queue
    import threading
    q: queue.Queue = queue.Queue(maxsize=6)
    stop_ev = threading.Event()

    hard = HardPool(4096)

    def pick(prng, gi, n):
        i = prng.integers(0, len(SY[gi]), n)
        return SX[gi][i], SY[gi][i], np.stack([np.full(n, gi), i], 1)

    def producer():
        # CPU side only gathers uint8 rows from RAM; all augmentation happens on the GPU.
        # Batch: real share | 30 % T0 (always) | 15 % hard pool | rest = current level + current theme
        prng = np.random.default_rng(1)
        while not stop_ev.is_set():
            bs, level, theme, share = state["bs"], state["level"], state["theme"], state["real_share"]
            n_real = int(bs * share)
            n_t0 = int(bs * 0.30)
            hx = hard.draw(prng, int(bs * 0.15))
            n_hard = 0 if hx is None else len(hx)
            rest = bs - n_real - n_t0 - n_hard
            n_tw = int(rest * 0.35) if twin_g else 0
            rest -= n_tw
            n_th = rest // 2 if theme > 0 else 0
            n_lv = rest - n_th
            n_t0m = n_t0 // 2      # T0 half from the old white-bar skin, half from the Flimsy auto-maker
            parts = [pick(prng, synth.THEME_BASE, n_t0 - n_t0m), pick(prng, synth.MAKER_BASE, n_t0m)]
            n_old = int(n_lv * 0.2) if level > 1 else 0
            parts.append(pick(prng, level, n_lv - n_old))
            if n_old:
                for l_, c in zip(*np.unique(prng.integers(1, level, n_old), return_counts=True)):
                    parts.append(pick(prng, int(l_), int(c)))
            if n_th:
                ths = np.where(prng.random(n_th) < 0.7, theme, prng.integers(1, theme + 1, n_th))
                base = np.where(prng.random(n_th) < 0.5, synth.THEME_BASE, synth.MAKER_BASE) + ths
                for g_, c in zip(*np.unique(base, return_counts=True)):
                    parts.append(pick(prng, int(g_), int(c)))
            if n_tw:   # twins: 70 % plain per rod, 30 % themed (up to the current theme)
                n_tt = int(n_tw * 0.3) if theme > 0 else 0
                tg = prng.choice(twin_g, n_tw - n_tt)
                if n_tt:
                    tg = np.concatenate([tg, synth.TWIN_THEME + prng.integers(1, theme + 1, n_tt)])
                for g_, c in zip(*np.unique(tg, return_counts=True)):
                    parts.append(pick(prng, int(g_), int(c)))
            if n_real:
                j = prng.integers(0, len(RX), n_real)
                parts.append((RX[j], RY[j], np.stack([np.full(n_real, -1), j], 1)))
            if n_hard:
                for gi_, ii in hx:
                    src = (RX, RY) if gi_ == -1 else (SX[gi_], SY[gi_])
                    parts.append((src[0][ii:ii + 1], src[1][ii:ii + 1], np.array([[gi_, ii]])))
            xb = torch.from_numpy(np.concatenate([q_[0] for q_ in parts]))
            yb = torch.from_numpy(np.concatenate([q_[1] for q_ in parts]))
            ids = np.concatenate([q_[2] for q_ in parts])
            if amp:
                xb, yb = xb.pin_memory(), yb.pin_memory()
            while not stop_ev.is_set():
                try:
                    q.put((xb, yb, ids), timeout=0.5)
                    break
                except queue.Full:
                    pass

    feeder = Refresher(SX, SY, groups, a.workers, lambda: (state["level"], state["theme"]))
    feeder.start()
    th = threading.Thread(target=producer, daemon=True)
    th.start()

    level, best, best_ep, ep = 1, -1.0, 0, 0
    peak: dict[int, float] = {}
    since: dict[int, int] = {}
    while True:
        ep += 1
        net.train()
        real_share = min(a.real_max, 0.1 + 0.03 * ep) if len(RX) else 0.0
        state.update(level=level, real_share=real_share, bs=batch_size())
        if amp:
            torch.cuda.reset_peak_memory_stats()
        tl, steps, imgs, wait = 0.0, 0, 0, 0.0
        t0 = time.time()
        while time.time() - t0 < a.val_every:
            tw = time.time()
            xb, yb, ids = q.get()
            wait += time.time() - tw
            x = xb.to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
            y = yb.to(dev, non_blocking=True)
            x, y, out = augment(x, y, g)
            with torch.autocast(dev.type, torch.bfloat16, enabled=amp):
                lg, gl = net(x)
            loss, err = loss_fn(lg.float(), gl.float(), y, out, per_sample=True)
            if steps % 4 == 0:
                hard.add(ids, err.detach().float().cpu().numpy())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            steps += 1
            imgs += len(y)
            if steps % 20 == 0:
                tl += float(loss.detach()) * 20
                for pg in opt.param_groups:
                    pg["lr"] = 2e-3 * (0.5 + 0.5 * math.cos(min(1.0, (time.time() - t_start) / (a.minutes * 60)) * math.pi)) + 5e-5
        if amp:
            torch.cuda.synchronize()
        dt = time.time() - t0
        perf = {"imgs_per_min": round(imgs / dt * 60), "batch": state["bs"], "steps": steps,
                "data_wait": round(wait / dt, 3), "min_per_7680": round(7680 / (imgs / dt * 60), 3),
                "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2) if amp else 0}
        state["bs"] = batch_size()
        if amp and state["bs"] < perf["batch"]:
            torch.cuda.empty_cache()
        sv_all = {gi: score(predict(net, VX[gi], 1024), VY[gi])["within"] for gi in groups}
        sv = {lv: sv_all[lv] for lv in levels}
        st = {f"T{gi - synth.THEME_BASE}": sv_all[gi] for gi in themes}
        st.update({f"M{gi - synth.MAKER_BASE}": sv_all[gi] for gi in makers})
        st.update({f"twin:{synth.twin_rods()[gi - synth.TWIN_BASE]}": sv_all[gi] for gi in twin_g})
        st.update({f"twinT{gi - synth.TWIN_THEME}": sv_all[gi] for gi in twin_t})
        hs = score(predict(net, HX, 1024), HY) if len(HX) else {"within": 0}
        rs = score(predict(net, RX[::10], 1024), RY[::10]) if len(RX) else {}
        log(event="epoch", ep=ep, level=level, loss=round(tl / max(1, steps // 20 * 20), 4), real_share=real_share,
            synth=sv, themes=st, theme=state["theme"], val=hs, train_real=rs, perf=perf,
            refreshed=feeder.done, hard=hard.stats())
        write_hard_frames(net, hard, SX, SY, RX, RY)
        # curriculum
        if sv[level] > peak.get(level, 0) + 0.005:
            since[level] = 0
        else:
            since[level] = since.get(level, 0) + 1
        peak[level] = max(peak.get(level, 0), sv[level])
        plateau = since[level] >= 3 and sv[level] >= a.plateau_min
        back = [lv for lv in range(1, level) if sv[lv] < peak.get(lv, 0) - 0.10]
        if back:
            level = max(1, level - 1)
            log(event="step_back", to=level, dropped=back)
        elif (sv[level] >= 0.95 or plateau) and level < max(levels):
            level += 1
            best_ep = max(best_ep, ep)   # give the new level time before early stop
            log(event="advance", to=level, why="95%" if sv[level - 1] >= 0.95 else "plateau")
        h = hs.get("within", 0)
        # theme curriculum: advance when the current theme is learned AND real validation holds steady
        th = state["theme"]
        if th < max(synth.THEMES) and min(st[f"T{th}"], st[f"M{th}"]) >= 0.85 and h >= best - 0.01:
            state["theme"] = th + 1
            log(event="theme_advance", to=th + 1, real_val=h, best=best)
        if h > best:
            best, best_ep = h, ep
            torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "ep": ep, "val": hs,
                        "args": vars(a), "synth": sv, "level": level},
                       ROOT / "checkpoints" / f"best_{a.tag}.pt")
        if ep - best_ep >= a.patience or time.time() - t_start > a.minutes * 60 or STOP_FILE.exists():
            break
    stop_ev.set()
    feeder.stop()
    for gi in groups:
        save_pool(gi, SX[gi], SY[gi])
    net.cpu()
    ck = torch.load(ROOT / "checkpoints" / f"best_{a.tag}.pt")
    net.load_state_dict(ck["state"])
    export(net, ROOT / "models" / f"reelnet_{a.tag}.onnx")
    log(event="done", best_ep=ck["ep"], val=ck["val"], synth=ck["synth"])
    logf.close()
    return 0


STOP_FILE = ROOT / "data" / "rl" / "STOP_ALL"


def _total_ram_gb() -> float:
    import ctypes
    from ctypes import wintypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                    ("a", ctypes.c_uint64), ("b", ctypes.c_uint64), ("c", ctypes.c_uint64),
                    ("d", ctypes.c_uint64), ("e", ctypes.c_uint64)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullTotalPhys / 1024 ** 3


def _fullblast() -> bool:
    try:
        return bool(json.loads((ROOT / "data" / "rl" / "fullblast.json").read_text()).get("on"))
    except Exception:
        return False


def _max_batch(net, dev, leave_gb: float, cap: int = 1024) -> int:
    """Largest batch whose training step fits with leave_gb of VRAM still free (other apps included)."""
    free, _ = torch.cuda.mem_get_info(dev)
    opt = torch.optim.SGD(net.parameters(), lr=0)
    best = 64
    for bs in (128, 256, 384, 512, 768, 1024):
        if bs > cap:
            break
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        try:
            x = torch.rand(bs, 3, IN_H, IN_W, device=dev)
            with torch.autocast("cuda", torch.bfloat16):
                lg, g = net(x)
            (lg.float().mean() + g.float().mean()).backward()
            opt.zero_grad(set_to_none=True)
            need = torch.cuda.max_memory_allocated() - base
        except torch.OutOfMemoryError:
            break
        finally:
            x = lg = g = None
        if need * 1.15 > free - leave_gb * 1024 ** 3:
            break
        best = bs
    torch.cuda.empty_cache()
    return best


def export(net, path: Path | None = None) -> Path:
    path = path or ROOT / "models" / "reelnet.onnx"
    path.parent.mkdir(exist_ok=True)
    net.eval()
    m = Exported(net)
    dummy = torch.zeros(1, 3, IN_H, IN_W)
    torch.onnx.export(m, dummy, str(path), input_names=["strip"], output_names=["out"],
                      dynamic_axes={"strip": {0: "n"}, "out": {0: "n"}}, opset_version=17, dynamo=False)
    return path


if __name__ == "__main__":
    import sys
    sys.exit(main())
