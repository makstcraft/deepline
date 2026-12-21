"""Rod twins: generated frames that look like one real rod, with exact labels.

    python -m deepline.ai.twins extract [rod ...]   # cut pieces from real frames (loop036 + checks)
    python -m deepline.ai.twins sheets  [rod ...]   # asset sheet + real-vs-twin sheet per rod
    python -m deepline.ai.twins realism [rod ...]   # real-vs-twin classifier, tune each twin

Never twinned: Blade_of_Glop (hold-out) and Nates_Blade (kept unseen).

Pieces per rod, in deepline/ai/assets/<rod>/ (found with the vision model; only confident
frames whose bar width matches the rod's usual width, so catch-text frames drop out):
    plates/*.png   clean track + decorations + background (masked median of each clip: bar and
                   fish columns left out), so the track texture and frame come from the real rod
    bg/*.png       no-reel backgrounds (variety)
    bar_lit.png    the bar as drawn when the fish is inside (whole crop: caps, arrows, icons,
                   gradients); bar_dim.png when the fish is outside, if the rod dims it
    fish.png       fish marker + icon, RGBA (difference against plate / bar)
    progress/*.png progress-bar crops
    meta.json      rows, bar width, dim factor, realism parameters
compose(): plate, bar stretched to any width (caps kept, middle resampled), dimming rule, fish,
catch text, scale/blur/JPEG, colour/noise matching from the realism test, themes T0-T4 on top.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from . import dataset as ds

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parent / "assets"
MODEL = ROOT / "models" / "candidates" / "reelnet_loop036.onnx"
NEVER = {"Blade_of_Glop", "Nates_Blade"}
HOLE_MAX = 0.45
W, H = 696, 98
CATCH = ["You just caught a Salmon at 6.4kg!", "Your hook still has the Larva on it...", "+75% Progress Speed",
         "You just caught a Largemouth Bass at 2.9kg! (9.35%)", "Mutation: Shiny", "A Red Snapper!",
         "Your hook still has the Luminous Larva on it..."]


def twin_rods() -> list[str]:
    return [r for r in ds.rods() if r not in NEVER and (ASSETS / r / "meta.json").exists()]


# ------------------------------------------------------------------ detection
def detect(rod: str, step: int = 2, conf: float = 0.85):
    """Confident model readings on the rod's frames, filtered to the rod's usual bar width."""
    from .fusion import OnnxModel
    m = OnnxModel(MODEL, threads=4)
    hits = []
    for c in ds.clips(rod):
        for i in range(0, c.n, step):
            f = c.frame(i)
            if f is None or f.shape[1] != W:
                if f is None:
                    continue
                f = cv2.resize(f, (W, H))
            o = m(f)
            if o[4] >= conf:
                hits.append((c.path.name, i, float(o[0]), float(o[1]), float(o[2]), float(o[3])))
    if not hits:
        return []
    w = np.array([h[3] - h[2] for h in hits])
    med = float(np.median(w))
    return [h for h, ww in zip(hits, w) if abs(ww - med) <= 0.03], med


def _frame(rod, clip, i):
    f = cv2.imread(str(ds.REAL / rod / clip / f"r_{i:05d}.jpg"))
    return None if f is None else (f if f.shape[1] == W else cv2.resize(f, (W, H)))


# ------------------------------------------------------------------ extraction
def extract(rod: str) -> dict:
    if rod in NEVER:
        raise ValueError(f"{rod} is never twinned")
    out = ASSETS / rod
    for sub in ("plates", "bg", "progress"):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for p in (out / sub).glob("*.png"):
            p.unlink()
    r = detect(rod)
    if not r or len(r[0]) < 20:
        raise RuntimeError(f"{rod}: too few confident frames")
    hits, bw = r
    meta = {"rod": rod, "W": W, "H": H, "bar_w": bw, "frames": len(hits)}
    # ---- plates: masked median per clip
    plates = {}
    for clip in sorted({h[0] for h in hits}):
        hs = [h for h in hits if h[0] == clip][::2][:300]
        if len(hs) < 8:
            continue
        st = np.full((len(hs), H, W, 3), np.nan, np.float32)
        for n, (_, i, bl, br, fi, vis) in enumerate(hs):
            f = _frame(rod, clip, i).astype(np.float32)
            m = np.ones(W, bool)
            m[max(0, int(bl * W) - 6):int(br * W) + 6] = False
            if vis > 0.5:
                m[max(0, int(fi * W) - 45):int(fi * W) + 45] = False
            st[n][:, m] = f[:, m]
        with np.errstate(all="ignore"):
            pl = np.nanmedian(st, 0)
        holes = np.isnan(pl[..., 0])
        if holes.mean() > HOLE_MAX:
            continue
        if holes.any():   # columns the bar never left: inpaint from the track/background around them
            base = np.where(np.isnan(pl), 0, pl).clip(0, 255).astype(np.uint8)
            pl = cv2.inpaint(base, holes.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA).astype(np.float32)
        plates[clip] = pl
        cv2.imwrite(str(out / "plates" / f"{clip}.png"), pl.clip(0, 255).astype(np.uint8))
    if not plates:
        raise RuntimeError(f"{rod}: no clean plate")
    # ---- bar rows: where the bar differs from the plate (median over frames)
    diffs, lit, dim = [], [], []
    for clip, i, bl, br, fi, vis in hits[::3][:400]:
        if clip not in plates:
            continue
        f = _frame(rod, clip, i).astype(np.float32)
        a, b = int(bl * W) + 4, int(br * W) - 4
        if b - a < 10:
            continue
        d = np.abs(f[:, a:b] - plates[clip][:, a:b]).mean(axis=(1, 2))
        diffs.append(d)
    prof = np.median(np.stack(diffs), 0)
    rows = np.where(prof > max(12, prof.max() * 0.35))[0]
    y0, y1 = int(rows.min()), int(rows.max()) + 1
    meta["bar_rows"] = [y0, y1]
    # ---- bar crops: lit (fish inside, away from the caps) and dim (fish outside)
    for clip, i, bl, br, fi, vis in hits:
        if clip not in plates:
            continue
        a, b = int(round(bl * W)), int(round(br * W))
        if a < 2 or b > W - 2:
            continue
        fx = int(fi * W)
        inside = vis > 0.5 and a <= fx <= b
        f = _frame(rod, clip, i)
        crop = f[y0:y1, a:b].astype(np.float32)
        if inside:
            # remove the fish line: replace its columns by the mirrored columns of the bar
            c0, c1 = max(0, fx - a - 6), min(b - a, fx - a + 7)
            if c0 <= 1 or c1 >= b - a - 1:
                continue
            mid = (b - a) / 2
            src = np.clip((2 * mid - np.arange(c0, c1)).astype(int), 0, b - a - 1)
            if np.any((src >= c0) & (src < c1)):
                continue
            crop[:, c0:c1] = crop[:, src]
            lit.append(cv2.resize(crop, (int(round(bw * W)), y1 - y0)))
        elif vis > 0.5:
            dim.append(cv2.resize(crop, (int(round(bw * W)), y1 - y0)))
        if len(lit) >= 120 and len(dim) >= 40:
            break
    if not lit:
        raise RuntimeError(f"{rod}: no lit bar crop")
    bar_lit = np.median(np.stack(lit), 0)
    cv2.imwrite(str(out / "bar_lit.png"), bar_lit.astype(np.uint8))
    (out / "bars").mkdir(exist_ok=True)
    for p in (out / "bars").glob("*.png"):
        p.unlink()
    for n, j in enumerate(np.linspace(0, len(lit) - 1, min(16, len(lit))).astype(int)):
        cv2.imwrite(str(out / "bars" / f"lit_{n:02d}.png"), lit[j].clip(0, 255).astype(np.uint8))
    for n, j in enumerate(np.linspace(0, len(dim) - 1, min(8, len(dim))).astype(int) if dim else []):
        cv2.imwrite(str(out / "bars" / f"dim_{n:02d}.png"), dim[j].clip(0, 255).astype(np.uint8))
    meta["dim_frames"] = len(dim)
    if len(dim) >= 3:
        bar_dim = np.median(np.stack(dim), 0)
        cv2.imwrite(str(out / "bar_dim.png"), bar_dim.astype(np.uint8))
        meta["dims"] = bool(bar_dim.mean() < bar_lit.mean() * 0.85)
    else:
        meta["dims"] = False
    # ---- fish sprite: crop around the fish; background = plate outside the bar rows, bar inside
    sp, al = [], []
    for clip, i, bl, br, fi, vis in hits[::2]:
        if vis < 0.5 or clip not in plates:
            continue
        fx = int(fi * W)
        if fx < 40 or fx > W - 40:
            continue
        f = _frame(rod, clip, i).astype(np.float32)
        bg = plates[clip][:, fx - 40:fx + 40].copy()
        a, b = int(bl * W), int(br * W)
        if a <= fx <= b:   # inside the bar: background in the bar rows = the bar's own colour at those rows
            cols = [c for c in range(max(a + 3, fx - 30), min(b - 3, fx + 30)) if abs(c - fx) > 10]
            if len(cols) < 6:
                continue
            bg[y0:y1] = np.median(f[y0:y1, cols], axis=1, keepdims=True)
        crop = f[:, fx - 40:fx + 40]
        d = np.abs(crop - bg).max(axis=2)
        sp.append(crop)
        al.append(d)
        if len(sp) >= 150:
            break
    a = np.clip((np.median(np.stack(al), 0) - 14) / 40, 0, 1)
    rgb = np.median(np.stack(sp), 0)
    cv2.imwrite(str(out / "fish.png"), np.dstack([rgb, a * 255]).clip(0, 255).astype(np.uint8))
    # ---- no-reel backgrounds and progress bars
    L = ds.load_labels(rod)
    nr = [k for k, rr in L.items() if rr.get("status") == "noreel"]
    for n, k in enumerate(nr[::max(1, len(nr) // 20)][:20]):
        f = _frame(rod, *k)
        if f is not None:
            cv2.imwrite(str(out / "bg" / f"bg_{n:02d}.png"), f)
    for n, (clip, i, *_r) in enumerate(hits[::max(1, len(hits) // 6)][:6]):
        p = ds.REAL / rod / clip / f"p_{i:05d}.jpg"
        if p.exists():
            cv2.imwrite(str(out / "progress" / f"p_{n:02d}.png"), cv2.imread(str(p)))
    meta["bases"] = [[h[0], h[1], round(h[2], 4), round(h[3], 4), round(h[4], 4), round(h[5], 3)]
                     for h in hits[::max(1, len(hits) // 300)][:300] if h[0] in plates]
    old = json.loads((out / "meta.json").read_text()) if (out / "meta.json").exists() else {}
    meta["realism"] = old.get("realism", {"gain": [1, 1, 1], "bias": [0, 0, 0], "blur": 0.0, "noise": 0.0, "jpeg": 80})
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


# ------------------------------------------------------------------ composing
_A: dict = {}


def assets(rod: str) -> dict:
    if rod not in _A:
        d = ASSETS / rod
        meta = json.loads((d / "meta.json").read_text())
        rd = lambda p: cv2.imread(str(p)).astype(np.float32)  # noqa: E731
        _A[rod] = dict(meta=meta, plates=[rd(p) for p in sorted((d / "plates").glob("*.png"))],
                       plate_by={p.stem: rd(p) for p in sorted((d / "plates").glob("*.png"))},
                       bgs=[rd(p) for p in sorted((d / "bg").glob("*.png"))],
                       lit=rd(d / "bar_lit.png"),
                       lits=[rd(p) for p in sorted((d / "bars").glob("lit_*.png"))],
                       dims=[rd(p) for p in sorted((d / "bars").glob("dim_*.png"))],
                       dim=rd(d / "bar_dim.png") if (d / "bar_dim.png").exists() else None,
                       fish=cv2.imread(str(d / "fish.png"), cv2.IMREAD_UNCHANGED).astype(np.float32))
    return _A[rod]


def stretch_bar(bar: np.ndarray, w: int) -> np.ndarray:
    """Keep the end caps (arrows, rounded ends), resample the middle to the new width."""
    h, w0 = bar.shape[:2]
    cap = max(2, min(int(w0 * 0.22), 34, w // 2 - 1))
    if w <= 2 * cap + 1:
        return cv2.resize(bar, (max(2, w), h), interpolation=cv2.INTER_AREA)
    mid = cv2.resize(bar[:, cap:w0 - cap], (w - 2 * cap, h), interpolation=cv2.INTER_LINEAR)
    return np.concatenate([bar[:, :cap], mid, bar[:, w0 - cap:]], axis=1)


def compose(rng, rod: str, theme: int = 0, realism: dict | None = None, width: float | None = None,
            text_p: float = 0.2):
    A = assets(rod)
    meta = A["meta"]
    R = realism or meta.get("realism", {})
    from .flimsy import _theme, _recolor
    th = _theme(rng, theme)
    plate = None
    if meta.get("bases") and rng.random() < 0.8:
        # a real frame of this rod with its own bar and fish erased (filled from the clip's plate)
        clip, i, bl0, br0, f0, v0 = meta["bases"][int(rng.integers(len(meta["bases"])))]
        f = _frame(rod, clip, int(i))
        if f is not None and clip in A["plate_by"]:
            plate = f.astype(np.float32)
            pl = A["plate_by"][clip]
            m = np.zeros(W, bool)
            m[max(0, int(bl0 * W) - 6):int(br0 * W) + 6] = True
            if v0 > 0.5:
                m[max(0, int(f0 * W) - 45):int(f0 * W) + 45] = True
            noise = rng.normal(0, 2.0, (H, int(m.sum()), 3)).astype(np.float32)
            plate[:, m] = pl[:, m] + noise
    if plate is None:
        plate = A["plates"][int(rng.integers(len(A["plates"])))].copy()
    if A["bgs"] and rng.random() < 0.15:   # another moment's background above/below the track
        bg = A["bgs"][int(rng.integers(len(A["bgs"])))]
        y0, y1 = meta["bar_rows"]
        m = np.zeros((H, 1, 1), np.float32)
        m[:max(0, y0 - 14)] = 1
        m[min(H, y1 + 14):] = 1
        plate = plate * (1 - m) + bg * m
    img = plate * rng.uniform(0.85, 1.12)
    if th is not None:
        y0, y1 = meta["bar_rows"]
        img[y0:y1] = _recolor(img[y0:y1], th, "track", rng) * 0.6 + img[y0:y1] * 0.4
    # bar: width uniform 10-80 %, centre off-centre-heavy
    bw = (width * rng.uniform(0.98, 1.02) if width else rng.uniform(0.10, 0.80)) * W
    cx = bw / 2 + rng.beta(0.6, 0.6) * (W - bw)
    bl, br = cx - bw / 2, cx + bw / 2
    if rng.random() < 0.04:
        fish = None
    elif rng.random() < 0.55:
        fish = rng.uniform(bl + 3, br - 3)
    else:
        fish = 4 + rng.beta(0.7, 0.7) * (W - 8)
    outside = fish is not None and not (bl <= fish <= br)
    if outside and meta.get("dims") and A["dims"]:
        src = A["dims"][int(rng.integers(len(A["dims"])))]
    elif outside and A["dim"] is not None and meta.get("dims"):
        src = A["dim"]
    else:
        src = A["lits"][int(rng.integers(len(A["lits"])))] if A["lits"] else A["lit"]
    ibl, ibr = int(round(bl)), int(round(br))
    bar = stretch_bar(src, ibr - ibl)
    if outside and meta.get("dims") and A["dim"] is None:
        bar = bar * 0.4
    bar = _recolor(bar, th, "bar", rng)
    y0, y1 = meta["bar_rows"]
    xa, xb = max(0, ibl), min(W, ibr)
    img[y0:y1, xa:xb] = bar[:, xa - ibl:xb - ibl]
    if th is not None and th["glow"] is not None:
        g = np.zeros_like(img)
        cv2.rectangle(g, (xa, y0), (xb - 1, y1 - 1), th["glow"].tolist(), 2)
        img += cv2.GaussianBlur(g, (0, 0), 3) * 1.5
    if fish is not None:
        fs = A["fish"]
        rgb = _recolor(fs[..., :3], th, "fish", rng) if th is not None and rng.random() < 0.7 else fs[..., :3]
        a = fs[..., 3:] / 255
        fx = int(round(fish))
        sa = fx - 40
        ca, cb = max(0, sa), min(W, fx + 40)
        img[:, ca:cb] = img[:, ca:cb] * (1 - a[:, ca - sa:cb - sa]) + rgb[:, ca - sa:cb - sa] * a[:, ca - sa:cb - sa]
    if rng.random() < text_p:
        tmp = img.clip(0, 255).astype(np.uint8)
        txt = str(rng.choice(CATCH))
        org = (int(rng.integers(0, W // 2)), int(rng.integers(10, H - 4)))
        sc = float(rng.uniform(0.4, 0.7))
        cv2.putText(tmp, txt, org, cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(tmp, txt, org, cv2.FONT_HERSHEY_SIMPLEX, sc, rng.uniform(150, 255, 3).tolist(), 1, cv2.LINE_AA)
        img = tmp.astype(np.float32)
    # realism matching (tuned per rod by the real-vs-twin test)
    img = img * np.float32(R.get("gain", [1, 1, 1])) + np.float32(R.get("bias", [0, 0, 0]))
    if R.get("noise", 0) > 0:
        img += rng.normal(0, R["noise"], img.shape).astype(np.float32)
    out = img.clip(0, 255).astype(np.uint8)
    if R.get("blur", 0) > 0.05:
        out = cv2.GaussianBlur(out, (0, 0), R["blur"])
    if rng.random() < 0.35:
        f = rng.uniform(0.5, 0.9)
        out = cv2.resize(cv2.resize(out, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (W, H))
    q = int(np.clip(R.get("jpeg", 80) + rng.integers(-12, 12), 30, 98))
    out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)
    return out, {"bar_l": bl / W, "bar_r": br / W, "fish": None if fish is None else fish / W,
                 "fish_vis": fish is not None, "progress": float(rng.uniform(0, 1)), "level": 0}


# ------------------------------------------------------------------ realism test
def _real_frames(rod, n=600):
    import random
    hits, _ = detect(rod, step=3)
    random.Random(0).shuffle(hits)
    return [_frame(rod, h[0], h[1]) for h in hits[:n]]


def realism(rod: str, rounds: int = 4, n: int = 600) -> dict:
    """Tiny real-vs-twin classifier. Above 65 % accuracy: match colour, blur, noise, JPEG
    of the twin to the real frames and try again."""
    import torch
    import torch.nn as nn
    from .train import prep
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real = [prep(f) for f in _real_frames(rod, n)]
    meta_p = ASSETS / rod / "meta.json"
    meta = json.loads(meta_p.read_text())
    R = {"gain": [1, 1, 1], "bias": [0, 0, 0], "blur": 0.0, "noise": 0.0, "jpeg": 85}
    hist = []
    for rnd in range(rounds):
        rng = np.random.default_rng(rnd)
        twin_full = [compose(rng, rod, 0, R, width=meta["bar_w"], text_p=0.05)[0] for _ in range(len(real))]
        twin = [prep(f) for f in twin_full]
        X = np.stack(real + twin).astype(np.float32) / 255
        Y = np.array([1] * len(real) + [0] * len(twin), np.float32)
        idx = np.random.default_rng(1).permutation(len(Y))
        X, Y = X[idx], Y[idx]
        k = int(len(Y) * 0.7)
        xt = torch.from_numpy(X).permute(0, 3, 1, 2).to(dev)
        yt = torch.from_numpy(Y).to(dev)
        torch.manual_seed(0)
        net = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(),
                            nn.Conv2d(32, 32, 3, 2, 1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                            nn.Linear(32, 1)).to(dev)
        opt = torch.optim.Adam(net.parameters(), 2e-3)
        for ep in range(25):
            for b in range(0, k, 64):
                loss = nn.functional.binary_cross_entropy_with_logits(net(xt[b:min(k, b + 64)]).squeeze(1), yt[b:min(k, b + 64)])
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            acc = float(((net(xt[k:]).squeeze(1) > 0).float() == yt[k:]).float().mean())
        hist.append({"round": rnd, "acc": round(acc, 3), "params": json.loads(json.dumps(R))})
        if len(real) < 150:
            hist[-1]["note"] = "too few real frames for a reliable test"
            break
        print(f"  {rod} round {rnd}: real-vs-twin accuracy {acc:.3f}", flush=True)
        if acc <= 0.65:
            break
        # match statistics of the full-size frames
        rf = np.stack([f.astype(np.float32) for f in _real_frames(rod, 120)])
        tf = np.stack([f.astype(np.float32) for f in twin_full[:120]])
        g = np.float32(R.get("gain", [1, 1, 1]))
        b0 = np.float32(R.get("bias", [0, 0, 0]))
        rs, ts = rf.std(axis=(0, 1, 2)), tf.std(axis=(0, 1, 2))
        rm, tm = rf.mean(axis=(0, 1, 2)), tf.mean(axis=(0, 1, 2))
        gn = np.clip(g * rs / np.maximum(ts, 1), 0.6, 1.6)
        R["gain"] = gn.round(3).tolist()
        R["bias"] = np.clip(b0 + (rm - tm * (gn / g)), -60, 60).round(1).tolist()
        lap = lambda a: float(np.mean([cv2.Laplacian(x.astype(np.uint8), cv2.CV_32F).var() for x in a]))  # noqa: E731
        lr, lt = lap(rf), lap(tf)
        if lt > lr * 1.15:
            R["blur"] = round(min(1.6, R.get("blur", 0) + 0.3), 2)
            R["jpeg"] = max(45, R.get("jpeg", 80) - 8)
        elif lt < lr * 0.85:
            R["blur"] = round(max(0.0, R.get("blur", 0) - 0.3), 2)
            R["noise"] = round(min(8.0, R.get("noise", 0) + 1.5), 2)
        else:
            R["noise"] = round(min(8.0, R.get("noise", 0) + 1.0), 2)
        _A.pop(rod, None)
    best = min(hist, key=lambda h: h["acc"])
    meta["realism"] = best["params"]
    meta["realism_test"] = hist
    meta_p.write_text(json.dumps(meta, indent=1))
    _A.pop(rod, None)
    return {"rod": rod, "accuracy": best["acc"], "rounds": len(hist), "history": [h["acc"] for h in hist],
            "n_real": len(real)}


# ------------------------------------------------------------------ sheets
def sheets(rod: str) -> None:
    from .synth import annotate_label
    out = ROOT / "docs" / "ai-eval" / "twins"
    out.mkdir(parents=True, exist_ok=True)
    A = assets(rod)
    lit = cv2.resize(A["lit"].astype(np.uint8), (240, 60), interpolation=cv2.INTER_NEAREST)
    dim = cv2.resize(A["dim"].astype(np.uint8), (240, 60), interpolation=cv2.INTER_NEAREST) if A["dim"] is not None else np.zeros_like(lit)
    f = A["fish"]
    fa = (f[..., :3] * (f[..., 3:] / 255) + 40 * (1 - f[..., 3:] / 255)).astype(np.uint8)
    fa = cv2.resize(fa, (60, 74), interpolation=cv2.INTER_NEAREST)
    top = np.zeros((74, W, 3), np.uint8)
    top[:60, :240], top[:60, 250:490], top[:, 500:560] = lit, dim, fa
    cv2.putText(top, "bar lit", (2, 72), 0, 0.35, (0, 255, 255), 1)
    cv2.putText(top, "bar dim" + ("" if A["dim"] is not None else " (none)"), (252, 72), 0, 0.35, (0, 255, 255), 1)
    rows = [top] + [p.astype(np.uint8) for p in A["plates"][:2]] + [b.astype(np.uint8) for b in A["bgs"][:1]]
    cv2.imwrite(str(out / f"{rod}_assets.png"), np.vstack(rows))
    real = _real_frames(rod, 5)
    rng = np.random.default_rng(3)
    tw = [annotate_label(*compose(rng, rod, 0, width=A["meta"]["bar_w"], text_p=0.05)) for _ in range(5)]
    sheet = np.vstack([np.hstack([a, np.full((H, 6, 3), 255, np.uint8), b]) for a, b in zip(real, tw)])
    cv2.putText(sheet, f"REAL {rod}", (4, 12), 0, 0.45, (0, 255, 255), 1)
    cv2.putText(sheet, "TWIN (labels drawn)", (W + 10, 12), 0, 0.45, (0, 255, 255), 1)
    cv2.imwrite(str(out / f"{rod}_real_vs_twin.png"), sheet)


def main(argv=None) -> int:
    a = argv or sys.argv[1:]
    cmd, rods = (a[0] if a else "extract"), a[1:]
    if not rods:
        rods = [r for r in ds.rods() if r not in NEVER] if cmd == "extract" else twin_rods()
    res = {}
    for rod in rods:
        try:
            if cmd == "extract":
                m = extract(rod)
                res[rod] = {k: m[k] for k in ("frames", "bar_w", "bar_rows", "dims")}
            elif cmd == "sheets":
                sheets(rod)
                res[rod] = "ok"
            elif cmd == "realism":
                res[rod] = realism(rod)
        except Exception as e:
            res[rod] = f"FAILED: {e}"
        print(rod, res[rod], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
