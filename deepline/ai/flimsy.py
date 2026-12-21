"""Auto-maker: real Flimsy Rod pieces -> new labelled frames.

    python -m deepline.ai.flimsy extract     # cut the pieces out of real recordings
    python -m deepline.ai.flimsy sheets      # asset sheet + generated-vs-real sheet (docs/ai-eval/)

extract() cuts these from the hand/auto-labelled Flimsy reels (white-bar style) into
deepline/ai/assets/flimsy/:
    bg/*.png          clean backgrounds: masked median of a clip (bar and fish columns left out)
    track.npz         per-row track colour + opacity (fitted against the clean background)
    bar_*.png         white bar caps (left/right, with and without arrow) + 1 px middle column
    fish.png          fish line + icon as an RGBA sprite (difference from the clean background)
    progress/*.png    progress-bar crops
    meta.json         geometry (rows), dimmed-bar brightness, bar heights
compose() builds a frame: background, track, bar (stretchable middle) with width uniform over
10-80 % of the track, off-centre-heavy positions, dimmed bar when the fish is outside, fish
sprite, catch text, then scale/blur/JPEG. Themes T0-T4 (synth.py) recolour the pieces.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parent / "assets" / "flimsy"
REAL = ROOT / "data" / "ai" / "real"
W, H = 696, 98
ROD = "Flimsy_Rod"
CATCH = ["You just caught a Salmon at 6.4kg!", "Your hook still has the Larva on it...", "+75% Progress Speed",
         "A Red Snapper!", "Mutation: Shiny", "You just caught a Trout at 1.2kg!", "Perfect catch!"]


# ------------------------------------------------------------------ extraction
def _frames(rod=ROD):
    from . import dataset as ds
    L = ds.load_labels(rod)
    reel = [(k, r) for k, r in L.items() if r.get("status") in ("auto", "manual") and r.get("bar_l") is not None]
    noreel = [k for k, r in L.items() if r.get("status") == "noreel"]
    return reel, noreel


def _img(rod, k, kind="r"):
    return cv2.imread(str(REAL / rod / k[0] / f"{kind}_{k[1]:05d}.jpg"))


def extract(rod: str = ROD) -> dict:
    reel, noreel = _frames(rod)
    (ASSETS / "bg").mkdir(parents=True, exist_ok=True)
    (ASSETS / "progress").mkdir(parents=True, exist_ok=True)
    meta = {"source": rod, "W": W, "H": H}
    clips = sorted({k[0] for k, _ in reel})
    # ---- clean background per clip: masked median over reel frames
    cleans = {}
    for c in clips:
        fr = [(k, r) for k, r in reel if k[0] == c][::3][:400]
        stack = np.full((len(fr), H, W, 3), np.nan, np.float32)
        for n, (k, r) in enumerate(fr):
            im = _img(rod, k).astype(np.float32)
            bl, br = int(r["bar_l"] * W) - 4, int(r["bar_r"] * W) + 4
            m = np.ones(W, bool)
            m[max(0, bl):br] = False
            if r.get("fish") is not None:
                f = int(r["fish"] * W)
                m[max(0, f - 45):f + 45] = False
            stack[n][:, m] = im[:, m]
        cl = np.nanmedian(stack, axis=0)
        cl = np.where(np.isnan(cl), np.nanmedian(cl, axis=1, keepdims=True), cl)
        cleans[c] = cl
    # pure backgrounds (no UI): noreel frames of several moments
    for n, k in enumerate(noreel[::max(1, len(noreel) // 30)][:30]):
        cv2.imwrite(str(ASSETS / "bg" / f"bg_{n:02d}.png"), _img(rod, k))
    # ---- track rows: where the clean (track) image is darker than the pure background
    bgs = [cv2.imread(str(p)).astype(np.float32) for p in sorted((ASSETS / "bg").glob("*.png"))]
    c0 = clips[0]
    same = [b for b in bgs] or [cleans[c0]]
    B = np.median(np.stack(same), axis=0)
    M = cleans[c0]
    d = (B - M).mean(axis=(1, 2))
    rows = np.where(d > 25)[0]
    t0, t1 = int(rows.min()), int(rows.max()) + 1
    # per row: M = a*C + (1-a)*B  -> regress M on B across columns
    col, alpha = [], []
    for y in range(t0, t1):
        bb, mm = B[y].reshape(-1), M[y].reshape(-1)
        A = np.stack([bb, np.ones_like(bb)], 1)
        (s, i), *_ = np.linalg.lstsq(A, mm, rcond=None)
        a = float(np.clip(1 - s, 0.3, 1.0))
        alpha.append(a)
        col.append(np.clip((M[y] - (1 - a) * B[y]).mean(0) / a, 0, 255))
    np.savez(ASSETS / "track.npz", rows=np.array([t0, t1]), color=np.array(col, np.float32),
             alpha=np.array(alpha, np.float32))
    meta["track_rows"] = [t0, t1]
    # ---- bar: rows where the bar is white, caps with/without arrows, middle column
    caps = {"left_arrow": [], "left_plain": [], "right_arrow": [], "right_plain": []}
    tops, bots, dim = [], [], []
    for k, r in reel[::4]:
        im = _img(rod, k)
        bl, br = int(round(r["bar_l"] * W)), int(round(r["bar_r"] * W))
        if bl < 2 or br > W - 2 or br - bl < 80:
            continue
        f = int(r["fish"] * W) if r.get("fish") is not None else -999
        cx = bl + (br - bl) // 2
        colv = im[:, cx + 10 if abs(cx - f) < 12 else cx].mean(1)
        inside = bl <= f <= br
        if not inside:
            dim.append(float(im[t0 + 3:t1 - 3, bl + 8:br - 8].mean()))
            continue
        ys = np.where(colv > 200)[0]
        if len(ys) < 8:
            continue
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        tops.append(y0)
        bots.append(y1)
        cw = 40
        if f - bl > cw + 8:
            cap = im[y0:y1, bl:bl + cw]
            caps["left_arrow" if cap.min() < 170 else "left_plain"].append(cap)
        if br - f > cw + 8:
            cap = im[y0:y1, br - cw:br]
            caps["right_arrow" if cap.min() < 170 else "right_plain"].append(cap)
    hb = int(np.median(np.array(bots) - np.array(tops)))
    meta["bar_rows"] = [int(np.median(tops)), int(np.median(tops)) + hb]
    for name, lst in caps.items():
        lst = [cv2.resize(c, (40, hb)) for c in lst]
        if lst:
            cv2.imwrite(str(ASSETS / f"bar_{name}.png"), np.median(np.stack(lst), 0).astype(np.uint8))
    meta["bar_white"] = 241
    meta["bar_dim"] = float(np.median(dim)) if dim else 81.0
    # ---- fish sprite: frames where the fish is far from the bar
    sprites = []
    for k, r in reel:
        if r.get("fish") is None:
            continue
        f, bl, br = int(r["fish"] * W), int(r["bar_l"] * W), int(r["bar_r"] * W)
        if min(abs(f - bl), abs(f - br)) < 55 or bl <= f <= br and False or f < 40 or f > W - 40:
            continue
        if bl <= f <= br:
            continue
        im = _img(rod, k).astype(np.float32)
        cl = cleans[k[0]]
        sprites.append((im[:, f - 40:f + 40], cl[:, f - 40:f + 40]))
        if len(sprites) >= 60:
            break
    if len(sprites) < 5:   # fish mostly sits inside the bar: use frames with the fish near a bar end, above the bar only
        for k, r in reel[::2]:
            if r.get("fish") is None:
                continue
            f = int(r["fish"] * W)
            if 40 < f < W - 40:
                im = _img(rod, k).astype(np.float32)
                sprites.append((im[:, f - 40:f + 40], cleans[k[0]][:, f - 40:f + 40]))
            if len(sprites) >= 80:
                break
    imgs = np.stack([s[0] for s in sprites])
    cls = np.stack([s[1] for s in sprites])
    diff = np.abs(imgs - cls).max(axis=3)
    a = np.clip((np.median(diff, 0) - 12) / 40, 0, 1)
    rgb = np.median(imgs, 0)
    by0 = meta["bar_rows"][0]
    a[by0:] = np.where(np.abs(np.arange(80) - 40)[None, :] <= 4, a[by0:], 0)  # below the bar top: only the line
    line_rows = np.where(a[:, 38:43].mean(1) > 0.5)[0]
    meta["fish_line_rows"] = [int(line_rows.min()), int(line_rows.max()) + 1] if len(line_rows) else [10, 90]
    line_col = np.median(rgb[by0 + 4:meta["bar_rows"][1] - 4, 38:43].reshape(-1, 3), 0)
    meta["fish_line_color"] = [float(v) for v in line_col]
    cv2.imwrite(str(ASSETS / "fish.png"), np.dstack([rgb, a * 255]).clip(0, 255).astype(np.uint8))
    # ---- progress bar crops
    for n, (k, r) in enumerate(reel[::max(1, len(reel) // 8)][:8]):
        p = _img(rod, k, "p")
        if p is not None:
            cv2.imwrite(str(ASSETS / "progress" / f"p_{n:02d}.png"), p)
    (ASSETS / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


# ------------------------------------------------------------------ composing
_A: dict | None = None


def assets() -> dict:
    global _A
    if _A is None:
        meta = json.loads((ASSETS / "meta.json").read_text())
        t = np.load(ASSETS / "track.npz")
        caps = {n: cv2.imread(str(ASSETS / f"bar_{n}.png")).astype(np.float32)
                for n in ("left_arrow", "left_plain", "right_arrow", "right_plain") if (ASSETS / f"bar_{n}.png").exists()}
        fish = cv2.imread(str(ASSETS / "fish.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
        bgs = [cv2.imread(str(p)).astype(np.float32) for p in sorted((ASSETS / "bg").glob("*.png"))]
        _A = dict(meta=meta, rows=t["rows"], tcol=t["color"], talpha=t["alpha"], caps=caps, fish=fish, bgs=bgs)
    return _A


_OTHER: list | None = None


def _other_bg(rng):
    """Real backgrounds from other rods whose labels are trusted: only frames labelled no-reel."""
    global _OTHER
    if _OTHER is None:
        from . import dataset as ds
        _OTHER = []
        for rod in ("Blade_of_Glop",):
            try:
                L = ds.load_labels(rod)
            except Exception:
                continue
            ks = [k for k, r in L.items() if r.get("status") == "noreel"]
            _OTHER += [(rod, k) for k in ks[::max(1, len(ks) // 40)][:40]]
    if not _OTHER:
        return None
    rod, k = _OTHER[int(rng.integers(len(_OTHER)))]
    im = _img(rod, k)
    return None if im is None else cv2.resize(im, (W, H)).astype(np.float32)


def _theme(rng, t: int):
    """Colour transforms per layer for theme T<t> (shapes untouched)."""
    if t == 0:
        return None
    from .synth import _hue_shift, rand_color
    deg = float(rng.uniform(0, 360))
    th = dict(deg=deg, tint=rng.uniform(0.6, 1.0, 3), track_deg=float(rng.uniform(0, 360)),
              grad=None, texture=None, glow=None, wild=None)
    if t >= 2:
        th["grad"] = (rand_color(rng), bool(rng.random() < 0.6))
    if t >= 3:
        th["texture"] = (float(rng.uniform(8, 30)), int(rng.integers(3, 12)), bool(rng.random() < 0.5))
    if t >= 4:
        th["wild"] = (rand_color(rng, True), rand_color(rng, True), bool(rng.random() < 0.6))
        th["glow"] = rand_color(rng, True)
    th["hue"] = _hue_shift
    return th


def _recolor(patch, th, which, rng):
    if th is None:
        return patch
    out = patch.copy()
    m = out.reshape(-1, 3).mean(0)
    if which == "bar":
        tgt = th["hue"](np.clip(m * th["tint"], 0, 255), th["deg"])
        if th["wild"] is not None:
            tgt = th["wild"][0]
        out = out / np.maximum(m, 1) * tgt
        if th["grad"] is not None:
            g = np.linspace(0, 1, out.shape[1])[None, :, None] if th["grad"][1] else np.linspace(0, 1, out.shape[0])[:, None, None]
            out = out * (1 - g) + th["grad"][0] * g
        if th["texture"] is not None:
            amp, per, stripes = th["texture"]
            if stripes:
                xs = np.arange(out.shape[1])
                out[:, (xs // per) % 2 == 0] *= 0.8
            else:
                n = rng.normal(0, amp, (max(2, out.shape[0] // 3), max(2, out.shape[1] // 6)))
                out += cv2.resize(n, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_CUBIC)[..., None]
    elif which == "track":
        out = th["hue"](m, th["track_deg"]) / np.maximum(m, 1) * out if m.max() > 5 else out + rng.uniform(0, 60, 3)
        if th["wild"] is not None:
            out = np.broadcast_to(th["wild"][1], out.shape).copy()
            if th["wild"][2]:   # low contrast vs the bar
                out = np.broadcast_to(np.clip(th["wild"][0] + rng.uniform(-40, 40, 3), 0, 255), out.shape).copy()
    elif which == "fish":
        out = th["hue"](m, th["deg"] + 180) / np.maximum(m, 1) * out
    return np.clip(out, 0, 255)


def compose(rng, theme: int = 0):
    """One frame + label dict (same format as synth.sample)."""
    A = assets()
    meta = A["meta"]
    th = _theme(rng, theme)
    # background
    if rng.random() < 0.6 or not A["bgs"]:
        bg = A["bgs"][int(rng.integers(len(A["bgs"])))].copy() if A["bgs"] else np.full((H, W, 3), 90, np.float32)
    else:
        bg = _other_bg(rng)
        if bg is None:
            bg = A["bgs"][0].copy()
    if rng.random() < 0.5:
        bg = bg[:, ::-1].copy()
    bg *= rng.uniform(0.75, 1.2)
    img = bg
    # track
    t0, t1 = (int(v) for v in A["rows"])
    tc, ta = A["tcol"].copy(), A["talpha"]
    tlayer = np.repeat(tc[:, None, :], W, 1)
    tlayer = _recolor(tlayer, th, "track", rng)
    img[t0:t1] = img[t0:t1] * (1 - ta[:, None, None]) + tlayer * ta[:, None, None]
    if th is not None and th["glow"] is not None and rng.random() < 0.5:
        g = np.zeros_like(img)
        cv2.rectangle(g, (0, t0), (W - 1, t1 - 1), th["glow"].tolist(), 2)
        img += cv2.GaussianBlur(g, (0, 0), 3)
    # bar: width uniform over 10-80 % of the track, centre off-centre-heavy (Beta(0.6, 0.6))
    bw = rng.uniform(0.10, 0.80) * W
    cx = bw / 2 + rng.beta(0.6, 0.6) * (W - bw)
    bl, br = cx - bw / 2, cx + bw / 2
    # fish: inside the bar ~55 %, else anywhere (also off-centre heavy)
    no_fish = rng.random() < 0.04
    if no_fish:
        fish = None
    elif rng.random() < 0.55:
        fish = rng.uniform(bl + 3, br - 3)
    else:
        fish = 4 + rng.beta(0.7, 0.7) * (W - 8)
    y0, y1 = meta["bar_rows"]
    hb = y1 - y0
    caps = A["caps"]
    mv = rng.random()
    lk = "left_arrow" if (mv < 0.4 or mv > 0.8) and "left_arrow" in caps else "left_plain"
    rk = "right_arrow" if (mv > 0.4) and "right_arrow" in caps else "right_plain"
    lcap = caps.get(lk, caps.get("left_plain", np.full((hb, 40, 3), 241, np.float32)))
    rcap = caps.get(rk, caps.get("right_plain", np.full((hb, 40, 3), 241, np.float32)))
    ibl, ibr = int(round(bl)), int(round(br))
    wbar = ibr - ibl
    cw = min(40, wbar // 2)
    bar = np.full((hb, wbar, 3), meta.get("bar_white", 241), np.float32)
    bar[:, :cw] = lcap[:, :cw]
    bar[:, wbar - cw:] = rcap[:, 40 - cw:]
    bar = _recolor(bar, th, "bar", rng)
    if fish is not None and not (bl <= fish <= br):   # real rod: bar dims when the fish is outside
        bar = bar * (meta.get("bar_dim", 81) / 241)
    xa, xb = max(0, ibl), min(W, ibr)
    img[y0:y1, xa:xb] = bar[:, xa - ibl:xb - ibl]
    if th is not None and th["glow"] is not None:
        g = np.zeros_like(img)
        cv2.rectangle(g, (xa, y0), (xb - 1, y1 - 1), th["glow"].tolist(), 2)
        img += cv2.GaussianBlur(g, (0, 0), 3) * 1.5
    # fish sprite (line + icon), centred on the line
    if fish is not None:
        fs = A["fish"]
        rgb = _recolor(fs[..., :3], th, "fish", rng) if rng.random() < 0.7 else fs[..., :3]
        a = fs[..., 3:] / 255
        fx = int(round(fish))
        sa, sb = fx - 40, fx + 40
        ca, cb = max(0, sa), min(W, sb)
        img[:, ca:cb] = img[:, ca:cb] * (1 - a[:, ca - sa:cb - sa]) + rgb[:, ca - sa:cb - sa] * a[:, ca - sa:cb - sa]
    # catch / bait text crossing the strip
    if rng.random() < 0.2:
        tmp = img.clip(0, 255).astype(np.uint8)
        txt = str(rng.choice(CATCH))
        org = (int(rng.integers(0, W // 2)), int(rng.integers(12, H - 4)))
        sc = float(rng.uniform(0.45, 0.85))
        cv2.putText(tmp, txt, org, cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(tmp, txt, org, cv2.FONT_HERSHEY_SIMPLEX, sc, rng.uniform(150, 255, 3).tolist(), 1, cv2.LINE_AA)
        img = tmp.astype(np.float32)
    out = img.clip(0, 255).astype(np.uint8)
    # capture effects: scale, blur, compression
    if rng.random() < 0.5:
        f = rng.uniform(0.4, 0.9)
        out = cv2.resize(cv2.resize(out, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (W, H))
    if rng.random() < 0.3:
        k = int(rng.integers(2, 6))
        out = cv2.blur(out, (k, 1))
    if rng.random() < 0.7:
        out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(35, 95))])[1], 1)
    return out, {"bar_l": bl / W, "bar_r": br / W, "fish": None if fish is None else fish / W,
                 "fish_vis": fish is not None, "progress": float(rng.uniform(0, 1)), "level": 20 + theme}


# ------------------------------------------------------------------ sheets
def sheets() -> None:
    from .synth import annotate_label
    out = ROOT / "docs" / "ai-eval"
    out.mkdir(parents=True, exist_ok=True)
    A = assets()
    tiles = []
    for n in ("left_arrow", "left_plain", "right_arrow", "right_plain"):
        if n in A["caps"]:
            c = cv2.resize(A["caps"][n].astype(np.uint8), (120, 90), interpolation=cv2.INTER_NEAREST)
            cv2.putText(c, n, (2, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
            tiles.append(c)
    f = A["fish"]
    fa = (f[..., :3] * (f[..., 3:] / 255) + 60 * (1 - f[..., 3:] / 255)).astype(np.uint8)
    tiles.append(cv2.resize(fa, (90, 110), interpolation=cv2.INTER_NEAREST))
    hh = max(t.shape[0] for t in tiles)
    row1 = np.hstack([np.vstack([t, np.zeros((hh - t.shape[0], t.shape[1], 3), np.uint8)]) for t in tiles])
    t0, t1 = (int(v) for v in A["rows"])
    track = np.repeat(A["tcol"][:, None, :], W, 1).astype(np.uint8)
    bgs = [b.astype(np.uint8) for b in A["bgs"][:3]]
    prog = [cv2.imread(str(p)) for p in sorted((ASSETS / "progress").glob("*.png"))[:1]]
    rows = [np.hstack([row1, np.zeros((row1.shape[0], max(0, W - row1.shape[1]), 3), np.uint8)])[:, :W],
            cv2.resize(track, (W, 30), interpolation=cv2.INTER_NEAREST)] + bgs
    if prog and prog[0] is not None:
        rows.append(cv2.resize(prog[0], (W, 20)))
    cv2.imwrite(str(out / "flimsy_assets.png"), np.vstack(rows))
    # generated vs real
    from . import dataset as ds
    rng = np.random.default_rng(0)
    reel, _ = _frames()
    left = []
    for k, r in [reel[i] for i in rng.choice(len(reel), 6, replace=False)]:
        im = _img(ROD, k)
        left.append(annotate_label(im.copy(), {"bar_l": r["bar_l"], "bar_r": r["bar_r"], "fish": r.get("fish"),
                                               "fish_vis": r.get("fish") is not None}))
    right = [annotate_label(*(lambda im_l: (im_l[0].copy(), im_l[1]))(compose(rng, t % 5 if i >= 3 else 0)))
             for i, t in enumerate(range(6))]
    sheet = np.vstack([np.hstack([a, np.full((H, 6, 3), 255, np.uint8), b]) for a, b in zip(left, right)])
    cv2.putText(sheet, "REAL", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.putText(sheet, "GENERATED (T0 x3, then T3, T4, T0)", (W + 10, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.imwrite(str(out / "flimsy_generated_vs_real.png"), sheet)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "sheets"
    if cmd == "extract":
        print(json.dumps(extract(), indent=1))
    else:
        sheets()
        print("wrote docs/ai-eval/flimsy_assets.png, flimsy_generated_vs_real.png")
