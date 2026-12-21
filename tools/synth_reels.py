"""Synthetic reel strips (look-reference generator for training).

    python tools/synth_reels.py sheet [--n 30] [--seed 0]   contact sheet -> review/
    from tools.synth_reels import sample                     (img, label) for training

Output matches deepline.ai.synth.sample: a BGR 696x98 image (the recording crop)
and a label dict with bar_l, bar_r, fish (0..1 of width), fish_vis, progress,
level (= LEVEL). The trainer resizes to ReelNet's input itself.

Backgrounds are real no-reel frames from the TRAINING rods (synth.backgrounds()),
never the hold-out rods and never the look references.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from deepline.ai import synth  # noqa: E402

W, H = synth.W0, synth.H0
LEVEL = 95
STYLES = ("plain", "onirifalx", "astraeus", "zeus", "flat_colour", "glow", "dark_glass")
STYLE_P = (0.18, 0.24, 0.20, 0.12, 0.10, 0.08, 0.08)


def _bg(rng):
    bgs = synth.backgrounds()
    if bgs:
        img = bgs[int(rng.integers(len(bgs)))].astype(np.float32)
        hsv = cv2.cvtColor(img.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[..., 0] = (hsv[..., 0] + int(rng.integers(0, 180))) % 180 if rng.random() < 0.2 else hsv[..., 0]
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    else:
        img = np.zeros((H, W, 3), np.float32) + rng.uniform(20, 200, 3)
    if rng.random() < 0.08:   # lava/danger stripes or bright sky block (seen in refs)
        x0 = int(rng.uniform(0, W * 0.8))
        col = rng.uniform(0, 255, 3)
        for k in range(-H, int(W * 0.3), 18):
            cv2.line(img, (x0 + k, 0), (x0 + k + H, H), col.tolist(), 7)
    return img


def _grad(w, h, c0, c1):
    t = np.linspace(0, 1, max(w, 1), dtype=np.float32)[None, :, None]
    g = np.asarray(c0, np.float32) * (1 - t) + np.asarray(c1, np.float32) * t
    return np.repeat(g, max(h, 1), axis=0)


def _blend(img, x0, y0, patch, alpha=1.0):
    h, w = patch.shape[:2]
    x0c, y0c = max(x0, 0), max(y0, 0)
    x1c, y1c = min(x0 + w, W), min(y0 + h, H)
    if x1c <= x0c or y1c <= y0c:
        return
    p = patch[y0c - y0:y1c - y0, x0c - x0:x1c - x0]
    img[y0c:y1c, x0c:x1c] = img[y0c:y1c, x0c:x1c] * (1 - alpha) + p * alpha


def _arrow(img, cx, cy, size, col, left, thick=2):
    d = -1 if left else 1
    cv2.line(img, (cx - d * size, cy), (cx + d * size, cy), col, thick, cv2.LINE_AA)
    cv2.line(img, (cx + d * size, cy), (cx + d * size // 3, cy - size * 2 // 3), col, thick, cv2.LINE_AA)
    cv2.line(img, (cx + d * size, cy), (cx + d * size // 3, cy + size * 2 // 3), col, thick, cv2.LINE_AA)


def _chevron(img, cx, cy, size, col, left, thick=2):
    d = -1 if left else 1
    pts = np.array([[cx - d * size // 2, cy - size], [cx + d * size // 2, cy], [cx - d * size // 2, cy + size]])
    cv2.polylines(img, [pts.astype(np.int32)], False, col, thick, cv2.LINE_AA)


def _sparkle(img, cx, cy, r, col=(255, 255, 255)):
    cv2.line(img, (cx - r, cy), (cx + r, cy), col, 1, cv2.LINE_AA)
    cv2.line(img, (cx, cy - r // 2), (cx, cy + r // 2), col, 1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), max(2, r // 8), col, -1, cv2.LINE_AA)


def _fish_icon(img, cx, cy, s, col):
    cv2.ellipse(img, (cx, cy), (s, max(2, s // 2)), -30, 0, 360, col, -1, cv2.LINE_AA)
    tail = np.array([[cx - s, cy + s // 2], [cx - s - s // 2, cy + s], [cx - s - s // 3, cy]], np.int32)
    cv2.fillPoly(img, [tail], col, cv2.LINE_AA)


def _dove(img, cx, cy, s, col=(5, 5, 8)):
    cv2.ellipse(img, (cx, cy), (s, max(2, s // 2)), 15, 0, 360, col, -1, cv2.LINE_AA)
    wing = np.array([[cx - s // 3, cy], [cx - s, cy - s - s // 2], [cx + s // 3, cy - s // 3]], np.int32)
    cv2.fillPoly(img, [wing], col, cv2.LINE_AA)
    cv2.circle(img, (cx + s, cy - s // 3), max(2, s // 3), col, -1, cv2.LINE_AA)


def _scythe(img, cx, cy, s, col=(10, 10, 10)):
    cv2.ellipse(img, (cx, cy - s // 2), (s, s // 2), 0, 180, 300, col, 2, cv2.LINE_AA)
    cv2.line(img, (cx + s // 3, cy - s), (cx, cy + s), col, 2, cv2.LINE_AA)


def _vines(img, x0, x1, y0, y1, rng):
    brown = (rng.uniform(20, 50), rng.uniform(50, 90), rng.uniform(90, 140))
    for row in (y0 - 2, y1 + 2):
        ph = rng.uniform(0, 6.3)
        xs = np.arange(x0, x1, 3)
        ys = row + 3 * np.sin(xs / rng.uniform(15, 30) + ph)
        cv2.polylines(img, [np.stack([xs, ys], 1).astype(np.int32)], False, brown, 2, cv2.LINE_AA)
    for _ in range(int(rng.integers(2, 6))):
        lx = int(rng.uniform(x0, x1))
        ly = int(rng.choice([y0 - 3, y1 + 3]))
        cv2.ellipse(img, (lx, ly), (5, 3), float(rng.uniform(0, 180)), 0, 360,
                    (40, rng.uniform(150, 210), 60), -1, cv2.LINE_AA)


def _shadow(img, x0, y0, x1, y1, rng):
    """Soft dark halo around the track box (Roblox UI drop shadow / vignette)."""
    m = np.zeros((H, W), np.float32)
    pad = int(rng.uniform(3, 10))
    cv2.rectangle(m, (x0 - pad, y0 - pad), (x1 + pad, y1 + pad), 1.0, -1)
    k = int(rng.uniform(7, 21)) | 1
    m = cv2.GaussianBlur(m, (k * 2 + 1, k * 2 + 1), 0) * rng.uniform(0.35, 0.7)
    img *= (1 - m)[..., None]


def _shade(patch, rng):
    """Vertical shading: lighter top, darker bottom, optional gloss line, soft ends."""
    h, w = patch.shape[:2]
    t = np.linspace(0, 1, max(h, 1), dtype=np.float32)[:, None, None]
    a = rng.uniform(0.05, 0.22)
    patch = patch * (1 + a * (0.5 - t) * 2)
    if rng.random() < 0.5 and h > 6:
        g = int(h * rng.uniform(0.15, 0.3))
        patch[g:g + max(1, h // 10)] = patch[g:g + max(1, h // 10)] * 0.6 + 255 * 0.4
    if w > 8:
        e = np.ones(w, np.float32)
        r = int(rng.uniform(1, 4))
        e[:r] = np.linspace(0.75, 1, r)
        e[-r:] = np.linspace(1, 0.75, r)
        patch = patch * e[None, :, None]
    return patch.clip(0, 255)


def _bloom(img, rng):
    """Glow around bright pixels (sparkles, white bars, orbs)."""
    lum = img.mean(axis=2)
    m = np.clip((lum - rng.uniform(185, 225)) / 40, 0, 1)[..., None] * img
    k = int(rng.uniform(9, 25)) | 1
    img += cv2.GaussianBlur(m, (k, k), 0) * rng.uniform(0.25, 0.7)


def _degrade(img, rng):
    out = img.clip(0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        a, b = rng.uniform(0.7, 1.3), rng.uniform(-35, 35)
        out = cv2.convertScaleAbs(out, alpha=a, beta=b)
    if rng.random() < 0.3:
        tint = rng.uniform(-25, 25, 3)
        out = (out.astype(np.float32) + tint).clip(0, 255).astype(np.uint8)
    if rng.random() < 0.4:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0)
    if rng.random() < 0.4:
        f = rng.uniform(0.4, 0.8)
        out = cv2.resize(cv2.resize(out, (int(W * f), int(H * f)), interpolation=cv2.INTER_AREA), (W, H))
    if rng.random() < 0.5:
        n = rng.normal(0, rng.uniform(2, 9), out.shape)
        out = (out + n).clip(0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        q = int(rng.uniform(25, 85))
        out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    return out


def sample(rng, level: int = LEVEL):
    style = str(rng.choice(STYLES, p=STYLE_P))
    img = _bg(rng)
    # track band: low in the crop, sometimes cut by the bottom edge
    bh = int(rng.uniform(16, 34))
    b0 = int(rng.uniform(42, H - bh * 0.55))
    b1 = b0 + bh
    tx0 = int(rng.uniform(-10, 40)) if rng.random() < 0.7 else int(rng.uniform(40, 110))
    tx1 = W - (int(rng.uniform(-10, 40)) if rng.random() < 0.7 else int(rng.uniform(40, 110)))
    tw = tx1 - tx0
    # bar width: wide-heavy (the weak case)
    frac = rng.uniform(0.35, 0.72) if style in ("onirifalx", "astraeus") else rng.uniform(0.12, 0.65)
    bw = int(tw * frac)
    bl = int(rng.uniform(max(tx0, 0), min(tx1, W) - bw)) if min(tx1, W) - bw > max(tx0, 0) else max(tx0, 0)
    br = bl + bw

    if style == "onirifalx":
        track = (rng.uniform(20, 40), rng.uniform(12, 25), rng.uniform(8, 18))
    elif style == "astraeus":
        track = (rng.uniform(45, 70), rng.uniform(15, 30), rng.uniform(30, 50))
    elif style == "zeus":
        track = (rng.uniform(10, 40), rng.uniform(90, 140), rng.uniform(190, 240))
    else:
        g = rng.uniform(15, 45)
        track = (g, g, g + rng.uniform(0, 10))
    if rng.random() < 0.75:
        _shadow(img, tx0, b0, tx1, b1, rng)
    ta = rng.uniform(0.7, 0.95)
    _blend(img, tx0, b0, np.full((bh, tw, 3), track, np.float32), ta)
    if style == "astraeus" or rng.random() < 0.1:
        gold = (rng.uniform(60, 110), rng.uniform(150, 190), rng.uniform(190, 230))
        cv2.rectangle(img, (tx0, b0), (tx1 - 1, b1 - 1), gold, 1, cv2.LINE_AA)
    if style == "astraeus" and rng.random() < 0.6:
        cx = int(rng.uniform(bl, br))
        for r in (int(H * 0.6), int(H * 0.8)):
            cv2.circle(img, (cx, b1), r, (120, 110, 150), 1, cv2.LINE_AA)
    if style == "zeus":
        cv2.rectangle(img, (tx0, b0 - 3), (tx1 - 1, b1 + 2), (25, 60, 110), 3, cv2.LINE_AA)
    if rng.random() < 0.6:   # grey end-cap triangles
        for x, d in ((tx0 - 8, 1), (tx1 + 8, -1)):
            cy = (b0 + b1) // 2
            pts = np.array([[x, cy - 4], [x, cy + 4], [x + 6 * d, cy]], np.int32)
            cv2.fillPoly(img, [pts], (110, 110, 110), cv2.LINE_AA)

    # player bar
    ext = int(rng.integers(0, 3))
    y0, y1 = b0 - ext, b1 + ext
    hh = y1 - y0
    if style == "onirifalx":
        c0 = (rng.uniform(235, 255), rng.uniform(215, 240), rng.uniform(170, 210))
        c1 = (rng.uniform(150, 200), rng.uniform(90, 140), rng.uniform(40, 90))
        patch = _grad(bw, hh, c0, c1)
        alpha = 1.0
    elif style == "astraeus":
        c0 = (rng.uniform(55, 85), rng.uniform(20, 40), rng.uniform(35, 60))
        c1 = (rng.uniform(85, 130), rng.uniform(45, 75), rng.uniform(65, 100))
        if rng.random() < 0.5:
            c0, c1 = c1, c0
        patch = _grad(bw, hh, c0, c1)
        alpha = rng.uniform(0.85, 1.0)
    elif style == "zeus":
        patch = _grad(bw, hh, (rng.uniform(150, 200), rng.uniform(210, 240), 250), (60, 170, 240))
        if rng.random() < 0.5:
            patch = patch[:, ::-1]
        alpha = 1.0
    elif style == "plain":
        v = rng.uniform(215, 252)
        patch = np.full((hh, bw, 3), (v, v, v), np.float32)
        alpha = rng.uniform(0.9, 1.0)
    elif style == "flat_colour":
        patch = np.full((hh, bw, 3), rng.uniform(30, 255, 3), np.float32)
        alpha = 1.0
    elif style == "glow":
        patch = _grad(bw, hh, (200, 240, 250), (235, 250, 255))
        alpha = rng.uniform(0.8, 1.0)
    else:   # dark glass
        patch = np.full((hh, bw, 3), rng.uniform(5, 50, 3), np.float32)
        alpha = rng.uniform(0.6, 0.9)
    if rng.random() < 0.3:   # tinted (khaki, see Steady Aurora tinted)
        patch = patch * 0.6 + np.asarray(rng.uniform(40, 160, 3), np.float32) * 0.4
    if rng.random() < 0.8:
        patch = _shade(patch, rng)
    _blend(img, bl, y0, patch, alpha)
    cy = (y0 + y1) // 2
    if style == "astraeus":
        gold = (80, 175, 215)
        cv2.rectangle(img, (bl, y0), (br - 1, y1 - 1), gold, 1, cv2.LINE_AA)
        if rng.random() < 0.85:
            _chevron(img, bl + 14, cy, max(4, hh // 3), gold, True)
        if rng.random() < 0.85:
            _chevron(img, br - 14, cy, max(4, hh // 3), (235, 140, 175), False)
        _sparkle(img, int(rng.uniform(bl, br)), cy, int(rng.uniform(20, 45)))
    elif style == "onirifalx":
        _scythe(img, int(rng.uniform(bl + bw * 0.3, br - bw * 0.3)), cy, max(4, hh // 3))
    elif style == "zeus":
        _vines(img, bl, br, y0, y1, rng)
        _chevron(img, bl + 14, cy, max(4, hh // 3), (60, 150, 200), True)
        _arrow(img, br - 16, cy, max(5, hh // 3), (60, 150, 200), False)
    elif rng.random() < 0.8:
        left = rng.random() < 0.5
        col = (120, 120, 120) if style in ("plain", "glow") else (235, 235, 235)
        _arrow(img, bl + 16 if left else br - 16, cy, max(5, hh // 3), col, left)

    # fish marker
    fish_vis = rng.random() > 0.03
    fish = None
    if fish_vis:
        fx = int(rng.uniform(max(tx0, 2), min(tx1, W - 2)))
        fish = fx / W
        lw = int(rng.integers(2, 6))
        ltop = b0 - int(rng.uniform(4, 22))
        lcol = {"onirifalx": (5, 5, 8), "astraeus": (rng.uniform(180, 255),) * 3,
                "zeus": (60, 60, 70)}.get(style, tuple(rng.uniform(40, 110, 3)))
        cv2.rectangle(img, (fx - lw // 2, ltop), (fx - lw // 2 + lw - 1, b1 + int(rng.uniform(0, 4))),
                      lcol, -1, cv2.LINE_AA)
        iy = ltop - int(rng.uniform(4, 12))
        s = int(rng.uniform(7, 13))
        icon = {"onirifalx": "dove", "astraeus": "orb", "zeus": "yfish"}.get(style, "gfish")
        if rng.random() < 0.15:
            icon = str(rng.choice(["dove", "orb", "yfish", "gfish", "none"]))
        if icon == "dove":
            _dove(img, fx, iy, s)
        elif icon == "orb":
            cv2.circle(img, (fx, iy), max(3, s // 2), (90, 200, 240), -1, cv2.LINE_AA)
            _sparkle(img, fx, cy, int(rng.uniform(15, 30)))
        elif icon == "yfish":
            _fish_icon(img, fx, iy, s, (40, 220, 245))
        elif icon == "gfish":
            _fish_icon(img, fx, iy, s, tuple(rng.uniform(140, 200, 3)))

    if rng.random() < 0.3:   # progress bar + red line strays
        py = min(H - 3, b1 + int(rng.uniform(4, 14)))
        cv2.line(img, (int(W * 0.3), py), (int(W * 0.7), py), (200, 200, 200), 2)
    if rng.random() < 0.2:
        ry = int(rng.uniform(0, H))
        cv2.line(img, (0, ry), (W, ry), (60, 40, 230), 1)

    if rng.random() < 0.35:   # tilt about the band centre row (labels barely move)
        M = cv2.getRotationMatrix2D((W / 2, (b0 + b1) / 2), float(rng.uniform(-3, 3)), 1.0)
        img = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    if rng.random() < 0.6:
        _bloom(img, rng)
    out = _degrade(img, rng)
    return out, {"bar_l": bl / W, "bar_r": br / W, "fish": fish, "fish_vis": fish is not None,
                 "progress": float(rng.uniform(0, 1)), "level": level, "style": style}


def sheet(n: int = 30, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    tiles = []
    for _ in range(n):
        img, lab = sample(rng)
        a = img.copy()
        for k in ("bar_l", "bar_r"):
            x = int(lab[k] * W)
            cv2.line(a, (x, 0), (x, 5), (0, 255, 0), 2)
        if lab["fish"] is not None:
            x = int(lab["fish"] * W)
            cv2.line(a, (x, H - 6), (x, H), (255, 0, 255), 2)
        cv2.putText(a, lab["style"], (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        tiles.append(a)
    rows = [np.hstack(tiles[i:i + 2]) for i in range(0, n, 2)]
    out = ROOT / "review" / "synth_reels_sheet.png"
    out.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sheet"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    print(sheet(a.n, a.seed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
