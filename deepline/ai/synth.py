"""Procedural reel-strip generator with exact labels and difficulty levels.

    python -m deepline.ai.synth sheet [--n 8]      contact sheet PNG per level
    python -m deepline.ai.synth clip               one sequence -> data/ai/synth/

A sample is a BGR image the size of a real recording crop (default 696x98, the
half-scale outer reel box) plus labels:
    bar_l, bar_r, fish (0..1 of width), fish_vis (bool), progress (0..1), level

Geometry follows the real UI: a horizontal track band; the player bar fills
the band; the fish marker is thin and TALLER than the band (sticks out above
and/or below); world background shows around the track.

Levels (each a parameter set; see LEVELS):
  1 easy     flat colours, clean track, obvious fish line
  2          gradients, stripes, arrows/icons on the bar, varied fish shapes, hint text
  3 hard     textures, metallic bars, segmented tracks, spiky frames, fish half behind bar
  4 brutal   particles/sparkles, motion blur, low contrast, flicker, JPEG, rescaling
  5 chaos    random mix of everything, extreme colours
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "ai" / "synth"
W0, H0 = 696, 98

LEVELS = {
    1: dict(grad=0.0, stripes=0.0, arrows=0.0, fish_shapes=["line"], texture=0.0, metal=0.0,
            segments=0.0, spiky=0.0, hide_fish=0.0, particles=0.0, blur=0.0, low_contrast=0.0,
            flicker=0.0, jpeg=0.0, rescale=0.0, hint=0.0, translucent=0.0, world=0.3, extreme=0.0,
            no_fish=0.03),
    2: dict(grad=0.6, stripes=0.3, arrows=0.5, fish_shapes=["line", "needle", "diamond", "icon"],
            texture=0.0, metal=0.0, segments=0.1, spiky=0.0, hide_fish=0.1, particles=0.0, blur=0.1,
            low_contrast=0.0, flicker=0.0, jpeg=0.2, rescale=0.1, hint=0.3, translucent=0.0,
            world=0.6, extreme=0.0, no_fish=0.04),
    3: dict(grad=0.6, stripes=0.3, arrows=0.5, fish_shapes=["line", "needle", "diamond", "icon"],
            texture=0.5, metal=0.4, segments=0.5, spiky=0.4, hide_fish=0.35, particles=0.1, blur=0.2,
            low_contrast=0.1, flicker=0.0, jpeg=0.4, rescale=0.2, hint=0.35, translucent=0.2,
            world=0.8, extreme=0.0, no_fish=0.05),
    4: dict(grad=0.6, stripes=0.3, arrows=0.5, fish_shapes=["line", "needle", "diamond", "icon"],
            texture=0.5, metal=0.4, segments=0.5, spiky=0.5, hide_fish=0.4, particles=0.6, blur=0.5,
            low_contrast=0.45, flicker=0.3, jpeg=0.8, rescale=0.5, hint=0.4, translucent=0.3,
            world=1.0, extreme=0.1, no_fish=0.06),
    5: dict(grad=0.8, stripes=0.5, arrows=0.6, fish_shapes=["line", "needle", "diamond", "icon"],
            texture=0.7, metal=0.5, segments=0.6, spiky=0.6, hide_fish=0.5, particles=0.8, blur=0.6,
            low_contrast=0.5, flicker=0.5, jpeg=0.9, rescale=0.7, hint=0.5, translucent=0.4,
            world=1.0, extreme=0.6, no_fish=0.08),
}


# ------------------------------------------------------------------ colours
def rand_color(rng, extreme=False):
    if extreme:
        return rng.choice([0, 255], 3).astype(np.float32) * rng.uniform(0.7, 1.0) + rng.uniform(0, 60, 3)
    hsv = np.uint8([[[rng.integers(0, 180), rng.integers(0, 256), rng.integers(30, 256)]]])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)


def lum(c):
    return float(0.114 * c[0] + 0.587 * c[1] + 0.299 * c[2])


def contrasting(rng, ref, min_d=80, extreme=False, tries=30):
    best, bd = None, -1
    for _ in range(tries):
        c = rand_color(rng, extreme)
        d = float(np.abs(c - ref).max())
        if d >= min_d:
            return c
        if d > bd:
            best, bd = c, d
    return best


# ------------------------------------------------------------------ painters
def fill_rect(img, x0, y0, x1, y1, col, rng, p, kind_override=None, alpha=1.0):
    """Paint a rectangle with flat / gradient / stripes / texture / metallic look."""
    x0, x1 = int(max(0, x0)), int(min(img.shape[1], x1))
    y0, y1 = int(max(0, y0)), int(min(img.shape[0], y1))
    if x1 <= x0 or y1 <= y0:
        return
    h, w = y1 - y0, x1 - x0
    patch = np.empty((h, w, 3), np.float32)
    patch[:] = col
    if kind_override != "flat":
        if rng.random() < p["grad"]:
            c2 = rand_color(rng, rng.random() < p["extreme"])
            if rng.random() < 0.5:
                t = np.linspace(0, 1, w)[None, :, None]
            else:
                t = np.linspace(0, 1, h)[:, None, None]
            patch = patch * (1 - t) + c2 * t
        if rng.random() < p["metal"]:
            t = np.linspace(0, math.pi, h)[:, None, None]
            patch = patch * (0.55 + 0.6 * np.sin(t) ** rng.uniform(0.5, 3))
            hl = rng.integers(0, max(1, h // 2))
            patch[hl:hl + max(1, h // 8)] += 60
        if rng.random() < p["stripes"]:
            per = rng.integers(3, 14)
            xs = np.arange(w)
            m = ((xs // per) % 2 == 0) if rng.random() < 0.6 else (((xs + np.arange(h)[:, None]) // per) % 2 == 0)
            if m.ndim == 1:
                m = np.broadcast_to(m[None, :], (h, w))
            patch[m] *= rng.uniform(0.6, 0.9)
        if rng.random() < p["texture"]:
            n = rng.normal(0, rng.uniform(5, 30), (max(2, h // 3), max(2, w // 6), 1))
            n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
            patch += n[..., None] if n.ndim == 2 else n
    region = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = region * (1 - alpha) + patch * alpha


_BG: list | None = None


def backgrounds() -> list:
    """No-reel frames (open world, no UI) from TRAINING rods only: real textures
    (wood, gravel, water) to put behind synthetic reels. Never hold-out rods."""
    global _BG
    if _BG is None:
        _BG = []
        try:
            from . import dataset as ds
            sp = ds.split()
            for rod in sp.get("train", []):
                labs = ds.load_labels(rod)
                cm = {c.path.name: c for c in ds.clips(rod)}
                keys = [k for k, r in sorted(labs.items()) if r.get("status") == "noreel"]
                for k in keys[::max(1, len(keys) // 150)]:
                    f = cm[k[0]].frame(k[1]) if k[0] in cm else None
                    if f is not None:
                        _BG.append(cv2.resize(f, (W0, H0)))
        except Exception:
            _BG = []
    return _BG


def draw_world(img, rng, p):
    h, w = img.shape[:2]
    bg = backgrounds()
    if bg and rng.random() < 0.4 * p["world"] + 0.1:
        b = bg[int(rng.integers(len(bg)))].astype(np.float32)
        if rng.random() < 0.5:
            b = b[:, ::-1]
        b = np.roll(b, int(rng.integers(0, w)), axis=1)
        if rng.random() < 0.5:  # hue jitter: channel mix
            b = b[..., rng.permutation(3)] * 0.4 + b * 0.6
        img[:] = cv2.resize(b, (w, h)) * rng.uniform(0.6, 1.15)
        return
    base = rand_color(rng) * rng.uniform(0.3, 1.0)
    img[:] = base
    if rng.random() < p["world"]:
        # soft blobs + gradient: water, sand, snow, sky
        c2 = rand_color(rng)
        t = np.linspace(0, 1, h)[:, None, None]
        img[:] = img * (1 - t) + c2 * t * rng.uniform(0.3, 1)
        for _ in range(rng.integers(0, 12)):
            cx, cy = rng.integers(0, w), rng.integers(0, h)
            r = int(rng.integers(5, 60))
            cv2.circle(img, (int(cx), int(cy)), r, rand_color(rng).tolist(), -1)
        img[:] = cv2.GaussianBlur(img, (0, 0), rng.uniform(2, 8))
        if rng.random() < 0.5:  # planks / tiles / ripples: long straight edges
            per = int(rng.integers(12, 45))
            col = rand_color(rng) * rng.uniform(0.3, 0.8)
            horiz = rng.random() < 0.7
            for k in range(int(rng.integers(0, per)), h if horiz else w, per):
                if horiz:
                    cv2.line(img, (0, k), (w, k + int(rng.integers(-3, 4))), col.tolist(), int(rng.integers(1, 3)))
                else:
                    cv2.line(img, (k, 0), (k, h), col.tolist(), int(rng.integers(1, 4)))
        if rng.random() < 0.3:  # big flat-ish region (dock, wall)
            x = int(rng.integers(0, w))
            cv2.rectangle(img, (x, 0), (x + int(rng.integers(20, 200)), h), rand_color(rng).tolist(), -1)
        img += rng.normal(0, rng.uniform(1, 8), img.shape).astype(np.float32)


def draw_spiky(img, y0, y1, x0, x1, rng, col):
    """Ink/spiky frame around the track, sticking out above/below."""
    n = int(rng.integers(20, 70))
    for i in range(n):
        x = int(rng.uniform(x0, x1))
        s = int(rng.integers(3, 14))
        for top in (True, False):
            if rng.random() < 0.7:
                yb = y0 if top else y1
                tip = yb - s if top else yb + s
                pts = np.array([[x - s // 2, yb], [x + s // 2, yb], [x + int(rng.integers(-3, 4)), tip]], np.int32)
                cv2.fillPoly(img, [pts], col.tolist())
    th = int(rng.integers(1, 4))
    cv2.rectangle(img, (x0, y0 - th), (x1, y1 + th), col.tolist(), th)


def draw_arrows(img, x0, x1, y0, y1, rng, col=None):
    if col is not None:
        col = np.asarray(col).tolist()
    else:
        col = rand_color(rng).tolist() if rng.random() < 0.5 else ((255, 255, 255) if rng.random() < .5 else (20, 20, 20))
    cy = (y0 + y1) // 2
    s = max(3, (y1 - y0) // 3)
    cx = (x0 + x1) // 2
    off = max(s + 2, (x1 - x0) // 5)
    for d in (-1, 1):
        ax = cx + d * off
        pts = np.array([[ax + d * s, cy], [ax, cy - s], [ax, cy + s]], np.int32)
        cv2.fillPoly(img, [pts], col)
        cv2.line(img, (ax, cy), (ax - d * s, cy), col, max(1, s // 3))


def draw_fish(img, x, y_top, y_bot, width, col, shape, rng):
    xi = int(round(x))
    if shape == "line":
        cv2.rectangle(img, (xi - width // 2, y_top), (xi + (width - 1) // 2, y_bot), col.tolist(), -1)
    elif shape == "needle":
        mid = (y_top + y_bot) // 2
        hw = max(1, width)
        pts = np.array([[xi, y_top], [xi + hw, mid], [xi, y_bot], [xi - hw, mid]], np.int32)
        cv2.fillPoly(img, [pts], col.tolist())
    elif shape == "diamond":
        cv2.rectangle(img, (xi - width // 2, y_top), (xi + (width - 1) // 2, y_bot), col.tolist(), -1)
        s = max(3, width * 2 + 2)
        pts = np.array([[xi, y_top - s], [xi + s, y_top], [xi, y_top + s], [xi - s, y_top]], np.int32)
        cv2.fillPoly(img, [pts], col.tolist())
    else:  # icon: thin line + a little fish above it
        cv2.rectangle(img, (xi - width // 2, y_top), (xi + (width - 1) // 2, y_bot), col.tolist(), -1)
        ic = rand_color(rng).tolist()
        cy = max(4, y_top - 5)
        cv2.ellipse(img, (xi, cy), (7, 4), 0, 0, 360, ic, -1)
        cv2.fillPoly(img, [np.array([[xi + 6, cy], [xi + 11, cy - 4], [xi + 11, cy + 4]], np.int32)], ic)


def particles(img, rng, n, extreme=False):
    h, w = img.shape[:2]
    for _ in range(n):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        r = int(rng.integers(1, 4))
        c = (255, 255, 255) if rng.random() < 0.6 else rand_color(rng, extreme).tolist()
        if rng.random() < 0.5:
            cv2.circle(img, (x, y), r, c, -1)
        else:  # sparkle
            cv2.line(img, (x - r - 2, y), (x + r + 2, y), c, 1)
            cv2.line(img, (x, y - r - 2), (x, y + r + 2), c, 1)


# ------------------------------------------------------------------ skin
def make_skin(rng, level: int) -> dict:
    """Everything about how one 'rod' looks; fixed over a sequence."""
    p = dict(LEVELS[level])
    if level == 5:  # chaos: randomise every probability
        for k, v in p.items():
            if isinstance(v, float):
                p[k] = float(rng.uniform(0, 1)) if k != "no_fish" else 0.08
    ext = rng.random() < p["extreme"]
    H, W = H0, W0
    band_h = int(rng.uniform(0.22, 0.42) * H)
    cy = int(rng.uniform(0.45, 0.62) * H)
    b0, b1 = cy - band_h // 2, cy + band_h // 2
    x0 = int(rng.uniform(0.0, 0.06) * W)
    x1 = W - int(rng.uniform(0.0, 0.06) * W)
    track = rand_color(rng, ext) * (rng.uniform(0.15, 0.7) if rng.random() < 0.7 else 1)
    low = rng.random() < p["low_contrast"]
    bar = contrasting(rng, track, 25 if low else 90, ext)
    if low:
        bar = track + rng.uniform(-35, 35, 3)
    fish_col = contrasting(rng, (track + bar) / 2, 100, ext)
    if rng.random() < 0.5:
        fish_col = np.float32([255, 255, 255]) if lum(track) < 128 else np.float32([15, 15, 15])
    s = dict(p=p, level=level, W=W, H=H, b0=b0, b1=b1, x0=x0, x1=x1, track=track, bar=bar,
             fish_col=fish_col, ext=ext,
             bar_w=rng.uniform(0.12, 0.72) * (x1 - x0),
             fish_shape=str(rng.choice(p["fish_shapes"])),
             fish_w=int(rng.integers(2, 6)),
             over_top=int(rng.integers(0, max(1, b0 - 2))) if rng.random() < 0.85 else 0,
             over_bot=int(rng.integers(0, max(1, H - b1 - 2))) if rng.random() < 0.85 else 0,
             segments=int(rng.integers(4, 14)) if rng.random() < p["segments"] else 0,
             dots=rng.random() < 0.5,
             spiky=rng.random() < p["spiky"], frame_col=rand_color(rng) * rng.uniform(0, .4),
             arrows=rng.random() < p["arrows"],
             translucent=rng.uniform(0.6, 0.9) if rng.random() < p["translucent"] else 1.0,
             rounded=rng.random() < 0.5,
             track_alpha=rng.uniform(0.55, 0.9) if rng.random() < 0.4 else 1.0,
             texts=rng.random() < p["hint"], hint=rng.random() < p["hint"],
             world_seed=int(rng.integers(1 << 30)), bar_seed=int(rng.integers(1 << 30)),
             track_seed=int(rng.integers(1 << 30)))
    s["dark_out"] = rng.random() < 0.3      # bar dims when the fish is outside it
    s["border"] = rng.random() < 0.3        # thin lighter outline on track and bar
    s["arcs"] = rng.random() < 0.15 * level  # ornate circle frame behind the track
    s["top_dot"] = None
    if rng.random() < (0.25 if level == 1 else 0.35):
        real_like(s, rng)
    # the fish must stick out somewhere (real UI: taller than the bar)
    if s["over_top"] < 2 and s["over_bot"] < 2:
        s["over_top"] = int(rng.integers(3, max(4, b0)))
    return s


THEMES = (0, 1, 2, 3, 4)
THEME_BASE = 10          # sample(level=10+t) renders theme T<t>


def _hue_shift(c, deg):
    hsv = cv2.cvtColor(np.uint8([[np.clip(c, 0, 255)]]), cv2.COLOR_BGR2HSV).astype(np.int32)
    hsv[0, 0, 0] = (hsv[0, 0, 0] + int(deg / 2)) % 180
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)


def theme_skin(rng, t: int) -> dict:
    """Flimsy-shaped reel (real geometry, white-bar style) in theme T<t>:
    T0 real colours, T1 hue shifts/tints, T2 gradients, T3 textures/patterns,
    T4 wild colours, low contrast vs the track, glowing edges. Shapes never change."""
    s = make_skin(rng, 1)
    real_like(s, rng, variant="plain")
    flat = dict(grad=0.0, stripes=0.0, metal=0.0, texture=0.0)
    s["p"] = dict(s["p"], **flat, extreme=0.0)
    s["theme"] = t
    if t == 0:
        return s
    # T1+: hue shift + tint on bar, track, fish and arrows (shapes unchanged)
    deg = float(rng.uniform(0, 360))
    tint = rng.uniform(0.6, 1.0, 3)
    for k in ("bar", "track", "fish_col", "arrow_col"):
        if s.get(k) is not None:
            c = _hue_shift(s[k], deg if k != "track" else rng.uniform(0, 360))
            s[k] = np.clip(c * (tint if k == "bar" else 1.0), 0, 255)
    if t >= 2:   # gradients across the bar (and sometimes the track)
        s["p"]["grad"] = 0.9
    if t >= 3:   # textures / patterns
        s["p"].update(stripes=0.5, texture=0.6, metal=0.4)
        s["sparkle"] = rng.random() < 0.5
    if t >= 4:   # wild colours, low contrast vs the track, glowing edges
        s["p"]["extreme"] = 0.6
        s["track"] = rand_color(rng, True) * rng.uniform(0.3, 1.0)
        if rng.random() < 0.6:
            s["bar"] = np.clip(s["track"] + rng.uniform(-40, 40, 3), 0, 255)
        else:
            s["bar"] = rand_color(rng, True)
        s["fish_col"] = rand_color(rng, True)
        s["glow"] = rand_color(rng, True)
    return s


def real_like(s: dict, rng, variant: str | None = None) -> None:
    """Presets copied from what real rods look like (Flimsy Rod, Astraeus Serenade),
    with colours jittered so they don't become templates."""
    j = lambda c, a=18: np.clip(np.float32(c) + rng.uniform(-a, a, 3), 0, 255)  # noqa: E731
    H = s["H"]
    s["b0"], s["b1"] = int(rng.uniform(0.50, 0.56) * H), int(rng.uniform(0.80, 0.86) * H)
    s["fish_shape"], s["fish_w"] = "line", int(rng.integers(4, 8))
    s["fish_col"] = j([90, 65, 55], 15)                  # navy line
    s["over_top"] = int(rng.integers(4, 14))
    s["over_bot"] = int(rng.integers(2, 10))
    s["dark_out"], s["arrows"], s["rounded"] = True, True, False
    s["translucent"] = 1.0
    if variant == "plain" or (variant is None and rng.random() < 0.5):   # plain: dark track, white bar, grey arrows
        s["track"], s["track_alpha"] = j([25, 30, 40], 12), float(rng.uniform(0.6, 0.85))
        s["bar"] = j([240, 240, 240], 12)
        s["arrow_col"] = j([120, 120, 120], 20)
        s["bar_w"] = rng.uniform(0.18, 0.3) * (s["x1"] - s["x0"])
        s["top_dot"] = None
    else:                    # astraeus-like: purple track + wide purple bar, gold/purple arrows
        s["track"], s["track_alpha"] = j([70, 35, 50], 15), float(rng.uniform(0.75, 0.95))
        s["bar"] = j([110, 50, 75], 15)
        s["arrow_col"] = j([90, 200, 230], 20)
        s["bar_w"] = rng.uniform(0.5, 0.72) * (s["x1"] - s["x0"])
        s["border"], s["arcs"] = True, True
        s["top_dot"] = j([90, 220, 240], 15)
        s["sparkle"] = True
    s["x0"], s["x1"] = 0, s["W"]
    s["p"] = dict(s["p"], grad=min(s["p"]["grad"], 0.2), stripes=0.0, metal=0.0, texture=0.0,
                  hide_fish=min(s["p"]["hide_fish"], 0.1))


def render(s: dict, bar_l: float, bar_r: float, fish: float | None, rng,
           t: float = 0.0, hint_alpha: float = 0.0) -> np.ndarray:
    """Render one frame of skin s. bar_l/bar_r/fish in 0..1 of the full width."""
    p, W, H = s["p"], s["W"], s["H"]
    img = np.zeros((H, W, 3), np.float32)
    draw_world(img, np.random.default_rng(s["world_seed"]), p)
    trng = np.random.default_rng(s["track_seed"])
    b0, b1, x0, x1 = s["b0"], s["b1"], s["x0"], s["x1"]
    if s.get("arcs"):
        cx = W // 2 + int(trng.integers(-40, 40))
        col = (s["track"] * 1.8 + 40).clip(0, 255).tolist()
        for r in (int(H * 0.9), int(H * 1.2)):
            cv2.circle(img, (cx, b1), r, col, 1, cv2.LINE_AA)
    if s["spiky"]:
        draw_spiky(img, b0, b1, x0, x1, trng, s["frame_col"])
    fill_rect(img, x0, b0, x1, b1, s["track"], trng, p, alpha=s["track_alpha"])
    if s.get("border"):
        cv2.rectangle(img, (x0, b0), (x1 - 1, b1 - 1), (s["track"] * 1.7 + 30).clip(0, 255).tolist(), 1)
    if s["segments"]:
        for k in range(1, s["segments"]):
            xx = int(x0 + (x1 - x0) * k / s["segments"])
            cv2.line(img, (xx, b0), (xx, b1 - 1), (s["track"] * 0.4).tolist(), 2)
            if s["dots"]:
                cv2.circle(img, (xx + 6, (b0 + b1) // 2), 2, (s["track"] * 1.6 + 30).clip(0, 255).tolist(), -1)
    fx = None if fish is None else fish * W
    hide = rng.random() < p["hide_fish"]
    fish_args = None
    if fx is not None:
        y_top = b0 - s["over_top"]
        y_bot = b1 + s["over_bot"] - 1
        fish_args = (fx, max(0, y_top), min(H - 1, y_bot), s["fish_w"], s["fish_col"], s["fish_shape"])
    # player bar (dims when the fish is outside it, on rods that do that)
    bl, br = bar_l * W, bar_r * W
    bar_col = s["bar"]
    if s.get("dark_out") and fx is not None and not (bl <= fx <= br):
        bar_col = s["bar"] * 0.3 + s["track"] * 0.5
    brng = np.random.default_rng(s["bar_seed"])
    if s["rounded"]:
        r = max(1, (b1 - b0) // 2)
        mask = np.zeros((H, W), np.uint8)
        cv2.rectangle(mask, (int(bl) + r, b0), (int(br) - r, b1 - 1), 255, -1)
        cv2.circle(mask, (int(bl) + r, (b0 + b1) // 2), r, 255, -1)
        cv2.circle(mask, (int(br) - r, (b0 + b1) // 2), r, 255, -1)
        tmp = img.copy()
        fill_rect(tmp, bl, b0, br, b1, bar_col, brng, p, alpha=s["translucent"])
        m = mask.astype(bool)
        img[m] = tmp[m]
    else:
        fill_rect(img, bl, b0, br, b1, bar_col, brng, p, alpha=s["translucent"])
    if s.get("border"):
        cv2.rectangle(img, (int(bl), b0), (int(br), b1 - 1), (bar_col * 1.5 + 40).clip(0, 255).tolist(), 1)
    if s.get("glow") is not None:
        g = np.zeros_like(img)
        cv2.rectangle(g, (int(bl), b0), (int(br), b1 - 1), s["glow"].tolist(), 2)
        img += cv2.GaussianBlur(g, (0, 0), 3) * 1.5
    if s["arrows"]:
        draw_arrows(img, int(bl), int(br), b0, b1, brng, s.get("arrow_col"))
    if s.get("sparkle"):
        sx = int(rng.uniform(bl, br))
        sy = (b0 + b1) // 2
        for d, ln in (((1, 0), 22), ((0, 1), 12)):
            cv2.line(img, (sx - d[0] * ln, sy - d[1] * ln), (sx + d[0] * ln, sy + d[1] * ln), (255, 235, 245), 2)
    if fx is not None and not hide:
        draw_fish(img, *fish_args, rng=np.random.default_rng(s["bar_seed"]))
        if s.get("top_dot") is not None:
            cv2.circle(img, (int(fx), max(3, fish_args[1] - 2)), 5, s["top_dot"].tolist(), -1, cv2.LINE_AA)
    if fx is not None and hide:
        # drawn after the bar: visible only where it sticks out above/below the band
        tmp = img.copy()
        draw_fish(tmp, *fish_args, rng=np.random.default_rng(s["bar_seed"]))
        img[:b0] = tmp[:b0]
        img[b1:] = tmp[b1:]
        if not (bl <= fx <= br):
            img[b0:b1] = tmp[b0:b1]
    if s["hint"] and hint_alpha > 0:
        tmp = img.clip(0, 255).astype(np.uint8)
        cv2.putText(tmp, "Click & Hold Anywhere!", (int(W * 0.33), max(10, b0 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        img = img * (1 - hint_alpha) + tmp.astype(np.float32) * hint_alpha
    if s["texts"] and rng.random() < 0.35:  # catch / bait messages crossing the strip
        tmp = img.clip(0, 255).astype(np.uint8)
        words = ["You just caught a Salmon at 6.4kg!", "Your hook still has the Larva on it...",
                 "+75% Progress Speed", "A Red Snapper!", "Mutation: Shiny"]
        txt = str(rng.choice(words))
        y = int(rng.integers(8, H - 2))
        x = int(rng.integers(0, W // 2))
        col = rand_color(rng).tolist()
        cv2.putText(tmp, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.4, 0.8), (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(tmp, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, rng.uniform(0.4, 0.8), col, 1, cv2.LINE_AA)
        img = tmp.astype(np.float32)
    if rng.random() < p["particles"]:
        particles(img, rng, int(rng.integers(5, 60)), s["ext"])
    if rng.random() < p["flicker"]:
        img *= rng.uniform(0.75, 1.25)
    out = img.clip(0, 255).astype(np.uint8)
    if rng.random() < p["blur"]:
        k = int(rng.integers(2, 9))
        ker = np.zeros((1, k), np.float32)
        ker[0] = 1 / k
        out = cv2.filter2D(out, -1, ker)
    if rng.random() < p["rescale"]:
        f = rng.uniform(0.35, 0.8)
        out = cv2.resize(cv2.resize(out, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), (W, H),
                         interpolation=cv2.INTER_LINEAR)
    if rng.random() < p["jpeg"]:
        q = int(rng.integers(35, 90))
        out = cv2.imdecode(cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)
    return out


MAKER_BASE = 20         # sample(level=20+t) = Flimsy auto-maker frame in theme T<t>


TWIN_BASE = 30          # sample(level=30+i) = twin of TWIN_RODS[i] (T0)
TWIN_THEME = 60         # sample(level=60+t) = twin of a random rod in theme T<t>
_TR: list | None = None


def twin_rods() -> list:
    global _TR
    if _TR is None:
        from .twins import twin_rods as tr
        _TR = sorted(tr())
    return _TR


HARD_BASE = 90          # sample(level=90) = hard frame: wide bar + unusual track, often tilted


def hard_sample(rng):
    """Wide bars (55-88 % of the track) on level-4 style tracks, 60 % of them rotated by up
    to +-5 degrees (tilted strips like Onirifalx's). Labels are the bar/fish columns at the
    band's centre row, which a rotation about that row barely moves."""
    import cv2
    s = make_skin(rng, 4)
    s["bar_w"] = rng.uniform(0.55, 0.88) * (s["x1"] - s["x0"])
    img, lab = sample(rng, 4, skin=s)
    lab["level"] = HARD_BASE
    if rng.random() < 0.6:
        H, W = img.shape[:2]
        cy = (s["b0"] + s["b1"]) / 2
        M = cv2.getRotationMatrix2D((W / 2, cy), float(rng.uniform(-5, 5)), 1.0)
        img = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    return img, lab


def sample(rng, level: int, skin: dict | None = None):
    if level == HARD_BASE and skin is None:
        return hard_sample(rng)
    if level >= TWIN_BASE and skin is None:
        from .twins import compose as tc
        rods = twin_rods()
        if level >= TWIN_THEME:
            return tc(rng, rods[int(rng.integers(len(rods)))], level - TWIN_THEME)
        return tc(rng, rods[level - TWIN_BASE])
    if level >= MAKER_BASE and skin is None:
        from .flimsy import compose
        return compose(rng, level - MAKER_BASE)
    s = skin or (theme_skin(rng, level - THEME_BASE) if level >= THEME_BASE else make_skin(rng, level))
    span0, span1 = s["x0"] / s["W"], s["x1"] / s["W"]
    bw = s["bar_w"] / s["W"]
    bl = rng.uniform(span0, span1 - bw)
    fish = None if rng.random() < s["p"]["no_fish"] else rng.uniform(span0 + 0.005, span1 - 0.005)
    img = render(s, bl, bl + bw, fish, rng, hint_alpha=rng.uniform(0, 1) if rng.random() < 0.3 else 0)
    return img, {"bar_l": bl, "bar_r": bl + bw, "fish": fish, "fish_vis": fish is not None,
                 "progress": float(rng.uniform(0, 1)), "level": level}


# ------------------------------------------------------------------ sequences
def sequence(rng, level: int, n: int = 240, fps: float = 60.0, hold_policy: str = "random",
             fish_style: str | None = None):
    """A clip with realistic motion. Bar: hold accelerates right, release falls left
    (bounded, small bounce). Fish: smooth wander with bursts/fakes. Returns
    (frames, labels, hold[]) where hold[i] is the input applied before frame i."""
    s = make_skin(rng, level)
    W = s["W"]
    span0, span1 = s["x0"] / W, s["x1"] / W
    bw = s["bar_w"] / W
    dt = 1 / fps
    x, v = rng.uniform(span0, span1 - bw), 0.0
    f = rng.uniform(span0 + 0.05, span1 - 0.05)
    fv, ftarget = 0.0, f
    acc = rng.uniform(1.2, 3.0)
    hold, frames, labels, holds = False, [], [], []
    next_switch = 0
    style = fish_style or str(rng.choice(["steady", "bursts", "fakes", "erratic"]))
    hint_until = int(fps * rng.uniform(0.3, 1.2)) if s["hint"] else 0
    for i in range(n):
        if hold_policy == "random":
            if i >= next_switch:
                hold = not hold
                next_switch = i + int(rng.integers(4, 25))
        elif hold_policy == "follow":
            hold = (x + bw / 2) < f
        elif hold_policy == "probe":
            hold = (i // 9) % 2 == 0 if i < 36 else (x + bw / 2) < f
        a = acc if hold else -acc
        v = v + a * dt
        x = x + v * dt
        if x < span0:
            x, v = span0, -v * 0.2
        if x > span1 - bw:
            x, v = span1 - bw, -v * 0.2
        # fish
        if rng.random() < {"steady": 0.01, "bursts": 0.03, "fakes": 0.05, "erratic": 0.15}[style]:
            ftarget = rng.uniform(span0 + 0.02, span1 - 0.02)
        k = {"steady": 2.0, "bursts": 6.0 if rng.random() < 0.2 else 1.5, "fakes": 4.0, "erratic": 8.0}[style]
        fv = fv + (k * (ftarget - f) - 2.5 * fv) * dt * 4
        f = float(np.clip(f + fv * dt, span0 + 0.003, span1 - 0.003))
        img = render(s, x, x + bw, f, rng, t=i * dt,
                     hint_alpha=max(0.0, 1 - i / hint_until) if hint_until else 0)
        frames.append(img)
        labels.append({"bar_l": x, "bar_r": x + bw, "fish": f, "fish_vis": True, "level": level})
        holds.append(hold)
    return frames, labels, np.array(holds)


# ------------------------------------------------------------------ cli
def contact_sheet(n: int = 8, seed: int = 0, real: list[np.ndarray] | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rows = []
    font = cv2.FONT_HERSHEY_SIMPLEX
    for lv in sorted(LEVELS):
        for _ in range(n // 2):
            pair = []
            for _ in range(2):
                img, lab = sample(rng, lv)
                pair.append(annotate_label(img, lab))
            row = np.hstack([pair[0], np.full((H0, 6, 3), 40, np.uint8), pair[1]])
            cv2.putText(row, f"L{lv}", (4, 14), font, 0.5, (0, 255, 255), 1)
            rows.append(row)
    if real:
        for i in range(0, len(real) - 1, 2):
            a = cv2.resize(real[i], (W0, H0))
            b = cv2.resize(real[i + 1], (W0, H0))
            row = np.hstack([a, np.full((H0, 6, 3), 40, np.uint8), b])
            cv2.putText(row, "REAL", (4, 14), font, 0.5, (0, 0, 255), 1)
            rows.append(row)
    sep = [np.vstack([r, np.full((4, r.shape[1], 3), 40, np.uint8)]) for r in rows]
    return np.vstack(sep)


def annotate_label(img, lab, thick=1):
    out = img.copy()
    W, H = out.shape[1], out.shape[0]
    cv2.rectangle(out, (int(lab["bar_l"] * W), 1), (int(lab["bar_r"] * W), H - 2), (0, 255, 0), thick)
    if lab.get("fish") is not None:
        x = int(lab["fish"] * W)
        cv2.line(out, (x, H - 8), (x, H - 1), (255, 0, 255), 2)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m deepline.ai.synth")
    ap.add_argument("cmd", choices=["sheet", "clip"])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "docs" / "ai-eval" / "synth_sheet.png"))
    a = ap.parse_args(argv)
    if a.cmd == "sheet":
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(a.out, contact_sheet(a.n))
        print(a.out)
    else:
        rng = np.random.default_rng(1)
        fr, lab, hold = sequence(rng, 3)
        d = OUT / "clip_demo"
        d.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(fr):
            cv2.imwrite(str(d / f"r_{i:05d}.jpg"), f)
        (d / "labels.json").write_text(json.dumps({"labels": lab, "hold": hold.tolist()}))
        print(d)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
