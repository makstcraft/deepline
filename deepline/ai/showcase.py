"""Showcase images for the AI work -> docs/showcase/ (PIL + OpenCV, app colours).

    python -m deepline.ai.showcase [--model models/reelnet.onnx] [--run runs/<dir>]

Fonts: the app's Fredoka/Geist are bundled as woff2, which PIL can't be relied
on to read, so this uses Segoe UI (Windows) in the same palette.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import dataset as ds
from . import synth

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "showcase"
PAGE, PANEL, CARD, BORDER = "#06121a", "#0b1c26", "#102733", "#1c3a48"
TEXT, MUTED, TEAL, TEAL_L, ORANGE, CORAL, CREAM, MYTH, LEG = (
    "#e6f1f2", "#86a3ad", "#1e7f8a", "#7ee3d6", "#ff7a45", "#ff9a7a", "#f3ead8", "#ff5fa2", "#ffb347")


def font(size, bold=False):
    for name in (("seguisb.ttf", "segoeuib.ttf") if bold else ("segoeui.ttf",)):
        try:
            return ImageFont.truetype(f"C:/Windows/Fonts/{name}", size)
        except Exception:
            pass
    return ImageFont.load_default()


def hexbgr(h):
    h = h.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


def canvas(w, h, title, sub=None):
    im = Image.new("RGB", (w, h), PAGE)
    d = ImageDraw.Draw(im)
    d.text((28, 20), title, fill=TEXT, font=font(30, True))
    if sub:
        d.text((28, 60), sub, fill=MUTED, font=font(16))
    return im, d


def paste_bgr(im, arr, xy):
    im.paste(Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)), xy)


def tag(d, xy, text, col):
    f = font(14, True)
    x, y = xy
    w = d.textlength(text, font=f) + 16
    d.rounded_rectangle((x, y, x + w, y + 22), 8, fill=col)
    d.text((x + 8, y + 3), text, fill=PAGE, font=f)


def draw_label(img, lab, col=(126, 227, 214), fish_col=(69, 122, 255), thick=2):
    out = img.copy()
    h, w = out.shape[:2]
    if lab.get("bar_l") is not None:
        cv2.rectangle(out, (int(lab["bar_l"] * w), 2), (int(lab["bar_r"] * w), h - 3), col, thick)
    if lab.get("fish") is not None:
        x = int(lab["fish"] * w)
        cv2.line(out, (x, 0), (x, h), fish_col, thick)
    return out


def ladder():
    rng = np.random.default_rng(11)
    W, cols = 348, 3
    im, d = canvas(60 + cols * (W + 12), 140 + 5 * 74, "Curriculum ladder",
                   "Synthetic reel strips per difficulty level (exact labels drawn: teal = bar, orange = fish)")
    names = {1: "L1 easy", 2: "L2 shapes", 3: "L3 hard", 4: "L4 brutal", 5: "L5 chaos"}
    for r, lv in enumerate(range(1, 6)):
        y = 100 + r * 74
        d.text((28, y + 18), names[lv], fill=TEAL_L, font=font(16, True))
        for c in range(cols):
            img, lab = synth.sample(rng, lv)
            sm = cv2.resize(draw_label(img, lab), (W - 110 if c == 0 else W, 49))
            paste_bgr(im, sm, (138 + c * (W + 4) if c else 138, y))
    im.save(OUT / "01_curriculum_ladder.png")


def synth_vs_real():
    rng = np.random.default_rng(5)
    im, d = canvas(1460, 120 + 6 * 64, "Synthetic vs real",
                   "Left: generator (real-like presets + random skins). Right: real recordings from the training rods.")
    real = []
    for rod in ("Flimsy_Rod", "Astraeus_Serenade"):
        labs = ds.load_labels(rod)
        cm = {c.path.name: c for c in ds.clips(rod)}
        ks = [k for k, r in sorted(labs.items()) if r.get("status") == "auto"]
        for k in ks[::max(1, len(ks) // 3)][:3]:
            real.append(cm[k[0]].frame(k[1]))
    for r in range(6):
        y = 100 + r * 64
        s = synth.make_skin(rng, int(rng.integers(2, 5)))
        if r % 2 == 0:
            synth.real_like(s, rng)
        img = synth.render(s, 0.3, 0.3 + s["bar_w"] / s["W"], rng.uniform(0.1, 0.9), rng)
        paste_bgr(im, cv2.resize(img, (696, 58)), (28, y))
        if r < len(real):
            paste_bgr(im, cv2.resize(real[r], (696, 58)), (736, y))
    tag(d, (28, 76), "SYNTHETIC", TEAL_L)
    tag(d, (736, 76), "REAL", ORANGE)
    st1 = json.loads((ROOT / "docs/ai-eval/realism_stats_v1.json").read_text())
    st2 = json.loads((ROOT / "docs/ai-eval/realism_stats_v2.json").read_text())
    txt = "colour-histogram distance to real (lower = closer)  " + "   ".join(
        f"L{lv}: {st1[f'L{lv}']['hist_bhattacharyya_vs_real']:.2f} -> {st2[f'L{lv}']['hist_bhattacharyya_vs_real']:.2f}"
        for lv in range(1, 6))
    d.text((28, 100 + 6 * 64 - 4), txt, fill=MUTED, font=font(14))
    im.save(OUT / "02_synthetic_vs_real.png")


def curves(run_dir: Path | None):
    if run_dir is None:
        return
    ev = [json.loads(l) for l in (run_dir / "log.jsonl").read_text().splitlines()]
    eps = [e for e in ev if e.get("event") == "epoch"]
    if not eps:
        return
    W, H, x0, y0, pw, ph = 1200, 560, 80, 110, 1060, 380
    im, d = canvas(W, H, "Training curves", f"{run_dir.name}: synthetic accuracy per level, real validation (2 Flimsy Rod reels, auto labels); dashes = level changes")
    d.rectangle((x0, y0, x0 + pw, y0 + ph), outline=BORDER)
    n = len(eps)
    X = lambda i: x0 + int(i / max(1, n - 1) * pw)  # noqa: E731
    Y = lambda v: y0 + ph - int(v * ph)  # noqa: E731
    for v in (0.25, 0.5, 0.75, 1.0):
        d.line((x0, Y(v), x0 + pw, Y(v)), fill=PANEL)
        d.text((x0 - 44, Y(v) - 9), f"{int(v * 100)}%", fill=MUTED, font=font(13))
    cols = {"1": "#2b6170", "2": TEAL, "3": TEAL_L, "4": LEG, "5": CORAL}
    for lv, c in cols.items():
        pts = [(X(i), Y(e["synth"][lv])) for i, e in enumerate(eps)]
        d.line(pts, fill=c, width=2)
    pts = [(X(i), Y(e["val"].get("within", 0))) for i, e in enumerate(eps)]
    d.line(pts, fill=MYTH, width=4)
    last = None
    for i, e in enumerate(eps):
        if last is not None and e["level"] != last:
            for yy in range(y0, y0 + ph, 8):
                d.line((X(i), yy, X(i), yy + 4), fill=MUTED)
            d.text((X(i) + 3, y0 + 4), f"L{e['level']}", fill=MUTED, font=font(12))
        last = e["level"]
    lx = x0
    for lv, c in cols.items():
        d.line((lx, H - 34, lx + 22, H - 34), fill=c, width=3)
        d.text((lx + 28, H - 43), f"synthetic L{lv}", fill=TEXT, font=font(14))
        lx += 140
    d.line((lx, H - 34, lx + 22, H - 34), fill=MYTH, width=4)
    d.text((lx + 28, H - 43), "real validation", fill=TEXT, font=font(14))
    im.save(OUT / "03_training_curves.png")


def predictions(model_path):
    from .fusion import OnnxModel
    m = OnnxModel(Path(model_path))
    im, d = canvas(1460, 130 + 3 * 4 * 54, "Model on real frames",
                   "Magenta = model bar + fish. Blade of Glop is the unseen rod (never trained on, never used for selection).")
    y = 96
    for rod in ("Flimsy_Rod", "Astraeus_Serenade", "Blade_of_Glop"):
        labs = ds.load_labels(rod)
        cm = {c.path.name: c for c in ds.clips(rod)}
        ks = [k for k, r in sorted(labs.items()) if r.get("status") in ("auto", "unsure", "manual")]
        tag(d, (28, y), rod.replace("_", " ") + (" (unseen)" if rod == "Blade_of_Glop" else ""),
            ORANGE if rod == "Blade_of_Glop" else TEAL_L)
        y += 28
        for j, k in enumerate(ks[len(ks) // 10::max(1, len(ks) // 4)][:4]):
            f = cm[k[0]].frame(k[1])
            o = m(f)
            lab = {"bar_l": o[0], "bar_r": o[1], "fish": o[2] if o[3] > 0.5 else None}
            a = draw_label(f, lab, (255, 0, 255), (255, 0, 255))
            cv2.putText(a, f"conf {o[4]:.2f}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            paste_bgr(im, cv2.resize(a, (696, 49)), (28 + (j % 2) * 712, y + (j // 2) * 54))
        y += 2 * 54 + 8
    im.save(OUT / "04_predictions_per_rod.png")


def gifs(model_path):
    from .fusion import OnnxModel
    m = OnnxModel(Path(model_path))
    for rod in ("Flimsy_Rod", "Astraeus_Serenade", "Blade_of_Glop"):
        labs = ds.load_labels(rod)
        cl = ds.clips(rod)
        rid = ds.reel_ids(labs)
        reels = {}
        for k, r in sorted(labs.items()):
            if r.get("status") != "noreel":
                reels.setdefault(rid.get(k), []).append(k)
        if not reels:
            continue
        keys = max(reels.values(), key=len)[:150:2]
        cm = {c.path.name: c for c in cl}
        frames = []
        for k in keys:
            f = cm[k[0]].frame(k[1])
            o = m(f)
            a = draw_label(f, {"bar_l": o[0], "bar_r": o[1], "fish": o[2] if o[3] > 0.5 else None},
                           (255, 0, 255), (255, 0, 255))
            frames.append(Image.fromarray(cv2.cvtColor(cv2.resize(a, (464, 65)), cv2.COLOR_BGR2RGB)))
        frames[0].save(OUT / f"05_tracking_{rod}.gif", save_all=True, append_images=frames[1:],
                       duration=66, loop=0)


def breakdown():
    rep = ds.report()
    sp = ds.split()
    im, d = canvas(980, 140 + 60 * len(rep), "Real dataset", "Frames per rod by label status; reels split for validation")
    cols = {"auto": TEAL_L, "manual": CREAM, "unsure": LEG, "noreel": "#2b6170"}
    maxf = max(v["frames"] for v in rep.values())
    for i, (rod, v) in enumerate(rep.items()):
        y = 110 + i * 60
        role = "HOLD-OUT (final eval only)" if rod in sp.get("holdout", []) else \
            ("train + 2 validation reels" if rod in sp.get("val_reels", {}) else "train")
        d.text((28, y), rod.replace("_", " "), fill=TEXT, font=font(17, True))
        d.text((28, y + 24), role, fill=MUTED, font=font(13))
        x = 300
        for k, c in cols.items():
            n = v.get(k, 0)
            w = int(n / maxf * 600)
            if w:
                d.rectangle((x, y + 4, x + w, y + 34), fill=c)
                if w > 40:
                    d.text((x + 4, y + 10), str(n), fill=PAGE, font=font(13, True))
            x += w
    x = 300
    for k, c in cols.items():
        d.rectangle((x, 82, x + 14, 96), fill=c)
        d.text((x + 20, 80), k, fill=TEXT, font=font(14))
        x += 110
    im.save(OUT / "06_dataset.png")


def worst():
    fs = sorted(glob.glob(str(ROOT / "docs/ai-eval/worst_*.png")))[:12]
    if not fs:
        return
    im, d = canvas(1460, 110 + 6 * 112, "Worst frames (PROVISIONAL)",
                   "Blade of Glop vs auto labels. Green = label, teal = classical, magenta = model.")
    for i, f in enumerate(fs):
        a = cv2.imread(f)
        paste_bgr(im, cv2.resize(a, (696, 98)), (28 + (i % 2) * 712, 96 + (i // 2) * 112))
    im.save(OUT / "07_worst_frames.png")


def speed(numbers: dict):
    im, d = canvas(900, 130 + 70 * len(numbers), "Speed", "Measured on this PC (onnxruntime CPU, 2 threads; detector loop on replayed frames)")
    mx = max(numbers.values())
    for i, (k, v) in enumerate(numbers.items()):
        y = 100 + i * 70
        d.text((28, y + 8), k, fill=TEXT, font=font(16))
        w = int(v / mx * 520)
        d.rounded_rectangle((300, y, 300 + w, y + 36), 8, fill=TEAL_L if "target" not in k else BORDER)
        d.text((310 + w, y + 8), f"{v:.0f}/s", fill=TEXT, font=font(16, True))
    im.save(OUT / "08_speed.png")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "reelnet.onnx"))
    ap.add_argument("--run")
    ap.add_argument("--speed", help='json, e.g. {"model": 322}')
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    ladder()
    synth_vs_real()
    curves(Path(a.run) if a.run else None)
    breakdown()
    if Path(a.model).exists():
        predictions(a.model)
        gifs(a.model)
    worst()
    if a.speed:
        speed(json.loads(a.speed))
    print("written to", OUT)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
