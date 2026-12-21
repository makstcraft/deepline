"""Render RL episode snapshots (snap_*.json) to GIFs + a review strip for the overseer.

    python -m deepline.ai.rlviz <run> [--last 4]

Writes data/rl/runs/<run>/review/*.gif and a PNG timeline per snapshot:
bar (teal), true fish (orange), seen fish (white), hold (bar under the strip),
progress (line). Reward hacking shows up here: jittery hold patterns, the bar
parked on a wall, progress flat while 'inside' rewards accrue.
"""
from __future__ import annotations

import json
import sys

import numpy as np
from PIL import Image, ImageDraw

from .rlsim import RL

TEAL, TEAL_L, ORANGE, BG, PANEL, DIM = (30, 127, 138), (126, 227, 214), (255, 122, 69), (6, 18, 26), (11, 28, 38), (125, 154, 165)


def gif(trace, path, w=480):
    frames = []
    for f in trace["frames"][::2]:
        im = Image.new("RGB", (w, 70), BG)
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((8, 14, w - 8, 44), 6, fill=PANEL)
        x0 = 8 + f["bl"] * (w - 16)
        d.rounded_rectangle((x0, 16, x0 + f["bw"] * (w - 16), 42), 5, outline=TEAL_L, width=2)
        fx = 8 + f["f"] * (w - 16)
        d.ellipse((fx - 6, 24, fx + 6, 34), fill=ORANGE)
        sx = 8 + f["fs"] * (w - 16)
        d.ellipse((sx - 2, 8, sx + 2, 12), fill=(230, 240, 240))
        d.rectangle((8, 52, 8 + max(0, min(1, f["pr"])) * (w - 16), 56), fill=TEAL_L if f["pr"] > 0.3 else ORANGE)
        d.text((8, 58), "HOLD" if f["a"] else "release", fill=TEAL_L if f["a"] else DIM)
        frames.append(im)
    if frames:
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=66, loop=0)


def timeline(trace, path, w=900, h=160):
    fr = trace["frames"]
    n = len(fr)
    im = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(im)
    X = lambda i: 10 + i / max(1, n - 1) * (w - 20)
    Y = lambda v: 10 + (1 - v) * (h - 50)
    for i in range(n - 1):
        f, g = fr[i], fr[i + 1]
        d.line((X(i), Y(f["bl"]), X(i + 1), Y(g["bl"])), fill=TEAL, width=1)
        d.line((X(i), Y(f["bl"] + f["bw"]), X(i + 1), Y(g["bl"] + g["bw"])), fill=TEAL, width=1)
        d.line((X(i), Y(f["f"]), X(i + 1), Y(g["f"])), fill=ORANGE, width=2)
        d.line((X(i), Y(f["pr"]), X(i + 1), Y(g["pr"])), fill=DIM, width=1)
        if f["a"]:
            d.line((X(i), h - 30, X(i + 1), h - 30), fill=TEAL_L, width=6)
    sw = sum(1 for i in range(1, n) if fr[i]["a"] != fr[i - 1]["a"])
    ins = np.mean([f["in"] for f in fr])
    end = fr[-1].get("end", "running")
    d.text((10, h - 18), f"L{trace['level']}{' real' if trace['real'] else ''}  {n / 30:.1f}s  inside {ins:.0%}  "
                         f"switches/s {sw / (n / 30):.1f}  end: {end}", fill=(220, 236, 239))
    im.save(path)
    return {"secs": round(n / 30, 1), "inside": round(float(ins), 3), "switch_s": round(sw / (n / 30), 2), "end": end}


def main(argv=None):
    a = argv or sys.argv[1:]
    run = RL / "runs" / a[0]
    last = int(a[a.index("--last") + 1]) if "--last" in a else 4
    out = run / "review"
    out.mkdir(exist_ok=True)
    snaps = sorted(run.glob("snap_*.json"))[-last:]
    res = {}
    for s in snaps:
        t = json.loads(s.read_text())
        gif(t, out / (s.stem + ".gif"))
        res[s.stem] = timeline(t, out / (s.stem + ".png"))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
