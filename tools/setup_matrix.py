"""Offline check of other screen setups: replay recorded strips inside synthetic client frames.

Run: .venv\\Scripts\\python tools\\setup_matrix.py

For each client size (1280x720 ... 2560x1440, plus this PC's 3440x1417) and two guesses of how
Fisch scales its UI ("h": with the window height, centred; "w": with the window width), a
client frame is built: game texture + a recorded Flimsy strip + its progress bar (+ for the
catch check, a recorded strip that shows the catch line), all placed RELATIVE to the client
area the way they sit on the recording PC. Windows scaling (125 % / 150 %) does not change
the physical client pixels Roblox renders and Deepline captures (the process is per-monitor
DPI aware, set first thing in main()), so it is covered by the physical sizes: 1920x1080 at
150 % = 1920x1080 here.

Checks per setup:
  calib_here  a box calibrated on this setup passes reelfind.box_ok (whole strip + progress)
  carried     the box calibrated on 3440x1417 (stored relative) is found again by locate
              and the result holds the whole bar
  progress    progress_visible on the progress box (and not on plain texture)
  catch_ocr   the catch line, scaled like the UI, is read as "caught" by Windows OCR
Writes docs/ai-eval/setup_matrix.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deepline import reelfind  # noqa: E402

REAL = ROOT / "data" / "ai" / "real"
CLIP = REAL / "Flimsy_Rod" / "20261210-164913"
CATCH = REAL / "Cerebra" / "20261210-211057_Cerebra" / "r_00000.jpg"
# geometry on the recording PC (client 3440x1417; recordings are at half scale = 1720x708)
STORED = {"rx": 0.29797, "ry": 0.76111, "rw": 0.40436, "rh": 0.13611}
PROGRESS = {"rx": 0.38693, "ry": 0.91895, "rw": 0.22645, "rh": 0.01372}
BASE = (3440, 1417)
SIZES = [(1280, 720), (1600, 900), (1920, 1080), (2560, 1440), (3440, 1417)]
TEX = None


def texture(W, H):
    global TEX
    if TEX is None:
        TEX = cv2.imread(str(ROOT / "tests" / "fixtures" / "badbox_cut_bottom.png"))[20:120, :]
    t = TEX
    return np.tile(t, (H // t.shape[0] + 1, W // t.shape[1] + 1, 1))[:H, :W].copy()


def place(r, W, H, model):
    """Recording-PC relative box -> relative box on a W x H client under a UI-scale model.
    Positions are kept relative to the client centre (x) and bottom (y); sizes scale with the
    window height ("h") or width ("w")."""
    bw, bh = BASE
    s = (H / bh) if model == "h" else (W / bw)
    w_px, h_px = r["rw"] * bw * s, r["rh"] * bh * s
    cx_off = (r["rx"] + r["rw"] / 2 - 0.5) * bw * s            # from the centre, scaled
    cy_off = (1.0 - (r["ry"] + r["rh"] / 2)) * bh * s           # from the bottom, scaled
    cx, cy = W / 2 + cx_off, H - cy_off
    return {"rx": (cx - w_px / 2) / W, "ry": (cy - h_px / 2) / H, "rw": w_px / W, "rh": h_px / H}


def px(r, W, H):
    return int(round(r["rx"] * W)), int(round(r["ry"] * H)), int(round(r["rw"] * W)), int(round(r["rh"] * H))


def frame(W, H, model, i=300):
    full = texture(W, H)
    strip = cv2.imread(str(CLIP / f"r_{i:05d}.jpg"))
    prog = cv2.imread(str(CLIP / f"p_{i:05d}.jpg"))
    box = place(STORED, W, H, model)
    x, y, w, h = px(box, W, H)
    s = cv2.resize(strip, (w, h))
    e = h // 3
    s = cv2.copyMakeBorder(s, e, e, 0, 0, cv2.BORDER_REFLECT)
    y0, y1 = max(0, y - e), min(H, y + h + e)
    full[y0:y1, x:x + w] = s[y0 - (y - e):y0 - (y - e) + (y1 - y0)]
    pb = place(PROGRESS, W, H, model)
    x, y, w, h = px(pb, W, H)
    full[y:y + h, x:x + w] = cv2.resize(prog, (w, h))
    return full, box, pb


def holds_bar(new, box, H):
    """new box contains the pasted strip's bar rows (band 0.54-0.83 of the strip)."""
    _, y, _, h = px(box, 1, H)
    bt, bb = box["ry"] * H + 0.54 * box["rh"] * H, box["ry"] * H + 0.83 * box["rh"] * H
    return new["ry"] * H < bt and (new["ry"] + new["rh"]) * H > bb


def main() -> int:
    if not (ROOT / "tests" / "fixtures" / "badbox_cut_bottom.png").exists():
        print("SKIP: tests/fixtures (game screenshots) are not in this repository")
        return 1
    from tests.test_reelfind import _model
    from deepline import catchtext
    m = _model()
    if m is None:
        print("no model file")
        return 1
    out = []
    for model in ("h", "w"):
        for W, H in SIZES:
            full, box, pb = frame(W, H, model)
            row = {"size": f"{W}x{H}", "ui_scale": model}
            ok, why, c = reelfind.box_ok(full, box, m, None, pb)
            row["calib_here"] = ok or why
            new, conf = reelfind.locate(full, STORED, m, None, PROGRESS)
            if new is None:
                row["carried"] = f"not found (best conf {conf:.2f})"
            else:
                wr = new["rw"] / box["rw"]
                row["carried"] = True if holds_bar(new, box, H) and 0.9 <= wr <= 1.1 else \
                    f"width {wr:.2f}x of the strip" if holds_bar(new, box, H) else f"box {new} misses the bar"
            pim = reelfind._crop(full, 0, 0, {"rx": pb["rx"], "ry": pb["ry"] - pb["rh"] * 0.5,
                                              "rw": pb["rw"], "rh": pb["rh"] * 2})
            neg = reelfind._crop(full, 0, 0, {"rx": 0.05, "ry": 0.1, "rw": pb["rw"], "rh": pb["rh"] * 2})
            row["progress"] = bool(reelfind.progress_visible(pim)) and not reelfind.progress_visible(neg)
            # catch line: the recorded strip with the line, scaled like the UI (recording = half
            # scale of the base client, so x2 to base, then x s)
            cim = cv2.imread(str(CATCH))
            s = (H / BASE[1]) if model == "h" else (W / BASE[0])
            cim = cv2.resize(cim, None, fx=2 * s, fy=2 * s, interpolation=cv2.INTER_AREA)
            kind, text, _ = catchtext.read(cim)
            row["catch_ocr"] = kind == "caught"
            row["catch_text"] = text[:60]
            row["strip_px"] = f"{px(box, W, H)[2]}x{px(box, W, H)[3]}"
            row["pass"] = all(row[k] is True for k in ("calib_here", "progress", "catch_ocr"))
            out.append(row)
            print(json.dumps(row))
    p = ROOT / "docs" / "ai-eval" / "setup_matrix.json"
    p.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
