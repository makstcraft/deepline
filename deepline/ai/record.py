"""Record the reel strip (and the progress bar) while the user fishes by hand.

    python -m deepline.ai.record --rod "<rod name>" [--minutes 10] [--fps 30]

Privacy: only the calibrated reel box (outer box: track + fish overhang) and the
progress-bar box are ever grabbed. Never the full screen, never chat, never the
name box. Frames are saved only while Roblox is the foreground window.

Sends NO input. Read-only: screen capture of two small rectangles.

Output (gitignored): data/ai/real/<rod>/<clip time>/
    r_<n>.jpg   reel strip, scaled by --scale (default 0.5)
    p_<n>.jpg   progress bar, same scale
    meta.json   rod, scale, fps, timestamps per frame, band fraction, crop size
A new clip starts every --clip-s seconds so a bad stretch is easy to drop.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "ai"
if not (ROOT / "data").exists():          # installed copy: never write inside the app folder
    from ..paths import app_dir
    DATA = app_dir() / "recordings"


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", s).strip("_") or "rod"


class Recorder:
    """The recording loop as a reusable step: grabs ONLY the rod's reel box and progress box
    (never the full screen, chat or name box), saves r_/p_ jpgs + meta.json in
    data/ai/real/<rod>/<YYYYmmdd-HHMMSS>/. `when()` gates each frame (e.g. "engine is reeling")."""

    def __init__(self, cfg, cap, rod: str, scale: float = 0.5, fps: float = 30, clip_s: float = 60,
                 profile: str | None = None, when=lambda: True):
        from .. import winrel
        self.cfg, self.cap, self.rod, self.scale, self.fps, self.clip_s = cfg, cap, rod, scale, fps, clip_s
        self.when, self.winrel = when, winrel
        self.title = cfg.get("watchdog.window_title") or "Roblox"
        self.pname = profile or cfg.get("reel.active_profile")
        self.out_root = DATA / "real" / slug(rod)
        self.clip_dir, self.meta, self.n, self.clip_t0, self.total = None, None, 0, 0.0, 0

    def flush(self):
        if self.clip_dir is not None and self.meta and self.meta["t"]:
            (self.clip_dir / "meta.json").write_text(json.dumps(self.meta, indent=0), encoding="utf-8")

    def step(self) -> bool:
        """One frame if allowed. Returns True if a frame was saved."""
        from ..watchdog import foreground_title
        calib = (self.cfg.get(f"reel.profiles.{self.pname}") or {}).get("calib") or {}
        if not calib.get("rect") or not self.when():
            return False
        if self.title.lower() not in (foreground_title() or "").lower():
            return False
        t0 = time.time()
        cl = self.winrel.client(self.title)
        rect = self.winrel.resolve_tree({"rect": calib["rect"]}, cl)["rect"]
        prect = calib.get("progress_rect")
        prect = self.winrel.resolve_tree({"rect": prect}, cl)["rect"] if prect else None
        img = self.cap.grab(rect)
        if img is None:
            return False
        if self.clip_dir is None or t0 - self.clip_t0 > self.clip_s:
            self.flush()
            self.clip_dir = self.out_root / time.strftime("%Y%m%d-%H%M%S")
            self.clip_dir.mkdir(parents=True, exist_ok=True)
            self.clip_t0, self.n = t0, 0
            self.meta = {"rod": self.rod, "profile": self.pname, "scale": self.scale, "fps": self.fps,
                         "band_f": calib.get("band_f") or [0.4, 0.8],
                         "crop_px": [int(rect["w"]), int(rect["h"])], "t": []}
        small = cv2.resize(img, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(self.clip_dir / f"r_{self.n:05d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if prect:
            p = self.cap.grab(prect)
            if p is not None:
                ps = cv2.resize(p, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(self.clip_dir / f"p_{self.n:05d}.jpg"), ps, [cv2.IMWRITE_JPEG_QUALITY, 92])
        self.meta["t"].append(round(t0, 4))
        self.n += 1
        self.total += 1
        if self.total % int(self.fps * 10) == 0:
            self.flush()
        return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m deepline.ai.record")
    ap.add_argument("--rod", required=True, help="rod name (used for the hold-out split)")
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--clip-s", type=float, default=60)
    ap.add_argument("--profile", help="rod profile whose box to use (default: active)")
    a = ap.parse_args(argv)

    from ..capture import Capture, set_dpi_aware
    from ..config import Config
    from .. import winrel
    from ..watchdog import foreground_title
    set_dpi_aware()
    cfg = Config()
    title = cfg.get("watchdog.window_title") or "Roblox"
    pname = a.profile or cfg.get("reel.active_profile")
    prof = cfg.get(f"reel.profiles.{pname}") or {}
    calib = prof.get("calib") or {}
    if not calib.get("rect"):
        print("The rod profile", pname, "has no reel box. Run auto-calibration once first.")
        return 1
    cap = Capture(cfg.get("capture.backend", "auto"))
    w, h = cap.screen_size()
    winrel.set_fallback(w, h)
    out_root = DATA / "real" / slug(a.rod)
    end = time.time() + a.minutes * 60
    period = 1.0 / a.fps
    clip_dir, meta, n, clip_t0 = None, None, 0, 0.0
    total = 0
    print(f"Recording reel strip for rod '{a.rod}' for {a.minutes} min. Ctrl+C stops.")

    def flush():
        if clip_dir is not None and meta and meta["t"]:
            (clip_dir / "meta.json").write_text(json.dumps(meta, indent=0), encoding="utf-8")

    try:
        while time.time() < end:
            t0 = time.time()
            ft = foreground_title() or ""
            if title.lower() not in ft.lower():
                time.sleep(0.2)
                continue
            cl = winrel.client(title)
            rect = winrel.resolve_tree({"rect": calib["rect"]}, cl)["rect"]
            prect = calib.get("progress_rect")
            prect = winrel.resolve_tree({"rect": prect}, cl)["rect"] if prect else None
            img = cap.grab(rect)
            if img is None:
                time.sleep(period)
                continue
            if clip_dir is None or t0 - clip_t0 > a.clip_s:
                flush()
                clip_dir = out_root / time.strftime("%Y%m%d-%H%M%S")
                clip_dir.mkdir(parents=True, exist_ok=True)
                clip_t0, n = t0, 0
                band = calib.get("band_f") or [0.4, 0.8]
                meta = {"rod": a.rod, "profile": pname, "scale": a.scale, "fps": a.fps,
                        "band_f": band, "crop_px": [int(rect["w"]), int(rect["h"])],
                        "t": []}
            small = cv2.resize(img, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(clip_dir / f"r_{n:05d}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if prect:
                p = cap.grab(prect)
                if p is not None:
                    ps = cv2.resize(p, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(clip_dir / f"p_{n:05d}.jpg"), ps, [cv2.IMWRITE_JPEG_QUALITY, 92])
            meta["t"].append(round(t0, 4))
            n += 1
            total += 1
            if total % int(a.fps * 10) == 0:
                print(f"  {total} frames")
                flush()
            dt = time.time() - t0
            if dt < period:
                time.sleep(period - dt)
    except KeyboardInterrupt:
        pass
    flush()
    print(f"done: {total} frames in {out_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
