"""Calibration wizard.

For each UI element the user: gets a countdown to bring that element up in game,
then a fullscreen screenshot opens. They drag a box around the element and click
on the colours we need. Everything is saved under calibration.regions in config.

Nothing here is hardcoded to Fisch's layout: positions and colours all come from
the user's own screen.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .capture import Capture
from .config import Config

log = logging.getLogger(__name__)


@dataclass
class Step:
    region: str
    title: str
    how_to_show: str
    box_hint: str
    colors: list[tuple[str, str]] = field(default_factory=list)  # (key, prompt)
    tol: int = 30


STEPS: dict[str, Step] = {
    "cast": Step("cast", "Cast power bar",
                 "Hold left click to start a cast so the power bar shows.",
                 "Drag a box tightly around the cast power bar.",
                 [("fill", "Click the bar's FILL colour (the part that grows).")]),
    "shake": Step("shake", "Shake area",
                  "Get a bite so the SHAKE prompt shows.",
                  "Drag a box over the whole area where shake buttons can appear.",
                  [("button", "Click on the shake button's main colour.")], tol=35),
    "catch": Step("catch", "Catch popup",
                  "Catch a fish so the catch popup with its name shows.",
                  "Drag a box around the catch popup text (name, weight, mutation).",
                  [("popup", "Click on a colour that is ONLY there when the popup shows.")],
                  tol=25),
}
ORDER = ["cast", "shake", "catch"]

WIN = "Deepline calibration"


def sample_color(img: np.ndarray, x: int, y: int, r: int = 2) -> list[int]:
    h, w = img.shape[:2]
    patch = img[max(0, y - r):min(h, y + r + 1), max(0, x - r):min(w, x + r + 1)]
    return [int(v) for v in np.median(patch.reshape(-1, 3), axis=0)]


class _Overlay:
    """A fullscreen OpenCV window over a frozen screenshot."""

    def __init__(self, shot: np.ndarray):
        self.shot = shot
        self.drag_start: tuple[int, int] | None = None
        self.rect: tuple[int, int, int, int] | None = None
        self.click: tuple[int, int] | None = None
        self.mode = "box"
        self.mouse = (0, 0)

    def on_mouse(self, event, x, y, flags, _param) -> None:
        self.mouse = (x, y)
        if self.mode == "box":
            if event == cv2.EVENT_LBUTTONDOWN:
                self.drag_start = (x, y)
                self.rect = None
            elif event == cv2.EVENT_MOUSEMOVE and self.drag_start:
                self.rect = self._norm(self.drag_start, (x, y))
            elif event == cv2.EVENT_LBUTTONUP and self.drag_start:
                self.rect = self._norm(self.drag_start, (x, y))
                self.drag_start = None
        elif self.mode == "click" and event == cv2.EVENT_LBUTTONDOWN:
            self.click = (x, y)

    @staticmethod
    def _norm(a, b):
        x0, x1 = sorted((a[0], b[0]))
        y0, y1 = sorted((a[1], b[1]))
        return x0, y0, x1 - x0, y1 - y0

    def render(self, lines: list[str], extra_rect=None, swatch=None) -> np.ndarray:
        img = self.shot.copy()
        dim = (img * 0.55).astype(np.uint8)
        r = self.rect or extra_rect
        if r and r[2] > 0 and r[3] > 0:
            x, y, w, h = r
            dim[y:y + h, x:x + w] = img[y:y + h, x:x + w]
            cv2.rectangle(dim, (x, y), (x + w, y + h), (214, 227, 126), 2)
        # Instruction banner (panel colours from the app palette, BGR).
        bh = 34 + 26 * len(lines)
        cv2.rectangle(dim, (24, 24), (760, 24 + bh), (38, 28, 11), -1)
        cv2.rectangle(dim, (24, 24), (760, 24 + bh), (72, 58, 28), 1)
        for i, line in enumerate(lines):
            color = (214, 227, 126) if i == 0 else (242, 241, 230)
            cv2.putText(dim, line, (40, 56 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 1,
                        cv2.LINE_AA)
        # Magnifier near the cursor to help pick thin lines.
        mx, my = self.mouse
        z = 10
        h, w = img.shape[:2]
        y0, y1 = max(0, my - z), min(h, my + z + 1)
        x0, x1 = max(0, mx - z), min(w, mx + z + 1)
        crop = img[y0:y1, x0:x1]
        if crop.size:
            mag = cv2.resize(crop, (crop.shape[1] * 6, crop.shape[0] * 6),
                             interpolation=cv2.INTER_NEAREST)
            ox, oy = min(w - mag.shape[1] - 4, mx + 24), min(h - mag.shape[0] - 4, my + 24)
            dim[oy:oy + mag.shape[0], ox:ox + mag.shape[1]] = mag
            cx, cy = ox + (mx - x0) * 6 + 3, oy + (my - y0) * 6 + 3
            cv2.rectangle(dim, (cx - 4, cy - 4), (cx + 4, cy + 4), (255, 255, 255), 1)
        if swatch is not None:
            cv2.rectangle(dim, (700, 30), (750, 60), tuple(int(c) for c in swatch), -1)
        return dim


def _open(shot: np.ndarray) -> _Overlay:
    ov = _Overlay(shot)
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)
    cv2.setMouseCallback(WIN, ov.on_mouse)
    return ov


def _close() -> None:
    cv2.destroyWindow(WIN)
    cv2.waitKey(1)


class Cancelled(Exception):
    pass


def ask_box(ov: _Overlay, title: str, hint: str, optional: bool = False,
            show_rect=None, prefill=None) -> tuple[int, int, int, int] | None:
    """Drag a box. Enter confirms, S skips (if optional), Esc cancels everything.
    `prefill` starts with a box already drawn (auto-calibration's guess)."""
    ov.mode, ov.rect, ov.drag_start = "box", (tuple(int(v) for v in prefill) if prefill else None), None
    keys = "Enter = confirm   R = redo   " + ("S = skip   " if optional else "") + "Esc = cancel"
    while True:
        cv2.imshow(WIN, ov.render([f"{title}: {hint}", keys], extra_rect=show_rect))
        k = cv2.waitKey(16) & 0xFF
        if k == 27:
            raise Cancelled
        if optional and k in (ord("s"), ord("S")):
            return None
        if k in (ord("r"), ord("R")):
            ov.rect = None
        if k in (13, 10) and ov.rect and ov.rect[2] >= 4 and ov.rect[3] >= 4:
            return ov.rect


def _run_step(shot: np.ndarray, step: Step) -> dict | None:
    ov = _open(shot)
    try:
        # 1) box
        while True:
            lines = [f"{step.title}: {step.box_hint}",
                     "Enter = confirm   R = redo   Esc = cancel"]
            cv2.imshow(WIN, ov.render(lines))
            k = cv2.waitKey(16) & 0xFF
            if k == 27:
                return None
            if k in (ord("r"), ord("R")):
                ov.rect = None
            if k in (13, 10) and ov.rect and ov.rect[2] >= 4 and ov.rect[3] >= 4:
                break
        rect = ov.rect
        colors: dict[str, dict] = {}
        # 2) colours
        ov.mode = "click"
        for key, prompt in step.colors:
            ov.click = None
            picked = None
            while True:
                lines = [f"{step.title}: {prompt}",
                         "Click to sample, Enter = confirm, Esc = cancel"]
                cv2.imshow(WIN, ov.render(lines, extra_rect=rect, swatch=picked))
                k = cv2.waitKey(16) & 0xFF
                if k == 27:
                    return None
                if ov.click:
                    picked = sample_color(shot, *ov.click)
                    ov.click = None
                if k in (13, 10) and picked is not None:
                    break
            colors[key] = {"bgr": picked, "tol": step.tol}
        return {"rect": _r(rect), "colors": colors,
                "at": time.strftime("%Y-%m-%d %H:%M")}
    finally:
        _close()


def calibrate(cfg: Config, cap: Capture, regions: list[str] | None = None,
              countdown_s: float = 3.0, on_status=None) -> dict:
    """Run the wizard for the given regions (default: all). Returns {region: ok}."""
    regions = regions or ORDER
    result: dict[str, bool] = {}
    say = on_status or (lambda msg: log.info(msg))
    for name in regions:
        step = STEPS[name]
        for t in range(int(countdown_s), 0, -1):
            say(f"{step.title}: {step.how_to_show} Screenshot in {t}...")
            time.sleep(1)
        shot = cap.grab_full()
        if shot is None:
            say("Could not take a screenshot.")
            result[name] = False
            continue
        data = _run_step(np.ascontiguousarray(shot), step)
        if data is None:
            say(f"{step.title}: skipped")
            result[name] = False
            continue
        cfg.set(f"calibration.regions.{name}", data)
        result[name] = True
        say(f"{step.title}: saved")
    w, h = cap.screen_size()
    cfg.set("calibration.screen", [w, h])
    return result


def _r(t, c=None) -> dict:
    """Screen box (x, y, w, h) -> rect stored relative to the Roblox client area."""
    from . import winrel
    x, y, w, h = t
    return winrel.to_rel({"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
                         c or winrel.client(max_age=0))


def calibrate_rod(cfg: Config, cap: Capture, profile: str, countdown_s: float = 3.0,
                  capture_s: float = 3.0, on_status=None) -> bool:
    """Per-rod reel calibration.

    1. Countdown, screenshot while the reel minigame is up (ideally right as it
       starts, so "Click & Hold Anywhere!" and the fish name are visible).
    2. Drag: outer box (track + where the fish marker sticks out above/below),
       then the track band itself, then optional boxes: progress bar,
       "Click & Hold" text, fish-name text.
    3. Overlay closes; user keeps reeling (moving the bar) for capture_s seconds
       while we grab frames of the outer box -> temporal-median background.
    """
    from . import reel as reelmod
    say = on_status or (lambda m: log.info(m))
    for t in range(int(countdown_s), 0, -1):
        say(f"Rod '{profile}': start reeling a fish. Screenshot in {t}...")
        time.sleep(1)
    shot = cap.grab_full()
    if shot is None:
        say("Could not take a screenshot.")
        return False
    shot = np.ascontiguousarray(shot)
    ov = _open(shot)
    try:
        outer = ask_box(ov, "Reel (1/5)", "box the whole track PLUS the space where the fish "
                        "marker sticks out above and below it")
        band = ask_box(ov, "Reel (2/5)", "now box just the track the player bar slides in",
                       show_rect=outer)
        prog = ask_box(ov, "Reel (3/5)", "box the progress bar under the track", optional=True)
        start = ask_box(ov, "Reel (4/5)", "box the 'Click & Hold Anywhere!' text (S if not shown)",
                        optional=True)
        name = ask_box(ov, "Reel (5/5)", "box where the fish name ('A Red Snapper!') shows "
                       "(S if not shown)", optional=True)
    except Cancelled:
        say("Rod calibration cancelled")
        return False
    finally:
        _close()
    ox, oy, ow, oh = outer
    bx, by, bw, bh = band
    b0, b1 = max(0, by - oy), min(oh, by - oy + bh)
    calib = {"rect": _r(outer), "band_f": [round(b0 / oh, 5), round(b1 / oh, 5)],
             "progress_rect": _r(prog) if prog else None,
             "start_rect": _r(start) if start else None,
             "name_rect": _r(name) if name else None,
             "screen": list(cap.screen_size()), "at": time.strftime("%Y-%m-%d %H:%M")}
    d = reelmod.rod_dir(profile)
    if start:
        sx, sy, sw, sh = start
        cv2.imwrite(str(d / "start.png"), cv2.cvtColor(shot[sy:sy + sh, sx:sx + sw],
                                                       cv2.COLOR_BGR2GRAY))
    for t in range(2, 0, -1):
        say(f"Click back into Roblox and keep moving the bar left and right... {t}")
        time.sleep(1)
    frames = []
    t_end = time.time() + capture_s
    from . import winrel
    calib_px = winrel.resolve_tree(calib)
    while time.time() < t_end:
        f = cap.grab(calib_px["rect"])
        if f is not None:
            frames.append(f.copy())
        time.sleep(1 / 30)
    if len(frames) < 10:
        say("Not enough frames captured")
        return False
    ref = reelmod.build_reference(frames, calib_px)
    reelmod.save_reference(profile, ref)
    prof = cfg.get(f"reel.profiles.{profile}") or {}
    prof["calib"] = calib
    prof["ref_quality"] = ref.get("quality")
    cfg.set(f"reel.profiles.{profile}", prof)
    if ref.get("quality") != "good":
        say("Saved, but the bar barely moved during capture: recalibrate and move it more")
    else:
        say(f"Rod '{profile}' calibrated")
    return True


def calibrate_box(cfg: Config, cap: Capture, key: str, title: str, hint: str,
                  countdown_s: float = 3.0, on_status=None) -> bool:
    """Single plain box, e.g. the cash display. Saved to calibration.boxes.<key>."""
    say = on_status or (lambda m: log.info(m))
    for t in range(int(countdown_s), 0, -1):
        say(f"{title}: make it visible. Screenshot in {t}...")
        time.sleep(1)
    shot = cap.grab_full()
    if shot is None:
        return False
    ov = _open(np.ascontiguousarray(shot))
    try:
        box = ask_box(ov, title, hint)
    except Cancelled:
        return False
    finally:
        _close()
    cfg.set(f"calibration.boxes.{key}", _r(box))
    say(f"{title}: saved")
    return True


def status(cfg: Config) -> dict:
    regs = cfg.get("calibration.regions") or {}
    found = {k: bool(regs.get(k)) for k in ORDER}
    prof = cfg.get(f"reel.profiles.{cfg.get('reel.active_profile')}") or {}
    found["reel"] = bool(prof.get("calib"))
    found["cash"] = bool((cfg.get("calibration.boxes") or {}).get("cash"))
    return {"screen": cfg.get("calibration.screen"), "found": found,
            "rod": cfg.get("reel.active_profile"), "rod_quality": prof.get("ref_quality"),
            "complete": found["shake"] and found["reel"]}
