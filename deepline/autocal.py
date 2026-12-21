"""Auto-calibration: watch the user catch one fish by hand and find every region.

Screen capture only; nothing is clicked or pressed. Pipeline (all in the Roblox
client area, results stored relative to it):

  reel start   "Click & Hold Anywhere!" found by OCR in the bottom half
  track        static change (dark track appears) + motion (bar slides) in the
               bottom ~45%; edges refined on a full-resolution frame
  progress     thin bar under the track whose fill changes during the reel
  background   per-rod reference built from full-res frames of the track (reel.py)
  catch popup  OCR line with "caught" that appears right after the reel ends
  shake        compact UI blobs that pop up (and stay put) between cast and reel

Frames are kept at quarter resolution in a short ring buffer; a few full-res
frames are kept at key moments for exact edges.
"""
from __future__ import annotations

import logging
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .detectors import runs

log = logging.getLogger(__name__)

Q = 4                     # quarter-resolution analysis
BOTTOM = 0.55             # reel UI lives below this fraction of the client height
_HOLD = re.compile(r"hold\s*any", re.I)
_CAUGHT = re.compile(r"caught", re.I)


def small(img: np.ndarray) -> np.ndarray:
    return cv2.resize(img, (img.shape[1] // Q, img.shape[0] // Q), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------- OCR helpers
def ocr_lines(img: np.ndarray, scale: float = 1.0) -> list[tuple[str, tuple[int, int, int, int]]]:
    """[(text, (x, y, w, h))] lines in `img` pixel coords. Empty if OCR is missing."""
    try:
        import winocr  # type: ignore
        from PIL import Image
    except Exception:
        return []
    im = img if scale == 1.0 else cv2.resize(img, None, fx=scale, fy=scale,
                                             interpolation=cv2.INTER_CUBIC)
    try:
        res = winocr.recognize_pil_sync(Image.fromarray(im[:, :, ::-1].copy()), "en")
    except Exception:
        log.exception("OCR failed")
        return []
    out = []
    for ln in (res.get("lines") if isinstance(res, dict) else getattr(res, "lines", [])) or []:
        words = ln.get("words") if isinstance(ln, dict) else getattr(ln, "words", [])
        boxes = []
        for w in words or []:
            b = w.get("bounding_rect") if isinstance(w, dict) else getattr(w, "bounding_rect", None)
            if b is None:
                continue
            g = (lambda k: b[k]) if isinstance(b, dict) else (lambda k: getattr(b, k))
            boxes.append((g("x"), g("y"), g("width"), g("height")))
        text = ln.get("text") if isinstance(ln, dict) else getattr(ln, "text", "")
        if not boxes:
            continue
        x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
        x1 = max(b[0] + b[2] for b in boxes); y1 = max(b[1] + b[3] for b in boxes)
        out.append((text, tuple(int(round(v / scale)) for v in (x0, y0, x1 - x0, y1 - y0))))
    return out


def find_text(img: np.ndarray, pattern: re.Pattern, scale: float = 1.0):
    for text, box in ocr_lines(img, scale):
        if pattern.search(text):
            return text, box
    return None


# ----------------------------------------------------------------- reel track
def track_q(q: np.ndarray) -> tuple[int, int, int, int] | None:
    """Reel track in a quarter-res frame: the widest band of rows (4+) that each hold a
    long, dark, flat horizontal run (the player bar may split it). Returns
    (y0, y1, x0, x1) or None. Rod skins differ, but every track is a dark strip."""
    H, W = q.shape[:2]
    top = int(H * BOTTOM)
    g = cv2.cvtColor(q[top:], cv2.COLOR_BGR2GRAY).astype(np.int16)
    ok = (g[:, 1:] < 70) & (np.abs(np.diff(g, axis=1)) <= 4)
    width = np.zeros(ok.shape[0])
    span: list = [None] * ok.shape[0]
    gap = int(W * 0.12)
    for y in range(ok.shape[0]):
        rr = runs(ok[y], max_gap=gap)
        if rr:
            a, b = max(rr, key=lambda r: r[1] - r[0])
            if ok[y, a:b].mean() > 0.6:
                width[y], span[y] = (b - a) / W, (a, b)
    rr = [r for r in runs(width > 0.25, max_gap=1) if r[1] - r[0] >= 6]
    if not rr:
        return None
    a, b = max(rr, key=lambda r: r[1] - r[0])
    xs = [span[y] for y in range(a, b) if span[y]]
    return (top + a, top + b, int(np.median([v[0] for v in xs])), int(np.median([v[1] for v in xs])))


def refine_track(full: np.ndarray, rough: dict) -> dict:
    """Exact track box on a full-res frame. Row/column *medians* ignore the player
    bar and fish (they cover a minority of the track): track rows have a dark median,
    the world around it doesn't."""
    x0, x1, y0, y1 = (rough[k] * Q for k in ("x0", "x1", "y0", "y1"))
    g = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY).astype(np.float32)
    pad = 3 * Q
    ya, yb = max(0, y0 - pad), min(g.shape[0], y1 + pad)
    rowmed = np.median(g[ya:yb, x0 + 8:x1 - 8], axis=1)
    inside = float(np.median(rowmed[pad:-pad])) if yb - ya > 2 * pad else float(rowmed.min())
    outside = float(np.median(np.r_[rowmed[:pad // 2], rowmed[-pad // 2:]]))
    thr = (inside + outside) / 2
    rr = runs(rowmed < thr if outside > inside else rowmed > thr, max_gap=1)
    a, b = max(rr, key=lambda r: r[1] - r[0]) if rr else (pad, yb - ya - pad)
    top, bot = ya + a, ya + b
    # left/right ends: the strongest column step within +-pad of the rough ends
    band = g[top + 2:max(top + 3, bot - 2)]

    def edge(xc):
        a_, b_ = max(1, xc - pad), min(g.shape[1] - 1, xc + pad)
        colmed = np.median(band[:, a_ - 1:b_ + 1], axis=0)
        return a_ + int(np.argmax(np.abs(np.diff(colmed))))
    left, right = edge(x0), edge(x1) + 1
    return {"x": left, "y": top, "w": right - left, "h": bot - top}


def locate_progress(frames: list[np.ndarray], track: dict) -> dict | None:
    """Progress bar (full-res): a thin, wide strip below the track made of a light
    fill run + a dark empty run, whose boundary moves during the reel."""
    bh = track["h"]
    y0 = track["y"] + bh + max(6, bh // 3)   # skip the player bar's overhang
    x0, x1 = track["x"], track["x"] + track["w"]
    W = x1 - x0
    cands = []
    for f in frames:
        g = cv2.cvtColor(f[y0:min(f.shape[0], y0 + 4 * bh), x0:x1], cv2.COLOR_BGR2GRAY).astype(np.int16)
        flat = np.abs(np.diff(g, axis=1)) <= 6
        light, dark = (g[:, 1:] > 200) & flat, (g[:, 1:] < 70) & flat
        rows = []
        for y in range(g.shape[0]):
            best = (0, 0, 0)
            for m in (light[y], dark[y]):
                for a, b in runs(m, max_gap=3):
                    if b - a > best[1] - best[0]:
                        best = (a, b, 0)
            rows.append(best)
        # rows whose light+dark runs together span a good part of the track
        # a partly-filled bar has both a light and a dark part on the same rows
        span = np.array([(light[y] | dark[y]).mean() if light[y].mean() > 0.04 and dark[y].mean() > 0.04
                         else 0.0 for y in range(g.shape[0])])
        rr = [r for r in runs(span > 0.25, max_gap=1) if 2 <= r[1] - r[0] <= max(3, bh // 2)]
        if not rr:
            continue
        a, b = rr[0]
        m = (light[a:b] | dark[a:b]).mean(axis=0) > 0.5
        cr = runs(m, max_gap=max(8, W // 10))
        if cr:
            ca, cb = max(cr, key=lambda c: c[1] - c[0])
            # the fill grows from the left end: its first light column is the bar's start
            lc = np.where(light[a:b].mean(axis=0) > 0.5)[0]
            lc = lc[(lc >= ca) & (lc < cb)]
            if len(lc):
                ca = int(lc[0])
            cands.append((a, b, ca, cb))
    if not cands:
        return None
    a, b, ca, cb = (int(np.median([c[i] for c in cands])) for i in range(4))
    if cb - ca < 0.2 * W:
        return None
    return {"x": x0 + ca, "y": y0 + a - 2, "w": cb - ca + 2, "h": b - a + 4}


# ----------------------------------------------------------------- shake buttons
def circles_q(q: np.ndarray) -> list[tuple[int, int, int]]:
    g = cv2.GaussianBlur(cv2.cvtColor(q, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1, minDist=20, param1=120, param2=22,
                         minRadius=10, maxRadius=40)
    return [] if c is None else [tuple(int(v) for v in x) for x in c[0]]


def _near(lst, x, y, r) -> bool:
    return any(abs(a - x) <= max(3, r // 3) and abs(b - y) <= max(3, r // 3) for a, b, _ in lst)


def is_shake_button(full: np.ndarray, x: int, y: int, r: int) -> list | None:
    """OCR the full-res crop of a candidate circle (quarter coords). Returns the
    button's ring/text colour (BGR) if it reads SHAKE, else None."""
    X, Y, R = x * Q, y * Q, int(r * Q * 1.1)
    crop = full[max(0, Y - R):Y + R, max(0, X - R):X + R]
    if crop.size == 0:
        return None
    text = " ".join(t for t, _ in ocr_lines(crop, 1.5))
    if not re.search(r"sh?ak|hake", text, re.I):
        return None
    light = crop.reshape(-1, 3)
    light = light[light.min(axis=1) > 200]
    return [int(v) for v in np.median(light, axis=0)] if len(light) else [240, 240, 240]


def dominant_new_colour(before: np.ndarray, after: np.ndarray) -> list[int] | None:
    """BGR colour (quantised) that is common in `after` and rare in `before`."""
    def hist(img):
        qz = (img // 32).reshape(-1, 3).astype(np.int32)
        return np.bincount(qz[:, 0] * 64 + qz[:, 1] * 8 + qz[:, 2], minlength=512) / len(qz)
    hb, ha = hist(before), hist(after)
    gain = ha - 3 * hb
    k = int(np.argmax(gain))
    if gain[k] <= 0.002:
        return None
    qb, qg, qr = k // 64, (k // 8) % 8, k % 8
    m = ((after // 32)[:, :, 0] == qb) & ((after // 32)[:, :, 1] == qg) & ((after // 32)[:, :, 2] == qr)
    return [int(v) for v in np.median(after[m], axis=0)]


# ----------------------------------------------------------------- live session
@dataclass
class Result:
    reel: dict | None = None            # {"rect", "band"} full-res client px
    progress: dict | None = None
    start: dict | None = None
    name: dict | None = None
    catch: dict | None = None           # {"rect", "colors": {"popup": ...}}
    shake: dict | None = None           # {"rect", "colors": {"button": ...}}
    frames: list = field(default_factory=list)   # full-res outer-box frames for the reference
    shot: np.ndarray | None = None      # full client frame for the review overlay
    notes: list = field(default_factory=list)


class Watcher:
    """Feeds client-area frames; follows one fish and locates the regions.

    phase: wait -> reel -> after -> done"""

    def __init__(self, fps: float = 10.0, say=lambda m: None, reel_only: bool = False):
        self.fps, self.say, self.reel_only = fps, say, reel_only
        self.ring: deque = deque(maxlen=int(fps * 14))      # (t, quarter frame)
        self.phase = "wait"
        self.res = Result()
        self._ocr_busy = False
        self._hits: deque = deque(maxlen=4)
        self._boxes: list = []
        self._reel_t0 = None
        self._first_full = None
        self._late_full = None
        self._outer = None
        self._track = None
        self._miss_t = None
        self._end_t = None
        self._end_full = None
        self._last_full = None
        self._ocr_t = 0.0
        self._shake: list = []
        self._mid_full: list = []

    def _ocr_async(self, fn) -> None:
        """OCR runs off-thread so capture keeps its pace."""
        if self._ocr_busy:
            return
        self._ocr_busy = True

        def run():
            try:
                fn()
            finally:
                self._ocr_busy = False
        threading.Thread(target=run, daemon=True).start()

    def feed(self, t: float, full: np.ndarray) -> None:
        q = small(full)
        self.ring.append((t, q))
        self._last_full = full
        tq = track_q(q) if self.phase in ("wait", "reel") else None
        self._hits.append(tq)
        if self.phase == "wait" and not self.reel_only:
            self._shake_step(t, q, full)
        if self.phase == "wait":
            if tq and sum(h is not None for h in self._hits) >= 2:
                self._reel_t0 = t
                self._first_full = full
                self.phase = "reel"
                self.say("Reel started, keep reeling...")
        elif self.phase == "reel":
            if tq:
                self._boxes.append(tq)
                self._miss_t = None
                self._late_full = full
                if len(self._boxes) % 5 == 0 and len(self._mid_full) < 4:
                    self._mid_full.append(full)
            elif self._miss_t is None:
                self._miss_t = t
            if self._outer is None and len(self._boxes) >= 4 and t - self._reel_t0 > 0.8:
                self._locate(full if tq else self._late_full)
            if self._outer is not None:
                o = self._outer
                if (self._miss_t is None or t - self._miss_t < 0.3) and len(self.res.frames) < 300:
                    self.res.frames.append(full[o["y"]:o["y"] + o["h"], o["x"]:o["x"] + o["w"]].copy())
            if self._miss_t is not None and t - self._miss_t > 1.0:
                self._end_t = t
                self._end_full = full
                self.phase = "after" if self._outer else "wait"
                if self._outer is None:          # blip, not a reel
                    self._boxes.clear()
                else:
                    self.say("Reel over, looking for the catch popup...")
        elif self.phase == "after":
            if self.reel_only:
                self._finish()
                return
            if self.res.catch is None and t - self._ocr_t > 0.7 and t - self._end_t > 0.3:
                self._ocr_t = t
                self._ocr_async(lambda full=full: self._look_catch(full))
            if self.res.catch is not None or t - self._end_t > 7:
                self._finish()

    def _shake_step(self, t, q, full) -> None:
        """A circle that is new in the previous frame and still there now is a shake
        button candidate; OCR confirms it. Keeps the points seen in the last 15 s."""
        circ = circles_q(q)
        prev, prev2 = getattr(self, "_circ1", []), getattr(self, "_circ2", [])
        for (x, y, r) in circ:
            if _near(prev, x, y, r) and not _near(prev2, x, y, r):
                if any(abs(x - a) < r and abs(y - b) < r for _, a, b, _, _ in self._shake):
                    continue
                def check(x=x, y=y, r=r, full=full, t=t):
                    col = is_shake_button(full, x, y, r)
                    if col:
                        self._shake.append((t, x, y, r, col))
                self._ocr_async(check)
        self._circ2, self._circ1 = prev, circ
        self._shake = [s for s in self._shake if t - s[0] < 15]

    @staticmethod
    def _crop(img, r):
        return img[max(0, r["y"]):r["y"] + r["h"], max(0, r["x"]):r["x"] + r["w"]]

    def _locate(self, full) -> None:
        b = np.median(np.array(self._boxes), axis=0)
        rough = {"y0": int(b[0]), "y1": int(round(b[1])), "x0": int(b[2]), "x1": int(round(b[3]))}
        tr = refine_track(full, rough)
        bh = tr["h"]
        H = full.shape[0]
        up, down = int(round(1.9 * bh)), int(round(0.6 * bh))
        oy = max(0, tr["y"] - up)
        self._track = tr
        self._outer = {"x": tr["x"], "y": oy, "w": tr["w"], "h": min(H, tr["y"] + bh + down) - oy}
        self.res.reel = {"rect": self._outer, "band": [tr["y"] - oy, tr["y"] - oy + bh]}
        # "Click & Hold Anywhere!" sits just above the track at reel start
        cy0 = max(0, tr["y"] - 4 * bh)
        shots = [f for f in (self._first_full, full) if f is not None]

        def look(shots=shots, cy0=cy0, x0=tr["x"], x1=tr["x"] + tr["w"], y1=tr["y"]):
            for img in shots:
                for text, (x, y, w, h) in ocr_lines(img[cy0:y1, x0:x1], 2.0):
                    if re.search(r"hol|anyw|click", text, re.I):
                        self.res.start = {"x": x0 + x - 10, "y": cy0 + y - 6, "w": w + 20, "h": h + 12}
                        return
        self._ocr_async(look)

    def _look_catch(self, full) -> None:
        lines = ocr_lines(full)
        hit = next(((tx, bx) for tx, bx in lines if _CAUGHT.search(tx)), None)
        if not hit or self.res.catch is not None:
            return
        x, y, w, h = hit[1]
        same = [bx for _, bx in lines if abs((bx[1] + bx[3] / 2) - (y + h / 2)) < h]
        x0 = min(b[0] for b in same); x1 = max(b[0] + b[2] for b in same)
        # OCR often drops words at the ends: widen, centred on the line
        cx, half = (x0 + x1) / 2, (x1 - x0) * 0.65 + 2 * h
        X0, X1 = int(max(0, cx - half)), int(min(full.shape[1], cx + half))
        rect = {"x": X0, "y": y - h // 2, "w": X1 - X0, "h": 2 * h}
        col = dominant_new_colour(self._crop(self._first_full, rect), self._crop(full, rect))
        self.res.name = rect
        self.res.catch = {"rect": rect, "colors": {"popup": {"bgr": col, "tol": 25}} if col else {},
                          "text": " ".join(tx for tx, bx in lines if bx in same)}

    def _finish(self) -> None:
        if self.phase == "done":
            return
        if self.res.reel and self._first_full is not None and self._late_full is not None:
            self.res.progress = locate_progress(self._mid_full + [self._late_full], self._track)
        if not self.reel_only and self._reel_t0 is not None:
            # shake: the few seconds before the reel
            blobs = [b for b in self._shake if b[0] < self._reel_t0]
            if blobs:
                r = max(b[3] for b in blobs)
                xs = [b[1] for b in blobs]; ys = [b[2] for b in blobs]
                # buttons pop up at random spots: pad generously around what we saw
                pad = 4 * r
                x0, x1 = (min(xs) - pad) * Q, (max(xs) + pad) * Q
                y0, y1 = (min(ys) - pad) * Q, (max(ys) + pad) * Q
                col = [int(v) for v in np.median([b[4] for b in blobs], axis=0)]
                self.res.shake = {"rect": {"x": max(0, x0), "y": max(0, y0), "w": x1 - max(0, x0),
                                           "h": y1 - max(0, y0)},
                                  "colors": {"button": {"bgr": col, "tol": 35}}, "buttons": len(blobs)}
            else:
                self.res.notes.append("shake: no SHAKE button seen")
        if self.res.catch is None:
            self.res.notes.append("catch popup text not found")
        self.res.shot = self._first_full if self._first_full is not None else self._last_full
        self.phase = "done"


# ----------------------------------------------------------------- review image
COLOURS = {"reel": (214, 227, 126), "band": (255, 255, 255), "progress": (120, 200, 255),
           "start": (69, 122, 255), "catch": (180, 120, 255), "shake": (80, 230, 120)}


def boxes_of(res: Result) -> dict:
    """Name -> full-res client rect for everything found."""
    out = {}
    if res.reel:
        r = res.reel["rect"]
        out["reel"] = r
        b0, b1 = res.reel["band"]
        out["band"] = {"x": r["x"], "y": r["y"] + b0, "w": r["w"], "h": b1 - b0}
    for k in ("progress", "start"):
        if getattr(res, k):
            out[k] = getattr(res, k)
    if res.catch:
        out["catch"] = res.catch["rect"]
    if res.shake:
        out["shake"] = res.shake["rect"]
    return out


def overlay(res: Result, img: np.ndarray | None = None) -> np.ndarray:
    img = (img if img is not None else res.shot).copy()
    img = (img * 0.75).astype(np.uint8)
    for name, r in boxes_of(res).items():
        c = COLOURS[name]
        cv2.rectangle(img, (r["x"], r["y"]), (r["x"] + r["w"], r["y"] + r["h"]), c, 2)
        cv2.putText(img, name, (r["x"] + 4, max(14, r["y"] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2,
                    cv2.LINE_AA)
    return img



# ----------------------------------------------------------------- run + save
def watch(cap, title: str = "Roblox", timeout_s: float = 240, reel_only: bool = False,
          say=lambda m: None, stop=lambda: False, fps: float = 10.0):
    """Grab the client area until one full fish was seen. Returns (Watcher, client)."""
    from . import winrel
    c = winrel.find_client(title)
    if c is None:
        say("Roblox window not found")
        return None, None
    rect = {"x": c[0], "y": c[1], "w": c[2], "h": c[3]}
    w = Watcher(fps=fps, say=say, reel_only=reel_only)
    t0 = time.time()
    while time.time() - t0 < timeout_s and not stop():
        tf = time.time()
        img = cap.grab(rect)
        if img is not None:
            w.feed(tf - t0, np.ascontiguousarray(img))
            if w.phase == "done":
                return w, c
        time.sleep(max(0.0, 1 / fps - (time.time() - tf)))
    say("Timed out waiting for a fish")
    return None, c


def _rel(r: dict | None, c) -> dict | None:
    """Client-pixel rect -> stored relative rect."""
    if not r:
        return None
    x0, y0 = max(0, r["x"]), max(0, r["y"])          # clamp to the client area
    x1, y1 = min(c[2], r["x"] + r["w"]), min(c[3], r["y"] + r["h"])
    r = {"x": x0, "y": y0, "w": max(1, x1 - x0), "h": max(1, y1 - y0)}
    return {"rx": round(r["x"] / c[2], 5), "ry": round(r["y"] / c[3], 5),
            "rw": round(r["w"] / c[2], 5), "rh": round(r["h"] / c[3], 5)}


def reel_box_ok(res: Result, model) -> tuple[bool, str]:
    """Fathom's whole-strip check (reelfind.box_ok, the locator's own test) on a found reel
    box, against the client frame it was found in. No model: nothing to check with, pass.
    The progress-bar part is skipped: res.shot can be from the reel's first frames, before
    the progress bar shows."""
    if model is None:
        return True, "no model"
    if not res.reel or res.shot is None:
        return False, "no reel box or frame"
    from .reelfind import box_ok
    H, W = res.shot.shape[:2]
    r = res.reel["rect"]
    rel = {"rx": r["x"] / W, "ry": r["y"] / H, "rw": r["w"] / W, "rh": r["h"] / H}
    ok, why, _ = box_ok(res.shot, rel, model, None, None)
    return ok, why


def save_reel(cfg, profile: str, res: Result, c, auto: str = "auto") -> str | None:
    """Store the rod's reel calibration + background reference. Returns ref quality."""
    from . import reel as reelmod
    if not res.reel or len(res.frames) < 10:
        return None
    r = res.reel["rect"]
    b0, b1 = res.reel["band"]
    calib_px = {"rect": r, "band": [b0, b1]}
    ref = reelmod.build_reference(res.frames, calib_px)
    reelmod.save_reference(profile, ref)
    d = reelmod.rod_dir(profile)
    if res.start and res.shot is not None:
        s_ = res.start
        crop = res.shot[s_["y"]:s_["y"] + s_["h"], s_["x"]:s_["x"] + s_["w"]]
        if crop.size:
            cv2.imwrite(str(d / "start.png"), cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
    calib = {"rect": _rel(r, c), "band_f": [round(b0 / r["h"], 5), round(b1 / r["h"], 5)],
             "progress_rect": _rel(res.progress, c), "start_rect": _rel(res.start, c),
             "name_rect": _rel(res.name, c), "screen": [c[2], c[3]],
             "at": time.strftime("%Y-%m-%d %H:%M"), "source": auto}
    prof = cfg.get(f"reel.profiles.{profile}") or {}
    prof["calib"] = calib
    prof["ref_quality"] = ref.get("quality")
    cfg.set(f"reel.profiles.{profile}", prof)
    return ref.get("quality")


def save_all(cfg, profile: str, res: Result, c) -> dict:
    out = {"reel": save_reel(cfg, profile, res, c)}
    for name in ("shake", "catch"):
        reg = getattr(res, name)
        if reg and reg.get("colors"):
            cfg.set(f"calibration.regions.{name}", {"rect": _rel(reg["rect"], c), "colors": reg["colors"],
                                                    "at": time.strftime("%Y-%m-%d %H:%M"),
                                                    "source": "auto"})
            out[name] = True
    cfg.set("calibration.screen", [c[2], c[3]])
    cfg.set("calibration.coords", "client")
    return out


def review(res: Result) -> str:
    """Show the boxes on the screenshot. Returns 'yes', 'no' or 'cancel'."""
    from .calibration import WIN, _close
    img = overlay(res)
    lines = ["Auto-calibration: looks right?", "Y = save    N = adjust the boxes by hand    Esc = cancel"]
    for n in res.notes:
        lines.append("note: " + n)
    for i, ln in enumerate(lines):
        cv2.putText(img, ln, (40, 60 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 6, cv2.LINE_AA)
        cv2.putText(img, ln, (40, 60 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                    (214, 227, 126) if i == 0 else (242, 241, 230), 2, cv2.LINE_AA)
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)
    try:
        while True:
            cv2.imshow(WIN, img)
            k = cv2.waitKey(30) & 0xFF
            if k in (ord("y"), ord("Y"), 13):
                return "yes"
            if k in (ord("n"), ord("N")):
                return "no"
            if k == 27:
                return "cancel"
    finally:
        _close()


def adjust(res: Result) -> bool:
    """Manual wizard with the auto boxes pre-filled (Enter keeps a box as it is)."""
    from .calibration import Cancelled, _close, _open, ask_box
    ov = _open(res.shot)

    def pre(r):
        return (r["x"], r["y"], r["w"], r["h"]) if r else None

    def back(t):
        return {"x": int(t[0]), "y": int(t[1]), "w": int(t[2]), "h": int(t[3])} if t else None
    try:
        if res.reel:
            r = res.reel["rect"]; b0, b1 = res.reel["band"]
            outer = ask_box(ov, "Reel (1/5)", "track + fish overhang (Enter keeps it)", prefill=pre(r))
            band = ask_box(ov, "Reel (2/5)", "just the track", show_rect=outer,
                           prefill=(r["x"], r["y"] + b0, r["w"], b1 - b0))
            ox, oy, ow, oh = outer
            res.reel = {"rect": back(outer), "band": [max(0, band[1] - oy), min(oh, band[1] - oy + band[3])]}
        res.progress = back(ask_box(ov, "Reel (3/5)", "progress bar (S = none)", optional=True,
                                    prefill=pre(res.progress)))
        res.start = back(ask_box(ov, "Reel (4/5)", "'Click & Hold Anywhere!' (S = none)", optional=True,
                                 prefill=pre(res.start)))
        if res.catch:
            res.catch["rect"] = back(ask_box(ov, "Catch", "catch popup text", prefill=pre(res.catch["rect"])))
            res.name = res.catch["rect"]
        if res.shake:
            res.shake["rect"] = back(ask_box(ov, "Shake", "area where shake buttons appear",
                                             prefill=pre(res.shake["rect"])))
        return True
    except Cancelled:
        return False
    finally:
        _close()


def auto_calibrate(cfg, cap, profile: str, say=lambda m: None, stop=lambda: False,
                   before_review=lambda: None) -> bool:
    """The whole user flow: watch one fish, review, save (or adjust, then save)."""
    title = cfg.get("watchdog.window_title") or "Roblox"
    say("Catch one fish by hand. I'm watching (nothing is clicked).")
    w, c = watch(cap, title, say=say, stop=stop)
    if w is None:
        return False
    res = w.res
    if not res.reel:
        say("Couldn't find the reel bar. Use manual calibration.")
        return False
    say("Got it. Check the boxes on screen.")
    before_review()
    ans = review(res)
    if ans == "cancel":
        say("Auto-calibration cancelled")
        return False
    if ans == "no" and not adjust(res):
        say("Auto-calibration cancelled")
        return False
    out = save_all(cfg, profile, res, c)
    missing = [k for k in ("shake", "catch") if not out.get(k)]
    say("Saved" + (f"; still needs manual: {', '.join(missing)}" if missing else "") +
        ("" if out["reel"] == "good" else " (reel reference weak: reel a bit longer next time)"))
    log.info("auto-calibration saved: %s notes=%s", out, res.notes)
    return True


def relocate_reel(engine, profile: str) -> None:
    """Self-healing: follow the next fish and re-learn the reel bar (no review)."""
    from . import winrel
    title = engine.cfg.get("watchdog.window_title") or "Roblox"
    w, c = watch(engine.cap, title, timeout_s=120, reel_only=True,
                 stop=lambda: not engine.running)
    if w is None or not w.res.reel:
        engine.debug.event("recalibrate", ok=False, reason="reel not found")
        return
    ok, why = reel_box_ok(w.res, getattr(engine.d_reel, "m", None))
    if not ok:
        # live 12:11: self-heal saved a box above the strip and rated it "good"
        engine.debug.event("recalibrate", ok=False, reason=f"whole-strip check failed: {why}")
        log.info("self-heal: box NOT saved (%s)", why)
        return
    q = save_reel(engine.cfg, profile, w.res, c, auto="self-heal")
    engine.debug.event("recalibrate", ok=True, profile=profile, quality=q,
                       rect=winrel.to_abs(_rel(w.res.reel["rect"], c), c))
    log.info("self-heal: reel bar re-learned for %s (quality %s)", profile, q)
    engine.reload_after_reel = True
