"""Colour-agnostic reel detection, calibrated per rod.

Every rod skin draws the reel UI differently (see docs/reel-ui.md), so nothing
here looks for a colour. Instead each rod profile stores what its *empty
track* looks like, and we look for what's different from it.

Geometry (all inside the rod's calibrated outer box):

    +--------------------------------------------+  <- outer box (incl. fish overhang)
    |  above strip: only the fish marker reaches |
    |============================================|  <- band: track + player bar
    |  below strip: only the fish marker reaches |
    +--------------------------------------------+

* Player bar: average each column over the band's middle rows -> 1D colour
  signal; distance to the background signal; widest contiguous run above the
  noise threshold = bar. Any colour, gradient, texture or arrow icons work.
* Fish marker: same distance in the above/below strips; strongest narrow peak.
* Fallback: per-rod HSV histogram back-projection when the main bar method has
  low confidence (e.g. a rod whose bar is close to the track colour).
* Temporal smoothing over a few frames; the strips' background slowly adapts
  away from the bar/fish so static changes (hint text fading out, particles
  settling) don't become false fish.
* Progress bar fill, reel-start template ("Click & Hold Anywhere!") and the
  fish-name text box are separate optional signals.
"""
from __future__ import annotations

import json
import logging
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .detectors import runs
from .paths import app_dir

log = logging.getLogger(__name__)


def rod_dir(profile_name: str) -> Path:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", profile_name).strip("_") or "rod"
    d = app_dir() / "rods" / slug
    d.mkdir(parents=True, exist_ok=True)
    return d


def col_signal(img: np.ndarray, y0: int, y1: int) -> np.ndarray:
    """Mean colour per column over rows y0..y1 -> (W, 3) float32."""
    if y1 <= y0:
        return np.zeros((img.shape[1], 3), np.float32)
    return img[y0:y1].astype(np.float32).mean(axis=0)


def col_dist(sig: np.ndarray, bg: np.ndarray) -> np.ndarray:
    return np.sqrt(((sig - bg) ** 2).sum(axis=1))


@dataclass
class ReelReading:
    present: bool
    fish: float | None = None
    bar_l: float | None = None
    bar_r: float | None = None
    t: float = 0.0
    conf_bar: float = 0.0
    conf_fish: float = 0.0
    progress: float | None = None
    method: str = "diff"
    covered: bool = False
    extra: dict = field(default_factory=dict)

    @property
    def bar_c(self):
        return None if self.bar_l is None else (self.bar_l + self.bar_r) / 2

    @property
    def bar_w(self):
        return None if self.bar_l is None else self.bar_r - self.bar_l


# ----------------------------------------------------------------- geometry
class Geometry:
    def __init__(self, calib: dict):
        r = calib["rect"]
        self.rect = r
        self.W, self.H = int(r["w"]), int(r["h"])
        b0, b1 = calib["band"]
        self.b0, self.b1 = max(0, int(b0)), min(self.H, int(b1))
        bh = self.b1 - self.b0
        # middle rows of the band only: borders/frames live at the edges
        self.m0 = self.b0 + bh // 4
        self.m1 = max(self.m0 + 1, self.b1 - bh // 4)
        gap = max(1, bh // 10)
        self.a0, self.a1 = 0, max(0, self.b0 - gap)                # above strip
        self.c0, self.c1 = min(self.H, self.b1 + gap), self.H        # below strip
        self.has_above = self.a1 - self.a0 >= 2
        self.has_below = self.c1 - self.c0 >= 2


# ----------------------------------------------------------------- building
def resample_reference(ref: dict, W: int) -> dict:
    """Stretch the per-column background signals to a new box width."""
    out = dict(ref)
    for k, v in ref.items():
        if k.startswith("bg_") and isinstance(v, np.ndarray) and v.ndim == 2:
            src = np.linspace(0, 1, len(v))
            dst = np.linspace(0, 1, W)
            out[k] = np.stack([np.interp(dst, src, v[:, ch]) for ch in range(v.shape[1])],
                              axis=1).astype(np.float32)
    return out


def build_reference(frames: list[np.ndarray], calib: dict) -> dict:
    """From ~3 s of frames of the outer box while the reel is running (bar moving),
    build the background reference with a per-column temporal median."""
    g = Geometry(calib)
    band = np.stack([col_signal(f, g.m0, g.m1) for f in frames])
    above = np.stack([col_signal(f, g.a0, g.a1) for f in frames]) if g.has_above else None
    below = np.stack([col_signal(f, g.c0, g.c1) for f in frames]) if g.has_below else None
    ref = {"bg_band": np.median(band, axis=0)}
    noise = np.median(np.abs(band - ref["bg_band"]).max(axis=2), axis=0)
    ref["noise_band"] = float(max(4.0, np.median(noise)))
    for name, arr in (("above", above), ("below", below)):
        if arr is not None:
            ref[f"bg_{name}"] = np.median(arr, axis=0)
            ref[f"noise_{name}"] = float(max(4.0, np.median(
                np.median(np.abs(arr - ref[f"bg_{name}"]).max(axis=2), axis=0))))
    # How much did the bar move? If it sat still the median contains the bar.
    widths, centers = [], []
    thr = 4 * ref["noise_band"] + 10
    for s in band:
        d = col_dist(s, ref["bg_band"])
        rr = runs(d > thr, max_gap=max(2, g.W // 33))
        if rr:
            a, b = max(rr, key=lambda r: r[1] - r[0])
            widths.append(b - a)
            centers.append((a + b) / 2)
    ref["bar_w_px"] = float(np.median(widths)) if widths else 0.0
    ref["moved_px"] = float(np.ptp(centers)) if len(centers) > 1 else 0.0
    ref["quality"] = "good" if ref["moved_px"] > ref["bar_w_px"] * 1.2 else "bar_did_not_move"
    # HSV histogram of bar pixels vs track pixels (fallback detector).
    try:
        bar_px, trk_px = [], []
        for f, s in zip(frames, band):
            d = col_dist(s, ref["bg_band"])
            mask = d > thr
            hsv = cv2.cvtColor(f[g.m0:g.m1], cv2.COLOR_BGR2HSV).reshape(-1, g.W, 3)
            if mask.any():
                bar_px.append(hsv[:, mask].reshape(-1, 3))
            if (~mask).any():
                trk_px.append(hsv[:, ~mask].reshape(-1, 3))
        if bar_px and trk_px:
            hb = _hist(np.concatenate(bar_px))
            ht = _hist(np.concatenate(trk_px))
            ratio = hb / (hb + ht + 1e-6)
            ref["hsv_ratio"] = ratio.astype(np.float32)
    except Exception:
        log.exception("hsv histogram failed")
    return ref


def _hist(px: np.ndarray) -> np.ndarray:
    h, _, _ = np.histogram2d(px[:, 0].astype(float), px[:, 1].astype(float),
                             bins=[18, 8], range=[[0, 180], [0, 256]])
    return h / max(1.0, h.sum())


def save_reference(profile_name: str, ref: dict) -> str:
    d = rod_dir(profile_name)
    arrays = {k: v for k, v in ref.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(d / "reel.npz", **arrays)
    scal = {k: v for k, v in ref.items() if not isinstance(v, np.ndarray)}
    (d / "reel.json").write_text(json.dumps(scal, indent=1), encoding="utf-8")
    return str(d)


def load_reference(profile_name: str) -> dict | None:
    d = rod_dir(profile_name)
    if not (d / "reel.npz").exists():
        return None
    ref = dict(np.load(d / "reel.npz"))
    try:
        ref.update(json.loads((d / "reel.json").read_text(encoding="utf-8")))
    except Exception:
        pass
    return ref


# ----------------------------------------------------------------- detector
class RodReelDetector:
    """Reads one rod's reel UI. `profile` is the rod profile dict from config."""

    def __init__(self, profile: dict | None, profile_name: str | None = None,
                 sens: dict | None = None, ref: dict | None = None):
        self.profile = profile or {}
        calib = self.profile.get("calib")
        self.ok = bool(calib and calib.get("rect") and calib.get("band"))
        self.rect = calib["rect"] if self.ok else None
        self.ref = ref
        if self.ok and self.ref is None and profile_name:
            self.ref = load_reference(profile_name)
        if self.ok and self.ref is None:
            log.warning("rod %s has a reel box but no reference; recalibrate it", profile_name)
            self.ok = False
        sens = sens or {}
        self.k_bar = float(sens.get("bar_k", 4.0))      # x noise; lower = more sensitive
        self.k_fish = float(sens.get("fish_k", 5.0))
        self.low_conf = float(sens.get("low_conf", 0.35))
        self.g = Geometry(calib) if self.ok else None
        if self.ok and len(self.ref["bg_band"]) != self.g.W:
            self.ref = resample_reference(self.ref, self.g.W)  # window was resized
        self.band_px = (self.g.b0, self.g.b1) if self.g else None
        self.hist_bar: deque = deque(maxlen=3)
        self._bg_above = self.ref.get("bg_above").copy() if self.ok and "bg_above" in self.ref else None
        self._bg_below = self.ref.get("bg_below").copy() if self.ok and "bg_below" in self.ref else None
        self._bg_band = self.ref["bg_band"].copy() if self.ok else None
        calib = calib or {}
        self.progress_rect = calib.get("progress_rect")
        self.start_rect = calib.get("start_rect")
        self.name_rect = calib.get("name_rect")
        self.start_tpl = None
        if self.start_rect and profile_name:
            p = rod_dir(profile_name) / "start.png"
            if p.exists():
                t = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                r = self.start_rect
                if t is not None and isinstance(r, dict) and r.get("w") and r.get("h") and \
                        (t.shape[1], t.shape[0]) != (int(r["w"]), int(r["h"])):
                    # saved at the calibration window size; the box is resolved for the window
                    # as it is now (same shape, other size): scale the template to match
                    t = cv2.resize(t, (int(r["w"]), int(r["h"])), interpolation=cv2.INTER_AREA)
                self.start_tpl = t

    def reset(self) -> None:
        self.hist_bar.clear()
        if self.ok:
            self._bg_band = self.ref["bg_band"].copy()
            if "bg_above" in self.ref:
                self._bg_above = self.ref["bg_above"].copy()
            if "bg_below" in self.ref:
                self._bg_below = self.ref["bg_below"].copy()

    # -- player bar ---------------------------------------------------------
    def _bar_diff(self, img) -> tuple[int, int, float, float] | None:
        g, ref = self.g, self.ref
        d = col_dist(col_signal(img, g.m0, g.m1), self._bg_band)
        thr = self.k_bar * ref["noise_band"] + 8
        hot = d > thr
        rr = runs(hot, max_gap=max(2, g.W // 33))
        if not rr:
            return None
        a, b = max(rr, key=lambda r: r[1] - r[0])
        w = b - a
        frac_hot = float(hot.mean())
        if w < max(3, g.W // 40):
            return None
        exp = ref.get("bar_w_px") or w
        if w > max(2.0 * exp, 0.7 * g.W):
            # Far wider than this rod's bar: the reel UI is gone or something covers it.
            return -1, -1, 0.0, frac_hot
        fit = max(0.0, 1 - abs(w - exp) / max(exp, 1))
        contrast = min(1.0, float(d[a:b].mean()) / (2 * thr))
        return a, b, round(0.6 * fit + 0.4 * contrast, 3), frac_hot

    def _bar_hsv(self, img) -> tuple[int, int, float] | None:
        ratio = self.ref.get("hsv_ratio")
        if ratio is None:
            return None
        g = self.g
        hsv = cv2.cvtColor(img[g.m0:g.m1], cv2.COLOR_BGR2HSV)
        hi = np.clip((hsv[..., 0].astype(int) * 18) // 180, 0, 17)
        si = np.clip((hsv[..., 1].astype(int) * 8) // 256, 0, 7)
        p = ratio[hi, si].mean(axis=0)
        rr = runs(p > 0.6, max_gap=max(2, g.W // 33))
        if not rr:
            return None
        a, b = max(rr, key=lambda r: r[1] - r[0])
        if b - a < max(3, g.W // 40):
            return None
        return a, b, round(float(p[a:b].mean()) * 0.8, 3)

    # -- fish ---------------------------------------------------------------
    def _fish(self, img, bar: tuple[int, int] | None) -> tuple[float | None, float, np.ndarray]:
        g, ref = self.g, self.ref
        score = np.zeros(g.W, np.float32)
        thr = 0.0
        n = 0
        if self._bg_above is not None:
            score = np.maximum(score, col_dist(col_signal(img, g.a0, g.a1), self._bg_above)
                               - ref["noise_above"])
            thr += ref["noise_above"]
            n += 1
        if self._bg_below is not None:
            score = np.maximum(score, col_dist(col_signal(img, g.c0, g.c1), self._bg_below)
                               - ref["noise_below"])
            thr += ref["noise_below"]
            n += 1
        if n == 0:
            return None, 0.0, score
        thr = self.k_fish * thr / n + 6
        sm = np.convolve(score, np.ones(3) / 3, mode="same")
        i = int(np.argmax(sm))
        peak = float(sm[i])
        if peak < thr:
            return None, 0.0, sm
        half = peak / 2
        lo = i
        while lo > 0 and sm[lo - 1] > half:
            lo -= 1
        hi = i
        while hi < g.W - 1 and sm[hi + 1] > half:
            hi += 1
        width = hi - lo + 1
        narrow = width <= max(4, int(0.06 * g.W))
        # second-best peak away from this one: a clear winner is more trustworthy
        mask = sm.copy()
        mask[max(0, lo - 3):hi + 4] = 0
        second = float(mask.max()) if mask.size else 0.0
        sep = 1 - min(1.0, second / peak) if peak > 0 else 0
        conf = min(1.0, (peak / thr - 1) / 1.5 + 0.3) * (1.0 if narrow else 0.3) * (0.5 + 0.5 * sep)
        return (lo + hi + 1) / 2 / g.W, round(conf, 3), sm

    def _adapt(self, img, keep: list[tuple[int, int]]) -> None:
        """Slowly pull the strip/band backgrounds toward the current frame, except
        near the bar and fish. Static changes stop looking like a fish in ~1 s."""
        g = self.g
        mask = np.ones(g.W, bool)
        for a, b in keep:
            mask[max(0, a):min(g.W, b)] = False
        a_ = 0.03
        if self._bg_above is not None:
            s = col_signal(img, g.a0, g.a1)
            self._bg_above[mask] += a_ * (s[mask] - self._bg_above[mask])
        if self._bg_below is not None:
            s = col_signal(img, g.c0, g.c1)
            self._bg_below[mask] += a_ * (s[mask] - self._bg_below[mask])
        s = col_signal(img, g.m0, g.m1)
        self._bg_band[mask] += 0.01 * (s[mask] - self._bg_band[mask])

    # -- main ---------------------------------------------------------------
    def read(self, img: np.ndarray | None, t: float = 0.0) -> ReelReading:
        if not self.ok or img is None or img.shape[1] != self.g.W:
            return ReelReading(False, t=t)
        method = "diff"
        res = self._bar_diff(img)
        frac_hot = res[3] if res else 0.0
        bar = conf_bar = None
        if res and res[0] >= 0:
            bar, conf_bar = (res[0], res[1]), res[2]
        if conf_bar is None or conf_bar < self.low_conf:
            alt = self._bar_hsv(img)
            if alt and (conf_bar is None or alt[2] > conf_bar):
                bar, conf_bar, method = (alt[0], alt[1]), alt[2], "hsv"
        # Something big in front of the track (popup, menu): nearly everything differs.
        covered = frac_hot > 0.6 and (conf_bar or 0) < 0.3
        if covered:
            bar = conf_bar = None
        if bar:
            self.hist_bar.append(bar)
            bl = float(np.median([b[0] for b in self.hist_bar]))
            br = float(np.median([b[1] for b in self.hist_bar]))
        else:
            self.hist_bar.clear()
            bl = br = None
        fish, conf_fish, _ = self._fish(img, bar)
        if fish is not None and conf_fish < self.low_conf * 0.6:
            fish = None
        keep = []
        if bar:
            keep.append((bar[0] - 4, bar[1] + 4))
        if fish is not None:
            fx = int(fish * self.g.W)
            keep.append((fx - 6, fx + 7))
        if not covered:
            self._adapt(img, keep)
        W = self.g.W
        present = bar is not None and (conf_bar or 0) >= self.low_conf * 0.5
        return ReelReading(present=present, fish=fish,
                           bar_l=bl / W if bl is not None else None,
                           bar_r=br / W if br is not None else None, t=t,
                           conf_bar=conf_bar or 0.0, conf_fish=conf_fish, method=method,
                           covered=covered)

    # -- separate signals ---------------------------------------------------
    @staticmethod
    def progress(img: np.ndarray | None) -> float | None:
        """Fill ratio of the progress bar, colour-agnostic.

        Uses the leftmost and rightmost columns as "filled" and "empty" anchors
        and counts the contiguous run from the left that looks like the left end.
        Returns None when both ends look alike (0 % or 100 %, can't tell)."""
        if img is None or img.shape[1] < 8:
            return None
        h = img.shape[0]
        s = col_signal(img, h // 3, max(h // 3 + 1, 2 * h // 3))
        left, right = s[1:4].mean(axis=0), s[-4:-1].mean(axis=0)
        if np.sqrt(((left - right) ** 2).sum()) < 25:
            return None
        dl = col_dist(s, left)
        dr = col_dist(s, right)
        filled = dl < dr
        rr = runs(filled, max_gap=2)
        if not rr or rr[0][0] > 3:
            return 0.0
        return round(rr[0][1] / len(s), 3)

    def start_seen(self, img_gray: np.ndarray | None) -> float:
        """Template score 0..1 for the reel-start text, if calibrated."""
        if self.start_tpl is None or img_gray is None:
            return 0.0
        t = self.start_tpl
        if img_gray.shape[0] < t.shape[0] or img_gray.shape[1] < t.shape[1]:
            return 0.0
        return float(cv2.matchTemplate(img_gray, t, cv2.TM_CCOEFF_NORMED).max())


_NAME = re.compile(r"\bAn?\s+(.+?)\s*!", re.I)


def parse_reel_name(text: str) -> str | None:
    m = _NAME.search(text or "")
    return m.group(1).strip() if m else None
