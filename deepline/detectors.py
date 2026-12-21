"""Pixel detectors. Each one reads only its calibrated region and colours.

All are plain numpy/OpenCV on small crops, so a frame costs well under a
millisecond; capture is the real limit on fps.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .paths import debug_dir

log = logging.getLogger(__name__)


def color_mask(img: np.ndarray, bgr, tol: int) -> np.ndarray:
    """True where every channel is within tol of the target colour."""
    diff = np.abs(img.astype(np.int16) - np.asarray(bgr, dtype=np.int16))
    return diff.max(axis=2) <= tol


def runs(flags: np.ndarray, max_gap: int = 0) -> list[tuple[int, int]]:
    """Contiguous True runs as (start, end_exclusive), merging gaps up to max_gap."""
    idx = np.flatnonzero(flags)
    if idx.size == 0:
        return []
    out = []
    start = prev = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i - prev > max_gap + 1:
            out.append((start, prev + 1))
            start = i
        prev = i
    out.append((start, prev + 1))
    return out


def save_debug(name: str, img: np.ndarray) -> None:
    try:
        cv2.imwrite(str(debug_dir() / f"{time.strftime('%H%M%S')}_{name}.png"), img)
    except Exception:
        log.exception("debug snapshot failed")


class _Base:
    def __init__(self, region: dict | None):
        self.region = region
        self.ok = bool(region and region.get("rect"))
        self.rect = region["rect"] if self.ok else None

    def color(self, key: str):
        c = (self.region or {}).get("colors", {}).get(key)
        return (c["bgr"], int(c.get("tol", 30))) if c else (None, 0)


# --- shake -------------------------------------------------------------------
class ShakeDetector(_Base):
    def __init__(self, region, min_blob_px: int = 60):
        super().__init__(region)
        self.min_blob = min_blob_px
        self.bgr, self.tol = self.color("button")

    def find(self, img: np.ndarray) -> tuple[int, int] | None:
        """Absolute screen point of the biggest shake button, or None."""
        if img is None or self.bgr is None:
            return None
        m = color_mask(img, self.bgr, self.tol).astype(np.uint8)
        n, _lab, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n <= 1:
            return None
        areas = stats[1:, cv2.CC_STAT_AREA]
        best = int(np.argmax(areas))
        if areas[best] < self.min_blob:
            return None
        cx, cy = cents[best + 1]
        return int(self.rect["x"] + cx), int(self.rect["y"] + cy)


# The reel bar lives in reel.py (colour-agnostic, per rod).


# --- catch popup -------------------------------------------------------------
class CatchDetector(_Base):
    def __init__(self, region, min_fraction: float = 0.02):
        super().__init__(region)
        self.bgr, self.tol = self.color("popup")
        self.min_fraction = min_fraction

    def visible(self, img: np.ndarray) -> bool:
        if img is None or self.bgr is None:
            return False
        return float(color_mask(img, self.bgr, self.tol).mean()) >= self.min_fraction


# --- cast power --------------------------------------------------------------
class CastDetector(_Base):
    def __init__(self, region):
        super().__init__(region)
        self.bgr, self.tol = self.color("fill")

    def power(self, img: np.ndarray) -> float | None:
        """Fill fraction 0..1, or None if the bar is not visible at all."""
        if img is None or self.bgr is None:
            return None
        m = color_mask(img, self.bgr, self.tol)
        horizontal = img.shape[1] >= img.shape[0]
        prof = m.mean(axis=0 if horizontal else 1) > 0.4
        if not prof.any():
            return None
        return float(prof.mean())
