"""Catch check by the game's own chat-style line: "You just caught a <fish> at 3.9kg! (14.64%)".

A reel counts as a catch ONLY when Windows OCR reads "You just caught". Anything else is
a loss with a reason (fish escaped / timeout / unknown).

Where to look is calibrated automatically, relative to the Roblox client area:
  * before the first hit: a search area derived from the reel strip box (the line is drawn
    over and just above the strip: one strip height above it down to half a strip below);
  * after a hit: the OCR line's own box, padded, stored as `catch.text_rect` (fractions of
    the client area), used first from then on; the derived area stays the fallback.
Pixels only: the area is captured like any other region, nothing is clicked or read
from the game.
"""
from __future__ import annotations

import logging
import re

import numpy as np

log = logging.getLogger(__name__)

# Live autotest 12:58: three catches were missed on garbled OCR (";GfjClFt caught a Sockeye
# Salmon at 2.7kg", "...it's yours now!"), so besides "You just caught" the core of the line
# ("caught a <name> at <n>kg"), "just caught" and the mutation popup's "yours now" count.
CAUGHT = re.compile(r"y\s*o\s*u\s+j\s*u\s*s\s*t\s+c\s*a\s*u\s*g\s*h\s*t"
                    r"|j\s*u\s*s\s*t\s+c\s*a\s*u\s*g\s*h\s*t"
                    r"|caught\s+an?\s+\S.{0,40}?\bat\s+\d+(?:[.,]\d+)?\s*kg"
                    r"|yours\s+now", re.I)
ESCAPED = re.compile(r"got\s+away|escaped|line\s+(?:snapped|broke)|fish\s+(?:was\s+)?lost", re.I)
_PART = re.compile(r"caught\s+(?:an?\s+)?(?P<name>[A-Za-z][^|]*?)\s+at\b", re.I)
_LINE = re.compile(r"caught\s+(?:an?\s+)?(?P<name>.+?)\s+at\s+(?P<kg>\d+(?:[.,]\d+)?)\s*kg", re.I)


def search_rect(strip: dict) -> dict:
    """Search area (client fractions) for the catch line, from the reel strip box."""
    x0 = max(0.0, strip["rx"] - 0.15 * strip["rw"])
    x1 = min(1.0, strip["rx"] + 1.15 * strip["rw"])
    y0 = max(0.0, strip["ry"] - 1.0 * strip["rh"])
    y1 = min(1.0, strip["ry"] + 1.5 * strip["rh"])
    return {"rx": round(x0, 5), "ry": round(y0, 5), "rw": round(x1 - x0, 5), "rh": round(y1 - y0, 5)}


def learned_rect(area: dict, line_box: tuple[int, int, int, int], img_wh: tuple[int, int]) -> dict:
    """OCR line box (pixels inside `area`'s image) -> padded box in client fractions."""
    W, H = img_wh
    x, y, w, h = line_box
    pad_x, pad_y = 0.25 * w, 1.5 * h        # names vary in length; the line can shift a little
    fx0, fy0 = max(0.0, (x - pad_x) / W), max(0.0, (y - pad_y) / H)
    fx1, fy1 = min(1.0, (x + w + pad_x) / W), min(1.0, (y + h + pad_y) / H)
    return {"rx": round(area["rx"] + fx0 * area["rw"], 5), "ry": round(area["ry"] + fy0 * area["rh"], 5),
            "rw": round((fx1 - fx0) * area["rw"], 5), "rh": round((fy1 - fy0) * area["rh"], 5)}


def classify(lines: list[tuple[str, tuple[int, int, int, int]]]):
    """OCR lines -> ("caught" | "escaped" | "none", text, line box or None)."""
    for text, box in lines:
        if CAUGHT.search(text):
            return "caught", text, box
    for text, box in lines:
        if ESCAPED.search(text):
            return "escaped", text, box
    return "none", " | ".join(t for t, _ in lines)[:200], None


def parse(text: str) -> tuple[str | None, float | None]:
    """'You just caught a Red Snapper at 3.9kg! (14.64%)' -> ('Red Snapper', 3.9)."""
    m = _LINE.search(text or "")
    if not m:
        # the line types itself in: "You just caught a Sockeye Salmon at" still names it
        p = _PART.search(text or "")
        name = re.sub(r"\s+", " ", p.group("name")).strip(" .!") if p else ""
        return (name or None), None
    name = re.sub(r"\s+", " ", m.group("name")).strip(" .!")
    try:
        kg = float(m.group("kg").replace(",", "."))
    except ValueError:
        kg = None
    return (name or None), kg


def read(img: np.ndarray | None, ocr_lines=None):
    """One OCR pass over a captured area. Returns classify()'s tuple; ("none", "", None)
    when OCR is unavailable or the image is empty."""
    if img is None or img.size == 0:
        return "none", "", None
    if ocr_lines is None:
        from .autocal import ocr_lines as _ol
        ocr_lines = _ol
    # the line is small white text with a dark outline: 2x upscale reads it reliably
    return classify(ocr_lines(img, 2.0))
