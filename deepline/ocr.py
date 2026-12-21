"""Catch popup OCR using Windows' built-in OCR (via the winocr package).

If OCR is not available, every field comes back as "unknown" and the catch is
still logged. Parsing is regex-based and deliberately forgiving.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

RARITIES = ["Mythical", "Exotic", "Secret", "Legendary", "Limited", "Relic", "Fragment",
            "Gemstone", "Divine", "Rare", "Unusual", "Uncommon", "Common", "Trash"]
RARE_SET = {"Mythical", "Exotic", "Secret", "Legendary", "Limited", "Relic", "Divine",
            "Fragment", "Gemstone"}
RARITY_RANK = {r: i for i, r in enumerate(reversed(RARITIES))}

_ocr_fn = None
_ocr_checked = False


def _load():
    global _ocr_fn, _ocr_checked
    if _ocr_checked:
        return _ocr_fn
    _ocr_checked = True
    try:
        import winocr  # type: ignore
        from PIL import Image

        def run(img_bgr: np.ndarray) -> str:
            pil = Image.fromarray(img_bgr[:, :, ::-1].copy())
            res = winocr.recognize_pil_sync(pil, "en")
            if isinstance(res, dict):
                return res.get("text", "")
            return getattr(res, "text", "") or ""

        _ocr_fn = run
        log.info("OCR: Windows OCR via winocr")
    except Exception as e:
        log.warning("OCR unavailable (%s); catches will be logged as unknown", e)
        _ocr_fn = None
    return _ocr_fn


@dataclass
class CatchInfo:
    name: str = "unknown"
    weight_kg: float | None = None
    rarity: str = "unknown"
    mutation: str | None = None
    raw: str = ""


_WEIGHT = re.compile(r"(\d+(?:[.,]\d+)?)\s*kg", re.I)


def parse(text: str) -> CatchInfo:
    info = CatchInfo(raw=text)
    if not text.strip():
        return info
    m = _WEIGHT.search(text)
    if m:
        try:
            info.weight_kg = float(m.group(1).replace(",", "."))
        except ValueError:
            pass
    for r in RARITIES:
        if re.search(rf"\b{r}\b", text, re.I):
            info.rarity = r
            break
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    # Name: the first line that is not just a weight / rarity / filler.
    for ln in lines:
        clean = _WEIGHT.sub("", ln).strip(" -:()")
        if not clean or clean.lower() in {r.lower() for r in RARITIES}:
            continue
        if re.fullmatch(r"[\d\W]+", clean):
            continue
        words = clean.split()
        # Fisch shows mutations as a word before the fish name (e.g. "<Mutation> <Fish>").
        # We can't know every mutation name, so we only split when there are 3+ words.
        if len(words) >= 3:
            info.mutation = words[0]
            info.name = " ".join(words[1:])
        else:
            info.name = clean
        break
    return info


def read_catch(img_bgr: np.ndarray | None) -> CatchInfo:
    fn = _load()
    if fn is None or img_bgr is None:
        return CatchInfo()
    try:
        # Upscale small text; Windows OCR does much better on ~2x.
        import cv2
        big = cv2.resize(img_bgr, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        return parse(fn(big))
    except Exception:
        log.exception("OCR failed")
        return CatchInfo()


def is_rare(rarity: str) -> bool:
    return rarity in RARE_SET


def read_text(img_bgr: np.ndarray | None) -> str:
    """Raw OCR text of an image ("" if OCR is unavailable)."""
    fn = _load()
    if fn is None or img_bgr is None:
        return ""
    try:
        import cv2
        return fn(cv2.resize(img_bgr, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
    except Exception:
        log.exception("OCR failed")
        return ""


_MONEY = re.compile(r"([\d][\d,.\s]*)\s*([kKmMbB]?)")


def parse_money(text: str) -> float | None:
    """'$12,345' / 'C$ 1.2M' -> 12345 / 1200000. None if no number."""
    best = None
    for m in _MONEY.finditer(text or ""):
        raw = m.group(1).replace(" ", "")
        mult = {"k": 1e3, "m": 1e6, "b": 1e9}.get(m.group(2).lower(), 1)
        if mult == 1:
            raw = raw.replace(",", "")
            if raw.count(".") > 1:
                raw = raw.replace(".", "")
        else:
            raw = raw.replace(",", ".")
        try:
            v = float(raw) * mult
        except ValueError:
            continue
        best = v if best is None else max(best, v)
    return best
