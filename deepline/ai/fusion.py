"""Runtime fusion: classical detector + ONNX model + passive input check.

FusedReelDetector has the same interface as reel.RodReelDetector (read, reset,
rect, progress, progress_rect, band_px, start_seen, ok, ...), so the engine and
replay use it unchanged. Setting `detect.source`:
    "classical"  classical only (old behaviour)
    "ai"         model only
    "auto"       per frame, the more confident source, with hysteresis (default)

Per frame in auto:
  * both sources read the strip; each gives a confidence (classical: min of bar
    and fish confidence; model: its peak-mass confidence)
  * the current source is kept unless the other is clearly better (+0.1) or the
    current one drops below `low_conf`; this stops flicker between sources
  * bar and fish are chosen separately (a rod's classical bar can be fine
    while its fish finder misses); positions are not smoothed again here,
    the controller's alpha-beta filters do that
  * if every source is below `low_conf`, the fish is reported missing so the
    predictive controller coasts on its velocity estimate (reel.max_coast_s);
    the bar confidence stays low so the engine's self-heal triggers an
    auto-recalibration after a bad reel, as before
Input check (passive, sends nothing): the engine reports each frame's hold
decision via note_input(); over the first `probe_frames` frames of a reel the
bar track of each source is checked against those inputs
(inputcheck.verify). A source whose "bar" doesn't follow our input while the
other's does is down-weighted (x0.5 confidence) for the rest of the reel.
"""
from __future__ import annotations

import logging
import time
from collections import deque
from pathlib import Path

import numpy as np

from ..reel import ReelReading

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]


def rod_model_path(profile_name: str | None) -> Path | None:
    """Per-rod routing is gone: one model serves every rod. models/rod_models.json and the
    Flimsy-only B2 model stay on disk (pinned) but are not read at runtime. Kept so old
    callers get None."""
    return None


FATHOM_VERSION = "1.0"      # Fathom 1.0 = ReelNet loop038, INT8 (models/README.md)


def fathom_info() -> dict:
    """Name, version and size of the installed Fathom model (for Settings / About)."""
    p = model_path()
    if p is None:
        return {"installed": False, "version": FATHOM_VERSION}
    return {"installed": True, "version": FATHOM_VERSION, "file": p.name,
            "kb": round(p.stat().st_size / 1024, 1), "int8": "int8" in p.name}


def model_path() -> Path | None:
    # INT8 first (half the size, real-val accuracy within 1 point of fp32); fp32 as fallback
    for p in (ROOT / "models" / "reelnet.int8.onnx", ROOT / "models" / "reelnet.onnx",
              ROOT / "app" / "models" / "reelnet.onnx"):
        if p.exists():
            return p
    return None


class OnnxModel:
    def __init__(self, path: Path, threads: int = 2):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0].name
        shp = self.s.get_inputs()[0].shape
        self.h, self.w = int(shp[2]), int(shp[3])

    def __call__(self, img: np.ndarray) -> np.ndarray:
        import cv2
        x = cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_AREA)
        x = x.astype(np.float32).transpose(2, 0, 1)[None] * (1 / 255.0)
        return self.s.run(None, {self.inp: x})[0][0]   # bar_l bar_r fish vis conf


class FusedReelDetector:
    def __init__(self, classical, model: OnnxModel | None, source: str = "auto",
                 low_conf: float = 0.35, probe_frames: int = 36):
        self.c = classical
        self.m = model
        self.source = source if model is not None else "classical"
        self.low_conf = low_conf
        self.probe_frames = probe_frames
        # the model only needs the box, not the classical reference
        self.rect = classical.rect
        self.ok = bool(classical.ok or (self.m is not None and self.rect and self.source != "classical"))
        self.reset()

    # -- pass-through ----------------------------------------------------------
    def __getattr__(self, k):            # progress_rect, band_px, start_seen, progress, ...
        return getattr(self.c, k)

    def reset(self) -> None:
        if hasattr(self.c, "reset"):
            self.c.reset()
        self.cur = "ai" if self.source == "ai" else "classical"
        self.hist: deque = deque(maxlen=3)
        self.n = 0
        self.holds: list[bool] = []
        self.tracks = {"classical": [], "ai": []}
        self.fish_tracks = {"classical": [], "ai": []}
        self.weight = {"classical": 1.0, "ai": 1.0}
        self.check: dict | None = None
        self.wins = {"classical": 0, "ai": 0, "none": 0}   # bar source per frame
        self.model_ms: float | None = None                 # Fathom inference time, smoothed

    def note_input(self, hold: bool) -> None:
        if self.n <= self.probe_frames:
            self.holds.append(bool(hold))

    # -- main --------------------------------------------------------------------
    def read(self, img, t: float = 0.0) -> ReelReading:
        if img is None:
            return ReelReading(False, t=t)
        rc = self.c.read(img, t) if self.c.ok else ReelReading(False, t=t)
        if self.source == "classical" or self.m is None:
            rc.method = "classical"
            return rc
        t_m = time.perf_counter()
        o = self.m(img)
        dt = (time.perf_counter() - t_m) * 1000
        self.model_ms = dt if self.model_ms is None else 0.9 * self.model_ms + 0.1 * dt
        self.last_model = o
        rm = ReelReading(present=o[4] >= self.low_conf * 0.5, fish=float(o[2]) if o[3] > 0.5 else None,
                         bar_l=float(min(o[0], o[1])), bar_r=float(max(o[0], o[1])), t=t,
                         conf_bar=float(o[4]), conf_fish=float(o[4] if o[3] > 0.5 else 0.0),
                         method="fathom")
        self.n += 1
        self._probe(rc, rm)
        wc, wa = self.weight["classical"], self.weight["ai"]
        cb_c = (rc.conf_bar if rc.present else 0.0) * wc
        cf_c = (rc.conf_fish if rc.fish is not None else 0.0) * wc
        cb_a = float(o[4]) * wa
        cf_a = (float(o[4]) if o[3] > 0.5 else 0.0) * wa
        if self.source == "ai":
            bar_src = fish_src = "ai"
        else:
            # Bar and fish are fused separately: one rod's classical bar can be
            # perfect while its fish finder misses (Blade of Glop). Hysteresis on
            # the bar source stops flicker.
            other = "ai" if self.cur == "classical" else "classical"
            cb = {"classical": cb_c, "ai": cb_a}
            if cb[other] > cb[self.cur] + 0.1 or cb[self.cur] < self.low_conf <= cb[other]:
                self.cur = other
            bar_src = self.cur
            fish_src = "ai" if cf_a >= cf_c else "classical"
        rb = rm if bar_src == "ai" else rc
        rf = rm if fish_src == "ai" else rc
        r = ReelReading(present=rb.present or rf.present, fish=rf.fish, bar_l=rb.bar_l, bar_r=rb.bar_r,
                        t=t, conf_bar=max(cb_c, cb_a) if bar_src != "ai" or True else cb_a,
                        conf_fish=max(cf_c, cf_a), progress=rc.progress, covered=rc.covered and cb_a < self.low_conf)
        r.conf_bar = cb_a if bar_src == "ai" else cb_c
        r.conf_fish = cf_a if fish_src == "ai" else cf_c
        if max(cb_c, cb_a) < self.low_conf and max(cf_c, cf_a) < self.low_conf:
            # nobody is sure: drop the fish -> the controller coasts on its velocity
            r.fish = None
            r.method = "coast"
            self.wins["none"] += 1
        else:
            # logs/UI name the model "fathom" (internal source key stays "ai")
            nb, nf = (("fathom" if x == "ai" else x) for x in (bar_src, fish_src))
            r.method = nb if nb == nf else f"{nb}+{nf}"
            self.wins[bar_src] += 1
        cc, cm = min(cb_c, cf_c), min(cb_a, cf_a)
        # No extra positional smoothing here: the controller's alpha-beta filters
        # already smooth, and a median adds lag (100 ms at 30 fps recordings).
        r.extra = {"conf_classical": round(cc, 3), "conf_ai": round(cm, 3),
                   "check": self.check, "weights": dict(self.weight)}
        return r

    def _probe(self, rc: ReelReading, rm: ReelReading) -> None:
        if self.n > self.probe_frames:
            return
        for name, r in (("classical", rc), ("ai", rm)):
            self.tracks[name].append(np.nan if r.bar_l is None else (r.bar_l + r.bar_r) / 2)
            self.fish_tracks[name].append(np.nan if r.fish is None else r.fish)
        if self.n == self.probe_frames and len(self.holds) >= self.probe_frames // 2:
            from .inputcheck import verify
            k = min(len(self.holds), len(self.tracks["ai"]))
            hold = np.array(self.holds[:k])
            res = {}
            for name in ("classical", "ai"):
                res[name] = verify(np.array(self.tracks[name][:k]) * 1000,
                                   np.array(self.fish_tracks[name][:k]) * 1000, hold)
            self.check = res
            good = {n_: v["verdict"] == "confirmed" for n_, v in res.items()}
            for name in ("classical", "ai"):
                other = "ai" if name == "classical" else "classical"
                if good[other] and not good[name]:
                    self.weight[name] = 0.5
            log.info("input check: %s", {k_: v["verdict"] for k_, v in res.items()})


def wrap(classical, detect_cfg: dict | None, profile_name: str | None = None):
    """Build the runtime reel detector from the classical one + settings."""
    cfg = detect_cfg or {}
    source = cfg.get("source", "auto")
    if source == "classical":
        return classical
    p = model_path()          # one model for all rods (no per-rod routing)
    log.info("reel model: %s", p)
    if p is None:
        log.info("no reel model found; using the classical detector")
        return classical
    try:
        m = OnnxModel(p, int(cfg.get("ai_threads", 2)))
    except Exception:
        log.exception("could not load the reel model; using the classical detector")
        return classical
    return FusedReelDetector(classical, m, source, float(cfg.get("low_conf", 0.35)))
