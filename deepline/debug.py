"""Debug mode: live JSONL event log, annotated failure snapshots, frame recording.

Everything here is a no-op unless debug is enabled (run.bat --debug or the
Settings toggle). All files go to %APPDATA%\\Deepline\\debug\\:

  live.jsonl            one JSON object per event (rotates at ~20 MB to live.1.jsonl)
  snapshots/            <time>_<reason>.png + .json, newest 200 kept
  recordings/<time>/    raw region frames + meta.json, for `python -m deepline.replay`
  control.json          port + token of the local control API (only while it runs)
"""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .paths import debug_dir

log = logging.getLogger(__name__)

MAX_SNAPSHOTS = 200
MAX_LOG_BYTES = 20_000_000


def _jsonable(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if hasattr(o, "__dict__"):
        return {k: v for k, v in vars(o).items() if not k.startswith("_")}
    return str(o)


class Debug:
    def __init__(self, cfg):
        self.cfg = cfg
        self.forced = False          # set by --debug for this run
        self._lock = threading.Lock()
        self._fh = None
        self._last_snap: dict[str, float] = {}
        self.recording_until = 0.0
        self.rec_dir: Path | None = None
        self.rec_n = 0

    @property
    def on(self) -> bool:
        return self.forced or bool(self.cfg.get("debug.enabled"))

    def dir(self, *parts: str) -> Path:
        d = debug_dir().joinpath(*parts)
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ------------------------------------------------------------ event log
    def event(self, kind: str, **data) -> None:
        if not self.on:
            return
        rec = {"t": round(time.time(), 4), "kind": kind, **data}
        line = json.dumps(rec, default=_jsonable, separators=(",", ":"))
        with self._lock:
            try:
                p = self.dir() / "live.jsonl"
                if self._fh is None or self._fh.closed:
                    self._fh = open(p, "a", encoding="utf-8")
                self._fh.write(line + "\n")
                self._fh.flush()
                if self._fh.tell() > MAX_LOG_BYTES:
                    self._fh.close()
                    p.replace(p.with_name("live.1.jsonl"))
            except Exception:
                log.exception("debug event write failed")

    # ------------------------------------------------------------ snapshots
    def snapshot(self, reason: str, img: np.ndarray | None, marks: dict | None = None,
                 state: dict | None = None, min_gap_s: float = 2.0) -> Path | None:
        """Save an annotated PNG + JSON. Rate-limited per reason."""
        if not self.on or img is None:
            return None
        now = time.time()
        if now - self._last_snap.get(reason, 0) < min_gap_s:
            return None
        self._last_snap[reason] = now
        try:
            d = self.dir("snapshots")
            stem = f"{time.strftime('%Y%m%d-%H%M%S')}-{int(now * 1000) % 1000:03d}_{reason}"
            cv2.imwrite(str(d / f"{stem}.png"), annotate(img, marks or {}))
            (d / f"{stem}.json").write_text(json.dumps({"reason": reason, "marks": marks,
                                                        "state": state}, default=_jsonable,
                                                       indent=1), encoding="utf-8")
            self._prune(d)
            return d / f"{stem}.png"
        except Exception:
            log.exception("snapshot failed")
            return None

    @staticmethod
    def _prune(d: Path) -> None:
        pngs = sorted(d.glob("*.png"))
        for old in pngs[:-MAX_SNAPSHOTS]:
            old.unlink(missing_ok=True)
            old.with_suffix(".json").unlink(missing_ok=True)

    # ------------------------------------------------------------ recording
    def start_recording(self, seconds: float, meta: dict) -> Path:
        self.rec_dir = self.dir("recordings", time.strftime("%Y%m%d-%H%M%S"))
        self.rec_n = 0
        (self.rec_dir / "meta.json").write_text(json.dumps(meta, default=_jsonable, indent=1),
                                                encoding="utf-8")
        self.recording_until = time.time() + seconds
        log.info("recording %ss of frames to %s", seconds, self.rec_dir)
        return self.rec_dir

    @property
    def recording(self) -> bool:
        return self.rec_dir is not None and time.time() < self.recording_until

    def record_frame(self, region: str, img: np.ndarray | None) -> None:
        """Called by the engine each time it grabs a region. Cheap when not recording."""
        if img is None or not self.recording:
            return
        self.rec_n += 1
        try:
            cv2.imwrite(str(self.rec_dir / f"{self.rec_n:06d}_{region}_{time.time():.4f}.png"), img)
        except Exception:
            log.exception("record frame failed")


def annotate(img: np.ndarray, m: dict) -> np.ndarray:
    """Draw detector results onto a copy of a region image.

    marks (all x in 0..1 across the image): bar_l, bar_r, fish, target, progress,
    band (y0, y1 in pixels), text lines in "text".
    """
    out = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    scale = max(1, int(400 / max(1, out.shape[1])))
    if scale > 1:
        out = cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    h, w = out.shape[:2]
    X = lambda v: int(v * w)  # noqa: E731
    if m.get("band"):
        y0, y1 = (int(v * scale) for v in m["band"])
        cv2.line(out, (0, y0), (w, y0), (120, 120, 120), 1)
        cv2.line(out, (0, y1), (w, y1), (120, 120, 120), 1)
    if m.get("bar_l") is not None and m.get("bar_r") is not None:
        cv2.rectangle(out, (X(m["bar_l"]), 1), (X(m["bar_r"]), h - 2), (214, 227, 126), 2)
    if m.get("fish") is not None:
        cv2.line(out, (X(m["fish"]), 0), (X(m["fish"]), h), (255, 255, 255), 2)
    if m.get("target") is not None:
        x = X(m["target"])
        for y in range(0, h, 6):
            cv2.line(out, (x, y), (x, min(h, y + 3)), (69, 122, 255), 2)
    if m.get("progress") is not None:
        cv2.rectangle(out, (0, h - 5), (X(m["progress"]), h - 1), (69, 122, 255), -1)
    for i, t in enumerate(m.get("text", [])):
        cv2.putText(out, str(t), (4, 14 + 14 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    return out
