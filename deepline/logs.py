"""Logging to %APPDATA%\\Deepline\\logs\\deepline.log (rotating) and the console."""
from __future__ import annotations

import logging
import logging.handlers
from collections import deque

from .paths import logs_dir

_ring: deque[str] = deque(maxlen=300)


class _RingHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            _ring.append(self.format(record))
        except Exception:
            pass


def setup(level: int = logging.INFO) -> None:
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(level)
    for h in list(root.handlers):
        root.removeHandler(h)
    fh = logging.handlers.RotatingFileHandler(
        logs_dir() / "deepline.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    root.addHandler(ch)
    rh = _RingHandler()
    rh.setFormatter(fmt)
    root.addHandler(rh)


def recent(n: int = 50) -> list[str]:
    return list(_ring)[-n:]
