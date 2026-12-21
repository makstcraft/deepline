"""Tap timing jitter of InputBackend.mouse_tap, measured on a recording backend.

Run: .venv\\Scripts\\python -m tests.test_tap_timing

No input is sent anywhere: the backend only timestamps its down/up calls, so this measures
the timer and scheduling path (what decides tap length), not SendInput or the game.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deepline.inputs import NullBackend  # noqa: E402


class Stamp(NullBackend):
    def __init__(self):
        super().__init__()
        self.ev = []

    def _button(self, button, down):
        self.ev.append((down, time.perf_counter()))


def measure(n: int = 150) -> dict:
    b = Stamp()
    out = {}
    for ms in (10, 20, 40):
        lens = []
        for _ in range(n):
            b.ev.clear()
            b.mouse_tap(ms)
            time.sleep(ms / 1000 + 0.012)       # next frame-ish
            if len(b.ev) == 2 and b.ev[0][0] and not b.ev[1][0]:
                lens.append((b.ev[1][1] - b.ev[0][1]) * 1000)
        a = np.array(lens)
        err = a - ms
        out[f"{ms}ms"] = {"n": len(a), "mean_ms": round(float(a.mean()), 3),
                          "jitter_sd_ms": round(float(a.std()), 3),
                          "p99_abs_err_ms": round(float(np.percentile(np.abs(err), 99)), 3),
                          "max_ms": round(float(a.max()), 3)}
    return out


def main() -> int:
    r = measure()
    print(json.dumps(r, indent=1))
    bad = [k for k, v in r.items() if v["p99_abs_err_ms"] > 2.0 or v["n"] < 140]
    print(json.dumps({"failed": len(bad), "over_2ms_p99": bad}))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
