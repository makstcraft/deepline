"""RL reel controller for the app: models/reelrl.onnx behind the ReelController interface.

Builds the same 9 observations the simulator gives the policy (deepline.ai.rlsim):
bar centre, bar velocity, fish x, fish velocity, offset, bar width, progress,
progress change per second, previous action. Velocities use the same smoothing
as the simulator, with the real frame time instead of a fixed 1/60 s. A hidden
fish coasts on its velocity like the predictive controller.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..controller import Decision

ROOT = Path(__file__).resolve().parents[2]


def model_path() -> Path | None:
    for p in (ROOT / "models" / "reelrl.onnx", ROOT / "app" / "models" / "reelrl.onnx"):
        if p.exists():
            return p
    return None


class RLController:
    def __init__(self, path: Path | None = None, max_coast_s: float = 0.35):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path or model_path()), o, providers=["CPUExecutionProvider"])
        self.max_coast_s = max_coast_s
        self.reset()

    def reset(self) -> None:
        self.t = None
        self.f = self.b = None
        self.fv = self.bv = 0.0
        self.prog = 0.3
        self.dprog = 0.0
        self.hold = False
        self.fish_t = None

    def step(self, r) -> Decision:
        if not r.present:
            return Decision(self.hold)
        dt = 1 / 60 if self.t is None else max(1e-3, min(0.2, r.t - self.t))
        self.t = r.t
        bc = r.bar_c if r.bar_c is not None else self.b
        if bc is None:
            return Decision(self.hold)
        if r.fish is not None:
            fs = r.fish
            self.fish_t = r.t
        elif self.f is not None and self.fish_t is not None and r.t - self.fish_t <= self.max_coast_s:
            fs = self.f + self.fv * dt
        else:
            return Decision(self.hold)
        if self.f is not None:
            self.fv = 0.7 * self.fv + 0.3 * (fs - self.f) / dt
            self.bv = 0.6 * self.bv + 0.4 * (bc - self.b) / dt
        self.f, self.b = fs, bc
        if r.progress is not None:
            self.dprog = 0.8 * self.dprog + 0.2 * (r.progress - self.prog) / dt
            self.prog = r.progress
        w = r.bar_w or 0.25
        o = np.array([[bc, self.bv, fs, self.fv, fs - bc, w, self.prog, self.dprog, float(self.hold)]], np.float32)
        p = float(self.sess.run(None, {"obs": o})[0][0, 0])
        self.hold = p > 0.5
        return Decision(self.hold, fs, fs - bc)
