"""Reel controller: decides each frame whether to hold the mouse.

Fisch's reel bar is a binary-input system: holding pushes the bar right,
releasing lets it fall left. So the controller computes a signed "push" value
and holds while it is positive.

Predictive mode
  * an alpha-beta filter tracks fish position and velocity,
  * the target is where the fish will be aim_ahead_s from now,
  * PD control: push = error + kd * (target_velocity - bar_velocity),
    where kd grows with bar_control (more braking, less overshoot),
  * the push value is low-pass smoothed, with a small deadzone (hysteresis)
    so we don't flicker the mouse every frame.

Follow mode (fallback): hold while the fish is right of the bar's centre.
"""
from __future__ import annotations

from dataclasses import dataclass

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # any reading with present/fish/bar_l/bar_r/bar_c/bar_w/t
    from .reel import ReelReading


class AlphaBeta:
    def __init__(self, alpha: float = 0.6, beta: float = 0.15):
        self.alpha, self.beta = alpha, beta
        self.x: float | None = None
        self.v = 0.0
        self.t: float | None = None

    def update(self, z: float, t: float) -> tuple[float, float]:
        if self.x is None or self.t is None:
            self.x, self.t, self.v = z, t, 0.0
            return z, 0.0
        dt = max(1e-4, t - self.t)
        pred = self.x + self.v * dt
        r = z - pred
        self.x = pred + self.alpha * r
        self.v = self.v + self.beta * r / dt
        self.t = t
        return self.x, self.v

    def reset(self) -> None:
        self.x = self.t = None
        self.v = 0.0


@dataclass
class Gains:
    aim_ahead_s: float = 0.18
    bar_control: float = 0.64
    smoothing: float = 0.25
    deadzone: float = 0.01
    # "inside": fixed deadzone (above), the original behaviour. "centre": deadzone =
    # centre_dz * half the bar width, so the band around the middle scales with the rod
    target: str = "inside"
    centre_dz: float = 0.1
    # edge guard: brake before a wall. Uses the bar physics fitted from live logs
    # (tools/physfit.py, Flimsy): ~1.5 strip/s^2 either way, ~0.17 s capture-to-effect.
    edge_guard: bool = False
    eg_acc: float = 1.5
    eg_lag_s: float = 0.17


@dataclass
class Decision:
    hold: bool
    target: float | None = None
    error: float | None = None
    coasting: bool = False
    tap_ms: float | None = None   # nudge controller: press for this long instead of hold/release


class ReelController:
    def __init__(self, gains: Gains, mode: str = "predictive", max_coast_s: float = 0.35):
        self.g = gains
        self.max_coast_s = max_coast_s
        self.mode = mode
        self.fish_f = AlphaBeta(0.6, 0.15)
        self.bar_f = AlphaBeta(0.7, 0.25)
        self.push = 0.0
        self.hold = False
        self.last_target: float | None = None

    def reset(self) -> None:
        self.fish_f.reset()
        self.bar_f.reset()
        self.push = 0.0
        self.hold = False
        self.last_target = None

    def step(self, r: "ReelReading") -> Decision:
        if not r.present:
            return Decision(self.hold, self.last_target)
        coasting = False
        if r.fish is None:
            # Fish briefly hidden (particles, overlap): coast on the velocity estimate
            # for up to max_coast_s, then just hold position.
            f = self.fish_f
            if f.x is None or f.t is None or r.t - f.t > self.max_coast_s or self.mode == "follow":
                return Decision(self.hold, self.last_target)
            fish_est = min(1.0, max(0.0, f.x + f.v * (r.t - f.t)))
            coasting = True
        else:
            fish_est = r.fish
        bar_c = r.bar_c
        if bar_c is None:
            # Bar not seen (e.g. covered by the fish). Use our filter's estimate.
            bar_c = self.bar_f.x if self.bar_f.x is not None else 0.5

        if self.mode == "follow":
            self.hold = fish_est > bar_c
            self.last_target = fish_est
            return Decision(self.hold, fish_est, fish_est - bar_c)

        if coasting:
            fx, fv = fish_est, self.fish_f.v
        else:
            fx, fv = self.fish_f.update(fish_est, r.t)
        bx, bv = self.bar_f.update(bar_c, r.t)
        target = fx + fv * self.g.aim_ahead_s
        half = (r.bar_w or 0.2) / 2
        target = min(max(target, half), 1 - half)
        err = target - bx
        kd = 0.05 + 0.25 * self.g.bar_control
        raw = err + kd * (fv - bv)
        a = min(0.95, max(0.0, self.g.smoothing))
        self.push = a * self.push + (1 - a) * raw
        dz = self.g.centre_dz * half if self.g.target == "centre" else self.g.deadzone
        if self.push > dz:
            self.hold = True
        elif self.push < -dz:
            self.hold = False
        if self.g.edge_guard:
            ahead = bx + bv * self.g.eg_lag_s                 # where the bar is when our input lands
            stop = bv * bv / (2 * max(0.1, self.g.eg_acc))    # distance needed to stop from bv
            if bv < 0 and ahead - half < stop:
                self.hold = True
            elif bv > 0 and (1 - half) - ahead < stop:
                self.hold = False
        self.last_target = target
        return Decision(self.hold, target, err, coasting)
