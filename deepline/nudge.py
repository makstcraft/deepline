"""Nudge controller: hold, release, or short timed taps (10/20/40 ms), one controller for all rods.

Fisch's bar has no neutral input: holding accelerates it right, releasing lets it fall left.
Keeping the bar still therefore needs a duty cycle (a fraction of each frame held), which a
hold/release controller can only approximate by switching every few frames. This controller
works out the wanted acceleration, turns it into a hold fraction for the next frame, and
issues it as release / a tap of 10, 20 or 40 ms / hold, carrying the rounding error into the
next frame so the average duty is right.

Target: the fish at the bar CENTRE. Inside a dead zone of `dz` x half the bar width there is
no position correction (only velocity damping), so it does not chase detector jitter.
Optional "edge" target (for comparison): no correction while the fish is inside the bar
shrunk by `edge_m` x half-width on each side.

Bar dynamics are learned online, per reel, from our own known inputs: during the first
second (and slowly afterwards) a least-squares fit of
    dv/dt = u * A_hold - (1 - u) * A_release - k * v
where u is the hold fraction we applied (shifted by the input lag) and v the bar velocity
from the detector. A_hold, A_release, drag k (and so max speed (A_hold)/k) come out per
rod, with the bar width taken from the detector: no per-rod tables.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .controller import AlphaBeta, Decision

TAPS_MS = (10.0, 20.0, 40.0)


@dataclass
class NudgeGains:
    omega: float = 14.0       # closed-loop bandwidth (rad/s)
    zeta: float = 1.4         # damping ratio
    dz: float = 0.15          # dead zone, fraction of half the bar width
    target: str = "centre"    # "centre" | "edge"
    edge_m: float = 0.3       # edge target: margin kept from each edge, fraction of half-width
    taps: bool = True         # False = hold/release only (same brain, no taps)
    frame_s: float = 1 / 60   # how often a new frame (decision) comes
    lag_frames: int = 2       # input-to-screen delay assumed for prediction
    learn_s: float = 1.0      # fast dynamics learning window at the start of a reel


class DynEstimator:
    """Online least squares for dv/dt = u*Ah - (1-u)*Ar - k*v (forgetting after learn_s)."""

    def __init__(self, ah=1.1, ar=1.1, k=0.0):
        self.theta = np.array([ah, ar, k], float)
        self.P = np.eye(3) * 4.0
        self.n = 0

    def update(self, u: float, v: float, a: float, lam: float = 1.0) -> None:
        phi = np.array([u, -(1.0 - u), -v])
        Pphi = self.P @ phi
        g = Pphi / (lam + phi @ Pphi)
        self.theta = self.theta + g * (a - phi @ self.theta)
        self.P = (self.P - np.outer(g, Pphi)) / lam
        self.theta = np.clip(self.theta, [0.2, 0.2, 0.0], [6.0, 6.0, 6.0])
        self.n += 1

    @property
    def ah(self):
        return float(self.theta[0])

    @property
    def ar(self):
        return float(self.theta[1])

    @property
    def k(self):
        return float(self.theta[2])


class NudgeController:
    def __init__(self, gains: NudgeGains | None = None, max_coast_s: float = 0.35):
        self.g = gains or NudgeGains()
        self.max_coast_s = max_coast_s
        self.reset()

    def reset(self) -> None:
        self.fish_f = AlphaBeta(0.6, 0.15)
        self.bar_f = AlphaBeta(0.7, 0.25)
        self.est = DynEstimator()
        self.u_hist: list[float] = []
        self.carry = 0.0
        self.hold = False
        self.last_target = None
        self.t0 = None
        self.prev_v = None
        self.prev_t = None
        self.clicks = 0

    def _applied_u(self, back: int) -> float:
        return self.u_hist[-back] if len(self.u_hist) >= back else 0.0

    def step(self, r) -> Decision:
        g = self.g
        if not r.present:
            return Decision(self.hold, self.last_target)
        if self.t0 is None:
            self.t0 = r.t
        coasting = False
        if r.fish is None:
            f = self.fish_f
            if f.x is None or f.t is None or r.t - f.t > self.max_coast_s:
                return Decision(self.hold, self.last_target)
            fx, fv = min(1.0, max(0.0, f.x + f.v * (r.t - f.t))), f.v
            coasting = True
        else:
            fx, fv = self.fish_f.update(r.fish, r.t)
        bar_c = r.bar_c if r.bar_c is not None else (self.bar_f.x if self.bar_f.x is not None else 0.5)
        w = r.bar_w or 0.25
        half = w / 2
        bx, bv = self.bar_f.update(bar_c, r.t)
        # ---- learn the bar's dynamics from our own inputs (u applied lag frames ago)
        if self.prev_v is not None and r.t > self.prev_t:
            a_obs = (bv - self.prev_v) / (r.t - self.prev_t)
            free = r.bar_l is not None and r.bar_l > 0.02 and r.bar_r < 0.98
            if free and abs(a_obs) < 20:
                lam = 1.0 if r.t - self.t0 < g.learn_s else 0.995
                self.est.update(self._applied_u(g.lag_frames + 1), bv, a_obs, lam)
        self.prev_v, self.prev_t = bv, r.t
        ah, ar, k = self.est.ah, self.est.ar, self.est.k
        # ---- predict the bar over the input lag using the inputs already sent
        T = g.frame_s
        px, pv = bx, bv
        for j in range(g.lag_frames, 0, -1):
            u = self._applied_u(j)
            acc = u * ah - (1 - u) * ar - k * pv
            pv += acc * T
            px += pv * T
        pfx = fx + fv * g.lag_frames * T
        # ---- error to the target zone
        if g.target == "edge":
            lo, hi = px - half * (1 - g.edge_m), px + half * (1 - g.edge_m)
            e = (pfx - hi) if pfx > hi else (pfx - lo) if pfx < lo else 0.0
        else:
            e = pfx - px
            dzw = g.dz * half
            e = 0.0 if abs(e) < dzw else e - np.sign(e) * dzw
        # walls: the bar centre cannot pass half a width from either end
        tgt_c = min(max(px + e, half), 1 - half)
        e = tgt_c - px
        a_des = g.omega ** 2 * e + 2 * g.zeta * g.omega * (fv - pv)
        u = (a_des + ar + k * pv) / max(1e-3, ah + ar)
        u = float(min(1.0, max(0.0, u)))
        # ---- quantise to an action, carrying the rounding error
        T_ms = T * 1000.0
        want = u * T_ms + self.carry
        tap = None
        if not g.taps:
            hold = want >= 0.5 * T_ms
            got = T_ms if hold else 0.0
        elif want >= 0.85 * T_ms:
            hold, got = True, T_ms
        elif want < 0.5 * TAPS_MS[0]:
            hold, got = False, 0.0
        else:
            tap = min(TAPS_MS, key=lambda m: abs(min(m, T_ms) - want))
            hold, got = False, min(tap, T_ms)
        self.carry = float(np.clip(want - got, -T_ms, T_ms))
        applied = got / T_ms
        if (tap is not None or hold) and not (self.u_hist and self.u_hist[-1] >= 0.999 and hold):
            self.clicks += 1
        self.u_hist.append(applied)
        if len(self.u_hist) > 64:
            self.u_hist = self.u_hist[-64:]
        self.hold = hold
        self.last_target = tgt_c
        d = Decision(hold, tgt_c, e, coasting)
        d.tap_ms = tap
        return d

    def dynamics(self) -> dict:
        return {"acc_hold": round(self.est.ah, 3), "acc_release": round(self.est.ar, 3),
                "drag": round(self.est.k, 3),
                "vmax": round(self.est.ah / self.est.k, 3) if self.est.k > 0.05 else None}
