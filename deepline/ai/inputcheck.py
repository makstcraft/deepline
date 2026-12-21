"""Input-response check: which thing on the reel track obeys our mouse?

Fisch physics: holding the mouse pushes the player bar right, releasing lets it
fall left. The fish ignores our input. So over a short hold/release probe
(~150 ms each) the bar's ACCELERATION follows the input sign and the fish's
doesn't. That identifies the bar on any rod skin, with no colour knowledge:

1. Background = per-column temporal median of the band over the probe frames
   (the bar moves during the probe, so it drops out of the median).
2. Candidates per frame = runs of columns that differ from that background.
3. Link candidates into tracks (nearest centre, frame to frame).
4. Score each track: correlation of its acceleration with the input sign,
   tried at a few frame lags (capture + game latency).
5. Best positive track = player bar. Its width/colour = the rod's bar look.
   A thin track that doesn't correlate = the fish.

Offline (the user fishing by hand, input unknown): `infer_holds` recovers the
input from a labelled bar's acceleration, so recordings can still validate.
Nothing here sends input; the engine decides when to probe.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..detectors import runs
from ..reel import col_dist, col_signal


@dataclass
class Track:
    xs: list = field(default_factory=list)   # (frame index, centre, width) in px
    last: float = 0.0

    def centres(self, n: int) -> np.ndarray:
        c = np.full(n, np.nan, np.float32)
        for i, x, _ in self.xs:
            c[i] = x
        return c

    @property
    def width(self) -> float:
        return float(np.median([w for _, _, w in self.xs])) if self.xs else 0.0


@dataclass
class CheckResult:
    ok: bool
    bar_corr: float = 0.0
    lag: int = 0
    bar_w_px: float = 0.0
    bar_centres: np.ndarray | None = None
    fish_centres: np.ndarray | None = None
    second_corr: float = 0.0
    n_tracks: int = 0
    reason: str = ""

    @property
    def margin(self) -> float:
        return self.bar_corr - max(0.0, self.second_corr)


def band_signals(frames: list[np.ndarray], band: tuple[int, int]) -> np.ndarray:
    b0, b1 = band
    bh = b1 - b0
    m0, m1 = b0 + bh // 4, max(b0 + bh // 4 + 1, b1 - bh // 4)
    return np.stack([col_signal(f, m0, m1) for f in frames])


def candidate_tracks(sig: np.ndarray, min_w: int = 3, k: float = 4.0) -> list[Track]:
    n, W, _ = sig.shape
    bg = np.median(sig, axis=0)
    dist = np.stack([col_dist(s, bg) for s in sig])
    noise = float(np.median(np.abs(dist - np.median(dist, axis=0)))) + 2.0
    thr = k * noise + 8
    tracks: list[Track] = []
    gate = 0.08 * W
    for i in range(n):
        rr = [r for r in runs(dist[i] > thr, max_gap=max(2, W // 30)) if r[1] - r[0] >= min_w]
        for a, b in rr:
            c, w = (a + b) / 2, b - a
            best, bd = None, gate
            for t in tracks:
                if t.xs and t.xs[-1][0] < i and i - t.xs[-1][0] <= 3:
                    d = abs(t.last - c) + 0.3 * abs(t.width - w)
                    if d < bd:
                        best, bd = t, d
            if best is None:
                best = Track()
                tracks.append(best)
            best.xs.append((i, c, w))
            best.last = c
    return [t for t in tracks if len(t.xs) >= max(6, n // 3)]


def accel(c: np.ndarray) -> np.ndarray:
    """Second difference of a centre track, NaN-safe (gaps interpolated)."""
    x = c.copy()
    idx = np.arange(len(x))
    ok = ~np.isnan(x)
    if ok.sum() < 4:
        return np.full(len(x), np.nan)
    x[~ok] = np.interp(idx[~ok], idx[ok], x[ok])
    v = np.convolve(np.diff(x), np.ones(3) / 3, mode="same")
    a = np.diff(v)
    out = np.full(len(x), np.nan)
    out[1:-1] = a
    out[~ok] = np.nan
    return out


def velocity(c: np.ndarray, k: int = 3) -> np.ndarray:
    """Smoothed first difference over +-k frames, NaN-safe."""
    x = c.copy()
    idx = np.arange(len(x))
    ok = ~np.isnan(x)
    if ok.sum() < 4:
        return np.full(len(x), np.nan)
    x[~ok] = np.interp(idx[~ok], idx[ok], x[ok])
    v = np.full(len(x), np.nan)
    v[k:-k] = (x[2 * k:] - x[:-2 * k]) / (2 * k)
    return v


def corr_with_input(c: np.ndarray, hold: np.ndarray, lags=range(0, 7)) -> tuple[float, int]:
    """Correlate the track's velocity with the integrated input (hold = +accel).
    Velocity is a sum of many accelerations, so it beats pixel quantisation
    where the raw second difference doesn't."""
    a = velocity(c)
    u = np.cumsum(np.where(hold, 1.0, -1.0))
    u = u - np.convolve(u, np.ones(15) / 15, mode="same")  # drop drift / wall stops
    best, bl = -1.0, 0
    for lag in lags:
        aa = a[lag:]
        uu = u[:len(u) - lag] if lag else u
        m = ~np.isnan(aa)
        if m.sum() < 6 or np.std(aa[m]) < 1e-6 or np.std(uu[m]) < 1e-6:
            continue
        r = float(np.corrcoef(aa[m], uu[m])[0, 1])
        if r > best:
            best, bl = r, lag
    return best, bl


def check(frames: list[np.ndarray], hold: np.ndarray, band: tuple[int, int],
          min_corr: float = 0.3, min_margin: float = 0.15) -> CheckResult:
    """Identify the player bar from a probe. frames[i] was captured after hold[i]."""
    if len(frames) < 12:
        return CheckResult(False, reason="too few frames")
    sig = band_signals(frames, band)
    tracks = candidate_tracks(sig)
    if not tracks:
        return CheckResult(False, reason="nothing moves on the track")
    n = len(frames)
    W = frames[0].shape[1]
    scored = sorted(((corr_with_input(t.centres(n), hold), t) for t in tracks),
                    key=lambda z: z[0][0], reverse=True)
    (r, lag), best = scored[0]
    # The probe is short, so the bar barely moves and partly sits in the median:
    # often only its two edges (and arrow icons) show as separate runs. They move
    # rigidly together, the fish doesn't: merge every rigid co-mover into one bar.
    cb = best.centres(n)
    group, rest = [best], []
    for (rr, _), t in scored[1:]:
        ct = t.centres(n)
        m = ~np.isnan(cb) & ~np.isnan(ct)
        if m.sum() >= 4 and np.median(np.abs(cb[m] - ct[m])) < 0.6 * W and \
                np.std(cb[m] - ct[m]) < 0.006 * W + 1.5 and np.ptp(cb[m]) > 3:
            group.append(t)
        else:
            rest.append((rr, t))
    lo = np.full(n, np.nan)
    hi = np.full(n, np.nan)
    for t in group:
        for i, c, w in t.xs:
            lo[i] = np.nanmin([lo[i], c - w / 2])
            hi[i] = np.nanmax([hi[i], c + w / 2])
    bar_c = (lo + hi) / 2
    bar_w = float(np.nanmedian(hi - lo))
    second = rest[0][0] if rest else 0.0
    fish = None
    thin = [t for (_, t) in rest if t.width < 0.6 * bar_w]
    if thin:
        fish = max(thin, key=lambda t: len(t.xs)).centres(n)
    ok = r >= min_corr and (r - max(0.0, second)) >= min_margin
    return CheckResult(ok, round(r, 3), lag, bar_w, bar_c, fish,
                       round(second, 3), len(tracks),
                       "" if ok else f"weak: corr {r:.2f}, next {second:.2f}")


def infer_holds(bar_centres: np.ndarray, lag: int = 2) -> np.ndarray:
    """Recover the (unknown) input from a bar track: accelerating right = held.
    Used to validate on recordings where the user fished by hand."""
    a = accel(np.asarray(bar_centres, np.float32))
    a = np.nan_to_num(a)
    h = a > 0
    if lag:
        h = np.concatenate([h[lag:], np.repeat(h[-1:], lag)])
    return h


def agrees(result: CheckResult, bar_l: float | None, bar_r: float | None, W: int,
           i: int = -1, tol: float = 0.05) -> bool | None:
    """Does a detector's bar (fractions) match the probe's bar at frame i?"""
    if not result.ok or result.bar_centres is None or bar_l is None:
        return None
    c = result.bar_centres
    idx = np.flatnonzero(~np.isnan(c))
    if not len(idx):
        return None
    j = idx[-1] if i < 0 else idx[np.argmin(np.abs(idx - i))]
    return abs(c[j] / W - (bar_l + bar_r) / 2) <= tol


def verify(bar_c: np.ndarray, fish_c: np.ndarray | None, hold: np.ndarray,
           min_corr: float = 0.3) -> dict:
    """Check a detector's bar/fish tracks (px or fractions, NaN = missing) over a
    probe against the input. Returns a verdict:
      confirmed  bar follows the input, fish doesn't
      swapped    the 'fish' follows the input better: detector mixed them up
      unsure     neither follows clearly (probe too short, bar at a wall, ...)"""
    rb, lb = corr_with_input(np.asarray(bar_c, np.float32), hold)
    rf, lf = (corr_with_input(np.asarray(fish_c, np.float32), hold)
              if fish_c is not None else (-1.0, 0))
    if rb >= min_corr and rb > rf + 0.15:
        v = "confirmed"
    elif rf >= min_corr and rf > rb + 0.15:
        v = "swapped"
    else:
        v = "unsure"
    return {"verdict": v, "bar_corr": round(rb, 3), "fish_corr": round(rf, 3), "lag": lb}
