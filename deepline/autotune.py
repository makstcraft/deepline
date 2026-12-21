"""Auto-tune reel gains over N reels for the active rod profile.

Simple and safe: the tuner tries a small grid of variants around the current
settings, one reel each, round-robin. Each reel is scored by how much of the
time the fish stayed inside our bar (plus a bonus if the catch landed). After N
reels the best-scoring variant is saved to the profile. Settings never jump far
from the starting point in one run.
"""
from __future__ import annotations

import logging
import time
from collections import defaultdict

log = logging.getLogger(__name__)


def stats_start_point(control: float, resilience: float) -> dict:
    """Starting gains from a rod's in-game stats (heuristic, see DECISIONS.md).

    Control makes the player bar wider, so the fish stays inside with less
    braking: lower bar_control. Resilience slows progress loss, so losing the fish
    briefly costs less and we can aim further ahead (more aggressive)."""
    c = max(0.0, min(0.5, control))
    r = max(0.0, min(100.0, resilience))
    return {"bar_control": round(max(0.3, 0.75 - 0.8 * c), 3),
            "aim_ahead_s": round(0.15 + 0.001 * r, 3)}


class AutoTune:
    def __init__(self, cfg):
        self.cfg = cfg
        self.active = False
        self.target = 20
        self.done = 0
        self.variants: list[dict] = []
        self.scores: dict[int, list[float]] = defaultdict(list)
        self.idx = 0

    def start(self, n: int | None = None) -> None:
        base = self._base()
        a, b = base["aim_ahead_s"], base["bar_control"]
        self.variants = []
        for da in (-0.06, 0.0, 0.06):
            for db in (-0.12, 0.0, 0.12):
                self.variants.append({**base,
                                      "aim_ahead_s": round(min(0.6, max(0.0, a + da)), 3),
                                      "bar_control": round(min(1.0, max(0.0, b + db)), 3)})
        self.target = int(n or self.cfg.get("autotune.catches", 20))
        self.done, self.idx = 0, 0
        self.scores.clear()
        self.active = True
        log.info("auto-tune started: %d reels, %d variants", self.target, len(self.variants))

    def cancel(self) -> None:
        self.active = False

    def _base(self) -> dict:
        base = {"aim_ahead_s": float(self.cfg.get("reel.aim_ahead_s")),
                "bar_control": float(self.cfg.get("reel.bar_control")),
                "smoothing": float(self.cfg.get("reel.smoothing"))}
        prof = self.cfg.get(f"reel.profiles.{self.cfg.get('reel.active_profile')}") or {}
        st = prof.get("stats") or {}
        if not prof.get("tuned_from") and (st.get("control") or st.get("resilience")):
            base.update(stats_start_point(float(st.get("control") or 0),
                                          float(st.get("resilience") or 0)))
        return base

    def gains_for_next_reel(self) -> dict | None:
        if not self.active:
            return None
        self.idx = self.done % len(self.variants)
        return self.variants[self.idx]

    def report(self, in_bar_fraction: float, caught: bool,
               progress_rate: float | None = None) -> None:
        """Score one reel. With a calibrated progress bar the main signal is how fast
        progress went up during the fight (learned every reel, win or lose)."""
        if not self.active:
            return
        score = in_bar_fraction + (0.25 if caught else 0.0)
        if progress_rate is not None:
            # ~0.1/s is a decent fight; scale so it outweighs the in-bar fraction.
            score = 0.4 * in_bar_fraction + 6.0 * progress_rate + (0.1 if caught else 0.0)
        self.scores[self.idx].append(score)
        self.done += 1
        if self.done >= self.target:
            self._finish()

    def _finish(self) -> None:
        self.active = False
        means = {i: sum(s) / len(s) for i, s in self.scores.items() if s}
        if not means:
            return
        best = self.variants[max(means, key=means.get)]
        prof = self.cfg.get("reel.active_profile", "default")
        for k in ("aim_ahead_s", "bar_control", "smoothing"):
            self.cfg.set(f"reel.{k}", best[k], save=False)
        self.cfg.set(f"reel.profiles.{prof}", {**best, "tuned_from": self.done,
                                               "tuned_at": time.time()})
        log.info("auto-tune done for %s: %s", prof, best)

    def status(self) -> dict:
        return {"active": self.active, "done": self.done, "target": self.target}
