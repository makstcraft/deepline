"""Reel-box guard: decides WHEN to re-locate the reel strip during a reel, and runs the
locator off the control thread.

Why (Dec 12 live autotest): the stored strip box sat too high (the reel strip was at the
box's bottom edge or below it). The old code ran the locator once, on the control thread,
~0.35 s into the reel: it blocked input for 835 ms, found nothing, and the reel then ran
60 s on junk read from the game world. Now:

  * reel start: try every RETRY_S for up to START_S (the bar UI needs a moment to settle),
    and log loudly if nothing valid was found;
  * the first reel of a session always verifies the stored box (whole-bar check) even if
    the crops look fine;
  * later in the reel: if under half the crops are valid over STALE_S, re-locate again;
  * if a re-locate was tried and still no valid crop for ABORT_S into the reel: give up on
    the reel cleanly ("no valid crop") instead of fighting junk until the 60 s cap.

The policy is pure (times in, decisions out) so it is tested with a fake clock.
"""
from __future__ import annotations

import threading
from collections import deque

RETRY_S = 0.4
START_S = 3.0
STALE_S = 3.0
STALE_SHARE = 0.5
ABORT_S = 10.0
MIN_FRAMES = 6          # crops needed in the window before judging it


class BoxGuard:
    def __init__(self, t0: float, verify: bool = False):
        self.t0 = t0
        self.verify = verify            # first reel of the session: check the stored box
        self.hist: deque[tuple[float, bool]] = deque()
        self.last_valid = t0
        self.last_try = None
        self.tries = 0
        self.found = False              # a job confirmed or moved the box this reel
        self.warned = False

    def note(self, t: float, ok: bool | None) -> None:
        if ok is None:
            return
        self.hist.append((t, ok))
        while self.hist and t - self.hist[0][0] > STALE_S:
            self.hist.popleft()
        if ok:
            self.last_valid = t

    def share(self, t: float, span: float) -> tuple[float, int]:
        xs = [ok for (ts, ok) in self.hist if t - ts <= span]
        return (sum(xs) / len(xs) if xs else 1.0), len(xs)

    def want(self, t: float, busy: bool) -> str | None:
        """Reason to start a locate job now, or None."""
        if busy:
            return None
        dt = t - self.t0
        since = t - self.last_try if self.last_try is not None else 1e9
        if dt <= START_S:
            if since < RETRY_S:
                return None
            if self.verify and self.tries == 0 and dt >= RETRY_S:
                return "first reel: verify stored box"
            sh, n = self.share(t, RETRY_S)
            if n >= MIN_FRAMES and sh < STALE_SHARE and not self.found:
                return "reel start: crop shows no reel"
            return None
        if since < STALE_S:
            return None
        sh, n = self.share(t, STALE_S)
        if n >= MIN_FRAMES and sh < STALE_SHARE and dt >= STALE_S:
            return f"stale box: crop valid {sh:.0%} over {STALE_S:.0f} s"
        return None

    def started(self, t: float) -> None:
        self.last_try = t
        self.tries += 1

    def start_window_over(self, t: float) -> bool:
        """True once, when the start window ends with no valid box found: caller warns."""
        if self.warned or self.found or t - self.t0 <= START_S:
            return False
        sh, n = self.share(t, START_S)
        if n >= MIN_FRAMES and sh < STALE_SHARE:
            self.warned = True
            return True
        return False

    def abort(self, t: float) -> bool:
        return self.tries > 0 and t - self.t0 >= ABORT_S and t - self.last_valid >= ABORT_S


class LocateJob:
    """Runs fn() in a daemon thread; poll .done / .result from the control loop."""

    def __init__(self, fn, why: str):
        self.why = why
        self.done = False
        self.result = None
        self.error = None
        self._t = threading.Thread(target=self._run, args=(fn,), daemon=True, name="locate")
        self._t.start()

    def _run(self, fn):
        try:
            self.result = fn()
        except Exception as ex:   # noqa: BLE001
            self.error = ex
        finally:
            self.done = True
