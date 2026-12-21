"""Totems on a timer and bait auto-swap. Both experimental and off by default.

Totems: press the totem hotbar key, click to use it, then press the rod slot key
(or wait 2 s). Only runs between casts, never mid-reel.

Bait: Fisch has no on-screen bait counter we can rely on yet, so counts are
tracked by us (one bait per cast) from what the user enters. Swapping presses
the user-set "open" key and clicks the calibrated point for the next bait
(calibration.points["bait_<n>"]). If that point isn't calibrated we stop or keep
going without bait as configured. Treat this as a scaffold to finish in game.
"""
from __future__ import annotations

import logging
import time

log = logging.getLogger(__name__)


class Extras:
    def __init__(self, cfg, inp, click=None):
        self.cfg = cfg
        self.inp = inp
        # click(pt|None) -> bool; the engine passes one that refuses points outside Roblox
        self.click = click or (lambda pt=None: (self.inp.click(*pt) if pt else self.inp.click(),
                                                True)[1])
        self.last_used: dict[int, float] = {}
        self.started = time.time()

    # totems -------------------------------------------------------------
    def totem_timers(self) -> list[dict]:
        out = []
        now = time.time()
        for i, t in enumerate(self.cfg.get("totems.items") or []):
            every = float(t.get("every_min") or 15) * 60
            last = self.last_used.get(i, self.started)
            out.append({**t, "index": i, "next_in_s": max(0.0, last + every - now),
                        "every_s": every})
        return out

    def due_totems(self) -> list[int]:
        if not self.cfg.get("experimental.totems"):
            return []
        return [t["index"] for t in self.totem_timers()
                if t.get("enabled") and not t.get("night_only") and t["next_in_s"] <= 0]

    def use_totem(self, index: int) -> None:
        slot = str(self.cfg.get("totems.hotbar_slot", 4))
        rod = str(self.cfg.get("totems.rod_slot", 1))
        log.info("using totem %d from slot %s", index, slot)
        self.inp.release_all()
        self.inp.tap(slot)
        time.sleep(0.4)
        self.click(None)
        time.sleep(1.2)
        if self.cfg.get("totems.after_use") == "reequip":
            self.inp.tap(rod)
            time.sleep(0.5)
        else:
            time.sleep(2.0)
        self.last_used[index] = time.time()

    # bait ---------------------------------------------------------------
    def current_bait(self) -> dict | None:
        for b in self.cfg.get("bait.items") or []:
            if int(b.get("count", 0)) > 0:
                return b
        return None

    def on_cast(self) -> str:
        """Called once per cast. Returns "ok", "swapped" or "empty"."""
        if not self.cfg.get("experimental.bait"):
            return "ok"
        items = self.cfg.get("bait.items") or []
        for i, b in enumerate(items):
            if int(b.get("count", 0)) > 0:
                b["count"] = int(b["count"]) - 1
                self.cfg.set("bait.items", items)
                if b["count"] == 0 and self.cfg.get("bait.auto_swap"):
                    return "swapped" if self._swap_to(i + 1) else "empty"
                return "ok"
        return "empty"

    def _swap_to(self, start: int) -> bool:
        items = self.cfg.get("bait.items") or []
        key = (self.cfg.get("bait.open_key") or "").strip()
        for j in range(start, len(items)):
            if int(items[j].get("count", 0)) > 0:
                pt = (self.cfg.get("calibration.points") or {}).get(f"bait_{j + 1}")
                if not key or not pt:
                    log.warning("bait swap: open key or bait_%d point not set", j + 1)
                    return False
                self.inp.tap(key)
                time.sleep(0.5)
                if not self.click((pt[0], pt[1])):
                    log.warning("bait swap click blocked: point outside Roblox")
                    return False
                time.sleep(0.3)
                self.inp.tap(key)
                log.info("swapped to bait %s", items[j].get("name"))
                return True
        return False
