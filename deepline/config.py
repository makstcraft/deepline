"""Config with defaults, stored at %APPDATA%\\Deepline\\config.json.

Access by dotted path: cfg.get("reel.aim_ahead_s"), cfg.set("hotkeys.kill", "f8").
Unknown keys in the file are kept; missing keys are filled from DEFAULTS.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

from .paths import config_path

log = logging.getLogger(__name__)

# A region is {"x":int,"y":int,"w":int,"h":int} in absolute screen pixels.
# A colour is [b, g, r] (OpenCV order) plus a tolerance.
DEFAULTS: dict[str, Any] = {
    "version": 1,
    "hotkeys": {"toggle": "f6", "recalibrate": "f7", "kill": "f8", "record": "f9"},
    "window": {"always_on_top": True, "collapse_when_running": True, "reduce_motion": False},
    "capture": {"backend": "auto", "target_fps": 144, "monitor": 0},
    "input": {"backend": "sendinput"},
    "calibration": {
        "screen": None,  # [w, h] the calibration was made on
        "regions": {
            # each: {"rect": {...}, "colors": {name: {"bgr": [b,g,r], "tol": int}}}
            "shake": None,
            "reel": None,
            "catch": None,
            "cast": None,
        },
        "points": {},  # named click points, e.g. "bait_1": [x, y]
    },
    "cast": {
        "perfect_cast": True,
        "hold_s": 0.94,           # fallback hold time when no cast bar is calibrated
        "release_at": 0.95,       # release when cast bar fill reaches this fraction
        "max_hold_s": 2.5,
        "after_cast_wait_s": 0.4,
    },
    "shake": {
        "mode": "nav",            # "nav" (UI nav key + Enter), "click", "click_gone"
        "nav_toggle_key": "\\",   # Roblox UI navigation toggle
        "nav_press_key": "enter",
        "nav_press_every_s": 0.3,  # Enter rate in nav mode (no colour detector needed)
        "nav_retoggle_s": 3.0,     # re-toggle navigation this often (reselects the button)
        "color_hint": False,       # nav mode: press only while the shake colour is seen
        "interval_s": 0.05,
        "min_blob_px": 60,
    },
    "reel": {
        "controller": "nudge",    # "nudge" (Hold-only centre, default), "predictive", or "rl" (models/reelrl.onnx; only after a watched live test)
        "mode": "predictive",     # "predictive" or "follow"
        "aim_ahead_s": 0.18,
        "bar_control": 0.64,      # 0..1, scales controller gains
        "smoothing": 0.25,        # 0..1, low = twitchy, high = sluggish
        "deadzone": 0.01,         # fraction of bar width
        "target": "inside",       # "inside" (fixed deadzone) or "centre" (deadzone = centre_dz x half bar width); see DECISIONS
        "centre_dz": 0.1,
        "nudge_taps": False,      # controller "nudge": False = hold-only (default), True = taps
        "nudge_target": "centre", # controller "nudge": "centre" or "edge"
        "edge_guard": False,      # brake before the track ends (fitted physics); see DECISIONS
        "lost_frames": 45,        # frames without the reel UI before we call it over
        "max_coast_s": 0.35,      # how long to predict a hidden fish before giving up
        "active_profile": "default",
        "profiles": {
            # each profile: tuning + optional "calib" (per-rod reel boxes, see reel.py)
            # + "stats" (rod control / resilience from the game, used by auto-tune)
            "default": {"aim_ahead_s": 0.18, "bar_control": 0.64, "smoothing": 0.25,
                        "tuned_from": 0, "tuned_at": None,
                        "stats": {"control": 0.0, "resilience": 0.0}},
        },
    },
    # Colour-agnostic reel detector sensitivity (x noise; lower = more sensitive).
    "detect": {"bar_k": 4.0, "fish_k": 5.0, "low_conf": 0.35, "self_heal": True, "heal_conf": 0.5,
               "source": "auto", "ai_threads": 2},
    "timeouts": {
        "cast_s": 4.0,
        "wait_bite_s": 60.0,      # time to wait for the shake prompt after casting
        "shake_s": 25.0,
        "reel_s": 60.0,
        "reel_hard_s": 60.0,
        "catch_s": 4.0,
    },
    "watchdog": {
        "enabled": True,
        "stuck_s": 45,
        "action": "stop_ping",    # "retry" | "stop" | "stop_ping"
        "check_window": True,
        "window_title": "Roblox",
    },
    "stats": {"bucket_min": 10, "window_h": 2, "money_every_s": 30},
    # Auto setup when you press start. "equip" is off by default because hotbar keys
    # toggle: if the rod is already out, pressing its key puts it away.
    "setup": {"enabled": True, "focus": True, "apply_layout": False, "layout": None,
              "zoom": True, "zoom_notches": 25, "look_down": True, "look_steps": 20,
              "look_px": 25, "equip": False},
    "discord": {
        "webhook": "",
        "rare_catch": True,
        "any_mutation": True,
        "stuck": True,
        "hourly": False,
        "min_interval_s": 3.0,
    },
    "autotune": {"catches": 20},
    "experimental": {"totems": False, "bait": False},
    "totems": {
        "hotbar_slot": 4,
        "rod_slot": 1,
        "after_use": "reequip",   # "reequip" | "wait"
        "items": [
            # {"name": str, "every_min": float, "night_only": bool, "enabled": bool}
        ],
    },
    "bait": {
        "auto_swap": True,
        "stop_when_empty": True,
        "open_key": "",           # key that opens the bait picker in game (user sets it)
        "items": [
            # {"name": str, "count": int, "capacity": int}
        ],
    },
    "ui": {"panel": "stats"},
    "doctor": {"first_run_done": False},
    "debug": {"enabled": False, "snapshots": False, "record_s": 30, "control_api": True,
              "low_conf": 0.35},
}


def _migrate_controller(d: dict) -> None:
    """Once: installs saved with the old default (Predictive) move to the new default,
    Hold-only centre. Anyone who picks Predictive again afterwards keeps it."""
    if d.get("migrated_hold_centre"):
        return
    r = d.setdefault("reel", {})
    if r.get("controller") == "predictive":
        r["controller"], r["nudge_taps"], r["nudge_target"] = "nudge", False, "centre"
    d["migrated_hold_centre"] = True


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


class Config:
    def __init__(self, path: Path | None = None):
        self.path = path or config_path()
        self._lock = threading.RLock()
        self._data: dict[str, Any] = copy.deepcopy(DEFAULTS)
        self._listeners: list = []
        self.load()

    # --- persistence -------------------------------------------------------
    def load(self) -> None:
        with self._lock:
            if self.path.exists():
                try:
                    raw = json.loads(self.path.read_text(encoding="utf-8"))
                    self._data = _deep_merge(DEFAULTS, raw)
                    from .winrel import migrate
                    migrate(self._data)
                    _migrate_controller(self._data)
                except Exception:
                    log.exception("config.json is broken, keeping a backup and using defaults")
                    try:
                        self.path.replace(self.path.with_suffix(".broken.json"))
                    except OSError:
                        pass
                    self._data = copy.deepcopy(DEFAULTS)
            self.save()

    def save(self) -> None:
        with self._lock:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._data, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)

    # --- access ------------------------------------------------------------
    def get(self, dotted: str, default: Any = None) -> Any:
        with self._lock:
            cur: Any = self._data
            for part in dotted.split("."):
                if not isinstance(cur, dict) or part not in cur:
                    return default
                cur = cur[part]
            return copy.deepcopy(cur)

    def set(self, dotted: str, value: Any, save: bool = True) -> None:
        with self._lock:
            parts = dotted.split(".")
            cur = self._data
            for part in parts[:-1]:
                if not isinstance(cur.get(part), dict):
                    cur[part] = {}
                cur = cur[part]
            cur[parts[-1]] = value
            if save:
                self.save()
        for fn in list(self._listeners):
            try:
                fn(dotted, value)
            except Exception:
                log.exception("config listener failed")

    def on_change(self, fn) -> None:
        self._listeners.append(fn)

    def snapshot(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._data)

    def public_snapshot(self) -> dict:
        """Snapshot safe to send to the UI: the webhook is masked."""
        d = self.snapshot()
        hook = d.get("discord", {}).get("webhook", "")
        d["discord"]["webhook"] = ""
        d["discord"]["webhook_set"] = bool(hook)
        return d
