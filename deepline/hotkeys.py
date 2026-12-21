"""Global hotkeys via pynput. Defaults: F6 start/stop, F7 recalibrate, F8 kill.

The kill hotkey is handled first and synchronously: it releases every held key and
button before anything else runs, so it works even if the engine thread is stuck.
"""
from __future__ import annotations

import logging
import threading
from typing import Callable

log = logging.getLogger(__name__)

try:
    from pynput import keyboard as _kb
except Exception:  # pragma: no cover - pynput missing or no display
    _kb = None


def _key_name(key) -> str | None:
    if _kb is None:
        return None
    if isinstance(key, _kb.Key):
        return key.name.lower()
    ch = getattr(key, "char", None)
    if ch:
        return ch.lower()
    vk = getattr(key, "vk", None)
    if vk is not None and 0x70 <= vk <= 0x7B:
        return f"f{vk - 0x6F}"
    return None


class Hotkeys:
    def __init__(self, bindings: dict[str, str], handlers: dict[str, Callable[[], None]],
                 kill: Callable[[], None]):
        self.bindings = {k: v.lower() for k, v in bindings.items()}
        self.handlers = handlers
        self.kill = kill
        self._listener = None

    def rebind(self, bindings: dict[str, str]) -> None:
        self.bindings = {k: v.lower() for k, v in bindings.items()}
        log.info("hotkeys: %s", self.bindings)

    def _on_press(self, key) -> None:
        name = _key_name(key)
        if not name:
            return
        if name == self.bindings.get("kill"):
            try:
                self.kill()
            except Exception:
                log.exception("kill handler failed")
            return
        for action, bound in self.bindings.items():
            if action != "kill" and name == bound and action in self.handlers:
                threading.Thread(target=self._safe, args=(action,), daemon=True).start()

    def _safe(self, action: str) -> None:
        try:
            self.handlers[action]()
        except Exception:
            log.exception("hotkey %s failed", action)

    def start(self) -> None:
        if _kb is None:
            log.warning("pynput not available; global hotkeys disabled")
            return
        try:
            self._listener = _kb.Listener(on_press=self._on_press)
            self._listener.daemon = True
            self._listener.start()
            log.info("hotkeys active: %s", self.bindings)
        except Exception:
            log.exception("could not start hotkey listener")

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
