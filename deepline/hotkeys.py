"""Global hotkeys via the Win32 RegisterHotKey API. Defaults: F6 start/stop, F7 recalibrate, F8 kill.

No keyboard hook: Windows posts WM_HOTKEY to our own thread only for the registered keys.
The kill hotkey is handled first and synchronously on that thread: it releases every held
key and button before anything else runs, so it works even if the engine thread is stuck.
While Deepline runs, the registered keys go to Deepline, not to the focused window.
"""
from __future__ import annotations

import logging
import sys
import threading
from typing import Callable

log = logging.getLogger(__name__)

WM_HOTKEY, WM_QUIT, WM_APP = 0x0312, 0x0012, 0x8000
WM_REBIND = WM_APP + 1
MOD_NOREPEAT = 0x4000

# JS KeyboardEvent.key names (lower-cased, as the Settings UI stores them) -> virtual-key codes.
_NAMED = {"esc": 0x1B, "escape": 0x1B, "space": 0x20, " ": 0x20, "pageup": 0x21, "pagedown": 0x22,
          "end": 0x23, "home": 0x24, "arrowleft": 0x25, "arrowup": 0x26, "arrowright": 0x27,
          "arrowdown": 0x28, "insert": 0x2D, "delete": 0x2E, "pause": 0x13, "scrolllock": 0x91,
          "numlock": 0x90, "capslock": 0x14, "tab": 0x09, "enter": 0x0D, "backspace": 0x08}


def vk_for(name: str) -> int | None:
    n = (name or "").lower()
    if len(n) >= 2 and n[0] == "f" and n[1:].isdigit() and 1 <= int(n[1:]) <= 24:
        return 0x6F + int(n[1:])
    if n in _NAMED:
        return _NAMED[n]
    if len(n) == 1:
        if "a" <= n <= "z" or "0" <= n <= "9":
            return ord(n.upper())
        if sys.platform == "win32":
            import ctypes
            r = ctypes.windll.user32.VkKeyScanW(ord(n))
            if r != -1 and (r >> 8) & 0xFF == 0:      # only keys that need no Shift/Ctrl/Alt
                return r & 0xFF
    return None


class Hotkeys:
    def __init__(self, bindings: dict[str, str], handlers: dict[str, Callable[[], None]],
                 kill: Callable[[], None]):
        self.bindings = {k: v.lower() for k, v in bindings.items()}
        self.handlers = handlers
        self.kill = kill
        self._thread = None
        self._tid = 0
        self._ids: dict[int, str] = {}       # hotkey id -> action
        self._ready = threading.Event()
        self.failed: dict[str, str] = {}     # action -> key that could not be registered

    def rebind(self, bindings: dict[str, str]) -> None:
        self.bindings = {k: v.lower() for k, v in bindings.items()}
        log.info("hotkeys: %s", self.bindings)
        if self._tid:
            import ctypes
            ctypes.windll.user32.PostThreadMessageW(self._tid, WM_REBIND, 0, 0)

    def _fire(self, action: str) -> None:
        if action == "kill":
            try:
                self.kill()
            except Exception:
                log.exception("kill handler failed")
            return
        if action in self.handlers:
            threading.Thread(target=self._safe, args=(action,), daemon=True).start()

    def _safe(self, action: str) -> None:
        try:
            self.handlers[action]()
        except Exception:
            log.exception("hotkey %s failed", action)

    # --- runs on the hotkey thread only (RegisterHotKey binds keys to the calling thread)
    def _register(self, u32) -> None:
        for hid in list(self._ids):
            u32.UnregisterHotKey(None, hid)
        self._ids.clear()
        self.failed = {}
        # kill first, so it wins if two actions share a key
        order = sorted(self.bindings.items(), key=lambda kv: kv[0] != "kill")
        taken = set()
        for i, (action, key) in enumerate(order, start=1):
            vk = vk_for(key)
            if vk is None:
                log.warning("hotkey %s: key %r not supported", action, key)
                self.failed[action] = key
                continue
            if vk in taken:
                continue
            if u32.RegisterHotKey(None, i, MOD_NOREPEAT, vk):
                self._ids[i] = action
                taken.add(vk)
            else:
                log.warning("hotkey %s (%s) is already used by another program", action, key)
                self.failed[action] = key
        log.info("hotkeys active: %s", {a: self.bindings[a] for a in self._ids.values()})

    def _loop(self) -> None:
        import ctypes
        from ctypes import wintypes
        u32, k32 = ctypes.windll.user32, ctypes.windll.kernel32
        u32.RegisterHotKey.argtypes = (wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT)
        u32.UnregisterHotKey.argtypes = (wintypes.HWND, ctypes.c_int)
        u32.GetMessageW.argtypes = (ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT)
        msg = wintypes.MSG()
        u32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)   # create the thread's message queue
        self._tid = k32.GetCurrentThreadId()
        self._register(u32)
        self._ready.set()
        try:
            while u32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == WM_HOTKEY:
                    action = self._ids.get(int(msg.wParam))
                    if action:
                        self._fire(action)
                elif msg.message == WM_REBIND:
                    self._register(u32)
        finally:
            for hid in list(self._ids):
                u32.UnregisterHotKey(None, hid)
            self._ids.clear()
            self._tid = 0

    def start(self) -> None:
        if sys.platform != "win32":
            log.warning("global hotkeys need Windows; disabled")
            return
        self._thread = threading.Thread(target=self._loop, name="hotkeys", daemon=True)
        self._thread.start()
        self._ready.wait(2)

    def stop(self) -> None:
        if self._tid:
            import ctypes
            ctypes.windll.user32.PostThreadMessageW(self._tid, WM_QUIT, 0, 0)
        if self._thread is not None:
            self._thread.join(2)
