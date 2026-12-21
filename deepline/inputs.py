"""Keyboard/mouse output behind an InputBackend interface.

SendInputBackend uses the Win32 SendInput call via ctypes (scan codes, so Roblox
sees real key presses). NullBackend just logs, for non-Windows dev and dry runs.
Every backend tracks what it is holding so release_all() (the F8 kill) can let go
of everything.
"""
from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from abc import ABC, abstractmethod

log = logging.getLogger(__name__)

# Virtual-key codes for names used in config.
VK = {
    "enter": 0x0D, "return": 0x0D, "space": 0x20, "esc": 0x1B, "escape": 0x1B,
    "tab": 0x09, "backspace": 0x08, "shift": 0x10, "ctrl": 0x11, "alt": 0x12,
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
    "\\": 0xDC, "backslash": 0xDC, "`": 0xC0, "-": 0xBD, "=": 0xBB,
    "[": 0xDB, "]": 0xDD, ";": 0xBA, "'": 0xDE, ",": 0xBC, ".": 0xBE, "/": 0xBF,
}
for _i in range(10):
    VK[str(_i)] = 0x30 + _i
for _c in "abcdefghijklmnopqrstuvwxyz":
    VK[_c] = ord(_c.upper())
for _i in range(1, 13):
    VK[f"f{_i}"] = 0x6F + _i

EXTENDED = {0x25, 0x26, 0x27, 0x28}


def vk_of(key: str) -> int:
    k = key.strip().lower()
    if k not in VK:
        raise ValueError(f"unknown key name: {key!r}")
    return VK[k]


def _hires_timer(on: bool) -> None:
    """1 ms Windows timer resolution while taps are possible (no-op elsewhere)."""
    if sys.platform != "win32":
        return
    try:
        w = ctypes.WinDLL("winmm")
        (w.timeBeginPeriod if on else w.timeEndPeriod)(1)
    except Exception:
        pass


class InputBackend(ABC):
    def __init__(self) -> None:
        self._held_keys: set[str] = set()
        self._held_buttons: set[str] = set()
        self._lock = threading.RLock()
        self.enabled = True  # set False by the kill switch; all output becomes a no-op

    # primitives -----------------------------------------------------------
    @abstractmethod
    def _key(self, key: str, down: bool) -> None: ...

    @abstractmethod
    def _button(self, button: str, down: bool) -> None: ...

    @abstractmethod
    def _move(self, x: int, y: int) -> None: ...

    # public API -----------------------------------------------------------
    def key_down(self, key: str) -> None:
        with self._lock:
            if not self.enabled or key in self._held_keys:
                return
            self._key(key, True)
            self._held_keys.add(key)

    def key_up(self, key: str) -> None:
        with self._lock:
            if key not in self._held_keys:
                return
            self._key(key, False)
            self._held_keys.discard(key)

    def tap(self, key: str, hold_s: float = 0.03) -> None:
        self.key_down(key)
        time.sleep(hold_s)
        self.key_up(key)

    def mouse_down(self, button: str = "left") -> None:
        with self._lock:
            if not self.enabled or button in self._held_buttons:
                return
            self._button(button, True)
            self._held_buttons.add(button)

    def mouse_up(self, button: str = "left") -> None:
        with self._lock:
            if button not in self._held_buttons:
                return
            self._button(button, False)
            self._held_buttons.discard(button)

    # timed taps (nudge controller) ---------------------------------------
    # A tap is mouse_down now and mouse_up after `ms`, timed by a dedicated thread with a
    # 1 ms system timer (timeBeginPeriod) and a perf_counter spin for the last ~1.5 ms, so a
    # 10 ms tap is not rounded up to Windows' default 15.6 ms tick. Non-blocking: the reel
    # loop keeps reading frames while the tap runs. A new hold/tap/release replaces it.
    _tap_until = 0.0
    _tap_thread: threading.Thread | None = None
    _tap_cv: threading.Condition | None = None
    tap_log: list | None = None          # set to [] to record (requested_ms, actual_ms)

    def _tap_worker(self) -> None:
        _hires_timer(True)
        try:
            while True:
                with self._tap_cv:
                    while self._tap_until <= 0:
                        self._tap_cv.wait()
                    until = self._tap_until
                rem = until - time.perf_counter()
                if rem > 0.0015:
                    time.sleep(rem - 0.0015)
                while time.perf_counter() < until:
                    pass
                with self._tap_cv:
                    if self._tap_until == until:      # not replaced meanwhile
                        self._tap_until = 0.0
                        self.mouse_up()
                        if self.tap_log is not None:
                            self.tap_log.append((self._tap_req, (time.perf_counter() - self._tap_t0) * 1000))
        finally:
            _hires_timer(False)

    def mouse_tap(self, ms: float, button: str = "left") -> None:
        """Hold the button for `ms` milliseconds, then release (non-blocking)."""
        if not self.enabled:
            return
        if self._tap_cv is None:
            self._tap_cv = threading.Condition()
            self._tap_thread = threading.Thread(target=self._tap_worker, daemon=True, name="mouse-tap")
            self._tap_thread.start()
        with self._tap_cv:
            self.mouse_down(button)
            self._tap_t0 = time.perf_counter()
            self._tap_req = ms
            self._tap_until = self._tap_t0 + ms / 1000.0
            self._tap_cv.notify()

    def cancel_tap(self) -> None:
        if self._tap_cv is not None:
            with self._tap_cv:
                self._tap_until = 0.0

    def is_held(self, button: str = "left") -> bool:
        return button in self._held_buttons

    def _move_rel(self, dx: int, dy: int) -> None:  # overridden by real backends
        pass

    def _wheel(self, notches: int) -> None:
        pass

    def move_rel(self, dx: int, dy: int) -> None:
        if self.enabled:
            self._move_rel(int(dx), int(dy))

    def wheel(self, notches: int) -> None:
        """Scroll; positive = up (Roblox: zoom in)."""
        if self.enabled:
            self._wheel(int(notches))

    def move(self, x: int, y: int) -> None:
        if self.enabled:
            self._move(int(x), int(y))

    def click(self, x: int | None = None, y: int | None = None, button: str = "left",
              hold_s: float = 0.02) -> None:
        if x is not None and y is not None:
            self.move(x, y)
            time.sleep(0.01)
        self.mouse_down(button)
        time.sleep(hold_s)
        self.mouse_up(button)

    def release_all(self) -> None:
        """Let go of every key and button we are holding. Safe to call any time."""
        with self._lock:
            for k in list(self._held_keys):
                try:
                    self._key(k, False)
                except Exception:
                    log.exception("release key %s failed", k)
            self._held_keys.clear()
            for b in list(self._held_buttons):
                try:
                    self._button(b, False)
                except Exception:
                    log.exception("release button %s failed", b)
            self._held_buttons.clear()


class NullBackend(InputBackend):
    """Does nothing but log at debug level. Used off Windows."""

    def _key(self, key: str, down: bool) -> None:
        log.debug("key %s %s", key, "down" if down else "up")

    def _button(self, button: str, down: bool) -> None:
        log.debug("mouse %s %s", button, "down" if down else "up")

    def _move(self, x: int, y: int) -> None:
        log.debug("move %d,%d", x, y)

    def _move_rel(self, dx: int, dy: int) -> None:
        log.debug("move_rel %d,%d", dx, dy)

    def _wheel(self, notches: int) -> None:
        log.debug("wheel %d", notches)


if sys.platform == "win32":
    from ctypes import wintypes

    ULONG_PTR = ctypes.c_size_t

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                    ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                    ("dwExtraInfo", ULONG_PTR)]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                    ("time", wintypes.DWORD), ("dwExtraInfo", ULONG_PTR)]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD),
                    ("wParamH", wintypes.WORD)]

    class _UNION(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]

    class INPUT(ctypes.Structure):
        _anonymous_ = ("u",)
        _fields_ = [("type", wintypes.DWORD), ("u", _UNION)]

    INPUT_MOUSE, INPUT_KEYBOARD = 0, 1
    KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, KEYEVENTF_SCANCODE = 0x1, 0x2, 0x8
    MOUSEEVENTF_MOVE, MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_VIRTUALDESK = 0x1, 0x8000, 0x4000
    MOUSE_FLAGS = {"left": (0x2, 0x4), "right": (0x8, 0x10), "middle": (0x20, 0x40)}

    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
    _user32.SendInput.restype = wintypes.UINT
    _user32.MapVirtualKeyW.argtypes = (wintypes.UINT, wintypes.UINT)
    _user32.MapVirtualKeyW.restype = wintypes.UINT

    class SendInputBackend(InputBackend):
        def _send(self, inp: INPUT) -> None:
            if _user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT)) != 1:
                log.warning("SendInput failed: %s", ctypes.get_last_error())

        def _key(self, key: str, down: bool) -> None:
            vk = vk_of(key)
            scan = _user32.MapVirtualKeyW(vk, 0)
            flags = KEYEVENTF_SCANCODE | (0 if down else KEYEVENTF_KEYUP)
            if vk in EXTENDED:
                flags |= KEYEVENTF_EXTENDEDKEY
            inp = INPUT(type=INPUT_KEYBOARD)
            inp.ki = KEYBDINPUT(0, scan, flags, 0, 0)
            self._send(inp)

        def _button(self, button: str, down: bool) -> None:
            d, u = MOUSE_FLAGS[button]
            inp = INPUT(type=INPUT_MOUSE)
            inp.mi = MOUSEINPUT(0, 0, 0, d if down else u, 0, 0)
            self._send(inp)

        def _move_rel(self, dx: int, dy: int) -> None:
            inp = INPUT(type=INPUT_MOUSE)
            inp.mi = MOUSEINPUT(dx, dy, 0, MOUSEEVENTF_MOVE, 0, 0)
            self._send(inp)

        def _wheel(self, notches: int) -> None:
            inp = INPUT(type=INPUT_MOUSE)
            # mouseData is a DWORD; negative deltas must be passed as unsigned.
            inp.mi = MOUSEINPUT(0, 0, (120 * notches) & 0xFFFFFFFF, 0x0800, 0, 0)
            self._send(inp)

        def _move(self, x: int, y: int) -> None:
            # Absolute coords are 0..65535 across the virtual desktop.
            vx = _user32.GetSystemMetrics(76)
            vy = _user32.GetSystemMetrics(77)
            vw = max(1, _user32.GetSystemMetrics(78) - 1)
            vh = max(1, _user32.GetSystemMetrics(79) - 1)
            ax = int((x - vx) * 65535 / vw)
            ay = int((y - vy) * 65535 / vh)
            inp = INPUT(type=INPUT_MOUSE)
            inp.mi = MOUSEINPUT(ax, ay, 0,
                                MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                                0, 0)
            self._send(inp)
            # Roblox sometimes ignores a single absolute jump; nudge by one pixel.
            nudge = INPUT(type=INPUT_MOUSE)
            nudge.mi = MOUSEINPUT(1, 0, 0, MOUSEEVENTF_MOVE, 0, 0)
            self._send(nudge)
else:  # pragma: no cover - dev machines
    SendInputBackend = None  # type: ignore[assignment]


def make_backend(name: str = "sendinput") -> InputBackend:
    if name == "sendinput" and SendInputBackend is not None:
        return SendInputBackend()
    if name != "null":
        log.warning("SendInput not available on this platform, using NullBackend (no real input)")
    return NullBackend()
