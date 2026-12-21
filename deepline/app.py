"""Wires everything together and opens the rail window."""
from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
from pathlib import Path

from . import __version__, logs
from .api import GAP, PAD, PANEL_W, RAIL_W, UI_H, WIN_H, WIN_W, Api
from .capture import Capture, set_dpi_aware
from .config import Config
from . import winrel
from .control import ControlServer
from .debug import Debug
from .db import Store
from .discord import Discord
from .engine import Engine
from .hotkeys import Hotkeys
from .inputs import make_backend
from .watchdog import Watchdog

log = logging.getLogger("deepline")
WEB = Path(__file__).parent / "ui" / "web" / "index.html"
ICON = Path(__file__).resolve().parent.parent / "assets" / "deepline.ico"
APP_ID = "Deepline.Deepline"


def system_scale() -> float:
    """Primary-monitor scale (1.0 at 100 %, 1.5 at 150 %)."""
    if sys.platform != "win32":
        return 1.0
    try:
        import ctypes
        return max(1.0, ctypes.windll.user32.GetDpiForSystem() / 96.0)
    except Exception:
        return 1.0


def window_region(hwnd: int, open_: bool, scale: float) -> None:
    """Clip the window to the rail pill (+ the panel card when open). Outside the
    region nothing is drawn and clicks go to the game. (A colour-key made the whole
    WebView2 window click-through, so it can't be used.) Sizes mirror app.css."""
    if sys.platform != "win32" or not hwnd:
        return
    import ctypes
    g, u = ctypes.windll.gdi32, ctypes.windll.user32
    g.CreateRoundRectRgn.restype = ctypes.c_void_p
    s = lambda v: int(round(v * scale))  # noqa: E731
    rx = PAD + PANEL_W + GAP
    rgn = g.CreateRoundRectRgn(s(rx), s(PAD), s(rx + RAIL_W) + 1, s(PAD + UI_H) + 1, s(64), s(64))
    if open_:
        panel = g.CreateRoundRectRgn(s(PAD), s(PAD), s(PAD + PANEL_W) + 1, s(PAD + UI_H) + 1,
                                     s(36), s(36))
        g.CombineRgn(ctypes.c_void_p(rgn), ctypes.c_void_p(rgn), ctypes.c_void_p(panel), 2)  # RGN_OR
        g.DeleteObject(ctypes.c_void_p(panel))
    if not u.SetWindowRgn(ctypes.c_void_p(hwnd), ctypes.c_void_p(rgn), True):
        g.DeleteObject(ctypes.c_void_p(rgn))  # the system owns it only on success


def make_transparent(window, size: tuple[int, int] | None = None, on_ready=None) -> None:
    """Paint the form in the page colour and shape it with a window region.
    Runs on pywebview's start thread."""
    if sys.platform != "win32":
        return
    try:
        window.events.shown.wait(10)
        from System import Action  # pythonnet, ships with pywebview on Windows
        from System.Drawing import Color
        form = window.native

        def apply() -> None:
            form.BackColor = Color.FromArgb(255, 0x06, 0x12, 0x1a)
        form.Invoke(Action(apply))
        if size:
            # Going frameless after the size was set shrinks the client area by the
            # old border; put the intended size back.
            window.resize(*size)
        if on_ready:
            on_ready(int(form.Handle.ToInt64()))
    except Exception:
        log.exception("could not shape the window")


def set_app_id() -> None:
    """Own taskbar group (otherwise Windows groups us under pythonw.exe's icon)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
    except Exception:
        log.debug("could not set AppUserModelID")


def apply_window_icon(title: str, ico: Path = ICON) -> None:
    """Put the bobber icon on our window (title bar + taskbar). pywebview's
    Windows backend has no icon option, so set it with WM_SETICON."""
    if sys.platform != "win32" or not ico.exists():
        return
    import ctypes
    u = ctypes.windll.user32
    u.FindWindowW.restype = ctypes.c_void_p
    u.LoadImageW.restype = ctypes.c_void_p
    u.SendMessageW.argtypes = (ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p)
    for _ in range(50):  # the window appears a moment after start()
        hwnd = u.FindWindowW(None, title)
        if hwnd:
            break
        time.sleep(0.1)
    else:
        return
    for which, size in ((1, 32), (0, 16)):  # ICON_BIG, ICON_SMALL
        h = u.LoadImageW(None, str(ico), 1, size, size, 0x10)  # IMAGE_ICON, LR_LOADFROMFILE
        if h:
            u.SendMessageW(hwnd, 0x80, which, h)  # WM_SETICON


class App:
    def __init__(self, dry_run: bool = False, debug: bool = False):
        self.cfg = Config()
        self.debug = Debug(self.cfg)
        self.debug.forced = debug
        self.control: ControlServer | None = None
        self.cap = Capture(self.cfg.get("capture.backend", "auto"),
                           int(self.cfg.get("capture.monitor", 0)))
        self.inp = make_backend("null" if dry_run else self.cfg.get("input.backend"))
        self.store = Store()
        self.store.ensure_session()
        self.discord = Discord(self.cfg)
        self.engine = Engine(self.cfg, self.cap, self.inp, self.store, self.discord, self.debug)
        self.watchdog = Watchdog(self.cfg, self.engine, self.discord)
        self.watchdog.on_fire = lambda reason: self.snapshot_all("watchdog")
        self.api = Api(self)
        from . import features
        self.features = features.discover()      # optional modules (none today)
        features.start_all(self)
        self.hotkeys = Hotkeys(self.cfg.get("hotkeys"),
                               {"toggle": self._hk_toggle, "recalibrate": self._hk_recal,
                                "record": self._hk_record},
                               kill=self.kill)
        self.window = None
        self.panel_open = True
        self.hwnd = 0
        self._hourly_t = time.time()
        try:
            self.screen_w, self.screen_h = self.cap.screen_size()
        except Exception:
            self.screen_w, self.screen_h = 1920, 1080
        from . import winrel
        winrel.set_fallback(self.screen_w, self.screen_h)
        # pywebview positions windows in logical px; capture reports physical px.
        self.scale = system_scale()
        self.screen_w = int(self.screen_w / self.scale)
        self.screen_h = int(self.screen_h / self.scale)
        self.win_h = WIN_H
        self.win_y = max(0, (self.screen_h - self.win_h) // 2)
        self.offset = (0, 0)
        threading.Thread(target=self._hourly, daemon=True).start()

    # hotkeys --------------------------------------------------------------
    def _hk_toggle(self) -> None:
        self.engine.toggle()
        self.on_run_change()

    def _hk_recal(self) -> None:
        self.api.recalibrate(None)

    def _hk_record(self) -> None:
        if not self.debug.on:
            log.info("record hotkey ignored: debug mode is off")
            return
        self.start_recording(float(self.cfg.get("debug.record_s", 30)))

    # debug ----------------------------------------------------------------
    def start_recording(self, seconds: float):
        """Record raw frames of every calibrated region. If the engine isn't running,
        a background thread grabs them so recording works while you fish by hand."""
        meta = {"version": 2, "calibration": self.cfg.get("calibration"),
                "reel_profile": self.cfg.get("reel.active_profile"),
                "profile": self.cfg.get(f"reel.profiles.{self.cfg.get('reel.active_profile')}"),
                "screen": self.cap.screen_size(), "seconds": seconds,
                "client": list(winrel.client())}
        d = self.debug.start_recording(seconds, meta)
        if not self.engine.running:
            threading.Thread(target=self._record_idle, daemon=True).start()
        return d

    def _record_idle(self) -> None:
        rects = self.engine.region_rects()
        while self.debug.recording and not self.engine.running:
            for name, rect in rects.items():
                self.debug.record_frame(name, self.cap.grab(rect))
            time.sleep(1 / 60)

    def snapshot_all(self, reason: str) -> list[str]:
        out = []
        for name, rect in self.engine.region_rects().items():
            p = self.debug.snapshot(f"{reason}_{name}", self.cap.grab(rect),
                                    {"text": [reason, name]}, self.debug_status(), min_gap_s=0)
            if p:
                out.append(str(p))
        return out

    def debug_status(self) -> dict:
        e = self.engine
        return {"running": e.running, "paused": e.paused, "pause_reason": e.pause_reason,
                "state": e.state.value, "message": e.message, "fps": round(e.fps, 1),
                "last_detect": e.last_detect, "watchdog": self.watchdog.checks,
                "watchdog_status": self.watchdog.status, "recording": self.debug.recording,
                "profile": self.cfg.get("reel.active_profile"), "capture": self.cap.name}

    def apply_debug(self) -> None:
        """Start/stop the control API to match debug mode."""
        want = self.debug.on and self.cfg.get("debug.control_api", True)
        if want and self.control is None:
            self.control = ControlServer(self)
            self.control.start()
        elif not want and self.control is not None:
            self.control.stop()
            self.control = None

    def kill(self) -> None:
        # Release input first, before touching anything that could block.
        self.inp.enabled = False
        self.inp.release_all()
        self.engine.kill()

    # window ---------------------------------------------------------------
    def _geom(self) -> tuple[int, int, int, int]:
        # Fixed size: the panel slides inside the window. The window background is
        # colour-keyed (see make_transparent), so empty areas are see-through and
        # clicks pass to the game.
        x = self.screen_w - WIN_W - 2 + self.offset[0]
        return x, self.win_y + self.offset[1], WIN_W, self.win_h

    def set_panel_open(self, open_: bool) -> None:
        self.panel_open = open_
        if open_:
            window_region(self.hwnd, True, self.scale)
        else:  # let the slide-out finish before clipping the panel away
            threading.Timer(0.3, lambda: self.panel_open or window_region(self.hwnd, False, self.scale)).start()

    def _on_window_ready(self, hwnd: int) -> None:
        self.hwnd = hwnd
        window_region(hwnd, self.panel_open, self.scale)

    def on_run_change(self) -> None:
        if self.engine.running and self.cfg.get("window.collapse_when_running"):
            self.set_panel_open(False)
            if self.window:
                try:
                    self.window.evaluate_js("window.deepline && deepline.collapse()")
                except Exception:
                    pass

    def set_on_top(self, on: bool) -> None:
        if self.window:
            try:
                self.window.on_top = on
            except Exception:
                log.exception("could not change on_top")

    def nudge(self, dx: int, dy: int) -> None:
        self.offset = (self.offset[0] + dx, self.offset[1] + dy)
        if self.window:
            x, y, _, _ = self._geom()
            self.window.move(x, y)

    def hide_window(self) -> None:
        if self.window:
            self.window.hide()

    def show_window(self) -> None:
        if self.window:
            self.window.show()

    def quit(self) -> None:
        self.kill()
        from . import features
        features.stop_all(self)
        if self.window:
            self.window.destroy()

    def _hourly(self) -> None:
        while True:
            time.sleep(30)
            try:
                if time.time() - self._hourly_t >= 3600:
                    self._hourly_t = time.time()
                    if self.engine.running and self.cfg.get("discord.hourly"):
                        s = self.api.state()["stats"]
                        self.discord.send("Hourly summary",
                                          f"{s['caught']} caught · {s['fph']} per hour · "
                                          f"{s['lost']} lost · {s['mythical']} mythical")
            except Exception:
                log.exception("hourly summary failed")

    # run ------------------------------------------------------------------
    def run(self) -> int:
        import webview  # imported late so the rest stays importable without it
        self.hotkeys.start()
        self.apply_debug()
        x, y, w, h = self._geom()
        self.window = webview.create_window(
            "Deepline", url=str(WEB), js_api=self.api, width=w, height=h, x=x, y=y,
            frameless=True, easy_drag=False, resizable=False, transparent=True,
            on_top=bool(self.cfg.get("window.always_on_top", True)),
            background_color="#06121a")
        self.window.events.closing += lambda: self.kill()
        set_app_id()
        threading.Thread(target=apply_window_icon, args=("Deepline",), daemon=True).start()
        webview.start(make_transparent, (self.window, (w, h), self._on_window_ready),
                      gui="edgechromium" if sys.platform == "win32" else None,
                      debug=bool(os.environ.get("DEEPLINE_DEVTOOLS")))
        self.kill()
        if self.control:
            self.control.stop()
        return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="deepline")
    p.add_argument("--dry-run", action="store_true", help="no keyboard/mouse output")
    p.add_argument("--debug", action="store_true",
                   help="debug mode: verbose log, live.jsonl, snapshots, control API")
    p.add_argument("--open-panel", help="panel to show first (used by the installer)")
    p.add_argument("--autotest", type=float, metavar="MIN",
                   help="start by itself, fish MIN minutes, stop, write a report, quit")
    p.add_argument("--record-only", metavar="ROD",
                   help="with --autotest: record reel strips (+ progress bar) for ROD while reeling")
    p.add_argument("--doctor", action="store_true", help="run the Deepline Doctor checks and exit")
    p.add_argument("--save", action="store_true", help="with --doctor: also save the diagnostics file")
    args = p.parse_args(argv)
    if args.doctor:
        from . import doctor
        return doctor.main(args.save)
    set_dpi_aware()
    logs.setup(logging.DEBUG if args.debug else logging.INFO)
    log.info("Deepline %s starting", __version__)
    if sys.platform != "win32":
        log.warning("Not on Windows: no real input, capture may not work")
    app = App(dry_run=args.dry_run, debug=args.debug or bool(args.autotest))
    if args.autotest:
        from . import autotest
        autotest.start(app, args.autotest, record_rod=args.record_only)
    if args.open_panel:
        app.cfg.set("ui.panel", args.open_panel)
    return app.run()
