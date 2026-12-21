"""Deepline Doctor: plain-language checks that the PC can run Deepline.

    python -m deepline --doctor           print the checks
    python -m deepline --doctor --save    also write the diagnostics file (Desktop)

Read-only: it never moves windows, never sends input, never changes settings. The
diagnostics file holds versions and check results only, with the user name and home
folder replaced by <user>; no screenshots, chat, logs or config values.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import sys
import time
from pathlib import Path

from . import __version__
from .paths import app_dir

ROOT = Path(__file__).resolve().parents[1]
WEBVIEW2_GUID = "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"


def _r(name, ok, detail, fix=""):
    return {"check": name, "ok": bool(ok), "detail": detail, "fix": "" if ok else fix}


def windows() -> dict:
    if sys.platform != "win32":
        return _r("Windows", False, platform.platform(), "Deepline only runs on Windows 10 or 11.")
    build = sys.getwindowsversion().build
    name = "Windows 11" if build >= 22000 else "Windows 10"
    ok = build >= 17763
    return _r("Windows", ok, f"{name}, build {build}",
              "Update Windows (Settings > Windows Update); build 17763 or newer is needed.")


def dpi() -> dict:
    try:
        from .capture import set_dpi_aware
        set_dpi_aware()
        u = ctypes.windll.user32
        ctx = u.GetThreadDpiAwarenessContext()
        aw = u.GetAwarenessFromDpiAwarenessContext(ctx)   # 0 unaware, 1 system, 2 per-monitor
        scale = u.GetDpiForSystem() / 96 * 100
        return _r("Display scaling (DPI)", aw >= 1, f"DPI aware level {aw}, scaling {scale:.0f} %",
                  "Deepline could not switch to DPI-aware mode; screen positions may be off. Send the diagnostics file.")
    except Exception as e:   # noqa: BLE001
        return _r("Display scaling (DPI)", False, type(e).__name__, "Send the diagnostics file.")


def _reg(root, path, value):
    try:
        import winreg
        with winreg.OpenKey(root, path) as k:
            return winreg.QueryValueEx(k, value)[0]
    except OSError:
        return None


def webview2_version() -> str | None:
    if os.environ.get("DEEPLINE_TEST_NO_WEBVIEW2") == "1":   # test-only: simulate a PC without WebView2
        return None
    import winreg
    for root, path in ((winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{WEBVIEW2_GUID}"),
                       (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\Microsoft\EdgeUpdate\Clients\{WEBVIEW2_GUID}"),
                       (winreg.HKEY_CURRENT_USER, rf"SOFTWARE\Microsoft\EdgeUpdate\Clients\{WEBVIEW2_GUID}")):
        v = _reg(root, path, "pv")
        if v and v != "0.0.0.0":
            return v
    return None


def webview2() -> dict:
    v = webview2_version()
    return _r("WebView2 (draws the Deepline window)", bool(v), f"version {v}" if v else "not installed",
              "Run Install.bat again (it installs WebView2 for your user), or get the 'Evergreen Bootstrapper' "
              "from Microsoft's WebView2 page and run it.")


def vcruntime() -> dict:
    try:
        ctypes.WinDLL("msvcp140.dll")
        ctypes.WinDLL("vcruntime140.dll")
        sysdll = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "msvcp140.dll"
        where = "system" if sysdll.exists() else "bundled copy"
        return _r("Visual C++ runtime", True, f"present ({where})")
    except OSError:
        return _r("Visual C++ runtime", False, "msvcp140.dll / vcruntime140.dll not loadable",
                  "Install 'Microsoft Visual C++ Redistributable 2015-2022 (x64)' from Microsoft, then restart Deepline.")


def capture() -> dict:
    errs = []
    # dxcam in a child process: its COM objects can crash the interpreter on release
    import subprocess
    code = ("import dxcam,time\nc=dxcam.create(output_color='BGR')\nf=None\n"
            "for _ in range(10):\n f=c.grab(region=(0,0,64,64))\n if f is not None: break\n time.sleep(0.05)\n"
            "print('FRAME' if f is not None else 'NOFRAME', flush=True)\nimport os\nos._exit(0)")
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").exists():
        exe = exe.parent / "python.exe"
    try:
        r = subprocess.run([str(exe), "-c", code], capture_output=True, text=True, timeout=20,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if "FRAME" in r.stdout and "NOFRAME" not in r.stdout:
            return _r("Screen capture", True, "dxcam (fast) works")
        errs.append("dxcam: " + ("no frame" if "NOFRAME" in r.stdout else (r.stderr.strip().splitlines() or ["failed"])[-1][:80]))
    except Exception as e:   # noqa: BLE001
        errs.append(f"dxcam: {type(e).__name__}")
    try:
        import mss
        with mss.mss() as s:
            s.grab({"left": 0, "top": 0, "width": 64, "height": 64})
        return _r("Screen capture", True, f"mss fallback works ({'; '.join(errs)})")
    except Exception as e:   # noqa: BLE001
        errs.append(f"mss: {type(e).__name__}")
    return _r("Screen capture", False, "; ".join(errs),
              "Screen capture failed. Close screen-recording/overlay tools and try again; send the diagnostics file.")


def model() -> dict:
    p = ROOT / "models" / "reelnet.int8.onnx"
    want_f = ROOT / "models" / "MODELS.sha256"
    try:
        import onnxruntime as ort
    except Exception as e:   # noqa: BLE001
        return _r("Fathom AI model", False, f"onnxruntime import failed: {type(e).__name__}",
                  "Install the Visual C++ runtime (see that check), then reinstall Deepline.")
    if not p.exists():
        return _r("Fathom AI model", False, "model file missing", "Reinstall Deepline (run Install.bat).")
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    want = None
    if want_f.exists():
        m = re.search(r"([0-9a-f]{64})\s+\*?reelnet\.int8\.onnx", want_f.read_text())
        want = m.group(1) if m else None
    if want and want != h:
        return _r("Fathom AI model", False, "model file is damaged (hash mismatch)", "Reinstall Deepline (run Install.bat).")
    try:
        ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    except Exception as e:   # noqa: BLE001
        return _r("Fathom AI model", False, f"model failed to load: {type(e).__name__}", "Reinstall Deepline.")
    return _r("Fathom AI model", True, f"onnxruntime {ort.__version__}, model OK ({h[:12]})")


def roblox() -> dict:
    u = ctypes.windll.user32
    found = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def cb(hwnd, _):
        if u.IsWindowVisible(hwnd):
            n = u.GetWindowTextLengthW(hwnd)
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                u.GetWindowTextW(hwnd, buf, n + 1)
                if buf.value.strip() == "Roblox":
                    found.append(hwnd)
        return True
    u.EnumWindows(cb, 0)
    if not found:
        return _r("Roblox", False, "Roblox window not found",
                  "Start Roblox and join Fisch, then run the Doctor again. (Not needed just to install.)")
    zoomed = bool(u.IsZoomed(found[0]))
    return _r("Roblox", True, "found, " + ("maximised" if zoomed else "not maximised (Deepline maximises it when you press Start)"))


def disk() -> dict:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    free = shutil.disk_usage(base).free / 1e9
    return _r("Free disk space", free >= 0.5, f"{free:.1f} GB free", "Free up at least 0.5 GB on your system drive.")


def appdata() -> dict:
    try:
        d = app_dir()
        t = d / ".doctor_write_test"
        t.write_text("ok")
        t.unlink()
        return _r("Settings folder writable", True, "%APPDATA%\\Deepline is writable")
    except Exception as e:   # noqa: BLE001
        return _r("Settings folder writable", False, type(e).__name__,
                  "Deepline cannot write its settings. Check that %APPDATA% is not read-only or redirected.")


CHECKS = (windows, dpi, webview2, vcruntime, capture, model, roblox, disk, appdata)


def run() -> list[dict]:
    out = []
    for fn in CHECKS:
        try:
            out.append(fn())
        except Exception as e:   # noqa: BLE001
            out.append(_r(fn.__name__, False, f"check crashed: {type(e).__name__}", "Send the diagnostics file."))
    return out


def _versions() -> dict:
    v = {"deepline": __version__, "python": platform.python_version()}
    from importlib import metadata
    for dist in ("numpy", "opencv-python", "onnxruntime", "dxcam", "mss", "pywebview", "pythonnet"):
        try:
            v[dist] = metadata.version(dist)
        except Exception:   # noqa: BLE001
            v[dist] = "missing"
    if sys.platform == "win32":
        w = sys.getwindowsversion()
        v["windows"] = f"{w.major}.{w.minor}.{w.build}"
    v["installed_copy"] = (ROOT.parent / "runtime").exists()
    return v


def scrub(text: str) -> str:
    """Remove anything that names the user: home folder, user name, computer name."""
    subs = []
    for p in (str(Path.home()), os.environ.get("USERPROFILE", ""), os.environ.get("LOCALAPPDATA", ""),
              os.environ.get("APPDATA", "")):
        if p:
            subs.append(p)
    for s in sorted(set(subs), key=len, reverse=True):
        text = text.replace(s, "<home>").replace(s.replace("\\", "/"), "<home>")
    for name in (os.environ.get("USERNAME"), os.environ.get("COMPUTERNAME")):
        if name and len(name) > 1:
            text = re.sub(re.escape(name), "<user>", text, flags=re.I)
    return text


def report_text(results: list[dict]) -> str:
    L = [f"Deepline diagnostics  {time.strftime('%Y-%m-%d %H:%M')}", ""]
    for k, v in _versions().items():
        L.append(f"{k}: {v}")
    L.append("")
    for r in results:
        L.append(f"[{'OK ' if r['ok'] else 'FIX'}] {r['check']}: {r['detail']}")
        if r["fix"]:
            L.append(f"      -> {r['fix']}")
    return scrub("\n".join(L)) + "\n"


def save(results: list[dict] | None = None) -> Path:
    results = results if results is not None else run()
    desk = Path(os.environ.get("USERPROFILE", str(Path.home()))) / "Desktop"
    folder = desk if desk.is_dir() else app_dir()
    p = folder / f"Deepline-diagnostics-{time.strftime('%Y%m%d-%H%M%S')}.txt"
    p.write_text(report_text(results), encoding="utf-8")
    return p


def main(save_file: bool = False) -> int:
    res = run()
    print(report_text(res))
    if save_file:
        print("saved:", scrub(str(save(res))))
    return 0 if all(r["ok"] or r["check"] == "Roblox" for r in res) else 1


if __name__ == "__main__":
    sys.exit(main("--save" in sys.argv))
