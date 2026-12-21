"""Build dist/Deepline-0.1.0-rc1.zip (private release candidate; offline, per-user install).

    .venv\\Scripts\\python tools\\build_rc.py

No downloads. The runtime is the dev venv's own CPython (3.13.x) copied from its base
install (stdlib trimmed), plus the runtime packages copied from the venv's site-packages
(already Windows x64 / cp313 builds; no torch). Optional: build-cache/MicrosoftEdgeWebview2Setup.exe
is bundled when present.

Layout of the zip:
    Deepline-0.1.0-rc1/
      Install.bat  README.txt  WIN11-CHECKLIST.md  RELEASE-NOTES.md
      setup/install.ps1  setup/uninstall.ps1  [setup/MicrosoftEdgeWebview2Setup.exe]
      payload/runtime/   python.exe, pythonw.exe, DLLs, Lib (stdlib + site-packages), python313._pth
      payload/app/       deepline/ (release subset), models/reelnet.int8.onnx, assets/
"""
from __future__ import annotations

import hashlib
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deepline import __version__  # noqa: E402

NAME = f"Deepline-{__version__}"
DIST = ROOT / "dist"
CACHE = ROOT / "build-cache"
VENV_SITE = ROOT / ".venv" / "Lib" / "site-packages"

# Runtime packages (import names as folders/files in site-packages) + their dist-info.
PKGS = ["PIL", "cffi", "bottle.py", "clr.py", "clr_loader", "comtypes", "cv2", "dxcam", "flatbuffers",
        "google", "mss", "numpy", "numpy.libs", "onnxruntime", "packaging", "proxy_tools", "pycparser",
        "pythonnet", "six.py", "typing_extensions.py", "webview", "winocr.py", "winrt"]
DISTS = ["pillow", "cffi", "bottle", "clr_loader", "comtypes", "opencv_python", "dxcam", "flatbuffers",
         "protobuf", "mss", "numpy", "onnxruntime", "packaging", "proxy_tools", "pycparser",
         "pythonnet", "six", "typing_extensions", "pywebview", "winocr", "winrt"]

# Dev-only code left out of the release.
EXCLUDE_AI = ["autolabel.py", "autoloop.py", "bench.py", "dashboard.py", "dashboard_web", "dataset.py",
              "evaluate.py", "label.py", "labqueue.py", "labweb.py", "model.py", "nudgesim.py", "rescore.py",
              "rlsim.py", "rltrain.py", "rlviz.py", "showcase.py", "simctl.py", "splitrods.py", "synth.py",
              "train.py", "twins.py", "unify.py", "flimsy.py", "rodstep.py", "assets"]   # inputcheck stays: fusion uses it at runtime
STDLIB_SKIP = {"site-packages", "test", "tkinter", "idlelib", "turtledemo", "ensurepip", "venv",
               "lib2to3", "pydoc_data", "__pycache__", "turtle.py"}
DLL_SKIP = re.compile(r"^(_test.*|_tkinter\.pyd|tcl86t\.dll|tk86t\.dll|.*\.ico|python_lib\.cat|_ctypes_test\.pyd)$", re.I)
PTH = "python313.zip\n.\nLib\nDLLs\nLib\\site-packages\n..\\app\nimport site\n"


def ign(_d, names):
    return [n for n in names if n == "__pycache__" or n.endswith((".pyc", ".pyo"))]


def base_python() -> Path:
    cfg = (ROOT / ".venv" / "pyvenv.cfg").read_text()
    return Path(re.search(r"^home\s*=\s*(.+)$", cfg, re.M).group(1).strip())


def runtime(dst: Path) -> None:
    b = base_python()
    dst.mkdir(parents=True)
    for f in ("python.exe", "pythonw.exe", "python3.dll", "python313.dll", "vcruntime140.dll",
              "vcruntime140_1.dll", "LICENSE.txt"):
        shutil.copy2(b / f, dst / f)
    (dst / "DLLs").mkdir()
    for f in (b / "DLLs").iterdir():
        if f.is_file() and not DLL_SKIP.match(f.name):
            shutil.copy2(f, dst / "DLLs" / f.name)
    lib = dst / "Lib"
    lib.mkdir()
    for f in (b / "Lib").iterdir():
        if f.name in STDLIB_SKIP:
            continue
        if f.is_dir():
            shutil.copytree(f, lib / f.name, ignore=ign)
        else:
            shutil.copy2(f, lib / f.name)
    site = lib / "site-packages"
    site.mkdir()
    for p in PKGS:
        s = VENV_SITE / p
        (shutil.copytree(s, site / p, ignore=ign) if s.is_dir() else shutil.copy2(s, site / p))
    # onnxruntime/tools: model-conversion scripts, never imported at runtime; holds the longest paths
    shutil.rmtree(site / "onnxruntime" / "tools", ignore_errors=True)
    for pyd in VENV_SITE.glob("_cffi_backend*.pyd"):
        shutil.copy2(pyd, site / pyd.name)
    for di in VENV_SITE.glob("*.dist-info"):
        if di.name.split("-")[0].lower() in DISTS:
            shutil.copytree(di, site / di.name, ignore=ign)
    for pth in VENV_SITE.glob("*.pth"):
        if "distutils" not in pth.name:
            shutil.copy2(pth, site / pth.name)
    # VC++ runtime (Microsoft redistributable files, app-local): onnxruntime needs msvcp140 + _1.
    sysdir = Path(r"C:\Windows\System32")
    for f in ("msvcp140.dll", "msvcp140_1.dll"):
        for d in (dst, site / "onnxruntime" / "capi"):
            shutil.copy2(sysdir / f, d / f)
    for f in ("vcruntime140.dll", "vcruntime140_1.dll"):
        shutil.copy2(b / f, site / "onnxruntime" / "capi" / f)
    (dst / "python313._pth").write_text(PTH, encoding="ascii")


def app(dst: Path) -> list[str]:
    dst.mkdir(parents=True)
    shutil.copytree(ROOT / "deepline", dst / "deepline", ignore=ign)
    excluded = []
    for n in EXCLUDE_AI:
        p = dst / "deepline" / "ai" / n
        if p.exists():
            (shutil.rmtree(p) if p.is_dir() else p.unlink())
            excluded.append(f"deepline/ai/{n}")
    shutil.copytree(ROOT / "assets", dst / "assets", ignore=ign)
    m = dst / "models"
    m.mkdir()
    src = ROOT / "models" / "reelnet.int8.onnx"
    shutil.copy2(src, m / src.name)
    h = hashlib.sha256(src.read_bytes()).hexdigest()
    (m / "MODELS.sha256").write_text(f"{h}  reelnet.int8.onnx\n", encoding="ascii")
    return excluded


def check_imports(pkg_root: Path) -> list[str]:
    """Every relative import (also lazy ones inside functions) must resolve to a shipped file."""
    import ast
    missing = []
    for f in pkg_root.rglob("*.py"):
        mod_dir = f.parent
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level:
                base = mod_dir
                for _ in range(node.level - 1):
                    base = base.parent
                parts = (node.module or "").split(".") if node.module else []
                target = base.joinpath(*parts) if parts else base
                cands = [target.with_suffix(".py"), target / "__init__.py"]
                if not node.module:   # from . import x, y
                    cands = []
                    for a in node.names:
                        t = base / a.name
                        init = base / "__init__.py"
                        defined = init.exists() and re.search(rf"^{a.name}\s*=|^def {a.name}\b|^class {a.name}\b",
                                                              init.read_text(encoding="utf-8"), re.M)
                        if not (t.with_suffix(".py").exists() or (t / "__init__.py").exists() or defined):
                            missing.append(f"{f.relative_to(pkg_root.parent)}: from {'.' * node.level} import {a.name}")
                    continue
                if not any(c.exists() for c in cands):
                    missing.append(f"{f.relative_to(pkg_root.parent)}: from {'.' * node.level}{node.module} import ...")
    return missing


def main() -> int:
    stage = DIST / NAME
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    runtime(stage / "payload" / "runtime")
    excluded = app(stage / "payload" / "app")
    miss = check_imports(stage / "payload" / "app" / "deepline")
    if miss:
        print("MISSING MODULES in the release:\n  " + "\n  ".join(miss))
        return 1
    rel = ROOT / "release"
    shutil.copy2(rel / "Install.bat", stage / "Install.bat")
    shutil.copytree(rel / "setup", stage / "setup", ignore=ign)
    for f, t in (("README.txt", "README.txt"), ("WIN11-CHECKLIST.md", "WIN11-CHECKLIST.md")):
        if (rel / f).exists():
            shutil.copy2(rel / f, stage / t)
    notes = ROOT / "docs" / f"RELEASE-NOTES-{__version__}.md"
    if notes.exists():
        shutil.copy2(notes, stage / "RELEASE-NOTES.md")
    wv = CACHE / "MicrosoftEdgeWebview2Setup.exe"
    if wv.exists():
        shutil.copy2(wv, stage / "setup" / wv.name)
    out = DIST / f"{NAME}.zip"
    out.unlink(missing_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                z.write(p, Path(NAME) / p.relative_to(stage))
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    (DIST / f"{out.name}.sha256").write_text(f"{h}  {out.name}\n")
    print(f"built {out.name}: {out.stat().st_size / 1e6:.1f} MB, sha256 {h}")
    print("excluded:", ", ".join(excluded), "+ tests/, tools/, data/, checkpoints/, docs/")
    print("webview2 bootstrapper bundled:", wv.exists())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
