"""Build dist/Deepline-v0.1.zip (offline Windows installer bundle).

    python tools/build_release.py [--python-zip PATH] [--wheels DIR]

Downloads (cached in build-cache/):
  * the official embeddable CPython 3.11 x64 zip from python.org
  * every pinned dependency in tools/wheels-win.txt as a win_amd64/cp311 wheel
    (pip download --no-deps --platform ...; proxy_tools is sdist-only, so it is
    built into a pure-Python wheel with pip wheel)
Then assembles the layout installer/core.py expects, zips it and writes a
.sha256 next to it. Runs on Windows or Linux (pip download --platform works
cross-platform). Nothing here runs at install time; the installer is offline.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from installer.core import PTH, VERSION, DISPLAY_VERSION, unpack_wheel  # noqa: E402

PY_VER = "3.11.9"   # last 3.11 release with an official embeddable zip
PY_URL = f"https://www.python.org/ftp/python/{PY_VER}/python-{PY_VER}-embed-amd64.zip"
CACHE = ROOT / "build-cache"
DIST = ROOT / "dist"
# Packages the installer UI itself needs, pre-unpacked into the zip's runtime.
INSTALLER_PKGS = ("pywebview", "pythonnet", "clr_loader", "cffi", "pycparser",
                  "proxy_tools", "bottle", "typing_extensions")
SDIST_ONLY = ("proxy_tools",)
PIP_PLAT = ["--platform", "win_amd64", "--python-version", "3.11",
            "--implementation", "cp", "--abi", "cp311", "--only-binary=:all:"]


def norm(name: str) -> str:
    return name.lower().replace("-", "_")


def pins() -> list[str]:
    out = []
    for line in (ROOT / "tools" / "wheels-win.txt").read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(line)
    return out


def pip(*args: str) -> None:
    subprocess.run([sys.executable, "-m", "pip", *args, "-q", "--disable-pip-version-check"],
                   check=True)


def get_python(given: str | None) -> Path:
    if given:
        return Path(given)
    dst = CACHE / Path(PY_URL).name
    if not dst.exists():
        print("downloading", PY_URL)
        CACHE.mkdir(exist_ok=True)
        tmp = dst.with_suffix(".part")
        with urllib.request.urlopen(PY_URL, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.rename(dst)
    return dst


def get_wheels(given: str | None) -> list[Path]:
    wdir = Path(given) if given else CACHE / "wheels"
    wdir.mkdir(parents=True, exist_ok=True)
    found = []
    for spec in pins():
        name, ver = spec.split("==")
        match = lambda w: (norm(w.name.split("-")[0]) == norm(name)
                           and w.name.split("-")[1] == ver)
        have = [w for w in wdir.glob("*.whl") if match(w)]
        if not have:
            print("fetching", spec)
            if norm(name) in SDIST_ONLY:
                pip("wheel", "--no-deps", "-w", str(wdir), spec)
            else:
                pip("download", "--no-deps", *PIP_PLAT, "-d", str(wdir), spec)
            have = [w for w in wdir.glob("*.whl") if match(w)]
        if not have:
            sys.exit(f"no wheel for {spec}")
        found.append(have[0])
    return found


def ignore(_d, names):
    return [n for n in names if n in ("__pycache__", ".pytest_cache") or n.endswith(".pyc")]


def assemble(py_zip: Path, wheels: list[Path]) -> Path:
    stage = DIST / f"Deepline-v{DISPLAY_VERSION}"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    rt = stage / "runtime"
    with zipfile.ZipFile(py_zip) as z:
        z.extractall(rt)
    for p in rt.glob("python3*._pth"):
        p.write_text(PTH, encoding="utf-8")
    site = rt / "Lib" / "site-packages"
    site.mkdir(parents=True, exist_ok=True)
    for w in wheels:
        if norm(w.name.split("-")[0]) in INSTALLER_PKGS:
            unpack_wheel(w, site)

    shutil.copytree(ROOT / "installer", stage / "installer", ignore=ignore)
    app = stage / "app"
    shutil.copytree(ROOT / "deepline", app / "deepline", ignore=ignore)
    shutil.copytree(ROOT / "assets", app / "assets", ignore=ignore)
    for f in ("README.md", "requirements.txt"):
        shutil.copy2(ROOT / f, app / f)
    shutil.copytree(ROOT / "assets", stage / "assets", ignore=ignore)

    wd = stage / "wheels"
    wd.mkdir()
    for w in wheels:
        shutil.copy2(w, wd / w.name)
    (wd / "manifest.txt").write_text("\n".join(w.name for w in wheels) + "\n")

    (stage / "Install Deepline.cmd").write_bytes(
        b'@echo off\r\nstart "" "%~dp0runtime\\pythonw.exe" "%~dp0installer\\main.py"\r\n')
    return stage


def zip_dir(stage: Path) -> Path:
    out = DIST / f"{stage.name}.zip"
    out.unlink(missing_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                z.write(p, Path(stage.name) / p.relative_to(stage))
    h = hashlib.sha256(out.read_bytes()).hexdigest()
    (DIST / f"{out.name}.sha256").write_text(f"{h}  {out.name}\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python-zip", help="use a local python-3.11.x-embed-amd64.zip")
    ap.add_argument("--wheels", help="folder with (or to cache) the wheels")
    a = ap.parse_args()
    wheels = get_wheels(a.wheels)
    stage = assemble(get_python(a.python_zip), wheels)
    out = zip_dir(stage)
    print(f"built {out}  ({out.stat().st_size / 1e6:.1f} MB, v{VERSION})")


if __name__ == "__main__":
    main()
