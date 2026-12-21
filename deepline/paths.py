"""Where Deepline keeps its files. Everything user-specific lives outside the repo."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def app_dir() -> Path:
    """%APPDATA%\\Deepline on Windows, ~/.deepline elsewhere (dev only)."""
    if sys.platform == "win32" and os.environ.get("APPDATA"):
        base = Path(os.environ["APPDATA"]) / "Deepline"
    else:
        base = Path.home() / ".deepline"
    base.mkdir(parents=True, exist_ok=True)
    return base


def config_path() -> Path:
    return app_dir() / "config.json"


def logs_dir() -> Path:
    d = app_dir() / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def db_path() -> Path:
    return app_dir() / "deepline.db"


def debug_dir() -> Path:
    """Detector debug snapshots go here (only when debug snapshots are on)."""
    d = app_dir() / "debug"
    d.mkdir(parents=True, exist_ok=True)
    return d
