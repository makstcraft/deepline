"""Run one deepline.ai.train job at below-normal priority with a hard CPU cap (Windows job
object, same as the autoloop), stopping it if any drive drops under 10 GB free.

    .venv\\Scripts\\python tools\\train_capped.py --cap 70 --log data\\rl\\uni.out -- --tag uni1 ...
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deepline.ai import autoloop  # noqa: E402


def low_disk() -> str | None:
    for d in ("C:\\", "E:\\"):
        try:
            if shutil.disk_usage(d).free < 10 * 1024 ** 3:
                return f"drive {d} under 10 GB free"
        except OSError:
            pass
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=70)
    ap.add_argument("--log", required=True)
    a, rest = ap.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]
    autoloop.CPU_CAP = a.cap
    k32, job, ok = autoloop.make_job()
    print("cpu cap", a.cap, "% set" if ok else "FAILED", flush=True)
    why = autoloop.run_capped(k32, job, [sys.executable, "-u", "-m", "deepline.ai.train", *rest],
                              ROOT / a.log, low_disk)
    print("stopped:", why if why else "finished", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
