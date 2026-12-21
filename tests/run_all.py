r"""Whole offline test suite, one command:  .venv\Scripts\python -m tests.run_all

Each test module runs in its own process with a time limit. Nothing here sends input
anywhere or touches the game.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ["tests.test_reelfind", "tests.test_catch", "tests.test_reel_loop", "tests.test_reel_start", "tests.test_selfheal", "tests.test_hotkeys", "tests.test_record_only", "tests.test_tap_timing",
           "tests.test_autotest_report", "tests.test_smoke"]


def main() -> int:
    bad = []
    for m in MODULES:
        t = time.time()
        try:
            r = subprocess.run([sys.executable, "-m", m], cwd=str(ROOT), capture_output=True, text=True, timeout=600)
            ok, out = r.returncode == 0, (r.stdout + r.stderr).strip().splitlines()
        except subprocess.TimeoutExpired:
            ok, out = False, ["TIMEOUT after 600 s"]
        print(f"{'PASS' if ok else 'FAIL'} {m} ({time.time() - t:.0f} s)")
        if not ok:
            bad.append(m)
            print("   " + "\n   ".join(out[-15:]))
    print(f"\n{len(MODULES) - len(bad)}/{len(MODULES)} modules passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
