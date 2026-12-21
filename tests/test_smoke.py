"""Smoke start of the app, dry-run (NullBackend: no input anywhere), headless (no window).

Run: .venv\\Scripts\\python -m tests.test_smoke

Runs with APPDATA pointed at an empty temp folder so the real settings, catch log and
debug files are never read or written. Builds the App exactly as `run.bat --dry-run` does,
up to (not including) the pywebview window, and checks the UI state call works.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHILD = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
from deepline.app import App
from deepline.inputs import NullBackend
app = App(dry_run=True)
st = app.api.state()
assert isinstance(app.inp, NullBackend), type(app.inp)
ok, msg = app.engine.start()           # no calibration in the empty profile: must refuse
assert not ok, "engine started without calibration"
print(json.dumps({"state_keys": sorted(st)[:12], "n_keys": len(st), "features": app.features,
                  "start_refused": msg, "torch": "torch" in sys.modules}))
app.hotkeys = None
'''


def main() -> int:
    tmp = tempfile.mkdtemp(prefix="dl_smoke_")
    env = dict(os.environ, APPDATA=tmp)
    r = subprocess.run([sys.executable, "-c", CHILD, str(ROOT)], cwd=str(ROOT), env=env,
                       capture_output=True, text=True, timeout=120)
    out = (r.stdout or "").strip().splitlines()
    print("\n".join(out[-3:]) or r.stderr[-1500:])
    if r.returncode:
        print(r.stderr[-1500:])
    print(json.dumps({"failed": int(r.returncode != 0)}))
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
