"""Release DRY-build of the app payload (no downloads, nothing published).

    .venv\\Scripts\\python tools\\dry_build.py [--model models/reelnet.int8.onnx]

Zips what the friend's install needs from this repo: the deepline package (training-only
modules left out), the INT8 reel model, assets, launcher scripts, installer code. No torch,
no recordings, no checkpoints, no config. Then extracts it into a clean temp folder and runs a
smoke test there in an isolated interpreter (-I): imports, loads the model with onnxruntime,
reads one recorded strip, checks torch was never imported and the routing file is not used.

The full installer build (tools/build_release.py) also downloads the embeddable Python and
the pinned wheels; it is NOT run here (downloads need the user's OK).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# training / labelling / research modules: not needed at runtime (several import torch)
TRAIN_ONLY = {"train.py", "autoloop.py", "dashboard.py", "label.py", "labweb.py", "rescore.py",
              "evaluate.py", "showcase.py", "synth.py", "twins.py", "flimsy.py", "rltrain.py",
              "rlviz.py", "rodstep.py", "splitrods.py", "simctl.py", "nudgesim.py", "rlsim.py",
              "dataset.py", "record.py", "model.py", "bench.py", "unify.py"}
SKIP_DIRS = {"__pycache__", "dashboard_web", "assets"}

SMOKE = r'''
import sys, json
sys.path.insert(0, sys.argv[1])
import numpy as np, cv2
from pathlib import Path
import deepline.engine, deepline.app, deepline.autotest, deepline.catchtext, deepline.nudge
from deepline.ai import fusion
p = fusion.model_path()
assert p is not None and p.name == "reelnet.int8.onnx", p
assert fusion.rod_model_path("Flimsy Rod") is None
m = fusion.OnnxModel(p, 2)
img = cv2.imread(sys.argv[2])
o = m(img)
print(json.dumps({"model": p.name, "out": [round(float(x), 3) for x in o],
                  "torch_loaded": "torch" in sys.modules, "root": str(fusion.ROOT) == sys.argv[1]}))
assert "torch" not in sys.modules, "torch imported at runtime"
'''


def build(model: Path, out: Path) -> list[str]:
    names = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted((ROOT / "deepline").rglob("*")):
            rel = f.relative_to(ROOT)
            if f.is_dir() or any(p in SKIP_DIRS for p in rel.parts):
                continue
            if rel.parts[:2] == ("deepline", "ai") and f.name in TRAIN_ONLY:
                continue
            if f.suffix in (".pyc",):
                continue
            z.write(f, rel.as_posix())
            names.append(rel.as_posix())
        z.write(model, "models/reelnet.int8.onnx")
        names.append("models/reelnet.int8.onnx")
        for extra in ("assets", "installer"):
            for f in sorted((ROOT / extra).rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts:
                    z.write(f, f.relative_to(ROOT).as_posix())
                    names.append(f.relative_to(ROOT).as_posix())
        for f in ("run.bat", "setup.bat", "requirements.txt", "Install Deepline.cmd", "README.md"):
            if (ROOT / f).exists():
                z.write(ROOT / f, f)
                names.append(f)
    return names


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/reelnet.int8.onnx")
    a = ap.parse_args()
    model = ROOT / a.model
    out = ROOT / "dist" / "Deepline-dry.zip"
    out.parent.mkdir(exist_ok=True)
    names = build(model, out)
    bad = [n for n in names if any(x in n.lower() for x in ("config.json", "webhook", ".pt", "recordings", "labels.jsonl"))]
    tmp = Path(tempfile.mkdtemp(prefix="dl_dry_"))
    try:
        with zipfile.ZipFile(out) as z:
            z.extractall(tmp)
        frame = ROOT / "data" / "ai" / "real" / "Flimsy_Rod" / "20261210-164913" / "r_00300.jpg"
        r = subprocess.run([sys.executable, "-I", "-c", SMOKE, str(tmp), str(frame)], cwd=str(tmp),
                           capture_output=True, text=True, timeout=180)
        smoke = {"ok": r.returncode == 0, "stdout": r.stdout.strip()[-400:], "stderr": r.stderr.strip()[-600:]}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    rep = {"zip": str(out.relative_to(ROOT)), "mb": round(out.stat().st_size / 1024 ** 2, 2), "files": len(names),
           "model_kb": round(model.stat().st_size / 1024, 1), "forbidden_files": bad, "smoke": smoke,
           "note": "payload only: the installer zip also needs embeddable Python + wheels (~76 MB per Phase 3)"}
    print(json.dumps(rep, indent=1))
    return 0 if smoke["ok"] and not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
