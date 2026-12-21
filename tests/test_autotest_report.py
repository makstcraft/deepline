"""Autotest one-page report from a synthetic live.jsonl (temp folder; real debug files untouched).

Run: .venv\\Scripts\\python -m tests.test_autotest_report
"""
from __future__ import annotations

import json
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deepline import autotest, paths  # noqa: E402


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="dl_rep_"))
    (tmp / "debug").mkdir()
    t0 = 1_800_000_000.0
    ev = [{"t": t0 + 1, "kind": "reel_start"}]
    ev += [{"t": t0 + 1 + i / 60, "kind": "reel", "method": "ai" if i % 4 else "classical", "lat_ms": 4.0 + i % 3} for i in range(120)]
    ev += [{"t": t0 + 4, "kind": "reel_conf", "median": 0.91}, {"t": t0 + 5, "kind": "catch", "name": "Red Snapper"},
           {"t": t0 + 9, "kind": "reel_start"}, {"t": t0 + 9.5, "kind": "relocate"},
           {"t": t0 + 70, "kind": "reel_timeout", "why": "progress stuck (0.04 -> 0.10)"},
           {"t": t0 + 71, "kind": "lost", "reason": "timeout"}]
    (tmp / "debug" / "live.jsonl").write_text("\n".join(json.dumps(e) for e in ev))
    paths.app_dir = lambda: tmp
    app = types.SimpleNamespace(engine=types.SimpleNamespace(crop_valid=90, crop_frames=120, message="done", killed=False),
                                cfg=types.SimpleNamespace(get=lambda k, d=None: d))
    rep = autotest.report(app, t0, 3.0, "reelnet.int8.onnx")
    md = next((tmp / "debug").glob("autotest_*.md")).read_text()
    fails = 0
    checks = [(rep["reels"] == 2, "2 reels"), (rep["catches"] == 1 and rep["losses"] == 1, "1 catch 1 loss"),
              (rep["per_reel"][1]["reason"] == "timeout", "loss reason"),
              (rep["latency_ms"]["p50"] == 5.0, f"latency p50 {rep['latency_ms']}"),
              (rep["source_won_pct"].get("ai") == 75.0, f"sources {rep['source_won_pct']}"),
              (rep["valid_crop_pct"] == 75.0, "valid crop %"), ("| 2 | loss | timeout |" in md, "md table")]
    for ok, what in checks:
        print(("ok   " if ok else "FAIL ") + what)
        fails += not ok
    print(md)
    print(json.dumps({"failed": fails}))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
