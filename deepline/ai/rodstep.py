"""Per-rod data step after recording: auto-label, contact sheet, running table.

    python -m deepline.ai.rodstep reels <rod>      reels recorded so far (quick)
    python -m deepline.ai.rodstep label <rod>      auto-label + 12-frame sheet
    python -m deepline.ai.rodstep table            running table of all rods

Sheets go to data/ai/sheets/<rod>.png (gitignored: real game frames).
"Labels OK?" comes from split.json: rods in `no_bar_labels` need hand labels.
"""
from __future__ import annotations

import json
import random
import sys

import cv2
import numpy as np

from . import dataset as ds

SHEETS = ds.ROOT / "data" / "ai" / "sheets"


def n_reels(rod: str) -> int:
    lab = ds.load_labels(rod)
    if lab:
        return len({v for k, v in ds.reel_ids(lab).items() if lab[k].get("status") != "noreel"})
    cl = ds.clips(rod)
    pres = ds.presence_all(cl)
    n = 0
    for c in cl:
        p = pres[c.path.name]
        k, gap = 0, 99
        for v in p:
            if v and gap >= 20:
                n += 1
            gap = 0 if v else gap + 1
    return n


def sheet(rod: str, n: int = 12) -> str:
    lab = ds.load_labels(rod)
    cm = {c.path.name: c for c in ds.clips(rod)}
    ks = [k for k, r in lab.items() if r.get("status") == "auto"]
    random.Random(0).shuffle(ks)
    rows = []
    for k in sorted(ks[:n]):
        r = lab[k]
        f = cm[k[0]].frame(k[1])
        if f is None:
            continue
        h, w = f.shape[:2]
        cv2.rectangle(f, (int(r["bar_l"] * w), 2), (int(r["bar_r"] * w), h - 3), (0, 255, 0), 2)
        if r.get("fish") is not None:
            cv2.line(f, (int(r["fish"] * w), 0), (int(r["fish"] * w), h), (255, 0, 255), 2)
        cv2.putText(f, f"{k[0]} #{k[1]}", (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
        rows.append(f)
    SHEETS.mkdir(parents=True, exist_ok=True)
    p = SHEETS / f"{rod}.png"
    if rows:
        cv2.imwrite(str(p), np.vstack(rows))
    return str(p)


def table() -> str:
    sp = ds.split()
    rep = ds.report()
    out = ["| Rod | Frames | Reels | Auto | Unsure | Labels OK? | Split |", "|---|---|---|---|---|---|---|"]
    for rod, v in rep.items():
        if rod in sp.get("holdout", []):
            role = "HOLD-OUT"
        else:
            nv = len(sp.get("val_reels", {}).get(rod, []))
            role = f"train ({nv} val reels)" if nv else "train"
        ok = "NO: needs hand labels" if rod in sp.get("no_bar_labels", []) else \
            sp.get("labels_ok", {}).get(rod, "?")
        out.append(f"| {rod.replace('_', ' ')} | {v['frames']} | {n_reels(rod)} | {v.get('auto', 0)} | "
                   f"{v.get('unsure', 0)} | {ok} | {role} |")
    return "\n".join(out)


def main(argv=None) -> int:
    a = argv or sys.argv[1:]
    if a[0] == "reels":
        print(n_reels(a[1]))
    elif a[0] == "label":
        print(json.dumps(ds.auto_label(a[1])))
        print(sheet(a[1]))
    elif a[0] == "table":
        print(table())
    return 0


if __name__ == "__main__":
    sys.exit(main())
