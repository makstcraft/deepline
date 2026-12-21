"""Split a mixed-rod recording session into one folder per rod.

    python -m deepline.ai.splitrods status     rods + reels found so far (no files moved)
    python -m deepline.ai.splitrods apply      move frames into data/ai/real/<rod>/

the user fishes with many rods in one recording (data/ai/real/_session/). Rod
switches are found two ways:
  1. The game's own "Equipped <name>!" message in the strip (Windows OCR on
     no-reel frames, every 10th). Bait/totem equips also say "Equipped", so a
     message only counts if the next reel looks different from the current rod.
  2. No message, but the next reel looks clearly different (HSV histogram of the
     track band vs the current rod's last 3 reels).
Folder name: the OCR'd rod name, else rodN, so they're easy to rename.
"""
from __future__ import annotations

import json
import re
import shutil
import sys

import cv2
import numpy as np

from . import dataset as ds

SESSION = "session"
EQUIP = re.compile(r"equipped\s+(.+?)\s*!", re.I)
T_EQUIP = 0.40      # look distance that confirms an "Equipped" switch
T_LOOK = 0.62       # look distance that alone means a new rod


def feat(frames, band):
    hs = []
    for f in frames:
        b = f[max(0, band[0] - 6):band[1] + 6]
        hsv = cv2.cvtColor(b, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1, 2], None, [12, 6, 6], [0, 180, 0, 256, 0, 256]).ravel()
        hs.append(h / max(1.0, h.sum()))
    return np.mean(hs, 0)


def bh(a, b):
    return float(np.sqrt(max(0.0, 1 - np.sum(np.sqrt(a * b)))))


def timeline():
    """[(clip, i)] in time order + presence + reel segments + equip events."""
    from ..autocal import ocr_lines
    cl = ds.clips(SESSION)
    keys, pres = [], []
    for c in cl:
        p = ds.presence_all([c])[c.path.name]
        keys += [(c, i) for i in range(c.n)]
        pres += list(p)
    pres = np.array(pres, bool)
    # Catch/hook/equip messages fool the presence check: OCR every 5th present
    # frame and drop text frames (+-5) from the reels.
    TEXT = re.compile(r"caught|hook still|equipped|larva", re.I)
    for j in np.flatnonzero(pres)[::5]:
        c, i = keys[j]
        f = c.frame(i)
        if f is not None and any(TEXT.search(t) for t, _ in ocr_lines(f, 2.0)):
            pres[max(0, j - 5):j + 6] = False
    # reels: present runs, gaps < 20 frames merged, >= 30 frames long
    reels, start, gap = [], None, 0
    for j, v in enumerate(pres):
        if v:
            if start is None:
                start = j
            gap = 0
            end = j
        elif start is not None:
            gap += 1
            if gap >= 20:
                if end - start >= 30:
                    reels.append((start, end))
                start = None
    if start is not None and end - start >= 30:
        reels.append((start, end))
    events = []
    for j in range(0, len(keys), 10):
        if pres[j]:
            continue
        c, i = keys[j]
        f = c.frame(i)
        if f is None:
            continue
        for text, _ in ocr_lines(f, 2.0):
            m = EQUIP.search(text)
            if m:
                events.append((j, m.group(1).strip().replace("Happy Roci", "Happy Rod")))
                break
    return cl, keys, pres, reels, events


def _canon(name, known):
    """Merge OCR variants ("Win\u00e5 Elemental", "cerebra") into one name."""
    import difflib
    for k in known:
        if difflib.SequenceMatcher(None, name.lower(), k.lower()).ratio() > 0.8:
            return k
    known.append(name)
    return name


def assign(keys, reels, events):
    """Rods by the game's "Equipped <name>!" messages only: bar colours change
    within a reel and many rods share a white bar, so looks can't split them.
    Segments before the first message are "rod1"."""
    known: list = []
    segs = [["rod1", 0]]
    for j, name in sorted(events):
        n = _canon(name, known)
        if n != segs[-1][0]:
            segs.append([n, j])
    rods, starts = [], []
    for k, (n, s0) in enumerate(segs):
        e0 = segs[k + 1][1] if k + 1 < len(segs) else len(keys)
        rs = [r for r, (a, b) in enumerate(reels) if s0 <= a < e0]
        if rods and rods[-1][0] == n:
            rods[-1][1] += rs
            continue
        rods.append([n, rs])
        starts.append(s0)
    return rods, starts


def status() -> dict:
    cl, keys, pres, reels, events = timeline()
    rods, starts = assign(keys, reels, events)
    return {"frames": len(keys), "reels": len(reels),
            "rods": [{"name": n, "reels": len(r)} for n, r in rods],
            "equip_seen": sorted({e[1] for e in events})}


def apply() -> dict:
    cl, keys, pres, reels, events = timeline()
    rods, starts = assign(keys, reels, events)
    bounds = starts[1:] + [len(keys)]
    moved = {}
    for (name, _), s, e in zip(rods, starts, bounds):
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")
        dest_root = ds.REAL / slug
        n = 0
        by_clip: dict = {}
        for j in range(s, e):
            c, i = keys[j]
            by_clip.setdefault(c.path.name, []).append((c, i))
        for clip, items in by_clip.items():
            c = items[0][0]
            d = dest_root / (clip + f"_{slug}")
            d.mkdir(parents=True, exist_ok=True)
            meta = dict(c.meta, rod=name, t=[], src_clip=clip)
            for k, (cc, i) in enumerate(items):
                for pre in ("r", "p"):
                    src = cc.path / f"{pre}_{i:05d}.jpg"
                    if src.exists():
                        shutil.copy2(src, d / f"{pre}_{k:05d}.jpg")
                meta["t"].append(c.meta["t"][i] if i < len(c.meta["t"]) else None)
                n += 1
            (d / "meta.json").write_text(json.dumps(meta, indent=0), encoding="utf-8")
        moved[slug] = n
    # session copied out completely -> remove it
    total = sum(moved.values())
    if total == len(keys):
        shutil.rmtree(ds.REAL / SESSION)
    return {"rods": moved, "total": total, "session_frames": len(keys)}


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    print(json.dumps(status() if cmd == "status" else apply(), indent=1))
