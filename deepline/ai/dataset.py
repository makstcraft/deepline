"""Real reel dataset: load recorded clips, auto-label with the classical detector,
keep manual labels, and split by ROD.

Layout (gitignored):
    data/ai/real/<rod>/<clip>/r_00000.jpg ... meta.json
    data/ai/real/<rod>/labels.jsonl        one line per labelled frame
    data/ai/split.json                     {"holdout": [...rods], "train": [...rods]}

Label record:
    {"clip": "...", "i": 12, "reel": true, "bar_l": 0.31, "bar_r": 0.52,
     "fish": 0.44 | null, "fish_vis": true, "src": "auto" | "manual", "conf": 0.8}
x values are fractions of the strip width. Manual labels always win over auto.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..reel import RodReelDetector, build_reference

ROOT = Path(__file__).resolve().parents[2]
REAL = ROOT / "data" / "ai" / "real"
import os as _os
# DEEPLINE_SPLIT: use another split file for one run (e.g. a fine-tune) without editing
# the shared data/ai/split.json the autoloop maintains
SPLIT = Path(_os.environ["DEEPLINE_SPLIT"]) if _os.environ.get("DEEPLINE_SPLIT") else ROOT / "data" / "ai" / "split.json"

AUTO_BAR = 0.6     # classical bar confidence needed for an auto label
AUTO_FISH = 0.5    # classical fish confidence needed for an auto label


@dataclass
class Clip:
    rod: str
    path: Path
    meta: dict

    @property
    def n(self) -> int:
        return len(self.meta.get("t", []))

    def frame(self, i: int) -> np.ndarray | None:
        return cv2.imread(str(self.path / f"r_{i:05d}.jpg"))

    def progress(self, i: int) -> np.ndarray | None:
        p = self.path / f"p_{i:05d}.jpg"
        return cv2.imread(str(p)) if p.exists() else None

    def band_px(self, h: int) -> tuple[int, int]:
        b0, b1 = self.meta.get("band_f") or [0.4, 0.8]
        return int(round(b0 * h)), int(round(b1 * h))


def rods() -> list[str]:
    return sorted(p.name for p in REAL.iterdir() if p.is_dir()) if REAL.exists() else []


def clips(rod: str) -> list[Clip]:
    out = []
    for d in sorted((REAL / rod).iterdir()):
        m = d / "meta.json"
        if d.is_dir() and m.exists():
            out.append(Clip(rod, d, json.loads(m.read_text(encoding="utf-8"))))
    return out


def load_labels(rod: str) -> dict[tuple[str, int], dict]:
    p = REAL / rod / "labels.jsonl"
    out: dict[tuple[str, int], dict] = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                k = (r["clip"], r["i"])
                if k in out and out[k].get("src") == "manual" and r.get("src") != "manual":
                    continue
                out[k] = r
    return out


def save_labels(rod: str, labels: dict[tuple[str, int], dict]) -> None:
    p = REAL / rod / "labels.jsonl"
    with open(p, "w", encoding="utf-8") as fh:
        for k in sorted(labels):
            fh.write(json.dumps(labels[k]) + "\n")


def split() -> dict:
    if SPLIT.exists():
        return json.loads(SPLIT.read_text(encoding="utf-8"))
    return {"holdout": [], "train": []}


# ------------------------------------------------------------- reel presence
def track_edge_score(img: np.ndarray, band: tuple[int, int]) -> float:
    """How strongly the band's top/bottom borders show as horizontal edges across
    the whole width. The reel track gives a long straight edge; open water doesn't."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dy = np.abs(np.diff(g, axis=0))
    h = dy.shape[0]
    s = 0.0
    for y in band:
        lo, hi = max(0, y - 3), min(h, y + 3)
        if hi > lo:
            # per column the strongest edge near the border, then the fraction of
            # columns that have one (robust to the bar covering part of it)
            col = dy[lo:hi].max(axis=0)
            s += float((col > 12).mean())
    return s / 2


def band_sig(img: np.ndarray, band: tuple[int, int]) -> np.ndarray:
    b0, b1 = band
    bh = b1 - b0
    return img[b0 + bh // 4:max(b0 + bh // 4 + 1, b1 - bh // 4)].astype(np.float32).mean(axis=0)


def trimmed_dist(sig: np.ndarray, ref: np.ndarray, q: float = 20) -> float:
    """Distance of a frame's band to the empty-track reference, ignoring the worst
    80 % of columns: some rods' bars cover ~70 % of the track (Astraeus Serenade)."""
    return float(np.percentile(np.abs(sig - ref).max(axis=1), q))


def presence_all(cl: list[Clip]) -> dict[str, np.ndarray]:
    """Per-frame reel-present for all clips of a rod.

    Start from the frames with the strongest straight track edges, take their
    per-column median as the empty track, then iterate: reel frames are the ones
    whose band (bar columns excluded) is close to that track."""
    sigs, keys, edge = [], [], []
    for c in cl:
        for i in range(c.n):
            f = c.frame(i)
            if f is None:
                sigs.append(None)
            else:
                band = c.band_px(f.shape[0])
                sigs.append(band_sig(f, band))
                edge.append((len(keys), track_edge_score(f, band)))
            keys.append((c.path.name, i))
    ok_idx = [i for i, s_ in enumerate(sigs) if s_ is not None]
    if not ok_idx:
        return {c.path.name: np.zeros(c.n, bool) for c in cl}
    e = np.array([v for _, v in edge])
    top = [edge[j][0] for j in np.argsort(-e)[:max(10, len(e) // 4)]]
    ref = np.median(np.stack([sigs[i] for i in top]), axis=0)
    pres = np.zeros(len(keys), bool)
    for _ in range(4):
        d = np.array([trimmed_dist(sigs[i], ref) for i in ok_idx])
        v = np.clip(d, 0, 255).astype(np.uint8)
        t, _ = cv2.threshold(v.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        t = min(float(t), 40.0)
        pres[:] = False
        pres[np.array(ok_idx)[d <= t]] = True
        if pres.sum() < 10:
            break
        ref = np.median(np.stack([sigs[i] for i in np.flatnonzero(pres)]), axis=0)
    out = {c.path.name: np.zeros(c.n, bool) for c in cl}
    for k, (cn, i) in enumerate(keys):
        out[cn][i] = pres[k]
    return out


# ------------------------------------------------------------- auto label
def track_reference(sigs: np.ndarray) -> np.ndarray:
    """Empty-track colour per column from band signals (N, W, 3) of reel frames,
    robust to the bar resting in one place most of the time (where a plain
    median would return the bar).

    Per column: 2-means over time -> two candidate colours (track, bar or icon).
    Then pick one candidate per column with a Viterbi pass along the track that
    prefers small colour jumps between neighbours, anchored at both ends (the
    bar rarely sits at the very ends). The track is the layer that stays
    continuous from end to end."""
    N, W, _ = sigs.shape
    cand = np.zeros((W, 2, 3), np.float32)
    wgt = np.zeros((W, 2), np.float32)
    for x in range(W):
        v = sigs[:, x, :].astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
        _, lab, cen = cv2.kmeans(v, 2, None, crit, 2, cv2.KMEANS_PP_CENTERS)
        cand[x] = cen
        wgt[x] = np.bincount(lab.ravel(), minlength=2) / len(lab)
    emit = -np.log(wgt + 1e-3)
    cost = emit[0].copy() * 3
    back = np.zeros((W, 2), np.int64)
    for x in range(1, W):
        trans = np.linalg.norm(cand[x - 1][:, None, :] - cand[x][None, :, :], axis=2) / 8.0
        tot = cost[:, None] + trans
        back[x] = np.argmin(tot, axis=0)
        cost = tot.min(axis=0) + emit[x] * (3 if x == W - 1 else 0.15)
    path = np.zeros(W, np.int64)
    path[-1] = int(np.argmin(cost))
    for x in range(W - 1, 0, -1):
        path[x - 1] = back[x, path[x]]
    return cand[np.arange(W), path]


def classical_for(rod: str, frames: list[np.ndarray], band: tuple[int, int]) -> RodReelDetector:
    """A classical detector for this rod built from its own recorded reel frames,
    like calibration does, but with the bar-proof track reference above."""
    h, w = frames[0].shape[:2]
    calib = {"rect": {"x": 0, "y": 0, "w": w, "h": h}, "band": list(band)}
    step = max(1, len(frames) // 300)
    ref = build_reference(frames[::step], calib)
    det = RodReelDetector({"calib": calib}, None, ref=ref)
    g = det.g
    from ..reel import col_signal
    sigs = np.stack([col_signal(f, g.m0, g.m1) for f in frames[::step]])
    tr = track_reference(sigs)
    ref["bg_band"] = tr
    d = np.abs(sigs - tr[None]).max(axis=2)
    ref["noise_band"] = float(max(4.0, np.percentile(d, 30)))
    det = RodReelDetector({"calib": calib}, None, ref=ref)
    from collections import deque
    det.hist_bar = deque(maxlen=1)   # labels need this frame's bar, not a 3-frame median
    return det


def band_fish(img: np.ndarray, band: tuple[int, int], strip_score: np.ndarray | None = None
              ) -> tuple[float | None, float]:
    """Labeller-only fish finder: a thin vertical element that differs from its
    left/right neighbours over the whole band height (inside or outside the bar),
    plus a bit beyond the band. Returns (x fraction, confidence 0..1)."""
    b0, b1 = band
    H, W = img.shape[:2]
    ext0, ext1 = max(0, b0 - 3), min(H, b1 + 3)
    sig = img[ext0:ext1].astype(np.float32)
    # per row: column contrast vs a wide horizontal median, then the fraction of
    # rows where the column stands out (a line spans all of them, an icon doesn't)
    med = cv2.medianBlur(img[ext0:ext1], 21).astype(np.float32)
    diff = np.abs(sig - med).max(axis=2)
    score = (diff > 30).mean(axis=0) * np.minimum(1.0, diff.mean(axis=0) / 60)
    score = np.convolve(score, np.ones(3) / 3, mode="same")
    if strip_score is not None and strip_score.size == W:
        score = score + 0.3 * strip_score / (strip_score.max() + 1e-6)
    i = int(np.argmax(score))
    peak = float(score[i])
    if peak < 0.25:
        return None, 0.0
    m = score.copy()
    m[max(0, i - 8):i + 9] = 0
    sec = float(m.max())
    conf = min(1.0, peak) * (1 - min(1.0, sec / (peak + 1e-6)))
    # sub-pixel centre of the run around the peak
    lo = i
    while lo > 0 and score[lo - 1] > peak / 2:
        lo -= 1
    hi = i
    while hi < W - 1 and score[hi + 1] > peak / 2:
        hi += 1
    if hi - lo + 1 > max(6, 0.03 * W):
        return None, 0.0
    return (lo + hi + 1) / 2 / W, round(conf, 3)


def auto_label(rod: str, overwrite: bool = False) -> dict:
    """Auto-label every frame of a rod; manual labels are kept. Returns counts."""
    labels = load_labels(rod)
    cnt = {"frames": 0, "auto": 0, "unsure": 0, "noreel": 0, "manual": 0}
    cl = clips(rod)
    pres = presence_all(cl)
    reel_frames = []
    for c in cl:
        for i in np.flatnonzero(pres[c.path.name])[::5]:
            f = c.frame(int(i))
            if f is not None:
                reel_frames.append(f)
    if not reel_frames:
        return cnt
    band = cl[0].band_px(reel_frames[0].shape[0])
    det = classical_for(rod, reel_frames, band)
    for c in cl:
        det.reset()
        for i in range(c.n):
            cnt["frames"] += 1
            k = (c.path.name, i)
            if k in labels and labels[k].get("src") == "manual":
                cnt["manual"] += 1
                # still feed the detector so its temporal state stays right
                f = c.frame(i)
                if f is not None:
                    det.read(f)
                continue
            f = c.frame(i)
            if f is None:
                continue
            r = det.read(f)
            bf, bfc = band_fish(f, band)
            if bf is not None and (r.fish is None or bfc > r.conf_fish or abs(bf - r.fish) > 0.02):
                if bfc >= r.conf_fish or r.fish is None:
                    r.fish, r.conf_fish = bf, bfc
            rec = {"clip": c.path.name, "i": i, "src": "auto",
                   "c_bar": r.conf_bar, "c_fish": r.conf_fish,
                   "g_bar_l": r.bar_l, "g_bar_r": r.bar_r, "g_fish": r.fish}
            if not pres[c.path.name][i]:
                rec.update(reel=False, status="noreel")
                cnt["noreel"] += 1
            elif r.present and r.conf_bar >= AUTO_BAR and r.fish is not None and r.conf_fish >= AUTO_FISH:
                rec.update(reel=True, bar_l=r.bar_l, bar_r=r.bar_r, fish=r.fish,
                           fish_vis=True, status="auto", conf=min(r.conf_bar, r.conf_fish))
                cnt["auto"] += 1
            else:
                rec.update(status="unsure")
                cnt["unsure"] += 1
            if overwrite or k not in labels or labels[k].get("src") != "manual":
                labels[k] = rec
    save_labels(rod, labels)
    return cnt


def usable(rec: dict) -> bool:
    """A label that can be used for training/eval."""
    return rec.get("status") in ("auto", "manual", "noreel")


def reel_ids(labels: dict) -> dict:
    """(clip, i) -> "clip:k": k counts reel starts in that clip. No-reel frames
    belong to the reel that follows them (the cast/shake before it), so a split
    by reel id never puts neighbouring frames of one fight on both sides."""
    out, by_clip = {}, {}
    for (clip, i) in sorted(labels):
        by_clip.setdefault(clip, []).append(i)
    for clip, idx in by_clip.items():
        k, prev = 0, False
        pending = []
        gap = 99
        for i in idx:
            reel = labels[(clip, i)].get("status") != "noreel"
            gap = 0 if reel else gap + 1
            if reel and not prev and len(pending) < 20 and k > 0:
                # short dropout inside one fight: same reel
                for j in pending:
                    out[(clip, j)] = f"{clip}:{k}"
                pending = []
            elif reel and not prev:
                k += 1
                for j in pending:
                    out[(clip, j)] = f"{clip}:{k}"
                pending = []
            if reel:
                out[(clip, i)] = f"{clip}:{k}"
            else:
                pending.append(i)
            prev = reel
        for j in pending:
            out[(clip, j)] = f"{clip}:{k}"
    return out


def val_reels(rod: str) -> set:
    return set(split().get("val_reels", {}).get(rod, []))


def make_val_split(rod: str, every: int = 4) -> list[str]:
    """Every `every`-th reel (in time order) of a rod becomes validation."""
    ids = sorted(set(reel_ids(load_labels(rod)).values()))
    return [r for n, r in enumerate(ids) if n % every == every // 2]


def iter_labelled(rod_list: list[str], with_noreel: bool = False, part: str = "all"):
    """Yield (img, label, rod, clip, i) for usable labels.
    part: "all", "train" (skip validation reels) or "val" (only validation reels)."""
    for rod in rod_list:
        labels = load_labels(rod)
        cmap = {c.path.name: c for c in clips(rod)}
        rid = reel_ids(labels)
        vr = val_reels(rod)
        for (clip, i), rec in sorted(labels.items()):
            if not usable(rec):
                continue
            inval = rid.get((clip, i)) in vr
            if (part == "train" and inval) or (part == "val" and not inval):
                continue
            if rec.get("status") == "noreel" and not with_noreel:
                continue
            c = cmap.get(clip)
            if c is None:
                continue
            f = c.frame(i)
            if f is not None:
                yield f, rec, rod, clip, i


def report() -> dict:
    out = {}
    sp = split()
    for rod in rods():
        labels = load_labels(rod)
        st = {}
        for r in labels.values():
            st[r.get("status", "?")] = st.get(r.get("status", "?"), 0) + 1
        nfr = sum(c.n for c in clips(rod))
        out[rod] = {"frames": nfr, "clips": len(clips(rod)), **st,
                    "set": "holdout" if rod in sp.get("holdout", []) else "train"}
    return out


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "auto":
        for rod in (sys.argv[2:] or rods()):
            print(rod, auto_label(rod))
    print(json.dumps(report(), indent=1))
