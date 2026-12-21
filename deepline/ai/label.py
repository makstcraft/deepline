"""Fast hand-labelling: every frame pre-filled with the vision model's guess.

    python -m deepline.ai.label --rod <rod> --holdout 150
    python -m deepline.ai.label --rod Flimsy_Rod --reels val --every 2 --model models/candidates/reelnet_loop027.onnx
        (only the rod's validation reels from data/ai/split.json, pre-filled with that model's guess)

Frames: whole reels picked at random, every 3rd frame (10 Hz) until N frames,
so the same labels give a test set for vision AND real fish trajectories for
the RL simulator. Shown least-confident first. Re-running continues where you
stopped (frames already labelled are skipped).

The model's guess IS the starting label (green bar edges, magenta fish).
Mouse:  left click   move the NEAREST bar edge there
        right click  put the fish there (and mark it visible)
Keys:   Space/Enter  correct -> save, next frame
        n            no reel here (catch text, menus, ...)
        f            no fish visible (toggle)
        z            undo the last saved frame (go back to it)
        s            skip    d  delete frame from disk (something personal)
        q / Esc      save and quit
When you quit, fish trajectories and bar physics for RL are re-extracted from
all labels (python -m deepline.ai.rlsim fit) and the seconds of real paths printed.
"""
from __future__ import annotations

import argparse
import random
import sys

import cv2
import numpy as np

from . import dataset as ds

WIN = "Deepline labeller"
EVERY = 3


def pick_frames(labels, n, seed=1):
    """Whole reels in random order, every EVERY-th reel frame, until n frames."""
    rid = ds.reel_ids(labels)
    reels: dict = {}
    for k, r in sorted(labels.items()):
        if r.get("status") in ("auto", "unsure", "manual") and r.get("status") != "deleted":
            reels.setdefault(rid[k], []).append(k)
    order = sorted(reels)
    random.Random(seed).shuffle(order)
    out = []
    for r in order:
        ks = reels[r][::EVERY]
        out += ks
        if len(out) >= n:
            break
    return out[:n]


def val_frames(labels, rod, every):
    """Every `every`-th reel frame of the rod's validation reels (split.json)."""
    want = set(ds.split().get("val_reels", {}).get(rod, []))
    rid = ds.reel_ids(labels)
    ks = [k for k, r in sorted(labels.items()) if rid.get(k) in want and r.get("status") in ("auto", "unsure", "manual")]
    return ks[::every]


def predict(cmap, keys, model=None):
    from pathlib import Path
    from .fusion import OnnxModel, model_path
    m = OnnxModel(Path(model or model_path()), threads=4)
    pred = {}
    for k in keys:
        img = cmap[k[0]].frame(k[1]) if k[0] in cmap else None
        if img is not None:
            o = m(img)
            pred[k] = {"bar_l": float(o[0]), "bar_r": float(o[1]), "fish": float(o[2]),
                       "vis": float(o[3]), "conf": float(o[4])}
    return pred


def draw(img, k, cur, pm, pos, total):
    sc = max(1, int(1200 / img.shape[1]))
    out = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_NEAREST)
    h, w = out.shape[:2]
    X = lambda v: int(v * w)  # noqa: E731
    for e in ("bar_l", "bar_r"):
        if cur.get(e) is not None:
            cv2.line(out, (X(cur[e]), 0), (X(cur[e]), h), (0, 255, 0), 2)
    if cur.get("bar_l") is not None and cur.get("bar_r") is not None:
        ov = out.copy()
        cv2.rectangle(ov, (X(cur["bar_l"]), 0), (X(cur["bar_r"]), h), (0, 255, 0), -1)
        out = cv2.addWeighted(ov, 0.12, out, 0.88, 0)
    if cur.get("fish_vis", True) and cur.get("fish") is not None:
        cv2.line(out, (X(cur["fish"]), 0), (X(cur["fish"]), h), (255, 0, 255), 2)
    pad = np.zeros((48, w, 3), np.uint8)
    conf = pm.get("conf", 0) if pm else 0
    col = (0, 200, 0) if conf > 0.6 else (0, 200, 255) if conf > 0.3 else (0, 80, 255)
    cv2.putText(pad, f"{pos + 1}/{total}   model confidence {conf:.2f}   "
                f"{'fish visible' if cur.get('fish_vis', True) else 'NO FISH'}   {k[0]} #{k[1]}",
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1)
    cv2.putText(pad, "space correct | L-click move nearest bar edge | R-click fish | n no reel | f no fish | "
                     "z undo | s skip | d delete | q quit", (6, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    return np.vstack([out, pad])


def after_rod(rod):
    """Re-extract RL fish paths + refit bar physics from all labels."""
    try:
        from . import rlsim
        r = rlsim.fit()
        print(f"RL data refit: {r['train_s']} s of real training fish paths ({r['n_train_paths']} paths), "
              f"{r['test_s']} s of hold-out paths ({r['n_test_paths']}). "
              f"Bar accel {r['phys']['acc_hold']:.2f}/s^2, vmax {r['phys']['vmax']:.2f}/s.")
    except Exception as e:  # labelling must never be lost over this
        print("RL refit failed:", e)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m deepline.ai.label")
    ap.add_argument("--rod", required=True)
    ap.add_argument("--holdout", type=int, default=150, help="frames to hand-label")
    ap.add_argument("--no-refit", action="store_true")
    ap.add_argument("--reels", choices=["random", "val"], default="random",
                    help="val = only the rod's validation reels (split.json)")
    ap.add_argument("--every", type=int, default=EVERY, help="label every N-th frame of a reel")
    ap.add_argument("--model", default=None, help="ONNX model whose guess pre-fills the labels")
    a = ap.parse_args(argv)
    labels = ds.load_labels(a.rod)
    if not labels:
        print("no auto labels yet; run: python -m deepline.ai.dataset auto", a.rod)
        return 1
    cmap = {c.path.name: c for c in ds.clips(a.rod)}
    keys = val_frames(labels, a.rod, a.every) if a.reels == "val" else pick_frames(labels, a.holdout)
    todo = [k for k in keys if labels[k].get("src") != "manual"]
    print(f"{len(keys)} frames picked, {len(keys) - len(todo)} already done; running the model on {len(todo)}...")
    pred = predict(cmap, todo, a.model)
    todo.sort(key=lambda k: pred.get(k, {}).get("conf", 0))
    if not todo:
        print("nothing left to label for", a.rod)
        return 0
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    st = {"cur": None, "w": 1}

    def on_mouse(ev, x, y, flags, _):
        if st["cur"] is None:
            return
        xf = round(min(1.0, max(0.0, x / st["w"])), 4)
        c = st["cur"]
        if ev == cv2.EVENT_LBUTTONDOWN:
            e = min(("bar_l", "bar_r"), key=lambda e: abs((c.get(e) or 0) - xf))
            c[e] = xf
        elif ev == cv2.EVENT_RBUTTONDOWN:
            c["fish"], c["fish_vis"] = xf, True

    cv2.setMouseCallback(WIN, on_mouse)
    qi, done, history = 0, 0, []
    while 0 <= qi < len(todo):
        k = todo[qi]
        rec = labels[k]
        img = cmap[k[0]].frame(k[1]) if k[0] in cmap else None
        if img is None:
            qi += 1
            continue
        pm = pred.get(k, {})
        if st["cur"] is None:
            st["cur"] = {"bar_l": pm.get("bar_l"), "bar_r": pm.get("bar_r"), "fish": pm.get("fish"),
                         "fish_vis": pm.get("vis", 1) > 0.5}
        frame = draw(img, k, st["cur"], pm, qi, len(todo))
        st["w"] = frame.shape[1]
        cv2.imshow(WIN, frame)
        key = cv2.waitKey(30) & 0xFF
        if key == 255:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            continue
        cur = st["cur"]
        if key in (13, 32):
            l, r = sorted([cur["bar_l"], cur["bar_r"]])
            new = {"reel": True, "bar_l": l, "bar_r": r, "fish": cur["fish"] if cur["fish_vis"] else None,
                   "fish_vis": bool(cur["fish_vis"])}
        elif key == ord("n"):
            new = {"reel": False}
        elif key == ord("f"):
            cur["fish_vis"] = not cur["fish_vis"]
            continue
        elif key == ord("z"):
            if history:
                qi, old = history.pop()
                labels[todo[qi]] = old
                done -= 1
                st["cur"] = None
            continue
        elif key == ord("s"):
            qi += 1
            st["cur"] = None
            continue
        elif key == ord("d"):
            p = cmap[k[0]].path
            for pre in ("r", "p"):
                (p / f"{pre}_{k[1]:05d}.jpg").unlink(missing_ok=True)
            new = {"reel": False, "deleted": True}
        elif key in (ord("q"), 27):
            break
        else:
            continue
        history.append((qi, dict(rec)))
        out = {"clip": k[0], "i": k[1], "src": "manual", "status": "manual" if new.get("reel") else "noreel",
               "was": rec.get("status"), "model": pm,
               **{kk: rec.get(kk) for kk in ("g_bar_l", "g_bar_r", "g_fish", "c_bar", "c_fish")}, **new}
        if new.get("deleted"):
            out["status"] = "deleted"
        labels[k] = out
        done += 1
        qi += 1
        st["cur"] = None
        if done % 20 == 0:
            ds.save_labels(a.rod, labels)
            print(f"  {done} labelled, {len(todo) - qi} left")
    ds.save_labels(a.rod, labels)
    cv2.destroyAllWindows()
    print(f"saved {done} labels for {a.rod}")
    if not a.no_refit and done:
        after_rod(a.rod)
    return 0


if __name__ == "__main__":
    sys.exit(main())
