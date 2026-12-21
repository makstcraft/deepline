"""Onirifalx hand-label hold-out + look-reference synthetic validation, per model.

    python tools/eval_synthref.py models/reelnet.int8.onnx models/reelnet_synref1.int8.onnx

Onirifalx: every MANUAL Onirifalx label with a bar (no model here trains on them:
Onirifalx is not a split.json training rod). Synthetic: 400 fixed-seed samples of
tools/synth_reels.py (seed 777, never used for training pools).
Within tolerance = both bar edges and fish within 2 % of width (evaluate.errs).

Review labels (tools/prelabel_review.py output, read only):
    python tools/eval_synthref.py --labels review --holdout-session 20261212 A.onnx B.onnx
reads data/labels_review/<rod>/labels.jsonl (--rod, default Onirifalx), uses only
status "manual" records with a bar (invalid / noreel skipped), reports overall,
per session and per reel_id, and writes data/ai/eval/eval_synthref_review.json.
--holdout-session PREFIX keeps only sessions/clips starting with PREFIX.
Without --labels review the output is unchanged (hand labels + synthetic val).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from deepline.ai import dataset as ds  # noqa: E402
from deepline.ai.evaluate import OnnxReel, errs  # noqa: E402
import synth_reels  # noqa: E402


def score(model, items):
    ok = bar = fish = 0
    for img, y in items:
        o = model(img)
        p = {"bar_l": float(o[0]), "bar_r": float(o[1]), "fish": float(o[2]) if o[3] > 0.5 else None}
        eb, ef, good = errs(p, y)
        ok += good
        bar += eb <= 0.02
        fish += ef <= 0.02
    n = len(items)
    return {"n": n, "within_tol": round(100 * ok / n, 1), "bar": round(100 * bar / n, 1),
            "fish": round(100 * fish / n, 1)}


REVIEW = ROOT / "data" / "labels_review"
EVAL_OUT = ROOT / "data" / "ai" / "eval"


def review_items(rod, root=REVIEW, holdout=None):
    """-> [(img, label, session, reel_id)] from the review set; never writes."""
    import cv2
    p = Path(root) / rod / "labels.jsonl"
    if not p.exists():
        return []
    recs = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            recs[(r["clip"], r["i"])] = r          # last line wins
    out = []
    for (clip, i), r in sorted(recs.items()):
        if r.get("status") != "manual" or r.get("bar_l") is None:
            continue
        sess = r.get("session") or clip
        if holdout and not (str(sess).startswith(holdout) or clip.startswith(holdout)):
            continue
        f = Path(root) / rod / clip / f"r_{i:05d}.jpg"
        if not f.exists():
            continue
        img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
        out.append((img, {"bar_l": r["bar_l"], "bar_r": r["bar_r"],
                          "fish": r.get("fish") if r.get("fish_vis", True) else None},
                    sess, r.get("reel_id") or f"{clip}:?"))
    return out


def main_review(a):
    items = review_items(a.rod, a.review_root, a.holdout_session)
    reels = sorted({x[3] for x in items})
    sess = sorted({x[2] for x in items})
    out = {"labels": "review", "rod": a.rod, "holdout_session": a.holdout_session,
           "frames": len(items), "reels": len(reels), "sessions": sess, "models": {}}
    if not items:
        print(json.dumps(out, indent=1))
        print("no usable review labels")
        return
    for p in a.models:
        m = OnnxReel(p)
        res = {"overall": score(m, [(x[0], x[1]) for x in items]), "by_session": {}, "by_reel": {}}
        for key, grp in (("by_session", 2), ("by_reel", 3)):
            for k in sorted({x[grp] for x in items}):
                res[key][k] = score(m, [(x[0], x[1]) for x in items if x[grp] == k])
        out["models"][p] = res
    rule = len(items) >= 30 and len(reels) >= 3
    out["enough_for_swap_rule"] = rule
    print(json.dumps(out, indent=1))
    print(f"frames {len(items)}, distinct reels {len(reels)}: "
          f"{'meets' if rule else 'does NOT meet'} the >=30 frames / >=3 reels requirement")
    EVAL_OUT.mkdir(parents=True, exist_ok=True)
    dst = EVAL_OUT / f"eval_synthref_review{'_' + a.holdout_session if a.holdout_session else ''}.json"
    dst.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("saved", dst.relative_to(ROOT))


def main(paths):
    labels = ds.load_labels("Onirifalx")
    rid = ds.reel_ids(labels)
    oni, reels = [], set()
    for img, rec, rod, clip, i in ds.iter_labelled(["Onirifalx"]):
        if rec.get("src") != "manual" or rec.get("bar_l") is None:
            continue
        oni.append((img, {"bar_l": rec["bar_l"], "bar_r": rec["bar_r"],
                          "fish": rec.get("fish") if rec.get("fish_vis", True) else None}))
        reels.add(rid.get((clip, i)))
    rng = np.random.default_rng(777)
    syn = []
    for _ in range(400):
        img, lab = synth_reels.sample(rng)
        syn.append((img, {"bar_l": lab["bar_l"], "bar_r": lab["bar_r"], "fish": lab["fish"]}))
    out = {"onirifalx_frames": len(oni), "onirifalx_reels": len(reels)}
    for p in paths:
        m = OnnxReel(p)
        out[p] = {"onirifalx": score(m, oni), "synth_val": score(m, syn)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(prog="tools/eval_synthref.py")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--labels", choices=["real", "review"], default="real")
    ap.add_argument("--rod", default="Onirifalx")
    ap.add_argument("--holdout-session", default=None, help="review: session/clip prefix, e.g. 20261212")
    ap.add_argument("--review-root", type=Path, default=REVIEW)
    a = ap.parse_args()
    if a.labels == "review":
        main_review(a)
    else:
        main(a.models)
