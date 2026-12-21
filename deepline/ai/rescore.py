"""Score vision models against hand labels, with the auto-label score on the same frames.

    python -m deepline.ai.rescore                       # default models (see MODELS)
    python -m deepline.ai.rescore --models a.onnx b.onnx
    python -m deepline.ai.rescore --out data/ai/eval/x.json   # result path (default below)
    python -m deepline.ai.rescore --tracked                   # write docs/ai-eval/rescore.json (tracked)

Sets: Flimsy validation reels (hand labels), Blade of Glop (HOLD-OUT, hand labels = the unseen-rod
score), and accuracy by bar width on real white-bar frames. Per set and model: bar / fish / both
"within 2 %" against the hand labels and against the auto labels of the same frames, split centred
vs off-centre (bar centre more than 0.15 from the middle). Nates Blade has no hand labels: skipped.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import dataset as ds
from .fusion import OnnxModel

ROOT = Path(__file__).resolve().parents[2]
TOL = 0.02
MODELS = {"B2 (app)": "models/reelnet.onnx", "B2 int8 (app)": "models/reelnet.int8.onnx",
          "loop027": "models/candidates/reelnet_loop027.onnx"}
WIDTH_BINS = [("narrow", 0.0, 0.22), ("medium", 0.22, 0.30), ("wide", 0.30, 1.0)]
OFF = 0.15
DEFAULT_OUT = ROOT / "data" / "ai" / "eval" / "rescore.json"   # untracked scratch
TRACKED_OUT = ROOT / "docs" / "ai-eval" / "rescore.json"      # only with --tracked


def latest_best() -> tuple[str, str] | None:
    """The newest loop candidate that is not loop027 (the loop keeps best + latest)."""
    c = sorted((ROOT / "models" / "candidates").glob("reelnet_loop*.onnx"))
    c = [p for p in c if p.stem != "reelnet_loop027"]
    return (c[-1].stem.replace("reelnet_", ""), str(c[-1].relative_to(ROOT))) if c else None


def _hand(r):
    if r.get("src") != "manual" or r.get("status") != "manual" or r.get("bar_l") is None:
        return None
    return r["bar_l"], r["bar_r"], r.get("fish") if r.get("fish_vis", True) else None


def _auto(r):
    return r.get("g_bar_l"), r.get("g_bar_r"), r.get("g_fish")


def _check(o, lab):
    """-> (bar_ok, fish_ok) or None when the label has no bar."""
    bl, br, fish = lab
    if bl is None or br is None:
        return None
    bar = max(abs(o[0] - bl), abs(o[1] - br)) <= TOL
    if fish is None:
        f = o[3] <= 0.5
    else:
        f = o[3] > 0.5 and abs(o[2] - fish) <= TOL
    return bool(bar), bool(f)


def _agg(rows):
    if not rows:
        return None
    a = np.array(rows, bool)
    return {"n": len(rows), "bar": round(float(a[:, 0].mean()), 4), "fish": round(float(a[:, 1].mean()), 4),
            "both": round(float((a[:, 0] & a[:, 1]).mean()), 4)}


def frame_sets() -> dict:
    sp = ds.split()
    out = {}
    L = ds.load_labels("Flimsy_Rod")
    rid = ds.reel_ids(L)
    val = set(sp.get("val_reels", {}).get("Flimsy_Rod", []))
    out["Flimsy val (hand)"] = ("Flimsy_Rod", L, [k for k, r in sorted(L.items()) if rid.get(k) in val and _hand(r)])
    ov = set(sp.get("val_reels", {}).get("Onirifalx", []))
    if ov:   # only with a split that holds Onirifalx validation reels (fine-tune runs)
        O = ds.load_labels("Onirifalx")
        orid = ds.reel_ids(O)
        out["Onirifalx val (hand)"] = ("Onirifalx", O, [k for k, r in sorted(O.items()) if orid.get(k) in ov and _hand(r)])
    G = ds.load_labels("Blade_of_Glop")
    out["Blade of Glop HOLD-OUT (hand)"] = ("Blade_of_Glop", G, [k for k, r in sorted(G.items()) if _hand(r)])
    return out


def run(models: dict) -> dict:
    sets = frame_sets()
    res = {"sets": {n: len(v[2]) for n, v in sets.items()}, "models": {},
           "skipped": "Nates Blade: no hand labels yet"}
    lb = latest_best()
    if lb and lb[0] not in models:
        models = dict(models, **{f"{lb[0]} (latest)": lb[1]})
    cmaps = {rod: {c.path.name: c for c in ds.clips(rod)} for rod in {v[0] for v in sets.values()} | {"Flimsy_Rod"}}
    for name, path in models.items():
        p = ROOT / path
        if not p.exists():
            res["models"][name] = {"missing": path}
            continue
        m = OnnxModel(p, threads=4)
        out = {}
        for sname, (rod, L, keys) in sets.items():
            cm = cmaps[rod]
            rows = {"hand": [], "auto": [], "hand_centred": [], "hand_off": []}
            for k in keys:
                o = m(cm[k[0]].frame(k[1]))
                h = _hand(L[k])
                ch = _check(o, h)
                rows["hand"].append(ch)
                rows["hand_off" if abs((h[0] + h[1]) / 2 - 0.5) > OFF else "hand_centred"].append(ch)
                ca = _check(o, _auto(L[k]))
                if ca is not None:
                    rows["auto"].append(ca)
            out[sname] = {k: _agg(v) for k, v in rows.items()}
        # bar width on real white-bar frames (Flimsy): hand label where present, else auto
        L = sets["Flimsy val (hand)"][1]
        byw = {}
        for k, r in sorted(L.items())[::2]:
            lab = _hand(r) or ((r.get("bar_l"), r.get("bar_r"), r.get("fish")) if r.get("status") == "auto" else None)
            if not lab or lab[0] is None:
                continue
            w = lab[1] - lab[0]
            b = next(n for n, lo, hi in WIDTH_BINS if lo <= w < hi)
            byw.setdefault(b, []).append(_check(m(cmaps["Flimsy_Rod"][k[0]].frame(k[1])), lab))
        out["by_width"] = {b: _agg(v) for b, v in byw.items()}
        res["models"][name] = out
    return res


def table(r: dict) -> str:
    lines = []
    for sname, n in r["sets"].items():
        lines.append(f"\n{sname}  ({n} frames)")
        lines.append(f"  {'model':20s} | {'HAND bar  fish  both':22s} | {'AUTO bar  fish  both':22s} | centred / off-centre (both, hand)")
        for mn, o in r["models"].items():
            if "missing" in o:
                lines.append(f"  {mn:20s} missing")
                continue
            s = o[sname]
            f = lambda a: f"{a['bar']*100:5.1f} {a['fish']*100:5.1f} {a['both']*100:5.1f}" if a else "   -     -     -"  # noqa: E731
            c, off = s["hand_centred"], s["hand_off"]
            co = (f"{c['both']*100:5.1f} ({c['n']})" if c else "-") + " / " + (f"{off['both']*100:5.1f} ({off['n']})" if off else "-")
            lines.append(f"  {mn:20s} | {f(s['hand']):22s} | {f(s['auto']):22s} | {co}")
    lines.append(f"\n({r['skipped']})")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m deepline.ai.rescore")
    ap.add_argument("--models", nargs="*", help="ONNX paths (default: B2, B2 int8, loop027, latest)")
    ap.add_argument("--out", default=None, help=f"result JSON (default {DEFAULT_OUT.relative_to(ROOT)})")
    ap.add_argument("--tracked", action="store_true",
                    help="write the tracked docs/ai-eval/rescore.json (old behaviour)")
    a = ap.parse_args(argv)
    models = {Path(p).stem: p for p in a.models} if a.models else MODELS
    r = run(models)
    print(table(r))
    out = TRACKED_OUT if a.tracked else (Path(a.out).resolve() if a.out else DEFAULT_OUT)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=1))
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
