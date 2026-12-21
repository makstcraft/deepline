"""Server side of the dashboard's Labelling tab (127.0.0.1 only).

Saves to the same data/ai/real/<rod>/labels.jsonl as the CLI labeller (python -m deepline.ai.label),
in the same record format (src "manual", plus via "web"), so rescore and the loop's label watch see it.

  GET  /lab/frames?rod=Flimsy_Rod&set=val|train   frame list (+ done flags, resume index)
  GET  /lab/frame?rod=&clip=&i=                   model guess (loop027), current label, neighbours
  GET  /lab/img?rod=&clip=&i=                     the raw reel strip (jpg)
  POST /lab/save   {rod, clip, i, reel, bar_l, bar_r, fish, fish_vis}   appends one line
  POST /lab/undo   {rod, clip, i}                 puts back what was there before the last save
  POST /lab/rescore                               runs deepline.ai.rescore, returns its table
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path

from . import dataset as ds

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "candidates" / "reelnet_loop027.onnx"
EVERY = {"val": 2, "train": 3}
_CLIP = re.compile(r"^[0-9]{8}-[0-9]{6}(?:_[A-Za-z0-9_]{1,40})?$")   # e.g. 20261210-211557_Onirifalx


class Lab:
    def __init__(self):
        self.lock = threading.Lock()
        self.model = None
        self.pred: dict = {}
        self.hist: dict = {}      # (rod, clip, i) -> [previous records]

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _rod(rod):
        if rod not in ds.rods():
            raise ValueError("unknown rod")
        return rod

    @staticmethod
    def _key(clip, i):
        if not _CLIP.match(str(clip)):
            raise ValueError("bad clip")
        return str(clip), int(i)

    def _guess(self, rod, k):
        if (rod, k) in self.pred:
            return self.pred[(rod, k)]
        if self.model is None:
            from .fusion import OnnxModel, model_path
            self.model = OnnxModel(MODEL if MODEL.exists() else Path(model_path()), threads=2)
        img = self.img_array(rod, k)
        if img is None:
            return None
        o = self.model(img)
        p = {"bar_l": float(o[0]), "bar_r": float(o[1]), "fish": float(o[2]), "vis": float(o[3]),
             "conf": float(o[4]), "model": MODEL.stem if MODEL.exists() else "app"}
        self.pred[(rod, k)] = p
        return p

    @staticmethod
    def img_path(rod, k) -> Path:
        return ds.REAL / rod / k[0] / f"r_{k[1]:05d}.jpg"

    def img_array(self, rod, k):
        import cv2
        p = self.img_path(rod, k)
        return cv2.imread(str(p)) if p.exists() else None

    # ---------------------------------------------------------------- API
    def rods(self) -> dict:
        """Rods with recorded strips (any clip folder with r_ frames), plus which have a queue."""
        out = []
        for rod in ds.rods():
            d = ds.REAL / rod
            if any(c.is_dir() and any(c.glob("r_*.jpg")) for c in d.iterdir()):
                out.append(rod)
        return {"rods": out, "queue": [r for r in out if (ds.REAL / r / "queue.json").exists()]}

    def frames(self, rod, which):
        rod = self._rod(rod)
        L = ds.load_labels(rod)
        rid = ds.reel_ids(L)
        val = set(ds.split().get("val_reels", {}).get(rod, []))
        ok = [k for k, r in sorted(L.items()) if r.get("status") in ("auto", "unsure", "manual")]
        if which == "queue":
            # "uncertain first": built by python -m deepline.ai.labqueue --rod <rod>
            qp = ds.REAL / rod / "queue.json"
            q = json.loads(qp.read_text(encoding="utf-8")) if qp.exists() else {"keys": []}
            ks = [(str(c), int(i)) for c, i in q["keys"] if _CLIP.match(str(c))]
            done = [L.get(k, {}).get("src") == "manual" for k in ks]
            resume = next((n for n, d in enumerate(done) if not d), len(ks))
            return {"rod": rod, "set": which, "keys": [[k[0], k[1]] for k in ks], "done": done,
                    "reel": [rid.get(k) for k in ks], "resume": resume,
                    "manual_total": sum(1 for r in L.values() if r.get("src") == "manual")}
        if which == "val":
            ks = [k for k in ok if rid.get(k) in val]
        else:
            ks = [k for k in ok if rid.get(k) not in val]
        ks = ks[::EVERY.get(which, 2)]
        done = [L[k].get("src") == "manual" for k in ks]
        resume = next((n for n, d in enumerate(done) if not d), len(ks))
        return {"rod": rod, "set": which, "keys": [[k[0], k[1]] for k in ks], "done": done,
                "reel": [rid.get(k) for k in ks], "resume": resume,
                "manual_total": sum(1 for r in L.values() if r.get("src") == "manual")}

    def frame(self, rod, clip, i):
        rod, k = self._rod(rod), self._key(clip, i)
        L = ds.load_labels(rod)
        rec = L.get(k, {})
        import cv2
        img = self.img_array(rod, k)
        h, w = (img.shape[:2] if img is not None else (0, 0))
        return {"clip": k[0], "i": k[1], "w": w, "h": h, "pred": self._guess(rod, k),
                "label": {x: rec.get(x) for x in ("status", "src", "via", "bar_l", "bar_r", "fish", "fish_vis",
                                                  "g_bar_l", "g_bar_r", "g_fish", "c_bar", "c_fish")},
                "undo": bool(self.hist.get((rod,) + k))}

    def img(self, rod, clip, i) -> bytes | None:
        rod, k = self._rod(rod), self._key(clip, i)
        p = self.img_path(rod, k)
        return p.read_bytes() if p.exists() else None

    def save(self, req):
        rod, k = self._rod(req["rod"]), self._key(req["clip"], req["i"])
        with self.lock:
            L = ds.load_labels(rod)
            rec = L.get(k)
            if rec is None:
                raise ValueError("no such frame")
            reel = bool(req.get("reel", True))
            new = {"reel": False}
            if reel:
                l, r = sorted([float(req["bar_l"]), float(req["bar_r"])])
                vis = bool(req.get("fish_vis", True)) and req.get("fish") is not None
                new = {"reel": True, "bar_l": round(l, 5), "bar_r": round(r, 5),
                       "fish": round(float(req["fish"]), 5) if vis else None, "fish_vis": vis}
            out = {"clip": k[0], "i": k[1], "src": "manual", "via": "web",
                   "status": "manual" if reel else "noreel", "was": rec.get("status"),
                   "model": self.pred.get((rod, k)),
                   **{x: rec.get(x) for x in ("g_bar_l", "g_bar_r", "g_fish", "c_bar", "c_fish")}, **new}
            self.hist.setdefault((rod,) + k, []).append(rec)
            with open(ds.REAL / rod / "labels.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(out) + "\n")
        return {"saved": True, "status": out["status"]}

    def undo(self, req):
        rod, k = self._rod(req["rod"]), self._key(req["clip"], req["i"])
        with self.lock:
            h = self.hist.get((rod,) + k)
            if not h:
                return {"undone": False}
            prev = h.pop()
            L = ds.load_labels(rod)
            L[k] = prev
            ds.save_labels(rod, L)      # rewrite: a later non-manual line can't override a manual one
        return {"undone": True, "status": prev.get("status")}

    def rescore(self):
        from . import rescore
        with self.lock:
            return rescore.run(rescore.MODELS)
