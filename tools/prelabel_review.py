"""Fast hand-label review: synref1 pre-fills bar edges + fish, you accept or fix.

    .venv\\Scripts\\python.exe tools/prelabel_review.py SRC --rod Onirifalx [--session ID] [--every 3]

SRC: a folder of reel-strip images (png/jpg), or a recording clip folder
(data/ai/real/<rod>/<clip>/ with r_00000.jpg ... and meta.json; sampled every --every frames).

Writes ONLY under data/labels_review/<rod>/ (never into data/ai/real):
    <clip>/r_00000.jpg ... meta.json    copies of the frames, same layout as data/ai/real
    labels.jsonl                         one record per reviewed frame, same fields as hand
                                         labels (src "manual", via "review") plus reel_id/session
Status: "manual" (reel), "noreel", or "invalid" (not a valid reel crop; dataset.usable() skips it).
Resumes: frames already in labels.jsonl are not shown again.

Keys
  Enter  accept            Space  skip            Z / Ctrl+Z  undo
  1 2 3  pick left / right / fish handle, then Left/Right to nudge (Shift = x5)
  mouse  drag the nearest handle      F  fish visible on/off
  B      no reel in frame             X  not a valid reel crop
  R      next frames start a new reel  Esc  save + quit
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT_ROOT = ROOT / "data" / "labels_review"
MODEL = ROOT / "models" / "candidates" / "reelnet_synref1.int8.onnx"
EXT = {".png", ".jpg", ".jpeg"}


# ----------------------------------------------------------------- core (no GUI)
def list_frames(src: Path, every: int) -> tuple[list[tuple[int, Path]], dict | None]:
    """-> [(index, path)], source meta.json (recording clip) or None (image folder)."""
    rec = sorted(src.glob("r_*.jpg"))
    if rec and (src / "meta.json").exists():
        meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
        return [(int(p.stem[2:]), p) for p in rec[::max(1, every)]], meta
    imgs = sorted(p for p in src.iterdir() if p.suffix.lower() in EXT)
    return list(enumerate(imgs)), None


class Session:
    def __init__(self, src: Path, rod: str, session: str | None, every: int = 3,
                 model_path: Path = MODEL, out_root: Path = OUT_ROOT):
        src = src.resolve()
        out_root = out_root.resolve()
        if (ROOT / "data" / "ai" / "real").resolve() in out_root.parents or out_root == ROOT / "data" / "ai" / "real":
            raise SystemExit("refusing to write into data/ai/real")
        self.rod, self.src = rod, src
        self.clip = session or src.name
        self.frames, self.src_meta = list_frames(src, every)
        if not self.frames:
            raise SystemExit(f"no frames in {src}")
        self.dir = out_root / rod
        self.cdir = self.dir / self.clip
        self.cdir.mkdir(parents=True, exist_ok=True)
        self.lab_path = self.dir / "labels.jsonl"
        meta = dict(self.src_meta or {"rod": rod}, review_source=str(src), session=self.clip)
        (self.cdir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        self.records: list[dict] = []      # this run, in order (for undo)
        self.done = set()
        if self.lab_path.exists():
            for line in self.lab_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get("clip") == self.clip:
                        self.done.add(r["i"])
        self.reel_k = max((int(str(r.get("reel_id", ":1")).rsplit(":", 1)[-1])
                           for r in self._all() if r.get("clip") == self.clip), default=1)
        self.skipped: list[int] = []
        from deepline.ai.evaluate import OnnxReel
        self.model = OnnxReel(model_path)
        self.model_name = Path(model_path).stem
        self.pos = 0
        self._advance()

    def _all(self):
        if not self.lab_path.exists():
            return []
        return [json.loads(x) for x in self.lab_path.read_text(encoding="utf-8").splitlines() if x.strip()]

    def _advance(self):
        while self.pos < len(self.frames) and self.frames[self.pos][0] in self.done:
            self.pos += 1

    @property
    def finished(self) -> bool:
        return self.pos >= len(self.frames)

    def current(self):
        """-> (index, image BGR, prediction dict)."""
        i, p = self.frames[self.pos]
        img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        o = self.model(img)
        pred = {"bar_l": float(o[0]), "bar_r": float(o[1]), "fish": float(o[2]),
                "vis": float(o[3]), "conf": float(o[4]), "model": self.model_name}
        return i, img, pred

    def progress(self) -> tuple[int, int]:
        return len(self.done), len(self.frames)

    def commit(self, i: int, img, pred: dict, status: str, bar_l=None, bar_r=None, fish=None, fish_vis=True):
        if status not in ("manual", "noreel", "invalid"):
            raise ValueError(status)
        dst = self.cdir / f"r_{i:05d}.jpg"
        if not dst.exists():
            src = self.frames[self.pos][1]
            if src.suffix.lower() == ".jpg":
                shutil.copy2(src, dst)
            else:
                cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(dst))
        r = {"clip": self.clip, "i": i, "src": "manual", "via": "review", "status": status,
             "model": pred, "reel": status == "manual", "session": self.clip,
             "reel_id": f"{self.clip}:{self.reel_k}", "source_path": str(self.frames[self.pos][1]),
             "t": round(time.time(), 1)}
        if status == "manual":
            l, rr = sorted((float(bar_l), float(bar_r)))
            r.update(bar_l=round(l, 5), bar_r=round(rr, 5), fish=round(float(fish), 5) if fish_vis else None,
                     fish_vis=bool(fish_vis))
        with open(self.lab_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(r) + "\n")
        self.records.append(r)
        self.done.add(i)
        self.pos += 1
        self._advance()
        return r

    def skip(self):
        self.skipped.append(self.pos)
        self.records.append({"_skip": self.pos})
        self.pos += 1
        self._advance()

    def new_reel(self):
        self.reel_k += 1

    def undo(self) -> bool:
        if not self.records:
            return False
        r = self.records.pop()
        if "_skip" in r:
            self.pos = r["_skip"]
            return True
        lines = self.lab_path.read_text(encoding="utf-8").splitlines()
        # drop the last line that is this record
        for j in range(len(lines) - 1, -1, -1):
            if lines[j].strip() and json.loads(lines[j]) == r:
                del lines[j]
                break
        self.lab_path.write_text("".join(x + "\n" for x in lines), encoding="utf-8")
        self.done.discard(r["i"])
        self.pos = next(k for k, (i, _) in enumerate(self.frames) if i == r["i"])
        return True


# ----------------------------------------------------------------- GUI
BG, FG, DIM = "#111418", "#e6e6e6", "#7d8590"
COL = {"l": "#3fb950", "r": "#3fb950", "f": "#f0883e"}


def gui(s: Session, script: list[str] | None = None):
    import tkinter as tk
    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title(f"Deepline review: {s.rod} / {s.clip}")
    root.configure(bg=BG)
    W = min(1600, root.winfo_screenwidth() - 80)
    top = tk.Label(root, bg=BG, fg=FG, font=("Segoe UI", 16, "bold"), anchor="w")
    top.pack(fill="x", padx=16, pady=(12, 4))
    cv = tk.Canvas(root, bg="#000", highlightthickness=0, width=W, height=300)
    cv.pack(padx=16, pady=8)
    hint = tk.Label(root, bg=BG, fg=DIM, font=("Segoe UI", 11), anchor="w",
                    text="Enter accept · Space skip · Z undo · 1/2/3 + ←/→ · drag · F fish · B no reel · X bad crop · R new reel · Esc quit")
    hint.pack(fill="x", padx=16, pady=(0, 12))
    st = {"sel": "l", "img": None, "tk": None, "scale": 1.0, "drag": None}

    def load():
        if s.finished:
            n, t = s.progress()
            cv.delete("all")
            cv.config(height=120)
            cv.create_text(W // 2, 60, text=f"Done: {n}/{t} reviewed, {len(s.skipped)} skipped. Esc to quit.",
                           fill=FG, font=("Segoe UI", 18))
            top.config(text="")
            return
        i, img, pred = s.current()
        h, w = img.shape[:2]
        sc = W / w
        H = max(60, int(h * sc))
        cv.config(height=H)
        st.update(i=i, img=img, pred=pred, scale=sc, H=H, w=w,
                  l=pred["bar_l"], r=pred["bar_r"], f=pred["fish"], fv=pred["vis"] > 0.5, status="manual")
        rgb = cv2.cvtColor(cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        st["tk"] = ImageTk.PhotoImage(Image.fromarray(rgb))
        draw()

    def draw():
        cv.delete("all")
        cv.create_image(0, 0, image=st["tk"], anchor="nw")
        H = st["H"]
        if st["status"] in ("noreel", "invalid"):
            cv.create_rectangle(0, 0, W, H, fill="#000", stipple="gray50", outline="")
            cv.create_text(W // 2, H // 2, fill="#ff7b72", font=("Segoe UI", 28, "bold"),
                           text="NO REEL" if st["status"] == "noreel" else "NOT A VALID CROP")
        else:
            for k in ("l", "r") + (("f",) if st["fv"] else ()):
                x = st[k] * W
                wd = 4 if st["sel"] == k else 2
                dash = None if k != "f" else (6, 4)
                cv.create_line(x, 0, x, H, fill=COL[k], width=wd, dash=dash)
                cv.create_rectangle(x - 7, H - 16, x + 7, H - 2, fill=COL[k] if st["sel"] == k else BG,
                                    outline=COL[k], width=2)
            xl, xr = sorted((st["l"] * W, st["r"] * W))
            cv.create_rectangle(xl, 2, xr, 6, fill=COL["l"], outline="")
        n, t = s.progress()
        fish = f"{st['f']:.3f}" if st["fv"] else "hidden"
        top.config(text=f"{n + 1} / {t}    frame {st['i']}    reel {s.reel_k}    "
                        f"bar {min(st['l'], st['r']):.3f}–{max(st['l'], st['r']):.3f}   fish {fish}    "
                        f"conf {st['pred']['conf']:.2f}")

    def act(key, shift=False):
        if key == "Escape":
            root.destroy()
            return
        if s.finished:
            if key in ("z", "Z"):
                s.undo() and load()
            return
        if key in ("Return", "KP_Enter"):
            s.commit(st["i"], st["img"], st["pred"], st["status"], st["l"], st["r"], st["f"], st["fv"])
            load()
        elif key == "space":
            s.skip()
            load()
        elif key in ("z", "Z"):
            if s.undo():
                load()
        elif key in ("1", "2", "3"):
            st["sel"] = {"1": "l", "2": "r", "3": "f"}[key]
            if key == "3":
                st["fv"] = True
            st["status"] = "manual"
            draw()
        elif key in ("Left", "Right"):
            px = (5 if shift else 1) / st["w"]
            st[st["sel"]] = float(np.clip(st[st["sel"]] + (px if key == "Right" else -px), 0, 1))
            draw()
        elif key in ("f", "F"):
            st["fv"] = not st["fv"]
            st["sel"] = "l" if st["sel"] == "f" and not st["fv"] else st["sel"]
            draw()
        elif key in ("b", "B"):
            st["status"] = "manual" if st["status"] == "noreel" else "noreel"
            draw()
        elif key in ("x", "X"):
            st["status"] = "manual" if st["status"] == "invalid" else "invalid"
            draw()
        elif key in ("r", "R"):
            s.new_reel()
            draw()

    root.bind("<Key>", lambda e: act(e.keysym, bool(e.state & 1)))
    root.bind("<Control-z>", lambda e: act("z"))

    def press(e):
        if s.finished or st["status"] != "manual":
            return
        ks = ("l", "r") + (("f",) if st["fv"] else ())
        k = min(ks, key=lambda k: abs(st[k] * W - e.x))
        st["sel"] = st["drag"] = k
        motion(e)

    def motion(e):
        if st["drag"]:
            st[st["drag"]] = float(np.clip(e.x / W, 0, 1))
            draw()

    cv.bind("<ButtonPress-1>", press)
    cv.bind("<B1-Motion>", motion)
    cv.bind("<ButtonRelease-1>", lambda e: st.update(drag=None))
    load()
    if script:   # test hook: feed keys, then quit
        def run(k=0):
            if k < len(script):
                act(script[k])
                root.after(30, run, k + 1)
            else:
                root.after(30, root.destroy)
        root.after(300, run)
    root.mainloop()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="tools/prelabel_review.py")
    ap.add_argument("src", type=Path, help="image folder or recording clip folder")
    ap.add_argument("--rod", required=True)
    ap.add_argument("--session", default=None, help="session/clip id (default: folder name)")
    ap.add_argument("--every", type=int, default=3, help="recording folders: every Nth frame")
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--script", default=None, help="test only: comma-separated keys to replay")
    a = ap.parse_args(argv)
    s = Session(a.src, a.rod, a.session, a.every, a.model, a.out_root)
    gui(s, a.script.split(",") if a.script else None)
    n, t = s.progress()
    print(f"{n}/{t} reviewed -> {s.lab_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
