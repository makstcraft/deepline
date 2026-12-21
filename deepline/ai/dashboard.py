"""Live RL training dashboard: stdlib HTTP server on 127.0.0.1 (random port).

    python -m deepline.ai.dashboard [--run NAME] [--port 0] [--no-browser]

Serves dashboard_web/index.html, the app's bundled fonts, and:
  GET  /state?v=N     the run's state.json, or 204 when its version is still N
  POST /control       {"pause": true} / {"pause": false} / {"snapshot": true}
  GET  /vision        vision-model view: a real frame, prediction, feature maps
                      (computed on request, cached 2 s; torch loaded lazily)
The trainer writes state.json; this server only reads files, so it can't slow
training beyond a file read when the page polls.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import random
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB = Path(__file__).with_name("dashboard_web")
FONTS = ROOT / "deepline" / "ui" / "web" / "fonts"
RUNS = ROOT / "data" / "rl" / "runs"
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css",
         ".woff2": "font/woff2", ".json": "application/json"}


def latest_run() -> Path | None:
    rs = [p for p in RUNS.glob("*") if (p / "state.json").exists()] if RUNS.exists() else []
    return max(rs, key=lambda p: (p / "state.json").stat().st_mtime) if rs else None


class Vision:
    """ReelNet internals for the 'Vision model' tab.

    Plays real reels at game speed (a cursor advanced by wall time). Reels are
    picked to favour off-centre bars and fish, so a centre-biased model can't
    look good by accident. Predictions for the whole reel are computed once
    (ONNX, fast); feature maps only for the frame being shown."""
    FPS = 30

    def __init__(self):
        self.lock = threading.Lock()
        self.net = None
        self.reels = None
        self.cur = None
        self.shown = []
        self.cache = (0.0, None)

    def _load(self):
        import numpy as np
        import torch
        from . import dataset as ds
        from .model import ReelNet
        ck = ROOT / "checkpoints" / "best_B2.pt"
        if not ck.exists():
            cks = sorted((ROOT / "checkpoints").glob("best_*.pt"))
            ck = cks[-1] if cks else None
        net = ReelNet()
        if ck:
            net.load_state_dict(torch.load(ck, map_location="cpu")["state"])
        net.eval()
        torch.set_num_threads(1)
        self.net = net
        from .fusion import OnnxModel, model_path
        self.onnx = OnnxModel(Path(model_path()), threads=1)
        reels = []
        for rod in ("Flimsy_Rod", "Blade_of_Glop", "Astraeus_Serenade", "Nates_Blade", "Wind_Elemental"):
            lab = ds.load_labels(rod)
            if not lab:
                continue
            rid = ds.reel_ids(lab)
            cm = {c.path.name: c for c in ds.clips(rod)}
            by = {}
            for k, r in lab.items():
                if r.get("status") != "noreel":
                    by.setdefault(rid[k], []).append(k)
            for ks in by.values():
                ks.sort()
                if len(ks) < 60 or ks[0][0] not in cm:
                    continue
                lab_ok = [lab[k] for k in ks if lab[k].get("status") in ("auto", "manual")
                          and lab[k].get("bar_l") is not None]
                # off-centre score: how far bar and fish wander from the middle
                off = np.mean([abs((r["bar_l"] + r["bar_r"]) / 2 - 0.5) + abs((r.get("fish") or 0.5) - 0.5)
                               for r in lab_ok]) if lab_ok else 0.2
                reels.append({"rod": rod, "clip": cm[ks[0][0]], "keys": ks, "lab": lab, "off": float(off)})
        reels.sort(key=lambda r: -r["off"])
        self.reels = reels

    def _next_reel(self):
        import numpy as np
        # prefer off-centre reels: weight by off-centre score squared
        w = np.array([r["off"] for r in self.reels]) ** 2 + 1e-3
        r = self.reels[int(np.random.choice(len(self.reels), p=w / w.sum()))]
        preds = []
        for (cl, i) in r["keys"]:
            img = r["clip"].frame(i)
            preds.append(None if img is None else [float(v) for v in self.onnx(img)])
        self.cur = {"reel": r, "preds": preds, "t0": time.time()}
        self.shown = []

    def get(self):
        with self.lock:
            if time.time() - self.cache[0] < 0.4 and self.cache[1]:
                return self.cache[1]
            import cv2
            import numpy as np
            import torch
            if self.net is None:
                self._load()
            if self.cur is None or (time.time() - self.cur["t0"]) * self.FPS >= len(self.cur["reel"]["keys"]):
                self._next_reel()
            c = self.cur
            r = c["reel"]
            j = min(len(r["keys"]) - 1, int((time.time() - c["t0"]) * self.FPS))
            while j > 0 and c["preds"][j] is None:
                j -= 1
            k = r["keys"][j]
            img = r["clip"].frame(k[1])
            x = cv2.resize(img, (256, 48), interpolation=cv2.INTER_AREA)
            t = torch.from_numpy(x).permute(2, 0, 1)[None].float() / 255
            maps = []
            with torch.no_grad():
                h = t
                for n, blk in enumerate(self.net.enc):
                    h = blk(h)
                    m = h[0]
                    act = m.abs().mean(dim=(1, 2))
                    top = act.argsort(descending=True)[:4].tolist()
                    ims = []
                    for ch in top:
                        a = m[ch].numpy()
                        a = (a - a.min()) / (np.ptp(a) + 1e-6) * 255
                        a = cv2.resize(a.astype(np.uint8), (256, max(12, int(256 * a.shape[0] / a.shape[1]))),
                                       interpolation=cv2.INTER_NEAREST)
                        ims.append(_png(a))
                    maps.append({"name": f"conv {n + 1}", "shape": list(m.shape), "maps": ims})
                hw = h.mean(dim=2)
                seq = self.net.seq(hw)
                lg = self.net.heat(seq)
                heat = torch.softmax(lg[0], dim=1).numpy()
                width = seq[0].abs().mean(0).numpy()
            o = c["preds"][j]
            lb = r["lab"].get(k, {})
            lab = {"bar_l": lb.get("bar_l"), "bar_r": lb.get("bar_r"), "fish": lb.get("fish"),
                   "src": lb.get("src"), "status": lb.get("status")} if lb.get("status") in ("auto", "manual") else None
            # fish x over the last ~3 s: prediction vs label
            j0 = max(0, j - 3 * self.FPS)
            hist = []
            for jj in range(j0, j + 1):
                p = c["preds"][jj]
                l2 = r["lab"].get(r["keys"][jj], {})
                hist.append([round(p[2], 4) if p and p[3] > 0.5 else None,
                             round(l2["fish"], 4) if l2.get("status") in ("auto", "manual") and l2.get("fish") is not None else None])
            # filmstrip: one thumbnail per ~0.4 s, last 8
            if not self.shown or j - self.shown[-1]["j"] >= 12:
                th = cv2.resize(img, (232, max(20, int(232 * img.shape[0] / img.shape[1]))), interpolation=cv2.INTER_AREA)
                W = th.shape[1]
                cv2.rectangle(th, (int(o[0] * W), 1), (int(o[1] * W), th.shape[0] - 2), (214, 227, 126), 1)
                if o[3] > 0.5:
                    cv2.line(th, (int(o[2] * W), 0), (int(o[2] * W), th.shape[0]), (69, 122, 255), 2)
                ok = None
                if lab and lab["fish"] is not None:
                    ok = bool(max(abs(o[0] - lab["bar_l"]), abs(o[1] - lab["bar_r"])) < 0.02 and abs(o[2] - lab["fish"]) < 0.02)
                self.shown.append({"j": j, "img": _jpg(th), "ok": ok, "conf": round(o[4], 2), "score": frame_score(o, lab)})
                self.shown = self.shown[-8:]
            out = {"rod": r["rod"].replace("_", " "), "frame": _jpg(img), "off_centre": round(r["off"], 3),
                   "pos": [j, len(r["keys"])],
                   "pred": {"bar_l": o[0], "bar_r": o[1], "fish": o[2], "fish_vis": o[3], "conf": o[4]},
                   "label": lab, "score": frame_score(o, lab), "blocks": maps, "width_profile": [round(float(v), 3) for v in width[::2]],
                   "heat": [[round(float(v), 4) for v in row] for row in heat],
                   "fish_hist": hist, "film": [{"img": f["img"], "ok": f["ok"], "conf": f["conf"], "score": f.get("score")} for f in self.shown]}
            self.cache = (time.time(), out)
            return out


def _png(a):
    import cv2
    return base64.b64encode(cv2.imencode(".png", a)[1].tobytes()).decode()


def _jpg(a):
    import cv2
    return base64.b64encode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()).decode()


def frame_score(o, lab, tol: float = 0.02):
    """+1 when bar edges and fish are all within tolerance; otherwise minus the error in
    tolerances (fish counts double, as in training)."""
    if not lab or lab.get("bar_l") is None:
        return None
    e = max(abs(o[0] - lab["bar_l"]), abs(o[1] - lab["bar_r"]))
    if lab.get("fish") is not None:
        e = max(e, 2 * abs(o[2] - lab["fish"]))
    return 1.0 if e <= tol else -round(e / tol, 1)


def hard_frames() -> dict:
    d = ROOT / "data" / "ai"
    try:
        meta = json.loads((d / "hard_frames.json").read_text())
        meta["png"] = base64.b64encode((d / "hard_frames.png").read_bytes()).decode()
        return meta
    except Exception:
        return {}


def loop_status() -> dict:
    rl = ROOT / "data" / "rl"
    try:
        st = json.loads((rl / "autoloop_status.json").read_text())
    except Exception:
        st = {}
    try:
        st["fullblast_req"] = json.loads((rl / "fullblast.json").read_text())
    except Exception:
        st["fullblast_req"] = {"on": False}
    p = rl / "overseer.md"
    st["notes"] = p.read_text(encoding="utf-8")[-4000:] if p.exists() else ""
    # best vision validation so far (for the blackout line), cached 60 s
    if time.time() - _BEST[0] < 60:
        st["best_val"] = _BEST[1]
        return st
    best = None
    for lf in (ROOT / "runs").glob("*/log.jsonl"):
        try:
            for line in open(lf, encoding="utf-8"):
                if '"event": "done"' in line:
                    v = json.loads(line)["val"]["within"]
                    best = v if best is None or v > best else best
        except Exception:
            pass
    st["best_val"] = best
    _BEST[:] = [time.time(), best]
    return st


_BEST = [0.0, None]


def make_handler(run_dir: Path | None, vision: Vision):
    from .labweb import Lab
    lab = Lab()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _local(self, post=False):
            """Labelling writes files: only this machine, only this page (no cross-site posts)."""
            if self.client_address[0] not in ("127.0.0.1", "::1"):
                return False
            host = self.headers.get("Host", "")
            if not host.split(":")[0] in ("127.0.0.1", "localhost"):
                return False
            org = self.headers.get("Origin")
            if post and org and org != f"http://{host}":
                return False
            return True

        def _lab_get(self, path, q):
            from urllib.parse import parse_qs
            a = {k: v[0] for k, v in parse_qs(q).items()}
            if not self._local():
                return self._send(403)
            try:
                if path == "/lab/rods":
                    return self._send(200, json.dumps(lab.rods()).encode())
                if path == "/lab/frames":
                    return self._send(200, json.dumps(lab.frames(a.get("rod", "Flimsy_Rod"), a.get("set", "val"))).encode())
                if path == "/lab/frame":
                    return self._send(200, json.dumps(lab.frame(a["rod"], a["clip"], a["i"])).encode())
                if path == "/lab/img":
                    b = lab.img(a["rod"], a["clip"], a["i"])
                    return self._send(200, b, "image/jpeg", cache=True) if b else self._send(404)
            except (KeyError, ValueError) as e:
                return self._send(400, json.dumps({"error": str(e)}).encode())
            return self._send(404)

        def _lab_post(self, n0):
            if not self._local(post=True):
                return self._send(403)
            try:
                req = json.loads(self.rfile.read(n0) or b"{}")
                if self.path == "/lab/save":
                    return self._send(200, json.dumps(lab.save(req)).encode())
                if self.path == "/lab/undo":
                    return self._send(200, json.dumps(lab.undo(req)).encode())
                if self.path == "/lab/rescore":
                    return self._send(200, json.dumps(lab.rescore()).encode())
            except (KeyError, ValueError, TypeError) as e:
                return self._send(400, json.dumps({"error": str(e)}).encode())
            return self._send(404)

        def _send(self, code, body=b"", ctype="application/json", cache=False):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=86400" if cache else "no-store")
            self.end_headers()
            if body:
                self.wfile.write(body)

        def run(self):
            return run_dir or latest_run()

        def do_GET(self):
            path, _, q = self.path.partition("?")
            if path in ("/", "/index.html"):
                return self._send(200, (WEB / "index.html").read_bytes(), TYPES[".html"])
            if path.startswith("/fonts/"):
                f = FONTS / Path(path).name
                if f.exists():
                    return self._send(200, f.read_bytes(), TYPES[".woff2"], cache=True)
                return self._send(404)
            if path == "/state":
                r = self.run()
                if not r or not (r / "state.json").exists():
                    return self._send(204)
                st = (r / "state.json").stat()
                tag = f"{st.st_mtime_ns}"
                have = dict(p.split("=", 1) for p in q.split("&") if "=" in p).get("v")
                if have == tag:
                    return self._send(204)
                body = (r / "state.json").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Version", tag)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            if path.startswith("/lab/"):
                return self._lab_get(path, q)
            if path == "/hard":
                return self._send(200, json.dumps(hard_frames()).encode())
            if path == "/status":
                return self._send(200, json.dumps(loop_status()).encode())
            if path == "/vision":
                try:
                    return self._send(200, json.dumps(vision.get()).encode())
                except Exception as e:
                    return self._send(500, json.dumps({"error": str(e)}).encode())
            self._send(404)

        def do_POST(self):
            n0 = int(self.headers.get("Content-Length", 0) or 0)
            if self.path.startswith("/lab/"):
                return self._lab_post(n0)
            if self.path in ("/fullblast", "/mode", "/displayoff"):
                try:
                    req = json.loads(self.rfile.read(n0) or b"{}")
                except Exception:
                    return self._send(400)
                rl = ROOT / "data" / "rl"
                if self.path == "/fullblast":
                    on = bool(req.get("on"))
                    (rl / "fullblast.json").write_text(json.dumps({"on": on, "by": "dashboard",
                                                                   "time": time.strftime("%H:%M:%S")}))
                    with open(rl / "overseer.md", "a", encoding="utf-8") as f:
                        f.write(f"### {time.strftime('%H:%M')} · Full blast {'ON' if on else 'OFF'} (dashboard)\n"
                                f"{'CPU cap off, Normal priority, all cores for new runs.' if on else 'Back to below-normal priority and the CPU cap.'}\n\n")
                    return self._send(200, b"{}")
                if self.path == "/mode":
                    (rl / "display_mode.json").write_text(json.dumps({"mode": str(req.get("mode", "day"))}))
                    return self._send(200, b"{}")
                # monitor off through Windows (training keeps running; moving the mouse wakes it)
                import ctypes
                ctypes.windll.user32.PostMessageW(0xFFFF, 0x0112, 0xF170, 2)
                return self._send(200, b"{}")
            if self.path == "/stopall":
                (ROOT / "data" / "rl").mkdir(parents=True, exist_ok=True)
                (ROOT / "data" / "rl" / "STOP_ALL").write_text(time.strftime("%Y-%m-%d %H:%M:%S dashboard"))
                return self._send(200, b'{"stopping": true}')
            if self.path != "/control":
                return self._send(404)
            try:
                req = json.loads(self.rfile.read(n0) or b"{}")
            except Exception:
                return self._send(400)
            r = self.run()
            if not r:
                return self._send(409)
            p = r / "control.json"
            try:
                ctl = json.loads(p.read_text())
            except Exception:
                ctl = {}
            for k in ("pause", "snapshot"):
                if k in req:
                    ctl[k] = bool(req[k])
            tmp = p.with_suffix(".tmp2")
            tmp.write_text(json.dumps(ctl))
            os.replace(tmp, p)
            self._send(200, json.dumps(ctl).encode())
    return H


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    run = RUNS / a.run if a.run else None
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(run, Vision()))
    (ROOT / "data" / "rl").mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "rl" / "dashboard.pid").write_text(str(os.getpid()))
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(url, flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
