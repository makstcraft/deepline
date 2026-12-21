"""Endless training loop: vision run, then RL run, forever, until stopped.

    python -m deepline.ai.autoloop            start (run it in the background)
    python -m deepline.ai.autoloop stop       stop training AND the dashboard (one command)

Each cycle:
  1. Pick up new hand labels: rods with hand labels join training, per-rod
     validation reels are chosen from hand-labelled reels (1 per rod, 2 if the
     rod has 5+), hold-out rods stay out.
  2. Vision run (train.py, <=45 min, early stopping, best checkpoint by
     validation), warm-started from the last best. One synthetic level is
     regenerated with a new seed each run: an endless, fresh synthetic feed at
     the same disk use. The app's model (models/reelnet.onnx) is NOT replaced
     automatically: each run's ONNX goes to models/candidates/ (gitignored).
  3. RL: refit the simulator from all labels (new real fish paths), then a PPO
     run (<=45 min) warm-started from the last best policy, then the same
     evaluation for RL / tuned predictive / naive. The app default stays
     Predictive; RL candidates go to data/rl/runs/<run>/.

Safety: every training process runs at below-normal priority inside a Windows
job object hard-capped at 70 % CPU (killed with the job if this loop dies).
The loop stops if data/ goes over 15 GB, on data/rl/STOP_ALL (dashboard
"Stop all training" button, or `autoloop stop`). No game input anywhere.
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RL = DATA / "rl"
STOP = RL / "STOP_ALL"
STATUS = RL / "autoloop_status.json"
PID = RL / "autoloop.pid"
LOG = RL / "autoloop.log"
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
DISK_LIMIT = 15 * 1024 ** 3
CPU_CAP = 70
SKIP = {"Cerebra", "Onirifalx", "Polaris_Serenade", "Elder_Mossripper", "Maelstrom", "Luminescent_Oath"}
BELOW_NORMAL = 0x00004000


# ---------------------------------------------------------------- Windows job object: CPU cap
class _CpuRate(ctypes.Structure):
    _fields_ = [("ControlFlags", wintypes.DWORD), ("CpuRate", wintypes.DWORD)]


class _Basic(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD)]


class _IoCounters(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in ("r", "w", "o", "rb", "wb", "ob")]


class _Ext(ctypes.Structure):
    _fields_ = [("Basic", _Basic), ("Io", _IoCounters), ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


def make_job():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    job = k32.CreateJobObjectW(None, None)
    ext = _Ext()
    ext.Basic.LimitFlags = 0x2000 | 0x20   # KILL_ON_JOB_CLOSE | PRIORITY_CLASS
    ext.Basic.PriorityClass = BELOW_NORMAL
    k32.SetInformationJobObject(job, 9, ctypes.byref(ext), ctypes.sizeof(ext))
    rate = _CpuRate(0x1 | 0x4, CPU_CAP * 100)   # ENABLE | HARD_CAP, units of 1/100 %
    ok = k32.SetInformationJobObject(job, 15, ctypes.byref(rate), ctypes.sizeof(rate))
    return k32, job, bool(ok)


def run_capped(k32, job, args, log_path, check):
    """Start a child at below-normal priority inside the job; poll check() every 5 s."""
    with open(log_path, "a", encoding="utf-8") as lf:
        p = subprocess.Popen(args, cwd=str(ROOT), stdout=lf, stderr=subprocess.STDOUT,
                             creationflags=BELOW_NORMAL | 0x08000000)   # + CREATE_NO_WINDOW
        h = k32.OpenProcess(0x1F0FFF, False, p.pid)
        k32.AssignProcessToJobObject(job, h)
        k32.CloseHandle(h)
        while p.poll() is None:
            why = check()
            if why:
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
                p.wait()
                return why
            time.sleep(5)
    return p.returncode


# ---------------------------------------------------------------- full blast governor
FB = RL / "fullblast.json"           # {"on": bool, "by": "...", "time": "..."} written by the dashboard
MODE = RL / "display_mode.json"      # {"mode": "day|night|blackout"} written by the dashboard
NOTES = RL / "overseer.md"           # loop-level overseer notes (shown on the dashboard)
NORMAL = 0x00000020


EVENTS = RL / "events.jsonl"         # one line per event the overseer reviews (new best, crash, plateau ...)
STATS = RL / "loop_stats.log"        # routine per-run stats (no review, no message)
PLATEAU_RUNS, PLATEAU_GAIN = 3, 0.005
LABEL_POLL = 600                     # s between label-file checks while waiting


def event(kind, **k):
    """Something the overseer should look at. Also a short note on the dashboard."""
    k = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind, **k}
    with open(EVENTS, "a", encoding="utf-8") as f:
        f.write(json.dumps(k) + "\n")
    note(kind, ", ".join(f"{a}={b}" for a, b in k.items() if a not in ("time", "kind")))


def stat(**k):
    with open(STATS, "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **k}) + "\n")


def label_stamp():
    """Cheap fingerprint of every labels file (size + mtime only, nothing is read)."""
    out = []
    for p in sorted((DATA / "ai" / "real").glob("*/labels.jsonl")):
        try:
            st = p.stat()
            out.append((p.parent.name, st.st_size, int(st.st_mtime)))
        except OSError:
            pass
    return out


def manual_count():
    n = 0
    for p in (DATA / "ai" / "real").glob("*/labels.jsonl"):
        try:
            n += sum(1 for ln in open(p, encoding="utf-8") if '"manual"' in ln)
        except OSError:
            pass
    return n


def ck_val(path):
    try:
        import torch
        return float(torch.load(path, map_location="cpu", weights_only=False)["val"]["within"])
    except Exception:
        return None


def hand_val(onnx):
    """Current validation score (hand-labelled val frames) of a candidate ONNX: the plateau baseline
    must be measured the same way as new runs, which validate on hand labels only."""
    try:
        import numpy as np
        from . import train
        from .evaluate import OnnxReel
        sp = ds_split()
        X, Y, meta = train.real_set(list(sp.get("val_reels", {})), part="val")
        man = np.array([m[3] == "manual" for m in meta], bool)
        if man.any():
            X, Y = X[man], Y[man]
        m = OnnxReel(onnx)
        return float(train.score(np.stack([m(x) for x in X]), Y)["within"])
    except Exception as e:
        note("hand_val failed", str(e))
        return None


def ds_split():
    from . import dataset as ds
    return ds.split()


def pin(*names):
    """Never prune these (data/rl/keep.json)."""
    f = RL / "keep.json"
    try:
        d = json.loads(f.read_text())
    except Exception:
        d = {"keep": []}
    d["keep"] = sorted(set(d.get("keep", [])) | set(names))
    f.write_text(json.dumps(d, indent=1))


def prune_checkpoints(best_path):
    """Keep the app model's B2, the best and the latest loop checkpoint; drop the rest."""
    loops = sorted((ROOT / "checkpoints").glob("best_loop*.pt"))
    keep = {best_path, loops[-1] if loops else None}
    try:   # pinned by the user (data/rl/keep.json): never deleted
        pinned = set(json.loads((RL / "keep.json").read_text()).get("keep", []))
    except Exception:
        pinned = set()
    for p in loops:
        onx = ROOT / "models" / "candidates" / f"reelnet_{p.stem[5:]}.onnx"
        if p in keep or p.stem in pinned:
            continue
        p.unlink(missing_ok=True)
        if onx.stem not in pinned:
            onx.unlink(missing_ok=True)


def wait_for_labels(cycle):
    """Plateau: training is paused until new hand labels appear (or stop is pressed)."""
    stamp, n0 = label_stamp(), manual_count()
    status(phase="waiting for new labels", cycle=cycle,
           note=f"plateau: {PLATEAU_RUNS} runs without +{PLATEAU_GAIN * 100:.1f} pt; checking labels every 10 min")
    while True:
        for _ in range(LABEL_POLL // 5):
            if STOP.exists():
                return "stop requested"
            time.sleep(5)
        now = label_stamp()
        if now != stamp:
            stamp = now
            n = manual_count()
            if n > n0:
                event("new labels", manual_before=n0, manual_now=n)
                return None
        status(phase="waiting for new labels", cycle=cycle,
               note=f"plateau; last label check {time.strftime('%H:%M')}, manual labels {n0}")


def note(head, body=""):
    with open(NOTES, "a", encoding="utf-8") as f:
        f.write(f"### {time.strftime('%H:%M')} · {head}\n{body}\n\n")


def free_ram_gb():
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64), ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64)]
    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 1024 ** 3


def roblox_running():
    """Process list only (read-only): is the Roblox player running?"""
    out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq RobloxPlayerBeta.exe", "/NH"],
                         capture_output=True, text=True, creationflags=0x08000000).stdout
    return "RobloxPlayerBeta.exe" in out


def overnight():
    h = time.localtime().tm_hour
    try:
        night = json.loads(MODE.read_text()).get("mode") in ("night", "blackout")
    except Exception:
        night = False
    return night or h >= 23 or h < 8


class Governor:
    """Applies Full blast ON/OFF to the job (cap + priority) live; next runs also get more threads."""
    def __init__(self, k32, job):
        self.k32, self.job = k32, job
        self.on = None
        self.cap = None
        self.last_rate = (time.time(), 0)
        self.rate = None

    def want(self):
        try:
            return bool(json.loads(FB.read_text()).get("on"))
        except Exception:
            return False

    def set_off(self, why):
        FB.write_text(json.dumps({"on": False, "by": why, "time": time.strftime("%H:%M:%S")}))
        note("Full blast OFF (automatic)", why)

    def apply(self):
        on = self.want()
        if on:
            why = None
            if _last_du[1] > DISK_LIMIT:
                why = "data/ over 15 GB"
            elif free_ram_gb() < 2:
                why = f"free RAM {free_ram_gb():.1f} GB < 2 GB"
            elif roblox_running():
                why = "Roblox started"
            if why:
                self.set_off(why)
                if "Roblox" not in why:
                    event("resource limit", detail=why)
                on = False
        cap = 100 if on else (90 if overnight() else CPU_CAP)
        if on != self.on or cap != self.cap:
            ext = _Ext()
            ext.Basic.LimitFlags = 0x2000 | 0x20
            ext.Basic.PriorityClass = NORMAL if on else BELOW_NORMAL
            self.k32.SetInformationJobObject(self.job, 9, ctypes.byref(ext), ctypes.sizeof(ext))
            rate = _CpuRate(0, 0) if on else _CpuRate(0x1 | 0x4, cap * 100)
            self.k32.SetInformationJobObject(self.job, 15, ctypes.byref(rate), ctypes.sizeof(rate))
            if self.on is not None and on != self.on and on:
                note("Full blast ON", "CPU cap removed, Normal priority; new runs use all cores")
            elif self.on is not None and on != self.on:
                try:
                    by = json.loads(FB.read_text()).get("by", "")
                except Exception:
                    by = ""
                if by == "dashboard":
                    note("Full blast OFF", f"back to below-normal priority, {cap}% CPU cap")
            self.on, self.cap = on, cap
        return on


GOV: list = []
RL_ENABLED = False


def gpu_stats():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=5, creationflags=0x08000000).stdout.strip().split(",")
        return {"gpu_util": int(out[0]), "vram_used_gb": round(int(out[1]) / 1024, 2),
                "vram_total_gb": round(int(out[2]) / 1024, 2)}
    except Exception:
        return {}


def samples_per_min():
    """Training throughput of the current run: RL env steps/min or vision samples/min."""
    try:
        st = json.loads(STATUS.read_text())
    except Exception:
        return None
    run, ph = st.get("run"), st.get("phase", "")
    try:
        if ph.startswith("RL") and run:
            m = [json.loads(l) for l in open(RL / "runs" / run / "metrics.jsonl")][-12:]
            if len(m) >= 2 and m[-1]["min"] > m[0]["min"]:
                return round((m[-1]["steps"] - m[0]["steps"]) / (m[-1]["min"] - m[0]["min"])), "env steps/min"
        if ph.startswith("vision") and run:
            logs = sorted((ROOT / "runs").glob(f"*_{run}/log.jsonl"))
            ep = [json.loads(l) for l in open(logs[-1]) if '"event": "epoch"' in l]
            if ep and "perf" in ep[-1]:
                return ep[-1]["perf"]["imgs_per_min"], "images/min", ep[-1]["perf"]
    except Exception:
        pass
    return None


# ---------------------------------------------------------------- helpers
def du(path: Path) -> int:
    n = 0
    for dp, _, fs in os.walk(path):
        for f in fs:
            try:
                n += os.path.getsize(os.path.join(dp, f))
            except OSError:
                pass
    return n


_last_du = [0.0, 0]


MIN_FREE_GB = 10.0
_last_free = [0.0, None]


def low_drive():
    """A fixed drive with less than MIN_FREE_GB free (checked every 60 s)."""
    import shutil
    import string
    if time.time() - _last_free[0] < 60:
        return _last_free[1]
    _last_free[0], _last_free[1] = time.time(), None
    for d in string.ascii_uppercase:
        try:
            u = shutil.disk_usage(f"{d}:\\")
        except OSError:
            continue
        if u.total > 20 * 1024 ** 3 and u.free < MIN_FREE_GB * 1024 ** 3:
            _last_free[1] = f"low disk: {d}: {u.free / 1024 ** 3:.1f} GB free (< {MIN_FREE_GB:.0f} GB)"
            break
    return _last_free[1]


def wait_for_space(cycle, why):
    event("disk low, paused", detail=why)
    while True:
        status(phase="paused: low disk", cycle=cycle, note=why + "; resumes at 12 GB free")
        for _ in range(12):
            if STOP.exists():
                return "stop requested"
            time.sleep(5)
        _last_free[0] = 0
        MIN = MIN_FREE_GB
        try:
            globals()["MIN_FREE_GB"] = 12.0
            w = low_drive()
        finally:
            globals()["MIN_FREE_GB"] = MIN
        if not w:
            event("disk ok, resumed")
            return None


def check():
    if STOP.exists():
        return "stop requested"
    ld = low_drive()
    if ld:
        return ld
    if time.time() - _last_du[0] > 60:
        _last_du[0], _last_du[1] = time.time(), du(DATA)
    if GOV:
        on = GOV[0].apply()
        try:
            st = json.loads(STATUS.read_text())
            r = samples_per_min()
            st.update(fullblast=on, cpu_cap=f"{GOV[0].cap}%" if not on else "none",
                      priority="Normal" if on else "BelowNormal", rate=r[0] if r else None,
                      rate_unit=r[1] if r else None, disk_gb=round(_last_du[1] / 1024 ** 3, 2),
                      perf=r[2] if r and len(r) > 2 else None, ram_free_gb=round(free_ram_gb(), 1),
                      **gpu_stats())
            STATUS.write_text(json.dumps(st))
        except Exception:
            pass
    if _last_du[1] > DISK_LIMIT:
        return f"data/ over 15 GB ({_last_du[1] / 1024 ** 3:.1f} GB)"
    return None


def status(**k):
    if GOV and GOV[0].on is not None:
        k.setdefault("fullblast", GOV[0].on)
        k.setdefault("cpu_cap", "none" if GOV[0].on else f"{GOV[0].cap}%")
        k.setdefault("priority", "Normal" if GOV[0].on else "BelowNormal")
    k["time"] = time.strftime("%H:%M:%S")
    k["disk_gb"] = round(_last_du[1] / 1024 ** 3, 2)
    RL.mkdir(parents=True, exist_ok=True)
    STATUS.write_text(json.dumps(k))
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(k) + "\n")


def prepare_split() -> dict:
    """Pick up hand labels: training rods + per-rod validation reels."""
    from . import dataset as ds
    sp = ds.split()
    hold = set(sp.get("holdout", []))
    train, val = [], {}
    for rod in ds.rods():
        if rod in hold or rod in SKIP:
            continue
        lab = ds.load_labels(rod)
        if not lab:
            continue
        rid = ds.reel_ids(lab)
        man = sorted({rid[k] for k, r in lab.items() if r.get("src") == "manual" and r.get("status") == "manual"})
        auto_ok = rod not in sp.get("no_bar_labels", [])
        if not man and not auto_ok:
            continue          # nothing trustworthy yet (only no-reel frames would train)
        train.append(rod)
        if sp.get("val_reels", {}).get(rod):
            val[rod] = sp["val_reels"][rod]   # validation reels never move: hand labels there stay test-only
        elif len(man) >= 2:
            val[rod] = man[-2:] if len(man) >= 5 else man[-1:]
    sp["train"] = sorted(train)
    sp["val_reels"] = val
    sp["note"] = ("auto-updated by autoloop: training = rods with trusted labels (hand labels, or auto labels "
                  "where those are known good); validation = 1-2 hand-labelled reels per rod; hold-outs untouched")
    json.dump(sp, open(ds.SPLIT, "w"), indent=1)
    return sp


def main(argv=None) -> int:
    a = argv or sys.argv[1:]
    if a and a[0] == "stop":
        RL.mkdir(parents=True, exist_ok=True)
        STOP.write_text(time.strftime("%Y-%m-%d %H:%M:%S manual"))
        for pf in (PID, RL / "dashboard.pid"):
            if pf.exists():
                subprocess.run(["taskkill", "/PID", pf.read_text().strip(), "/T", "/F"], capture_output=True)
                pf.unlink(missing_ok=True)
        print("stopped training loop and dashboard")
        return 0
    STOP.unlink(missing_ok=True)
    PID.write_text(str(os.getpid()))
    k32, job, capped = make_job()
    GOV.append(Governor(k32, job))
    # this loop itself also runs below normal
    k32.SetPriorityClass(k32.GetCurrentProcess(), BELOW_NORMAL)
    cycle = int(json.loads(STATUS.read_text()).get("cycle", 0)) if STATUS.exists() else 0
    loops = sorted((ROOT / "checkpoints").glob("best_loop*.pt"))
    vis_init = loops[-1] if loops else ROOT / "checkpoints" / "best_B2.pt"
    rl_init = RL / "runs" / "rl1" / "best.pt"
    (ROOT / "models" / "candidates").mkdir(parents=True, exist_ok=True)
    status(phase="starting", cycle=cycle, cpu_cap=f"{CPU_CAP}%" if capped else "cap failed")
    prepare_split()
    cands = ROOT / "models" / "candidates"
    scored = [(v, p) for p in loops if (cands / f"reelnet_{p.stem[5:]}.onnx").exists()
              and (v := hand_val(cands / f"reelnet_{p.stem[5:]}.onnx")) is not None]
    stat(run="baseline", scored={p.stem: round(v, 4) for v, p in scored})
    best_val, best_ck = max(scored) if scored else (0.0, None)
    no_gain = 0
    while True:
        cycle += 1
        why = check()
        if why and why.startswith("low disk"):
            w = wait_for_space(cycle, why)
            if w:
                status(phase="stopped", cycle=cycle, note=w, stopped=True)
                break
            why = None
        if why:
            status(phase="stopped", cycle=cycle, note=why, stopped=True)
            break
        # ---- vision
        sp = prepare_split()
        tag = f"loop{cycle:03d}"
        status(phase="vision training", run=tag, cycle=cycle,
               note=f"train {len(sp['train'])} rods, val {sum(len(v) for v in sp['val_reels'].values())} reels")
        args = [PY, "-u", "-m", "deepline.ai.train", "--tag", tag, "--minutes", "45", "--aug", "1.6",
                "--real-max", "0.55", "--plateau-min", "0.85",
                "--threads", "4", "--workers", "4" if GOV[0].want() else "3",
                "--device", "auto", "--val-every", "150",
                "--fresh-level", str((cycle - 1) % 5 + 1), "--fresh-seed", str(cycle)]
        if vis_init.exists():
            args += ["--init", str(vis_init)]
        r = run_capped(k32, job, args, RL / f"vision_{tag}.out", check)
        if isinstance(r, str) and r.startswith("low disk"):
            w = wait_for_space(cycle, r)
            if w:
                status(phase="stopped", cycle=cycle, note=w, stopped=True)
                break
            cycle -= 1     # redo this run
            continue
        if isinstance(r, str):
            if r.startswith("data/"):
                event("disk limit", detail=r)
            status(phase="stopped", cycle=cycle, note=r, stopped=True)
            break
        if r:
            event("crash", run=tag, exit_code=r, log=f"data/rl/vision_{tag}.out")
        v = ck_val(ROOT / "checkpoints" / f"best_{tag}.pt")
        stat(run=tag, val=v, best=best_val, no_gain=no_gain, exit=r)
        if v is not None and v >= best_val + PLATEAU_GAIN:
            event("new best", run=tag, val=round(v, 4), previous=round(best_val, 4))
            pin(f"best_{tag}", f"reelnet_{tag}")
            best_val, best_ck, no_gain = v, ROOT / "checkpoints" / f"best_{tag}.pt", 0
        else:
            no_gain += 1
        ck = ROOT / "checkpoints" / f"best_{tag}.pt"
        onx = ROOT / "models" / f"reelnet_{tag}.onnx"
        if ck.exists():
            vis_init = ck
        if onx.exists():
            onx.replace(ROOT / "models" / "candidates" / onx.name)
        if best_ck is not None:
            vis_init = best_ck if no_gain >= PLATEAU_RUNS else vis_init
            prune_checkpoints(best_ck)
        if no_gain >= PLATEAU_RUNS:
            event("plateau stop", runs=no_gain, best=round(best_val, 4), best_run=best_ck.stem if best_ck else None)
            w = wait_for_labels(cycle)
            if w:
                status(phase="stopped", cycle=cycle, note=w, stopped=True)
                break
            no_gain = 0
        if not RL_ENABLED:
            continue   # RL paused: it ties the tuned controller on real fish (vision only for now)
        # ---- RL
        status(phase="refitting simulator", cycle=cycle)
        r = run_capped(k32, job, [PY, "-u", "-m", "deepline.ai.rlsim", "fit"], RL / f"fit_{tag}.out", check)
        if isinstance(r, str):
            status(phase="stopped", cycle=cycle, note=r, stopped=True)
            break
        status(phase="RL training", run=tag, cycle=cycle)
        fb = GOV[0].want()
        args = [PY, "-u", "-m", "deepline.ai.rltrain", "--minutes", "45", "--run", tag,
                "--threads", "6" if fb else "3", "--envs", "128" if fb else "64"]
        if rl_init.exists():
            args += ["--ckpt", str(rl_init)]
        r = run_capped(k32, job, args, RL / f"rl_{tag}.out", check)
        if isinstance(r, str):
            status(phase="stopped", cycle=cycle, note=r, stopped=True)
            break
        best = RL / "runs" / tag / "best.pt"
        if best.exists():
            rl_init = best
            status(phase="RL evaluation", run=tag, cycle=cycle)
            run_capped(k32, job, [PY, "-u", "-m", "deepline.ai.rltrain", "eval", "--ckpt", str(best)],
                       RL / f"eval_{tag}.out", check)
    PID.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
