"""Unattended timed test: `python -m deepline --autotest 3`.

Starts the engine by itself (no F6), fishes for N minutes, stops, writes a report to
%APPDATA%/Deepline/debug/autotest_<time>.json/.md and closes the app. F8 still kills it.
Safety settings for the run (not saved): watchdog on with focus check (pause/resume),
watchdog retries once and stops on the 2nd fire, debug log on.
"""
from __future__ import annotations

import json

import numpy as np
import logging
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)


def _events(path: Path, t0: float) -> list[dict]:
    """Events since t0 from live.jsonl AND its rotated predecessor live.1.jsonl (the log rolls
    over at 20 MB, which can happen mid-test)."""
    out = []
    for p in (path.with_name(path.stem + ".1" + path.suffix), path):
        out.extend(_events_one(p, t0))
    out.sort(key=lambda r: r.get("t", 0))
    return out


def _events_one(path: Path, t0: float) -> list[dict]:
    out = []
    try:
        with open(path, encoding="utf-8") as f:
            for ln in f:
                try:
                    r = json.loads(ln)
                except Exception:
                    continue
                if r.get("t", 0) >= t0:
                    out.append(r)
    except FileNotFoundError:
        pass
    return out


def _reels(ev: list[dict]) -> list[dict]:
    """Split the event stream into reels: reel_start .. next catch/lost."""
    out, cur = [], None
    for r in ev:
        k = r.get("kind")
        if k == "reel_start":
            cur = {"t0": r["t"], "frames": 0, "methods": {}, "lat": [], "timeout": None, "relocate": 0}
        elif cur is None:
            continue
        elif k == "reel":
            cur["frames"] += 1
            m = r.get("method") or "?"
            cur["methods"][m] = cur["methods"].get(m, 0) + 1
            if r.get("lat_ms") is not None:
                cur["lat"].append(r["lat_ms"])
        elif k == "reel_timeout":
            cur["timeout"] = r.get("why")
        elif k == "relocate":
            cur["relocate"] += 1
        elif k == "reel_conf":
            cur["conf_median"] = r.get("median")
        elif k == "bar_dynamics":
            cur["dynamics"] = {x: r.get(x) for x in ("acc_hold", "acc_release", "drag", "vmax")}
        elif k in ("catch", "lost"):
            cur["result"] = "catch" if k == "catch" else "loss"
            cur["reason"] = r.get("name") if k == "catch" else r.get("reason", "unknown")
            cur["secs"] = round(r["t"] - cur["t0"], 1)
            out.append(cur)
            cur = None
    return out


def report(app, t0: float, minutes: float, model: str | None) -> dict:
    from .paths import app_dir
    e = app.engine
    ev = _events(app_dir() / "debug" / "live.jsonl", t0)
    reels = _reels(ev)
    stops = [r.get("reason") for r in ev if r.get("kind") == "safety_stop"]
    pauses = [r.get("reason") for r in ev if r.get("kind") == "pause"]
    mism = [r.get("msg") for r in ev if r.get("kind") == "rod_mismatch"]
    lat = [x for rl in reels for x in rl["lat"]]
    methods: dict = {}
    for rl in reels:
        for m, n in rl["methods"].items():
            methods[m] = methods.get(m, 0) + n
    nfr = sum(methods.values()) or 1
    # distance of the fish from the bar's middle, in half-widths (0 = centred, 1 = on an edge)
    cdist = [abs(r["fish"] - (r["bar_l"] + r["bar_r"]) / 2) / max(1e-3, (r["bar_r"] - r["bar_l"]) / 2)
             for r in ev if r.get("kind") == "reel" and r.get("fish") is not None
             and r.get("bar_l") is not None and r.get("bar_r") is not None and r["bar_r"] > r["bar_l"]]
    pct = lambda a, q: round(float(np.percentile(a, q)), 1) if a else None  # noqa: E731
    rep = {"started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)), "minutes": minutes,
           "ran_s": round(time.time() - t0, 1), "model": model,
           "controller": app.cfg.get("reel.controller", "nudge"),
           "reels": len(reels), "catches": sum(r["result"] == "catch" for r in reels),
           "losses": sum(r["result"] == "loss" for r in reels),
           "valid_crop_pct": round(100 * e.crop_valid / e.crop_frames, 1) if e.crop_frames else None,
           "crop_frames": e.crop_frames,
           "reel_target": app.cfg.get("reel.target", "inside"),
           "centre_dist_median": round(float(np.median(cdist)), 3) if cdist else None,   # mean is wrecked by misreads
           "centre_near_pct": round(100 * float(np.mean(np.array(cdist) <= 0.5)), 1) if cdist else None,
           "latency_ms": {"p50": pct(lat, 50), "p95": pct(lat, 95), "max": round(max(lat), 1) if lat else None},
           "source_won_pct": {m: round(100 * n / nfr, 1) for m, n in sorted(methods.items(), key=lambda z: -z[1])},
           "per_reel": [{k: v for k, v in r.items() if k not in ("lat", "methods", "t0")} for r in reels],
           "rod_mismatch": mism, "safety_stops": stops, "pauses": pauses,
           "end_message": e.message, "killed": e.killed}
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(t0))
    d = app_dir() / "debug"
    (d / f"autotest_{stamp}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    L = [f"# Autotest {rep['started']} ({minutes} min)", "",
         f"- model **{model}**, controller **{rep['controller']}**",
         f"- reels **{rep['reels']}**: catches **{rep['catches']}**, losses **{rep['losses']}**",
         f"- valid reel crop: {rep['valid_crop_pct']} % of {rep['crop_frames']} frames",
         f"- median distance from bar centre: {rep['centre_dist_median']} half-widths; within half of centre: {rep['centre_near_pct']} % (controller {rep['controller']})",
         f"- frame -> input latency: p50 {rep['latency_ms']['p50']} ms, p95 {rep['latency_ms']['p95']} ms, max {rep['latency_ms']['max']} ms",
         f"- source that won each frame: {rep['source_won_pct'] or 'none'}",
         f"- rod check: {mism or 'no mismatch'}",
         f"- safety stops: {stops or 'none'} · pauses: {pauses or 'none'}",
         f"- ended: {rep['end_message']}", "", "## Per reel", "",
         "| # | result | reason / fish | s | frames | conf | relocations | timeout cause |", "|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(rep["per_reel"], 1):
        L.append(f"| {i} | {r['result']} | {r.get('reason')} | {r.get('secs')} | {r['frames']} | "
                 f"{r.get('conf_median')} | {r['relocate']} | {r.get('timeout') or ''} |")
    if not reels:
        L.append("| - | no reels | | | | | | |")
    (d / f"autotest_{stamp}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("autotest report: %s", {k: rep[k] for k in ("reels", "catches", "losses", "valid_crop_pct")})
    return rep


def start(app, minutes: float, record_rod: str | None = None) -> None:
    """record_rod: record-only mode. The normal flow runs, but its job is to collect reel-strip
    recordings (reel box + progress box only, while the engine is reeling) for that rod into
    data/ai/real/<rod>/; the low-confidence safety stop and self-heal are off, so a rod Fathom
    can't read yet (Onirifalx) still gets 3 minutes of reels."""
    def run():
        cfg = app.cfg
        temp = (("watchdog.enabled", True), ("watchdog.check_window", True),
                ("watchdog.action", "retry"), ("watchdog.max_fires", 2), ("debug.enabled", True))
        before = {k: cfg.get(k) for k, _ in temp}
        for k, v in (("watchdog.enabled", True), ("watchdog.check_window", True),
                     ("watchdog.action", "retry"), ("watchdog.max_fires", 2), ("debug.enabled", True)):
            cfg.set(k, v, save=False)
        app.debug.forced = True
        time.sleep(4)                      # UI up, hotkeys live
        t0 = time.time()
        rec = None
        if record_rod:
            from .ai.record import Recorder
            from .engine import S
            app.engine.record_only = True
            rec = Recorder(cfg, app.cap, record_rod,
                           when=lambda: app.engine.running and app.engine.state == S.REEL)

            def rec_loop():
                period = 1.0 / rec.fps
                while app.engine.running or time.time() < t0 + 5:
                    t1 = time.time()
                    try:
                        rec.step()
                    except Exception:
                        log.exception("record-only: frame failed")
                    time.sleep(max(0.0, period - (time.time() - t1)))
                rec.flush()
                log.info("record-only: %d frames for %s in %s", rec.total, record_rod, rec.out_root)
        ok, msg = app.engine.start()
        log.info("autotest: start -> %s (%s)%s", ok, msg, f" [record-only: {record_rod}]" if record_rod else "")
        if rec is not None:
            threading.Thread(target=rec_loop, daemon=True, name="record-only").start()
        model = None
        try:
            from .ai.fusion import model_path
            p = model_path()
            model = p.name if p else None
        except Exception:
            pass
        end = t0 + minutes * 60
        while time.time() < end and app.engine.running and not app.engine.killed:
            time.sleep(0.5)
        if app.engine.running:
            app.engine.stop(f"autotest: {minutes} min done")
        time.sleep(1.5)
        try:
            report(app, t0, minutes, model)
        except Exception:
            log.exception("autotest report failed")
        for k, v in before.items():   # the run's safety settings were temporary
            cfg.set(k, v, save=False)
        try:
            cfg.save()
        except Exception:
            log.exception("could not restore settings")
        time.sleep(0.5)
        try:
            app.quit()
        except Exception:
            pass
    threading.Thread(target=run, daemon=True, name="autotest").start()
