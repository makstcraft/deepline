# Architecture (short)

Four layers. Files stay where they are (moving live modules would break imports for no gain);
this is the map.

| layer | what | files |
|---|---|---|
| **core** | the macro itself: capture, detection, control, input, the auto-fish engine, calibration | `deepline/engine.py capture.py reel.py reelfind.py detectors.py controller.py nudge.py inputs.py winrel.py calibration.py autocal.py catchtext.py ocr.py` |
| **features** | macro support around the core | stats/catch log `db.py`, pings `discord.py`, totems + bait `extras.py`, safety `watchdog.py`, `autosetup.py`, `autotune.py`, `autotest.py`, debug `debug.py control.py replay.py`; new optional modules in `deepline/features/<name>/` |
| **ui** | window + web UI, settings bridge | `app.py`, `api.py`, `hotkeys.py`, `config.py`, `deepline/ui/web/` |
| **ai (Fathom)** | the reel-reading model: runtime + training | runtime `deepline/ai/fusion.py inputcheck.py`; training/eval everything else in `deepline/ai/`; models in `models/` |

Rules: core never imports ui; ai runtime needs only numpy + opencv + onnxruntime (no torch);
the app works with no model at all (classical detector).

## Adding a module that isn't part of the macro
1. Make a folder `deepline/features/<name>/` with an `__init__.py`.
2. In it: `from deepline.features import Feature, register` and
   `register(Feature("<name>", "what it does", start=..., stop=...))`.
3. That's all: `App` discovers it at start-up (`features.discover()`), starts it, and stops it on
   quit. A feature that throws is logged and skipped; it can't stop the macro.

Parked code (no link to the macro) lives in `parked/`, outside the import path: see `docs/PARKING.md`.
