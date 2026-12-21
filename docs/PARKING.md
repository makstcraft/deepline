# Parking audit (feat/fathom-ui, Dec 12)

CORE = reel detection, controller, input, capture, window, calibration, engine, Fathom.
MACRO-SUPPORT = stats, pings, totems, bait, watchdog, settings, installer, debug, auto-fish flow.
UNRELATED = no link to fishing or the macro, dead code, stale experiments, unused deps/assets.

**Result: Deepline is almost entirely macro code.** The only UNRELATED items are three stale
experiment models (moved to `parked/models/`) and five dead functions. The dead functions are
listed but left in place: moving a function out of a live module isn't a file move, and none
of them costs anything at runtime.

## Modules: deepline/
| module | class | why |
|---|---|---|
| `__main__.py`, `__init__.py` | CORE | entry point / version |
| `app.py` | CORE | window, wiring of engine + UI + hotkeys |
| `engine.py` | CORE | the auto-fish state machine (cast, shake, reel, catch) |
| `reel.py` | CORE | classical reel bar / fish / progress detector |
| `reelfind.py` | CORE | reel-strip locator with the whole-bar check |
| `detectors.py` | CORE | shake, catch, cast detectors |
| `controller.py` | CORE | Predictive reel controller (default) |
| `nudge.py` | CORE | nudge controller (opt-in) |
| `inputs.py` | CORE | SendInput / Null backends, timed taps |
| `capture.py` | CORE | dxcam / mss screen capture |
| `winrel.py` | CORE | Roblox client-area relative boxes |
| `calibration.py`, `autocal.py` | CORE | calibration wizard, auto re-calibration, OCR helper |
| `catchtext.py`, `ocr.py` | CORE | catch check ("You just caught"), catch OCR parser |
| `config.py` | MACRO-SUPPORT | settings store |
| `api.py` | MACRO-SUPPORT | UI bridge (whitelisted writes) |
| `hotkeys.py` | MACRO-SUPPORT | F6/F8/F9 hotkeys, kill switch |
| `watchdog.py` | MACRO-SUPPORT | focus / stuck / rod checks |
| `autosetup.py` | MACRO-SUPPORT | focus, maximise, zoom, look down before fishing |
| `autotune.py` | MACRO-SUPPORT | per-rod controller tuning |
| `autotest.py` | MACRO-SUPPORT | unattended timed test + one-page report |
| `extras.py` | MACRO-SUPPORT | totems, bait swap (experimental, off) |
| `db.py` | MACRO-SUPPORT | catch log, stats |
| `discord.py` | MACRO-SUPPORT | catch / alert pings |
| `debug.py`, `control.py`, `replay.py`, `logs.py` | MACRO-SUPPORT | debug mode, local control API, offline replay, logging |
| `paths.py` | MACRO-SUPPORT | app-data folders |

## Modules: deepline/ai (Fathom)
| module | class | why |
|---|---|---|
| `fusion.py`, `inputcheck.py` | CORE (Fathom runtime) | model + classical fusion, passive input check |
| `rlcontrol.py` | CORE | RL controller option (`reel.controller = rl`) |
| `model.py`, `train.py`, `dataset.py`, `synth.py`, `flimsy.py`, `twins.py`, `autoloop.py`, `unify.py` | CORE (Fathom training) | build and quantise the model; training code is not touched (rule) |
| `evaluate.py`, `rescore.py`, `bench.py`, `showcase.py` | CORE (Fathom eval) | scores, speed, showcase figures |
| `label.py`, `labweb.py`, `dashboard.py` (+ `dashboard_web/`) | CORE (Fathom data) | hand labelling + training dashboard |
| `record.py`, `splitrods.py`, `rodstep.py` | CORE (Fathom data) | reel-strip recording and per-rod splitting |
| `simctl.py`, `rlsim.py`, `rltrain.py`, `rlviz.py`, `nudgesim.py` | CORE (controller research) | simulators feeding the shipped controllers |

## UI panels (deepline/ui/web)
| panel | class | why |
|---|---|---|
| rail + run controls | CORE | start/stop, status |
| reel (tuning, live preview) | CORE | reel detector + controller |
| settings (calibration, detector source, debug) | CORE / MACRO-SUPPORT | |
| stats, catches | MACRO-SUPPORT | catch log |
| bait, totems | MACRO-SUPPORT | experimental features, off by default |
| watchdog | MACRO-SUPPORT | safety |
| discord | MACRO-SUPPORT | pings |

## Settings (config top-level keys)
All 21 are used by the macro: `version hotkeys window capture input calibration cast shake reel detect timeouts watchdog stats setup discord autotune experimental totems bait ui debug`. MACRO-SUPPORT or CORE, none parked.

## Dependencies
| package | class | used by |
|---|---|---|
| numpy, opencv-python | CORE | detection, capture, calibration |
| mss, dxcam (+ comtypes) | CORE | capture |
| pynput (+ six) | MACRO-SUPPORT | hotkeys |
| pywebview (+ pythonnet, clr_loader, cffi, pycparser, bottle, proxy_tools, typing_extensions) | CORE | window / UI |
| pillow | CORE | OCR input, icons |
| winocr (+ winrt-*) | CORE | catch OCR |
| onnxruntime | CORE (Fathom) | in requirements.txt; **missing from tools/wheels-win.txt** (flagged in REPORT, not changed here: adding a wheel needs a download to test) |
None unused, none dropped.

## Assets
| asset | class | why |
|---|---|---|
| `assets/deepline-256.png`, `deepline.ico` | MACRO-SUPPORT | window / installer icon |
| `deepline/ui/web/fonts/*` (Fredoka, Geist, Geist Mono) | CORE | UI fonts (all referenced in fonts.css) |
| `deepline/ai/assets/*` | CORE (Fathom training) | rod skins for the synthetic generator |
| `models/reelnet.int8.onnx`, `reelnet.onnx` | CORE | Fathom app model (INT8) + fp32 |
| `models/reelnet_B2.onnx`, `flimsy.reelnet.int8.onnx`, `rod_models.json` | CORE (pinned) | kept on disk by rule; unread at runtime |
| `models/reelnet_A.onnx` | **UNRELATED: parked** | stale experiment, trained on wrong Astraeus labels; no references |
| `models/reelnet_C2.onnx` | **UNRELATED: parked** | stale variant C2 (74 % on auto labels); no references |
| `models/reelnet_gpubench.onnx` | **UNRELATED: parked** | GPU speed-test artefact; no references |

The three models were untracked (gitignored) files, so they were moved on disk (no history to keep) and stay ignored in `parked/models/`.

## Dead code (UNRELATED, left in place)
| where | why left |
|---|---|
| `api.py: Api.move_window` | no JS caller; inside a live class |
| `autocal.py: find_text` | no caller; tiny helper next to the live `ocr_lines` |
| `config.py: Config.on_change` | no caller; inside a live class |
| `detectors.py: save_debug` | no caller |
| `extras.py: Extras.current_bait` | no caller; part of the experimental bait feature |

## tools/
`build_release.py`, `dry_build.py`, `train_capped.py`, `make_icon.py`, `ui_grab.py`, `rec_client.py`, `autocal_replay.py`, `wheels-win.txt`: all build / record / calibration support, MACRO-SUPPORT.
