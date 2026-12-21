# Deepline 0.1.0-rc1 — release notes (private build, one tester)

## What's in
- **Per-user install, no admin.** `Install.bat` → `setup/install.ps1` (per-process execution-policy
  bypass). App + its own Python 3.13.2 runtime go to `%LOCALAPPDATA%\Deepline`; settings stay in
  `%APPDATA%\Deepline`. Only HKCU is written (Apps & features entry). Start-menu shortcut,
  optional desktop shortcut, `Uninstall.bat` (asks before deleting settings).
- **Offline.** No downloads at install time (except WebView2, only if missing and only if the
  bootstrapper is bundled). Runtime packages are pre-installed; onnxruntime included, no torch.
- **Fathom 1.0** (ReelNet loop038, INT8, 116 KB) as the only model; hash checked by the Doctor.
- **Default controller: Hold-only centre** (live Flimsy 8/8, 97.3 % in bar; Onirifalx 16/17,
  95.1 % in bar). Predictive and RL stay selectable in Settings > Controller.
- **Automatic setup on Start:** focus + maximise Roblox, locate the reel bar, calibrate; no F-keys.
- **Deepline Doctor** (first launch, Settings, `--doctor`): Windows build, DPI awareness, WebView2,
  VC++ runtime, screen capture (dxcam, mss fallback), onnxruntime + model hash, Roblox window,
  free disk, writable settings folder. *Save diagnostics* writes one text file to the Desktop with
  versions and results only; user name, computer name and home paths replaced.
- **VC++ runtime bundled app-locally** (`msvcp140.dll`, `msvcp140_1.dll`, `vcruntime140*.dll`,
  Microsoft redistributables) so the AI runtime loads on PCs without the VC++ redist.
- Version shown in Settings (footer) and the Doctor. **No auto-updater:** update = run a newer
  zip's `Install.bat` (replaces app + runtime, keeps settings; config migrations run on start).
- Debug mode and `--autotest` kept.

## Left out of the release (dev only)
`deepline/ai/`: autolabel, autoloop, bench, dashboard + dashboard_web (labelling), dataset, evaluate,
label, labqueue, labweb, model (torch), nudgesim, rescore, rlsim, rltrain, rlviz, showcase, simctl,
splitrods, synth, train, twins, unify, flimsy, rodstep, assets (rod twins). Also
`tests/`, `tools/`, `data/`, `checkpoints/`, `docs/`, recordings, autotest reports, all other models.

## Tested (this PC: Windows 10 Home 19045, 100 % scaling, 1 monitor)
Clean folder, every Python removed from PATH, PYTHONHOME/PYTHONPATH unset, settings redirected to an
empty folder:
- install ✔, Doctor all OK (Roblox closed → "not found", expected) ✔
- installed runtime imports only its own `runtime\` and `app\` (no dev paths, no torch) ✔
- dry-run start (no input): window up 15 s, capture dxcam, Fathom loaded, hotkeys active, no errors ✔
- update over an existing install: setting kept, stale old file removed ✔
- uninstall keeping settings ✔ · reinstall picks the settings up ✔ · uninstall + delete settings ✔
- Zone.Identifier: all 2669 extracted files marked ZoneId=3 → install unblocks them (0 left marked),
  install + start OK ✔

## Untested / known issues
- **Before installing:** check whether Smart App Control is on (*Windows Security > App & browser control > Smart App Control*: On / Evaluation / Off) and tell me.
- **Windows 11 not tested** (see WIN11-CHECKLIST.md). Smart App Control may block unsigned
  DLL/.pyd files from the bundled packages; there is no per-app override.
- **Rods:** only Flimsy and Onirifalx were tested live. **Resolutions:** only this PC's 16:9 screen
  live; other sizes only offline (boxes carried from a 21:9 calibration come out 0.70-0.90 wide; the
  auto setup recalibrates on that setup).
- **Clean-PC limits:** this PC already has WebView2 and the VC++ redist installed, so the
  "missing WebView2" and "missing VC++" paths were not exercised. Windows Sandbox / a second user
  account were not available (Windows 10 Home, no admin).
- **WebView2 bootstrapper** bundled (Microsoft-signed, signature re-checked before running). The
  missing-WebView2 path was only simulated (test switch); the real per-user install of WebView2 on a
  PC without it is untested. On this PC Microsoft's setup exited with -2147219416 (WebView2 is
  installed system-wide here).
- **First live autotest from the installed copy crashed** after 22 s (a module the build had wrongly
  stripped). Fixed and guarded by a build check.
- **Installed-copy live run (17:14, Onirifalx equipped, 3 min):** 11 reels, 9 catches, 2 "not confirmed"
  (progress full, catch line not read); in bar 98.2 %, median 0.05 half-widths from centre, 8.83 presses/s,
  valid crops 87.6 %, no safety stops. Flimsy was not tested from the installed copy.
- **Catch names all "unknown" in that run:** the catch line is read cut off ("You just caught a Froze")
  because the learned catch-text area keeps shrinking (width 0.22 -> 0.12 -> 0.16 of the screen; 0.37 in an
  earlier dev run). Same code as dev; not fixed in this build.
- Catch names from OCR are sometimes garbled ("Levltasfinchovy"); a catch whose line is not read
  counts as "not confirmed" in the autotest.
- The rod check logs a width warning when a rod differs from the profile's learned width (only logs).
- The Windows Store `python.exe` alias stays on PATH on a clean PC; the installer never uses it.
- Size: ~98 MB zip, ~300 MB installed.
