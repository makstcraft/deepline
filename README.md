<p align="center">
  <img src="./assets/logo-wordmark.svg" width="420" alt="Deepline logo: a fishing line dropping past depth marks into an orange bobber, next to the name Deepline">
</p>

<h1 align="center">Deepline</h1>

<p align="center">An external, pixel-only fishing macro for the Roblox game Fisch, on Windows 10/11.</p>

> **Unofficial.** Deepline is not affiliated with, endorsed by, or connected to Roblox Corporation
> or the developers of Fisch. Using macros may break Roblox's Terms of Use. Use it at your own risk:
> your account, your responsibility.

## Highlights

| Highlight | What it means |
|---|---|
| Pixel-only | It captures the screen and sends keyboard and mouse input. It never reads game memory, injects code, or touches Roblox files. |
| Fathom reel model | A small ReelNet model (INT8 ONNX, about 117 KB) reads the reel bar and fish position on the CPU. Model card: [`models/README.md`](./models/README.md). |
| Classical fallback | Settings → Reel detector: *Fathom (auto)* fuses the model with a classical detector; *Classical* turns the model off. |
| Kill key | **F8** releases every key and stops at once. F6 starts/stops, F7 recalibrates, F9 records. All rebindable in Settings. |
| Local only | Config, database and logs live in `%APPDATA%\Deepline\`, never in the repo. |

## Quick Install

Needs Python 3.11+ on PATH.

```text
setup.bat
```

`setup.bat` creates `.venv` and installs `requirements.txt`.

## Quick Start

```text
run.bat --dry-run
```

`--dry-run` sends no keyboard or mouse input, so you can check detection safely. Run `run.bat`
without it to fish. `run.bat --debug` adds an event log, snapshots, recording and a local
control API bound to 127.0.0.1.

## Model scores

Offline scores only, from hand-labelled frames (fish and both bar edges within 2 % of the width).
They are not a promise of in-game results. See [`models/README.md`](./models/README.md) and
[`docs/ai-eval/`](./docs/ai-eval/).

| Set | INT8 (shipped) |
|---|---|
| Flimsy Rod validation, 156 frames | 97.4 % |
| Blade of Glop hold-out, 214 frames | 95.8 % |

Known weakness: tilted or unusual rods such as Onirifalx.

## Platform

Windows 10 and 11. Tested on Windows 10 (build 19045); Windows 11 is not yet verified.

## Documentation

| Topic | Link |
|---|---|
| Code layout | [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) |
| Parked code | [`docs/PARKING.md`](./docs/PARKING.md) |
| Offline detector replay | `.venv\Scripts\python -m deepline.replay <recording folder>` |

## License

See [`LICENSE`](./LICENSE).
