<p align="center">
  <img src="./assets/logo-wordmark.svg" width="420" alt="Deepline logo: a fishing line dropping past depth marks into an orange bobber, next to the name Deepline">
</p>

<h1 align="center">Deepline</h1>

<p align="center">An auto-fishing helper for the Roblox game Fisch, on Windows 10 and 11.</p>

> **Unofficial.** Deepline is not made by, endorsed by, or connected to Roblox Corporation or
> the developers of Fisch. Using macros may break Roblox's Terms of Use and could get your
> account punished. Use it at your own risk.

## What it does

Deepline plays the reeling minigame in Fisch for you. It watches the screen, finds the reel bar
and the fish, and presses the mouse and keys the way you would.

- **Only looks and clicks.** It never reads game memory, injects anything, or changes Roblox files.
- **No setup.** Press Start and it finds the reel on its own.
- **Emergency stop.** Press **F8** at any time to release every key and stop.
- **Stays on your PC.** Settings and logs are saved locally, nothing is uploaded.

## Download and install

1. Go to the [**latest release**](https://github.com/makstcraft/deepline/releases/latest) and
   download **`Deepline-0.1.0-rc1-Setup.exe`** (about 70 MB).
2. Run it and follow the steps. You don't need admin rights or Python.
3. If Windows shows **"Windows protected your PC"**, click **More info**, then **Run anyway**.
   Windows warns because the file is not code-signed, not because anything was found in it.
   The source is public and every release lists SHA-256 hashes to compare with.

**If Setup doesn't work, use the zip:** download **`Deepline-0.1.0-rc1.zip`** from the same page,
right-click it and choose **Extract All**, then double-click **`Install.bat`** in the extracted
folder. It installs the same files.

## How to use it

1. Open Roblox, join Fisch and equip your rod.
2. Open **Deepline** from the Start menu.
3. Press **Start** (or **F6**). Deepline brings Roblox to the front and sets itself up.
4. Keep your hands off the mouse and keyboard while it fishes.

| Key | What it does |
|---|---|
| **F6** | Start / stop |
| **F7** | Recalibrate (find the reel again) |
| **F8** | Emergency stop: releases everything, works any time |
| **F9** | Record a short clip for a bug report |

You can change the keys in **Settings**.

## Questions

**Does it work with every rod?**
It works best with common rods. Some tilted or unusual reel bars (for example Onirifalx) are
not read well yet.

**Can I get banned?**
Possibly. Any macro can break Roblox's rules. Deepline only uses the screen and normal input,
but that is no guarantee. Your account, your choice.

**Setup is blocked and there is no "Run anyway".**
Smart App Control in Windows 11 can block unsigned files completely. The zip may be blocked too.

**Install.bat (from the zip) doesn't work.**
- Nothing happens or a message says "cannot be installed from inside the zip": you opened the zip
  without extracting it. Right-click the zip, choose **Extract All**, then run `Install.bat` from
  the extracted folder.
- "Only N of M files were extracted": the folder path was too long, or your antivirus removed a
  file. Extract to a short folder such as `C:\Deepline-setup` and try again.
- Anything else: the window stays open and says what went wrong. The full log is in
  `%LOCALAPPDATA%\Deepline\install.log`; attach it to an [issue](https://github.com/makstcraft/deepline/issues).

**Something is not working.**
Open **Settings → Deepline Doctor → Save diagnostics**. A small text file appears on your
Desktop (versions and check results only, no screenshots). Attach it to a new
[issue](https://github.com/makstcraft/deepline/issues).

**How do I update?**
Download and run the newer Setup file. Your settings are kept.

**How do I uninstall?**
Windows **Settings → Apps → Deepline → Uninstall**. It asks before deleting your settings.

**Which Windows versions?**
Windows 10 and 11 (64-bit). It was tested on Windows 10; Windows 11 is expected to work but is
not yet confirmed.

## For developers

Run from source (needs Python 3.11+ on PATH):

```text
setup.bat
run.bat --dry-run
```

`--dry-run` sends no input, so you can watch detection safely. `run.bat --debug` adds an event
log, snapshots and a local control API bound to 127.0.0.1. Tests: `.venv\Scripts\python -m tests.run_all`.

The reel is read by **Fathom**, a small ReelNet model (INT8 ONNX, about 117 KB, CPU only),
fused with a classical detector. Offline scores on hand-labelled frames (fish and both bar
edges within 2 % of the width; not a promise of in-game results):

| Set | INT8 (shipped) |
|---|---|
| Flimsy Rod validation, 156 frames | 97.4 % |
| Blade of Glop hold-out, 214 frames | 95.8 % |

More: [model card](./models/README.md), [code layout](./docs/ARCHITECTURE.md),
[evaluation data](./docs/ai-eval/).

## License

[MIT](./LICENSE). The release downloads also contain Python and third-party libraries under their own
licences (copied alongside them in the install folder).
