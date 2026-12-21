# synref3 plan (last training try, not run yet)

## Before running: get a real Onirifalx hold-out

The 35 Onirifalx hand frames all come from one session (2026-12-10, clips
`211557`, `211627`, `211657`, 16 reels). synref3 trains on them, so they cannot
also be the swap test. The second Onirifalx session is unlabelled:
`data/ai/real/Onirifalx/20261212-133749` (937 files) and `20261212-133853` (1315).

Label it with the review tool. The output goes to `data/labels_review/Onirifalx/`:

    .venv\Scripts\python.exe tools\prelabel_review.py data\ai\real\Onirifalx\20261212-133749 --rod Onirifalx --every 10
    .venv\Scripts\python.exe tools\prelabel_review.py data\ai\real\Onirifalx\20261212-133853 --rod Onirifalx --every 10

Press R at each new reel so `reel_id` splits the reels. Target: at least 40
frames with a bar, from at least 4 reels (the rule needs 30 frames from 3 reels;
the margin covers frames marked X or B).

## Data

- Init: `checkpoints/best_synref1.pt`.
- Real training: Flimsy + Astraeus + Onirifalx hand labels from 2026-12-10
  (35 frames, Onirifalx manual only, as in `split_oni.json` via `no_bar_labels`).
- Synthetic: `tools/synth_reels.py` generator, 8 groups (as synref1; 14 groups in
  synref2 did worse on Onirifalx).
- Split file: `data/ai/split_synref3.json`, a copy of `split_oni.json`. Its
  `val_reels` (early stop only) stay the same.

## Held out (never trained on)

- Blade of Glop, Nates Blade (rod hold-out, `holdout` in the split).
- **Every Onirifalx 2026-12-12 reel** (`20261212-133749`, `20261212-133853`).
  Today they have no labels in `data/ai/real`, so training cannot see them.
  Their labels exist only in `data/labels_review`, which training does not read.

## Command (GPU, below-normal priority, 40 min budget, 60 min hard cap)

`train_synthref.py` sets below-normal priority itself. `--minutes 40` is the
training budget. `WaitForExit(3600000)` + `Stop-Process` is the 60 min hard cap.

```powershell
# run from the repo root
Copy-Item data\ai\split_oni.json data\ai\split_synref3.json
$env:DEEPLINE_SPLIT = "data\ai\split_synref3.json"; $env:SYNREF_GROUPS = "8"
$p = Start-Process .venv\Scripts\python.exe -ArgumentList "-u tools\train_synthref.py --tag synref3 --init checkpoints\best_synref1.pt --device cuda --minutes 40" -RedirectStandardOutput data\rl\synref3.out -RedirectStandardError data\rl\synref3.err -PassThru -NoNewWindow
if (-not $p.WaitForExit(3600000)) { Stop-Process -Id $p.Id -Force; "hard cap hit" }
.venv\Scripts\python.exe -m deepline.ai.unify quant models\reelnet_synref3.onnx models\candidates\reelnet_synref3.int8.onnx
```

Afterwards: add `best_synref3` and `reelnet_synref3*` to data/rl/keep.json.
Back up keep.json first.

## Swap check (INT8, within 2 %)

```powershell
.venv\Scripts\python.exe -m deepline.ai.rescore --models models\candidates\reelnet_loop038.int8.onnx models\candidates\reelnet_synref3.int8.onnx
```

Then score Onirifalx 2026-12-12 from `data/labels_review/Onirifalx/labels.jsonl`.
`tools/eval_synthref.py` reads only `data/ai/real` today: it needs a small change
to read the review set and count frames per `reel_id`. Make that change before you run.

Swap only if all three hold:
1. Flimsy val: synref3 within 1 point of loop038 (97.4).
2. Blade of Glop hold-out: within 1 point of loop038 (95.8).
3. Onirifalx 2026-12-12 hold-out: at least 95 % on at least 30 frames from at least 3 reels.

Otherwise loop038 stays shipped. Keep synref3 pinned with the others.
