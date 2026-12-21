# Fathom: model card

**Fathom = ReelNet unified model, version 1.0 (loop038, INT8).** One model reads the reel bar and
fish for every rod; there is no per-rod routing. File names and code identifiers keep the old
name: `models/reelnet.int8.onnx` (the app loads this), `models/reelnet.onnx` (fp32),
`checkpoints/best_loop038.pt`, class `ReelNet`.

- **Version:** 1.0 = ReelNet loop038, made by the training loop on Dec 12 2026, quantised to INT8
  (static QDQ, convolutions only; input conv, last residual block and heads kept float).
  **116.5 KB** INT8 / 227 KB fp32, ~59k parameters.
- **Input:** `strip` float32 (N, 3, 48, 256), BGR / 255: the reel strip box resized to 256x48.
- **Output:** `out` (N, 5): bar left, bar right, fish x (0..1 of the box width), fish-visible probability, confidence.
- **Architecture:** 4 height-pooling conv blocks, mean over height, 5 dilated residual 1D blocks
  (32 channels), per-column heatmaps (bar left / bar right / fish) with a local soft-argmax, global
  heads for fish-visible and reel-present.
- **Scores (hand labels; fish and both bar edges within 2 % of the width):**

  | set | fp32 | INT8 (app) | fusion with classical |
  |---|---|---|---|
  | Flimsy Rod validation (156 frames, never trained on) | 98.1 % | 97.4 % | not measured |
  | Blade of Glop hold-out (214 frames, rod never trained on) | 96.3 % | 95.8 % | 96.3 % |

- **Speed (dev PC, CPU, 2 threads):** 381 inferences/s; fused detector 199 fps on full-size 1392x196 crops.
- **Training data:** synthetic strips (levels L1-L5, themes T0-T4, Flimsy auto-maker, rod twins),
  Flimsy Rod training reels and Astraeus Serenade hand labels. Flimsy validation and the
  hold-out rods (Blade of Glop, Nates Blade) are never loaded by the trainer.
- **Known weaknesses:** **Onirifalx** and similar tilted or new rods. On Onirifalx the model reads a
  valid reel in under 2 % of frames (proxy check; no hand labels yet). Hand labels for new rods
  are the fix.
- **Pinned candidates:** `best_uni2` (hard synthetic: Flimsy 98.1 / 97.4, Blade 97.2 / 96.7),
  previous app model `models/candidates/reelnet_loop036.int8.onnx`, Flimsy-only B2
  (`flimsy.reelnet.int8.onnx`, `reelnet_B2.onnx`, kept, unread at runtime). List: `data/rl/keep.json`.

---

## History: the first card (ReelNet 0.1, variant B2, Dec 10)


- **Version:** 0.1 (variant B2), trained 2026-12-10 on feat/ai-vision. Size 232 KB (~59k parameters).
- **Input:** `strip` float32 (N, 3, 48, 256), BGR / 255: the rod's calibrated reel box resized to 256×48.
- **Output:** `out` (N, 5): bar left, bar right, fish x (0..1 of the box width), fish-visible probability, confidence.
- **Architecture:** 4 height-pooling conv blocks → mean over height → 5 dilated residual 1D blocks (32 channels) → per-column heatmaps (bar left / bar right / fish) with local soft-argmax; global heads for fish-visible and reel-present.
- **Speed:** 522 inferences/s on the dev PC (onnxruntime 1.32 CPU, 2 threads, batch 1). Fused detector (classical + model) 187–195 fps on full-size crops (1392×196).
- **Training data:** 180,000 synthetic strips (36k per level, L1–L5) + real frames from Flimsy Rod (6 of 8 reels, auto labels) + Astraeus Serenade no-reel frames only (its auto bar labels are wrong). Curriculum with plateau advance; reached L2 in 45 min. Augmentation strength 1.6, real share up to 55 %.
- **Selection:** best of 3 variants (A, B2, C2) on validation = 2 held-back Flimsy Rod reels (auto labels): **75.2 %** of frames with fish and both bar edges within 2 % of the width (bar 79 %, fish 85 %). Variant A trained on bad Astraeus labels and is discarded.
- **Unseen rod (Blade of Glop, never trained on or used for selection), PROVISIONAL, scored against auto labels, not hand labels:** model 71.4 %, classical 4.4 %, fusion 89.6 % within tolerance. The auto labels come from classical's own bar, which flatters classical/fusion on the bar; redo with hand labels.
- **Known weaknesses:** wide purple Astraeus-style bars (no correct real labels yet); curriculum only reached L2; low-confidence frames on busy backgrounds.
