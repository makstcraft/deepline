# Synthetic reels from reference looks

Look references: 19 YouTube crops of the reel strip and progress bar (~527x110),
grouped by rod (Onirifalx, Astraeus Serenade, Zeus event, Hasty Trident, Steady
Aurora, Midas, plus 5 unknown rods). They are looks only: not labelled, not used
for evaluation, not in the repo. Generator: `tools/synth_reels.py`.

## Geometry (all rods)
- One horizontal track band, 14-30 % of the crop height at 527x110, low in the
  reel box. In our 696x98 recording crop the band sits at rows ~45-95 and is
  sometimes cut by the crop's bottom edge.
- The track runs across the box. Small grey triangle end-caps at both track ends
  on most rods.
- Player bar fills the band height (sometimes 1-3 px taller). Width range seen:
  ~12 % (Steady Aurora, Midas) to ~60 % (Onirifalx, Astraeus) of the track.
- Progress bar below (thin, 2-6 px, white/gold/lilac fill) with "+N% Progress
  Speed" text. A red line across the whole screen in some crops.

## Track colour
- Near-black / dark grey (plain rods), near-black navy (Onirifalx), dark purple
  with a thin gold outline (Astraeus), orange with a brown wooden frame (Zeus).
- Usually semi-transparent: background shows through a little.

## Bar fill styles
- Flat: white / light grey (Hasty Trident, Steady Aurora, Midas, mixed-04),
  yellow (mixed-02), pale white-yellow glow (mixed-03), translucent dark (mixed-05).
- Gradient: pale blue to deep blue left to right (Onirifalx); dark purple to
  slightly lighter purple with a gold edge, very low contrast vs the track
  (Astraeus); khaki tint (Steady Aurora tinted).
- Decorated: orange-cream bar inside a brown vine frame with green leaves (Zeus).

## Symbols on the bar
- Arrow (left or right, grey on white, white on dark) near one end.
- Lilac `>` and gold `<` at the ends (Astraeus); white 4-point sparkle star.
- Small black scythe glyph (Onirifalx).

## Fish marker
- Thin vertical line through the band, 2-6 px, taller than the band. Colours:
  dark grey/blue-grey (plain), black (Onirifalx), white/grey (Astraeus).
- Icon above the line: grey fish silhouette (plain), black dove (Onirifalx),
  white sparkle + small gold orb (Astraeus), yellow fish (Zeus), white fish.
- The icon can sit outside the band and outside the crop.

## Backgrounds
- Real game world behind the box: wood planks, gravel, sky, water, lava stripes,
  bright UI overlays (catch text "[Basalt]", rod hotbar, red danger line).
- Generator uses real no-reel frames from our own training recordings (cropped
  strip only), never hold-out rods.

## Degradations
- YouTube-like: blur, JPEG blocks, downscale-upscale, brightness/contrast shifts,
  slight colour tint, small tilt (up to 3 degrees).

## Result: candidate synref1 (2026-12-21)

Trained with `tools/train_synthref.py` (generator as 8 extra twin groups), warm
start from loop038, GPU, stopped early at 21 min (best epoch 2). INT8 via
`deepline.ai.unify quant`. Scored with `deepline.ai.rescore` (Flimsy, Blade) and
`tools/eval_synthref.py` (Onirifalx, synthetic val).

| Set (INT8, within 2 %) | loop038 | synref1 |
|---|---|---|
| Flimsy val, 156 hand frames | 97.4 | 98.1 |
| Blade of Glop hold-out, 214 hand frames | 95.8 | 95.8 |
| Onirifalx, 35 hand frames / 16 reels (never trained on) | 2.9 | 71.4 |
| Synthetic val, 400 samples (seed 777) | 28.8 | 92.5 |

Swap rule: Flimsy and Blade within 1 point (pass), Onirifalx >= 95 % on >= 30
frames from >= 3 reels (fail: 71.4 %). Not swapped. synref1 pinned in keep.json.

## Result: candidate synref2 (2026-12-21)

Generator with soft shadows, bar shading/gloss and bloom; 14 generator groups
(`SYNREF_GROUPS=14`), warm start from synref1, early stop at ~25 min (best epoch 3).
Synthetic val below uses the new generator, so loop038/synref1 rows differ from above.

| Set (INT8, within 2 %) | loop038 | synref1 | synref2 |
|---|---|---|---|
| Flimsy val, 156 hand frames | 97.4 | 98.1 | 96.8 |
| Blade of Glop hold-out, 214 hand frames | 95.8 | 95.8 | 96.3 |
| Onirifalx, 35 hand frames / 16 reels | 2.9 | 71.4 | 60.0 |
| Synthetic val (new effects), 400 samples | 36.8 | 91.0 | 94.2 |

synref2 is worse than synref1 on Onirifalx: no improvement, not swapped.
Best candidate stays synref1 (still fails the 95 % Onirifalx rule).
