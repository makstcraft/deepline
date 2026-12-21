# Fisch reel minigame: what the UI looks like

Source: two compressed phone captures of TikTok videos (`docs/reference/`). Layout only.
**Don't take colours or pixel sizes from these.**

## reel-segmented-metal.jpg (spiky "ink" rod skin)
- Track: dark, split into segments with small dots, inside a spiky black ink frame that sticks out well above and below.
- Player bar: wide, metallic grey with a soft gradient, rounded ends. No arrows.
- Fish marker: a white **needle** (pointed top and bottom) that's clearly taller than the bar: it pokes out above and below the track.
- Above the bar: a mouse icon + "Click & Hold Anywhere!" at the reel start, roughly centred.
- Below the track: a thin progress bar, then italic "+75% Progress Speed" text.
- The fish name ("A Red Snapper!") floats above the player character, mid-screen. Not part of the reel UI, but OCR-able in a fixed screen area.

## reel-plain-arrows.jpg (plain skin, snowy map)
- Track: a plain, flat dark strip across the bottom, full width, no frame.
- Player bar: white rectangle with "←" and "→" arrow icons on each side of the centre.
- Fish marker: a thin dark vertical line taller than the bar, with a **fish icon** floating above it (moves with it).
- Progress bar: white fill on a dark bar below the track, with "+51% Progress Speed" under it.
- "Click & Hold Anywhere!" + mouse icon above the bar at the start.
- Background shows through around the UI (snow, sand): the area around the track is not a solid colour.

## What this means for detection (implemented in `deepline/reel.py`)
1. Colours, textures and shapes differ completely per rod → calibrate per rod and detect by **difference from that rod's empty-track reference**, not by colour.
2. The fish marker is taller than the bar → look for it in thin strips **above and below the track band**, where the player bar never reaches. Highest, narrowest peak wins.
3. The frame/dots/segments are static → they vanish in the per-column background median.
4. The "Click & Hold" text sits above the bar where the fish strips are, and disappears after the start → the strip background slowly adapts, so a static change fades out in about a second instead of reading as a fish. Captured as a template, it's also a reel-start signal.
5. Progress bar: a separate box; the fill is read as "how far from the left do columns look like the left end".
6. Particle effects and shimmer (ink splatter, sparkles): 3-frame median on the bar edges; if the fish is lost for a moment the controller coasts on its velocity estimate (≤ 0.35 s).
