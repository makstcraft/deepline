# Controller second pass (Dec 12, sim only)

Same nudgesim physics (1 kHz, exact + 60 Hz-sampled game), synthetic levels 1-5 x 10 seeds x 2
game models, plus real recorded fish (Flimsy reels + Blade of Glop hold-out, lag 1-3).
Reward = in_bar + 0.5 margin - 0.01 clicks/s.

| controller | SIM in-bar | clicks/s | margin | reward | REAL in-bar | clicks/s | margin | reward |
|---|---|---|---|---|---|---|---|---|
| current Predictive | 0.875 | 11.7 | 0.71 | **1.114** | 0.923 | 9.6 | 0.79 | **1.222** |
| nudge centre | 0.873 | 20.5 | 0.70 | 1.018 | 0.936 | 22.9 | 0.83 | 1.124 |
| Predictive + taps near switch (band 0.03) | 0.871 | 24.0 | 0.71 | 0.988 | 0.923 | 30.8 | 0.79 | 1.012 |
| Predictive + taps (band 0.06) | 0.866 | 27.4 | 0.70 | 0.942 | 0.924 | 34.2 | 0.74 | 0.954 |
| nudge + longer fish history | 0.866 | 20.3 | 0.70 | 1.013 | 0.933 | 23.2 | 0.83 | 1.118 |
| same, hold/release only | 0.865 | 14.2 | 0.70 | 1.072 | 0.929 | 14.6 | 0.84 | 1.202 |

Nothing beats the current Predictive controller on both the sim and the real fish, so nothing
from this pass is kept (rule: keep only what wins on both). Nudge variants hold the fish
slightly better on real fish (in-bar +1 point, margin +0.04) but at 2-3x the clicks.
Real-fish catch rate is not meaningful here: the recorded tracks are shorter than a full catch.
