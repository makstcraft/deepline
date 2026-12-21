"""Train a ReelNet candidate with the look-reference generator (tools/synth_reels.py) mixed in.

    python tools/train_synthref.py --tag synref1 --init checkpoints/best_synref_base.pt [train.py args]

Does not edit train.py: the generator is registered as extra "twin" groups
(group ids after the real twins), so it gets the twin share of every batch.
Outputs follow train.py: checkpoints/best_<tag>.pt, models/reelnet_<tag>.onnx,
runs/<time>_<tag>/. Runs at below-normal priority (children inherit it).
"""
import ctypes
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from deepline.ai import synth, twins  # noqa: E402
import synth_reels  # noqa: E402

N_FAKE = int(__import__("os").environ.get("SYNREF_GROUPS", "8"))
FAKE = [f"~synref{k}" for k in range(N_FAKE)]
synth._TR = list(synth.twin_rods()) + FAKE   # real twins keep their group ids
_orig = twins.compose


def _compose(rng, rod, *a, **k):
    if str(rod).startswith("~synref"):
        img, lab = synth_reels.sample(rng)
        lab.pop("style", None)
        return img, lab
    return _orig(rng, rod, *a, **k)


twins.compose = _compose

if sys.platform == "win32":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)

if __name__ == "__main__":
    from deepline.ai import train
    sys.exit(train.main(sys.argv[1:]))
