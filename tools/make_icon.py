"""Draws the bobber icon and writes assets/deepline.ico (+ a 256 px PNG).

    python tools/make_icon.py

Needs Pillow. The result is committed, so this only needs re-running if the
design changes.
"""
from pathlib import Path

from PIL import Image, ImageDraw

ORANGE, CREAM, RING, DARK = (255, 122, 69), (243, 234, 216), (58, 42, 38), (11, 18, 20)


def bobber(size: int) -> Image.Image:
    s = size * 4  # draw big, downsample for smooth edges
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    pad = s * 0.04
    ring = max(4, s * 0.07)
    d.ellipse([pad, pad, s - pad, s - pad], fill=RING)
    inner = [pad + ring, pad + ring, s - pad - ring, s - pad - ring]
    d.pieslice(inner, 180, 360, fill=ORANGE)
    d.pieslice(inner, 0, 180, fill=CREAM)
    if size >= 32:  # thin waterline between the halves
        y = s / 2
        d.line([inner[0], y, inner[2], y], fill=DARK, width=max(2, int(s * 0.015)))
    return im.resize((size, size), Image.LANCZOS)


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "assets"
    out.mkdir(exist_ok=True)
    sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
    imgs = [bobber(n) for n in sizes]
    imgs[-1].save(out / "deepline.ico", sizes=[(n, n) for n in sizes],
                  append_images=imgs[:-1])
    imgs[-1].save(out / "deepline-256.png")
    print("wrote", out / "deepline.ico")


if __name__ == "__main__":
    main()
