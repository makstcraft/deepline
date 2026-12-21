"""Deepline logo: one geometry, written as SVG and rendered to PNG (no fonts, no network).

    python tools/make_logo.py                 # SVGs + PNGs into assets/
    python tools/make_logo.py --replace-icon  # also rewrite assets/deepline-256.png and deepline.ico
(16-32 px uses logo-mark-small.svg: line + bobber only.)
    python tools/make_logo.py --sheet out.png # contact sheet (16/32/64/256 px) for review

Mark: a fishing line drops from the top past three depth ticks into an orange
bobber with a small hook below. Drawn on a 64-unit grid (4-unit steps), stroke 4.
Wordmark: "Deepline" in monoline strokes on the same grid (no font file).
Needs Pillow.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image, ImageDraw

NAVY, TEXT, ORANGE, TEAL = "#06121a", "#e6f1f2", "#ff7a45", "#1e7f8a"
DARK = {"bg": NAVY, "fg": TEXT, "accent": ORANGE, "tick": TEAL}
LIGHT = {"bg": TEXT, "fg": NAVY, "accent": ORANGE, "tick": TEAL}
SW = 4          # stroke width (grid units)
OUT = Path(__file__).resolve().parents[1] / "assets"


# ------------------------------------------------------------------ geometry
def mark(dx=0.0, dy=0.0):
    """Shapes on a 64x64 grid: ("line", x1, y1, x2, y2, role) | ("arc", cx, cy, r, a0, a1, role)
    | ("disc", cx, cy, r, role). Angles in screen degrees, clockwise from +x."""
    s = [("line", 32, 2, 32, 26, "fg")]                               # the line
    for y, x0 in ((8, 16), (16, 18), (24, 20)):                       # depth ticks
        s.append(("line", x0, y, 24, y, "tick"))
    s.append(("disc", 32, 36, 10, "accent"))                          # bobber
    s += [("line", 32, 46, 32, 52, "fg"),                             # hook
          ("arc", 26, 52, 6, 0, 180, "fg"),
          ("line", 20, 52, 20, 48, "fg")]
    return [_move(x, dx, dy) for x in s]


def mark_small(dx=0.0, dy=0.0):
    """Small-size cut (16-32 px): ticks and hook would blur, so only the line and the bobber."""
    s = [("line", 32, 4, 32, 28, "fg"), ("disc", 32, 40, 14, "accent")]
    return [_move(x, dx, dy) for x in s]


def _move(sh, dx, dy):
    k = sh[0]
    if k == "line":
        return (k, sh[1] + dx, sh[2] + dy, sh[3] + dx, sh[4] + dy, sh[5])
    if k == "arc":
        return (k, sh[1] + dx, sh[2] + dy, *sh[3:])
    return (k, sh[1] + dx, sh[2] + dy, sh[3], sh[4])


def _letter(ch, x):
    """One glyph at x; cap top y=0, x-height y=8, baseline y=24, descender y=32."""
    L = lambda *a: ("line", *a, "fg")        # noqa: E731
    A = lambda *a: ("arc", *a, "fg")         # noqa: E731
    if ch == "D":
        return 20, [L(x + 2, 2, x + 2, 22), L(x + 2, 2, x + 8, 2), L(x + 2, 22, x + 8, 22),
                    A(x + 8, 12, 10, 270, 90)]
    if ch == "e":
        return 16, [A(x + 8, 16, 6, 45, 360), L(x + 2, 16, x + 13, 16)]
    if ch == "p":
        return 16, [A(x + 8, 16, 6, 0, 360), L(x + 2, 10, x + 2, 30)]
    if ch == "l":
        return 4, [L(x + 2, 2, x + 2, 22)]
    if ch == "i":
        return 4, [L(x + 2, 12, x + 2, 22), ("disc", x + 2, 4, 2, "fg")]
    if ch == "n":
        return 16, [L(x + 2, 10, x + 2, 22), A(x + 8, 16, 6, 180, 360), L(x + 14, 16, x + 14, 22)]
    raise ValueError(ch)


def word(text="Deepline", x=0.0, y=0.0):
    out, cx = [], x
    for ch in text:
        w, shapes = _letter(ch, cx)
        out += [_move(s, 0, y) for s in shapes]
        cx += w + 4
    return out, cx - 4 - x


def wordmark():
    """-> shapes, width, height (64 high: mark left, name right, cap height centred)."""
    shapes = mark()
    text, tw = word(x=56, y=20)
    return shapes + text, 56 + tw + 16, 64


# ------------------------------------------------------------------ SVG
def _pt(cx, cy, r, a):
    return cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))


def svg(shapes, w, h, pal, bg=True, rx=0):
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:g} {h:g}" width="{w:g}" height="{h:g}" '
           f'role="img" aria-label="Deepline">']
    if bg:
        out.append(f'<title>Deepline</title><rect width="{w:g}" height="{h:g}" rx="{rx:g}" fill="{pal["bg"]}"/>')
    out.append(f'<g fill="none" stroke-width="{SW}" stroke-linecap="round" stroke-linejoin="round">')
    for s in shapes:
        c = pal[s[-1]]
        if s[0] == "line":
            out.append(f'<line x1="{s[1]:g}" y1="{s[2]:g}" x2="{s[3]:g}" y2="{s[4]:g}" stroke="{c}"/>')
        elif s[0] == "disc":
            out.append(f'<circle cx="{s[1]:g}" cy="{s[2]:g}" r="{s[3]:g}" fill="{c}" stroke="none"/>')
        else:
            _, cx, cy, r, a0, a1, _ = s
            span = (a1 - a0) % 360 or 360
            if span == 360:
                out.append(f'<circle cx="{cx:g}" cy="{cy:g}" r="{r:g}" stroke="{c}"/>')
                continue
            (x0, y0), (x1, y1) = _pt(cx, cy, r, a0), _pt(cx, cy, r, a1)
            out.append(f'<path d="M{x0:.3f} {y0:.3f}A{r:g} {r:g} 0 {int(span > 180)} 1 {x1:.3f} {y1:.3f}" stroke="{c}"/>')
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ PNG (same geometry)
def render(shapes, w, h, pal, px_w, px_h=None, bg=True, rx=0, ss=8):
    px_h = px_h or round(px_w * h / w)
    k = px_w / w * ss
    im = Image.new("RGBA", (px_w * ss, px_h * ss), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    if bg:
        d.rounded_rectangle([0, 0, px_w * ss - 1, px_h * ss - 1], radius=rx * k, fill=pal["bg"])
    ox, oy = (px_w * ss - w * k) / 2, (px_h * ss - h * k) / 2
    P = lambda x, y: (ox + x * k, oy + y * k)          # noqa: E731
    hw = SW * k / 2

    def cap(x, y, c):
        X, Y = P(x, y)
        d.ellipse([X - hw, Y - hw, X + hw, Y + hw], fill=c)

    for s in shapes:
        c = pal[s[-1]]
        if s[0] == "line":
            d.line([P(s[1], s[2]), P(s[3], s[4])], fill=c, width=round(SW * k))
            cap(s[1], s[2], c)
            cap(s[3], s[4], c)
        elif s[0] == "disc":
            X, Y = P(s[1], s[2])
            r = s[3] * k
            d.ellipse([X - r, Y - r, X + r, Y + r], fill=c)
        else:
            _, cx, cy, r, a0, a1, _ = s
            X, Y = P(cx, cy)
            R = r * k + hw
            d.arc([X - R, Y - R, X + R, Y + R], a0, a1 if a1 != a0 + 360 else a0 + 359.99,
                  fill=c, width=round(SW * k))
            if (a1 - a0) % 360:
                cap(*_pt(cx, cy, r, a0), c)
                cap(*_pt(cx, cy, r, a1), c)
    return im.resize((px_w, px_h), Image.LANCZOS)


# ------------------------------------------------------------------ outputs
def build(replace_icon=False):
    OUT.mkdir(exist_ok=True)
    m = mark(4)
    wm, ww, wh = wordmark()
    files = {
        "logo-mark.svg": svg(m, 64, 64, DARK, rx=12),
        "logo-mark-light.svg": svg(m, 64, 64, LIGHT, rx=12),
        "logo-wordmark.svg": svg(wm, ww, wh, DARK),
        "logo-wordmark-light.svg": svg(wm, ww, wh, LIGHT),
    }
    for n, t in files.items():
        (OUT / n).write_text(t, encoding="utf-8")
    render(m, 64, 64, DARK, 512, rx=12).save(OUT / "deepline-512.png")
    small = mark_small()
    (OUT / "logo-mark-small.svg").write_text(svg(small, 64, 64, DARK, rx=12), encoding="utf-8")
    render(small, 64, 64, DARK, 32, rx=12).save(OUT / "favicon-32.png")
    # social preview: wordmark centred on plain navy, 1280x640
    soc = Image.new("RGBA", (1280, 640), NAVY)
    w3 = render(wm, ww, wh, DARK, ww * 4, bg=False)
    soc.alpha_composite(w3, ((1280 - w3.width) // 2, (640 - w3.height) // 2))
    soc.convert("RGB").save(OUT / "social-preview.png")
    if replace_icon:
        sizes = [16, 20, 24, 32, 40, 48, 64, 128, 256]
        imgs = [render(small if n <= 32 else m, 64, 64, DARK, n, rx=12) for n in sizes]
        imgs[-1].save(OUT / "deepline.ico", sizes=[(n, n) for n in sizes], append_images=imgs[:-1])
        imgs[-1].save(OUT / "deepline-256.png")
    return sorted(files) + ["logo-mark-small.svg", "deepline-512.png", "favicon-32.png", "social-preview.png"] + \
        (["deepline-256.png", "deepline.ico"] if replace_icon else [])


def sheet(path: Path, old_icon: Path | None):
    m = mark(4)
    wm, ww, wh = wordmark()
    rows = []
    for pal, name in ((DARK, "dark"), (LIGHT, "light")):
        rows.append([render(mark_small() if s <= 32 else m, 64, 64, pal, s, rx=12) for s in (16, 32, 64, 256)] +
                    [render(wm, ww, wh, pal, round(ww * s / 64), s) for s in (16, 32, 64, 256)])
    W = 40 + sum(i.width + 24 for i in rows[0])
    old = Image.open(old_icon).convert("RGBA").resize((256, 256)) if old_icon and old_icon.exists() else None
    H = 40 + sum(max(i.height for i in r) + 32 for r in rows) + (256 + 60 if old else 0)
    sh = Image.new("RGBA", (W, H), "#2b3338")
    y = 20
    for r in rows:
        x = 20
        for im in r:
            sh.alpha_composite(im, (x, y + (256 - im.height) // 2 if im.height < 256 else y))
            x += im.width + 24
        y += max(i.height for i in r) + 32
    if old:
        d = ImageDraw.Draw(sh)
        d.text((20, y), "old icon (left) vs new mark (right), 256 px", fill="#e6f1f2")
        sh.alpha_composite(old, (20, y + 20))
        sh.alpha_composite(render(m, 64, 64, DARK, 256, rx=12), (300, y + 20))
    path.parent.mkdir(parents=True, exist_ok=True)
    sh.convert("RGB").save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replace-icon", action="store_true")
    ap.add_argument("--sheet", type=Path, default=None)
    a = ap.parse_args()
    if a.sheet:
        sheet(a.sheet, OUT / "deepline-256.png")
        print("sheet", a.sheet)
        return
    for f in build(a.replace_icon):
        print("wrote", OUT / f)


if __name__ == "__main__":
    main()
