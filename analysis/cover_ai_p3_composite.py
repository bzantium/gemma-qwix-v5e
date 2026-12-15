"""Part 3 photoreal covers: what carries the meaning drawn in code over the Gemini plates
(analysis/cover_ai_p3.py). No text on any of them.

- chip (pairs with D): along the plate's copper channel from the front memory stack, a stream of small
  blue packed tiles; at the die they become full-size amber tiles and the grid lights up from its left
  edge (amber light added only where the plate's cells are, gated by the plate's own luminance). The
  clogged second lane of D is left out: the plate has no second channel to put it on.
- grid (pairs with E): small packed tiles stream along the smooth channel beside the cell grid; at each
  row's entry a full-size amber tile, and the cells light up from the channel side.
- pair (pairs with F): left package, a few oversized dim tiles jammed in and over its channel, die dark;
  right package, a dense block of small packed tiles in its channel, full tiles at the die edge, die lit.

Positions were read by hand on each plate (2752 x 1536) from a coordinate grid at half size.

    python analysis/cover_ai_p3_composite.py OUTDIR
"""
import math, pathlib, sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "docs/figures/cover")
AI = pathlib.Path("docs/figures/cover/ai")
K = 4 ** (1 / 3)
PACK, FULL, DIM = (95, 182, 255), (251, 188, 4), (150, 112, 20)
BIG, MID, BIGD = (159, 212, 255), (127, 197, 255), (112, 150, 185)   # the same data unpacked


def load(name):
    return np.asarray(Image.open(AI / name).convert("RGB")).astype(float) / 255


def shade(c, f):
    return tuple(int(max(0, min(255, v * f))) for v in c)


def cube(d, glow_d, p, u, v, s, h, col, glow=True):
    """A small box: top face p + a u + b v (a, b in [-s/2, s/2]), sides dropped by h pixels."""
    p, u, v = np.array(p, float), np.array(u, float), np.array(v, float)
    c = [p + (a * u + b * v) * s / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    top = [tuple(q - (0, h)) for q in c]
    # visible sides: the two edges with the largest screen y (nearest the viewer)
    order = sorted(range(4), key=lambda i: -(c[i][1] + c[(i + 1) % 4][1]))
    for i, f in zip(order[:2], (0.62, 0.45)):
        a, b = c[i], c[(i + 1) % 4]
        d.polygon([tuple(a - (0, h)), tuple(b - (0, h)), tuple(b), tuple(a)], fill=shade(col, f) + (255,))
    d.polygon(top, fill=col + (255,))
    if glow:
        cx, cy = np.mean([q[0] for q in top]), np.mean([q[1] for q in top])
        r = s * 0.9
        glow_d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col + (255,))


def soften(mask, r=12):
    m = Image.fromarray((np.clip(mask, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r))
    return np.asarray(m).astype(float) / 255


def in_quad(xx, yy, q):
    """Inside a convex quad given clockwise (screen coordinates, y down)."""
    ok = np.ones_like(xx, bool)
    for (x1, y1), (x2, y2) in zip(q, q[1:] + q[:1]):
        ok &= (x2 - x1) * (yy - y1) - (y2 - y1) * (xx - x1) >= 0
    return ok


def light_cells(img, mask, col=FULL, gain=2.2):
    """Add amber light where the plate's cells are: mask (0..1) times the plate's local luminance."""
    lum = img.mean(-1, keepdims=True)
    lum = np.clip((lum - 0.05) / 0.35, 0, 1)
    add = np.array(col) / 255 * mask[..., None] * (0.25 + gain * lum)
    return 1 - (1 - img) * (1 - np.clip(add, 0, 1))


def composite(img, layer, glow, glow_r=18, glow_a=0.55):
    g = np.asarray(glow.filter(ImageFilter.GaussianBlur(glow_r))).astype(float) / 255
    img = 1 - (1 - img) * (1 - g[..., :3] * g[..., 3:] * glow_a)
    L = np.asarray(layer).astype(float) / 255
    a = L[..., 3:]
    img = img * (1 - a) + L[..., :3] * a
    return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))


def layers(W, H):
    lay, gl = Image.new("RGBA", (W, H), (0, 0, 0, 0)), Image.new("RGBA", (W, H), (0, 0, 0, 0))
    return lay, gl, ImageDraw.Draw(lay), ImageDraw.Draw(gl)


def chip():
    img = load("p3-plate-chip-1.png")
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    # die grid: left edge from (1400, 380) to (1300, 930); light falls off to the right and back
    xe = 1400 + (yy - 380) * (1300 - 1400) / (930 - 380)
    d = xx - xe
    inside = in_quad(xx, yy, [(1410, 390), (2580, 530), (2500, 1150), (1310, 924)])
    mask = soften(np.where(inside, np.exp(-np.maximum(d, 0) / 420) * np.clip((yy - 330) / 500, 0.25, 1), 0))
    img = light_cells(img, mask, gain=2.6)
    lay, gl, dl, dg = layers(W, H)
    u = np.array([450, -460.0]); u /= np.linalg.norm(u)
    v = np.array([0.98, 0.2])
    a, b = np.array([700, 1080.0]), np.array([1190, 580.0])
    n = 15
    for k in range(n):
        t = k / (n - 1)
        p = a + (b - a) * t
        s = 50 - 10 * t
        cube(dl, dg, p, u, v, s, s * 0.55, PACK)
    # at the channel's end, next to the die: the tiles unpack (mid, then full size)
    for t, sz, col in ((1.1, 1.6, MID), (1.27, 2.3, BIG)):
        p = a + (b - a) * t
        s = 40 * sz
        cube(dl, dg, p, u, v, s, s * 0.55, col)
    return composite(img, lay, gl)


def grid():
    img = load("p3-plate-grid-2.png")
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    edge = lambda y: 2 * (300 + (600 - y / 2) * 0.705)          # cells start (plate px)
    d = xx - edge(yy)
    mask = np.where(d > 20, np.exp(-d / 700), 0)
    img = light_cells(img, mask, gain=2.4)
    lay, gl, dl, dg = layers(W, H)
    u = np.array([0.608, -0.794]); v = np.array([1.0, 0.0])
    for k in range(22):
        y = 1500 - k * 70
        if y < 40:
            break
        x = edge(y) - 300
        s = 34 + 22 * (y / H)
        cube(dl, dg, (x, y), u, v, s, s * 0.5, PACK)
    for k in range(8):
        y = 1380 - k * 124
        s0 = 34 + 22 * (y / H)
        cube(dl, dg, (edge(y) - 175, y), u, v, s0 * (1 + K) / 2, s0 * 0.45, MID)
        cube(dl, dg, (edge(y) - 75, y), u, v, s0 * K, s0 * 0.5, BIG)
    return composite(img, lay, gl, glow_r=22)


def pair():
    img = load("p3-plate-pair-3.png")
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    # right die (1936..2370, 584..924): lit from its left edge; left die: a little darker
    dr = xx - 1940
    in_r = (xx > 1962) & (xx < 2345) & (yy > 606) & (yy < 904)
    img = light_cells(img, soften(np.where(in_r, np.exp(-np.maximum(dr, 0) / 330), 0), 8), gain=2.6)
    in_l = (xx > 700) & (xx < 1080) & (yy > 606) & (yy < 904)
    img = img * (1 - 0.3 * soften(in_l.astype(float), 8))[..., None]
    lay, gl, dl, dg = layers(W, H)
    u, v = (1, 0), (0.25, 0.5)
    # right channel (1836..1936 x 644..876): a dense block of small packed tiles
    for i in range(2):
        for j in range(7):
            cube(dl, dg, (1850 + i * 30, 660 + j * 31), u, v, 24, 11, PACK)
    for j in range(3):
        cube(dl, dg, (1915, 690 + j * 80), u, v, 24 * (1 + K) / 2, 15, MID)
        cube(dl, dg, (1965, 690 + j * 80), u, v, 24 * K * 1.15, 20, BIG)
    # left channel (570..670 x 644..876): oversized dim tiles jammed in and spilling over
    big = 26 * K * 1.6
    for (x, y, z) in ((585, 700, 0), (650, 690, 0), (590, 800, 0), (655, 805, 0), (620, 760, 30),
                      (540, 760, 0), (700, 760, 0), (620, 650, 25)):
        cube(dl, dg, (x, y - z), u, v, big, 34, BIGD, glow=False)
    return composite(img, lay, gl, glow_r=14)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("D-chip-photo", chip), ("E-array-photo", grid), ("F-split-photo", pair)):
        im = fn().resize((1600, 900), Image.LANCZOS)
        im.save(OUT / f"cover2-{name}.png")
        print(OUT / f"cover2-{name}.png")
