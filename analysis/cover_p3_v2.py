"""Part 3 cover candidates, round 2 (owner 2026-12-07: more detail, no text at all, in the style of
Google's TPU illustrations: isometric chips, HBM stacks beside the die, the MXU as a grid of cells,
data as small tiles). Idea: 4-bit weights travel compact all the way from HBM and are unpacked only
at the edge of the matrix unit; the other way unpacks first and hauls tiles four times the size.

  D  chip    an isometric package: HBM stacks, a lane of small packed tiles that blossom into full
             tiles only at the systolic array's edge; a faint second lane inflates early and clogs
  E  array   close-up of the systolic array, lit as a wavefront, small tiles entering one edge and
             expanding cell by cell
  F  split   two identical chips: a fat lane of big tiles, jammed, array mostly dark; a thin lane of
             small tiles, array lit

No words, labels or numbers on any of them. Sizes are relative: an unpacked tile has 4x the volume
of a packed one (bf16 against 4-bit).

  python analysis/cover_p3_v2.py OUTDIR
"""
import math, pathlib, sys

import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Polygon

import plotkit as pk

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "docs/figures/cover")
C, S = math.cos(math.radians(30)), 0.5
K = 4 ** (1 / 3)                      # side ratio for 4x the volume

# palette: cool surface, Google-like restraint
BG_TOP, BG_BOT, GLOW = "#0a1224", "#122446", "#1d3a70"
SUB, DIE, FRAME, HBM = "#1f2d4a", "#0d1530", "#9aa7bd", "#56698c"
CELL_OFF, PACK, FULL = "#1a2648", "#5fb6ff", "#fbbc04"
BIG = "#9fd4ff"                       # the same data unpacked: same hue, 4x the volume
TRACE = "#2b3f6b"


def mix(a, b, t):
    a, b = np.array(to_rgb(a)), np.array(to_rgb(b))
    return tuple(a + (b - a) * t)


class Iso:
    """Isometric projection into cover units: screen = o + k * ((x - y) cos30, (x + y) / 2 + z)."""

    def __init__(self, ax, k, ox, oy):
        self.ax, self.k, self.ox, self.oy, self.items = ax, k, ox, oy, []

    def p(self, x, y, z):
        return (self.ox + self.k * (x - y) * C, self.oy + self.k * ((x + y) * S + z))

    def box(self, x, y, z, dx, dy, dz, col, alpha=1.0, edge=None, shade=(0.0, -0.28, -0.45), glow=0.0):
        self.items.append((x + y + dx + dy - 0.001 * z, (x, y, z, dx, dy, dz, col, alpha, edge, shade, glow)))

    def flat(self, pts, col, alpha=1.0, depth=1e9, z=0):
        self.items.append((depth, ("flat", pts, col, alpha, z)))

    def draw(self):
        for _, it in sorted(self.items, key=lambda t: -t[0]):
            if it[0] == "flat":
                _, pts, col, alpha, z = it
                self.ax.add_patch(Polygon([self.p(*q, z) for q in pts], closed=True, facecolor=col,
                                          lw=0, alpha=alpha, zorder=2))
                continue
            x, y, z, dx, dy, dz, col, alpha, edge, (st, sl, sr), glow = it
            P = self.p
            top = [P(x, y, z + dz), P(x + dx, y, z + dz), P(x + dx, y + dy, z + dz), P(x, y + dy, z + dz)]
            left = [P(x, y, z), P(x, y + dy, z), P(x, y + dy, z + dz), P(x, y, z + dz)]
            right = [P(x, y, z), P(x + dx, y, z), P(x + dx, y, z + dz), P(x, y, z + dz)]
            if glow:
                cx, cy = np.mean([q[0] for q in top]), np.mean([q[1] for q in top])
                for r, a in ((3.2, 0.05), (2.0, 0.08), (1.2, 0.12)):
                    self.ax.add_patch(Polygon([(cx + (q[0] - cx) * r, cy + (q[1] - cy) * r) for q in top],
                                              facecolor=col, lw=0, alpha=a * glow, zorder=3))
            for face, sh in ((left, sl), (right, sr), (top, st)):
                self.ax.add_patch(Polygon(face, closed=True, facecolor=pk.shade(col, sh) if sh else col,
                                          edgecolor=edge or "none", lw=0.4 if edge else 0, alpha=alpha,
                                          joinstyle="round", zorder=4))


def background(ax, gx=95, gy=48):
    yy, xx = np.mgrid[0:90:300j, 0:160:540j]
    base = np.array(to_rgb(BG_BOT)) * (1 - yy[..., None] / 90) + np.array(to_rgb(BG_TOP)) * (yy[..., None] / 90)
    g = np.exp(-(((xx - gx) / 60) ** 2 + ((yy - gy) / 38) ** 2))[..., None]
    img = base + (np.array(to_rgb(GLOW)) - base) * g * 0.55
    ax.imshow(np.clip(img, 0, 1), extent=(0, 160, 0, 90), origin="lower", zorder=0, aspect="auto",
              interpolation="bilinear")


def hbm_stack(iso, x, y, n=8, w=5.0, d=7.0, h=0.55, gap=0.12, col=HBM):
    iso.box(x - 0.3, y - 0.3, 0, w + 0.6, d + 0.6, 0.5, pk.shade(SUB, 0.12))
    for i in range(n):
        iso.box(x, y, 0.5 + i * (h + gap), w, d, h, pk.shade(col, 0.04 * i), edge=pk.shade(col, 0.35))
    iso.box(x + 0.2, y + 0.2, 0.5 + n * (h + gap), w - 0.4, d - 0.4, 0.25, pk.shade(col, 0.45))


def array_cells(iso, x0, y0, z, n, cell, lit_fn, gap=0.28, h=0.45):
    for i in range(n):
        for j in range(n):
            t = lit_fn(i, j)
            t = 0.0 if t < 0.3 else min(1.0, 0.45 + 0.55 * (t - 0.3) / 0.7)
            col = mix("#3b3a52", FULL, t) if t > 0 else CELL_OFF
            iso.box(x0 + i * cell, y0 + j * cell, z, cell - gap, cell - gap, h + 0.25 * t, col,
                    glow=0.9 * t if t > 0.55 else 0)


def passives(iso, x0, y0, x1, y1, step=2.2, seed=0):
    """Rows of small surface-mount parts along a rectangle's edges (board detail)."""
    rng = np.random.default_rng(seed)
    for x in np.arange(x0, x1, step):
        for y in (y0, y1):
            if rng.random() < 0.8:
                iso.box(x, y, 0, 0.9, 0.5, 0.35, "#3a4a6a" if rng.random() < 0.6 else "#8c7a5a")
    for y in np.arange(y0, y1, step):
        for x in (x0, x1):
            if rng.random() < 0.8:
                iso.box(x, y, 0, 0.5, 0.9, 0.35, "#3a4a6a" if rng.random() < 0.6 else "#8c7a5a")


def traces(iso, x0, y0, x1, y1, n, z, col="#26385e", w=0.18, seed=1):
    """Fine board traces: L-shaped strips between two edges."""
    rng = np.random.default_rng(seed)
    for k in range(n):
        y = y0 + (y1 - y0) * (k + 0.5) / n
        xm = x0 + (x1 - x0) * rng.uniform(0.3, 0.7)
        dy = rng.uniform(-1.5, 1.5)
        iso.flat([(x0, y - w), (xm, y - w), (xm, y + w), (x0, y + w)], col, depth=1e8, z=z)
        iso.flat([(xm - w, y), (xm + w, y), (xm + w, y + dy), (xm - w, y + dy)], col, depth=1e8, z=z)
        iso.flat([(xm, y + dy - w), (x1, y + dy - w), (x1, y + dy + w), (xm, y + dy + w)], col, depth=1e8, z=z)


def grow(iso, x, y, z, s0, glow=0.5):
    """Small -> mid -> full along +x, starting at x; returns the x just past the full tile."""
    for s, c in ((s0, PACK), (s0 * (1 + K) / 2, mix(PACK, BIG, 0.5)), (s0 * K, BIG)):
        tile(iso, x + s / 2, y, z, s, c, glow=glow)
        x += s + 0.18
    return x


def tile(iso, x, y, z, s, col, alpha=1.0, glow=0.0):
    iso.box(x - s / 2, y - s / 2, z, s, s, s, col, alpha=alpha, glow=glow, shade=(0.15, -0.22, -0.42))


def chip():
    """D: isometric package with HBM stacks; compact lane in front, clogged lane behind."""
    fig, ax, s = pk.cover_canvas("night")
    background(ax, 92, 46)
    iso = Iso(ax, 1.62, 64, 2)
    # board and package
    iso.box(-6, -6, -1.2, 66, 50, 1.2, pk.shade(SUB, -0.2))
    iso.box(0, 0, 0, 56, 40, 1.4, SUB, edge=pk.shade(SUB, 0.2))
    iso.box(24, 6, 1.4, 28, 28, 0.9, FRAME, shade=(0.05, -0.3, -0.5))
    iso.box(25.4, 7.4, 2.3, 25.2, 25.2, 0.35, DIE, shade=(0.08, -0.3, -0.45))
    # systolic array on the die: lit as a wavefront from the front-left edge (where the compact lane enters)
    n, cell = 10, 2.3
    x0, y0 = 26.5, 8.5

    def lit(i, j):
        if j >= 5:                       # rows fed by the clogged lane stay dark
            return max(0.0, 0.22 - 0.06 * (i + (j - 5)))
        return max(0.0, 1.0 - 0.07 * (i + 0.6 * j))
    array_cells(iso, x0, y0, 2.65, n, cell, lit)
    # HBM stacks on the left, outside the die
    for yy in (1.5, 9.0, 20.5, 28.0):
        hbm_stack(iso, 5.5, yy, n=7, w=5.5, d=6.2)
    passives(iso, -4, -4, 59, 43, seed=3)
    traces(iso, 1.0, 1.0, 5.0, 38.0, 9, 1.4)
    zl = 1.4
    # compact lane: second stack -> array edge; small packed tiles all the way, unpacked at the edge
    yl = 12.1
    iso.box(11.3, yl - 1.0, zl, 15.2, 2.0, 0.12, TRACE)
    for k in range(9):
        tile(iso, 12.0 + k * 1.05, yl, zl + 0.12, 0.9, PACK, glow=0.5)
    grow(iso, 21.6, yl, zl + 0.12, 0.9)
    # clogged lane: third stack; unpacked right at the stack, then full-size tiles bumper to bumper
    yc = 23.6
    iso.box(11.3, yc - 1.0, zl, 15.2, 2.0, 0.12, TRACE)
    x = grow(iso, 11.6, yc, zl + 0.12, 0.9, glow=0.2)
    while x < 25.6:
        tile(iso, x + 0.9 * K / 2, yc, zl + 0.12, 0.9 * K, pk.shade(BIG, -0.25))
        x += 0.9 * K + 0.06
    for dx in (0.4, 2.0):                 # a queue piled on top near the stack
        tile(iso, x - 13.0 + dx + 4.4, yc, zl + 0.12 + 0.9 * K, 0.9 * K, pk.shade(BIG, -0.3))
    iso.draw()
    return fig


def array():
    """E: close-up of the lit systolic array; small tiles arrive along the left edge and expand."""
    fig, ax, s = pk.cover_canvas("night")
    background(ax, 100, 40)
    iso = Iso(ax, 2.15, 90, 8)
    n, cell = 12, 2.6
    iso.box(-8, -2, -1.0, n * cell + 12, n * cell + 6, 1.0, DIE, shade=(0.06, -0.3, -0.45))

    def lit(i, j):                      # systolic wavefront entering from the left edge (x = 0 side)
        d = i + 0.35 * j
        return max(0.0, 1.0 - 0.085 * d) if d < 12 else 0.0
    array_cells(iso, 0, 0, 0, n, cell, lit, gap=0.32, h=0.5)
    # feed rail along the left edge (x < 0): small packed tiles streaming in from the back
    iso.box(-7.5, -1.5, 0, 3.0, n * cell + 4, 0.15, TRACE)
    for k in range(29):
        tile(iso, -6.0, n * cell + 1.6 - k * 1.13, 0.15, 0.85, PACK, glow=0.45)
    # at each row's entry, between the rail and the first cell, the tile unpacks: mid, then full size
    for r in range(n):
        yy = r * cell + cell / 2 - 0.16
        tile(iso, -2.85, yy, 0.2, 0.85 * (1 + K) / 2, mix(PACK, BIG, 0.5), glow=0.4)
        tile(iso, -1.0, yy, 0.2, 0.85 * K, BIG, glow=0.55)
    iso.draw()
    return fig


def split():
    """F: two identical chips side by side; fat jammed lane vs thin fast lane."""
    fig, ax, s = pk.cover_canvas("night")
    background(ax, 80, 45)

    def one(ox, compact):
        iso = Iso(ax, 1.65, ox, 15)
        iso.box(-2, -2, -0.8, 38, 28, 0.8, pk.shade(SUB, -0.2))
        iso.box(0, 0, 0, 34, 24, 1.2, SUB, edge=pk.shade(SUB, 0.2))
        iso.box(14, 3, 1.2, 18, 18, 0.8, FRAME, shade=(0.05, -0.3, -0.5))
        iso.box(15.1, 4.1, 2.0, 15.8, 15.8, 0.3, DIE, shade=(0.08, -0.3, -0.45))
        passives(iso, -1.5, -1.5, 35, 25, step=2.4, seed=5)
        n, cell = 7, 2.1
        x0, y0 = 16.0, 5.0

        def lit(i, j):
            if compact:
                return max(0.0, 1.0 - 0.06 * (i + j))
            return max(0.0, 0.8 - 0.32 * (i + j)) if i + j < 3 else 0.0
        array_cells(iso, x0, y0, 2.3, n, cell, lit, gap=0.26, h=0.4)
        hbm_stack(iso, 2.5, 7.5, n=7, w=4.6, d=9.0)
        yl, zl = 12.0, 1.2
        iso.box(7.4, yl - 0.9, zl, 8.7, 1.8, 0.1, TRACE)
        if compact:
            for k in range(6):
                tile(iso, 8.0 + k * 0.85, yl, zl + 0.1, 0.7, PACK, glow=0.45)
            grow(iso, 13.15, yl, zl + 0.1, 0.7)
        else:
            x = grow(iso, 7.6, yl, zl + 0.1, 0.7, glow=0.2)
            while x < 15.9:
                tile(iso, x + 0.7 * K / 2, yl, zl + 0.1, 0.7 * K, pk.shade(BIG, -0.25))
                x += 0.7 * K + 0.05
            for dx in (9.9, 11.1):
                tile(iso, dx, yl, zl + 0.1 + 0.7 * K, 0.7 * K, pk.shade(BIG, -0.3))
        iso.draw()
    one(25, False)
    one(121, True)
    return fig


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("D-chip", chip), ("E-array", array), ("F-split", split)):
        pk.save_cover(fn(), OUT / f"cover2-{name}.png")
        print(OUT / f"cover2-{name}.png")
