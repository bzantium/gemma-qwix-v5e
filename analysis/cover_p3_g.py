"""Part 3 cover, graphic versions of the photoreal F' round (owner 2026-12-07: "실사말고 다시 그래픽으로도").

Two identical packages side by side, drawn in code (isometric, Google Cloud TPU illustration style):
board with traces and vias, package substrate with a stiffener frame, interposer, two memory stacks
as layered dies with a lane between them, a copper pad, and the compute die as a grid of cells.

Right package: small packed tiles in tidy rows all the way to the die; they become full-size slabs
(4x the volume) only at the die's edge, and the die is lit. Left package, three flavours, the die dark:

  L1 queue    full-size slabs in one file, bumper to bumper, from the far end of the memory lane to
              the die's edge; only the first reaches it
  L2 wedge    one slab too wide for the lane, seated at its mouth against both stacks; a short line
              waits behind it
  L3 sparse   three full-size slabs, far apart

Tiles are rounded ceramic slabs with a rim highlight and a soft contact shadow. No text, labels or
numbers.

  python analysis/cover_p3_g.py OUTDIR
"""
import math, pathlib, sys

import numpy as np
from matplotlib.patches import Polygon

import plotkit as pk

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from cover_p3_v2 import Iso, mix, array_cells, background, C, S  # noqa: E402

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "docs/figures/cover")
K = 4 ** (1 / 3)

SUB, SUB2, FRAME, INTER = "#1d2b49", "#16223c", "#a9b4c8", "#121c34"
HBM, COPPER, DIE = "#3b4b6e", "#9a6a52", "#0c1430"
PACK, BIG, BIGL = "#5fb6ff", "#9fd4ff", "#8cc0ee"   # BIGL: the left package's slabs, a touch calmer


class Iso2(Iso):
    """Iso with callback items, so rounded slabs sort with the boxes."""

    def call(self, depth, fn):
        self.items.append((depth, ("fn", fn)))

    def draw(self):
        fns = [it for it in self.items if it[1][0] == "fn"]
        rest = [it for it in self.items if it[1][0] != "fn"]
        allit = sorted(rest + fns, key=lambda t: -t[0])
        for depth, it in allit:
            if it[0] == "fn":
                it[1]()
            elif it[0] == "flat":
                _, pts, col, alpha, z = it
                self.ax.add_patch(Polygon([self.p(*q, z) for q in pts], closed=True, facecolor=col, lw=0,
                                          alpha=alpha, zorder=4))
            else:
                self.items = [(depth, it)]
                Iso.draw(self)
        self.items = []


def outline(x0, y0, x1, y1, r, n=7):
    """Rounded rectangle as (points, normal angle in degrees), counterclockwise from +x."""
    q = [((x1 - r, y1 - r), 0), ((x0 + r, y1 - r), 90), ((x0 + r, y0 + r), 180), ((x1 - r, y0 + r), 270)]
    pts = []
    for (cx, cy), a in q:
        for t in np.linspace(a, a + 90, n):
            pts.append((cx + r * math.cos(math.radians(t)), cy + r * math.sin(math.radians(t)), t))
    return pts


def slab(iso, x, y, z, s, col, h=None, sy=None, shadow=0.55, glow=0.0, bias=0.0):
    """A rounded ceramic slab centred at (x, y), side s (sy across), height h, sitting on z."""
    sy = sy or s
    h = h if h is not None else 0.5 * s
    x0, y0, x1, y1 = x - s / 2, y - sy / 2, x + s / 2, y + sy / 2
    r = 0.22 * min(s, sy)
    ax, P = iso.ax, iso.p

    def draw():
        # contact shadow: toward the front right (light from the back left), soft
        for e, a in ((0.55, 0.05), (0.35, 0.07), (0.18, 0.1), (0.05, 0.14)):
            o = outline(x0 - e + 0.12, y0 - e - 0.3, x1 + e + 0.12, y1 + e - 0.3, r + e)
            ax.add_patch(Polygon([P(px, py, z + 0.01) for px, py, _ in o], facecolor="#02060f", lw=0,
                                 alpha=a * shadow / 0.55, zorder=4))
        if glow:
            o = outline(x0 - 0.6, y0 - 0.6, x1 + 0.6, y1 + 0.6, r + 0.6)
            for g, a in ((1.0, 0.06), (0.5, 0.1)):
                o = outline(x0 - g, y0 - g, x1 + g, y1 + g, r + g)
                ax.add_patch(Polygon([P(px, py, z + h) for px, py, _ in o], facecolor=col, lw=0,
                                     alpha=a * glow, zorder=4))
        o = outline(x0, y0, x1, y1, r)
        for lo, hi, sh in ((135, 225, -0.3), (225, 315, -0.48)):      # the two visible flanks
            band = [p for p in o if lo <= p[2] <= hi]
            poly = [P(px, py, z + h) for px, py, _ in band] + [P(px, py, z) for px, py, _ in band[::-1]]
            ax.add_patch(Polygon(poly, facecolor=pk.shade(col, sh), lw=0, zorder=4, joinstyle="round"))
        ax.add_patch(Polygon([P(px, py, z + h) for px, py, _ in o], facecolor=pk.shade(col, 0.35), lw=0,
                             zorder=4))                                 # rim (bevel catching light)
        i = 0.07 * min(s, sy)
        oi = outline(x0 + i, y0 + i, x1 - i, y1 - i, max(r - i, 0.01))
        ax.add_patch(Polygon([P(px, py, z + h) for px, py, _ in oi], facecolor=col, lw=0, zorder=4))
        hl = outline(x0 + 2 * i, y0 + 0.45 * sy, x1 - 3 * i, y1 - 1.6 * i, max(r - 2 * i, 0.01))
        ax.add_patch(Polygon([P(px, py, z + h) for px, py, _ in hl], facecolor="white", lw=0, alpha=0.13,
                             zorder=4))                                 # soft sheen toward the light
        back = [p for p in o if 60 <= p[2] <= 200]
        ax.plot([P(px, py, z + h)[0] for px, py, _ in back], [P(px, py, z + h)[1] for px, py, _ in back],
                color="white", alpha=0.55, lw=0.6, solid_capstyle="round", zorder=4)
    iso.call(x + y + (s + sy) / 2 - 0.001 * z - bias, draw)


def stack(iso, x, y, w, d, n=5):
    """A memory stack: base, n thin dies with lighter edges, a cap."""
    iso.box(x - 0.2, y - 0.2, 1.4, w + 0.4, d + 0.4, 0.25, pk.shade(SUB, 0.1))
    for i in range(n):
        iso.box(x, y, 1.65 + i * 0.36, w, d, 0.27, pk.shade(HBM, -0.05 + 0.04 * i), edge=pk.shade(HBM, 0.38),
                shade=(0.05, -0.25, -0.42))
    iso.box(x + 0.15, y + 0.15, 1.65 + n * 0.36, w - 0.3, d - 0.3, 0.15, pk.shade(HBM, 0.3),
            shade=(0.1, -0.2, -0.4))


FD = 49.0          # draw depth for flat parts: after the interposer (49.4), before the die frame (47.6)
LANE = 11.0        # the memory lane (between the two stacks) and the middle row


def package(iso, lit):
    """One package; lit(i, j) -> 0..1 for the die cells. Returns z of the pad and die tops."""
    iso.box(-1.0, -1.0, 0, 32.0, 24.0, 1.0, SUB, edge=pk.shade(SUB, 0.18))             # substrate
    for (x, y, dx, dy) in ((-0.5, -0.5, 31.0, 0.8), (-0.5, 22.2, 31.0, 0.8),          # stiffener frame
                           (-0.5, 0.3, 0.8, 21.9), (29.7, 0.3, 0.8, 21.9)):
        iso.box(x, y, 1.0, dx, dy, 0.5, FRAME, shade=(0.08, -0.25, -0.45))
    iso.box(1.2, 1.4, 1.0, 27.6, 19.2, 0.4, INTER, shade=(0.05, -0.3, -0.45))          # interposer
    iso.flat([(1.6, LANE - 2.2), (6.6, LANE - 2.2), (6.6, LANE + 2.2), (1.6, LANE + 2.2)],
             pk.shade(COPPER, -0.2), depth=FD, z=1.41)                                 # memory lane
    iso.flat([(6.6, 2.4), (13.4, 2.4), (13.4, 19.6), (6.6, 19.6)], COPPER, depth=FD, z=1.41)
    for k in range(14):                                                              # brushed lines
        yk = 2.7 + k * 1.24
        iso.flat([(6.8, yk), (13.2, yk), (13.2, yk + 0.06), (6.8, yk + 0.06)], pk.shade(COPPER, 0.1),
                 depth=FD - 0.1, z=1.42)
    for k in range(9):                                                               # micro-bump rows
        xk = 14.2 + k * 1.6
        iso.flat([(xk, 2.0), (xk + 0.1, 2.0), (xk + 0.1, 3.0), (xk, 3.0)], "#2a3d66", depth=FD - 0.1, z=1.41)
    stack(iso, 2.0, 2.4, 4.4, 6.4)
    stack(iso, 2.0, 13.2, 4.4, 6.4)
    iso.box(13.8, 3.4, 1.4, 15.2, 15.2, 0.6, pk.shade(DIE, 0.25), shade=(0.08, -0.3, -0.45))  # die frame
    iso.box(14.3, 3.9, 2.0, 14.2, 14.2, 0.2, DIE, shade=(0.08, -0.3, -0.45))
    array_cells(iso, 14.8, 4.4, 2.2, 6, 2.2, lit, gap=0.3, h=0.35)
    return 1.42, 2.2


def board(ax):
    """Board detail outside the packages: faint traces and vias in screen space."""
    rng = np.random.default_rng(7)
    for k in range(26):
        y = rng.uniform(4, 88)
        x0 = rng.uniform(-10, 150)
        L1, L2 = rng.uniform(6, 24), rng.uniform(4, 18)
        xs = [x0, x0 + L1, x0 + L1 + 3, x0 + L1 + 3 + L2]
        ys = [y, y, y + 3 * rng.choice([-1, 1]) * 0.577 * 1.7, None]
        ys[3] = ys[2]
        ax.plot(xs, ys, color="#21407a", lw=0.7, alpha=0.55, zorder=1, solid_capstyle="round")
        ax.add_patch(Polygon([(xs[3] - 0.5, ys[3] - 0.3), (xs[3] + 0.5, ys[3] - 0.3), (xs[3] + 0.5, ys[3] + 0.3),
                              (xs[3] - 0.5, ys[3] + 0.3)], facecolor="#2f5596", lw=0, alpha=0.6, zorder=1))


P0 = 1.4                       # packed tile side; a full-size slab has 4x the volume
P1 = P0 * K


def right_side(iso, zp, zd):
    for yr in (LANE - 5.0, LANE, LANE + 5.0):
        for k in range(3):
            slab(iso, 7.6 + k * 1.95, yr, zp, P0, PACK, shadow=0.45, glow=0.35)
        slab(iso, 15.7, yr, zd + 0.62, P1, BIG, shadow=0.55, glow=0.45, bias=4)
    for k in range(2):                                         # the memory lane feeds the middle row
        slab(iso, 3.1 + k * 1.95, LANE, zp, P0, PACK, shadow=0.45, glow=0.35)


def left_side(iso, zp, zd, kind):
    if kind == "queue":
        slab(iso, 15.7, LANE, zd + 0.4, P1, BIGL, shadow=0.6, bias=4)   # the one at the die's edge
        for x in (12.0, 9.65, 7.3, 4.95, 2.6):                            # the rest wait on the copper
            slab(iso, x, LANE, zp, P1, BIGL, shadow=0.6)
    elif kind == "wedge":
        slab(iso, 8.2, LANE, zp, 2.4, BIGL, h=1.1, sy=5.6, shadow=0.75)  # wider than the lane, at its mouth
        for x in (5.1, 2.8):
            slab(iso, x, LANE, zp, P1, BIGL, shadow=0.6)
    elif kind == "sparse":
        for x, y in ((3.6, LANE), (9.4, LANE), (11.6, LANE + 5.0)):
            slab(iso, x, y, zp, P1, BIGL, shadow=0.6)


def lit_on(i, j):
    return max(0.0, 1.0 - 0.06 * (i + 0.8 * j))


def lit_off(i, j):
    return 0.0


def cover(kind):
    fig, ax, _ = pk.cover_canvas("night")
    background(ax, 82, 46)
    board(ax)
    for ox, right in ((35, False), (115, True)):
        iso = Iso2(ax, 1.68, ox, 21)
        zp, zd = package(iso, lit_on if right else lit_off)
        (right_side(iso, zp, zd) if right else left_side(iso, zp, zd, kind))
        iso.draw()
    return fig


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for i, kind in enumerate(("queue", "wedge", "sparse"), 1):
        p = OUT / f"cover2-G-L{i}-{kind}.png"
        pk.save_cover(cover(kind), p)
        print(p)
