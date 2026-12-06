"""Part 3 cover candidates (code-drawn sketches). Idea: half-size weights pay off only when the
unpacking happens on the way to the compute, not before it.

  python analysis/cover_p3.py OUTDIR "<post title>"
"""
import math, sys, pathlib
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
import plotkit as pk

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "docs/figures/cover")
TITLE = sys.argv[2] if len(sys.argv) > 2 else "Slower Than int8: Making 4-bit Gemma 4 Pay Off on a TPU v5e"


def parcel(ax, x, y, w, h, col, z=3, alpha=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.6", facecolor=col,
                                lw=0, zorder=z, alpha=alpha))


def conveyor():
    """A: two belts. Above, small packed parcels pile up at an unpacking station and the belt after
    it runs half empty; below, the same parcels open on the belt and arrive full width."""
    fig, ax, s = pk.cover_canvas("mint")
    rng = np.random.default_rng(4)
    for y0, jam in ((50, True), (14, False)):
        ax.add_patch(Rectangle((-2, y0 - 1.6), 164, 1.6, color=s.ink2, lw=0, zorder=2))   # belt
        for k in range(0, 164, 6):
            ax.add_patch(Rectangle((k, y0 - 1.6), 0.5, 1.6, color=pk.shade(s.ink2, -0.3), lw=0, zorder=2))
        st = 78                      # station / compute block
        ax.add_patch(FancyBboxPatch((st, y0 - 2), 16, 22, boxstyle="round,pad=0,rounding_size=1.2",
                                    facecolor=pk.shade(s.line, -0.12), edgecolor=s.ink2, lw=1.2, zorder=4))
        if jam:
            x = st - 4.6
            for i in range(14):      # piled up before the station, stacked two high
                parcel(ax, x - (i // 2) * 4.6, y0 + (i % 2) * 4.4, 4, 4, s.ink2, alpha=0.9)
            for xx in (104, 136):    # a trickle after it: the big unpacked boxes, sparse
                parcel(ax, xx, y0, 12, 12, s.accent2, alpha=0.85)
        else:
            for i in range(9):       # small parcels flow in evenly
                parcel(ax, 6 + i * 7.6, y0, 4, 4, s.ink2, alpha=0.9)
            for i in range(3):       # full width after: unpacked inside the block
                parcel(ax, 98 + i * 20, y0, 12, 12, s.accent, alpha=0.95)
        pk.cover_label(ax, s, st + 8, y0 + 22.5, "unpack, then compute" if jam else "unpack inside compute",
                       size=10, ha="center", color=s.ink)
    pk.cover_message(ax, s, 10, 80, "half the bytes, unpacked on the way")
    return fig


def bits():
    """B: one bfloat16 number, drawn huge and cropped by the frame: the fixed bits of 128.0 and,
    in the last four places, a 4-bit code dropped straight into the mantissa."""
    fig, ax, s = pk.cover_canvas("indigo")
    pattern = "0100001100000000"
    cw, y0, h = 13.2, 30, 26
    x0 = 160 - 10 - 16 * cw          # cropped on the left: the sign and first exponent bits run off the frame
    for i, b in enumerate(pattern):
        code = i >= 12
        x = x0 + i * cw
        ax.add_patch(FancyBboxPatch((x + 0.6, y0), cw - 1.2, h, boxstyle="round,pad=0,rounding_size=1.0",
                                    facecolor=s.accent if code else pk.shade(s.bg, 0.12), lw=0, zorder=3))
        ax.text(x + cw / 2, y0 + h / 2, "q" if code else b, ha="center", va="center", fontsize=54,
                color=s.bg if code else s.ink2, fontfamily=pk.MONO, zorder=4)
    # a small packed nibble dropping into the four accent cells
    nx = x0 + 12 * cw + 2 * cw
    ax.add_patch(FancyArrowPatch((nx, y0 + h + 22), (nx, y0 + h + 3), arrowstyle="-|>", mutation_scale=18,
                                 color=s.ink, lw=1.6, zorder=4))
    pk.cover_label(ax, s, nx - 3, y0 + h + 19, "a 4-bit code", size=12, ha="right", color=s.ink)
    pk.cover_label(ax, s, x0 + 9 * cw, y0 - 7, "bfloat16 128.0", size=12, ha="center", color=s.ink2)
    pk.cover_message(ax, s, 10, 80, "the code becomes the float")
    return fig


def layers():
    """C: HBM, VMEM and the matrix unit as lifted isometric slabs; small packed tiles leave HBM and
    open into full tiles only on the slab next to the matrix unit."""
    fig, ax, s = pk.cover_canvas("night", glow=(96, 50))
    cx = 100
    slabs = [("HBM", 4, 46, 5, s.line), ("VMEM", 28, 30, 4, pk.shade(s.line, 0.15)), ("MXU", 49, 14, 5, s.accent)]
    for name, y, w, h, col in slabs:
        pk.iso_box(ax, cx, y, w, w, h, top=pk.shade(col, 0.25), left=pk.shade(col, -0.25), right=col)
        pk.cover_label(ax, s, cx + w * 0.87 + 4, y + w / 2 + h / 2, name, size=12, color=s.ink)
    c, sn = math.cos(math.radians(30)), math.sin(math.radians(30))
    rng = np.random.default_rng(2)
    for k in range(18):          # small packed tiles on HBM's top face
        u, v = rng.uniform(4, 40), rng.uniform(4, 40)
        x, y = cx + u * c - v * c, 4 + 5 + u * sn + v * sn
        pk.iso_box(ax, x, y, 2.4, 2.4, 1.2, top=pk.shade(s.accent2, 0.3), left=pk.shade(s.accent2, -0.3), right=s.accent2, zorder=5)
    for k in range(5):           # full tiles on VMEM's top face
        u, v = 3 + k * 5, 10 + (k % 2) * 7
        x, y = cx + u * c - v * c, 28 + 4 + u * sn + v * sn
        pk.iso_box(ax, x, y, 5, 5, 2.4, top=pk.shade(s.accent2, 0.45), left=pk.shade(s.accent2, -0.2), right=pk.shade(s.accent2, 0.1), zorder=6)
    ax.add_patch(FancyArrowPatch((cx - 30, 22), (cx - 22, 40), arrowstyle="-|>", mutation_scale=14,
                                 color=s.ink2, lw=1.2, zorder=4, connectionstyle="arc3,rad=-0.2"))
    pk.cover_message(ax, s, 10, 80, "4 bits through memory,\nunpacked at the last step")
    return fig


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, f in (("cover-conveyor", conveyor), ("cover-bits", bits), ("cover-layers", layers)):
        fig = f(); paths.append(pk.save_cover(fig, OUT / f"{name}.png"))
    print(pk.contact_sheet(paths, OUT / "sheet.png", title=TITLE))
