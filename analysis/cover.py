"""Part 1 cover candidates (1600 x 900, no dark pair).

The idea: a power-of-two block scale can land up to 2x away from where the block needs it, so the
block's 4-bit levels are partly wasted; a scale with a few mantissa bits lands close. The values
drawn are an example block, labelled so; the element levels are the real E2M1 levels.

    python analysis/cover.py OUTDIR
"""
import math, pathlib, sys

import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

import plotkit as pk

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "docs/figures/cover")
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def rulers():
    """A: two rulers over one octave of scale values: E8M0 ticks only at 1 and 2, E4M3 ticks every
    1/8. The scale the block needs (example) falls in E8M0's empty octave and next to an E4M3 tick."""
    fig, ax, s = pk.cover_canvas("blueprint", glow=(96, 40))
    pk.cover_grid(ax, s, step=5, major=4)
    x0, x1 = 22, 146
    X = lambda v: x0 + (v - 1) * (x1 - x0)  # value in [1, 2] -> x
    need = 1.41
    for y, ticks, name, hi in ((46, [1, 2], "power of two (E8M0)", True),
                               (24, [1 + k / 8 for k in range(9)], "3 mantissa bits (E4M3)", False)):
        ax.plot([x0, x1], [y, y], color=s.ink, lw=1.4, zorder=3)
        for t in ticks:
            ax.plot([X(t)] * 2, [y, y + (6 if t in (1, 2) else 4)], color=s.ink, lw=1.4, zorder=3)
        pk.cover_label(ax, s, x0, y + 11, name, size=11, color=s.ink)
        near = min(ticks, key=lambda t: abs(t - need)) if not hi else 2
        ax.add_patch(Rectangle((min(X(need), X(near)), y + 1.2), abs(X(near) - X(need)), 2.4,
                               facecolor=s.accent, lw=0, zorder=4))
    ax.plot([X(need)] * 2, [16, 60], color=s.accent2, lw=1.6, ls=(0, (3, 2)), zorder=5)
    pk.cover_label(ax, s, X(need) + 2, 60, "the scale this block needs (example)", size=10, color=s.ink)
    for v, t in ((1, "1x"), (1.5, "1.5x"), (2, "2x")):
        pk.cover_label(ax, s, X(v), 15, t, size=10, ha="center", color=s.ink2)
    pk.cover_message(ax, s, 10, 76, "a power of two lands far\nfrom what the block needs")
    return fig


def levels():
    """B: one block of 16 weights on the real E2M1 levels, twice. With a power-of-two scale (left)
    the block's largest weight lands at 4 of 6 and the top level is never used; with an E4M3 scale
    (right) it lands on 6."""
    fig, ax, s = pk.cover_canvas("indigo")
    rng = np.random.default_rng(3)
    w = rng.standard_normal(16); w = w / np.abs(w).max()
    y0, h = 14, 58
    Y = lambda v: y0 + (v / 6) * h
    for cx, top, name in ((44, 4.2, "power-of-two scale"), (116, 6.0, "8-bit float scale")):
        for lv in E2M1:
            ax.plot([cx - 30, cx + 30], [Y(lv)] * 2, color=s.line, lw=1.0, zorder=2)
        if top < 6:
            ax.add_patch(Rectangle((cx - 30, Y(top) + 0.8), 60, Y(6) - Y(top), facecolor=s.accent2, alpha=0.28, lw=0, zorder=1))
            pk.cover_label(ax, s, cx, (Y(top) + Y(6)) / 2 + 0.6, "never used", size=10, ha="center", color=s.ink)
        for i, v in enumerate(np.abs(w)):
            q = min(E2M1, key=lambda l: abs(l - v * top))
            x = cx - 27 + i * 3.6
            ax.plot([x, x], [Y(0), Y(q)], color=s.accent if q >= 4 else s.ink, lw=3.2, solid_capstyle="round", zorder=3)
        pk.cover_label(ax, s, cx, y0 - 5, name, size=11, ha="center", color=s.ink)
    pk.cover_label(ax, s, 9, Y(6), "6", size=9, color=s.ink2)
    pk.cover_label(ax, s, 9, Y(0), "0", size=9, color=s.ink2)
    pk.cover_message(ax, s, 10, 84, "same 4 bits, fewer levels in use")
    return fig


def strip():
    """C: a row of weight blocks along a matrix row, each with its scale cell; the scale cells of a
    power-of-two row sit on few heights, the E4M3 row follows the blocks (example magnitudes)."""
    fig, ax, s = pk.cover_canvas("ink")
    rng = np.random.default_rng(7)
    amax = np.exp(rng.normal(0, 0.45, 12))
    for row, (y, name, rnd) in enumerate(((52, "E4M3 scales", lambda a: a),
                                           (16, "E8M0 scales", lambda a: 2 ** np.ceil(np.log2(a)))) ):
        for k, a in enumerate(amax):
            x = 10 + k * 11.8
            for j in range(16):
                ax.add_patch(Rectangle((x + (j % 4) * 2.4, y + (j // 4) * 2.4), 2.0, 2.0,
                                       facecolor=s.line, lw=0, zorder=2))
            sc = rnd(a)
            ax.add_patch(Rectangle((x + 1.5, y + 11), 6.5, sc * 6, facecolor=s.accent if row == 1 else s.accent2,
                                   lw=0, zorder=3, alpha=0.95))
            if row == 1:
                ax.add_patch(Rectangle((x + 1.5, y + 11), 6.5, a * 6, facecolor="none", edgecolor=s.ink2, lw=0.9, ls=(0, (2, 1.5)), zorder=4))
        pk.cover_label(ax, s, 10, y - 4, name, size=11, color=s.ink)
    pk.cover_message(ax, s, 150, 84, "each block of 16 gets its own scale", ha="right")
    return fig


if __name__ == "__main__":
    paths = []
    for f in (rulers, levels, strip):
        paths.append(pk.save_cover(f(), OUT / f"cover-{f.__name__}.png"))
    print(pk.contact_sheet(paths, OUT / "sheet.png",
                           title="The Scale Is the Format: Designing 4-bit Weights with Gemma 4 on a TPU v5e"))
