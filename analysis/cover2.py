"""Part 1 cover candidates, round 2 (1600 x 900, no dark pair): "same 4 bits, different scale".

MXFP4 and NVFP4 store the same E2M1 codes; what differs is the block scale: E8M0 can only take
powers of two, E4M3 takes eight steps per doubling. Each cover draws two identical blocks of 4-bit
codes (an example pattern) and puts the difference only in the scale: a coarse ruler against a
fine one. Tick positions are the real representable scale values between 1 and 8.

    python analysis/cover2.py OUTDIR
"""
import dataclasses, pathlib, sys

import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

import plotkit as pk

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "docs/figures/cover")
POW2 = [1, 2, 4, 8]
E4M3 = sorted({2 ** e * (1 + m / 8) for e in range(3) for m in range(8)} | {8})
CODES = np.random.default_rng(7).integers(0, 8, size=(4, 8))  # one example block, drawn twice


def block(ax, s, x, y, w, h, color, rows=4, cols=8):
    """A block of 4-bit codes: a grid of cells, darker for larger codes (same pattern every time)."""
    cw, ch = w / cols, h / rows
    for r in range(rows):
        for c in range(cols):
            a = 0.25 + 0.75 * CODES[r % 4, c % 8] / 7
            ax.add_patch(FancyBboxPatch((x + c * cw + 0.35, y + r * ch + 0.35), cw - 0.7, ch - 0.7,
                                        boxstyle="round,pad=0,rounding_size=0.5",
                                        facecolor=pk.mix(s.bg, color, a), lw=0, zorder=4))


def ruler(ax, s, x, y, w, h, ticks, body, tick, lw=1.6):
    """A strip with ticks at the given scale values, 1..8 on a log axis (one doubling = w/3)."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                facecolor=body, lw=0, zorder=2))
    for v in ticks:
        tx = x + 2 + (w - 4) * np.log2(v) / 3
        big = v in POW2
        ax.plot([tx, tx], [y + h, y + h - (h * 0.7 if big else h * 0.42)], color=tick, lw=lw,
                solid_capstyle="butt", zorder=3)


def tapes(surface="night", glow=(118, 40)):
    """A: two identical blocks, each sitting on its own measuring tape."""
    fig, ax, s = pk.cover_canvas(surface, glow=glow)
    for x0, ticks, name, col in ((14, POW2, "MXFP4", s.ink2), (86, E4M3, "NVFP4", s.accent)):
        block(ax, s, x0 + 4, 34, 52, 26, s.ink)
        ruler(ax, s, x0, 18, 60, 11, ticks, pk.shade(s.line, 0.0), col, lw=2.2)
        pk.cover_label(ax, s, x0 + 30, 11, name, size=17, ha="center", color=s.ink)
    pk.cover_message(ax, s, 10, 80, "same codes, a coarse ruler and a fine one")
    return fig


def balance():
    """B: a level balance, one identical block on each pan; only the scale tags hanging below differ."""
    fig, ax, s = pk.cover_canvas("signal")
    cx = 80
    ax.add_patch(Polygon([[cx - 5, 8], [cx + 5, 8], [cx, 58]], closed=True, facecolor=s.ink, lw=0, zorder=2))
    ax.plot([cx - 54, cx + 54], [58, 58], color=s.ink, lw=4, solid_capstyle="round", zorder=3)
    ax.add_patch(Circle((cx, 58), 1.8, facecolor=s.ink, lw=0, zorder=4))
    for px, ticks, name, col in ((cx - 50, POW2, "MXFP4", s.ink2), (cx + 50, E4M3, "NVFP4", s.ink)):
        for dx in (-16, 16):
            ax.plot([px, px + dx], [58, 51.6], color=s.ink, lw=1.4, zorder=2)
        ax.plot([px - 19, px + 19], [36, 36], color=s.ink, lw=3, solid_capstyle="round", zorder=3)
        block(ax, s, px - 16, 37.2, 32, 14, s.ink)
        ax.plot([px, px], [36, 27], color=s.ink, lw=1.0, zorder=2)
        ruler(ax, s, px - 11, 18, 22, 9, ticks, s.ink, s.bg, lw=1.3)
        pk.cover_label(ax, s, px, 11, name, size=17, ha="center", color=s.ink)
    pk.cover_message(ax, s, 10, 80, "equal weights, different tags")
    return fig


def loupe():
    """C: twin blocks with a small tag each; two loupes magnify the tags: coarse ticks against fine."""
    fig, ax, s = pk.cover_canvas("ink")
    for bx, lx, ticks, name, col in ((22, 44, POW2, "MXFP4", s.ink2), (98, 116, E4M3, "NVFP4", s.accent)):
        block(ax, s, bx, 48, 40, 18, s.ink)
        ax.add_patch(Rectangle((bx + 34, 44.5), 6, 3, facecolor=col, lw=0, zorder=4))
        pk.cover_label(ax, s, bx, 41, name, size=17, color=s.ink)
        r = 15
        ax.add_patch(Circle((lx, 21), r, facecolor="none", edgecolor=s.ink2, lw=2.2, zorder=5))
        ax.plot([bx + 37, lx - 5], [44.5, 21 + r - 0.5], color=s.line, lw=1.0, ls=(0, (2, 2)), zorder=2)
        ruler(ax, s, lx - 12, 15.5, 24, 11, ticks, pk.shade(s.line, 0.0), col, lw=2.0)
    pk.cover_message(ax, s, 10, 80, "twins, until you read the tag")
    return fig


# Round 3: cover A on three surfaces. The fine ruler takes each surface's accent.
FOG = dataclasses.replace(pk.SURFACES["paper"], name="fog", bg="#eceef3", ink="#15161c", ink2="#5a5d6b",
                          line="#cfd3de", accent="#4f46e5", glow=None)   # cool off-white, indigo ruler
DEEPSEA = dataclasses.replace(pk.SURFACES["night"], name="deepsea", bg="#0b2326", ink="#eef6f5",
                              ink2="#93b3b0", line="#1d3d41", accent="#ff9f5a", glow="#13464a")  # dark teal, amber ruler


def variants(out=OUT):
    paths = []
    for name, surf, glow in (("night", "night", (118, 40)), ("fog", FOG, None), ("deepsea", DEEPSEA, (118, 40))):
        p = out / f"cover3-{name}.png"; pk.save_cover(tapes(surf, glow), p); paths.append(p)
    return pk.contact_sheet(paths, out / "sheet3.png", title="MXFP4 vs NVFP4: The Scale Is the Format")


if __name__ == "__main__" and "--variants" in sys.argv:
    OUT = pathlib.Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); print(variants(OUT)); sys.exit()

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, fn in (("cover2-tapes", tapes), ("cover2-balance", balance), ("cover2-loupe", loupe)):
        p = OUT / f"{name}.png"; pk.save_cover(fn(), p); paths.append(p)
    print(pk.contact_sheet(paths, OUT / "sheet2.png", title="MXFP4 vs NVFP4: The Scale Is the Format"))
