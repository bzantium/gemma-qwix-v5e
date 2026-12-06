"""Part 2 cover candidates (1600 x 900, no dark pair): a few loud input channels, spread by a rotation.

Every candidate draws the same real operation on one example activation vector: 64 channels, two
of them about 40x louder than the rest (the measured kind of outlier, in schematic proportion),
multiplied by a 64 x 64 Hadamard matrix (the rotation the post uses, in miniature). No numbers on
the cover; the one message line adds what the title doesn't: the spread pays only when GPTQ does the
rounding.

    python analysis/cover_p2.py OUTDIR
"""
import math, pathlib, sys

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle, Wedge

import plotkit as pk

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "docs/figures/cover")
W, H = 160, 90
N = 64
MSG = "spread the spikes, then let GPTQ round"


def hadamard(n):
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(n)


RNG = np.random.default_rng(5)
X = RNG.normal(0, 1, N) * 0.6
LOUD = [13, 44]
X[LOUD] = [26.0, -22.0]
XR = hadamard(N) @ X  # same energy, spread over every channel


def levels(ax, x0, x1, ymid, half, n, color, lw=0.6, alpha=0.9):
    """The 16 steps of a 4-bit grid as faint horizontal rules over [ymid - half, ymid + half]."""
    for k in range(n):
        y = ymid - half + 2 * half * k / (n - 1)
        ax.plot([x0, x1], [y, y], color=color, lw=lw, alpha=alpha, zorder=1, solid_capstyle="butt")


# ---------- A: blueprint, the step ladder before and after ----------

def cand_a():
    fig, ax, s = pk.cover_canvas("blueprint", glow=(80, 45))
    panels = [(12, 72, X, "before"), (88, 148, XR, "after")]
    ymid, half = 40, 26
    for x0, x1, v, name in panels:
        amax = np.abs(v).max()
        step = 2 * amax / 15
        levels(ax, x0 - 1, x1 + 1, ymid, half, 16, s.line, lw=0.8)
        bw = (x1 - x0) / N
        q = np.round(v / step) * step  # round to the nearest of the 16 steps
        for i, (a, b) in enumerate(zip(v, q)):
            h = a / amax * half
            hq = b / amax * half
            loud = name == "before" and i in LOUD
            col = s.accent if loud else s.ink2
            ax.add_patch(Rectangle((x0 + i * bw + bw * 0.15, ymid), bw * 0.7, h, color=col, lw=0, zorder=3, alpha=0.95))
            if not loud:
                ax.plot([x0 + i * bw + bw * 0.1, x0 + i * bw + bw * 0.9], [ymid + hq] * 2, color=s.accent2, lw=1.1, zorder=4)
        pk.cover_label(ax, s, x0, ymid - half - 6, name, size=10)
    ax.add_patch(FancyArrowPatch((75, ymid), (85, ymid), arrowstyle="-|>", mutation_scale=16, color=s.ink, lw=1.4, zorder=5))
    pk.cover_message(ax, s, 12, 80, MSG)
    return fig


# ---------- B: ink, a channel field with two bright columns, then an even wash ----------

def cand_b():
    fig, ax, s = pk.cover_canvas("ink")
    rows = 18
    base = np.abs(RNG.normal(0, 1, (rows, N))) * 0.25 + 0.15
    def field(x0, vals, accent_cols):
        cw = 70 / N
        for r in range(rows):
            for c in range(N):
                v = min(vals[c] * base[r, c] / vals.max() * 3.0 + 0.08, 1.0)
                col = s.accent2 if c in accent_cols else s.accent
                small = v <= 0.18
                ax.add_patch(Rectangle((x0 + c * cw, 14 + r * 3.2), cw * 0.78, 2.6, color=s.ink2 if small else col,
                                       alpha=0.22 if small else float(np.clip(v, 0.3, 1)), lw=0, zorder=2))
    field(8, np.abs(X), LOUD)
    field(82, np.abs(XR), [])
    ax.add_patch(FancyArrowPatch((77.5, 42), (81.5, 42), arrowstyle="-|>", mutation_scale=20, color=s.ink, lw=1.2, zorder=5))
    pk.cover_message(ax, s, 10, 80, MSG)
    return fig


# ---------- C: night, a disc turning one spike into an even ring ----------

def cand_c():
    fig, ax, s = pk.cover_canvas("night", glow=(110, 42))
    cx, cy, r0 = 112, 40, 14
    ax.add_patch(Circle((cx, cy), r0, facecolor="none", edgecolor=s.line, lw=1.2, zorder=2))
    for i, v in enumerate(XR):  # rotated vector as an even ring of spokes
        a = 2 * math.pi * i / N
        L = abs(v) * 2.2
        ax.plot([cx + r0 * math.cos(a), cx + (r0 + L) * math.cos(a)], [cy + r0 * math.sin(a), cy + (r0 + L) * math.sin(a)],
                color=s.accent2, lw=1.6, zorder=3, solid_capstyle="round")
    lx, ly = 22, 40  # original vector as a row of spokes on a line, two of them leaving the frame
    for i, v in enumerate(X):
        x = lx + i * 0.85
        L = v * 1.1
        loud = i in LOUD
        ax.plot([x, x], [ly, ly + L], color=s.accent if loud else s.ink2, lw=2.2 if loud else 1.4, zorder=3,
                solid_capstyle="round")
    ax.add_patch(Wedge((cx, cy), r0 - 3, 30, 300, width=0.9, color=s.ink2, zorder=3))
    ax.add_patch(FancyArrowPatch((84, 40), (93, 40), arrowstyle="-|>", mutation_scale=14, color=s.ink, lw=1.3, zorder=5))
    pk.cover_message(ax, s, 10, 80, MSG)
    return fig


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, f in [("p2-ladder", cand_a), ("p2-field", cand_b), ("p2-disc", cand_c)]:
        paths.append(pk.save_cover(f(), OUT / f"cover-{name}.png"))
    print(pk.contact_sheet(paths, OUT / "sheet-p2.png", title="The Cause Was a Few Loud Channels; the Cure Was a Rotation"))


if __name__ == "__main__":
    main()
