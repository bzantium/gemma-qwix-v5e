"""Part 1 cover candidates, round 4 (1600 x 900, no dark pair): same 4 bits, different scale.

Physical objects on real surfaces. Each cover holds two identical blocks of 4-bit codes (one example
pattern, drawn twice) and puts the difference only in the instrument that reads their scale: coarse
marks at doublings only (E8M0, MXFP4) against eight marks per doubling (E4M3, NVFP4), both over the
same three doublings on a log axis. No message line, no numbers; the only words are the two names,
written on the objects.

    python analysis/cover4.py OUTDIR
"""
import math, pathlib, sys

import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle, Wedge

import plotkit as pk

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "docs/figures/cover")
W, H = 160, 90
POW2 = [1, 2, 4, 8]
FINE = sorted({2 ** e * (1 + m / 8) for e in range(3) for m in range(8)} | {8})
CODES = np.random.default_rng(7).integers(0, 8, size=(4, 8))
RNG = np.random.default_rng(11)
HAND = "Ubuntu"


# ---------- textures (whole-frame images) ----------

def _grid(res_y, res_x, h=360, w=640, seed=0):
    """Smooth value noise: a random res grid bilinearly upsampled to h x w, in [0, 1]."""
    g = np.random.default_rng(seed).random((res_y + 1, res_x + 1))
    yi, xi = np.linspace(0, res_y, h), np.linspace(0, res_x, w)
    y0, x0 = np.floor(yi).astype(int).clip(0, res_y - 1), np.floor(xi).astype(int).clip(0, res_x - 1)
    fy, fx = (yi - y0)[:, None], (xi - x0)[None, :]
    fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
    a, b = g[y0][:, x0], g[y0][:, x0 + 1]
    c, d = g[y0 + 1][:, x0], g[y0 + 1][:, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def _rgb(hexc):
    hexc = hexc.lstrip("#"); return np.array([int(hexc[i:i + 2], 16) / 255 for i in (0, 2, 4)])


def _light(img, cx, cy, r, gain=0.35, vign=0.45):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    X, Y = xx / w * W, (1 - yy / h) * H
    d = np.sqrt((X - cx) ** 2 + ((Y - cy) * 1.25) ** 2) / r
    lamp = np.exp(-d ** 2) * gain
    vig = 1 - vign * np.clip(np.sqrt(((X - 80) / 95) ** 2 + ((Y - 45) / 60) ** 2) - 0.35, 0, 1)
    return np.clip(img * (vig + lamp)[..., None], 0, 1)


def walnut():
    h, w = 450, 800
    n1, n2 = _grid(3, 5, h, w, 1), _grid(12, 4, h, w, 2)
    yy, xx = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    band = np.sin((yy * 14 + n1 * 2.2 + 0.25 * np.sin(xx * 2.3)) * math.pi * 2) * (0.6 + 0.4 * _grid(2, 6, h, w, 9))
    fine = np.sin((yy * 260 + n2 * 9 + n1 * 30) * math.pi)
    streak = RNG.standard_normal((h, 1)) * 0.5 + RNG.standard_normal((h, w)) * 0.08
    t = np.clip(0.5 + 0.20 * band + 0.06 * fine + 0.07 * streak, 0, 1)
    dark, mid, light = _rgb("#2c1a0f"), _rgb("#5a3820"), _rgb("#8a5a34")
    img = np.where(t[..., None] < 0.5, dark + (mid - dark) * (t[..., None] * 2), mid + (light - mid) * (t[..., None] * 2 - 1))
    for k in range(1, 4):  # plank seams
        y = int(h * k / 4 + 6 * math.sin(k)); img[y:y + 2] *= 0.45
    return _light(img, 108, 44, 70, 0.40, 0.55)


def slate():
    h, w = 450, 800
    n = 0.55 * _grid(4, 7, h, w, 3) + 0.3 * _grid(14, 24, h, w, 4) + 0.15 * _grid(60, 100, h, w, 5)
    grain = RNG.standard_normal((h, w)) * 0.025
    t = np.clip(n + grain, 0, 1)[..., None]
    img = _rgb("#1f2429") + (_rgb("#3d4650") - _rgb("#1f2429")) * t
    veins = np.abs(np.sin((_grid(3, 5, h, w, 6) * 9 + np.linspace(0, 4, w)[None, :]) * math.pi))
    return _light(img, 80, 50, 85, 0.30, 0.6)


def kraft():
    h, w = 450, 800
    n = 0.6 * _grid(5, 9, h, w, 7) + 0.4 * _grid(30, 50, h, w, 8)
    fib = np.zeros((h, w))
    for _ in range(1500):  # short fibers
        y, x, L = RNG.integers(0, h), RNG.integers(0, w - 30), RNG.integers(6, 28)
        fib[y, x:x + L] += RNG.choice([-1, 1]) * RNG.uniform(0.03, 0.07)
    specks = (RNG.random((h, w)) < 0.004) * RNG.uniform(-0.35, 0.2, (h, w))
    t = (n - 0.5) * 0.18 + fib + specks
    img = _rgb("#b98d5f")[None, None, :] * (1 + t[..., None])
    return _light(img, 80, 55, 90, 0.28, 0.5)


def _canvas(tex, ink, ink2, line, accent):
    s = pk.Surface("custom", bg="#000000", ink=ink, ink2=ink2, line=line, accent=accent, accent2=ink2, glow="", note="")
    fig, ax, s = pk.cover_canvas(s)
    ax.imshow(tex, extent=(0, W, 0, H), origin="upper", zorder=0, interpolation="bilinear")
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    return fig, ax, s


# ---------- drawing helpers ----------

def poly(ax, pts, z, **kw):
    p = Polygon(pts, closed=True, zorder=z, **({"lw": 0} | kw)); ax.add_patch(p); return p


def rbox(ax, x, y, w, h, z, r=0.8, **kw):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", zorder=z, **({"lw": 0} | kw))
    ax.add_patch(p); return p


def shadow_box(ax, x, y, w, h, z, dx=1.4, dy=-1.8, r=1.0, n=10, spread=2.4, a=0.055):
    for i in range(n):
        g = spread * (i + 1) / n
        rbox(ax, x + dx - g / 2, y + dy - g / 2, w + g, h + g, z, r=r + g / 2, facecolor="black", alpha=a)


def shadow_circle(ax, cx, cy, r, z, dx=1.6, dy=-2.0, n=10, spread=3.0, a=0.05):
    for i in range(n):
        ax.add_patch(Circle((cx + dx, cy + dy), r + spread * (i + 1) / n, facecolor="black", alpha=a, lw=0, zorder=z))


def gradient(ax, patch, c1, c2, z, angle=90, streaks=0.0):
    """Fill patch with a linear gradient from c1 to c2 (angle in degrees), optional brushed streaks."""
    ax.add_patch(patch); patch.set_facecolor("none"); patch.set_zorder(z)
    bb = patch.get_extents().transformed(ax.transData.inverted())
    h, w = 120, 240
    yy, xx = np.mgrid[0:h, 0:w]
    a = math.radians(angle)
    t = ((xx / w) * math.cos(a) + (1 - yy / h) * math.sin(a))
    t = (t - t.min()) / (t.max() - t.min())
    img = _rgb(c1) + (_rgb(c2) - _rgb(c1)) * t[..., None]
    if streaks:
        img = img + (RNG.standard_normal((h, 1)) * 0.6 + RNG.standard_normal((h, w)) * 0.4)[..., None] * streaks
    im = ax.imshow(np.clip(img, 0, 1), extent=(bb.x0, bb.x1, bb.y0, bb.y1), origin="upper", zorder=z,
                   interpolation="bilinear", aspect="auto")
    im.set_clip_path(patch)
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    return im


def cells(ax, x, y, w, h, lo, hi, z, gap=0.45, r=0.4):
    cw, ch = w / 8, h / 4
    for rr in range(4):
        for c in range(8):
            t = CODES[3 - rr, c] / 7
            col = tuple(_rgb(lo) + (_rgb(hi) - _rgb(lo)) * t)
            rbox(ax, x + c * cw + gap, y + rr * ch + gap, cw - 2 * gap, ch - 2 * gap, z, r=r, facecolor=col)


def logpos(v, a, b):
    return a + (b - a) * math.log2(v) / 3


# ---------- A: a crude ruler and a vernier caliper on a walnut bench ----------

def bench():
    fig, ax, s = _canvas(walnut(), "#f4ede0", "#cdbfa8", "#6b4a30", "#ff8a3d")
    card, ink = "#efe8da", "#2a2522"
    for cx in (44, 114):  # the two identical tiles: printed cards
        x, y, w, h = cx - 19, 42, 38, 20
        shadow_box(ax, x, y, w, h, 2, r=0.6)
        rbox(ax, x, y, w, h, 3, r=0.6, facecolor=card)
        cells(ax, x + 1.6, y + 1.6, w - 3.2, h - 3.2, "#d9d1c2", ink, 4)

    # left: a crude wooden ruler, pencil marks at doublings only, the name in marker
    x0, x1, y0, hh = 20, 68, 26, 10
    shadow_box(ax, x0, y0, x1 - x0, hh, 2, r=0.5, dy=-1.4)
    gradient(ax, FancyBboxPatch((x0, y0), x1 - x0, hh, boxstyle="round,pad=0,rounding_size=0.5"),
             "#e7c58f", "#c99a5e", 3, angle=95, streaks=0.035)
    for v in POW2:
        tx = logpos(v, x0 + 3, x1 - 3)
        ln, = ax.plot([tx, tx], [y0 + hh - 0.6, y0 + hh - 5.2], color="#3a2c22", lw=2.2, zorder=4, solid_capstyle="round")
        ln.set_sketch_params(0.8, 30, 6)
    ax.text(44, y0 + 2.4, "MXFP4", fontsize=15, color="#2a211b", fontfamily=HAND, weight="bold", ha="center",
            va="center", rotation=1.5, zorder=4)

    # right: a steel vernier caliper gripping the other tile
    bx0, bx1, by, bh = 86, 152, 27, 6.5
    jl, jr = 94.6, 133.4
    steel1, steel2 = "#eef1f4", "#9aa3ad"
    shadow_box(ax, bx0, by, bx1 - bx0, bh, 2, r=0.4)
    for jx, w in ((jl - 2.6, 2.6), (jr, 2.6)):  # jaws: up the tile's sides, pointed tips
        shadow_box(ax, jx, by, w, 35 - 0, 2, r=0.3, n=6, spread=1.6)
    gradient(ax, FancyBboxPatch((bx0, by), bx1 - bx0, bh, boxstyle="round,pad=0,rounding_size=0.4"),
             steel1, steel2, 5, angle=270, streaks=0.03)
    for jx, tipx in ((jl - 2.6, jl), (jr, jr)):
        gradient(ax, Polygon([(jx, by + bh), (jx + 2.6, by + bh), (jx + 2.6, 62), (tipx, 65.5), (jx, 62)] if tipx == jx + 2.6
                             else [(jx, by + bh), (jx + 2.6, by + bh), (jx + 2.6, 62), (tipx, 65.5), (jx, 62)], closed=True),
                 steel1, steel2, 5, angle=0, streaks=0.03)
    # slider body around the right jaw, with a thumb wheel
    sx, sw = jr - 4, 15
    shadow_box(ax, sx, by - 2.6, sw, bh + 5.2, 5, r=0.8)
    gradient(ax, FancyBboxPatch((sx, by - 2.6), sw, bh + 5.2, boxstyle="round,pad=0,rounding_size=0.8"),
             "#dfe4e9", "#7f8892", 6, angle=270, streaks=0.03)
    ax.add_patch(Circle((sx + sw - 3, by - 3.4), 2.4, facecolor="#6f7882", edgecolor="#4d555e", lw=1.0, zorder=6.5))
    for k in range(10):
        a = k * math.pi / 5
        ax.plot([sx + sw - 3 + 1.6 * math.cos(a), sx + sw - 3 + 2.4 * math.cos(a)],
                [by - 3.4 + 1.6 * math.sin(a), by - 3.4 + 2.4 * math.sin(a)], color="#3f464e", lw=0.8, zorder=6.6)
    ax.text(sx + sw / 2, by + bh / 2, "NVFP4", fontsize=11.5, color="#2b3138", fontfamily=pk.MONO, weight="bold",
            ha="center", va="center", zorder=7)
    # engraved fine scale on the beam, eight marks per doubling, in the accent
    a, b = bx0 + 2.5, sx - 1.5
    for v in FINE:
        tx = logpos(v, a, b)
        big = v in POW2
        ax.plot([tx, tx], [by + bh - 0.3, by + bh - (4.0 if big else 2.3)], color=s.accent if True else "k",
                lw=1.5 if big else 1.0, zorder=6, solid_capstyle="butt")
    ax.plot([a, b], [by + bh - 0.3] * 2, color="#5d666f", lw=0.6, zorder=6)
    # highlight along the beam's top edge
    ax.plot([bx0 + 1, bx1 - 1], [by + bh - 0.15] * 2, color="white", lw=0.8, alpha=0.7, zorder=6)
    return fig


# ---------- B: two chips under jeweler's loupes on slate ----------

def _chip(ax, cx, cy, name):
    w, h = 36, 30
    x, y = cx - w / 2, cy - h / 2
    for i in range(7):  # pins
        py = y + 3.5 + i * (h - 7) / 6
        for px, dx in ((x - 2.6, 2.8), (x + w - 0.2, 2.8)):
            gradient(ax, Rectangle((px, py - 0.8), dx, 1.6), "#e9edf1", "#8e979f", 1.5, angle=90)
    shadow_box(ax, x, y, w, h, 1.6, r=1.2, spread=3.2)
    gradient(ax, FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2"), "#2c2f35", "#131417", 2,
             angle=300)
    ax.add_patch(Circle((x + 2.8, y + h - 2.8), 0.9, facecolor="#0c0d0f", lw=0, zorder=3))
    cells(ax, x + 4, y + 10.5, w - 8, 12.5, "#2f333a", "#b8bec7", 3, gap=0.35, r=0.25)
    ax.text(x + 4.2, y + 26.2, name, fontsize=10, color="#9ca3ad", fontfamily=pk.MONO, ha="left", va="center", zorder=3)
    tx, ty = x + w - 11, y + 3       # the scale tag: a tiny white sticker, too small to read
    rbox(ax, tx, ty, 8, 4.2, 3, r=0.3, facecolor="#ecebe6")
    return (tx + 4, ty + 2.1)


def _loupe(ax, s, cx, cy, ticks, col, r=13.5):
    shadow_circle(ax, cx, cy, r + 2.2, 7, dx=2.4, dy=-3.0, spread=4.0, a=0.06)
    lens = Circle((cx, cy), r, lw=0)
    ax.add_patch(lens); lens.set_zorder(8); lens.set_facecolor("#16171a")
    # the magnified chip surface and sticker, clipped to the lens
    stick = FancyBboxPatch((cx - r * 0.95, cy - r * 0.42), r * 1.9, r * 0.95, boxstyle="round,pad=0,rounding_size=1.0",
                           facecolor="#f2f1ec", lw=0, zorder=8.5)
    ax.add_patch(stick); stick.set_clip_path(lens)
    a, b = cx - r * 0.78, cx + r * 0.78
    top = cy + r * 0.42
    for v in ticks:
        tx = logpos(v, a, b)
        big = v in POW2
        ln, = ax.plot([tx, tx], [top - 0.9, top - (6.0 if big else 3.6)], color=col, lw=2.6 if big else 1.6, zorder=8.7,
                      solid_capstyle="butt")
        ln.set_clip_path(lens)
    ln, = ax.plot([a, b], [top - 0.9] * 2, color=col, lw=1.0, zorder=8.7); ln.set_clip_path(lens)
    # glass: a soft highlight and a rim reflection
    g = Wedge((cx, cy), r * 0.92, 105, 165, width=r * 0.18, facecolor="white", alpha=0.22, lw=0, zorder=9)
    ax.add_patch(g)
    ax.add_patch(Ellipse((cx - r * 0.35, cy + r * 0.45), r * 0.5, r * 0.22, angle=35, facecolor="white", alpha=0.12, lw=0, zorder=9))
    # brass ring
    ring = Wedge((cx, cy), r + 2.4, 0, 360, width=2.6, lw=0)
    gradient(ax, ring, "#f3d58a", "#8a6526", 9.5, angle=300)
    ax.add_patch(Circle((cx, cy), r + 2.4, facecolor="none", edgecolor="#5e4416", lw=0.8, zorder=9.6))
    ax.add_patch(Circle((cx, cy), r, facecolor="none", edgecolor="#5e4416", lw=0.8, zorder=9.6))


def loupes():
    fig, ax, s = _canvas(slate(), "#eef0f2", "#a7afb8", "#3a424b", "#ff8a3d")
    for cx, name, ticks, col in ((44, "MXFP4", POW2, "#3b3f46"), (116, "NVFP4", FINE, s.accent)):
        tag = _chip(ax, cx, 56, name)
        _loupe(ax, s, tag[0] - 2, tag[1] - 13, ticks, col)
        ax.plot([tag[0], tag[0] - 2], [tag[1], tag[1] - 13 + 15.9], color="#ecebe6", lw=0.7, alpha=0.0, zorder=7)
    return fig


# ---------- C: two kitchen scales on kraft paper ----------

def _scale(ax, s, cx, ticks, name, needle_v=2.75):
    base, top = 9, 47
    body = [(cx - 21, base), (cx + 21, base), (cx + 16, top), (cx - 16, top)]
    for i in range(8):
        g = 0.5 * (i + 1)
        poly(ax, [(px + 1.6 + (g if px > cx else -g) * 0.6, py - 1.8 - g * 0.5) for px, py in body], 1.5, facecolor="black", alpha=0.035)
    shadow_box(ax, cx - 21, base - 1, 42, 4, 1.4, r=1, spread=5, a=0.04)
    gradient(ax, Polygon(body, closed=True), "#e8dccb", "#b9a88f", 2, angle=0)
    poly(ax, body, 2.1, facecolor="none", edgecolor="#8c7b63", lw=1.0)
    # platform: stem and a brass pan
    gradient(ax, Rectangle((cx - 2, top), 4, 4), "#cfd5db", "#7c858e", 2.2, angle=0)
    gradient(ax, Ellipse((cx, top + 4.6), 38, 4.8), "#f1d58c", "#9b7430", 2.4, angle=270)
    ax.add_patch(Ellipse((cx, top + 4.6), 38, 4.8, facecolor="none", edgecolor="#6f5220", lw=0.8, zorder=2.5))
    # the block on the pan, with a little depth
    bx, by, bw, bh = cx - 14, top + 6.2, 28, 13
    poly(ax, [(bx, by + bh), (bx + bw, by + bh), (bx + bw + 3, by + bh + 2.2), (bx + 3, by + bh + 2.2)], 2.7, facecolor="#e9e3d6")
    poly(ax, [(bx + bw, by), (bx + bw + 3, by + 2.2), (bx + bw + 3, by + bh + 2.2), (bx + bw, by + bh)], 2.7, facecolor="#b9b1a2")
    rbox(ax, bx, by, bw, bh, 2.8, r=0.3, facecolor="#f3eee3")
    cells(ax, bx + 1.2, by + 1.2, bw - 2.4, bh - 2.4, "#d8d0c0", "#262220", 2.9, gap=0.35, r=0.3)
    # the dial
    dcx, dcy, r = cx, 27, 12.5
    shadow_circle(ax, dcx, dcy, r + 1.8, 2.9, dx=0.8, dy=-1.0, spread=1.6, a=0.06)
    gradient(ax, Circle((dcx, dcy), r + 1.8), "#f4f6f8", "#7b848d", 3, angle=300)
    gradient(ax, Circle((dcx, dcy), r), "#fbf6ea", "#e6dcc6", 3.2, angle=270)
    a0, a1 = 215, -35  # degrees, clockwise sweep over three doublings
    ang = lambda v: math.radians(a0 + (a1 - a0) * math.log2(v) / 3)
    for v in ticks:
        big = v in POW2
        t = ang(v); r1 = r - 0.8; r2 = r - (4.2 if big else 2.3)
        ax.plot([dcx + r1 * math.cos(t), dcx + r2 * math.cos(t)], [dcy + r1 * math.sin(t), dcy + r2 * math.sin(t)],
                color="#2a2622", lw=1.8 if big else 1.0, zorder=3.4, solid_capstyle="butt")
    t = ang(needle_v)
    ax.plot([dcx - 2.2 * math.cos(t), dcx + (r - 1.4) * math.cos(t)], [dcy - 2.2 * math.sin(t), dcy + (r - 1.4) * math.sin(t)],
            color=s.accent, lw=2.2, zorder=3.6, solid_capstyle="round")
    ax.add_patch(Circle((dcx, dcy), 1.2, facecolor="#2a2622", lw=0, zorder=3.7))
    ax.text(dcx, dcy - 6.2, name, fontsize=10, color="#5a5249", fontfamily=pk.MONO, ha="center", va="center", zorder=3.5)
    ax.add_patch(Wedge((dcx, dcy), r - 0.3, 100, 170, width=r * 0.35, facecolor="white", alpha=0.25, lw=0, zorder=3.8))


def scales():
    fig, ax, s = _canvas(kraft(), "#2a2420", "#5a4a3a", "#8c6a44", "#d9412b")
    _scale(ax, s, 46, POW2, "MXFP4")
    _scale(ax, s, 114, FINE, "NVFP4")
    return fig


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, fn in (("cover4-bench", bench), ("cover4-loupes", loupes), ("cover4-scales", scales)):
        p = OUT / f"{name}.png"; pk.save_cover(fn(), p); paths.append(p)
    print(pk.contact_sheet(paths, OUT / "sheet4.png", title="MXFP4 vs NVFP4: The Scale Is the Format"))
