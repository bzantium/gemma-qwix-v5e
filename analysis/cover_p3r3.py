"""Part 3 cover, round 3 (owner 2026-12-07: "아예 디자인 다시 갈아엎어줘 새로 3개"). Message: carry it
compact all the way, unpack it only at the moment of use. No chip, no text, no numbers.

  R1 loom      photoreal plate (analysis/cover_ai_p3r3.py, p3-plate-loom-1.png); drawn in code: one thin
               bright thread that crosses the whole dark frame and becomes patterned cloth only at the
               weaving line
  R2 flatpack  code-drawn isometric: two identical corridors to the same room; slim flat-pack boxes
               glide down one and become a chair only at the end, assembled chairs jam the other
  R3 bloom     code-drawn minimal: two identical narrow necks; small bright seeds pass one in a quick
               stream and bloom into full shapes past it, full shapes queue at the other

    python analysis/cover_p3r3.py OUTDIR [loom|flatpack|bloom ...]
"""
import math, pathlib, sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "docs/figures/cover")
SCR = pathlib.Path("/tmp/claude-1000/s/332812244727/scratchpad")
AI = pathlib.Path("docs/figures/cover/ai")


def soften(m, r):
    return np.asarray(Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(r))).astype(float) / 255


def screen(img, col, a):
    return 1 - (1 - img) * (1 - np.clip(np.asarray(col)[None, None, :] * a[..., None], 0, 1))


# ---------------------------------------------------------------- R1 loom (photoreal plate + code)
def loom():
    img = np.asarray(Image.open(AI / "p3-plate-loom-1.png").convert("RGB")).astype(float) / 255
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    lum = img.mean(-1)
    # the cloth: between the weaving line (y 1045 at x 1530, 1062 at the right edge) and its lower edge
    top = 1045 + (xx - 1530) * (17 / 1220)
    box = (xx > 1528) & (yy > top) & (yy < 1402)
    cloth = soften(box & (lum > 0.16), 2.0) * soften(box.astype(float), 3)
    # a woven pattern in indigo and undyed thread: stepped diamonds and bands, the steps one weave
    # cell (9 px) high so the edges read as woven, the cloth's own light and texture kept
    q = 9.0
    u = np.floor((xx - 1530) / q) * q / 64
    v = np.floor((yy - top) / q) * q / 64
    dia = (np.abs(((u + 0.5) % 2) - 1) + np.abs(((v + 0.5) % 2) - 1)) < 0.55
    inner = (np.abs(((u + 0.5) % 2) - 1) + np.abs(((v + 0.5) % 2) - 1)) < 0.22
    band = (np.floor((yy - top) / q) % 16) < 2
    deep, mid, pale = np.array([0.10, 0.15, 0.30]), np.array([0.30, 0.44, 0.68]), np.array([0.78, 0.84, 0.92])
    pat = np.where(inner[..., None], pale, np.where(dia[..., None], mid, np.where(band[..., None], pale, deep)))
    rel = lum / max(lum[box].mean(), 1e-3)
    detail = np.clip(rel, 0.25, 2.0)[..., None] ** 1.3
    woven = np.clip(pat * detail, 0, 1)
    img = img * (1 - 0.9 * cloth[..., None]) + woven * 0.9 * cloth[..., None]
    # the thread: from the far left, sagging a little, into the shed just above the weaving line
    x = np.arange(0, 1545, dtype=float)
    t = x / 1545
    y = 968 + 70 * t - 38 * np.sin(math.pi * t) + 6 * np.sin(t * 9)
    th = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(th)
    d.line(list(zip(x, y)), fill=255, width=13)   # thick enough to read on a link card
    d.line([(1530, 1036), (2140, 1043)], fill=255, width=8)     # the row being woven in now
    sh = Image.new("L", (W, H), 0)                              # its shadow on the breast beam
    ImageDraw.Draw(sh).line([(xi, 1128 + 0.03 * xi) for xi in x[::8]], fill=255, width=10)
    shm = soften(np.asarray(sh).astype(float) / 255, 9) * (xx < 1500) * (lum > 0.08)
    img = img * (1 - 0.35 * shm[..., None])
    core = np.asarray(th).astype(float) / 255
    # depth of field: the plate is soft at the far left, sharp at the loom
    blur = np.clip(1 - xx / 1500, 0, 1)
    c_soft = soften(core, 3.5)
    c = core * (1 - blur) + c_soft * blur
    # fibre: two plies twisting, as faint diagonal bands across the thread
    twist = 0.5 + 0.5 * np.sin(2 * math.pi * (xx + 1.6 * yy) / 15)
    c = c * (0.7 + 0.3 * twist)
    cyan = np.array([0.45, 0.85, 1.0])
    # the thread's light falls on what is near it: the breast beam below, the warp and the cloth edge
    near = soften(core, 70) * (lum > 0.06)
    img = img + (cyan[None, None, :] * 0.5 + 0.1) * (near * np.clip(lum * 2.2, 0, 1))[..., None] * 0.55
    img = screen(img, cyan, soften(core, 50) * 0.6)
    img = screen(img, cyan, soften(core, 16) * 1.0)
    img = screen(img, np.array([0.85, 0.97, 1.0]), np.clip(c * 1.3, 0, 1))
    # the newest rows of cloth glow where the thread lands
    fresh = cloth * np.exp(-np.maximum(yy - top, 0) / 40) * np.clip((2300 - xx) / 600, 0, 1)
    img = screen(img, cyan, fresh * 0.5)
    return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))



# ---------------------------------------------------------------- R2 flatpack (code-drawn isometric)
def _iso_setup(bg_top, bg_bot):
    import matplotlib
    matplotlib.use("Agg")
    import plotkit as pk
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from cover_p3_v2 import Iso
    from matplotlib.colors import to_rgb
    fig, ax, _ = pk.cover_canvas("night")
    yy = np.linspace(0, 1, 300)[:, None, None]
    grad = np.array(to_rgb(bg_bot)) * (1 - yy) + np.array(to_rgb(bg_top)) * yy
    ax.imshow(np.repeat(grad, 2, 1), extent=(0, 160, 0, 90), origin="lower", aspect="auto", zorder=0)
    return fig, ax, Iso, pk


def _fig_to_img(fig):
    import io
    import plotkit as pk
    buf = io.BytesIO()
    pk.save_cover(fig, SCR / "_tmp_cover.png")
    return Image.open(SCR / "_tmp_cover.png").convert("RGB")


def flatpack():
    fig, ax, Iso, pk = _iso_setup("#dfe7f1", "#f4f7fb")
    iso = Iso(ax, 1.9, 58, 10)
    FLOOR, WALL, LANE = "#e6ecf4", "#c9d4e3", "#d5deea"
    BOX, TAPE, CHAIR = "#f7f9fc", "#3d7be0", "#2f6fd8"
    SHADOW = "#9aa9c0"
    # floor, the room at the far end, two identical corridors with low walls
    iso.flat([(-40, -14), (70, -14), (70, 36), (-40, 36)], FLOOR, depth=1e9)
    iso.flat([(40, -1), (58, -1), (58, 21), (40, 21)], "#d9e3f0", depth=9e8)                 # the room's rug
    for y0 in (1.0, 11.0):
        iso.flat([(-40, y0), (40, y0), (40, y0 + 6), (-40, y0 + 6)], LANE, depth=8e8)
        for yw in (y0 - 0.5, y0 + 6):
            iso.box(-40, yw, 0, 80, 0.5, 1.4, WALL, shade=(0.06, -0.12, -0.22))

    def shadow(x, y, dx, dy, k=1.0):
        iso.flat([(x + 0.4, y - 0.5), (x + dx + 0.9, y - 0.5), (x + dx + 0.9, y + dy - 0.2), (x + 0.4, y + dy - 0.2)],
                 SHADOW, alpha=0.28 * k, depth=7e8)

    def box(x, y):
        shadow(x, y, 3.4, 3.8, 0.7)
        iso.box(x, y, 0, 3.4, 3.8, 0.55, BOX, shade=(0.0, -0.1, -0.2))
        iso.box(x + 1.45, y - 0.01, 0.0, 0.5, 3.82, 0.56, TAPE, shade=(0.0, -0.15, -0.3))

    def chair(x, y, col=CHAIR):
        shadow(x, y, 3.4, 3.8)
        for (lx, ly) in ((0, 0), (3.0, 0), (0, 3.4), (3.0, 3.4)):
            iso.box(x + lx, y + ly, 0, 0.4, 0.4, 2.2, pk.shade(col, -0.25))
        iso.box(x, y, 2.2, 3.4, 3.8, 0.55, col)
        iso.box(x + 2.9, y, 2.75, 0.5, 3.8, 3.4, col)
    # front corridor: a few slim boxes, spaced, gliding; one assembled chair waits in the room
    for x in (-16.0, -7.0, 2.0, 11.0, 20.0, 29.0):
        for k in range(3):                                  # faint motion trail behind each box
            iso.flat([(x - 1.2 - 1.6 * k, 2.4 + 0.9 * k), (x - 0.2 - 1.6 * k, 2.4 + 0.9 * k),
                      (x - 0.2 - 1.6 * k, 2.7 + 0.9 * k), (x - 1.2 - 1.6 * k, 2.7 + 0.9 * k)],
                     TAPE, alpha=0.25 - 0.06 * k, depth=6e8, z=0.3)
        box(x, 2.1)
    chair(46.0, 2.1)
    # back corridor: the same chairs, assembled before the trip, bumper to bumper the whole way
    x = 36.2
    while x > -30:
        chair(x, 12.1)
        x -= 3.55
    iso.draw()
    return _fig_to_img(fig)


# ---------------------------------------------------------------- R3 bloom (code-drawn minimal)
def bloom():
    W, H, k = 1600, 900, 2                              # drawn at 2x, downsampled
    yy, xx = np.mgrid[0:H * k, 0:W * k].astype(float) / k
    top, bot = np.array([0.03, 0.05, 0.13]), np.array([0.07, 0.09, 0.24])
    img = top * (1 - yy[..., None] / H) + bot * (yy[..., None] / H)
    img += np.array([0.10, 0.12, 0.30]) * np.exp(-(((xx - 1150) / 520) ** 2 + ((yy - 330) / 300) ** 2))[..., None] * 0.6
    NX, r, R = 905.0, 15.0, 30.0                         # the neck's x; seed and full radius (4x the area)
    L1, L2 = 330.0, 640.0                               # the two lanes
    glow = np.zeros((H * k, W * k)); body = np.zeros((H * k, W * k, 4))

    def disc(cx, cy, rad, col, a=1.0, g=0.6):
        d = np.hypot(xx - cx, yy - cy)
        m = np.clip((rad - d) * k * 0.7 + 0.5, 0, 1) * a
        shade = np.clip(1.15 - 0.35 * (d / rad) - 0.25 * ((yy - cy + 0.4 * rad) / rad).clip(0, 2), 0.6, 1.2)
        c = np.asarray(col)[None, None, :] * shade[..., None]
        body[..., :3] = body[..., :3] * (1 - m[..., None]) + c * m[..., None]
        body[..., 3] = np.maximum(body[..., 3], m)
        glow[:] = np.maximum(glow, np.exp(-(d / (rad * 2.2)) ** 2) * g * a)

    seed, full = np.array([0.55, 0.88, 1.0]), np.array([0.42, 0.62, 1.0])
    # the wall with one narrow neck per lane (the same width for both)
    wall = (np.abs(xx - NX) < 2.2) & ~((np.abs(yy - L1) < r * 1.5) | (np.abs(yy - L2) < r * 1.5))
    # lane 1: a quick stream of small seeds, each with a short trail; past the neck they bloom
    for i, x in enumerate(np.arange(NX - 18, -40, -46)):
        for t in range(1, 5):
            disc(x - t * 9, L1, r * (1 - 0.18 * t), seed, a=0.16 * (5 - t) / 4, g=0.0)
        disc(x, L1, r, seed, g=0.55)
    steps = [(NX + 42, L1, r * 1.2), (NX + 92, L1, r * 1.5), (NX + 152, L1, r * 1.8)]
    for (cx, cy, rad) in steps:
        disc(cx, cy, rad, seed * 0.6 + full * 0.4, g=0.5)
    # the bloomed ones open into a rosette (a sunflower spiral), brightest at its heart
    cx0, cy0, c = 1335.0, L1, 39.0
    for i in range(1, 33):
        rr, th = c * math.sqrt(i), i * math.radians(137.508)
        cx, cy = cx0 + rr * math.cos(th), cy0 + rr * math.sin(th)
        f = 1.0 - 0.15 * (i / 32)
        disc(cx, cy, R, full * f + seed * (1 - f) * 0.4, g=0.45 * f)
    # lane 2: the same full shapes, made early, bumper to bumper up to the neck; nothing past it
    for x in np.arange(NX - R - 3, -60, -(2 * R + 4)):
        disc(x, L2, R, full * 0.8, g=0.25)
    img = 1 - (1 - img) * (1 - np.clip(np.array([0.35, 0.6, 1.0]) * glow[..., None] * 0.55, 0, 1))
    img = img * (1 - body[..., 3:]) + body[..., :3] * body[..., 3:]
    wl = soften(wall.astype(float), 1.0)
    img = 1 - (1 - img) * (1 - np.array([0.55, 0.7, 1.0]) * (wl * 0.75 + soften(wall.astype(float), 14) * 0.35)[..., None])
    rng = np.random.default_rng(3)                      # a little grain
    img = img + rng.normal(0, 0.008, img.shape)
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).resize((W, H), Image.LANCZOS)
    return im

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    which = sys.argv[2:] or ["loom", "flatpack", "bloom"]
    for name in which:
        im = globals()[name]()
        p = OUT / f"cover3-{name}.png"
        im.convert("RGB").resize((1600, 900), Image.LANCZOS).save(p)
        print(p)
