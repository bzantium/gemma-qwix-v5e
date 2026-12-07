"""Part 2 cover, round 2 (owner 2026-12-07: improve Part 2's cover the way Part 3's was redone; no
complaint given, so three new directions rather than tweaks of B). Message, from the title: a few
loud ones carry most of the trouble. No text, no numbers, no metaphor already used by the series
(Part 1 kitchen scales, Part 2 B meter bridge, Part 3 loom).

  pond   photoreal plate (analysis/cover_ai_p2r2.py, p2-plate-pond-1.png); drawn in code: a still
         dusk pond where many small raindrop rings sit quietly and two big stone ripples run across
         the whole surface (the rings displace the plate's reflection, so they read as water)
  ropes  photoreal plate (p2-plate-ropes-2.png); drawn in code: sixteen identical ropes hang a
         stone slab from an oak beam; two are drawn taut and fraying, fourteen hang slack
  wells  code-drawn: a stretched sheet seen at a low angle, a field of small beads barely dimpling
         it, two heavy balls sinking deep wells that bend every line around them

    python analysis/cover_p2r2.py OUTDIR [pond|ropes|wells ...]
"""
import math, pathlib, sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "docs/figures/cover")
AI = pathlib.Path("docs/figures/cover/ai")
F = np.float32


def blur(m, r):
    """Gaussian blur of a float map in [0, 1] (through 16-bit to keep soft gradients)."""
    if r <= 0:
        return m
    lo, hi = float(m.min()), float(m.max())
    if hi - lo < 1e-9:
        return m
    im = Image.fromarray(((m - lo) / (hi - lo) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r))
    return np.asarray(im).astype(F) / 255 * (hi - lo) + lo


def bilinear(img, x, y):
    H, W = img.shape[:2]
    x = np.clip(x, 0, W - 1.001); y = np.clip(y, 0, H - 1.001)
    x0 = x.astype(np.int32); y0 = y.astype(np.int32)
    fx = (x - x0)[..., None]; fy = (y - y0)[..., None]
    a = img[y0, x0]; b = img[y0, x0 + 1]; c = img[y0 + 1, x0]; d = img[y0 + 1, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def to_img(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))


# ---------------------------------------------------------------- pond (photoreal plate + code)
def pond():
    W, H = 2048, 1152
    plate = np.asarray(Image.open(AI / "p2-plate-pond-1.png").convert("RGB").resize((W, H), Image.LANCZOS)).astype(F) / 255
    yy, xx = np.mgrid[0:H, 0:W].astype(F)
    yh = 0.112 * H                                       # the far shore line (water below it)
    dy = np.maximum(yy - yh, 2.0)
    Z = H / dy                                           # depth on the water plane
    X = (xx - W / 2) * Z / H
    water = np.clip((yy - yh - 4) / 10, 0, 1)
    h = np.zeros((H, W), F)
    rng = np.random.default_rng(7)

    def ring(cx, cz, R, lam, sig, A):
        r = np.hypot(X - cx, (Z - cz))
        env = np.exp(-((r - R) / sig) ** 2) * (r < R + 3 * sig)
        return A * env * np.sin(2 * np.pi * (r - R) / lam) / np.sqrt(0.3 + r)

    # many small raindrop rings, scattered over the middle and far water, each fresh and small
    for _ in range(150):
        cz = 1.9 + rng.random() ** 1.1 * 7.0
        cx = (rng.random() - 0.5) * 2 * (W / 2) * cz / H * 0.98
        R = 0.035 + rng.random() * 0.05
        h += ring(cx, cz, R, 0.03, 0.03, 0.0011)
    # two stones: a short train of rings each, the longest waves leading, spreading over the pond
    for (cx, cz, R) in ((-1.05, 2.4, 0.95), (1.3, 3.5, 1.25)):
        r = np.hypot(X - cx, Z - cz)
        lam = 0.16 + 0.08 * np.clip(r / R, 0, 1.2)
        inside = np.exp(-((np.minimum(r - R, 0)) / (0.6 * R)) ** 2)
        env = np.where(r > R, np.exp(-(r - R) / 0.09), inside)
        h += 0.017 * env * np.sin(2 * np.pi * (r - R) / lam) / np.sqrt(0.4 + r)
        h += ring(cx, cz, 0.06, 0.05, 0.05, 0.012)        # the centre still trembling
    # a faint breeze texture so the open water is not glassy CG
    h += 0.00018 * blur(fbm(H, W, 9, scales=(64, 28, 12), amps=(0.5, 1, 0.5)), 2) * np.clip(Z / 3, 0.5, 1.5)
    gy, gx = np.gradient(h)                              # per pixel
    sx = gx * H / Z * water                              # slope of the water surface (world units)
    sz = -gy * H / (Z * Z) * water                       # along the depth axis (rows shrink with depth)
    # a tilted facet mirrors a different part of the scene: shift the reflection, mostly vertically
    out = bilinear(plate, xx + 260 * sx, yy - 900 * sz * np.clip(Z / 2.5, 0.6, 1.6))
    # facets tilted toward the camera catch the bright sky, the others the dark trees
    sky = np.array([1.0, 0.80, 0.50], F)
    t = np.tanh(sz * 9)
    spec = np.clip(t, 0, 1) ** 1.8
    out = out * (1 - 0.30 * np.clip(-t, 0, 1)[..., None])
    out = 1 - (1 - out) * (1 - sky[None, None, :] * (spec * 0.35)[..., None])
    im = to_img(out).resize((1600, 900), Image.LANCZOS)
    return im


# ---------------------------------------------------------------- ropes (photoreal plate + code)
def ropes():
    W, H = 2048, 1152
    k = W / 1600                                         # positions below were read at 1600 x 900
    img = np.asarray(Image.open(AI / "p2-plate-ropes-2.png").convert("RGB").resize((W, H), Image.LANCZOS)).astype(F) / 255
    yy, xx = np.mgrid[0:H, 0:W].astype(F)
    ys = np.arange(H, dtype=F)
    top, bot = 197 * k, 687 * k                          # beam underside, slab top
    xs = np.linspace(178, 1428, 16) * k
    loud = {4, 11}
    hemp = np.array([0.80, 0.68, 0.50], F)
    t = np.clip((ys - top) / (bot - top), 0, 1)
    rng = np.random.default_rng(21)
    # slack ropes: limp, each its own lazy curve, the extra length gathering low; neighbours that
    # would bow into each other are turned away
    sign = rng.choice([-1, 1], 16); amp = rng.uniform(22, 46, 16); peak = rng.uniform(1.6, 2.6, 16)
    for i in range(15):
        if sign[i] > 0 and sign[i + 1] < 0 and amp[i] + amp[i + 1] > 60:
            sign[i + 1] = 1
    tf, wf = 0.47, 0.035                                  # where the taut ropes unravel

    def curves(i, x0):
        """(centre x per row, radius per row, alpha per row) for each strand of rope i."""
        if i not in loud:
            bump = np.clip(np.sin(np.pi * t ** peak[i]), 0, 1)
            wig = 4 * np.sin(2 * np.pi * (t * 1.7 + rng.random())) * np.sin(np.pi * t)
            return [(x0 + (sign[i] * amp[i] * bump + wig) * k, 8.4 * k + 0 * t, 1 + 0 * t)]
        gap = np.exp(-((t - tf) / wf) ** 6)               # 1 inside the unravelled stretch
        main = (x0 + 0 * t, 7.2 * k + 0 * t, 1 - gap)
        out = [main]
        for o in (-1, 0, 1):                              # three strands pulled apart, thin
            spread = np.clip(1 - ((t - tf) / (1.15 * wf)) ** 2, 0, 1) ** 0.7
            out.append((x0 + o * 6.5 * k * spread, 2.6 * k + 0 * t, gap))
        return out

    def strand(xc, r, al, seed):
        sl = np.gradient(xc)
        cs = 1 / np.sqrt(1 + sl ** 2)
        s_arc = np.cumsum(1 / cs)
        d = (xx - xc[:, None]) * cs[:, None]
        rr = r[:, None]
        on = ((yy >= top - 2) & (yy <= bot + 2)) * al[:, None]
        a = np.clip(rr - np.abs(d) + 0.5, 0, 1) * on
        u = np.clip(d / rr, -1, 1)
        z = np.sqrt(1 - u ** 2)
        lam = np.clip(0.45 + 0.65 * (-0.45 * u + 0.85 * z), 0.3, 1.1)
        ph = (s_arc[:, None] + 0.9 * d) / (9.5 * k)       # three-strand lay, slanted
        lay = 0.72 + 0.28 * (0.5 + 0.5 * np.cos(2 * np.pi * ph)) ** 0.6
        fib = 1 + 0.06 * np.random.default_rng(seed).standard_normal((H, W)).astype(F)
        return a, hemp[None, None, :] * (lam * lay * fib)[..., None]

    def fibres(x0, seed):
        g = np.random.default_rng(seed)
        fr = Image.new("L", (W, H), 0); dd = ImageDraw.Draw(fr)
        yf = top + tf * (bot - top)
        for j in range(46):
            side = -1 if j % 2 else 1
            y1 = yf + g.normal(0, 16 * k)
            L = g.uniform(12, 40) * k
            ang = g.uniform(-0.4, 1.3)                    # broken ends spring out and droop
            pts = [(x0 + side * 3 * k, y1)]
            for q in range(1, 7):
                f = q / 6
                pts.append((x0 + side * (3 * k + L * f), y1 + L * f * ang + 6 * k * f * f))
            dd.line(pts, fill=255, width=max(1, int(1.5 * k)))
        return blur(np.asarray(fr).astype(F) / 255, 0.6)

    def layers():
        for i, x0 in enumerate(xs):
            for j, (xc, r, al) in enumerate(curves(i, x0)):
                yield strand(xc, r, al, 100 * i + j)
            if i in loud:
                fa = fibres(x0, 7 + i)
                yield fa, hemp[None, None, :] * 0.74

    shadow = np.zeros((H, W), F)
    state = rng.bit_generator.state
    for a, _ in layers():
        shadow = np.maximum(shadow, a)
    rng.bit_generator.state = state                       # the same wiggles on the second pass
    # the ropes' soft shadows on the plaster wall (light from the high window at the left)
    sh = np.roll(np.roll(shadow, int(30 * k), 1), int(14 * k), 0)
    sh = blur(sh, 9 * k) * np.clip((yy - top) / (20 * k), 0, 1) * (yy < 672 * k)
    img = img * (1 - 0.13 * sh[..., None])
    for a, col in layers():
        img = img * (1 - a[..., None]) + col * a[..., None]
    cont = np.zeros((H, W), F)                            # contact shadows under the beam
    for x0 in xs:
        cont += np.exp(-(((xx - x0) / (12 * k)) ** 2 + ((yy - top - 3 * k) / (4 * k)) ** 2))
    img = img * (1 - 0.25 * np.clip(cont, 0, 1)[..., None])
    return to_img(img).resize((1600, 900), Image.LANCZOS)


def fbm(H, W, seed, scales=(256, 96, 40, 16, 6), amps=(1, 0.6, 0.4, 0.25, 0.15)):
    """Smooth value noise in about [-1, 1], several octaves (random grids upsampled bicubically)."""
    g = np.random.default_rng(seed)
    out = np.zeros((H, W), F)
    for sc, am in zip(scales, amps):
        small = g.standard_normal((max(2, H // sc + 2), max(2, W // sc + 2))).astype(F)
        im = Image.fromarray(small, mode="F").resize((W + 2 * sc, H + 2 * sc), Image.BICUBIC)
        out += am * np.asarray(im)[sc:sc + H, sc:sc + W]
    return out / sum(amps)


def paper():
    W, H = 2048, 1152
    k = W / 1600
    img = np.asarray(Image.open(AI / "p2-plate-paper-3.png").convert("RGB").resize((W, H), Image.LANCZOS)).astype(F) / 255
    yy, xx = np.mgrid[0:H, 0:W].astype(F)
    x0, x1, y0, y1 = 287 * k, 1320 * k, 77 * k, 820 * k   # the sheet
    cols, rows = 16, 10
    gx = np.linspace(x0 + 95 * k, x1 - 95 * k, cols)
    gy = np.linspace(y0 + 85 * k, y1 - 85 * k, rows)
    loud = {4, 11}                                       # two loud columns: every dot in them ran
    n1 = fbm(H, W, 1)
    n2 = fbm(H, W, 2, scales=(30, 12, 5, 2), amps=(1, 0.7, 0.5, 0.35))
    n3 = fbm(H, W, 3, scales=(14, 6, 3, 2), amps=(1, 0.8, 0.6, 0.5)) * 1.6   # fibrous edges
    core = np.zeros((H, W), F); halo = np.zeros((H, W), F)
    g = np.random.default_rng(4)
    sizes = {}
    for c in loud:                                       # blot radius per row, at 1600 px
        walk = 36 + np.cumsum(g.normal(0, 3.2, rows)); walk += 36 - walk.mean()
        jump = g.choice(rows, 3, replace=False)
        walk[jump[0]] *= 1.32; walk[jump[1]] *= 1.18
        walk[g.integers(2, rows - 3)] *= 0.8           # one thinner blot, mid column (not a "!" at the foot)
        walk[-2:] = np.maximum(walk[-2:], 34)
        sizes[c] = np.clip(walk, 20, 48)
    fib = Image.new("L", (W, H), 0); fd = ImageDraw.Draw(fib)
    for c in range(cols):
        for r in range(rows):
            cx, cy = gx[c] + g.normal(0, 1.2 * k), gy[r] + g.normal(0, 1.2 * k)
            d = np.hypot(xx - cx, yy - cy)
            if c in loud:
                # uneven bleed down the column: a slow drift in size plus a few that ran much
                # further or barely spread, each sagging a little downward and elongated its own way
                R0 = sizes[c][r] * k
                cy += 0.12 * R0
                ex = g.uniform(0.85, 1.12)
                box = d < 2.4 * R0
                dx, dy = (xx[box] - cx) / ex, (yy[box] - cy) * ex
                dd = np.hypot(dx, dy)
                ang = np.arctan2(dy, dx)
                R = R0 * (1 + 0.07 * np.sin(3 * ang + r * 1.7) + 0.05 * np.sin(5 * ang + c)
                          + 0.14 * n1[box] + 0.10 * n3[box])
                m = np.clip((R - dd) / (1.4 * k) + 0.5, 0, 1)
                rim = np.clip(1 - (R - dd) / (6 * k), 0, 1) * m          # ink dries darker at the edge
                dens = g.uniform(0.9, 0.97) + 0.08 * rim
                core[box] = np.maximum(core[box], m * np.clip(dens, 0, 1))
                wet = np.clip((R * g.uniform(1.18, 1.45) - dd) / (12 * k), 0, 1) * np.clip(0.55 + 0.35 * n2[box], 0, 1)
                halo[box] = np.maximum(halo[box], wet * 0.6)
                # feathering: ink wicks out along single paper fibres past the edge
                for _ in range(int(30 + R0 / k)):
                    a0 = g.uniform(0, 2 * np.pi)
                    r0 = R0 * g.uniform(0.9, 1.08)
                    L = g.exponential(5) * k + 2 * k
                    a1 = a0 + g.normal(0, 0.7)
                    p0 = (cx + r0 * np.cos(a0) * ex, cy + r0 * np.sin(a0) / ex)
                    bend = g.normal(0, 0.35)
                    pts = [(p0[0] + L * f * np.cos(a1 + bend * f), p0[1] + L * f * np.sin(a1 + bend * f))
                           for f in (0, 0.33, 0.66, 1)]
                    fd.line(pts, fill=int(g.uniform(60, 150)), width=1)
                continue
            box = d < 20 * k
            rad = 7.2 * k * (1 + 0.06 * n3)
            core[box] = np.maximum(core[box], np.clip((rad - d)[box] / 1.6 + 0.5, 0, 1) * g.uniform(0.82, 0.95))
            halo[box] = np.maximum(halo[box], np.clip((rad * 1.45 - d)[box] / (2.5 * k), 0, 1) * 0.35)
    on = ((xx > x0 + 6) & (xx < x1 - 6) & (yy > y0 + 6) & (yy < y1 - 6)).astype(F)
    fibre = blur(np.asarray(fib).astype(F) / 255, 0.9) * on
    core = np.maximum(blur(core * on, 0.8), fibre * 0.6); halo = blur(halo * on, 4.0)
    ink = np.array([0.07, 0.07, 0.09], F)
    tone = 0.9 + 0.1 * n2[..., None]                     # ink pools unevenly; paper fibre still shows
    img = img * (1 - 0.38 * halo[..., None] * (1 - core[..., None]))
    img = img * (1 - core[..., None]) + img * ink * tone * core[..., None] * 1.6
    return to_img(img).resize((1600, 900), Image.LANCZOS)


def wells():
    S = 2                                                # drawn at 2x, then downsampled
    W, H = 1600 * S, 900 * S
    bg = (30, 14, 20)
    im = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(im)
    rng = np.random.default_rng(11)
    heavy = [(-0.62, 3.0), (0.78, 3.9)]                  # (u, z) of the two heavy balls
    beads = []
    while len(beads) < 48:                               # small beads scattered over the visible sheet
        z = 1.5 * (5.2 / 1.5) ** rng.random() ** 0.8
        u = rng.uniform(-0.72, 0.72) * z
        if all(math.hypot(u - hu, z - hz) > 0.75 for hu, hz in heavy) \
                and all(math.hypot(u - bu, z - bz) > 0.12 * bz ** 0.8 for bu, bz in beads):
            beads.append((u, z))

    def height(u, z):
        h = np.zeros_like(u)
        for hu, hz in heavy:
            r = np.hypot(u - hu, z - hz)
            h -= 0.5 / (1 + (r / 0.26) ** 2) ** 0.8
        for bu, bz in beads:
            r2 = (u - bu) ** 2 + (z - bz) ** 2
            h -= 0.035 * np.exp(-r2 / 0.014)
        return h

    fx, fy, y0, cam = 0.62 * W, 0.958 * H, 0.107 * H, 1.0

    def proj(u, z, h):
        return W / 2 + fx * u / z, y0 + fy * (cam - h) / z

    def ball(u, z, h, R, col, glow):
        x, y = proj(u, z, h + R)
        rp = fx * R / z
        sx, sy = proj(u + 0.4 * R, z + 0.3 * R, h)       # its contact shadow on the sheet
        d.ellipse([sx - rp * 1.05, sy - rp * 0.32, sx + rp * 1.05, sy + rp * 0.32], fill=(16, 7, 11))
        if glow:
            g = Image.new("L", (W, H), 0)
            ImageDraw.Draw(g).ellipse([x - rp * 2.6, y - rp * 2.4, x + rp * 2.6, y + rp * 2.4], fill=int(150 * glow))
            g = g.filter(ImageFilter.GaussianBlur(rp * 0.9))
            im.paste(Image.new("RGB", (W, H), tuple(int(c * 255) for c in col)), (0, 0), g)
        n = 28
        for j in range(n, 0, -1):                        # shaded sphere: light from the upper left
            f = j / n
            sh = 0.35 + 0.75 * (1 - f) ** 0.7
            cx, cy = x - rp * 0.35 * (1 - f), y - rp * 0.38 * (1 - f)
            c = tuple(int(min(255, 255 * cc * sh)) for cc in col)
            d.ellipse([cx - rp * f, cy - rp * f, cx + rp * f, cy + rp * f], fill=c)
        hr = rp * 0.22
        d.ellipse([x - rp * 0.45 - hr, y - rp * 0.48 - hr * 0.7, x - rp * 0.45 + hr, y - rp * 0.48 + hr * 0.7],
                  fill=(255, 246, 230))

    us = np.linspace(-6, 6, 1400)
    zs = np.geomspace(8.5, 1.05, 58)                    # rows from far to near
    things = sorted([(hz, "h", hu) for hu, hz in heavy] + [(bz, "b", bu) for bu, bz in beads], reverse=True)
    ti = 0
    line = np.array([241, 228, 207], float)
    for z in zs:
        while ti < len(things) and things[ti][0] >= z:   # objects behind this row are drawn before it
            tz, kind, tu = things[ti]
            if kind == "h":
                ball(tu, tz, float(height(np.array(tu), np.array(tz))), 0.25, (0.86, 0.47, 0.24), 0.9)
            else:
                ball(tu, tz, float(height(np.array(tu), np.array(tz))), 0.026, (0.93, 0.88, 0.80), 0)
            ti += 1
        h = height(us, np.full_like(us, z))
        x, y = proj(us, z, h)
        pts = list(zip(x, y))
        d.polygon(pts + [(x[-1], H + 10), (x[0], H + 10)], fill=bg)
        fade = np.clip((8.6 - z) / 5.5, 0.0, 1) ** 1.6
        c = tuple(int(v) for v in np.array(bg) * (1 - fade) + line * fade)
        d.line(pts, fill=c, width=max(2, int(round(3.4 * S / z ** 0.35))))
    # a soft vignette and grain
    a = np.asarray(im).astype(F) / 255
    yy, xx = np.mgrid[0:H, 0:W].astype(F)
    vig = 1 - 0.45 * (((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H * 0.55) / (H * 0.8)) ** 2)
    a = a * np.clip(vig, 0.35, 1)[..., None] + rng.normal(0, 0.008, a.shape).astype(F)
    return to_img(a).resize((1600, 900), Image.LANCZOS)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    which = sys.argv[2:] or ["pond", "paper", "wells"]
    for name in which:
        im = globals()[name]()
        p = OUT / f"cover-p2r2-{name}.png"
        im.convert("RGB").resize((1600, 900), Image.LANCZOS).save(p)
        print(p)
