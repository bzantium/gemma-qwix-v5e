"""Cover round 5: our own dial faces and block pattern composited onto the AI plates.

The image model draws blank dials and a generic tile; everything that carries meaning is drawn here:
each dial gets its ticks (left: doublings only, E8M0; right: eight per doubling, E4M3, over the same
three doublings), the same needle value (between ticks on the left, next to a tick on the right) and
its name; both tiles get the same 8 x 4 pattern of light and dark cells. Marks are applied as a
multiplicative ink layer, so the plate's own light, grain and falloff show through them.

    python analysis/cover_ai_composite.py OUTDIR
"""
import math, pathlib, sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "docs/figures/cover")
AI = pathlib.Path("docs/figures/cover/ai")
POW2 = [1, 2, 4, 8]
FINE = sorted({2 ** e * (1 + m / 8) for e in range(3) for m in range(8)} | {8})
NEEDLE = 2.8
CODES = np.random.default_rng(7).integers(0, 8, size=(4, 8))
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"

# measured on each plate (pixels of the 2752 x 1536 original): dial face center and radii, and the
# tile's top face as back-left, back-right, front-right, front-left
PLATES = {
    "kraft": dict(file="plate-kraft-1.png",
                  dials=[(832, 940, 252, 252), (1975, 938, 248, 250)],
                  tiles=[[(680, 292), (1076, 292), (1045, 397), (606, 399)],
                         [(1728, 295), (2188, 295), (2200, 396), (1756, 398)]]),
    "bench": dict(file="plate-bench-2.png",
                  dials=[(748, 975, 214, 216), (2012, 975, 222, 222)],
                  tiles=[[(600, 491), (975, 491), (938, 551), (558, 552)],
                         [(1775, 492), (2142, 492), (2190, 550), (1820, 552)]]),
    "linen": dict(file="plate-linen-3.png",
                  dials=[(892, 942, 194, 194), (1932, 945, 196, 198)],
                  tiles=[[(750, 470), (1097, 470), (1068, 533), (702, 533)],
                         [(1725, 470), (2070, 470), (2120, 535), (1750, 535)]]),
}


def dial_ink(R, ticks, name, ss=3):
    """A square ink layer for one dial of radius R: white = no ink, darker = ink (multiplied in)."""
    S = 2 * R * ss
    im = Image.new("RGB", (S, S), (255, 255, 255))
    d = ImageDraw.Draw(im)
    c = S / 2
    a0, sweep = 225, 270
    ang = lambda v: math.radians(a0 - sweep * math.log2(v) / 3)
    ink = (52, 44, 38)
    r_out = 0.86 * c
    d.arc([c - r_out, c - r_out, c + r_out, c + r_out], start=-a0, end=-a0 + sweep, fill=ink, width=int(0.008 * S))
    for v in ticks:
        big = v in POW2
        t = ang(v)
        r2 = r_out - (0.16 if big else 0.085) * c
        w = int((0.022 if big else 0.010) * S)
        d.line([(c + r_out * math.cos(t), c - r_out * math.sin(t)), (c + r2 * math.cos(t), c - r2 * math.sin(t))],
               fill=ink, width=w)
    f = ImageFont.truetype(FONT, int(0.13 * c))
    d.text((c, c + 0.42 * c), name, font=f, fill=(92, 82, 72), anchor="mm")
    # needle shadow, needle, hub
    t = ang(NEEDLE)
    tip, tail = 0.80 * c, 0.16 * c
    for dx, dy, col, w in ((0.018 * S, 0.022 * S, (200, 192, 182), 0.020), (0, 0, (196, 46, 30), 0.016)):
        d.line([(c - tail * math.cos(t) + dx, c + tail * math.sin(t) + dy),
                (c + tip * math.cos(t) + dx, c - tip * math.sin(t) + dy)], fill=col, width=int(w * S))
    hr = 0.055 * c
    d.ellipse([c - hr, c - hr, c + hr, c + hr], fill=(40, 34, 30))
    return im.resize((2 * R, 2 * R), Image.LANCZOS)


def tile_pattern(w=800, h=400):
    """The block: 8 x 4 cells on a white glaze, in multiplicative ink (white = glaze)."""
    im = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(im)
    m, g = 0.035 * w, 0.012 * w
    cw, ch = (w - 2 * m) / 8, (h - 2 * m) / 4
    for r in range(4):
        for c in range(8):
            t = CODES[r, c] / 7
            v = int(225 - 185 * t)
            d.rectangle([m + c * cw + g, m + r * ch + g, m + (c + 1) * cw - g, m + (r + 1) * ch - g], fill=(v, v, v - 4))
    return im


def perspective_coeffs(dst, src):
    """Coefficients for PIL's PERSPECTIVE transform mapping output points dst to input points src."""
    A, B = [], []
    for (x, y), (u, v) in zip(dst, src):
        A += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        B += [u, v]
    return np.linalg.solve(np.array(A, float), np.array(B, float)).tolist()


def composite(name):
    cfg = PLATES[name]
    base = Image.open(AI / cfg["file"]).convert("RGB")
    W, H = base.size
    img = np.asarray(base).astype(float) / 255
    # tiles: repaint the top face as plain glaze with the plate's own light, then multiply our pattern in
    for quad in cfg["tiles"]:
        mask = Image.new("L", (W, H), 0)
        ImageDraw.Draw(mask).polygon(quad, fill=255)
        mk = np.asarray(mask) > 0
        L = img.mean(2)
        ys, xs = np.nonzero(mk)
        bright = L[ys, xs] > np.percentile(L[ys, xs], 70)
        X = np.c_[xs[bright], ys[bright], np.ones(bright.sum())]
        glaze = np.stack([np.linalg.lstsq(X, img[ys[bright], xs[bright], k], rcond=None)[0] for k in range(3)], 1)
        fill = np.c_[xs, ys, np.ones(len(xs))] @ glaze
        noise = np.random.default_rng(1).normal(0, 0.012, (len(xs), 1))
        img[ys, xs] = np.clip(fill + noise, 0, 1)
        pat = tile_pattern()
        src = [(0, 0), (pat.width, 0), (pat.width, pat.height), (0, pat.height)]
        warped = pat.transform((W, H), Image.PERSPECTIVE, perspective_coeffs(quad, src), Image.BICUBIC, fillcolor=(255, 255, 255))
        ink = np.asarray(warped).astype(float) / 255
        soft = np.asarray(mask.filter(ImageFilter.GaussianBlur(1.2))).astype(float)[..., None] / 255
        img = img * (1 - soft + soft * ink)
    # dials: an ink layer per dial, multiplied in inside a soft-edged ellipse
    for (cx, cy, rx, ry), ticks, label in zip(cfg["dials"], (POW2, FINE), ("MXFP4", "NVFP4")):
        R = max(rx, ry)
        ink = dial_ink(R, ticks, label).resize((2 * rx, 2 * ry), Image.LANCZOS)
        layer = Image.new("RGB", (W, H), (255, 255, 255)); layer.paste(ink, (cx - rx, cy - ry))
        mask = Image.new("L", (W, H), 0)
        ImageDraw.Draw(mask).ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
        soft = np.asarray(mask.filter(ImageFilter.GaussianBlur(2))).astype(float)[..., None] / 255
        lay = np.asarray(layer.filter(ImageFilter.GaussianBlur(0.6))).astype(float) / 255
        img = img * (1 - soft + soft * lay)
    out = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    cw = int(H * 16 / 9); x0 = (W - cw) // 2
    return out.crop((x0, 0, x0 + cw, H)).resize((1600, 900), Image.LANCZOS)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    paths = []
    for n in PLATES:
        p = OUT / f"cover5-{n}.png"; composite(n).save(p, optimize=True); paths.append(p); print(p)
    if "--sheet" in sys.argv:
        import plotkit as pk
        print(pk.contact_sheet(paths, OUT / "sheet5.png", title="MXFP4 vs NVFP4: The Scale Is the Format"))
