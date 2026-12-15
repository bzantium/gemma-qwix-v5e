"""Part 3 cover F' (owner pick 2026-12-07), data tiles redrawn so they sit in the photo: same plate
(docs/figures/cover/ai/p3-plate-pair-3.png, no new image call), same layout and meaning.

Left package: oversized unpacked slabs, stacked tidy and crowding the channel, die dark. Right package:
small packed tiles in orderly rows in the channel, unpacked only at the die's edge (4x the volume),
die lit. Tiles are rendered as sprites at 2x and downsampled: rounded slabs seen from the plate's
viewpoint (top face foreshortened, front face visible), a vertical gradient on the top face from the
plate's top-left key light, a thin specular rim, a soft contact shadow toward the bottom right, and,
depending on the variant, a translucent body and an inner glow.

  V1 glass     translucent cyan glass, faint inner glow on packed tiles, calm unpacked slabs
  V2 light     luminous packets with a soft bloom and a faint light trail along the right channel
  V3 ceramic   opaque satin tiles, no glow, the quietest

    python analysis/cover_ai_p3_fprime.py OUTDIR
"""
import pathlib, sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "docs/figures/cover")
PLATE = pathlib.Path("docs/figures/cover/ai/p3-plate-pair-3.png")
K = 4 ** (1 / 3)
SS = 2                                     # supersampling of the tile layer
FULL = (251, 188, 4)


def soften(mask, r):
    m = Image.fromarray((np.clip(mask, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(r))
    return np.asarray(m).astype(float) / 255


def light_die(img):
    """The right die lit from its left edge (amber light gated by the plate's luminance); the left die a
    little darker. Same as analysis/cover_ai_p3_composite.py."""
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    in_r = (xx > 1962) & (xx < 2345) & (yy > 606) & (yy < 904)
    mask = soften(np.where(in_r, np.exp(-np.maximum(xx - 1940, 0) / 330), 0), 8)
    lum = np.clip((img.mean(-1, keepdims=True) - 0.05) / 0.35, 0, 1)
    add = np.array(FULL) / 255 * mask[..., None] * (0.25 + 2.6 * lum)
    img = 1 - (1 - img) * (1 - np.clip(add, 0, 1))
    in_l = (xx > 700) & (xx < 1080) & (yy > 606) & (yy < 904)
    return img * (1 - 0.3 * soften(in_l.astype(float), 8))[..., None]


def mix(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


class Layer:
    def __init__(self, W, H):
        self.W, self.H = W, H
        new = lambda: Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
        self.col, self.glow, self.spill = new(), new(), new()
        self.shadow = Image.new("L", (W * SS, H * SS), 0)

    def tile(self, x, y, w, style, base, glow=0.0, alpha=1.0, shadow=0.55, warm=0.0):
        """A rounded slab whose top face has its top-left corner at plate (x, y): width w, top depth
        0.55 w, front face 0.28 w (the plate is seen from above and slightly in front)."""
        s = SS
        w2, d2, h2 = int(w * s), int(0.55 * w * s), int(0.28 * w * s)
        r = int(0.18 * w * s)
        X, Y = int(x * s), int(y * s)
        # contact shadow (ambient occlusion right under the slab, a softer cast toward the bottom right)
        sd = ImageDraw.Draw(self.shadow)
        sd.rounded_rectangle([X + 0.04 * w2, Y + 0.5 * d2, X + w2 + 0.12 * w2, Y + d2 + h2 + 0.22 * d2],
                             radius=r, fill=int(255 * shadow))
        A = lambda f: int(255 * min(1, alpha * f))
        sp = Image.new("RGBA", (w2 + 2, d2 + h2 + 2), (0, 0, 0, 0))
        # front face: darker, a little lighter toward the bottom where it picks up bounce light
        front = Image.new("RGBA", sp.size, (0, 0, 0, 0))
        g = np.linspace(0, 1, h2 + r)[:, None]
        c0, c1 = np.array(mix(base, (0, 0, 0), 0.5)), np.array(mix(base, (0, 0, 0), 0.35))
        rows = (c0 * (1 - g) + c1 * g).astype(np.uint8)
        arr = np.repeat(rows[:, None, :], w2, 1)
        fa = Image.fromarray(np.concatenate([arr, np.full(arr.shape[:2] + (1,), A(1.1), np.uint8)], -1), "RGBA")
        m = Image.new("L", sp.size, 0)
        ImageDraw.Draw(m).rounded_rectangle([0, d2 - r, w2, d2 + h2], radius=r, fill=255)
        front.paste(fa, (0, d2 - r), m.crop((0, d2 - r, w2, d2 + h2)))
        sp = Image.alpha_composite(sp, front)
        # top face: lighter at the far edge (key light from the top left), a soft center for glass
        g = np.linspace(0, 1, d2)[:, None]
        hi = np.array(mix(base, (255, 255, 255), 0.4 if style == "light" else 0.28))
        rows = (hi * (1 - g) + np.array(base) * g)
        arr = np.repeat(rows[:, None, :], w2, 1)
        xx = np.linspace(-1, 1, w2)[None, :]
        if style == "light":                       # emissive: a bright core
            yy = np.linspace(-1, 1, d2)[:, None]
            core = np.exp(-(xx ** 2 + yy ** 2) * 1.6)[..., None]
            arr = arr * (1 - 0.6 * core) + np.array([235, 250, 255]) * 0.6 * core
        else:                                      # left-to-right falloff
            arr = arr * (1.04 - 0.08 * (xx[..., None] + 1) / 2)
        arr = np.clip(arr, 0, 255).astype(np.uint8)
        ta = Image.fromarray(np.concatenate([arr, np.full(arr.shape[:2] + (1,), A(1.0), np.uint8)], -1), "RGBA")
        m = Image.new("L", (w2, d2), 0)
        ImageDraw.Draw(m).rounded_rectangle([0, 0, w2 - 1, d2 - 1], radius=r, fill=255)
        top = Image.new("RGBA", sp.size, (0, 0, 0, 0))
        top.paste(ta, (0, 0), m)
        sp = Image.alpha_composite(sp, top)
        d = ImageDraw.Draw(sp)
        # edges: a specular line on the far edge, a darker seam where the top meets the front
        d.arc([1, 1, 2 * r, 2 * r], 180, 270, fill=(255, 255, 255, A(0.9)), width=max(2, w2 // 40))
        d.line([r, 1, w2 - r, 1], fill=(255, 255, 255, A(0.9)), width=max(2, w2 // 40))
        d.line([1, r, 1, d2 - r], fill=(255, 255, 255, A(0.45)), width=max(1, w2 // 60))
        d.line([r // 2, d2 - 1, w2 - r // 2, d2 - 1], fill=mix(base, (0, 0, 0), 0.25) + (A(0.8),),
               width=max(1, w2 // 60))
        if warm:                                   # the lit die's light on the near side
            d.line([w2 - 2, r, w2 - 2, d2 + h2 - r], fill=FULL + (int(255 * warm),), width=max(2, w2 // 30))
        # occlusion inside the tile layer, so a slab on top darkens the slabs under it
        pad = int(0.5 * w2)
        sh = Image.new("RGBA", (w2 + 2 * pad, d2 + h2 + 2 * pad), (0, 0, 0, 0))
        ImageDraw.Draw(sh).rounded_rectangle([pad + 0.08 * w2, pad + 0.35 * d2, pad + w2 + 0.1 * w2,
                                              pad + d2 + h2 + 0.25 * d2], radius=r, fill=(4, 8, 16, int(255 * shadow)))
        self.col.alpha_composite(sh.filter(ImageFilter.GaussianBlur(0.12 * w2)), (X - pad, Y - pad))
        self.col.alpha_composite(sp, (X, Y))
        if glow:
            ImageDraw.Draw(self.glow).rounded_rectangle([X, Y, X + w2, Y + d2 + h2], radius=r,
                                                        fill=base + (int(255 * glow),))
            ImageDraw.Draw(self.spill).ellipse([X - 0.25 * w2, Y + 0.6 * d2, X + 1.25 * w2, Y + d2 + h2 + 0.6 * d2],
                                               fill=base + (int(255 * glow),))

    def apply(self, img, glow_r=10, glow_a=0.9, spill_a=0.0):
        W, H = self.W, self.H
        down = lambda im: im.resize((W, H), Image.LANCZOS)
        f = lambda im, r: np.asarray(down(im.filter(ImageFilter.GaussianBlur(r * SS)))).astype(float) / 255
        sh = f(self.shadow, 7)[..., None]
        img = img * (1 - 0.8 * sh)
        if spill_a:                                # light pooling on the copper under emissive tiles
            sp = f(self.spill, 10)
            img = 1 - (1 - img) * (1 - sp[..., :3] * sp[..., 3:] * spill_a)
        gl = f(self.glow, glow_r)
        img = 1 - (1 - img) * (1 - gl[..., :3] * gl[..., 3:] * glow_a)
        c = np.asarray(down(self.col)).astype(float) / 255
        out = img * (1 - c[..., 3:]) + c[..., :3] * c[..., 3:]
        if glow_a:                                 # a little bloom over the tiles themselves
            out = 1 - (1 - out) * (1 - 0.35 * gl[..., :3] * gl[..., 3:] * glow_a)
        o = Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))
        ob = np.asarray(o.filter(ImageFilter.GaussianBlur(0.6))).astype(float) / 255
        a = np.clip(c[..., 3:] * 1.5, 0, 1)
        return Image.fromarray((np.clip(ob * a + out * (1 - a), 0, 1) * 255).astype(np.uint8))


# packed color, unpacked color, alpha, packed glow, unpacked glow, spill
STYLES = {
    "glass": ((86, 190, 250), (104, 164, 222), 0.6, 0.5, 0.0, 0.0),
    "light": ((90, 200, 255), (110, 172, 230), 1.0, 1.0, 0.3, 1.0),
    "ceramic": ((80, 160, 226), (106, 150, 200), 1.0, 0.0, 0.0, 0.0),
}


NEAR_STACK = (383, 752, 562, 892)                 # the left memory module's near stack (plate px)
GAP_Y = 726                                       # slab top in the gap between the two stacks


def render(style, left="pile"):
    """left: pile (sheet3), queue, wedge or sparse (the left-side options of 2026-12-07)."""
    img0 = np.asarray(Image.open(PLATE).convert("RGB")).astype(float) / 255
    img0 = light_die(img0)
    H, W = img0.shape[:2]
    pack, big, alpha, gp, gb, spill = STYLES[style]
    L = Layer(W, H)
    w0 = 36                                       # packed tile width (plate px)
    wb = w0 * K                                   # unpacked: 4x the volume
    dim = (44, 80, 128)                           # same blue family, in the dim package
    calm = "ceramic" if style == "light" else style  # the jammed slabs never glow
    T = lambda x, y, w, sh=0.7, c=dim: L.tile(x, y, w, calm, c, alpha=max(alpha, 0.9), shadow=sh)
    occlude = False
    if left == "pile":
        # left package, channel x 570..670: the unpacked slabs (drawn a bit larger so the jam reads at
        # thumbnail size) overflow the channel and pile up in a second and third layer
        wl = wb * 1.2
        ImageDraw.Draw(L.shadow).rounded_rectangle([SS * 600, SS * 660, SS * 735, SS * 905], radius=SS * 20, fill=150)
        for j in range(4):
            for i in range(2):
                T(552 + i * 66, 640 + j * 58, wl, 0.75)
        for j in range(3):
            T(585, 640 + j * 58 + 14, wl, 0.6, mix(dim, (255, 255, 255), 0.03))
        for j in range(2):
            T(570, 640 + j * 58 + 30, wl, 0.5, mix(dim, (255, 255, 255), 0.06))
    elif left == "queue":
        # one file, bumper to bumper, from the substrate through the gap between the memory stacks and
        # across the channel; only the first slab reaches the die's edge
        occlude = True
        for x in (389, 447, 505, 564, 622, 680):     # joints on the stack edge (x 562)
            T(x, GAP_Y, wb, 0.6)
    elif left == "wedge":
        # two slabs too wide for the channel, seated wall to wall at its mouth; a short line behind
        occlude = True
        ww = 134
        T(560, 712, ww, 0.8)
        for x in (398, 458):
            T(x, GAP_Y, wb, 0.6)
    elif left == "sparse":
        # few bytes per unit time: three slabs, far apart
        occlude = True
        T(430, GAP_Y, wb, 0.6)
        T(600, 660, wb, 0.65)
        T(612, 812, wb, 0.65)
    # right package, channel x 1836..1936: small packed tiles in two tidy columns
    for j in range(5):
        for i in range(2):
            L.tile(1846 + i * 46, 652 + j * 44, w0, style, pack, glow=gp, alpha=alpha, shadow=0.5)
    # unpacked only at the die's edge
    for j in range(3):
        L.tile(1946, 660 + j * 74, wb, style, big, glow=gb, alpha=max(alpha, 0.85), shadow=0.55, warm=0.5)
    out = L.apply(img0, glow_a=0.9 if gp else 0.0, spill_a=spill)
    if occlude:                                   # the near memory stack hides what sits in the gap
        x0, y0, x1, y1 = NEAR_STACK
        m = np.zeros((H, W)); m[y0:y1, x0:x1] = 1
        m = soften(m, 1.2)[..., None]
        o = np.asarray(out).astype(float) / 255
        out = Image.fromarray((np.clip(img0 * m + o * (1 - m), 0, 1) * 255).astype(np.uint8))
    return out


def crops(im, tag):
    a = im.crop((500, 600, 740, 900)).resize((480, 600), Image.LANCZOS)
    b = im.crop((1800, 600, 2080, 900)).resize((560, 600), Image.LANCZOS)
    c = Image.new("RGB", (1060, 600)); c.paste(a, (0, 0)); c.paste(b, (500, 0))
    c.save(f"/tmp/claude-1000/s/332812244727/scratchpad/zoom-{tag}.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 2 and sys.argv[2] == "left":
        for i, lf in enumerate(("queue", "wedge", "sparse"), 1):
            im = render("ceramic", lf)
            im.resize((1600, 900), Image.LANCZOS).save(OUT / f"cover2-F-photo-L{i}-{lf}.png")
            im.crop((250, 560, 1150, 960)).save(f"/tmp/claude-1000/s/332812244727/scratchpad/left-L{i}.png")
            print(OUT / f"cover2-F-photo-L{i}-{lf}.png")
    else:
        for i, st in enumerate(("glass", "light", "ceramic"), 1):
            im = render(st)
            im.resize((1600, 900), Image.LANCZOS).save(OUT / f"cover2-F-photo-v{i}-{st}.png")
            crops(im, f"v{i}")
            print(OUT / f"cover2-F-photo-v{i}-{st}.png")
