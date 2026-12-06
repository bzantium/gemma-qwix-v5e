"""Part 2 photoreal covers: what carries the meaning drawn in code over the AI plates.

- console: the plate's sixteen LED meters are all dark; here two of them are lit to the top (red at
  the top, amber, green) and the other fourteen show the same few low green segments. Lit segments
  are added as light (with a soft glow), so the glass and grain of the plate show around them.
- ice: the plate's tray is empty; here every one of its 4 x 8 cells gets the same water fill (a cool
  tint and a highlight at the same place in each cell), so the evenness is exact.
- sand: the plate already holds the two cones and the raked circles; nothing is added (checked by
  eye: two cones, one level raked bed).

Each candidate is written with and without one message line (the owner has not settled whether a
cover carries one), then all go on one contact sheet with card-size thumbnails.

    python analysis/cover_ai_p2_composite.py OUTDIR
"""
import pathlib, sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import plotkit as pk

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "docs/figures/cover")
AI = pathlib.Path("docs/figures/cover/ai")
MSG = "spread the spikes, then let GPTQ round"
TITLE = "A Few Loud Channels: Why Rotation Fixes 4-bit Gemma 4 Only With GPTQ"
S = 2752 / 800  # plate pixels per preview pixel (positions below were read on an 800 px preview)


def console(even=False):
    img = np.asarray(Image.open(AI / "p2-plate-console-1.png").convert("RGB")).astype(float) / 255
    H, W = img.shape[:2]
    light = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(light)
    loud = {4, 11}
    nseg, y0, y1, ww = 22, 34 * S, 120 * S, 9 * S
    for i in range(16):
        cx = (128.5 + 36.3 * i) * S
        lit = 6 if even else nseg if i in loud else 4  # even: about the same lit total (2*22+14*4 = 100 ~ 16*6)
        for k in range(lit):
            yb = y1 - (y1 - y0) * k / nseg
            yt = yb - (y1 - y0) / nseg * 0.62
            f = k / nseg
            col = (255, 52, 36) if f > 0.82 else (255, 176, 40) if f > 0.6 else (70, 236, 110)
            d.rectangle([cx - ww / 2, yt, cx + ww / 2, yb], fill=col)
    # darken the plate's own dummy segments and scale marks inside each meter window, so only the
    # code-drawn lights read (the marks look like tiny numbers, and uneven dummies broke "even")
    win = Image.new("L", (W, H), 0)
    dw = ImageDraw.Draw(win)
    for i in range(16):
        cx = (128.5 + 36.3 * i) * S
        dw.rectangle([cx - 11 * S, 30 * S, cx + 11 * S, 123 * S], fill=255)
    m = np.asarray(win.filter(ImageFilter.GaussianBlur(1.5 * S))).astype(float)[..., None] / 255
    img = img * (1 - 0.82 * m)
    seg = np.asarray(light).astype(float) / 255
    glow = np.asarray(light.filter(ImageFilter.GaussianBlur(14 * S / 3.44))).astype(float) / 255
    img = 1 - (1 - img) * (1 - seg * 0.95) * (1 - glow * 0.9)  # screen blend: light on dark glass
    return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))


def ice():
    base = Image.open(AI / "p2-plate-ice-2.png").convert("RGB")
    img = np.asarray(base).astype(float) / 255
    H, W = img.shape[:2]
    tint = Image.new("RGB", (W, H), (255, 255, 255))
    hi = Image.new("L", (W, H), 0)
    dt, dh = ImageDraw.Draw(tint), ImageDraw.Draw(hi)
    for r in range(4):
        for c in range(8):
            cx, cy = (339.5 + 46.0 * c) * S, (157.5 + 44.2 * r) * S
            w, h = 15.5 * S, 14.0 * S
            dt.rounded_rectangle([cx - w, cy - h, cx + w, cy + h], radius=3 * S, fill=(168, 206, 228))
            dh.ellipse([cx - w * 0.72, cy - h * 0.78, cx - w * 0.05, cy - h * 0.48], fill=150)
    t = np.asarray(tint.filter(ImageFilter.GaussianBlur(2.5))).astype(float) / 255
    hl = np.asarray(hi.filter(ImageFilter.GaussianBlur(6))).astype(float)[..., None] / 255
    img = img * t
    img = img + (1 - img) * hl * 0.85
    return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))


def diptych():
    """The same console's meter bridge twice, stacked: two meters pinned (top), all sixteen even (bottom)."""
    a, b = console(), console(even=True)
    x0, x1 = int(98 * S), int(702 * S)
    cw = x1 - x0
    gap = int(cw * 0.012)
    sh = (int(cw * 9 / 16) - gap) // 2
    y0 = int(4 * S)
    out = Image.new("RGB", (cw, 2 * sh + gap), (12, 10, 9))
    out.paste(a.crop((x0, y0, x1, y0 + sh)), (0, 0)); out.paste(b.crop((x0, y0, x1, y0 + sh)), (0, sh + gap))
    return out


def sand():
    return Image.open(AI / "p2-plate-sand-3.png").convert("RGB")


def frame(im, msg, ink, out, bg="#000000", y=80, box=False, size=24):
    W, H = im.size
    cw = min(W, int(H * 16 / 9)); ch = int(cw * 9 / 16); x0 = (W - cw) // 2; y0 = (H - ch) // 2
    photo = np.asarray(im.crop((x0, y0, x0 + cw, y0 + ch)).resize((1600, 900), Image.LANCZOS))
    s = pk.Surface("photo", bg=bg, ink=ink, ink2=ink, line=ink, accent=ink, accent2=ink, glow=None, note="")
    fig, ax, s = pk.cover_canvas(s)
    ax.imshow(photo, extent=(0, 160, 0, 90), origin="upper", zorder=0, interpolation="bilinear")
    ax.set_xlim(0, 160); ax.set_ylim(0, 90)
    if msg:
        pk.cover_message(ax, s, 10, y, msg, box=box, size=size)
    return pk.save_cover(fig, out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plain, lined = [], []
    # message per plate: boxed on the console's busy desk and the garden's dark wall, plain on concrete
    for name, f, ink, bg, y, box in (("console", console, "#f4efe6", "#141210", 10, True),
                                      ("console-split", diptych, "#f4efe6", "#141210", 10, True),
                                      ("sand", sand, "#1f2224", "#ece9e2", 80, True)):
        im = f()
        plain.append(frame(im, None, ink, OUT / f"cover6-{name}.png"))
        lined.append(frame(im, MSG, ink, OUT / f"cover6-{name}-msg.png", bg, y, box))
    print(pk.contact_sheet(plain, OUT / "sheet6.png", title=TITLE))
    print(pk.contact_sheet(lined, OUT / "sheet6-msg.png", title=TITLE))


if __name__ == "__main__":
    main()
