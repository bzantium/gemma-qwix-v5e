"""Sheet for the F' tile restyle (2026-12-07, round 2): V3 with three left-side options (V3 shown for
reference), then link-card mocks with the title and small thumbnails. Labels on the sheet only.

    python analysis/sheet_p3_v4.py
"""
import glob
from PIL import Image, ImageDraw, ImageFont

D = "docs/figures/cover/"
TITLE = "Slower Than int8: Making 4-bit Gemma 4 Pay Off on a TPU v5e"
V = [("V3 (sheet3)", "cover2-F-photo-v3-ceramic.png"), ("L1 queue", "cover2-F-photo-L1-queue.png"),
     ("L2 wedge", "cover2-F-photo-L2-wedge.png"), ("L3 sparse", "cover2-F-photo-L3-sparse.png")]
f = sorted(glob.glob("/usr/share/fonts/**/DejaVuSans-Bold.ttf", recursive=True))[0]
fr = f.replace("-Bold", "")
F = lambda n, b=True: ImageFont.truetype(f if b else fr, n)
W, pad = 2 * 960 + 3 * 30, 30
sheet = Image.new("RGB", (W, 2 * 540 + 3 * 30 + 70 + 420 + 60), (245, 245, 247))
d = ImageDraw.Draw(sheet)
d.text((pad, 20), "F' V3, left side redone (right side and plate unchanged)", fill=(20, 20, 20), font=F(34))
y0 = 80
for k, (lab, fn) in enumerate(V):
    im = Image.open(D + fn).convert("RGB").resize((960, 540), Image.LANCZOS)
    x, y = pad + (k % 2) * (960 + pad), y0 + (k // 2) * (540 + pad)
    sheet.paste(im, (x, y))
    d.rectangle([x + 12, y + 12, x + 24 + d.textlength(lab, F(30)), y + 56], fill=(255, 255, 255))
    d.text((x + 18, y + 16), lab, fill=(0, 0, 0), font=F(30))
y = y0 + 2 * (540 + pad) + 10
cw = (W - 5 * pad) // 4
for k, (lab, fn) in enumerate(V):                 # card mock: cover, title, site
    x = pad + k * (cw + pad)
    d.rounded_rectangle([x, y, x + cw, y + cw * 9 // 16 + 110], 14, fill=(255, 255, 255), outline=(220, 220, 225))
    th = Image.open(D + fn).convert("RGB").resize((cw, cw * 9 // 16), Image.LANCZOS)
    sheet.paste(th, (x, y))
    words, lines, cur = TITLE.split(), [], ""
    for w_ in words:
        t = (cur + " " + w_).strip()
        if d.textlength(t, F(21)) > cw - 28: lines.append(cur); cur = w_
        else: cur = t
    lines.append(cur)
    for i, ln in enumerate(lines[:2]):
        d.text((x + 14, y + cw * 9 // 16 + 12 + i * 27), ln, fill=(20, 20, 20), font=F(21))
    d.text((x + 14, y + cw * 9 // 16 + 76), "bzantium.github.io", fill=(120, 120, 128), font=F(17, False))
    d.text((x, y + cw * 9 // 16 + 122), lab, fill=(0, 0, 0), font=F(22))
    sm = Image.open(D + fn).convert("RGB").resize((160, 90), Image.LANCZOS)
    sheet.paste(sm, (x + cw - 160, y + cw * 9 // 16 + 122))
sheet = sheet.crop((0, 0, W, y + cw * 9 // 16 + 230))
sheet.save(D + "sheet4-p3.png"); print(D + "sheet4-p3.png")
