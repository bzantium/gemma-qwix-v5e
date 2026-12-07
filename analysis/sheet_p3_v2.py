"""Contact sheet for the Part 3 cover round 2: code-drawn and photoreal paired by concept (D, D', E, E',
F, F'), then link-card thumbnails with the title. Labels are on the sheet only, never on a cover.

    python analysis/sheet_p3_v2.py
"""
import glob
from PIL import Image, ImageDraw, ImageFont
import plotkit as pk

D = "docs/figures/cover/"
TITLE = "Slower Than int8: Making 4-bit Gemma 4 Pay Off on a TPU v5e"
P = [D + f"cover2-{n}.png" for n in ["D-chip", "D-chip-photo", "E-array", "E-array-photo", "F-split", "F-split-photo"]]
out = pk.contact_sheet(P, D + "sheet2-p3.png", cols=2, title=TITLE, letters=False)
im = Image.open(out).convert("RGB"); d = ImageDraw.Draw(im)
f = sorted(glob.glob("/usr/share/fonts/**/DejaVuSans-Bold.ttf", recursive=True))
big, small = (ImageFont.truetype(f[0], 34), ImageFont.truetype(f[0], 24)) if f else (None, None)
L = ["D", "D'", "E", "E'", "F", "F'"]
for (x, y), t in zip([(24, 22), (848, 22), (24, 497), (848, 497), (24, 971), (848, 971)], L):
    d.rectangle([x + 10, y + 10, x + 74, y + 56], fill=(255, 255, 255)); d.text((x + 18, y + 13), t, fill=(0, 0, 0), font=big)
for (x, y), t in zip([(24, 1445), (438, 1445), (852, 1445), (24, 1765), (438, 1765), (852, 1765)], L):
    d.rectangle([x + 6, y + 6, x + 52, y + 38], fill=(255, 255, 255)); d.text((x + 12, y + 8), t, fill=(0, 0, 0), font=small)
im.save(out); print(out)
