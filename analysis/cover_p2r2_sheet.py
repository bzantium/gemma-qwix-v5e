"""Part 2 cover round 2: one contact sheet (A pond, B ink, C wells, D the current cover as the
baseline) and a small preview page that shows each candidate as the post header and as link cards
(400 x 225 and 160 x 90).

    python analysis/cover_p2r2_sheet.py CURRENT_COVER.png PREVIEW_DIR
"""
import html, pathlib, shutil, sys

import plotkit as pk

FIG = pathlib.Path("docs/figures/cover")
TITLE = "A Few Loud Channels: Why Rotation Alone Isn't Enough for 4-bit Gemma 4"
SUB = ("Holding int4 group 128 and MXFP4 fixed on Gemma 4 12B: where the 4-bit loss sits, why, and which "
       "fix brings the model closest back, on one TPU v5e")
DESC = "On Gemma 4 12B, a few loud input channels cause most 4-bit error. Rotation alone barely helps; with GPTQ it keeps the model closest to bf16."
CANDS = [
    ("A", "pond", "cover-p2r2-pond.png", "Dusk pond: many small raindrop rings, two stone ripples run across the water (AI plate, ripples in code)"),
    ("B", "ink", "cover-p2r2-paper.png", "Washi sheet with a grid of ink dots; in two columns every dot has bled into a blot (AI plate, ink in code)"),
    ("C", "wells", "cover-p2r2-wells.png", "Stretched sheet: many small beads barely dent it, two heavy balls sink deep wells (all code)"),
    ("D", "current", None, "Current cover (round 1 pick): the meter bridge twice"),
]

if __name__ == "__main__":
    current, prev = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    shutil.copy(current, FIG / "cover-p2r2-current.png")
    paths = [str(FIG / (f or "cover-p2r2-current.png")) for _, _, f, _ in CANDS]
    print(pk.contact_sheet(paths, FIG / "sheet-p2r2.png", cols=2, title=TITLE))
    prev.mkdir(parents=True, exist_ok=True)
    blocks = []
    for (L, name, _, line), p in zip(CANDS, paths):
        shutil.copy(p, prev / f"{name}.png")
        blocks.append(f"""
<section>
  <h2>{L} &nbsp;{name}</h2><p class="note">{html.escape(line)}</p>
  <div class="post"><img class="cover" src="{name}.png" alt="">
    <h1>{html.escape(TITLE)}</h1><p class="sub">{html.escape(SUB)}</p></div>
  <div class="cards">
    <div class="card" style="width:400px"><img src="{name}.png" width="400" height="225" alt="">
      <div class="ct">{html.escape(TITLE)}</div><div class="cd">{html.escape(DESC)}</div><div class="cu">bzantium.github.io</div></div>
    <div class="row"><img src="{name}.png" width="160" height="90" alt="">
      <div><div class="ct">{html.escape(TITLE)}</div><div class="cu">bzantium.github.io</div></div></div>
  </div>
</section>""")
    shutil.copy(FIG / "sheet-p2r2.png", prev / "sheet.png")
    (prev / "index.html").write_text(f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Part 2 cover, round 2</title>
<style>
body{{margin:0;background:#f3f2ef;font:15px/1.5 -apple-system,system-ui,sans-serif;color:#222}}
main{{max-width:1000px;margin:0 auto;padding:24px}}
section{{background:#fff;border-radius:10px;padding:20px 24px;margin:0 0 28px}}
h2{{margin:0;font-size:20px}} .note{{color:#666;margin:4px 0 16px}}
.post{{max-width:760px}} .cover{{width:100%;border-radius:6px;display:block}}
.post h1{{font-size:28px;line-height:1.25;margin:16px 0 6px}} .sub{{color:#555;margin:0 0 16px}}
.cards{{display:flex;gap:24px;align-items:flex-start;flex-wrap:wrap;border-top:1px solid #eee;padding-top:16px}}
.card{{border:1px solid #ddd;border-radius:8px;overflow:hidden;background:#fff}} .card img{{display:block}}
.card .ct,.card .cd,.card .cu{{padding:0 12px}} .ct{{font-weight:600;font-size:14px;margin-top:8px}}
.cd{{color:#555;font-size:13px}} .cu{{color:#888;font-size:12px;margin:4px 0 10px}}
.row{{display:flex;gap:10px;width:420px;border:1px solid #ddd;border-radius:8px;padding:8px;background:#fff}}
.row img{{border-radius:4px;flex:none}} .row .ct{{margin-top:0}}
</style></head><body><main>
<h1 style="font-size:22px">Part 2 cover, round 2: three new directions and the current cover</h1>
<p><a href="sheet.png">Contact sheet</a></p>
{''.join(blocks)}
</main></body></html>
""")
    print(prev / "index.html")
