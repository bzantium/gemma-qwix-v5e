"""Part 1 figures from results/p1/*.tsv (written by scripts/analyze_p1.py)."""
import csv, sys
import numpy as np
import plotkit as pk

RES = sys.argv[1] if len(sys.argv) > 1 else "results/p1"
OUT = sys.argv[2] if len(sys.argv) > 2 else "docs/figures"
rows = list(csv.DictReader(open(f"{RES}/p1_configs.tsv"), delimiter="\t"))
NAMED = {"g:e2m1/32/e8m0ocp": "MXFP4", "g:e2m1/16/e4m3": "NVFP4-like", "g:int4a/128/bf16": "int4 g128 asym",
         "g:int4/32/bf16": "int4 g32", "g:nf4/64/bf16": "NF4 g64"}
MARK = {"e8m0": "^", "e8m0ocp": "^", "e4m3": "s", "bf16": "o"}

def parse(n):
    if not n.startswith("g:"):
        return None
    e, b, s = n[2:].split("/")
    return e, int(b), s

def frontier(size="blog"):
    t = pk.current()
    col = {"int4": t.blue, "e2m1": t.orange, "nf4": t.aqua, "int4a": t.gray}
    fig, ax = pk.figure(size, height=6.0, title="FP8 block scales make the front; power-of-two scales lag",
                        subtitle="KL to bf16 (log scale, chat text, 48 windows) vs effective bits per weight, Gemma 4 12B-it, weights only",
                        note="Source: results/p1/p1_configs.tsv. Marker: circle bf16 scale, square FP8 E4M3, triangle E8M0. Line: frontier picked on 16 other windows.")
    pk.style_axes(ax, "KL to bf16", "effective bits per weight", grid="y", yfmt=None, xfmt="{:.2f}")
    ax.set_yscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.yaxis.set_major_locator(FixedLocator([0.07, 0.1, 0.15, 0.2, 0.3]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
    pts, front = [], []
    for r in rows:
        p = parse(r["config"])
        if p is None or p[2].startswith("m"):
            continue
        e, b, s = p
        x, y = float(r["eff_bits"]), float(r["kl_score"])
        ax.scatter([x], [y], s=pk.fs(8) ** 2, marker=MARK[s], color=col[e], edgecolor=t.bg, linewidth=pk.fs(1.5), zorder=5)
        pts.append((x, y))
        if r["on_pick_front"] == "True":
            front.append((x, y))
    front.sort()
    if front:
        ax.step([f[0] for f in front], [f[1] for f in front], where="post", color=t.ink2, lw=pk.fs(1.2), zorder=3)
    lab = [(float(r["eff_bits"]), float(r["kl_score"]), NAMED[r["config"]]) for r in rows if r["config"] in NAMED]
    try:
        pk.callouts(ax, lab, avoid=([p[0] for p in pts], [p[1] for p in pts]))
    except Exception:
        for x, y, s in lab:
            ax.annotate(s, (x, y), xytext=(6, 6), textcoords="offset points", fontsize=pk.fs(8.5), color=t.ink)
    pk.legend(ax, [("int4", t.blue), ("FP4 E2M1", t.orange), ("NF4", t.aqua), ("int4 asym", t.gray)], kind="dot", loc="upper right")
    return fig

if __name__ == "__main__":
    r = pk.render_both(frontier, "p1_frontier", OUT,
                       alt="KL to bf16 against effective bits for the block, scale and element sweep on Gemma 4 12B-it: the frontier is NF4 with FP8 E4M3 block scales (KL 0.124 at 4.06 bits to 0.071 at 4.5); E8M0 power-of-two scales sit well above E4M3 at every block size; MXFP4 0.165 and NVFP4-like 0.085.")
    print(r.picture(OUT + "/"))
