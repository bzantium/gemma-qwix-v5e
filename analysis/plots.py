"""Figures from results/*.tsv with plotkit: name.png and name-dark.png in docs/figures/.

    uv run python analysis/plots.py
"""
import csv
import os

import plotkit as pk

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "docs", "figures")


def tsv(name):
    with open(os.path.join(ROOT, "results", f"{name}.tsv")) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def example(size="blog"):
    rows = tsv("example")
    by_tag = {}  # one line per run tag (the source column starts with it)
    for r in rows:
        by_tag.setdefault(r["source"].split("/")[0], []).append(r)
    xs = sorted({int(r["size"]) for r in rows})
    t = pk.current()
    fig, ax = pk.figure(size, title="TITLE STATES THE FINDING",
                        subtitle="What is plotted, units, hardware", note="Source: results/example.tsv")  # fmt: skip
    pk.style_axes(ax, "ms")
    pk.category_axis(ax, xs, "size")
    for color, (tag, rs) in zip(t.series, by_tag.items()):  # at most three series
        rs = sorted(rs, key=lambda r: int(r["size"]))
        ys = [float(r["ms"]) for r in rs]
        pk.line(ax, [xs.index(int(r["size"])) for r in rs], ys, color, tag, f"{ys[-1]:.2f}")
    if len(by_tag) > 1:
        pk.legend(ax, [(tag, c) for c, tag in zip(t.series, by_tag)], kind="line")
    return fig


if __name__ == "__main__":
    r = pk.render_both(example, "example", FIG, alt="ONE SENTENCE WITH THE KEY NUMBERS.")
    print(r.picture("docs/figures/"))
