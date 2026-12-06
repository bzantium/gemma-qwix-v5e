"""Part 3 figures: whole-model decode time per format, and the magic-number unpack.

  python analysis/plots_p3.py results/p3 docs/figures
"""
import csv, sys
import plotkit as pk

RES = sys.argv[1] if len(sys.argv) > 1 else "results/p3"
OUT = sys.argv[2] if len(sys.argv) > 2 else "docs/figures"
ROWS = [  # (tsv format, label, color)
    ("int4 g128 asym (XLA, best path)", "int4 group 128, XLA", "orange"),
    ("int8 per channel (XLA)", "int8 per channel, XLA", "gray"),
    ("int4 g128 asym (kernel)", "int4 group 128, Pallas kernel", "blue"),
    ("int4 g128 asym + rotation (kernel)", "same + online rotation", "blue"),
]


def decode_rows(batch=1):
    rows = {r["format"]: float(r["ms_per_token"]) for r in csv.DictReader(open(f"{RES}/p3_1_decode.tsv"), delimiter="\t")
            if int(r["batch"]) == batch}
    return [(lab, rows[f], c) for f, lab, c in ROWS if f in rows]


def decode(size="blog"):
    t = pk.current()
    rows = decode_rows(1)
    d = dict((l, v) for l, v, _ in rows)
    base = d["int8 per channel, XLA"]
    xla, ker = base / d["int4 group 128, XLA"], base / d["int4 group 128, Pallas kernel"]
    fig, ax = pk.figure(size, height=3.6, title=f"The kernel turns int4 from {xla:.2f}x int8 into {ker:.2f}x",
                        subtitle="Gemma 4 12B decode on one TPU v5e, batch 1: ms per token (lower is faster)",
                        note="Every linear layer in one format; bf16 output head in all. int8 reads 1.67x the bytes of int4 group 128 per step.",
                        left=2.9, right=0.3, bottom=0.15)
    n = len(rows)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_xlim(0, max(v for _, v, _ in rows) * 1.32)
    pk.bare_axes(ax)
    ax.set_xticks([])
    ax.set_yticks(range(n), [l for l, _, _ in rows], color=t.ink, fontsize=pk.fs(9.5))
    h = pk.bar_width(ax, 22, "y")
    for i, (l, v, c) in enumerate(rows):
        pk.bar(ax, i, v, h, getattr(t, c), horizontal=True)
        pk.value_label(ax, f"{v:.2f} ms  {base / v:.2f}x", (v, i), 8, 0, ha="left", va="center", size=9.5)
    return fig


def unpack(size="blog"):
    t = pk.current()
    fig, ax = pk.canvas("wide", height=4.1, title="Two 4-bit codes become two bf16 numbers with one AND and one OR",
                        subtitle="One 32-bit word holds eight codes; each shift pulls out two of them as 128 + code",
                        bottom=0.3)
    x0, cw = 4.0, 92 / 32           # 32 bit cells across
    def cells(y, bits, colors, labels=None):
        for i, (b, c) in enumerate(zip(bits, colors)):
            pk.tile(ax, x0 + i * cw + 0.08, y, cw - 0.16, 1.5, c, alpha=0.9 if c != t.grid else 1)
            ax.text(x0 + (i + 0.5) * cw, y + 0.75, b, ha="center", va="center", fontsize=pk.fs(8),
                    color=pk.text_on(c) if c != t.grid else t.ink2, fontfamily="monospace")
    # word: bits 31..0, left = bit 31. half 1 = bits 31..16 (codes 7,5,3,1), half 0 = bits 15..0 (codes 6,4,2,0)
    word_codes = [7, 5, 3, 1, 6, 4, 2, 0]
    bits, cols = [], []
    for k, code in enumerate(word_codes):
        bits += ["q" + str(code)] * 4
        cols += [t.blue if code in (0, 1) else t.gray] * 4
    y1, y2 = 6.9, 2.6
    ax.text(x0, y1 + 1.75, "packed word in HBM: codes 0 and 1 sit in the low 4 bits of each 16-bit half",
            fontsize=pk.fs(9), color=t.ink, va="bottom")
    for k in range(8):   # one label per nibble instead of per bit
        pk.tile(ax, x0 + k * 4 * cw + 0.08, y1, 4 * cw - 0.16, 1.5, cols[k * 4], alpha=0.9)
        ax.text(x0 + (k * 4 + 2) * cw, y1 + 0.75, f"code {word_codes[k]}", ha="center", va="center",
                fontsize=pk.fs(8.5), color=pk.text_on(cols[k * 4]))
    ax.text(x0, y2 + 1.75, "(word & 0x000F000F) | 0x43004300, read as two bf16: 128.0 with the code in its last mantissa bits",
            fontsize=pk.fs(9), color=t.ink, va="bottom")
    half = list("0100001100000000")
    bits2, cols2 = [], []
    for h in (1, 0):
        for i, b in enumerate(half):
            if i >= 12:
                bits2.append("q"); cols2.append(t.blue)
            else:
                bits2.append(b); cols2.append(t.grid)
    cells(y2, bits2, cols2)
    ax.text(x0 + 8 * cw, y2 - 0.35, "= 128 + code 1", ha="center", va="top", fontsize=pk.fs(9), color=t.ink)
    ax.text(x0 + 24 * cw, y2 - 0.35, "= 128 + code 0", ha="center", va="top", fontsize=pk.fs(9), color=t.ink)
    return fig


if __name__ == "__main__":
    rows = decode_rows(1)
    d = {l: v for l, v, _ in rows}
    r = pk.render_both(decode, "p3_decode", OUT,
                       alt=f"Decode time per token at batch 1 for Gemma 4 12B on one TPU v5e: int4 group 128 through XLA "
                           f"{d['int4 group 128, XLA']:.2f} ms ({d['int8 per channel, XLA'] / d['int4 group 128, XLA']:.2f}x int8), int8 per channel {d['int8 per channel, XLA']:.2f} ms, "
                           f"int4 group 128 through the Pallas kernel {d['int4 group 128, Pallas kernel']:.2f} ms ({d['int8 per channel, XLA'] / d['int4 group 128, Pallas kernel']:.2f}x int8, "
                           f"about the ratio of the bytes each reads), and {d['same + online rotation']:.2f} ms with Part 2's online rotation.")
    print(r.picture(OUT + "/"))
    r = pk.render_both(unpack, "p3_unpack", OUT,
                       alt="A 32-bit word holds eight 4-bit codes, four in each 16-bit half. Masking the low 4 bits of each half "
                           "and ORing in 0x4300 gives two bfloat16 numbers whose bits read 128.0 plus the code, so a bitcast "
                           "turns two codes into 128 + code 0 and 128 + code 1 without any conversion instruction.")
    print(r.picture(OUT + "/"))
