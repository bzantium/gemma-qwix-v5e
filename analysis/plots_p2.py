"""Part 2 figures from results/p2/*.tsv and the h6rot rows.

  python analysis/plots_p2.py results/p2 results/raw/v5e-p2-4-2026-12-06/h6rot/h6rot.jsonl docs/figures
"""
import csv, json, sys
import numpy as np
import plotkit as pk

RES = sys.argv[1] if len(sys.argv) > 1 else "results/p2"
H6 = sys.argv[2] if len(sys.argv) > 2 else "results/raw/v5e-p2-4-2026-12-06/h6rot/h6rot.jsonl"
OUT = sys.argv[3] if len(sys.argv) > 3 else "docs/figures"
FN = {"int4 g128 asym": "int4 group 128", "MXFP4": "MXFP4"}


def restore_rows():
    rows = list(csv.DictReader(open(f"{RES}/p2_2_restore.tsv"), delimiter="\t"))
    out = {}
    for f in FN:
        rs = [r for r in rows if r["format"] == f]
        get = lambda kind: [r for r in rs if r["kind"] == kind]
        d = {}
        for lab, kind in (("all kv", "type:k_einsum+kv_einsum"), ("all o", "type:attn_vec_einsum"),
                          ("all q", "type:q_einsum"), ("all down", "type:down_proj")):
            r = get(kind)[0]; d[lab] = (float(r["recovery_over_share"]), float(r["byte_share"]))
        top = [r for r in get("top") if abs(float(r["byte_share"]) - 0.023) < 0.005][0]
        d["worst 2%"] = (float(top["recovery_over_share"]), float(top["byte_share"]))
        rnd = [r for r in get("rand") if abs(float(r["byte_share"]) - 0.022) < 0.005]
        d["random 2%"] = (float(np.mean([float(r["recovery_over_share"]) for r in rnd])), 0.022)
        out[f] = d
    return out


def restore(size="blog"):
    t = pk.current()
    data = restore_rows()
    labs = list(next(iter(data.values())).keys())
    fig, ax = pk.figure(size, height=5.2, title="The key and value projections carry the loss per byte",
                        subtitle="Share of the RTN KL recovered by restoring tensors to bf16, divided by their byte share",
                        note="Gemma 4 12B-it, KL on chat windows 16-63. Worst 2%: tensors ranked by local error; random 2%: mean of 3 seeds. 1x: no better than its size.")
    pk.style_axes(ax, "recovery / byte share", None, grid="y", yfmt="{:g}x")
    pk.category_axis(ax, labs, None)
    cols = {"int4 g128 asym": t.blue, "MXFP4": t.orange}
    w = 0.36
    for j, (f, c) in enumerate(cols.items()):
        for i, lab in enumerate(labs):
            v = data[f][lab][0]
            x = i + (j - 0.5) * w
            pk.bar(ax, x, v, w * 0.92, c)
            pk.value_label(ax, f"{v:.1f}x", (x, v), size=7.5)
    ax.axhline(1.0, color=t.ink2, lw=pk.fs(0.8), ls=(0, (2, 3)), zorder=2)
    ax.set_ylim(0, 1.15 * max(v for d in data.values() for v, _ in d.values()))
    pk.legend(ax, [(FN[f], c) for f, c in cols.items()], kind="square", loc="upper right")
    return fig


def mechanism(size="blog"):
    """Schematic: rounding error per input row is flat; the output error it causes is not."""
    t = pk.current()
    rng = np.random.default_rng(3)
    K = 48
    absx = np.abs(rng.normal(1.0, 0.25, K)); absx[17] = 14.0; absx[33] = 6.0
    err = 0.5 + 0.15 * rng.random(K)
    fig, axs = pk.figure(size, height=5.4, nrows=2, title="A few loud input channels make even rounding error lopsided",
                         subtitle="Example (made-up values): one block of weights feeding one output, row by input channel",
                         hspace=0.6)
    for ax, ys, lab, col in ((axs[0], err, "rounding error per weight row", t.gray),
                             (axs[1], err * absx, "row's share of output error (error x input size)", t.orange)):
        for k in range(K):
            pk.bar(ax, k, ys[k], 0.75, t.orange if (col == t.orange and absx[k] > 3) else (t.gray if col == t.gray else t.ink2))
        pk.style_axes(ax, None, None, grid=None, yfmt=None, baseline=True)
        ax.set_yticks([]); ax.set_xticks([])
        ax.set_xlim(-1, K); ax.set_ylim(0, 1.15 * max(ys))
        pk.panel_title(ax, lab)
    axs[1].set_xlabel("input channels", fontsize=pk.fs(8.5), color=t.ink2)
    pk.value_label(axs[1], "orange: channels with large activations", (17, err[17] * absx[17]), dx=8, dy=-6, ha="left", va="top", size=8)
    return fig


def h6rot_rows():
    rows = [json.loads(l) for l in open(H6)]
    return rows


def rotation(size="blog"):
    t = pk.current()
    rows = h6rot_rows()
    fig, ax = pk.figure(size, height=5.6, title="Rotation helps GPTQ most where the input channels are most uneven",
                        subtitle="Per tensor: local output error of GPTQ divided by that of GPTQ + Hadamard",
                        note="72 tensors per format (12 of 48 layers), local error on the pick windows. Above 1x: the rotation helps.")
    ax.set_xscale("log"); ax.set_yscale("log")
    pk.style_axes(ax, "GPTQ error / GPTQ + Hadamard error", "largest / median input channel magnitude",
                  grid="both", yfmt=lambda v, _=None: f"{v:g}x", xfmt=lambda v, _=None: f"{v:g}")
    cols = {"g:int4a/128/bf16": (t.blue, "int4 group 128"), "g:e2m1/32/e8m0ocp": (t.orange, "MXFP4")}
    for f, (c, _) in cols.items():
        for r in rows:
            if r["format"] == f:
                pk.dot(ax, r["act_max_over_median"], r["gptq"] / r["gptq_had"], c, size=6)
    ax.axhline(1.0, color=t.ink2, lw=pk.fs(0.8), ls=(0, (2, 3)), zorder=2)
    pk.legend(ax, [(lab, c) for c, lab in cols.values()], kind="dot", loc="upper left")
    return fig


if __name__ == "__main__":
    d = restore_rows()
    r = pk.render_both(restore, "p2_restore", OUT,
                       alt="Recovery of the RTN KL per unit of bytes restored to bf16. All key and value projections: "
                           f"{d['int4 g128 asym']['all kv'][0]:.1f}x (int4 group 128) and {d['MXFP4']['all kv'][0]:.1f}x (MXFP4); "
                           f"all o: {d['int4 g128 asym']['all o'][0]:.1f}x and {d['MXFP4']['all o'][0]:.1f}x; all q and all down "
                           "about 1x or less; the worst 2% of tensors by local error 6.2x and 3.1x; random 2% picks about 1x.")
    print(r.picture(OUT + "/"))
    r = pk.render_both(mechanism, "p2_mechanism", OUT,
                       alt="Example with made-up values: rounding error is about even across the weight rows of a block, but "
                           "multiplied by each input channel's activation size, the two channels with large activations "
                           "carry most of the output error.")
    print(r.picture(OUT + "/"))
    rows = h6rot_rows()
    r = pk.render_both(rotation, "p2_rotation", OUT,
                       alt="For each of 72 tensors per format, GPTQ's local error divided by GPTQ + Hadamard's against the input's "
                           "largest-to-median channel ratio: almost every point is above 1x, and the ratio grows with the "
                           "outlier strength (rank correlation 0.71 for int4 group 128, 0.67 for MXFP4).")
    print(r.picture(OUT + "/"))
