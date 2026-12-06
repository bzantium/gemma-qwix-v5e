"""P2-2 tables (H5 localization, H6 cause) from one P2-1/P2-2 run.

  python scripts/analyze_p2_2.py results/raw/v5e-p2-1-2026-12-06 results/p2 results/raw/v5e-p2-4-2026-12-06

p2_2_restore.tsv  KL on score windows 16-63 for every bf16-restore row (top tensors by local error
                  per parameter, random tensors at matched share with 3 seeds, whole types), the
                  share of the RTN KL gap recovered, the byte share restored, and recovery / share.
p2_2_cause.tsv    H6 per format: share of local error removed by each intervention at equal
                  parameters (a: top 1% input channels kept, b: same count of weights in the
                  top-max blocks, c: MXFP4 exact block scale), summed over tensors and over the top
                  tensors by error per parameter; plus how often each one wins per tensor.
p2_2_types.tsv    local error share vs parameter share per tensor type.
"""
import json, os, sys, glob
import numpy as np

run, outd, extra = sys.argv[1], sys.argv[2], sys.argv[3:]   # extra: later run dirs, KL rows only (the q whole-type row is in P2-4)
os.makedirs(outd, exist_ok=True)
SC = slice(16, 64)
FMTS = {"g:int4a/128/bf16": "int4 g128 asym", "g:e2m1/32/e8m0ocp": "MXFP4"}
fn = lambda n: n.replace(":", "_").replace("/", "_")
kl = {}
for f in [g for r in [run] + extra for g in sorted(glob.glob(os.path.join(r, "kl", "*.json")))]:
    d = json.load(open(f))
    if "kl_per_window" in d:
        kl[d["config"]] = d
rows = [json.loads(l) for l in open(os.path.join(run, "h5", "h5_stats.jsonl"))]
TYPES = sorted({r["type"] for r in rows})
numel = {}
for r in rows:
    numel[(r["layer"], r["type"])] = r["numel"]
total = sum(numel.values())

out = ["format\trow\tkind\tbyte_share\tkl_score\trecovered\trecovery_over_share"]
for f, name in FMTS.items():
    base = np.mean(kl[f]["kl_per_window"][SC])
    for cfg, d in sorted(kl.items()):
        if f not in cfg or cfg == f or cfg.startswith("ptq:"):
            continue
        k = np.mean(d["kl_per_window"][SC])
        if cfg.startswith("keep:"):
            share = d["kept_share"]; kind = "top" if ":top:" in cfg else "rand"
        else:   # g:fmt@types: only the listed types quantized, the rest bf16
            q = set(cfg.split("@")[1].split("+"))
            share = sum(v for (l, t), v in numel.items() if t not in q) / total
            kind = "type:" + "+".join(t for t in TYPES if t not in q)
        rec = (base - k) / base
        out.append(f"{name}\t{cfg}\t{kind}\t{share:.4f}\t{k:.5f}\t{rec:.3f}\t{rec / share:.2f}")
    out.append(f"{name}\t{f}\tRTN\t0\t{base:.5f}\t0\t")
open(os.path.join(outd, "p2_2_restore.tsv"), "w").write("\n".join(out) + "\n")

cause = ["format\tset\ttensors\tremoved_a\tremoved_b\tremoved_c\twins_a\twins_b\twins_c"]
types = ["format\ttype\tparam_share\terr_share\tratio"]
for f, name in FMTS.items():
    rs = [r for r in rows if r["format"] == f]
    rs.sort(key=lambda r: -r["err"] / r["numel"])
    for label, sub in (("all", rs), ("top 10 by err/param", rs[:10]), ("top 5%", rs[: max(1, len(rs) // 20)])):
        e = sum(r["err"] for r in sub)
        rem = {x: 1 - sum(r.get("err_" + x, r["err"]) for r in sub) / e for x in "abc"}
        has_c = "err_c" in sub[0]
        wins = {x: 0 for x in "abc"}
        for r in sub:
            cand = {x: r["err_" + x] for x in ("abc" if has_c else "ab")}
            wins[min(cand, key=cand.get)] += 1
        c_rem = f"{rem['c']:.3f}" if has_c else ""
        c_win = str(wins["c"]) if has_c else ""
        cause.append(f"{name}\t{label}\t{len(sub)}\t{rem['a']:.3f}\t{rem['b']:.3f}\t{c_rem}\t"
                     f"{wins['a']}\t{wins['b']}\t{c_win}")
    e_all = sum(r["err"] for r in rs)
    for t in TYPES:
        p = sum(r["numel"] for r in rs if r["type"] == t) / total
        e = sum(r["err"] for r in rs if r["type"] == t) / e_all
        types.append(f"{name}\t{t}\t{p:.4f}\t{e:.4f}\t{e / p:.2f}")
open(os.path.join(outd, "p2_2_cause.tsv"), "w").write("\n".join(cause) + "\n")
open(os.path.join(outd, "p2_2_types.tsv"), "w").write("\n".join(types) + "\n")
for x in (out, cause, types):
    print("\n".join(x)); print()

# H6 input statistic quoted in the post: largest-to-median input channel magnitude per tensor
act = np.array([r["act_max_over_median"] for r in rows if r["format"] == "g:int4a/128/bf16"])
top = np.sort(act)[::-1][:6]
open(os.path.join(outd, "p2_2_act.tsv"), "w").write(
    "tensors\tmedian\ttop6\n" + f"{len(act)}\t{np.median(act):.1f}\t{','.join(f'{v:.0f}' for v in top)}\n")
print("act_max_over_median: median", round(float(np.median(act)), 1), "top", [round(float(v)) for v in top])
