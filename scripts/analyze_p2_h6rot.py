"""Review P5 check (journal Round 26): does rotation help GPTQ where H6 found the cause?

  python scripts/analyze_p2_h6rot.py results/raw/v5e-p2-4-2026-12-06/h6rot/h6rot.jsonl results/p2

Per format: summed relative local error (err / wnorm) of each variant (RTN, RTN + build Hadamard, RTN + 32-wide Hadamard,
GPTQ, GPTQ + Hadamard), and the Spearman rank correlation over tensors between act_max_over_median
and the gain log(err_gptq / err_gptq_had) (and log(err_rtn / err_rtn_had)). Rule fixed before the
run: the causal sentence stays only if the GPTQ gain has Spearman >= 0.3 in both formats and the
summed GPTQ + Hadamard error is below GPTQ's. Writes p2_h6rot.tsv (summary) and p2_h6rot_types.tsv.
"""
import json, os, sys
import numpy as np

src, outd = sys.argv[1], sys.argv[2]
os.makedirs(outd, exist_ok=True)
rows = [json.loads(l) for l in open(src)]
V = ["rtn", "rtn_had", "rtn_had32", "gptq", "gptq_had"]
FMTS = {"g:int4a/128/bf16": "int4 g128 asym", "g:e2m1/32/e8m0ocp": "MXFP4"}


def rank(x):
    r = np.empty(len(x)); r[np.argsort(x)] = np.arange(len(x)); return r


def spear(a, b):
    return float(np.corrcoef(rank(np.asarray(a)), rank(np.asarray(b)))[0, 1])


out = ["format\ttensors\t" + "\t".join("sum_" + v for v in V) + "\tabs_gptq\tabs_gptq_had\tspearman_gptq_gain\tspearman_rtn_gain\tgptq_had_wins\trule"]
ty = ["format\ttype\ttensors\tact_max_over_median_median\t" + "\t".join(V)]
ok_all = None
for f, name in FMTS.items():
    rs = [r for r in rows if r["format"] == f]
    if not rs:
        continue
    s = {v: sum(r[v] / r["wnorm"] for r in rs) for v in V}   # relative error, summed over tensors
    am = [r["act_max_over_median"] for r in rs]
    g = [np.log(r["gptq"] / r["gptq_had"]) for r in rs]
    gr = [np.log(r["rtn"] / r["rtn_had"]) for r in rs]
    sg, sr = spear(am, g), spear(am, gr)
    wins = sum(r["gptq_had"] < r["gptq"] for r in rs)
    sa = {v: sum(r[v] for r in rs) for v in V}   # absolute local error, summed (the rule)
    ok = sg >= 0.3 and sa["gptq_had"] < sa["gptq"]
    ok_all = ok if ok_all is None else (ok_all and ok)
    out.append(f"{name}\t{len(rs)}\t" + "\t".join(f"{s[v]:.5f}" for v in V) + f"\t{sa['gptq']:.1f}\t{sa['gptq_had']:.1f}\t{sg:.3f}\t{sr:.3f}\t{wins}\t{'holds' if ok else 'fails'}")
    for t in sorted({r["type"] for r in rs}):
        sub = [r for r in rs if r["type"] == t]
        ty.append(f"{name}\t{t}\t{len(sub)}\t{np.median([r['act_max_over_median'] for r in sub]):.1f}\t"
                  + "\t".join(f"{sum(r[v] / r['wnorm'] for r in sub):.5f}" for v in V))
out.append(f"causal sentence: {'stays' if ok_all else 'dropped (empirical result only)'}")
open(os.path.join(outd, "p2_h6rot.tsv"), "w").write("\n".join(out) + "\n")
open(os.path.join(outd, "p2_h6rot_types.tsv"), "w").write("\n".join(ty) + "\n")
print("\n".join(out)); print(); print("\n".join(ty))
