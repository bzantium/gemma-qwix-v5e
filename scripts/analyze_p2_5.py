"""P2-5 (H8): Block-AP on top of GPTQ + Hadamard, int4 g128 asym, against its start row.

  python scripts/analyze_p2_5.py results/raw/v5e-p2-4-2026-12-06 results/p2

Writes p2_5.tsv: score-window (16-63) KL with a window bootstrap 95% interval, MMLU-Pro, and the
paired differences (each Block-AP run - start): KL by window bootstrap, MMLU-Pro by item bootstrap; and
p2_5_layers.tsv: Block-AP's per-layer held-out loss at the start and the kept copy.
"""
import json, os, sys
import numpy as np

run, outd = sys.argv[1], sys.argv[2]
os.makedirs(outd, exist_ok=True)
SCORE, B = slice(16, 64), 2000
rng = np.random.default_rng(0)
IDX = rng.integers(0, 48, (B, 48))
START, BAP = "ptq_gptq+had_g_int4a_128_bf16", "ptq_gptq+had+bap_g_int4a_128_bf16"
# (label, folder, file stem): the start row, the first Block-AP run (W 2e-5 / S 1e-4, journal Round
# 31, moved aside) and the single rerun at W 2e-6 / S 1e-6 (Round 34), if it has landed
ROWS = [("GPTQ + Hadamard", run, START),
        ("+ Block-AP, W 2e-5 / S 1e-4", os.path.join(run, "bap_lr2e-5_1e-4"), BAP),
        ("+ Block-AP, W 2e-6 / S 1e-6", run, BAP)]
ROWS = [r for r in ROWS if os.path.exists(os.path.join(r[1], "kl", r[2] + ".json"))]
kl = {lab: json.load(open(os.path.join(d, "kl", n + ".json"))) for lab, d, n in ROWS}
s = {lab: np.array(x["kl_per_window"])[SCORE] for lab, x in kl.items()}
mm = {lab: np.load(os.path.join(d, "mmlu", n + ".npz"))["correct"].astype(float) for lab, d, n in ROWS
      if os.path.exists(os.path.join(d, "mmlu", n + ".npz"))}
s0, m0 = s[ROWS[0][0]], mm[ROWS[0][0]]
J = rng.integers(0, len(m0), (B, len(m0)))
out = ["row\teff_bits\tkl_score\tlo\thi\tmmlu\tdkl\tdkl_lo\tdkl_hi\tdmmlu_pts\tdm_lo\tdm_hi"]
for lab, _, _ in ROWS:
    lo, hi = np.percentile(s[lab][IDX].mean(1), [2.5, 97.5])
    dk = (s[lab] - s0)[IDX].mean(1)
    row = f"{lab}\t{kl[lab]['eff_bits']}\t{s[lab].mean():.5f}\t{lo:.5f}\t{hi:.5f}"
    row += f"\t{(s[lab] - s0).mean():+.5f}\t{np.percentile(dk, 2.5):+.5f}\t{np.percentile(dk, 97.5):+.5f}"
    if lab in mm:
        dm = (mm[lab] - m0)[J].mean(1) * 100
        row = row.replace(f"{hi:.5f}\t", f"{hi:.5f}\t{mm[lab].mean() * 100:.2f}\t", 1)
        row += f"\t{(mm[lab] - m0).mean() * 100:+.2f}\t{np.percentile(dm, 2.5):+.2f}\t{np.percentile(dm, 97.5):+.2f}"
    out.append(row)
open(os.path.join(outd, "p2_5.tsv"), "w").write("\n".join(out) + "\n")
rows = ["run\tlayer\theld_start\theld_kept\trel\tsteps"]
for lab, _, _ in ROWS[1:]:
    rows += [f"{lab}\t{x['layer']}\t{x['held_start']:.4f}\t{x['held_best']:.4f}\t{x['rel']:.4f}\t{x['steps']}"
             for x in kl[lab]["bap"]]
    print(lab, "kept a trained copy:", sum(x["rel"] < 1 for x in kl[lab]["bap"]), "of", len(kl[lab]["bap"]))
open(os.path.join(outd, "p2_5_layers.tsv"), "w").write("\n".join(rows) + "\n")
print("\n".join(out))

# NLL of the eval text on the score windows, each row paired against the bf16 reference (ref.json)
ref = np.array(json.load(open(os.path.join(run, "kl", "ref.json")))["nll_per_window"])[SCORE]
nl = ["row\tnll_score\tvs_bf16\tlo\thi\ttop1_agree"]
nl.append(f"bf16 reference\t{ref.mean():.4f}\t+0.0000\t+0.0000\t+0.0000\t1.0000")
for lab, _, _ in ROWS:
    n = np.array(kl[lab]["nll_per_window"])[SCORE]; d = (n - ref)[IDX].mean(1)
    ag = np.mean(np.array(kl[lab]["top1_agree_per_window"])[SCORE])
    nl.append(f"{lab}\t{n.mean():.4f}\t{(n - ref).mean():+.4f}\t{np.percentile(d, 2.5):+.4f}\t{np.percentile(d, 97.5):+.4f}\t{ag:.4f}")
open(os.path.join(outd, "p2_5_nll.tsv"), "w").write("\n".join(nl) + "\n")
print("\n".join(nl))
