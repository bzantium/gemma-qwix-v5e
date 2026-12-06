"""P2-5 (H8): Block-AP on top of GPTQ + Hadamard, int4 g128 asym, against its start row.

  python scripts/analyze_p2_5.py results/raw/v5e-p2-4-2026-12-06 results/p2

Writes p2_5.tsv: score-window (16-63) KL with a window bootstrap 95% interval, MMLU-Pro, and the
paired differences (+bap - start): KL by window bootstrap, MMLU-Pro by item bootstrap; and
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
kl = {n: json.load(open(os.path.join(run, "kl", n + ".json"))) for n in (START, BAP)}
s = {n: np.array(d["kl_per_window"])[SCORE] for n, d in kl.items()}
mm = {n: np.load(os.path.join(run, "mmlu", n + ".npz"))["correct"].astype(float) for n in (START, BAP)}
J = rng.integers(0, len(mm[START]), (B, len(mm[START])))
out = ["row\teff_bits\tkl_score\tlo\thi\tmmlu\tdkl\tdkl_lo\tdkl_hi\tdmmlu_pts\tdm_lo\tdm_hi"]
for n, name in ((START, "GPTQ + Hadamard"), (BAP, "GPTQ + Hadamard + Block-AP")):
    lo, hi = np.percentile(s[n][IDX].mean(1), [2.5, 97.5])
    dk = (s[n] - s[START])[IDX].mean(1); dm = (mm[n] - mm[START])[J].mean(1) * 100
    out.append(f"{name}\t{kl[n]['eff_bits']}\t{s[n].mean():.5f}\t{lo:.5f}\t{hi:.5f}\t{mm[n].mean() * 100:.2f}"
               f"\t{(s[n] - s[START]).mean():+.5f}\t{np.percentile(dk, 2.5):+.5f}\t{np.percentile(dk, 97.5):+.5f}"
               f"\t{(mm[n] - mm[START]).mean() * 100:+.2f}\t{np.percentile(dm, 2.5):+.2f}\t{np.percentile(dm, 97.5):+.2f}")
open(os.path.join(outd, "p2_5.tsv"), "w").write("\n".join(out) + "\n")
rows = ["layer\theld_start\theld_kept\trel\tsteps"] + [
    f"{x['layer']}\t{x['held_start']:.4f}\t{x['held_best']:.4f}\t{x['rel']:.4f}\t{x['steps']}" for x in kl[BAP]["bap"]]
open(os.path.join(outd, "p2_5_layers.tsv"), "w").write("\n".join(rows) + "\n")
print("\n".join(out))
print("kept a trained copy:", sum(x["rel"] < 1 for x in kl[BAP]["bap"]), "of", len(kl[BAP]["bap"]))
