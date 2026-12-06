"""P2-1 QAT rows: Google's QAT checkpoint scored against the base model's bf16 reference.

  python scripts/analyze_p2_1_qat.py results/raw/v5e-p2-1-qat-2026-12-06 results/raw/v5e-p2-4-2026-12-06 results/p2

Writes p2_1_qat.tsv: score-window (16-63) KL with a window bootstrap 95% interval, MMLU-Pro, and the
paired window-bootstrap difference QAT row - PTQ row against GPTQ and GPTQ + Hadamard (int4 g128
asym), the rows the H8 branch compares (journal Round 22). rule___.json = QAT weights as stored.
"""
import json, os, sys
import numpy as np

qat, p24, outd = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(outd, exist_ok=True)
SCORE, B = slice(16, 64), 2000
IDX = np.random.default_rng(0).integers(0, 48, (B, 48))
sc = lambda f: np.array(json.load(open(f))["kl_per_window"])[SCORE]
ROWS = {"rule___": "QAT as stored (bf16)", "g_int4a_128_bf16": "QAT -> int4 g128 asym RTN",
        "g_int4_32_bf16": "QAT -> int4 g32 sym RTN"}
PTQ = {"GPTQ": "ptq_gptq_g_int4a_128_bf16", "GPTQ + Hadamard": "ptq_gptq+had_g_int4a_128_bf16"}
ptq = {k: sc(os.path.join(p24, "kl", v + ".json")) for k, v in PTQ.items()}
out = ["row\teff_bits\tkl_score\tlo\thi\tmmlu\tvs\tdiff\tdlo\tdhi"]
for n, name in ROWS.items():
    d = json.load(open(os.path.join(qat, "kl", n + ".json")))
    s = np.array(d["kl_per_window"])[SCORE]
    lo, hi = np.percentile(s[IDX].mean(1), [2.5, 97.5])
    mf = os.path.join(qat, "mmlu", ("ref" if n == "rule___" else n) + ".json")
    acc = json.load(open(mf)).get("acc", "") if os.path.exists(mf) else ""
    for k, p in ptq.items():
        dd = (s - p)[IDX].mean(1)
        out.append(f"{name}\t{d['eff_bits']}\t{s.mean():.5f}\t{lo:.5f}\t{hi:.5f}\t{acc}\t{k}\t{s.mean() - p.mean():+.5f}"
                   f"\t{np.percentile(dd, 2.5):+.5f}\t{np.percentile(dd, 97.5):+.5f}")
open(os.path.join(outd, "p2_1_qat.tsv"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
