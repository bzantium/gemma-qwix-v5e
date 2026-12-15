"""P3-0 (P8-6): do Part 2's g128 blocks earn their speed cost? KL of int4 per channel (RTN, and
GPTQ + Hadamard) against the recipe (GPTQ + Hadamard, int4 g128 asym) on the same reference.

  python scripts/analyze_p3_0.py results/p3 results/raw/v5e-p2-1-2026-12-06 results/raw/v5e-p2-4-2026-12-06 <p3-0 run dir>

Rule (plan.md, fixed before the run): score windows 16-63, window bootstrap 95% interval (2000
resamples, seed 0, shared so differences are paired). If per-channel GPTQ + Hadamard's score KL is
inside the recipe's interval (or below it), the promise changes: stop and ask the owner.
Writes p3_0.tsv.
"""
import glob, json, os, sys
import numpy as np

outd, runs = sys.argv[1], sys.argv[2:]
os.makedirs(outd, exist_ok=True)
SCORE, B = slice(16, 64), 2000
ROWS = [("RTN g128 (Part 2 baseline)", "g:int4a/128/bf16"),
        ("GPTQ + Hadamard g128 (the recipe)", "ptq:gptq+had:g:int4a/128/bf16"),
        ("RTN per channel", "ptq:rtn:g:int4a/0/bf16"),
        ("GPTQ + Hadamard per channel", "ptq:gptq+had:g:int4a/0/bf16")]
kl = {}
for run in runs:                      # later dirs override earlier ones
    for f in glob.glob(os.path.join(run, "kl", "*.json")):
        d = json.load(open(f))
        if "kl_per_window" in d:
            kl[d["config"]] = d
IDX = np.random.default_rng(0).integers(0, 48, (B, 48))
s = {c: np.array(kl[c]["kl_per_window"])[SCORE] for _, c in ROWS if c in kl}
rec = ROWS[1][1]
lo_r, hi_r = np.percentile(s[rec][IDX].mean(1), [2.5, 97.5])
out = ["row\tconfig\teff_bits\tkl_score\tlo\thi\tminus_recipe\tlo_d\thi_d"]
for name, c in ROWS:
    if c not in s:
        out.append(f"{name}\t{c}\tnot run"); continue
    lo, hi = np.percentile(s[c][IDX].mean(1), [2.5, 97.5])
    d = (s[c] - s[rec])[IDX].mean(1)
    dl, dh = np.percentile(d, [2.5, 97.5])
    out.append(f"{name}\t{c}\t{kl[c]['eff_bits']:.3f}\t{s[c].mean():.5f}\t{lo:.5f}\t{hi:.5f}"
               f"\t{s[c].mean() - s[rec].mean():+.5f}\t{dl:+.5f}\t{dh:+.5f}")
pc = ROWS[3][1]
if pc in s:
    v = s[pc].mean()
    verdict = ("STOP AND ASK: per-channel GPTQ + Hadamard is inside (or below) the recipe's interval"
               if v <= hi_r else "g128 earns its cost: per-channel GPTQ + Hadamard is above the recipe's interval")
    out += ["", f"verdict\t{verdict}\trecipe interval [{lo_r:.5f}, {hi_r:.5f}]\tper channel {v:.5f}"]
open(os.path.join(outd, "p3_0.tsv"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
