"""P2-8: MMLU-Pro power on the Part 2 rows. For every pair of saved prediction sets (same 2,500
items), the discordant share d (items exactly one of the two gets right) sets the paired standard
error sqrt(d / n) at zero difference, so a gap is resolved at 95% when it exceeds about
1.96 sqrt(d / n). Writes p2_8_power.tsv (each pair) and prints the range of the resolvable gap.

  python scripts/analyze_p2_8.py results/p2 results/raw/v5e-p2-1-2026-12-06 results/raw/v5e-p2-4-2026-12-06
"""
import glob, itertools, os, sys
import numpy as np

outd, runs = sys.argv[1], sys.argv[2:]
os.makedirs(outd, exist_ok=True)
pred = {}
for run in runs:
    for f in glob.glob(os.path.join(run, "mmlu", "*.npz")):
        z = np.load(f)
        if "correct" in z:
            pred[os.path.basename(f)[:-4]] = z["correct"].astype(bool)
rows = ["a\tb\tn\tdiscordant_share\tresolvable_pt\tdiff_pt\tresolved"]
mins = []
for a, b in itertools.combinations(sorted(pred), 2):
    ca, cb = pred[a], pred[b]
    n = len(ca); x = int(np.sum(ca & ~cb)); y = int(np.sum(~ca & cb))
    d = (x + y) / n; res = 1.96 * np.sqrt(d / n) * 100; diff = 100 * (y - x) / n
    se = np.sqrt(x + y - (y - x) ** 2 / n) / n * 100
    rows.append(f"{a}\t{b}\t{n}\t{d:.4f}\t{res:.2f}\t{diff:+.2f}\t{abs(diff) > 1.96 * se}")
    mins.append(res)
open(os.path.join(outd, "p2_8_power.tsv"), "w").write("\n".join(rows) + "\n")
print(f"{len(mins)} pairs; resolvable gap {min(mins):.2f} to {max(mins):.2f} points, median {np.median(mins):.2f}")
