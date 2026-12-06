"""P2-4 extra paired checks (review D7): three pairs the post quotes that no other script writes.

  python scripts/analyze_p2_extra.py results/p2 results/raw/v5e-p1-2026-12-05 \
      results/raw/v5e-p2-4-2026-12-06 results/raw/v5e-p2-1-qat-2026-12-06

Same bootstrap as analyze_p2_4.py (seed 0, 2,000 resamples): KL over score windows 16-63 resampled
by window, MMLU-Pro over the 2,500 items resampled by item. The NVFP4-like pair crosses runtimes
and reference files (Part 1 vs Part 2). Writes p2_4_extra.tsv.
"""
import json, os, sys
import numpy as np

outd, p1, p24, qat = sys.argv[1:5]
SCORE, B = slice(16, 64), 2000
rng = np.random.default_rng(0)
kl = lambda d, n: np.array(json.load(open(os.path.join(d, "kl", n + ".json")))["kl_per_window"])[SCORE]
mm = lambda d, n: np.load(os.path.join(d, "mmlu", n + ".npz"))["correct"].astype(float) * 100

def boot(x, y):
    d = x - y
    i = rng.integers(0, len(d), (B, len(d)))
    lo, hi = np.percentile(d[i].mean(1), [2.5, 97.5])
    return d.mean(), lo, hi

PAIRS = [
    ("kl", "int4 g128: RTN + Hadamard vs RTN", (p24, "ptq_rtn+had_g_int4a_128_bf16"), (p24, "g_int4a_128_bf16")),
    ("kl", "MXFP4 GPTQ + Hadamard vs Part 1 NVFP4-like RTN", (p24, "ptq_gptq+had_g_e2m1_32_e8m0ocp"), (p1, "g_e2m1_16_e4m3")),
    ("mmlu", "MXFP4 GPTQ + Hadamard vs Part 1 NVFP4-like RTN", (p24, "ptq_gptq+had_g_e2m1_32_e8m0ocp"), (p1, "g_e2m1_16_e4m3")),
    ("mmlu", "int4 g128: AWQ vs QAT re-quantized (RTN)", (p24, "ptq_awq_g_int4a_128_bf16"), (qat, "g_int4a_128_bf16")),
]
os.makedirs(outd, exist_ok=True)
with open(os.path.join(outd, "p2_4_extra.tsv"), "w") as f:
    f.write("metric\tpair\ta\tb\tdiff\tlo\thi\n")
    for m, lab, a, b in PAIRS:
        g = kl if m == "kl" else mm
        d, lo, hi = boot(g(*a), g(*b))
        r = 4 if m == "kl" else 2
        f.write(f"{m}\t{lab}\t{a[1]}\t{b[1]}\t{d:+.{r}f}\t{lo:+.{r}f}\t{hi:+.{r}f}\n")
        print(m, lab, f"{d:+.{r}f} [{lo:+.{r}f}, {hi:+.{r}f}]")
