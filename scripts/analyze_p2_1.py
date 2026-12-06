"""P2-1 tables: RTN vs GPTQ vs AWQ for int4 g128 asym and MXFP4, from one P2-1 run.

  python scripts/analyze_p2_1.py results/raw/v5e-p2-1-2026-12-06 results/p2

Writes p2_1_rows.tsv (KL on all 64 windows, KL on score windows 16-63 with a window bootstrap
95% interval, NLL, MMLU-Pro, letter KL, agreement) and p2_1_mmlu_pairs.tsv (paired differences on
the same 2,500 items, normal interval on the paired difference as in Part 1).
"""
import json, os, sys
import numpy as np

run, outd = sys.argv[1], sys.argv[2]
os.makedirs(outd, exist_ok=True)
FMTS = {"g:int4a/128/bf16": "int4 g128 asym", "g:e2m1/32/e8m0ocp": "MXFP4"}
METHODS = {"": "RTN", "ptq:gptq:": "GPTQ", "ptq:awq:": "AWQ"}
fn = lambda n: n.replace(":", "_").replace("/", "_")
SCORE = slice(16, 64)
rng = np.random.default_rng(0)


def load(task, n, ext="json"):
    f = os.path.join(run, task, fn(n) + "." + ext)
    if not os.path.exists(f):
        return None
    return json.load(open(f)) if ext == "json" else np.load(f)


rows = ["format\tmethod\tconfig\teff_bits\tkl_all\tkl_score\tkl_lo\tkl_hi\tnll\tmmlu\tletter_kl\tagree"]
for f, fname in FMTS.items():
    for pre, m in METHODS.items():
        n = pre + f
        k, q = load("kl", n), load("mmlu", n)
        if k is None:
            continue
        kw = np.array(k["kl_per_window"])[SCORE]
        boots = [kw[rng.integers(0, len(kw), len(kw))].mean() for _ in range(2000)]
        rows.append("\t".join(map(str, [fname, m, n, k["eff_bits"], round(k["kl_mean"], 5), round(kw.mean(), 5),
                                        round(np.percentile(boots, 2.5), 5), round(np.percentile(boots, 97.5), 5),
                                        round(k["nll_mean"], 4), q and q["acc"], q and round(q["letter_kl_mean"], 4),
                                        q and round(q["agree_with_ref"], 4)])))
r = load("kl", "ref"); qr = load("mmlu", "ref")
rows.append(f"bf16\tref\tref\t16\t0\t0\t0\t0\t{r['nll_mean']:.4f}\t{qr['acc']}\t0\t1")
open(os.path.join(outd, "p2_1_rows.tsv"), "w").write("\n".join(rows) + "\n")

PAIRS = [(a + f, b + f, f"{FMTS[f]}: {METHODS[a]} -> {METHODS[b]}")
         for f in FMTS for a, b in (("", "ptq:gptq:"), ("", "ptq:awq:"), ("ptq:gptq:", "ptq:awq:"))]
PAIRS += [("ptq:gptq:" + f, "ref", f"{FMTS[f]} GPTQ -> bf16") for f in FMTS]
PAIRS += [("ptq:gptq:g:int4a/128/bf16", "ptq:gptq:g:e2m1/32/e8m0ocp", "GPTQ: int4 g128 -> MXFP4"),
          ("ptq:awq:g:int4a/128/bf16", "ptq:awq:g:e2m1/32/e8m0ocp", "AWQ: int4 g128 -> MXFP4")]
mp = ["a\tb\twhat\ta_only\tb_only\tdiff_pt\tlo\thi"]
for a, b, what in PAIRS:
    za, zb = load("mmlu", a, "npz"), load("mmlu", b, "npz")
    if za is None or zb is None:
        continue
    ca, cb = za["correct"].astype(bool), zb["correct"].astype(bool)
    n = len(ca); x = int(np.sum(ca & ~cb)); y = int(np.sum(~ca & cb)); d = (y - x) / n
    se = np.sqrt(x + y - (y - x) ** 2 / n) / n
    mp.append(f"{a}\t{b}\t{what}\t{x}\t{y}\t{100 * d:.2f}\t{100 * (d - 1.96 * se):.2f}\t{100 * (d + 1.96 * se):.2f}")
open(os.path.join(outd, "p2_1_mmlu_pairs.tsv"), "w").write("\n".join(mp) + "\n")
print("\n".join(rows)); print(); print("\n".join(mp))
